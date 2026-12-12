"""CVMFS single-file fetch: retries and backoff, final 4xx, server fallback, content-hash checks and a full catalog
walk (nested catalog, chunked file) against an in-memory Stratum-1."""
import hashlib
import http.client
import io
import os
import sqlite3
import struct
import tempfile
import urllib.error
import zlib

import pytest

from hependpoints import cvmfs as C


class _Resp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _opener(script):
    calls = []

    def op(url):
        calls.append(url)
        r = script.pop(0)
        if isinstance(r, Exception):
            raise r
        return _Resp(r)
    return op, calls


def test_retry_then_success():
    op, calls = _opener([TimeoutError("timed out"), urllib.error.URLError("reset"), b"ok"])
    slept = []
    assert C.get("u", opener=op, sleep=slept.append) == b"ok"
    assert len(calls) == 3 and slept == [C.BACKOFF_S, 2 * C.BACKOFF_S]


def test_gives_up_after_attempts():
    op, calls = _opener([TimeoutError("t")] * C.ATTEMPTS)
    with pytest.raises(TimeoutError):
        C.get("u", opener=op, sleep=lambda s: None)
    assert len(calls) == C.ATTEMPTS


def test_5xx_is_retried_4xx_is_final():
    op, calls = _opener([urllib.error.HTTPError("u", 503, "busy", {}, None), b"ok"])
    assert C.get("u", opener=op, sleep=lambda s: None) == b"ok" and len(calls) == 2
    op, calls = _opener([urllib.error.HTTPError("u", 404, "nf", {}, None), b"never"])
    with pytest.raises(urllib.error.HTTPError):
        C.get("u", opener=op, sleep=lambda s: None)
    assert len(calls) == 1


def test_a_truncated_body_is_retried():
    op, calls = _opener([http.client.IncompleteRead(b"par", 10), b"ok"])
    assert C.get("u", opener=op, sleep=lambda s: None) == b"ok" and len(calls) == 2


def test_server_list(monkeypatch):
    monkeypatch.delenv(C.SERVERS_VAR, raising=False)
    assert C.server_list() == C.DEFAULT_SERVERS
    monkeypatch.setenv(C.SERVERS_VAR, "http://s1.example.org:8000/, http://s2.example.org:8000")
    assert C.server_list() == ("http://s1.example.org:8000", "http://s2.example.org:8000")
    assert C.server_list(["http://x"]) == ("http://x",)


def _key(path):
    return struct.unpack("<qq", hashlib.md5(path.encode()).digest())


def _catalog(entries, nested=(), chunks=()):
    """A zlib-compressed catalog: entries (path, content hash bytes, size[, flags], default 4: a regular file),
    nested (path, sha1 hex), chunks (path, offset, hash bytes)."""
    fd, path = tempfile.mkstemp(suffix=".sqlite")
    os.close(fd)
    db = sqlite3.connect(path)
    db.execute("CREATE TABLE catalog (md5path_1 INTEGER, md5path_2 INTEGER, hash BLOB, size INTEGER, flags INTEGER)")
    db.execute("CREATE TABLE nested_catalogs (path TEXT, sha1 TEXT)")
    db.execute("CREATE TABLE chunks (md5path_1 INTEGER, md5path_2 INTEGER, offset INTEGER, hash BLOB)")
    for name, h, size, *flags in entries:     # (not `path`: that is the SQLite file read back below)
        db.execute("INSERT INTO catalog VALUES (?,?,?,?,?)", (*_key(name), h, size, flags[0] if flags else 4))
    db.executemany("INSERT INTO nested_catalogs VALUES (?,?)", list(nested))
    for name, off, h in chunks:
        db.execute("INSERT INTO chunks VALUES (?,?,?,?)", (*_key(name), off, h))
    db.commit()
    db.close()
    with open(path, "rb") as f:
        data = f.read()
    os.unlink(path)
    return zlib.compress(data)


class Stratum1:
    """Objects by URL path below /cvmfs/<repo>/, named by the SHA-1 of their compressed bytes as in CVMFS; `down`
    servers time out; `corrupt[(server, path)]` is served instead of the object."""

    def __init__(self, repo="test.example.org", down=()):
        self.repo, self.down, self.objects, self.calls, self.corrupt = repo, set(down), {}, [], {}

    def put(self, data, suffix="", h=None):
        blob = zlib.compress(data)
        h = h or hashlib.sha1(blob).hexdigest()
        self.objects[f"data/{h[:2]}/{h[2:]}{suffix}"] = blob
        return h

    def get(self, url, **kw):
        self.calls.append(url)
        server, _, rest = url.partition(f"/cvmfs/{self.repo}/")
        if server in self.down:
            raise TimeoutError(f"{server} down")
        if (server, rest) in self.corrupt:
            return self.corrupt[(server, rest)]
        if rest not in self.objects:
            raise urllib.error.HTTPError(url, 404, "not found", {}, None)
        return self.objects[rest]


RMD160 = 1 << 8                                   # hash-algorithm flag bits of a non-SHA-1 entry


def _repo(down=()):
    s = Stratum1(down=down)
    small, part1, part2 = b"small file\n", b"A" * 100, b"B" * 50
    h_small = bytes.fromhex(s.put(small))
    h1, h2 = bytes.fromhex(s.put(part1, "P")), bytes.fromhex(s.put(part2, "P"))
    other = bytes.fromhex(s.put(b"other algorithm\n", h="ab" * 20))          # a name SHA-1 cannot check
    sub = _catalog([("/sub", None, 4096, 1), ("/sub/big.bin", b"\0" * 20, 150)],
                   chunks=[("/sub/big.bin", 0, h1), ("/sub/big.bin", 100, h2)])
    h_sub = hashlib.sha1(sub).hexdigest()
    s.objects[f"data/{h_sub[:2]}/{h_sub[2:]}C"] = sub
    root = _catalog([("/a/small.txt", h_small, len(small)), ("/a", None, 4096, 1), ("/a/link", b"", 9, 8),
                     ("/a/empty", b"", 0), ("/a/rmd.txt", other, 16, 4 | RMD160)], nested=[("/sub", h_sub)])
    h_root = hashlib.sha1(root).hexdigest()
    s.objects[f"data/{h_root[:2]}/{h_root[2:]}C"] = root
    s.objects[".cvmfspublished"] = f"C{h_root}\nRsomething\n".encode()
    return s, small, part1 + part2


def test_catalog_walk_nested_and_chunked(tmp_path):
    s, small, big = _repo()
    with C.Repo(s.repo, servers=["http://a", "http://b"], http_get=s.get) as r:
        assert r.server == "http://a"
        assert r.read("/a/small.txt") == small
        assert r.read("/sub/big.bin") == big
        out = r.fetch("/a/small.txt", str(tmp_path / "x" / "small.txt"))
        with pytest.raises(FileNotFoundError):
            r.read("/a/missing")
        tmp = list(r._tmp)
    assert (tmp_path / "x" / "small.txt").read_bytes() == small and out.endswith("small.txt")
    assert tmp and not any(os.path.exists(p) for p in tmp)      # catalogs removed on close


def test_falls_back_to_the_next_server():
    s, small, _ = _repo(down=["http://a"])
    with C.Repo(s.repo, servers=["http://a", "http://b"], http_get=s.get) as r:
        assert r.server == "http://b" and r.read("/a/small.txt") == small


def test_object_falls_back_when_the_chosen_server_fails():
    s, small, _ = _repo()
    with C.Repo(s.repo, servers=["http://a", "http://b"], http_get=s.get) as r:
        s.down.add("http://a")
        assert r.read("/a/small.txt") == small
        assert any(u.startswith("http://b") for u in s.calls)


def test_a_truncated_object_falls_back_to_the_next_server():
    s, small, _ = _repo()

    def get(url):
        if url.startswith("http://a/") and "/data/" in url:
            raise http.client.IncompleteRead(b"par", 10)
        return s.get(url)
    with C.Repo(s.repo, servers=["http://a", "http://b"], http_get=get) as r:
        assert r.server == "http://a" and r.read("/a/small.txt") == small


def test_a_manifest_without_a_root_catalog_is_refused():
    s = Stratum1()
    s.objects[".cvmfspublished"] = b"Rsomething\n"
    with pytest.raises(ValueError, match="no root catalog"):
        C.Repo(s.repo, servers=["http://a"], http_get=s.get)


def test_no_server_answers():
    s = Stratum1(down=["http://a"])
    with pytest.raises(RuntimeError, match="no Stratum-1 answered"):
        C.Repo(s.repo, servers=["http://a"], http_get=s.get)


def test_cli(tmp_path, monkeypatch):
    s, small, _ = _repo()
    monkeypatch.setattr(C, "get", s.get)
    monkeypatch.setenv(C.SERVERS_VAR, "http://a")
    assert C.main([s.repo, "/a/small.txt", str(tmp_path / "o.txt")]) == 0
    assert (tmp_path / "o.txt").read_bytes() == small


def _url(s, server, h, suffix=""):
    return (server, f"data/{h[:2]}/{h[2:]}{suffix}")


def test_a_corrupt_object_falls_back_to_the_next_server():
    s, small, big = _repo()
    with C.Repo(s.repo, servers=["http://a", "http://b"], http_get=s.get) as r:
        h_small = hashlib.sha1(zlib.compress(small)).hexdigest()
        h_chunk = hashlib.sha1(zlib.compress(b"A" * 100)).hexdigest()
        s.corrupt[_url(s, "http://a", h_small)] = zlib.compress(b"tampered\n")
        s.corrupt[_url(s, "http://a", h_chunk, "P")] = zlib.compress(b"A" * 100 + b"!")
        assert r.read("/a/small.txt") == small and r.read("/sub/big.bin") == big
        assert any(u.startswith("http://b") and h_small[2:] in u for u in s.calls)
        s.corrupt[_url(s, "http://b", h_small)] = zlib.compress(b"tampered\n")
        with pytest.raises(C.HashMismatch, match="differs from its name"):
            r.read("/a/small.txt")


def test_catalogs_are_verified():
    s, small, _ = _repo()
    h_root = s.objects[".cvmfspublished"].decode().splitlines()[0][1:]
    s.corrupt[_url(s, "http://a", h_root, "C")] = _catalog([("/a/small.txt", b"\1" * 20, 3)])
    with C.Repo(s.repo, servers=["http://a", "http://b"], http_get=s.get) as r:
        assert r.read("/a/small.txt") == small                              # the root catalog came from b
    s.corrupt[_url(s, "http://b", h_root, "C")] = s.corrupt[_url(s, "http://a", h_root, "C")]
    with C.Repo(s.repo, servers=["http://a", "http://b"], http_get=s.get) as r:
        with pytest.raises(C.HashMismatch):
            r.read("/a/small.txt")


def test_other_hash_algorithms_are_not_verified():
    s, _, _ = _repo()
    with C.Repo(s.repo, servers=["http://a"], http_get=s.get) as r:
        assert r.read("/a/rmd.txt") == b"other algorithm\n"
        h = "cd" * 20 + "-rmd160"                                          # a suffixed name: not SHA-1 checked
        s.objects[f"data/{h[:2]}/{h[2:]}C"] = zlib.compress(b"catalog bytes")
        assert r._object(h, "C") == b"catalog bytes"


def test_directories_and_symlinks_are_refused():
    s, _, _ = _repo()
    with C.Repo(s.repo, servers=["http://a"], http_get=s.get) as r:
        for path in ("/a", "/a/link", "/sub"):
            with pytest.raises(ValueError, match="directory or symlink"):
                r.read(path)
        assert r.read("/a/empty") == b""


def test_a_failed_fetch_leaves_no_output(tmp_path):
    s, small, _ = _repo()
    with C.Repo(s.repo, servers=["http://a"], http_get=s.get) as r:
        with pytest.raises(FileNotFoundError):
            r.fetch("/a/missing", str(tmp_path / "o" / "missing"))
        assert not (tmp_path / "o" / "missing").exists()
        h_small = hashlib.sha1(zlib.compress(small)).hexdigest()
        s.corrupt[_url(s, "http://a", h_small)] = zlib.compress(b"tampered\n")
        (tmp_path / "o").mkdir(exist_ok=True)
        (tmp_path / "o" / "small.txt").write_bytes(b"previous\n")
        with pytest.raises(C.HashMismatch):
            r.fetch("/a/small.txt", str(tmp_path / "o" / "small.txt"))
        assert (tmp_path / "o" / "small.txt").read_bytes() == b"previous\n"   # not truncated
        del s.corrupt[_url(s, "http://a", h_small)]
        r.fetch("/a/small.txt", str(tmp_path / "o" / "small.txt"))
    assert (tmp_path / "o" / "small.txt").read_bytes() == small
    assert sorted(p.name for p in (tmp_path / "o").iterdir()) == ["small.txt"]     # no temporary files left
