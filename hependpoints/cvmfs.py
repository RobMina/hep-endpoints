"""Fetch single files from a CVMFS repository over HTTP from a Stratum-1, without a CVMFS mount (compute nodes that
reach the Stratum-1s through a site proxy but cannot mount CVMFS). Standard library only.

CVMFS layout: ``<server>/cvmfs/<repo>/.cvmfspublished`` gives the root catalog hash (line ``C...``); a catalog is a
zlib-compressed SQLite file at ``data/<h[:2]>/<h[2:]>C``; its ``catalog`` table maps md5(path) to the file's content
hash (``hash``, 20-byte SHA-1), its ``nested_catalogs`` table lists sub-catalogs by path prefix. A file's content is at
``data/<h[:2]>/<h[2:]>`` (zlib-compressed); large files are chunked (table ``chunks``, objects with suffix ``P``).

Servers: the ``servers`` argument, else ``$HEPEP_CVMFS_SERVERS`` (comma-separated base URLs), else
:data:`DEFAULT_SERVERS`, the public Stratum-1 replicas of the Open Science Grid (published by OSG for every client and
listed in the default CVMFS client configuration; they serve any repository they replicate). A site that must go
through its own Stratum-1 or a proxy sets the variable (proxies: the usual ``http_proxy``).

Retries: each GET is tried ``ATTEMPTS`` times per server with exponential backoff (``BACKOFF_S``, doubling) on
timeouts, network errors and HTTP 5xx; a 4xx is final. Content-addressed objects fall back to the other servers.

Integrity: every content-addressed object whose expected hash is known (the root catalog from the manifest, nested
catalogs, file contents and chunks) is checked against the SHA-1 of the downloaded (compressed) bytes, and a mismatch
falls back to the next server. Objects named by another hash algorithm (a suffix such as ``-rmd160`` or
``-shake128``, or the catalog's hash-algorithm flag bits) are not verified. The manifest itself is not
signature-checked.

    python -m hependpoints.cvmfs [--server URL ...] <repository> </path/in/repo> <output file>
"""
from __future__ import annotations

import argparse
import hashlib
import http.client
import os
import re
import sqlite3
import struct
import sys
import tempfile
import time
import urllib.error
import urllib.request
import uuid
import zlib
from typing import Callable, Optional, Sequence

from . import site

DEFAULT_SERVERS = ("http://cvmfs-s1fnal.opensciencegrid.org:8000", "http://cvmfs-s1bnl.opensciencegrid.org:8000",
                   "http://oasis-replica.opensciencegrid.org:8000")
SERVERS_VAR = "HEPEP_CVMFS_SERVERS"
ATTEMPTS, BACKOFF_S, TIMEOUT_S = 4, 5.0, 60   # per server; backoff doubles after each failure
USER_AGENT = "hependpoints-cvmfs"
SHA1_HEX = re.compile(r"[0-9a-f]{40}")          # a plain SHA-1 object name (no algorithm suffix)
FLAG_DIR, FLAG_LINK = 1, 8                       # catalog entry flags (CVMFS catalog schema)
FLAG_HASH_MASK, FLAG_HASH_SHIFT = 0x700, 8       # hash-algorithm bits of the flags; 0 = SHA-1


class HashMismatch(IOError):
    """A downloaded object whose SHA-1 differs from the name it was fetched by."""


def server_list(explicit: Optional[Sequence[str]] = None) -> tuple:
    """The Stratum-1 base URLs to use: explicit, else $HEPEP_CVMFS_SERVERS, else DEFAULT_SERVERS."""
    if explicit:
        return tuple(explicit)
    raw = site.setting(SERVERS_VAR)
    if raw:
        return tuple(s.strip().rstrip("/") for s in raw.split(",") if s.strip())
    return DEFAULT_SERVERS


def get(url, attempts=ATTEMPTS, backoff=BACKOFF_S, timeout=TIMEOUT_S, opener=None, sleep=time.sleep,
        user_agent=USER_AGENT):
    """GET with retries on timeouts and network/HTTP 5xx errors (a 4xx, 404 included, is final)."""
    opener = opener or (lambda u: urllib.request.urlopen(
        urllib.request.Request(u, headers={"User-Agent": user_agent}), timeout=timeout))
    err = None
    for k in range(attempts):
        try:
            with opener(url) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code < 500:
                raise
            err = e
        except (OSError, TimeoutError, http.client.HTTPException) as e:   # URLError, timeout, reset, IncompleteRead
            err = e
        if k + 1 < attempts:
            sleep(backoff * 2 ** k)
    raise err


class Repo:
    """One repository on the first Stratum-1 that answers. ``http_get`` (a function like :func:`get`, taking the
    URL) is injectable for tests."""

    def __init__(self, repo: str, servers: Optional[Sequence[str]] = None, http_get: Optional[Callable] = None):
        self.repo, self.servers, self._cat, self._tmp = repo, server_list(servers), {}, []
        self._get = http_get or get
        err = None
        for s in self.servers:
            try:
                pub = self._get(f"{s}/cvmfs/{repo}/.cvmfspublished").decode("latin-1")
                self.server = s
                break
            except Exception as e:  # noqa: BLE001
                err = e
        else:
            raise RuntimeError(f"no Stratum-1 answered for {repo}: {err}")
        self.root = next((line[1:] for line in pub.splitlines() if line.startswith("C")), None)
        if not self.root:
            raise ValueError(f"{self.server}/cvmfs/{repo}/.cvmfspublished has no root catalog (C) line")

    def _object(self, h, suffix="", verify=True):
        """A content-addressed object: the chosen server first, then the other Stratum-1s (same hash, same bytes).
        With ``verify``, a plain SHA-1 name is checked against the SHA-1 of the downloaded compressed bytes and a
        mismatch tries the next server. Names with a hash-algorithm suffix ("-rmd160", "-shake128", ...) are not
        verified: only SHA-1 is implemented here."""
        check = verify and SHA1_HEX.fullmatch(h) is not None
        err = None
        for s in [self.server] + [x for x in self.servers if x != self.server]:
            url = f"{s}/cvmfs/{self.repo}/data/{h[:2]}/{h[2:]}{suffix}"
            try:
                raw = self._get(url)
                if check and hashlib.sha1(raw).hexdigest() != h:
                    err = HashMismatch(f"{url}: SHA-1 of the downloaded object differs from its name")
                    continue
                return zlib.decompress(raw)
            except urllib.error.HTTPError as e:
                if e.code < 500 and e.code != 404:
                    raise
                err = e
            except (OSError, TimeoutError, http.client.HTTPException, zlib.error) as e:
                err = e
        raise err

    def _catalog(self, h):
        if h not in self._cat:
            fd, path = tempfile.mkstemp(suffix=".sqlite")
            self._tmp.append(path)
            with os.fdopen(fd, "wb") as f:
                f.write(self._object(h, "C"))
            self._cat[h] = sqlite3.connect(path)
        return self._cat[h]

    def _lookup(self, path):
        """(catalog connection, md5 key, row) for an absolute repository path, descending into nested catalogs."""
        h = self.root
        while True:
            db = self._catalog(h)
            nested = db.execute("SELECT path, sha1 FROM nested_catalogs").fetchall()
            sub = [(p, s) for p, s in nested if path == p or path.startswith(p + "/")]
            if sub:
                h = max(sub, key=lambda x: len(x[0]))[1]
                continue
            m = hashlib.md5(path.encode(), usedforsecurity=False).digest()
            p1, p2 = struct.unpack("<qq", m)
            row = db.execute("SELECT hash, size, flags FROM catalog WHERE md5path_1=? AND md5path_2=?",
                             (p1, p2)).fetchone()
            if row is None:
                raise FileNotFoundError(f"{self.repo}{path}")
            return db, (p1, p2), row

    def read(self, path: str) -> bytes:
        """The bytes of one regular file (absolute path inside the repository); content hashes and the size are
        checked against the catalog. ValueError for a directory or a symlink."""
        db, key, (h, size, flags) = self._lookup(path)
        flags = flags or 0
        if flags & (FLAG_DIR | FLAG_LINK):
            raise ValueError(f"{self.repo}{path}: a directory or symlink, not a regular file")
        chunks = db.execute("SELECT offset, hash FROM chunks WHERE md5path_1=? AND md5path_2=? ORDER BY offset",
                            key).fetchall()
        if not chunks and not h:
            if size == 0:
                return b""
            raise ValueError(f"{self.repo}{path}: no content hash in the catalog (a directory or symlink?)")
        verify = (flags & FLAG_HASH_MASK) >> FLAG_HASH_SHIFT == 0   # other algorithms: not verified (SHA-1 only)
        if chunks:
            data = b"".join(self._object(ch.hex(), "P", verify) for _, ch in chunks)
        else:
            data = self._object(h.hex(), verify=verify)
        if len(data) != size:
            raise IOError(f"{path}: got {len(data)} bytes, catalog says {size}")
        return data

    def fetch(self, path: str, out: str) -> str:
        """Write one file to `out` (parent directories created); returns `out`. The file is read completely first and
        then written to a temporary file that replaces `out`, so a failed read or write leaves no partial output."""
        data = self.read(path)
        directory = os.path.dirname(out) or "."
        os.makedirs(directory, exist_ok=True)
        tmp = os.path.join(directory, f".{os.path.basename(out)}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
        try:
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
            with os.fdopen(fd, "wb") as f:
                f.write(data)
            os.replace(tmp, out)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise
        return out

    def close(self) -> None:
        """Close the catalogs and remove their temporary files."""
        for db in self._cat.values():
            db.close()
        self._cat = {}
        for p in self._tmp:
            try:
                os.unlink(p)
            except OSError:
                pass
        self._tmp = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m hependpoints.cvmfs", description=__doc__.split("\n")[0])
    p.add_argument("--server", action="append", help=f"Stratum-1 base URL (repeatable; default ${SERVERS_VAR}, "
                                                     "else the public OSG Stratum-1s)")
    p.add_argument("repository", help="repository name, e.g. <name>.opensciencegrid.org")
    p.add_argument("path", help="absolute path inside the repository")
    p.add_argument("out", help="output file")
    a = p.parse_args(argv)
    with Repo(a.repository, a.server) as r:
        print(r.fetch(a.path, a.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
