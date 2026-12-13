"""Copy-compute-delete staging with local stand-ins: the "node" is a temporary directory reached by a local shell,
the source is ``cat``, and the job fragments run in a local bash. No ssh, Slurm or cluster."""
import hashlib
import json
import os
import subprocess
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from hependpoints import EndpointError, artifacts as A, site
from hependpoints import staging as S


class Node:
    """An endpoint stand-in: status/read_file/run_on_node/stream_in/cancel on the local file system."""
    name, host = "test", "login.example"

    def __init__(self, jobdir):
        self.jobdir, self.state, self.calls, self.fail_streams = Path(jobdir), "working", [], 0

    def status(self, handle):
        return SimpleNamespace(state=self.state)

    def read_file(self, handle, rel):
        p = self.jobdir / rel
        return p.read_text() if p.exists() else ""

    def run_on_node(self, handle, node, cmd, timeout=120):
        self.calls.append(("node", cmd.split()[0]))
        r = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True, timeout=timeout)
        if r.returncode:
            raise EndpointError(r.stderr)
        return r.stdout

    def stream_in(self, handle, node, dest, argv, timeout=3600):
        self.calls.append(("stream", Path(dest).name))
        if self.fail_streams:
            self.fail_streams -= 1
            raise EndpointError("channel refused")
        data = subprocess.run(list(argv), capture_output=True, check=True).stdout
        Path(dest).write_bytes(data)
        return hashlib.md5(data).hexdigest()

    def cancel(self, handle):
        self.state = "cancelled"
        return "cancelled"


class LocalSource(S.SshCatSource):
    """Reads with ``cat`` instead of ssh (the argv shape is what stream_in pipes)."""

    def ssh(self, command):
        return ["bash", "-c", command]


def entries(tmp_path, files):
    src = tmp_path / "src"
    src.mkdir(exist_ok=True)
    for name, data in files.items():
        (src / name).write_bytes(data)
    source = LocalSource("unused", str(src))
    return A.resolve_inputs(source, {name: name for name in files})["files"]


def test_source_settings_come_from_arguments_or_environment(monkeypatch):
    with pytest.raises(site.SiteConfigError, match="HEPEP_SOURCE_ROOT"):
        S.SshCatSource()
    src = S.SshCatSource(root="/path/to/inputs/")
    with pytest.raises(site.SiteConfigError, match="HEPEP_SOURCE_HOST"):
        src.host
    monkeypatch.setenv("HEPEP_SOURCE_HOST", "source.example")
    assert src.argv("a b/c.root") == ["ssh", "-o", "BatchMode=yes", "source.example", "cat '/path/to/inputs/a b/c.root'"]
    src.host = "other.example"
    assert src.argv("x")[3] == "other.example"
    monkeypatch.setenv("HEPEP_SOURCE_ROOT", "/path/to/env")
    assert S.SshCatSource().path("x") == "/path/to/env/x"


def test_source_md5_and_fingerprint_over_its_runner(tmp_path):
    (tmp_path / "f").write_bytes(b"payload")
    calls = []

    def runner(argv, capture_output, timeout):
        calls.append(argv)
        return subprocess.run(["bash", "-c", argv[-1]], capture_output=True, timeout=timeout)

    src = S.SshCatSource("source.example", str(tmp_path), runner=runner)
    assert src.md5("f") == hashlib.md5(b"payload").hexdigest()
    fp = src.fingerprint("f")
    assert fp == {"md5": hashlib.md5(b"payload").hexdigest(), "sha256": hashlib.sha256(b"payload").hexdigest(), "size": 7}
    assert all(c[:4] == ["ssh", "-o", "BatchMode=yes", "source.example"] for c in calls)
    with pytest.raises(EndpointError, match="source: md5sum of missing on source.example failed"):
        src.md5("missing")
    with pytest.raises(EndpointError, match="artifact fingerprint failed for missing"):
        src.fingerprint("missing")


def test_wait_budget_floor_slack_and_rate(monkeypatch):
    assert S.wait_budget_s(1e6, mbps=4.0) == 1800                          # small: the floor
    assert S.wait_budget_s(8e9, mbps=4.0) == 600 + 2000                    # slack + bytes / rate
    assert S.wait_budget_s(8e9, mbps=4.0, floor_s=0, slack_s=0) == 2000
    monkeypatch.setenv("HEPEP_STREAM_MBPS", "2")
    assert S.wait_budget_s(8e9) == 600 + 4000
    monkeypatch.delenv("HEPEP_STREAM_MBPS")
    assert S.wait_budget_s(8e9) == 600 + 2000                              # default 4 MB/s
    assert S.wait_budget_s(8e9, env="MY_RATE", default=8.0) == 1800


@pytest.mark.parametrize("rate", [0, -1, float("nan"), float("inf"), "invalid", "", True, 10 ** 400, 5e-324])
def test_wait_budget_rejects_bad_rates(monkeypatch, rate):
    with pytest.raises(ValueError, match="MY_RATE"):
        S.wait_budget_s(8e9, mbps=rate, env="MY_RATE", label="mytask")
    monkeypatch.setenv("MY_RATE", str(rate))
    with pytest.raises(ValueError, match="mytask: MY_RATE"):
        S.wait_budget_s(8e9, env="MY_RATE", label="mytask")


def test_channel_slots_cap_threads(tmp_path):
    slots = S.ChannelSlots(2, tmp_path / "slots")
    now, peak, lock = [0], [0], threading.Lock()

    def hold():
        with slots:
            with lock:
                now[0] += 1
                peak[0] = max(peak[0], now[0])
            time.sleep(0.1)
            with lock:
                now[0] -= 1

    threads = [threading.Thread(target=hold) for _ in range(5)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)
    assert peak[0] == 2 and sorted(p.name for p in (tmp_path / "slots").iterdir()) == ["slot0", "slot1"]


def test_stream_file_retries_transfers_not_digests(tmp_path):
    ep = Node(tmp_path)
    (tmp_path / "f").write_bytes(b"abc")
    md5 = hashlib.md5(b"abc").hexdigest()
    ep.fail_streams = 1
    assert S.stream_file(ep, "h", "n", str(tmp_path / "out"), ["cat", str(tmp_path / "f")], md5, "f",
                         retries=1, retry_s=0.0) == md5
    ep.fail_streams = 2
    with pytest.raises(EndpointError, match="channel refused"):
        S.stream_file(ep, "h", "n", str(tmp_path / "out"), ["cat", str(tmp_path / "f")], md5, "f", retries=1, retry_s=0.0)
    with pytest.raises(S.StagingError, match="md5 mismatch for f") as e:
        S.stream_file(ep, "h", "n", str(tmp_path / "out"), ["cat", str(tmp_path / "f")], "0" * 32, "f", retries=3)
    assert isinstance(e.value, ValueError) and isinstance(e.value, EndpointError)


def test_parallel_serial_stops_pool_runs_all():
    ran = []

    def call(i):
        def f():
            ran.append(i)
            if i == 1:
                raise RuntimeError("one")
            return i
        return f

    with pytest.raises(RuntimeError):
        S.parallel([call(i) for i in range(3)])
    assert ran == [0, 1]
    ran.clear()
    with pytest.raises(RuntimeError):
        S.parallel([call(i) for i in range(3)], workers=2)
    assert sorted(ran) == [0, 1, 2]
    assert S.parallel([lambda: 1, lambda: 2], workers=1) == [1, 2]


def test_stage_dir_streams_verifies_and_refuses_changed_ready_bytes(tmp_path):
    files = entries(tmp_path, {"a.bin": b"a" * 10, "b.bin": b"b" * 20})
    ep, dest = Node(tmp_path), tmp_path / "stage"
    dest.mkdir()
    fill = lambda: S.stream_entries(ep, "h", "n", str(dest), files, streams=2)   # noqa: E731
    assert S.stage_dir(ep, "h", "n", str(dest), files, fill) == "streamed"
    assert (dest / "ready").exists() and (dest / "b.bin").read_bytes() == b"b" * 20
    ep.calls.clear()
    assert S.stage_dir(ep, "h", "n", str(dest), files, fill) == "have"          # ready: rehashed, not streamed
    assert not [c for c in ep.calls if c[0] == "stream"]
    (dest / "a.bin").write_bytes(b"changed!!!")
    with pytest.raises(EndpointError, match="digest mismatch"):      # the node-side check fails the remote command
        S.stage_dir(ep, "h", "n", str(dest), files, fill)
    assert (dest / "a.bin").read_bytes() == b"changed!!!" and not [c for c in ep.calls if c[0] == "stream"]
    with pytest.raises(S.StagingError, match="refusing overwrite"):  # a verifier answering False
        S.stage_dir(ep, "h", "n", str(dest), files, fill, verify=lambda *a: False)
    (dest / "ready").unlink()
    with pytest.raises(S.StagingError, match="streamed input cache"):
        S.stage_dir(ep, "h", "n", str(dest), files, lambda: None, verify=lambda *a: False)


def test_node_locks_serialize_one_cache(tmp_path):
    locks, inside, peak = S.NodeLocks(), [0], [0]
    key = S.node_cache_key(Node(tmp_path), "node1", "/dev/shm/cache")

    def writer():
        with locks.hold(tmp_path / "writers", key, local_key="node1"):
            inside[0] += 1
            peak[0] = max(peak[0], inside[0])
            time.sleep(0.05)
            inside[0] -= 1

    threads = [threading.Thread(target=writer) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)
    assert peak[0] == 1 and (tmp_path / "writers" / ".locks").is_dir()


class Task(S.StreamedTask):
    def __init__(self, tmp_path, ep, background):
        self.dir, self.ep, self.background, self.poll_s = tmp_path, ep, background, 0.01
        self._threads, self._lock, self.steps = {}, threading.Lock(), 0

    def stream_step(self, handle):
        self.steps += 1
        if self.ep.status(handle).state != "working":
            return "gone"
        if self.steps < 3:
            return "waiting"
        self._mark(handle, "streamed", "now")
        return "streamed"


def test_streamed_task_step_wise_and_in_background(tmp_path):
    t = Task(tmp_path, Node(tmp_path), background=False)
    t._stream("h", "h")
    assert t.steps == 1 and not t._settled("h")
    t._stream("h", "h")
    t._stream("h", "h")
    assert t._has("h", "streamed") and t.steps == 3
    t._stream("h", "h")                                    # settled: no further step
    assert t.steps == 3
    bg = Task(tmp_path / "bg", Node(tmp_path), background=True)
    (tmp_path / "bg").mkdir()
    bg._stream("j", "j")
    bg._threads["j"].join(10)
    assert bg._has("j", "streamed") and bg.steps == 3
    gone = Task(tmp_path / "gone", Node(tmp_path), background=True)
    (tmp_path / "gone").mkdir()
    gone.ep.state = "completed"
    gone._stream("k", "k")
    gone._threads["k"].join(10)
    assert gone.steps == 1 and not gone._settled("k")


def test_require_receipt(tmp_path):
    with pytest.raises(ValueError, match="mytask: 'h' staged internal inputs but wrote no cleanup record"):
        S.require_receipt(tmp_path, "h", label="mytask")
    (tmp_path / "cleanup.txt").write_text("")
    with pytest.raises(ValueError, match="has no deletion line"):
        S.require_receipt(tmp_path, "h")
    (tmp_path / "cleanup.txt").write_text("deleted\n")
    S.require_receipt(tmp_path, "h")
    (tmp_path / "cleanup.txt").write_text("t n1 deleted /dev/shm/a\nt n1 cleanup failed: node inputs /dev/shm/c\n")
    with pytest.raises(ValueError, match="did not delete them: t n1 cleanup failed: node inputs /dev/shm/c"):
        S.require_receipt(tmp_path, "h")


def job(tmp_path, wait_budget=30, sleep_s=1):
    """A job body of the node-shared cache form, with its paths under tmp_path."""
    cache, lock = tmp_path / "shm" / "cache_${USER}_key", tmp_path / "shm" / "cache_${USER}.lock"
    return ('L="$JOBTMP"; mkdir -p "$L"\n'
            + S.node_cache_shell(str(cache), str(lock), label="node inputs", subdirs=("in",))
            + S.cleanup_trap("L", first="cache_release; ")
            + "cache_hold\n" + S.cache_state_shell("STATE", "$S/in/ready")
            + S.inbox_shell(("$L", "$S", "$STATE"), comment="   # read by the controller")
            + S.wait_shell(("$L/ready", "$S/in/ready"), wait_budget, sleep_s)
            + S.wait_record_shell(extra={"budget_s": str(wait_budget), "inputs": '"$STATE"'})
            + 'echo used > "$HEPEP_OUT/result.txt"\n')


def run_job(tmp_path, body, ready=True, squeue=None, job_id=None):
    """Run a job body with bash. squeue: shell text of a fake squeue put first on PATH; job_id: SLURM_JOB_ID."""
    out, jobtmp = tmp_path / "job" / "out", tmp_path / "jobtmp"
    out.mkdir(parents=True, exist_ok=True)
    (tmp_path / "shm").mkdir(exist_ok=True)
    if ready:
        jobtmp.mkdir(exist_ok=True)
        (jobtmp / "ready").write_text("")
        user = os.environ.get("USER", "")
        (tmp_path / "shm" / f"cache_{user}_key" / "in").mkdir(parents=True, exist_ok=True)
        (tmp_path / "shm" / f"cache_{user}_key" / "in" / "ready").write_text("")
    env = {**os.environ, "HEPEP_OUT": str(out), "JOBTMP": str(jobtmp)}
    env.pop("SLURM_JOB_ID", None)
    if job_id is not None:
        env["SLURM_JOB_ID"] = str(job_id)
    if squeue is not None:
        bindir = tmp_path / "bin"
        bindir.mkdir(exist_ok=True)
        guard = ('[[ " $* " == *" -a "* && " $* " == *" -t all "* && " $* " == *" -u $(id -un) "* '
                 '&& " $* " == *" -o %A "* ]] || { echo "unexpected squeue $*" >&2; exit 2; }\n')
        (bindir / "squeue").write_text("#!/bin/bash\n" + guard + squeue)
        (bindir / "squeue").chmod(0o755)
        env["PATH"] = f"{bindir}:{env['PATH']}"
    return subprocess.run(["bash", "-c", body], env=env, capture_output=True, text=True, timeout=60), out


@pytest.mark.skipif(subprocess.run(["bash", "-c", "command -v flock"], capture_output=True).returncode != 0,
                    reason="needs flock(1)")
def test_job_fragments_announce_wait_record_and_delete(tmp_path):
    body = job(tmp_path)
    subprocess.run(["bash", "-n"], input=body, text=True, check=True)
    r, out = run_job(tmp_path, body)
    assert r.returncode == 0, r.stderr
    node, staged, cache, state = (out.parent / "inbox").read_text().split()
    assert staged == str(tmp_path / "jobtmp") and state == "have" and cache.endswith("_key")
    record = json.loads((out / "wait.json").read_text())
    assert record["budget_s"] == 30 and record["inputs"] == "have" and record["input_wait_s"] >= 0
    receipt = (out / "cleanup.txt").read_text()
    assert "deleted node inputs" in receipt and f"deleted {tmp_path / 'jobtmp'}" in receipt
    assert not (tmp_path / "jobtmp").exists() and not Path(cache).exists()     # the last holder deleted the cache


@pytest.mark.skipif(subprocess.run(["bash", "-c", "command -v flock"], capture_output=True).returncode != 0,
                    reason="needs flock(1)")
def test_job_without_inputs_stops_after_its_budget_and_still_deletes(tmp_path):
    r, out = run_job(tmp_path, job(tmp_path, wait_budget=1, sleep_s=1), ready=False)
    assert r.returncode == 3 and "no input arrived within 1 s" in r.stdout
    assert "deleted" in (out / "cleanup.txt").read_text() and not (out / "result.txt").exists()
    assert (out.parent / "inbox").read_text().split()[3] == "need"


HAS_FLOCK = subprocess.run(["bash", "-c", "command -v flock"], capture_output=True).returncode == 0


def holders_after(tmp_path, squeue, job_id=7):
    """Holders of the node cache after a job with holders 5 and 6 already there, under the fake squeue."""
    user = os.environ.get("USER", "")
    holders = tmp_path / "shm" / f"cache_{user}_key" / "holders"
    holders.mkdir(parents=True)
    for j in ("5", "6"):
        (holders / j).write_text("")
    body = job(tmp_path).replace("cache_hold\n", 'cache_hold; ls "$S/holders" > "$HEPEP_OUT/holders.txt"\n', 1)
    r, out = run_job(tmp_path, body, squeue=squeue, job_id=job_id)
    assert r.returncode == 0, r.stderr
    return (out / "holders.txt").read_text().split(), (out / "cleanup.txt").read_text()


@pytest.mark.skipif(not HAS_FLOCK, reason="needs flock(1)")
def test_hold_prunes_only_holders_a_working_squeue_does_not_list(tmp_path):
    held, receipt = holders_after(tmp_path, 'printf "5\\n7\\n"\n')
    assert held == ["5", "7"]                                 # 6 left the queue; 5 is still running
    assert "deleted node inputs" not in receipt               # 5 still holds the cache, so it is kept


@pytest.mark.skipif(not HAS_FLOCK, reason="needs flock(1)")
@pytest.mark.parametrize("squeue", ['echo "slurm_load_jobs error: Socket timed out" >&2; exit 1\n',
                                    'printf "5\\n6\\n"\n'],
                         ids=["squeue-fails", "squeue-omits-this-job"])
def test_hold_prunes_nothing_when_squeue_cannot_be_trusted(tmp_path, squeue):
    held, _ = holders_after(tmp_path, squeue)
    assert held == ["5", "6", "7"]


@pytest.mark.skipif(not HAS_FLOCK, reason="needs flock(1)")
def test_hold_refuses_a_cache_that_is_a_link_and_release_keeps_out(tmp_path):
    user = os.environ.get("USER", "")
    elsewhere = tmp_path / "elsewhere"
    (elsewhere / "holders").mkdir(parents=True)
    (elsewhere / "keep.txt").write_text("x")
    (tmp_path / "shm").mkdir()
    (tmp_path / "shm" / f"cache_{user}_key").symlink_to(elsewhere)
    r, out = run_job(tmp_path, job(tmp_path), ready=False)
    assert r.returncode == 3 and "node inputs: cannot hold" in r.stdout
    assert (elsewhere / "keep.txt").exists() and not (elsewhere / "in").exists()
    assert not (out / "inbox").exists() and not (out.parent / "inbox").exists()
    assert "node inputs" not in (out / "cleanup.txt").read_text()      # release did nothing: hold never succeeded


@pytest.mark.skipif(not HAS_FLOCK, reason="needs flock(1)")
def test_hold_refuses_a_lock_that_is_a_link(tmp_path):
    user = os.environ.get("USER", "")
    (tmp_path / "shm").mkdir()
    (tmp_path / "target.lock").write_text("")
    (tmp_path / "shm" / f"cache_{user}.lock").symlink_to(tmp_path / "target.lock")
    r, _ = run_job(tmp_path, job(tmp_path), ready=False)
    assert r.returncode == 3 and "node inputs: cannot hold" in r.stdout
    assert not (tmp_path / "shm" / f"cache_{user}_key").exists()


def test_trap_records_a_failed_deletion(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    for strict, code in ((False, 4), (True, 7)):
        (out / "cleanup.txt").unlink(missing_ok=True)
        env = {**os.environ, "HEPEP_OUT": str(out), "L": ""}           # an empty variable deletes nothing
        r = subprocess.run(["bash", "-c", S.cleanup_trap(strict=strict) + "exit 4\n"], env=env,
                           capture_output=True, text=True)
        assert r.returncode == code and "cleanup failed: " in (out / "cleanup.txt").read_text()
        with pytest.raises(ValueError, match="did not delete them"):
            S.require_receipt(out, "h")


@pytest.mark.skipif(os.geteuid() == 0, reason="root deletes a read-only directory anyway")
def test_trap_records_a_deletion_that_rm_could_not_finish(tmp_path):
    out, d = tmp_path / "out", tmp_path / "d"
    out.mkdir()
    (d / "ro").mkdir(parents=True)
    (d / "ro" / "f").write_text("x")
    (d / "ro").chmod(0o500)
    try:
        env = {**os.environ, "HEPEP_OUT": str(out), "L": str(d)}
        r = subprocess.run(["bash", "-c", S.cleanup_trap() + "exit 0\n"], env=env, capture_output=True, text=True)
        assert r.returncode == 0 and f"cleanup failed: {d}" in (out / "cleanup.txt").read_text()
    finally:
        (d / "ro").chmod(0o700)


@pytest.mark.skipif(not HAS_FLOCK, reason="needs flock(1)")
def test_set_e_and_set_u_do_not_cut_the_trap_short(tmp_path):
    body = "set -eu\n" + job(tmp_path)
    user = os.environ.get("USER", "")
    holders = tmp_path / "shm" / f"cache_{user}_key" / "holders"
    holders.mkdir(parents=True)
    (holders / "5").write_text("")                          # another job still holds the cache: release returns early
    r, out = run_job(tmp_path, body, squeue='printf "5\\n7\\n"\n', job_id=7)
    assert r.returncode == 0, r.stderr
    assert f"deleted {tmp_path / 'jobtmp'}" in (out / "cleanup.txt").read_text() and not (tmp_path / "jobtmp").exists()
    env = {**os.environ, "HEPEP_OUT": str(out)}
    env.pop("L", None)
    r = subprocess.run(["bash", "-c", "set -u\n" + S.cleanup_trap() + "exit 0\n"], env=env, capture_output=True,
                       text=True)
    assert "cleanup failed: " in (out / "cleanup.txt").read_text().splitlines()[-1]


def test_strict_trap_keeps_exit_code_and_refuses_a_false_receipt(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    env = {**os.environ, "HEPEP_OUT": str(out), "L": str(tmp_path / "d")}
    body = 'mkdir -p "$L"\n' + S.cleanup_trap(strict=True) + "exit 4\n"
    r = subprocess.run(["bash", "-c", body], env=env, capture_output=True, text=True)
    assert r.returncode == 4 and "deleted" in (out / "cleanup.txt").read_text() and not (tmp_path / "d").exists()


def test_fragment_text():
    assert S.cleanup_trap("L", "X_OUT", first="rel; ") == (
        "trap 'rel; if [ -n \"${L-}\" ] && rm -rf -- \"${L-}\" && [ ! -e \"${L-}\" ]; "
        "then echo \"$(date -Is) $(hostname) deleted ${L-}\" >> \"$X_OUT/cleanup.txt\"; "
        "else echo \"$(date -Is) $(hostname) cleanup failed: ${L-}\" >> \"$X_OUT/cleanup.txt\"; fi' EXIT\n")
    assert S.cleanup_trap("L", strict=True).endswith('rc=7; fi; exit "$rc"\' EXIT\n')
    assert S.inbox_shell(("$L",), "X_OUT") == 'echo "$(hostname) $L" > "$(dirname "$X_OUT")/inbox"\n'
    assert S.wait_record_shell("X_OUT") == 'echo "{\\"input_wait_s\\": $((SECONDS-tw))}" > "$X_OUT/wait.json"\n'
    assert S.wait_shell(("$L/ready",), "@w@").splitlines()[1] == (
        '[ -f "$L/ready" ] || { echo "no input arrived within @w@ s"; exit 3; }')
    assert 'mkdir -p "$S/holders" "$S/in"' in S.node_cache_shell("/dev/shm/c", "/dev/shm/c.lock", subdirs=("in",))
    for text in (S.cleanup_trap(), S.cleanup_trap(strict=True), S.node_cache_shell("/dev/shm/c", "/dev/shm/c.lock")):
        subprocess.run(["bash", "-n"], input=text, text=True, check=True)
