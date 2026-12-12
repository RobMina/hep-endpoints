"""The detached point worker against an in-memory backend: submit once, poll until terminal, fetch, heartbeat, lock,
errors, expiry; and a real worker process started from its command line."""
import json
import os
import subprocess
import sys
import textwrap
import threading
from pathlib import Path

import pytest

from hependpoints import pointworker as W


class Backend:
    """Jobs complete after `rounds` status calls; handles in `fail` fail, in `bad_results` fail their fetch."""

    def __init__(self, root, points, rounds=2, fail=(), bad_results=(), submit_error=None, status_errors=0):
        self.root, self.points, self.rounds = Path(root), points, rounds
        self.fail, self.bad_results, self.submit_error = set(fail), set(bad_results), submit_error
        self.submits, self.polls, self.fetched = [], {}, []
        self.status_errors, self.submit_calls = status_errors, 0

    def load_point(self, name):
        return self.points.get(name)

    def submit(self, handle, params, files):
        self.submit_calls += 1
        if self.submit_error:
            raise RuntimeError(self.submit_error)
        self.submits.append((handle, params, files))

    def job_record(self, handle):
        return {"job_id": f"id-{handle}"} if any(h == handle for h, _, _ in self.submits) else {}

    def status(self, handle):
        if self.status_errors:
            self.status_errors -= 1
            raise ConnectionError("backend unreachable")
        n = self.polls[handle] = self.polls.get(handle, 0) + 1
        if n < self.rounds:
            return {"state": "working", "message": "queued"}
        return {"state": "failed" if handle in self.fail else "completed", "message": f"after {n}"}

    def stream_state(self, task, handle):
        return {"inputs_streamed": task == "streamed"}

    def results(self, handle):
        if handle in self.bad_results:
            raise OSError("copy failed")
        self.fetched.append(handle)


def point(*handles, task="plain"):
    return {"jobs": [{"handle": h, "task": task, "params": {"n": i}, "dtype": "float32"} for i, h in enumerate(handles)],
            "files": [{"name": "f"}]}


def test_runs_a_point_to_done(tmp_path):
    be = Backend(tmp_path, {"p": point("p.a", "p.b", task="streamed")}, rounds=3)
    assert W.run("p", be, poll_s=0) == 0
    hb = W.read_heartbeat(tmp_path, "p")
    assert hb["phase"] == "done" and hb["starts"] == 1 and hb["pid"] == os.getpid() and hb["error"] is None
    assert sorted(hb["jobs"]) == ["p.a", "p.b"]
    a = hb["jobs"]["p.a"]
    assert a == {"dtype": "float32", "task": "streamed", "job_id": "id-p.a", "state": "completed", "message": "after 3",
                 "inputs_streamed": True, "fetched": True}
    assert [s[0] for s in be.submits] == ["p.a", "p.b"] and be.submits[0][2] == [{"name": "f"}]
    assert be.polls == {"p.a": 3, "p.b": 3} and sorted(be.fetched) == ["p.a", "p.b"]
    assert not W.alive(tmp_path, "p")
    text = W.heartbeat_path(tmp_path, "p").read_text()
    assert text == json.dumps(hb, indent=1, sort_keys=True)          # the stored layout


def test_restart_counts_starts_and_skips_done_jobs(tmp_path):
    be = Backend(tmp_path, {"p": point("p.a")}, rounds=1)
    assert W.run("p", be, poll_s=0) == 0
    be2 = Backend(tmp_path, {"p": point("p.a")}, rounds=1)
    assert W.run("p", be2, poll_s=0) == 0
    hb = W.read_heartbeat(tmp_path, "p")
    assert hb["starts"] == 2 and be2.polls == {} and be2.submits      # resubmitted (idempotent), not polled again


def test_failed_job_and_failed_fetch_end_the_point(tmp_path):
    be = Backend(tmp_path, {"p": point("p.a", "p.b")}, rounds=1, fail=["p.a"], bad_results=["p.b"])
    assert W.run("p", be, poll_s=0) == 0
    jobs = W.read_heartbeat(tmp_path, "p")["jobs"]
    assert jobs["p.a"]["state"] == "failed" and "fetched" not in jobs["p.a"]
    assert jobs["p.b"]["results_error"] == "OSError: copy failed" and "fetched" not in jobs["p.b"]


def test_one_worker_per_point(tmp_path):
    be = Backend(tmp_path, {"p": point("p.a")})
    held = W.try_lock(tmp_path, "p")
    assert held is not None and W.alive(tmp_path, "p")
    assert W.run("p", be, once=True, lock_wait_s=0.01) == 0
    assert W.read_heartbeat(tmp_path, "p") == {} and not be.submits
    held.close()
    assert not W.alive(tmp_path, "p")


def test_a_lock_released_meanwhile_is_taken(tmp_path):
    be = Backend(tmp_path, {"p": point("p.a")}, rounds=1)
    held = W.try_lock(tmp_path, "p")
    threading.Timer(0.3, held.close).start()                           # an ending worker lets go
    assert W.run("p", be, poll_s=0, lock_attempts=50, lock_wait_s=0.05) == 0
    assert be.submits and W.read_heartbeat(tmp_path, "p")["phase"] == "done"


def test_once_and_unknown_point(tmp_path):
    be = Backend(tmp_path, {"p": point("p.a")}, rounds=5)
    assert W.run("p", be, once=True) == 0
    assert W.read_heartbeat(tmp_path, "p")["phase"] == "tracking"
    assert W.run("nope", be) == 2


def test_submit_error_is_recorded(tmp_path, capsys):
    be = Backend(tmp_path, {"p": point("p.a")}, submit_error="seed 13 refused")
    assert W.run("p", be, poll_s=0) == 1
    hb = W.read_heartbeat(tmp_path, "p")
    assert hb["phase"] == "error" and hb["error"] == "RuntimeError: seed 13 refused" and hb["failed_rounds"] == 3
    assert be.submit_calls == 3                                         # max_errors rounds, then it gives up
    assert "seed 13 refused" in capsys.readouterr().err


def test_the_command_line_passes_max_errors(tmp_path, monkeypatch):
    import signal
    monkeypatch.setattr(signal, "signal", lambda *a: None)              # main installs a SIGTERM handler
    be = Backend(tmp_path, {"p": point("p.a")}, submit_error="seed 13 refused")
    argv = ["--state-dir", str(tmp_path), "--point", "p", "--poll-s", "0"]
    assert W.main(argv, lambda d: be, max_errors=1) == 1 and be.submit_calls == 1


def test_transient_backend_errors_are_survived(tmp_path):
    be = Backend(tmp_path, {"p": point("p.a")}, rounds=1, status_errors=2)
    assert W.run("p", be, poll_s=0) == 0
    hb = W.read_heartbeat(tmp_path, "p")
    assert hb["phase"] == "done" and hb["error"] is None and "failed_rounds" not in hb
    assert hb["jobs"]["p.a"]["fetched"] is True
    be = Backend(tmp_path, {"q": point("q.a")}, rounds=1, status_errors=1)
    assert W.run("q", be, once=True) == 0                              # the error is in the heartbeat meanwhile
    hb = W.read_heartbeat(tmp_path, "q")
    assert hb["phase"] == "tracking" and hb["error"] == "ConnectionError: backend unreachable"
    assert hb["failed_rounds"] == 1
    be = Backend(tmp_path, {"r": point("r.a")}, rounds=1, status_errors=5)
    assert W.run("r", be, poll_s=0, max_errors=2) == 1
    assert W.read_heartbeat(tmp_path, "r")["phase"] == "error"


def test_an_unreadable_heartbeat_is_a_fresh_start(tmp_path):
    W.heartbeat_path(tmp_path, "p").parent.mkdir(parents=True)
    W.heartbeat_path(tmp_path, "p").write_text("{not json")
    be = Backend(tmp_path, {"p": point("p.a")}, rounds=1)
    assert W.run("p", be, poll_s=0) == 0
    assert W.read_heartbeat(tmp_path, "p")["starts"] == 1


def test_expires(tmp_path):
    be = Backend(tmp_path, {"p": point("p.a")}, rounds=10 ** 6)
    assert W.run("p", be, poll_s=0, max_hours=-1) == 3
    assert W.read_heartbeat(tmp_path, "p")["phase"] == "expired"


def test_subdir_and_paths(tmp_path):
    assert W.heartbeat_path(tmp_path, "x") == tmp_path / "mcp_workers" / "x.json"
    assert W.lock_path(tmp_path, "x", "w") == tmp_path / "w" / "x.lock"
    be = Backend(tmp_path, {"p": point("p.a")}, rounds=1)
    assert W.run("p", be, poll_s=0, subdir="w") == 0
    assert W.read_heartbeat(tmp_path, "p", "w")["phase"] == "done" and W.read_heartbeat(tmp_path, "p") == {}


def test_a_point_name_is_one_path_component(tmp_path):
    for bad in ("../x", "a/b", ".hidden", "", "x\n"):
        with pytest.raises(ValueError, match="bad point name"):
            W.lock_path(tmp_path, bad)
        with pytest.raises(ValueError, match="bad point name"):
            W.run(bad, Backend(tmp_path, {}, rounds=1), poll_s=0)
    assert not (tmp_path / "mcp_workers").exists() and not list(tmp_path.parent.glob("x.lock"))
    assert W.read_heartbeat(tmp_path, "../x") == {}


def test_worker_process_from_its_command_line(tmp_path):
    """main() with the caller's backend factory, poll and lifetime variables, run as a real process. The job never
    ends, so the worker stops only by the caller's lifetime (MY_H; the default is 48 h), and its status calls are the
    caller's poll interval apart (MY_POLL; the default is 30 s)."""
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "myworker.py").write_text(textwrap.dedent("""
        import json, sys, time
        from pathlib import Path
        from hependpoints import pointworker

        class B:
            def __init__(self, root):
                self.root = Path(root)
            def load_point(self, name):
                return {"jobs": [{"handle": name + ".j", "task": "t", "params": {}}]}
            def submit(self, h, p, f):
                pass
            def job_record(self, h):
                return {"job_id": "7"}
            def status(self, h):
                with open(self.root / "polls.txt", "a") as f:
                    f.write(f"{time.time()}\\n")
                return {"state": "working"}
            def stream_state(self, t, h):
                return {}
            def results(self, h):
                pass

        if __name__ == "__main__":
            sys.exit(pointworker.main(None, B, prog="python -m myworker", poll_var="MY_POLL", max_hours_var="MY_H"))
        """))
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(tmp_path / "pkg"), str(Path(W.__file__).parents[1])]),
               MY_POLL="0.25", MY_H=str(1.5 / 3600))                   # 1.5 s
    r = subprocess.run([sys.executable, "-m", "myworker", "--state-dir", str(tmp_path / "st"), "--point", "q"],
                       env=env, capture_output=True, text=True, timeout=60)
    assert r.returncode == 3, r.stderr                                  # expired: MY_H took effect
    hb = W.read_heartbeat(tmp_path / "st", "q")
    assert hb["phase"] == "expired" and hb["jobs"]["q.j"] == {"dtype": None, "task": "t", "job_id": "7",
                                                             "state": "working", "message": ""}
    assert hb["pid"] != os.getpid()
    polls = [float(x) for x in (tmp_path / "st" / "polls.txt").read_text().split()]
    gaps = [b - a for a, b in zip(polls, polls[1:])]
    assert len(polls) >= 3 and all(0.2 <= g < 5 for g in gaps), gaps   # MY_POLL took effect
