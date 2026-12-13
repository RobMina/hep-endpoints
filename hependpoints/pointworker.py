"""A detached worker per point: submits a point's jobs, keeps them polled, fetches their outputs, writes a heartbeat.

A point is a named group of jobs (for example the jobs of one design point that an agent tool submitted). Some
backends need a live process while a job runs (one that streams inputs into the job on every status call, say), so a
point must not depend on the caller staying connected. A tool server therefore starts one worker per point in its
own session, and the worker does everything that needs that process:

  1. ``backend.submit`` of every job (idempotent per handle: a restarted worker gets the same jobs back);
  2. ``backend.status`` of every job still running, every ``poll_s`` seconds;
  3. ``backend.results`` of every job that completes, so its outputs are local without a client;
  4. a heartbeat file (``<root>/mcp_workers/<name>.json``) after each round, which the server reads instead of
     polling the backend itself.

It holds ``<root>/mcp_workers/<name>.lock`` (flock) for its lifetime, so there is at most one worker per point; a
second one exits after a short retry (a worker that is just ending releases the lock). It ends when every job is
terminal and fetched, or after ``max_hours``. A backend error in one round is recorded in the heartbeat (``error``,
``failed_rounds``) and the worker carries on; ``max_errors`` failed rounds in a row end it with phase ``error``.

The backend (:class:`PointBackend`) is the caller's: its ``root`` directory, the point records (``load_point``) and
the job calls. A point record is ``{"jobs": [{"handle", "task", "params", "dtype"?}, ...], "files": [...]}``.
The heartbeat holds ``name, pid, host, started, starts, phase, error, beat`` and per job ``task``, ``dtype``,
``job_id``, ``state``, ``message``, ``fetched`` / ``results_error`` and whatever ``backend.stream_state`` returns.
Phases: ``submitting``, ``tracking``, ``done``, ``expired``, ``error``, ``stopped`` (a polite SIGTERM).

Command line: :func:`main` builds one for the caller's module (``python -m <module> --state-dir DIR --point NAME``);
the poll interval and the lifetime default to ``$HEPEP_WORKER_POLL_S`` (30) and ``$HEPEP_WORKER_MAX_H`` (48), or the
caller's own variable names.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import signal
import socket
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Protocol

TERMINAL = ("completed", "failed", "cancelled")
WORKERS = "mcp_workers"   # subdirectory of the backend root holding heartbeats, locks and logs
POLL_VAR, MAX_HOURS_VAR = "HEPEP_WORKER_POLL_S", "HEPEP_WORKER_MAX_H"


class PointBackend(Protocol):
    root: Path

    def load_point(self, name: str) -> Optional[Dict[str, Any]]: ...

    def submit(self, handle: str, params: Dict[str, Any], files: List[Dict[str, Any]]) -> Any: ...

    def job_record(self, handle: str) -> Dict[str, Any]: ...

    def status(self, handle: str) -> Dict[str, Any]: ...

    def stream_state(self, task: str, handle: str) -> Dict[str, Any]: ...

    def results(self, handle: str) -> Any: ...


POINT_NAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]*")   # one path component: no "/", no leading "."


def check_name(name: str) -> str:
    """``name`` if it is a valid point name (it becomes a file name), else ValueError."""
    if not isinstance(name, str) or not POINT_NAME.fullmatch(name):
        raise ValueError(f"pointworker: bad point name {name!r}")
    return name


def heartbeat_path(root: Path, name: str, subdir: str = WORKERS) -> Path:
    return Path(root) / subdir / f"{check_name(name)}.json"


def lock_path(root: Path, name: str, subdir: str = WORKERS) -> Path:
    return Path(root) / subdir / f"{check_name(name)}.lock"


def write_json(path: Path, data: Dict[str, Any]) -> None:
    """Replace a JSON file atomically (indent 1, sorted keys; non-JSON values as str)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(data, indent=1, sort_keys=True, default=str))
    tmp.replace(path)


def try_lock(root: Path, name: str, subdir: str = WORKERS):
    """An open, exclusively locked file object, or None when another process holds the point's lock."""
    p = lock_path(root, name, subdir)
    p.parent.mkdir(parents=True, exist_ok=True)
    fh = open(p, "a+")
    try:
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        fh.close()
        return None
    return fh


def read_heartbeat(root: Path, name: str, subdir: str = WORKERS) -> Dict[str, Any]:
    """The point's heartbeat, {} when there is none (or it is unreadable)."""
    try:
        return json.loads(heartbeat_path(root, name, subdir).read_text())
    except (OSError, ValueError):
        return {}


def alive(root: Path, name: str, subdir: str = WORKERS) -> bool:
    """True while a worker holds the point's lock (a dead process releases it)."""
    fh = try_lock(root, name, subdir)
    if fh is None:
        return True
    fh.close()
    return False


def done(job: Dict[str, Any]) -> bool:
    """A job the worker no longer needs to watch: terminal, and fetched (or its fetch failed) when completed."""
    if job.get("state") not in TERMINAL:
        return False
    return job["state"] != "completed" or job.get("fetched") or bool(job.get("results_error"))


def run(name: str, backend: PointBackend, poll_s: float = 30.0, max_hours: float = 48.0, once: bool = False,
        handle_sigterm: bool = False, subdir: str = WORKERS, *, max_errors: int = 3, lock_attempts: int = 5,
        lock_wait_s: float = 0.2) -> int:
    """Run the worker of point ``name``. Returns an exit code: 0 done (or another worker holds the point, or
    ``once``), 1 error (``max_errors`` failed rounds in a row; recorded in the heartbeat), 2 no such point, 3 expired
    after ``max_hours``. ``handle_sigterm``: record a polite stop in the heartbeat (the worker process; not for
    in-process callers). The point's lock is tried ``lock_attempts`` times ``lock_wait_s`` apart."""
    root = backend.root
    lock = try_lock(root, name, subdir)
    for _ in range(lock_attempts - 1):
        if lock is not None:
            break
        time.sleep(lock_wait_s)                      # a worker that is just ending may still hold it
        lock = try_lock(root, name, subdir)
    if lock is None:
        return 0                                     # another worker has the point
    try:
        return _run(name, backend, root, poll_s, max_hours, once, handle_sigterm, subdir, max_errors)
    finally:
        lock.close()


def _run(name, backend, root, poll_s, max_hours, once, handle_sigterm, subdir, max_errors) -> int:
    record = backend.load_point(name)
    if record is None:
        return 2
    old = read_heartbeat(root, name, subdir)          # {} when missing or unreadable
    old = old if isinstance(old, dict) else {}
    old_jobs = old.get("jobs") if isinstance(old.get("jobs"), dict) else {}
    starts = old.get("starts") if isinstance(old.get("starts"), int) else 0
    hb_file = heartbeat_path(root, name, subdir)
    hb = {"name": name, "pid": os.getpid(), "host": socket.gethostname(), "started": time.time(),
          "starts": starts + 1, "phase": "submitting", "error": None,
          "jobs": {j["handle"]: dict(old_jobs.get(j["handle"]) if isinstance(old_jobs.get(j["handle"]), dict) else {},
                                     dtype=j.get("dtype"), task=j["task"])
                   for j in record["jobs"]}}

    def beat(phase=None):
        if phase:
            hb["phase"] = phase
        hb["beat"] = time.time()
        write_json(hb_file, hb)

    def stop(signum, frame):                          # a polite stop: say so, the server may respawn
        beat("stopped")
        sys.exit(0)

    if handle_sigterm:
        signal.signal(signal.SIGTERM, stop)
    beat()
    files = record.get("files") or []
    deadline, failed = None, 0
    while True:
        try:
            if deadline is None:                      # submit (again, after a failed round: idempotent per handle)
                for j in record["jobs"]:
                    backend.submit(j["handle"], j["params"], files)
                    hb["jobs"][j["handle"]]["job_id"] = backend.job_record(j["handle"]).get("job_id")
                deadline = time.time() + 3600 * max_hours
                beat("tracking")
            for j in record["jobs"]:
                h, job = j["handle"], hb["jobs"][j["handle"]]
                if done(job):
                    continue
                s = backend.status(h)                 # keeps a backend's per-poll work (input streaming) going
                job.update(state=s.get("state"), message=s.get("message", ""),
                           job_id=job.get("job_id") or backend.job_record(h).get("job_id"),
                           **backend.stream_state(j["task"], h))
                if job["state"] == "completed" and not job.get("fetched"):
                    try:
                        backend.results(h)
                        job["fetched"] = True
                    except Exception as exc:          # recorded; the server may retry the fetch itself
                        job["results_error"] = f"{type(exc).__name__}: {exc}"[:300]
        except Exception as exc:                      # a transient backend error: record it, try the next round
            failed += 1
            hb["error"] = f"{type(exc).__name__}: {exc}"[:500]
            hb["failed_rounds"] = failed
            traceback.print_exc()
            if failed >= max_errors:
                beat("error")
                return 1
        else:
            if failed:
                failed, hb["error"] = 0, None
                hb.pop("failed_rounds", None)
            if all(done(job) for job in hb["jobs"].values()):
                beat("done")
                return 0
        if deadline is not None and time.time() > deadline:
            beat("expired")
            return 3
        beat()
        if once:
            return 0
        time.sleep(poll_s)


def main(argv: Optional[list], make_backend: Callable[[str], PointBackend], prog: str = "python -m <module>",
         description: str = "Run the detached worker of one point.", poll_var: str = POLL_VAR,
         max_hours_var: str = MAX_HOURS_VAR, subdir: str = WORKERS, max_errors: int = 3) -> int:
    """The worker command line: ``--state-dir DIR --point NAME [--poll-s S] [--max-hours H]``.
    ``make_backend(state_dir)`` builds the caller's backend; ``poll_var`` / ``max_hours_var`` name the variables
    holding the defaults (30 s, 48 h); ``max_errors`` is passed to :func:`run` (1: the first backend error ends
    the point)."""
    p = argparse.ArgumentParser(prog=prog, description=description)
    p.add_argument("--state-dir", required=True)
    p.add_argument("--point", required=True)
    p.add_argument("--poll-s", type=float, default=float(os.environ.get(poll_var, "30")))
    p.add_argument("--max-hours", type=float, default=float(os.environ.get(max_hours_var, "48")))
    a = p.parse_args(argv)
    return run(a.point, make_backend(a.state_dir), a.poll_s, a.max_hours, handle_sigterm=True, subdir=subdir,
               max_errors=max_errors)
