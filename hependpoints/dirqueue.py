"""A directory queue that lets many short jobs share one resident worker (for example one GPU pass for many points).

Each client job writes its request and waits; a worker claims requests in batches, runs them together and writes each
request's outputs. Everything is plain files on a filesystem both sides see, with atomic renames, so a second worker
loses a claim race harmlessly. Each serving worker holds an exclusive lock on ``Q/workers/<worker>.lock`` for its
lifetime and records itself in its claims, so a starting worker returns to the queue only the claims of workers that
are gone (their lock is free), never those of a live one.

Layout under the queue directory Q:

    Q/req/<id>.json     waiting requests
    Q/run/<id>.json     claimed by a worker (its "worker" field names the claimer)
    Q/done/<id>/        request.json and the outputs (the last output is the completion marker), or error.txt
    Q/work/             scratch for the worker
    Q/workers/          one lock file per serving worker
    Q/STOP              the worker stops taking requests

The experiment supplies the batch runner (``run_batch(queue, requests) -> seconds``), which calls :func:`finish` once
per request; a request it leaves unfinished, or all of a batch when it raises, gets an error. Standard library only
(POSIX: the worker lock is ``fcntl.flock``, which also works across hosts on NFS; the liveness probe takes a
shared lock, so it needs only read access to the lock file).
"""
from __future__ import annotations

import errno
import fcntl
import json
import os
import re
import shutil
import socket
import time
import uuid
from pathlib import Path
from typing import Callable, Iterable, List, Mapping, Optional, Sequence, Tuple

POLL_S = 5.0
OUTPUTS = ("point.json", "metrics.json")     # default outputs; the last one is written last and marks completion
CLAIM_GRACE_S = 30.0    # a claim without a "worker" field this young may be one being recorded right now
WORKER_ID = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]*")


def write_atomic(path, text: str) -> None:
    path = Path(path)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def _job_id(job_env: Sequence[str]) -> str:
    for name in job_env:
        if os.environ.get(name):
            return os.environ[name]
    return ""


def submit_and_wait(queue, request: Mapping, out, wait_s: Optional[float] = None, poll_s: float = POLL_S, *,
                    outputs: Sequence[str] = OUTPUTS, label: str = "dirqueue",
                    job_env: Sequence[str] = ("SLURM_JOB_ID",)):
    """Queue one request and wait for its result: copies ``outputs`` to ``out`` and returns the last one parsed as JSON.

    The request gets ``id``, ``submitted`` (time), ``client`` (host) and ``job`` (the first set variable of
    ``job_env``) and is also written to ``out/queue_request.json``. Raises RuntimeError with the worker's error text,
    or TimeoutError after ``wait_s`` seconds."""
    q, out = Path(queue), Path(out)
    for sub in ("req", "run", "done"):
        (q / sub).mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    rid = f"{time.strftime('%Y%m%dT%H%M%S')}_{uuid.uuid4().hex[:12]}"
    req = dict(request, id=rid, submitted=time.time(), client=socket.gethostname(), job=_job_id(job_env))
    write_atomic(q / "req" / f"{rid}.json", json.dumps(req, indent=1))
    (out / "queue_request.json").write_text(json.dumps(req, indent=1))
    done, t0 = q / "done" / rid, time.time()
    while True:
        if (done / "error.txt").exists():
            raise RuntimeError(f"{label} worker: {(done / 'error.txt').read_text()[:2000]}")
        if all((done / name).exists() for name in outputs):
            for name in outputs:
                shutil.copyfile(done / name, out / name)
            return json.loads((out / outputs[-1]).read_text())
        if wait_s is not None and time.time() - t0 > wait_s:
            raise TimeoutError(f"{label}: no result for {rid} after {wait_s:.0f} s")
        time.sleep(poll_s)


def pending(queue) -> List[Tuple[Path, dict]]:
    """Waiting requests, oldest first: [(path, request)]."""
    out = []
    for p in sorted(Path(queue, "req").glob("*.json")):
        try:
            out.append((p, json.loads(p.read_text())))
        except (OSError, ValueError):
            continue                      # being written (atomic rename makes this rare) or removed
    return sorted(out, key=lambda x: x[1].get("submitted", 0.0))


def take(queue, batch: int, gather_s: float, now: Optional[float] = None, worker: Optional[str] = None) -> List[dict]:
    """Claim up to ``batch`` requests (moved req -> run) once the batch is full or the oldest has waited
    ``gather_s``. Returns the claimed requests (possibly empty); a request's ``id`` is its file name (stem), so it
    always names a directory directly below done/. With ``worker`` (the id of a worker holding its lock, as
    :func:`serve` does) the claim records the claimer in a "worker" field."""
    now = time.time() if now is None else now
    p = pending(queue)
    if not p or (len(p) < batch and now - p[0][1].get("submitted", now) < gather_s):
        return []
    claimed = []
    for path, req in p[:batch]:
        dst = Path(queue, "run", path.name)
        try:
            os.replace(path, dst)         # a second worker loses the race harmlessly
        except FileNotFoundError:
            continue
        req = dict(req, id=path.stem)
        if worker is not None:
            write_atomic(dst, json.dumps(dict(req, worker=worker), indent=1))
        claimed.append(req)
    return claimed


def worker_lock_path(queue, worker: str) -> Path:
    return Path(queue, "workers", f"{worker}.lock")


def lock_worker(queue, worker: str):
    """The open, exclusively locked lock file of ``worker`` (held while it serves), or None when it is held."""
    if not WORKER_ID.fullmatch(worker):
        raise ValueError(f"dirqueue: bad worker id {worker!r}")
    path = worker_lock_path(queue, worker)
    path.parent.mkdir(parents=True, exist_ok=True)
    fh = open(path, "a+")
    try:
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        fh.close()
        return None
    return fh


def worker_alive(queue, worker) -> bool:
    """True while the worker named ``worker`` holds its lock (a dead process releases it)."""
    if not isinstance(worker, str) or not WORKER_ID.fullmatch(worker):
        return False
    path = worker_lock_path(queue, worker)
    try:
        fh = open(path, "r")
    except OSError:
        return False                      # never locked here, or removed by its worker on exit
    try:
        # A shared probe: it conflicts with the worker's exclusive lock and, unlike LOCK_EX, needs no write access,
        # which NFS (flock emulated by fcntl byte-range locks) requires of an exclusive lock.
        fcntl.flock(fh, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except OSError as e:
        if e.errno in (errno.EWOULDBLOCK, errno.EAGAIN, errno.EACCES):
            return True
        raise
    finally:
        fh.close()                        # closing releases a lock taken just now
    return False


def requeue_orphans(queue, marker: str = OUTPUTS[-1], *, claim_grace_s: float = CLAIM_GRACE_S,
                    now: Optional[float] = None) -> int:
    """Requests whose worker is gone, back to req/: claims in run/ without a completion ``marker`` in done/ whose
    recorded worker no longer holds its lock. A claim without a "worker" field (taken without one, or by an older
    version) counts as orphaned once it is ``claim_grace_s`` old, so a claim whose worker is recording itself right
    now is left alone. A requeued claim loses its "worker" field, so its next claim gets the same grace. A claim whose
    request already finished (``marker`` or error.txt in done/) is only released. Returns the number requeued."""
    now = time.time() if now is None else now
    n = 0
    for p in Path(queue, "run").glob("*.json"):
        done = Path(queue, "done", p.stem)
        if (done / marker).exists() or (done / "error.txt").exists():
            p.unlink(missing_ok=True)     # finished (result or error); its worker died before releasing the claim
            continue
        try:
            claim = json.loads(p.read_text())
            changed = os.stat(p).st_ctime
        except (OSError, ValueError):
            continue                      # released or rewritten meanwhile
        worker = claim.get("worker") if isinstance(claim, dict) else None
        if worker is not None:
            if worker_alive(queue, worker):
                continue
        elif now - changed < claim_grace_s:
            continue
        # Take the claim under a private name (atomic; another requeuer loses the race), drop the dead worker's id
        # so the next claim of this request gets the grace period, then put it back in req/.
        mine = p.with_name(f".{p.name}.requeue.{os.getpid()}.{uuid.uuid4().hex[:8]}")
        try:
            os.replace(p, mine)
        except FileNotFoundError:
            continue
        if isinstance(claim, dict) and "worker" in claim:
            claim.pop("worker")
            mine.write_text(json.dumps(claim, indent=1))
        os.replace(mine, Path(queue, "req", p.name))
        n += 1
    return n


def finish(queue, req: Mapping, outputs: Optional[Iterable[Tuple[str, object]]] = None, error: Optional[str] = None):
    """Write one request's result: ``error`` text, or ``outputs`` [(name, JSON value)] in order (the client waits
    for the last one), then release its claim."""
    d = Path(queue, "done", req["id"])
    d.mkdir(parents=True, exist_ok=True)
    (d / "request.json").write_text(json.dumps(req, indent=1))
    if error is not None:
        write_atomic(d / "error.txt", error)
    else:
        for name, value in outputs or ():
            write_atomic(d / name, json.dumps(value, indent=1))
    run = Path(queue, "run", f"{req['id']}.json")
    run.unlink(missing_ok=True)           # requeue_orphans may release a finished claim first


def check_pinned(req: Mapping, have: Mapping[str, str], key: str = "data_sha256") -> Optional[str]:
    """None, or why the request's pinned input digests (``req[key]``: {name: sha256}) differ from the worker's."""
    want = req.get(key) or {}
    bad = sorted(k for k, v in want.items() if have.get(k) != v)
    return None if not bad else f"data sha256 differs for {', '.join(bad)} (worker: " + \
        ", ".join(f"{k}={have.get(k, 'missing')[:12]}" for k in bad) + ")"


def _unfinished(queue, reqs, marker) -> List[dict]:
    done = Path(queue, "done")
    return [r for r in reqs if not ((done / r["id"] / marker).exists() or (done / r["id"] / "error.txt").exists())]


def serve(queue, run_batch: Callable[[Path, List[dict]], float], *, batch: int = 10, gather_s: float = 90.0,
          idle_s: float = 900.0, wall_s: Optional[float] = None, poll_s: float = POLL_S, marker: str = OUTPUTS[-1],
          log: Callable[[str], None] = print, worker_id: Optional[str] = None) -> int:
    """Serve the queue until STOP, ``idle_s`` without requests, or (with ``wall_s``) no time left for another batch
    (1.5 x the slowest batch plus a minute). ``run_batch(queue, requests)`` returns its seconds; a request it did not
    finish gets the error "worker did not finish the request", and when it raises, every unfinished request of the
    batch gets the exception as its error before it propagates. The worker holds ``Q/workers/<worker_id>.lock``
    (default ``<host>-<pid>-<random>``) while it serves. Returns the number of requests served."""
    q = Path(queue)
    for sub in ("req", "run", "done", "work", "workers"):
        (q / sub).mkdir(parents=True, exist_ok=True)
    default = f"{socket.gethostname()}-{os.getpid()}-{uuid.uuid4().hex[:8]}"
    worker = worker_id or re.sub(r"[^A-Za-z0-9_.-]", "_", default)
    lock = lock_worker(q, worker)
    if lock is None:
        raise RuntimeError(f"dirqueue: worker {worker!r} is already serving {q}")
    try:
        n = requeue_orphans(q, marker)
        if n:
            log(f"requeued {n} orphaned request(s)")
        t0, last, slowest, served = time.time(), time.time(), 0.0, 0
        while not (q / "STOP").exists():
            if wall_s is not None and time.time() - t0 + 1.5 * slowest + 60 > wall_s:
                log(f"wall guard: {time.time() - t0:.0f} s used, slowest batch {slowest:.0f} s")
                break
            reqs = take(q, batch, gather_s, worker=worker)
            if not reqs:
                if time.time() - last > idle_s:
                    log(f"idle {idle_s:.0f} s: done")
                    break
                time.sleep(poll_s)
                continue
            try:
                dt = run_batch(q, reqs)
            except Exception as exc:              # an interrupt leaves the claims to requeue
                for req in _unfinished(q, reqs, marker):
                    finish(q, req, error=f"worker error: {type(exc).__name__}: {exc}")
                raise
            for req in _unfinished(q, reqs, marker):
                finish(q, req, error="worker did not finish the request")
            slowest, last, served = max(slowest, dt), time.time(), served + len(reqs)
            log(json.dumps(dict(batch=len(reqs), seconds=round(dt, 1), served=served)))
        return served
    finally:
        try:
            worker_lock_path(q, worker).unlink()
        except OSError:
            pass
        lock.close()
