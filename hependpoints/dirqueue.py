"""A directory queue that lets many short jobs share one resident worker (for example one GPU pass for many points).

Each client job writes its request and waits; a worker claims requests in batches, runs them together and writes each
request's outputs. Everything is plain files on a filesystem both sides see, with atomic renames, so a second worker
loses a claim race harmlessly and a dead worker's claims go back to the queue.

Layout under the queue directory Q:

    Q/req/<id>.json     waiting requests
    Q/run/<id>.json     claimed by a worker
    Q/done/<id>/        request.json and the outputs (the last output is the completion marker), or error.txt
    Q/work/             scratch for the worker
    Q/STOP              the worker stops taking requests

The experiment supplies the batch runner (``run_batch(queue, requests) -> seconds``), which calls :func:`finish` once
per request. Standard library only.
"""
from __future__ import annotations

import json
import os
import shutil
import socket
import time
import uuid
from pathlib import Path
from typing import Callable, Iterable, List, Mapping, Optional, Sequence, Tuple

POLL_S = 5.0
OUTPUTS = ("point.json", "metrics.json")     # default outputs; the last one is written last and marks completion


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


def take(queue, batch: int, gather_s: float, now: Optional[float] = None) -> List[dict]:
    """Claim up to ``batch`` requests (moved req -> run) once the batch is full or the oldest has waited
    ``gather_s``. Returns the claimed requests (possibly empty)."""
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
        claimed.append(req)
    return claimed


def requeue_orphans(queue, marker: str = OUTPUTS[-1]) -> int:
    """Requests a dead worker had claimed (in run/ without a completion ``marker`` in done/): back to req/."""
    n = 0
    for p in Path(queue, "run").glob("*.json"):
        if not (Path(queue, "done", p.stem) / marker).exists():
            os.replace(p, Path(queue, "req", p.name))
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
    if run.exists():
        run.unlink()


def check_pinned(req: Mapping, have: Mapping[str, str], key: str = "data_sha256") -> Optional[str]:
    """None, or why the request's pinned input digests (``req[key]``: {name: sha256}) differ from the worker's."""
    want = req.get(key) or {}
    bad = sorted(k for k, v in want.items() if have.get(k) != v)
    return None if not bad else f"data sha256 differs for {', '.join(bad)} (worker: " + \
        ", ".join(f"{k}={have.get(k, 'missing')[:12]}" for k in bad) + ")"


def serve(queue, run_batch: Callable[[Path, List[dict]], float], *, batch: int = 10, gather_s: float = 90.0,
          idle_s: float = 900.0, wall_s: Optional[float] = None, poll_s: float = POLL_S, marker: str = OUTPUTS[-1],
          log: Callable[[str], None] = print) -> int:
    """Serve the queue until STOP, ``idle_s`` without requests, or (with ``wall_s``) no time left for another batch
    (1.5 x the slowest batch plus a minute). ``run_batch(queue, requests)`` returns its seconds. Returns the number of
    requests served."""
    q = Path(queue)
    for sub in ("req", "run", "done", "work"):
        (q / sub).mkdir(parents=True, exist_ok=True)
    n = requeue_orphans(q, marker)
    if n:
        log(f"requeued {n} orphaned request(s)")
    t0, last, slowest, served = time.time(), time.time(), 0.0, 0
    while not (q / "STOP").exists():
        if wall_s is not None and time.time() - t0 + 1.5 * slowest + 60 > wall_s:
            log(f"wall guard: {time.time() - t0:.0f} s used, slowest batch {slowest:.0f} s")
            break
        reqs = take(q, batch, gather_s)
        if not reqs:
            if time.time() - last > idle_s:
                log(f"idle {idle_s:.0f} s: done")
                break
            time.sleep(poll_s)
            continue
        dt = run_batch(q, reqs)
        slowest, last, served = max(slowest, dt), time.time(), served + len(reqs)
        log(json.dumps(dict(batch=len(reqs), seconds=round(dt, 1), served=served)))
    return served
