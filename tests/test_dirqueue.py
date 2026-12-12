"""Directory queue: clients and a worker on a temporary directory (threads stand in for jobs)."""
import json
import os
import threading
import time

import pytest

from hependpoints import dirqueue as Q


def _run_batch(queue, reqs, seen):
    seen.append([r["x"] for r in reqs])
    for k, req in enumerate(reqs):
        if req["x"] < 0:
            Q.finish(queue, req, error=f"negative x {req['x']}")
        else:
            Q.finish(queue, req, [("point.json", {"x": req["x"], "batch": k}), ("metrics.json", {"y": 2 * req["x"]})])
    return 0.01


def test_clients_share_a_batch(tmp_path):
    q, seen, results = tmp_path / "q", [], {}

    def client(x):
        try:
            results[x] = Q.submit_and_wait(q, {"x": x}, tmp_path / f"out{x}", wait_s=30, poll_s=0.02)
        except RuntimeError as e:
            results[x] = str(e)
    threads = [threading.Thread(target=client, args=(x,)) for x in (1, 2, -3)]
    for t in threads:
        t.start()
    deadline = time.time() + 10
    while len(Q.pending(q)) < 3:
        assert time.time() < deadline, "the clients did not queue their requests within 10 s"
        time.sleep(0.01)
    served = Q.serve(q, lambda queue, reqs: _run_batch(queue, reqs, seen), batch=3, gather_s=60, idle_s=0.2,
                     poll_s=0.02, log=lambda s: None)
    for t in threads:
        t.join()
    assert served == 3 and len(seen) == 1 and sorted(seen[0]) == [-3, 1, 2]
    assert results[1] == {"y": 2} and results[2] == {"y": 4}
    assert results[-3].startswith("dirqueue worker: negative x -3")
    out = tmp_path / "out1"
    assert json.loads((out / "point.json").read_text())["x"] == 1
    req = json.loads((out / "queue_request.json").read_text())
    assert {"id", "submitted", "client", "job", "x"} <= set(req)
    assert not list((q / "run").glob("*.json")) and not list((q / "req").glob("*.json"))


def test_take_waits_for_a_full_batch_or_the_gather_time(tmp_path):
    q = tmp_path / "q"
    for sub in ("req", "run", "done"):
        (q / sub).mkdir(parents=True)
    now = time.time()
    for i, age in enumerate((5.0, 1.0)):
        Q.write_atomic(q / "req" / f"r{i}.json", json.dumps({"id": f"r{i}", "submitted": now - age}))
    assert Q.take(q, batch=3, gather_s=10, now=now) == []                 # not full, oldest 5 s < 10 s
    got = Q.take(q, batch=3, gather_s=4, now=now)                         # oldest waited long enough
    assert [r["id"] for r in got] == ["r0", "r1"]                         # oldest first
    assert sorted(p.name for p in (q / "run").iterdir()) == ["r0.json", "r1.json"]


def test_orphans_go_back_to_the_queue(tmp_path):
    q = tmp_path / "q"
    for sub in ("req", "run", "done"):
        (q / sub).mkdir(parents=True)
    for rid in ("a", "b"):
        (q / "run" / f"{rid}.json").write_text(json.dumps({"id": rid}))
    Q.finish(q, {"id": "b"}, [("point.json", {}), ("metrics.json", {})])  # b finished, its claim released
    (q / "run" / "b.json").write_text(json.dumps({"id": "b"}))            # a stale claim of a finished request
    assert Q.requeue_orphans(q) == 0                                       # a claim without a worker, just made
    assert not (q / "run" / "b.json").exists()                             # b's stale claim is only released
    assert Q.requeue_orphans(q, now=time.time() + 3600) == 1               # ... and a once it is old
    assert (q / "req" / "a.json").exists() and not (q / "req" / "b.json").exists()


def _queue(tmp_path, *ids):
    q = tmp_path / "q"
    for sub in ("req", "run", "done"):
        (q / sub).mkdir(parents=True)
    for rid in ids:
        Q.write_atomic(q / "req" / f"{rid}.json", json.dumps({"id": rid, "submitted": 0.0}))
    return q


def test_a_live_workers_claims_are_left_alone(tmp_path):
    q = _queue(tmp_path, "a", "b")
    lock = Q.lock_worker(q, "w1")
    assert lock is not None and Q.lock_worker(q, "w1") is None and Q.worker_alive(q, "w1")
    assert [r["id"] for r in Q.take(q, batch=1, gather_s=0, worker="w1")] == ["a"]
    assert json.loads((q / "run" / "a.json").read_text())["worker"] == "w1"
    later = time.time() + 3600
    assert Q.requeue_orphans(q, now=later) == 0 and (q / "run" / "a.json").exists()   # a second worker starting
    lock.close()                                                                       # the worker dies
    assert not Q.worker_alive(q, "w1")
    assert Q.requeue_orphans(q) == 1 and (q / "req" / "a.json").exists()


def test_a_dead_workers_claims_are_requeued(tmp_path):
    q = _queue(tmp_path, "a")
    assert [r["id"] for r in Q.take(q, batch=1, gather_s=0, worker="gone")] == ["a"]   # never held a lock
    assert Q.requeue_orphans(q) == 1 and (q / "req" / "a.json").exists()
    assert Q.take(q, batch=1, gather_s=0, worker="../x") and Q.requeue_orphans(q) == 1   # a bogus worker: dead


def test_a_requeued_claim_forgets_its_dead_worker(tmp_path):
    q = _queue(tmp_path, "a")
    assert Q.take(q, batch=1, gather_s=0, worker="gone") and Q.requeue_orphans(q) == 1
    assert "worker" not in json.loads((q / "req" / "a.json").read_text())
    assert [p.name for p in (q / "run").iterdir()] == []                   # no private requeue file left behind
    assert [r["id"] for r in Q.take(q, batch=1, gather_s=0)] == ["a"]      # claimed again, worker not yet recorded:
    assert Q.requeue_orphans(q) == 0 and (q / "run" / "a.json").exists()   # the grace period protects it


def test_an_errored_claim_is_released_not_rerun(tmp_path):
    q = _queue(tmp_path, "a")
    (req,) = Q.take(q, batch=1, gather_s=0, worker="gone")
    (q / "done" / "a").mkdir()
    Q.write_atomic(q / "done" / "a" / "error.txt", "boom")
    assert Q.requeue_orphans(q) == 0                                       # the worker died after writing the error
    assert not (q / "run" / "a.json").exists() and not (q / "req" / "a.json").exists()
    Q.finish(q, req, error="boom")                                         # a late finish of a released claim is fine


def test_worker_alive_probes_with_a_shared_lock(tmp_path, monkeypatch):
    import errno
    import fcntl
    q = _queue(tmp_path)
    lock = Q.lock_worker(q, "w1")
    Q.worker_lock_path(q, "w1").chmod(0o444)                               # the probe needs only read access
    assert Q.worker_alive(q, "w1")
    lock.close()
    assert not Q.worker_alive(q, "w1")
    calls = []

    def flock(fh, op):
        calls.append(op)
        raise OSError(errno.EBADF, "bad file descriptor")
    monkeypatch.setattr(Q.fcntl, "flock", flock)
    with pytest.raises(OSError):                                           # not "alive": an error is not a holder
        Q.worker_alive(q, "w1")
    assert calls == [fcntl.LOCK_SH | fcntl.LOCK_NB]


def test_the_request_id_is_the_file_name(tmp_path):
    q = _queue(tmp_path)
    Q.write_atomic(q / "req" / "r1.json", json.dumps({"id": "../../outside", "submitted": 0.0}))
    got = Q.take(q, batch=1, gather_s=0)
    assert [r["id"] for r in got] == ["r1"]
    Q.finish(q, got[0], error="x")
    assert (q / "done" / "r1" / "error.txt").exists() and not (tmp_path / "outside").exists()


def test_serve_errors_the_requests_a_failed_batch_left(tmp_path):
    q = _queue(tmp_path, "a", "b", "c")

    def boom(queue, reqs):
        Q.finish(queue, reqs[0], [("point.json", {}), ("metrics.json", {})])
        raise RuntimeError("device lost")
    with pytest.raises(RuntimeError, match="device lost"):
        Q.serve(q, boom, batch=3, gather_s=0, idle_s=0, poll_s=0, log=lambda s: None, worker_id="w")
    done = q / "done"
    assert (done / "a" / "metrics.json").exists() and not (done / "a" / "error.txt").exists()
    for rid in ("b", "c"):
        assert (done / rid / "error.txt").read_text() == "worker error: RuntimeError: device lost"
    assert not list((q / "run").glob("*.json")) and not (q / "workers" / "w.lock").exists()


def test_serve_errors_the_requests_a_batch_did_not_finish(tmp_path):
    q = _queue(tmp_path, "a", "b")

    def half(queue, reqs):
        Q.finish(queue, reqs[0], [("point.json", {}), ("metrics.json", {})])
        return 0.0
    assert Q.serve(q, half, batch=2, gather_s=0, idle_s=0, poll_s=0, log=lambda s: None) == 2
    assert not (q / "done" / "a" / "error.txt").exists()
    assert (q / "done" / "b" / "error.txt").read_text() == "worker did not finish the request"
    assert not list((q / "run").glob("*.json"))


def test_one_serve_per_worker_id(tmp_path):
    q = _queue(tmp_path)
    lock = Q.lock_worker(q, "w")
    with pytest.raises(RuntimeError, match="already serving"):
        Q.serve(q, lambda queue, reqs: 0.0, idle_s=0, poll_s=0, log=lambda s: None, worker_id="w")
    lock.close()


def test_the_wait_times_out(tmp_path):
    with pytest.raises(TimeoutError, match="no result"):
        Q.submit_and_wait(tmp_path / "q", {"x": 1}, tmp_path / "out", wait_s=0.05, poll_s=0.01, label="myqueue")


def test_pinned_inputs():
    have = {"bank": "a" * 64, "map": "b" * 64}
    assert Q.check_pinned({"data_sha256": {"bank": "a" * 64}}, have) is None
    assert Q.check_pinned({}, have) is None
    why = Q.check_pinned({"data_sha256": {"map": "c" * 64, "geom": "d" * 64}}, have)
    assert why == "data sha256 differs for geom, map (worker: geom=missing, map=bbbbbbbbbbbb)"


def test_stop_file_and_wall_guard(tmp_path):
    q = tmp_path / "q"
    (q).mkdir()
    (q / "STOP").write_text("")
    assert Q.serve(q, lambda queue, reqs: 0.0, idle_s=60, log=lambda s: None) == 0
    os.remove(q / "STOP")
    logs = []
    assert Q.serve(q, lambda queue, reqs: 0.0, wall_s=30, log=logs.append) == 0
    assert logs and logs[-1].startswith("wall guard")
