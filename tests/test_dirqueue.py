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
    while len(Q.pending(q)) < 3:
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
    assert Q.requeue_orphans(q) == 1
    assert (q / "req" / "a.json").exists() and (q / "run" / "b.json").exists()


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
