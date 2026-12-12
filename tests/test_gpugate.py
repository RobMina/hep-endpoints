"""The sized GPU-request gate: request sizes, the site cap (its own variable name), approval and dry runs."""
import pytest

from hependpoints.gpugate import BASIS, CAP_VAR, GpuGate, Refusal, describe, request_size


def test_request_size():
    size = request_size(["a", "b"], 1, 60, [(10.0, 20.0), (30.0, 90.0)], gpu_type="big")
    assert size == {"jobs": 2, "gpus_per_job": 1, "gpu_type": "big", "wall_limit_minutes_per_job": 60,
                    "gpu_hours_requested": 2.0, "gpu_hours_expected": [0.67, 1.33],
                    "expected_minutes_per_job": [(10.0, 20.0), (30.0, 90.0)], "basis": BASIS}
    unknown = request_size(["a"], 2, 90, [None])
    assert unknown["gpu_hours_requested"] == 3.0 and unknown["gpu_hours_expected"] is None
    assert unknown["expected_minutes_per_job"] is None and unknown["basis"].endswith("; not measured for this task")
    assert describe(size) == "2 GPU job(s) of 1 big, 2.0 GPU-h at the wall limits, 0.67-1.33 GPU-h expected"
    assert describe(unknown) == "1 GPU job(s) of 2 gpu, 3.0 GPU-h at the wall limits"


@pytest.mark.parametrize("jobs,gpus,minutes,expected,why", [
    ([], 1, 60, [], "no jobs"), (["a"], 0, 60, [None], "must be positive"), (["a"], 1, 0, [None], "must be positive"),
    (["a"], -1, 60, [None], "must be positive"), (["a", "b"], 1, 60, [None], "1 expected ranges for 2 jobs")])
def test_request_size_refuses_bad_sizes(jobs, gpus, minutes, expected, why):
    with pytest.raises(ValueError, match=why):
        request_size(jobs, gpus, minutes, expected)


def test_cap_setting():
    env = {}
    gate = GpuGate(environ=env)
    assert gate.cap() == 0
    env[CAP_VAR] = "2.5"
    assert gate.cap() == 2.5
    env[CAP_VAR] = "-1"
    assert gate.cap() == 0
    env[CAP_VAR] = "lots"
    with pytest.raises(ValueError, match=f"{CAP_VAR}='lots' is not a number"):
        gate.cap()


def test_cap_from_the_process_environment(monkeypatch):
    monkeypatch.setenv("MY_CAP", "4")
    assert GpuGate("MY_CAP").cap() == 4.0


def test_gate_decisions():
    size = request_size(["a", "b"], 1, 60, [None, None])
    env = {"MY_CAP": ""}
    gate = GpuGate("MY_CAP", environ=env)
    off = gate.check(size, allow=True)
    assert isinstance(off, Refusal) and off.status == "error"
    assert off.message == ("GPU jobs are off on this server (MY_CAP unset or 0). Request: 2 GPU job(s) of 1 gpu, "
                           "2.0 GPU-h at the wall limits.")
    assert off.metadata == {"gpu_request": size, "gpu_hours_cap": 0.0}
    env["MY_CAP"] = "1.5"
    over = gate.check(size, allow=True)
    assert over.status == "error" and over.message.startswith("request exceeds the configured cap of 1.5 GPU-h (MY_CAP)")
    env["MY_CAP"] = "4"
    ask = gate.check(size, allow=False)
    assert ask.status == "needs_approval" and ask.message.endswith("then call again with allow_gpu=true.")
    assert ask.metadata["gpu_hours_cap"] == 4.0
    assert gate.check(size, allow=False, dry_run=True) is None
    assert gate.check(size, allow=True) is None
    assert GpuGate("MY_CAP", approve_flag="ok_gpu", environ=env).check(size, False).message.endswith("ok_gpu=true.")
