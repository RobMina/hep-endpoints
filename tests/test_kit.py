"""The evaluator-contract kit (hependpoints.kit) against an in-memory endpoint and a local bash, no site."""
import hashlib
import json
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest

from hependpoints import EndpointError, JobStatus, Resources, mcpserver
from hependpoints import capabilities as C
from hependpoints import parameters as P
from hependpoints.handoff import Handoff
from hependpoints.kit import Kit, Task, arg, make_server

BODY = 'run --events @p_events@ --mode @p_mode@ --out "$HEPEP_OUT"\n'
TASKS = {
    "bench": Task(params=("events", "mode"), metrics=("rate", "events"), resources=Resources(cores=2, minutes=10),
                  body=BODY, defaults={"mode": "fast"}),
    "scan": Task(params=("card", "seed"), metrics=("score",), resources=Resources(minutes=5),
                 body="@handoff_setup@score --card @p_card@ --seed @p_seed@\n"),
}
SPECS = {"events": P.integer(1), "mode": P.enum("fast", "full"), "card": P.enum("default", "alt"),
         "seed": P.integer(0)}


def schema(task, names):
    return {k: SPECS[k] for k in names}


class FakeEndpoint:
    """Records submissions; jobs complete when told, writing the metrics given."""
    name = "fake"
    host = "login.example"
    workdir = "/path/to/jobs"

    def __init__(self, max_minutes=60):
        self.max_minutes, self.submissions, self.jobs, self.outputs = max_minutes, [], {}, {}

    def admit_resources(self, r):
        if r.minutes > self.max_minutes:
            raise EndpointError(f"{r.minutes} min over the cap")

    def submit(self, handle, script, resources):
        self.admit_resources(resources)
        self.submissions.append((handle, script, resources))
        self.jobs[handle] = "working"

    def status(self, handle):
        return JobStatus(self.jobs[handle], site_state=self.jobs[handle].upper(), job_id="7")

    def fetch(self, handle, dest):
        out = Path(dest) / handle / "out"
        out.mkdir(parents=True, exist_ok=True)
        for name, data in self.outputs.get(handle, {}).items():
            (out / name).write_text(data)
        return sorted(out.iterdir())

    def cancel(self, handle):
        self.jobs[handle] = "cancelled"
        return "cancelled"


def finish(ep, handle, metrics, **files):
    ep.jobs[handle] = "completed"
    ep.outputs[handle] = {"metrics.json": json.dumps(metrics), **files}


@pytest.fixture
def ep():
    return FakeEndpoint()


@pytest.fixture
def kit(ep, tmp_path):
    return Kit(ep, tmp_path / "kit", tasks=TASKS, schema=schema)


def test_arg_drops_whole_float():
    assert arg(200000.0) == "200000" and arg(2.5) == "2.5" and arg("x") == "x"


def test_render_substitutes_quoted_params(kit):
    body, res = kit.render({"task": "bench", "events": 1000.0})
    assert body == BODY.replace("@p_events@", "1000").replace("@p_mode@", "fast")
    assert res == TASKS["bench"].resources
    with pytest.raises(ValueError, match="^kit: unknown task 'nope'"):
        kit.render({"task": "nope"})
    with pytest.raises(ValueError, match=r"^kit: task 'bench' takes \['events', 'mode'\]; extra \['x'\]"):
        kit.render({"task": "bench", "events": 1, "x": 1})
    with pytest.raises(ValueError, match="must be one of"):
        kit.render({"task": "bench", "events": 1, "mode": "slow"})


def test_unfilled_placeholder_and_resource_policy(ep, tmp_path):
    tasks = {"bench": replace(TASKS["bench"], body=BODY + "@p_other@\n"),
             "long": replace(TASKS["bench"], resources=Resources(minutes=600))}
    kit = Kit(ep, tmp_path, tasks=tasks, schema=schema)
    with pytest.raises(ValueError, match="unfilled placeholder in task 'bench'"):
        kit.render({"task": "bench", "events": 1})
    assert kit.check("j", {"task": "long", "events": 1}, [], []) == {"ok": False, "message": "600 min over the cap"}


def test_render_is_one_pass_over_the_template(ep, tmp_path):
    """A value that looks like a placeholder is substituted as text: never expanded, so never unquoted. (Before,
    'x @p_b@' became 'x '$(id)'' after the second replacement: $(id) outside the quotes.)"""
    specs = {"a": P.enum("x @p_b@", "@handoff_setup@", "plain"), "b": P.enum("$(id)", "x")}
    tasks = {"t": Task(params=("a", "b"), metrics=("m",), resources=Resources(), body="run @p_a@ @p_b@\n"),
             "h": Task(params=("a", "b"), metrics=("m",), resources=Resources(),
                       body="@handoff_setup@run @p_a@ @p_b@ @other@\n")}
    kit = Kit(ep, tmp_path, tasks=tasks, schema=lambda task, names: {k: specs[k] for k in names})
    body, _ = kit.render({"task": "t", "a": "x @p_b@", "b": "$(id)"})
    assert body == "run 'x @p_b@' '$(id)'\n"
    body, _ = kit.render({"task": "h", "a": "@handoff_setup@", "b": "x"})
    assert body == "run @handoff_setup@ x @other@\n"               # literal; unknown tokens stay as they are
    body, _ = kit.render({"task": "t", "a": "plain", "b": "x"})
    assert body == "run plain x\n"


def test_submit_status_results_cancel(kit, ep):
    assert kit.check("j1", {"task": "bench", "events": 5}, [], []) == {"ok": True, "message": ""}
    assert kit.submit("j1", {"task": "bench", "events": 5}, [], []) == {"handle": "j1"}
    assert kit.status("j1") == {"state": "working", "message": "WORKING", "poll_ms": 60000, "progress": None}
    with pytest.raises(ValueError, match="is working, not completed"):
        kit.results("j1")
    finish(ep, "j1", {"rate": 10, "events": 5}, **{"log.txt": "ok\n", "data.bin": "x", "code.txt": "commit abc\n"})
    r = kit.results("j1")
    assert r["metrics"] == {"rate": 10.0, "events": 5.0}
    assert [f["name"] for f in r["files"]] == ["code.txt", "log.txt", "metrics.json"]
    assert r["metadata"] == {"endpoint": "fake", "job_id": "7", "site_state": "COMPLETED", "code": {"commit": "abc"}}
    assert kit.status("j1")["poll_ms"] == 0
    with pytest.raises(ValueError, match="already belongs to task 'bench'"):
        kit.check("j1", {"task": "scan", "card": "alt", "seed": 1}, [], []) and kit.submit(
            "j1", {"task": "scan", "card": "alt", "seed": 1}, [], [])
    assert kit.cancel("j1") == {"state": "cancelled"}
    for bad in ("../x", "/abs", "", None):
        for call in (lambda h: kit.submit(h, {"task": "bench", "events": 5}, [], []), kit.status, kit.results,
                     kit.cancel):
            with pytest.raises(ValueError, match="bad handle"):
                call(bad)


def test_requested_metrics_bind_the_request(kit, ep, tmp_path):
    p = {"task": "bench", "events": 5}
    check = kit.check("j2", p, [], [], ["rate"])
    assert check["ok"] and check["capabilities"]["metrics"]["rate"]["availability"] == "available"
    assert check["file"] is None
    kit.submit("j2", p, [], [], ["rate"])
    record = json.loads((tmp_path / "kit" / "requests" / "j2.json").read_text())
    assert record["params"] == {"task": "bench", "events": 5, "mode": "fast"} and record["requested_metrics"] == ["rate"]
    assert record["target"] == {"endpoint": "fake", "host": "login.example", "account": "", "partition": "",
                                "workdir": "/path/to/jobs"}
    sent = ep.submissions[-1]
    # a retry sends the bound body even after the template changed; a different request is refused
    TASKS_CHANGED = {**TASKS, "bench": replace(TASKS["bench"], body="changed @p_events@ @p_mode@\n")}
    kit.tasks = TASKS_CHANGED
    kit.submit("j2", p, [], [], ["rate"])
    assert ep.submissions[-1] == sent
    with pytest.raises(ValueError, match="request differs"):
        kit.submit("j2", {**p, "events": 6}, [], [], ["rate"])
    with pytest.raises(ValueError, match="unknown requested metric"):
        kit.submit("j3", p, [], [], ["nope"])
    record["params"]["events"] = 9
    (tmp_path / "kit" / "requests" / "j2.json").write_text(json.dumps(record))
    with pytest.raises(ValueError, match="corrupt request record"):
        kit.submit("j2", p, [], [], ["rate"])


def test_results_contract_moves_failed_conditional_metrics(ep, tmp_path):
    class Conditional(Kit):
        def describe_task(self, name, task):
            d = C.descriptor(task.metrics)
            C.set_status(d["metrics"], ["events"], "conditional", "only when counted")
            return d
    kit = Conditional(ep, tmp_path, tasks=TASKS, schema=schema)
    kit.submit("j", {"task": "bench", "events": 5}, [], [], ["rate"])
    finish(ep, "j", {"rate": 3, "events": float("nan")})
    r = kit.results("j")
    assert r["metrics"] == {"rate": 3.0}
    assert set(r["metadata"]["unavailable_metrics"]) == {"events"}
    assert r["metadata"]["requested_metrics"] == ["rate"]


def test_lost_reply_retries_the_same_job(kit, ep):
    calls = []

    def lost(handle, script, resources):
        calls.append((handle, script, resources))
        raise EndpointError("lost reply")
    ep.submit = lost
    with pytest.raises(ValueError, match="lost reply"):
        kit.submit("j", {"task": "bench", "events": 5}, [], [], ["rate"])
    ep.submit = lambda *a: calls.append(a)
    kit.submit("j", {"task": "bench", "events": 5}, [], [], ["rate"])
    assert calls[0] == calls[1]


class Delegate:
    """A handler for a task that needs more than a rendered body on endpoints with `stream_in`."""
    routes = ("streaming",)

    def __init__(self, kit):
        self.kit, self.seen = kit, []

    @staticmethod
    def applies(endpoint):
        return hasattr(endpoint, "stream_in")

    @classmethod
    def make(cls, kit):
        return cls(kit)

    def check(self, name, params):
        return {"ok": params["events"] < 100, "message": "too many events"}

    def submit(self, name, params, **kw):
        self.seen.append((name, params, kw))
        return {"handle": name}

    def status(self, handle):
        return {"state": "working", "message": "streaming", "poll_ms": 1, "progress": 0.5}

    def results(self, handle):
        return {"metrics": {"rate": 1.0}, "files": [], "metadata": {}}

    def cancel(self, handle):
        return {"state": "cancelled"}


def test_delegate_dispatch(ep, tmp_path):
    ep.stream_in = lambda *a: None
    kit = Kit(ep, tmp_path, tasks=TASKS, schema=schema, delegates={"bench": Delegate})
    assert kit.check("d", {"task": "bench", "events": 500}, [], []) == {"ok": False, "message": "too many events"}
    kit.submit("d", {"task": "bench", "events": 5}, [], [])
    handler = kit._delegates["bench"]
    assert handler.seen == [("d", {"task": "bench", "events": 5, "mode": "fast"}, {})]
    assert kit.status("d")["message"] == "streaming" and kit.results("d")["metrics"] == {"rate": 1.0}
    assert kit.cancel("d") == {"state": "cancelled"} and ep.submissions == []
    plain = Kit(FakeEndpoint(), tmp_path / "plain", tasks=TASKS, schema=schema, delegates={"bench": Delegate})
    plain.submit("d", {"task": "bench", "events": 5}, [], [])
    assert plain.ep.submissions and plain._delegates == {}


META = {"format": "cardtext", "schema_version": 1, "renderer": "cardtext", "renderer_sha256": "c" * 64}


class CardKit(Kit):
    handoff = Handoff(format="cardtext", noun="card", name="card", kind="card", key="card", param="card",
                      param_value="default", tasks=("scan",), file_name="card.txt", proof_name="card-proof.json")


def card(path, text="seed = 1\n"):
    path.write_text(text)
    return {"name": "card", "kind": "card", "uri": path.resolve().as_uri(),
            "sha256": hashlib.sha256(text.encode()).hexdigest(), "metadata": dict(META)}


def test_handoff_end_to_end(ep, tmp_path):
    kit = CardKit(ep, tmp_path / "kit", tasks=TASKS, schema=schema)
    ref = card(tmp_path / "c.txt")
    assert kit.check("s", {"task": "scan", "seed": 1}, [ref], [])["card"] == {"sha256": ref["sha256"], "metadata": META}
    with pytest.raises(ValueError, match="files and inputs support only scan"):
        kit.submit("b", {"task": "bench", "events": 1}, [ref], [])
    kit.submit("s", {"task": "scan", "seed": 1}, [ref], [])
    handle, script, _ = ep.submissions[-1]
    assert "--card default" in script and script.startswith("HEPEP_OUT=$(readlink -f")
    (tmp_path / "c.txt").unlink()               # a retry uses the bound bytes
    kit.submit("s", {"task": "scan", "seed": 1}, [ref], [])
    assert ep.submissions[-1][1] == script
    out = tmp_path / "kit" / "out" / "s" / "out"
    out.mkdir(parents=True)
    job = subprocess.run(["bash", "-c", script.split("score")[0]], env={"PATH": "/usr/bin:/bin", "HEPEP_OUT": str(out)},
                         capture_output=True, text=True)
    assert job.returncode == 0, job.stderr
    ep.jobs["s"] = "completed"
    ep.outputs["s"] = {"metrics.json": json.dumps({"score": 0.5}), "log.txt": "ok\n"}
    r = kit.results("s")
    assert r["files"][0]["sha256"] == ref["sha256"] and r["files"][0]["uri"].endswith("/card.txt")
    # every text output is a diagnostic, the handoff proof the job wrote included
    assert [f["name"] for f in r["metadata"]["diagnostic_files"]] == ["card-proof.json", "card.txt", "log.txt",
                                                                      "metrics.json"]
    assert r["metadata"]["card"]["sha256"] == ref["sha256"]
    downstream = r["files"][0]
    assert kit.check("s2", {"task": "scan", "seed": 2}, [], [downstream])["ok"]
    with pytest.raises(ValueError, match="does not support card handoff"):
        kit.render({"task": "bench", "events": 1}, kit._request("s")["card"])


def test_no_handoff_refuses_files(kit, tmp_path):
    assert kit.check("x", {"task": "bench", "events": 1}, [{"name": "f"}], []) == {
        "ok": False, "message": "kit: this kit takes no files or inputs"}


def test_describe(kit):
    d = kit.describe()
    assert d["params"] == ["card", "events", "mode", "seed", "task"] and d["metrics"] == ["events", "rate", "score"]
    bench = d["tasks"]["bench"]
    assert bench["required"] == ["events"] and bench["defaults"] == {"mode": "fast"}
    assert bench["params"]["mode"]["choices"] == ["fast", "full"] and bench["route_requirements"] == C.PLAIN
    assert d["requested_metrics_supported"] is True


def test_make_server_needs_mcp_only_when_called(kit):
    try:
        mcpserver._sdk()                              # 1.x FastMCP or 2.x MCPServer
    except ImportError:
        with pytest.raises(ImportError, match=r"hep-endpoints\[mcp\]"):
            make_server(kit)
        return
    assert make_server(kit, name="testkit") is not None


class FakeServer:
    def __init__(self, **kw):
        self.kw, self.tools = kw, {}

    def tool(self, structured_output=False):
        def register(f):
            self.tools[f.__name__] = f
            return f
        return register


@pytest.mark.parametrize("v2", [True, False])
def test_make_server_with_either_sdk(kit, monkeypatch, v2):
    monkeypatch.setattr(mcpserver, "_sdk", lambda: (FakeServer, v2))
    server = make_server(kit, name="testkit", version="3")
    assert server.kw == ({"name": "testkit", "version": "3"} if v2 else {"name": "testkit"})
    assert sorted(server.tools) == ["cancel", "check", "describe", "results", "status", "submit"]
    assert server.tools["describe"]() == kit.describe()


def test_default_state_dir_and_endpoint(tmp_path, monkeypatch):
    monkeypatch.setenv("HEPEP_STATE_DIR", str(tmp_path))
    with pytest.raises(EndpointError, match="no endpoint"):
        Kit(tasks=TASKS)
    assert (tmp_path / "kit" / "out").is_dir()
