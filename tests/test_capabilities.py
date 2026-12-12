"""The metric-availability contract (hependpoints.capabilities), without endpoints or results files."""
import os
from types import SimpleNamespace

import pytest

from hependpoints import capabilities as C

FEATURES = {"mounted": lambda ep: bool(getattr(ep, "data_root", None)), "stream": lambda ep: hasattr(ep, "stream_in")}
ROUTES = [{"name": "mounted", "requires": ["mounted"]}, {"name": "streaming", "requires": ["stream", "no_mounted"]}]


def descriptor():
    d = C.descriptor(("rate", "frac", "frac_err", "count", "pop_mean"), unit=lambda n: "1/s" if n == "rate" else "1",
                     rules=[C.rule({"mode": ["cold"]}, unavailable=["rate"], reason="cold runs are not timed")],
                     patterns=[{"pattern": r"per_type[1-9]", "when": {}, "status": "conditional", "unit": "1",
                                "reason": "only types present"}],
                     routes=ROUTES)
    C.set_status(d["metrics"], ("pop_mean",), "conditional", "needs a population")
    d["metrics"]["pop_mean"]["runtime_check"] = {"positive_metric": "count", "reject_values": [-1]}
    d["metrics"]["frac"]["runtime_check"] = {"minimum": 0, "maximum": 1}
    return d


def resolved(params=None, endpoint=None, adjust=None):
    params = params or {}
    endpoint = endpoint or SimpleNamespace(name="ep", data_root="/data")
    d = descriptor()
    r = C.route(d["route_requirements"], endpoint, params, FEATURES, "no route")
    return C.resolve("t", d, {"task": "t", **params}, r, adjust=adjust)


def test_routes_by_features():
    assert resolved()["route"]["name"] == "mounted"
    streaming = SimpleNamespace(name="s", stream_in=lambda: None)
    assert resolved(endpoint=streaming)["route"]["name"] == "streaming"
    none = resolved(endpoint=SimpleNamespace(name="bare"))
    assert none["route"]["supported"] is False and none["route"]["requirements"] == ROUTES
    assert {m["availability"] for m in none["metrics"].values()} == {"unavailable"}
    assert none["metric_patterns"][0]["availability"] == "unavailable"
    unknown = C.route([{"name": "x", "requires": ["gpu"]}], SimpleNamespace(name="e"), {}, FEATURES, "none")
    assert unknown["supported"] is False          # a requirement with no predicate is never met


def test_rules_patterns_and_configuration():
    cold = resolved({"mode": "cold"})
    assert cold["metrics"]["rate"]["availability"] == "unavailable"
    assert cold["configuration"] == {"mode": "cold"}
    assert resolved({"mode": "warm"})["metrics"]["rate"]["availability"] == "available"
    assert C.require_metrics(["per_type3", "rate"], resolved()) == ["per_type3", "rate"]
    with pytest.raises(ValueError, match="^kit: requested metric 'rate' unavailable: cold runs"):
        C.require_metrics(["rate"], cold)


def test_adjust_hook_runs_before_the_route_verdict():
    seen = []
    r = resolved(adjust=lambda metrics, route: seen.append(route["name"]) or
                 C.set_status(metrics, ["count"], "conditional", "observed"))
    assert seen == ["mounted"] and r["metrics"]["count"]["availability"] == "conditional"


@pytest.mark.parametrize("requested,match", [("rate", "list of names"), (["1x"], "invalid"),
                                             (["rate", "rate"], "duplicate"), (["nope"], "unknown")])
def test_require_metrics_refusals(requested, match):
    with pytest.raises(ValueError, match=match):
        C.require_metrics(requested, resolved(), label="mykit")
    assert C.require_metrics(None, resolved()) == []


def test_validate_results_runtime_checks():
    r = resolved()
    C.validate_results({"pop_mean": 2.0, "count": 3}, ["pop_mean"], r)
    with pytest.raises(ValueError, match="sentinel"):
        C.validate_results({"pop_mean": -1, "count": 3}, ["pop_mean"], r)
    with pytest.raises(ValueError, match="count > 0"):
        C.validate_results({"pop_mean": 2.0, "count": 0}, ["pop_mean"], r)
    with pytest.raises(ValueError, match="result domain"):
        C.validate_results({"frac": 1.5}, ["frac"], r)
    with pytest.raises(ValueError, match="missing"):
        C.validate_results({}, ["frac"], r)
    with pytest.raises(ValueError, match="finite"):
        C.validate_results({"frac": float("nan")}, ["frac"], r)


def test_contract_results_moves_absent_optional_outputs():
    r = resolved({"mode": "cold"})
    out, unavailable = C.contract_results({"rate": -1.0, "frac": 0.5, "count": 0, "pop_mean": -1.0}, ["frac"], r)
    assert out == {"frac": 0.5, "count": 0}
    assert set(unavailable) == {"rate", "pop_mean"}
    with pytest.raises(ValueError, match="nonfinite"):
        C.contract_results({"other": float("nan")}, [], r)


def test_local_file_observations(tmp_path):
    tmp_path = tmp_path.resolve()
    assert C.local_file(None, "a/b")[0] == "unknown"
    assert C.local_file("relative/root", "a")[0] == "unknown"
    assert C.local_file(str(tmp_path / "missing"), "a")[0] == "unknown"
    assert C.local_file(str(tmp_path), "a/b.txt") == ("absent", C.LOCAL_FILE_MESSAGES["absent_below"].format(
        relative="a/b.txt"))
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "b.txt").write_text("x")
    assert C.local_file(str(tmp_path), "a/b.txt")[0] == "present"
    (tmp_path / "link").symlink_to(tmp_path / "a")
    status, reason = C.local_file(str(tmp_path), "link/b.txt")
    assert status == "unknown" and "Symlink" in reason
    status, reason = C.local_file(str(tmp_path), "a/b.txt", messages={"present": "seen {relative}"})
    assert reason == "seen a/b.txt"
    for bad in ("/etc/passwd", "../a/b.txt", "a/../../b.txt"):
        with pytest.raises(ValueError, match="relative path without '..'"):
            C.local_file(str(tmp_path / "a"), bad)


def test_local_file_never_inspects_refused_storage(monkeypatch):
    monkeypatch.setattr(os, "lstat", lambda *a, **k: pytest.fail("must not stat refused storage"))
    assert C.local_file("/mnt/tape/data", "x", refused_parts=("tape",))[0] == "unknown"
