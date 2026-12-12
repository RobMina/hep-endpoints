"""The metric-availability contract of an evaluator kit: what a task returns, under which configuration and route.

A task *descriptor* lists its metrics, each ``{"availability", "unit", "reason"}`` with availability ``available``
(returned by every successful run), ``conditional`` (admitted provisionally; checked on the actual results) or
``unavailable`` (refused when requested). ``metric_rules`` change availability for parameter points
(``{"when": {param: [values]}, "unavailable": [...], "conditional": [...], "reason"}``; every listed parameter must
take one of the values, ``when={}`` always applies), ``metric_patterns`` admit families of names by regular
expression, and ``route_requirements`` list the routes a task can take (``{"name", "requires": [feature, ...]}``,
the first whose requirements the endpoint meets is used). ``resolve`` turns a descriptor and one admitted parameter
point into the point's capabilities; ``require_metrics`` admits a caller's requested metrics against them, and
``contract_results`` checks the returned metrics against them and moves absent optional outputs to an explicit
``unavailable`` map (no NaN or sentinel reaches the caller). Availability means "produced on a successful run", not
physics validity. Nothing here reads results files or contacts an endpoint; ``local_file`` only observes a locally
visible path, without following symlinks. See docs/kit.md.
"""
from __future__ import annotations

from copy import deepcopy
import math
import os
from pathlib import Path
import re
import stat
from typing import Callable, Iterable, Mapping, Optional

SCOPE = {
    "kind": "implementation_support",
    "physics_commissioned": False,
    "availability": "Returned by a successful task; not a physics-validity envelope.",
    "conditional": "Admitted provisionally; requested results must exist and be finite and nonsentinel.",
    "files": "Local presence observations only; no remote probing or lifetime guarantee.",
}
NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
RETURNED = "Returned on successful task completion."
PLAIN = [{"name": "plain", "requires": []}]


def metric(unit="1", status="available", reason=RETURNED) -> dict:
    return {"availability": status, "unit": unit, "reason": reason}


def set_status(metrics, names, status, reason):
    """Set availability and reason of the listed metrics that the task has (others are ignored)."""
    for name in names:
        if name in metrics:
            metrics[name].update(availability=status, reason=reason)


def rule(when, *, unavailable=(), conditional=(), reason) -> dict:
    return {"when": when, "unavailable": list(unavailable), "conditional": list(conditional), "reason": reason}


def matches(when, params) -> bool:
    return all(params.get(name) in values for name, values in when.items())


def descriptor(metrics: Iterable[str], *, unit: Callable[[str], str] = lambda name: "1", rules=(), patterns=(),
               configurations=None, routes=None, file_kinds=(), scope=None) -> dict:
    """A task descriptor with every metric available (adjust with set_status afterwards)."""
    return {"metrics": {name: metric(unit(name)) for name in metrics}, "metric_rules": list(rules),
            "metric_patterns": list(patterns), "configurations": dict(configurations or {}),
            "route_requirements": deepcopy(routes if routes is not None else PLAIN),
            "file_kinds": list(file_kinds), "validation_scope": deepcopy(SCOPE if scope is None else scope)}


def route(routes, endpoint, params, features: Mapping[str, Callable[[object], bool]], unsupported_reason: str) -> dict:
    """The first route whose requirements `endpoint` meets and whose ``when`` matches `params`.

    `features` maps a requirement name to a predicate on the endpoint; ``no_<feature>`` requires its absence. A
    requirement with no predicate is never met (fail closed)."""
    def met(requirement):
        if requirement in features:
            return bool(features[requirement](endpoint))
        if requirement.startswith("no_") and requirement[3:] in features:
            return not features[requirement[3:]](endpoint)
        return False
    for row in routes:
        requirements = row["requires"]
        if not all(met(r) for r in requirements) or not matches(row.get("when", {}), params):
            continue
        return {"name": row["name"], "supported": True, "requirements": requirements,
                "endpoint": getattr(endpoint, "name", "unknown"),
                "reason": "Endpoint capabilities satisfy the registered route; not a live readiness check."}
    return {"name": "unavailable", "supported": False, "requirements": routes,
            "endpoint": getattr(endpoint, "name", "unknown"), "reason": unsupported_reason}


def resolve(task, descriptor, params, route, *, configuration=None, adjust=None) -> dict:
    """Capabilities of one admitted parameter point (no rendering, no remote calls). `descriptor` is consumed.

    Rules and patterns whose ``when`` matches apply; then ``adjust(metrics, route)`` (a kit's own observations);
    on an unsupported route every metric and pattern becomes unavailable. ``configuration`` defaults to the point
    without its ``task`` key."""
    metrics = descriptor["metrics"]
    if configuration is None:
        configuration = deepcopy({k: v for k, v in params.items() if k != "task"})
    for row in descriptor["metric_rules"]:
        if matches(row["when"], params):
            for status in ("unavailable", "conditional"):
                set_status(metrics, row[status], status, row["reason"])
    patterns = [dict(p, availability=p["status"]) for p in descriptor["metric_patterns"] if matches(p["when"], params)]
    if adjust is not None:
        adjust(metrics, route)
    if not route["supported"]:
        set_status(metrics, metrics, "unavailable", route["reason"])
        for pattern in patterns:
            pattern.update(availability="unavailable", status="unavailable", reason=route["reason"])
    return {"task": task, "metrics": metrics, "metric_patterns": patterns, "configuration": configuration,
            "configurations": descriptor["configurations"], "route": route,
            "validation_scope": descriptor["validation_scope"], "file_kinds": descriptor["file_kinds"]}


LOCAL_FILE_MESSAGES = {
    "no_root": "No locally configured data root.",
    "bad_root": "Data root is not a local filesystem path.",
    "refused": "Relative-path or refused-storage inspection is refused; no local availability observation.",
    "root_invisible": "Configured data root is not visible on this host.",
    "absent_below": "Required file is absent under the locally visible data root: {relative}.",
    "unknown": "Local visibility could not be established.",
    "symlink": "Symlink traversal is refused (may lead to nonlocal storage).",
    "not_directory": "Configured path is not a locally visible directory.",
    "absent": "Required regular file is absent: {relative}.",
    "present": "Observed local file {relative}; runtime readability and contents remain unchecked.",
}


def local_file(root, relative, *, refused_parts: Iterable[str] = (), messages: Optional[Mapping[str, str]] = None):
    """("present" | "absent" | "unknown", reason) for `relative` under the local directory `root`.

    Never follows a symlink and never inspects a path with a component in `refused_parts` (remote or tape-backed
    storage mounts). An absent root is unknown, not evidence that an endpoint lacks the file; once the root is
    visible, a missing child is negative evidence. `messages` overrides entries of LOCAL_FILE_MESSAGES. An absolute
    `relative` or one with a ``..`` component is a ValueError (it would name a path outside `root`)."""
    rel = os.fspath(relative)
    if os.path.isabs(rel) or ".." in Path(rel).parts:
        raise ValueError(f"local_file: {rel!r} must be a relative path without '..' components")
    text = {**LOCAL_FILE_MESSAGES, **(messages or {})}
    if not root:
        return "unknown", text["no_root"]
    try:
        root = Path(os.path.normpath(os.fspath(root)))
    except TypeError:
        return "unknown", text["bad_root"]
    target = root / relative
    if not root.is_absolute() or any(part in target.parts for part in refused_parts):
        return "unknown", text["refused"]
    current = Path(target.anchor)
    root_depth = len(root.parts)
    for depth, part in enumerate(target.parts[1:], 2):
        current /= part
        try:
            info = os.lstat(current)
        except FileNotFoundError:
            if depth <= root_depth:
                return "unknown", text["root_invisible"]
            return "absent", text["absent_below"].format(relative=relative)
        except OSError:
            return "unknown", text["unknown"]
        if stat.S_ISLNK(info.st_mode):
            return "unknown", text["symlink"]
        if current != target and not stat.S_ISDIR(info.st_mode):
            return "unknown", text["not_directory"]
    if not stat.S_ISREG(info.st_mode):
        return "absent", text["absent"].format(relative=relative)
    return "present", text["present"].format(relative=relative)


def lookup(name, resolved):
    """The metric spec of `name` in resolved capabilities (a listed metric or a matching pattern), else None."""
    spec = resolved["metrics"].get(name)
    if spec is not None:
        return spec
    for pattern in resolved.get("metric_patterns", []):
        if re.fullmatch(pattern["pattern"], name):
            return {"availability": pattern.get("availability", pattern.get("status", "conditional")),
                    "unit": pattern["unit"], "reason": pattern["reason"]}
    return None


def require_metrics(requested, resolved, *, label="kit"):
    """Admit optional requested metric names: a sorted list; duplicates, unknown and unavailable names refused.

    Conditional metrics stay conditional (checked on the results)."""
    if requested is None:
        return []
    if not isinstance(requested, (list, tuple)):
        raise ValueError(f"{label}: requested metrics must be a list of names")
    seen = set()
    for name in requested:
        if not isinstance(name, str) or not NAME.fullmatch(name):
            raise ValueError(f"{label}: invalid requested metric name {name!r}")
        if name in seen:
            raise ValueError(f"{label}: duplicate requested metric {name!r}")
        seen.add(name)
        spec = lookup(name, resolved)
        if spec is None:
            raise ValueError(f"{label}: unknown requested metric {name!r}")
        if spec["availability"] == "unavailable":
            raise ValueError(f"{label}: requested metric {name!r} unavailable: {spec['reason']}")
    return sorted(seen)


def finite(value) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except (OverflowError, ValueError):
        return False


def validate_results(metrics, requested, resolved, *, label="kit"):
    """Check the requested outputs in place, without filtering or altering any metric.

    A metric's ``runtime_check`` may give ``reject_values`` (sentinels), ``positive_metric`` (a population count
    that must be > 0), ``minimum`` and ``maximum``. Available metrics are checked too: availability is not evidence
    that a finite output was observed."""
    names = require_metrics(requested, resolved, label=label)
    if not isinstance(metrics, dict):
        raise ValueError(f"{label}: results metrics must be an object")
    for name in names:
        if name not in metrics:
            raise ValueError(f"{label}: requested metric {name!r} missing from results")
        value = metrics[name]
        if not finite(value):
            raise ValueError(f"{label}: requested metric {name!r} must be a finite number")
        check = lookup(name, resolved).get("runtime_check", {})
        if value in check.get("reject_values", ()):
            raise ValueError(f"{label}: requested metric {name!r} is an unavailable-population sentinel")
        population = check.get("positive_metric")
        if population and (not finite(metrics.get(population)) or metrics[population] <= 0):
            raise ValueError(f"{label}: requested metric {name!r} requires {population} > 0")
        if ("minimum" in check and value < check["minimum"] or
                "maximum" in check and value > check["maximum"]):
            raise ValueError(f"{label}: requested metric {name!r} outside its result domain")


def contract_results(metrics, requested, resolved, *, label="kit"):
    """(metrics, unavailable): requested metrics validated; a conditional metric that fails its checks and every
    unavailable one move to ``unavailable`` {name: reason}; an unrecognized nonfinite metric is refused."""
    validate_results(metrics, requested, resolved, label=label)
    output, unavailable = {}, {}
    for name, value in metrics.items():
        spec = lookup(name, resolved)
        if spec is not None and spec["availability"] == "unavailable":
            unavailable[name] = spec["reason"]
            continue
        try:
            if spec is not None:
                validate_results(metrics, [name], resolved, label=label)
            elif not finite(value):
                raise ValueError(f"unrecognized nonfinite result metric {name!r}")
        except ValueError as exc:
            if spec is None or spec["availability"] != "conditional":
                raise
            unavailable[name] = str(exc)
            continue
        output[name] = value
    for name, spec in resolved["metrics"].items():
        if name not in metrics and spec["availability"] != "available":
            unavailable.setdefault(name, spec["reason"])
    return output, unavailable


__all__ = ["SCOPE", "NAME", "RETURNED", "PLAIN", "LOCAL_FILE_MESSAGES", "metric", "set_status", "rule", "matches",
           "descriptor", "route", "resolve", "local_file", "lookup", "require_metrics", "finite", "validate_results",
           "contract_results"]
