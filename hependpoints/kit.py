"""An evaluator-contract kit: named task templates rendered to jobs on an endpoint, behind six contract methods.

    submit(name, params, files, inputs, requested_metrics=None) -> {"handle": name}
    status(handle)   -> {"state", "message", "poll_ms", "progress"}
    results(handle)  -> {"metrics", "files", "metadata"}
    check(name, params, files, inputs, requested_metrics=None) -> {"ok", "message", ...}
    describe()       -> tasks, their parameter schemas, metrics and capabilities
    cancel(handle)   -> {"state"}

One point = one job: a Task is a Bash body with ``@p_<param>@`` placeholders (substituted shell-quoted), the
parameters it accepts and the metrics it returns; the job writes ``$<OUT>/metrics.json`` (a flat {name: number}
map). A request is bound to its handle: with requested metrics or a handed-off file, the admitted parameters, the
requested metrics, the resolved capabilities, the endpoint target, the rendered body and the resources are written
as a digest-checked record before dispatch, so a retry (for example after a lost reply) sends exactly the original
job and a different request under the same name is refused. Tasks that need more than a rendered body on some
endpoints (inputs streamed into the running job, fan-out) name a *delegate* (``applies(endpoint)``, ``make(kit)``)
whose handler implements check/submit/status/results/cancel.

The experiment subclasses :class:`Kit` (or passes ``tasks``, ``delegates`` and ``schema``) and overrides the hooks
documented on each method. Settings: ``state_dir`` (default ``<HEPEP_STATE_DIR>/kit``). ``make_server`` exposes a kit
as an MCP stdio server (optional dependency ``mcp``, extra ``mcp``). See docs/kit.md.
"""
from __future__ import annotations

import json
import re
import shlex
from dataclasses import asdict, dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any, Callable, Dict, Mapping, Optional, Tuple

from . import EndpointError, Resources, site
from . import capabilities as caps
from . import parameters as parameters_mod
from .artifacts import digest
from .handoff import Handoff
from .submission import durable_json, read_json, submission_lock

POLL_MS = 60_000
HANDLE = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]*")
SCOPE_TEXT = "admission only; not physics certification"


@dataclass(frozen=True)
class Task:
    params: Tuple[str, ...]
    metrics: Tuple[str, ...]
    resources: Resources
    body: str           # bash; @p_<param>@ (and the kit's own placeholders) substituted; writes $<OUT>/metrics.json
    defaults: Dict[str, Any] = field(default_factory=dict)   # optional params (absent from a call: this value)
    # the request for one call's validated params, when it depends on them; else resources
    sizer: Optional[Callable[[Dict[str, Any]], Resources]] = None
    # the task's own checks of one call's validated params; raises ValueError. Delegates should run them too.
    check: Optional[Callable[[Dict[str, Any]], Any]] = None

    def resources_for(self, params: Dict[str, Any]) -> Resources:
        return self.sizer(params) if self.sizer else self.resources


def arg(v) -> str:
    """A param as a command-line word; an optimizer may send every number as a float, so 200000.0 becomes 200000."""
    if isinstance(v, float) and v.is_integer():
        return str(int(v))
    return str(v)


def admit_resources(endpoint, resources):
    """Run an endpoint's pure resource policy (``admit_resources``, if it has one) as a ValueError refusal."""
    if hasattr(endpoint, "admit_resources"):
        try:
            endpoint.admit_resources(resources)
        except EndpointError as exc:
            raise ValueError(str(exc)) from exc


def _substitute(template: str, values: Mapping[str, str], extra: str, extra_value: str) -> Tuple[str, str]:
    """(text, residue): every ``@name@`` of `template` with a name in `values`, and the literal `extra` (the handoff
    placeholder), replaced in one left-to-right pass over the template, so a substituted value is never scanned for
    placeholders again. Other ``@...@`` tokens stay; `residue` is the template text left unreplaced (pieces joined by
    NUL), for the unfilled-placeholder check."""
    table = {f"@{k}@": v for k, v in values.items()}
    if extra:
        table.setdefault(extra, extra_value)
    if not table:
        return template, template
    pattern = re.compile("|".join(re.escape(k) for k in sorted(table, key=len, reverse=True)))
    out, kept, pos = [], [], 0
    for m in pattern.finditer(template):
        kept.append(template[pos:m.start()])
        out += [template[pos:m.start()], table[m.group(0)]]
        pos = m.end()
    kept.append(template[pos:])
    out.append(template[pos:])
    return "".join(out), "\0".join(kept)


class Kit:
    """The contract over one endpoint. State under ``state_dir``: ``out/<handle>/`` (fetched outputs),
    ``requests/<handle>.json`` (bound requests), ``tasks/<handle>.txt`` (the task of each submitted handle)."""

    label = "kit"                                   # refusal prefix
    poll_ms = POLL_MS
    resources_type = Resources                      # rebuilds the Resources of a bound request
    tasks: Mapping[str, Task] = MappingProxyType({})
    delegates: Mapping[str, Any] = MappingProxyType({})
    handoff: Optional[Handoff] = None               # the file a request may hand off, if any
    handoff_placeholder = "@handoff_setup@"         # where a task body takes the handoff's stage_shell lines
    handoff_suffix = ""                             # shell text after them
    placeholders = ("@p_",)                         # left in a rendered body: refused as unfilled
    target_fields = ("host", "account", "partition", "workdir")   # endpoint attributes bound with a request
    code_file = "code.txt"                          # out/<code_file> "key value" lines -> metadata["code"]
    text_suffixes = (".json", ".txt", ".out", ".log")   # fetched files returned as text FileRefs

    def __init__(self, endpoint=None, state_dir=None, *, tasks: Optional[Mapping[str, Task]] = None,
                 delegates: Optional[Mapping[str, Any]] = None, schema=None):
        root = Path(state_dir or site.state_dir("kit")).expanduser()
        self.out_root = root / "out"
        self.out_root.mkdir(parents=True, exist_ok=True)
        if tasks is not None:
            self.tasks = tasks
        if delegates is not None:
            self.delegates = delegates
        if schema is not None:
            self.schema = schema
        self.ep = endpoint or self.make_endpoint(root)
        self._delegates: Dict[str, Any] = {}

    # -- hooks --------------------------------------------------------------------------------------------------------
    def make_endpoint(self, root: Path):
        """The endpoint when none is passed (``root`` is the kit's state dir)."""
        raise EndpointError(f"{self.label}: no endpoint given")

    def schema(self, task: str, names) -> Dict[str, parameters_mod.Parameter]:
        """{param: Parameter} of a task (pass ``schema=`` or override)."""
        raise ValueError(f"{self.label}: task {task!r} has no parameter schema")

    def validate_parameters(self, task, params, names, defaults):
        return parameters_mod.validate(task, params, names, defaults, schema=self.schema, label=self.label)

    def _admit_params(self, params):
        """(admitted params with "task", handler or None) for a request's raw params."""
        params = self._parameters(params)
        return params, self._delegate(params=params)

    def _handler(self, handle):
        """The handler of a submitted handle (status/results/cancel), or None for a plain rendered job."""
        return self._delegate(handle=handle)

    def refuse_render(self, params):
        """Raise ValueError when this endpoint cannot run the plain rendered body of these admitted params."""

    def template(self, task: Task, params) -> str:
        """The task body before substitution (endpoint-specific definitions spliced in here)."""
        return task.body

    def substitutions(self, task: Task, params, body) -> Dict[str, str]:
        """{placeholder name: shell text}, each ``@name@`` of the template replaced in one pass (a value is never
        scanned for placeholders). The values are ``shlex.quote``d: a template must use ``@p_x@`` unquoted, never
        inside "..." or '...'."""
        return {f"p_{k}": shlex.quote(arg(params.get(k, task.defaults.get(k)))) for k in task.params}

    def describe_task(self, name, task: Task) -> dict:
        """A task's capability descriptor (hependpoints.capabilities); default: every metric available."""
        return caps.descriptor(task.metrics)

    features: Mapping[str, Callable[[Any], bool]] = MappingProxyType({})   # route requirement -> endpoint predicate
    unsupported_reason = "No supported endpoint route for this configuration."

    def capabilities(self, task, params) -> dict:
        """Resolved capabilities of one admitted point on this endpoint."""
        descriptor = self.describe_task(task, self.tasks[task])
        route = caps.route(descriptor["route_requirements"], self.ep, params, self.features, self.unsupported_reason)
        return caps.resolve(task, descriptor, params, route)

    def require_metrics(self, requested, cap):
        return caps.require_metrics(requested, cap, label=self.label)

    def contract_results(self, metrics, requested, cap):
        return caps.contract_results(metrics, requested, cap, label=self.label)

    def check_output(self, handle, out: Path):
        """Refuse a completed job's fetched output directory before its metrics are read (ValueError)."""

    def check_metrics(self, handle, metrics: dict, out: Path):
        """Refuse a completed job's raw metrics (ValueError)."""

    # -- tasks and parameters -------------------------------------------------------------------------------------------
    def _delegate(self, params=None, handle=None):
        """Handler for a delegated task on this endpoint, or None (plain rendered task)."""
        task = params.get("task") if params is not None else self._task_of(handle)
        factory = self.delegates.get(task)
        if factory is None or not factory.applies(self.ep):
            return None
        if task not in self._delegates:
            self._delegates[task] = factory.make(self)
        return self._delegates[task]

    def _task(self, params: Dict[str, Any]) -> Task:
        if not isinstance(params, dict) or any(not isinstance(k, str) for k in params):
            raise ValueError(f"{self.label}: params must be an object with string keys")
        name = params.get("task")
        if not isinstance(name, str) or name not in self.tasks:
            raise ValueError(f"{self.label}: unknown task {name!r}; choose from {sorted(self.tasks)}")
        t = self.tasks[name]
        extra = set(params) - set(t.params) - {"task"}
        missing = set(t.params) - set(params) - set(t.defaults)
        if extra or missing:
            raise ValueError(f"{self.label}: task {name!r} takes {list(t.params)}; extra {sorted(extra)}, "
                             f"missing {sorted(missing)}")
        return t

    def _parameters(self, params):
        t = self._task(params)
        p = self.validate_parameters(params["task"], params, t.params, t.defaults)
        if t.check is not None:
            t.check(dict(p))
        return {"task": params["task"], **p}

    def render(self, params: Dict[str, Any], handoff=None) -> Tuple[str, Resources]:
        """(job body, resources) of one point; `handoff` is a bound artifact of the kit's Handoff."""
        params = self._parameters(params)
        t = self._task(params)
        self.refuse_render(params)
        body = self.template(t, params)
        if handoff is not None:
            h = self.handoff
            if (h is None or (h.tasks and params["task"] not in h.tasks)
                    or self.handoff_placeholder not in body):
                raise ValueError(f"{self.label}: task does not support {h.noun if h else 'file'} handoff")
            setup = h.stage_shell(handoff) + self.handoff_suffix
        else:
            setup = ""
        body, residue = _substitute(body, self.substitutions(t, params, body), self.handoff_placeholder, setup)
        if any(s in residue for s in self.placeholders):
            raise ValueError(f"{self.label}: unfilled placeholder in task {params['task']!r}")
        res = t.resources_for(params)
        admit_resources(self.ep, res)
        return body, res

    # -- handoff --------------------------------------------------------------------------------------------------------
    @property
    def _key(self):
        return self.handoff.key if self.handoff is not None else "file"

    def _reference(self, files, inputs, params):
        if self.handoff is not None:
            return self.handoff.reference(files, inputs, params)
        if not isinstance(files, list) or not isinstance(inputs, list):
            raise ValueError(f"{self.label}: files and inputs must be lists")
        if files or inputs:
            raise ValueError(f"{self.label}: this kit takes no files or inputs")
        return None

    def _identity(self, artifact):
        return Handoff.identity(artifact)

    def _resolve(self, ref, saved=None):
        if self.handoff is None:
            if ref is not None or saved is not None:
                raise ValueError(f"{self.label}: this kit takes no files or inputs")
            return None
        return self.handoff.resolve(ref, saved=saved)

    # -- contract -------------------------------------------------------------------------------------------------------
    def _check_handle(self, name):
        if not isinstance(name, str) or not HANDLE.fullmatch(name):
            raise ValueError(f"{self.label}: bad handle {name!r}")

    def _admit(self, name, params, files, inputs, requested_metrics=None):
        self._check_handle(name)
        if not isinstance(params, dict) or any(not isinstance(k, str) for k in params):
            raise ValueError(f"{self.label}: params must be an object with string keys")
        ref = self._reference(files, inputs, params)
        if ref is not None and self.handoff.param:
            params = {**params, self.handoff.param: self.handoff.param_value}
        params, handler = self._admit_params(params)
        known = self._task_of(name)
        if known and known != params["task"]:
            raise ValueError(f"{self.label}: {name!r} already belongs to task {known!r}")
        rendered = None
        old = self._request(name)
        if old is None:
            if handler is not None:
                result = handler.check(name, params)
                if not result["ok"]:
                    raise ValueError(result["message"])
            else:
                rendered = self.render(params)
        if old is None and known and (ref is not None or requested_metrics is not None):
            raise ValueError(f"{self.label}: cannot attach a new contract to an already submitted legacy handle")
        cap = old["capabilities"] if old else self.capabilities(params["task"], params)
        names = self.require_metrics(requested_metrics, cap)
        if old is not None:
            self._resolve_request(name, params, ref, names, old)
            if handler is not None and hasattr(handler, "check_binding"):
                handler.check_binding(name, params, old[self._key])
        return params, handler, rendered, ref, cap, names

    def _request_path(self, name):
        return self.out_root.parent / "requests" / f"{name}.json"

    def _request(self, name):
        path = self._request_path(name)
        record = read_json(path)
        if record is None:
            if path.exists():
                raise ValueError(f"{self.label}: corrupt request record")
            return None
        if (not isinstance(record, dict) or record.get("schema_version") != 1
                or record.get("request_sha") != digest({k: v for k, v in record.items() if k != "request_sha"})):
            raise ValueError(f"{self.label}: corrupt request record")
        return record

    def _target(self):
        return {"endpoint": self.ep.name, **{k: str(getattr(self.ep, k, "")) for k in self.target_fields}}

    def _resolve_request(self, name, params, ref, names, old):
        if old is not None:
            if old["params"] != params or old["requested_metrics"] != names or old["target"] != self._target():
                raise ValueError(f"{self.label}: request differs from the bound parameters, metrics or endpoint")
            if self._identity(ref) != self._identity(old[self._key]):
                noun = self.handoff.noun if self.handoff is not None else "file"
                raise ValueError(f"{self.label}: {noun} differs from the bound request")
            return self._resolve(ref, saved=old[self._key])
        return self._resolve(ref)

    def check(self, name, params, files, inputs, requested_metrics=None) -> Dict[str, Any]:
        try:
            p, handler, rendered, ref, cap, names = self._admit(name, params, files, inputs, requested_metrics)
            old = self._request(name)
            artifact = self._resolve_request(name, p, ref, names, old)
            if artifact is not None and handler is None and old is None:
                self.render(p, artifact)
        except (ValueError, EndpointError) as e:
            return {"ok": False, "message": str(e)}
        result = {"ok": True, "message": ""}
        if requested_metrics is not None or ref is not None:
            result.update({"capabilities": old["capabilities"] if old else cap, self._key: self._identity(artifact)})
        return result

    def _task_of(self, handle) -> str:
        p = self.out_root.parent / "tasks" / f"{handle}.txt"
        return p.read_text().strip() if p.exists() else ""

    def submit(self, name, params, files, inputs, requested_metrics=None) -> Dict[str, Any]:
        p, handler, rendered, ref, cap, names = self._admit(name, params, files, inputs, requested_metrics)
        with submission_lock(self.out_root.parent / "requests", name):
            old = self._request(name)
            artifact = self._resolve_request(name, p, ref, names, old)
            record = old
            if record is None and (requested_metrics is not None or artifact is not None):
                if self._task_of(name):
                    raise ValueError(f"{self.label}: cannot attach a new contract to an already submitted legacy handle")
                if handler is None:
                    rendered = self.render(p, artifact)
                record = {"schema_version": 1, "params": p, "requested_metrics": names,
                          self._key: artifact, "capabilities": cap, "target": self._target(),
                          "body": rendered[0] if handler is None else None,
                          "resources": asdict(rendered[1]) if handler is None else None}
                record["request_sha"] = digest(record)
                durable_json(self._request_path(name), record)
            if handler is not None:
                self._record_task(name, p["task"])
                if artifact is not None:
                    return handler.submit(name, p, **{self._key: artifact})
                return handler.submit(name, p)
            script, res = rendered if record is None else (record["body"], self.resources_type(**record["resources"]))
            try:
                self.ep.submit(name, script, res)
            except EndpointError as e:
                raise ValueError(str(e)) from e
            self._record_task(name, p["task"])
        return {"handle": name}

    def _record_task(self, name, task):
        tdir = self.out_root.parent / "tasks"
        tdir.mkdir(parents=True, exist_ok=True)
        (tdir / f"{name}.txt").write_text(task)

    def status(self, handle) -> Dict[str, Any]:
        self._check_handle(handle)
        h = self._handler(handle)
        if h is not None:
            return h.status(handle)
        s = self.ep.status(handle)
        return {"state": s.state, "message": f"{s.site_state} {s.message}".strip(),
                "poll_ms": self.poll_ms if s.state == "working" else 0, "progress": None}

    def results(self, handle) -> Dict[str, Any]:
        self._check_handle(handle)
        result = self._results(handle)
        record = self._request(handle)
        if record is not None:
            result["metrics"], unavailable = self.contract_results(
                result["metrics"], record["requested_metrics"], record["capabilities"])
            result["metadata"]["unavailable_metrics"] = unavailable
            result["metadata"].update(requested_metrics=record["requested_metrics"],
                                       capabilities=record["capabilities"])
            key = self._key
            if record[key] is not None:
                ref = self.handoff.verify_result(self.out_root / handle / "out", record[key])
                # The handed-off FileRef comes first, so a caller forwarding files passes the reusable artifact on;
                # a task's data products stay after it, text diagnostics move to metadata.
                result["metadata"]["diagnostic_files"] = [f for f in result["files"] if f.get("kind") == "text"]
                result["files"] = [ref] + [f for f in result["files"] if f.get("kind") != "text"]
                result["metadata"][key] = self._identity(record[key])
        return result

    def _results(self, handle) -> Dict[str, Any]:
        h = self._handler(handle)
        if h is not None:
            return h.results(handle)
        s = self.ep.status(handle)
        if s.state != "completed":
            raise ValueError(f"{self.label}: {handle!r} is {s.state}, not completed")
        files = self.ep.fetch(handle, self.out_root)
        out = self.out_root / handle / "out"
        mpath = out / "metrics.json"
        if not mpath.exists():
            raise ValueError(f"{self.label}: {handle!r} wrote no out/metrics.json")
        self.check_output(handle, out)
        raw_metrics = json.loads(mpath.read_text())
        self.check_metrics(handle, raw_metrics, out)
        metrics = {k: float(v) for k, v in raw_metrics.items()}
        if hasattr(self.ep, "after_results"):      # e.g. launch the next queued job, or stop an idle server
            self.ep.after_results(handle)
        meta = {"endpoint": self.ep.name, "job_id": s.job_id, "site_state": s.site_state}
        code = out / self.code_file
        if code.is_file():                          # the code a job recorded it ran ("commit <sha>", ...)
            meta["code"] = dict(line.split(" ", 1) for line in code.read_text().splitlines() if " " in line)
        return {"metrics": metrics,
                "files": [{"name": p.name, "uri": p.resolve().as_uri(), "kind": "text"} for p in files
                          if p.suffix in self.text_suffixes],
                "metadata": meta}

    def cancel(self, handle) -> Dict[str, Any]:
        self._check_handle(handle)
        h = self._handler(handle)
        if h is not None:
            return h.cancel(handle)
        return {"state": self.ep.cancel(handle)}

    def describe(self) -> Dict[str, Any]:
        """Every task: parameter schema, defaults, required parameters, metrics and capability descriptor."""
        tasks = {}
        for name, task in self.tasks.items():
            takes = self.handoff is not None and (not self.handoff.tasks or name in self.handoff.tasks)
            spec = {"params": {k: v.describe() for k, v in self.schema(name, task.params).items()},
                    "defaults": dict(task.defaults), "required": sorted(set(task.params) - set(task.defaults)),
                    "file_kinds": [], "inputs_supported": takes, "validation_scope": SCOPE_TEXT}
            spec.update(self.describe_task(name, task))
            if takes:
                spec[f"{self._key}_contract"] = self.handoff.contract()
            tasks[name] = spec
        params = sorted({"task", *[p for t in self.tasks.values() for p in t.params]})
        metrics = sorted({m for spec in tasks.values() for m in spec["metrics"]})
        return {"params": params, "metrics": metrics, "accepts_lists": False,
                "parameter_schema_version": 1, "capabilities_schema_version": 1,
                "requested_metrics_supported": True, "tasks": tasks}


def make_server(kit: Kit, name: str = "kit", version: str = "1"):
    """An MCP server (stdio: ``make_server(kit).run("stdio")``) with the six contract tools. Needs the ``mcp``
    package (extra ``mcp``; the 1.x ``FastMCP`` or the 2.x ``MCPServer`` API, as in hependpoints.mcpserver),
    imported here only."""
    from .mcpserver import _sdk

    cls, v2 = _sdk()
    if v2:
        server = cls(name=name, version=version)
    else:                                            # 1.x FastMCP takes no version; its low-level server has one
        server = cls(name=name)
        low = getattr(server, "_mcp_server", None)
        if low is not None and hasattr(low, "version"):
            low.version = version

    @server.tool(structured_output=True)
    def submit(name: str, params: dict[str, Any], files: list[dict[str, Any]],
               inputs: list[dict[str, Any]], requested_metrics: list[str] | None = None) -> dict[str, Any]:
        return kit.submit(name, params, files, inputs, requested_metrics)

    @server.tool(structured_output=True)
    def status(handle: str) -> dict[str, Any]:
        return kit.status(handle)

    @server.tool(structured_output=True)
    def results(handle: str) -> dict[str, Any]:
        return kit.results(handle)

    @server.tool(structured_output=True)
    def check(name: str, params: dict[str, Any], files: list[dict[str, Any]],
              inputs: list[dict[str, Any]], requested_metrics: list[str] | None = None) -> dict[str, Any]:
        return kit.check(name, params, files, inputs, requested_metrics)

    @server.tool(structured_output=True)
    def describe() -> dict[str, Any]:
        return kit.describe()

    @server.tool(structured_output=True)
    def cancel(handle: str) -> dict[str, Any]:
        return kit.cancel(handle)

    return server
