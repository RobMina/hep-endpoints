"""DOE IRI facility API: a client (jobs and file operations by OpenAPI operation id), an endpoint, and a command line.

The IRI API (iri.science) exposes a facility's compute and storage resources over HTTPS with a bearer token: PSI/J
job specs (``launchJob``, ``getJob``, ``cancelJob``) and file operations that return a task to poll (``ls``,
``view``, ``mkdir``, ..., ``getTask``). Paths and verbs differ between facilities and API versions, so the client
reads the facility's OpenAPI document and calls operations by their ``operationId``: a file operation whose OpenAPI
entry has a request body gets its fields as JSON, otherwise as query parameters.

Configuration (arguments, else the environment; nothing facility-specific is built in):

  api_url            $HEPEP_IRI_API_URL            base URL of the facility's IRI API (required; https, except on
                                                   localhost, so the bearer token never travels in clear)
  openapi            $HEPEP_IRI_OPENAPI            URL or file of its OpenAPI document (default <api_url>/openapi.json)
  token / token_file $HEPEP_IRI_TOKEN_FILE         bearer token, or a file holding it (mode 600)
  token_command      $HEPEP_IRI_TOKEN_COMMAND      a command printing the token (last stdout line), run per request
                                                   (``token_timeout_s``, default 60 s); for tokens a helper refreshes
                                                   (for example a Globus token manager)
  compute_resource   $HEPEP_IRI_COMPUTE_RESOURCE   resource id of the compute system (jobs)
  storage_resource   $HEPEP_IRI_STORAGE_RESOURCE   resource id of the filesystem (ls, cat, job directories)
  endpoint only:     $HEPEP_IRI_WORKDIR (job directories on that filesystem, required), $HEPEP_IRI_ACCOUNT,
                     $HEPEP_IRI_QUEUE, $HEPEP_IRI_MAX_MINUTES (admission cap on the wall time)

Scripts travel inline (:func:`inline_spec`): some facilities implement neither file upload nor ``pre_launch``,
limit the arguments of ``/bin/bash`` and flatten newlines in ``bash -c`` strings, so the script is one base64 word
that is decoded to ``<directory>/<name>`` on the node and run from there. That ``bash -c`` argument is limited to
:data:`MAX_INLINE_BYTES` (120 KiB; Linux refuses a single argument over 128 KiB); a longer script is refused.

Resources map to PSI/J ``resources`` through ``job_resources`` (default :func:`default_job_resources`: one node, one
process with the requested cores and GPUs). ``Resources.gpu_type`` and ``mem_gb`` are not mapped by the default; a
facility that needs them passes its own ``job_resources``, and without one a ``gpu_type`` other than "" / "any" is
refused.

Command line (``python -m hependpoints.iri``):

  submit <jobspec.json>         launchJob on the compute resource; prints the response
  state <jobid>                 prints "<state> <exit_code>"
  wait <jobid> [maxsec]         polls state every 15 s until completed/failed/canceled or maxsec (default 280)
  cancel <jobid>                cancelJob
  cat <path> / ls <path>        view / ls on the storage resource (task polled until done)
  inline <template.json> <script> --out FILE [--args ...] [--export NAME ...] [--no-expand]
                                build an inline job spec; ``${NAME}`` in the template's values is expanded from the
                                environment first (:func:`expand_vars`; an unset or empty one is an error)
"""
from __future__ import annotations

import argparse
import base64
import copy
import json
import os
import re
import shlex
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from . import EndpointError, JobRecord, JobStatus, Resources, StateDir, site, spec_sha
from .environment import DEFAULT as DEFAULT_ENVIRONMENT, JobEnvironment
from .submission import submission_lock

USER_AGENT = "iri-api-client/1.0"   # the IRI reference client's agent; some facility front ends challenge others
FINAL = ("completed", "failed", "canceled")
TASK_FINAL = ("completed", "failed")
CONFIG_HINT = "see the hep-endpoints README, section iri"
TOKEN_TIMEOUT_S = 60.0
MAX_INLINE_BYTES = 120 * 1024       # the bash -c argument of an inline job; Linux MAX_ARG_STRLEN is 128 KiB
LOCAL_HOSTS = ("localhost", "127.0.0.1", "::1")   # where plain http is allowed (a local test server)


class IRIHTTPError(EndpointError):
    """An HTTP error answer of the API: ``code`` and the response ``body`` (bytes)."""

    def __init__(self, method: str, url: str, code: int, body: bytes):
        self.code, self.body = code, body
        super().__init__(f"iri: {method} {url} -> HTTP {code}: {body.decode(errors='replace')[:300]}")


def _urlopen(request, timeout):
    return urllib.request.urlopen(request, timeout=timeout)


class IRIClient:
    """Calls of one facility's IRI API. ``opener(request, timeout)`` (default urllib's urlopen) and ``openapi``
    (a dict, a URL or a file) are injectable for tests."""

    def __init__(self, api_url: Optional[str] = None, openapi: Any = None, token: Optional[str] = None,
                 token_file: Optional[str] = None, token_command: Optional[str] = None, timeout_s: float = 60.0,
                 opener: Optional[Callable] = None, user_agent: str = USER_AGENT, *,
                 token_timeout_s: float = TOKEN_TIMEOUT_S):
        self.api_url = (api_url or site.require("HEPEP_IRI_API_URL", hint=CONFIG_HINT)).rstrip("/")
        parts = urllib.parse.urlsplit(self.api_url)
        if not (parts.scheme == "https" or (parts.scheme == "http" and parts.hostname in LOCAL_HOSTS)):
            raise EndpointError(f"iri: api_url must be an https URL (plain http only on localhost), "
                                f"not {self.api_url!r}: the bearer token travels with each call")
        self.token_timeout_s = token_timeout_s
        self._openapi = openapi if openapi is not None else (site.setting("HEPEP_IRI_OPENAPI")
                                                            or self.api_url + "/openapi.json")
        self._spec: Optional[dict] = openapi if isinstance(openapi, dict) else None
        self.token = token
        self.token_file = token_file or site.setting("HEPEP_IRI_TOKEN_FILE")
        self.token_command = token_command or site.setting("HEPEP_IRI_TOKEN_COMMAND")
        self.timeout_s, self.opener, self.user_agent = timeout_s, opener or _urlopen, user_agent

    # -- OpenAPI ---------------------------------------------------------------------------------------------------
    def spec(self) -> dict:
        if self._spec is None:
            src = str(self._openapi)
            if re.match(r"https?://", src):
                req = urllib.request.Request(src, headers={"Accept": "application/json",
                                                           "User-Agent": self.user_agent}, method="GET")
                try:
                    with self.opener(req, self.timeout_s) as r:
                        self._spec = json.loads(r.read().decode("utf-8"))
                except urllib.error.HTTPError as e:
                    raise IRIHTTPError("GET", src, e.code, e.read() or b"") from None
                except (urllib.error.URLError, OSError) as e:
                    raise EndpointError(f"iri: GET {src} failed: {e}") from None
            else:
                self._spec = json.loads(Path(src).expanduser().read_text(encoding="utf-8"))
        return self._spec

    def operation(self, operation_id: str) -> Tuple[str, str, dict]:
        """(HTTP method, path template, operation object) of an operation id."""
        for path, methods in self.spec().get("paths", {}).items():
            for method, op in methods.items():
                if isinstance(op, dict) and op.get("operationId") == operation_id:
                    return method.upper(), path, op
        raise EndpointError(f"iri: operation {operation_id!r} is not in the API's OpenAPI document")

    def has(self, operation_id: str) -> bool:
        try:
            self.operation(operation_id)
            return True
        except EndpointError:
            return False

    # -- token -----------------------------------------------------------------------------------------------------
    def bearer(self) -> str:
        if self.token:
            return self.token
        if self.token_file:
            p = Path(self.token_file).expanduser()
            if not p.exists():
                raise EndpointError(f"iri: token file {p} does not exist")
            if p.stat().st_mode & 0o077:
                raise EndpointError(f"iri: {p} is readable by others; chmod 600 it")
            return p.read_text().strip()
        if self.token_command:
            try:
                r = subprocess.run(shlex.split(self.token_command), stdin=subprocess.DEVNULL, capture_output=True,
                                   text=True, timeout=self.token_timeout_s)
            except subprocess.TimeoutExpired:
                raise EndpointError(f"iri: token command timed out after {self.token_timeout_s:g} s") from None
            lines = [x.strip() for x in r.stdout.splitlines() if x.strip()]
            if r.returncode or not lines:
                raise EndpointError(f"iri: token command failed (rc {r.returncode}): {r.stderr.strip()[-300:]}")
            return lines[-1]
        raise site.SiteConfigError(f"set HEPEP_IRI_TOKEN_FILE or HEPEP_IRI_TOKEN_COMMAND ({CONFIG_HINT})")

    # -- calls -----------------------------------------------------------------------------------------------------
    def request(self, operation_id: str, path_params: Optional[Mapping[str, str]] = None,
                query: Optional[Mapping[str, Any]] = None, body: Any = None) -> Tuple[int, Dict[str, str], bytes]:
        """One call: (HTTP status, response headers, body bytes). IRIHTTPError on an HTTP error answer."""
        method, template, op = self.operation(operation_id)
        params = {k: str(v) for k, v in (path_params or {}).items()}
        missing = sorted(n for n in re.findall(r"\{([^{}]+)\}", template) if n not in params)
        if missing:
            raise EndpointError(f"iri: {operation_id}: missing path parameters {', '.join(missing)}")
        path = re.sub(r"\{([^{}]+)\}", lambda m: urllib.parse.quote(params[m.group(1)], safe=""), template)
        url = self.api_url + path
        q = {k: (str(v).lower() if isinstance(v, bool) else str(v)) for k, v in (query or {}).items()
             if v is not None}
        if q:
            url += "?" + urllib.parse.urlencode(q, quote_via=urllib.parse.quote, safe="/")
        headers = {"Accept": "application/json", "User-Agent": self.user_agent}
        security = op.get("security", self.spec().get("security"))
        data = None
        if body is not None:
            data = json.dumps(body).encode("utf-8")
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        if security:                               # never forwarded to a redirect target
            req.add_unredirected_header("Authorization", "Bearer " + self.bearer())
        try:
            with self.opener(req, self.timeout_s) as r:
                return r.status, dict(r.headers), r.read()
        except urllib.error.HTTPError as e:
            raise IRIHTTPError(method, url, e.code, e.read() or b"") from None
        except (urllib.error.URLError, OSError) as e:
            raise EndpointError(f"iri: {method} {url} failed: {e}") from None

    def call(self, operation_id: str, path_params=None, query=None, body=None) -> Any:
        """One call; the JSON answer parsed (None for an empty answer, text when it is not JSON)."""
        _, _, data = self.request(operation_id, path_params, query, body)
        if not data:
            return None
        try:
            return json.loads(data.decode("utf-8"))
        except ValueError:
            return data.decode("utf-8", errors="replace")

    # -- jobs ------------------------------------------------------------------------------------------------------
    def launch_job(self, resource: str, job_spec: dict) -> dict:
        """launchJob: the Job answer ({"id", "status", ...})."""
        return self.call("launchJob", {"resource_id": resource}, body=job_spec)

    def job_status(self, resource: str, job_id: str) -> dict:
        """getJob's ``status`` ({"state", "exit_code", "message", ...})."""
        return self.call("getJob", {"resource_id": resource, "job_id": job_id})["status"]

    def cancel_job(self, resource: str, job_id: str) -> Any:
        return self.call("cancelJob", {"resource_id": resource, "job_id": job_id})

    # -- file operations (tasks) -----------------------------------------------------------------------------------
    def task(self, task_id: str, polls: int = 30, poll_s: float = 2.0, sleep: Callable = time.sleep) -> dict:
        """getTask until completed or failed (at most `polls` calls `poll_s` apart); the task."""
        st = "?"
        for k in range(polls):
            out = self.call("getTask", {"task_id": task_id})
            st = out.get("status")
            if st in TASK_FINAL:
                return out
            if k + 1 < polls:
                sleep(poll_s)
        raise EndpointError(f"task {task_id} still {st}")

    def fs(self, operation_id: str, resource: str, path: str, polls: int = 30, poll_s: float = 2.0,
           sleep: Callable = time.sleep, **fields) -> dict:
        """A file operation on `resource` (fields as JSON body or query, as its OpenAPI entry says); the
        finished task."""
        _, _, op = self.operation(operation_id)
        fields = {"path": path, **{k: v for k, v in fields.items() if v is not None}}
        if "requestBody" in op:
            ans = self.call(operation_id, {"resource_id": resource}, body=fields)
        else:
            ans = self.call(operation_id, {"resource_id": resource}, query=fields)
        return self.task(ans["task_id"], polls, poll_s, sleep)

    def ls(self, resource: str, path: str, **kw) -> List[dict]:
        """Directory entries ({"name", "size", "last_modified", "type", ...}); EndpointError when the task failed."""
        t = self.fs("ls", resource, path, **kw)
        result = t.get("result")
        if t.get("status") != "completed" or not isinstance(result, dict) or "output" not in result:
            raise EndpointError(f"iri: ls {path}: {json.dumps(result)[:300]}")
        return list(result["output"])

    def view(self, resource: str, path: str, size: Optional[int] = None, offset: Optional[int] = None,
             **kw) -> str:
        """Text content of a file; EndpointError when the task failed or the file does not exist."""
        t = self.fs("view", resource, path, size=size, offset=offset, **kw)
        result = t.get("result")
        if t.get("status") != "completed" or not isinstance(result, dict) or "output" not in result:
            raise EndpointError(f"iri: view {path}: {json.dumps(result)[:300]}")
        out = result["output"]
        return out["content"] if isinstance(out, dict) else str(out)

    def mkdir(self, resource: str, path: str, parent: bool = True, **kw) -> dict:
        t = self.fs("mkdir", resource, path, parent=parent, **kw)
        if t.get("status") != "completed":
            raise EndpointError(f"iri: mkdir {path}: {json.dumps(t.get('result'))[:300]}")
        return t


def inline_spec(spec: Mapping[str, Any], body: str, name: str, args: Sequence[str] = (),
                exports: Optional[Mapping[str, str]] = None, mkdir: bool = False) -> dict:
    """A copy of the job spec `spec` that ships the bash script `body` inline, base64-encoded.

    The script is decoded to ``<spec.directory>/<name>`` on the node and run from there with ``exec bash``;
    ``exports`` (``export NAME=value`` lines) and ``args`` (one ``set --`` line) are inserted after its first line.
    ``executable`` and ``arguments`` of the spec are replaced (``/bin/bash -c <one line>``); ``mkdir`` creates the
    directory first. The directory must be a plain path: the API does not expand variables and the line does not
    quote it."""
    spec = copy.deepcopy(dict(spec))
    d = spec["directory"].rstrip("/")
    dest = f"{d}/{name}"
    head = [f"export {k}=" + shlex.quote(v) for k, v in (exports or {}).items()]
    if args:
        head.append("set -- " + " ".join(shlex.quote(a) for a in args))
    if head:
        lines = body.split("\n", 1)
        body = "\n".join([lines[0], *head, lines[1] if len(lines) > 1 else ""])
    b64 = base64.b64encode(body.encode()).decode()
    spec["executable"] = "/bin/bash"
    spec["arguments"] = ["-c", ("mkdir -p " + d + " && " if mkdir else "")
                         + f"cd {d} && echo {b64} | base64 -d > {dest} && exec bash {dest}"]
    return spec


_VAR = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")
_OTHER = re.compile(r"\$\{(?![A-Za-z_][A-Za-z0-9_]*\})")      # ${ not starting a plain ${NAME} (e.g. ${X:-d})


def expand_vars(spec: Any, env: Optional[Mapping[str, str]] = None) -> Any:
    """A copy of the job spec (or template) `spec` with every ``${NAME}`` in its string values replaced by
    ``env[NAME]`` (default os.environ), since the API expands no variables. Only the braced form is expanded, in
    values, never in keys; the values are substituted after the JSON is parsed, so a value with quotes or
    backslashes cannot change its structure. EndpointError naming every variable that is unset or empty, and for any
    other ``${`` form (``${X:-default}`` and the like are not supported, and the API would not expand them either)."""
    env = os.environ if env is None else env
    missing: List[str] = []
    other: List[str] = []

    def sub(m):
        value = env.get(m.group(1))
        if not value:
            missing.append(m.group(1))
            return m.group(0)
        return value

    def walk(x):
        if isinstance(x, str):
            if _OTHER.search(x):
                other.append(x)
            return _VAR.sub(sub, x)
        if isinstance(x, list):
            return [walk(v) for v in x]
        if isinstance(x, dict):
            return {k: walk(v) for k, v in x.items()}
        return x

    out = walk(spec)
    if other:
        raise EndpointError(f"iri: the job spec uses an unsupported ${{...}} form (only ${{NAME}}): {other[0]!r}")
    if missing:
        names = ", ".join(sorted(set(missing)))
        raise EndpointError(f"iri: the job spec uses unset variables: {names} (set them, e.g. from your site file)")
    return out


def map_state(state: str, exit_code: Any = None) -> str:
    """PSI/J job state (new, queued, held, active, completed, failed, canceled) -> endpoint state."""
    if state == "completed":
        return "completed" if exit_code in (None, 0, "0") else "failed"
    if state == "failed":
        return "failed"
    if state == "canceled":
        return "cancelled"
    return "working"


_PLAIN_PATH = re.compile(r"/[A-Za-z0-9_./+-]*")


def default_job_resources(r: Resources) -> dict:
    """PSI/J resources of one job: one node, one process with the requested cores and GPUs. Facilities that
    allocate whole nodes (and refuse finer fields) take a ``job_resources`` that returns ``{"node_count": 1}``."""
    out = {"node_count": 1, "processes_per_node": 1, "cpu_cores_per_process": r.cores}
    if r.gpus:
        out["gpu_cores_per_process"] = r.gpus
    return out


class IRIEndpoint:
    """Jobs on a facility's compute resource through its IRI API (submit / status / fetch / cancel).

    Layout on the storage resource: ``<workdir>/<handle>/{job.sh, job.out, job.err, out/}``; the job script writes
    its results under ``$<PREFIX>_OUT``. The job directory is made with the ``mkdir`` file operation, the script is
    shipped inline (:func:`inline_spec`), and the job id is recorded locally, so a restarted caller finds its jobs.
    Before the launch call a pending record is written: if the answer is lost, a retry refuses to launch again
    (there is no scheduler comment to reconcile by) and names the job to look for. ``fetch`` copies ``out/`` (and
    job.out, job.err) with ``ls`` and ``view``, so it brings back text files; larger or binary outputs stay on the
    facility storage (read them there, or move them with the facility's transfer service)."""

    COMPUTE_VARS = ("HEPEP_IRI_COMPUTE_RESOURCE",)
    STORAGE_VARS = ("HEPEP_IRI_STORAGE_RESOURCE",)
    WORKDIR_VARS = ("HEPEP_IRI_WORKDIR",)
    ACCOUNT_VARS = ("HEPEP_IRI_ACCOUNT",)
    QUEUE_VARS = ("HEPEP_IRI_QUEUE",)
    MAX_MINUTES_VARS = ("HEPEP_IRI_MAX_MINUTES",)
    CONFIG_HINT = CONFIG_HINT

    def __init__(self, client: Optional[IRIClient] = None, compute_resource: Optional[str] = None,
                 storage_resource: Optional[str] = None, workdir: Optional[str] = None,
                 account: Optional[str] = None, queue: Optional[str] = None,
                 custom_attributes: Optional[Mapping[str, Any]] = None,
                 job_resources: Callable[[Resources], dict] = default_job_resources,
                 max_minutes: Optional[float] = None, state_dir: str | Path | None = None,
                 environment: Optional[JobEnvironment] = None, name: str = "iri", task_polls: int = 30,
                 task_poll_s: float = 2.0, sleep: Callable[[float], None] = time.sleep, **client_kw):
        self.name = name
        self.client = client or IRIClient(**client_kw)
        self.compute = compute_resource or site.require(*self.COMPUTE_VARS, hint=self.CONFIG_HINT)
        self.storage = storage_resource or site.require(*self.STORAGE_VARS, hint=self.CONFIG_HINT)
        self.workdir = (workdir or site.require(*self.WORKDIR_VARS, hint=self.CONFIG_HINT)).rstrip("/")
        if not _PLAIN_PATH.fullmatch(self.workdir):
            raise EndpointError(f"{name}: workdir must be an absolute plain path (letters, digits, _ . / + -)")
        self.account = account or self._first(self.ACCOUNT_VARS)
        self.queue = queue or self._first(self.QUEUE_VARS)
        self.custom_attributes = dict(custom_attributes or {})
        self.job_resources = job_resources
        env_max = self._first(self.MAX_MINUTES_VARS)
        self.max_minutes = float(env_max) if max_minutes is None and env_max else max_minutes
        self.env = environment or DEFAULT_ENVIRONMENT
        self.state = StateDir(Path(state_dir).expanduser() if state_dir is not None else site.state_dir(name))
        self.task_polls, self.task_poll_s, self.sleep = task_polls, task_poll_s, sleep

    @staticmethod
    def _first(names) -> Optional[str]:
        for n in names:
            v = site.setting(n)
            if v:
                return v
        return None

    def _dir(self, handle: str) -> str:
        return f"{self.workdir}/{handle}"

    def _fs_kw(self):
        return {"polls": self.task_polls, "poll_s": self.task_poll_s, "sleep": self.sleep}

    def body(self, handle: str, script: str) -> str:
        """The job script: exports of the job and output directories, the output directory, preamble, script."""
        d = self._dir(handle)
        return (f"#!/bin/bash\nexport {self.env.job_dir_var}={d} {self.env.out_var}={d}/out\n"
                f"umask 077\nmkdir -p \"${self.env.out_var}\"\n" + self.env.preamble + script)

    def job_name(self, handle: str) -> str:
        """The PSI/J job name of a handle (``<job_prefix>_<handle>``, cut to 60 characters)."""
        return f"{self.env.job_prefix}_{handle}"[:60]

    def job_spec(self, handle: str, script: str, resources: Resources) -> dict:
        """The PSI/J job spec sent to launchJob (script inline). EndpointError when the inline ``bash -c`` argument
        would exceed :data:`MAX_INLINE_BYTES`. Resources go through ``job_resources``; the default maps cores and
        GPUs only (not ``gpu_type`` or ``mem_gb``)."""
        d = self._dir(handle)
        attributes: Dict[str, Any] = {"duration": int(resources.minutes) * 60}
        if self.queue:
            attributes["queue_name"] = self.queue
        if self.account:
            attributes["account"] = self.account
        if self.custom_attributes:
            attributes["custom_attributes"] = dict(self.custom_attributes)
        spec = {"name": self.job_name(handle), "directory": d, "stdout_path": f"{d}/job.out",
                "stderr_path": f"{d}/job.err", "resources": self.job_resources(resources), "attributes": attributes}
        spec = inline_spec(spec, self.body(handle, script), "job.sh", mkdir=True)
        size = len(spec["arguments"][-1].encode())
        if size > MAX_INLINE_BYTES:
            raise EndpointError(f"{self.name}: the inline job script of {handle!r} makes a {size // 1024} KiB "
                                f"'bash -c' argument, over the {MAX_INLINE_BYTES // 1024} KiB limit (Linux refuses "
                                "one argument over 128 KiB); ship large inputs separately and keep the script small")
        return spec

    def admit_resources(self, resources: Resources) -> None:
        """The configured wall-time cap, and no GPU type the job resources cannot express (the default
        ``job_resources`` maps no ``gpu_type``), without contacting the facility."""
        if self.max_minutes is not None and resources.minutes > self.max_minutes:
            raise EndpointError(f"{self.name}: {resources.minutes} min exceeds max_minutes {self.max_minutes:g}")
        gpu_type = getattr(resources, "gpu_type", "")
        if gpu_type not in (None, "", "any") and self.job_resources is default_job_resources:
            raise EndpointError(f"{self.name}: gpu_type {gpu_type!r} is not mapped to PSI/J resources by default; "
                                "pass a job_resources that requests it, or ask for gpu_type '' (any)")

    def submit(self, handle: str, script: str, resources: Resources) -> JobRecord:
        """Submit (idempotent per handle: the same script and resources return the same record)."""
        sha = spec_sha(script, resources)
        with submission_lock(self.state.root, handle):
            old = self.state.get(handle)
            if old is not None:
                if old.spec_sha != sha:
                    raise EndpointError(f"{handle!r} was already submitted with a different script or resources")
                if not old.job_id:
                    raise EndpointError(f"{handle!r}: an earlier launch got no answer; look for job "
                                        f"{self.job_name(handle)} on the facility before anything else "
                                        "(no automatic resubmission)")
                return old
            self.admit_resources(resources)
            spec = self.job_spec(handle, script, resources)
            d = self._dir(handle)
            self.client.mkdir(self.storage, d + "/out", parent=True, **self._fs_kw())
            rec = JobRecord(handle, sha, "", d, time.time(), resources.__dict__.copy())
            self.state.put(rec)                    # the fence: a lost answer is never relaunched blindly
            try:
                job = self.client.launch_job(self.compute, spec)
            except IRIHTTPError as exc:
                if 400 <= exc.code < 500:          # a definitive refusal: nothing was launched, a retry may launch
                    self.state.delete(handle)
                raise                              # transport errors and 5xx keep the fence
            job_id = str((job or {}).get("id") or "")
            if not job_id:
                raise EndpointError(f"{handle!r}: launchJob answered without a job id: {json.dumps(job)[:300]}")
            rec.job_id = job_id
            self.state.put(rec)
            return rec

    def _record(self, handle: str) -> JobRecord:
        rec = self.state.get(handle)
        if rec is None or not rec.job_id:
            raise EndpointError(f"{self.name}: no job {handle!r}")
        return rec

    def status(self, handle: str) -> JobStatus:
        rec = self._record(handle)
        if rec.final:
            return JobStatus(**rec.final)
        s = self.client.job_status(self.compute, rec.job_id)
        st, code = s.get("state", ""), s.get("exit_code")
        state = map_state(st, code)
        msg = f"{st} exit {code}" + (f": {s['message']}" if s.get("message") else "")
        js = JobStatus(state, msg, st, rec.job_id)
        if state != "working":
            rec.final = js.__dict__.copy()
            self.state.put(rec)
        return js

    def _walk(self, path: str) -> List[Tuple[str, dict]]:
        out = []
        for e in self.client.ls(self.storage, path, **self._fs_kw()):
            name = e.get("name", "").rsplit("/", 1)[-1]
            if name in ("", ".", ".."):
                continue
            full = f"{path}/{name}"
            if str(e.get("type", "")).lower() in ("d", "dir", "directory"):
                out += self._walk(full)
            else:
                out.append((full, e))
        return out

    def fetch(self, handle: str, dest: Path) -> List[Path]:
        """Copy <dir>/out and job.out, job.err (text, through ``view``) into dest/<handle>/; the local files."""
        rec = self._record(handle)
        d = rec.remote_dir
        files = self._walk(d + "/out")
        names = {e.get("name", "").rsplit("/", 1)[-1] for e in self.client.ls(self.storage, d, **self._fs_kw())}
        files += [(f"{d}/{n}", {}) for n in ("job.out", "job.err") if n in names]
        target = Path(dest) / handle
        got = []
        for remote, entry in files:
            rel = remote[len(d) + 1:]
            local = (target / rel).resolve()
            if target.resolve() not in local.parents:
                raise EndpointError(f"{self.name}: refusing to write {rel!r} outside {target}")
            local.parent.mkdir(parents=True, exist_ok=True)
            local.write_text(self.client.view(self.storage, remote, size=entry.get("size"), **self._fs_kw()))
            got.append(local)
        return sorted(got)

    def cancel(self, handle: str) -> str:
        rec = self._record(handle)
        st = self.status(handle)
        if st.state != "working":
            return st.state
        self.client.cancel_job(self.compute, rec.job_id)
        rec.final = JobStatus("cancelled", "cancelled by the caller", "canceled", rec.job_id).__dict__.copy()
        self.state.put(rec)
        return "cancelled"


# -- command line ------------------------------------------------------------------------------------------------
def _print_answer(headers: Mapping[str, str], data: bytes) -> None:
    """As the IRI reference client prints an answer: JSON pretty-printed (indent 2) when the answer's
    ``Content-Type`` header (that spelling, as the reference client reads it) says JSON, anything else as text."""
    if not data:
        return
    ctype = headers.get("Content-Type", "")
    if "application/json" in ctype:
        print(json.dumps(json.loads(data.decode("utf-8")), indent=2))
    else:
        print(data.decode("utf-8", errors="replace"))


def _state_line(client: IRIClient, resource: str, job_id: str) -> str:
    s = client.job_status(resource, job_id)
    return f"{s['state']} {s.get('exit_code')}"


def wait(client: IRIClient, resource: str, job_id: str, max_s: float = 280, poll_s: float = 15,
         clock: Callable[[], float] = time.time, sleep: Callable[[float], None] = time.sleep,
         out=None) -> str:
    """Print "<HH:MM:SS> <state> <exit_code>" every `poll_s` until a final state or `max_s`; the last state line."""
    out = out or sys.stdout
    end = clock() + max_s
    st = ""
    while True:
        try:
            st = _state_line(client, resource, job_id)
        except EndpointError as exc:
            print(f"error: {exc}", file=sys.stderr)
            st = ""
        print(f"{time.strftime('%H:%M:%S', time.localtime(clock()))} {st}", file=out, flush=True)
        if st.startswith(FINAL):
            return st
        if clock() >= end:
            print("still running; call wait again", file=out, flush=True)
            return st
        sleep(poll_s)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m hependpoints.iri", description=__doc__.split("\n")[0])
    p.add_argument("--api-url", help="$HEPEP_IRI_API_URL")
    p.add_argument("--openapi", help="$HEPEP_IRI_OPENAPI (URL or file; default <api-url>/openapi.json)")
    p.add_argument("--compute", help="compute resource id ($HEPEP_IRI_COMPUTE_RESOURCE)")
    p.add_argument("--storage", help="storage resource id ($HEPEP_IRI_STORAGE_RESOURCE)")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("submit", help="launchJob with a job spec file").add_argument("jobspec")
    sub.add_parser("state", help="'<state> <exit_code>' of a job").add_argument("jobid")
    w = sub.add_parser("wait", help="poll a job until it ends or maxsec")
    w.add_argument("jobid")
    w.add_argument("maxsec", nargs="?", type=float, default=280)
    sub.add_parser("cancel", help="cancelJob").add_argument("jobid")
    sub.add_parser("cat", help="print a text file of the storage resource").add_argument("path")
    sub.add_parser("ls", help="list a directory of the storage resource").add_argument("path")
    i = sub.add_parser("inline", help="build a job spec that ships a local script inline")
    i.add_argument("template", help="job spec JSON (directory, stdout/stderr, resources, attributes)")
    i.add_argument("script", help="local bash script to ship")
    i.add_argument("--out", required=True)
    i.add_argument("--args", nargs="*", default=[], help="positional arguments for the script")
    i.add_argument("--export", action="append", default=[], metavar="NAME",
                   help="export this variable's current value at the top of the shipped script (when set)")
    i.add_argument("--no-expand", dest="expand", action="store_false",
                   help="keep ${NAME} in the template's values (default: expand from the environment; unset ones "
                        "are an error)")
    return p


def main(argv=None, client: Optional[IRIClient] = None) -> int:
    a = build_parser().parse_args(argv)
    if a.cmd == "inline":
        spec = json.loads(Path(a.template).read_text())
        try:
            spec = expand_vars(spec) if a.expand else spec
        except EndpointError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        exports = {n: os.environ[n] for n in a.export if os.environ.get(n)}
        out = inline_spec(spec, Path(a.script).read_text(), os.path.basename(a.script), a.args, exports)
        with open(a.out, "w") as f:
            json.dump(out, f, indent=1)
        return 0
    try:
        client = client or IRIClient(api_url=a.api_url, openapi=a.openapi)
        if a.cmd in ("submit", "state", "wait", "cancel"):
            compute = a.compute or site.require("HEPEP_IRI_COMPUTE_RESOURCE", hint=CONFIG_HINT)
        else:
            storage = a.storage or site.require("HEPEP_IRI_STORAGE_RESOURCE", hint=CONFIG_HINT)
        if a.cmd == "submit":
            spec = json.loads(Path(a.jobspec).read_text(encoding="utf-8"))
            _, headers, data = client.request("launchJob", {"resource_id": compute}, body=spec)
            _print_answer(headers, data)
        elif a.cmd == "state":
            print(_state_line(client, compute, a.jobid))
        elif a.cmd == "wait":
            wait(client, compute, a.jobid, a.maxsec)
        elif a.cmd == "cancel":
            _, headers, data = client.request("cancelJob", {"resource_id": compute, "job_id": a.jobid})
            _print_answer(headers, data)
        elif a.cmd == "cat":
            t = client.fs("view", storage, a.path)
            r = t["result"]
            print(r["output"]["content"] if "output" in r else "NOFILE " + json.dumps(r)[:300])
        elif a.cmd == "ls":
            t = client.fs("ls", storage, a.path)
            for e in t["result"]["output"]:
                print(f"{e['size']:>10} {e['last_modified']} {e['name']}")
    except IRIHTTPError as exc:
        print(f"HTTP {exc.code}", file=sys.stderr)
        if exc.body:
            try:
                print(json.dumps(json.loads(exc.body.decode("utf-8")), indent=2), file=sys.stderr)
            except ValueError:
                print(exc.body.decode("utf-8", errors="replace"), file=sys.stderr)
        return 1
    except (EndpointError, site.SiteConfigError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
