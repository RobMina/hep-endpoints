"""Fermilab EAF (Elastic Analysis Facility): an endpoint that runs jobs in the user's JupyterHub server on an A100 MIG
slice, driven from an FNAL interactive host with a hub API token.

EAF has no batch queue and no ssh: one server per user, holding one MIG slice (1g.10gb, 2g.20gb or 4g.40gb). A job is
a script started detached in a server terminal (websocket); it reads its inputs in place from FNAL storage and writes
``<workdir>/<handle>/{job.sh, job.log, job.pid, job.done, out/}`` on storage that EAF and the controlling host both
mount (under ``shared_prefix``), which that host reads directly: no transfer. The adapter

* starts the server when none runs, trying slices in ``slices`` order (largest first by default; a slice that does not
  become ready within ``start_timeout_s`` counts as unavailable and its spawn is cancelled), and reports "no capacity"
  when none starts;
* runs one job at a time (one slice per user) and queues the rest: a submit while a job runs is recorded as queued
  (state ``working``, message "queued") and launched, oldest first, by the next ``status`` call that finds the slice
  free, so the points of a batch run back to back on one slice;
* keeps the server alive while jobs run: every ``status`` call posts user activity to the hub (the idle culler counts
  only activity) and jobs write a heartbeat; ``max_age_s`` (if the hub enforces one) refuses jobs whose wall time
  would outlive the server, and a job that dies with its server is reported ``failed`` with that reason;
* maps states from the files: ``job.done`` holds the exit code; no ``job.done`` and a live server is ``working``;
  no ``job.done`` and no server, or a job past its wall time, is ``failed``;
* cancels by killing the job's process group (``job.pid``), not the server (a queued job is just dropped);
* can also list the hub's spawn-form choices (``profiles``) and start the server by hand with chosen spawner
  options (``start_server``); a server started that way is used by later submits, and ``stop_idle`` (a
  ``stop-idle`` cron included) stops it like any server with no job running or queued, so start it just before
  submitting (``stop`` stops it at once);
* stops the server when it falls idle: ``after_results`` and ``status`` stop it once no job runs or waits and
  ``linger_s`` (default 120 s) have passed since the last job ended; ``stop_idle`` does the same at once
  (``python -m hependpoints.eaf stop-idle``, or a cron).

Configuration (arguments, else the environment):

  workdir         $HEPEP_EAF_WORKDIR         job directories, under shared_prefix (required)
  shared_prefix   $HEPEP_EAF_SHARED_PREFIX   storage prefix mounted by EAF and by the controlling host (required)
  token_file      $HEPEP_EAF_TOKEN_FILE, else $EAF_TOKEN_FILE   hub API token, mode 600 (needed for hub calls)
  hub             $HEPEP_EAF_HUB             default https://analytics-hub.fnal.gov
  linger_s        $HEPEP_EAF_LINGER_S, else $EAF_LINGER_S    default 120
  max_age_s       $HEPEP_EAF_MAX_AGE_S, else $EAF_MAX_AGE_S  server lifetime cap, if the hub enforces one
  state_dir       $HEPEP_STATE_DIR/<name>    local job records (default ~/.hependpoints/eaf)
  environment     JobEnvironment             variable prefix, preamble, and the ``runtime`` hook (``runtime()``)
  profile, image  the hub spawner profile and the GPU image pattern (FNAL EAF defaults below)

A missing required setting raises hependpoints.site.SiteConfigError naming it. ``hub_client`` is injectable for
tests (see FakeHub in the tests). Subclasses may read other variable names by overriding the *_VARS attributes, and
point the idle watcher at their own module with WATCHER_MODULE.
"""
from __future__ import annotations

import json
from html.parser import HTMLParser
import os
import shlex
import ssl
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

from . import EndpointError, JobRecord, JobStatus, Resources, StateDir, site, spec_sha
from .environment import DEFAULT as DEFAULT_ENVIRONMENT, JobEnvironment

PROFILE = "fife-sl7-unpriv-gpu-a100"
IMAGE = "fife-al9-unpriv-htcondor-gpu-a100-{gb}gb"
SLICE_GB = {"4g.40gb": 40, "2g.20gb": 20, "1g.10gb": 10}
HUB = "https://analytics-hub.fnal.gov"


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Never follow a redirect: urllib would resend the Authorization header to wherever it points."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _open(req: urllib.request.Request, timeout: float):
    """urlopen without redirects (a 3xx arrives as an HTTPError); replaced in tests."""
    opener = urllib.request.build_opener(urllib.request.HTTPSHandler(context=ssl.create_default_context()),
                                         _NoRedirect())
    return opener.open(req, timeout=timeout)


class HubClient:
    """The JupyterHub REST calls the endpoint needs (token auth), plus terminal stdin over a websocket."""

    def __init__(self, hub: str, token_file: str, timeout_s: float = 60.0):
        self.hub, self.token_file, self.timeout_s = hub.rstrip("/"), token_file, timeout_s

    def _token(self) -> str:
        if not self.token_file or not os.path.exists(self.token_file):
            raise EndpointError("eaf: no hub token file (HEPEP_EAF_TOKEN_FILE); make one at <hub>/hub/token")
        if os.stat(self.token_file).st_mode & 0o077:
            raise EndpointError(f"eaf: {self.token_file} is readable by others; chmod 600 it")
        return open(self.token_file).read().strip()

    def call(self, method: str, path: str, body: Optional[dict] = None, raw: bool = False):
        """(HTTP status, decoded JSON body or None); with ``raw`` the body as text. Redirects are not followed (the
        token must not travel with them): a 3xx is an EndpointError naming the target path."""
        req = urllib.request.Request(self.hub + path, method=method,
                                     data=None if body is None else json.dumps(body).encode(),
                                     headers={"Authorization": "token " + self._token(),
                                              "Content-Type": "application/json"})
        try:
            with _open(req, self.timeout_s) as r:
                data = r.read()
                if raw:
                    return r.status, data.decode(errors="replace")
                return r.status, (json.loads(data) if data else None)
        except urllib.error.HTTPError as e:
            if 300 <= e.code < 400:
                to = urllib.parse.urlsplit(e.headers.get("Location", "") if e.headers else "").path or "?"
                raise EndpointError(f"eaf: {method} {path} -> HTTP {e.code} redirect to {to} (not followed)")
            raise EndpointError(f"eaf: {method} {path} -> HTTP {e.code}: {e.read().decode(errors='replace')[:300]}")
        except (urllib.error.URLError, TimeoutError) as e:
            raise EndpointError(f"eaf: {method} {path} failed: {e} (EAF is reachable only from the FNAL network)")

    def user(self) -> dict:
        return self.call("GET", "/hub/api/user")[1]

    def server(self) -> Optional[dict]:
        return (self.user().get("servers") or {}).get("")

    def start(self, options: dict) -> None:
        self.call("POST", f"/hub/api/users/{self.user()['name']}/server", options)

    def stop(self) -> None:
        self.call("DELETE", f"/hub/api/users/{self.user()['name']}/server")

    def user_name(self) -> str:
        return self.user()["name"]

    def spawn_page(self) -> str:
        """The HTML of the user's spawn page (the form whose fields are the spawner's user_options). The hub shows it
        only while the user has no server (else it redirects to the server); on a hub without an options form,
        opening it starts the server."""
        return self.call("GET", f"/hub/spawn/{self.user_name()}", raw=True)[1]

    def send(self, line: str) -> None:
        """Type one line into a new server terminal (needs the optional websocket-client package)."""
        import websocket
        s = self.server()
        if not (s and s.get("ready")):
            raise EndpointError("eaf: no running server")
        _, term = self.call("POST", s["url"] + "api/terminals", {})
        url = self.hub.replace("https://", "wss://") + s["url"] + f"terminals/websocket/{term['name']}"
        ws = websocket.create_connection(url, header=["Authorization: token " + self._token()], timeout=30)
        try:
            ws.send(json.dumps(["stdin", line + "\r"]))
            time.sleep(2)
        finally:
            ws.close()


class _SpawnForm(HTMLParser):
    """Collects the choosable fields of a spawn page; see :func:`spawn_fields`."""

    INPUT_TYPES = ("radio", "checkbox", "hidden")

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.fields: List[dict] = []
        self.labels: Dict[str, List[str]] = {}
        self._select: Optional[str] = None
        self._in_select = False
        self._open: Optional[dict] = None          # the field whose own text is being read
        self._label: Optional[str] = None          # the ``for`` of the <label> being read
        self._label_depth = 0                      # <label>s open inside it

    def _add(self, tag: str, at: Dict[str, str]) -> None:
        f = {"tag": tag, **{k: at[k] for k in ("type", "name", "value", "id") if at.get(k) is not None}}
        f.update({flag: True for flag in ("checked", "selected") if flag in at})
        f["label"] = ""
        if self._label is not None and at.get("id") == self._label:
            f["_in_label"] = True                  # its <label for=...> wraps it: that text names it
        self.fields.append(f)
        self._open = f

    def handle_starttag(self, tag, attrs):
        at = {k: ("" if v is None else v) for k, v in attrs}
        self._open = None
        if tag == "select":
            self._select, self._in_select = at.get("name"), True
            self._add("select", at)
        elif tag == "option":
            if "name" not in at and self._select is not None:
                at["name"] = self._select
            self._add("option", at)
        elif tag == "input" and at.get("type", "text").lower() in self.INPUT_TYPES:
            if not (at["type"].lower() == "hidden" and at.get("name") == "_xsrf"):     # the form's CSRF token
                self._add("input", dict(at, type=at["type"].lower()))
        elif tag == "label":
            if self._label is not None:
                self._label_depth += 1
            elif at.get("for"):
                self._label = at["for"]
                self.labels.setdefault(self._label, [])

    def handle_startendtag(self, tag, attrs):      # <input ... />: its label may follow it
        self.handle_starttag(tag, attrs)

    def handle_endtag(self, tag):
        if tag == "select":
            self._select, self._in_select = None, False
        elif tag == "label" and self._label is not None:
            if self._label_depth:
                self._label_depth -= 1
            else:
                self._label = None
        if tag != "input":
            self._open = None

    def handle_data(self, data):
        if self._open is not None:
            self._open["label"] += data
        if self._label is not None and not self._in_select:      # a wrapped <select>'s options are not its name
            self.labels[self._label].append(data)


def spawn_fields(page: str) -> List[dict]:
    """The choosable fields of a JupyterHub spawn page, in page order: each <select>, <option> and radio, checkbox or
    hidden <input> as ``{"tag", "type"?, "name"?, "value"?, "id"?, "checked"?, "selected"?, "label"}``. An option
    takes its <select>'s name; a field's label is its own text, else the text of the ``<label for=...>`` naming its id
    (whitespace collapsed, at most 200 characters; a label that wraps its field names it whole). The form's CSRF
    token (hidden ``_xsrf``) is left out. The ``name``/``value`` pairs are what the form posts; they are the
    spawner's user_options (the ``key=value`` arguments of a manual start) when its ``options_from_form`` passes
    form fields through, as profile-list spawners do."""
    form = _SpawnForm()
    form.feed(page)
    form.close()
    for f in form.fields:
        text = " ".join(f["label"].split())
        wrapped = f.pop("_in_label", False)
        if (wrapped or not text) and f.get("id") in form.labels:
            text = " ".join("".join(form.labels[f["id"]]).split())
        f["label"] = text[:200]
    return form.fields


def parse_options(items: Sequence[str]) -> Dict[str, str]:
    """``key=value`` words as a spawner user_options dict; a word without ``=`` or with an empty key is a ValueError,
    and so is a key given twice."""
    out: Dict[str, str] = {}
    for item in items:
        key, sep, value = item.partition("=")
        key = key.strip()
        if not sep or not key:
            raise ValueError(f"eaf: start option {item!r} is not key=value")
        if key in out:
            raise ValueError(f"eaf: start option {key!r} given twice")
        out[key] = value
    return out


def slice_of(options: Optional[dict]) -> str:
    img = (options or {}).get("imagegpu", "")
    for name, gb in SLICE_GB.items():
        if img.endswith(f"-{gb}gb"):
            return name
    return ""


class EAFEndpoint:
    WORKDIR_VARS = ("HEPEP_EAF_WORKDIR",)
    SHARED_PREFIX_VARS = ("HEPEP_EAF_SHARED_PREFIX",)
    TOKEN_VARS = ("HEPEP_EAF_TOKEN_FILE", "EAF_TOKEN_FILE")
    LINGER_VARS = ("HEPEP_EAF_LINGER_S", "EAF_LINGER_S")
    MAX_AGE_VARS = ("HEPEP_EAF_MAX_AGE_S", "EAF_MAX_AGE_S")
    CONFIG_HINT = site.DEFAULT_HINT
    WATCHER_MODULE = "hependpoints.eaf"

    def __init__(self, workdir: str | None = None, shared_prefix: str | None = None,
                 state_dir: str | Path | None = None, token_file: Optional[str] = None, hub: str | None = None,
                 slices: Sequence[str] = ("4g.40gb", "2g.20gb", "1g.10gb"),
                 start_timeout_s: float = 420.0, poll_s: float = 10.0, hub_client: Optional[HubClient] = None,
                 linger_s: Optional[float] = None, max_age_s: Optional[float] = None,
                 clock: Callable[[], float] = time.time, sleep: Callable[[float], None] = time.sleep,
                 name: str = "eaf", environment: Optional[JobEnvironment] = None, profile: str = PROFILE,
                 image: str = IMAGE, **_ignored):
        self.name = name
        self.workdir = (workdir or site.require(*self.WORKDIR_VARS, hint=self.CONFIG_HINT)).rstrip("/")
        self.shared_prefix = shared_prefix or site.require(*self.SHARED_PREFIX_VARS, hint=self.CONFIG_HINT)
        if not self.workdir.startswith(self.shared_prefix):
            raise EndpointError(f"eaf: workdir must be under {self.shared_prefix} (shared by EAF and the host)")
        bad = [s for s in slices if s not in SLICE_GB]
        if bad or not slices:
            raise EndpointError(f"eaf: unknown slices {bad}; choose from {list(SLICE_GB)}")
        self.slices = tuple(slices)
        self.profile, self.image = profile, image
        self.env = environment or DEFAULT_ENVIRONMENT
        self.state = StateDir(Path(state_dir).expanduser() if state_dir is not None else site.state_dir(name))
        self.hub = hub_client or HubClient(hub or site.setting("HEPEP_EAF_HUB", HUB),
                                           token_file or self._first(self.TOKEN_VARS) or "")
        self.start_timeout_s, self.poll_s = start_timeout_s, poll_s
        self.clock, self.sleep = clock, sleep
        self.linger_s = float(self._first(self.LINGER_VARS) or 120 if linger_s is None else linger_s)
        env_age = self._first(self.MAX_AGE_VARS)
        self.max_age_s = float(env_age) if max_age_s is None and env_age else max_age_s

    @staticmethod
    def _first(names) -> Optional[str]:
        for n in names:
            v = site.setting(n)
            if v:
                return v
        return None

    def runtime(self) -> Dict[str, str]:
        """Named shell definitions supplied by the experiment's JobEnvironment.runtime hook."""
        if self.env.runtime is None:
            raise EndpointError(f"{self.name}: no runtime hook configured (JobEnvironment.runtime)")
        return self.env.runtime(self)

    # -- files on shared storage ------------------------------------------------------------------------------------
    def _dir(self, handle: str) -> Path:
        return Path(self.workdir) / handle

    def _read(self, handle: str, name: str) -> Optional[str]:
        p = self._dir(handle) / name
        return p.read_text() if p.exists() else None

    # -- server --------------------------------------------------------------------------------------------------
    def _ready_server(self, resources: Resources) -> dict:
        """The running server, or start one: slices in order."""
        s = self.hub.server()
        if s and s.get("ready"):
            return s
        if s and s.get("pending") == "spawn":         # started by someone else just now: wait for it
            t0 = self.clock()
            while self.clock() - t0 < self.start_timeout_s:
                self.sleep(self.poll_s)
                s = self.hub.server()
                if s and s.get("ready"):
                    return s
                if not (s and s.get("pending")):
                    break
        s = self.hub.server()
        if s and s.get("ready"):
            return s
        if s and s.get("pending"):
            raise EndpointError("eaf: a server is starting or stopping; retry shortly")
        tried = []
        for sl in self.slices:
            self.hub.start({"profile": self.profile, "imagegpu": self.image.format(gb=SLICE_GB[sl])})
            t0 = self.clock()
            while self.clock() - t0 < self.start_timeout_s:
                s = self.hub.server()
                if s and s.get("ready"):
                    return s
                self.sleep(self.poll_s)
            tried.append(sl)
            self.hub.stop()                     # cancel the spawn that did not get a slice
            self.sleep(self.poll_s)
        raise EndpointError(f"eaf: no capacity: no slice of {tried or list(self.slices)} started within "
                            f"{self.start_timeout_s:.0f} s")

    def profiles(self) -> List[dict]:
        """The spawn form's fields (:func:`spawn_fields`) read from the hub: the choices for :meth:`start_server`.
        Refused while a server exists (the hub then redirects the page to it)."""
        s = self.hub.server()
        if s and (s.get("ready") or s.get("pending")):
            raise EndpointError("eaf: the spawn page is shown only while no server runs: `stop` it first, or read a "
                                "saved spawn page (profiles --html FILE)")
        return spawn_fields(self.hub.spawn_page())

    def start_server(self, options: Dict[str, str], timeout_s: Optional[float] = None) -> dict:
        """Start the server by hand with these spawner user_options (chosen from :meth:`profiles`) and wait until it
        is ready (``timeout_s``, default ``start_timeout_s``); returns the server. A server that is already ready is
        returned as it is, whatever its options; one that is starting or stopping is an EndpointError, and so is
        a server not ready in time (the spawn is left running: check ``server``, or ``stop`` it) and a spawn that
        failed (the server is gone, or neither ready nor pending)."""
        s = self.hub.server()
        if s and s.get("ready"):
            return s
        if s and s.get("pending"):
            raise EndpointError("eaf: a server is starting or stopping; retry shortly")
        self.hub.start(dict(options))
        timeout = self.start_timeout_s if timeout_s is None else timeout_s
        t0 = self.clock()
        while True:
            s = self.hub.server()
            if s and s.get("ready"):
                return s
            if not (s and s.get("pending")):
                raise EndpointError(f"eaf: the spawn failed (server {'gone' if not s else 'not pending'} after the "
                                    f"start request); see the hub's spawn page for its message")
            if self.clock() - t0 >= timeout:
                raise EndpointError(f"eaf: the server is not ready after {timeout:.0f} s (it may still be starting: "
                                    f"check `server`, or `stop` it)")
            self.sleep(self.poll_s)

    def _records(self) -> List[JobRecord]:
        return [JobRecord(**json.loads(p.read_text())) for p in sorted(self.state.root.glob("*.json"))]

    def _running_job(self) -> Optional[str]:
        """Handle of a launched job that still runs here (one slice per user), or None."""
        for rec in self._records():
            if rec.final is None and rec.resources.get("launched_at") and self._job_state(rec).state == "working":
                return rec.handle
        return None

    def _queue(self) -> List[JobRecord]:
        """Jobs waiting for the slice, oldest first."""
        q = [r for r in self._records() if r.final is None and not r.resources.get("launched_at")]
        return sorted(q, key=lambda r: r.submitted_at)

    def _server_age(self, s: dict) -> Optional[float]:
        st = s.get("started")
        if not st:
            return None
        import datetime as _dt
        t = _dt.datetime.fromisoformat(st.replace("Z", "+00:00")).timestamp()
        return self.clock() - t

    def launch_line(self, d: Path, resources: Resources) -> str:
        """The line typed into a server terminal: one detached process group (setsid), its leader's pid in job.pid
        for cancel, a watchdog for the wall time, and the exit code in job.done (143 on TERM, with a marker telling
        a cancel from a timeout)."""
        q = {k: shlex.quote(str(d / k)) for k in ("job.sh", "job.log", "job.pid", "job.done", "timedout", "job.alive")}
        wall = max(1, int(resources.minutes)) * 60
        inner = (f"trap 'echo exit=143 > {q['job.done']}; exit 143' TERM; echo $$ > {q['job.pid']}; "
                 f"( sleep {wall}; echo 1 > {q['timedout']}; kill -TERM -- -$$ ) & w=$!; "
                 f"( while :; do date +%s > {q['job.alive']}; sleep 60; done ) & hb=$!; "
                 f"bash {q['job.sh']}; rc=$?; kill $w $hb 2>/dev/null; echo exit=$rc > {q['job.done']}")
        return f"setsid nohup bash -c {shlex.quote(inner)} > {q['job.log']} 2>&1 < /dev/null &"

    def header(self, d: Path) -> str:
        return (f"#!/bin/bash\nexport {self.env.job_dir_var}={shlex.quote(str(d))} "
                f"{self.env.out_var}={shlex.quote(str(d / 'out'))}\numask 077\nnvidia-smi -L\n")

    # -- interface -----------------------------------------------------------------------------------------------
    def _lock(self):
        """One submit/launch at a time across threads and processes (callers submit independent steps from threads,
        and two concurrent server starts get HTTP 500 from the hub): an flock on the state dir."""
        import contextlib
        import fcntl

        @contextlib.contextmanager
        def held():
            with open(self.state.root / ".lock", "w") as fh:
                fcntl.flock(fh, fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    fcntl.flock(fh, fcntl.LOCK_UN)
        return held()

    def admit_resources(self, resources: Resources) -> None:
        """Check deterministic lifetime/device restrictions without starting a server."""
        if resources.gpus > 1:
            raise EndpointError("eaf: one MIG slice per user; gpus must be 0 or 1")
        if self.max_age_s and 60 * resources.minutes > self.max_age_s:
            raise EndpointError(f"eaf: wall time {resources.minutes} min exceeds the server lifetime "
                                f"{self.max_age_s / 60:.0f} min")

    def submit(self, handle: str, script: str, resources: Resources) -> JobRecord:
        with self._lock():
            return self._submit(handle, script, resources)

    def _submit(self, handle: str, script: str, resources: Resources) -> JobRecord:
        sha = spec_sha(script, resources)
        old = self.state.get(handle)
        if old is not None:
            if old.spec_sha != sha:
                raise EndpointError(f"{handle!r} was already submitted with a different script or resources")
            return old
        self.admit_resources(resources)
        d = self._dir(handle)
        (d / "out").mkdir(parents=True, exist_ok=True)
        os.chmod(d, 0o700)
        (d / "job.sh").write_text(self.header(d) + self.env.preamble + script)
        rec = JobRecord(handle, sha, "", str(d), self.clock(), dict(resources.__dict__))
        if self._running_job() or self._queue():
            self.state.put(rec)                     # queued: launched by a later status call
            return rec
        self._launch(rec)                           # may raise "no capacity": nothing recorded then
        return rec

    def _launch(self, rec: JobRecord) -> None:
        res = Resources(**{k: rec.resources[k] for k in Resources.__dataclass_fields__ if k in rec.resources})
        s = self._ready_server(res)
        if self.max_age_s:
            age = self._server_age(s) or 0.0
            if age + 60 * res.minutes > self.max_age_s:
                raise EndpointError(f"eaf: the server ({age / 60:.0f} min old) would reach its lifetime "
                                    f"{self.max_age_s / 60:.0f} min before a {res.minutes} min job ends; retry after it stops")
        self.hub.send(self.launch_line(Path(rec.remote_dir), res))
        rec.resources.update(slice=slice_of(s.get("user_options")), launched_at=self.clock())
        self.state.put(rec)

    def _advance(self) -> None:
        """Launch the oldest queued job if the slice is free (one job at a time)."""
        with self._lock():
            self._advance_locked()

    def _advance_locked(self) -> None:
        if self._running_job():
            return
        q = self._queue()
        if not q:
            return
        try:
            self._launch(q[0])
        except EndpointError as e:              # no capacity now: stays queued, reported in its status message
            q[0].resources["last_launch_error"] = str(e)[:200]
            self.state.put(q[0])

    def _record(self, handle: str) -> JobRecord:
        rec = self.state.get(handle)
        if rec is None:
            raise EndpointError(f"{self.name}: no job {handle!r}")
        return rec

    def _job_state(self, rec: JobRecord) -> JobStatus:
        """State of a launched job from its files and the server (no queue handling, no side effects but caching)."""
        if rec.final:
            return JobStatus(**rec.final)
        slice_, t0 = rec.resources.get("slice", ""), rec.resources.get("launched_at", rec.submitted_at)
        h = rec.handle
        done = self._read(h, "job.done")
        if done is not None:
            code = done.strip().split("=")[-1]
            cancelled, timedout = self._read(h, "cancelled") is not None, self._read(h, "timedout") is not None
            state = "completed" if code == "0" else ("cancelled" if cancelled and not timedout else "failed")
            js = JobStatus(state, "timed out (wall time)" if timedout else f"exit {code}", slice_, rec.job_id)
        elif self.clock() - t0 > 60 * rec.resources.get("minutes", 60) + 120:
            js = JobStatus("failed", "no exit record after the wall time (server culled or stopped?)", slice_, rec.job_id)
        elif self._read(h, "job.pid") is None and self.clock() - t0 > 120:
            js = JobStatus("failed", "the job never started in the server terminal", slice_, rec.job_id)
        else:
            s = self.hub.server()
            if not (s and s.get("ready")):
                alive = self._read(h, "job.alive")
                last = f"; last heartbeat {self.clock() - float(alive):.0f} s ago" if alive and alive.strip().isdigit() else ""
                js = JobStatus("failed", "the EAF server stopped before the job finished (culled, or stopped by hand)"
                               + last, slice_, rec.job_id)
            else:
                return JobStatus("working", "", slice_, rec.job_id)
        rec.final = js.__dict__.copy()
        rec.resources["ended_at"] = self.clock()
        self.state.put(rec)
        return js

    def status(self, handle: str) -> JobStatus:
        rec = self._record(handle)
        if rec.final:
            return JobStatus(**rec.final)
        self._advance()
        rec = self._record(handle)
        if not rec.resources.get("launched_at"):
            ahead = [r.handle for r in self._queue()].index(handle)
            err = rec.resources.get("last_launch_error", "")
            return JobStatus("working", f"queued ({ahead} ahead){'; ' + err if err else ''}", "", rec.job_id)
        js = self._job_state(rec)
        if js.state == "working":
            self.keepalive()
        else:
            self._advance()
            self._stop_when_idle()
        return js

    def keepalive(self) -> None:
        """Tell the hub the server is in use (its idle culler counts activity, not CPU)."""
        try:
            import datetime as _dt
            now = _dt.datetime.fromtimestamp(self.clock(), _dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000Z")
            self.hub.call("POST", f"/hub/api/users/{self.hub.user_name()}/activity", {"last_activity": now})
        except (EndpointError, AttributeError, KeyError):
            pass                                    # best effort: a failed ping must not fail a status call

    def fetch(self, handle: str, dest: Path) -> List[Path]:
        """Copy out/ and job.log into dest/<handle>/ (both are on shared storage already)."""
        import shutil
        rec = self._record(handle)
        src, target = Path(rec.remote_dir), Path(dest) / handle
        if (src / "out").is_dir():
            shutil.copytree(src / "out", target / "out", dirs_exist_ok=True)
        target.mkdir(parents=True, exist_ok=True)
        if (src / "job.log").exists():
            shutil.copy2(src / "job.log", target / "job.log")
        return sorted(p for p in target.rglob("*") if p.is_file())

    def cancel(self, handle: str) -> str:
        rec = self._record(handle)
        if rec.final:
            return rec.final["state"]
        if not rec.resources.get("launched_at"):            # queued: drop it
            rec.final = JobStatus("cancelled", "cancelled while queued", "", rec.job_id).__dict__.copy()
            rec.resources["ended_at"] = self.clock()
            self.state.put(rec)
            return "cancelled"
        st = self._job_state(rec)
        if st.state != "working":
            return st.state
        pid = (self._read(handle, "job.pid") or "").strip()
        if not pid.isdigit():
            raise EndpointError(f"eaf: {handle!r} has no pid yet; retry")
        (Path(rec.remote_dir) / "cancelled").write_text(str(self.clock()))
        self.hub.send(f"kill -TERM -- -{pid} 2>/dev/null || kill -TERM {pid}")
        return "cancelled"

    def after_results(self, handle: str) -> None:
        """Called once a job's results are read: launch the next queued job, or stop an idle server."""
        self._advance()
        self._stop_when_idle()

    def _stop_when_idle(self) -> bool:
        """Stop the server if nothing runs or waits and the linger has passed; otherwise, when it is only the linger
        that keeps it, leave a detached watcher that stops it once the linger has passed. A caller that polls
        `status` until a job ends and never calls again (no `after_results`) must not leave a slice running.
        True if a stop was sent now."""
        if self._running_job() or self._queue():
            return False
        if self.stop_idle(linger=True):
            return True
        ends = [r.resources.get("ended_at", 0.0) for r in self._records()]
        if self.linger_s > 0 and ends and self.clock() - max(ends) < self.linger_s:
            self._spawn_watcher()
        return False

    def _watcher_argv(self) -> List[str]:
        import sys
        return [sys.executable, "-m", self.WATCHER_MODULE, "stop-idle", "--wait",
                "--state-dir", str(self.state.root), "--workdir", self.workdir,
                "--shared-prefix", self.shared_prefix]

    def _spawn_watcher(self) -> None:
        """Start `python -m <WATCHER_MODULE> stop-idle --wait` detached, unless one already waits."""
        import subprocess
        pidf = self.state.root / ".watcher.pid"
        if pidf.exists():
            try:
                os.kill(int(pidf.read_text().strip()), 0)
                return                                  # one is already waiting
            except (ValueError, ProcessLookupError, PermissionError):
                pass
        env = dict(os.environ, HEPEP_EAF_LINGER_S=str(self.linger_s))
        env.setdefault("HEPEP_EAF_TOKEN_FILE", getattr(self.hub, "token_file", "") or "")
        log = open(self.state.root / ".watcher.log", "a")
        pr = subprocess.Popen(self._watcher_argv(), stdin=subprocess.DEVNULL, stdout=log, stderr=log, env=env,
                              start_new_session=True)
        pidf.write_text(str(pr.pid))

    def wait_and_stop(self, max_wait_s: float = 3600.0) -> bool:
        """Sleep until linger_s after the last job ended, then stop the server if still idle (a new job resets it)."""
        t0 = self.clock()
        while self.clock() - t0 < max_wait_s:
            if self._running_job() or self._queue():
                return False                            # work arrived: its own after_results will handle the stop
            ends = [r.resources.get("ended_at", 0.0) for r in self._records()]
            left = self.linger_s - (self.clock() - max(ends)) if ends else 0.0
            if left <= 0:
                return self.stop_idle(linger=True)
            self.sleep(min(left + 1, 60))
        return False

    def stop_idle(self, linger: bool = False) -> bool:
        """Stop the server when no job runs or waits; with linger, only linger_s after the last job ended (so points
        arriving in a burst reuse the slice). True if a stop was sent."""
        if self._running_job() or self._queue():
            return False
        if linger:
            ends = [r.resources.get("ended_at", 0.0) for r in self._records()]
            if ends and self.clock() - max(ends) < self.linger_s:
                return False
        s = self.hub.server()
        if s and (s.get("ready") or s.get("pending")):
            self.hub.stop()
            return True
        return False


FINAL = ("completed", "failed", "cancelled")


def main(argv=None, endpoint_cls=EAFEndpoint, default_state_dir: Optional[str] = None) -> int:
    """python -m hependpoints.eaf CMD [ARGS] [--state-dir D] (needs HEPEP_EAF_TOKEN_FILE):

      server | jobs | stop-idle [--wait]    the server, the recorded jobs, stop the server when no job runs
      whoami                                the hub user of the token
      profiles [--html FILE]                the spawn form's choices, one JSON object per line (from a saved spawn
                                            page with --html: no token or hub call needed)
      start [KEY=VALUE ...]                 start the server with these spawner options and wait until it is ready
            [--start-timeout S]             (default 900 s); a ready server is left as it is
      submit HANDLE SCRIPT [--minutes M]    run a bash script file as a job (starts a server if needed; queued
                                            behind a running job); it writes its results under $HEPEP_OUT
      status HANDLE | cancel HANDLE         one job's state, or cancel it
      wait HANDLE [--timeout S] [--poll S]  poll until the job ends; exit 0 if it completed
      fetch HANDLE DEST                     copy the job's output directory to DEST/HANDLE/
      stop                                  stop the server now (a running job dies with it)

    An experiment package reuses this with its own endpoint class and default state dir."""
    import argparse
    ap = argparse.ArgumentParser(description=main.__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("server", "jobs", "stop-idle", "whoami", "profiles", "start", "submit", "status",
                                    "wait", "fetch", "cancel", "stop"))
    ap.add_argument("args", nargs="*", help="HANDLE [SCRIPT | DEST], or start's KEY=VALUE options")
    ap.add_argument("--state-dir", default=default_state_dir or str(site.state_dir("eaf")))
    ap.add_argument("--workdir", default=None, help="job directories (default: the endpoint's)")
    ap.add_argument("--shared-prefix", default=None, help="shared storage prefix (default: the endpoint's)")
    ap.add_argument("--wait", action="store_true", help="stop-idle: wait for the linger time first (the watcher)")
    ap.add_argument("--minutes", type=int, default=60, help="submit: wall-time limit of the job")
    ap.add_argument("--timeout", type=float, default=7200.0, help="wait: give up after this many seconds")
    ap.add_argument("--poll", type=float, default=15.0, help="wait: seconds between status calls")
    ap.add_argument("--html", default=None, help="profiles: parse this saved spawn page instead of asking the hub")
    ap.add_argument("--start-timeout", type=float, default=900.0, help="start: give up after this many seconds")
    a = ap.parse_intermixed_args(argv)
    if a.html is not None and a.cmd != "profiles":
        ap.error("--html is for profiles")
    if a.cmd == "start":
        try:
            options = parse_options(a.args)
        except ValueError as e:
            ap.error(str(e))
    else:
        need = {"submit": 2, "fetch": 2, "status": 1, "wait": 1, "cancel": 1}.get(a.cmd, 0)
        if len(a.args) != need:
            ap.error(f"{a.cmd} takes {need} argument(s)")
    if a.cmd == "profiles" and a.html is not None:
        for f in spawn_fields(Path(a.html).read_text(errors="replace")):
            print(json.dumps(f))
        return 0
    try:
        return _run_cli(a, endpoint_cls, options if a.cmd == "start" else None)
    except (EndpointError, site.SiteConfigError) as e:
        print(e, file=sys.stderr)
        return 1


def _run_cli(a, endpoint_cls, options) -> int:
    from dataclasses import asdict
    kw = {k: v for k, v in (("workdir", a.workdir), ("shared_prefix", a.shared_prefix)) if v}
    ep = endpoint_cls(state_dir=a.state_dir, **kw)
    if a.cmd == "server":
        s = ep.hub.server()
        print(json.dumps(s and {k: s.get(k) for k in ("ready", "pending", "url", "started", "last_activity",
                                                      "user_options")}, indent=1))
    elif a.cmd == "jobs":
        for rec in ep._records():
            print(rec.handle, ep.status(rec.handle).__dict__)
    elif a.cmd == "whoami":
        print(ep.hub.user_name())
    elif a.cmd == "profiles":
        for f in ep.profiles():
            print(json.dumps(f))
    elif a.cmd == "start":
        before = ep.hub.server()
        s = ep.start_server(options, timeout_s=a.start_timeout)
        if before and before.get("ready"):
            print("already running; options unchanged (stop it first to change them)", file=sys.stderr)
        print(json.dumps({k: s.get(k) for k in ("ready", "url", "started", "user_options")}, indent=1))
    elif a.cmd == "submit":
        rec = ep.submit(a.args[0], Path(a.args[1]).read_text(), Resources(minutes=a.minutes))
        print(json.dumps(asdict(rec), indent=1, default=str))
    elif a.cmd == "status":
        print(json.dumps(ep.status(a.args[0]).__dict__))
    elif a.cmd == "wait":
        t0 = time.monotonic()
        while True:
            st = ep.status(a.args[0])
            if st.state in FINAL or time.monotonic() - t0 > a.timeout:
                break
            time.sleep(a.poll)
        print(json.dumps(st.__dict__))
        if st.state not in FINAL:
            print(f"still {st.state} after {a.timeout:g} s; wait again later", file=sys.stderr)
        return 0 if st.state == "completed" else 1
    elif a.cmd == "fetch":
        for f in ep.fetch(a.args[0], Path(a.args[1])):
            print(f)
    elif a.cmd == "cancel":
        print(ep.cancel(a.args[0]))
    elif a.cmd == "stop":
        ep.hub.stop()
        print("stopped")
    elif a.wait:
        try:
            print(time.strftime("%F %T"), "watcher:", "stopped" if ep.wait_and_stop() else "not stopped (work arrived)")
        finally:
            (ep.state.root / ".watcher.pid").unlink(missing_ok=True)
    else:
        print("stopped" if ep.stop_idle() else "not stopped (a job runs, or no server)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
