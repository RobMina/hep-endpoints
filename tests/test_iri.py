"""IRI client, endpoint and command line against an in-memory facility: operations are resolved from an OpenAPI
document (JSON-body and query-parameter file operations), launched jobs run for real in a local bash."""
import base64
import io
import json
import os
import re
import shlex
import stat
import subprocess
import sys
import urllib.error
import urllib.parse

import pytest

from hependpoints import EndpointError, Resources, site
from hependpoints import iri as I
from hependpoints.environment import JobEnvironment

SEC = [{"HTTPBearer": []}]


def openapi(prefix="/api/v2", fs_body=True):
    """The operations the client uses; file operations take a JSON body (fs_body) or query parameters."""
    fs = "post" if fs_body else "get"

    def op(oid, body=False):
        o = {"operationId": oid, "security": SEC}
        if body:
            o["requestBody"] = {"content": {"application/json": {}}}
        return o
    return {"paths": {
        f"{prefix}/compute/job/{{resource_id}}": {"post": op("launchJob", True)},
        f"{prefix}/compute/status/{{resource_id}}/{{job_id}}": {"get": op("getJob")},
        f"{prefix}/compute/cancel/{{resource_id}}/{{job_id}}": {"delete": op("cancelJob")},
        f"{prefix}/filesystem/ls/{{resource_id}}": {fs: op("ls", fs_body)},
        f"{prefix}/filesystem/view/{{resource_id}}": {fs: op("view", fs_body)},
        f"{prefix}/filesystem/mkdir/{{resource_id}}": {"post": op("mkdir", True)},
        f"{prefix}/task/{{task_id}}": {"get": op("getTask")},
        f"{prefix}/status/resources": {"get": {"operationId": "getResources"}},
    }}


class _Resp(io.BytesIO):
    def __init__(self, status, body, ctype="application/json"):
        super().__init__(body)
        self.status, self.headers = status, {"Content-Type": ctype}

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class FakeFacility:
    """One compute and one storage resource. Jobs run synchronously in a local bash unless `hold` (then they stay
    queued until released); file tasks finish after `task_polls` getTask calls."""

    def __init__(self, spec, token="tok", hold=False, task_polls=1, base="https://iri.example.org"):
        self.spec, self.token, self.hold, self.task_polls, self.base = spec, token, hold, task_polls, base
        self.jobs, self.tasks, self.requests, self.launched = {}, {}, [], []
        self._routes = []
        for path, methods in spec["paths"].items():
            for method, o in methods.items():
                rx = "^" + "".join(f"(?P<{p[1:-1]}>[^/]+)" if p.startswith("{") else p
                                   for p in re.split(r"(\{[^}]+\})", path)) + "$"
                self._routes.append((method.upper(), re.compile(rx), o))

    def __call__(self, req, timeout):
        url = urllib.parse.urlsplit(req.full_url)
        method, query = req.get_method(), dict(urllib.parse.parse_qsl(url.query))
        body = json.loads(req.data) if req.data else None
        self.requests.append((method, url.path, query, body, req.get_header("Authorization")))
        if url.path == "/openapi.json":
            return _Resp(200, json.dumps(self.spec).encode())
        for m, rx, o in self._routes:
            g = rx.match(url.path)
            if g and m == method:
                break
        else:
            raise urllib.error.HTTPError(req.full_url, 404, "nf", {}, io.BytesIO(b'{"detail": "Not Found"}'))
        if o.get("security") and req.get_header("Authorization") != f"Bearer {self.token}":
            raise urllib.error.HTTPError(req.full_url, 401, "no", {}, io.BytesIO(b'{"detail": "bad token"}'))
        args = dict(query, **(body or {})) if o["operationId"] in ("ls", "view", "mkdir") else body
        out = getattr(self, o["operationId"])(args, **{k: urllib.parse.unquote(v) for k, v in g.groupdict().items()})
        return _Resp(200, json.dumps(out).encode())

    # -- compute ---------------------------------------------------------------------------------------------------
    def launchJob(self, spec, resource_id):
        jid = f"{1000 + len(self.jobs)}.pbs"
        self.launched.append((resource_id, spec))
        self.jobs[jid] = {"state": "queued", "exit_code": None, "spec": spec}
        if not self.hold:
            self.run(jid)
        return {"id": jid, "status": {"state": self.jobs[jid]["state"]}}

    def run(self, jid):
        j = self.jobs[jid]
        spec = j["spec"]
        with open(spec.get("stdout_path", os.devnull), "w") as out:
            r = subprocess.run([spec["executable"], *spec["arguments"]], stdout=out, stderr=subprocess.PIPE)
        j.update(state="completed", exit_code=r.returncode, stderr=r.stderr.decode())

    def getJob(self, _, resource_id, job_id):
        j = self.jobs[job_id]
        return {"id": job_id, "status": {"state": j["state"], "exit_code": j["exit_code"], "message": ""}}

    def cancelJob(self, _, resource_id, job_id):
        self.jobs[job_id].update(state="canceled")
        return None

    # -- files -----------------------------------------------------------------------------------------------------
    def _task(self, status, result):
        tid = f"t{len(self.tasks)}"
        self.tasks[tid] = {"id": tid, "status": status, "result": result, "left": self.task_polls}
        return {"task_id": tid, "task_uri": f"/task/{tid}"}

    def ls(self, a, resource_id):
        p = a["path"]
        if not os.path.isdir(p):
            return self._task("failed", {"error": f"{p}: no such directory"})
        out = [{"name": n, "type": "d" if os.path.isdir(os.path.join(p, n)) else "-",
                "size": os.path.getsize(os.path.join(p, n)), "last_modified": "2026-01-01T00:00:00"}
               for n in sorted(os.listdir(p))]
        return self._task("completed", {"output": out})

    def view(self, a, resource_id):
        p = a["path"]
        if not os.path.isfile(p):
            return self._task("completed", {"error": f"{p}: not a file"})
        return self._task("completed", {"output": {"content": open(p).read()}})

    def mkdir(self, a, resource_id):
        os.makedirs(a["path"], exist_ok=True)
        return self._task("completed", {"output": ""})

    def getTask(self, _, task_id):
        t = self.tasks[task_id]
        t["left"] -= 1
        status = t["status"] if t["left"] <= 0 else "active"
        return {"id": task_id, "status": status, "result": t["result"] if status != "active" else None}

    def getResources(self, _):
        return [{"id": "compute-1"}]


def client(fac, **kw):
    return I.IRIClient(api_url=fac.base, openapi=fac.spec, token="tok", opener=fac, **kw)


def endpoint(tmp_path, fac, **kw):
    return I.IRIEndpoint(client=client(fac), compute_resource="compute-1", storage_resource="store-1",
                         workdir=str(tmp_path / "work"), state_dir=tmp_path / "state", sleep=lambda s: None, **kw)


# -- client --------------------------------------------------------------------------------------------------------
def test_operations_from_the_openapi_document(tmp_path):
    fac = FakeFacility(openapi())
    c = I.IRIClient(api_url=fac.base + "/", token="tok", opener=fac)       # openapi: <api_url>/openapi.json
    assert c.operation("getJob") == ("GET", "/api/v2/compute/status/{resource_id}/{job_id}",
                                     fac.spec["paths"]["/api/v2/compute/status/{resource_id}/{job_id}"]["get"])
    assert c.has("ls") and not c.has("upload")
    with pytest.raises(EndpointError, match="'upload' is not in the API"):
        c.call("upload")
    assert c.call("getResources") == [{"id": "compute-1"}]
    assert fac.requests[-1][4] is None                                    # no security: no token sent
    f = tmp_path / "openapi.json"
    f.write_text(json.dumps(openapi(prefix="/v9")))
    assert I.IRIClient(api_url=fac.base, openapi=str(f), token="t").operation("ls")[1] == "/v9/filesystem/ls/{resource_id}"


def test_path_parameters_are_quoted_and_required():
    fac = FakeFacility(openapi())
    fac.jobs["a/b"] = {"state": "active", "exit_code": None}
    c = client(fac)
    assert c.job_status("r 1", "a/b")["state"] == "active"
    assert fac.requests[-1][1] == "/api/v2/compute/status/r%201/a%2Fb"
    with pytest.raises(EndpointError, match="missing path parameters job_id"):
        c.call("getJob", {"resource_id": "r"})


def test_http_errors(tmp_path):
    fac = FakeFacility(openapi(), token="right")
    with pytest.raises(I.IRIHTTPError) as e:
        client(fac).job_status("compute-1", "1.pbs")
    assert e.value.code == 401 and b"bad token" in e.value.body


def test_token_sources(tmp_path, monkeypatch):
    fac = FakeFacility(openapi())
    monkeypatch.delenv("HEPEP_IRI_TOKEN_FILE", raising=False)
    monkeypatch.delenv("HEPEP_IRI_TOKEN_COMMAND", raising=False)
    with pytest.raises(site.SiteConfigError, match="HEPEP_IRI_TOKEN_FILE or HEPEP_IRI_TOKEN_COMMAND"):
        I.IRIClient(api_url=fac.base, openapi=fac.spec, opener=fac).bearer()
    tok = tmp_path / "tok"
    tok.write_text("tok\n")
    tok.chmod(0o644)
    monkeypatch.setenv("HEPEP_IRI_TOKEN_FILE", str(tok))
    c = I.IRIClient(api_url=fac.base, openapi=fac.spec, opener=fac)
    with pytest.raises(EndpointError, match="readable by others"):
        c.bearer()
    tok.chmod(stat.S_IRUSR | stat.S_IWUSR)
    assert c.bearer() == "tok"
    monkeypatch.delenv("HEPEP_IRI_TOKEN_FILE")
    script = tmp_path / "print token.py"
    script.write_text("print('progress line')\nprint('tok')\n")
    monkeypatch.setenv("HEPEP_IRI_TOKEN_COMMAND", f"{shlex.quote(sys.executable)} {shlex.quote(str(script))}")
    c = I.IRIClient(api_url=fac.base, openapi=fac.spec, opener=fac)
    assert c.bearer() == "tok"
    script.write_text("import sys\nsys.exit('no login')\n")
    with pytest.raises(EndpointError, match="token command failed.*no login"):
        c.bearer()


def test_the_token_is_never_sent_to_a_redirect(tmp_path):
    fac = FakeFacility(openapi())
    seen = []

    def opener(req, timeout):
        seen.append(req)
        return fac(req, timeout)
    c = I.IRIClient(api_url=fac.base, openapi=fac.spec, token="tok", opener=opener)
    fac.jobs["x"] = {"state": "queued", "exit_code": None}
    assert c.job_status("compute-1", "x")["state"] == "queued"
    assert seen[-1].unredirected_hdrs.get("Authorization") == "Bearer tok"
    assert "Authorization" not in seen[-1].headers                      # urllib copies these to a redirect


def test_plain_http_only_on_localhost():
    for url in ("http://iri.example.org", "ftp://iri.example.org", "iri.example.org"):
        with pytest.raises(EndpointError, match="must be an https URL"):
            I.IRIClient(api_url=url, token="t")
    for url in ("http://localhost:8000", "http://127.0.0.1:9", "http://[::1]:9/api", "https://iri.example.org"):
        assert I.IRIClient(api_url=url, token="t").api_url == url


def test_token_command_timeout(tmp_path):
    script = tmp_path / "slow.py"
    script.write_text("import time\ntime.sleep(30)\n")
    c = I.IRIClient(api_url="https://iri.example.org", openapi=openapi(), opener=lambda r, t: None,
                    token_command=f"{shlex.quote(sys.executable)} {shlex.quote(str(script))}", token_timeout_s=0.5)
    with pytest.raises(EndpointError, match="token command timed out after 0.5 s"):
        c.bearer()


def test_settings_from_the_environment(monkeypatch):
    for v in ("HEPEP_IRI_API_URL", "HEPEP_IRI_OPENAPI"):
        monkeypatch.delenv(v, raising=False)
    with pytest.raises(site.SiteConfigError, match="HEPEP_IRI_API_URL"):
        I.IRIClient(token="t")
    monkeypatch.setenv("HEPEP_IRI_API_URL", "https://iri.example.org/")
    c = I.IRIClient(token="t")
    assert c.api_url == "https://iri.example.org" and c._openapi == "https://iri.example.org/openapi.json"
    monkeypatch.setenv("HEPEP_IRI_OPENAPI", "https://iri.example.org/api/v2/openapi.json")
    assert I.IRIClient(token="t")._openapi.endswith("/api/v2/openapi.json")


@pytest.mark.parametrize("fs_body", [True, False])
def test_file_operations_body_or_query(tmp_path, fs_body):
    fac = FakeFacility(openapi(fs_body=fs_body), task_polls=3)
    (tmp_path / "d").mkdir()
    (tmp_path / "d" / "a.txt").write_text("hello\n")
    c = client(fac)
    slept = []
    entries = c.ls("store-1", str(tmp_path / "d"), sleep=slept.append)
    assert [e["name"] for e in entries] == ["a.txt"] and slept == [2.0, 2.0]
    assert c.view("store-1", str(tmp_path / "d" / "a.txt"), size=6, sleep=slept.append) == "hello\n"
    method, path, query, body, _ = [r for r in fac.requests if "/view/" in r[1]][0]
    sent = body if fs_body else query
    assert method == ("POST" if fs_body else "GET") and sent["path"].endswith("a.txt") and str(sent["size"]) == "6"
    with pytest.raises(EndpointError, match="view .*not a file"):
        c.view("store-1", str(tmp_path / "nope"), sleep=lambda s: None)


def test_task_that_never_finishes(tmp_path):
    fac = FakeFacility(openapi(), task_polls=99)
    c = client(fac)
    tid = fac.mkdir({"path": str(tmp_path / "d")}, "s")["task_id"]
    with pytest.raises(EndpointError, match=f"task {tid} still active"):
        c.task(tid, polls=3, sleep=lambda s: None)


# -- inline job specs ----------------------------------------------------------------------------------------------
def reference_inline(spec, body, name, args, export):
    """The inline construction as first written for a facility job driver (the behaviour inline_spec keeps)."""
    d = spec["directory"].rstrip("/")
    dest = f"{d}/{name}"
    head = []
    if export:
        head.append("export WORK=" + shlex.quote(export))
    if args:
        head.append("set -- " + " ".join(shlex.quote(a) for a in args))
    if head:
        lines = body.split("\n", 1)
        body = "\n".join([lines[0], *head, lines[1] if len(lines) > 1 else ""])
    b64 = base64.b64encode(body.encode()).decode()
    spec["executable"] = "/bin/bash"
    spec["arguments"] = ["-c", f"cd {d} && echo {b64} | base64 -d > {dest} && exec bash {dest}"]
    return spec


@pytest.mark.parametrize("args,export,body", [((), None, "#!/bin/bash\necho hi\n"),
                                              (("a b", "c"), "/w/x y", "#!/bin/bash\necho \"$1\"\n"),
                                              (("1",), None, "echo one-line")])
def test_inline_spec_matches_the_reference(args, export, body):
    spec = {"name": "j", "executable": "/x", "arguments": ["y"], "directory": "/w/logs/",
            "resources": {"node_count": 1}}
    got = I.inline_spec(spec, body, "s.sh", args, {"WORK": export} if export else None)
    assert json.dumps(got, indent=1) == json.dumps(reference_inline(json.loads(json.dumps(spec)), body, "s.sh",
                                                                    args, export), indent=1)
    assert spec["executable"] == "/x"                                     # the template is not changed


def test_expand_vars_in_values_only():
    tmpl = {"directory": "${WORK}/logs", "arguments": ["${WORK}/a", "$WORK/b", 3], "${KEY}": "x",
            "attributes": {"account": "${ACCT}", "custom": {"q": "pre-${ACCT}-post"}}, "n": None}
    env = {"WORK": "/w d", "ACCT": 'p"q\\'}
    out = I.expand_vars(tmpl, env)
    assert out == {"directory": "/w d/logs", "arguments": ["/w d/a", "$WORK/b", 3], "${KEY}": "x",
                   "attributes": {"account": 'p"q\\', "custom": {"q": 'pre-p"q\\-post'}}, "n": None}
    assert tmpl["directory"] == "${WORK}/logs"                       # a copy; the template is unchanged
    assert json.loads(json.dumps(out)) == out                         # quotes and backslashes stay values


def test_expand_vars_names_every_unset_variable():
    with pytest.raises(EndpointError, match="unset variables: ACCT, EMPTY, WORK"):
        I.expand_vars({"a": "${WORK}/${EMPTY}", "b": ["${ACCT}", "${WORK}"]}, {"EMPTY": ""})


@pytest.mark.parametrize("value", ["${X:-d}", "${1a}", "${X", "a ${ b"])
def test_expand_vars_refuses_other_forms(value):
    with pytest.raises(EndpointError, match="unsupported"):
        I.expand_vars({"a": value}, {"X": "x"})
    assert I.expand_vars({"a": value.replace("${", "$")}, {"X": "x"}) == {"a": value.replace("${", "$")}


def test_expand_vars_matches_expanding_the_text(monkeypatch):
    """For plain values the result equals expanding the template text with os.path.expandvars and then parsing it,
    which is how facility drivers built these specs before (so switching to the library changes nothing)."""
    text = json.dumps({"directory": "${WORK}/logs", "stdout_path": "${WORK}/logs/o.out",
                       "attributes": {"account": "${ACCT}", "queue_name": "debug"}}, indent=1)
    env = {"WORK": "/data/x", "ACCT": "proj1"}
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    assert I.expand_vars(json.loads(text), env) == json.loads(os.path.expandvars(text))


def test_cli_inline_expands_the_template(tmp_path, capsys, monkeypatch):
    tmpl, script, out = tmp_path / "t.json", tmp_path / "s.sh", tmp_path / "j.json"
    tmpl.write_text(json.dumps({"directory": "${IRI_TEST_WORK}/logs", "attributes": {"account": "${IRI_TEST_ACCT}"}}))
    script.write_text("#!/bin/bash\necho hi\n")
    monkeypatch.setenv("IRI_TEST_WORK", "/w")
    monkeypatch.delenv("IRI_TEST_ACCT", raising=False)
    assert I.main(["inline", str(tmpl), str(script), "--out", str(out)]) == 1
    assert "unset variables: IRI_TEST_ACCT" in capsys.readouterr().err and not out.exists()
    assert I.main(["inline", str(tmpl), str(script), "--out", str(out), "--no-expand"]) == 0
    assert json.loads(out.read_text())["attributes"]["account"] == "${IRI_TEST_ACCT}"
    monkeypatch.setenv("IRI_TEST_ACCT", "p1")
    assert I.main(["inline", str(tmpl), str(script), "--out", str(out), "--export", "IRI_TEST_WORK",
                   "--args", "a b"]) == 0
    spec = json.loads(out.read_text())
    shipped = base64.b64decode(spec["arguments"][1].split("echo ")[1].split(" |")[0]).decode()
    assert shipped == "#!/bin/bash\nexport IRI_TEST_WORK=/w\nset -- 'a b'\necho hi\n"
    assert spec["directory"] == "/w/logs" and spec["attributes"]["account"] == "p1"
    assert spec["arguments"][1].startswith("cd /w/logs && echo ") and spec["arguments"][1].endswith(
        "| base64 -d > /w/logs/s.sh && exec bash /w/logs/s.sh")


def test_inline_script_runs(tmp_path):
    spec = {"directory": str(tmp_path / "logs")}
    s = I.inline_spec(spec, "#!/bin/bash\necho \"$WORK:$1:$2\" > out.txt\n", "s.sh", ["a b", "c"],
                      {"WORK": "w"}, mkdir=True)
    subprocess.run([s["executable"], *s["arguments"]], check=True)
    assert (tmp_path / "logs" / "out.txt").read_text() == "w:a b:c\n" and (tmp_path / "logs" / "s.sh").exists()


# -- endpoint ------------------------------------------------------------------------------------------------------
def test_endpoint_round_trip(tmp_path):
    fac = FakeFacility(openapi())
    env = JobEnvironment(var_prefix="MYEXP", job_prefix="myexp", preamble="export GREETING=hi\n")
    ep = endpoint(tmp_path, fac, environment=env, account="acct", queue="q",
                  custom_attributes={"filesystems": "home"})
    script = 'echo "$GREETING" > "$MYEXP_OUT/a.txt"\nmkdir -p "$MYEXP_OUT/sub" && echo x > "$MYEXP_OUT/sub/b.txt"\n' \
             'echo done\n'
    r = Resources(cores=4, gpus=1, minutes=30)
    rec = ep.submit("scan.p1", script, r)
    assert rec.job_id == "1000.pbs" and rec.remote_dir == str(tmp_path / "work" / "scan.p1")
    (_, spec), = fac.launched
    assert spec["name"] == "myexp_scan.p1" and spec["attributes"] == {
        "duration": 1800, "queue_name": "q", "account": "acct", "custom_attributes": {"filesystems": "home"}}
    assert spec["resources"] == {"node_count": 1, "processes_per_node": 1, "cpu_cores_per_process": 4,
                                 "gpu_cores_per_process": 1}
    assert ep.submit("scan.p1", script, r).job_id == "1000.pbs" and len(fac.launched) == 1   # idempotent
    with pytest.raises(EndpointError, match="different script or resources"):
        ep.submit("scan.p1", script + "\n", r)
    st = ep.status("scan.p1")
    assert (st.state, st.site_state, st.job_id) == ("completed", "completed", "1000.pbs"), fac.jobs["1000.pbs"]
    files = ep.fetch("scan.p1", tmp_path / "res")
    base = tmp_path / "res" / "scan.p1"
    assert files == sorted([base / "out" / "a.txt", base / "out" / "sub" / "b.txt", base / "job.out"])
    assert (base / "out" / "a.txt").read_text() == "hi\n" and (base / "job.out").read_text() == "done\n"
    fac.jobs["1000.pbs"]["state"] = "failed"                              # final states are cached
    assert ep.status("scan.p1").state == "completed" and ep.cancel("scan.p1") == "completed"


def test_failed_and_cancelled_jobs(tmp_path):
    fac = FakeFacility(openapi())
    ep = endpoint(tmp_path, fac)
    ep.submit("bad", "exit 3\n", Resources())
    st = ep.status("bad")
    assert st.state == "failed" and st.message == "completed exit 3"
    fac.hold = True
    ep.submit("slow", "sleep 1\n", Resources())
    assert ep.status("slow").state == "working"
    assert ep.cancel("slow") == "cancelled" and fac.jobs["1001.pbs"]["state"] == "canceled"
    assert ep.status("slow").state == "cancelled"
    with pytest.raises(EndpointError, match="no job 'never'"):
        ep.status("never")


def test_lost_launch_answer_is_not_relaunched(tmp_path):
    fac = FakeFacility(openapi())
    ep = endpoint(tmp_path, fac)

    def lost(*a, **k):
        raise EndpointError("connection reset")
    ep.client.launch_job = lost
    with pytest.raises(EndpointError, match="connection reset"):
        ep.submit("p", "true\n", Resources())
    ep.client.launch_job = I.IRIClient.launch_job.__get__(ep.client)
    with pytest.raises(EndpointError, match="look for job hepep_p on the facility"):
        ep.submit("p", "true\n", Resources())
    assert not fac.launched


def _refuse_launch(fac, code):
    def launch(spec, resource_id):
        raise urllib.error.HTTPError("u", code, "no", {}, io.BytesIO(b'{"detail": "refused"}'))
    fac.launchJob = launch


def test_a_refused_launch_can_be_retried(tmp_path):
    fac = FakeFacility(openapi())
    ep = endpoint(tmp_path, fac)
    real = fac.launchJob
    _refuse_launch(fac, 422)
    with pytest.raises(I.IRIHTTPError, match="HTTP 422"):
        ep.submit("p", "true\n", Resources())
    assert ep.state.get("p") is None                                    # a definitive 4xx: no fence left
    fac.launchJob = real
    assert ep.submit("p", "true\n", Resources()).job_id == "1000.pbs"


def test_a_5xx_launch_keeps_the_fence(tmp_path):
    fac = FakeFacility(openapi())
    ep = endpoint(tmp_path, fac)
    _refuse_launch(fac, 503)
    handle = "h" * 70
    with pytest.raises(I.IRIHTTPError, match="HTTP 503"):
        ep.submit(handle, "true\n", Resources())
    assert ep.state.get(handle) is not None and not ep.state.get(handle).job_id
    sent = ep.job_name(handle)
    assert sent == ("hepep_" + handle)[:60] and len(sent) == 60
    with pytest.raises(EndpointError, match=f"look for job {sent} on the facility"):
        ep.submit(handle, "true\n", Resources())


def test_a_script_too_long_for_one_argument_is_refused(tmp_path):
    fac = FakeFacility(openapi())
    ep = endpoint(tmp_path, fac)
    big = "".join(f"echo {i:06d} {'x' * 90}\n" for i in range(1000))     # ~100 KiB -> ~133 KiB of base64
    with pytest.raises(EndpointError, match="over the 120 KiB limit"):
        ep.submit("big", big, Resources())
    assert not fac.launched and ep.state.get("big") is None and not (tmp_path / "work" / "big").exists()
    ep.submit("small", big[:60_000], Resources())
    assert len(fac.launched) == 1


def test_gpu_type_needs_job_resources(tmp_path):
    fac = FakeFacility(openapi())
    ep = endpoint(tmp_path, fac)
    with pytest.raises(EndpointError, match="gpu_type 'big' is not mapped"):
        ep.admit_resources(Resources(gpus=1, gpu_type="big"))
    ep.admit_resources(Resources(gpus=1, gpu_type="any"))
    ep.admit_resources(Resources(gpus=1))
    custom = endpoint(tmp_path, fac, job_resources=lambda r: {"node_count": 1, "gpu_type": r.gpu_type})
    custom.submit("g", "true\n", Resources(gpus=1, gpu_type="big"))
    assert fac.launched[-1][1]["resources"] == {"node_count": 1, "gpu_type": "big"}


def test_admission_and_settings(tmp_path, monkeypatch):
    fac = FakeFacility(openapi())
    monkeypatch.setenv("HEPEP_IRI_MAX_MINUTES", "60")
    ep = endpoint(tmp_path, fac)
    with pytest.raises(EndpointError, match="90 min exceeds max_minutes 60"):
        ep.submit("long", "true\n", Resources(minutes=90))
    assert not fac.launched and ep.state.get("long") is None
    for v in ("HEPEP_IRI_COMPUTE_RESOURCE", "HEPEP_IRI_STORAGE_RESOURCE", "HEPEP_IRI_WORKDIR"):
        monkeypatch.delenv(v, raising=False)
    with pytest.raises(site.SiteConfigError, match="HEPEP_IRI_COMPUTE_RESOURCE"):
        I.IRIEndpoint(client=client(fac), state_dir=tmp_path / "s")
    with pytest.raises(EndpointError, match="plain path"):
        I.IRIEndpoint(client=client(fac), compute_resource="c", storage_resource="s", workdir="rel/dir",
                      state_dir=tmp_path / "s")
    import hependpoints
    assert "iri" in hependpoints.known()
    monkeypatch.setenv("HEPEP_IRI_WORKDIR", str(tmp_path / "w"))
    ep = hependpoints.get("iri", client=client(fac), compute_resource="c", storage_resource="s",
                          state_dir=tmp_path / "s2")
    assert isinstance(ep, I.IRIEndpoint) and ep.workdir == str(tmp_path / "w")


def test_map_state():
    assert I.map_state("completed", 0) == I.map_state("completed", None) == "completed"
    assert I.map_state("completed", 1) == I.map_state("failed", None) == "failed"
    assert I.map_state("canceled") == "cancelled"
    assert {I.map_state(s) for s in ("new", "queued", "held", "active")} == {"working"}


# -- command line --------------------------------------------------------------------------------------------------
@pytest.fixture
def cli_env(monkeypatch):
    monkeypatch.setenv("HEPEP_IRI_COMPUTE_RESOURCE", "compute-1")
    monkeypatch.setenv("HEPEP_IRI_STORAGE_RESOURCE", "store-1")


def test_cli_submit_state_cat_ls(tmp_path, capsys, cli_env):
    fac = FakeFacility(openapi())
    c = client(fac)
    (tmp_path / "logs").mkdir()
    tmpl = tmp_path / "t.json"
    tmpl.write_text(json.dumps({"directory": str(tmp_path / "logs"), "stdout_path": str(tmp_path / "logs" / "o"),
                                "resources": {"node_count": 1}}))
    script = tmp_path / "s.sh"
    script.write_text("#!/bin/bash\necho \"$WORK $1\" > r.txt\n")
    os.environ["WORK"] = "w"
    try:
        assert I.main(["inline", str(tmpl), str(script), "--out", str(tmp_path / "j.json"), "--args", "x",
                       "--export", "WORK", "--export", "UNSET_VARIABLE"]) == 0
    finally:
        del os.environ["WORK"]
    assert I.main(["submit", str(tmp_path / "j.json")], client=c) == 0
    out = capsys.readouterr().out
    assert out == json.dumps({"id": "1000.pbs", "status": {"state": "completed"}}, indent=2) + "\n"
    assert I.main(["state", "1000.pbs"], client=c) == 0
    assert capsys.readouterr().out == "completed 0\n"
    assert I.main(["cat", str(tmp_path / "logs" / "r.txt")], client=c) == 0
    assert capsys.readouterr().out == "w x\n\n"
    assert I.main(["cat", str(tmp_path / "logs" / "missing")], client=c) == 0
    assert capsys.readouterr().out.startswith('NOFILE {"error": ')
    assert I.main(["ls", str(tmp_path / "logs")], client=c) == 0
    lines = capsys.readouterr().out.splitlines()
    assert [ln.split()[-1] for ln in lines] == ["o", "r.txt", "s.sh"]
    assert lines[1] == f"{(tmp_path / 'logs' / 'r.txt').stat().st_size:>10} 2026-01-01T00:00:00 r.txt"


def test_cli_wait(capsys, monkeypatch):
    fac = FakeFacility(openapi())
    fac.jobs["7.pbs"] = {"state": "queued", "exit_code": None}
    c = client(fac)
    t = [0.0]

    def sleep(s):
        t[0] += s
        if t[0] >= 30:
            fac.jobs["7.pbs"].update(state="completed", exit_code=0)
    out = io.StringIO()
    assert I.wait(c, "compute-1", "7.pbs", 280, clock=lambda: t[0], sleep=sleep, out=out) == "completed 0"
    lines = out.getvalue().splitlines()
    assert [ln.split(" ", 1)[1] for ln in lines] == ["queued None", "queued None", "completed 0"]
    fac.jobs["7.pbs"].update(state="active", exit_code=None)          # a running job has no exit code
    out = io.StringIO()
    assert I.wait(c, "compute-1", "7.pbs", 20, clock=lambda: t[0], sleep=lambda s: t.__setitem__(0, t[0] + s),
                  out=out) == "active None"
    assert out.getvalue().splitlines()[-1] == "still running; call wait again"


def test_cli_errors(tmp_path, capsys, cli_env, monkeypatch):
    fac = FakeFacility(openapi(), token="right")
    assert I.main(["state", "1.pbs"], client=client(fac)) == 1
    err = capsys.readouterr().err
    assert err.startswith("HTTP 401\n") and '"detail": "bad token"' in err
    monkeypatch.delenv("HEPEP_IRI_COMPUTE_RESOURCE")
    assert I.main(["state", "1.pbs"], client=client(fac)) == 1
    assert "HEPEP_IRI_COMPUTE_RESOURCE" in capsys.readouterr().err
