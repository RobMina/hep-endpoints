"""EAF endpoint against a fake JupyterHub; the launch line runs for real in a local bash (no EAF, no network)."""
import os
import shutil
import subprocess
import sys
import time

import pytest

from hependpoints import EndpointError, JobRecord, Resources, site
from hependpoints import eaf as E
from hependpoints.eaf import EAFEndpoint, main, parse_options, slice_of, spawn_fields
from hependpoints.environment import JobEnvironment


class FakeHub:
    """Server life cycle in memory; `send` runs the typed line in a local bash, as the EAF terminal would.
    available: slices that start; others never become ready."""

    def __init__(self, available=("2g.20gb",), run=True):
        self.available, self.run = set(available), run
        self.srv, self.starts, self.stops, self.sent, self.pings = None, [], 0, [], 0

    def server(self):
        return self.srv

    def start(self, options):
        self.starts.append(slice_of(options))
        ok = slice_of(options) in self.available
        self.srv = {"ready": ok, "pending": None if ok else "spawn", "url": "/user/u/", "user_options": options}

    def stop(self):
        self.stops += 1
        self.srv = None

    def user_name(self):
        return "u"

    def call(self, method, path, body=None):
        if path.endswith("/activity"):
            self.pings += 1
        return 200, None

    def spawn_page(self):
        return SPAWN_PAGE

    def send(self, line):
        self.sent.append(line)
        if self.run:
            subprocess.run(["bash", "-c", line], check=True)


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.t += s


def make(tmp_path, hub, clock=None, **kw):
    clock = clock or Clock()
    return EAFEndpoint(workdir=str(tmp_path / "work"), state_dir=tmp_path / "jobs", hub_client=hub, clock=clock,
                       sleep=clock.sleep, start_timeout_s=60, poll_s=10, shared_prefix=str(tmp_path), **kw), clock


@pytest.fixture
def setsid_on_path(tmp_path_factory, monkeypatch):
    """The launch line needs util-linux setsid; where it is missing (macOS) put a small stand-in on PATH that starts
    a new session and execs its arguments, which is all the launch line relies on."""
    if shutil.which("setsid") is None:
        d = tmp_path_factory.mktemp("bin")
        shim = d / "setsid"
        shim.write_text(f"#!{sys.executable}\nimport os, sys\nos.setsid()\nos.execvp(sys.argv[1], sys.argv[1:])\n")
        shim.chmod(0o755)
        monkeypatch.setenv("PATH", f"{d}{os.pathsep}{os.environ['PATH']}")


needs_setsid = pytest.mark.usefixtures("setsid_on_path")


@pytest.fixture(autouse=True)
def watchers(monkeypatch):
    """Record watcher spawns instead of starting a detached process against a real hub."""
    spawned = []
    monkeypatch.setattr(EAFEndpoint, "_spawn_watcher", lambda self: spawned.append(self.state.root))
    return spawned


def wait_pid(ep, h, timeout=10):
    t0 = time.time()
    while not (ep._dir(h) / "job.pid").exists() and time.time() - t0 < timeout:
        time.sleep(0.1)


def wait_done(ep, h, timeout=20):
    t0 = time.time()
    while (ep._dir(h) / "job.done").exists() is False and time.time() - t0 < timeout:
        time.sleep(0.1)


def test_slice_fallback_and_no_capacity(tmp_path):
    hub = FakeHub(available=("1g.10gb",), run=False)
    ep, _ = make(tmp_path, hub)
    ep.submit("p1", "true\n", Resources(minutes=5))
    assert hub.starts == ["4g.40gb", "2g.20gb", "1g.10gb"] and hub.stops == 2      # the two stuck spawns cancelled
    assert ep.state.get("p1").resources["slice"] == "1g.10gb"
    hub2 = FakeHub(available=(), run=False)
    ep2, _ = make(tmp_path / "b", hub2)
    with pytest.raises(EndpointError, match="no capacity"):
        ep2.submit("p2", "true\n", Resources(minutes=5))


@needs_setsid
def test_run_complete_fetch_and_idempotent(tmp_path):
    hub = FakeHub()
    ep, clock = make(tmp_path, hub)
    script = 'echo hello; echo \'{"x": 1.5}\' > "$HEPEP_OUT/metrics.json"\n'
    rec = ep.submit("p1", script, Resources(minutes=5))
    wait_done(ep, "p1")
    assert ep.status("p1").state == "completed"
    files = ep.fetch("p1", tmp_path / "fetched")
    assert any(p.name == "metrics.json" for p in files) and "hello" in (tmp_path / "fetched/p1/job.log").read_text()
    assert ep.submit("p1", script, Resources(minutes=5)).spec_sha == rec.spec_sha                     # same job back
    with pytest.raises(EndpointError, match="different"):
        ep.submit("p1", "echo other\n", Resources(minutes=5))


@needs_setsid
def test_failure_one_job_at_a_time_and_cancel(tmp_path):
    hub = FakeHub()
    ep, clock = make(tmp_path, hub)
    ep.submit("bad", "exit 3\n", Resources(minutes=5))
    wait_done(ep, "bad")
    assert ep.status("bad").state == "failed" and "exit 3" in ep.status("bad").message
    ep.submit("long", "sleep 30\n", Resources(minutes=5))
    wait_pid(ep, "long")
    ep.submit("other", "true\n", Resources(minutes=5))                 # slice busy: queued, not refused
    st = ep.status("other")
    assert st.state == "working" and st.message.startswith("queued")
    assert ep.cancel("long") == "cancelled"
    wait_done(ep, "long")
    assert ep.status("long").state == "cancelled"                      # this call also launches "other"
    wait_done(ep, "other")
    assert ep.status("other").state == "completed"
    assert ep.stop_idle() and hub.srv is None                          # nothing runs or waits: the server is stopped
    assert not ep.stop_idle()                                          # and not stopped twice


@needs_setsid
def test_wall_time_watchdog(tmp_path):
    hub = FakeHub()
    ep, _ = make(tmp_path, hub)
    line = ep.launch_line(ep._dir("x"), Resources(minutes=1))
    assert "sleep 60" in line and "kill -TERM -- -$$" in line and "timedout" in line
    # the watchdog for real, with a 2 s wall time: the job is killed, marked timed out and reported failed
    d = ep._dir("slow")
    (d / "out").mkdir(parents=True)
    (d / "job.sh").write_text("sleep 30\n")
    subprocess.run(["bash", "-c", line.replace("sleep 60", "sleep 2").replace(str(ep._dir("x")), str(d))], check=True)
    ep.state.put(JobRecord("slow", "sha", "", str(d), ep.clock(), {"minutes": 1, "slice": "2g.20gb"}))
    wait_done(ep, "slow", timeout=15)
    st = ep.status("slow")
    assert st.state == "failed" and "timed out" in st.message


def test_status_without_exit_record(tmp_path):
    hub = FakeHub(run=False)                       # the typed line never runs: no pid, no done
    ep, clock = make(tmp_path, hub)
    ep.submit("lost", "true\n", Resources(minutes=5))
    assert ep.status("lost").state == "working"
    clock.t += 200
    assert ep.status("lost").state == "failed" and "never started" in ep.status("lost").message


def test_workdir_must_be_shared(tmp_path):
    with pytest.raises(EndpointError, match="shared"):
        EAFEndpoint(workdir="/elsewhere/x", shared_prefix=str(tmp_path), state_dir=tmp_path, hub_client=FakeHub())


def test_queue_order_keepalive_and_linger_stop(tmp_path):
    hub = FakeHub(available=("4g.40gb",), run=False)   # first slice starts; jobs never run: files written by hand
    ep, clock = make(tmp_path, hub, linger_s=120)
    for h in ("a", "b", "c"):
        ep.submit(h, f"echo {h}\n", Resources(minutes=5))
        clock.t += 1
    assert [r.handle for r in ep._queue()] == ["b", "c"]
    assert ep.status("c").message == "queued (1 ahead)"
    (ep._dir("a") / "job.pid").write_text("1")
    assert ep.status("a").state == "working" and hub.pings == 1       # keepalive posted while working
    (ep._dir("a") / "job.done").write_text("exit=0\n")
    assert ep.status("a").state == "completed"                        # and "b" is launched in the same call
    assert ep.state.get("b").resources.get("launched_at") and not ep.state.get("c").resources.get("launched_at")
    assert ep.cancel("c") == "cancelled" and ep.status("c").state == "cancelled"
    (ep._dir("b") / "job.pid").write_text("2"); (ep._dir("b") / "job.done").write_text("exit=0\n")
    assert ep.status("b").state == "completed"
    assert hub.srv is not None                                        # within linger: the server stays
    clock.t += 121
    ep.after_results("b")
    assert hub.srv is None and hub.stops == 1                         # past linger, nothing queued: stopped


def test_server_lifetime_cap_and_cull_report(tmp_path):
    hub = FakeHub(run=False)
    ep, clock = make(tmp_path, hub, max_age_s=3600)
    with pytest.raises(EndpointError, match="lifetime"):
        ep.submit("long", "true\n", Resources(minutes=90))
    ep.submit("j", "true\n", Resources(minutes=5))
    (ep._dir("j") / "job.pid").write_text("1"); (ep._dir("j") / "job.alive").write_text(str(int(clock.t)))
    clock.t += 300
    hub.srv = None                                                    # the hub culled the server
    st = ep.status("j")
    assert st.state == "failed" and "server stopped" in st.message and "last heartbeat 300 s ago" in st.message


def test_concurrent_submits_start_one_server(tmp_path):
    """Callers submit independent steps from threads: one server start, the second job queued."""
    import threading
    hub = FakeHub(available=("4g.40gb",), run=False)
    lock = threading.Lock()
    orig = hub.start

    def start(options):                        # a second start while one exists is the hub's HTTP 500
        with lock:
            assert hub.srv is None, "second server start"
            orig(options)
    hub.start = start
    ep, _ = make(tmp_path, hub)
    errs = []

    def go(h):
        try:
            ep.submit(h, f"echo {h}\n", Resources(minutes=5))
        except Exception as e:                 # noqa: BLE001
            errs.append(e)
    th = [threading.Thread(target=go, args=(h,)) for h in ("s1", "s2")]
    [t.start() for t in th]
    [t.join() for t in th]
    assert not errs and len(hub.starts) == 1
    launched = [h for h in ("s1", "s2") if ep.state.get(h).resources.get("launched_at")]
    assert len(launched) == 1 and len(ep._queue()) == 1


def test_watcher_stops_after_linger(tmp_path):
    hub = FakeHub(available=("4g.40gb",), run=False)
    ep, clock = make(tmp_path, hub, linger_s=120)
    ep.submit("w", "true\n", Resources(minutes=5))
    (ep._dir("w") / "job.pid").write_text("1"); (ep._dir("w") / "job.done").write_text("exit=0\n")
    assert ep.status("w").state == "completed" and hub.srv is not None          # inside the linger: kept
    spawned = []
    ep._spawn_watcher = lambda: spawned.append(1)
    ep.after_results("w")
    assert spawned == [1]                                                       # nobody may call again: a watcher
    assert ep.wait_and_stop() and hub.srv is None                               # sleeps out the linger, then stops
    assert clock.t >= ep.state.get("w").resources["ended_at"] + 120


def test_status_alone_stops_the_server_after_the_job(tmp_path, watchers):
    """A caller that polls status until the job ends and never calls after_results: the end of the job schedules the
    stop (a watcher inside the linger), and the server is stopped once the linger has passed."""
    hub = FakeHub(available=("4g.40gb",), run=False)
    ep, clock = make(tmp_path, hub, linger_s=60)
    ep.submit("p", "true\n", Resources(minutes=5))
    (ep._dir("p") / "job.pid").write_text("1")
    assert ep.status("p").state == "working" and watchers == []                  # running: no stop, no watcher
    (ep._dir("p") / "job.done").write_text("exit=0\n")
    assert ep.status("p").state == "completed" and hub.srv is not None          # inside the linger: kept ...
    assert watchers == [ep.state.root]                                          # ... with a watcher to stop it
    assert ep.wait_and_stop() and hub.srv is None and hub.stops == 1
    ep.after_results("p")
    assert watchers == [ep.state.root] and hub.stops == 1                       # stopped already: no second watcher


def test_status_stops_at_once_without_linger(tmp_path, watchers):
    hub = FakeHub(available=("4g.40gb",), run=False)
    ep, _ = make(tmp_path, hub, linger_s=0)
    ep.submit("z", "true\n", Resources(minutes=5))
    (ep._dir("z") / "job.pid").write_text("1"); (ep._dir("z") / "job.done").write_text("exit=3\n")
    assert ep.status("z").state == "failed" and hub.srv is None and watchers == []


def test_no_watcher_while_a_queued_job_takes_the_slice(tmp_path, watchers):
    hub = FakeHub(available=("4g.40gb",), run=False)
    ep, clock = make(tmp_path, hub, linger_s=60)
    ep.submit("q1", "true\n", Resources(minutes=5))
    clock.t += 1
    ep.submit("q2", "true\n", Resources(minutes=5))
    (ep._dir("q1") / "job.pid").write_text("1"); (ep._dir("q1") / "job.done").write_text("exit=0\n")
    assert ep.status("q1").state == "completed"
    assert ep.state.get("q2").resources.get("launched_at") and watchers == [] and hub.srv is not None


def test_environment_prefix_preamble_and_runtime_hook(tmp_path):
    hub = FakeHub(run=False)
    env = JobEnvironment(var_prefix="MYEXP", preamble="source /path/to/setup.sh",
                         runtime=lambda ep: {"a": f"A() {{ ( cd {ep.workdir} && \"$@\" ); }}\n"})
    ep, _ = make(tmp_path, hub, environment=env)
    ep.submit("j", "echo hi\n", Resources(minutes=5))
    text = (ep._dir("j") / "job.sh").read_text()
    assert "export MYEXP_JOB_DIR=" in text and "MYEXP_OUT=" in text and "HEPEP_" not in text
    assert text.index("source /path/to/setup.sh\n") < text.index("echo hi")
    assert ep.runtime()["a"].startswith("A() {") and str(tmp_path / "work") in ep.runtime()["a"]
    bare, _ = make(tmp_path / "b", FakeHub(run=False))
    with pytest.raises(EndpointError, match="runtime hook"):
        bare.runtime()


def test_settings_from_environment_fail_closed(tmp_path, monkeypatch):
    with pytest.raises(site.SiteConfigError, match="HEPEP_EAF_WORKDIR"):
        EAFEndpoint(state_dir=tmp_path, hub_client=FakeHub())
    monkeypatch.setenv("HEPEP_EAF_WORKDIR", str(tmp_path / "shared/work"))
    with pytest.raises(site.SiteConfigError, match="HEPEP_EAF_SHARED_PREFIX"):
        EAFEndpoint(state_dir=tmp_path, hub_client=FakeHub())
    monkeypatch.setenv("HEPEP_EAF_SHARED_PREFIX", str(tmp_path / "shared"))
    monkeypatch.setenv("EAF_LINGER_S", "30")
    monkeypatch.setenv("HEPEP_EAF_MAX_AGE_S", "7200")
    ep = EAFEndpoint(hub_client=FakeHub())
    assert ep.linger_s == 30 and ep.max_age_s == 7200
    assert ep.state.root == site.state_dir("eaf")
    monkeypatch.setenv("HEPEP_EAF_TOKEN_FILE", str(tmp_path / "token"))
    assert EAFEndpoint(state_dir=tmp_path / "s").hub.token_file == str(tmp_path / "token")


def test_watcher_command_names_the_module_and_settings(tmp_path):
    ep, _ = make(tmp_path, FakeHub(run=False))
    argv = ep._watcher_argv()
    assert argv[1:4] == ["-m", "hependpoints.eaf", "stop-idle"]
    assert argv[argv.index("--shared-prefix") + 1] == str(tmp_path)
    assert argv[argv.index("--workdir") + 1] == ep.workdir


def test_cli_stop_idle_with_endpoint_factory(tmp_path, capsys):
    hub = FakeHub(available=("4g.40gb",), run=False)
    hub.start({"imagegpu": "x-40gb"})

    def factory(**kw):
        return EAFEndpoint(hub_client=hub, **kw)
    assert main(["stop-idle", "--state-dir", str(tmp_path / "s"), "--workdir", str(tmp_path / "w"),
                 "--shared-prefix", str(tmp_path)], endpoint_cls=factory) == 0
    assert "stopped" in capsys.readouterr().out and hub.srv is None


@needs_setsid
def test_cli_submit_wait_status_fetch(tmp_path, capsys):
    """The ad-hoc path: a bash script file as a job, waited on and fetched from the command line."""
    hub = FakeHub()

    def factory(**kw):
        return EAFEndpoint(hub_client=hub, start_timeout_s=60, poll_s=10, **kw)
    common = ["--state-dir", str(tmp_path / "s"), "--workdir", str(tmp_path / "w"), "--shared-prefix", str(tmp_path)]
    script = tmp_path / "job.sh"
    script.write_text('echo hello; echo \'{"x": 1.5}\' > "$HEPEP_OUT/metrics.json"\n')
    assert main(["submit", "a1", str(script), "--minutes", "5", *common], endpoint_cls=factory) == 0
    assert '"handle": "a1"' in capsys.readouterr().out
    assert main(["wait", "a1", "--poll", "0.1", "--timeout", "30", *common], endpoint_cls=factory) == 0
    assert '"completed"' in capsys.readouterr().out
    assert main(["fetch", "a1", str(tmp_path / "got"), *common], endpoint_cls=factory) == 0
    assert (tmp_path / "got/a1").is_dir() and "metrics.json" in capsys.readouterr().out
    assert main(["status", "a1", *common], endpoint_cls=factory) == 0
    assert '"completed"' in capsys.readouterr().out


def test_cli_whoami_stop_and_arity(tmp_path, capsys):
    hub = FakeHub(run=False)
    hub.start({"imagegpu": "x-40gb"})

    def factory(**kw):
        return EAFEndpoint(hub_client=hub, **kw)
    common = ["--state-dir", str(tmp_path / "s"), "--workdir", str(tmp_path / "w"), "--shared-prefix", str(tmp_path)]
    assert main(["whoami", *common], endpoint_cls=factory) == 0 and capsys.readouterr().out.strip() == "u"
    assert main(["stop", *common], endpoint_cls=factory) == 0 and hub.srv is None
    for bad in (["status"], ["submit", "only-handle"], ["whoami", "extra"]):
        with pytest.raises(SystemExit):
            main([*bad, *common], endpoint_cls=factory)


# -- spawn profiles and a manual start ------------------------------------------------------------------------------
SPAWN_PAGE = """<form>
<label for="profile-item-small" class="js-profile-label">
  <input type="radio" name="profile" id="profile-item-small" value="small" checked />
  <div><h3>Small &amp; cheap</h3>
  <p>one   GPU slice</p></div>
</label>
<input type="radio" name="profile" id="profile-item-big" value="big">
<label for="profile-item-big">Big</label>
<select name="image"><option value="img-a" selected>Image A</option><option value="img-b">Image B</option></select>
<input type="checkbox" name="debug" value="on"> Debug mode
<input type="hidden" name="_xsrf" value="x1">
<input type="text" name="free" value="not a choice">
</form>"""

FIELDS = [
    {"tag": "input", "type": "radio", "name": "profile", "value": "small", "id": "profile-item-small", "checked": True,
     "label": "Small & cheap one GPU slice"},
    {"tag": "input", "type": "radio", "name": "profile", "value": "big", "id": "profile-item-big", "label": "Big"},
    {"tag": "select", "name": "image", "label": ""},
    {"tag": "option", "name": "image", "value": "img-a", "selected": True, "label": "Image A"},
    {"tag": "option", "name": "image", "value": "img-b", "label": "Image B"},
    {"tag": "input", "type": "checkbox", "name": "debug", "value": "on", "label": "Debug mode"},
]                                                   # the hidden _xsrf token and the text input are left out


def test_spawn_fields_of_a_page():
    assert spawn_fields(SPAWN_PAGE) == FIELDS
    assert spawn_fields("") == [] and spawn_fields("<p>no form</p>") == []
    long = spawn_fields(f'<select name="s"><option value="v">{"x" * 500}</option></select>')
    assert len(long[1]["label"]) == 200


def test_spawn_fields_edge_cases():
    page = """<select name="s"><option value="a">A<option value="b" SELECTED>B</select>
<input name="t" value="untyped"> <INPUT TYPE="RADIO" NAME="r" VALUE="R1" ID="r1"><label for="r1">Upper</label>
<label for="w"><input type="radio" id="w" name="p" value="w"> Small <b>GPU</b></label>
<label for="sel">Image: <select id="sel" name="img"><option value="i1">One</option></select></label>
<label for="n"><input type="checkbox" id="n" name="n" value="1"> Outer <label>inner</label> tail</label>
<input type="hidden" name="keep" value="k">"""
    got = spawn_fields(page)
    assert [(f["tag"], f.get("name"), f.get("value"), f["label"]) for f in got] == [
        ("select", "s", None, ""),
        ("option", "s", "a", "A"),                  # no </option>: its text ends at the next tag
        ("option", "s", "b", "B"),
        ("input", "r", "R1", "Upper"),              # TYPE="RADIO"; the untyped (text) input is left out
        ("input", "p", "w", "Small GPU"),           # the wrapping label names it whole
        ("select", "img", None, "Image:"),          # not its options' texts
        ("option", "img", "i1", "One"),
        ("input", "n", "1", "Outer inner tail"),    # a nested label does not end the outer one
        ("input", "keep", "k", ""),
    ]
    assert got[2]["selected"] is True and got[3]["type"] == "radio" and got[3]["id"] == "r1"


def test_parse_options():
    assert parse_options(["profile=small", "image=a=b", "empty="]) == {"profile": "small", "image": "a=b", "empty": ""}
    assert parse_options([]) == {}
    for bad in (["noequals"], ["=v"], ["k=1", "k=2"]):
        with pytest.raises(ValueError):
            parse_options(bad)


def test_profiles_from_the_hub(tmp_path):
    hub = FakeHub(run=False)
    ep, _ = make(tmp_path, hub)
    assert ep.profiles() == FIELDS
    hub.start({"imagegpu": "x-20gb"})
    with pytest.raises(EndpointError, match="only while no server runs"):
        ep.profiles()


class SlowHub(FakeHub):
    """A started server becomes ready after `polls` server() calls."""

    def __init__(self, polls):
        super().__init__(run=False)
        self.polls, self.seen = polls, 0

    def start(self, options):
        self.starts.append(dict(options))
        self.srv = {"ready": False, "pending": "spawn", "url": "/user/u/", "user_options": options}

    def server(self):
        if self.srv and not self.srv["ready"]:
            self.seen += 1
            if self.seen > self.polls:
                self.srv = dict(self.srv, ready=True, pending=None)
        return self.srv


def test_start_server_with_chosen_options(tmp_path):
    hub = SlowHub(polls=3)
    ep, clock = make(tmp_path, hub)
    s = ep.start_server({"profile": "big", "image": "img-b"})
    assert s["ready"] and s["user_options"] == {"profile": "big", "image": "img-b"}
    assert hub.starts == [{"profile": "big", "image": "img-b"}] and clock.t > 1000.0
    assert ep.start_server({"profile": "small"})["user_options"] == {"profile": "big", "image": "img-b"}
    assert len(hub.starts) == 1                                          # a ready server is left as it is


def test_start_server_reports_a_failed_spawn(tmp_path):
    class FailingHub(SlowHub):
        def server(self):
            if self.srv and not self.srv["ready"]:
                self.seen += 1
                if self.seen > self.polls:
                    self.srv = None                 # the spawn failed: the hub dropped the server
            return self.srv
    hub = FailingHub(polls=2)
    ep, clock = make(tmp_path, hub)
    with pytest.raises(EndpointError, match="spawn failed"):
        ep.start_server({"profile": "small"}, timeout_s=900)
    assert clock.t < 1100.0                         # at once, not after the timeout


def test_start_server_not_ready_in_time_or_busy(tmp_path):
    hub = SlowHub(polls=10 ** 6)
    ep, clock = make(tmp_path, hub)
    with pytest.raises(EndpointError, match="not ready after 30 s"):
        ep.start_server({"profile": "small"}, timeout_s=30)
    assert clock.t >= 1030.0 and hub.stops == 0                         # the spawn is left running
    with pytest.raises(EndpointError, match="starting or stopping"):
        ep.start_server({"profile": "small"})
    assert len(hub.starts) == 1


class _Resp:
    def __init__(self, body):
        self.body, self.status = body, 200

    def read(self):
        return self.body

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _token(tmp_path):
    tok = tmp_path / "token"
    tok.write_text("t0\n")
    tok.chmod(0o600)
    return str(tok)


def test_hub_spawn_page_is_read_as_text(tmp_path, monkeypatch):
    seen = []

    def fake_open(req, timeout):
        seen.append((req.get_method(), req.full_url, req.get_header("Authorization")))
        if req.full_url.endswith("/hub/api/user"):
            return _Resp(b'{"name": "u"}')
        return _Resp(SPAWN_PAGE.encode())
    monkeypatch.setattr(E, "_open", fake_open)
    hub = E.HubClient("https://hub.example.org/", _token(tmp_path))
    assert hub.spawn_page() == SPAWN_PAGE
    assert seen == [("GET", "https://hub.example.org/hub/api/user", "token t0"),
                    ("GET", "https://hub.example.org/hub/spawn/u", "token t0")]


def test_a_redirect_is_not_followed(tmp_path, monkeypatch):
    import email.message
    import urllib.error
    msg = email.message.Message()
    msg["Location"] = "https://idp.example.org/login?next=x"

    def fake_open(req, timeout):
        raise urllib.error.HTTPError(req.full_url, 302, "Found", msg, None)
    monkeypatch.setattr(E, "_open", fake_open)
    hub = E.HubClient("https://hub.example.org", _token(tmp_path))
    with pytest.raises(EndpointError, match=r"302 redirect to /login \(not followed\)"):
        hub.call("GET", "/hub/spawn/u", raw=True)
    handler = E._NoRedirect()
    req = E.urllib.request.Request("https://hub.example.org/x", headers={"Authorization": "token t0"})
    assert handler.redirect_request(req, None, 302, "Found", msg, "https://idp.example.org/") is None


def test_cli_profiles_and_start(tmp_path, capsys):
    import json
    page = tmp_path / "spawn.html"
    page.write_text(SPAWN_PAGE)

    def no_endpoint(**kw):
        raise AssertionError("profiles --html needs no endpoint, token or hub")
    assert main(["profiles", "--html", str(page)], endpoint_cls=no_endpoint) == 0
    assert [json.loads(line) for line in capsys.readouterr().out.splitlines()] == FIELDS

    hub = FakeHub(run=False)

    def factory(**kw):
        return EAFEndpoint(hub_client=hub, **kw)
    common = ["--state-dir", str(tmp_path / "s"), "--workdir", str(tmp_path / "w"), "--shared-prefix", str(tmp_path)]
    assert main(["profiles", *common], endpoint_cls=factory) == 0
    assert len(capsys.readouterr().out.splitlines()) == len(FIELDS)
    assert main(["start", "imagegpu=x-20gb", "profile=p", "--start-timeout", "5", *common], endpoint_cls=factory) == 0
    out = capsys.readouterr()
    assert json.loads(out.out)["user_options"] == {"imagegpu": "x-20gb", "profile": "p"} and not out.err
    assert main(["start", "profile=q", "--start-timeout", "5", "x=1", *common], endpoint_cls=factory) == 0   # intermixed
    assert "already running" in capsys.readouterr().err and hub.starts == ["2g.20gb"]
    assert main(["profiles", *common], endpoint_cls=factory) == 1                 # an error is a message, exit 1
    assert "only while no server runs" in capsys.readouterr().err
    assert main(["server", *common], endpoint_cls=factory) == 0
    assert json.loads(capsys.readouterr().out)["url"] == "/user/u/"
    for bad in (["start", "noequals"], ["server", "--html", str(page)], ["profiles", "extra"]):
        with pytest.raises(SystemExit):
            main([*bad, *common], endpoint_cls=factory)
