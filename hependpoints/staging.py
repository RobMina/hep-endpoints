"""Copy-compute-delete staging: inputs that may not be stored on an endpoint are streamed into a running job's node
storage, used there and deleted when the job exits, with a deletion receipt the results are refused without.

The job announces where it runs (``<job dir>/inbox``: its node, its staging directory, optional extra words), the
controlling host pipes each file from a source host through itself into that directory (``ssh <source> cat`` into
``srun --overlap ... cat >``, never to its own disk; ``SlurmSSHEndpoint.stream_in``), checks the md5 the node computed,
rehashes the staged bytes against the pinned manifest entries (``artifacts.verify_cache``) and touches ``ready``. The
job waits for ``ready`` at most a budget, and its EXIT trap deletes the directory and appends to
``$<OUT>/cleanup.txt``. A cache directory may be shared by the jobs of one user on one node (one holder file per job
under flock; holders of jobs that left the queue are pruned; the last holder deletes it, with a receipt line).

Job side, shell fragments rendered from parameters (each ends with a newline; ``out_var`` is the endpoint's
JobEnvironment.out_var):
  cleanup_trap       the EXIT trap: delete the staging directory, append the receipt (failure recorded)
  node_cache_shell   the hold/release functions of a node-shared cache directory (Slurm: squeue prunes holders)
  cache_state_shell  ``have`` or ``need`` of a ready marker, into a variable
  inbox_shell        announce node, directory and extra words in ``<job dir>/inbox``
  wait_shell         wait for every ready marker, at most a budget (exit 3 after it)
  wait_record_shell  the input wait (and extra fields) into ``$<OUT>/wait.json``
Controller side:
  SshCatSource       files read with ``ssh <host> cat <root>/<rel>`` (md5sum and fingerprint over ssh too)
  stream_rate, wait_budget_s   the job's input deadline: slack + bytes at an assumed link rate, at least a floor
  ChannelSlots       cross-process cap on concurrent stream channels (flock'ed slot files)
  read_inbox, stream_file, stream_entries, parallel, stage_dir   the transfer steps
  NodeLocks, node_cache_key    one writer per node cache (in-process lock and cross-process submission_lock)
  StreamedTask       mixin: progress marks and the stream driver (background threads or step-wise from status)
  require_receipt    refuse a result without the deletion receipt, or whose receipt records a failure

Defaults come from arguments or ``HEPEP_*`` variables (``HEPEP_SOURCE_HOST``, ``HEPEP_SOURCE_ROOT``,
``HEPEP_STREAM_MBPS``); nothing here names a site, host or path. See docs/staging.md.
"""
from __future__ import annotations

import fcntl
import math
import os
import shlex
import subprocess
import threading
import time
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Sequence

from . import EndpointError, artifacts, site
from .submission import submission_lock

DEFAULT_OUT_VAR = artifacts.DEFAULT_OUT_VAR
RECEIPT = "cleanup.txt"
CLEANUP_FAILED = "cleanup failed"     # the receipt word of a deletion that did not happen (require_receipt refuses it)
INBOX = "inbox"


class StagingError(EndpointError, ValueError):
    """A staging step failed (digest mismatch, cache check). Both an EndpointError and a ValueError, so callers that
    catch either one see it."""


# -- job side: shell fragments ---------------------------------------------------------------------------------------
def cleanup_trap(dir_var: str = "L", out_var: str = DEFAULT_OUT_VAR, receipt: str = RECEIPT, first: str = "",
                 strict: bool = False) -> str:
    """The EXIT trap deleting ``$<dir_var>`` and appending the receipt line to ``$<out_var>/<receipt>``. `first`: shell
    text run before the deletion (e.g. ``"cache_release; "``). The line says ``deleted $<dir_var>`` only when the
    directory is really gone; otherwise (deletion failed, or the variable is empty) it says ``cleanup failed``, which
    require_receipt refuses. strict: the job then also exits 7; otherwise it keeps its own exit code."""
    v = f"${{{dir_var}-}}"                       # set -u safe
    d, r = f'"{v}"', f'"${out_var}/{receipt}"'
    stamp = 'echo "$(date -Is) $(hostname)'
    gone = f'[ -n {d} ] && rm -rf -- {d} && [ ! -e {d} ]'
    ok, bad = f'{stamp} deleted {v}" >> {r}', f'{stamp} {CLEANUP_FAILED}: {v}" >> {r}'
    if strict:
        return f"trap 'rc=$?; {first}if {gone}; then {ok}; else {bad}; rc=7; fi; exit \"$rc\"' EXIT\n"
    return f"trap '{first}if {gone}; then {ok}; else {bad}; fi' EXIT\n"


def node_cache_shell(cache: str, lock: str, hold: str = "cache_hold", release: str = "cache_release",
                     label: str = "node cache", subdirs: Sequence[str] = (), out_var: str = DEFAULT_OUT_VAR,
                     receipt: str = RECEIPT) -> str:
    """Shell functions `hold` and `release` of a cache directory shared by the jobs of one user on one node.

    Sets S (the cache, shell word `cache`, e.g. ``/dev/shm/<prefix>_${USER}_<key>``), LOCK (the flock file, `lock`)
    and J (the Slurm job id). `hold` creates ``$S/holders`` (and ``$S/<subdir>``), drops holder files of jobs no longer
    in squeue (a killed job cannot keep the copy alive) and adds this job's; `release` removes it and, as the last
    holder, deletes ``$S`` and appends ``deleted <label> $S`` to the receipt (``cleanup failed`` if it is still there).

    `hold` exits the job with 3 unless ``$S`` and ``$LOCK`` are this user's own, not symbolic links, and ``$S`` is a
    directory (it is made mode 700): another user who made the name first in a shared directory gets nothing, and
    `release` does nothing unless `hold` succeeded (variable ``<hold>_ok``). Holders
    are pruned only from one squeue listing of this user's jobs (all partitions and states) that succeeded and lists
    this job, so a failing squeue (or a run outside Slurm, J=0) prunes nothing rather than every holder. `release`
    always returns 0, so a calling script's ``set -e`` does not cut its EXIT trap short."""
    dirs = "".join(f' "$S/{d}"' for d in subdirs)
    held, own = f"{hold}_ok", '[ ! -L "$LOCK" ] && { [ ! -e "$LOCK" ] || [ -O "$LOCK" ]; }'
    refuse = f'{{ echo "{label}: cannot hold $S (not a private directory of this user, or no lock)"; exit 3; }}'
    return (f'S={cache}; LOCK={lock}; J=${{SLURM_JOB_ID:-0}}; {held}=\n'
            f'{hold}() {{ {own} || {refuse}\n'
            f'  ( flock 9 || exit 3; [ -O "$LOCK" ] && [ ! -L "$LOCK" ] && [ ! -L "$S" ] || exit 3\n'
            '  mkdir -p -m 700 "$S" && [ -d "$S" ] && [ ! -L "$S" ] && [ -O "$S" ] && chmod 700 "$S" '
            f'&& mkdir -p "$S/holders"{dirs} || exit 3\n'
            '  q=$(squeue -a -h -t all -u "$(id -un)" -o %A 2>/dev/null) && printf \'%s\\n\' $q | grep -qx -- "$J" && '
            'for h in "$S"/holders/*; do [ -e "$h" ] || continue; '
            'printf \'%s\\n\' $q | grep -qx -- "${h##*/}" || rm -f -- "$h"; done\n'
            f'  touch "$S/holders/$J" ) 9>>"$LOCK" || {refuse}; {held}=1; }}\n'
            f'{release}() {{ [ -n "${held}" ] || return 0; ( flock 9 || exit 0; rm -f "$S/holders/$J"; '
            '[ -z "$(ls -A "$S/holders" 2>/dev/null)" ] && '
            f'{{ if rm -rf -- "$S" && [ ! -e "$S" ]; then echo "$(date -Is) $(hostname) deleted {label} $S"; '
            f'else echo "$(date -Is) $(hostname) {CLEANUP_FAILED}: {label} $S"; fi >> "${out_var}/{receipt}"; }} ) '
            '9>>"$LOCK" || :; }\n')


def cache_state_shell(var: str, ready: str) -> str:
    """``<var>=have`` when the ready marker `ready` exists, else ``need``."""
    return f'{var}=$( [ -f "{ready}" ] && echo have || echo need )\n'


def inbox_shell(words: Sequence[str], out_var: str = DEFAULT_OUT_VAR, comment: str = "", name: str = INBOX) -> str:
    """The job announces ``$(hostname) <words...>`` in ``<job dir>/<name>`` (the parent of ``$<out_var>``), which the
    controller reads (read_inbox). `comment`: text after the command on the same line."""
    return f'echo "{" ".join(("$(hostname)",) + tuple(words))}" > "$(dirname "${out_var}")/{name}"{comment}\n'


def wait_shell(ready: Sequence[str], budget, sleep_s: int = 3) -> str:
    """Wait until every ready marker exists, polling every sleep_s, at most `budget` seconds (a number or a
    placeholder); exit 3 after it. Starts the clock ``tw`` that wait_record_shell reads."""
    cond = " && ".join(f'[ -f "{r}" ]' for r in ready)
    return (f"tw=$SECONDS; while [ $((SECONDS-tw)) -lt {budget} ]; do {cond} && break; sleep {sleep_s}; done\n"
            f'{cond} || {{ echo "no input arrived within {budget} s"; exit 3; }}\n')


def wait_record_shell(out_var: str = DEFAULT_OUT_VAR, extra: Optional[Mapping[str, str]] = None,
                      name: str = "wait.json") -> str:
    """``{"input_wait_s": <seconds since tw>, <extra>...}`` into ``$<out_var>/<name>``. `extra`: JSON field ->
    JSON value as shell text (a string value with its plain quotes, e.g. ``'"$STATE"'``)."""
    fields = "".join(f', "{k}": {v}' for k, v in (extra or {}).items())
    text = ('{"input_wait_s": $((SECONDS-tw))' + fields + "}").replace('"', '\\"')
    return f'echo "{text}" > "${out_var}/{name}"\n'


# -- controller side -------------------------------------------------------------------------------------------------
class SshCatSource:
    """Where the inputs live: read with ``ssh <host> cat <root>/<rel>``, never copied to the controlling host's disk.

    host: argument, else the first of HOST_VARS set (when first needed). root: argument, else ROOT_VARS (at
    construction). runner: ``runner(argv, capture_output=True, timeout=...)`` for md5sum and fingerprint (default
    subprocess.run). Subclasses change the defaults through HOST_VARS / ROOT_VARS or default_host(), and the prefix of
    their error messages through `label`."""
    HOST_VARS = ("HEPEP_SOURCE_HOST",)
    ROOT_VARS = ("HEPEP_SOURCE_ROOT",)
    CONFIG_HINT = site.DEFAULT_HINT
    label = "source"

    def __init__(self, host: str | None = None, root: str | None = None, runner=None):
        self._host = host
        self.root = (root or site.require(*self.ROOT_VARS, hint=self.CONFIG_HINT)).rstrip("/")
        self.runner = runner

    def default_host(self) -> str:
        return site.require(*self.HOST_VARS, hint=self.CONFIG_HINT)

    @property
    def host(self) -> str:
        return self._host or self.default_host()

    @host.setter
    def host(self, value: str) -> None:     # explicit retarget: overrides the environment for this source
        self._host = value

    def path(self, rel: str) -> str:
        return f"{self.root}/{rel}"

    def ssh(self, command: str) -> List[str]:
        return ["ssh", "-o", "BatchMode=yes", self.host, command]

    def argv(self, rel: str) -> List[str]:
        """The command whose stdout is the file (what stream_in pipes into the job)."""
        return self.ssh("cat " + shlex.quote(self.path(rel)))

    def md5(self, rel: str) -> str:
        p = (self.runner or subprocess.run)(self.ssh("md5sum " + shlex.quote(self.path(rel))),
                                            capture_output=True, timeout=600)
        if p.returncode:
            raise EndpointError(f"{self.label}: md5sum of {rel} on {self.host} failed: {p.stderr[-200:]!r}")
        return p.stdout.decode().split()[0]

    def fingerprint(self, rel: str) -> dict:
        """md5, sha256 and size of the file, hashed on the source host (artifacts.resolve_inputs pins them)."""
        p = (self.runner or subprocess.run)(self.ssh(artifacts.fingerprint_command(self.path(rel))),
                                            capture_output=True, timeout=900)
        if p.returncode:
            raise EndpointError(f"artifact fingerprint failed for {rel}: {p.stderr[-200:]!r}")
        return artifacts.parse_fingerprint(p.stdout.decode())


def stream_rate(mbps=None, env: str = "HEPEP_STREAM_MBPS", default: float = 4.0, label: str = "staging") -> float:
    """The assumed link rate [MB/s]: `mbps`, else $<env> (set but empty is invalid), else `default`; ValueError
    naming `env` unless it is a finite positive number."""
    if mbps is None:
        mbps = os.environ.get(env, default)
    try:
        if isinstance(mbps, bool):
            raise ValueError
        mbps = float(mbps)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{label}: {env} must be a finite positive number") from None
    if not math.isfinite(mbps) or mbps <= 0:
        raise ValueError(f"{label}: {env} must be a finite positive number")
    return mbps


def wait_budget_s(nbytes: float, mbps=None, floor_s: float = 1800, slack_s: float = 600,
                  env: str = "HEPEP_STREAM_MBPS", default: float = 4.0, label: str = "staging") -> int:
    """Job-side input deadline [s]: slack_s + nbytes at the link rate (stream_rate), at least floor_s. Size nbytes as
    everything that may queue on the controlling host's link before this job's last file (other jobs included)."""
    mbps = stream_rate(mbps, env, default, label)
    wait = slack_s + nbytes / (mbps * 1e6)
    if not math.isfinite(wait):
        raise ValueError(f"{label}: {env} is too small for a finite input wait budget")
    return int(max(floor_s, wait))


class ChannelSlots:
    """Cross-process semaphore: n lock files under root, one held (flock) per open channel. Each stream is an ssh
    channel to the source and one to the endpoint; sshd caps the sessions of one connection (MaxSessions), and every
    caller process may be separate, so an in-process cap cannot bound them. A context manager, usable from threads."""

    def __init__(self, n: int, root):
        self.n, self.root = max(1, n), Path(os.path.expanduser(root))
        self._local = threading.local()

    def __enter__(self):
        self.root.mkdir(parents=True, exist_ok=True)
        while True:
            for i in range(self.n):
                fh = open(self.root / f"slot{i}", "a")
                try:
                    fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except OSError:
                    fh.close()
                    continue
                self._local.__dict__.setdefault("held", []).append(fh)
                return self
            time.sleep(0.5)

    def __exit__(self, *exc):
        fh = self._local.held.pop()
        fcntl.flock(fh, fcntl.LOCK_UN)
        fh.close()


def read_inbox(ep, handle: str, name: str = INBOX) -> List[str]:
    """The words the job wrote with inbox_shell (node, directory, extras); [] before the job has started."""
    return ep.read_file(handle, name).split()


def stream_file(ep, handle: str, node: str, dest: str, argv: Sequence[str], md5: str, label: str, channel=None,
                retries: int = 0, retry_s: float = 20.0) -> str:
    """Stream one file (stdout of argv) into `dest` on the job's node and check the md5 the node computed. channel: a
    context manager held around each transfer (ChannelSlots, a semaphore). A transfer error (EndpointError) is retried
    `retries` times after retry_s x attempt seconds; a digest mismatch is a StagingError at once."""
    for attempt in range(retries + 1):
        try:
            with (channel if channel is not None else nullcontext()):
                got = ep.stream_in(handle, node, dest, argv)
        except EndpointError:
            if attempt == retries:
                raise
            time.sleep(retry_s * (attempt + 1))
            continue
        if got != md5:
            raise StagingError(f"md5 mismatch for {label}: {got} != {md5}")
        return got


def parallel(calls: Iterable[Callable[[], object]], workers: Optional[int] = None) -> list:
    """Run the calls and return their results in order. workers None: one after the other in this thread, stopping at
    the first error; a number: a pool of that many threads, every call runs and the first error in call order is
    raised once all have finished."""
    calls = list(calls)
    if workers is None:
        return [c() for c in calls]
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(c) for c in calls]
        return [f.result() for f in futures]


def stream_entries(ep, handle: str, node: str, directory: str, entries: Sequence[Mapping], streams: Optional[int] = None,
                   channel=None, retries: int = 0, retry_s: float = 20.0) -> None:
    """Stream manifest entries (artifacts.resolve_inputs: src, dest, md5, argv) into `directory`, in the given order;
    streams: parallel() workers (None: one by one)."""
    def one(e):
        return lambda: stream_file(ep, handle, node, f"{directory}/{e['dest']}", e["argv"], e["md5"], e["src"],
                                   channel=channel, retries=retries, retry_s=retry_s)
    parallel([one(e) for e in entries], streams)


def stage_dir(ep, handle: str, node: str, directory: str, entries: Sequence[Mapping], fill: Callable[[], object],
              verify: Optional[Callable] = None,
              ready_error: str = "ready input cache does not match the bound manifest; refusing overwrite",
              streamed_error: str = "streamed input cache does not match the bound manifest") -> str:
    """Make `directory` on the job's node hold exactly `entries`, then mark it ready. 'have' when it already was
    ready (its bytes are rehashed all the same: a marker is not content evidence, and a mismatch is never
    overwritten), 'streamed' after fill() streamed it, its bytes were verified and ``ready`` was touched.
    verify(ep, handle, node, directory, entries) -> bool, default artifacts.verify_cache. StagingError on a mismatch."""
    verify = verify or artifacts.verify_cache
    have = ep.run_on_node(handle, node, f"test -f {shlex.quote(directory)}/ready && echo have || true").strip()
    if have == "have":
        if not verify(ep, handle, node, directory, entries):
            raise StagingError(ready_error)
        return "have"
    fill()
    if not verify(ep, handle, node, directory, entries):
        raise StagingError(streamed_error)
    ep.run_on_node(handle, node, f"touch {shlex.quote(directory)}/ready")
    return "streamed"


def node_cache_key(ep, node: str, directory: str) -> str:
    """Lock key of one cache directory on one node of one endpoint."""
    return artifacts.digest([getattr(ep, "host", ""), node, directory])


class NodeLocks:
    """One writer per node cache: an in-process lock per key (threads of this process) and a cross-process
    submission_lock(root, key) (cooperating processes sharing a state root)."""

    def __init__(self):
        self._locks: Dict[str, threading.Lock] = {}
        self._guard = threading.Lock()

    @contextmanager
    def hold(self, root, key: str, local_key: Optional[str] = None, lock=submission_lock):
        """Hold the cache `key` (local_key: the in-process lock's key when it differs, e.g. the node)."""
        with self._guard:
            local = self._locks.setdefault(key if local_key is None else local_key, threading.Lock())
        with local, lock(Path(root), key):
            yield


class StreamedTask:
    """Mixin for a task whose jobs get their inputs streamed in: progress marks and the stream driver.

    The class sets ``dir`` (a Path for the marks ``<handle>.<what>``), ``background``, ``poll_s``, ``_threads``
    ({}) and ``_lock`` (a threading.Lock), and defines ``stream_step(*args) -> 'waiting' | 'gone' | 'streamed' |
    'error'`` that marks ``streamed`` or ``streamerr``. With background, ``_stream`` keeps one daemon thread per handle
    that repeats the step every poll_s until either mark exists or the job is gone; the caller's process must stay up
    for that time. Without background, each call (e.g. from status) runs one step."""

    def _mark(self, handle: str, what: str, text: str = "") -> None:
        (Path(self.dir) / f"{handle}.{what}").write_text(text)

    def _has(self, handle: str, what: str) -> bool:
        return (Path(self.dir) / f"{handle}.{what}").exists()

    def _settled(self, handle: str) -> bool:
        return self._has(handle, "streamed") or self._has(handle, "streamerr")

    def _stream(self, handle: str, *args) -> None:
        """Drive stream_step(*args) for `handle`: once now (not background) or in its thread."""
        if self._settled(handle):
            return
        if not self.background:
            self.stream_step(*args)
            return
        with self._lock:
            t = self._threads.get(handle)
            if t is None or not t.is_alive():
                t = threading.Thread(target=self._stream_loop, args=(handle, *args), daemon=True)
                self._threads[handle] = t
                t.start()

    def _stream_loop(self, handle: str, *args) -> None:
        while not self._settled(handle):
            if self.stream_step(*args) == "gone":
                return
            time.sleep(self.poll_s)


def require_receipt(out, handle: str, label: str = "staging", what: str = "internal inputs",
                    receipt: str = RECEIPT) -> None:
    """ValueError unless the fetched output directory `out` holds the deletion receipt: at least one ``deleted`` line
    and no ``cleanup failed`` line (cleanup_trap and node_cache_shell write those)."""
    path = Path(out) / receipt
    if not path.exists():
        raise ValueError(f"{label}: {handle!r} staged {what} but wrote no cleanup record")
    lines = path.read_text(errors="replace").splitlines()
    failed = [ln for ln in lines if CLEANUP_FAILED in ln]
    if failed:
        raise ValueError(f"{label}: {handle!r} staged {what} but did not delete them: {failed[0].strip()}")
    if not any("deleted" in ln.split() for ln in lines):
        raise ValueError(f"{label}: {handle!r} staged {what} but its cleanup record has no deletion line")
