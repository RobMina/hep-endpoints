# Streamed inputs: copy, compute, delete

`hependpoints.staging` runs jobs on inputs that may not be stored on the endpoint (an experiment's internal data, for
example): the inputs are streamed into the running job's node storage, used there, and deleted when the job exits,
and the job leaves a deletion receipt without which its results are refused. It needs an endpoint with `read_file`,
`run_on_node` and `stream_in` (`SlurmSSHEndpoint`: `srun --overlap` steps of the running job) and pairs with the
artifact bindings ([artifact-bindings.md](artifact-bindings.md)), which pin the bytes every staged file must have.

## The protocol

1. **Job side, at start.** The job makes its staging directory (node tmpfs, e.g. `/dev/shm`, or `$TMPDIR`), installs
   an EXIT trap that deletes it and appends a line to `$<OUT>/cleanup.txt`, and announces where it runs: it writes
   `$(hostname) <dir> [extra words]` to `<job dir>/inbox`. Then it waits until every `ready` marker exists, at most a
   budget (exit 3 after it), and records the wait in `$<OUT>/wait.json`.
2. **Controller side.** On each poll (a background thread per job, or one step per `status` call) the controller
   reads the inbox; once it is there it streams each file from the source host through itself into the directory
   (`ssh <source> cat <file>` piped into `srun ... cat > <dest> && md5sum <dest>`; nothing touches the controller's
   disk), compares the md5 the node computed with the pinned one, rehashes the whole directory against the pinned
   entries (`artifacts.verify_cache`) and touches `ready`. Any failure marks the handle `streamerr` and cancels the
   job.
3. **Job side, at exit.** The trap deletes the directory and writes the receipt, whatever the exit code: `deleted
   <dir>` when the directory is really gone, else `cleanup failed: <dir>`.
4. **Results.** `require_receipt(out, handle)` refuses a fetched output directory without `cleanup.txt`, without a
   `deleted` line in it, or with a `cleanup failed` line.

A **node-shared cache** lets the jobs of one user on one node share a large input set: `node_cache_shell` defines
`hold`/`release` functions over a cache directory `$S` with one holder file per job under `flock`; `hold` first drops
the holder files of jobs that have left the queue (`squeue`), so a killed job cannot keep the copy alive, and the last
`release` deletes the cache and writes `deleted <label> $S` to the receipt. `hold` exits the job with 3 unless `$S`
and the lock file belong to this user and are not symbolic links (`$S` is made mode 700), so another user who creates
the name first in a shared directory such as `/dev/shm` never receives the inputs; `release` does nothing unless
`hold` succeeded. Holders are pruned only from one `squeue -a -t all -u <user>` listing that succeeded and lists this job, so a
failing `squeue` (or a run outside Slurm) prunes nothing. The lock name is predictable too: another user who creates
it first can make every `hold` on that node exit 3 (refused, never shared). The cache key in its path should identify
the pinned input set (for example `artifacts.input_digest`), so a job only ever finds the bytes it was bound to. A
job finding the cache ready (its inbox says `have`) streams nothing; the controller still rehashes the cache before
it lets the job go on, and never overwrites a ready directory whose bytes differ (`StagingError`).

## Job side: shell fragments

Each function returns shell text ending in a newline; `out_var` is the endpoint's `JobEnvironment.out_var`
(default `HEPEP_OUT`). The fragments are plain strings, so a task renderer can build its job body once, with
placeholders such as `@waits@` left for later substitution.

| Function | Renders |
|---|---|
| `cleanup_trap(dir_var="L", out_var, receipt="cleanup.txt", first="", strict=False)` | the EXIT trap; `first` runs before the deletion (e.g. the cache release); the receipt line is `deleted $<dir_var>` only if the directory is really gone, else `cleanup failed: $<dir_var>`; `strict` also exits 7 then |
| `node_cache_shell(cache, lock, hold, release, label, subdirs, out_var)` | `S=<cache>; LOCK=<lock>; J=$SLURM_JOB_ID` and the hold/release functions |
| `cache_state_shell(var, ready)` | `<var>=have` or `need` |
| `inbox_shell(words, out_var, comment="")` | `echo "$(hostname) <words>" > "$(dirname "$<OUT>")/inbox"` |
| `wait_shell(ready, budget, sleep_s=3)` | the wait loop over the ready markers, exit 3 after `budget` seconds |
| `wait_record_shell(out_var, extra={})` | `{"input_wait_s": ..., <extra>}` into `$<OUT>/wait.json` |

```python
from hependpoints import staging as S

body = ('L=$(mktemp -d /dev/shm/myexp_j${SLURM_JOB_ID:-0}_XXXXXXXX) || exit 3\n'
        + S.cleanup_trap("L", "MYEXP_OUT")
        + S.inbox_shell(("$L",), "MYEXP_OUT") + S.wait_shell(('$L/ready',), "@waits@")
        + S.wait_record_shell("MYEXP_OUT")
        + 'run_analysis --inputs "$L" --out "$MYEXP_OUT"\n')
```

## Controller side

- `SshCatSource(host, root, runner)`: `argv(rel)` is `ssh -o BatchMode=yes <host> cat <root>/<rel>`; `md5(rel)` and
  `fingerprint(rel)` hash on the source host (what `artifacts.resolve_inputs` pins). Defaults: `HEPEP_SOURCE_HOST`
  (when first needed) and `HEPEP_SOURCE_ROOT`; a subclass reads its own variables through `HOST_VARS`, `ROOT_VARS`
  or `default_host()`.
- `wait_budget_s(nbytes, mbps=None, floor_s=1800, slack_s=600, env="HEPEP_STREAM_MBPS", default=4.0)`: the job's
  input deadline, `slack_s + nbytes / rate`, at least `floor_s`. Count every byte that may queue on the controller's
  link before the job's last file (the other jobs of the same submission too). `stream_rate` validates the rate.
- `ChannelSlots(n, root)`: at most `n` concurrent stream channels across processes (flock'ed slot files). Each stream
  holds an ssh channel to the source and one to the endpoint; sshd caps the sessions of one connection (`MaxSessions`,
  often 10), so concurrent streams and polling share that budget.
- `stream_file(ep, handle, node, dest, argv, md5, label, channel, retries, retry_s)`: one file, its md5 checked;
  transfer errors retried, digest mismatches not. `stream_entries(..., streams)` streams manifest entries, one by one
  or in a thread pool (`parallel`).
- `stage_dir(ep, handle, node, directory, entries, fill, verify)`: `have` when the directory is ready (its bytes
  rehashed, never overwritten on a mismatch) or `streamed` after `fill()`, verification and `touch ready`.
- `NodeLocks().hold(root, key, local_key)` and `node_cache_key(ep, node, directory)`: one writer per node cache, in
  this process and across processes sharing a state root (`submission_lock`).
- `StreamedTask`: a mixin with the progress marks (`<dir>/<handle>.streamed`, `.streamerr`, ...) and the driver
  `_stream(handle, *args)`, which runs `stream_step(*args)` once (`background=False`) or keeps one daemon thread per
  handle polling every `poll_s` until the handle is settled or its job has left the queue. With background threads
  the controller process must stay up, and reach both the source and the endpoint, for the job's lifetime.
- `require_receipt(out, handle, label, what)`: the receipt exists, has a `deleted` line and no `cleanup failed` line.

## Limits

- The deletion is the job's: a node crash before the trap runs leaves the directory on the node until the next job
  of the same user prunes it (the shared cache's `hold`) or the site cleans its tmpfs; the missing receipt then
  refuses the results.
- The source is not snapshotted: a file replaced after resolution no longer matches its pinned digests and the
  transfer fails.
- Streaming through the controller is bound by its link; size the wait budget from measured rates.
