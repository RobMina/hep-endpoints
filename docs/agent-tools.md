# Agent tool servers, the directory queue and CVMFS

## Point worker (`hependpoints.pointworker`)

A point is a named group of jobs, for example the jobs of one design point that an agent tool submitted. Some backends
need a live process while a job runs (one that streams inputs on every status call), so a point must not depend on
the caller staying connected. A tool server starts one detached worker per point; the worker

1. submits every job (idempotent per handle, so a restarted worker gets the same jobs back);
2. polls every job still running, every `poll_s` seconds;
3. fetches the outputs of every job that completes;
4. writes a heartbeat (`<root>/mcp_workers/<name>.json`) after each round, which the server reads instead of polling.

It holds `<root>/mcp_workers/<name>.lock` (flock) for its lifetime, so there is at most one worker per point, and
ends when every job is terminal and fetched or after `max_hours`. A backend error in one round is recorded in the
heartbeat and the worker carries on; `max_errors` (3) failed rounds in a row end it with phase `error`. The backend (`PointBackend`) is the caller's.
Defaults: `HEPEP_WORKER_POLL_S` (30) and `HEPEP_WORKER_MAX_H` (48), or the caller's variable names.

## GPU gate (`hependpoints.gpugate`)

A site cap on GPU work, enforced by the gate, and an approval step that the calling agent owes the user.
`request_size(jobs, gpus, minutes, expected)` sizes a request (GPU-hours at the wall limits, and expected GPU-hours
where the caller has measured rates); it refuses (`ValueError`) no jobs, a non-positive GPU count or wall limit, and
an `expected` list whose length differs from the number of jobs.
`GpuGate(cap_var="HEPEP_GPU_HOURS_CAP").check(size, allow, dry_run)` returns None or a `Refusal`:

- the cap is a site setting, never a tool argument; unset or 0 turns GPU jobs off;
- a request over the cap is an `error` naming the cap (enforced: no flag overrides it);
- a request within the cap without the approval flag is `needs_approval`: the agent must show the size to the user
  and repeat the call with the flag only after the user approved it;
- a dry run passes without the flag.

The gate cannot verify that approval: the flag is the calling agent's statement that the user approved the size it
was shown. The reply carries the size and the cap in its metadata, so the user sees what they approve.

## MCP tool server (`hependpoints.mcpserver`)

Publishes every function in the `__all__` of configured tool modules as an MCP tool. The tool modules never import
MCP; their type hints and docstrings are the schema an agent sees. The module list comes from
`[tool.mcp-server] tool_modules` in a `pyproject.toml` or from the caller. MCP SDK 1.x and 2.x are supported (extra
`mcp`). `load_site_env` reads a site file of `NAME=value` lines into the environment.

## Directory queue (`hependpoints.dirqueue`)

Many short jobs share one resident worker, for example one GPU pass over many points with a large fixed cost. Each
client job writes its request and waits; the worker claims requests in batches, runs them together and writes each
request's outputs.

```
Q/req/<id>.json   waiting          Q/done/<id>/   request.json + outputs (last = completion marker), or error.txt
Q/run/<id>.json   claimed          Q/work/        worker scratch            Q/STOP   stop taking requests
Q/workers/        one lock file per serving worker
```

- `submit_and_wait(Q, request, out, wait_s)` queues one request, waits, copies the outputs to `out` and returns the
  last one; a worker error becomes `RuntimeError`, no result within `wait_s` a `TimeoutError`.
- `serve(Q, run_batch, batch, gather_s, idle_s, wall_s)` claims a batch once it is full or its oldest request has
  waited `gather_s`, calls the experiment's `run_batch(Q, requests)`, and stops on `STOP`, after `idle_s` without
  requests, or when another batch would not fit in `wall_s` (1.5 x the slowest batch plus a minute).
- `run_batch` calls `finish(Q, request, [(name, value), ...])` or `finish(Q, request, error=...)` for each request.
  A request it leaves unfinished gets the error "worker did not finish the request"; when it raises, every
  unfinished request of the batch gets the exception as its error, and the exception propagates.
- Claims are atomic renames (a second worker loses the race harmlessly). A request's id is its file name.
- Worker liveness: `serve` holds an exclusive `flock` on `Q/workers/<worker_id>.lock` while it runs and records its
  id in each claim (`"worker"` in `run/<id>.json`). At startup `requeue_orphans` returns to the queue only the
  unfinished claims whose worker no longer holds its lock (its process is gone), plus claims without a worker field
  once they are 30 s old (`claim_grace_s`); a live worker's claims are left alone.
- `check_pinned(request, digests)` refuses a request whose pinned input digests differ from the worker's.

## CVMFS single-file fetch (`hependpoints.cvmfs`)

`Repo(repo).fetch(path, out)` or `python -m hependpoints.cvmfs <repo> <path> <out>` reads one file of a CVMFS
repository from a Stratum-1 over HTTP, without a mount: root catalog from `.cvmfspublished`, nested catalogs,
chunked files, retries with exponential backoff on timeouts and HTTP 5xx, fallback to the other servers. Servers:
`--server`, `HEPEP_CVMFS_SERVERS` (comma-separated), else the public Open Science Grid Stratum-1 replicas; proxies
through the usual `http_proxy`.
