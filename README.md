# hep-endpoints

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24418701.svg)](https://doi.org/10.5281/zenodo.24418701)

Experiment-neutral adapters for running batch jobs on HEP compute endpoints from Python: one small interface
(submit / status / fetch / cancel) over

| Endpoint | Module | Where it runs jobs |
|---|---|---|
| `slurm_ssh` | `hependpoints.slurm_ssh` | any Slurm cluster reachable with `ssh <host>` (key or Kerberos) |
| `eaf` | `hependpoints.eaf` | Fermilab EAF: the user's JupyterHub server on an A100 MIG slice, driven with a hub token |
| `jobsub` | `hependpoints.jobsub` | the FNAL grid through jobsub_lite, from a host that has the `jobsub_*` commands |
| `iri` | `hependpoints.iri` | a facility's DOE IRI API (PSI/J jobs and file operations over HTTPS with a bearer token) |

and helpers around them: a detached per-point worker, a sized GPU-request gate and a generic MCP tool server for agent
tool servers (`pointworker`, `gpugate`, `mcpserver`), and a single-file CVMFS fetch over HTTP (`cvmfs`).

The package is standard-library only (the EAF terminal needs the optional `websocket-client`, extra `eaf`; the MCP
tool server needs the MCP SDK, extra `mcp`). It holds
no experiment names, site paths, user names or accounts: every site setting comes from arguments or `HEPEP_*`
environment variables, and the experiment package supplies its job environment through hooks.

Provenance and users: the interface, the Slurm and EAF adapters, the durable submission intents, source snapshots and
artifact bindings were extracted from `mu2e-fastsim-core` (commit 27bd922); the point worker, GPU gate, MCP server
scaffold, CVMFS fetch, IRI driver, evaluator kit (kit, parameters, capabilities, file handoff, task plugins),
streamed-input staging and directory queue from `mu2e-fastsim` (commits 6bdf5392 and 95dd7490); all were generalized
(see NOTICE). The jobsub_lite adapter was written for this package. The intended users are experiment packages such as
mu2e-fastsim-core, bdnmc-nova and bdnmc-dune, which depend on this package and keep their own settings.

## Install and test

```bash
python -m pip install -e '.[test]'        # add ,eaf for the EAF terminal client
python -m pytest -q
```

The tests run offline: Slurm, the JupyterHub, the grid, the IRI API and the Stratum-1 are fakes (the jobsub tests put
stand-in `jobsub_*` and `ifdh` commands on `PATH` and run the rendered job in a local bash). CI
(`.github/workflows/ci.yml`) runs the same `pytest` on every push to main and every pull request, on Python 3.10 to 3.14
(ubuntu-24.04); it needs no network site, credentials, Kerberos, jobsub or ssh.

## The interface

```python
from hependpoints import Resources, JobStatus, JobRecord, EndpointError, get

ep = get("slurm_ssh", ...)                     # or construct the class directly
rec: JobRecord = ep.submit(handle, script, Resources(cores=8, mem_gb=32, gpus=1, gpu_type="a100", minutes=60))
st: JobStatus = ep.status(handle)              # st.state in working | completed | failed | cancelled
files = ep.fetch(handle, dest_dir)             # copies the job's output directory to dest_dir/<handle>/
ep.cancel(handle)
```

- A handle is the caller's job name (`[A-Za-z0-9_][A-Za-z0-9_.-]*`). Submitting the same handle with the same script
  and resources returns the same record (idempotent); with a different script or resources it is refused.
- The script is a Bash body. It writes its results under `$HEPEP_OUT` (the prefix is configurable, below).
- Records live in a local state directory (default `~/.hependpoints/<endpoint>`, root `$HEPEP_STATE_DIR`), so a
  restarted caller finds its jobs. Final states are cached.
- `admit_resources(resources)` runs the endpoint's deterministic checks (budget, lifetime, device limits) without
  contacting the site; `submit` runs them too.
- Errors are `EndpointError`; a missing setting is `hependpoints.site.SiteConfigError`, naming the variable.

Slurm and jobsub fence every dispatch with a durable intent and a per-handle lock: if the scheduler's reply is lost,
a retry of the same request reconciles (finds the job by its token) and never submits a second time. See
[docs/slurm-recovery.md](docs/slurm-recovery.md) and [docs/jobsub.md](docs/jobsub.md).

## Configuration

### `slurm_ssh`

| Argument | Variable | Meaning |
|---|---|---|
| `host` | `HEPEP_SLURM_HOST` | ssh host of the login node (required when first used) |
| `account` | `HEPEP_SLURM_ACCOUNT` | Slurm account (required when first used) |
| `workdir` | `HEPEP_SLURM_WORKDIR` | job directories on the cluster (required) |
| `partition` | `HEPEP_SLURM_PARTITION` | partition for GPU jobs (default `gpu`) |
| `cpu_partition` | `HEPEP_SLURM_CPU_PARTITION` | partition for CPU-only jobs (default: none, the site default) |
| `max_su_per_job` | `HEPEP_SLURM_MAX_SU_PER_JOB` | budget cap per job (default: none) |
| `su_per_gpu_h`, `su_per_core_h` | `HEPEP_SLURM_SU_PER_GPU_HOUR`, `HEPEP_SLURM_SU_PER_CORE_HOUR` | the site's charge rates |
| `gpu_table` | | the site's GPU types and the `auto` rule (`GpuTable`; default none: jobs go as requested) |
| `gpu_type` | | `"auto"`, a type name, or None (default: the table's `default`) |

The budget estimate is `minutes/60 * (gpus * su_per_gpu_h + cores * su_per_core_h)`; for example a site charging
53 SU per GPU-hour and 0.5 SU per core-hour charges about 19 SU for 8 cores and one GPU for 20 minutes. A cap without
rates refuses every job.

GPU types: with a `gpu_table`, `gpu_type="auto"` moves a GPU job to the first candidate type whose GPU and memory
limits it fits (for example a MIG slice for small one-GPU jobs; cores capped at the slice's limit) and leaves larger
requests on the type they asked for; an explicit type applies to every GPU job. The choice and its reason are written
to the job script header and the record (`JobRecord.gpu_choice`), and the table's per-type rates (GPU-, core- and
GB-hours) price the budget estimate when no flat rates are set. See [docs/gpu-types.md](docs/gpu-types.md) for the
table, the rule and an example. Extras for tasks that stream inputs into a running job: `read_file`, `run_on_node`,
`stream_in` (`srun --overlap` steps), and `times`.

Dependencies: `ep.submit(handle, script, resources, after=["gen"])` holds the job until the jobs submitted under
those handles (on the same endpoint) have completed successfully (`--dependency=afterok:<ids>`), so a GPU stage and
a CPU stage that reads its output can be two jobs, each on its own partition, without a caller waiting in between.
If a dependency fails, Slurm cancels the job (`--kill-on-invalid-dep=yes`) and its status is `cancelled`. The
dependency lines are part of the job file, so they are part of the request's identity.

### `eaf`

| Argument | Variable | Meaning |
|---|---|---|
| `workdir` | `HEPEP_EAF_WORKDIR` | job directories, under the shared prefix (required) |
| `shared_prefix` | `HEPEP_EAF_SHARED_PREFIX` | storage mounted by both EAF and the controlling host (required) |
| `token_file` | `HEPEP_EAF_TOKEN_FILE` (or `EAF_TOKEN_FILE`) | hub API token, mode 600 |
| `hub` | `HEPEP_EAF_HUB` | default `https://analytics-hub.fnal.gov` |
| `linger_s` | `HEPEP_EAF_LINGER_S` (or `EAF_LINGER_S`) | idle time before the server is stopped (default 120 s) |
| `max_age_s` | `HEPEP_EAF_MAX_AGE_S` (or `EAF_MAX_AGE_S`) | server lifetime, if the hub enforces one |

One job runs at a time on the user's single slice; later submits queue and launch on later `status` calls. When a
`status` call (or `after_results`) sees the last job end, the server is stopped once `linger_s` has passed: at once
if it already has, otherwise by a detached `stop-idle --wait` watcher, so a caller that stops polling does not leave
the slice running.
`python -m hependpoints.eaf {server,jobs,stop-idle,stop,whoami}` inspects or stops the server. `profiles` lists the
hub's spawn-form choices (`--html FILE` reads a saved spawn page, with no token), and `start KEY=VALUE ...` starts the
server by hand with those spawner options and waits until it is ready. `submit HANDLE
SCRIPT [--minutes M]`, `status HANDLE`, `wait HANDLE`, `fetch HANDLE DEST` and `cancel HANDLE` run an ad-hoc bash
script as a job through the same queue (it writes its results under `$HEPEP_OUT`).

### `jobsub`

| Argument | Variable | Meaning |
|---|---|---|
| `group` | `HEPEP_JOBSUB_GROUP` | `-G` experiment group (required) |
| `workdir` | `HEPEP_JOBSUB_WORKDIR` | submit-host directory for job files and the submit CWD (required) |
| `output_dir` | `HEPEP_JOBSUB_OUTPUT_DIR` | dCache scratch directory for results (required) |
| `host` | `HEPEP_JOBSUB_HOST` | ssh host with jobsub_lite; unset = run on this host |
| `role` | `HEPEP_JOBSUB_ROLE` | `--role` |
| `storage_modify` | `HEPEP_JOBSUB_STORAGE_MODIFY` | `--need-storage-modify` (default: `token_path(output_dir)`, the logical path) |
| `mount_prefix` | `HEPEP_JOBSUB_MOUNT_PREFIX` | dCache mount prefix `token_path` drops (default the FNAL one) |
| `stage_dir` | `HEPEP_JOBSUB_STAGE_DIR` | dCache scratch directory for `stage_file`; unset = no staging |
| `image` | `HEPEP_JOBSUB_IMAGE` | Apptainer image (`image_option`, default `--singularity-image`) |
| `tarballs` | `HEPEP_JOBSUB_TARBALL` (comma-separated) | `--tar-file-name` values (`dropbox://...` or an RCDS dir) |
| `dropbox` | `HEPEP_JOBSUB_DROPBOX` | `cvmfs` or `pnfs` (`--use-<x>-dropbox`) |
| `disk` | `HEPEP_JOBSUB_DISK` | `--disk` (e.g. `10GB`) |
| `usage_model` | `HEPEP_JOBSUB_USAGE_MODEL` | default `DEDICATED,OPPORTUNISTIC` |
| `max_minutes` | `HEPEP_JOBSUB_MAX_MINUTES` | admission cap on `--expected-lifetime` |

Also `copy_command` / `mkdir_command` / `remove_command` (default `ifdh cp` / `ifdh mkdir_p` / `ifdh rm`),
`worker_setup` (shell text run first on the worker), `gpu_types` (`{gpu_type: condor requirement}`), `extra_args`,
`held_is_failed`, `absent_grace_s`. Resources map to `--cpu`, `--memory=<mem_gb>GB`, `--expected-lifetime=<minutes>m`
and `--gpu`. `stage_file(src, kind, name, sha256, size)` copies a pinned submit-host file to the stage area once
(content-addressed, read back and rehashed). `hependpoints.apptainer.sandbox_fallback` renders the job-script lines
that run a shipped SIF with the worker's Apptainer, unpacking it to a sandbox where /dev/fuse is missing. Details, the
job layout and what has been run against a real schedd: [docs/jobsub.md](docs/jobsub.md).

### `iri`

| Argument | Variable | Meaning |
|---|---|---|
| `api_url` | `HEPEP_IRI_API_URL` | base URL of the facility's IRI API (required; https, plain http only on localhost) |
| `openapi` | `HEPEP_IRI_OPENAPI` | URL or file of its OpenAPI document (default `<api_url>/openapi.json`) |
| `token_file` | `HEPEP_IRI_TOKEN_FILE` | bearer token file, mode 600 |
| `token_command` | `HEPEP_IRI_TOKEN_COMMAND` | prints the token (last stdout line); run per request, 60 s timeout |
| `compute_resource` | `HEPEP_IRI_COMPUTE_RESOURCE` | resource id of the compute system |
| `storage_resource` | `HEPEP_IRI_STORAGE_RESOURCE` | resource id of the filesystem holding the job directories |
| `workdir` | `HEPEP_IRI_WORKDIR` | job directories on that filesystem (endpoint; required) |
| `account`, `queue` | `HEPEP_IRI_ACCOUNT`, `HEPEP_IRI_QUEUE` | PSI/J `attributes.account`, `queue_name` |
| `max_minutes` | `HEPEP_IRI_MAX_MINUTES` | admission cap on the wall time |

Also `custom_attributes` (PSI/J `attributes.custom_attributes`) and `job_resources` (`Resources` -> PSI/J `resources`;
default one node, one process with the requested cores and GPUs). The default does not map `Resources.gpu_type` or
`mem_gb`: a facility that needs them takes a `job_resources` that sets them, and without one a `gpu_type` other than
`""` or `"any"` is refused. The client calls operations by OpenAPI `operationId`, so it follows a facility's paths and
API versions; scripts travel inline (base64 in `bash -c`, refused over 120 KiB, below the 128 KiB Linux limit on one
argument), and `fetch` copies text outputs with `ls` and `view`.
`python -m hependpoints.iri {submit,state,wait,cancel,cat,ls,inline}` drives the API by hand. See
[docs/iri.md](docs/iri.md).

## Agent tool servers and CVMFS

- `hependpoints.pointworker`: a detached worker per point (a named group of jobs): it submits the jobs once, polls
  them (keeping a backend's per-poll work, such as input streaming, alive without the client), fetches the outputs of
  completed jobs and writes a heartbeat (`<root>/mcp_workers/<name>.json`) after each round, under a per-point
  `flock`, until every job is done or `max_hours`. `main(argv, make_backend, ...)` is the worker command line;
  defaults `HEPEP_WORKER_POLL_S` (30) and `HEPEP_WORKER_MAX_H` (48), or the caller's variable names.
- `hependpoints.gpugate`: `request_size(jobs, gpus, minutes, expected)` sizes a GPU request (GPU-hours at the wall
  limits and expected); `GpuGate(cap_var="HEPEP_GPU_HOURS_CAP").check(size, allow, dry_run)` returns None or a
  `Refusal` (`error` when GPU jobs are off or the request exceeds the site cap, `needs_approval` without the approval
  flag), with the size in its metadata.
- `hependpoints.mcpserver`: publishes the functions in each tool module's `__all__` (named in
  `[tool.mcp-server] tool_modules` of a pyproject.toml) as MCP tools (MCP SDK 1.x or 2.x, extra `mcp`), and
  `load_site_env` reads a site file of `NAME=value` lines.
- `hependpoints.cvmfs`: `Repo(repo).fetch(path, out)` or `python -m hependpoints.cvmfs <repo> <path> <out>` reads one
  file of a CVMFS repository from a Stratum-1 over HTTP (catalog walk, nested catalogs, chunked files, retries with
  backoff, fallback to the other servers). Servers: `--server`, `HEPEP_CVMFS_SERVERS` (comma-separated), else the
  public Open Science Grid Stratum-1 replicas.

Details: [docs/agent-tools.md](docs/agent-tools.md).

## Plugging in an experiment

The endpoints never know the experiment. The experiment package supplies:

1. **A job environment**, `hependpoints.environment.JobEnvironment`:
   - `var_prefix`: job scripts see `$<prefix>_JOB_DIR` and `$<prefix>_OUT` (default `HEPEP`);
   - `job_prefix`: scheduler job names `<job_prefix>_<handle>` and submission tokens `<job_prefix>-v1-<hex>`;
   - `preamble`: shell text placed before every job script (software setup, PYTHONPATH, a venv);
   - `runtime`: optional `runtime(endpoint) -> {name: shell text}`, exposed as `endpoint.runtime()`, for a task
     renderer that needs endpoint-specific definitions (for example a function running a command in the experiment's
     environment on EAF).
2. **Settings**: pass them explicitly, or subclass an endpoint and override its variable lists (`HOST_VARS`,
   `ACCOUNT_VARS`, `WORKDIR_VARS`, `CONFIG_HINT`, ... in each module) to read the experiment's own variable names.
3. **Site names**: `hependpoints.register("mysite", factory)` makes `get("mysite", **kw)` build the experiment's
   configured endpoint.
4. **Source snapshots** (`hependpoints.snapshots`): a `SourceRepo(url, modules, default_modules, branch_modules,
   require_modules)` describes the experiment's public umbrella repository; `prepare_code(endpoint, base, ref, repo)`
   makes a retained, verified, read-only clone at an exact commit and `code_guard(snapshot, repo)` returns a Bash
   prefix that refuses to run on changed code.
5. **Artifact bindings** (`hependpoints.artifacts`): pin code, image and input bytes of a streamed task before
   dispatch; `runtime_prefix(manifest, guard=..., out_var=...)` takes the experiment's guard and output variable,
   `binding(..., identity=..., label=...)` its own identity function for extra artifacts. See
   [docs/artifact-bindings.md](docs/artifact-bindings.md).
6. **Streamed inputs** (`hependpoints.staging`): inputs that may not be stored on the endpoint are streamed from a
   source host (`SshCatSource`) into the running job's node storage, verified against the pinned manifest, used and
   deleted by the job's EXIT trap, which writes a receipt (`require_receipt` refuses results without it). The job-side
   shell fragments (inbox, wait, trap, node-shared cache with flock'ed holders) are rendered from the experiment's
   prefixes, lock names, budgets and output variable; the controller side is a stream driver (`StreamedTask`), a
   cross-process cap on ssh channels (`ChannelSlots`) and the wait-budget formula. See
   [docs/staging.md](docs/staging.md).
7. **An evaluator kit** (`hependpoints.kit`): named task templates rendered to jobs behind six contract methods
   (`submit`, `status`, `results`, `check`, `describe`, `cancel`), with digest-bound idempotent requests, typed
   parameter admission (`hependpoints.parameters`), a metric-availability contract (`hependpoints.capabilities`) and a
   sha256-pinned file handoff with consumption proof (`hependpoints.handoff`). `make_server` exposes a kit as an MCP
   stdio server. Tasks from other packages are found through an entry-point group the experiment names
   (`hependpoints.plugins.TaskPlugins`). See [docs/kit.md](docs/kit.md).
8. **A shared worker** (`hependpoints.dirqueue`): many short jobs hand requests to one resident worker through a
   directory queue (atomic claims, orphan requeue, pinned-input check, idle and wall guards); the experiment supplies
   the batch runner. See [docs/agent-tools.md](docs/agent-tools.md).

## Example

```python
from hependpoints import Resources
from hependpoints.environment import JobEnvironment
from hependpoints.slurm_ssh import SlurmSSHEndpoint

env = JobEnvironment(var_prefix="MYEXP", job_prefix="myexp",
                     preamble="source /cvmfs/myexp.example.org/setup.sh\n")
ep = SlurmSSHEndpoint(environment=env, max_su_per_job=200, su_per_gpu_h=53.0, su_per_core_h=0.5)
# host, account and workdir from HEPEP_SLURM_HOST, HEPEP_SLURM_ACCOUNT, HEPEP_SLURM_WORKDIR

ep.submit("scan.p001", 'python run.py --out "$MYEXP_OUT"\n', Resources(cores=8, mem_gb=32, gpus=1, minutes=45))
while ep.status("scan.p001").state == "working":
    ...                                          # poll at the caller's pace
files = ep.fetch("scan.p001", "results")         # results/scan.p001/out/..., slurm.out
```

The same script runs on the grid with `JobsubEndpoint(environment=env, image=..., tarballs=[...])`.

## Documentation

- [docs/admission.md](docs/admission.md): what each endpoint checks before dispatch
- [docs/gpu-types.md](docs/gpu-types.md): Slurm GPU-type table, the `auto` rule, what is recorded
- [docs/slurm-recovery.md](docs/slurm-recovery.md): durable intents, locks, reconciliation, limits
- [docs/jobsub.md](docs/jobsub.md): the jobsub endpoint, its job layout, and what has been checked on a real grid
- [docs/artifact-bindings.md](docs/artifact-bindings.md): snapshots, pinned inputs and image checks
- [docs/staging.md](docs/staging.md): streamed inputs, copy-compute-delete and the deletion receipt
- [docs/kit.md](docs/kit.md): the evaluator kit, parameters, capabilities, file handoff and task plugins
- [docs/iri.md](docs/iri.md): the IRI client, endpoint and command line; what the API varies by facility
- [docs/agent-tools.md](docs/agent-tools.md): point worker, GPU gate, MCP server, directory queue, CVMFS fetch

License: Apache-2.0 (LICENSE, NOTICE).

## Citing

Please cite the release you used: `CITATION.cff` holds the metadata (GitHub's "Cite this repository" renders it), and
each tagged release is archived on Zenodo with its own DOI. The concept DOI
[10.5281/zenodo.24418701](https://doi.org/10.5281/zenodo.24418701) covers every version and resolves to the latest one.
