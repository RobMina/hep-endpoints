# The IRI endpoint

`hependpoints.iri` drives a facility's DOE IRI API: PSI/J job specs (`launchJob`, `getJob`, `cancelJob`) and file
operations that return a task to poll (`ls`, `view`, `mkdir`, ..., `getTask`), over HTTPS with a bearer token.

## What varies by facility

Paths, verbs and API versions differ between facilities, so the client reads the facility's OpenAPI document and
calls operations by `operationId`. A file operation whose OpenAPI entry has a request body gets its fields as JSON,
otherwise as query parameters. Nothing facility-specific is built in: every setting is an argument or a `HEPEP_IRI_*`
variable (table in the README).

## Tokens

`token_file` (mode 600) or `token_command`, a command that prints the token on the last line of its stdout and is run
per request (with a timeout, `token_timeout_s`, default 60 s). Use the command form for tokens that a helper
refreshes. The token goes only to the configured `api_url`: it must be https (plain http only on localhost, for a
local test server), and the `Authorization` header is not forwarded to a redirect target.

## Jobs

`IRIEndpoint` implements the `Endpoint` protocol. The script travels inline (base64 in `bash -c`), so no file
transfer is needed to start a job; the `bash -c` argument may not exceed 120 KiB (Linux refuses a single argument
over 128 KiB), and a longer script is refused before anything is sent. `Resources` map to PSI/J `resources` (default
one node, one process with the requested cores and GPUs, or `job_resources` given explicitly); the default maps
neither `gpu_type` nor `mem_gb`, so a `gpu_type` other than `""` or `"any"` is refused unless `job_resources` is given.
`account`, `queue` and `custom_attributes` go to PSI/J `attributes`. `max_minutes` is an admission cap on the wall
time.

Before `launchJob` the endpoint records a pending fence for the handle, so a launch whose answer is lost is never
repeated blindly: a retry names the job to look for on the facility (the job name actually sent, cut to 60
characters). A definitive HTTP 4xx answer removes the fence (nothing was launched, so a retry may launch); a transport
error or a 5xx keeps it. Job directories live under `workdir` on the
storage resource; `fetch` copies text outputs with `ls` and `view`.

## Command line

```bash
python -m hependpoints.iri inline TEMPLATE.json SCRIPT --out SPEC.json   # a job spec that ships SCRIPT inline
python -m hependpoints.iri submit SPEC.json                              # launchJob; prints its answer (JSON)
python -m hependpoints.iri state JOB_ID                                  # '<state> <exit_code>'
python -m hependpoints.iri wait JOB_ID [MAXSEC]                          # poll until it ends (default 280 s)
python -m hependpoints.iri cancel JOB_ID
python -m hependpoints.iri ls PATH                                       # on the storage resource
python -m hependpoints.iri cat PATH
```

`inline` first expands `${NAME}` in the template's string values from the environment, because the API expands no
variables (`expand_vars`: braced names only, values only, substituted after the JSON is parsed; an unset or empty
variable, or another `${` form such as `${X:-default}`, is an error that names it). This is the default since the
expansion was added: a template that meant `${NAME}` for the node's shell now needs `--no-expand`, which keeps every
`${...}` as written. `--export NAME` adds `export NAME=<value>` right after the script's first line (skipped when NAME
is unset or empty), and `--args` a `set --` line after it.

Global options: `--api-url`, `--openapi`, `--compute`, `--storage` (else the variables). `submit` prints the
launchJob answer as the facility sends it (JSON pretty-printed, which includes the job id), not just the id.

The tests run against a fake IRI API built from a small OpenAPI document; no facility is contacted.
