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
per request. Use the command form for tokens that a helper refreshes.

## Jobs

`IRIEndpoint` implements the `Endpoint` protocol. The script travels inline (base64 in `bash -c`), so no file
transfer is needed to start a job. `Resources` map to PSI/J `resources` (default one node, one process with the
requested cores and GPUs, or `job_resources` given explicitly); `account`, `queue` and `custom_attributes` go to PSI/J
`attributes`. `max_minutes` is an admission cap on the wall time. Job directories live under `workdir` on the
storage resource; `fetch` copies text outputs with `ls` and `view`.

## Command line

```bash
python -m hependpoints.iri inline TEMPLATE.json SCRIPT --out SPEC.json   # a job spec that ships SCRIPT inline
python -m hependpoints.iri submit SPEC.json                              # launchJob; prints the job id
python -m hependpoints.iri state JOB_ID                                  # '<state> <exit_code>'
python -m hependpoints.iri wait JOB_ID [MAXSEC]                          # poll until it ends (default 280 s)
python -m hependpoints.iri cancel JOB_ID
python -m hependpoints.iri ls PATH                                       # on the storage resource
python -m hependpoints.iri cat PATH
```

Global options: `--api-url`, `--openapi`, `--compute`, `--storage` (else the variables).

The tests run against a fake IRI API built from a small OpenAPI document; no facility is contacted.
