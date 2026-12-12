# The evaluator kit

`hependpoints.kit` turns named task templates into jobs on any endpoint and puts them behind six contract methods,
so an optimizer or an agent can evaluate points without knowing the endpoint:

| Method | Returns |
|---|---|
| `submit(name, params, files, inputs, requested_metrics=None)` | `{"handle": name}` |
| `status(handle)` | `{"state", "message", "poll_ms", "progress"}` |
| `results(handle)` | `{"metrics", "files", "metadata"}` |
| `check(name, params, files, inputs, requested_metrics=None)` | `{"ok", "message", ...}` without dispatching |
| `describe()` | the tasks, their parameter schemas, metrics and capabilities |
| `cancel(handle)` | `{"state"}` |

## Tasks

A `Task` is a Bash body with `@p_<param>@` placeholders (substituted shell-quoted), the parameters it accepts, their
defaults, the metrics it returns and its `Resources`. The job writes `$<OUT>/metrics.json`, a flat `{name: number}`
map. Tasks that need more than a rendered body on some endpoints (inputs streamed into the running job, fan-out) name
a *delegate* (`applies(endpoint)`, `make(kit)`) whose handler implements the contract methods itself.

A placeholder is replaced by a single-quoted shell word (`shlex.quote`), which is safe only where an unquoted word
would be: write `--x=@p_name@` or `X=@p_name@`, never `"--x=@p_name@"` or `'@p_name@'`. Inside double quotes a
free-form string value could run `$(...)`.

The experiment subclasses `Kit` (or passes `tasks`, `delegates` and `schema`) and overrides the hooks documented on
each method: `make_endpoint`, `schema`, `template`, `substitutions`, `describe_task`, `capabilities`, `check_output`,
`check_metrics`, `refuse_render`. State lives under `state_dir` (default `<HEPEP_STATE_DIR>/kit`).

## Requests are bound to their handle

With requested metrics or a handed-off file, the admitted parameters, the requested metrics, the resolved
capabilities, the endpoint target, the rendered body and the resources are written as a digest-checked record before
dispatch. A retry (for example after a lost reply) therefore sends exactly the original job, and a different request
under the same name is refused.

## Parameters (`hependpoints.parameters`)

Each parameter has a type, a unit, a role and a domain; these are structural input domains, not physics envelopes.

```python
from hependpoints.parameters import enum, integer, validate
seed = integer(0, 2 ** 31 - 1, role="stochastic_stream")
specs = {"events": integer(1), "seed": seed, "mode": enum("fast", "full")}
p = validate("bench", params, ("events", "seed", "mode"), {"mode": "fast"}, schema=lambda task, names: specs)
```

Numbers must be JSON numbers (a bool is refused); a whole-valued float is accepted for an integer. A subclass of
`Parameter` adds its own types by overriding `parse`. Refusals are `ValueError` prefixed with the kit's label.

## Capabilities (`hependpoints.capabilities`)

A task descriptor lists its metrics, each `{"availability", "unit", "reason"}` with availability `available`,
`conditional` (admitted provisionally, checked on the actual results) or `unavailable` (refused when requested).
`metric_rules` change availability for parameter points, `metric_patterns` admit families of names by regular
expression, and `route_requirements` list the routes a task can take (the first whose requirements the endpoint
meets is used). `resolve` gives one point's capabilities, `require_metrics` admits a caller's requested metrics, and
`contract_results` checks the returned metrics and moves absent optional outputs to an explicit `unavailable` map, so
no NaN or sentinel reaches the caller. Availability means "produced on a successful run", not physics validity.

## File handoff (`hependpoints.handoff`)

One small text file named by a sha256-pinned FileRef (`{"name", "kind", "uri", "sha256", "metadata"}`, a local
`file://` URI) is read once on the kit host (no symlinks, bounded size, unchanged while read), checked against its
digest and the experiment's content validator (`validate(data) -> (text, keys)`), and stored with the request.
`stage_shell` renders the job lines that write it into the job, check its digest, make it read-only and write a
consumption proof; `verify_result` checks the proof after the job and returns a FileRef to the consumed copy that a
downstream request can pass on.

## Task plugins (`hependpoints.plugins`)

`TaskPlugins(group, in_tree=())` finds plugin modules through an entry-point group the experiment names (a package
declares `[project.entry-points."<group>"] <name> = "<module>"`) and through in-tree module names that are imported
when importable. A module lists its tasks in `KIT_TASKS`; an entry-point plugin replaces an in-tree plugin of the same
task, so a task can move to its own package without the kit noticing, and two entry points for one task are refused.
What else a plugin module provides (how it registers tasks, its parameter schemas, its capability rules) is the
experiment kit's contract.

## MCP

`make_server(kit, name)` exposes the six methods as an MCP stdio server (optional dependency `mcp`, extra `mcp`).
