# Configuration reference

The CLI, the grid file, the task schema and the result schema. This is
reference material — read on demand, not top to bottom. For *why* the harness
is shaped this way, see [docs/design.md](design.md).

Every flag and exit code below was taken from running the command. The parts
that need infrastructure — the `docker` and `solari` backends, and anything
touching a live inference server — are described from source and from CI runs
rather than from a local execution, and are marked where that matters.

## CLI

Five commands. `run` is the one a sweep job invokes; the other four support it.

### `tokenfloor validate`

Checks task files load, and optionally that each is solvable as specified.

| flag | default | meaning |
| --- | --- | --- |
| `--tasks` | `tasks` | Directory of task files. |
| `--tier` | (all) | Only this tier. |
| `--gate` / `--no-gate` | `--no-gate` | Also run each task's baseline gate. Slower, and the real check. |
| `--sandbox` | `local` | `local \| docker \| solari`. Backend to run the gate in. |
| `--ids` / `--no-ids` | `--no-ids` | Print matching task ids, one per line, and stop. |

Without `--gate` this only checks the YAML parses and the schema holds — it
does not run anything, so a task with a mis-specified test selector still
shows `-` in the `gate` column and passes. `--gate` runs setup, then asserts
`fail_to_pass` fails and `pass_to_pass` passes on the untouched tree; a task
that fails this exits the process with 1 and every failure is a task that
would grade every agent identically regardless of what it did.

### `tokenfloor grid`

Expands a grid file into a GitHub Actions matrix, or explains why it's too big.

| flag | default | meaning |
| --- | --- | --- |
| `--grid` | `configs/grid.yaml` | Grid definition. |
| `--tasks` | `tasks` | Directory of task files. |
| `--tier` | (all) | Only this tier. |
| `--out` | (stdout) | Write the matrix JSON here. |
| `--sample` | (none) | Keep only the first N cells. For a dry run — the report will be partial. |

`--sample` truncates and prints a warning to stderr (`sampling N of M cells;
this report will be partial`) — deliberately, and only when asked for by name.
The expander itself never truncates: a grid whose (tasks × configurations)
exceeds the 256-job matrix limit is a `GridError`, not a silent cut.

### `tokenfloor models`

| flag | default | meaning |
| --- | --- | --- |
| `--grid` | `configs/grid.yaml` | Grid definition. |

Prints the `model` axis values, one per line, sorted — for a cache warm-up
step ahead of a sweep.

### `tokenfloor run`

Runs one (task, configuration) cell and writes its result.

| flag | default | meaning |
| --- | --- | --- |
| `--task` | *(required)* | Task id. |
| `--tasks` | `tasks` | Directory of task files. |
| `--values` | (none) | Axis values as JSON. Overrides `--config`. |
| `--config` | (none) | Configuration name from the grid, if `--values` is not given. |
| `--grid` | `configs/grid.yaml` | Grid definition. |
| `--solver` | `agent` | `agent \| golden \| noop`. The last two involve no model. |
| `--sandbox` | `local` | `local \| docker \| solari`. |
| `--ollama-host` | `http://127.0.0.1:11434` | Where Ollama is listening. |
| `--out` | `results/raw` | Directory to write the result JSON into. |

`--values` and `--config` are two ways to say the same thing: `--values` is a
JSON object of axis values given directly on the command line; `--config`
names a configuration already defined in the grid file, and its `values` are
looked up from there. `--values` wins if both are given. **If neither is
given**, the cell runs with an empty configuration — every `AgentConfig` field
falls back to its own default, and the `--solver agent` path then has no
`model` value at all, which is a required axis for that solver and the run
exits 2 with `the agent solver needs a 'model' value` before anything runs.
`--solver golden` and `--solver noop` don't need `model` and run fine with no
`--values`/`--config` at all.

The configuration's own name, if `--config` was used, is kept for the result
file; otherwise the name is derived from the values with `config_name` (see
below), except `temperature` is excluded from that derivation since it's
carried in `fixed` and not meant to distinguish configurations by itself.

### `tokenfloor report`

| argument/flag | default | meaning |
| --- | --- | --- |
| `results` (positional) | `results/raw` | Directory of result JSON files. |
| `--markdown` | (none) | Write Markdown here. |
| `--json` | (none) | Write the analysis JSON here. |

Merges every result file under the directory (last file wins per cell id, so
a re-run replaces rather than double-counts), computes the frontier per tier
and per backend, and renders. With neither `--markdown` nor `--json`, the
Markdown goes to stdout. Exits 1 if the results directory holds no files.

## Exit codes

`run`'s exit code follows `CellStatus`, not whether the task was solved:

| status | exit | meaning |
| --- | --- | --- |
| `graded`, unresolved | 0 | The agent ran, was graded, and did not solve the task. This is data. |
| `graded`, resolved | 0 | The agent ran, was graded, and solved the task. |
| `agent_error` | 0 | The agent itself hit an error (e.g. the model server dropped mid-run) but the harness still produced a graded-or-not result; recorded, not a build failure. |
| `bad_task` | 1 | The task's own baseline gate failed — `fail_to_pass` already passing, or `pass_to_pass` already failing, on the untouched tree. The task specification is broken, not the agent. |
| `harness_error` | 1 | Something inside the harness itself failed — sandbox setup, freezing the changeset, replay. Not a statement about the configuration at all. |

The reasoning, from `cli.py`: *"A cell that did not resolve is data, not a
build failure; only a harness fault or a broken task is worth a non-zero
exit."* A sweep runs 144+ of these in parallel on GitHub Actions with
`fail-fast: false` — if "the agent didn't solve it" were a failing exit code,
every unsolved cell (which, honestly, is most of them right now — see the
README's status table) would paint the whole workflow red, and a genuinely
broken cell would be lost in that noise. The two things worth flagging loudly
are: the task itself is unsound (`bad_task`), or the harness broke rather than
the configuration losing (`harness_error`).

`validate` exits 1 if any task fails its `--gate` check, or if no tasks match
the `--tasks`/`--tier` filter. `grid` exits 1 on a malformed or oversized grid.
`report` exits 1 if the results directory has nothing in it. These are
separate from the `CellStatus` table above — they're about the CLI's own
inputs being usable, not about a graded cell's outcome.

## Environment variables

| variable | default | used by |
| --- | --- | --- |
| `OLLAMA_HOST` | `127.0.0.1:11434` | `OllamaClient`, via `DEFAULT_HOST` |
| `SOLARI_API_KEY` | *(none — required if using `solari`)* | `SolariSandbox` |
| `SOLARI_BASE_URL` | *(none — required if using `solari`)* | `SolariSandbox` |

`OLLAMA_HOST` accepts either Ollama's own scheme-less spelling
(`127.0.0.1:11434`, or just a bare `host:port`) or a full URL
(`http://host:port`). `normalise_host()` in
`src/tokenfloor/models/ollama.py` adds `http://` when no `://` is present.
This exists because Ollama's own documentation tells you to set `OLLAMA_HOST`
to the scheme-less form — that's what `ollama serve` binds to — but httpx (the
library this project's client is built on) needs an actual URL, so setting
the variable exactly as Ollama's docs describe used to fail every single
request with "missing protocol". The failure mode that produced is
indistinguishable at a glance from a model that just isn't answering, which is
worse than a clear error, so the client normalises the value itself instead of
requiring a workaround.

`SOLARI_API_KEY` and `SOLARI_BASE_URL` are read directly (`os.environ.get`) at
two points in `SolariSandbox`: once for the default constructor arguments, and
again as a fallback inside `open()` if neither was passed explicitly. Missing
either at the point a Solari sandbox is actually opened raises `SandboxError`
naming which one is unset — there's no default host or key; `solari` cannot
run at all without both. Overriding either from Python (constructor
arguments) beats the environment variable, if both are set.

## The grid file

A grid file is a YAML mapping with two top-level keys:

- **`axes`** — a mapping of axis name to a list of values. The Cartesian
  product of every axis's values is the set of configurations; the count of
  configurations is the product of each axis's length (`Grid.size`).
- **`fixed`** — a mapping of setting to a single value, applied to every
  configuration and never varied. A key cannot appear in both `axes` and
  `fixed` — the grid fails to load if it does, since a setting can't be
  simultaneously "the thing we're measuring the effect of" and "held constant
  for the comparison to mean anything."

An axis with an empty value list is also an error at load time — it would
otherwise silently produce zero cells with no explanation.

Total cells for a run is `len(tasks) × len(configs)`; if that exceeds 256
(`MATRIX_LIMIT`, from GitHub's own matrix-job cap), `grid`/`Grid.expand()`
raises rather than truncating. From `grid.py`: *"GitHub caps a workflow run at
256 jobs. A generator that silently produced 400 and let the platform drop the
rest would give a report with a hole in it that nothing in the output would
reveal."* The fix named in the error is one of: drop an axis value, split the
sweep by tier, or run it as more than one workflow. The shipped
`configs/grid.yaml` — 3 models × 3 step budgets × 2 prompts × 2 context
windows × 2 output limits = 72 configurations — against the two tier-1 tasks
is 144 cells, confirmed by running `tokenfloor grid` against it.

### Configuration names

Each configuration gets a name from `config_name()`, derived from its values
rather than from an index or a counter: keys are sorted, each is abbreviated
to its initials (`max_steps` → `ms`, `model` → `m`, splitting on `_`), and each
value is slugified (non-alphanumeric characters stripped). The pieces join
with `-`. E.g. `{"max_steps": 15, "model": "qwen2.5-coder:1.5b"}` becomes
`ms15-mqwen25coder15b` (confirmed against real `grid` output).

This is deliberate: because the name is a pure function of the values, the
same configuration gets the same name in every sweep that includes it, so two
result sets — even from different sweeps, different grid files — can be
compared by configuration name without needing the grid file that produced
either one. The tradeoff is that two configurations whose values slugify to
the same string is a load error (`GridError`, "two configurations both name
themselves..."): axis values have to stay distinguishable once abbreviated and
stripped of punctuation.

## The task schema

Defined in `src/tokenfloor/spec.py`. Top-level fields on `Task`:

| field | type | meaning |
| --- | --- | --- |
| `id` | str | Alphanumeric plus `-`/`_`. Names the result row; a duplicate id across task files is a load error. |
| `tier` | `1 \| 2 \| 3` | `SYNTHETIC \| EASY_REAL \| BENCHMARK`. Also how much to trust a zero — see design.md's difficulty ladder. |
| `title` | str | Free text, defaults to `""`. |
| `problem_statement` | str | Shown to the agent. |
| `source` | one of three kinds | Where the repository comes from. |
| `environment` | object | `image`, `workdir`, `setup`. |
| `test` | object | `command`, `fail_to_pass`, `pass_to_pass`. |
| `golden_patch` / `golden_patch_file` | str, optional | The known-good diff. At most one may be set. |

### `source.kind`

- **`local`** — `path`, a repository fixture committed alongside the task
  (resolved relative to the task file's own directory, so a task can be moved
  together with its fixtures). Used by every tier-1 task.
- **`git`** — `repo` and `commit`. `commit` must be a full 40-character SHA;
  a short one is rejected, because it's ambiguous and silently drifts as the
  remote gains objects, defeating the whole point of pinning.
- **`swebench_pro`** — `instance_id`, plus `dataset` (default
  `ScaleAI/SWE-bench_Pro`) and `split` (default `test`). Nothing from the
  dataset is vendored in this repository — the referenced repositories are
  copyleft, and the dataset is the authority on its own contents — so the
  loader fetches the instance at run time. (Per the README, this tier-3 loader
  currently raises a clear "not wired up yet" rather than silently grading
  nothing.)

### `environment`

- `image` — default `python:3.11-slim`. Used by the `docker` backend; the
  `local` backend ignores it and says so rather than pretending to honour it.
- `workdir` — default `/work`.
- `setup` — list of shell commands run once, after the repository is
  materialised, in a sandbox that still has network access. The result is
  frozen (a committed image for `docker`, a snapshot for `solari`) so every
  later phase runs offline.

### `test`

- `runner` — currently only `"pytest"`.
- `command` — the base command, default `["python", "-m", "pytest", "-q"]`;
  selectors are appended to it.
- `fail_to_pass` — pytest node ids that must fail before and pass after. At
  least one is required — without it there's no evidence the agent changed
  anything that mattered.
- `pass_to_pass` — node ids that must pass both before and after. May overlap
  with neither list, but the two lists may not share an id (a test can't be
  required to both fail and pass on the same baseline).

### `golden_patch` vs `golden_patch_file`

Setting both is a load error. `golden_patch` is the diff inline in the YAML;
`golden_patch_file` names a file alongside the task (`.patch`, typically),
preferred for hand-written tasks because a unified diff carries meaningful
trailing whitespace that a YAML block scalar handles poorly. Never shown to
an agent — used only to check a task is solvable at all (`--solver golden`)
and to pin the grading pipeline's other end (a stub that does nothing pins the
first).

### Example — `tasks/tier1/synth-argparse-001.yaml`

```yaml
id: synth-argparse-001
tier: 1
title: Negative numbers are parsed as flags

source:
  kind: local
  path: ../../fixtures/argparse-001

environment:
  image: python:3.11-slim
  workdir: /work
  setup:
    - python -c "import pytest" || python -m pip install --no-cache-dir pytest

test:
  runner: pytest
  fail_to_pass:
    - tests/test_flags.py::test_negative_number
    - tests/test_flags.py::test_negative_float
  pass_to_pass:
    - tests/test_flags.py::test_basic

golden_patch_file: synth-argparse-001.patch

problem_statement: |
  `flagparse.parse` treats any token beginning with `-` as a flag, so negative
  numbers are swallowed: ...
```

The `setup` command here is idempotent on purpose — instant and offline where
pytest is already importable, an install only in a bare image — because setup
runs in the one phase with network access, and every phase after it is offline.

## The result schema

Defined in `src/tokenfloor/results.py`. One `CellResult` per (task,
configuration) pair, written as `<task_id>__<config_name>.json`.

| field | type | meaning |
| --- | --- | --- |
| `task_id`, `tier`, `config_name`, `config` | | Identify the cell; `config` carries the axis values verbatim, so a cell can be re-run without consulting the grid file that produced it. |
| `status` | `CellStatus` | See below. |
| `agent` | `AgentOutcome` | What the agent did, independent of whether it was right. |
| `grade` | `Grade \| null` | The verdict — `null` when the cell never reached grading. |
| `sandbox` | dict | What backend produced this and what it does/doesn't isolate — `kind`, `network_isolated`, etc. — "so a number is never read without knowing what contained it." |
| `diff` | str | Rendered for humans from the changeset; never the other way round. |
| `error` | str, optional | |
| `started_at`, `duration_s` | | |

### `CellStatus`

| value | meaning |
| --- | --- |
| `graded` | The only status carrying a verdict — grading actually ran. |
| `agent_error` | The agent hit an error before or during grading. |
| `bad_task` | The task's own baseline gate failed; nothing was graded. A harness/task problem, not an agent result. |
| `harness_error` | Something inside the harness failed (sandbox, freeze, replay). |

### `AgentOutcome`

`steps`, `stop_reason` (`StopReason`), `usage` (`Usage`), `duration_s`,
`tool_calls` (a dict of tool name → count, including the synthetic keys
`<truncated>` and `<unparsed>` the report reads for the "cut off"/"no action"
columns — see sweeps.md), `note` (present when `stop_reason == "error"`, or
the agent's own explanation if it gave one on finishing).

### `StopReason`

| value | meaning |
| --- | --- |
| `finished` | The agent declared itself done, on its own — via `finish`, having made at least one edit. |
| `no_edits` | The agent called `finish` but never actually changed a file. Kept separate from `finished` because declaring victory isn't free and shouldn't read as success: a run that wrote nothing and a run that fixed the bug both look identical if this distinction doesn't exist. |
| `step_budget` | Ran out of `max_steps` before finishing. |
| `timeout` | Hit `wall_timeout` (1800s default) or `test_timeout` (300s default) inside `AgentConfig`. |
| `error` | Something failed — including, notably, a cell whose agent never completed a single model call at all (`usage.calls == 0`); the report excludes those from every rate, since they measure the inference server being unreachable rather than the configuration (see sweeps.md, "collect"). |

### `Grade`

`resolved` (bool — every selector in both sets passed), `fail_to_pass` and
`pass_to_pass` (dict of selector → pytest outcome string, e.g. `PASSED`/
`FAILED`/`MISSING`/`ERROR`), `duration_s`, `tail` (short, for "enough to see
why, not enough to bloat artifacts"), plus the derived properties
`f2p_resolved`, `p2p_held`, and `partial` (fraction of `fail_to_pass` passing —
informative, never a substitute for `resolved`).

### `Usage`

`prompt_tokens`, `completion_tokens`, `calls`, and the derived
`total_tokens`. Read straight off Ollama's `/api/chat` response
(`prompt_eval_count`, `eval_count`) — see the `OLLAMA_HOST` section above for
why these are never estimated from string length.
