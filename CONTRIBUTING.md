# Contributing

## Setup

```
uv sync --group dev
```

The loop:

```
uv run pytest -q
uv run ruff check src tests
uv run ruff format src tests
```

Some tests need something this machine may not have: docker cases need a live
daemon, `requires_ollama` needs a reachable Ollama server, `requires_solari`
needs `SOLARI_API_KEY`/`SOLARI_BASE_URL`. Without any of those, expect roughly
208 passed and 39 skipped — the skips are the honest outcome, not a failure to
chase down.

## The rule that matters most

A new sandbox backend must pass `tests/test_sandbox_conformance.py`
**unmodified**. Adding the backend's name to the `BACKENDS` list is the only
edit the suite permits.

That constraint is what let `solari` land as a third backend without
reshaping the `Sandbox` interface. Without it, the interface would end up
shaped around whichever backend was written first — the cheap one — and the
container path would only get exercised for the first time in CI, on
someone else's PR. The same discipline applies to `ModelClient`: a new
inference backend proves itself against the existing model tests, not by
changing what the tests check.

## Adding a task

A task is a fixture repo plus a spec:

1. A fixture repository under `fixtures/` — real code with a real bug, not a
   contrived one.
2. A YAML file under `tasks/tier1/` naming it, with `fail_to_pass` and
   `pass_to_pass` selectors.
3. A golden patch generated from a real working fix — never hand-written —
   referenced by `golden_patch_file`.

Verify the task with the baseline gate:

```
uv run tokenfloor validate --gate
```

The gate must pass: every `fail_to_pass` selector fails, and every
`pass_to_pass` selector passes, on the untouched tree. If it does not, the
task is broken in a way that grades every agent as correct (see
`baseline_gate` in `src/tokenfloor/phases.py`) — fix the task, not the gate.

## Commit messages

Explain the reason and the failure mode the change prevents, not the diff —
`git log` shows what that looks like in this repository. A commit that says
what changed and not why is missing the half that matters later.

## CI

Four jobs, and all four must be green: lint, tests on 3.11 and 3.12, the task
baseline gate under docker, and grid expansion. See `.github/workflows/ci.yml`.
