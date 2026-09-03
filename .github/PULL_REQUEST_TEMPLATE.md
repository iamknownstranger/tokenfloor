## What changed, and why

<!-- The reason, not the diff. What failure does this prevent, or what did the
     old behaviour get wrong? -->

## How it was verified

<!-- The commands you actually ran and what they printed. "Tested" on its own
     tells a reviewer nothing. -->

```
uv run pytest -q
uv run ruff check src tests
```

## If this touches a sandbox backend

`tests/test_sandbox_conformance.py` must pass **unmodified** — adding a name to
the `BACKENDS` list is the only edit that suite permits. If you had to change
anything else in it, say so here and explain why, because that usually means the
interface is wrong rather than the test.

## If this changes what gets measured

Grading, token accounting and the report decide whether every number the project
produces means anything. If you touched those, say which existing test would
have caught a regression — and if none would, add one.
