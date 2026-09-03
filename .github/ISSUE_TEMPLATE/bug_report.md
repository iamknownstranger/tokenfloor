---
name: Bug report
about: Something behaved differently from what the documentation says
title: ''
labels: bug
---

## What happened, and what you expected

## The exact command

```
uv run tokenfloor ...
```

## Environment

- **Sandbox backend**: `local` / `docker` / `solari` — this matters more than
  anything else here, because the three isolate different things
- **Model and inference server**: e.g. `qwen2.5-coder:1.5b` on Ollama 0.x, or
  "none — model-free solver"
- **tokenfloor version or commit**:
- **Python version and OS**:

## If a grading result looks wrong

Attach the cell's `results/raw/*.json`. It carries the agent's diff, the
per-selector `fail_to_pass` and `pass_to_pass` statuses, the stop reason and the
recorded token usage — which is usually enough to tell a harness bug from a
model that simply did not solve the task, and almost nothing else is.
