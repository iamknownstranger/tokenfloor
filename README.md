# tokenfloor

[![ci](https://github.com/iamknownstranger/tokenfloor/actions/workflows/ci.yml/badge.svg)](https://github.com/iamknownstranger/tokenfloor/actions/workflows/ci.yml)
[![licence: Apache-2.0](https://img.shields.io/badge/licence-Apache--2.0-blue.svg)](LICENSE)
[![python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)

**For a given coding task, which agent configuration solves it using the fewest
tokens?**

That question is normally unanswerable, because nobody measures it. Agent
configurations get chosen by folklore — use the big model, give it fifty steps —
and the token cost of that choice is invisible. tokenfloor runs a grid of agent
configurations in parallel on free GitHub Actions runners, grades each against a
task's hidden tests, records exactly what each spent, and computes the Pareto
frontier of tokens against tasks resolved.

The output is a concrete claim: *this task is solvable at N tokens with
configuration X.*

## Status

**0.1.0, alpha.** The useful question is not what it promises but what has
actually run.

| | |
| --- | --- |
| Works, covered by tests | task schema; the five grading phases; the grading truth table, pinned at both ends by a golden-patch solver and a no-op solver; `local` and `docker` backends; grid expansion with the 256-job guard; the Pareto report; the Ollama client with server-reported token accounting |
| Works, but thin | tier 1 ships two synthetic tasks |
| Not implemented | the tier-2 loader; tier 3 (`swebench_pro`) raises a clear "not wired up yet" rather than silently grading nothing |
| Never run against the live service | the `solari` backend — no API key has ever been used against it, so treat it as unproven rather than working |
| **Never achieved** | **no configuration has yet resolved a task with a real model** |

That last row is the honest headline. The best observed run is a 1.5B model
making real edits and finishing of its own accord, unresolved. The frontier is
empty, and the fair reading is that the harness is ready and the models tried so
far are not.

Two measurements did survive. Halting generation at the closing action tag cut
mean tokens per cell from **46,494 to 8,196**; and under the `planned` prompt a
1.5B model hit the output-token limit on **100% of replies**, at 256 and 1024
alike, so the limit was never the cause. Both are reported by the harness itself
rather than discovered by reading logs.

## Quickstart

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/). No model and no
Docker daemon needed.

```bash
uv sync --group dev

# every shipped task is well specified: f2p fails and p2p passes on a clean tree
uv run tokenfloor validate --gate

# the known-good patch must grade as resolved -- if this fails, nothing
# downstream means anything
uv run tokenfloor run --task synth-argparse-001 --solver golden
uv run tokenfloor report results/raw
```

With [Ollama](https://ollama.com) on `localhost:11434`:

```bash
ollama pull qwen2.5-coder:1.5b
uv run tokenfloor run --task synth-argparse-001 --sandbox docker \
  --values '{"model": "qwen2.5-coder:1.5b", "max_steps": 15, "max_tokens": 256}'
```

## How it works

One cell is one (task, configuration) pair, run in five phases whose order is
the integrity property:

1. **Materialise** the repository at its commit and run its setup commands.
2. **Baseline gate** — `fail_to_pass` must fail and `pass_to_pass` must pass on
   the untouched tree, or the cell aborts. A `fail_to_pass` test that already
   passes marks every agent as correct, including one that did nothing.
3. **Agent** — the files holding graded tests are deleted first, and the
   deletion is *asserted*. An agent that can read the tests it is measured
   against writes code shaped to them.
4. **Freeze** the agent's work as a changeset.
5. **Grade** — replay it onto the baseline tree in a reset sandbox, discarding
   any edits to graded test files, and run both sets again.

`resolved` means every selector in both sets passed. Partial progress is
recorded and is not a pass.

The agent loop runs **on the host**; only its tool calls execute in the sandbox.
That is what lets the sandbox stay on `--network none` while the agent still
reaches an inference server on localhost.

For why each guard exists — token accounting, the difficulty ladder, per-tier
and per-backend reporting, the agent's tool loop — see
**[docs/design.md](docs/design.md)**.

## Sandboxes

Running tokenfloor **executes code no human reviewed**. The backend choice is a
security decision, not a preference — see **[SECURITY.md](SECURITY.md)**.

| backend | boundary | egress | use for |
| --- | --- | --- | --- |
| `docker` | filesystem, pid and network namespaces on a shared kernel | disabled during the agent phase | real runs |
| `solari` | a micro-VM with its own kernel, filesystem and process table | **cannot be disabled** | a stronger boundary than `local` where no daemon exists |
| `local` | none: a temp directory, commands as the invoking user | open | development and fast CI only |

All three implement one interface and pass one shared conformance suite. Every
result records which backend produced it and what it does and does not isolate,
so a number is never read without its caveat.

## Documentation

| | |
| --- | --- |
| [docs/design.md](docs/design.md) | why the harness is shaped this way, and what each guard prevents |
| [docs/configuration.md](docs/configuration.md) | CLI reference, environment variables, grid, task and result schemas |
| [docs/sweeps.md](docs/sweeps.md) | running a sweep on GitHub Actions, and reading the report |
| [SECURITY.md](SECURITY.md) | isolation model, what leaves the machine, reporting a vulnerability |
| [CONTRIBUTING.md](CONTRIBUTING.md) | development loop, and the rule that keeps the abstraction honest |
| [CHANGELOG.md](CHANGELOG.md) | release history |

## Development

```bash
uv sync --group dev
uv run pytest -q                 # ~208 passed, ~39 skipped with no daemon or model
uv run ruff check src tests
uv run ruff format src tests
```

Everything runs on a machine with no Docker daemon, no inference server and no
Solari key: those cases skip, and the agent loop is exercised against a scripted
model that replays canned replies and labels itself synthetic in every result.
They run for real in CI, which has a daemon.

A new sandbox backend must pass `tests/test_sandbox_conformance.py`
**unmodified**. That constraint is what let a third backend land without
reshaping the interface.

## Licence

[Apache-2.0](LICENSE). Copyright 2026 Chandra Sekhar Mullu.
