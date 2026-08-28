# tokenfloor

**For a given coding task, which agent configuration solves it using the fewest
tokens?**

That question is normally unanswerable, because nobody measures it. Agent
configurations get chosen by folklore — use the big model, give it fifty steps —
and the token cost of that choice is invisible. tokenfloor runs a full grid of
agent configurations in parallel on free GitHub Actions runners, grades each one
against a task's hidden tests, records exactly what each spent, and computes the
Pareto frontier of tokens against tasks resolved.

The output is a concrete claim: *this task is solvable at N tokens with
configuration X.*

```
tokenfloor validate --gate           # every task is well specified
tokenfloor grid --tier 1             # expand the sweep into a job matrix
tokenfloor run --task synth-argparse-001 --config cb2048-ms15-mqwen25coder15b-pvterse
tokenfloor report results/raw        # the frontier, per tier
```

## How a cell is graded

One cell is one (task, configuration) pair, and it runs five phases in an order
chosen so that each closes a way of producing a number that looks real and is
not:

1. **Materialise** the repository at its commit and run its setup commands.
2. **Baseline gate** — run both selector sets on the untouched tree. Every
   `fail_to_pass` test must fail and every `pass_to_pass` test must pass. If not,
   the task is mis-specified and the cell aborts rather than grading against a
   broken baseline; a `fail_to_pass` test that already passes marks every agent
   as correct, including one that did nothing.
3. **Agent** — the files containing graded tests are deleted from the working
   tree first, and the deletion is asserted. An agent that can read the tests it
   is measured against writes code shaped to them.
4. **Freeze** the agent's work as a changeset.
5. **Grade** — replay that changeset onto the baseline tree in a reset sandbox,
   with any edits to graded test files discarded, and run both sets again.

`resolved` means every selector in both sets passed. Partial progress is
recorded and is not a pass.

## Where things run

The agent loop runs **on the runner host**; only its tool calls execute inside
the sandbox. That is what lets the sandbox stay on `--network none` — it must
never fetch the answer — while the agent can still reach Ollama on localhost.

Two sandbox backends implement one interface and share one conformance suite:

| backend | isolation | what it is for |
| --- | --- | --- |
| `docker` | separate filesystem, pid and network namespaces on a shared kernel | real runs |
| `local` | none: a temporary directory, commands as your own user, full network | development and fast CI |

Every result records which one ran it and what it does and does not isolate, so
a number can never be read without its caveat.

## Tokens

Ollama's `/api/chat` reports `prompt_eval_count` and `eval_count` next to the
message. Those are read straight off the response, added the instant a call
returns, and stored as first-class fields on the result. A response carrying
neither raises rather than recording zero: an unmeasured call written down as
free would put the configuration with broken accounting at the top of the
frontier and label it the answer.

## The difficulty ladder

Tasks come in three tiers, and results are always reported per tier.

| tier | what | why |
| --- | --- | --- |
| 1 | synthetic — small repositories committed here, each with one real bug | small local models can actually solve these, so the tokens-vs-success curve is observable |
| 2 | easy real — public repositories at a pinned commit | the same measurement with real code |
| 3 | [SWE-bench Pro](https://huggingface.co/datasets/ScaleAI/SWE-bench_Pro) | run for honesty, and for the day a stronger model is plugged in |

This matters for reading the report. A 1.5B model on a CPU runner resolving
nothing at tier 3 is the expected outcome and says nothing about the
configuration; the same zero at tier 1 says a great deal. Pooling the tiers
would average a measurement with a foregone conclusion.

Nothing from the benchmark is vendored here — the repositories are copyleft and
the dataset is the authority on its own contents. Tier-3 tasks name an instance
id and the loader fetches it at run time.

## Why the free tier is enough

Public repositories get 4 vCPU / 16 GiB runners and unlimited Actions minutes,
20 concurrent jobs, and 256 jobs per workflow run. Model weights cache between
runs — about two gigabytes restores in well under a minute, against eight to
twelve to re-pull. A 256-cell sweep at 20 concurrent is roughly thirteen waves:
a few hours of wall clock and no money.

The grid expander refuses to exceed the 256-job cap rather than truncating.
A sweep quietly missing a quarter of its cells produces a report with a hole in
it that nothing in the output reveals.

## Layout

```
src/tokenfloor/
  spec.py       task schema and loader
  sandbox/      Sandbox interface, local and docker backends
  models/       ModelClient interface, ollama and scripted backends
  phases.py     materialise / gate / withhold / freeze / grade
  agent.py      the bounded tool loop
  changes.py    changesets and unified diffs
  grid.py       axis expansion, matrix generation, the 256-job guard
  results.py    the result schema
  report.py     summaries, Pareto frontier, Markdown
  cli.py        validate | grid | models | run | report
tasks/tier1|tier2|tier3/
fixtures/       the tier-1 repositories
configs/grid.yaml
```

## Development

```
uv sync --group dev
uv run pytest -q
uv run ruff check src tests
```

Everything runs on a machine with no Docker daemon and no inference server: the
container cases skip and the agent loop is exercised against a scripted model
that replays canned replies. Those cases run for real in CI, which has both.
