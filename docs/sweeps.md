# Running a sweep

A runbook for `.github/workflows/sweep.yml` — dispatching it, reading what
comes back, and the two failures its design specifically guards against.

Described from the workflow file and from five real dispatches. Every guard
below exists because a sweep that looked successful turned out not to be.

## The three jobs

**`prepare`** expands the grid into a matrix. It runs `tokenfloor grid` with
whatever `tier`/`sample` filters were given, and posts the cell count to the
job summary before anything expensive starts.

**`cell`** is one job per (task, configuration) pair — the actual work. Each
job: restores a cached model if one exists, starts its own `ollama serve`
(not the systemd-installed one — see "Model cache" below), confirms the model
is actually present by asking the server rather than trusting the cache,
prunes Docker images to make room, then runs `tokenfloor run` and uploads the
one result JSON it produced as an artifact.

**`collect`** runs after every `cell` job, `if: always()` — even if some
cells failed — because *which* configurations failed, and how, is most of
what a sweep is for. It downloads every uploaded result, runs
`tokenfloor report`, writes both Markdown and JSON, appends the Markdown to
the job summary, and then does one more check: if every cell failed before
reaching the model at all, the whole job fails outright (see "collect refuses
to publish nothing" below).

## Dispatch inputs

| input | type | default | meaning |
| --- | --- | --- | --- |
| `tier` | choice: `1`, `2`, `3`, `""` | `1` | Difficulty tier to sweep. Blank means all tiers. |
| `grid` | string | `configs/grid.yaml` | Grid definition to expand. |
| `sandbox` | choice: `docker`, `local` | `docker` | Sandbox backend for the agent phase. |
| `sample` | string | `"0"` | Run only the first N cells. `0` means all. |

(`solari` is not offered as a sandbox choice here — the workflow's own
dropdown only has `docker` and `local`, even though the CLI itself accepts
`solari` too.)

## Concurrency and failure handling

`max-parallel: 20` — GitHub's free runners allow 20 concurrent jobs; asking
for more just queues the excess while making the run harder to follow, with
no throughput gain.

`fail-fast: false` — a red cell does not cancel its siblings. This is
deliberate, not a missed default: a failing configuration is *data*. Half the
reason to run a sweep is finding out which configurations don't work, at
what step budget, under what prompt. If one bad cell aborted the other 143,
the sweep would tell you less than it cost.

## The model cache

Cached at `actions/cache@v4`, keyed on the model name alone
(`ollama-models-${{ matrix.model }}`) — every job for a given model shares one
cache entry, since a job only ever needs the one model its cell specifies.

The workflow does **not** trust a cache hit at face value. After restoring, it
runs `ollama list` and checks the target model is actually in it; if not, it
pulls, regardless of what the cache step reported. The comment in the
workflow explains why: *"A restore that reports a hit is not proof the
weights are present — an earlier run can save an entry that is empty, or
written somewhere the packaged service put them instead."*

That's a description of a real incident, not a hypothetical. Ollama's own
installer (`curl -fsSL https://ollama.com/install.sh | sh`) registers a
systemd service that runs as its own user, with its own model directory. If a
job lets that service manage model storage, a cache saved from *that* location
and one restored to the path this workflow actually reads
(`/home/runner/.ollama/models`, set via `OLLAMA_MODELS`) can disagree, silently.
The failure this produced: a cache "hit" restored 4.7 GB in under a second —
which looks exactly like success — but the pull step, gated on that reported
hit, was skipped, and the model the job actually asked for wasn't at the path
its own server was serving from. Every subsequent call to `/api/chat` 404'd.
That reads, from the outside, as "the model resolved nothing" — indistinguishable
from a real, if poor, result — which is the worst kind of failure for a
benchmark to produce silently. So the workflow stops the systemd service
(`sudo systemctl stop/disable ollama`), starts its own `ollama serve` against
its own `OLLAMA_MODELS`, and then asks that server directly what it has,
rather than inferring presence from a cache action's reported hit/miss.

## `collect` refuses to publish nothing

After `tokenfloor report --json report.json`, a small script checks
`report.json["never_ran"] == report.json["cells"]` — every cell counted, none
reached the model. If so, the job exits non-zero with the message naming the
count and the first agent error, rather than letting the workflow finish
green with an empty-looking report attached.

This matters because a report full of zeros and a report where nothing ran
look the same at a glance — both show a frontier with nothing resolved. But
one of them says something about the configurations, and the other says only
that the inference server was unreachable for the whole run. A sweep that
measured "was Ollama up" is not a result worth publishing, and the workflow
fails loudly rather than let that pass as a finished sweep. (This complements
`report.py`'s own exclusion of never-ran cells from every rate it computes —
see "How to read the report" below.)

## Runner limits

- **4 vCPU / 16 GiB RAM** per `ubuntu-latest` runner. `configs/grid.yaml`'s
  comment calls the 7B model class "the ceiling of what is tolerable there,"
  with no GPU.
- **20 concurrent jobs** (`max-parallel: 20`), above.
- **256 jobs per matrix**, GitHub's own cap — enforced by `tokenfloor grid`
  before dispatch, as a `GridError` rather than a silent truncation (see
  configuration.md, "The grid file").
- **About 14 GB of disk**, shared between Ollama model weights, Docker
  images, and the checked-out repository/fixtures. The `cell` job prunes all
  Docker images before running the cell specifically to make room — the
  comment in the workflow notes that skipping this makes tier 3 fail on
  "no space left on device" rather than anything about the configuration
  itself.

## Start here: a dry run

Before spending a full sweep (144 cells against the shipped grid), run the
four-cell `configs/dry-run.yaml` first, with `sample: 4`, to confirm the
machinery end to end — model cache, matrix expansion, one agent per job,
artifact collection, report — without waiting on or paying for the full grid.

`configs/dry-run.yaml` is deliberately not just a truncated version of the
main grid. Its own comments record two things learned the hard way:

- `max_steps: 15`, not `5`. The first sample of the default grid landed
  entirely on `max_steps: 5` cells, which ended at the step budget with the
  source untouched on every single one — a dry run that exercised nothing but
  "the budget ran out."
- `max_tokens: 256`, not `1024`. At `1024`, the model wrote past the limit on
  every reply and never completed a parseable action.

To run it: set `grid` to `configs/dry-run.yaml` and `sample` to `4` on
dispatch (or via `gh workflow run sweep.yml -f grid=configs/dry-run.yaml -f
sample=4`). Read the resulting report before deciding the full grid is worth
running — a dry run whose four cells are all `step_budget`/`no_edits` says the
configuration in the dry-run file itself needs adjusting before a 144-cell
sweep is worth the runner-minutes.

## How to read the report

Sections are grouped **per tier and per backend** (e.g. "tier 1 (synthetic) on
`docker`"), never pooled — a résumé of why is in design.md, but the practical
consequence here is: don't compare a `mean_tokens` figure across two sections.
A zero resolved on tier 3 and a zero resolved on tier 1 mean different
things, and a number from `local` (uncontained) answers a different question
than the same configuration under `docker` (contained).

Within a section, the table's `cut off` and `no action` columns (rendered from
`ConfigSummary.truncated`/`.unparsed`, sourced from the `<truncated>` and
`<unparsed>` synthetic keys in `agent.tool_calls`) distinguish two failure
modes that otherwise collapse into the same-looking "didn't resolve" row:

- **`cut off`** (shown as a truncation rate) — replies that hit the output
  token limit (`max_tokens`) before the model finished writing a parseable
  action. A configuration where this is high is not one that "failed to solve
  the task" so much as one whose output budget is too small to hold an action
  at all — raising `max_tokens` is a more useful next step than concluding the
  model or the prompt is bad.
- **`no action`** — replies that parsed with no action in them at all (a
  different failure from being cut off mid-action).

Without these two columns, a model that never had a chance (budget too small
to express an action) and a model that had every chance and did nothing
useful would render as the identical row. They were added, and once briefly
computed-but-not-rendered due to a Markdown formatting bug — a header that
collapsed onto one line and silently ate the last two columns from every row
(Markdown drops trailing cells past the header count without complaining).
The repo now has a test that counts `|` per row specifically to catch that
class of bug again.

At the top of each section: **an uncontained backend (`local`) cannot supply
the "cheapest configuration that resolved every task" answer**, even if it
resolved everything. The report explicitly excludes rows where
`contained` is false from `cheapest_resolving`, and prints a note under the
section heading explaining why: *"the `local` backend cannot stop a command
reaching the network, and this repository is public, so a resolve here cannot
be told apart from a fetched answer."* The row still appears in the full
table — it's informative — it just can't be the report's headline claim.
Model-free rows (the `golden`/`noop` solvers) get the same treatment for a
related reason: `golden` resolves everything at zero tokens by definition, and
letting that answer the question would make the report a tautology.
