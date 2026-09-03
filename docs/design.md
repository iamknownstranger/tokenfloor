# Design

Why the harness is shaped the way it is. Every decision below exists to close a
specific way of producing a number that looks real and is not.

## The problem with measuring agents

An agent that resolves a task tells you very little on its own. It might have
read the tests it was graded on. It might have fetched the fix from the
internet. The task might have been mis-specified so that any agent, including
one that did nothing, passes. The tokens it reported might be an estimate, or
zero because the accounting broke.

Each of those produces a plausible number. None of them is detectable from the
number itself. So the harness is mostly machinery for making them impossible,
and the interesting content of this document is what each piece prevents.

## The five phases

One cell is one (task, configuration) pair, and the phase order is the integrity
property.

### 1. Materialise

The repository at its commit, plus its setup commands. Setup runs once, in a
sandbox that still has a network, and the result is frozen — a committed image
for `docker`, a snapshot for `solari`. Every later phase runs offline from that
frozen state.

The tree is read back *after* setup, because setup can generate files and those
belong to the baseline rather than to the agent.

### 2. Baseline gate

Both selector sets run on the untouched tree. Every `fail_to_pass` test must
fail; every `pass_to_pass` test must pass.

If they do not, the cell aborts with `bad_task` rather than grading. A
`fail_to_pass` test that already passes marks every agent as correct, including
one that changed nothing — and it does so silently, across every configuration
in the sweep, producing a report that looks like a triumph.

A selector pytest never reported on is `MISSING`, never a pass. A selector whose
file failed to import is `ERROR`, not `MISSING`: the first means the task names
a test that does not exist, the second means the agent broke the module, and
conflating them would blame the task for the agent's mistake.

### 3. Agent

The files containing graded tests are deleted from the working tree, and the
deletion is **asserted** rather than assumed. An agent that can read the tests it
is measured against writes code shaped to them, and the resolve rate stops
meaning anything — quietly, with no symptom in the output.

Ungraded tests are left in place, so the agent has a feedback signal without
being handed the answer.

### 4. Freeze

The agent's work is captured as a *changeset* — the exact bytes of every file it
touched — not as a diff. A diff needs a patch tool inside the environment,
tolerates fuzz, and fails in ways hard to distinguish from "the agent produced
nothing". The changeset replays deterministically with no tooling at all. The
diff is still rendered for humans, derived from the changeset and never the
other way round.

Files the harness itself deleted are excluded from the comparison: whatever the
agent did or did not do to them is not its work.

### 5. Grade

The changeset is replayed onto the *baseline* tree, in a sandbox whose tree has
been reset, with edits to graded test files discarded. So the grade is always
"these source changes, against these tests" — never whatever state the agent
happened to leave behind.

An agent that rewrote the graded tests gets that edit dropped rather than the
run thrown out. The source change it also made is still a real attempt and
deserves measuring on the real tests.

`resolved` means every selector in both sets passed. Partial progress is
recorded as `partial` and is not a pass.

## Where the agent runs

**The agent loop runs on the host; only its tool calls execute in the sandbox.**

That is what lets the sandbox stay on `--network none` — it must never fetch the
answer — while the agent still reaches an inference server on localhost. Putting
the agent inside the sandbox would force a network path out of it and destroy
the property the whole benchmark rests on.

## Token accounting

Ollama's `/api/chat` returns `prompt_eval_count` and `eval_count` next to the
message, including with `stream: false`. Those are read straight off the
response and stored as first-class fields on the result — never estimated from
string lengths, because an estimate cannot be optimised against.

Three rules keep the totals honest:

- **Usage is added the instant a call returns**, before the reply is parsed and
  before anything else can fail. A crash after a call must not lose what that
  call cost.
- **A response carrying neither count raises.** An unmeasured call recorded as
  free would put the configuration with broken accounting at the top of the
  frontier and label it the answer. A response missing only the prompt count is
  a different case — Ollama omits it when the prefix came from its cache — and
  is recorded as the genuine zero it is.
- **A cell whose agent never managed a single model call is not a graded
  result.** It measured the inference server being down, and that failure is
  systematic: it would otherwise fill a whole grid with plausible zeros and a
  frontier that looks populated.

## Two seams, one conformance suite

`Sandbox` and `ModelClient` each have a production implementation and a testable
one:

| interface | production | testable anywhere |
| --- | --- | --- |
| `Sandbox` | `docker`, `solari` | `local` — a temp directory that isolates nothing and says so |
| `ModelClient` | `ollama` | `scripted` — replays canned replies with synthetic counts |

Both backends of each interface pass one shared suite. That constraint is not
tidiness: without it the interface ends up shaped around whichever
implementation was written first — always the cheap one, because that is what
development runs against — and the container path gets exercised for the first
time in CI. It is also what let a third sandbox backend land without changing
the interface at all.

The `scripted` client labels itself synthetic in every result, so a row produced
without inference can never be read as a measurement.

## Reporting

Results are grouped by **tier and by backend**, never pooled.

A 1.5B model resolving nothing on SWE-bench Pro is the expected outcome and says
nothing about the configuration; the same zero on a synthetic task says a great
deal. Averaging them averages a measurement with a foregone conclusion. A number
from a backend that could not stop the agent reaching the network differs from a
contained one in the same way.

Three kinds of row stay in the tables but cannot be the report's headline
answer:

- **Model-free rows.** The golden-patch solver resolves everything for zero
  tokens by construction; letting it answer would make the report a tautology.
- **Uncontained rows.** This repository is public, so its fixtures and their
  golden patches are on the internet, and a resolve with egress open cannot be
  told apart from a fetched one.
- **Cells that never reached the model**, as above.

The frontier is the Pareto set over (tokens, resolved) — nothing resolves more
for less. Resolve rate travels beside every token count, because a configuration
that solves nothing costs nothing and would otherwise top the table.

## The difficulty ladder

| tier | what | why it exists |
| --- | --- | --- |
| 1 | synthetic — small repositories committed here, each with one real bug | small local models can plausibly solve these, so the tokens-versus-success curve is observable at all |
| 2 | easy real — public repositories at a pinned commit | the same measurement against real code |
| 3 | [SWE-bench Pro](https://huggingface.co/datasets/ScaleAI/SWE-bench_Pro) | run for honesty, and for the day a stronger model is plugged in |

SWE-bench Pro is designed to resist contamination: copyleft repositories, long
multi-file patches. A small model on a CPU runner will realistically resolve
none of it, and a grid that returns all zeros has no frontier and teaches
nothing. The ladder exists so the curve is observable somewhere.

Nothing from the benchmark is vendored here — the repositories are copyleft and
the dataset is the authority on its own contents. Tier-3 tasks name an instance
id and the loader fetches it at run time.

## The agent

Six tools — `list_files`, `read_file`, `search`, `replace`, `write_file`,
`run_tests`, plus `finish` — and no memory beyond its own transcript. Every
capability is another grid axis and another confound; the interesting question
is not what an elaborate agent can do but how few tokens a plain one needs.

Actions are XML-ish rather than JSON. Small local models emit malformed JSON
often enough that a JSON protocol would measure their syntax rather than their
reasoning, and a run lost to a stray comma tells us nothing.

Three behaviours were added after watching real runs waste their budgets:

- **Generation halts at `</action>`.** Everything a model writes after its
  action is paid for and discarded. This cut mean tokens per cell from 46,494 to
  8,196.
- **A repeated identical action is not re-executed.** Re-running it returns an
  identical observation, which gives a small model no reason to stop; one spent
  an entire budget listing the same directory.
- **A write that changed nothing says so**, and does not count as an edit.
  "Wrote file.py" reads as progress when the model echoed the file back
  unchanged.

`finish` without an edit is recorded as `no_edits`, not `finished`. Declaring
victory is not free and should not read like success.
