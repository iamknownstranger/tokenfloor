# Changelog

Notable changes to tokenfloor. Format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

**The project is alpha and the API is unstable.** Task files, the result schema
and the CLI may change without a major-version bump until 1.0.0.

## [Unreleased]

Nothing yet.

## [0.1.0] — unreleased

The first working harness. No tag exists yet, so this describes `main`.

### Added

- **Task schema** (`spec.py`) — a repository, a problem statement, and two sets
  of pytest selectors borrowed from the SWE-bench vocabulary. Validators refuse
  the specifications that would quietly produce meaningless numbers: no
  `fail_to_pass` at all, a selector required to both fail and pass, an unknown
  field swallowed by a typo, two conflicting golden patches.
- **The five grading phases** (`phases.py`) — materialise, baseline gate,
  withhold, freeze, grade. The order is the integrity property; each phase
  closes a specific way of producing a number that looks real and is not.
- **Two model-free solvers** (`solvers.py`) — a golden-patch solver that must
  grade as resolved and a no-op solver that must not, pinning both ends of the
  truth table without spending a token.
- **Three sandbox backends behind one interface** — `local` (isolates nothing,
  and says so), `docker` (`--network none` during the agent phase) and `solari`
  (a micro-VM whose egress cannot be disabled). All three pass one shared
  conformance suite; adding a backend's name to the `BACKENDS` list is the only
  edit that suite permits.
- **Ollama client** (`models/ollama.py`) with token counts read from the
  server's `prompt_eval_count` and `eval_count`, never estimated. A response
  carrying neither raises rather than recording a run as free.
- **A bounded tool loop** (`agent.py`) — six tools, XML-ish actions because
  small local models emit malformed JSON often enough that a JSON protocol
  would measure their syntax rather than their reasoning.
- **Grid expansion** (`grid.py`) with a hard 256-job guard that errors rather
  than truncating, and configuration names derived from axis values so two
  sweeps compare without the grid that produced them.
- **Pareto report** (`report.py`) keyed per tier *and* per backend, with
  resolve rate beside every token count.
- **GitHub Actions** — `ci.yml` (lint, tests on 3.11 and 3.12, the task
  baseline gate under docker, grid expansion) and `sweep.yml` (one job per
  cell, `max-parallel: 20`, `fail-fast: false`, per-model weight cache).
- **Project documentation** — Apache-2.0 licence, `SECURITY.md`,
  `CONTRIBUTING.md`, and `docs/` covering design, configuration and sweeps.

### Changed

- `max_tokens` became a grid axis rather than a constant. At 1024 every reply
  from a 1.5B model under the `planned` prompt hit the limit before completing
  an action — a number chosen offhand had reduced a whole prompt variant to
  noise, which is not a fact about the prompt variant.
- Generation now halts at the closing action tag. Everything a model writes
  after its action is paid for and discarded; this cut mean tokens per cell
  from 46,494 to 8,196.
- A repeated identical action is answered with a nudge instead of being
  re-executed, and a write that changed nothing says so rather than reporting
  "Wrote path.py". One run spent its entire budget listing the same directory.
- Summaries are keyed on `(tier, sandbox, config)`. Two runs of one
  configuration under different backends previously averaged into a single row.
- An uncontained backend can no longer supply the report's headline answer.
  This repository is public, so its fixtures and golden patches are on the
  internet, and a resolve obtained with egress open cannot be told apart from a
  fetched one.

### Fixed

- `OLLAMA_HOST` set the way Ollama's own documentation specifies
  (`127.0.0.1:11434`, no scheme) failed every request. The client now
  normalises it.
- A cell whose agent never reached the model was recorded as a configuration
  that failed to solve the task. Those are now `agent_error`, excluded from
  every rate, and the collect job fails outright when no cell reached the model.
- The docker backend stripped `./` from tar member names with `lstrip`, which
  strips *characters* — so every dotfile came back without its dot, and
  `.pytest_cache` reappeared as `pytest_cache` credited to the agent.
- A module the agent left unparseable reported every graded selector as
  `MISSING`, which is what a typo in the task looks like. Those are now `ERROR`.
- `replace` could not match a multi-line block whose indentation differed from
  the source, which is most real fixes. Blocks now match on stripped lines and
  the replacement is re-indented; two candidates are still refused rather than
  guessed.
- Two report columns were computed and rendered as nothing, because a
  formatting pass had collapsed the table header and the edit adding them
  silently missed it.
- A committed image was reclaimed by the container that produced it, deleting
  it out from under the sandbox about to run from it.

[Unreleased]: https://github.com/iamknownstranger/tokenfloor/compare/main...HEAD
[0.1.0]: https://github.com/iamknownstranger/tokenfloor/commits/main
