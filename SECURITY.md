# Security

## Agent-authored code executes

That is the entire point of tokenfloor: a language model writes source and
the harness runs the repository's test suite against it. Anyone running a
sweep is executing code no human reviewed, on their own machine or a CI
runner. The sandbox backend is therefore a security decision, not a
convenience setting.

## The isolation ladder

`Sandbox.isolation` (in `src/tokenfloor/sandbox/base.py`) is a sentence a
human reads before trusting a result; `enforces_network_isolation` is the
boolean the harness itself checks. Both are quoted verbatim below, because a
paraphrase is where a guarantee quietly grows.

| backend | `isolation` | `enforces_network_isolation` |
|---|---|---|
| `local` | "none: a temporary directory on the host, commands run as this user with full network access" | `False` |
| `docker` | "container: separate filesystem, pid and network namespaces on a shared kernel; the agent phase runs with `--network none`" | `True` when opened without `network=True` |
| `solari` | "micro-VM: a real virtual machine with its own kernel, filesystem and process boundary, not a shared-kernel container -- but the SDK exposes no way to disable egress, so a command running inside it can reach the internet" | `False`, unconditionally |

`local` isolates nothing. It is suitable only for the synthetic tier, on a
machine you would already trust with a `curl | sh`.

`docker` is the default for real runs: a shared kernel, not a hard boundary,
but the agent phase runs with no network, which is the property this project
actually depends on.

`solari` is a stronger boundary than a shared kernel — a real micro-VM — but
that strength is beside the point here, because the installed SDK has no
parameter anywhere that touches egress. A command inside can dial out.

## Why an open network invalidates a result

This repository is public, so its fixtures and their golden patches are on
the internet. A resolve produced with egress open cannot be distinguished
from one fetched by the agent rather than derived. `cheapest_resolving` in
`src/tokenfloor/report.py` excludes any row whose sandbox did not enforce
network isolation from the report's headline answer — those rows stay in the
tables, where they are still informative, but they cannot be the claim the
report makes.

## What leaves the machine

- Prompts and repository contents go to whatever `OLLAMA_HOST` points at
  (`src/tokenfloor/models/ollama.py`). It defaults to `127.0.0.1:11434`, so
  by default nothing leaves the host.
- The `solari` backend uploads the working tree to a third-party service and
  needs `SOLARI_API_KEY`.
- `git` and `swebench_pro` task sources (`src/tokenfloor/spec.py`) fetch from
  the public internet during materialisation.
- Results written to `results/raw/*.json` embed the agent's diff and test
  output. Check a result file before publishing it as an artifact — it can
  contain more of the repository under test than you intended to share.

## Secrets

`SOLARI_API_KEY` and any inference credentials are read from the environment.
None are read from task files, and none should be committed. If you run a
sweep with `solari` and push its artifacts to a public fork, remember those
artifacts — and whatever the agent's diff or output happened to include — are
now public too.

## Reporting a vulnerability

Use GitHub's private vulnerability reporting:
https://github.com/iamknownstranger/tokenfloor/security/advisories/new

tokenfloor is a research harness at version 0.1.0. There is no patch SLA and
no security team on call — reports get read and acted on by whoever is
maintaining the project at the time, on a best-effort basis.

## Supported versions

| version | supported |
|---|---|
| `main` | yes |
| anything else | no |

There is one release line. A version-support matrix would be fiction for a
project with a single moving branch.
