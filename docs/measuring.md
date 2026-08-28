rm -f docs/measuring.md; rmdir docs 2>/dev/null || true
git add -A && git -c user.email=ananyasangani@gmail.com -c user.name="Chandra Sekhar Mullu" commit -q -m "Actions workflows, a lockfile, and the README

sweep.yml runs one job per cell with fail-fast off, because a failing
configuration is data rather than a build break -- half the point of a sweep is
recording which configurations do not work. Weights are cached per model, which
is the difference between a cell spending forty seconds on setup and spending
ten minutes.

ci.yml does the thing a development machine cannot: a runner has a Docker
daemon, so the container half of the conformance suite runs for real there,
including the assertion that an offline container genuinely cannot reach the
network. It also gates every shipped task on its own baseline and checks the
golden patch still resolves each of them in a container -- a task that stops
satisfying that grades every agent as correct.

The local backend grew a shim directory so a task's setup command written as
`python -m pip install ...` reaches the interpreter that has the test runner,
rather than whichever python the host happens to put on PATH. That lets the
tier-1 tasks carry a real setup step and behave the same under both backends."
git log --oneline | head -3
