"""The five phases. The order is the integrity property.

    materialise -> baseline gate -> agent -> freeze -> grade

Each one exists to close a specific way of producing numbers that look real and
are not:

**Baseline gate.** Before anything is graded, both selector sets are run on the
untouched repository. Every ``fail_to_pass`` selector must fail and every
``pass_to_pass`` selector must pass. If they do not, the task specification is
wrong -- a ``fail_to_pass`` test that already passes would mark every agent as
successful, including one that did nothing. That aborts the cell rather than
grading against a broken baseline.

**Withholding.** The files containing graded tests are deleted from the working
tree before the agent starts. An agent that can read the tests it is measured
against will write code shaped to them, and the resolve rate stops meaning
anything.

**Freeze and re-grade.** The agent's work is captured as a changeset and
replayed onto the *baseline* tree, with edits to graded test files discarded,
in a sandbox whose tree has been reset. So the grade is always "these source
changes, against these tests" -- never whatever state the agent happened to
leave behind.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from .changes import Changeset
from .results import Grade
from .sandbox import open_sandbox
from .sandbox.base import Sandbox, read_tree
from .spec import BenchmarkSource, GitSource, LocalSource, Task

#: ``-rA`` prints one ``STATUS nodeid`` line per test in the short summary.
#: Those node ids are byte-identical to the selectors in the task file, which
#: is why this is parsed rather than the junit XML -- no reconstruction of a
#: node id from a class name, and so no ambiguity about where a file ends and a
#: test class begins.
SUMMARY_LINE = re.compile(r"^(PASSED|FAILED|ERROR|SKIPPED|XFAIL|XPASS)\s+(\S+)")

REPORT_FLAGS = ("-rA", "--tb=short", "-p", "no:cacheprovider")

MISSING = "MISSING"


class PhaseError(RuntimeError):
    """A phase could not complete. Not an agent failure."""


class BadTask(PhaseError):
    """The task failed its own baseline gate."""


@dataclass(frozen=True)
class TestReport:
    exit_code: int
    duration_s: float
    statuses: dict[str, str] = field(default_factory=dict)
    tail: str = ""
    timed_out: bool = False

    def status(self, selector: str) -> str:
        """The outcome for one selector.

        A selector pytest never reported on is ``MISSING`` -- typically a typo
        in the task, or a test file that was withheld and not put back. It is
        never silently treated as a pass.

        A file that fails to import is reported by pytest against the file
        rather than against each test in it, which is exactly what happens when
        an agent breaks the module under test. That is an ``ERROR`` for every
        selector in the file, not a missing one: the difference is between "the
        task names a test that does not exist" and "the agent broke the code",
        and only the first is a problem with the task.
        """
        if selector in self.statuses:
            return self.statuses[selector]
        file = selector.split("::", 1)[0]
        return self.statuses.get(file, MISSING)

    def statuses_for(self, selectors: Sequence[str]) -> dict[str, str]:
        return {selector: self.status(selector) for selector in selectors}


def run_tests(
    sandbox: Sandbox,
    task: Task,
    selectors: Sequence[str],
    *,
    timeout: float = 900.0,
) -> TestReport:
    """Run exactly these selectors and report on each one by name."""
    if not selectors:
        raise PhaseError("run_tests needs at least one selector")
    argv = [*task.test.command, *REPORT_FLAGS, *selectors]
    result = sandbox.exec(argv, timeout=timeout)

    statuses: dict[str, str] = {}
    for line in result.output.splitlines():
        match = SUMMARY_LINE.match(line.strip())
        if match:
            status, node_id = match.groups()
            statuses[node_id] = status

    return TestReport(
        exit_code=result.exit_code,
        duration_s=result.duration_s,
        statuses=statuses,
        tail=result.tail(30),
        timed_out=result.timed_out,
    )


# -- 1. materialise ------------------------------------------------------


def source_tree(task: Task) -> dict[str, bytes]:
    """The repository for this task, as a tree, on the host."""
    source = task.source
    if isinstance(source, LocalSource):
        return read_tree(task.source_path)
    if isinstance(source, GitSource):
        return _clone_tree(source.repo, source.commit)
    if isinstance(source, BenchmarkSource):
        raise PhaseError(
            f"task {task.id} sources instance {source.instance_id} from "
            f"{source.dataset}; the benchmark loader is not wired up yet"
        )
    raise PhaseError(f"unknown source kind for task {task.id}")


def _clone_tree(repo: str, commit: str) -> dict[str, bytes]:
    """A shallow fetch of one commit, read into memory and discarded.

    ``--depth 1`` on the exact sha rather than a full clone: the history is
    never used, and tier-3 repositories are large enough that fetching it would
    dominate the cell's wall time.
    """
    with tempfile.TemporaryDirectory(prefix="tokenfloor-clone-") as tmp:
        root = Path(tmp)
        for argv in (
            ["git", "init", "--quiet"],
            ["git", "remote", "add", "origin", repo],
            ["git", "fetch", "--quiet", "--depth", "1", "origin", commit],
            ["git", "checkout", "--quiet", "FETCH_HEAD"],
        ):
            done = subprocess.run(argv, cwd=root, capture_output=True, text=True)  # noqa: S603
            if done.returncode != 0:
                raise PhaseError(
                    f"{' '.join(argv[:2])} failed for {repo}@{commit[:12]}: {done.stderr.strip()}"
                )
        shutil.rmtree(root / ".git", ignore_errors=True)
        return read_tree(root)


@dataclass(frozen=True)
class Prepared:
    """The baseline the whole cell is measured against."""

    #: The tree after setup, before anyone touches it.
    tree: dict[str, bytes]
    #: A backend-specific handle to an environment with setup already applied
    #: (a committed image, for docker). ``None`` when setup left nothing
    #: outside the tree, or when the backend has no such concept.
    base: str | None = None
    setup_output: str = ""


def prepare(task: Task, sandbox: Sandbox, *, timeout: float = 900.0) -> Prepared:
    """Put the repository in the sandbox and run its setup commands.

    Setup runs here, once, and never again: every later phase resets the tree
    inside an environment that already has whatever setup installed. That is
    also why the tree is read *back out* afterwards -- setup can generate
    files, and those belong to the baseline, not to the agent.
    """
    tree = source_tree(task)
    sandbox.put_tree(tree)

    outputs: list[str] = []
    for command in task.environment.setup:
        result = sandbox.exec(["sh", "-lc", command], timeout=timeout)
        outputs.append(f"$ {command}\n{result.tail(20)}")
        if not result.ok:
            raise PhaseError(
                f"setup failed for task {task.id}: {command!r} exited "
                f"{result.exit_code}\n{result.tail(20)}"
            )

    return Prepared(
        tree=sandbox.get_tree(),
        base=sandbox.commit() if task.environment.setup else None,
        setup_output="\n".join(outputs),
    )


# -- 2. baseline gate ----------------------------------------------------


def baseline_gate(task: Task, sandbox: Sandbox, *, timeout: float = 900.0) -> TestReport:
    """Prove the task is well specified before anything is graded."""
    report = run_tests(sandbox, task, task.test.selectors, timeout=timeout)

    problems: list[str] = []
    for selector in task.test.fail_to_pass:
        status = report.status(selector)
        if status not in ("FAILED", "ERROR"):
            problems.append(
                f"fail_to_pass {selector} is {status} on the untouched repository; "
                "it must fail, or every agent passes for free"
            )
    for selector in task.test.pass_to_pass:
        status = report.status(selector)
        if status != "PASSED":
            problems.append(
                f"pass_to_pass {selector} is {status} on the untouched repository; "
                "a regression check that is already broken checks nothing"
            )

    if problems:
        raise BadTask(
            f"task {task.id} failed its baseline gate:\n  "
            + "\n  ".join(problems)
            + f"\n--- test output ---\n{report.tail}"
        )
    return report


# -- 3. withholding ------------------------------------------------------


def withhold_graded_tests(task: Task, sandbox: Sandbox) -> set[str]:
    """Delete the files containing graded tests, and check they are gone.

    The check is not paranoia about the delete call: it is the assertion that
    the whole resolve rate depends on. A harness that leaks the graded tests
    produces beautiful, meaningless numbers, and it does so silently.
    """
    withheld = task.test.selector_files
    sandbox.remove_all(withheld)
    still_there = sorted(path for path in withheld if sandbox.exists(path))
    if still_there:
        raise PhaseError(
            f"graded test files survived withholding: {still_there}. Refusing to "
            "run an agent that can read the tests it is measured against."
        )
    return withheld


# -- 4. freeze -----------------------------------------------------------


def freeze(prepared: Prepared, sandbox: Sandbox, *, withheld: set[str]) -> Changeset:
    """Capture what the agent changed, ignoring the files we deleted for it.

    The withheld test files are absent from the agent's tree by our own doing,
    so a naive comparison would record them as deletions and then "restore"
    them as such at grading time. They are excluded from the comparison
    entirely: whatever the agent did or did not do to them is not its work.
    """
    before = {path: data for path, data in prepared.tree.items() if path not in withheld}
    after = {path: data for path, data in sandbox.get_tree().items() if path not in withheld}
    return Changeset.between(before, after)


# -- 5. grade ------------------------------------------------------------


def grade(
    task: Task,
    sandbox: Sandbox,
    prepared: Prepared,
    changeset: Changeset,
    *,
    timeout: float = 900.0,
) -> Grade:
    """Replay the agent's changes onto the baseline and run both sets."""
    # An agent that edited a graded test file gets that edit discarded rather
    # than the run thrown out: the source change it also made is still a real
    # attempt and deserves to be measured on the real tests.
    source_only = changeset.without(task.test.selector_files)
    sandbox.put_tree(source_only.apply(prepared.tree))

    started = time.monotonic()
    report = run_tests(sandbox, task, task.test.selectors, timeout=timeout)

    fail_to_pass = report.statuses_for(task.test.fail_to_pass)
    pass_to_pass = report.statuses_for(task.test.pass_to_pass)
    resolved = all(status == "PASSED" for status in fail_to_pass.values()) and all(
        status == "PASSED" for status in pass_to_pass.values()
    )

    return Grade(
        resolved=resolved,
        fail_to_pass=fail_to_pass,
        pass_to_pass=pass_to_pass,
        duration_s=round(time.monotonic() - started, 3),
        tail="" if resolved else report.tail,
    )


def open_prepared(
    task: Task, sandbox_kind: str = "local", *, timeout: float = 900.0
) -> tuple[Prepared, Sandbox]:
    """Materialise the task, then hand back a sandbox with no network.

    When a task has setup commands they need the network, and the agent phase
    must not have it. Those are two different containers: setup runs in a
    networked one, its result is frozen, and every later phase runs in an
    offline one built from that. A task with no setup skips the dance -- there
    is nothing to install and nothing to fetch.

    Every caller that materialises a task goes through here. Opening a sandbox
    directly and calling :func:`prepare` on it looks equivalent and is not: the
    sandbox defaults to offline, so the setup step fails to resolve DNS and the
    task looks broken rather than the code path.

    The caller owns the returned sandbox and must close it.
    """
    opener = dict(image=task.environment.image, workdir=task.environment.workdir)

    if not task.environment.setup:
        sandbox = open_sandbox(sandbox_kind, network=False, **opener)
        sandbox.open()
        try:
            return prepare(task, sandbox, timeout=timeout), sandbox
        except Exception:
            sandbox.close()
            raise

    with open_sandbox(sandbox_kind, network=True, **opener) as prep:
        prepared = prepare(task, prep, timeout=timeout)

    sandbox = open_sandbox(sandbox_kind, base=prepared.base, network=False, **opener)
    try:
        sandbox.open()
        sandbox.put_tree(prepared.tree)
    except Exception:
        # Closing also reclaims the derived image, which would otherwise be
        # left behind on a runner that has little room for it.
        sandbox.close()
        raise
    return prepared, sandbox
