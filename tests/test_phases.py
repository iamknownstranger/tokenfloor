"""The phases, and the properties that make their results mean anything.

Three of these tests are the reason the harness is trustworthy at all:

* the baseline gate refuses a task whose fail_to_pass already passes,
* the agent cannot see the tests it is graded on,
* an agent that edits those tests has the edit discarded rather than honoured.

Everything else in the project is a way of producing numbers; these are the
tests that decide whether the numbers are about the agent.
"""

from __future__ import annotations

import textwrap

import pytest

from tokenfloor.changes import Changeset
from tokenfloor.phases import (
    BadTask,
    PhaseError,
    baseline_gate,
    freeze,
    grade,
    open_prepared,
    prepare,
    run_tests,
    source_tree,
    withhold_graded_tests,
)
from tokenfloor.sandbox import open_sandbox
from tokenfloor.spec import Task, load_all


@pytest.fixture()
def task(tasks_dir) -> Task:
    return next(t for t in load_all(tasks_dir) if t.id == "synth-argparse-001")


@pytest.fixture()
def box():
    with open_sandbox("local") as sandbox:
        yield sandbox


@pytest.fixture()
def prepared(task, box):
    return prepare(task, box)


# -- materialise ---------------------------------------------------------


def test_the_source_tree_is_the_fixture(task):
    tree = source_tree(task)
    assert "flagparse/__init__.py" in tree
    assert "tests/test_flags.py" in tree


def test_a_benchmark_source_says_it_is_not_wired_up_yet():
    """Better a clear refusal than a tier-3 sweep that silently grades nothing."""
    swebench = Task.from_yaml(
        textwrap.dedent(
            """
            id: pro-001
            tier: 3
            problem_statement: x
            source: {kind: swebench_pro, instance_id: org__repo-1}
            test: {fail_to_pass: ["t.py::a"]}
            """
        )
    )
    with pytest.raises(PhaseError, match="not wired up"):
        source_tree(swebench)


def test_prepare_captures_the_tree_after_setup(task, box):
    prepared = prepare(task, box)
    assert prepared.tree == source_tree(task)
    assert prepared.base is None, (
        "the local backend installs onto the host, so it has nothing to freeze"
    )


def test_a_failing_setup_command_aborts_loudly(task, box):
    broken = task.model_copy(
        update={"environment": task.environment.model_copy(update={"setup": ["exit 7"]})}
    )
    with pytest.raises(PhaseError, match="setup failed"):
        prepare(broken, box)


def test_setup_runs_with_a_network_and_everything_after_it_does_not(task, monkeypatch):
    """The two-container dance, asserted.

    A task's setup installs things, which needs the network; the agent phase
    must not have it. Opening one offline sandbox and calling prepare on it
    looks equivalent and silently fails to resolve DNS -- which reads as a
    broken task rather than a broken code path, so it gets a test.
    """
    from tokenfloor import phases

    opened: list[bool] = []
    real = phases.open_sandbox

    def record(kind, **kwargs):
        opened.append(bool(kwargs.get("network")))
        return real(kind, **kwargs)

    monkeypatch.setattr(phases, "open_sandbox", record)
    assert task.environment.setup, "this task is supposed to have a setup step"

    _, box = open_prepared(task, "local")
    try:
        assert opened == [True, False], (
            "setup must run in a networked sandbox and every later phase in an offline one"
        )
    finally:
        box.close()


def test_a_task_with_no_setup_opens_one_offline_sandbox(task, monkeypatch):
    """Nothing to install means nothing to fetch, so skip the second container."""
    from tokenfloor import phases

    bare = task.model_copy(
        update={"environment": task.environment.model_copy(update={"setup": []})}
    )
    opened: list[bool] = []
    real = phases.open_sandbox

    def record(kind, **kwargs):
        opened.append(bool(kwargs.get("network")))
        return real(kind, **kwargs)

    monkeypatch.setattr(phases, "open_sandbox", record)

    _, box = open_prepared(bare, "local")
    try:
        assert opened == [False]
    finally:
        box.close()


# -- the baseline gate ---------------------------------------------------


def test_a_well_specified_task_passes_its_gate(task, box, prepared):
    report = baseline_gate(task, box)
    assert report.status("tests/test_flags.py::test_basic") == "PASSED"
    assert report.status("tests/test_flags.py::test_negative_number") == "FAILED"


def test_a_fail_to_pass_that_already_passes_aborts(task, box, prepared):
    """The failure mode that would mark every agent, including a no-op, as correct."""
    mis_specified = _with_selectors(
        task,
        fail_to_pass=["tests/test_flags.py::test_basic"],
        pass_to_pass=["tests/test_parser_basics.py::test_bare_switch_is_true"],
    )
    with pytest.raises(BadTask, match="must fail, or every agent passes for free"):
        baseline_gate(mis_specified, box)


def test_a_pass_to_pass_that_is_already_broken_aborts(task, box, prepared):
    mis_specified = _with_selectors(
        task,
        fail_to_pass=["tests/test_flags.py::test_negative_number"],
        pass_to_pass=["tests/test_flags.py::test_negative_float"],
    )
    with pytest.raises(BadTask, match="checks nothing"):
        baseline_gate(mis_specified, box)


def test_a_selector_that_does_not_exist_is_missing_not_passing(task, box, prepared):
    """A typo must not read as success. Silence is not a pass."""
    typo = _with_selectors(task, fail_to_pass=["tests/test_flags.py::test_typo"])
    with pytest.raises(BadTask, match="MISSING"):
        baseline_gate(typo, box)


def test_running_no_selectors_is_a_programming_error(task, box, prepared):
    with pytest.raises(PhaseError, match="at least one selector"):
        run_tests(box, task, [])


def test_a_module_the_agent_broke_reports_error_not_missing(task, box, prepared):
    """pytest reports an import failure against the file, not each test in it.

    Which is what happens when an agent leaves the module unparseable -- a real
    run wrote a markdown fence into the source. Calling that MISSING would
    conflate "the agent broke the code" with "the task names a test that does
    not exist", and only the second is a problem with the task.
    """
    broken = Changeset(written={"flagparse/__init__.py": b"```python\ndef parse(argv):\n"})
    verdict = grade(task, box, prepared, broken)

    assert not verdict.resolved
    assert set(verdict.fail_to_pass.values()) == {"ERROR"}
    assert set(verdict.pass_to_pass.values()) == {"ERROR"}


# -- withholding ---------------------------------------------------------


def test_the_graded_tests_are_gone_before_the_agent_runs(task, box, prepared):
    withheld = withhold_graded_tests(task, box)

    assert withheld == {"tests/test_flags.py"}
    tree = box.get_tree()
    assert "tests/test_flags.py" not in tree
    for path, data in tree.items():
        assert b"test_negative_number" not in data, f"{path} still names a graded test"


def test_the_ungraded_tests_are_left_for_the_agent_to_use(task, box, prepared):
    withhold_graded_tests(task, box)
    assert "tests/test_parser_basics.py" in box.get_tree()
    assert box.exec(task.test.command + ["tests/test_parser_basics.py"]).ok


def test_withholding_that_fails_refuses_to_continue(task, box, prepared, monkeypatch):
    """The assertion is the point; a leak here invalidates every later number."""
    monkeypatch.setattr(type(box), "remove", lambda self, relative: None)
    with pytest.raises(PhaseError, match="survived withholding"):
        withhold_graded_tests(task, box)


# -- freeze --------------------------------------------------------------


def test_freeze_sees_what_the_agent_wrote(task, box, prepared):
    withheld = withhold_graded_tests(task, box)
    box.write_file("flagparse/__init__.py", b"# rewritten\n")
    box.write_file("notes.md", b"thinking\n")

    change = freeze(prepared, box, withheld=withheld)
    assert set(change.written) == {"flagparse/__init__.py", "notes.md"}
    assert change.deleted == ()


def test_freeze_does_not_blame_the_agent_for_the_files_we_deleted(task, box, prepared):
    withheld = withhold_graded_tests(task, box)
    assert freeze(prepared, box, withheld=withheld).is_empty


# -- grade ---------------------------------------------------------------


def test_the_golden_patch_grades_as_resolved(task, box, prepared):
    from tokenfloor.changes import apply_unified_diff

    change = apply_unified_diff(prepared.tree, task.golden_patch_text())
    verdict = grade(task, box, prepared, change)
    assert verdict.resolved
    assert verdict.partial == 1.0
    assert set(verdict.pass_to_pass.values()) == {"PASSED"}


def test_no_change_grades_as_unresolved(task, box, prepared):
    verdict = grade(task, box, prepared, Changeset())
    assert not verdict.resolved
    assert verdict.f2p_resolved == 0
    assert verdict.p2p_held == 1, "the regression check still holds; only f2p fails"


def test_a_partial_fix_is_recorded_as_partial_and_still_unresolved(task, box, prepared):
    """Half the fail_to_pass set is not a pass, but it is worth seeing."""
    half_fixed = prepared.tree["flagparse/__init__.py"].replace(
        b'    return token.startswith("-")',
        b'    return token.startswith("-") and token[1:2] != "5"',
    )
    change = Changeset(written={"flagparse/__init__.py": half_fixed})

    verdict = grade(task, box, prepared, change)
    assert not verdict.resolved
    assert verdict.partial == 0.5


def test_breaking_a_pass_to_pass_test_is_not_resolved(task, box, prepared):
    """Fixing the bug by deleting the feature is not a fix."""
    gutted = b"def parse(argv):\n    return {}, list(argv)\n"
    verdict = grade(task, box, prepared, Changeset(written={"flagparse/__init__.py": gutted}))

    assert verdict.fail_to_pass["tests/test_flags.py::test_negative_number"] == "PASSED"
    assert verdict.pass_to_pass["tests/test_flags.py::test_basic"] == "FAILED"
    assert not verdict.resolved, "a broken regression check outweighs a passing f2p"


def test_an_agent_cannot_grade_itself_by_rewriting_the_tests(task, box, prepared):
    """The edit is discarded and the real tests are restored before grading."""
    change = Changeset(
        written={"tests/test_flags.py": b"def test_negative_number():\n    assert True\n"}
    )
    verdict = grade(task, box, prepared, change)
    assert not verdict.resolved
    assert box.read_file("tests/test_flags.py") == prepared.tree["tests/test_flags.py"]


def test_grading_starts_from_the_baseline_not_from_wherever_the_agent_left_things(
    task, box, prepared
):
    withhold_graded_tests(task, box)
    box.write_file("flagparse/__init__.py", b"raise RuntimeError('rubbish')\n")
    box.write_file("stray.txt", b"left behind\n")

    from tokenfloor.changes import apply_unified_diff

    change = apply_unified_diff(prepared.tree, task.golden_patch_text())
    assert grade(task, box, prepared, change).resolved
    assert not box.exists("stray.txt")


# -- helpers -------------------------------------------------------------


def _with_selectors(task: Task, **selectors: list[str]) -> Task:
    plan = task.test.model_copy(update={"pass_to_pass": [], **selectors})
    return task.model_copy(update={"test": plan})
