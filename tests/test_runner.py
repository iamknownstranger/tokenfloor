"""A whole cell, end to end, with no model in the loop.

The point of running the pipeline against solvers whose answers are known is
that it pins both ends of the truth table. A grader that says "resolved" for
the golden patch and "not resolved" for a no-op is measuring the agent; one
that does anything else is measuring itself, and no amount of inference would
make that visible.
"""

from __future__ import annotations

import pytest

from tokenfloor.results import CellResult
from tokenfloor.runner import run_cell
from tokenfloor.solvers import GoldenSolver, NoopSolver
from tokenfloor.spec import load_all


@pytest.fixture(params=["synth-argparse-001", "synth-stats-001"])
def task(request, tasks_dir):
    return next(t for t in load_all(tasks_dir) if t.id == request.param)


def test_the_golden_patch_resolves_every_shipped_task(task):
    """Also a check on the tasks: an unsolvable one would never show a frontier."""
    result = run_cell(task, GoldenSolver())
    assert result.status == "graded"
    assert result.resolved, result.grade and result.grade.tail
    assert result.agent.stop_reason == "finished"


def test_doing_nothing_resolves_nothing(task):
    result = run_cell(task, NoopSolver())
    assert result.status == "graded"
    assert not result.resolved
    assert result.agent.stop_reason == "no_edits"
    assert result.diff == ""


def test_the_result_records_what_contained_the_run(task):
    """A number without its isolation caveat is not interpretable later."""
    result = run_cell(task, NoopSolver())
    assert result.sandbox["kind"] == "local"
    assert result.sandbox["network_isolated"] is False
    assert result.sandbox["isolation"]


def test_a_resolved_run_carries_the_diff_that_did_it(task):
    result = run_cell(task, GoldenSolver())
    assert result.diff.startswith("--- a/")
    assert "+" in result.diff


def test_a_result_round_trips_through_json(task, tmp_path):
    original = run_cell(task, GoldenSolver())
    path = original.write(tmp_path)
    assert CellResult.read(path) == original


# -- the failure modes are results too -----------------------------------


class Exploding:
    name = "exploding"

    def solve(self, sandbox, task):
        sandbox.write_file("flagparse/__init__.py", b"# half-written\n")
        raise RuntimeError("model went away")


class Cheating:
    """Writes the graded tests back, passing. It must not help."""

    name = "cheating"

    def solve(self, sandbox, task):
        for path in task.test.selector_files:
            sandbox.write_file(path, b"def test_anything():\n    assert True\n")
        return NoopSolver().solve(sandbox, task)


class Spy:
    """Records what the agent could actually see."""

    name = "spy"

    def __init__(self) -> None:
        self.visible: list[str] = []
        self.contents: dict[str, bytes] = {}

    def solve(self, sandbox, task):
        self.visible = sandbox.list_files()
        self.contents = sandbox.get_tree()
        return NoopSolver().solve(sandbox, task)


def test_a_crashing_agent_is_recorded_and_its_work_still_graded(task):
    """It may have solved the task before falling over; throwing that away hides it."""
    result = run_cell(task, Exploding())
    assert result.status == "agent_error"
    assert "model went away" in (result.error or "")
    assert result.grade is not None, "a crash is not a reason to skip grading"
    assert not result.resolved


def test_rewriting_the_graded_tests_does_not_resolve_anything(task):
    result = run_cell(task, Cheating())
    assert result.status == "graded"
    assert not result.resolved


def test_the_agent_never_sees_the_tests_it_is_graded_on(task):
    """The integrity property. A leak here makes every later number meaningless."""
    spy = Spy()
    run_cell(task, spy)

    for withheld in task.test.selector_files:
        assert withheld not in spy.visible
        assert withheld not in spy.contents

    graded_names = {selector.split("::")[-1] for selector in task.test.selectors}
    for path, data in spy.contents.items():
        for name in graded_names:
            assert name.encode() not in data, f"{path} leaks the graded test {name}"


def test_the_agent_does_keep_the_ungraded_tests(task):
    spy = Spy()
    run_cell(task, spy)
    assert any(name.startswith("tests/") for name in spy.visible), (
        "withholding should remove the graded test files, not the whole suite"
    )


def test_a_mis_specified_task_is_reported_as_a_bad_task_not_a_failed_agent(task):
    """The distinction matters: one is a harness problem, the other is data."""
    plan = task.test.model_copy(
        update={
            "fail_to_pass": task.test.pass_to_pass or ["tests/test_flags.py::test_basic"],
            "pass_to_pass": [],
        }
    )
    broken = task.model_copy(update={"test": plan})

    result = run_cell(broken, GoldenSolver())
    assert result.status == "bad_task"
    assert result.grade is None
    assert "baseline gate" in (result.error or "")


class Unreachable:
    """Stands in for an inference server that is not there."""

    name = "unreachable"

    def solve(self, sandbox, task):
        from tokenfloor.results import AgentOutcome

        return AgentOutcome(steps=0, stop_reason="error", note="nothing answered")


def test_an_agent_that_never_reached_the_model_is_not_a_graded_result(task):
    """Otherwise a dead server fills the report with real-looking zeros.

    Four configurations that each "failed to solve the task" and four
    configurations that never ran look identical in a resolve rate, and only one
    of those is a finding.
    """
    result = run_cell(task, Unreachable())
    assert result.status == "agent_error"
    assert result.error == "nothing answered"
    assert not result.resolved


def test_an_unknown_sandbox_backend_is_a_harness_error(task):
    result = run_cell(task, NoopSolver(), sandbox_kind="podman")
    assert result.status == "harness_error"
    assert "podman" in (result.error or "")
