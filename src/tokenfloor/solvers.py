"""Solvers that involve no model, so grading can be proven before inference is.

If the grading pipeline is wrong, every number the sweep produces is wrong, and
a model in the loop makes that impossible to see -- a zero could be a weak
model or a broken grader. These two solvers remove the ambiguity:

``golden``
    Applies the task's own known-good patch. Grading must return
    ``resolved: true``. If it does not, the task or the harness is broken.

``noop``
    Changes nothing. Grading must return ``resolved: false``. If it does not,
    the ``fail_to_pass`` selectors are not measuring anything.

Between them they pin both ends of the truth table without a single token.
"""

from __future__ import annotations

import time
from typing import Protocol

from .changes import apply_unified_diff
from .results import AgentOutcome, Usage
from .sandbox.base import Sandbox
from .spec import SpecError, Task


class Solver(Protocol):
    """Anything that can attempt a task by editing the sandbox in place.

    A solver writes into the sandbox and reports what it spent. It is never
    asked what it changed: that is read back off the tree in the freeze phase,
    so a solver cannot flatter itself by under-reporting.
    """

    name: str

    def solve(self, sandbox: Sandbox, task: Task) -> AgentOutcome: ...


class GoldenSolver:
    """Applies the task's known-good patch. The upper bound on any agent."""

    name = "golden"

    def solve(self, sandbox: Sandbox, task: Task) -> AgentOutcome:
        started = time.monotonic()
        patch = task.golden_patch_text()
        if not patch:
            raise SpecError(
                f"task {task.id} has no golden patch, so the golden solver has "
                "nothing to apply"
            )
        before = sandbox.get_tree()
        changeset = apply_unified_diff(before, patch)
        for path, data in changeset.written.items():
            sandbox.write_file(path, data)
        sandbox.remove_all(changeset.deleted)

        return AgentOutcome(
            steps=1,
            stop_reason="finished",
            usage=Usage(),
            duration_s=round(time.monotonic() - started, 3),
            tool_calls={"apply_patch": 1},
            note=f"applied the golden patch to {len(changeset.files)} file(s)",
        )


class NoopSolver:
    """Changes nothing, on purpose. The lower bound."""

    name = "noop"

    def solve(self, sandbox: Sandbox, task: Task) -> AgentOutcome:
        return AgentOutcome(
            steps=0,
            stop_reason="no_edits",
            usage=Usage(),
            duration_s=0.0,
            note="made no changes",
        )
