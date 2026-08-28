"""One cell: a task, a solver, and a result row.

This is the whole sweep in miniature. The GitHub Actions matrix runs one of
these per job, writes the JSON it returns, and the analysis reads nothing else.
Everything that a result needs to be interpretable later -- which sandbox, what
it does and does not isolate, which configuration, how many tokens -- is
captured here, at the only moment it is known for certain.
"""

from __future__ import annotations

import time
from typing import Any

from .phases import (
    BadTask,
    PhaseError,
    baseline_gate,
    freeze,
    grade,
    open_prepared,
    withhold_graded_tests,
)
from .results import CellResult
from .sandbox import Sandbox, SandboxError
from .solvers import Solver
from .spec import Task

MAX_DIFF_CHARS = 20_000


def run_cell(
    task: Task,
    solver: Solver,
    *,
    sandbox_kind: str = "local",
    config_name: str | None = None,
    config: dict[str, Any] | None = None,
    test_timeout: float = 900.0,
) -> CellResult:
    """Run every phase for one (task, configuration) pair.

    Never raises for an ordinary failure. A broken task, a crashed agent and a
    harness bug are all *results* -- half the value of a sweep is knowing which
    configurations fail and how -- so each is recorded with a distinct status
    and the run continues.
    """
    started = time.monotonic()
    result = CellResult(
        task_id=task.id,
        tier=int(task.tier),
        config_name=config_name or solver.name,
        config=dict(config or {}),
    )

    sandbox: Sandbox | None = None
    try:
        prepared, sandbox = open_prepared(task, sandbox_kind, timeout=test_timeout)
        result.sandbox = sandbox.describe()

        baseline_gate(task, sandbox, timeout=test_timeout)
        withheld = withhold_graded_tests(task, sandbox)

        try:
            result.agent = solver.solve(sandbox, task)
        except Exception as exc:  # noqa: BLE001 - an agent crash is data
            result.status = "agent_error"
            result.error = f"{type(exc).__name__}: {exc}"
            result.agent.stop_reason = "error"
            result.agent.note = result.error

        changeset = freeze(prepared, sandbox, withheld=withheld)
        result.diff = changeset.unified_diff(prepared.tree)[:MAX_DIFF_CHARS]

        # Even after a crash: an agent that edited three files and then fell
        # over may well have solved the task, and a run that throws the work
        # away cannot tell us that.
        result.grade = grade(task, sandbox, prepared, changeset, timeout=test_timeout)
        if result.status != "agent_error":
            # An agent that stopped on an error is not a configuration that
            # failed to solve the task -- it is a run that did not happen. The
            # distinction matters most when it is systematic: an unreachable
            # inference server would otherwise fill the report with real-looking
            # zeros for every configuration in the sweep.
            result.status = "agent_error" if result.agent.stop_reason == "error" else "graded"
            if result.status == "agent_error" and not result.error:
                result.error = result.agent.note

    except BadTask as exc:
        result.status = "bad_task"
        result.error = str(exc)
    except (PhaseError, SandboxError, OSError) as exc:
        result.status = "harness_error"
        result.error = f"{type(exc).__name__}: {exc}"
    finally:
        if sandbox is not None:
            sandbox.close()
        result.duration_s = round(time.monotonic() - started, 3)

    return result
