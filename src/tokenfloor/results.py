"""The result schema. Tokens are a field, not a log line.

The premise of this project is that the token cost of an agent configuration is
knowable. That only holds if the cost is recorded as structured data at the
moment it is observed. Anything scraped back out of logs afterwards is an
estimate, and an estimate cannot be optimised against.

So :class:`Usage` is carried by every model call, summed into
:class:`AgentOutcome`, and written into :class:`CellResult` next to the grade.
The three of them are the whole contract between the runner and the analysis.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

#: Why the agent stopped. ``finished`` means it said so itself; the rest mean
#: something took the decision away from it. An "efficient" configuration that
#: is really just quitting early shows up here and nowhere else.
StopReason = Literal["finished", "step_budget", "timeout", "error", "no_edits"]

#: How a cell ended. ``graded`` is the only one that carries a verdict;
#: ``bad_task`` means the task specification failed its own baseline gate and
#: nothing was graded, which is a harness problem rather than an agent result.
CellStatus = Literal["graded", "agent_error", "bad_task", "harness_error"]


class Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Usage(Model):
    """Tokens, as reported by the inference server rather than estimated."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    calls: int = 0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def __add__(self, other: Usage) -> Usage:
        return Usage(
            prompt_tokens=self.prompt_tokens + other.prompt_tokens,
            completion_tokens=self.completion_tokens + other.completion_tokens,
            calls=self.calls + other.calls,
        )

    def to_dict(self) -> dict[str, int]:
        return {**self.model_dump(), "total_tokens": self.total_tokens}


class AgentOutcome(Model):
    """What the agent did, independent of whether it was right."""

    steps: int = 0
    stop_reason: StopReason = "error"
    usage: Usage = Field(default_factory=Usage)
    duration_s: float = 0.0
    tool_calls: dict[str, int] = Field(default_factory=dict)
    #: Present when ``stop_reason`` is ``error``; the agent's own explanation
    #: when it finished, if it gave one.
    note: str | None = None


class Grade(Model):
    """The verdict, with the per-selector detail that produced it."""

    resolved: bool
    fail_to_pass: dict[str, str] = Field(default_factory=dict)
    pass_to_pass: dict[str, str] = Field(default_factory=dict)
    duration_s: float = 0.0
    #: Kept short on purpose: enough to see why, not enough to bloat artifacts.
    tail: str = ""

    @property
    def f2p_resolved(self) -> int:
        return sum(1 for status in self.fail_to_pass.values() if status == "PASSED")

    @property
    def p2p_held(self) -> int:
        return sum(1 for status in self.pass_to_pass.values() if status == "PASSED")

    @property
    def partial(self) -> float:
        """Fraction of fail_to_pass selectors passing. Never a substitute for
        :attr:`resolved`, but it distinguishes "close" from "nowhere near"."""
        if not self.fail_to_pass:
            return 0.0
        return round(self.f2p_resolved / len(self.fail_to_pass), 4)


class CellResult(Model):
    """One (task, configuration) pair: the unit the sweep parallelises over."""

    task_id: str
    tier: int
    config_name: str
    #: The axis values that define this cell, verbatim, so a row can be
    #: re-run without consulting the grid file it came from.
    config: dict[str, Any] = Field(default_factory=dict)
    status: CellStatus = "harness_error"
    agent: AgentOutcome = Field(default_factory=AgentOutcome)
    grade: Grade | None = None
    #: Recorded so a number is never read without knowing what contained it.
    sandbox: dict[str, Any] = Field(default_factory=dict)
    diff: str = ""
    error: str | None = None
    started_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    duration_s: float = 0.0

    @property
    def resolved(self) -> bool:
        return bool(self.grade and self.grade.resolved)

    @property
    def total_tokens(self) -> int:
        return self.agent.usage.total_tokens

    @property
    def cell_id(self) -> str:
        return f"{self.task_id}__{self.config_name}"

    def write(self, directory: str | Path) -> Path:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{self.cell_id}.json"
        path.write_text(json.dumps(self.model_dump(mode="json"), indent=2, sort_keys=True))
        return path

    @classmethod
    def read(cls, path: str | Path) -> CellResult:
        return cls.model_validate(json.loads(Path(path).read_text()))


def load_results(directory: str | Path) -> list[CellResult]:
    """Every result JSON under ``directory``, in a stable order.

    Duplicates are not an error: a re-run of one cell should replace the older
    row rather than double-count it, so the last file wins per ``cell_id``.
    """
    by_cell: dict[str, CellResult] = {}
    for path in sorted(Path(directory).rglob("*.json")):
        result = CellResult.read(path)
        by_cell[result.cell_id] = result
    return [by_cell[key] for key in sorted(by_cell)]
