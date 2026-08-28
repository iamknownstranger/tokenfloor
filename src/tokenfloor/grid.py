"""Turning a handful of axes into a matrix of jobs, and refusing to truncate it.

GitHub caps a workflow run at 256 jobs. A generator that silently produced 400
and let the platform drop the rest would give a report with a hole in it that
nothing in the output would reveal -- so exceeding the cap is an error that
names the product and what to cut, and never a quiet trim.

Cell names are derived from the axis values rather than from an index, so the
same configuration keeps the same name between sweeps and two result files can
be compared without consulting the grid that produced them.
"""

from __future__ import annotations

import itertools
import json
import re
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from .spec import Task, Tier

#: GitHub Actions runs at most 256 jobs from one matrix.
MATRIX_LIMIT = 256

UNSAFE = re.compile(r"[^A-Za-z0-9]+")


class GridError(ValueError):
    """The grid is malformed, or too large to run."""


class Base(BaseModel):
    """One error type for a malformed grid, as in :mod:`tokenfloor.spec`.

    Pydantic wraps a validator's exception in its own ``ValidationError``, so
    direct construction is unwrapped back to :class:`GridError` here; a caller
    should not have to catch two things to mean "this grid is wrong".
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    def __init__(self, **data: Any) -> None:
        try:
            super().__init__(**data)
        except ValidationError as exc:
            raise GridError(str(exc)) from exc


class Config(Base):
    """One point in the axis space: a named set of agent settings."""

    name: str
    values: dict[str, Any] = Field(default_factory=dict)

    def get(self, key: str, default: Any = None) -> Any:
        return self.values.get(key, default)


class Cell(Base):
    """One (task, configuration) pair: one job, one result file."""

    task_id: str
    tier: int
    config_name: str
    values: dict[str, Any] = Field(default_factory=dict)

    @property
    def cell_id(self) -> str:
        return f"{self.task_id}__{self.config_name}"

    def to_matrix_entry(self) -> dict[str, Any]:
        """One entry of a GitHub Actions ``matrix.include`` list.

        The axis values are flattened into the entry as well as carried whole
        in ``values``: the flat keys make a job's name readable in the Actions
        UI, and the whole mapping is what the runner actually consumes.
        """
        return {
            "task": self.task_id,
            "tier": self.tier,
            "config": self.config_name,
            "values": json.dumps(self.values, sort_keys=True),
            **{key: value for key, value in self.values.items() if _is_scalar(value)},
        }


class Grid(Base):
    name: str = "default"
    axes: dict[str, list[Any]] = Field(default_factory=dict)
    #: Axis settings applied to every cell and never varied. Useful for the
    #: things that must be held constant for a comparison to mean anything.
    fixed: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _axes_are_populated(self) -> Grid:
        if not self.axes:
            raise GridError("a grid needs at least one axis")
        empty = sorted(name for name, values in self.axes.items() if not values)
        if empty:
            raise GridError(f"axes with no values produce no cells at all: {empty}")
        overlap = set(self.axes) & set(self.fixed)
        if overlap:
            raise GridError(
                f"{sorted(overlap)} appear in both axes and fixed; a setting cannot be "
                "varied and held constant at once"
            )
        return self

    @classmethod
    def load(cls, path: str | Path) -> Grid:
        path = Path(path)
        if not path.exists():
            raise GridError(f"no grid at {path}")
        data = yaml.safe_load(path.read_text())
        if not isinstance(data, dict):
            raise GridError("a grid must be a YAML mapping")
        try:
            return cls.model_validate(data)
        except GridError:
            raise
        except Exception as exc:
            raise GridError(str(exc)) from exc

    # -- expansion -------------------------------------------------------

    @property
    def size(self) -> int:
        """How many configurations, before tasks multiply it."""
        total = 1
        for values in self.axes.values():
            total *= len(values)
        return total

    def configs(self) -> list[Config]:
        names = sorted(self.axes)
        configs: list[Config] = []
        seen: dict[str, dict[str, Any]] = {}

        for combination in itertools.product(*(self.axes[name] for name in names)):
            values = {**self.fixed, **dict(zip(names, combination, strict=True))}
            name = config_name(dict(zip(names, combination, strict=True)))
            if name in seen:
                raise GridError(
                    f"two configurations both name themselves {name!r}: {seen[name]} and "
                    f"{values}. Axis values must stay distinguishable once slugified."
                )
            seen[name] = values
            configs.append(Config(name=name, values=values))
        return configs

    def expand(self, tasks: list[Task], *, limit: int = MATRIX_LIMIT) -> list[Cell]:
        """Every (task, configuration) pair, or an error explaining the overrun."""
        configs = self.configs()
        total = len(tasks) * len(configs)
        if total > limit:
            raise GridError(
                f"{len(tasks)} tasks x {len(configs)} configurations = {total} cells, "
                f"over the {limit}-job matrix limit. Drop an axis value, split the "
                "sweep by tier, or run it as more than one workflow -- silently "
                "truncating would leave a hole in the report that nothing shows."
            )
        return [
            Cell(
                task_id=task.id,
                tier=int(task.tier),
                config_name=config.name,
                values=config.values,
            )
            for task in tasks
            for config in configs
        ]

    def matrix(self, tasks: list[Task], *, limit: int = MATRIX_LIMIT) -> dict[str, Any]:
        """The JSON a workflow feeds to ``strategy.matrix``."""
        return {"include": [cell.to_matrix_entry() for cell in self.expand(tasks, limit=limit)]}


def config_name(values: dict[str, Any]) -> str:
    """A short, stable, filesystem-safe name for a set of axis values.

    Derived from the values rather than from an index, so a configuration keeps
    its name between sweeps and two result sets can be compared without the
    grid file that produced them. Keys are abbreviated to their initials
    because these names appear in the Actions job list, where a sixty-character
    label is unreadable -- the full mapping travels in the result either way.
    """
    parts = [f"{_initials(key)}{_slug(values[key])}" for key in sorted(values)]
    return "-".join(parts) or "default"


def _initials(key: str) -> str:
    """``max_steps`` -> ``ms``, ``model`` -> ``m``."""
    return "".join(word[0] for word in key.split("_") if word)


def _slug(value: Any) -> str:
    return UNSAFE.sub("", str(value))


def _is_scalar(value: Any) -> bool:
    return isinstance(value, str | int | float | bool)


def select_tasks(tasks: list[Task], tier: Tier | None) -> list[Task]:
    if tier is None:
        return tasks
    return [task for task in tasks if task.tier is tier]
