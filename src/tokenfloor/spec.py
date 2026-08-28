"""The task specification.

A task is a repository at a commit, a problem statement, and two sets of test
selectors borrowed from the SWE-bench vocabulary:

``fail_to_pass``
    Tests that must FAIL on the untouched repository and PASS once the problem
    is solved. These are the evidence that anything happened at all.

``pass_to_pass``
    Tests that must PASS before and after. These are the evidence that nothing
    was broken on the way.

A run is *resolved* only when every selector in both sets passes after the
agent's patch. Partial credit is recorded but is not a pass.

The schema is ours; the two field names are the benchmark's own public
vocabulary, which is why they are spelled the way the dataset spells them.
"""

from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    ValidationError,
    field_validator,
    model_validator,
)


class SpecError(ValueError):
    """A task specification is malformed or self-contradictory."""


class Tier(int, Enum):
    """How hard the task is, which is also how much to trust a zero.

    A small local model resolving nothing at tier 3 is expected and says
    nothing about the configuration; resolving nothing at tier 1 says a great
    deal. Reporting is always per-tier for this reason.
    """

    SYNTHETIC = 1
    EASY_REAL = 2
    BENCHMARK = 3


class Base(BaseModel):
    """Every schema node, with one error type presented to callers.

    ``extra="forbid"`` because a typo that is silently dropped is a task that
    does not do what it says it does. Pydantic wraps a validator's exception in
    its own ``ValidationError``, so direct construction is unwrapped back to
    :class:`SpecError` here -- callers should never have to catch two things to
    mean "this task is malformed".
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    def __init__(self, **data: Any) -> None:
        try:
            super().__init__(**data)
        except ValidationError as exc:
            raise SpecError(str(exc)) from exc


class LocalSource(Base):
    """A repository committed alongside the task, for tier 1."""

    kind: Literal["local"] = "local"
    path: str


class GitSource(Base):
    """A public repository at an exact commit."""

    kind: Literal["git"] = "git"
    repo: str
    commit: str

    @field_validator("commit")
    @classmethod
    def _full_sha(cls, v: str) -> str:
        # A short sha is ambiguous and silently drifts when the remote gains
        # objects; reproducibility is the whole point of pinning.
        if len(v) < 40:
            raise SpecError(f"commit {v!r} must be a full 40-character sha")
        return v


class BenchmarkSource(Base):
    """An instance resolved from a published benchmark dataset at run time.

    Nothing from the dataset is vendored here: the repositories are copyleft
    and the dataset is the authority on its own contents.
    """

    kind: Literal["swebench_pro"] = "swebench_pro"
    instance_id: str
    dataset: str = "ScaleAI/SWE-bench_Pro"
    split: str = "test"


Source = LocalSource | GitSource | BenchmarkSource


class Environment(Base):
    #: Used by the docker backend; ignored by the local one, which cannot
    #: honour it and says so rather than pretending.
    image: str = "python:3.11-slim"
    #: Commands run once after the repository is materialised.
    setup: list[str] = Field(default_factory=list)
    workdir: str = "/work"


class TestPlan(Base):
    #: Named like the benchmark field it grades, which starts with "Test" --
    #: pytest would otherwise try to collect it as a test class.
    __test__ = False

    runner: Literal["pytest"] = "pytest"
    #: The base command; selectors are appended to it.
    command: list[str] = Field(default_factory=lambda: ["python", "-m", "pytest", "-q"])
    fail_to_pass: list[str] = Field(default_factory=list)
    pass_to_pass: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _needs_evidence(self) -> TestPlan:
        if not self.fail_to_pass:
            raise SpecError(
                "a task needs at least one fail_to_pass selector; without one there "
                "is no evidence the agent changed anything that mattered"
            )
        overlap = set(self.fail_to_pass) & set(self.pass_to_pass)
        if overlap:
            raise SpecError(
                f"selectors cannot be in both sets: {sorted(overlap)}. A test cannot "
                "be required to fail and pass on the same baseline."
            )
        return self

    @property
    def selectors(self) -> list[str]:
        return [*self.fail_to_pass, *self.pass_to_pass]

    @property
    def selector_files(self) -> set[str]:
        """Files that contain graded tests, so they can be withheld.

        A pytest node id is ``path/to/test.py::test_name[param]``; everything
        before the first ``::`` is the file. These paths are what gets removed
        from the working tree before the agent ever sees it.
        """
        return {s.split("::", 1)[0] for s in self.selectors}


class Task(Base):
    id: str
    tier: Tier
    problem_statement: str
    source: Source = Field(discriminator="kind")
    environment: Environment = Field(default_factory=Environment)
    test: TestPlan
    #: A known-good patch, inline. Used to check the task is solvable at all,
    #: and as the stub solver's answer. Never shown to an agent.
    golden_patch: str | None = None
    #: The same thing, in a file beside the task. Preferred for hand-written
    #: tasks: a unified diff carries significant trailing whitespace, and a
    #: YAML block scalar is a poor place to keep it.
    golden_patch_file: str | None = None
    title: str = ""

    #: Where this task was loaded from. Relative paths in the task resolve
    #: against it, so a task file can be moved with its fixtures.
    _base_dir: Path = PrivateAttr(default=Path("."))

    @field_validator("id")
    @classmethod
    def _slug(cls, v: str) -> str:
        if not v or not all(c.isalnum() or c in "-_" for c in v):
            raise SpecError(f"task id {v!r} must be alphanumeric with - or _")
        return v

    @model_validator(mode="after")
    def _one_golden_patch(self) -> Task:
        if self.golden_patch is not None and self.golden_patch_file is not None:
            raise SpecError(
                "set golden_patch or golden_patch_file, not both; two answers to the "
                "same question is one too many"
            )
        return self

    # -- loading ---------------------------------------------------------

    @classmethod
    def from_yaml(cls, text: str, *, base_dir: Path | None = None) -> Task:
        data = yaml.safe_load(text)
        if not isinstance(data, dict):
            raise SpecError("a task must be a YAML mapping")
        try:
            task = cls.model_validate(data)
        except SpecError:
            raise
        except Exception as exc:
            raise SpecError(str(exc)) from exc
        if base_dir is not None:
            task._base_dir = base_dir
        return task

    @classmethod
    def load(cls, path: str | Path) -> Task:
        path = Path(path)
        if not path.exists():
            raise SpecError(f"no task at {path}")
        return cls.from_yaml(path.read_text(), base_dir=path.parent)

    # -- resolution ------------------------------------------------------

    @property
    def base_dir(self) -> Path:
        return self._base_dir

    def resolve(self, relative: str) -> Path:
        """A path written in the task file, as an absolute path."""
        return (self._base_dir / relative).resolve()

    @property
    def source_path(self) -> Path:
        """The local fixture directory, for a ``local`` source."""
        if not isinstance(self.source, LocalSource):
            raise SpecError(f"task {self.id} has no local source to resolve")
        path = self.resolve(self.source.path)
        if not path.is_dir():
            raise SpecError(f"task {self.id} points at {path}, which is not a directory")
        return path

    def golden_patch_text(self) -> str | None:
        """The known-good diff, from wherever this task keeps it."""
        if self.golden_patch is not None:
            return self.golden_patch
        if self.golden_patch_file is None:
            return None
        path = self.resolve(self.golden_patch_file)
        if not path.is_file():
            raise SpecError(f"task {self.id} names a golden patch at {path}, which is missing")
        return path.read_text()

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


def load_all(root: str | Path, tier: Tier | None = None) -> list[Task]:
    """Every task under ``root``, optionally filtered to one tier."""
    seen: dict[str, Path] = {}
    tasks: list[Task] = []
    for path in sorted(Path(root).rglob("*.yaml")):
        task = Task.load(path)
        if task.id in seen:
            raise SpecError(
                f"duplicate task id {task.id!r}: {path} and {seen[task.id]}. Ids name "
                "result rows, so two tasks sharing one would silently merge."
            )
        seen[task.id] = path
        tasks.append(task)
    if tier is not None:
        tasks = [t for t in tasks if t.tier is tier]
    return tasks
