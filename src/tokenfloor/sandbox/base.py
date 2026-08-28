"""What a sandbox has to be able to do, and what it must admit it cannot.

Two backends implement this: ``local``, a temporary directory driven by
subprocesses, and ``docker``, a container. They are not equally safe and the
interface says so out loud -- :attr:`Sandbox.isolation` is a sentence a human
reads, and :attr:`Sandbox.enforces_network_isolation` is a boolean the harness
checks before it claims a run was network-free. A backend that quietly
overstated its guarantees would produce results that look identical to real
ones, which is the worst possible failure here.

The unit of exchange is a *tree*: a mapping of repository-relative path to
bytes. Trees cross the boundary in both directions, so nothing in the phase
logic needs to know whether the files live in a container or a temp directory.
"""

from __future__ import annotations

import fnmatch
import os
from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

#: Never copied into a sandbox and never read back out. These are build
#: residue: carrying them across phases makes diffs unreadable and can smuggle
#: a stale ``.pyc`` of a file the agent has since changed.
IGNORED = (
    ".git",
    ".hg",
    ".svn",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    ".mypy_cache",
    ".venv",
    "venv",
    "node_modules",
    "*.pyc",
    "*.pyo",
    "*.egg-info",
)

MAX_TREE_BYTES = 256 * 1024 * 1024


class SandboxError(RuntimeError):
    """The sandbox could not do what it was asked."""


def is_ignored(relative: str, patterns: Sequence[str] = IGNORED) -> bool:
    """True if any path component matches an ignore pattern.

    Matching every component, not just the last, is what makes ``__pycache__``
    exclude the directory's contents rather than only itself.
    """
    parts = [part for part in relative.split("/") if part]
    return any(fnmatch.fnmatch(part, pattern) for part in parts for pattern in patterns)


def read_tree(root: str | os.PathLike[str], *, ignore: Sequence[str] = IGNORED) -> dict[str, bytes]:
    """Every non-ignored regular file under ``root``, keyed by relative path.

    Symlinks are followed for files and skipped for directories: a repository
    that symlinks a directory to somewhere outside itself would otherwise be
    copied into the sandbox wholesale.
    """
    root = Path(root)
    tree: dict[str, bytes] = {}
    total = 0
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root).as_posix()
        if is_ignored(relative, ignore):
            continue
        if not path.is_file():
            continue
        data = path.read_bytes()
        total += len(data)
        if total > MAX_TREE_BYTES:
            raise SandboxError(
                f"{root} exceeds {MAX_TREE_BYTES // (1024 * 1024)} MiB once read into "
                "memory; a task this large needs a streaming materialiser"
            )
        tree[relative] = data
    return tree


def write_tree(root: str | os.PathLike[str], tree: Mapping[str, bytes]) -> None:
    """Write ``tree`` under ``root``, creating parents as needed."""
    root = Path(root)
    for relative, data in tree.items():
        target = safe_join(root, relative)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)


def safe_join(root: Path, relative: str) -> Path:
    """``root / relative``, refusing anything that escapes ``root``.

    The agent chooses these paths. ``../../etc/passwd`` is exactly the sort of
    thing a confused model writes, and on the ``local`` backend it would land
    on the real filesystem.
    """
    if os.path.isabs(relative) or relative.startswith("/"):
        raise SandboxError(f"{relative!r} must be relative to the working directory")
    target = (root / relative).resolve()
    root = root.resolve()
    if target != root and root not in target.parents:
        raise SandboxError(f"{relative!r} escapes the working directory")
    return target


@dataclass(frozen=True)
class ExecResult:
    """The outcome of one command. Never just an exit code.

    ``stdout`` and ``stderr`` are what the agent reads and what the grader
    parses, so both are captured whole rather than interleaved -- a test runner
    writing progress to stderr must not corrupt the report on stdout.
    """

    argv: tuple[str, ...]
    exit_code: int
    stdout: str
    stderr: str
    duration_s: float
    timed_out: bool = False

    @property
    def ok(self) -> bool:
        return self.exit_code == 0 and not self.timed_out

    @property
    def output(self) -> str:
        return self.stdout if not self.stderr else f"{self.stdout}\n{self.stderr}"

    def tail(self, lines: int = 40) -> str:
        """The last few lines, for showing an agent what went wrong."""
        return "\n".join(self.output.strip().splitlines()[-lines:])


class Sandbox(ABC):
    """A place to put a repository and run commands against it."""

    #: Selector used in configuration and recorded in every result.
    kind: ClassVar[str] = ""
    #: Plain-language statement of the boundary. Shown to the user and stored
    #: in the result, so a number can never be read without its caveat.
    isolation: ClassVar[str] = ""
    #: True only if :meth:`exec` genuinely cannot reach the network.
    enforces_network_isolation: ClassVar[bool] = False

    def __enter__(self) -> Sandbox:
        self.open()
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # -- lifecycle -------------------------------------------------------

    @abstractmethod
    def open(self) -> None:
        """Make the sandbox ready to receive a tree."""

    @abstractmethod
    def close(self) -> None:
        """Release everything. Must be safe to call twice."""

    # -- files -----------------------------------------------------------

    @abstractmethod
    def put_tree(self, tree: Mapping[str, bytes]) -> None:
        """Replace the working tree with ``tree``."""

    @abstractmethod
    def get_tree(self, *, ignore: Sequence[str] = IGNORED) -> dict[str, bytes]:
        """Read the working tree back out."""

    @abstractmethod
    def read_file(self, relative: str) -> bytes:
        ...

    @abstractmethod
    def write_file(self, relative: str, data: bytes) -> None:
        ...

    @abstractmethod
    def remove(self, relative: str) -> None:
        """Delete a file. Missing is not an error -- the outcome is the same."""

    @abstractmethod
    def list_files(self, subdir: str = "") -> list[str]:
        ...

    # -- execution -------------------------------------------------------

    @abstractmethod
    def exec(
        self,
        argv: Sequence[str],
        *,
        timeout: float = 300.0,
        env: Mapping[str, str] | None = None,
        cwd: str | None = None,
    ) -> ExecResult:
        """Run a command in the working directory."""

    def commit(self) -> str | None:
        """Freeze whatever setup installed *outside* the working tree.

        Returns a backend-specific handle (a committed image id, for docker) or
        ``None`` when the backend has no such notion -- a host directory's
        installed packages are already on the host and go nowhere.
        """
        return None

    # -- convenience -----------------------------------------------------

    def exists(self, relative: str) -> bool:
        try:
            self.read_file(relative)
        except SandboxError:
            return False
        return True

    def remove_all(self, relatives: Iterable[str]) -> None:
        for relative in relatives:
            self.remove(relative)

    def describe(self) -> dict[str, object]:
        """What goes into the result record about this sandbox."""
        return {
            "kind": self.kind,
            "isolation": self.isolation,
            "network_isolated": self.enforces_network_isolation,
        }
