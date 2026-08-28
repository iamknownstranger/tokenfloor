"""What the agent did, as data rather than as a diff.

A unified diff is the right thing to *show* a human and the wrong thing to
carry between phases. Applying one requires a patch tool inside the
environment, tolerates fuzz, and fails in ways that are hard to distinguish
from "the agent produced nothing". So the authoritative record of an agent's
work is a :class:`Changeset` -- the exact bytes of every file it touched --
which replays deterministically into a fresh sandbox with no tooling at all.

The diff is still produced, because a result nobody can read is a result
nobody will trust. It is derived from the changeset, never the other way round.
"""

from __future__ import annotations

import difflib
import shutil
import subprocess
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from .sandbox.base import IGNORED, read_tree, write_tree

Tree = Mapping[str, bytes]


class PatchError(RuntimeError):
    """A unified diff would not apply."""


@dataclass(frozen=True)
class Changeset:
    """Files created or modified, and files deleted."""

    written: dict[str, bytes] = field(default_factory=dict)
    deleted: tuple[str, ...] = ()

    @classmethod
    def between(cls, before: Tree, after: Tree) -> Changeset:
        written = {
            path: data
            for path, data in after.items()
            if path not in before or before[path] != data
        }
        deleted = tuple(sorted(set(before) - set(after)))
        return cls(written=written, deleted=deleted)

    @property
    def is_empty(self) -> bool:
        return not self.written and not self.deleted

    @property
    def files(self) -> list[str]:
        return sorted({*self.written, *self.deleted})

    def apply(self, tree: Tree) -> dict[str, bytes]:
        """``tree`` with this changeset replayed onto it."""
        result = dict(tree)
        for path in self.deleted:
            result.pop(path, None)
        result.update(self.written)
        return result

    def without(self, paths: set[str]) -> Changeset:
        """The same changeset with some paths dropped.

        Used to discard edits to graded test files. An agent that rewrites the
        tests it is measured against has not solved anything, and the honest
        response is to grade the source change on the real tests rather than to
        fail the run outright.
        """
        return Changeset(
            written={p: d for p, d in self.written.items() if p not in paths},
            deleted=tuple(p for p in self.deleted if p not in paths),
        )

    def unified_diff(self, before: Tree, *, context: int = 3) -> str:
        """A readable diff of this changeset against ``before``."""
        chunks: list[str] = []
        for path in self.files:
            old = before.get(path, b"")
            new = self.written.get(path, b"")
            if _is_binary(old) or _is_binary(new):
                chunks.append(f"--- a/{path}\n+++ b/{path}\nBinary files differ\n")
                continue
            lines = difflib.unified_diff(
                old.decode("utf-8", "replace").splitlines(keepends=True),
                new.decode("utf-8", "replace").splitlines(keepends=True),
                fromfile=f"a/{path}",
                tofile=f"b/{path}" if path not in self.deleted else "/dev/null",
                n=context,
            )
            chunks.append("".join(lines))
        return "".join(chunks)

    def stats(self) -> dict[str, int]:
        return {
            "files_changed": len(self.files),
            "files_written": len(self.written),
            "files_deleted": len(self.deleted),
            "bytes_written": sum(len(d) for d in self.written.values()),
        }


def _is_binary(data: bytes) -> bool:
    return b"\x00" in data[:8192]


def apply_unified_diff(tree: Tree, patch: str) -> Changeset:
    """Apply a unified diff to ``tree`` and return the resulting changeset.

    Done on the host with ``git apply``, because that is where the golden
    patches are used: to check a task is solvable and to give the stub solver
    an answer. The sandbox never sees a patch, only a changeset.
    """
    if not patch.strip():
        return Changeset()

    tool = _patch_tool()
    with tempfile.TemporaryDirectory(prefix="tokenfloor-patch-") as tmp:
        root = Path(tmp)
        write_tree(root, tree)
        patch_file = root.parent / "change.patch"
        patch_file.write_text(patch if patch.endswith("\n") else patch + "\n")
        try:
            completed = subprocess.run(  # noqa: S603
                [*tool, str(patch_file)],
                cwd=root,
                capture_output=True,
                text=True,
                timeout=120,
            )
        finally:
            patch_file.unlink(missing_ok=True)
        if completed.returncode != 0:
            raise PatchError(
                f"patch did not apply: {completed.stderr.strip() or completed.stdout.strip()}"
            )
        return Changeset.between(tree, read_tree(root, ignore=IGNORED))


def _patch_tool() -> list[str]:
    if shutil.which("git"):
        # --unsafe-paths is deliberately absent: a patch that writes outside
        # the tree is a broken task, not something to accommodate.
        return ["git", "apply", "-p1", "--whitespace=nowarn"]
    if shutil.which("patch"):
        return ["patch", "-p1", "--batch", "--forward", "-i"]
    raise PatchError("neither git nor patch is available to apply a unified diff")
