"""A sandbox that is a directory, and says so.

This backend isolates nothing. It exists for two reasons, both good ones:
development machines and CI runners frequently have no Docker daemon, and the
phase logic, the grading truth table and the test-withholding property are
properties of the *harness*, not of the container -- so they can and should be
proven without one. Every result records
:attr:`~tokenfloor.sandbox.base.Sandbox.isolation`, so a number produced here
can never be mistaken for a number produced under containment.

What it does not do is the important part: it cannot stop a command from
reaching the network, so an agent run under it could in principle fetch the
answer. Tier-1 tasks are synthetic and have no answer to fetch; anything real
belongs in the docker backend.
"""

from __future__ import annotations

import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import ClassVar

from .base import IGNORED, ExecResult, Sandbox, SandboxError, read_tree, safe_join, write_tree


class LocalSandbox(Sandbox):
    kind: ClassVar[str] = "local"
    isolation: ClassVar[str] = (
        "none: a temporary directory on the host, commands run as this user with "
        "full network access"
    )
    enforces_network_isolation: ClassVar[bool] = False

    def __init__(
        self,
        *,
        workdir: str = "/work",
        python: str | None = None,
        root: str | os.PathLike[str] | None = None,
    ) -> None:
        #: Only recorded, never used: a host directory has no such path.
        self.declared_workdir = workdir
        #: ``python`` in a task's test command means "the interpreter that has
        #: the test runner installed". In a container that is the image's
        #: python; here there is no image, so it is the one running us.
        self.python = python or sys.executable
        self._requested_root = Path(root) if root is not None else None
        self._root: Path | None = None
        self._shims: Path | None = None
        self._owned = root is None

    # -- lifecycle -------------------------------------------------------

    @property
    def root(self) -> Path:
        if self._root is None:
            raise SandboxError("sandbox is not open")
        return self._root

    def open(self) -> None:
        if self._root is not None:
            return
        if self._requested_root is not None:
            self._requested_root.mkdir(parents=True, exist_ok=True)
            self._root = self._requested_root
        else:
            self._root = Path(tempfile.mkdtemp(prefix="tokenfloor-"))
        self._shims = _write_shims(self.python)

    def close(self) -> None:
        if self._root is not None and self._owned:
            shutil.rmtree(self._root, ignore_errors=True)
        if self._shims is not None:
            shutil.rmtree(self._shims, ignore_errors=True)
            self._shims = None
        self._root = None

    # -- files -----------------------------------------------------------

    def put_tree(self, tree: Mapping[str, bytes]) -> None:
        for child in self.root.iterdir():
            shutil.rmtree(child) if child.is_dir() else child.unlink()
        write_tree(self.root, tree)

    def get_tree(self, *, ignore: Sequence[str] = IGNORED) -> dict[str, bytes]:
        return read_tree(self.root, ignore=ignore)

    def read_file(self, relative: str) -> bytes:
        path = safe_join(self.root, relative)
        try:
            return path.read_bytes()
        except OSError as exc:
            raise SandboxError(f"cannot read {relative}: {exc}") from exc

    def write_file(self, relative: str, data: bytes) -> None:
        path = safe_join(self.root, relative)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)

    def remove(self, relative: str) -> None:
        path = safe_join(self.root, relative)
        if path.is_dir():
            shutil.rmtree(path, ignore_errors=True)
        else:
            path.unlink(missing_ok=True)

    def list_files(self, subdir: str = "") -> list[str]:
        base = safe_join(self.root, subdir) if subdir else self.root
        if not base.is_dir():
            raise SandboxError(f"{subdir or '.'} is not a directory")
        return sorted(read_tree(base))

    # -- execution -------------------------------------------------------

    def exec(
        self,
        argv: Sequence[str],
        *,
        timeout: float = 300.0,
        env: Mapping[str, str] | None = None,
        cwd: str | None = None,
    ) -> ExecResult:
        argv = list(argv)
        if argv and argv[0] in ("python", "python3"):
            argv[0] = self.python

        # The shim directory comes first so a setup command written as
        # `python -m pip install ...` reaches the interpreter that has the test
        # runner, exactly as it would inside an image.
        path = os.environ.get("PATH", "/usr/bin:/bin")
        environment = {
            "PATH": f"{self._shims}:{path}" if self._shims else path,
            "HOME": str(self.root),
            "LANG": "C.UTF-8",
            # Keeps __pycache__ out of the tree, so a diff shows source changes
            # and nothing else.
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONHASHSEED": "0",
        }
        environment.update(env or {})

        working = str(safe_join(self.root, cwd)) if cwd else str(self.root)
        started = time.monotonic()
        # A new session so a test runner that spawns children can be killed as
        # a group; otherwise a timeout leaves orphans holding the port or the
        # temp directory.
        process = subprocess.Popen(  # noqa: S603
            argv,
            cwd=working,
            env=environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
        )
        timed_out = False
        try:
            stdout, stderr = process.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            _kill_group(process)
            stdout, stderr = process.communicate()

        return ExecResult(
            argv=tuple(argv),
            exit_code=process.returncode if not timed_out else 124,
            stdout=stdout.decode("utf-8", "replace"),
            stderr=stderr.decode("utf-8", "replace"),
            duration_s=round(time.monotonic() - started, 3),
            timed_out=timed_out,
        )


def _write_shims(python: str) -> Path:
    """A directory of `python`/`pip` scripts pointing at one interpreter.

    Without this, a task's setup command runs through a shell and finds
    whatever `python` happens to be on the host's PATH -- which on a machine
    with several interpreters is rarely the one holding the test runner. The
    shims make the local backend behave like an image whose python is the
    python, which is what task files are written against.
    """
    directory = Path(tempfile.mkdtemp(prefix="tokenfloor-bin-"))
    for name, argv in (
        ("python", f'exec "{python}" "$@"'),
        ("python3", f'exec "{python}" "$@"'),
        ("pip", f'exec "{python}" -m pip "$@"'),
        ("pip3", f'exec "{python}" -m pip "$@"'),
    ):
        script = directory / name
        script.write_text(f"#!/bin/sh\n{argv}\n")
        script.chmod(0o755)
    return directory


def _kill_group(process: subprocess.Popen[bytes]) -> None:
    try:
        os.killpg(os.getpgid(process.pid), signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        process.kill()
