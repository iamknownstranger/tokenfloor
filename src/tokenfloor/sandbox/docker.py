"""A sandbox that is a container.

The boundary here is a shared kernel, which is worth stating plainly: this is
not a VM and a determined escape is not out of the question. What it does give,
and what the ``local`` backend cannot, is a filesystem the agent cannot reach
past and -- the property this project actually depends on -- ``--network none``,
so a command inside cannot fetch the answer it is supposed to derive.

Files cross the boundary as tar streams through ``docker cp``. That is one
process per transfer instead of one per file, which matters when a tier-3
repository has thousands of them.

Design notes worth keeping:

* Every ``docker`` invocation captures both streams through ``communicate``.
  An undrained pipe on a chatty command deadlocks, and it deadlocks only on
  the large repositories, which is to say only in CI.
* Container names are removed before use, not assumed free. A previous run
  killed mid-cell leaves its container behind, and a name collision would
  otherwise fail every subsequent run on that machine.
* The agent loop runs on the *host*; only its tool calls come through here.
  That is what lets the container stay offline while the model is reachable.
"""

from __future__ import annotations

import io
import os
import subprocess
import tarfile
import time
import uuid
from collections.abc import Mapping, Sequence
from typing import ClassVar

from .base import IGNORED, ExecResult, Sandbox, SandboxError, is_ignored

DOCKER = "docker"


def _docker(argv: Sequence[str], *, timeout: float = 120.0, stdin: bytes | None = None):
    return subprocess.run(  # noqa: S603
        [DOCKER, *argv],
        input=stdin,
        capture_output=True,
        timeout=timeout,
    )


def daemon_reachable(timeout: float = 10.0) -> bool:
    """Whether a docker daemon will actually answer, not just whether the CLI exists."""
    try:
        return _docker(["info", "--format", "{{.ServerVersion}}"], timeout=timeout).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


class DockerSandbox(Sandbox):
    kind: ClassVar[str] = "docker"
    isolation: ClassVar[str] = (
        "container: separate filesystem, pid and network namespaces on a shared "
        "kernel; the agent phase runs with --network none"
    )

    def __init__(
        self,
        *,
        image: str = "python:3.11-slim",
        workdir: str = "/work",
        network: bool = False,
        memory: str | None = None,
        cpus: str | None = None,
        owns_image: bool = False,
    ) -> None:
        self.image = image
        #: True when ``image`` is a tag this harness committed for this run, so
        #: closing should reclaim it. A committed layer is the largest thing a
        #: cell leaves behind and a runner has about 14 GB for images, weights
        #: and repositories together.
        self.owns_image = owns_image
        self.workdir = workdir or "/work"
        self.network = network
        self.memory = memory
        self.cpus = cpus
        self.container = f"tokenfloor-{uuid.uuid4().hex[:12]}"
        self._running = False

    @property
    def enforces_network_isolation(self) -> bool:  # type: ignore[override]
        """True only for a container that was actually started without a network.

        The class-level default on :class:`Sandbox` is a claim about the
        backend; this is the claim about this instance, and the instance is
        what the result records.
        """
        return not self.network

    # -- lifecycle -------------------------------------------------------

    def open(self) -> None:
        if self._running:
            return
        # A crashed run can leave the name behind; do not assume it is free.
        _docker(["rm", "--force", self.container], timeout=60)

        argv = [
            "run",
            "--detach",
            "--name",
            self.container,
            "--workdir",
            self.workdir,
            "--network",
            "bridge" if self.network else "none",
            "--entrypoint",
            "",
        ]
        if self.memory:
            argv += ["--memory", self.memory]
        if self.cpus:
            argv += ["--cpus", self.cpus]
        argv += [self.image, "sh", "-c", f"mkdir -p {self.workdir} && sleep infinity"]

        done = _docker(argv, timeout=600)
        if done.returncode != 0:
            raise SandboxError(
                f"could not start a container from {self.image}: "
                f"{done.stderr.decode('utf-8', 'replace').strip()}"
            )
        self._running = True

    def close(self) -> None:
        if self._running:
            _docker(["rm", "--force", "--volumes", self.container], timeout=120)
            self._running = False
        if self.owns_image:
            _docker(["image", "rm", "--force", self.image], timeout=120)
            self.owns_image = False

    def commit(self) -> str | None:
        """Freeze the container, so a later offline one inherits its setup."""
        self._require_running()
        tag = f"tokenfloor/base:{uuid.uuid4().hex[:12]}"
        done = _docker(["commit", self.container, tag], timeout=600)
        if done.returncode != 0:
            raise SandboxError(
                f"could not commit {self.container}: "
                f"{done.stderr.decode('utf-8', 'replace').strip()}"
            )
        # Deliberately not registered for deletion here. The whole point of a
        # commit is that a *later* sandbox runs from it, and reclaiming the tag
        # when this container closes would delete the image out from under it.
        # Ownership passes to whoever opens it; see ``owns_image``.
        return tag

    def _require_running(self) -> None:
        if not self._running:
            raise SandboxError("sandbox is not open")

    # -- files -----------------------------------------------------------

    def put_tree(self, tree: Mapping[str, bytes]) -> None:
        self._require_running()
        # Clear the contents, not the directory: docker cp needs the
        # destination to exist, and removing the workdir itself would also
        # invalidate the container's own cwd.
        self.exec_raw(["sh", "-c", f"rm -rf {self.workdir}/* {self.workdir}/.[!.]* || true"])
        self._put(tree)

    def _put(self, tree: Mapping[str, bytes]) -> None:
        buffer = io.BytesIO()
        with tarfile.open(fileobj=buffer, mode="w") as archive:
            for relative, data in tree.items():
                info = tarfile.TarInfo(name=relative)
                info.size = len(data)
                info.mtime = 0
                info.mode = 0o644
                archive.addfile(info, io.BytesIO(data))
        done = _docker(
            ["cp", "--archive", "-", f"{self.container}:{self.workdir}"],
            stdin=buffer.getvalue(),
            timeout=600,
        )
        if done.returncode != 0:
            raise SandboxError(
                f"could not copy files in: {done.stderr.decode('utf-8', 'replace').strip()}"
            )

    def get_tree(self, *, ignore: Sequence[str] = IGNORED) -> dict[str, bytes]:
        self._require_running()
        done = _docker(["cp", "--archive", f"{self.container}:{self.workdir}/.", "-"], timeout=600)
        if done.returncode != 0:
            raise SandboxError(
                f"could not copy files out: {done.stderr.decode('utf-8', 'replace').strip()}"
            )
        tree: dict[str, bytes] = {}
        with tarfile.open(fileobj=io.BytesIO(done.stdout), mode="r|") as archive:
            for member in archive:
                # removeprefix, not lstrip: lstrip takes a set of characters, so
                # "./.pytest_cache/x" became "pytest_cache/x" -- every dotfile
                # silently lost its leading dot, which also defeated the ignore
                # list that was supposed to keep it out of the diff.
                relative = member.name.removeprefix("./")
                if not member.isfile() or not relative or is_ignored(relative, ignore):
                    continue
                handle = archive.extractfile(member)
                if handle is not None:
                    tree[relative] = handle.read()
        return dict(sorted(tree.items()))

    def read_file(self, relative: str) -> bytes:
        self._require_running()
        result = self.exec_raw(["cat", self._path(relative)])
        if result.returncode != 0:
            raise SandboxError(
                f"cannot read {relative}: {result.stderr.decode('utf-8', 'replace').strip()}"
            )
        return result.stdout

    def write_file(self, relative: str, data: bytes) -> None:
        self._require_running()
        parent = os.path.dirname(relative)
        if parent:
            self.exec_raw(["mkdir", "-p", self._path(parent)])
        self._put({relative: data})

    def remove(self, relative: str) -> None:
        self._require_running()
        self.exec_raw(["rm", "-rf", self._path(relative)])

    def list_files(self, subdir: str = "") -> list[str]:
        self._require_running()
        base = self._path(subdir) if subdir else self.workdir
        result = self.exec_raw(["find", base, "-type", "f"])
        if result.returncode != 0:
            raise SandboxError(f"{subdir or '.'} is not a directory")
        prefix = self.workdir.rstrip("/") + "/"
        names = [
            line[len(prefix) :]
            for line in result.stdout.decode("utf-8", "replace").splitlines()
            if line.startswith(prefix)
        ]
        return sorted(name for name in names if not is_ignored(name))

    def _path(self, relative: str) -> str:
        if relative.startswith("/") or ".." in relative.split("/"):
            raise SandboxError(f"{relative!r} must stay inside the working directory")
        return f"{self.workdir.rstrip('/')}/{relative}"

    # -- execution -------------------------------------------------------

    def exec_raw(
        self, argv: Sequence[str], *, timeout: float = 300.0
    ) -> subprocess.CompletedProcess[bytes]:
        """A docker exec with binary output, for the file operations above."""
        return _docker(["exec", "--workdir", self.workdir, self.container, *argv], timeout=timeout)

    def exec(
        self,
        argv: Sequence[str],
        *,
        timeout: float = 300.0,
        env: Mapping[str, str] | None = None,
        cwd: str | None = None,
    ) -> ExecResult:
        self._require_running()
        working = self._path(cwd) if cwd else self.workdir
        prefix = ["exec", "--workdir", working]
        for key, value in {
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONHASHSEED": "0",
            **(env or {}),
        }.items():
            prefix += ["--env", f"{key}={value}"]

        started = time.monotonic()
        timed_out = False
        try:
            done = _docker([*prefix, self.container, *argv], timeout=timeout)
            code, out, err = done.returncode, done.stdout, done.stderr
        except subprocess.TimeoutExpired as exc:
            timed_out = True
            code = 124
            out = exc.stdout or b""
            err = exc.stderr or b""

        return ExecResult(
            argv=tuple(argv),
            exit_code=code,
            stdout=out.decode("utf-8", "replace"),
            stderr=err.decode("utf-8", "replace"),
            duration_s=round(time.monotonic() - started, 3),
            timed_out=timed_out,
        )
