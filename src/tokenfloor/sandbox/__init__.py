"""Sandbox backends, chosen by name.

``local`` and ``docker`` are not interchangeable in what they guarantee, only
in what they can be asked to do. Choosing between them is a decision about how
much the resulting numbers are worth, so it is always explicit -- there is no
"pick whichever is available" default that would silently downgrade a run.
"""

from __future__ import annotations

from .base import (
    IGNORED,
    ExecResult,
    Sandbox,
    SandboxError,
    is_ignored,
    read_tree,
    write_tree,
)
from .local import LocalSandbox

__all__ = [
    "IGNORED",
    "ExecResult",
    "LocalSandbox",
    "Sandbox",
    "SandboxError",
    "available",
    "is_ignored",
    "open_sandbox",
    "read_tree",
    "write_tree",
]

BACKENDS = ("local", "docker")


def open_sandbox(
    kind: str,
    *,
    image: str = "python:3.11-slim",
    workdir: str = "/work",
    network: bool = False,
    base: str | None = None,
) -> Sandbox:
    """Build a sandbox of the named kind.

    ``network`` is honoured by backends that can honour it and reported as
    unhonoured by those that cannot; see
    :attr:`Sandbox.enforces_network_isolation`.
    """
    if kind == "local":
        return LocalSandbox(workdir=workdir)
    if kind == "docker":
        from .docker import DockerSandbox

        return DockerSandbox(
            image=base or image,
            workdir=workdir,
            network=network,
            # A derived image exists only for this cell, so the sandbox that
            # runs from it is the one that reclaims it.
            owns_image=base is not None,
        )
    raise SandboxError(f"unknown sandbox backend {kind!r}; known: {', '.join(BACKENDS)}")


def available(kind: str) -> bool:
    """Whether this machine can actually run that backend right now."""
    if kind == "local":
        return True
    if kind == "docker":
        from .docker import daemon_reachable

        return daemon_reachable()
    return False
