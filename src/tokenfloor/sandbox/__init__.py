"""Sandbox backends, chosen by name.

``local``, ``docker`` and ``solari`` are not interchangeable in what they
guarantee, only in what they can be asked to do. Choosing between them is a
decision about how much the resulting numbers are worth, so it is always
explicit -- there is no "pick whichever is available" default that would
silently downgrade a run.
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

BACKENDS = ("local", "docker", "solari")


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
    :attr:`Sandbox.enforces_network_isolation`. ``image`` is a docker image
    tag and is meaningless to ``solari``, which names its base environments
    with template ids from a different namespace entirely -- so it is not
    forwarded there; a solari template is chosen through
    :class:`~tokenfloor.sandbox.solari.SolariSandbox`'s own ``template``
    argument instead.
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
    if kind == "solari":
        from .solari import SolariSandbox

        return SolariSandbox(
            workdir=workdir,
            from_snapshot=base,
            # A derived snapshot exists only for this cell, so the sandbox
            # that runs from it is the one that reclaims it -- same reasoning
            # as docker's owns_image, just for a snapshot id instead of a tag.
            owns_snapshot=base is not None,
        )
    raise SandboxError(f"unknown sandbox backend {kind!r}; known: {', '.join(BACKENDS)}")


def available(kind: str) -> bool:
    """Whether this machine can actually run that backend right now."""
    if kind == "local":
        return True
    if kind == "docker":
        from .docker import daemon_reachable

        return daemon_reachable()
    if kind == "solari":
        from .solari import solari_reachable

        return solari_reachable()
    return False
