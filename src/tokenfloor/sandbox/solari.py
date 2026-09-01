"""A sandbox that is a Solari micro-VM.

The boundary here is a real virtual machine: its own kernel, its own
filesystem, its own process table. That is a stronger boundary than
``docker``'s shared kernel. But the Solari SDK, as installed
(``solari-sandbox==0.2.0``), has no parameter anywhere -- not on
``client.create``, not on the handle -- that touches network egress. A
command inside can dial out. So :attr:`enforces_network_isolation` is
``False`` here, unconditionally, and :attr:`isolation` says so without
hedging. A stronger-sounding boundary that quietly permits the one thing this
harness actually cares about would be worse than the honest, weaker one.

The rest of tokenfloor is synchronous; the SDK's handle (``sandbox.commands``,
``sandbox.files``, ...) is not. This module is the seam: it owns exactly one
private asyncio loop per open sandbox and drives every coroutine through it
with ``run_until_complete``, so nothing async ever crosses back out of this
file. That is also why the SDK's own ``SyncSandboxClient`` is deliberately
unused here in favour of the async ``SandboxClient``, driven through the same
loop as the handle: ``SyncSandboxClient`` keeps a second, hidden loop of its
own, and asyncio primitives -- and the ``httpx.AsyncClient`` the SDK builds
internally -- bind to whichever loop first touches them. Two loops sharing
one ``Sandbox`` handle is a cross-loop hazard that can only ever surface
against the live service, so there is no way to detect it here; the fix is to
never let it exist.

Two SDK quirks shape the code below:

* ``sandbox.close()`` only drops the local WebSocket; the VM keeps billing
  until its idle timeout. ``sandbox.kill()`` actually destroys it (and closes
  the channel too). :meth:`SolariSandbox.close` calls ``kill``, never
  ``close``, for exactly this reason.
* ``timeout_ms`` on the SDK's side is a rolling *idle* window that resets on
  every byte a command prints -- not a deadline. A command that keeps writing
  output would outlive any ``timeout_ms`` we set. :meth:`SolariSandbox.exec`
  therefore starts the command, holds onto its handle, and races its own
  ``asyncio.wait_for`` against ``handle.wait()`` so a hung command gets killed
  by us rather than trusted to expire on its own.

There is no tar-cp equivalent here, so files cross the boundary one at a time
through ``files.read``/``files.write``. ``files.list`` is non-recursive, so
:meth:`get_tree` and :meth:`list_files` walk the tree with a single
``find | -type f`` instead of one ``files.list`` round trip per directory.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import posixpath
import time
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, ClassVar

from .base import IGNORED, ExecResult, Sandbox, SandboxError, is_ignored

if TYPE_CHECKING:
    from solari_sandbox import Sandbox as SolariHandle

API_KEY_ENV = "SOLARI_API_KEY"
BASE_URL_ENV = "SOLARI_BASE_URL"


def _remote_path(workdir: str, relative: str) -> str:
    """``workdir``/``relative``, refusing anything that escapes ``workdir``.

    Unlike :func:`tokenfloor.sandbox.base.safe_join`, this cannot call
    ``Path.resolve()`` -- ``workdir`` names a directory inside the micro-VM,
    which this process has no filesystem access to. So the check is the same
    string-only one ``docker.py`` uses: no leading slash, no ``..`` component.
    """
    if relative.startswith("/") or ".." in relative.split("/"):
        raise SandboxError(f"{relative!r} must stay inside the working directory")
    base = workdir.rstrip("/")
    return f"{base}/{relative}" if relative else base


def _parse_find_output(stdout: str, workdir: str, *, ignore: Sequence[str] = IGNORED) -> list[str]:
    """Turn ``find <workdir> -type f`` output into ignore-filtered relative paths.

    One command lists the whole tree in a single round trip; walking it with
    ``files.list`` -- non-recursive -- would need one call per directory
    instead, which is the thing this exists to avoid.
    """
    prefix = workdir.rstrip("/") + "/"
    names: list[str] = []
    for line in stdout.splitlines():
        line = line.strip()
        if not line.startswith(prefix):
            continue
        relative = line[len(prefix) :]
        if not relative or is_ignored(relative, ignore):
            continue
        names.append(relative)
    return sorted(names)


def solari_reachable(timeout: float = 10.0) -> bool:
    """Whether the credentials are set and the gateway will actually answer.

    Mirrors ``docker.py``'s ``daemon_reachable``: a key sitting in the
    environment is not enough to call a backend available, so this asks the
    service, on a short-lived loop of its own that never touches a sandbox
    instance's long-lived one.
    """
    api_key = os.environ.get(API_KEY_ENV)
    base_url = os.environ.get(BASE_URL_ENV)
    if not api_key or not base_url:
        return False

    from solari_sandbox import SandboxClient

    async def _ping() -> bool:
        client = SandboxClient(
            api_key=api_key, base_url=base_url, call_timeout_ms=int(timeout * 1000)
        )
        try:
            await client.list(limit=1)
            return True
        except Exception:  # noqa: BLE001 - "is it reachable" collapses every failure to no
            return False
        finally:
            await client.aclose()

    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(asyncio.wait_for(_ping(), timeout=timeout))
    except Exception:  # noqa: BLE001 - same as above
        return False
    finally:
        loop.close()


class SolariSandbox(Sandbox):
    kind: ClassVar[str] = "solari"
    isolation: ClassVar[str] = (
        "micro-VM: a real virtual machine with its own kernel, filesystem and "
        "process boundary, not a shared-kernel container -- but the SDK exposes "
        "no way to disable egress, so a command running inside it can reach the "
        "internet"
    )
    enforces_network_isolation: ClassVar[bool] = False

    def __init__(
        self,
        *,
        workdir: str = "/work",
        template: str | None = None,
        cpu: int | None = None,
        mem_mb: int | None = None,
        disk_gb: int | None = None,
        timeout_ms: int | None = None,
        from_snapshot: str | None = None,
        owns_snapshot: bool = False,
        api_key: str | None = None,
        base_url: str | None = None,
    ) -> None:
        self.workdir = workdir or "/work"
        #: A solari template id. Unlike docker's image tags, there is no
        #: sensible default to fall back to here -- ``None`` means "whatever
        #: the gateway's own default template is".
        self.template = template
        self.cpu = cpu
        self.mem_mb = mem_mb
        self.disk_gb = disk_gb
        self.timeout_ms = timeout_ms
        self.from_snapshot = from_snapshot
        #: True when ``from_snapshot`` is a snapshot this harness made for
        #: this run, so closing should reclaim it. Mirrors ``docker.py``'s
        #: ``owns_image``: ownership of a snapshot passes to whoever *runs
        #: from* it, not to whoever made it -- see ``close`` below.
        self.owns_snapshot = owns_snapshot
        self._api_key = api_key
        self._base_url = base_url
        self._loop: asyncio.AbstractEventLoop | None = None
        self._client: object | None = None  # solari_sandbox.SandboxClient, imported lazily
        self._sandbox: SolariHandle | None = None

    # -- lifecycle -------------------------------------------------------

    def open(self) -> None:
        if self._sandbox is not None:
            return
        api_key = self._api_key or os.environ.get(API_KEY_ENV)
        if not api_key:
            raise SandboxError(f"{API_KEY_ENV} is not set and no api_key was given")
        base_url = self._base_url or os.environ.get(BASE_URL_ENV)
        if not base_url:
            raise SandboxError(f"{BASE_URL_ENV} is not set and no base_url was given")

        from solari_sandbox import SandboxClient, SolariError

        self._loop = asyncio.new_event_loop()
        self._client = SandboxClient(api_key=api_key, base_url=base_url)
        try:
            self._sandbox = self._run(
                self._client.create(  # type: ignore[attr-defined]
                    template=self.template,
                    cpu=self.cpu,
                    mem_mb=self.mem_mb,
                    disk_gb=self.disk_gb,
                    timeout_ms=self.timeout_ms,
                    from_snapshot=self.from_snapshot,
                )
            )
        except SolariError as exc:
            self._loop.close()
            self._loop = None
            self._client = None
            raise SandboxError(f"could not create a solari sandbox: {exc}") from exc

        try:
            self._run(self._sandbox.connect())
            self._run(self._sandbox.commands.run("mkdir", args=["-p", self.workdir]))
        except SolariError as exc:
            self.close()
            raise SandboxError(f"could not prepare the sandbox: {exc}") from exc

    def close(self) -> None:
        from solari_sandbox import SolariError

        try:
            if self._sandbox is not None and self._loop is not None:
                # kill(), not close(): close() only drops the local WebSocket
                # and leaves the VM running -- and billing -- until its idle
                # timeout. kill() destroys it. Already gone (e.g. idle-reaped)
                # is not an error: there is nothing left to destroy.
                with contextlib.suppress(SolariError):
                    self._run(self._sandbox.kill())
                self._sandbox = None
            if self.owns_snapshot and self.from_snapshot and self._client is not None:
                # This sandbox booted `from_snapshot`, so it is the one that
                # reclaims it now that it is done. Deleting it on the
                # sandbox that *made* it (in commit()) would remove the
                # snapshot out from under whoever was about to start from it
                # -- see docker.py's owns_image for the identical reasoning.
                with contextlib.suppress(SolariError):
                    self._run(self._client.delete_snapshot(self.from_snapshot))  # type: ignore[attr-defined]
                self.owns_snapshot = False
            if self._client is not None:
                # The async SandboxClient's shutdown coroutine is `aclose()`
                # (it has no sync `close()`); run it on our own loop before
                # that loop closes below.
                self._run(self._client.aclose())  # type: ignore[attr-defined]
                self._client = None
        finally:
            if self._loop is not None:
                self._loop.close()
                self._loop = None

    def commit(self) -> str | None:
        """Snapshot the sandbox, so a later offline one can start from it.

        Deliberately not registered for deletion here, same as docker.py's
        commit(): the point of a snapshot is that a *later* sandbox runs from
        it, and reclaiming it when this one closes would delete it out from
        under that later sandbox. Ownership passes to whoever opens it with
        `from_snapshot=` -- see `owns_snapshot` above.
        """
        self._require_open()
        from solari_sandbox import SolariError

        try:
            return self._run(self._sandbox.snapshot())
        except SolariError as exc:
            raise SandboxError(f"could not snapshot the sandbox: {exc}") from exc

    def _require_open(self) -> None:
        if self._sandbox is None or self._loop is None:
            raise SandboxError("sandbox is not open")

    def _run(self, coro):
        if self._loop is None:
            raise SandboxError("sandbox is not open")
        return self._loop.run_until_complete(coro)

    # -- files -----------------------------------------------------------

    def put_tree(self, tree: Mapping[str, bytes]) -> None:
        self._require_open()
        # Clear the contents, not the directory: the workdir is also this
        # sandbox's cwd, and removing it out from under itself would break
        # every command run afterwards. `sh -c` because the wildcards need a
        # shell; commands.run() itself does not interpret one.
        self._run(
            self._sandbox.commands.run(
                "sh",
                args=["-c", f"rm -rf {self.workdir}/* {self.workdir}/.[!.]* 2>/dev/null || true"],
            )
        )
        self._write_many(tree)

    def _write_many(self, tree: Mapping[str, bytes]) -> None:
        if not tree:
            return
        paths = {relative: _remote_path(self.workdir, relative) for relative in tree}
        root = self.workdir.rstrip("/")
        parents = sorted(
            {parent for p in paths.values() if (parent := posixpath.dirname(p)) != root}
        )
        if parents:
            self._run(self._sandbox.commands.run("mkdir", args=["-p", *parents]))
        for relative, data in tree.items():
            self._run(self._sandbox.files.write(paths[relative], data))

    def get_tree(self, *, ignore: Sequence[str] = IGNORED) -> dict[str, bytes]:
        self._require_open()
        names = self._list_relative(self.workdir, ignore=ignore)
        tree: dict[str, bytes] = {}
        for relative in names:
            tree[relative] = self._run(
                self._sandbox.files.read(_remote_path(self.workdir, relative))
            )
        return dict(sorted(tree.items()))

    def read_file(self, relative: str) -> bytes:
        self._require_open()
        from solari_sandbox import SolariError

        path = _remote_path(self.workdir, relative)
        try:
            return self._run(self._sandbox.files.read(path))
        except SolariError as exc:
            raise SandboxError(f"cannot read {relative}: {exc}") from exc

    def write_file(self, relative: str, data: bytes) -> None:
        self._require_open()
        self._write_many({relative: data})

    def remove(self, relative: str) -> None:
        self._require_open()
        path = _remote_path(self.workdir, relative)
        # `rm -rf` rather than files.remove(): idempotent by construction, so
        # a missing file needs no special-casing to satisfy "missing is not
        # an error".
        self._run(self._sandbox.commands.run("rm", args=["-rf", path]))

    def list_files(self, subdir: str = "") -> list[str]:
        self._require_open()
        base = _remote_path(self.workdir, subdir) if subdir else self.workdir
        return self._list_relative(base, ignore=IGNORED)

    def _list_relative(self, base: str, *, ignore: Sequence[str]) -> list[str]:
        """Every file under ``base``, as paths relative to ``self.workdir``.

        A single ``find`` round trip rather than a recursive walk over
        ``files.list`` -- see the module docstring.
        """
        from solari_sandbox import SolariError

        try:
            result = self._run(self._sandbox.commands.run("find", args=[base, "-type", "f"]))
        except SolariError as exc:
            raise SandboxError(f"could not list {base}: {exc}") from exc
        if result.exitCode != 0:
            raise SandboxError((result.stderr or f"{base} is not a directory").strip())
        return _parse_find_output(result.stdout, self.workdir, ignore=ignore)

    # -- execution -------------------------------------------------------

    def exec(
        self,
        argv: Sequence[str],
        *,
        timeout: float = 300.0,
        env: Mapping[str, str] | None = None,
        cwd: str | None = None,
    ) -> ExecResult:
        self._require_open()
        from solari_sandbox import SolariError

        argv = list(argv)
        working = _remote_path(self.workdir, cwd) if cwd else self.workdir
        environment = {
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONHASHSEED": "0",
            **(env or {}),
        }

        started = time.monotonic()
        try:
            code, out, err, timed_out = self._run(
                self._exec_async(argv, cwd=working, env=environment, timeout=timeout)
            )
        except SolariError as exc:
            raise SandboxError(f"could not run {argv!r}: {exc}") from exc

        return ExecResult(
            argv=tuple(argv),
            exit_code=code,
            stdout=out,
            stderr=err,
            duration_s=round(time.monotonic() - started, 3),
            timed_out=timed_out,
        )

    async def _exec_async(
        self, argv: list[str], *, cwd: str, env: dict[str, str], timeout: float
    ) -> tuple[int, str, str, bool]:
        """Start the command, then race our own deadline against its exit.

        ``commands.run``'s ``timeout_ms`` is a rolling *idle* window on the
        SDK's side, reset by every byte of output -- it would never trip on a
        command that keeps printing. So this calls ``commands.start``
        directly instead of ``run``, to keep the handle: on our own timeout
        we kill the command outright rather than trusting it to expire.
        """
        handle = await self._sandbox.commands.start(argv[0], args=argv[1:], cwd=cwd, env=env)
        out: list[str] = []
        err: list[str] = []

        def _route(stream: str, data: str) -> None:
            (out if stream == "stdout" else err).append(data)

        handle.on_data(_route)

        try:
            exit_code = await asyncio.wait_for(handle.wait(), timeout=timeout)
            timed_out = False
        except TimeoutError:
            timed_out = True
            exit_code = 124
            with contextlib.suppress(Exception):
                await handle.kill()

        return exit_code, "".join(out), "".join(err), timed_out
