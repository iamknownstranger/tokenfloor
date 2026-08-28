"""One suite both sandbox backends must pass.

Written against the interface and parametrised over the implementations, so a
backend cannot quietly grow behaviour the other lacks. That matters more than
usual here: the cheap backend is the one everything is developed against, and
without a shared suite the abstraction ends up shaped around it and the
container path only gets exercised for the first time in CI.

The docker cases skip when no daemon answers -- which is the case in the
development container -- and run for real on a runner.
"""

from __future__ import annotations

import pytest

from tokenfloor.sandbox import SandboxError, available, open_sandbox

BACKENDS = ["local", "docker"]


@pytest.fixture(params=BACKENDS)
def sandbox(request):
    kind = request.param
    if not available(kind):
        pytest.skip(f"no {kind} backend on this machine")
    box = open_sandbox(kind)
    with box:
        yield box


TREE = {
    "pkg/__init__.py": b"VALUE = 1\n",
    "pkg/deep/nested.txt": b"deep\n",
    "README.md": b"# hello\n",
}


def test_a_tree_survives_the_round_trip(sandbox):
    sandbox.put_tree(TREE)
    assert sandbox.get_tree() == TREE


def test_put_tree_replaces_rather_than_merges(sandbox):
    """Phases reset the tree between them; a merge would leak agent state."""
    sandbox.put_tree(TREE)
    sandbox.put_tree({"only.txt": b"x"})
    assert sandbox.get_tree() == {"only.txt": b"x"}


def test_bytes_are_not_mangled(sandbox):
    """Trees carry bytes. A backend that decodes and re-encodes corrupts them."""
    payload = {"blob.bin": bytes(range(256)), "utf.txt": "héllo — ok\n".encode()}
    sandbox.put_tree(payload)
    assert sandbox.get_tree() == payload


def test_write_then_read_a_single_file(sandbox):
    sandbox.put_tree(TREE)
    sandbox.write_file("pkg/new.py", b"NEW = 2\n")
    assert sandbox.read_file("pkg/new.py") == b"NEW = 2\n"
    assert sandbox.exists("pkg/new.py")


def test_writing_into_a_new_directory_creates_it(sandbox):
    sandbox.put_tree(TREE)
    sandbox.write_file("a/b/c.txt", b"c")
    assert sandbox.read_file("a/b/c.txt") == b"c"


def test_removing_is_idempotent_and_visible(sandbox):
    sandbox.put_tree(TREE)
    sandbox.remove("README.md")
    sandbox.remove("README.md")
    assert not sandbox.exists("README.md")
    assert "README.md" not in sandbox.get_tree()


def test_listing_returns_relative_paths(sandbox):
    sandbox.put_tree(TREE)
    assert set(sandbox.list_files()) == set(TREE)


def test_dotfiles_keep_their_dot(sandbox):
    """A tar member arrives as "./.gitignore".

    Stripping that prefix with lstrip("./") strips *characters*, so every
    dotfile came back named without its dot -- which corrupts the file and,
    worse, defeats the ignore list, so `.pytest_cache` reappeared as
    `pytest_cache` and was credited to the agent.
    """
    payload = {".gitignore": b"*.pyc\n", ".config/settings.ini": b"[a]\n", "plain.txt": b"x"}
    sandbox.put_tree(payload)

    assert sandbox.get_tree() == payload
    assert set(sandbox.list_files()) == set(payload)


def test_build_residue_is_not_part_of_the_tree(sandbox):
    """Otherwise a stale .pyc shows up as the agent's work."""
    sandbox.put_tree(TREE)
    sandbox.write_file("pkg/__pycache__/x.cpython-311.pyc", b"junk")
    sandbox.write_file(".pytest_cache/v/cache/nodeids", b"[]")
    tree = sandbox.get_tree()
    assert "pkg/__pycache__/x.cpython-311.pyc" not in tree
    assert not any(name.startswith(".pytest_cache") for name in tree)


def test_a_command_reports_its_streams_and_code(sandbox):
    result = sandbox.exec(["sh", "-c", "echo out; echo err >&2; exit 3"])
    assert result.exit_code == 3
    assert not result.ok
    assert "out" in result.stdout
    assert "err" in result.stderr
    assert result.duration_s >= 0


def test_commands_run_in_the_working_directory(sandbox):
    sandbox.put_tree(TREE)
    result = sandbox.exec(["sh", "-c", "ls"])
    assert "README.md" in result.stdout


def test_a_command_that_hangs_is_killed_and_marked(sandbox):
    result = sandbox.exec(["sh", "-c", "sleep 30"], timeout=1.0)
    assert result.timed_out
    assert not result.ok


def test_python_runs_and_sees_the_tree(sandbox):
    sandbox.put_tree(TREE)
    result = sandbox.exec(["python", "-c", "import pkg; print(pkg.VALUE)"])
    assert result.ok, result.output
    assert result.stdout.strip() == "1"


@pytest.mark.parametrize("escape", ["../outside.txt", "/etc/passwd", "a/../../b"])
def test_paths_cannot_escape_the_working_directory(sandbox, escape):
    """An agent picks these paths, and a confused model picks bad ones."""
    with pytest.raises(SandboxError):
        sandbox.write_file(escape, b"nope")


def test_every_backend_states_what_it_isolates(sandbox):
    described = sandbox.describe()
    assert described["kind"] == sandbox.kind
    assert described["isolation"], "a backend must say what its boundary is"
    assert isinstance(described["network_isolated"], bool)


def test_only_the_container_claims_network_isolation(sandbox):
    """The claim is checkable, so it is checked rather than trusted."""
    if sandbox.kind == "local":
        assert sandbox.enforces_network_isolation is False
    else:
        assert sandbox.enforces_network_isolation is True


def test_an_unknown_backend_is_refused():
    with pytest.raises(SandboxError, match="unknown sandbox backend"):
        open_sandbox("podman")


@pytest.mark.requires_docker
def test_the_container_really_has_no_network():
    """The property the whole benchmark rests on, asserted rather than assumed."""
    if not available("docker"):
        pytest.skip("no docker daemon on this machine")
    with open_sandbox("docker", network=False) as box:
        result = box.exec(
            ["python", "-c", "import socket; socket.create_connection(('1.1.1.1', 53), 3)"],
            timeout=30,
        )
    assert not result.ok, "an offline container reached the network"


@pytest.mark.requires_docker
def test_a_committed_image_outlives_the_container_that_made_it():
    """Setup runs in a networked container; every later phase runs from its commit.

    Which means the commit has to survive the container closing. Registering the
    tag for cleanup on the container that produced it looks tidy and deletes the
    image out from under the sandbox that was about to run from it -- so
    ownership passes to whoever opens it, and that is asserted here rather than
    discovered on a runner.
    """
    from tokenfloor.sandbox.docker import _docker

    if not available("docker"):
        pytest.skip("no docker daemon on this machine")

    with open_sandbox("docker", network=True) as prep:
        assert prep.exec(["sh", "-c", "echo installed > /opt/marker"]).ok
        tag = prep.commit()
    assert tag

    derived = open_sandbox("docker", base=tag)
    with derived:
        result = derived.exec(["cat", "/opt/marker"])
        assert result.ok, "the committed layer did not survive its container"
        assert "installed" in result.stdout

    # And the derived image is reclaimed, because a runner has little room for it.
    assert _docker(["image", "inspect", tag]).returncode != 0
