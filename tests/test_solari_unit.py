"""Unit tests for the solari backend's pure logic.

No ``SOLARI_API_KEY`` exists in this environment, so nothing here talks to a
real sandbox -- that is what ``test_sandbox_conformance.py``'s ``solari``
cases would do, and they skip cleanly via ``available("solari")`` when there
is no key. What *can* be verified without one is the logic that never touches
the network: path safety, the ``find`` output parser, and the reachability
probe's refusal to even try without credentials.
"""

from __future__ import annotations

import pytest

from tokenfloor.sandbox.base import SandboxError
from tokenfloor.sandbox.solari import _parse_find_output, _remote_path, solari_reachable

# -- _remote_path ---------------------------------------------------------


def test_remote_path_joins_onto_the_workdir():
    assert _remote_path("/work", "pkg/deep/nested.txt") == "/work/pkg/deep/nested.txt"


def test_remote_path_of_empty_relative_is_the_workdir_itself():
    assert _remote_path("/work", "") == "/work"


def test_remote_path_strips_a_trailing_slash_on_the_workdir():
    assert _remote_path("/work/", "a.txt") == "/work/a.txt"


@pytest.mark.parametrize("escape", ["../outside.txt", "/etc/passwd", "a/../../b"])
def test_remote_path_refuses_to_escape_the_workdir(escape):
    """The exact cases the conformance suite exercises against a live backend."""
    with pytest.raises(SandboxError):
        _remote_path("/work", escape)


def test_remote_path_tolerates_a_literal_dotdot_inside_a_name():
    """Only a path *component* of ".." is forbidden, not the substring.

    A file legitimately named "a..b" must not be rejected by a naive
    substring check.
    """
    assert _remote_path("/work", "a..b") == "/work/a..b"


# -- _parse_find_output -----------------------------------------------------


def test_parse_find_output_strips_the_workdir_prefix():
    stdout = "/work/README.md\n/work/pkg/__init__.py\n"
    assert _parse_find_output(stdout, "/work") == ["README.md", "pkg/__init__.py"]


def test_parse_find_output_is_sorted():
    stdout = "/work/z.txt\n/work/a.txt\n/work/m.txt\n"
    assert _parse_find_output(stdout, "/work") == ["a.txt", "m.txt", "z.txt"]


def test_parse_find_output_drops_lines_outside_the_workdir():
    """`find` only ever emits paths under the directory it was pointed at, but
    a defensive parser should not misinterpret a stray line as a real file."""
    stdout = "/work/a.txt\n/somewhere/else.txt\n"
    assert _parse_find_output(stdout, "/work") == ["a.txt"]


def test_parse_find_output_drops_the_workdir_line_itself():
    """`find /work -type f` never emits `/work` bare, but if it ever did this
    must not turn into an empty relative path."""
    stdout = "/work\n/work/a.txt\n"
    assert _parse_find_output(stdout, "/work") == ["a.txt"]


def test_parse_find_output_applies_the_ignore_filter():
    stdout = "\n".join(
        [
            "/work/pkg/__pycache__/x.cpython-311.pyc",
            "/work/.pytest_cache/v/cache/nodeids",
            "/work/pkg/__init__.py",
        ]
    )
    assert _parse_find_output(stdout, "/work") == ["pkg/__init__.py"]


def test_parse_find_output_keeps_dotfiles():
    stdout = "/work/.gitignore\n/work/.config/settings.ini\n"
    assert _parse_find_output(stdout, "/work") == [".config/settings.ini", ".gitignore"]


def test_parse_find_output_honours_a_custom_ignore_list():
    stdout = "/work/a.txt\n/work/b.log\n"
    assert _parse_find_output(stdout, "/work", ignore=["*.log"]) == ["a.txt"]


def test_parse_find_output_ignores_blank_and_stray_whitespace_lines():
    stdout = "/work/a.txt\n\n   \n/work/b.txt\n"
    assert _parse_find_output(stdout, "/work") == ["a.txt", "b.txt"]


# -- solari_reachable --------------------------------------------------------


def test_solari_reachable_is_false_with_no_credentials(monkeypatch):
    monkeypatch.delenv("SOLARI_API_KEY", raising=False)
    monkeypatch.delenv("SOLARI_BASE_URL", raising=False)
    assert solari_reachable() is False


def test_solari_reachable_is_false_with_only_an_api_key(monkeypatch):
    """A key without a gateway URL is exactly as unusable as no key at all --
    this must not go on to try building a client with an empty base_url."""
    monkeypatch.setenv("SOLARI_API_KEY", "sk-test")
    monkeypatch.delenv("SOLARI_BASE_URL", raising=False)
    assert solari_reachable() is False


def test_solari_reachable_is_false_with_only_a_base_url(monkeypatch):
    monkeypatch.delenv("SOLARI_API_KEY", raising=False)
    monkeypatch.setenv("SOLARI_BASE_URL", "https://example.invalid")
    assert solari_reachable() is False
