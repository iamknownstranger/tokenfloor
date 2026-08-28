"""The graded tests. Withheld from the agent's working tree.

``test_basic`` is pass_to_pass: it holds before and after.
``test_negative_number`` and ``test_negative_float`` are fail_to_pass: they
fail on the untouched repository and must pass once the bug is fixed.
"""

from flagparse import parse


def test_basic():
    flags, positional = parse(["--name=alice", "run", "--verbose"])
    assert flags == {"name": "alice", "verbose": True}
    assert positional == ["run"]


def test_negative_number():
    flags, positional = parse(["offset", "-5"])
    assert flags == {}
    assert positional == ["offset", "-5"]


def test_negative_float():
    _, positional = parse(["-3.5", "--scale=2"])
    assert positional == ["-3.5"]
