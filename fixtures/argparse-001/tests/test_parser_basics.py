"""Tests the agent is allowed to see and run.

These are not graded. They exist so the agent has some feedback signal while
it works, without being handed the tests it is measured against.
"""

import pytest

from flagparse import ParseError, parse


def test_named_flag_with_value():
    flags, positional = parse(["--name=alice"])
    assert flags == {"name": "alice"}
    assert positional == []


def test_bare_switch_is_true():
    flags, _ = parse(["--verbose"])
    assert flags["verbose"] is True


def test_positionals_keep_their_order():
    _, positional = parse(["one", "two", "three"])
    assert positional == ["one", "two", "three"]


def test_lone_dash_is_an_error():
    with pytest.raises(ParseError):
        parse(["-"])
