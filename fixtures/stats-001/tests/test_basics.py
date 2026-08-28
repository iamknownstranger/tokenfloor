"""Ungraded tests, visible to the agent."""

import pytest

from ministats import EmptyInput, mean, median, mode


def test_mean():
    assert mean([1, 2, 3, 4]) == 2.5


def test_mode_picks_the_commonest():
    assert mode([3, 1, 3, 2]) == 3


@pytest.mark.parametrize("fn", [mean, median, mode])
def test_empty_input_is_an_error(fn):
    with pytest.raises(EmptyInput):
        fn([])
