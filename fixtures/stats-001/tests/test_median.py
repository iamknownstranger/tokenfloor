"""The graded tests. Withheld from the agent's working tree."""

from ministats import median


def test_median_odd():
    assert median([5, 1, 3]) == 3


def test_median_even():
    assert median([1, 2, 3, 4]) == 2.5


def test_median_even_unsorted():
    assert median([10, 2, 8, 4]) == 6.0
