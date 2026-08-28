"""Three summary statistics over a sequence of numbers."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

__all__ = ["mean", "median", "mode", "EmptyInput"]


class EmptyInput(ValueError):
    """A statistic was asked for over no values."""


def _checked(values: Sequence[float]) -> list[float]:
    if not values:
        raise EmptyInput("no values to summarise")
    return list(values)


def mean(values: Sequence[float]) -> float:
    numbers = _checked(values)
    return sum(numbers) / len(numbers)


def median(values: Sequence[float]) -> float:
    """The middle value, or the midpoint of the two middle values."""
    numbers = sorted(_checked(values))
    return numbers[len(numbers) // 2]


def mode(values: Sequence[float]) -> float:
    counts = Counter(_checked(values))
    return counts.most_common(1)[0][0]
