#!/usr/bin/env python3

"""
test_validate_work.py --- counts the work whole-show validation does per set, spot and number

Contains:
    test_regression_validate_show_lists_set_spots_independent_of_cast_size: lists each set's
        spots a fixed number of times per transition, however many spots the cast has
    test_regression_validate_show_reads_each_number_once: reads each number of a clean show
        once for the non-finite check, not once per transition that reaches its set and again
        for the whole show
"""

import math
from collections.abc import Callable, Iterator, Mapping
from types import ModuleType

import pytest

import e8s.show.validate_values as validate_values
from e8s.choreo.models import Set
from e8s.core.ids import SpotId
from e8s.core.types import FrozenModel
from e8s.show.models import Show
from e8s.show.validate import validate_show
from tests.fixtures.generators import seeded_show

SEED = 0
FEW_SPOTS = 6
MANY_SPOTS = 24
FEW_SETS = 12
MANY_SETS = 120
SET_COUNT_READS = 2
WHOLE_COUNT_READS = 2


def _numbers(value: object) -> Iterator[float]:
    """Yields every float a value holds, once per place it appears."""
    if isinstance(value, float):
        yield value
    elif isinstance(value, FrozenModel):
        for name in type(value).model_fields:
            yield from _numbers(getattr(value, name))
    elif isinstance(value, Mapping):
        for item in value.values():
            yield from _numbers(item)
    elif isinstance(value, tuple | list):
        for item in value:
            yield from _numbers(item)


class _CountingMath(ModuleType):
    """Stands in for the math module and counts isfinite calls.

    Attributes:
        calls: How many times isfinite was called.
    """

    def __init__(self) -> None:
        super().__init__("math")
        self.calls = 0

    def __getattr__(self, name: str) -> object:
        return getattr(math, name)

    def isfinite(self, value: float) -> bool:
        """Counts the call and answers as math.isfinite does."""
        self.calls += 1
        return math.isfinite(value)


def _entity_id_lists(monkeypatch: pytest.MonkeyPatch, show: Show) -> int:
    """Returns how many times validate_show lists a set's spots."""
    calls = 0
    listed: Callable[[Set], tuple[SpotId, ...]] = Set.entity_ids

    def counting(candidate: Set) -> tuple[SpotId, ...]:
        nonlocal calls
        calls += 1
        return listed(candidate)

    with monkeypatch.context() as patched:
        patched.setattr(Set, "entity_ids", counting)
        assert validate_show(show).ok
    return calls


def _finite_checks(monkeypatch: pytest.MonkeyPatch, show: Show) -> int:
    """Returns how many isfinite calls the value checks make while validate_show runs."""
    counting = _CountingMath()
    with monkeypatch.context() as patched:
        patched.setattr(validate_values, "math", counting)
        assert validate_show(show).ok
    return counting.calls


def test_regression_validate_show_lists_set_spots_independent_of_cast_size(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Lists each set's spots a fixed number of times per transition, whatever the cast size."""
    few = _entity_id_lists(monkeypatch, seeded_show(SEED, FEW_SPOTS, FEW_SETS))
    many = _entity_id_lists(monkeypatch, seeded_show(SEED, MANY_SPOTS, FEW_SETS))
    assert few == many


@pytest.mark.parametrize("sets", [FEW_SETS, MANY_SETS])
def test_regression_validate_show_reads_each_number_once(
    monkeypatch: pytest.MonkeyPatch, sets: int
) -> None:
    """Reads each number once for the non-finite check, plus the counts checks' own reads."""
    show = seeded_show(SEED, FEW_SPOTS, sets)
    numbers = sum(1 for _ in _numbers(show))
    counts_reads = SET_COUNT_READS * len(show.sets) + WHOLE_COUNT_READS
    assert _finite_checks(monkeypatch, show) <= numbers + counts_reads
