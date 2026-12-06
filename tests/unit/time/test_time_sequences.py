#!/usr/bin/env python3

"""
test_time_sequences.py --- tests that the time functions read sequences by iterating them, never
trusting a length they report

Contains:
    test_regression_batches_ignore_a_lying_len: converts a sequence whose __len__ claims 2**61,
        2**40, -1 or raises, reading only the items it yields
    test_regression_clock_from_flat_ignores_a_lying_len: rebuilds a pickled clock from a list
        whose __len__ claims 2**61
    test_regression_model_sequences_ignore_length_hints: reads measure changes, change pairs,
        tempos, holds and markers whose iterators claim 2**61 items or fail to say, without
        an unraisable error
"""

import sys
from collections.abc import Callable, Iterator
from typing import Any

import pytest

from e8s._core import time as core_time
from e8s.time.models import (
    Hold,
    Marker,
    MeasureLabel,
    MeasureSetting,
    TempoSection,
    Timeline,
    TimelineMode,
)
from e8s.time.timeline import new_timeline

HUGE = 2**61
LARGE = 2**40
TWO_COUNTS = [2.0, 8.0]
STEADY = new_timeline(TimelineMode.COUNTS, counts_per_minute=120.0)


class _LyingList(list[float]):
    """Holds real items but reports a length it does not have."""

    def __init__(self, items: list[float], claimed: object) -> None:
        super().__init__(items)
        self.claimed = claimed

    def __len__(self) -> Any:
        if isinstance(self.claimed, Exception):
            raise self.claimed
        return self.claimed


class _LyingSequence:
    """Yields real items but reports a length it does not have."""

    def __init__(self, items: list[float], claimed: object) -> None:
        self.items = items
        self.claimed = claimed

    def __len__(self) -> Any:
        if isinstance(self.claimed, Exception):
            raise self.claimed
        return self.claimed

    def __iter__(self) -> Iterator[float]:
        return iter(self.items)


class _HintingIterator:
    """Yields real items but gives a length hint it does not have, or fails to give one."""

    def __init__(self, items: tuple[object, ...], hint: object) -> None:
        self.items = iter(items)
        self.hint = hint

    def __iter__(self) -> "_HintingIterator":
        return self

    def __next__(self) -> object:
        return next(self.items)

    def __length_hint__(self) -> Any:
        if isinstance(self.hint, Exception):
            raise self.hint
        return self.hint


class _Hinted:
    """Hands out a hinting iterator over real items each time it is iterated."""

    def __init__(self, items: tuple[object, ...], hint: object) -> None:
        self.items = items
        self.hint = hint

    def __iter__(self) -> _HintingIterator:
        return _HintingIterator(self.items, self.hint)


CLAIMS = (HUGE, LARGE, -1, TypeError("no length"))


@pytest.mark.parametrize("claimed", CLAIMS, ids=repr)
@pytest.mark.parametrize("shape", [_LyingList, _LyingSequence])
def test_regression_batches_ignore_a_lying_len(
    shape: Callable[[list[float], object], Any], claimed: object
) -> None:
    lying = shape(TWO_COUNTS, claimed)
    assert core_time.count_to_seconds_batch(STEADY, lying).tolist() == [1.0, 4.0]
    assert core_time.seconds_to_count_batch(STEADY, lying).tolist() == [4.0, 16.0]


def test_regression_clock_from_flat_ignores_a_lying_len() -> None:
    rebuild, (flat,) = STEADY.clock.__reduce__()
    clock = rebuild(_LyingList(flat, HUGE))
    assert clock.seconds_at(8.0) == STEADY.clock.seconds_at(8.0)


# Any: model_construct skips validation, so the fields hold iterables a model would refuse.
def _unchecked(**fields: Any) -> Timeline:
    built: Timeline = Timeline.model_construct(
        **{"mode": TimelineMode.COUNTS, "tempos": STEADY.tempos, **fields}
    )
    return built


@pytest.mark.parametrize("hint", [HUGE, ValueError("no hint")], ids=repr)
def test_regression_model_sequences_ignore_length_hints(
    hint: object, monkeypatch: pytest.MonkeyPatch
) -> None:
    unraisable: list[object] = []
    monkeypatch.setattr(sys, "unraisablehook", unraisable.append)
    changes: Any = _Hinted(((4.0, 3.0), _Hinted((8.0, 4.0), hint)), hint)
    setting = MeasureSetting.model_construct(
        counts_per_measure=4.0, start_measure=1, changes=changes
    )
    timeline = _unchecked(
        tempos=_Hinted((TempoSection(at_count=0.0, counts_per_minute=120.0),), hint),
        holds=_Hinted((Hold(at_count=4.0, seconds=1.0),), hint),
        markers=_Hinted((Marker(label="a", at_count=1.0),), hint),
        measures=setting,
    )
    assert core_time.count_to_measure(timeline, 5.0) == MeasureLabel(
        measure=2, count_in_measure=2.0
    )
    assert core_time.count_to_seconds(timeline, 8.0) == 5.0
    assert core_time.validate_timeline(timeline).ok
    assert unraisable == []
