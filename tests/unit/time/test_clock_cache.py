#!/usr/bin/env python3

"""
test_clock_cache.py --- tests that each timeline's clock compiles once, beside the timeline

Contains:
    cache_delta(): returns how far the clock cache's counters moved since a snapshot
    test_regression_count_to_seconds_compiles_each_timeline_once: 1,000 conversions on one
        timeline compile its clock once
    test_an_equal_but_distinct_timeline_compiles_its_own_clock: an equal copy is its own entry
    test_a_collected_timeline_leaves_the_clock_cache: the entry goes when the timeline does
    test_a_refused_timeline_caches_nothing: a timeline the clock refuses is compiled, and
        refused, on every call
    test_timeline_clock_is_the_cached_clock: Timeline.clock reads the cached clock, so it
        converts as the functions do
    test_conversions_reject_nan_with_schema_error: NaN counts and seconds raise SchemaError
        before any compiling
    test_regression_timeline_survives_deepcopy_and_pickle_after_reading_its_clock: a timeline,
        and a show holding one, deep-copies, pickles and model-copies after its clock is read
    test_a_pickled_clock_converts_as_the_original: a clock pickled alone rebuilds to the same
        conversions, and copying a clock returns the clock itself
"""

import copy
import gc
import math
import pickle
from collections.abc import Callable

import pytest

from e8s._core import time as core_time
from e8s._core.time import count_to_seconds, describe_count, seconds_to_count, tempo_at
from e8s.core.errors import SchemaError, TimelineError
from e8s.examples import two_set_show
from e8s.time.models import Hold, TempoSection, Timeline, TimelineMode
from e8s.time.timeline import new_timeline

CALLS = 1_000
COUNTS_PER_LAP = 64
PROBE_COUNTS = (0.0, 3.5, 8.0, 12.0, 40.0)


def cache_delta(before: dict[str, int]) -> dict[str, int]:
    """Returns how far the clock cache's counters moved since a snapshot.

    Args:
        before: The `_cache_stats()` taken before the calls.

    Returns:
        delta: The change in `hits`, `misses` and `entries`.
    """
    after = core_time._cache_stats()
    return {key: after[key] - before[key] for key in ("hits", "misses", "entries")}


def test_regression_count_to_seconds_compiles_each_timeline_once() -> None:
    timeline = new_timeline(TimelineMode.COUNTS, 120.0)
    before = core_time._cache_stats()
    for call in range(CALLS):
        assert (
            count_to_seconds(timeline, float(call % COUNTS_PER_LAP))
            == (call % COUNTS_PER_LAP) / 2.0
        )
    assert cache_delta(before) == {"hits": CALLS - 1, "misses": 1, "entries": 1}


def test_an_equal_but_distinct_timeline_compiles_its_own_clock() -> None:
    timeline = new_timeline(TimelineMode.COUNTS, 120.0)
    copy = timeline.replace()
    assert copy == timeline
    assert copy is not timeline
    before = core_time._cache_stats()
    count_to_seconds(timeline, 8.0)
    count_to_seconds(copy, 8.0)
    assert cache_delta(before) == {"hits": 0, "misses": 2, "entries": 2}


def test_a_collected_timeline_leaves_the_clock_cache() -> None:
    timeline = new_timeline(TimelineMode.COUNTS, 90.0)
    tempo_at(timeline, 1.0)
    gc.collect()
    before = core_time._cache_stats()
    del timeline
    gc.collect()
    assert cache_delta(before)["entries"] == -1


def test_a_refused_timeline_caches_nothing() -> None:
    late = TempoSection(at_count=4.0, counts_per_minute=120.0)
    timeline = Timeline.model_construct(mode=TimelineMode.COUNTS, tempos=(late,))
    before = core_time._cache_stats()
    for _ in range(2):
        with pytest.raises(TimelineError):
            seconds_to_count(timeline, 1.0)
    assert cache_delta(before) == {"hits": 0, "misses": 2, "entries": 0}


def test_timeline_clock_is_the_cached_clock() -> None:
    timeline = new_timeline(TimelineMode.COUNTS, 120.0)
    before = core_time._cache_stats()
    clock = timeline.clock
    assert clock is timeline.clock
    assert (clock.seconds_at(8.0), clock.count_at(4.0), clock.tempo_at(3.0)) == (4.0, 8.0, 120.0)
    count_to_seconds(timeline, 8.0)
    assert cache_delta(before) == {"hits": 1, "misses": 1, "entries": 1}


@pytest.mark.parametrize("convert", [count_to_seconds, seconds_to_count, tempo_at, describe_count])
def test_conversions_reject_nan_with_schema_error(
    convert: Callable[[Timeline, float], object],
) -> None:
    late = TempoSection(at_count=4.0, counts_per_minute=120.0)
    refused = Timeline.model_construct(mode=TimelineMode.COUNTS, tempos=(late,))
    before = core_time._cache_stats()
    with pytest.raises(SchemaError):
        convert(refused, math.nan)
    assert cache_delta(before) == {"hits": 0, "misses": 0, "entries": 0}


def _ramped_timeline() -> Timeline:
    ramp = TempoSection(at_count=0.0, counts_per_minute=60.0, ramp_to=120.0, ramp_counts=16.0)
    steady = TempoSection(at_count=24.0, counts_per_minute=90.0)
    held = Hold(at_count=8.0, seconds=2.0)
    return Timeline(mode=TimelineMode.COUNTS, tempos=(ramp, steady), holds=(held,))


def _seconds(timeline: Timeline) -> list[float]:
    return [count_to_seconds(timeline, count) for count in PROBE_COUNTS]


def test_regression_timeline_survives_deepcopy_and_pickle_after_reading_its_clock() -> None:
    """Deep-copies, pickles and model-copies a timeline and a show once a clock is cached."""
    timeline = _ramped_timeline()
    show = two_set_show()
    for model, part in ((timeline, timeline), (show, show.timeline)):
        assert part.clock.seconds_at(8.0) == count_to_seconds(part, 8.0)
        expected = _seconds(part)
        copies = [
            copy.deepcopy(model),
            pickle.loads(pickle.dumps(model)),
            model.model_copy(deep=True),
        ]
        for duplicate in copies:
            assert duplicate == model
            copied = duplicate if isinstance(duplicate, Timeline) else duplicate.timeline
            assert _seconds(copied) == expected
            assert copied.clock.seconds_at(8.0) == part.clock.seconds_at(8.0)


def test_a_pickled_clock_converts_as_the_original() -> None:
    clock = _ramped_timeline().clock
    assert copy.copy(clock) is clock
    assert copy.deepcopy(clock) is clock
    rebuilt = pickle.loads(pickle.dumps(clock))
    for count in PROBE_COUNTS:
        assert rebuilt.seconds_at(count) == clock.seconds_at(count)
        assert rebuilt.tempo_at(count) == clock.tempo_at(count)
        assert rebuilt.count_at(count) == clock.count_at(count)
