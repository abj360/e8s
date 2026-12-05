#!/usr/bin/env python3

"""
test_measures_core.py --- tests measure lookups on settings whose measure numbers pass 64 bits

Contains:
    test_regression_start_measure_beyond_64_bits_raises_timeline_error: refuses a first measure
        past 64 bits with TimelineError, never a raw OverflowError
    test_regression_measure_overflow_spares_earlier_segments: answers counts before a measure
        change whose numbers pass 64 bits, and refuses counts after it with their count
    test_regression_validate_reports_a_start_measure_beyond_64_bits: reports the first measure
        every lookup refuses as a TIMELINE error
    test_validate_accepts_a_start_measure_at_the_64_bit_edge: reports nothing for the largest and
        smallest first measures that fit in 64 bits
"""

import pytest

from e8s.core.errors import TimelineError
from e8s.time.clock import describe_count
from e8s.time.measures import count_to_measure, measure_to_count
from e8s.time.models import MeasureLabel, MeasureSetting, Timeline, TimelineMode
from e8s.time.timeline import new_timeline, set_measures
from e8s.time.validate import validate_timeline

HUGE_START = 2**70
LAST_64_BIT = 2**63 - 1
FIRST_64_BIT = -(2**63)
SLIVER = 1e-13
FAR_CHANGE = 1e6


def _measured(setting: MeasureSetting) -> Timeline:
    return set_measures(new_timeline(TimelineMode.COUNTS, counts_per_minute=120.0), setting)


def test_regression_start_measure_beyond_64_bits_raises_timeline_error() -> None:
    tl = _measured(MeasureSetting(counts_per_measure=4.0, start_measure=HUGE_START))
    lookups = (
        lambda: count_to_measure(tl, 8.0),
        lambda: measure_to_count(tl, HUGE_START),
        lambda: describe_count(tl, 8.0),
    )
    for lookup in lookups:
        with pytest.raises(TimelineError) as raised:
            lookup()
        assert raised.value.context["start_measure"] == HUGE_START


def test_regression_measure_overflow_spares_earlier_segments() -> None:
    setting = MeasureSetting(counts_per_measure=SLIVER, changes=((FAR_CHANGE, 4.0),))
    tl = _measured(setting)
    assert count_to_measure(tl, 0.0) == MeasureLabel(measure=1, count_in_measure=1.0)
    assert measure_to_count(tl, 2) == SLIVER
    with pytest.raises(TimelineError) as raised:
        count_to_measure(tl, FAR_CHANGE)
    assert raised.value.context["count"] == FAR_CHANGE


@pytest.mark.parametrize("start", [HUGE_START, -HUGE_START, LAST_64_BIT + 1, FIRST_64_BIT - 1])
def test_regression_validate_reports_a_start_measure_beyond_64_bits(start: int) -> None:
    report = validate_timeline(
        _measured(MeasureSetting(counts_per_measure=4.0, start_measure=start))
    )
    assert not report.ok
    assert [
        (issue.level, issue.code, issue.where, issue.message, issue.hint) for issue in report.issues
    ] == [
        (
            "error",
            "TIMELINE",
            "measures",
            f"start_measure {start} runs past the measure numbers a show can hold",
            "use a start_measure from -9223372036854775808 to 9223372036854775807",
        )
    ]


@pytest.mark.parametrize("start", [LAST_64_BIT, FIRST_64_BIT])
def test_validate_accepts_a_start_measure_at_the_64_bit_edge(start: int) -> None:
    setting = MeasureSetting(counts_per_measure=4.0, start_measure=start)
    assert validate_timeline(_measured(setting)).ok
