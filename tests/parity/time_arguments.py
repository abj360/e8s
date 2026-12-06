#!/usr/bin/env python3

"""
time_arguments.py --- parity case for time functions given arguments and fields of the wrong type

Contains:
    kind_of(): runs one call and records its value, or its error class and code
    time_arguments_v040_mishandled(): records the time functions on arguments and fields of a
        type they cannot read
"""

from collections.abc import Callable, Mapping
from types import ModuleType, SimpleNamespace
from typing import Any

from pydantic import JsonValue

from tests.parity.cases import Output

PAST_FLOAT = 10**400
NON_TIMELINES = (5, "counts", SimpleNamespace(mode="counts"))


# Any: functions and values come from the e8s module under test.
def kind_of(function: Callable[..., Any], *args: Any) -> JsonValue:
    """Runs one call and records its value, or its error class and code.

    Args:
        function: The function to call.
        args: Its arguments.

    Returns:
        record: `{"value": repr}` on success, else the error's class name and its code, if any.
    """
    try:
        found = function(*args)
    except Exception as error:
        return {"error": type(error).__name__, "code": str(getattr(error, "code", ""))}
    return {"value": repr(found)}


def time_arguments_v040_mishandled(e8s: ModuleType) -> Mapping[str, Output]:
    """Records the time functions on arguments and model fields of a type they cannot read.

    Ints too large for a float, text and None as counts, seconds and counts in a measure,
    timelines built without their checks whose fields hold text or None, and a `tl` that is not
    a Timeline. v0.4.0 raised OverflowError, TypeError or AttributeError for most of them.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: One record per call, a value or an error class and code.
    """
    measured = e8s.set_measures(
        e8s.new_timeline(e8s.TimelineMode.COUNTS, counts_per_minute=120.0),
        e8s.MeasureSetting(counts_per_measure=4.0),
    )
    off = e8s.new_timeline(e8s.TimelineMode.COUNTS, counts_per_minute=120.0)
    clock = measured.clock
    calls: list[tuple[Callable[..., Any], tuple[Any, ...]]] = []
    for value in (PAST_FLOAT, -PAST_FLOAT, "x", None):
        calls += [
            (e8s.count_to_seconds, (measured, value)),
            (e8s.seconds_to_count, (measured, value)),
            (e8s.tempo_at, (measured, value)),
            (e8s.seconds_per_count, (measured, value)),
            (e8s.describe_count, (measured, value)),
            (e8s.count_to_measure, (measured, value)),
            (e8s.count_to_measure, (off, value)),
            (e8s.measure_to_count, (measured, 2, value)),
            (clock.seconds_at, (value,)),
            (clock.count_at, (value,)),
            (clock.tempo_at, (value,)),
        ]
    tempo = e8s.TempoSection(at_count=0.0, counts_per_minute=120.0)
    unchecked = [
        e8s.Timeline.model_construct(
            **{"mode": e8s.TimelineMode.COUNTS, "tempos": (tempo,), **fields}
        )
        for fields in (
            {"mode": 5},
            {"tempos": (e8s.TempoSection.model_construct(at_count="x", counts_per_minute=1.0),)},
            {"holds": (e8s.Hold.model_construct(at_count=4.0, seconds=None, note=None),)},
            {"markers": (e8s.Marker.model_construct(label=5, at_count=1.0),)},
            {"total_counts": "x"},
            {
                "measures": e8s.MeasureSetting.model_construct(
                    counts_per_measure=4.0, start_measure=1, changes=((1.0,),)
                )
            },
            {
                "measures": e8s.MeasureSetting.model_construct(
                    counts_per_measure=4.0, start_measure="1", changes=()
                )
            },
        )
    ]
    for timeline in unchecked:
        calls += [
            (e8s.validate_timeline, (timeline,)),
            (e8s.count_to_seconds, (timeline, 1.0)),
            (e8s.count_to_measure, (timeline, 1.0)),
        ]
    for stranger in NON_TIMELINES:
        calls += [
            (e8s.count_to_seconds, (stranger, 1.0)),
            (e8s.count_to_measure, (stranger, 1.0)),
            (e8s.validate_timeline, (stranger,)),
        ]
    return {"calls": [kind_of(function, *args) for function, args in calls]}
