#!/usr/bin/env python3

"""
test_time_arguments.py --- tests that the time functions refuse unusable arguments with e8s errors

Contains:
    test_regression_measure_to_count_refuses_an_int_past_float_range_as_time_range: refuses a
        count in measure of 10**400 with TimeRangeError, as v0.4.0 did, never OverflowError
    test_regression_time_functions_raise_only_e8s_errors: answers or raises an E8sError for
        ints past float range, NaN, infinities, bools, text and None, never a built-in error
    test_regression_unchecked_models_raise_schema_error_for_wrong_types: refuses a timeline
        built without its model's checks whose fields have the wrong types with SchemaError
    test_regression_unchecked_mode_hint_names_the_modes: a mode that is not text gets the hint
        that names counts, seconds and cues, as an unknown text mode does
    test_regression_time_functions_refuse_a_non_timeline: refuses a `tl` that is not a Timeline
        with one SchemaError, never AttributeError or the part cache's message
    test_regression_batches_refuse_text_and_bytes: refuses counts or seconds given as text or
        bytes, alone or as items, never converting them
    test_batches_read_sequences_and_arrays_of_ints_and_floats: converts lists, tuples and
        numeric arrays, contiguous or not, as the one-value functions convert each item
    test_regression_numeric_arrays_convert_as_float64_without_iterating: converts bool, int,
        uint and float arrays as numpy casts them to float64, never item by item
    test_regression_batches_refuse_nan_and_non_numeric_arrays: refuses NaN in a float32 array,
        and text, bytes, object and 2-D arrays, with SchemaError
    test_regression_batches_refuse_masked_arrays_and_values: refuses a masked array, with or
        without masked entries, and a sequence holding a masked value, never reading under the
        mask
    test_batches_read_lists_of_numpy_scalars: converts lists of numpy float and int scalars as
        the float64 conversion of their values
    test_regression_scalar_functions_refuse_masked_values_without_warning: refuses
        numpy.ma.masked and masked 0-d arrays and elements as counts or seconds with SchemaError,
        before numpy can warn, and reads an unmasked 0-d masked array as its value
"""

import math
import warnings
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from e8s._core import time as core_time
from e8s._core.time import (
    count_to_measure,
    count_to_seconds,
    describe_count,
    measure_to_count,
    seconds_per_count,
    seconds_to_count,
    tempo_at,
    validate_timeline,
)
from e8s.core.errors import E8sError, SchemaError, TimeRangeError
from e8s.time.models import Hold, Marker, MeasureSetting, TempoSection, Timeline, TimelineMode
from e8s.time.timeline import new_timeline, set_measures

PAST_FLOAT = 10**400
UNUSABLE = (PAST_FLOAT, -PAST_FLOAT, 2**70, True, "x", None, math.nan, math.inf, -math.inf, 1e308)
MEASURED = set_measures(
    new_timeline(TimelineMode.COUNTS, counts_per_minute=120.0),
    MeasureSetting(counts_per_measure=4.0),
)
# Any: each call passes one deliberately mistyped argument.
CALLS: dict[str, Callable[[Any], object]] = {
    "count_to_seconds": lambda v: count_to_seconds(MEASURED, v),
    "seconds_to_count": lambda v: seconds_to_count(MEASURED, v),
    "tempo_at": lambda v: tempo_at(MEASURED, v),
    "seconds_per_count": lambda v: seconds_per_count(MEASURED, v),
    "describe_count": lambda v: describe_count(MEASURED, v),
    "count_to_measure": lambda v: count_to_measure(MEASURED, v),
    "measure_to_count_count": lambda v: measure_to_count(MEASURED, 2, v),
    "measure_to_count_measure": lambda v: measure_to_count(MEASURED, v),
    "clock_seconds_at": lambda v: MEASURED.clock.seconds_at(v),
    "clock_count_at": lambda v: MEASURED.clock.count_at(v),
    "clock_tempo_at": lambda v: MEASURED.clock.tempo_at(v),
    "count_to_seconds_batch": lambda v: core_time.count_to_seconds_batch(MEASURED, [v]),
    "seconds_to_count_batch": lambda v: core_time.seconds_to_count_batch(MEASURED, [v]),
}


def test_regression_measure_to_count_refuses_an_int_past_float_range_as_time_range() -> None:
    for count_in_measure in (PAST_FLOAT, -PAST_FLOAT):
        with pytest.raises(TimeRangeError):
            measure_to_count(MEASURED, 2, count_in_measure)


@pytest.mark.parametrize("name", sorted(CALLS))
def test_regression_time_functions_raise_only_e8s_errors(name: str) -> None:
    for value in UNUSABLE:
        try:
            CALLS[name](value)
        except E8sError:
            continue


# Any: model_construct skips validation, so the fields hold values a model would refuse.
def _built(model: Any, **fields: Any) -> Any:
    return model.model_construct(**fields)


def _unchecked(**fields: Any) -> Timeline:
    tempo = TempoSection(at_count=0.0, counts_per_minute=120.0)
    built: Timeline = _built(
        Timeline, **{"mode": TimelineMode.COUNTS, "tempos": (tempo,), **fields}
    )
    return built


def _checks(timeline: Timeline) -> object:
    return validate_timeline(timeline)


def _labels(timeline: Timeline) -> object:
    return count_to_measure(timeline, 1.0)


def _seconds(timeline: Timeline) -> object:
    return count_to_seconds(timeline, 1.0)


@pytest.mark.parametrize(
    ("fields", "readers"),
    [
        ({"mode": 5}, (_checks, _seconds)),
        (
            {"tempos": (_built(TempoSection, at_count="x", counts_per_minute=120.0),)},
            (_checks, _seconds),
        ),
        ({"holds": (_built(Hold, at_count=4.0, seconds=None),)}, (_checks, _seconds)),
        ({"markers": (_built(Marker, label=5, at_count=1.0),)}, (_checks,)),
        ({"total_counts": "x"}, (_checks,)),
        (
            {"measures": _built(MeasureSetting, counts_per_measure=4.0, changes=((1.0,),))},
            (_checks, _labels),
        ),
        (
            {"measures": _built(MeasureSetting, counts_per_measure=4.0, start_measure="1")},
            (_labels,),
        ),
    ],
)
def test_regression_unchecked_models_raise_schema_error_for_wrong_types(
    fields: dict[str, Any], readers: tuple[Callable[[Timeline], object], ...]
) -> None:
    timeline = _unchecked(**fields)
    for read in readers:
        with pytest.raises(SchemaError):
            read(timeline)


@pytest.mark.parametrize("mode", [5, None, "beats"])
@pytest.mark.parametrize("read", [_checks, _seconds])
def test_regression_unchecked_mode_hint_names_the_modes(
    mode: object, read: Callable[[Timeline], object]
) -> None:
    with pytest.raises(SchemaError) as raised:
        read(_unchecked(mode=mode))
    assert raised.value.hint == "use a TimelineMode: counts, seconds or cues"
    assert raised.value.message == f"timeline mode {mode!r} is not counts, seconds or cues"


class _Plain:
    """Stands in for an object that has none of a Timeline's fields."""


NON_TIMELINES = (5, None, "counts", {"mode": "counts"}, _Plain(), SimpleNamespace(mode="counts"))
# Any: each call passes a deliberately mistyped timeline.
TIMELINE_CALLS: dict[str, Callable[[Any], object]] = {
    "compile_clock": core_time.compile_clock,
    "tempo_at": lambda tl: tempo_at(tl, 1.0),
    "count_to_seconds": lambda tl: count_to_seconds(tl, 1.0),
    "seconds_to_count": lambda tl: seconds_to_count(tl, 1.0),
    "seconds_per_count": lambda tl: seconds_per_count(tl, 1.0),
    "describe_count": lambda tl: describe_count(tl, 1.0),
    "count_to_seconds_batch": lambda tl: core_time.count_to_seconds_batch(tl, [1.0]),
    "seconds_to_count_batch": lambda tl: core_time.seconds_to_count_batch(tl, [1.0]),
    "count_to_measure": lambda tl: count_to_measure(tl, 1.0),
    "measure_to_count": lambda tl: measure_to_count(tl, 2),
    "validate_timeline": validate_timeline,
}


@pytest.mark.parametrize("name", sorted(TIMELINE_CALLS))
def test_regression_time_functions_refuse_a_non_timeline(name: str) -> None:
    for value in NON_TIMELINES:
        with pytest.raises(SchemaError) as raised:
            TIMELINE_CALLS[name](value)
        found = type(value).__name__
        assert raised.value.message == f"tl must be a Timeline, got {found}", value
        assert raised.value.hint == "pass a Timeline"
        assert raised.value.context == {"field": "tl", "type": found}


BATCHES: dict[str, Callable[[Any], object]] = {
    "count_to_seconds_batch": lambda values: core_time.count_to_seconds_batch(MEASURED, values),
    "seconds_to_count_batch": lambda values: core_time.seconds_to_count_batch(MEASURED, values),
}
TEXT_BATCHES = ("8", b"8", bytearray(b"8"), ["8"], [b"8"], np.array(["8"]), np.array([b"8"]))


@pytest.mark.parametrize("name", sorted(BATCHES))
def test_regression_batches_refuse_text_and_bytes(name: str) -> None:
    for values in TEXT_BATCHES:
        with pytest.raises(SchemaError):
            BATCHES[name](values)


def test_batches_read_sequences_and_arrays_of_ints_and_floats() -> None:
    every_other = np.array([2.0, -1.0, 8.0, -1.0])[::2]
    for values in ([2, 8], (2.0, 8.0), np.array([2, 8]), np.array([2.0, 8.0]), every_other):
        found = core_time.count_to_seconds_batch(MEASURED, values)
        assert found.tolist() == [count_to_seconds(MEASURED, 2.0), count_to_seconds(MEASURED, 8.0)]


class _NoIteration(np.ndarray):
    """Stands in for an array that fails when read item by item."""

    def __iter__(self) -> Any:
        raise AssertionError("a numeric array is cast in one step, never iterated")


NUMERIC_ARRAYS = (
    np.arange(100_000, dtype=np.int64) * 7_919,
    np.array([2**63 - 1, 2**53 + 1, 0], dtype=np.int64),
    np.array([2**64 - 1, 2**53 + 1, 0], dtype=np.uint64),
    np.array([3, 4, 127], dtype=np.int8),
    np.array([1.5, 1e30, 0.25], dtype=np.float32),
    np.array([True, False, True]),
    np.arange(8, dtype=">i8"),
    np.arange(12, dtype=np.int32)[::3],
)


@pytest.mark.parametrize("name", sorted(BATCHES))
def test_regression_numeric_arrays_convert_as_float64_without_iterating(name: str) -> None:
    for values in NUMERIC_ARRAYS:
        expected = np.asarray(BATCHES[name](values.astype(np.float64)))
        found = np.asarray(BATCHES[name](values.view(_NoIteration)))
        assert np.array_equal(found.view(np.int64), expected.view(np.int64)), values.dtype


@pytest.mark.parametrize("name", sorted(BATCHES))
def test_regression_batches_refuse_nan_and_non_numeric_arrays(name: str) -> None:
    refused = (
        np.array([1.0, np.nan], dtype=np.float32),
        np.array([1, "8"], dtype=object),
        np.array(["8"]),
        np.array([b"8"]),
        np.ones((2, 2)),
        np.ones((2, 2), dtype=np.int64),
    )
    for values in refused:
        with pytest.raises(SchemaError):
            BATCHES[name](values)


MASKED_HINT = "fill or drop masked values first, e.g. arr.filled(...)"
MASKED_BATCHES = (
    np.ma.array([2, 8], dtype=np.int64),
    np.ma.array([2, 8], mask=[False, True], dtype=np.int64),
    np.ma.array([2.0, 8.0]),
    np.ma.array([2.0, 8.0], mask=[True, False]),
    np.ma.array([2.0, 8.0], dtype=np.float32, mask=[False, True]),
    [2.0, np.ma.masked],
    [np.float64(2.0), np.float64(3.0), np.ma.masked],
    [np.int64(2), np.ma.array(3.0)],
    (np.ma.masked,),
    np.array([2.0, np.ma.masked], dtype=object),
)


@pytest.mark.parametrize("name", sorted(BATCHES))
def test_regression_batches_refuse_masked_arrays_and_values(name: str) -> None:
    for values in MASKED_BATCHES:
        with pytest.raises(SchemaError) as raised:
            BATCHES[name](values)
        assert raised.value.hint == MASKED_HINT, values


def test_batches_read_lists_of_numpy_scalars() -> None:
    for values in (np.arange(1_000, dtype=np.float64) * 0.25, np.arange(1_000) * 7):
        expected = core_time.count_to_seconds_batch(MEASURED, values.astype(np.float64))
        # Any: numpy scalars stand where the stub names floats.
        scalars: list[Any] = list(values)
        found = core_time.count_to_seconds_batch(MEASURED, scalars)
        assert np.array_equal(found.view(np.int64), expected.view(np.int64))


MASKED_SCALARS = (
    np.ma.masked,
    np.ma.array(8.0, mask=True),
    np.ma.array([8.0, 2.0], mask=[True, False])[0],
)
SCALAR_CALLS = sorted(
    name for name in CALLS if not name.endswith("_batch") and name != "measure_to_count_measure"
)


@pytest.mark.parametrize("name", SCALAR_CALLS)
def test_regression_scalar_functions_refuse_masked_values_without_warning(name: str) -> None:
    for value in MASKED_SCALARS:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with pytest.raises(SchemaError) as raised:
                CALLS[name](value)
        assert raised.value.hint == MASKED_HINT, value
        assert caught == []
    assert CALLS[name](np.ma.array(2.0)) == CALLS[name](2.0)
