#!/usr/bin/env python3

"""
test_sheet_core.py --- tests that the compiled bounds tests read each ring set once and read
points strictly, and that the compiled similarity fit returns a fresh float64 matrix

Contains:
    cache_delta(): returns how far the bounds cache's counters moved since a snapshot
    test_regression_on_surface_reads_each_outline_once: 1,000 tests on one sheet read its
        outline once
    test_regression_walkable_reads_each_region_once: 1,000 tests read the walkable region once,
        and a sheet sharing that region reuses it
    test_an_equal_but_distinct_sheet_reads_its_own_outline: an equal copy is its own entry
    test_a_collected_sheet_leaves_the_bounds_cache: the entry goes when the sheet does
    test_bounds_reject_nan_points_with_schema_error: a NaN coordinate is refused, not outside
    test_bounds_refuse_points_that_are_not_pairs_of_numbers: three numbers, nested pairs,
        masked entries, arrays that are not 0-d bools, ints or floats, text, None and an int too
        large for a float raise SchemaError
    test_bounds_keep_infinite_points_outside: an infinite coordinate is off the sheet
    test_regression_bounds_read_zero_d_arrays_as_float_does: 0-d real arrays are coordinates
    test_regression_bounds_refuse_mappings: a dict is refused, never read through its keys
    test_similarity_fit_returns_a_fresh_float64_matrix: each fit is a new writable (3, 3) array
"""

import decimal
import gc
import math
from collections.abc import Callable

import numpy as np
import pytest

from e8s._core import sheet as core_sheet
from e8s._core.sheet import on_surface, similarity_fit, walkable
from e8s.core.errors import SchemaError
from e8s.core.types import Region
from e8s.sheet.templates import blank_sheet

CALLS = 1_000
HOLE = ((-1.0, 1.0), (1.0, 1.0), (1.0, 2.0), (-1.0, 2.0))
SRC = [[0.0, 0.0], [1.0, 0.0]]
DST = [[0.0, 1.0], [2.0, 1.0]]
BOUNDS_TESTS: tuple[Callable[..., bool], ...] = (on_surface, walkable)
FIT: Callable[..., np.ndarray] = similarity_fit


def cache_delta(before: dict[str, int]) -> dict[str, int]:
    """Returns how far the bounds cache's counters moved since a snapshot.

    Args:
        before: The `_cache_stats()` taken before the calls.

    Returns:
        delta: The change in `hits`, `misses` and `entries`.
    """
    after = core_sheet._cache_stats()
    return {key: after[key] - before[key] for key in ("hits", "misses", "entries")}


def test_regression_on_surface_reads_each_outline_once() -> None:
    sheet = blank_sheet(10.0, 6.0)
    before = core_sheet._cache_stats()
    for call in range(CALLS):
        assert on_surface(sheet, (float(call % 7) - 3.0, 3.0))
    assert cache_delta(before) == {"hits": CALLS - 1, "misses": 1, "entries": 1}


def test_regression_walkable_reads_each_region_once() -> None:
    sheet = blank_sheet(10.0, 6.0)
    holed = sheet.replace(walkable=Region(exterior=sheet.outline, holes=(HOLE,)))
    twin = holed.replace(name="twin")
    assert twin.walkable is holed.walkable
    before = core_sheet._cache_stats()
    for _ in range(CALLS):
        assert not walkable(holed, (0.0, 1.5))
    assert walkable(twin, (0.0, 0.5))
    assert cache_delta(before) == {"hits": CALLS, "misses": 1, "entries": 1}


def test_an_equal_but_distinct_sheet_reads_its_own_outline() -> None:
    sheet = blank_sheet(10.0, 6.0)
    copy = sheet.replace()
    assert copy == sheet
    assert copy is not sheet
    before = core_sheet._cache_stats()
    on_surface(sheet, (0.0, 0.0))
    on_surface(copy, (0.0, 0.0))
    assert cache_delta(before) == {"hits": 0, "misses": 2, "entries": 2}


def test_a_collected_sheet_leaves_the_bounds_cache() -> None:
    sheet = blank_sheet(12.0, 6.0)
    on_surface(sheet, (1.0, 1.0))
    gc.collect()
    before = core_sheet._cache_stats()
    del sheet
    gc.collect()
    assert cache_delta(before)["entries"] == -1


@pytest.mark.parametrize("p", [(math.nan, 1.0), (1.0, math.nan), np.array([math.nan, 0.0])])
def test_bounds_reject_nan_points_with_schema_error(p: object) -> None:
    sheet = blank_sheet(10.0, 6.0)
    for test in BOUNDS_TESTS:
        with pytest.raises(SchemaError) as info:
            test(sheet, p)
        assert info.value.code == "SCHEMA"
        assert info.value.hint


@pytest.mark.parametrize(
    "p",
    [
        (1.0, 2.0, 3.0),
        ((1.0, 2.0),),
        np.array([[1.0, 2.0]]),
        "ab",
        ("1", "2"),
        None,
        (1.0,),
        (10**400, 0.0),
        [[1.0], [2.0]],
        np.array([[1.0], [2.0]]),
        np.ma.array([1.0, 2.0], mask=[False, True]),
        (np.ma.masked, 1.0),
        (np.array([1.0]), 2.0),
        (np.array(1.0 + 2.0j), 2.0),
        (np.array(decimal.Decimal("1.5"), dtype=object), 2.0),
        (np.array(1.5, dtype=object), 2.0),
        (np.array("1.5"), 2.0),
        (np.array(np.timedelta64(1, "s")), 2.0),
        (np.ma.array(1.0, mask=True), 2.0),
    ],
)
def test_bounds_refuse_points_that_are_not_pairs_of_numbers(p: object) -> None:
    sheet = blank_sheet(10.0, 6.0)
    for test in BOUNDS_TESTS:
        with pytest.raises(SchemaError) as info:
            test(sheet, p)
        assert info.value.hint


@pytest.mark.parametrize("p", [(math.inf, 1.0), (0.0, -math.inf), (math.inf, math.inf)])
def test_bounds_keep_infinite_points_outside(p: tuple[float, float]) -> None:
    sheet = blank_sheet(10.0, 6.0)
    assert not on_surface(sheet, p)
    assert not walkable(sheet, p)


@pytest.mark.parametrize(
    "p",
    [
        (np.array(1.0), np.array(2.0)),
        (np.array(1), np.array(2, dtype=np.uint8)),
        (np.array(1, dtype=np.bool_), np.array(2.0, dtype=np.float32)),
        (np.ma.array(1.0), 2.0),
    ],
)
def test_regression_bounds_read_zero_d_arrays_as_float_does(p: tuple[object, object]) -> None:
    sheet = blank_sheet(10.0, 6.0)
    for test in BOUNDS_TESTS:
        assert test(sheet, p) is True
        assert test(sheet, (np.array(-6.0), np.array(1.0))) is False


@pytest.mark.parametrize("p", [{0: 1.0, 1: 2.0}, {1.0: "a", 2.0: "b"}])
def test_regression_bounds_refuse_mappings(p: dict[object, object]) -> None:
    sheet = blank_sheet(10.0, 6.0)
    for test in BOUNDS_TESTS:
        with pytest.raises(SchemaError) as info:
            test(sheet, p)
        assert info.value.code == "SCHEMA"
        assert "pair of numbers" in info.value.message


def test_similarity_fit_returns_a_fresh_float64_matrix() -> None:
    first, second = similarity_fit(np.array(SRC), np.array(DST)), FIT(SRC, DST)
    assert first is not second
    assert first.dtype == np.float64
    assert first.shape == (3, 3)
    assert first.flags.writeable
    assert first.flags.c_contiguous
    assert first.tolist() == [[2.0, 0.0, 0.0], [0.0, 2.0, 1.0], [0.0, 0.0, 1.0]]
    first[0, 0] = 7.0
    assert second[0, 0] == 2.0
