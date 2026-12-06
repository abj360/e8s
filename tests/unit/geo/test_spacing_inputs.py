#!/usr/bin/env python3

"""
test_spacing_inputs.py --- tests how spacing reads counts, numbers, NaN and a float32 gap

Contains:
    test_regression_spacing_counts_are_read_as_indexes: refuses real, fractional and negative
        counts, and takes ints, numpy ints, bools and 0-d integer arrays
    test_regression_spacing_counts_past_any_allocation_raise_memory_error: raises MemoryError
        for a 2**70-row block, not numpy's ValueError
    test_regression_spacing_reads_numbers_as_the_geo_bindings_do: takes Decimals and one-item
        arrays, refuses text, masked values and pairs of other than two numbers
    test_regression_space_along_refuses_non_finite_ends: raises SpacingError for an infinite
        start or end and SchemaError for a NaN one
    test_regression_spacing_refuses_nan_points: raises SchemaError for a NaN candidate, radius or
        origin instead of returning NaN spots
    test_regression_scatter_reads_a_float32_gap_as_float64: scatters with a float32 gap exactly
        as with the same float64 gap
    test_regression_space_along_wraps_a_huge_start_onto_a_closed_curve: spaces 4 spots evenly
        round a circle from a start of 1e17 m or 1e308 m instead of stacking them on one point
    test_regression_space_along_refuses_a_negative_start_on_an_open_curve: raises SpacingError
        instead of stacking spots on the curve's first point
    test_regression_space_by_interval_refuses_a_negative_start_on_an_open_curve: raises
        SpacingError instead of stacking spots on the curve's first point
    test_regression_space_with_gaps_refuses_a_gap_that_steps_back: raises SpacingError for a
        negative gap larger than the even step instead of stacking or reversing spots
    test_regression_scatter_locates_nested_parts_by_crossing_parity: keeps only its seed when
        an invalid area's nested parts both hold it, where v0.4.0's GEOS kept 166 samples
"""

import math
from decimal import Decimal
from typing import cast

import numpy as np
import numpy.ma as ma
import pytest
import shapely

from e8s.core.errors import SchemaError, SpacingError
from e8s.core.util import approx_equal
from e8s.geo.regions import region
from e8s.geo.shapes import circle, line
from e8s.geo.spacing import (
    block,
    concentric,
    distribute_on_points,
    fill,
    scatter,
    space_along,
    space_by_interval,
    space_with_gaps,
)

LINE = line((0.0, 0.0), (10.0, 0.0))
SQUARE = region([(0, 0), (10, 0), (10, 10), (0, 10)])
CANDIDATES = [(0.0, 0.0), (1.0, 0.0), (9.0, 0.0)]
HUGE_COUNT = 2**70
RING_SPOTS = 4
NESTED_GAP_M = 0.6


@pytest.mark.parametrize("count", [3.0, np.float32(3.0), 2.5, math.nan, np.array([3]), -1])
def test_regression_spacing_counts_are_read_as_indexes(count: object) -> None:
    """Refuses counts that are not indexes, which v0.4.0 rounded, sliced or leaked as TypeError."""
    for call in (
        lambda: fill(SQUARE, 1.0, n=cast(int, count)),
        lambda: block((0.0, 0.0), cast(int, count), 2, 1.0),
        lambda: concentric((0.0, 0.0), [1.0], [cast(int, count)]),
        lambda: distribute_on_points(CANDIDATES, cast(int, count)),
    ):
        with pytest.raises(SpacingError):
            call()
    for index in (2, np.int64(2), np.array(2), True):
        assert len(distribute_on_points(CANDIDATES, cast(int, index))) == int(index)


def test_regression_spacing_counts_past_any_allocation_raise_memory_error() -> None:
    """Raises MemoryError for counts no allocation can hold, where v0.4.0 raised ValueError."""
    with pytest.raises(MemoryError):
        block((0.0, 0.0), HUGE_COUNT, 2, 1.0)
    with pytest.raises(MemoryError):
        concentric((0.0, 0.0), [1.0], [HUGE_COUNT])


def test_regression_spacing_reads_numbers_as_the_geo_bindings_do() -> None:
    """Takes Decimals and one-item arrays as numbers; refuses text, masks and odd-sized pairs."""
    assert len(space_along(LINE, 3, start=cast(float, Decimal(1)))) == 3
    ring = circle((0, 0), 1.0)
    assert len(space_along(ring, 3, start=cast(float, np.array([1.0])), end=2.0)) == 3
    for start in ("1", None, ma.masked_array(1.0, mask=True)):
        with pytest.raises(SchemaError):
            space_along(LINE, 3, start=cast(float, start))
    for pair in ((0.5,), (0.5, 0.5, 1.0)):
        with pytest.raises(SchemaError):
            block(cast(tuple[float, float], pair), 2, 2, 1.0)
        with pytest.raises(SchemaError):
            concentric(cast(tuple[float, float], pair), [1.0], [4])


def _spaced_to(bound: str, value: float) -> object:
    if bound == "start":
        return space_along(LINE, 3, start=value)
    return space_along(LINE, 3, end=value)


@pytest.mark.parametrize("bound", ["start", "end"])
def test_regression_space_along_refuses_non_finite_ends(bound: str) -> None:
    """Raises SpacingError for an infinite start or end and SchemaError for a NaN one."""
    for value in (math.inf, -math.inf):
        with pytest.raises(SpacingError, match=bound):
            _spaced_to(bound, value)
    with pytest.raises(SchemaError):
        _spaced_to(bound, math.nan)


def test_regression_spacing_refuses_nan_points() -> None:
    """Raises SchemaError for NaN candidates, radii and origins instead of NaN spots."""
    with pytest.raises(SchemaError):
        distribute_on_points([(0.0, 0.0), (math.nan, 0.0), (9.0, 0.0)], 2)
    with pytest.raises(SchemaError):
        concentric((0.0, 0.0), [math.nan], [4])
    with pytest.raises(SchemaError):
        block((math.nan, 0.0), 2, 2, 1.0)


def test_regression_scatter_reads_a_float32_gap_as_float64() -> None:
    """Scatters with a float32 gap as with the float64 gap it holds, not with float32 radii."""
    narrow = scatter(SQUARE, 3, cast(float, np.float32(1.5)), 2)
    assert np.array_equal(narrow, scatter(SQUARE, 3, 1.5, 2))


@pytest.mark.parametrize("start", [1e17, 1e308, -1e17])
def test_regression_space_along_wraps_a_huge_start_onto_a_closed_curve(start: float) -> None:
    """Wraps a start far past a closed curve's length onto its loop before spacing from it."""
    spots = space_along(circle((0.0, 0.0), 1.0), RING_SPOTS, start=start)
    gaps = np.linalg.norm(spots - np.roll(spots, -1, axis=0), axis=1)
    assert approx_equal(gaps, [math.sqrt(2.0)] * RING_SPOTS, abs_tol=1e-9)


@pytest.mark.parametrize("start", [-10.0, -1e-9])
def test_regression_space_along_refuses_a_negative_start_on_an_open_curve(start: float) -> None:
    """Refuses a start before an open curve's first point, as an end past its last is refused."""
    with pytest.raises(SpacingError, match="start"):
        space_along(LINE, 3, start=start)
    assert len(space_along(circle((0.0, 0.0), 1.0), 3, start=start)) == 3


def test_regression_scatter_locates_nested_parts_by_crossing_parity() -> None:
    """Keeps only its seed when an invalid area's parts nest and the seed lies in both.

    A point inside a part and a part nested in it is inside two rings, which crossing parity
    puts outside on every query, so no candidate around the seed fits. v0.4.0's prepared GEOS
    geometry answered its first query with union semantics, accepted a candidate there and
    kept 166 samples for this seed.
    """
    nested = shapely.MultiPolygon([shapely.box(0, 0, 10, 10), shapely.box(3, 3, 7, 7)])
    with pytest.raises(SpacingError) as refused:
        scatter(nested, 2, NESTED_GAP_M, 0)
    assert refused.value.context["max_fit"] == 1


@pytest.mark.parametrize("start", [-4.0, -1e-9])
def test_regression_space_by_interval_refuses_a_negative_start_on_an_open_curve(
    start: float,
) -> None:
    """Refuses a start before an open curve's first point, as space_along does."""
    with pytest.raises(SpacingError, match="start"):
        space_by_interval(LINE, 3.0, start=start)
    assert len(space_by_interval(circle((0.0, 0.0), 1.0), 1.0, start=start)) >= 1


@pytest.mark.parametrize(("n", "gaps"), [(3, [(0, -30.0)]), (4, [(0, -8.0)]), (4, [(1, -5.0)])])
def test_regression_space_with_gaps_refuses_a_gap_that_steps_back(
    n: int, gaps: list[tuple[int, float]]
) -> None:
    """Refuses a negative gap that would move the next spot back past the one before it."""
    with pytest.raises(SpacingError, match="back"):
        space_with_gaps(LINE, n, gaps)
    with pytest.raises(SpacingError, match="back"):
        space_with_gaps(circle((0.0, 0.0), 1.0), n, gaps)
    assert len(space_with_gaps(LINE, 4, [(1, -1.0)])) == 4
