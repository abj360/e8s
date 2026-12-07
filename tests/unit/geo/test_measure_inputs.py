#!/usr/bin/env python3

"""
test_measure_inputs.py --- tests the inputs the measures read differently from v0.4.0, and the
nearest-neighbour and mirror-axis answers the compiled core gives

Contains:
    test_regression_mirror_gaps_reads_axis_numbers_as_the_geo_bindings_do: accepts Decimals
        and one-item arrays, masked or not
    test_regression_mirror_gaps_reads_axis_numbers_refusing_others: refuses text, None,
        complex numbers, longer arrays and masked values with SchemaError
    test_regression_mirror_gaps_refuses_an_axis_that_is_not_finite: refuses NaN and infinite
        axes with SchemaError
    test_regression_mirror_gaps_refuses_images_past_the_largest_float: raises GeometryError
        when a mirror image overflows
    test_regression_measures_refuse_nan_points: refuses a NaN coordinate with SchemaError in
        every measure
    test_regression_neighbour_measures_refuse_infinite_points: refuses an infinite coordinate
        with SchemaError where nearest neighbours are found
    test_regression_form_metrics_refuses_an_axis_search_past_the_largest_float: raises
        GeometryError when the mean x or a mirror image overflows
    test_unordered_gaps_ignore_which_equal_neighbour_is_met: gives duplicates a 0 gap and grid
        points their spacing
    test_symmetry_search_evaluates_scipys_points: evaluates the axes scipy's bounded search
        evaluates and reports its smallest error
"""

import math
from collections.abc import Callable
from decimal import Decimal
from typing import cast

import numpy as np
import numpy.ma as ma
import pytest

from e8s._core.geo import symmetry_search
from e8s.core.errors import GeometryError, SchemaError
from e8s.geo.measure import (
    bounds,
    centroid,
    distance_matrix,
    form_metrics,
    interval,
    length,
    mirror_gaps,
)

POINTS = np.array([[0.0, 0.0], [2.0, 0.0], [3.0, 1.0]])
MIRRORED_ABOUT_HALF = [1.0, 1.0, math.sqrt(5.0)]
GRID_SIDE = 6
SPACING_M = 0.5
OFF_CENTER = np.array([[3.0, 0.0], [5.0, 1.0], [7.0, 0.0]])
# Evaluations scipy 1.18's bounded minimize_scalar made for OFF_CENTER (v0.4.0 oracle).
SCIPY_EVALUATIONS = 14
SCIPY_FIRST_AXIS = 4.52786404500042


@pytest.mark.parametrize("axis", [Decimal("0.5"), np.array([0.5]), ma.masked_array([0.5])])
def test_regression_mirror_gaps_reads_axis_numbers_as_the_geo_bindings_do(axis: object) -> None:
    assert mirror_gaps(POINTS, cast("float", axis)).tolist() == MIRRORED_ABOUT_HALF


@pytest.mark.parametrize(
    "axis",
    ["0.5", None, complex(0.5, 0.0), np.array([0.5, 1.0]), ma.masked_array(0.5, mask=True)],
)
def test_regression_mirror_gaps_reads_axis_numbers_refusing_others(axis: object) -> None:
    with pytest.raises(SchemaError):
        mirror_gaps(POINTS, cast("float", axis))


@pytest.mark.parametrize("axis", [math.nan, math.inf, -math.inf])
def test_regression_mirror_gaps_refuses_an_axis_that_is_not_finite(axis: float) -> None:
    with pytest.raises(SchemaError, match="finite"):
        mirror_gaps(POINTS, axis)


def test_regression_mirror_gaps_refuses_images_past_the_largest_float() -> None:
    with pytest.raises(GeometryError, match="mirroring"):
        mirror_gaps(POINTS, 1e308)


@pytest.mark.parametrize(
    "measure",
    [
        length,
        centroid,
        bounds,
        interval,
        lambda pts: interval(pts, ordered=False),
        lambda pts: distance_matrix(pts, POINTS),
        lambda pts: mirror_gaps(pts, 0.0),
        form_metrics,
    ],
)
def test_regression_measures_refuse_nan_points(measure: Callable[[np.ndarray], object]) -> None:
    with pytest.raises(SchemaError, match="nan"):
        measure(np.array([[0.0, math.nan], [1.0, 1.0], [2.0, 0.0]]))


@pytest.mark.parametrize(
    "measure", [lambda pts: interval(pts, ordered=False), lambda pts: mirror_gaps(pts, 0.0)]
)
def test_regression_neighbour_measures_refuse_infinite_points(
    measure: Callable[[np.ndarray], object],
) -> None:
    with pytest.raises(SchemaError, match="finite"):
        measure(np.array([[0.0, math.inf], [1.0, 1.0]]))


def test_regression_form_metrics_refuses_an_axis_search_past_the_largest_float() -> None:
    with pytest.raises(GeometryError, match="mirroring"):
        form_metrics(np.array([[1e308, 0.0], [1e308, 1.0]]))


def test_unordered_gaps_ignore_which_equal_neighbour_is_met() -> None:
    grid = np.array([(x * SPACING_M, y * SPACING_M) for x in range(GRID_SIDE) for y in range(4)])
    assert set(interval(grid, ordered=False).gaps) == {SPACING_M}
    twins = np.array([[1.0, 1.0], [1.0, 1.0], [1.0, 1.0], [0.0, 0.0]])
    assert interval(twins, ordered=False).gaps == (0.0, 0.0, 0.0, math.sqrt(2.0))


def test_symmetry_search_evaluates_scipys_points() -> None:
    error, evaluated = symmetry_search(OFF_CENTER)
    assert evaluated.shape == (SCIPY_EVALUATIONS, 2)
    assert evaluated[0, 0] == SCIPY_FIRST_AXIS
    assert error == form_metrics(OFF_CENTER).symmetry_error
    assert error == min(evaluated[:, 1].min(), mirror_gaps(OFF_CENTER, 5.0).max())
