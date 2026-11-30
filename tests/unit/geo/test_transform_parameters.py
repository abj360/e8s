#!/usr/bin/env python3

"""
test_transform_parameters.py --- tests how transforms, snapping and matrix builders read numbers

Contains:
    test_regression_one_element_arrays_are_read_as_numbers: an array holding one real number is
        read as that number, as v0.4.0 read it for snap, expand, contract, set_interval and
        interpolate_forms; an array of two numbers raises SchemaError
    test_regression_parameters_that_are_not_real_raise_schema_error: None, complex numbers and
        lists raise SchemaError where v0.4.0 raised TypeError or ValueError, or built an object
        matrix
    test_regression_masked_values_raise_schema_error: a masked number is refused with
        SchemaError, as NaN is, instead of being read as the data under the mask
    test_regression_masked_points_and_matrices_read_their_data: points and matrices with masked
        values are read as their data, as v0.4.0's np.asarray read them
    test_regression_object_arrays_of_one_number_are_read_as_numbers: an object array holding one
        real number (a Fraction, Decimal, int, float or bool) is read as it, as v0.4.0 read it
        for snap and set_interval; text, None and nested arrays raise SchemaError
    test_regression_fraction_and_float32_parameters_give_float64_results: a Fraction gives
        float64 points where v0.4.0 gave an object array, and a float32 interval respaces as the
        same float64 interval does
"""

from collections.abc import Callable
from decimal import Decimal
from fractions import Fraction

import numpy as np
import pytest

from e8s.choreo import set_snapping, set_transforms
from e8s.core.errors import SchemaError
from e8s.core.util import approx_equal
from e8s.geo import affine, transforms

POINTS = np.array([[0.0, 0.0], [3.0, 1.0], [1.0, 4.0]])
FAR = (100.0, 0.0)
ONE_ELEMENT = (np.array([0.5]), np.array([[0.5]]), np.ma.array([0.5]))


def loose(function: Callable[..., object]) -> Callable[..., object]:
    """Returns `function` typed to take any arguments, for calls that pass other types."""
    return function


def _same(left: object, right: object) -> bool:
    return bool(np.array_equal(np.asarray(left), np.asarray(right)))


@pytest.mark.parametrize("half", ONE_ELEMENT, ids=["shape_1", "shape_1x1", "masked_1"])
def test_regression_one_element_arrays_are_read_as_numbers(half: np.ndarray) -> None:
    """Reads a one-number array as its number; the core refused it with SchemaError."""
    result = loose(set_snapping.snap)(POINTS, half)
    assert isinstance(result, tuple)
    snapped, report = result
    expected, expected_report = set_snapping.snap(POINTS, 0.5)
    assert _same(snapped, expected)
    assert report == expected_report
    assert _same(loose(set_transforms.expand)(POINTS, half), set_transforms.expand(POINTS, 0.5))
    contracted = loose(set_transforms.contract)(POINTS, half, about=FAR)
    assert _same(contracted, set_transforms.contract(POINTS, 0.5, about=FAR))
    respaced = loose(set_transforms.set_interval)(POINTS, half * 2)
    assert _same(respaced, set_transforms.set_interval(POINTS, 1.0))
    blended = loose(transforms.interpolate_forms)(POINTS, POINTS[::-1], half)
    assert _same(blended, transforms.interpolate_forms(POINTS, POINTS[::-1], 0.5))
    turned = loose(affine.rotation_matrix)(half * 60, (0.0, 0.0))
    assert _same(turned, affine.rotation_matrix(30.0, (0.0, 0.0)))
    with pytest.raises(SchemaError, match="one number"):
        loose(affine.rotation_matrix)(np.array([30.0, 30.0]), (0.0, 0.0))


NOT_REAL = (None, complex(1.0, 1.0), [1.0])
NOT_REAL_CALLS: tuple[Callable[[object], object], ...] = (
    lambda v: loose(affine.rotation_matrix)(v, (0.0, 0.0)),
    lambda v: loose(affine.skew_matrix)(v, 0.0, (0.0, 0.0)),
    lambda v: loose(affine.transform_facing)(v, np.eye(3)),
    lambda v: loose(affine.translation_matrix)(v, 0.0),
    lambda v: loose(set_transforms.shift)(POINTS, v, 0.0),
    lambda v: loose(set_snapping.align)(POINTS, "x", v),
)


@pytest.mark.parametrize("value", NOT_REAL, ids=["none", "complex", "list"])
@pytest.mark.parametrize("call", NOT_REAL_CALLS)
def test_regression_parameters_that_are_not_real_raise_schema_error(
    call: Callable[[object], object], value: object
) -> None:
    """Refuses with SchemaError; v0.4.0 raised TypeError or ValueError, or built object arrays."""
    with pytest.raises(SchemaError, match="real number"):
        call(value)


def test_regression_fraction_and_float32_parameters_give_float64_results() -> None:
    """Gives float64 results; v0.4.0 kept Fractions in object arrays and rounded in float32."""
    blended = np.asarray(loose(transforms.interpolate_forms)(POINTS, POINTS[::-1], Fraction(1, 2)))
    assert blended.dtype == np.float64
    shifted = np.asarray(loose(set_transforms.shift)(POINTS, Fraction(1, 2), 0.0))
    assert shifted.dtype == np.float64
    assert approx_equal(shifted, POINTS + np.array([0.5, 0.0]))
    narrow = loose(set_transforms.set_interval)(POINTS, np.float32(0.3))
    assert _same(narrow, set_transforms.set_interval(POINTS, float(np.float32(0.3))))


MASKED_HALF = np.ma.array([0.5], mask=[True])
MASKED_CALLS: tuple[Callable[[], object], ...] = (
    lambda: loose(set_snapping.snap)(POINTS, MASKED_HALF),
    lambda: loose(set_transforms.expand)(POINTS, MASKED_HALF),
    lambda: loose(set_transforms.set_interval)(POINTS, MASKED_HALF),
    lambda: loose(affine.rotation_matrix)(MASKED_HALF, (0.0, 0.0)),
    lambda: loose(set_snapping.align)(POINTS, "x", MASKED_HALF),
)


@pytest.mark.parametrize("call", MASKED_CALLS)
def test_regression_masked_values_raise_schema_error(call: Callable[[], object]) -> None:
    """Refuses a masked number as invalid; the core read the value under the mask."""
    with pytest.raises(SchemaError, match="masked"):
        call()


def _objects(*items: object) -> np.ndarray:
    held = np.empty(len(items), dtype=object)
    for index, item in enumerate(items):
        held[index] = item
    return held


def test_regression_object_arrays_of_one_number_are_read_as_numbers() -> None:
    """Reads a one-item object array of a number; the core refused every object array."""
    for half in (_objects(Fraction(1, 2)), _objects(Decimal("0.5")), _objects(0.5)):
        result = loose(set_snapping.snap)(POINTS, half)
        assert isinstance(result, tuple)
        assert _same(result[0], set_snapping.snap(POINTS, 0.5)[0])
        respaced = loose(set_transforms.set_interval)(POINTS, half)
        assert _same(respaced, set_transforms.set_interval(POINTS, 0.5))
    assert _same(
        loose(set_transforms.expand)(POINTS, _objects(1)), set_transforms.expand(POINTS, 1.0)
    )
    assert _same(
        loose(affine.rotation_matrix)(_objects(np.True_), (0.0, 0.0)),
        affine.rotation_matrix(1.0, (0.0, 0.0)),
    )
    for refused in (_objects("30"), _objects(None), _objects(np.array([30.0])), _objects(1.0, 2.0)):
        with pytest.raises(SchemaError):
            loose(affine.rotation_matrix)(refused, (0.0, 0.0))


ONE_MASKED = np.zeros_like(POINTS, dtype=bool)
ONE_MASKED[1, 1] = True
EYE_MASKED = np.ma.array(np.eye(3), mask=np.eye(3) > 0.5)


def test_regression_masked_points_and_matrices_read_their_data() -> None:
    """Reads masked points and matrices as their data, as rotate and snap always did."""
    masked = np.ma.array(POINTS, mask=ONE_MASKED)
    assert _same(set_transforms.rotate(masked, 30.0), set_transforms.rotate(POINTS, 30.0))
    assert _same(set_snapping.snap(masked, 0.5)[0], set_snapping.snap(POINTS, 0.5)[0])
    assert _same(set_transforms.affine(POINTS, EYE_MASKED), POINTS)
    assert _same(affine.transform_points(masked, np.eye(3)), POINTS)
    assert _same(affine.transform_points(POINTS, EYE_MASKED), POINTS)
    assert affine.is_similarity(EYE_MASKED)
