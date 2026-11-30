#!/usr/bin/env python3

"""
test_transforms_core.py --- tests the rules the compiled core adds to affine maps, transforms
and snapping

Contains:
    test_regression_transforms_reject_nan_with_schema_error: refuses a NaN point, matrix entry,
        angle, anchor or parameter with SchemaError instead of returning NaN
    test_regression_transforms_refuse_infinite_inputs_with_schema_error: refuses an infinite
        point, matrix entry, angle or parameter with SchemaError
    test_regression_overflowing_transforms_raise_geometry_error: refuses a result that overflows
        from finite inputs with GeometryError instead of returning infinity
    test_regression_matrices_are_read_as_float_arrays: reads lists, tuples and arrays of any
        real dtype as float64 matrices, and refuses other shapes with SchemaError
    test_regression_points_of_another_shape_raise_schema_error: maps arrays whose last axis
        holds x and y, and refuses any other shape with SchemaError
    test_regression_matrix_numbers_must_be_real: refuses text and anchors that are not pairs
        with SchemaError, and reads any real number as a float
    test_regression_point_maps_read_any_real_number: expands and contracts by a Fraction as by
        a float, instead of raising UFuncTypeError
    test_regression_snapping_refuses_values_that_are_not_real: refuses an align value or a
        distribute bound such as None or text with SchemaError
    test_regression_respace_without_a_direction_raises_geometry_error: refuses spots whose
        pieces are all too short to give a direction, instead of raising StopIteration
    test_huge_point_arrays_raise_memory_error: refuses an array too large to copy with
        MemoryError, before reading a point
    test_pick_reports_options_in_python_order: names unknown options with Python's repr, sort
        order and close matches, from the core
    test_regression_pick_keeps_a_lone_surrogate_in_its_context: echoes the unknown name in the
        error context as given, a lone surrogate included
    test_regression_transforms_of_nested_curves_run_on_a_small_stack: maps, pushes and snaps
        trims and joins MAX_CURVE_DEPTH levels deep on 128 KiB and 64 KiB thread stacks, where
        v0.4.0's recursion overflowed on CPython 3.13
"""

import inspect
import json
import subprocess
import sys
from collections.abc import Callable
from decimal import Decimal
from fractions import Fraction

import numpy as np
import pytest

from e8s._core import geo
from e8s.choreo import set_snapping, set_transforms
from e8s.core.errors import GeometryError, SchemaError, UnknownRefError
from e8s.core.util import approx_equal
from e8s.geo import affine, transforms
from e8s.geo.checks import pick
from e8s.geo.curves import Segment
from tests.unit.geo.test_curve_nesting import CAP_STACKS_BYTES, KIB, MAX_STACK_BYTES, set_stack_size

NAN = float("nan")
INF = float("inf")
HUGE = 1e308
POINTS = np.array([[0.0, 0.0], [3.0, 0.0], [0.0, -4.0]])
NAN_POINTS = np.array([[NAN, 1.0], [2.0, 3.0]])
NAN_MATRIX = np.array([[1.0, 0.0, NAN], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
NAN_LINEAR = np.array([[1.0, NAN, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
INF_MATRIX = np.array([[INF, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
IDENTITY = np.eye(3)
TOO_SHORT = np.array([[i * 4e-13, 0.0] for i in range(5)])
# 2**58 rows of two float64 need 4 EiB, past every 64-bit address space (48 to 57 bits), so the
# allocation fails under any overcommit policy and never reaches the OOM killer.
HUGE_ROWS = 2**58


def loose(function: Callable[..., object]) -> Callable[..., object]:
    """Returns `function` typed to take any arguments, for calls that pass refused types."""
    return function


NAN_CALLS: list[Callable[[], object]] = [
    lambda: affine.transform_points(NAN_POINTS, IDENTITY),
    lambda: affine.transform_points(POINTS, NAN_MATRIX),
    lambda: affine.is_similarity(NAN_LINEAR),
    lambda: affine.transform_facing(30.0, NAN_LINEAR),
    lambda: affine.transform_curve(Segment(a=(0, 0), b=(1, 2)), NAN_MATRIX),
    lambda: affine.rotation_matrix(NAN, (0.0, 0.0)),
    lambda: affine.rotation_matrix(30.0, (NAN, 0.0)),
    lambda: affine.scale_matrix(NAN, 1.0, (0.0, 0.0)),
    lambda: affine.mirror_matrix((NAN, 0.0), (1.0, 1.0)),
    lambda: affine.skew_matrix(NAN, 0.0, (0.0, 0.0)),
    lambda: affine.translation_matrix(NAN, 0.0),
    lambda: set_transforms.rotate(POINTS, 30.0, about=(NAN, 0.0)),
    lambda: set_transforms.scale(POINTS, NAN),
    lambda: set_transforms.expand(POINTS, NAN),
    lambda: set_transforms.set_interval(POINTS, NAN),
    lambda: transforms.interpolate_forms(NAN_POINTS, NAN_POINTS[::-1], 0.5),
    lambda: set_snapping.snap(NAN_POINTS, 0.5),
    lambda: set_snapping.snap(POINTS, NAN),
    lambda: set_snapping.align(POINTS, "x", NAN),
    lambda: set_snapping.distribute(POINTS, "x", start=NAN),
]
INFINITE_CALLS: list[Callable[[], object]] = [
    lambda: affine.transform_points(np.array([[INF, 0.0]]), IDENTITY),
    lambda: affine.transform_points(POINTS, INF_MATRIX),
    lambda: affine.is_similarity(INF_MATRIX),
    lambda: affine.transform_facing(INF, IDENTITY),
    lambda: affine.rotation_matrix(INF, (0.0, 0.0)),
    lambda: affine.skew_matrix(INF, 0.0, (0.0, 0.0)),
    lambda: set_transforms.expand(POINTS, INF),
    lambda: set_snapping.distribute(POINTS, "x", start=-INF),
    lambda: set_snapping.align(POINTS, "y", INF),
]
OVERFLOWING_CALLS: list[Callable[[], object]] = [
    lambda: affine.transform_points(np.array([[HUGE, 1.0]]), affine.translation_matrix(HUGE, 0)),
    lambda: affine.scale_matrix(HUGE, HUGE, (2.0, 2.0)),
    lambda: set_transforms.shift(np.array([[HUGE, 1.0]]), HUGE, 0.0),
    lambda: set_snapping.snap(np.array([[HUGE, 1.0]]), 1e-10),
    lambda: set_snapping.snap(np.array([[4e299, 0.0]]), 1e300),
    lambda: affine.transform_curve(
        Segment(a=(1e6, 0), b=(0, 1)), affine.scale_matrix(1e304, 1e304, (0, 0))
    ),
]


@pytest.mark.parametrize("call", NAN_CALLS)
def test_regression_transforms_reject_nan_with_schema_error(call: Callable[[], object]) -> None:
    """Refuses NaN anywhere at the core boundary; v0.4.0 returned NaN points or matrices."""
    with pytest.raises(SchemaError):
        call()


@pytest.mark.parametrize("call", INFINITE_CALLS)
def test_regression_transforms_refuse_infinite_inputs_with_schema_error(
    call: Callable[[], object],
) -> None:
    """Refuses infinite inputs; v0.4.0 returned infinities or raised ValueError from math."""
    with pytest.raises(SchemaError):
        call()


@pytest.mark.parametrize("call", OVERFLOWING_CALLS)
def test_regression_overflowing_transforms_raise_geometry_error(call: Callable[[], object]) -> None:
    """Refuses a result that overflows from finite inputs; v0.4.0 returned infinity."""
    with pytest.raises(GeometryError, match="not finite"):
        call()


def test_regression_matrices_are_read_as_float_arrays() -> None:
    """Reads any 2-D real matrix as float64; v0.4.0 refused lists and kept object dtypes."""
    shifted = [[1, 0, 2], [0, 1, 3], [0, 0, 1]]
    for matrix in (shifted, tuple(map(tuple, shifted)), np.array(shifted, dtype=object)):
        mapped = np.asarray(loose(affine.transform_points)(POINTS, matrix))
        assert mapped.dtype == np.float64
        assert approx_equal(mapped, POINTS + np.array([2.0, 3.0]))
    assert affine.is_similarity(np.eye(3, dtype=bool))
    assert type(loose(affine.transform_points)(POINTS, np.ma.array(IDENTITY))) is np.ndarray
    facing = loose(affine.transform_facing)(30.0, IDENTITY.tolist())
    assert isinstance(facing, float)
    assert approx_equal(facing, 30.0)
    for bad in (np.eye(2), np.ones((3, 3, 3)), np.ones(3), 1.0):
        with pytest.raises(SchemaError, match="matrix"):
            loose(affine.transform_points)(POINTS, bad)


def test_regression_points_of_another_shape_raise_schema_error() -> None:
    """Maps (..., 2) arrays; v0.4.0 raised numpy's ValueError for other shapes."""
    shift = affine.translation_matrix(1.0, 0.0)
    assert affine.transform_points(np.zeros((2, 2, 2)), shift).shape == (2, 2, 2)
    assert affine.transform_points(np.array([1.0, 2.0]), shift).tolist() == [2.0, 2.0]
    assert affine.transform_points(np.zeros((0, 2)), shift).shape == (0, 2)
    for points in (np.array(1.0), 1.0, None, np.ones((2, 3)), np.zeros(0)):
        with pytest.raises(SchemaError, match="points"):
            loose(affine.transform_points)(points, shift)


def test_regression_matrix_numbers_must_be_real() -> None:
    """Refuses text and anchors that are not pairs; v0.4.0 built string or object matrices."""
    with pytest.raises(SchemaError, match="sx"):
        loose(affine.scale_matrix)("2", 1, (0, 0))
    with pytest.raises(SchemaError, match="dx"):
        loose(affine.translation_matrix)("1", 0)
    with pytest.raises(SchemaError, match="about"):
        loose(affine.rotation_matrix)(30.0, (1, 2, 3))
    half = np.asarray(loose(affine.scale_matrix)(Fraction(1, 2), np.True_, (0, 0)))
    assert half[:2, :2].tolist() == [[0.5, 0.0], [0.0, 1.0]]
    skewed = np.asarray(loose(affine.skew_matrix)(np.float32(45.0), Decimal(0), (0, 0)))
    assert approx_equal(skewed[0, 1], 1.0)


def test_regression_point_maps_read_any_real_number() -> None:
    """Reads a Fraction distance as a float; v0.4.0 raised UFuncTypeError for it."""
    about = (0.0, 0.0)
    grown = loose(set_transforms.expand)(POINTS, Fraction(1, 2), about=about)
    assert approx_equal(np.asarray(grown), set_transforms.expand(POINTS, 0.5, about=about))
    shrunk = loose(set_transforms.contract)(POINTS, Fraction(1, 2), about=about)
    assert approx_equal(np.asarray(shrunk), set_transforms.contract(POINTS, 0.5, about=about))


def test_regression_snapping_refuses_values_that_are_not_real() -> None:
    """Refuses None and text; v0.4.0 raised TypeError or numpy's DTypePromotionError."""
    with pytest.raises(SchemaError, match="value"):
        loose(set_snapping.align)(POINTS, "x", None)
    with pytest.raises(SchemaError, match="start"):
        loose(set_snapping.distribute)(POINTS, "x", "1", 1.0)


def test_regression_respace_without_a_direction_raises_geometry_error() -> None:
    """Refuses spots with no piece over 1e-12 m; v0.4.0 raised a bare StopIteration."""
    with pytest.raises(GeometryError, match="direction"):
        set_transforms.set_interval(TOO_SHORT, 1.0)


def test_huge_point_arrays_raise_memory_error() -> None:
    """Refuses a 2**58-row array with MemoryError: no address space holds its 4 EiB output."""
    rows = np.broadcast_to(np.zeros(2), (HUGE_ROWS, 2))
    with pytest.raises(MemoryError):
        affine.transform_points(rows, IDENTITY)


def test_pick_reports_options_in_python_order() -> None:
    """Names options with repr, code point order and close matches, as Python's pick did."""
    assert pick is geo.pick
    with pytest.raises(UnknownRefError) as caught:
        pick("font", "é", {"è": 0, "e": 1, "ê": 2})
    assert caught.value.message == "unknown font 'é'"
    assert caught.value.hint == "use one of ['e', 'è', 'ê']; did you mean []?"
    assert caught.value.context == {"font": "é"}
    assert pick("axis", "y", {"x": 0, "y": 1}) == 1


LONE_SURROGATE_NAME = "x\ud800"


def test_regression_pick_keeps_a_lone_surrogate_in_its_context() -> None:
    """Keeps the name as given; the core wrote U+FFFD for the surrogate in the context."""
    with pytest.raises(UnknownRefError) as caught:
        pick("axis", LONE_SURROGATE_NAME, {"x": 0})
    assert caught.value.context == {"axis": LONE_SURROGATE_NAME}
    assert caught.value.message == f"unknown axis {LONE_SURROGATE_NAME!r}"


NESTED_PROBE = f"""
from collections.abc import Callable
{inspect.getsource(set_stack_size)}
import json, sys, threading
from e8s.core.errors import E8sError
from e8s.geo import affine, snapping, transforms
from e8s.geo.curves import MAX_CURVE_DEPTH, CompositeCurve, Segment

kind, stack = sys.argv[1], int(sys.argv[2])
calls = {{
    "transform_curve": lambda c: affine.transform_curve(c, affine.rotation_matrix(10, (0, 0))),
    "rotate": lambda c: transforms.rotate(c, 30.0),
    "scale": lambda c: transforms.scale(c, 2.0, 1.0),
    "expand": lambda c: transforms.expand(c, 0.5),
    "snap": lambda c: snapping.snap(c, 0.1),
}}
outcome = {{}}

def run():
    curve = Segment(a=(0.0, 0.0), b=(1.0, 0.0))
    for _ in range(MAX_CURVE_DEPTH):
        curve = curve.substring(0.0, 1.0) if kind == "trimmed" else CompositeCurve(parts=(curve,))
    for name, call in calls.items():
        try:
            call(curve)
            outcome[name] = "ok"
        except E8sError as error:
            outcome[name] = type(error).__name__

outcome["stack_used"] = set_stack_size(stack, threading.stack_size, {MAX_STACK_BYTES})
thread = threading.Thread(target=run)
thread.start()
thread.join()
print(json.dumps(outcome))
"""
NESTED_CALLS = ("transform_curve", "rotate", "scale", "expand", "snap")
PROBE_TIMEOUT_S = 120


@pytest.mark.parametrize("stack", CAP_STACKS_BYTES, ids=lambda stack: f"{stack // KIB}KiB")
@pytest.mark.parametrize("kind", ["trimmed", "composite"])
def test_regression_transforms_of_nested_curves_run_on_a_small_stack(kind: str, stack: int) -> None:
    """Maps nested curves on a small thread stack in a subprocess, so an overflow fails the test.

    v0.4.0's transform_curve and map_curve recursed once per join or trim; on CPython 3.13 a
    128-level join overflowed a 128 KiB thread stack (192 KiB for rotate and expand).
    """
    done = subprocess.run(
        [sys.executable, "-c", NESTED_PROBE, kind, str(stack)],
        capture_output=True,
        text=True,
        timeout=PROBE_TIMEOUT_S,
        check=False,
    )
    assert done.returncode == 0, f"probe died with {done.returncode}: {done.stderr[-500:]}"
    outcome = json.loads(done.stdout)
    assert outcome.pop("stack_used") >= stack
    assert outcome == dict.fromkeys(NESTED_CALLS, "ok")
