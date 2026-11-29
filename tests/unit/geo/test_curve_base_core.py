#!/usr/bin/env python3

"""
test_curve_base_core.py --- tests the core boundary of CurveBase: NaN inputs and unknown kinds

Contains:
    test_regression_curve_methods_reject_nan_with_schema_error: raises SchemaError for a NaN arc
        length or target, never a GeometryError or a finite answer
    test_regression_curve_kind_outside_the_core_raises_geometry_error: raises GeometryError
        naming the kind for a CurveModel subclass the core does not evaluate
    test_regression_non_finite_curve_error_says_the_result_is_not_finite: names the same reason
        for every overflow, whichever operation overflowed first
    test_regression_svg_piece_of_unknown_type_raises_geometry_error: refuses a subpath piece the
        core does not know, instead of reading it as an elliptical arc
    test_regression_composite_with_non_finite_length_is_refused_while_built: refuses a one-part
        join whose part's length overflows when the join is built, not at its first use
"""

from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property
from typing import Literal, cast

import numpy as np
import numpy.typing as npt
import pytest

from e8s.core.errors import GeometryError, SchemaError
from e8s.geo.curves import (
    CircleCurve,
    CompositeCurve,
    CurveModel,
    Segment,
    SplineCurve,
    SvgCurve,
)
from e8s.geo.svg import Piece, Subpath

NAN = float("nan")
CURVES = (
    Segment(a=(0.0, 0.0), b=(4.0, 0.0)),
    CircleCurve(center=(0.0, 0.0), radius=1.0),
    SplineCurve(points=((0.0, 0.0), (1.0, 1.0), (2.0, 0.0))),
)


class _Wave(CurveModel):
    kind: Literal["wave"] = "wave"

    def _native(self, t: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        return np.stack([4.0 * t, np.sin(t)], axis=1)


@pytest.mark.parametrize("curve", CURVES, ids=lambda curve: curve.kind)
def test_regression_curve_methods_reject_nan_with_schema_error(curve: CurveModel) -> None:
    """Raises SchemaError for NaN; v0.4.0 raised GeometryError or answered."""
    calls: tuple[Callable[[], object], ...] = (
        lambda: curve.point_at(NAN),
        lambda: curve.tangent_at(np.array([0.0, NAN])),
        lambda: curve.project((NAN, 0.0)),
    )
    for call in calls:
        with pytest.raises(SchemaError):
            call()


@pytest.mark.parametrize(
    "call",
    [
        lambda curve: curve.length(),
        lambda curve: curve.point_at(0.5),
        lambda curve: curve.tangent_at(0.5),
        lambda curve: curve.project((0.5, 1.0)),
        lambda curve: curve.to_polyline(0.1),
    ],
    ids=["length", "point_at", "tangent_at", "project", "to_polyline"],
)
def test_regression_curve_kind_outside_the_core_raises_geometry_error(
    call: Callable[[_Wave], object],
) -> None:
    """Raises GeometryError naming the kind; v0.4.0 sampled the subclass's own _native."""
    with pytest.raises(GeometryError) as raised:
        call(_Wave())
    assert raised.value.context == {"kind": "wave"}


OVERFLOWING_SPLINE = SplineCurve(
    points=((0.0, 0.0), (5.0, 0.0), (5.0, 5.0), (0.0, 5.0)), alpha=1e308
)


@pytest.mark.parametrize("operation", ["length", "point_at", "tangent_at", "to_polyline"])
def test_regression_non_finite_curve_error_says_the_result_is_not_finite(operation: str) -> None:
    """Gives one reason; v0.4.0 repeated numpy's, such as "overflow encountered in power"."""
    with pytest.raises(GeometryError) as raised:
        getattr(OVERFLOWING_SPLINE, operation)(*(() if operation == "length" else (0.5,)))
    assert raised.value.message == (
        f"spline curve {operation} is not finite: the result is not finite"
    )


@dataclass(frozen=True)
class _SpiralPiece:
    start: tuple[float, float] = (0.0, 0.0)
    end: tuple[float, float] = (1.0, 0.0)


class _OddSvg(SvgCurve):
    @cached_property
    def _subpath(self) -> Subpath:
        return Subpath(start=(0.0, 0.0), pieces=(cast("Piece", _SpiralPiece()),), closed=False)


def test_regression_svg_piece_of_unknown_type_raises_geometry_error() -> None:
    """Raises GeometryError naming the piece type; the binding read it as an arc's fields."""
    with pytest.raises(GeometryError) as raised:
        _OddSvg(d="M0 0 L1 0").length()
    assert raised.value.context == {"piece": "_SpiralPiece"}


OVERFLOWING_PATH = "M0 0 L1e308 0 L-1e308 0"


def test_regression_composite_with_non_finite_length_is_refused_while_built() -> None:
    """Raises GeometryError from the constructor; v0.4.0 built the join and failed on use."""
    part = SvgCurve(d=OVERFLOWING_PATH)
    with pytest.raises(GeometryError) as raised:
        CompositeCurve(parts=(part,))
    assert raised.value.context == {"kind": "svg", "operation": "length"}
    assert raised.value.message == "svg curve length is not finite: the result is not finite"
