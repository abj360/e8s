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
"""

from collections.abc import Callable
from typing import Literal

import numpy as np
import numpy.typing as npt
import pytest

from e8s.core.errors import GeometryError, SchemaError
from e8s.geo.curves import CircleCurve, CurveModel, Segment, SplineCurve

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
