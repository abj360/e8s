"""
curve_base.py --- the Curve protocol and the curve model base, evaluated by the compiled core

Contains:
    Curve: describes the interface every stage-plane curve implements
    CurveBase: evaluates arc length, points, projection and polylines through the core
    CurveBase.length(): returns the arc length, raising GeometryError on overflow
    CurveBase.point_at(): returns points at arc lengths, wrapping closed curves
    CurveBase.tangent_at(): returns unit tangents at arc lengths
    CurveBase.normal_at(): returns unit left normals at arc lengths
    CurveBase.project(): returns the arc length of the closest point
    CurveBase.to_polyline(): approximates the curve within a chord error, capped in size
    CurveBase.to_shapely(): returns a LineString or LinearRing
    CurveBase.construction(): returns the JSON recipe of the curve
"""

from collections.abc import Mapping
from typing import Any, Protocol, Self, override, runtime_checkable

import numpy as np
import numpy.typing as npt
import shapely

from e8s._core.geo import DERIVATIVE_STEP as DERIVATIVE_STEP
from e8s._core.geo import GOLDEN as GOLDEN
from e8s._core.geo import INITIAL_SPLITS as INITIAL_SPLITS
from e8s._core.geo import MAX_SUBDIVISION_DEPTH as MAX_SUBDIVISION_DEPTH
from e8s._core.geo import PROJECT_REFINE_STEPS as PROJECT_REFINE_STEPS
from e8s._core.geo import PROJECT_SAMPLES as PROJECT_SAMPLES
from e8s._core.geo import TABLE_SAMPLES as TABLE_SAMPLES
from e8s._core.geo import (
    curve_breaks,
    curve_chord_error,
    curve_length,
    curve_point_at,
    curve_points,
    curve_project,
    curve_tangent_at,
    curve_to_polyline,
)
from e8s.core.caps import MAX_POINTS
from e8s.core.errors import GeometryError
from e8s.core.types import FrozenModel, Meters, Point, Points
from e8s.geo.checks import require_finite_as

type FloatArray = npt.NDArray[np.float64]


@runtime_checkable
class Curve(Protocol):
    """Describes a curve on the stage plane, parameterized by arc length in meters."""

    @property
    def closed(self) -> bool:
        """Returns whether the curve loops back to its start."""
        ...

    def length(self) -> Meters:
        """Returns the arc length."""
        ...

    def point_at(self, s: npt.ArrayLike) -> Points:
        """Returns points at arc lengths."""
        ...

    def point_at_u(self, u: npt.ArrayLike) -> Points:
        """Returns points at fractions of the length."""
        ...

    def tangent_at(self, s: npt.ArrayLike) -> Points:
        """Returns unit tangents at arc lengths."""
        ...

    def normal_at(self, s: npt.ArrayLike) -> Points:
        """Returns unit left normals at arc lengths."""
        ...

    def project(self, p: Point) -> Meters:
        """Returns the arc length of the closest point to `p`."""
        ...

    def to_polyline(self, tol: float = 0.01) -> Points:
        """Returns vertices approximating the curve within `tol` chord error."""
        ...

    def to_shapely(self, tol: float = 0.01) -> shapely.LineString:
        """Returns the curve as Shapely geometry."""
        ...

    def construction(self) -> dict[str, Any]:
        """Returns the JSON recipe of the curve."""
        ...


class CurveBase(FrozenModel):
    """Evaluates the Curve protocol for every curve kind in the compiled core.

    The core converts each model instance once, with its arc-length table, and evaluates it
    element by element. A subclass outside the known curve kinds raises GeometryError.

    Attributes:
        closed: Whether the curve loops back to its start.
    """

    closed: bool = False

    @override
    def _copied(self, *, update: Mapping[str, object] | None = None, deep: bool = False) -> Self:
        """Returns a validated copy, which the core converts afresh."""
        return self._validated({**self._dumped(), **(update or {})})

    def length(self) -> Meters:
        """Returns the arc length in meters.

        Raises:
            GeometryError: Evaluation overflows, so the length would not be finite.
        """
        return curve_length(self)

    def _points(self, s: npt.ArrayLike) -> Points:
        """Returns points at arc lengths as given, with no wrapping and no finiteness check."""
        return curve_points(self, np.asarray(s, dtype=float).ravel())

    def _breaks(self) -> FloatArray:
        """Returns the arc lengths where the curve's pieces meet, from 0 to the length."""
        return curve_breaks(self)

    def _chord_error(self, lo: float, hi: float) -> float:
        """Returns the largest gap between the piece from lo to hi and its chord."""
        return curve_chord_error(self, lo, hi)

    def point_at(self, s: npt.ArrayLike) -> Points:
        """Returns points at arc lengths: shape (2,) for a scalar, (N, 2) for an array.

        Open curves clamp `s` to [0, length]; closed curves wrap it.

        Raises:
            SchemaError: An arc length is NaN.
            GeometryError: The length or a point is not finite.
        """
        values = np.asarray(s, dtype=float)
        points = curve_point_at(self, values.ravel())
        return points[0] if values.ndim == 0 else points

    def point_at_u(self, u: npt.ArrayLike) -> Points:
        """Returns points at fractions 0..1 of the length."""
        return self.point_at(np.asarray(u, dtype=float) * self.length())

    def tangent_at(self, s: npt.ArrayLike) -> Points:
        """Returns unit tangents at arc lengths.

        Raises:
            SchemaError: An arc length is NaN.
            ZeroLengthError: The curve has no direction there.
            GeometryError: The length or a tangent is not finite.
        """
        values = np.asarray(s, dtype=float)
        tangents = curve_tangent_at(self, values.ravel())
        return tangents[0] if values.ndim == 0 else tangents

    def normal_at(self, s: npt.ArrayLike) -> Points:
        """Returns unit left normals (tangent turned 90° counter-clockwise)."""
        tangent = self.tangent_at(s)
        return np.stack([-tangent[..., 1], tangent[..., 0]], axis=-1)

    def project(self, p: Point) -> Meters:
        """Returns the arc length of the point on the curve closest to `p`.

        A dense scan finds the best sample, then golden-section search refines it.

        Raises:
            SchemaError: A coordinate of `p` is NaN.
        """
        x, y = np.asarray(p, dtype=float)
        return curve_project(self, float(x), float(y))

    def to_polyline(self, tol: float = 0.01) -> Points:
        """Returns vertices from start to end whose chords stay within `tol` of the curve.

        Raises:
            GeometryError: `tol` is not a finite number above 0, or the result would pass
                `MAX_POINTS` vertices.
        """
        tol = require_finite_as(GeometryError, tol, name="tol", low=0.0, low_open=True)
        return curve_to_polyline(self, tol, MAX_POINTS)

    def to_shapely(self, tol: float = 0.01) -> shapely.LineString:
        """Returns a LinearRing for closed curves and a LineString otherwise."""
        pts = self.to_polyline(tol)
        return shapely.LinearRing(pts) if self.closed else shapely.LineString(pts)

    # Any: construction recipes are JSON objects whose values depend on the curve kind.
    def construction(self) -> dict[str, Any]:
        """Returns the JSON recipe that rebuilds this curve."""
        return self.to_json()
