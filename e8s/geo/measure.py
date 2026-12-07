"""
measure.py --- static measures of points, curves and sets: extents, spacing, neighbours, symmetry

Nothing here reads motion over time; positions over time come from the PathEngine. Measures
of a `Set` live in `e8s.choreo.set_measure`. The arithmetic runs in the compiled core; this
module reads points, checks their count and builds the models. The nearest-neighbour queries
of `interval(ordered=False)`, `mirror_gaps` and `form_metrics` raise GeometryError past the
core's work caps (`e8s._core.geo.MAX_NEIGHBOUR_STEPS` and its running allowance).

Contains:
    SetSelector: names the selections a set measure or transform accepts
    length(): returns the length of a curve or of points read as a polyline
    center(): returns the bounding-box center
    centroid(): returns the mean point (length-weighted for curves)
    bounds(): returns the bounding box
    interval(): summarizes gaps between consecutive or nearest-neighbour spots
    distance(): returns the distance between two points
    distance_matrix(): returns every pairwise distance between two point arrays
    reachable_region(): returns the disk a spot can reach in a number of counts
    mirror_gaps(): returns how far each mirrored point lands from its nearest point
    form_metrics(): summarizes length, spacing, curvature and symmetry of a form's points
"""

import math
from collections.abc import Sequence
from typing import Literal

import numpy as np
import shapely

from e8s._core.geo import STRAIGHT_TOL as STRAIGHT_TOL
from e8s._core.geo import (
    curvature_range,
    interval_gaps,
    mean_point,
    point_bounds,
    polyline_length,
    symmetry_search,
    weighted_centroid,
)
from e8s._core.geo import distance_matrix as core_distance_matrix
from e8s._core.geo import mirror_gaps as core_mirror_gaps
from e8s.core.errors import GeometryError
from e8s.core.selection import Selection
from e8s.core.types import Box2, Count, Meters, Point, Points, Polygon
from e8s.core.util import as_points
from e8s.geo.curve_base import Curve
from e8s.geo.models import FormMetrics, IntervalStats

ALL = "all"
CURVE_TOL = 0.001
DISK_SEGMENTS = 64

type SetSelector = Literal["all"] | Sequence[str] | Selection


def _points(obj: Points | Curve) -> Points:
    if isinstance(obj, np.ndarray):
        return as_points(obj)
    return obj.to_polyline(CURVE_TOL)


def _require_points(pts: Points, needed: int = 1) -> None:
    if len(pts) < needed:
        raise GeometryError(
            f"need at least {needed} point(s), got {len(pts)}",
            hint="select or pass more spots",
            context={"points": len(pts)},
        )


def length(obj: Points | Curve) -> Meters:
    """Returns the length of a curve, or of points read as an open polyline in order.

    >>> length(np.array([[0.0, 0.0], [3.0, 4.0]]))
    5.0
    """
    if not isinstance(obj, np.ndarray):
        return obj.length()
    return polyline_length(as_points(obj))


def center(obj: Points | Curve) -> Point:
    """Returns the bounding-box center.

    >>> center(np.array([[0.0, 0.0], [4.0, 2.0], [1.0, 1.0]]))
    (2.0, 1.0)
    """
    return bounds(obj).center


def centroid(obj: Points | Curve) -> Point:
    """Returns the mean point; curves weight each piece by its length.

    >>> centroid(np.array([[0.0, 0.0], [3.0, 3.0]]))
    (1.5, 1.5)
    """
    pts = _points(obj)
    _require_points(pts)
    if isinstance(obj, np.ndarray) or len(pts) < 2 or obj.length() == 0:
        return mean_point(pts)
    return weighted_centroid(pts)


def bounds(obj: Points | Curve) -> Box2:
    """Returns the bounding box.

    >>> bounds(np.array([[1.0, 2.0], [-1.0, 0.0]])).max
    (1.0, 2.0)
    """
    pts = _points(obj)
    _require_points(pts)
    min_x, min_y, max_x, max_y = point_bounds(pts)
    return Box2(min=(min_x, min_y), max=(max_x, max_y))


def interval(points: Points, *, ordered: bool = True) -> IntervalStats:
    """Summarizes gaps: consecutive pairs when ordered, each spot's nearest neighbour otherwise.

    >>> interval(np.array([[0.0, 0.0], [2.0, 0.0], [3.0, 0.0]])).gaps
    (2.0, 1.0)
    """
    pts = as_points(points)
    _require_points(pts, 2)
    gaps, mean, smallest, largest, std = interval_gaps(pts, bool(ordered))
    return IntervalStats(mean=mean, min=smallest, max=largest, std=std, gaps=tuple(gaps.tolist()))


def distance(a: Point, b: Point) -> Meters:
    """Returns the Euclidean distance between two points.

    >>> distance((0, 0), (3, 4))
    5.0
    """
    return math.dist(a, b)


def distance_matrix(a: Points, b: Points) -> Points:
    """Returns the (len(a), len(b)) matrix of Euclidean distances.

    >>> distance_matrix(np.array([[0.0, 0.0]]), np.array([[0.0, 2.0]])).tolist()
    [[2.0]]
    """
    return core_distance_matrix(as_points(a), as_points(b))


def reachable_region(start: Point, counts: Count, max_speed: float) -> Polygon:
    """Returns the disk a spot can reach from `start` in `counts` at `max_speed` m per count.

    >>> round(reachable_region((0.0, 0.0), 4.0, 0.5).bounds[2], 6)
    2.0
    """
    radius = counts * max_speed
    if not radius > 0:
        raise GeometryError(
            f"reach radius must be above 0, got {radius}",
            hint="pass counts > 0 and max_speed > 0 (meters per count)",
            context={"counts": counts, "max_speed": max_speed},
        )
    return shapely.Point(start).buffer(radius, quad_segs=DISK_SEGMENTS)


def mirror_gaps(points: Points, axis_x: float) -> Points:
    """Returns, per point, how far its mirror image across x = axis_x lands from the nearest point.

    >>> mirror_gaps(np.array([[-1.0, 0.0], [1.0, 0.0]]), 0.0).tolist()
    [0.0, 0.0]
    """
    pts = as_points(points)
    if len(pts) == 0:
        return np.zeros(0)
    return core_mirror_gaps(pts, axis_x)


def form_metrics(points: Points) -> FormMetrics:
    """Summarizes a form's points read as an ordered polyline.

    Curvature at each interior point is the turning angle divided by the mean length of the
    two pieces meeting there. Symmetry is measured about the best-fitting vertical axis: the
    better of the axes through the mean x and midway across, and of scipy's bounded search
    between the smallest and largest x (its tolerance and evaluation cap, the same evaluations).

    >>> form_metrics(np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]])).curvature_range
    (0.0, 0.0)
    """
    pts = as_points(points)
    curvature = curvature_range(pts)
    return FormMetrics(
        length=length(pts),
        intervals=interval(pts),
        curvature_range=curvature,
        symmetry_error=symmetry_search(pts)[0],
    )
