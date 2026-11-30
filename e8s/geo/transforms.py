"""
transforms.py --- moves, turns, resizes, mirrors and snaps points and curves

Every transform takes `Points` (N, 2) or a curve and returns the same kind; point-wise maps
(expand, snap, align) move a curve's defining points, or a dense polyline when the curve has
none. Affine maps come from `e8s.geo.affine`; a `Set` moves through `e8s.choreo.set_transforms`.
Grid snapping, align and distribute live in `e8s.geo.snapping` and are re-exported here. The
matrices and the point maps' numeric work come from the compiled core.

Contains:
    Anchor: names the box anchors move_to accepts
    MirrorAxis: names a mirror line
    shift(): translates
    move_to(): moves an anchor of the object onto a point
    rotate(): rotates counter-clockwise
    scale(): resizes about an anchor; negative factors raise
    expand(): moves every point d meters away from an anchor
    contract(): moves every point d meters toward an anchor
    set_interval(): respaces ordered points along their own polyline
    mirror(): reflects across a line
    skew(): shears about an anchor
    affine(): applies a 2x3 or 3x3 affine matrix
    interpolate_forms(): blends two equal-length point sets
    box_anchor_point(): returns a named anchor of an object's bounding box
    scale_about(): builds the matrix of a checked scale about a point
    expand_map(): builds the point map that pushes points away from an anchor
    contract_map(): builds the point map that pulls points toward an anchor
    respace_map(): builds the point map that respaces ordered points along their polyline
    vertical_mirror(): builds the matrix that reflects across a vertical line
    mirror_line(): builds the matrix of a named or two-point mirror line
    affine_matrix(): checks a 2x3 or 3x3 matrix and returns it as 3x3
    snap(), align(), distribute(): re-exported from e8s.geo.snapping
    push_radially(), respace_points(), blend_points(), linear_det(), MOVE_TOL: the core's
        point maps, determinant and point tolerance, used above
"""

import math
from collections.abc import Callable
from functools import partial
from typing import Literal

import numpy as np
import numpy.typing as npt

from e8s._core.geo import MOVE_TOL as MOVE_TOL
from e8s._core.geo import blend_points as blend_points
from e8s._core.geo import linear_det as linear_det
from e8s._core.geo import push_radially as push_radially
from e8s._core.geo import respace_points as respace_points
from e8s.core.errors import GeometryError, SpacingError
from e8s.core.types import Degrees, Meters, Point, Points
from e8s.core.util import as_points
from e8s.geo.affine import (
    Matrix,
    mirror_matrix,
    rotation_matrix,
    scale_matrix,
    skew_matrix,
    translation_matrix,
)
from e8s.geo.checks import pick
from e8s.geo.curves import CurveModel
from e8s.geo.measure import bounds, centroid
from e8s.geo.snapping import align, distribute, snap
from e8s.geo.transform_base import (
    About,
    PointMap,
    about_point,
    anchor_source,
    apply_matrix,
    apply_pointwise,
)

__all__ = [
    "Anchor",
    "MirrorAxis",
    "affine",
    "affine_matrix",
    "align",
    "box_anchor_point",
    "contract",
    "contract_map",
    "distribute",
    "expand",
    "expand_map",
    "interpolate_forms",
    "mirror",
    "mirror_line",
    "move_to",
    "respace_map",
    "rotate",
    "scale",
    "scale_about",
    "set_interval",
    "shift",
    "skew",
    "snap",
    "vertical_mirror",
]

type Anchor = Literal[
    "center", "centroid", "front-left", "front-center", "front-right", "back-left",
    "back-center", "back-right", "left-center", "right-center",
]  # fmt: skip
type MirrorAxis = Literal["center", "x", "y"] | tuple[Point, Point]

BOX_ANCHORS: dict[str, tuple[float, float]] = {
    "center": (0.5, 0.5),
    "front-left": (0.0, 0.0),
    "front-center": (0.5, 0.0),
    "front-right": (1.0, 0.0),
    "back-left": (0.0, 1.0),
    "back-center": (0.5, 1.0),
    "back-right": (1.0, 1.0),
    "left-center": (0.0, 0.5),
    "right-center": (1.0, 0.5),
}
CENTROID = "centroid"
INTERVAL_ANCHORS = {"start": 0.0, "center": 0.5, "end": 1.0}
SINGULAR_TOL = 1e-12
AFFINE_ROW = (0.0, 0.0, 1.0)


def shift[T: (Points, CurveModel)](obj: T, dx: Meters, dy: Meters) -> T:
    """Translates by (dx, dy).

    >>> shift(np.array([[0.0, 0.0]]), 1.0, 2.0).tolist()
    [[1.0, 2.0]]
    """
    return apply_matrix(obj, translation_matrix(dx, dy))


def box_anchor_point(source: Points | CurveModel, anchor: Anchor) -> Point:
    """Returns a named anchor of the object's bounding box, or its centroid.

    Front is the lowest y and left the lowest x.

    >>> box_anchor_point(np.array([[0.0, 0.0], [2.0, 4.0]]), "back-right")
    (2.0, 4.0)
    """
    if anchor == CENTROID:
        return centroid(source)
    fx, fy = pick("anchor", anchor, BOX_ANCHORS)
    box = bounds(source)
    return box.min[0] + fx * box.size[0], box.min[1] + fy * box.size[1]


def move_to[T: (Points, CurveModel)](obj: T, anchor: Anchor, to: Point) -> T:
    """Moves an anchor of the object onto `to`; front is the lowest y, left the lowest x.

    >>> move_to(np.array([[0.0, 0.0], [2.0, 2.0]]), "front-left", (5.0, 5.0)).tolist()
    [[5.0, 5.0], [7.0, 7.0]]
    """
    here = box_anchor_point(anchor_source(obj), anchor)
    return shift(obj, to[0] - here[0], to[1] - here[1])


def rotate[T: (Points, CurveModel)](obj: T, deg: Degrees, about: About = "center") -> T:
    """Rotates counter-clockwise by `deg` about an anchor.

    >>> rotate(np.array([[1.0, 0.0]]), 90.0, about=(0.0, 0.0)).round(6).tolist()
    [[0.0, 1.0]]
    """
    return apply_matrix(obj, rotation_matrix(deg, about_point(obj, about)))


def scale_about(sx: float, sy: float | None, about: Point) -> Matrix:
    """Builds the matrix that resizes about a point; `sy` defaults to `sx`, factors must be > 0.

    >>> scale_about(2.0, None, (0.0, 0.0))[0].tolist()
    [2.0, 0.0, 0.0]
    """
    factor_y = sx if sy is None else sy
    if sx <= 0 or factor_y <= 0:
        raise GeometryError(
            f"scale factors must be above 0, got ({sx}, {factor_y})",
            hint="use mirror() to flip, then scale by a positive factor",
            context={"sx": sx, "sy": factor_y},
        )
    return scale_matrix(sx, factor_y, about)


def scale[T: (Points, CurveModel)](
    obj: T,
    sx: float,
    sy: float | None = None,
    about: About = "center",
) -> T:
    """Resizes about an anchor; `sy` defaults to `sx`. Factors must be positive.

    >>> scale(np.array([[1.0, 1.0]]), 2.0, about=(0.0, 0.0)).tolist()
    [[2.0, 2.0]]
    """
    return apply_matrix(obj, scale_about(sx, sy, about_point(obj, about)))


def _radial(anchor: Point, d: Meters) -> PointMap:
    return partial(push_radially, anchor=anchor, d=d)


def _require_non_negative(name: str, d: Meters) -> None:
    if d < 0:
        raise GeometryError(
            f"{name} distance must be >= 0, got {d}",
            hint=f"pass d >= 0; use the opposite of {name} to go the other way",
            context={"d": d},
        )


def expand_map(anchor: Point, d: Meters) -> PointMap:
    """Builds the point map that moves every point `d` meters away from `anchor`.

    >>> expand_map((0.0, 0.0), 1.0)(np.array([[2.0, 0.0]])).tolist()
    [[3.0, 0.0]]
    """
    _require_non_negative("expand", d)
    return _radial(anchor, d)


def contract_map(anchor: Point, d: Meters) -> PointMap:
    """Builds the point map that moves every point `d` meters toward `anchor`.

    >>> contract_map((0.0, 0.0), 1.0)(np.array([[3.0, 0.0]])).tolist()
    [[2.0, 0.0]]
    """
    _require_non_negative("contract", d)
    return _radial(anchor, -d)


def expand[T: (Points, CurveModel)](obj: T, d: Meters, about: About = "center") -> T:
    """Moves every point d meters away from an anchor along its ray; points on it stay.

    >>> expand(np.array([[2.0, 0.0]]), 1.0, about=(0.0, 0.0)).tolist()
    [[3.0, 0.0]]
    """
    return apply_pointwise(obj, expand_map(about_point(obj, about), d))


def contract[T: (Points, CurveModel)](obj: T, d: Meters, about: About = "center") -> T:
    """Moves every point d meters toward an anchor; overshooting the anchor raises.

    >>> contract(np.array([[3.0, 0.0]]), 1.0, about=(0.0, 0.0)).tolist()
    [[2.0, 0.0]]
    """
    return apply_pointwise(obj, contract_map(about_point(obj, about), d))


def respace_map(interval: Meters, anchor: Literal["start", "center", "end"]) -> PointMap:
    """Builds the point map that respaces ordered points `interval` apart along their polyline.

    >>> respace_map(2.0, "center")(np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]])).tolist()
    [[-1.0, 0.0], [1.0, 0.0], [3.0, 0.0]]
    """
    if interval <= 0:
        raise SpacingError(
            f"interval must be above 0, got {interval}", hint="pass a positive interval"
        )
    share = pick("interval anchor", anchor, INTERVAL_ANCHORS)

    def respace(pts: Points) -> Points:
        if len(pts) < 2:
            return pts
        return respace_points(pts, interval, share)

    return respace


def set_interval(
    obj: Points,
    interval: Meters,
    anchor: Literal["start", "center", "end"] = "center",
) -> Points:
    """Respaces points `interval` apart along the polyline through them, in order.

    The anchor (start, arc-length middle or end of that polyline) stays fixed; a longer
    line extends straight past its ends.

    >>> set_interval(np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]]), 2.0).tolist()
    [[-1.0, 0.0], [1.0, 0.0], [3.0, 0.0]]
    """
    return apply_pointwise(obj, respace_map(interval, anchor))


def vertical_mirror(axis_x: float) -> Matrix:
    """Builds the matrix that reflects across the vertical line x = `axis_x`.

    >>> vertical_mirror(1.0)[0].tolist()
    [-1.0, 0.0, 2.0]
    """
    return scale_matrix(-1.0, 1.0, (axis_x, 0.0))


def mirror_line(axis: MirrorAxis, center: Callable[[], Point]) -> Matrix:
    """Builds the matrix of a mirror line: `center`, `x`, `y` or two distinct points.

    Args:
        axis: The line to reflect across.
        center: Returns the box center of the object; read only when the line needs it.

    Returns:
        matrix: The 3x3 reflection matrix.

    >>> mirror_line("x", lambda: (0.0, 0.0))[0].tolist()
    [-1.0, 0.0, 0.0]
    """
    if not isinstance(axis, str):
        a, b = axis
        if math.dist(a, b) <= MOVE_TOL:
            raise GeometryError(
                "mirror line needs two distinct points",
                hint="pass two different points, or 'center', 'x' or 'y'",
                context={"axis": axis},
            )
        return mirror_matrix(a, b)
    if axis == "x":
        return vertical_mirror(0.0)
    cx, cy = center()
    lines = {"center": vertical_mirror(cx), "y": scale_matrix(1.0, -1.0, (0.0, cy))}
    return pick("mirror axis", axis, lines)


def mirror[T: (Points, CurveModel)](obj: T, axis: MirrorAxis) -> T:
    """Reflects across a line.

    `center` is the vertical line through the box center, `x` the sheet center line x = 0,
    `y` the horizontal line through the box center; two points name any line.

    >>> mirror(np.array([[1.0, 2.0]]), "x").tolist()
    [[-1.0, 2.0]]
    """
    return apply_matrix(obj, mirror_line(axis, lambda: about_point(obj, "center")))


def skew[T: (Points, CurveModel)](
    obj: T,
    deg_x: Degrees = 0.0,
    deg_y: Degrees = 0.0,
    about: About = "center",
) -> T:
    """Shears about an anchor: x shifts by tan(deg_x)·y, y by tan(deg_y)·x.

    >>> skew(np.array([[0.0, 1.0]]), deg_x=45.0, about=(0.0, 0.0)).round(6).tolist()
    [[1.0, 1.0]]
    """
    return apply_matrix(obj, skew_matrix(deg_x, deg_y, about_point(obj, about)))


def affine_matrix(matrix: npt.ArrayLike) -> Matrix:
    """Checks a 2x3 or 3x3 affine matrix and returns it as 3x3.

    >>> affine_matrix([[1.0, 0.0, 2.0], [0.0, 1.0, 0.0]])[0].tolist()
    [1.0, 0.0, 2.0]
    """
    m = np.asarray(matrix, dtype=float)
    if m.shape == (2, 3):
        m = np.vstack([m, AFFINE_ROW])
    if m.shape != (3, 3) or not np.allclose(m[2], AFFINE_ROW):
        raise GeometryError(
            f"affine matrix must be 2x3 or 3x3 with last row (0, 0, 1), got {m.shape}",
            hint="pass [[a, b, tx], [c, d, ty]]",
            context={"shape": m.shape},
        )
    if abs(linear_det(m)) < SINGULAR_TOL:
        raise GeometryError(
            "affine matrix collapses the plane", hint="pass an invertible linear part"
        )
    return m


def affine[T: (Points, CurveModel)](obj: T, matrix: npt.ArrayLike) -> T:
    """Applies a 2x3 or 3x3 affine matrix.

    >>> affine(np.array([[1.0, 1.0]]), [[2.0, 0.0, 1.0], [0.0, 1.0, 0.0]]).tolist()
    [[3.0, 1.0]]
    """
    return apply_matrix(obj, affine_matrix(matrix))


def interpolate_forms(a: Points, b: Points, u: float) -> Points:
    """Blends two equal-length point sets: u = 0 gives `a`, u = 1 gives `b`.

    >>> interpolate_forms(np.array([[0.0, 0.0]]), np.array([[4.0, 2.0]]), 0.5).tolist()
    [[2.0, 1.0]]
    """
    start, stop = as_points(a), as_points(b)
    if start.shape != stop.shape:
        raise GeometryError(
            f"forms differ in size: {len(start)} and {len(stop)} points",
            hint="pass point sets of equal length, matched member by member",
            context={"a": len(start), "b": len(stop)},
        )
    if not 0.0 <= u <= 1.0:
        raise GeometryError(f"u must be in [0, 1], got {u}", hint="pass 0 <= u <= 1")
    return blend_points(start, stop, u)
