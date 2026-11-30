"""
transform_base.py --- maps points and curves through an affine matrix or a point function

Shared by `e8s.geo.transforms` and `e8s.geo.snapping`. A `Set` is not handled here;
`e8s.choreo.set_transforms` moves set placements and reuses these maps.

Contains:
    About: names the anchor a rotation, scale or skew turns about
    PointMap: names a function that maps an (N, 2) array to a new (N, 2) array
    require_points_or_curve(): refuses an argument that is neither points nor a curve
    anchor_source(): returns what anchors are measured on: the points or the curve
    about_point(): resolves "center", "centroid" or a point to coordinates
    apply_matrix(): maps points or a curve through an affine matrix
    apply_pointwise(): maps points or a curve's points through a function
    map_curve(): maps a curve's defining points, or a dense polyline when it has none
    MAX_SHARED_REBUILDS: bounds the rebuilds that sharing parts adds to a map of a curve
"""

from collections.abc import Callable
from typing import Literal, cast

import numpy as np

from e8s.core.errors import GeometryError, SchemaError
from e8s.core.types import Point, Points
from e8s.core.util import as_points
from e8s.geo.affine import Matrix, map_nested, transform_curve, transform_points
from e8s.geo.checks import pick
from e8s.geo.curves import (
    AnyCurve,
    BezierCurve,
    CompositeCurve,
    CurveModel,
    Polyline,
    Segment,
    SplineCurve,
)
from e8s.geo.measure import center, centroid

type About = Literal["center", "centroid"] | Point
type PointMap = Callable[[Points], Points]

FALLBACK_TOL = 0.001
# A point map runs once per use of a part, as v0.4.0 did, so a join that reuses a part through
# n levels rebuilds 2**n curves from far fewer distinct ones. Only the rebuilds sharing adds
# are capped: at about 10 us each the cap keeps them near a second, and a curve of many
# distinct parts maps as in v0.4.0. v0.4.0 had no cap and ran every use.
MAX_SHARED_REBUILDS = 100_000


def require_points_or_curve(obj: object) -> None:
    """Refuses an argument that is neither an (N, 2) points array nor a curve, with SchemaError.

    A `Set` moves through `e8s.choreo.set_transforms` and `e8s.choreo.set_snapping`.

    >>> require_points_or_curve(np.array([[1.0, 2.0]]))
    """
    if isinstance(obj, np.ndarray | CurveModel):
        return
    raise SchemaError(
        f"`obj` must be points or a curve, got {type(obj).__name__}",
        hint="pass an (N, 2) array or a curve; move a Set with e8s.choreo.set_transforms",
        context={"got": type(obj).__name__},
    )


def anchor_source(obj: Points | CurveModel) -> Points | CurveModel:
    """Returns what anchors are measured on: the points or the curve.

    >>> anchor_source(np.array([[1.0, 2.0]])).tolist()
    [[1.0, 2.0]]
    """
    require_points_or_curve(obj)
    return as_points(obj) if isinstance(obj, np.ndarray) else obj


def about_point(obj: Points | CurveModel, about: About) -> Point:
    """Resolves "center" (box center), "centroid" (mean) or a point to coordinates.

    >>> about_point(np.array([[0.0, 0.0], [2.0, 4.0]]), "center")
    (1.0, 2.0)
    """
    if not isinstance(about, str):
        return float(about[0]), float(about[1])
    measure = pick("anchor", about, {"center": center, "centroid": centroid})
    return measure(anchor_source(obj))


def apply_matrix[T: (Points, CurveModel)](obj: T, matrix: Matrix) -> T:
    """Maps points or a curve through an affine matrix.

    >>> from e8s.geo.affine import translation_matrix
    >>> apply_matrix(np.array([[0.0, 0.0]]), translation_matrix(1, 0)).tolist()
    [[1.0, 0.0]]
    """
    require_points_or_curve(obj)
    if isinstance(obj, np.ndarray):
        return transform_points(as_points(obj), matrix)
    return transform_curve(cast(AnyCurve, obj), matrix)


def apply_pointwise[T: (Points, CurveModel)](obj: T, fn: PointMap) -> T:
    """Maps points, or a curve's points, through `fn`.

    >>> apply_pointwise(np.array([[1.0, 1.0]]), lambda p: p * 2).tolist()
    [[2.0, 2.0]]
    """
    require_points_or_curve(obj)
    if isinstance(obj, np.ndarray):
        return fn(as_points(obj))
    return map_curve(obj, fn)


def _ring(pts: Points) -> tuple[Point, ...]:
    return tuple((float(x), float(y)) for x, y in pts)


def _join_parts(curve: CurveModel) -> tuple[CurveModel, ...]:
    return curve.parts if isinstance(curve, CompositeCurve) else ()


def _require_uses_within_cap(curve: CurveModel) -> None:
    distinct = 0

    def uses(_node: CurveModel, parts: tuple[int, ...]) -> int:
        nonlocal distinct
        distinct += 1
        return 1 + sum(parts)

    total: int = map_nested(curve, _join_parts, uses)
    extra = total - distinct
    if extra > MAX_SHARED_REBUILDS:
        raise GeometryError(
            f"mapping the curve rebuilds {total} curves for its {distinct} distinct ones: "
            f"sharing parts adds {extra} rebuilds, over the cap of {MAX_SHARED_REBUILDS}",
            hint="stop reusing one join as several parts of the next, or join copies",
            context={
                "curves": total,
                "distinct": distinct,
                "extra": extra,
                "cap": MAX_SHARED_REBUILDS,
            },
        )


def map_curve(curve: CurveModel, fn: PointMap) -> AnyCurve:
    """Maps a curve's defining points; curves without them become a dense Polyline.

    Segments, polylines, splines and Béziers keep their family; composites map each part. A
    part used more than once is mapped once per use, in depth-first order, so `fn` sees every
    use; the walk keeps its own stack. The rebuilds that sharing adds, uses beyond the distinct
    curves, are counted against MAX_SHARED_REBUILDS before `fn` first runs.

    >>> map_curve(Segment(a=(0, 0), b=(1, 0)), lambda p: p + 1).b
    (2.0, 1.0)
    """
    _require_uses_within_cap(curve)
    built: list[AnyCurve] = []
    pending: list[tuple[CurveModel, bool]] = [(curve, False)]
    while pending:
        node, ready = pending.pop()
        parts = _join_parts(node)
        if not parts:
            built.append(_map_points(node, fn))
        elif not ready:
            pending.append((node, True))
            pending.extend((part, False) for part in reversed(parts))
        else:
            mapped = tuple(built[-len(parts) :])
            del built[-len(parts) :]
            built.append(CompositeCurve(parts=mapped))
    return built[0]


def _map_points(curve: CurveModel, fn: PointMap) -> AnyCurve:
    if isinstance(curve, Segment):
        a, b = fn(np.array([curve.a, curve.b], dtype=float))
        return Segment(a=(float(a[0]), float(a[1])), b=(float(b[0]), float(b[1])))
    if isinstance(curve, Polyline | SplineCurve):
        return curve.replace(points=_ring(fn(np.asarray(curve.points, float))))
    if isinstance(curve, BezierCurve):
        return BezierCurve(control=_ring(fn(np.asarray(curve.control, dtype=float))))
    pts = curve.to_polyline(FALLBACK_TOL)
    if curve.closed:
        pts = pts[:-1]
    return Polyline(points=_ring(fn(pts)), closed=curve.closed)
