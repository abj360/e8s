"""
affine.py --- builds 3x3 affine matrices and maps points, facings and curves through them

Curves stay exact where the family is closed under the map: point-defined curves
(segments, polylines, splines, Béziers, SVG paths) under any affine map, and arcs, circles
and spirals under similarities (rotation, translation, uniform scale, mirror). Anything
else is mapped as a dense polyline.

The matrices, the point and facing maps and the similarity test come from the compiled core;
this module keeps transform_curve, which builds the mapped curve models.

Contains:
    translation_matrix(): builds a translation
    rotation_matrix(): builds a counter-clockwise rotation about a point
    scale_matrix(): builds a scale about a point
    mirror_matrix(): builds a reflection across the line through two points
    skew_matrix(): builds a shear about a point
    is_similarity(): reports whether a map preserves shape (angles and length ratios)
    transform_points(): maps an (N, 2) array
    transform_facing(): maps a facing so it points the same way relative to the mapped picture
    transform_curve(): maps a curve, keeping its family when exact
    map_nested(): folds a curve from its parts' results, innermost first, without recursion
"""

from collections.abc import Callable
from typing import cast

import numpy as np
import numpy.typing as npt

from e8s._core.geo import FALLBACK_TOL as FALLBACK_TOL
from e8s._core.geo import SIMILARITY_TOL as SIMILARITY_TOL
from e8s._core.geo import compose_rows, map_ring, round_frame, similarity_parts
from e8s._core.geo import is_similarity as is_similarity
from e8s._core.geo import mirror_matrix as mirror_matrix
from e8s._core.geo import rotation_matrix as rotation_matrix
from e8s._core.geo import scale_matrix as scale_matrix
from e8s._core.geo import skew_matrix as skew_matrix
from e8s._core.geo import transform_facing as transform_facing
from e8s._core.geo import transform_points as transform_points
from e8s._core.geo import translation_matrix as translation_matrix
from e8s.geo.curves import (
    AnyCurve,
    ArcCurve,
    BezierCurve,
    CircleCurve,
    CompositeCurve,
    CurveModel,
    Polyline,
    Segment,
    SpiralCurve,
    SplineCurve,
    SvgCurve,
    TrimmedCurve,
)

type Matrix = npt.NDArray[np.float64]


def _map_round(curve: ArcCurve | CircleCurve | SpiralCurve, matrix: Matrix) -> AnyCurve:
    start = curve.point_at(0.0)
    scale, flips, center, start_deg = round_frame(
        matrix, curve.center, (float(start[0]), float(start[1]))
    )
    if isinstance(curve, ArcCurve):
        sweep = -curve.sweep_deg if flips else curve.sweep_deg
        return ArcCurve(
            center=center, radius=curve.radius * scale, start_deg=start_deg, sweep_deg=sweep
        )
    if isinstance(curve, CircleCurve):
        return CircleCurve(
            center=center, radius=curve.radius * scale, start_deg=start_deg, ccw=curve.ccw != flips
        )
    if flips:
        return _fallback(curve, matrix)
    return curve.replace(
        center=center, r0=curve.r0 * scale, r1=curve.r1 * scale, start_deg=start_deg
    )


def _fallback(curve: AnyCurve, matrix: Matrix) -> Polyline:
    pts = curve.to_polyline(FALLBACK_TOL)
    if curve.closed:
        pts = pts[:-1]
    mapped = transform_points(pts, matrix).tolist()
    return Polyline(points=tuple((x, y) for x, y in mapped), closed=curve.closed)


def map_nested[R](
    curve: CurveModel,
    parts_of: Callable[[CurveModel], tuple[CurveModel, ...]],
    build: Callable[[CurveModel, tuple[R, ...]], R],
) -> R:
    """Folds a curve from the bottom up, each distinct nested curve once, with no recursion.

    Joins and trims nest up to MAX_CURVE_DEPTH levels, and recursing through them overflows a
    small thread stack on CPython 3.13, so the walk keeps its own stack. A part shared by
    several joins is built once and reused, so `build` must be pure; distinct curves are built
    in the order a depth-first recursion would first reach them.

    Args:
        curve: The curve to fold.
        parts_of: Returns the curves a curve is built from, or () for one built on its own.
        build: Builds one curve's result from its parts' results, in the order parts_of gave.

    Returns:
        result: The result for `curve`.

    >>> from e8s.geo.curves import CompositeCurve
    >>> join = CompositeCurve(parts=(Segment(a=(0, 0), b=(1, 0)),))
    >>> parts = lambda c: c.parts if isinstance(c, CompositeCurve) else ()
    >>> build = lambda c, done: CompositeCurve(parts=done) if done else c.replace(b=(2.0, 0.0))
    >>> map_nested(join, parts, build).parts[0].b
    (2.0, 0.0)
    """
    rebuilt: dict[int, R] = {}
    pending: list[tuple[CurveModel, bool]] = [(curve, False)]
    while pending:
        node, ready = pending.pop()
        if id(node) in rebuilt:
            continue
        parts = parts_of(node)
        if ready or not parts:
            rebuilt[id(node)] = build(node, tuple(rebuilt[id(part)] for part in parts))
            continue
        pending.append((node, True))
        pending.extend((part, False) for part in reversed(parts))
    return rebuilt[id(curve)]


def _map_leaf(curve: AnyCurve, matrix: Matrix, *, similar: bool) -> AnyCurve:
    if isinstance(curve, Segment):
        a, b = map_ring((curve.a, curve.b), matrix)
        return Segment(a=a, b=b)
    if isinstance(curve, Polyline | SplineCurve):
        return curve.replace(points=map_ring(curve.points, matrix))
    if isinstance(curve, BezierCurve):
        return BezierCurve(control=map_ring(curve.control, matrix))
    if isinstance(curve, SvgCurve):
        return curve.replace(transform=compose_rows(matrix, curve.transform))
    if isinstance(curve, ArcCurve | CircleCurve | SpiralCurve) and similar:
        return _map_round(curve, matrix)
    return _fallback(curve, matrix)


def transform_curve(curve: AnyCurve, matrix: Matrix) -> AnyCurve:
    """Maps a curve; the result keeps its family whenever the map allows it exactly.

    >>> transform_curve(Segment(a=(0, 0), b=(1, 0)), translation_matrix(0, 2)).a
    (0.0, 2.0)
    """
    similar = is_similarity(matrix)

    def parts_of(node: CurveModel) -> tuple[CurveModel, ...]:
        if isinstance(node, CompositeCurve):
            return node.parts
        if isinstance(node, TrimmedCurve) and similar:
            return (node.base,)
        return ()

    def build(node: CurveModel, parts: tuple[AnyCurve, ...]) -> AnyCurve:
        if isinstance(node, CompositeCurve):
            return CompositeCurve(parts=parts)
        if isinstance(node, TrimmedCurve) and similar:
            scale, _ = similarity_parts(matrix)
            return TrimmedCurve(base=parts[0], s0=node.s0 * scale, s1=node.s1 * scale)
        return _map_leaf(cast(AnyCurve, node), matrix, similar=similar)

    return map_nested(curve, parts_of, build)
