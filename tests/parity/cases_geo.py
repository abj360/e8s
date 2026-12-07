#!/usr/bin/env python3

"""
cases_geo.py --- parity cases for the geo area: curve evaluation, arc length and projection,
through geo_text.py SVG path data, stroke fonts and text layout, and through geo_transforms.py
affine maps, transforms and snapping, through geo_regions.py, geo_region_shapes.py and
geo_region_exact.py region validity, area and covers, through geo_shapes.py the shape
constructors a ledger defect changed, through geo_spacing.py, geo_spacing_inputs.py and
geo_spacing_fixes.py spacing, fills and scatter, and through geo_measures.py lengths, gaps,
nearest neighbours, distance matrices and the mirror-axis search

Every curve kind is built on the side under test from the same fields, and seeded curves come
from `e8s.seeded_rng(SEED)`, so the oracle and the working tree evaluate the same curves.
Positions and arc lengths are `pos:` keys; vertex counts, break counts and errors are discrete.

Projection targets for arc lengths lie on the curve or behind an open curve's ends, where the
distance grows linearly away from the closest point. For a target off the curve the distance
is flat at its minimum, so the golden-section search ends on last-bit differences in the
distance: sin, cos and pow from the platform's libm or numpy's SIMD loops against libm, BLAS
matrix products, and `np.interp`'s fused multiply-add on arm64 (polylines differ by 8e-9 m
with none of the others). That moves the arc length by up to about 7e-8 m on every platform,
inside the search's own precision but past the 1e-9 m gate, while the distance from the
target to the projected point, flat in the same way, moves by far less than the gate. Off
the curve, that distance is the gated output.

Contains:
    describe_error(): records the class and code of an error a call raised
    every_kind(): builds one curve of every kind, a closed variant where one exists, and joins
        and trims of them
    seeded_curves(): builds seeded polylines, splines, Bézier curves and spirals
    curve_points_for_every_kind(): samples points and tangents at 1,001 arc lengths per curve,
        with lengths and breaks
    curve_inverse_edge_rules(): evaluates arc lengths on table nodes, plateaus and both ends
    curve_projection_scan_and_golden_section(): projects targets on every curve and behind the
        ends of open ones
    curve_projection_off_curve(): projects targets off every curve, gating the distance found
    curve_projection_off_curve_arc_length(): records the arc lengths those projections land on
    off_curve_windows(): returns the flat window, the conditioning, of each of those projections
    curve_polylines_for_every_kind(): flattens every curve within two tolerances
    point_at_batches_timed(): samples large batches of arc lengths on fresh curves, every
        point gated
    point_at_small_batches_timed(): samples many small batches, where per-call cost dominates,
        every point gated
    curve_nan_inputs(): records the error class of NaN arc lengths and targets
    custom_curve_subclass(): records what a curve subclass outside the known kinds does
    non_finite_curves_raise_geometry_errors(): records the error of curves whose results overflow
    deep_curve_nesting(): records what deeply nested trims and joins do
    CASES: the geo area's cases, with geo_text.py's TEXT_CASES, geo_transforms.py's
        TRANSFORM_CASES, geo_allocations.py's ALLOCATION_CASES, geo_regions.py's
        REGION_CASES, geo_region_shapes.py's REGION_SHAPE_CASES, geo_region_exact.py's
        EXACT_CASES, geo_shapes.py's SHAPE_CASES, geo_spacing.py's SPACING_CASES,
        geo_spacing_inputs.py's INPUT_CASES, geo_spacing_fixes.py's FIX_CASES and
        geo_measures.py's MEASURE_CASES
"""

import math
from collections.abc import Callable, Mapping
from types import ModuleType
from typing import Any, Literal

import numpy as np
from pydantic import JsonValue

from tests.parity.cases import Case, Output
from tests.parity.geo_allocations import ALLOCATION_CASES
from tests.parity.geo_measures import MEASURE_CASES
from tests.parity.geo_region_exact import EXACT_CASES
from tests.parity.geo_region_shapes import REGION_SHAPE_CASES
from tests.parity.geo_regions import REGION_CASES
from tests.parity.geo_shapes import SHAPE_CASES
from tests.parity.geo_spacing import SPACING_CASES
from tests.parity.geo_spacing_fixes import FIX_CASES
from tests.parity.geo_spacing_inputs import INPUT_CASES
from tests.parity.geo_text import TEXT_CASES
from tests.parity.geo_transforms import TRANSFORM_CASES

SEED = 20261129
SAMPLES = 1_001
OVERSHOOT = 0.1
SEEDED_CURVES = 24
SEEDED_POINTS = (3, 9)
SEEDED_SPAN_M = 20.0
PROJECTION_TARGETS = 13
PROJECTION_OFFSET_M = 0.05
OFF_CURVE_OFFSETS_M = (0.05, 0.3, -0.3)
CURVATURE_STEP_M = 1e-4
STIFFNESS_FLOOR = 1e-12
WINDOW_FLOOR_ULPS = 4
EPSILON = float(np.finfo(np.float64).eps)
POLYLINE_TOLS = (0.05, 0.002)
TIMED_BATCH = 20_000
TIMED_REPEATS = 3
SMALL_BATCH = 8
SMALL_BATCHES = 150
NUDGES = 3
SVG_PATH = "M0 0 L200 0 Q300 0 300 100 C300 200 200 300 100 300 A300 200 30 0 1 -100 150 L0 0 Z"
OPEN_SVG_PATH = "M0 0 L200 0 Q300 0 300 100 C300 200 200 300 100 300 A300 200 30 0 0 -100 150"
SVG_TRANSFORM = ((0.01, 0.0, 1.0), (0.0, -0.01, 2.0), (0.0, 0.0, 1.0))
PLATEAU_SVG_PATH = "M0 0 L0 0 L1 0 Q2 0 2 1 L2 1 L2 3"
HUGE = 1e308
HUGE_SCALE = ((HUGE, 0.0, 0.0), (0.0, HUGE, 0.0), (0.0, 0.0, 1.0))
EXTREME_SVG_PATHS = (
    "M0 0 L1e308 0 L-1e308 0",
    "M0 0 L1e300 1e300 L-1e300 -1e300 L1e300 1e300",
    "M0 0 C1e200 0 1e200 1e200 0 1e200",
)


def describe_error(error: Exception) -> dict[str, JsonValue]:
    """Records the class and code of an error a call raised.

    Args:
        error: The raised error.

    Returns:
        record: `error` holds the class name and `code` the error code, or None for an error
            outside e8s.
    """
    code = getattr(error, "code", None)
    return {"error": type(error).__name__, "code": None if code is None else str(code.value)}


# Any: curves are models of the e8s module under test, which has no static type here.
def every_kind(e8s: ModuleType) -> dict[str, Any]:
    """Builds one curve of every kind, closed variants, and joins and trims of them.

    Args:
        e8s: The e8s module under test.

    Returns:
        curves: Name to curve, in a fixed order.
    """
    spline = e8s.SplineCurve(points=((0.0, 0.0), (1.0, 2.1), (2.7, -0.3), (4.1, 1.9)))
    arc = e8s.ArcCurve(center=(0.3, 0.7), radius=2.9, start_deg=17.0, sweep_deg=-233.0)
    bezier = e8s.BezierCurve(control=((0.0, 0.0), (1.0, 2.0), (3.0, -1.0), (4.0, 0.0)))
    corner = e8s.CompositeCurve(
        parts=(
            e8s.Segment(a=(0.0, 0.0), b=(2.0, 0.0)),
            e8s.ArcCurve(center=(2.0, 1.0), radius=1.0, start_deg=-90.0, sweep_deg=180.0),
            e8s.Segment(a=(2.0, 2.0), b=(0.0, 2.0)),
            e8s.Segment(a=(0.0, 2.0), b=(0.0, 0.0)),
        ),
        closed=True,
    )
    circle = e8s.CircleCurve(center=(1.1, -0.4), radius=1.7, start_deg=41.0)
    return {
        "segment": e8s.Segment(a=(0.1, 0.3), b=(4.7, -2.9)),
        "polyline": e8s.Polyline(points=((0.0, 0.0), (1.3, 0.7), (2.9, -0.4), (3.3, 2.2))),
        "polyline_closed": e8s.Polyline(
            points=((0.0, 0.0), (3.0, 0.5), (2.5, 2.0), (0.5, 1.5)), closed=True
        ),
        "arc": arc,
        "circle": circle,
        "circle_clockwise": e8s.CircleCurve(center=(0.0, 0.0), radius=2.0, ccw=False),
        "ellipse": e8s.EllipseCurve(center=(0.5, -1.0), rx=3.0, ry=1.2, rotation_deg=25.0),
        "spline": spline,
        "spline_closed": e8s.SplineCurve(
            points=((0.0, 0.0), (2.0, 0.5), (2.5, 2.5), (0.0, 2.0)), closed=True
        ),
        "spline_chordal": e8s.SplineCurve(
            points=((0.0, 0.0), (1.0, 1.0), (3.0, 1.5), (4.0, 0.0)), alpha=1.0
        ),
        "spline_alpha_07": e8s.SplineCurve(points=((0.0, 0.0), (1.0, 1.5), (2.0, 0.0)), alpha=0.7),
        "bezier": bezier,
        "bezier_quadratic": e8s.BezierCurve(control=((0.0, 0.0), (1.0, 2.0), (2.0, 0.0))),
        "bezier_degree_6": e8s.BezierCurve(
            control=tuple((float(i), float((i * 5) % 7) - 3.0) for i in range(7))
        ),
        "svg": e8s.SvgCurve(d=SVG_PATH, transform=SVG_TRANSFORM, closed=True),
        "svg_open": e8s.SvgCurve(d=OPEN_SVG_PATH),
        "spiral": e8s.SpiralCurve(center=(0.2, 0.1), r0=0.5, r1=3.1, turns=2.3, start_deg=11.0),
        "composite": corner,
        "trimmed": e8s.TrimmedCurve(base=spline, s0=0.5, s1=2.0),
        "reversed_arc": arc.reversed(),
        "trimmed_circle": e8s.TrimmedCurve(base=circle, s0=9.0, s1=2.5),
        "trimmed_composite": e8s.TrimmedCurve(base=corner, s0=7.5, s1=1.0),
        "trimmed_bezier": e8s.TrimmedCurve(base=bezier, s0=0.2, s1=3.9),
    }


# Any: as above, the curves are the e8s module's own models.
def seeded_curves(e8s: ModuleType) -> list[Any]:
    """Builds seeded polylines, splines, Bézier curves and spirals.

    Args:
        e8s: The e8s module under test.

    Returns:
        curves: SEEDED_CURVES curves, the kind cycling through the four.
    """
    rng = e8s.seeded_rng(SEED)
    curves: list[Any] = []
    for index in range(SEEDED_CURVES):
        count = int(rng.integers(*SEEDED_POINTS))
        points = tuple(
            (float(x), float(y)) for x, y in rng.uniform(-SEEDED_SPAN_M, SEEDED_SPAN_M, (count, 2))
        )
        kind = index % 4
        if kind == 0:
            curves.append(e8s.Polyline(points=points, closed=bool(rng.integers(0, 2))))
        elif kind == 1:
            curves.append(
                e8s.SplineCurve(points=points, closed=bool(rng.integers(0, 2)), alpha=0.5)
            )
        elif kind == 2:
            curves.append(e8s.BezierCurve(control=points))
        else:
            r0, r1 = (float(r) for r in rng.uniform(0.0, SEEDED_SPAN_M, 2))
            turns = float(rng.uniform(0.2, 6.0))
            curves.append(
                e8s.SpiralCurve(center=points[0], r0=r0, r1=r1, turns=turns, start_deg=0.0)
            )
    return curves


def _arc_lengths(length: float) -> np.ndarray:
    return np.linspace(-OVERSHOOT * length, (1.0 + OVERSHOOT) * length, SAMPLES)


def _call(run: Callable[[], object]) -> object:
    try:
        return run()
    except Exception as error:
        return describe_error(error)


def curve_points_for_every_kind(e8s: ModuleType) -> Mapping[str, Output]:
    """Samples points and tangents at 1,001 arc lengths per curve, with lengths and breaks.

    Arc lengths run from 10% before the start to 10% past the end, so open curves clamp and
    closed ones wrap.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: `pos:` points, tangents, lengths and breaks of every curve, plus the break
            counts.
    """
    curves = [*every_kind(e8s).values(), *seeded_curves(e8s)]
    points, tangents, lengths, breaks, break_counts = [], [], [], [], []
    for curve in curves:
        length = curve.length()
        lengths.append(length)
        s = _arc_lengths(length)
        points.append(curve.point_at(s))
        tangents.append(curve.tangent_at(s))
        inner = curve._breaks()
        breaks.append(inner)
        break_counts.append(len(inner))
    return {
        "pos:points": np.concatenate(points),
        "pos:tangents": np.concatenate(tangents),
        "pos:lengths": np.array(lengths, dtype=np.float64),
        "pos:breaks": np.concatenate(breaks),
        "break_counts": np.array(break_counts, dtype=np.int64),
    }


# Any: the curve is the e8s module's own model.
def _edge_lengths(curve: Any) -> list[float]:
    length = float(curve.length())
    nodes = [float(s) for s in curve._breaks()]
    edges = [0.0, -0.0, length, float(np.nextafter(length, 0.0)), *nodes]
    edges += [float(np.nextafter(node, np.inf)) for node in nodes[:NUDGES]]
    edges += [float(np.nextafter(node, -np.inf)) for node in nodes[-NUDGES:]]
    if not curve.closed:
        edges += [-1.0, length + 1.0, float(np.nextafter(length, np.inf)), -np.inf, np.inf]
    return edges


def curve_inverse_edge_rules(e8s: ModuleType) -> Mapping[str, Output]:
    """Evaluates arc lengths on table nodes, zero-length plateaus and both ends of each curve.

    A plateau is a run of equal arc lengths in the table, from a piece of zero length; the
    inverse must pick the same table entry there as `np.interp`.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: `pos:` points and tangents at the edge arc lengths, and the outcome of each
            curve whose tangent is undefined.
    """
    curves = [
        e8s.EllipseCurve(center=(0.0, 0.0), rx=2.0, ry=1.0),
        e8s.SplineCurve(points=((0.0, 0.0), (0.0, 0.0), (1.0, 1.0), (2.0, 0.0))),
        e8s.SvgCurve(d=PLATEAU_SVG_PATH),
        e8s.SpiralCurve(center=(0.0, 0.0), r0=0.0, r1=2.0, turns=1.5),
        e8s.BezierCurve(control=((1.0, 1.0), (1.0, 1.0), (1.0, 1.0))),
        e8s.BezierCurve(control=((0.0, 0.0), (2.0, 0.0), (1.0, 0.0), (3.0, 0.0))),
        e8s.Polyline(points=((0.0, 0.0), (1.0, 0.0), (1.0, 0.0), (1.0, 2.0))),
    ]
    points: list[np.ndarray] = []
    tangents: list[np.ndarray] = []
    outcomes: list[JsonValue] = []
    for curve in curves:
        s = np.array(_edge_lengths(curve), dtype=np.float64)
        points.append(curve.point_at(s))
        try:
            tangents.append(curve.tangent_at(s))
        except Exception as error:
            outcomes.append(describe_error(error))
        else:
            outcomes.append("ok")
    return {
        "pos:points": np.concatenate(points),
        "pos:tangents": np.concatenate(tangents),
        "tangent_outcomes": outcomes,
    }


# Any: the curve is the e8s module's own model.
def _targets(curve: Any) -> list[tuple[float, float]]:
    length = curve.length()
    s = np.linspace(0.0, length, PROJECTION_TARGETS)
    targets = curve.point_at(s)
    if not curve.closed:
        ends = curve.point_at(np.array([0.0, length]))
        outward = curve.tangent_at(np.array([0.0, length])) * np.array([[-1.0], [1.0]])
        targets = np.concatenate([targets, ends + PROJECTION_OFFSET_M * outward])
    return [(float(x), float(y)) for x, y in targets]


def curve_projection_scan_and_golden_section(e8s: ModuleType) -> Mapping[str, Output]:
    """Projects targets on every curve, and 5 cm behind each end of an open one, onto it.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: `pos:` arc lengths of the closest points and the points themselves.
    """
    projected: list[float] = []
    closest: list[np.ndarray] = []
    for curve in every_kind(e8s).values():
        for target in _targets(curve):
            s = float(curve.project(target))
            projected.append(s)
            closest.append(curve.point_at(s))
    return {
        "pos:projected": np.array(projected, dtype=np.float64),
        "pos:closest": np.array(closest, dtype=np.float64),
    }


def curve_projection_off_curve(e8s: ModuleType) -> Mapping[str, Output]:
    """Projects targets 5 cm and 30 cm to the left and 30 cm to the right of every curve.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: `pos:` distance from each target to the point its projection lands on.
    """
    distances: list[float] = []
    for curve in every_kind(e8s).values():
        s = np.linspace(0.0, curve.length(), PROJECTION_TARGETS)
        points, normals = curve.point_at(s), curve.normal_at(s)
        for offset in OFF_CURVE_OFFSETS_M:
            for x, y in points + offset * normals:
                closest = curve.point_at(curve.project((float(x), float(y))))
                distances.append(float(np.hypot(closest[0] - x, closest[1] - y)))
    return {"pos:distance": np.array(distances, dtype=np.float64)}


def curve_projection_off_curve_arc_length(e8s: ModuleType) -> Mapping[str, Output]:
    """Records the arc length each off-curve target projects to, the ill-conditioned output.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: `pos:` arc length of each projection, targets as in curve_projection_off_curve.
    """
    arc_lengths: list[float] = []
    for curve in every_kind(e8s).values():
        s = np.linspace(0.0, curve.length(), PROJECTION_TARGETS)
        points, normals = curve.point_at(s), curve.normal_at(s)
        for offset in OFF_CURVE_OFFSETS_M:
            arc_lengths.extend(
                curve.project((float(x), float(y))) for x, y in points + offset * normals
            )
    return {"pos:arc_length": np.array(arc_lengths, dtype=np.float64)}


def _off_curve_window(curve: Any, target: np.ndarray, s: float) -> float:
    """Returns the flat window of one projection, from the curvature at its foot."""
    lo, hi = max(s - CURVATURE_STEP_M, 0.0), min(s + CURVATURE_STEP_M, curve.length())
    before, after = curve.tangent_at(lo), curve.tangent_at(hi)
    turn = float(before[0] * after[1] - before[1] * after[0])
    curvature = turn / (hi - lo) if hi > lo else 0.0
    offset = target - curve.point_at(s)
    distance = float(np.hypot(*offset))
    along_normal = float(np.dot(offset, curve.normal_at(s)))
    stiffness = max(abs(1.0 - curvature * along_normal), STIFFNESS_FLOOR)
    rounding = 2.0 * EPSILON * float(np.hypot(*target)) * distance
    return max(math.sqrt(rounding / stiffness), WINDOW_FLOOR_ULPS * float(np.spacing(abs(s))))


def off_curve_windows(e8s: ModuleType) -> np.ndarray:
    """Returns the flat window of each off-curve projection, in curve_projection_off_curve order.

    The squared distance f(s) from a target at distance h to the curve is computed from absolute
    coordinates, so it carries a rounding of about 2 eps |target| h. Near its minimum f rises as
    (1 - kappa h) (s - s*)^2, kappa the curvature and h measured along the normal, so
    golden-section search can stop anywhere within sqrt(2 eps |target| h / |1 - kappa h|) of
    the minimum: the arc length's conditioning, which last-bit differences move it within.
    Where the distance is not flat, such as a target that clamps near the curve's length,
    that window falls below one ulp of the arc length, yet the arc length itself (a sum along
    the curve's table) can differ by its last bits between platforms; so each window is at
    least WINDOW_FLOOR_ULPS ulps of its arc length.

    Args:
        e8s: The e8s module to evaluate the curves with.

    Returns:
        windows: One window in meters per target.
    """
    windows: list[float] = []
    for curve in every_kind(e8s).values():
        s = np.linspace(0.0, curve.length(), PROJECTION_TARGETS)
        points, normals = curve.point_at(s), curve.normal_at(s)
        for offset in OFF_CURVE_OFFSETS_M:
            windows.extend(
                _off_curve_window(curve, target, curve.project((float(x), float(y))))
                for target in points + offset * normals
                for x, y in (target,)
            )
    return np.asarray(windows, dtype=np.float64)


def curve_polylines_for_every_kind(e8s: ModuleType) -> Mapping[str, Output]:
    """Flattens every curve within two chord tolerances.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: `pos:` vertices of every polyline and the vertex count of each.
    """
    vertices, counts = [], []
    for curve in every_kind(e8s).values():
        for tol in POLYLINE_TOLS:
            flat = curve.to_polyline(tol)
            vertices.append(flat)
            counts.append(len(flat))
    return {
        "pos:vertices": np.concatenate(vertices),
        "vertex_counts": np.array(counts, dtype=np.int64),
    }


def point_at_batches_timed(e8s: ModuleType) -> Mapping[str, Output]:
    """Samples batches of 20,000 arc lengths, three times, on freshly built curves.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: `pos:` every sampled point of the last batch per curve, each point gated.
    """
    points: list[np.ndarray] = []
    for curve in every_kind(e8s).values():
        s = np.linspace(0.0, curve.length(), TIMED_BATCH)
        batches = [curve.point_at(s) for _ in range(TIMED_REPEATS)]
        points.append(batches[-1])
    return {"pos:points": np.concatenate(points).ravel()}


def point_at_small_batches_timed(e8s: ModuleType) -> Mapping[str, Output]:
    """Samples 150 batches of 8 arc lengths per curve, where the cost per call dominates.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: `pos:` every sampled point of every batch, each point gated.
    """
    points: list[np.ndarray] = []
    for curve in every_kind(e8s).values():
        length = curve.length()
        for batch in range(SMALL_BATCHES):
            start = length * batch / SMALL_BATCHES
            points.append(curve.point_at(np.linspace(start, length, SMALL_BATCH)))
    return {"pos:points": np.concatenate(points).ravel()}


def curve_nan_inputs(e8s: ModuleType) -> Mapping[str, Output]:
    """Records the error each curve method raises for a NaN arc length or target.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: One record per call: the error class and code, or "ok".
    """
    nan = float("nan")
    records: list[JsonValue] = []
    for name in ("segment", "circle", "spline"):
        curve = every_kind(e8s)[name]
        for run in (
            lambda curve=curve: curve.point_at(nan),
            lambda curve=curve: curve.tangent_at(np.array([0.0, nan])),
            lambda curve=curve: curve.project((nan, 0.0)),
        ):
            outcome = _call(run)
            records.append(outcome if isinstance(outcome, dict) else "ok")
    return {"nan_inputs": records}


def custom_curve_subclass(e8s: ModuleType) -> Mapping[str, Output]:
    """Records what a curve subclass outside the known kinds does when it is measured.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: One record per method: the error class and code, or "ok".
    """

    def native(_curve: object, t: np.ndarray) -> np.ndarray:
        return np.stack([4.0 * t, np.sin(t)], axis=1)

    fields = {"__annotations__": {"kind": Literal["wave"]}, "kind": "wave", "_native": native}
    curve = type("Wave", (e8s.CurveModel,), fields)()
    records: list[JsonValue] = []
    for run in (
        curve.length,
        lambda: curve.point_at(0.5),
        lambda: curve.to_polyline(0.1),
    ):
        outcome = _call(run)
        records.append(outcome if isinstance(outcome, dict) else "ok")
    return {"custom_curve": records}


def non_finite_curves_raise_geometry_errors(e8s: ModuleType) -> Mapping[str, Output]:
    """Records the error of each method on curves whose lengths or points overflow.

    Also builds a one-part join of an overflowing SVG curve and records whether building it,
    then each method on it, raises.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: One record per call: the error class, code, context and message, or "ok";
            `one_part_join` holds the build's record, then one per method when it was built.
    """
    square = ((0.0, 0.0), (5.0, 0.0), (5.0, 5.0), (0.0, 5.0))
    curves = [
        e8s.SplineCurve(points=square, alpha=HUGE),
        e8s.SvgCurve(d="M0 0 L1 0", transform=HUGE_SCALE),
        *(e8s.SvgCurve(d=d) for d in EXTREME_SVG_PATHS),
    ]
    records: list[JsonValue] = []
    for curve in curves:
        records.extend(
            _outcome(run)
            for run in (
                curve.length,
                lambda curve=curve: curve.point_at(0.5),
                lambda curve=curve: curve.tangent_at(0.5),
                lambda curve=curve: curve.to_polyline(0.1),
                lambda curve=curve: curve.project((0.0, 0.0)),
            )
        )
    join_records: list[JsonValue] = []
    try:
        join = e8s.CompositeCurve(parts=(e8s.SvgCurve(d=EXTREME_SVG_PATHS[0]),))
    except Exception as error:
        join_records.append(_error_record(error))
    else:
        join_records.append("ok")
        join_records.extend(_outcome(run) for run in (join.length, lambda: join.point_at(0.5)))
    return {"non_finite": records, "one_part_join": join_records}


def _error_record(error: Exception) -> JsonValue:
    record = describe_error(error)
    record["context"] = getattr(error, "context", None)
    record["message"] = getattr(error, "message", None)
    return record


def _outcome(run: Callable[[], object]) -> JsonValue:
    try:
        run()
    except Exception as error:
        return _error_record(error)
    return "ok"


NESTINGS = (("trimmed", 200), ("trimmed", 2000), ("composite", 200))


def deep_curve_nesting(e8s: ModuleType) -> Mapping[str, Output]:
    """Records what trims and joins nested 200 and 2,000 levels deep do.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: Per nesting, the class of the error that stopped the build, if one did, and
            the outcome of each operation.
    """
    records: list[JsonValue] = []
    for kind, levels in NESTINGS:
        curve = e8s.Segment(a=(0.0, 0.0), b=(1.0, 0.0))
        record: dict[str, JsonValue] = {"kind": kind, "levels": levels}
        try:
            for _ in range(levels):
                nested = curve.substring(0.0, 1.0) if kind == "trimmed" else None
                curve = nested or e8s.CompositeCurve(parts=(curve,))
        except Exception as error:
            record["build"] = type(error).__name__
        for name, run in (
            ("length", curve.length),
            ("point_at", lambda curve=curve: curve.point_at(0.5)),
            ("tangent_at", lambda curve=curve: curve.tangent_at(0.5)),
            ("project", lambda curve=curve: curve.project((0.5, 1.0))),
        ):
            try:
                run()
            except Exception as error:
                record[name] = type(error).__name__
            else:
                record[name] = "ok"
        records.append(record)
    return {"nesting": records}


CASES = (
    Case(area="geo", name="curve_points_for_every_kind", run=curve_points_for_every_kind),
    Case(area="geo", name="curve_inverse_edge_rules", run=curve_inverse_edge_rules),
    Case(
        area="geo",
        name="curve_projection_scan_and_golden_section",
        run=curve_projection_scan_and_golden_section,
    ),
    Case(area="geo", name="curve_projection_off_curve", run=curve_projection_off_curve),
    Case(
        area="geo",
        name="curve_projection_off_curve_arc_length",
        run=curve_projection_off_curve_arc_length,
    ),
    Case(area="geo", name="curve_polylines_for_every_kind", run=curve_polylines_for_every_kind),
    Case(area="geo", name="point_at_batches_timed", run=point_at_batches_timed, timed=True),
    Case(
        area="geo",
        name="point_at_small_batches_timed",
        run=point_at_small_batches_timed,
        timed=True,
    ),
    Case(area="geo", name="curve_nan_inputs", run=curve_nan_inputs),
    Case(area="geo", name="custom_curve_subclass", run=custom_curve_subclass),
    Case(
        area="geo",
        name="non_finite_curves_raise_geometry_errors",
        run=non_finite_curves_raise_geometry_errors,
    ),
    Case(area="geo", name="deep_curve_nesting", run=deep_curve_nesting),
    *TEXT_CASES,
    *TRANSFORM_CASES,
    *ALLOCATION_CASES,
    *REGION_CASES,
    *REGION_SHAPE_CASES,
    *EXACT_CASES,
    *SHAPE_CASES,
    *SPACING_CASES,
    *INPUT_CASES,
    *FIX_CASES,
    *MEASURE_CASES,
)
