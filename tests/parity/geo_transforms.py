#!/usr/bin/env python3

"""
geo_transforms.py --- parity cases for affine maps, transforms and snapping on points, curves
and sets

Points come from `e8s.seeded_rng(SEED)` and sets are built from them, so both sides move the
same objects. Positions are `pos:` keys and matrix linear parts `val:` keys. A facing or a
curve's `*_deg` field is written as its cosine and sine under `pos:`, so a turn that lands on
either side of 0 or 360 degrees (or of -180 and 180) compares by direction, not by its wrap.
Kinds, shapes, counts and errors are discrete.

Contains:
    POINT_SHAPES: the point counts of the seeded point arrays
    seeded_points(): builds seeded point arrays within SPAN_M of the origin
    seeded_set(): builds a seeded set with facings, one placement off the field
    flatten_curve(): splits a curve model's fields into gated floats and a discrete signature
    transforms_on_points(): moves, turns, resizes, mirrors and blends seeded points
    matrices_and_facings(): builds every kind of matrix and maps facings through them
    transforms_on_curves(): maps every curve kind through every kind of matrix
    transforms_on_sets(): moves seeded sets, all spots and a selection, facings following
    snap_reports(): snaps, aligns and distributes points, curves and sets, with snap reports
    transforms_timed(): transforms large and small point arrays and curves, timed
    snapping_timed(): snaps, aligns and distributes large and small point arrays, timed
    set_transforms_timed(): transforms and snaps a set of 200 spots, timed
    TRANSFORM_CASES: the cases above, with geo_transform_inputs.py's INPUT_CASES and
        geo_parameters.py's PARAMETER_CASES
"""

import math
from collections.abc import Mapping
from types import ModuleType
from typing import Any

import numpy as np
from pydantic import JsonValue

from tests.parity.cases import Case, Output
from tests.parity.geo_parameters import PARAMETER_CASES
from tests.parity.geo_transform_inputs import INPUT_CASES

SEED = 20261130
SPAN_M = 50.0
POINT_SHAPES = (1, 2, 7, 40)
SET_SPOTS = 40
TIMED_SET_SPOTS = 200
TIMED_POINTS = 20_000
TIMED_REPEATS = 3
SMALL_POINTS = 8
SMALL_CALLS = 300
DEG_SUFFIX = "_deg"
ANGLES = (37.0, -123.5, 90.0, 360.0, 720.0, 1e-3)
ABOUTS: tuple[Any, ...] = ("center", "centroid", (3.0, -2.0))
MIRROR_AXES: tuple[Any, ...] = ("center", "x", "y", ((1.0, 2.0), (-3.0, 5.0)))
AFFINE_2X3 = ((1.2, -0.3, 4.0), (0.25, 0.9, -1.5))
AFFINE_3X3 = ((0.8, 0.6, -2.0), (-0.6, 0.8, 3.0), (0.0, 0.0, 1.0))
AFFINE_3X3_ARRAY = np.asarray(AFFINE_3X3)
ANCHORS = (
    "center",
    "centroid",
    "front-left",
    "front-center",
    "front-right",
    "back-left",
    "back-center",
    "back-right",
    "left-center",
    "right-center",
)
FACINGS = tuple(float(f) for f in np.arange(0.0, 360.0, 7.3))
PRECISIONS = (0.5, 0.1, 1.0, 0.3)
MODES = ("round", "floor", "ceil")
AXES = ("x", "y", "xy")
ALIGN_VALUES: tuple[Any, ...] = ("mean", "min", "max", 2.5)
HALF_STEPS = ((-0.25, 0.75), (0.25, -0.75), (-0.0, 0.0), (1.5, -2.5), (0.15, 0.45))


def seeded_points(e8s: ModuleType) -> list[np.ndarray]:
    """Builds seeded point arrays within SPAN_M of the origin, one per POINT_SHAPES count.

    Args:
        e8s: The e8s module under test.

    Returns:
        arrays: Float64 (N, 2) arrays in POINT_SHAPES order.
    """
    rng = e8s.seeded_rng(SEED)
    return [rng.uniform(-SPAN_M, SPAN_M, (n, 2)) for n in POINT_SHAPES]


# Any: the set is a model of the e8s module under test, which has no static type here.
def seeded_set(e8s: ModuleType, spots: int = SET_SPOTS) -> Any:
    """Builds a seeded set of `spots` placements with facings; the third is off the field.

    Args:
        e8s: The e8s module under test.
        spots: How many placements the set holds.

    Returns:
        s: The set, with ids S0, S1, and so on.
    """
    rng = e8s.seeded_rng(SEED + spots)
    xy = rng.uniform(-SPAN_M, SPAN_M, (spots, 2))
    facings = rng.uniform(0.0, 360.0, spots)
    rows = tuple(
        e8s.Placement(entity=f"S{i}", x=float(x), y=float(y), facing=float(f), on_field=i != 2)
        for i, ((x, y), f) in enumerate(zip(xy, facings, strict=True))
    )
    return e8s.Set(id="1", counts=0.0, placements=rows)


def _direction(deg: float) -> list[float]:
    rad = math.radians(deg)
    return [math.cos(rad), math.sin(rad)]


def _leaves(name: str, value: object, floats: list[float], signature: list[JsonValue]) -> None:
    if isinstance(value, bool) or value is None or isinstance(value, str):
        signature.append([name, value])
    elif isinstance(value, int | float):
        floats.extend(_direction(float(value)) if name.endswith(DEG_SUFFIX) else [float(value)])
    elif isinstance(value, Mapping):
        signature.append([name, sorted(value)])
        for key in sorted(value):
            _leaves(f"{name}.{key}", value[key], floats, signature)
    elif isinstance(value, list | tuple):
        signature.append([name, len(value)])
        for index, item in enumerate(value):
            _leaves(f"{name}.{index}", item, floats, signature)
    else:
        signature.append([name, repr(value)])


# Any: the curve is a model of the e8s module under test, which has no static type here.
def flatten_curve(curve: Any) -> tuple[list[float], list[JsonValue]]:
    """Splits a curve model's fields into gated floats and a discrete signature.

    Args:
        curve: A curve model of the e8s module under test.

    Returns:
        floats: Every number field in field order; a `*_deg` field as its cosine and sine.
        signature: The kind, text and flag fields, and the length of every nested field.
    """
    floats: list[float] = []
    signature: list[JsonValue] = [type(curve).__name__]
    _leaves("", curve.model_dump(), floats, signature)
    return floats, signature


def _point_runs(e8s: ModuleType, pts: np.ndarray) -> list[np.ndarray]:
    other = pts[::-1] + 1.5
    runs = [e8s.shift(pts, 1.25, -3.5), e8s.interpolate_forms(pts, other, 0.3)]
    runs += [e8s.move_to(pts, anchor, (2.0, -1.0)) for anchor in ANCHORS]
    runs += [e8s.rotate(pts, deg, about=about) for deg in ANGLES for about in ABOUTS]
    runs += [e8s.scale(pts, 2.0, about=about) for about in ABOUTS]
    runs += [e8s.scale(pts, 0.5, 3.0, about=(1.0, 1.0)), e8s.skew(pts, 10.0, -20.0)]
    runs += [e8s.mirror(pts, axis) for axis in MIRROR_AXES]
    runs += [e8s.affine(pts, AFFINE_2X3), e8s.affine(pts, AFFINE_3X3)]
    runs += [e8s.expand(pts, 1.5, about=about) for about in ABOUTS]
    runs += [e8s.contract(pts, 0.25, about=(100.0, 100.0))]
    if len(pts) > 1:
        runs += [e8s.set_interval(pts, 1.25, anchor=a) for a in ("start", "center", "end")]
    return runs


def transforms_on_points(e8s: ModuleType) -> Mapping[str, Output]:
    """Moves, turns, resizes, mirrors, shears, maps and blends seeded point arrays.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: `pos:` every moved point, and the shape of every result.
    """
    results = [run for pts in seeded_points(e8s) for run in _point_runs(e8s, pts)]
    return {
        "pos:points": np.concatenate([r.ravel() for r in results]),
        "shapes": [list(r.shape) for r in results],
    }


# Any: the matrices are numpy arrays built by the module under test.
def _matrices(e8s: ModuleType) -> list[Any]:
    matrices = [e8s.rotation_matrix(deg, about) for deg in ANGLES for about in ((0, 0), (3, -2))]
    matrices += [e8s.scale_matrix(2.0, 2.0, (0, 0)), e8s.scale_matrix(0.5, 3.0, (1.0, -1.0))]
    matrices += [e8s.mirror_matrix((0, 0), (0, 1)), e8s.mirror_matrix((1, 2), (-3, 5))]
    matrices += [e8s.mirror_matrix((1, 1), (4, 1)), e8s.skew_matrix(15.0, -5.0, (2, 2))]
    matrices += [e8s.translation_matrix(3.0, -2.0), e8s.translation_matrix(-0.5, 7)]
    return matrices


def matrices_and_facings(e8s: ModuleType) -> Mapping[str, Output]:
    """Builds every kind of matrix, maps facings through each and asks which are similarities.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: `val:` each matrix's linear part and last row, `pos:` its translation column
            and the direction of every mapped facing, and the similarity verdict of each.
    """
    matrices = _matrices(e8s)
    facings = [_direction(e8s.transform_facing(theta, m)) for m in matrices for theta in FACINGS]
    return {
        "val:linear": np.concatenate([np.asarray(m)[:2, :2].ravel() for m in matrices]),
        "val:last_row": np.concatenate([np.asarray(m)[2] for m in matrices]),
        "pos:translation": np.concatenate([np.asarray(m)[:2, 2] for m in matrices]),
        "pos:facings": np.asarray(facings, dtype=np.float64).ravel(),
        "similar": [bool(e8s.is_similarity(m)) for m in matrices],
    }


def _curves(e8s: ModuleType) -> dict[str, Any]:
    # Imported here: cases_geo imports this module for its CASES.
    from tests.parity.cases_geo import every_kind

    return every_kind(e8s)


def transforms_on_curves(e8s: ModuleType) -> Mapping[str, Output]:
    """Maps every curve kind through every kind of matrix, and turns, moves and pushes them.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: `pos:` the number fields of every mapped curve, and the signature of each.
    """
    floats: list[float] = []
    signatures: list[JsonValue] = []
    for curve in _curves(e8s).values():
        mapped = [e8s.transform_curve(curve, m) for m in _matrices(e8s)]
        mapped += [e8s.rotate(curve, 30.0), e8s.shift(curve, 1.0, -2.0), e8s.mirror(curve, "x")]
        mapped += [e8s.scale(curve, 1.5, about=(0.0, 0.0)), e8s.skew(curve, 12.0)]
        mapped += [e8s.expand(curve, 0.5, about=(0.0, 0.0))]
        for result in mapped:
            numbers, signature = flatten_curve(result)
            floats.extend(numbers)
            signatures.append(signature)
    return {"pos:fields": np.asarray(floats, dtype=np.float64), "signatures": signatures}


def _set_outputs(results: list[Any]) -> dict[str, Output]:
    rows = [p for s in results for p in s.placements]
    return {
        "pos:positions": np.asarray([[p.x, p.y] for p in rows], dtype=np.float64).ravel(),
        "pos:facings": np.asarray([_direction(p.facing) for p in rows], dtype=np.float64).ravel(),
        "on_field": [p.on_field for p in rows],
    }


def _set_runs(e8s: ModuleType, s: Any, sel: Any) -> list[Any]:
    runs = [e8s.shift(s, 1.0, -0.5, sel), e8s.move_to(s, "front-left", (0.0, 0.0), sel)]
    runs += [e8s.rotate(s, deg, about, sel) for deg in ANGLES for about in ABOUTS]
    runs += [e8s.scale(s, 1.5, None, "centroid", sel), e8s.skew(s, 8.0, 3.0, "center", sel)]
    runs += [e8s.mirror(s, axis, sel) for axis in MIRROR_AXES]
    runs += [e8s.affine(s, AFFINE_2X3, sel), e8s.expand(s, 0.75, "center", sel)]
    runs += [e8s.contract(s, 0.25, (100.0, 100.0), sel), e8s.set_interval(s, 2.0, "start", sel)]
    return runs


def transforms_on_sets(e8s: ModuleType) -> Mapping[str, Output]:
    """Moves a seeded set, all spots and a selection, with facings following affine maps.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: `pos:` every placement's position and facing direction after each transform,
            and whether each is on the field.
    """
    s = seeded_set(e8s)
    picked = [f"S{i}" for i in range(0, SET_SPOTS, 3)]
    results = _set_runs(e8s, s, "all") + _set_runs(e8s, s, picked)
    results += [e8s.symmetrize(s), e8s.symmetrize(s, source_side="right", axis_x=2.0)]
    return _set_outputs(results)


def _report(report: Any) -> tuple[int, float]:
    return int(report.moved), float(report.max_shift)


def _snapped_points(e8s: ModuleType) -> tuple[list[np.ndarray], list[tuple[int, float]]]:
    arrays = [*seeded_points(e8s), np.asarray(HALF_STEPS, dtype=np.float64)]
    points: list[np.ndarray] = []
    reports: list[tuple[int, float]] = []
    for pts in arrays:
        for precision in PRECISIONS:
            for mode in MODES:
                for axes in AXES:
                    snapped, report = e8s.snap(pts, precision, mode, axes)
                    points.append(snapped)
                    reports.append(_report(report))
        points += [e8s.align(pts, axis, value) for axis in ("x", "y") for value in ALIGN_VALUES]
        points += [e8s.distribute(pts, "x"), e8s.distribute(pts, "y", -3.0, 4.5)]
    return points, reports


# Any: the curve is a model of the e8s module under test.
def _aligned_signature(e8s: ModuleType, curve: Any, floats: list[float]) -> JsonValue:
    try:
        aligned = e8s.align(curve, "y", "mean")
    except Exception as error:
        return [type(error).__name__, getattr(error, "message", str(error))]
    numbers, signature = flatten_curve(aligned)
    floats.extend(numbers)
    return signature


def snap_reports(e8s: ModuleType) -> Mapping[str, Output]:
    """Snaps, aligns and distributes points, curves and sets, recording every snap report.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: `pos:` snapped points, curve fields and set positions, the moved count and
            `val:` largest shift of every report, and the signature of every snapped curve.
    """
    points, reports = _snapped_points(e8s)
    floats: list[float] = []
    signatures: list[JsonValue] = []
    for curve in _curves(e8s).values():
        snapped, report = e8s.snap(curve, 0.25)
        numbers, signature = flatten_curve(snapped)
        floats.extend(numbers)
        signatures += [signature, _aligned_signature(e8s, curve, floats)]
        reports.append(_report(report))
    s = seeded_set(e8s)
    sets = []
    for precision in PRECISIONS:
        snapped_set, report = e8s.snap(s, precision, "round", "xy", [f"S{i}" for i in range(9)])
        sets.append(snapped_set)
        reports.append(_report(report))
    sets += [e8s.align(s, "x", "max"), e8s.distribute(s, "y", 0.0, 30.0)]
    return {
        "pos:points": np.concatenate([p.ravel() for p in points]),
        "pos:curve_fields": np.asarray(floats, dtype=np.float64),
        "curve_signatures": signatures,
        "moved": [moved for moved, _ in reports],
        "val:max_shift": np.asarray([shift for _, shift in reports], dtype=np.float64),
        **_set_outputs(sets),
    }


def _timed_arrays(e8s: ModuleType) -> tuple[np.ndarray, list[np.ndarray]]:
    rng = e8s.seeded_rng(SEED - 1)
    large = rng.uniform(-SPAN_M, SPAN_M, (TIMED_POINTS, 2))
    small = [rng.uniform(-SPAN_M, SPAN_M, (SMALL_POINTS, 2)) for _ in range(SMALL_CALLS)]
    return large, small


def _large_runs(e8s: ModuleType, pts: np.ndarray) -> list[np.ndarray]:
    return [
        e8s.shift(pts, 1.0, 2.0),
        e8s.rotate(pts, 33.0, about=(1.0, 1.0)),
        e8s.scale(pts, 1.5, 0.5),
        e8s.mirror(pts, "y"),
        e8s.skew(pts, 7.0),
        e8s.affine(pts, AFFINE_2X3),
        e8s.expand(pts, 0.5),
        e8s.contract(pts, 0.1, about=(200.0, 0.0)),
        e8s.transform_points(pts, AFFINE_3X3_ARRAY),
    ]


def transforms_timed(e8s: ModuleType) -> Mapping[str, Output]:
    """Transforms 20,000-point arrays three times, 300 small arrays, and every curve kind.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: `pos:` every point of the last large run of each transform, of every small
            run, and the fields of every mapped curve.
    """
    large, small = _timed_arrays(e8s)
    for _ in range(TIMED_REPEATS - 1):
        _large_runs(e8s, large)
    outputs = _large_runs(e8s, large)
    outputs += [e8s.rotate(pts, 21.0, about=(0.0, 0.0)) for pts in small]
    outputs += [e8s.shift(pts, 0.5, 0.5) for pts in small]
    outputs += [e8s.transform_points(pts, AFFINE_3X3_ARRAY) for pts in small]
    floats: list[float] = []
    matrices = _matrices(e8s)
    for curve in _curves(e8s).values():
        for m in matrices:
            floats.extend(flatten_curve(e8s.transform_curve(curve, m))[0])
    return {
        "pos:points": np.concatenate([o.ravel() for o in outputs]),
        "pos:curve_fields": np.asarray(floats, dtype=np.float64),
    }


def snapping_timed(e8s: ModuleType) -> Mapping[str, Output]:
    """Snaps, aligns and distributes 20,000-point arrays three times, and 300 small arrays.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: `pos:` every point of the last large run and of every small run, and the
            moved count of every snap.
    """
    large, small = _timed_arrays(e8s)
    moved: list[JsonValue] = []
    outputs: list[np.ndarray] = []
    for _ in range(TIMED_REPEATS):
        snapped, report = e8s.snap(large, 0.1)
        moved.append(int(report.moved))
        outputs = [snapped, e8s.align(large, "x", "mean"), e8s.distribute(large, "y")]
    for pts in small:
        snapped, report = e8s.snap(pts, 0.5, "floor", "x")
        moved.append(int(report.moved))
        outputs += [snapped, e8s.align(pts, "y", 1.0), e8s.distribute(pts, "x")]
    return {"pos:points": np.concatenate([o.ravel() for o in outputs]), "moved": moved}


def set_transforms_timed(e8s: ModuleType) -> Mapping[str, Output]:
    """Turns, mirrors, maps, snaps and aligns a 200-spot set, all spots and a selection.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: `pos:` every placement's position and facing direction after each step.
    """
    s = seeded_set(e8s, TIMED_SET_SPOTS)
    picked = [f"S{i}" for i in range(0, TIMED_SET_SPOTS, 2)]
    results: list[Any] = []
    for sel in ("all", picked):
        results += [e8s.rotate(s, 45.0, "center", sel), e8s.mirror(s, "x", sel)]
        results += [e8s.affine(s, AFFINE_2X3, sel), e8s.shift(s, 1.0, 1.0, sel)]
        results += [e8s.snap(s, 0.5, "round", "xy", sel)[0], e8s.align(s, "y", "min", sel)]
    return _set_outputs(results)


TRANSFORM_CASES = (
    Case(area="geo", name="transforms_on_points", run=transforms_on_points),
    Case(area="geo", name="matrices_and_facings", run=matrices_and_facings),
    Case(area="geo", name="transforms_on_curves", run=transforms_on_curves),
    Case(area="geo", name="transforms_on_sets", run=transforms_on_sets),
    Case(area="geo", name="snap_reports", run=snap_reports),
    Case(area="geo", name="transforms_timed", run=transforms_timed, timed=True),
    Case(area="geo", name="snapping_timed", run=snapping_timed, timed=True),
    Case(area="geo", name="set_transforms_timed", run=set_transforms_timed, timed=True),
    *INPUT_CASES,
    *PARAMETER_CASES,
)
