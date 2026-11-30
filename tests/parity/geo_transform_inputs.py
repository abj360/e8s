#!/usr/bin/env python3

"""
geo_transform_inputs.py --- parity cases for the errors and the inputs of affine maps,
transforms and snapping

`transform_errors` compares every error a refused parameter raises (class, code, message, hint
and context) with v0.4.0's. The two `is_similarity` cases are flipped ledger defects, and the
rest record intended differences: the core refuses NaN and infinite inputs with SchemaError and
results that overflow with GeometryError, reads matrices, points and numbers by one rule, and
refuses to respace spots that have no piece long enough to give a direction.

Contains:
    describe(): records an outcome: the error's class and code, or what came back
    transform_errors(): records the errors of refused transform, snap and pick parameters
    shared_parts(): snaps, maps and transforms joins that reuse one part, each use counted
    shared_rebuild_cap(): records the refusal of a diamond whose sharing adds 2**64 rebuilds
    is_similarity_scaled_rotation(): asks whether scaled rotations are similarities
    is_similarity_small_anisotropy(): asks whether small non-uniform scales are similarities
    affine_nan_inputs(): records what NaN points, matrix entries, angles and anchors raise
    affine_non_finite(): records what infinite inputs and overflowing maps raise
    affine_input_types(): records what each type of matrix, points and builder number gives
    point_map_inputs(): records what NaN, infinite and other numbers do to the point maps
    respace_without_a_direction(): records respacing spots whose pieces are all too short
    snapping_inputs(): records what NaN, infinite and other numbers do to snapping
    INPUT_CASES: the cases above
"""

import importlib
import warnings
from collections.abc import Callable, Mapping
from decimal import Decimal
from fractions import Fraction
from functools import partial
from types import ModuleType
from typing import Any

import numpy as np
from pydantic import JsonValue

from tests.parity.cases import Case, Output

NAN = float("nan")
INF = float("inf")
HUGE = 1e308
POINTS = np.array([[0.0, 0.0], [3.0, 0.0], [0.0, -4.0]])
NAN_POINTS = np.array([[NAN, 1.0], [2.0, 3.0]])
NAN_MATRIX = np.array([[1.0, 0.0, NAN], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
NAN_LINEAR = np.array([[1.0, NAN, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
INF_MATRIX = np.array([[INF, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
SCALES = (1e3, 1e5, 1e8)
RING = ((0.26, 0.0), (1.0, 0.26), (0.0, 1.0))
SHARED_DIAMOND_STEPS = 4
CAPPED_DIAMOND_STEPS = 63
ROTATION_DEG = 30.0
SMALL_SCALES = ((1e-5, 2e-5), (1e-4, 1.5e-4), (1e-6, 1e-6 * 1.01))
TOO_SHORT_POINTS = np.array([[i * 4e-13, 0.0] for i in range(5)])


def _error(error: Exception) -> dict[str, JsonValue]:
    record: dict[str, JsonValue] = {"error": type(error).__name__}
    code = getattr(error, "code", None)
    if code is not None:
        record["code"] = code.value
    return record


def describe(run: Callable[[], object]) -> JsonValue:
    """Records an outcome: the error's class and code, or the type, dtype and shape returned.

    Warnings are errors while `run` runs, so a warning is recorded as its class.

    Args:
        run: The call to make.

    Returns:
        record: `{"error"}` and, for an e8s error, `"code"`; else `{"ok"}` with the `"dtype"`
            and `"shape"` of an array.
    """
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = run()
    except Exception as error:
        return _error(error)
    if isinstance(result, np.ndarray):
        return {"ok": type(result).__name__, "dtype": str(result.dtype), "shape": [*result.shape]}
    return {"ok": type(result).__name__}


def _full(run: Callable[[], object]) -> JsonValue:
    try:
        run()
    except Exception as error:
        record = _error(error)
        for field in ("message", "hint", "context"):
            if getattr(error, field, None) is not None:
                record[field] = getattr(error, field)
        return record
    return "ok"


def _refusals(e8s: ModuleType) -> list[Callable[[], object]]:
    p = POINTS
    pick = importlib.import_module(f"{e8s.__name__}.geo.checks").pick
    return [
        lambda: e8s.scale(p, -1.0),
        lambda: e8s.scale(p, -2, 3),
        lambda: e8s.scale(p, Fraction(-1, 2)),
        lambda: e8s.expand(p, -1),
        lambda: e8s.expand(p, -1.5),
        lambda: e8s.contract(p, -2),
        lambda: e8s.contract(p, 3.5, about=(0.0, 0.0)),
        lambda: e8s.contract(p, 5, about=(0.0, 0.0)),
        lambda: e8s.contract(p, Fraction(7, 2), about=(0.0, 0.0)),
        lambda: e8s.set_interval(p, 0.0),
        lambda: e8s.set_interval(p, -1),
        lambda: e8s.set_interval(np.zeros((3, 2)), 1.0),
        lambda: e8s.set_interval(p, 1.0, anchor="middle"),
        lambda: e8s.snap(p, 0.0),
        lambda: e8s.snap(p, -1),
        lambda: e8s.snap(p, 0.5, mode="nearest"),
        lambda: e8s.snap(p, 0.5, axes="z"),
        lambda: e8s.align(p, "z", "mean"),
        lambda: e8s.align(p, "x", "median"),
        lambda: e8s.align(p, "x", "meen"),
        lambda: e8s.distribute(p, "q"),
        lambda: e8s.mirror(p, "z"),
        lambda: e8s.mirror(p, ((1, 1), (1, 1))),
        lambda: e8s.move_to(p, "front-centre", (0.0, 0.0)),
        lambda: e8s.rotate(p, 30.0, about="middle"),
        lambda: e8s.affine(p, [[1.0, 0.0], [0.0, 1.0]]),
        lambda: e8s.affine(p, [[1, 0, 0], [0, 1, 0], [0, 1, 1]]),
        lambda: e8s.affine(p, [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
        lambda: e8s.affine(p, [[1e-7, 0.0, 0.0], [0.0, 1e-7, 0.0]]),
        lambda: e8s.interpolate_forms(p, p[:2], 0.5),
        lambda: e8s.interpolate_forms(p, p, 1.5),
        lambda: e8s.rotate([[1.0, 0.0]], 90.0),
        lambda: e8s.transform_facing(0.0, np.zeros((3, 3))),
        lambda: pick("axis", "z", {"x": 0, "y": 1}),
        lambda: pick("font", "é", {"è": 0, "e": 1, "ê": 2}),
        lambda: pick("note", "it's", {"it is": 0, 'say "x"': 1}),
        lambda: pick("mode", "", {}),
    ]


def transform_errors(e8s: ModuleType) -> Mapping[str, Output]:
    """Records the full error of every refused transform, snap and pick parameter.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: Per call, the class, code, message, hint and context of its error.
    """
    s = e8s.Set(
        id="1",
        counts=0.0,
        placements=(e8s.Placement(entity="L", x=-1.0, y=0.0), e8s.Placement(entity="R", x=1, y=0)),
    )
    records = [_full(run) for run in _refusals(e8s)]
    records.append(_full(lambda: e8s.symmetrize(s, source_side="middle")))
    records.append(_full(lambda: e8s.symmetrize(s, pairs={"L": "R", "R": "L"})))
    return {"errors": records}


def _scaled_rotation(e8s: ModuleType, scale: float) -> np.ndarray:
    matrix: np.ndarray = e8s.rotation_matrix(ROTATION_DEG, (0.0, 0.0))
    matrix[:2, :2] *= scale
    return matrix


def is_similarity_scaled_rotation(e8s: ModuleType) -> Mapping[str, Output]:
    """Asks whether 30 degree rotations scaled by 1e3, 1e5 and 1e8 are similarities.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: The verdict for each scale.
    """
    return {"similar": [bool(e8s.is_similarity(_scaled_rotation(e8s, s))) for s in SCALES]}


def is_similarity_small_anisotropy(e8s: ModuleType) -> Mapping[str, Output]:
    """Asks whether small scales with unequal factors are similarities.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: The verdict for each pair of factors.
    """
    verdicts: list[JsonValue] = [
        bool(e8s.is_similarity(e8s.scale_matrix(sx, sy, (0.0, 0.0)))) for sx, sy in SMALL_SCALES
    ]
    return {"similar": verdicts}


# Any: the segment is a model of the e8s module under test.
def _segment(e8s: ModuleType) -> Any:
    return e8s.Segment(a=(0.0, 0.0), b=(1.0, 2.0))


def _outcomes(key: str, runs: list[Callable[[], object]]) -> Mapping[str, Output]:
    return {key: [describe(run) for run in runs]}


def affine_nan_inputs(e8s: ModuleType) -> Mapping[str, Output]:
    """Records what NaN points, matrix entries, angles and anchors do to matrices and maps.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: One outcome per call.
    """
    p, m = POINTS, e8s.translation_matrix(1.0, 2.0)
    runs: list[Callable[[], object]] = [
        lambda: e8s.transform_points(NAN_POINTS, m),
        lambda: e8s.transform_points(p, NAN_MATRIX),
        lambda: e8s.is_similarity(NAN_LINEAR),
        lambda: e8s.transform_facing(30.0, NAN_LINEAR),
        lambda: e8s.transform_curve(_segment(e8s), NAN_MATRIX),
        lambda: e8s.rotation_matrix(NAN, (0.0, 0.0)),
        lambda: e8s.rotation_matrix(30.0, (NAN, 0.0)),
        lambda: e8s.scale_matrix(NAN, 1.0, (0.0, 0.0)),
        lambda: e8s.mirror_matrix((NAN, 0.0), (1.0, 1.0)),
        lambda: e8s.skew_matrix(NAN, 0.0, (0.0, 0.0)),
        lambda: e8s.translation_matrix(NAN, 0.0),
        lambda: e8s.rotate(p, 30.0, about=(NAN, 0.0)),
        lambda: e8s.scale(p, NAN),
        lambda: e8s.move_to(p, "center", (NAN, 0.0)),
        lambda: e8s.affine(p, [[1.0, 0.0, NAN], [0.0, 1.0, 0.0]]),
    ]
    return _outcomes("nan_inputs", runs)


def affine_non_finite(e8s: ModuleType) -> Mapping[str, Output]:
    """Records what infinite inputs, and maps that overflow from finite ones, do.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: One outcome per call.
    """
    huge = np.array([[HUGE, 1.0]])
    runs: list[Callable[[], object]] = [
        lambda: e8s.transform_points(np.array([[INF, 0.0]]), np.eye(3)),
        lambda: e8s.transform_points(huge, e8s.translation_matrix(HUGE, 0.0)),
        lambda: e8s.transform_points(POINTS, INF_MATRIX),
        lambda: e8s.is_similarity(INF_MATRIX),
        lambda: e8s.transform_facing(INF, np.eye(3)),
        lambda: e8s.rotation_matrix(INF, (0.0, 0.0)),
        lambda: e8s.skew_matrix(INF, 0.0, (0.0, 0.0)),
        lambda: e8s.scale_matrix(HUGE, HUGE, (2.0, 2.0)),
        lambda: e8s.shift(huge, HUGE, 0.0),
        lambda: e8s.transform_curve(
            e8s.Segment(a=(1e6, 0.0), b=(0.0, 1.0)), e8s.scale_matrix(1e304, 1e304, (0.0, 0.0))
        ),
    ]
    return _outcomes("non_finite", runs)


def _matrix_runs(e8s: ModuleType) -> list[Callable[[], object]]:
    m = np.eye(3)
    matrices: list[object] = [
        m.tolist(),
        tuple(map(tuple, m)),
        np.eye(2),
        np.eye(4),
        np.ones((3, 3, 3)),
        np.ones(3),
        m * (1 + 0j),
        np.eye(3, dtype=bool),
        np.eye(3, dtype=object),
        np.ma.array(m),
        np.eye(3, dtype=np.float32),
        np.eye(3, dtype=np.int64),
    ]
    runs: list[Callable[[], object]] = []
    for matrix in matrices:
        runs += [
            partial(e8s.transform_points, POINTS, matrix),
            partial(e8s.is_similarity, matrix),
            partial(e8s.transform_facing, 30.0, matrix),
        ]
    return runs


def affine_input_types(e8s: ModuleType) -> Mapping[str, Output]:
    """Records what each type and shape of matrix, points and builder number gives.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: One outcome per call, warnings counted as errors.
    """
    points: list[object] = [
        np.array(1.0), 1.0, None, np.ones((2, 3)), np.zeros(0), np.ones((2, 2, 2)),
        [[1, 2]], [[Fraction(1, 2), 1]], [[Decimal("1.5"), 2]], np.array([[1 + 1j, 2]]),
        [["a", "b"]], np.array([1.0, 2.0]), np.zeros((0, 2)),
    ]  # fmt: skip
    runs = _matrix_runs(e8s)
    runs += [partial(e8s.transform_points, pts, np.eye(3)) for pts in points]
    runs += [
        lambda: e8s.scale_matrix("2", 1, (0, 0)),
        lambda: e8s.translation_matrix("1", 0),
        lambda: e8s.rotation_matrix("30", (0, 0)),
        lambda: e8s.rotation_matrix(30, (1, 2, 3)),
        lambda: e8s.rotation_matrix(30, [1, 2]),
        lambda: e8s.rotation_matrix(30, np.array([1.0, 2.0])),
        lambda: e8s.scale_matrix(Fraction(1, 2), np.True_, (0, 0)),
        lambda: e8s.skew_matrix(np.float32(10.0), Decimal(5), (0, 0)),
        lambda: e8s.translation_matrix(10**400, 0),
    ]
    return _outcomes("input_types", runs)


def point_map_inputs(e8s: ModuleType) -> Mapping[str, Output]:
    """Records what NaN, infinite and other numbers do to expand, respace and blend.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: One outcome per call, warnings counted as errors.
    """
    p = POINTS
    runs: list[Callable[[], object]] = [
        lambda: e8s.expand(p, NAN),
        lambda: e8s.expand(p, INF),
        lambda: e8s.expand(np.array([[NAN, 1.0]]), 1.0, about=(0.0, 0.0)),
        lambda: e8s.set_interval(p, NAN),
        lambda: e8s.set_interval(np.array([[0.0, 0.0], [INF, 0.0]]), 1.0),
        lambda: e8s.interpolate_forms(NAN_POINTS, NAN_POINTS[::-1], 0.5),
        lambda: e8s.interpolate_forms(np.array([[HUGE, 0.0]]), np.array([[-HUGE, 0.0]]), 0.5),
        lambda: e8s.expand(p, Fraction(1, 2), about=(0.0, 0.0)),
        lambda: e8s.contract(p, Fraction(1, 2), about=(0.0, 0.0)),
        lambda: e8s.expand(p, d=True, about=(0.0, 0.0)),
    ]
    return _outcomes("point_maps", runs)


def snapping_inputs(e8s: ModuleType) -> Mapping[str, Output]:
    """Records what NaN, infinite and other numbers do to snap, align and distribute.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: One outcome per call, warnings counted as errors.
    """
    p = POINTS
    runs: list[Callable[[], object]] = [
        lambda: e8s.snap(NAN_POINTS, 0.5),
        lambda: e8s.snap(p, NAN),
        lambda: e8s.snap(np.array([[INF, 1.0]]), 0.5),
        lambda: e8s.snap(np.array([[HUGE, 1.0]]), 1e-10),
        lambda: e8s.align(p, "x", NAN),
        lambda: e8s.align(p, "y", INF),
        lambda: e8s.align(NAN_POINTS, "x", "mean"),
        lambda: e8s.distribute(p, "x", start=NAN),
        lambda: e8s.distribute(p, "x", start=-INF),
        lambda: e8s.distribute(np.array([[-HUGE, 0.0], [HUGE, 1.0]]), "x"),
        lambda: e8s.align(p, "x", Fraction(1, 3)),
        lambda: e8s.align(p, "x", None),
        lambda: e8s.distribute(p, "x", start=Fraction(1, 3), end=1),
        lambda: e8s.distribute(p, "x", start="1", end=1),
        lambda: e8s.snap(np.array([[4e299, 0.0]]), 1e300),
    ]
    return _outcomes("snapping", runs)


def respace_without_a_direction(e8s: ModuleType) -> Mapping[str, Output]:
    """Records respacing spots whose line is longer than the tolerance but no piece is.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: The error of the call, in full.
    """
    return {"respace": [_full(lambda: e8s.set_interval(TOO_SHORT_POINTS, 1.0))]}


# Any: the curves are models of the e8s module under test.
def _shared_curves(e8s: ModuleType) -> list[Any]:
    ring = e8s.Polyline(points=RING, closed=True)

    def join(*parts: Any) -> Any:
        return e8s.CompositeCurve.model_construct(parts=parts, closed=True, kind="composite")

    root = join(ring)
    for _ in range(SHARED_DIAMOND_STEPS):
        root = join(join(root), root)
    return [e8s.CompositeCurve(parts=(ring, ring)), root]


def shared_parts(e8s: ModuleType) -> Mapping[str, Output]:
    """Snaps, maps and transforms a join of one ring twice and a diamond of shared joins.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: Snap reports, the point counts a stateful map saw in call order, `pos:` the
            fields of every result, and the signature of each.
    """
    # Imported here: geo_transforms imports this module for its INPUT_CASES.
    from tests.parity.geo_transforms import flatten_curve

    map_curve = importlib.import_module(f"{e8s.__name__}.geo.transform_base").map_curve
    calls: list[JsonValue] = []
    reports: list[tuple[int, float]] = []
    floats: list[float] = []
    signatures: list[JsonValue] = []

    def shift(points: np.ndarray) -> np.ndarray:
        calls.append(len(points))
        return points + 1.0

    for curve in _shared_curves(e8s):
        snapped, report = e8s.snap(curve, 0.5)
        reports.append((int(report.moved), float(report.max_shift)))
        matrix = e8s.rotation_matrix(30.0, (1.0, 2.0))
        for result in (snapped, map_curve(curve, shift), e8s.transform_curve(curve, matrix)):
            numbers, signature = flatten_curve(result)
            floats.extend(numbers)
            signatures.append(signature)
    return {
        "moved": [moved for moved, _ in reports],
        "val:max_shift": np.asarray([shift for _, shift in reports], dtype=np.float64),
        "calls": calls,
        "pos:fields": np.asarray(floats, dtype=np.float64),
        "signatures": signatures,
    }


def shared_rebuild_cap(e8s: ModuleType) -> Mapping[str, Output]:
    """Records what snapping a diamond of 63 shared levels does: 2**64 uses of 128 curves.

    v0.4.0 rebuilt every use and never finishes, so on a module with no MAX_SHARED_REBUILDS
    (v0.4.0) the case records that it has no cap instead of running the diamond.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: The class, code, hint, cap and distinct-curve count of the snap's error (the
            use counts pass TOML's integers), or "uncapped" for v0.4.0.
    """
    base = importlib.import_module(f"{e8s.__name__}.geo.transform_base")
    if not hasattr(base, "MAX_SHARED_REBUILDS"):
        return {"refused": ["uncapped"]}
    ring = e8s.Polyline(points=RING, closed=True)

    def join(*parts: Any) -> Any:
        return e8s.CompositeCurve.model_construct(parts=parts, closed=True, kind="composite")

    root = join(ring)
    for _ in range(CAPPED_DIAMOND_STEPS):
        root = join(join(root), root)
    try:
        e8s.snap(root, 0.5)
    except Exception as error:
        record = _error(error)
        context = getattr(error, "context", {})
        record |= {"hint": getattr(error, "hint", None), "cap": context.get("cap")}
        record["distinct"] = context.get("distinct")
        return {"refused": [record]}
    return {"refused": ["ok"]}


INPUT_CASES = (
    Case(area="geo", name="transform_errors", run=transform_errors),
    Case(area="geo", name="shared_parts", run=shared_parts),
    Case(area="geo", name="shared_rebuild_cap", run=shared_rebuild_cap),
    Case(area="geo", name="is_similarity_scaled_rotation", run=is_similarity_scaled_rotation),
    Case(area="geo", name="is_similarity_small_anisotropy", run=is_similarity_small_anisotropy),
    Case(area="geo", name="affine_nan_inputs", run=affine_nan_inputs),
    Case(area="geo", name="affine_non_finite", run=affine_non_finite),
    Case(area="geo", name="affine_input_types", run=affine_input_types),
    Case(area="geo", name="point_map_inputs", run=point_map_inputs),
    Case(area="geo", name="respace_without_a_direction", run=respace_without_a_direction),
    Case(area="geo", name="snapping_inputs", run=snapping_inputs),
)
