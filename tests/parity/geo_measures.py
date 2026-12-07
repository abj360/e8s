#!/usr/bin/env python3

"""
geo_measures.py --- parity cases for lengths, extents, gaps, nearest neighbours, distance
matrices, curvature and the mirror-axis search of e8s.geo.measure

Nearest-neighbour gaps are distances, never indices, so the order in which equally near
points are met cannot change them; the tie cases still crowd duplicates, grids, lattices and
mirror pairs. scipy's arm64 `cKDTree` fuses the second product of `dx * dx + dy * dy`, so on
that platform its distances may differ from `cdist`'s formula in the last bit: gaps are gated
as positions. The mirror-axis search is compared evaluation by evaluation on point sets whose
y coordinates are multiples of 1/8 m: their squared y offsets are exact, so the fused and the
plain formula round alike on every platform, and any difference in the search is the port's.

Contains:
    measure_module(): returns the e8s.geo.measure module of the e8s under test
    tie_sets(): returns point sets full of equal distances
    seeded_sets(): returns seeded point sets of 1 to 40 points
    mirror_sets(): returns seeded sets for the axis search, y on a 1/8 m grid
    axis_search(): returns a set's symmetry error and the axes and errors the search evaluated
    measure_values(): records lengths, centers, centroids, bounds, ordered gaps, distance
        matrices and curvature ranges of seeded sets and curves
    neighbour_gaps_with_ties(): records unordered gaps and mirror gaps of the tie sets
    symmetry_minimizer_sequences(): records every axis the search evaluated and its error
    measure_input_types(): records what mirror_gaps does with each type of axis and what the
        measures do with non-finite and huge points
    ring_mirror_points(): returns points half on a ring and half on the ring center's mirror
    measure_work_caps(): records the neighbour work caps and the measures refused past them
    neighbours_timed(): finds unordered gaps and mirror gaps of small and large sets
    distance_matrix_timed(): builds small and large distance matrices
    symmetry_timed(): measures form metrics of small and large sets
    measures_timed(): measures lengths, extents and ordered gaps of small and large sets
    MEASURE_CASES: the cases above
"""

import importlib
import math
from collections.abc import Callable
from decimal import Decimal
from fractions import Fraction
from types import ModuleType
from typing import Any

import numpy as np
import numpy.ma as ma
from pydantic import JsonValue

from tests.parity.cases import Case, Output

SEED = 20261206
MINIMIZER = "minimize_scalar"
SEEDED_SETS = 60
MIRROR_SETS = 150
MAX_SET = 40
SPAN_M = 20.0
Y_STEPS = 64
Y_STEP_M = 0.125
AXES = (-1.5, 0.0, 0.3, 2.0, 7.25)
TIMED_SMALL = 12
TIMED_SMALL_SETS = 200
TIMED_LARGE = 20_000
TIMED_LARGE_SETS = 2
MATRIX_SMALL = (4, 5)
MATRIX_SMALL_REPEATS = 2_000
MATRIX_LARGE = (800, 900)
SYMMETRY_SMALL = 20
SYMMETRY_SMALL_SETS = 30
SYMMETRY_LARGE = 2_000
MEASURE_SMALL = 10
MEASURE_SMALL_SETS = 500
MEASURE_LARGE = 50_000
AXIS_TYPES: dict[str, object] = {
    "int": 1,
    "bool": True,
    "fraction": Fraction(1, 2),
    "decimal": Decimal("0.5"),
    "float32": np.float32(0.5),
    "numpy_int": np.int64(1),
    "zero_d_array": np.array(0.5),
    "one_item_array": np.array([0.5]),
    "two_item_array": np.array([0.5, 1.0]),
    "masked": ma.masked_array(0.5, mask=True),
    "nan": math.nan,
    "inf": math.inf,
    "huge": 1e308,
    "text": "0.5",
    "none": None,
    "complex": complex(0.5, 0.0),
}
SMALL_POINTS = ((0.0, 0.0), (2.0, 0.0), (3.0, 1.0))
HOSTILE_POINTS: dict[str, tuple[tuple[float, float], ...]] = {
    "nan": ((0.0, math.nan), (1.0, 1.0), (2.0, 0.0)),
    "inf": ((0.0, math.inf), (1.0, 1.0), (2.0, 0.0)),
    "huge": ((-1e308, 0.0), (1e308, 0.0), (0.0, 1.0)),
    "large": ((-1e200, 0.0), (1e200, 0.0), (0.0, 1.0)),
}


def tie_sets() -> list[np.ndarray]:
    """Returns point sets full of equal distances: duplicates, grids, a hex lattice, mirror
    pairs, a ring, collinear runs, two points and one place repeated.

    Returns:
        sets: Each an (N, 2) float64 array.
    """
    grid = np.array([(x, y) for x in range(9) for y in range(9)], dtype=float)
    hexes = np.array(
        [(x + 0.5 * (y % 2), y * math.sqrt(3) / 2) for x in range(7) for y in range(7)]
    )
    angles = np.arange(12) * (2 * math.pi / 12)
    ring = np.stack([3 * np.cos(angles), 3 * np.sin(angles)], axis=1)
    pairs = np.array([(s * x, y) for x in (0.5, 1.0, 2.5) for y in (0.0, 1.0) for s in (-1, 1)])
    return [
        np.array([(1.0, 1.0), (1.0, 1.0), (1.0, 1.0), (0.0, 0.0)]),
        grid,
        grid * 1e-9 + 999_000.0,
        np.concatenate([grid, grid[::3]]),
        hexes,
        ring,
        pairs,
        np.array([(float(i), 0.0) for i in range(10)]),
        np.array([(0.0, 0.0), (0.0, 0.0)]),
        np.array([(-1e6, 0.0), (1e6, 0.0)]),
        np.zeros((6, 2)),
    ]


def seeded_sets() -> list[np.ndarray]:
    """Returns seeded point sets of 1 to MAX_SET points within SPAN_M of the origin.

    Returns:
        sets: Each an (N, 2) float64 array.
    """
    rng = np.random.default_rng(SEED)
    sizes = rng.integers(1, MAX_SET, SEEDED_SETS)
    return [rng.uniform(-SPAN_M, SPAN_M, (int(n), 2)) for n in sizes]


def mirror_sets() -> list[np.ndarray]:
    """Returns sets for the axis search: seeded x, y on a 1/8 m grid, and some mirrored pairs.

    Returns:
        sets: Each an (N, 2) float64 array with at least two points.
    """
    rng = np.random.default_rng(SEED + 1)
    sets = [
        np.array([(-2.0, 0.0), (0.0, 0.0), (2.0, 0.0)]),
        np.array([(3.0, 0.0), (5.0, 1.0), (7.0, 0.0)]),
        np.array([(1.0, 0.0), (1.0, 2.0), (1.0, 5.0)]),
        np.array([(1.0, 0.0), (1.0 + 5e-13, 1.0)]),
    ]
    for index in range(MIRROR_SETS):
        n = int(rng.integers(2, MAX_SET))
        xs = rng.uniform(-SPAN_M, SPAN_M, n)
        ys = rng.integers(-Y_STEPS, Y_STEPS, n) * Y_STEP_M
        if index % 3 == 0:
            axis = float(rng.uniform(-5.0, 5.0))
            xs = np.concatenate([xs, 2 * axis - xs + rng.uniform(-0.01, 0.01, n)])
            ys = np.concatenate([ys, ys])
        sets.append(np.stack([xs, ys], axis=1))
    return sets


def measure_module(e8s: ModuleType) -> ModuleType:
    """Returns the e8s.geo.measure module of the e8s under test.

    Args:
        e8s: The e8s module under test.

    Returns:
        measure: Its e8s.geo.measure module.
    """
    return importlib.import_module(f"{e8s.__name__}.geo.measure")


# Any: the curves are the e8s module's own models.
def _curves(e8s: ModuleType) -> list[Any]:
    return [
        e8s.arc((0, 0), 2.0, 0.0, 90.0),
        e8s.circle((2, 3), 1.5),
        e8s.line((0, 0), (4, 2)),
        e8s.polyline((0, 0), (1, 0), (1, 3), (-2, 4)),
    ]


def _floats(values: object) -> np.ndarray:
    return np.asarray(values, dtype=np.float64).ravel()


def measure_values(e8s: ModuleType) -> dict[str, Output]:
    """Records lengths, centers, centroids, bounds, ordered gaps, distance matrices and
    curvature ranges of the seeded and tie sets, and the extents of curves.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: `pos:` every length, coordinate and gap; `val:` every curvature.
    """
    measure = measure_module(e8s)
    sets = seeded_sets() + tie_sets()
    other = seeded_sets()[0]
    lengths, points, gaps, matrices, curvatures = [], [], [], [], []
    for pts in sets:
        lengths.append(measure.length(pts))
        box = measure.bounds(pts)
        points += [*measure.center(pts), *measure.centroid(pts), *box.min, *box.max]
        matrices.append(_floats(measure.distance_matrix(pts, other)))
        if len(pts) >= 2:
            stats = measure.interval(pts)
            gaps.append(_floats([stats.mean, stats.min, stats.max, stats.std, *stats.gaps]))
            curvatures += list(measure.form_metrics(pts).curvature_range)
    for curve in _curves(e8s):
        lengths.append(measure.length(curve))
        box = measure.bounds(curve)
        points += [*measure.center(curve), *measure.centroid(curve), *box.min, *box.max]
    return {
        "pos:lengths": _floats(lengths),
        "pos:points": _floats(points),
        "pos:gaps": np.concatenate(gaps),
        "pos:matrices": np.concatenate(matrices),
        "val:curvatures": _floats(curvatures),
    }


def neighbour_gaps_with_ties(e8s: ModuleType) -> dict[str, Output]:
    """Records each point's nearest-neighbour gap and its mirror gaps across several axes, for
    the tie sets and the seeded sets.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: `pos:` every gap, and the point count of each set.
    """
    measure = measure_module(e8s)
    sets = [pts for pts in tie_sets() + seeded_sets() if len(pts) >= 2]
    unordered = [_floats(measure.interval(pts, ordered=False).gaps) for pts in sets]
    mirrored = [_floats(measure.mirror_gaps(pts, axis)) for pts in sets for axis in AXES]
    counts: list[JsonValue] = [len(pts) for pts in sets]
    return {
        "counts": counts,
        "pos:unordered": np.concatenate(unordered),
        "pos:mirrored": np.concatenate(mirrored),
    }


def axis_search(e8s: ModuleType, pts: np.ndarray) -> tuple[float, list[tuple[float, float]]]:
    """Returns a set's symmetry error and each axis the bounded search evaluated with its error.

    v0.4.0 searched through scipy's `minimize_scalar`, which this wraps to watch each call; the
    core returns the evaluations itself.

    Args:
        e8s: The e8s module under test.
        pts: The points.

    Returns:
        error: The symmetry error form_metrics reports.
        evaluated: Each searched axis and the largest mirror gap there, in order.
    """
    measure = measure_module(e8s)
    if not hasattr(measure, MINIMIZER):
        core = importlib.import_module(f"{e8s.__name__}._core.geo")
        error, found = core.symmetry_search(pts)
        return float(error), [(float(x), float(f)) for x, f in found]
    evaluated: list[tuple[float, float]] = []
    original = getattr(measure, MINIMIZER)

    # Any: the objective and options are scipy's, passed through unchanged.
    def watched(fun: Callable[[float], float], **options: Any) -> Any:
        def traced(axis: float) -> float:
            value = fun(axis)
            evaluated.append((float(axis), float(value)))
            return value

        return original(traced, **options)

    setattr(measure, MINIMIZER, watched)
    try:
        error = measure.form_metrics(pts).symmetry_error
    finally:
        setattr(measure, MINIMIZER, original)
    return float(error), evaluated


def symmetry_minimizer_sequences(e8s: ModuleType) -> dict[str, Output]:
    """Records every axis the mirror-axis search evaluated, in order, and its error.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: The evaluation count per set; `pos:` the axes, the errors there and each set's
            symmetry error.
    """
    measure = measure_module(e8s)
    counts: list[JsonValue] = []
    errors, axes, values = [], [], []
    for pts in mirror_sets():
        error, evaluated = axis_search(e8s, pts)
        assert error == measure.form_metrics(pts).symmetry_error
        errors.append(error)
        counts.append(len(evaluated))
        axes += [x for x, _ in evaluated]
        values += [f for _, f in evaluated]
    return {
        "evaluations": counts,
        "pos:errors": _floats(errors),
        "pos:axes": _floats(axes),
        "pos:values": _floats(values),
    }


def _outcome(call: Callable[[], object]) -> JsonValue:
    try:
        result = call()
    except Exception as error:
        code = getattr(error, "code", None)
        named: dict[str, JsonValue] = {"error": type(error).__name__}
        return named if code is None else named | {"code": str(code.value)}
    if isinstance(result, np.ndarray):
        return {"values": [repr(float(value)) for value in result.ravel()]}
    return {"value": repr(result)}


def _mirror_outcome(measure: ModuleType, pts: np.ndarray, axis: object) -> JsonValue:
    return _outcome(lambda: measure.mirror_gaps(pts, axis))


def _points_outcome(call: Callable[[np.ndarray], object], pts: np.ndarray) -> JsonValue:
    return _outcome(lambda: call(pts))


def measure_input_types(e8s: ModuleType) -> dict[str, Output]:
    """Records what mirror_gaps does with each type of axis, and what each measure does with
    NaN, infinite and huge points.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: One outcome per axis type in AXIS_TYPES order, and per measure one outcome per
            set in HOSTILE_POINTS order.
    """
    measure = measure_module(e8s)
    small = np.array(SMALL_POINTS)
    hostile = [np.array(pts) for pts in HOSTILE_POINTS.values()]
    calls: dict[str, Callable[[np.ndarray], object]] = {
        "length": measure.length,
        "centroid": measure.centroid,
        "interval": measure.interval,
        "interval_unordered": lambda pts: measure.interval(pts, ordered=False),
        "distance_matrix": lambda pts: measure.distance_matrix(pts, small),
        "mirror_gaps": lambda pts: measure.mirror_gaps(pts, 0.5),
        "form_metrics": measure.form_metrics,
    }
    outputs: dict[str, Output] = {
        "axis_types": [_mirror_outcome(measure, small, axis) for axis in AXIS_TYPES.values()],
        "empty_axis_types": [
            _mirror_outcome(measure, np.zeros((0, 2)), axis) for axis in AXIS_TYPES.values()
        ],
    }
    for name, call in calls.items():
        outputs[name] = [_points_outcome(call, pts) for pts in hostile]
    return outputs


def _uniform(rng: np.random.Generator, n: int) -> np.ndarray:
    return rng.uniform(-50.0, 50.0, (n, 2))


RING_CENTER = (10.0, 0.0)
RING_RADIUS_M = 5.0
CAPPED_RING_POINTS = 128_000


def ring_mirror_points(n: int) -> np.ndarray:
    """Returns n points: half on a ring, half stacked on the mirror of its center across x = 0.

    Every mirror image of a stacked point lands on the ring's center, the same distance from
    every ring point, so each of those queries meets every point of the ring.

    Args:
        n: The number of points.

    Returns:
        points: The ring's points, then the stacked points.
    """
    ring = n // 2
    angles = np.arange(ring) / ring * 2 * math.pi
    x0, y0 = RING_CENTER
    circle = np.stack([x0 + RING_RADIUS_M * np.cos(angles), y0 + RING_RADIUS_M * np.sin(angles)])
    stacked = np.tile([[-x0, y0]], (n - ring, 1))
    return np.concatenate([circle.T, stacked])


def measure_work_caps(e8s: ModuleType) -> dict[str, Output]:
    """Records the neighbour work caps, and mirror_gaps and form_metrics refused on
    CAPPED_RING_POINTS ring-mirror points.

    v0.4.0 has no cap: the same form_metrics runs there for minutes, so the oracle side records
    that it did not make the calls instead of making them.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: The caps and the refused calls' records, or "not run" on the oracle side.
    """
    try:
        core = importlib.import_module(f"{e8s.__name__}._core.geo")
    except ModuleNotFoundError:
        return {"caps": "not run", "mirror_gaps": "not run", "form_metrics": "not run"}
    measure = measure_module(e8s)
    pts = ring_mirror_points(CAPPED_RING_POINTS)
    caps = [
        core.MAX_NEIGHBOUR_STEPS,
        core.NEIGHBOUR_BASE_STEPS,
        core.NEIGHBOUR_QUERY_FACTOR,
        core.NEIGHBOUR_SHARE_DIVISOR,
    ]
    return {
        "caps": [int(cap) for cap in caps],
        "mirror_gaps": _mirror_outcome(measure, pts, 0.0),
        "form_metrics": _points_outcome(measure.form_metrics, pts),
    }


def neighbours_timed(e8s: ModuleType) -> dict[str, Output]:
    """Finds unordered gaps and mirror gaps of TIMED_SMALL_SETS small and two large sets.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: `pos:` the largest unordered and mirror gap of each set.
    """
    measure = measure_module(e8s)
    rng = np.random.default_rng(SEED + 2)
    sets = [_uniform(rng, TIMED_SMALL) for _ in range(TIMED_SMALL_SETS)]
    sets += [_uniform(rng, TIMED_LARGE) for _ in range(TIMED_LARGE_SETS)]
    largest = []
    for pts in sets:
        largest.append(measure.interval(pts, ordered=False).max)
        largest.append(float(measure.mirror_gaps(pts, 0.3).max()))
    return {"pos:largest": _floats(largest)}


def distance_matrix_timed(e8s: ModuleType) -> dict[str, Output]:
    """Builds MATRIX_SMALL_REPEATS small matrices and one large one.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: `pos:` the last small matrix and the large matrix's row sums.
    """
    measure = measure_module(e8s)
    rng = np.random.default_rng(SEED + 3)
    a, b = _uniform(rng, MATRIX_SMALL[0]), _uniform(rng, MATRIX_SMALL[1])
    small = [measure.distance_matrix(a, b) for _ in range(MATRIX_SMALL_REPEATS)]
    large = measure.distance_matrix(_uniform(rng, MATRIX_LARGE[0]), _uniform(rng, MATRIX_LARGE[1]))
    return {"pos:small": _floats(small[-1]), "pos:large": _floats(large.max(axis=1))}


def symmetry_timed(e8s: ModuleType) -> dict[str, Output]:
    """Measures form metrics of SYMMETRY_SMALL_SETS small sets and one large set.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: `pos:` each set's length and symmetry error.
    """
    measure = measure_module(e8s)
    rng = np.random.default_rng(SEED + 4)
    sets = [_uniform(rng, SYMMETRY_SMALL) for _ in range(SYMMETRY_SMALL_SETS)]
    sets.append(_uniform(rng, SYMMETRY_LARGE))
    sets = [np.stack([pts[:, 0], np.round(pts[:, 1] * 8) / 8], axis=1) for pts in sets]
    found = [measure.form_metrics(pts) for pts in sets]
    return {"pos:metrics": _floats([(m.length, m.symmetry_error) for m in found])}


def measures_timed(e8s: ModuleType) -> dict[str, Output]:
    """Measures lengths, centers, centroids, bounds and ordered gaps of MEASURE_SMALL_SETS
    small sets and one large set.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: `pos:` every measure of every set.
    """
    measure = measure_module(e8s)
    rng = np.random.default_rng(SEED + 5)
    sets = [_uniform(rng, MEASURE_SMALL) for _ in range(MEASURE_SMALL_SETS)]
    sets.append(_uniform(rng, MEASURE_LARGE))
    values = []
    for pts in sets:
        stats = measure.interval(pts)
        values += [measure.length(pts), *measure.center(pts), *measure.centroid(pts)]
        values += [*measure.bounds(pts).min, stats.mean, stats.std]
    return {"pos:values": _floats(values)}


MEASURE_CASES = (
    Case(area="geo", name="measure_values", run=measure_values),
    Case(area="geo", name="neighbour_gaps_with_ties", run=neighbour_gaps_with_ties),
    Case(area="geo", name="symmetry_minimizer_sequences", run=symmetry_minimizer_sequences),
    Case(area="geo", name="measure_input_types", run=measure_input_types),
    Case(area="geo", name="measure_work_caps", run=measure_work_caps),
    Case(area="geo", name="neighbours_timed", run=neighbours_timed, timed=True),
    Case(area="geo", name="distance_matrix_timed", run=distance_matrix_timed, timed=True),
    Case(area="geo", name="symmetry_timed", run=symmetry_timed, timed=True),
    Case(area="geo", name="measures_timed", run=measures_timed, timed=True),
)
