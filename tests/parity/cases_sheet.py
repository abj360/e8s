#!/usr/bin/env python3

"""
cases_sheet.py --- parity cases for the sheet area: the bounds tests and the similarity fit

Inputs come from `e8s.seeded_rng(SEED)` on the side under test and are drawn through
tests.parity.draws, so both sides test the same points and landmarks. Landmark maps use
rotations built from a drawn vector and a square root, never the C library's sine or cosine,
and elementwise products, never a matrix product, so the inputs are the same on every platform.

Contains:
    POINT_LABELS: what each tested point is to the sheet's outline: on it, outside or inside
    sheets_under_test(): builds every template, two blank sheets and sheets with holes and slanted,
        concave outlines
    labelled_points(): lists a sheet's test points with their labels
    bounds_on_and_off_every_template(): tells whether each test point is on the surface and
        walkable
    bounds_point_inputs(): records what the bounds tests give for points of every accepted type
    bounds_point_inputs_v040_mishandled(): records the bounds tests on points v0.4.0 mishandled
    bounds_container_inputs_v040_mishandled(): records the bounds tests on nested, masked and
        mapping points
    seeded_landmark_sets(): draws the landmark pairs of the seeded fit case, with their kinds
    similarity_fit_on_seeded_landmarks(): fits seeded landmark sets, mirrored ones included
    similarity_fit_ties(): fits exact ties of the reflection guard and the singular vectors
    similarity_fit_array_layouts(): fits the same landmarks passed in other types and layouts
    similarity_fit_refusals(): records each refusal and the fits at the coordinate limits
    CASES: the sheet area's cases
"""

import decimal
import fractions
import math
from collections.abc import Callable, Mapping
from types import ModuleType
from typing import Any

import numpy as np
import numpy.typing as npt
from pydantic import JsonValue

from tests.parity.cases import Case, Output
from tests.parity.draws import uniform

SEED = 20261207
RANDOM_POINTS = 120
BOX_MARGIN = 0.1
HAIR_M = 1e-9
EDGE_STEPS = 8
ON, OTHER, OUTSIDE, INSIDE = 0, 1, 2, 3
POINT_LABELS = {"on": ON, "other": OTHER, "outside": OUTSIDE, "inside": INSIDE}
LANDMARK_SETS = 400
MAX_LANDMARKS = 40
FIELD_HALF_M = 60.0
SCALE_RANGE = (0.25, 4.0)
NOISE_M = 0.01
MIN_TURN_NORM = 0.1
KINDS = (
    "similar",
    "noisy",
    "mirrored_x",
    "mirrored_y",
    "half_turn",
    "collinear",
    "collinear_mirrored",
    "unrelated",
)
TIMED_FITS = 2
BIG = 1e150
LIMIT_DIGITS = 9


def _ring_area(ring: tuple[tuple[float, float], ...]) -> float:
    total = 0.0
    for (x0, y0), (x1, y1) in zip(ring, (*ring[1:], ring[0]), strict=True):
        total += x0 * y1 - x1 * y0
    return total / 2


# Any: sheets come from the e8s module under test, which has no static type here.
def sheets_under_test(e8s: ModuleType) -> list[Any]:
    """Builds every template, two blank sheets, and sheets with holes and slanted outlines.

    Args:
        e8s: The e8s module under test.

    Returns:
        sheets: The templates first, then the blank and the custom sheets, in a fixed order.
    """
    base = e8s.blank_sheet(20.0, 15.0)
    outline = base.outline
    rect_hole = ((-6.0, 3.0), (-2.0, 3.0), (-2.0, 7.5), (-6.0, 7.5))
    slanted_hole = ((2.0, 4.0), (7.5, 5.25), (5.0, 11.0))
    concave = ((-10.0, 0.0), (10.0, 0.0), (10.0, 6.0), (0.5, 6.0), (0.5, 15.0), (-10.0, 15.0))
    hexagon = ((-8.0, 0.0), (8.0, 0.0), (13.0, 7.3), (8.0, 14.6), (-8.0, 14.6), (-13.0, 7.3))
    inner = ((-7.1, 1.3), (6.9, 0.7), (11.7, 7.3), (7.3, 13.9), (-7.7, 13.1), (-11.9, 7.0))
    return [
        *e8s.sheet_templates(),
        e8s.blank_sheet(10.0, 6.0),
        e8s.blank_sheet(0.3, 0.7),
        base.replace(walkable=e8s.Region(exterior=outline, holes=(rect_hole, slanted_hole))),
        base.replace(
            outline=concave,
            walkable=e8s.Region(exterior=concave, holes=(((-8.0, 2.0), (-1.0, 2.5), (-4.0, 9.0)),)),
        ),
        base.replace(outline=hexagon, walkable=e8s.Region(exterior=inner)),
    ]


def _edge_points(
    a: tuple[float, float], b: tuple[float, float], outward: float
) -> list[tuple[tuple[float, float], int]]:
    found: list[tuple[tuple[float, float], int]] = []
    is_straight = a[0] == b[0] or a[1] == b[1]
    for step in range(1, EDGE_STEPS):
        t = step / EDGE_STEPS
        point = (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)
        found.append((point, ON if is_straight else OTHER))
    length = math.sqrt((b[0] - a[0]) * (b[0] - a[0]) + (b[1] - a[1]) * (b[1] - a[1]))
    normal = ((b[1] - a[1]) / length * outward, (a[0] - b[0]) / length * outward)
    middle = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
    for sign, label in ((1.0, OUTSIDE), (-1.0, INSIDE)):
        hair = sign * HAIR_M
        found.append(((middle[0] + normal[0] * hair, middle[1] + normal[1] * hair), label))
    return found


def _ring_points(
    ring: tuple[tuple[float, float], ...], *, is_outline: bool
) -> list[tuple[tuple[float, float], int]]:
    outward = 1.0 if _ring_area(ring) > 0 else -1.0
    found: list[tuple[tuple[float, float], int]] = []
    for a, b in zip(ring, (*ring[1:], ring[0]), strict=True):
        found.append((a, ON))
        for axis in (0, 1):
            for toward in (-math.inf, math.inf):
                nudged = list(a)
                nudged[axis] = float(np.nextafter(a[axis], toward))
                found.append(((nudged[0], nudged[1]), OTHER))
        found.extend(_edge_points(a, b, outward))
    return found if is_outline else [(point, OTHER) for point, _ in found]


# Any: as above, the sheet is the e8s module's own model.
def labelled_points(rng: np.random.Generator, sheet: Any) -> list[tuple[tuple[float, float], int]]:
    """Lists a sheet's test points: on and beside every ring, and random points near the sheet.

    Args:
        rng: The seeded generator both sides draw from in the same order.
        sheet: The sheet whose rings the points test.

    Returns:
        points: (point, label) pairs; labels say what the point is to the outline only.
    """
    found = _ring_points(tuple(sheet.outline), is_outline=True)
    for ring in (sheet.walkable.exterior, *sheet.walkable.holes):
        found.extend(_ring_points(tuple(ring), is_outline=False))
    xs = [x for x, _ in sheet.outline]
    ys = [y for _, y in sheet.outline]
    pad_x, pad_y = (max(xs) - min(xs)) * BOX_MARGIN, (max(ys) - min(ys)) * BOX_MARGIN
    for _ in range(RANDOM_POINTS):
        x = uniform(rng, min(xs) - pad_x, max(xs) + pad_x)
        y = uniform(rng, min(ys) - pad_y, max(ys) + pad_y)
        found.append(((x, y), OTHER))
    return found


def bounds_on_and_off_every_template(e8s: ModuleType) -> Mapping[str, Output]:
    """Tells whether each test point of every test sheet is on the surface and walkable.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: Per point, 1 or 0 for on_surface and walkable, and its label; per sheet, the
            number of points tested.
    """
    rng = e8s.seeded_rng(SEED)
    surface, walk, labels, counts = [], [], [], []
    for sheet in sheets_under_test(e8s):
        points = labelled_points(rng, sheet)
        counts.append(len(points))
        for point, label in points:
            surface.append(int(e8s.on_surface(sheet, point)))
            walk.append(int(e8s.walkable(sheet, point)))
            labels.append(label)
    return {
        "on_surface": np.array(surface, dtype=np.int64),
        "walkable": np.array(walk, dtype=np.int64),
        "labels": np.array(labels, dtype=np.int64),
        "points_per_sheet": np.array(counts, dtype=np.int64),
    }


# Any: functions and values come from the e8s module under test.
def _outcome(function: Callable[..., Any], *args: Any) -> JsonValue:
    try:
        found = function(*args)
    except Exception as error:
        context = getattr(error, "context", None)
        return {"error": type(error).__name__, "text": str(error), "context": repr(context)}
    return {"value": repr(found)}


def _bounds_records(e8s: ModuleType, points: list[object]) -> JsonValue:
    sheet = e8s.blank_sheet(10.0, 6.0)
    return [
        {
            "on_surface": _outcome(e8s.on_surface, sheet, p),
            "walkable": _outcome(e8s.walkable, sheet, p),
        }
        for p in points
    ]


def bounds_point_inputs(e8s: ModuleType) -> Mapping[str, Output]:
    """Records the bounds tests on points given as every type both sides read alike.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: One record per point: each test's value, or its error class and text.
    """
    points: list[object] = [
        (1.0, 2.0),
        [1, 2],
        np.array([1.0, 2.0]),
        np.array([5, 6]),
        (np.float32(5.0), np.int64(6)),
        (decimal.Decimal("4.5"), fractions.Fraction(1, 3)),
        (True, False),
        range(2),
        (math.inf, 1.0),
        (-math.inf, 3.0),
        (0.0, math.inf),
        (-5.0, 6.0),
        (5.0, float(np.nextafter(6.0, math.inf))),
        (np.array(1.0), np.array(2.0)),
        (np.array(5), np.array(6, dtype=np.uint8)),
        (np.array(1, dtype=np.bool_), np.array(2.5, dtype=np.float32)),
    ]
    return {"records": _bounds_records(e8s, points)}


def bounds_point_inputs_v040_mishandled(e8s: ModuleType) -> Mapping[str, Output]:
    """Records the bounds tests on points v0.4.0 read through shapely's Point constructor.

    v0.4.0 answered False for NaN, read three numbers as a 3-D point, unwrapped a nested pair,
    parsed numeric text, and leaked TypeError, ValueError and OverflowError for the rest.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: One record per point: each test's value, or its error class and text.
    """
    points: list[object] = [
        (math.nan, 1.0),
        (1.0, 2.0, 3.0),
        ((1.0, 2.0),),
        np.array([[1.0, 2.0]]),
        ("1", "2"),
        "ab",
        (1.0,),
        None,
        (10**400, 0.0),
        b"ab",
    ]
    return {"records": _bounds_records(e8s, points)}


def bounds_container_inputs_v040_mishandled(e8s: ModuleType) -> Mapping[str, Output]:
    """Records the bounds tests on nested, masked and mapping points.

    v0.4.0 unwrapped a nested pair, ignored a mask (a masked element read as NaN, so outside)
    and leaked TypeError for a dict; the core refuses each with SchemaError.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: One record per point: each test's value, or its error class and text.
    """
    points: list[object] = [
        [[1.0], [2.0]],
        np.array([[1.0], [2.0]]),
        np.ma.array([1.0, 2.0], mask=[False, True]),
        (np.ma.masked, 1.0),
        {0: 1.0, 1: 2.0},
        {1.0: "a", 2.0: "b"},
    ]
    return {"records": _bounds_records(e8s, points)}


def _turn(rng: np.random.Generator) -> tuple[float, float]:
    while True:
        x, y = uniform(rng, -1.0, 1.0), uniform(rng, -1.0, 1.0)
        norm = math.sqrt(x * x + y * y)
        if norm > MIN_TURN_NORM:
            return x / norm, y / norm


def _mapped(rng: np.random.Generator, src: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    cos, sin = _turn(rng)
    scale = uniform(rng, *SCALE_RANGE)
    shift = (uniform(rng, -FIELD_HALF_M, FIELD_HALF_M), uniform(rng, -FIELD_HALF_M, FIELD_HALF_M))
    x = np.multiply(cos, src[:, 0]) - np.multiply(sin, src[:, 1])
    y = np.multiply(sin, src[:, 0]) + np.multiply(cos, src[:, 1])
    return np.stack([np.multiply(scale, x) + shift[0], np.multiply(scale, y) + shift[1]], axis=1)


def _pair(
    rng: np.random.Generator, kind: str, count: int
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    src = uniform(rng, -FIELD_HALF_M, FIELD_HALF_M, (count, 2))
    if kind.startswith("collinear"):
        heading = _turn(rng)
        steps = uniform(rng, -FIELD_HALF_M, FIELD_HALF_M, count)
        src = np.stack(
            [
                np.multiply(steps, heading[0]) + src[0, 0],
                np.multiply(steps, heading[1]) + src[0, 1],
            ],
            axis=1,
        )
    if kind == "unrelated":
        return src, uniform(rng, -FIELD_HALF_M, FIELD_HALF_M, (count, 2))
    dst = _mapped(rng, src)
    if kind == "noisy":
        dst = dst + uniform(rng, -NOISE_M, NOISE_M, (count, 2))
    if kind in ("mirrored_x", "collinear_mirrored"):
        dst = dst * np.array([-1.0, 1.0])
    if kind == "mirrored_y":
        dst = dst * np.array([1.0, -1.0])
    if kind == "half_turn":
        dst = -dst
    return src, dst


def seeded_landmark_sets(
    e8s: ModuleType,
) -> list[tuple[str, npt.NDArray[np.float64], npt.NDArray[np.float64]]]:
    """Draws the seeded landmark pairs, cycling through every kind of map.

    Args:
        e8s: The e8s module under test.

    Returns:
        sets: (kind, src, dst) triples, the same on both sides.
    """
    rng = e8s.seeded_rng(SEED)
    found = []
    for index in range(LANDMARK_SETS):
        kind = KINDS[index % len(KINDS)]
        count = int(rng.integers(2, MAX_LANDMARKS))
        found.append((kind, *_pair(rng, kind, count)))
    return found


def _fits(
    e8s: ModuleType, pairs: list[tuple[object, object]]
) -> tuple[npt.NDArray[np.float64], JsonValue]:
    matrices: list[list[float]] = []
    outcomes: list[JsonValue] = []
    for src, dst in pairs:
        try:
            matrix = e8s.similarity_fit(src, dst)
        except Exception as error:
            context = getattr(error, "context", None)
            outcomes.append(
                {"error": type(error).__name__, "text": str(error), "context": repr(context)}
            )
            continue
        matrices.append([float(v) for v in np.asarray(matrix, dtype=np.float64).ravel()])
        outcomes.append("fit")
    return np.array(matrices, dtype=np.float64).reshape(-1, 9), outcomes


def similarity_fit_on_seeded_landmarks(e8s: ModuleType) -> Mapping[str, Output]:
    """Fits 400 seeded landmark sets: mapped, noisy, mirrored, collinear and unrelated.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: `pos:` the matrices of the accepted fits, in order, and per set "fit" or the
            refusal's record.
    """
    pairs: list[tuple[object, object]] = [(src, dst) for _, src, dst in seeded_landmark_sets(e8s)]
    for _ in range(TIMED_FITS - 1):
        _fits(e8s, pairs)
    matrices, outcomes = _fits(e8s, pairs)
    return {"pos:matrices": matrices, "outcomes": outcomes}


def similarity_fit_ties(e8s: ModuleType) -> Mapping[str, Output]:
    """Fits the exact ties of the SVD's singular vectors and both sides of the reflection guard.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: `pos:` the matrices of the accepted fits and per pair "fit" or its refusal.
    """
    line = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [5.0, 0.0]])
    square = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    bent = line + np.array([[0.0, 0.0], [0.0, 1e-12], [0.0, 0.0], [0.0, 0.0]])
    kinked = line + np.array([[0.0, 0.0], [0.0, 1e-3], [0.0, 0.0], [0.0, 0.0]])
    mirror_x = np.array([-1.0, 1.0])
    pairs: list[tuple[object, object]] = [
        (line, line * mirror_x),
        (line, -line),
        (line, line[::-1].copy()),
        (line, line[:, ::-1].copy()),
        (square, square[:, ::-1] * mirror_x),
        (square, -square),
        (square, square * mirror_x),
        (
            np.array([[-1.0, 0.0], [1.0, 0.0], [-1.0, 0.0], [1.0, 0.0]]),
            np.array([[0.0, -1.0], [0.0, -1.0], [0.0, 1.0], [0.0, 1.0]]),
        ),
        (bent, bent * mirror_x),
        (kinked, kinked * mirror_x),
        (line, line * 3.0),
    ]
    matrices, outcomes = _fits(e8s, pairs)
    return {"pos:matrices": matrices, "outcomes": outcomes}


def similarity_fit_array_layouts(e8s: ModuleType) -> Mapping[str, Output]:
    """Fits one landmark pair passed as lists, tuples, ints, Fortran order and strided views.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: `pos:` the matrix of every accepted layout and per layout "fit" or its refusal.
    """
    src = np.array([[0.0, 0.0], [10.0, 0.0], [3.0, 7.0], [-4.0, 2.0], [6.0, -5.0]])
    dst = np.array([[1.0, 2.0], [1.0, 22.0], [-13.0, 8.0], [-3.0, -6.0], [11.0, 14.0]])
    wide = np.zeros((5, 4))
    wide[:, ::2] = src
    pairs: list[tuple[object, object]] = [
        (src, dst),
        (src.tolist(), dst.tolist()),
        (tuple(map(tuple, src)), tuple(map(tuple, dst))),
        (src.astype(np.int64), dst.astype(np.int32)),
        (np.asfortranarray(src), np.asfortranarray(dst)),
        (wide[:, ::2], dst),
        (src[::-1][::-1], dst.astype(np.float32)),
    ]
    matrices, outcomes = _fits(e8s, pairs)
    return {"pos:matrices": matrices, "outcomes": outcomes}


def _limit_record(e8s: ModuleType, src: object, dst: object) -> JsonValue:
    try:
        matrix = np.asarray(e8s.similarity_fit(src, dst), dtype=np.float64)
    except Exception:
        return _outcome(e8s.similarity_fit, src, dst)
    return {
        "finite": bool(np.isfinite(matrix).all()),
        "linear": matrix[:2, :2].round(LIMIT_DIGITS).tolist(),
    }


def similarity_fit_refusals(e8s: ModuleType) -> Mapping[str, Output]:
    """Records every refusal of the fit, in v0.4.0's order of checks, and the fits at the
    coordinate limits, where the translation is rounding noise.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: One record per input pair: the error's class, text and context, or the fit's
            finiteness and its linear part rounded to 9 decimals.
    """
    two = [[0.0, 0.0], [4.0, 0.0]]
    triangle = [[0.0, 0.0], [4.0, 0.0], [0.0, 3.0]]
    pairs: list[tuple[object, object]] = [
        ("ab", "cd"),
        ([[0.0, 0.0], [1.0]], [[0.0, 0.0], [1.0, 1.0]]),
        (two, [[0.0, "x"], [1.0, 1.0]]),
        ({"a": 1}, two),
        (None, two),
        ("1.5", two),
        (np.zeros((2, 3)), np.zeros((2, 3))),
        (np.zeros(4), np.zeros(4)),
        (np.zeros((1, 2, 2)), np.zeros((1, 2, 2))),
        (two, np.zeros((3, 2))),
        (np.empty((0, 2)), np.empty((0, 2))),
        ([[1.0, 2.0]], [[3.0, 4.0]]),
        (two, [[math.nan, 0.0], [1.0, 0.0]]),
        (two, [[math.inf, 0.0], [1.0, 0.0]]),
        ([[-math.inf, 0.0], [1.0, 0.0]], [[1.0, 1.0], [1.0, 1.0]]),
        (two, [[1.0, 1.0], [1.0, 1.0]]),
        ([[1.0, 1.0], [1.0, 1.0]], [[0.0, 0.0], [1e160, 0.0]]),
        ([[0.0, 0.0], [1e160, 0.0]], [[1.0, 1.0], [1.0, 1.0]]),
        ([[0.0, 0.0], [2e-6, 0.0]], two),
        ([[0.0, 0.0], [1.9e-6, 0.0]], two),
        (triangle, [[0.0, 0.0], [-4.0, 0.0], [0.0, 3.0]]),
        ([[0.0, 0.0], [1e160, 0.0]], [[0.0, 0.0], [1e160, 0.0]]),
        ([[0.0, 0.0], [1e200, 0.0]], [[0.0, 0.0], [1e200, 0.0]]),
        ([[1.7e308, 0.0], [1.7e308, 1.0]], two),
        ([[1e308, 0.0], [-1e308, 0.0], [-1e308, 1.0]], triangle),
        ([[0.0, 0.0], [BIG, 0.0]], [[0.0, 0.0], [BIG, 0.0]]),
        ([[0.0, 0.0], [1e154, 0.0]], [[0.0, 0.0], [0.0, 1e154]]),
        ([[0.0, 0.0], [1e155, 0.0]], [[0.0, 0.0], [0.0, 1e155]]),
    ]
    return {"records": [_limit_record(e8s, src, dst) for src, dst in pairs]}


CASES = (
    Case(
        area="sheet",
        name="bounds_on_and_off_every_template",
        run=bounds_on_and_off_every_template,
        timed=True,
    ),
    Case(area="sheet", name="bounds_point_inputs", run=bounds_point_inputs),
    Case(
        area="sheet",
        name="bounds_point_inputs_v040_mishandled",
        run=bounds_point_inputs_v040_mishandled,
    ),
    Case(
        area="sheet",
        name="bounds_container_inputs_v040_mishandled",
        run=bounds_container_inputs_v040_mishandled,
    ),
    Case(
        area="sheet",
        name="similarity_fit_on_seeded_landmarks",
        run=similarity_fit_on_seeded_landmarks,
        timed=True,
    ),
    Case(area="sheet", name="similarity_fit_ties", run=similarity_fit_ties),
    Case(area="sheet", name="similarity_fit_array_layouts", run=similarity_fit_array_layouts),
    Case(area="sheet", name="similarity_fit_refusals", run=similarity_fit_refusals),
)
