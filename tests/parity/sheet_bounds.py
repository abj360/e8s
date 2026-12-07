#!/usr/bin/env python3

"""
sheet_bounds.py --- parity cases for the sheet bounds tests: on the surface and walkable

Inputs come from `e8s.seeded_rng(SEED)` on the side under test and are drawn through
tests.parity.draws, so both sides test the same points.

Contains:
    SEED: the seed both sheet case modules draw from
    POINT_LABELS: what each tested point is to the sheet's outline: on it, outside or inside
    sheets_under_test(): builds every template, two blank sheets and sheets with holes and slanted,
        concave outlines
    labelled_points(): lists a sheet's test points with their labels
    bounds_on_and_off_every_template(): tells whether each test point is on the surface and
        walkable
    outcome(): records a call's value, or its error class, text and context
    bounds_point_inputs(): records what the bounds tests give for points of every accepted type
    bounds_point_inputs_v040_mishandled(): records the bounds tests on points v0.4.0 mishandled
    bounds_container_inputs_v040_mishandled(): records the bounds tests on nested, masked and
        mapping points
    bounds_zero_d_inputs_v040_mishandled(): records the bounds tests on 0-d arrays of other
        kinds and on a masked 0-d entry
"""

import decimal
import fractions
import math
from collections.abc import Callable, Mapping
from types import ModuleType
from typing import Any

import numpy as np
from pydantic import JsonValue

from tests.parity.cases import Output
from tests.parity.draws import uniform

SEED = 20261207
RANDOM_POINTS = 120
BOX_MARGIN = 0.1
HAIR_M = 1e-9
EDGE_STEPS = 8
ON, OTHER, OUTSIDE, INSIDE = 0, 1, 2, 3
POINT_LABELS = {"on": ON, "other": OTHER, "outside": OUTSIDE, "inside": INSIDE}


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
def outcome(function: Callable[..., Any], *args: Any) -> JsonValue:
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
            "on_surface": outcome(e8s.on_surface, sheet, p),
            "walkable": outcome(e8s.walkable, sheet, p),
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


def bounds_zero_d_inputs_v040_mishandled(e8s: ModuleType) -> Mapping[str, Output]:
    """Records the bounds tests on 0-d array coordinates that are not bools, ints or floats.

    v0.4.0 read 0-d object arrays of a Decimal or a float and a 0-d text array as numbers, leaked
    TypeError for complex and timedelta arrays and read a masked 0-d entry as outside; the core
    refuses each with SchemaError, as it refuses numeric text.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: One record per point: each test's value, or its error class and text.
    """
    points: list[object] = [
        (np.array(decimal.Decimal("1.5"), dtype=object), 2.0),
        (np.array(1.5, dtype=object), 2.0),
        (np.array("1.5"), 2.0),
        (np.array(1.0 + 0.0j), 2.0),
        (np.array(1.0 + 2.0j), 2.0),
        (np.array(np.timedelta64(1, "s")), 2.0),
        (np.ma.array(1.0, mask=True), 2.0),
    ]
    return {"records": _bounds_records(e8s, points)}
