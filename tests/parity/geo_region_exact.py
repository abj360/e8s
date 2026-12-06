#!/usr/bin/env python3

"""
geo_region_exact.py --- parity case for inputs that are exactly degenerate at ordinary
magnitudes: a zero-area triangle and a point exactly on an edge, at millimetre coordinates

Their exact determinants are 0, but the coordinate differences need more than 53 bits, so
rounded orientations decide them either way.

Contains:
    ZERO_AREA_TRIANGLE: a triangle whose determinant is exactly 0
    QUADRILATERAL, ON_EDGE: a quadrilateral and a point exactly on its closing edge
    region_exact_degenerate_inputs(): records region(), Region() and point location on them
    EXACT_CASES: the case above
"""

import importlib
from collections.abc import Callable, Mapping
from types import ModuleType

import numpy as np
import shapely
from pydantic import JsonValue

from tests.parity.cases import Case, Output

ZERO_AREA_TRIANGLE = ((40.129, 32.756), (-23.677, -43.527), (24.1775, 13.68525))
QUADRILATERAL = ((-3.909, 2.57), (-0.965, -2.457), (-0.282, -2.171), (1.436, -3.347))
ON_EDGE = (0.09975, -1.86775)


def _kind(run: Callable[[], object]) -> JsonValue:
    try:
        run()
    except Exception as error:
        return f"{type(error).__name__}:{getattr(getattr(error, 'code', None), 'value', None)}"
    return "ok"


def _location(e8s: ModuleType) -> list[JsonValue]:
    try:
        core = importlib.import_module(f"{e8s.__name__}._core.geo")
    except ImportError:
        core = None
    if core is not None and hasattr(core, "locate_points"):
        return [int(v) for v in core.locate_points(QUADRILATERAL, [], [ON_EDGE])]
    polygon, point = shapely.Polygon(QUADRILATERAL), shapely.Point(ON_EDGE)
    return [int(polygon.covers(point)) + int(polygon.contains(point)) - 1]


def region_exact_degenerate_inputs(e8s: ModuleType) -> Mapping[str, Output]:
    """Records region() and Region() on the zero-area triangle, and where ON_EDGE lies.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: "ok" or the error's class and code per constructor; the point's location,
            1 inside, 0 on the boundary, -1 outside.
    """
    return {
        "region": _kind(lambda: e8s.region(np.asarray(ZERO_AREA_TRIANGLE))),
        "model": _kind(lambda: e8s.Region(exterior=ZERO_AREA_TRIANGLE)),
        "location": _location(e8s),
    }


EXACT_CASES = (
    Case(area="geo", name="region_exact_degenerate_inputs", run=region_exact_degenerate_inputs),
)
