#!/usr/bin/env python3

"""
geo_shapes.py --- parity cases for the shape constructors whose v0.4.0 output was a ledger
defect: offsets of clockwise circles and of closed rings, and SVG outlines

Contains:
    offset_clockwise_circle(): records the offset of a clockwise circle to its left
    offset_closed_ring_outward(): records whether a square offset outward stays closed
    svg_outline_degenerate_span(): records the width a flat SVG line fits to in a wide box
    svg_outline_data_d(): records how many curves a path with data-d and d attributes gives
    SHAPE_CASES: the cases above
"""

from collections.abc import Mapping
from types import ModuleType

import numpy as np

from tests.parity.cases import Case, Output

CIRCLE_RADIUS_M = 2.0
OFFSET_M = 1.0
SQUARE_SIDE_M = 4.0
WIDE_BOX = ((0.0, 0.0), (20.0, 2.0))


def offset_clockwise_circle(e8s: ModuleType) -> Mapping[str, Output]:
    """Records the offset of a clockwise circle 1 m to its left, its outward side.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: The kind of curve returned and its radius.
    """
    clockwise = e8s.CircleCurve(center=(0.0, 0.0), radius=CIRCLE_RADIUS_M, ccw=False)
    result = e8s.offset(clockwise, OFFSET_M, "left")
    return {"kind": type(result).__name__, "pos:radius": np.asarray([result.radius])}


def offset_closed_ring_outward(e8s: ModuleType) -> Mapping[str, Output]:
    """Records a 4 m square offset 1 m outward: whether it is closed, and its point count.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: Whether the offset is closed, and how many points it keeps.
    """
    square = e8s.rect((0.0, 0.0), SQUARE_SIDE_M, SQUARE_SIDE_M)
    outward = e8s.offset(square, OFFSET_M, "right")
    return {"closed": [bool(outward.closed)], "points": [len(outward.points)]}


def svg_outline_degenerate_span(e8s: ModuleType) -> Mapping[str, Output]:
    """Records the width a flat 5-unit SVG line fits to in a 20 m by 2 m box.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: The fitted line's width.
    """
    low, high = WIDE_BOX
    curves = e8s.svg_outline("M0 0 L5 0", e8s.Box2(min=low, max=high))
    xs = np.concatenate([curve.to_polyline(0.001)[:, 0] for curve in curves])
    return {"pos:width": np.asarray([xs.max() - xs.min()])}


def svg_outline_data_d(e8s: ModuleType) -> Mapping[str, Output]:
    """Records how many curves a path whose data-d attribute precedes its d attribute gives.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: The number of curves fitted.
    """
    markup = '<path data-d="M0 0 L9 9" d="M0 0 L1 0"/>'
    low, high = WIDE_BOX
    return {"curves": [len(e8s.svg_outline(markup, e8s.Box2(min=low, max=high)))]}


SHAPE_CASES = (
    Case(area="geo", name="offset_clockwise_circle", run=offset_clockwise_circle),
    Case(area="geo", name="offset_closed_ring_outward", run=offset_closed_ring_outward),
    Case(area="geo", name="svg_outline_degenerate_span", run=svg_outline_degenerate_span),
    Case(area="geo", name="svg_outline_data_d", run=svg_outline_data_d),
)
