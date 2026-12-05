#!/usr/bin/env python3

"""
geo_shapes.py --- parity cases for the shape constructors whose v0.4.0 output was a ledger
defect: offsets of clockwise circles

Contains:
    offset_clockwise_circle(): records the offset of a clockwise circle to its left
    SHAPE_CASES: the cases above
"""

from collections.abc import Mapping
from types import ModuleType

import numpy as np

from tests.parity.cases import Case, Output

CIRCLE_RADIUS_M = 2.0
OFFSET_M = 1.0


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


SHAPE_CASES = (Case(area="geo", name="offset_clockwise_circle", run=offset_clockwise_circle),)
