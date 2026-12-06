#!/usr/bin/env python3

"""
geo_spacing_fixes.py --- parity cases for the spacing behaviour ledger defects changed, each
compared with its fixed outputs in flipped.toml

Contains:
    outcome(): records how many spots a call returned, or the class and code of its error
    space_along_closed_later_start(): records the gaps of 4 spots around a circle from 1 m on
    space_along_end_before_start(): records a window whose end comes before its start
    space_along_end_past_length(): records a window that ends past an open curve's length
    space_by_interval_closed_seam(): records the spots a circle holds a tenth of its loop apart
    space_with_gaps_closed(): records the step from the last spot back to the first on a circle
    FIX_CASES: the cases above
"""

from collections.abc import Callable, Mapping
from types import ModuleType

import numpy as np
import numpy.typing as npt
from pydantic import JsonValue

from tests.parity.cases import Case, Output

RING_SPOTS = 4
RING_START_M = 1.0
LINE_END_M = 10.0
SEAM_SPOTS = 10
GAP_SPOTS = 5
GAP_EXTRA_M = 0.5
SQUARE_SIDE_M = 10.0
SECOND_SQUARE_SHIFT_M = 100.0
SQUARE_SPOTS = 10
DISC_RADIUS_M = 5.0
DISC_CENTRE_DISTANCE_M = 30.0
DISC_SPOTS = 60
DISC_SEED = 2


def outcome(call: Callable[..., object], *args: object, **kwargs: object) -> JsonValue:
    """Records how many spots a call returned, or the class and code of the error it raised.

    Args:
        call: The function to call.
        args: Its positional arguments.
        kwargs: Its keyword arguments.

    Returns:
        record: `{"spots": n}`, or `{"error": class name}` with `"code"` for an e8s error.
    """
    try:
        result = call(*args, **kwargs)
    except Exception as error:
        code = getattr(error, "code", None)
        named: dict[str, JsonValue] = {"error": type(error).__name__}
        return named if code is None else named | {"code": str(code.value)}
    return {"spots": len(np.asarray(result))}


def _loop_gaps(spots: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    gaps: npt.NDArray[np.float64] = np.linalg.norm(spots - np.roll(spots, -1, axis=0), axis=1)
    return gaps


def space_along_closed_later_start(e8s: ModuleType) -> Mapping[str, Output]:
    """Records the gaps between 4 spots spaced around a unit circle from 1 m on.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: The 4 gaps, the last one closing the loop.
    """
    spots = e8s.space_along(e8s.circle((0.0, 0.0), 1.0), RING_SPOTS, start=RING_START_M)
    return {"pos:gaps": _loop_gaps(np.asarray(spots, dtype=np.float64))}


def space_along_end_before_start(e8s: ModuleType) -> Mapping[str, Output]:
    """Records windows on a 10 m line whose end comes before their start.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: One record per window: 8 to 2 m, and from 12 m to the default end.
    """
    line = e8s.line((0.0, 0.0), (LINE_END_M, 0.0))
    return {
        "windows": [
            outcome(e8s.space_along, line, 3, start=8.0, end=2.0),
            outcome(e8s.space_along, line, 3, start=12.0),
        ]
    }


def space_along_end_past_length(e8s: ModuleType) -> Mapping[str, Output]:
    """Records windows that end at 20 m on a 10 m line and on a unit circle, which wraps.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: One record per curve.
    """
    line = e8s.line((0.0, 0.0), (LINE_END_M, 0.0))
    ring = e8s.circle((0.0, 0.0), 1.0)
    return {
        "windows": [
            outcome(e8s.space_along, line, 3, end=2 * LINE_END_M),
            outcome(e8s.space_along, ring, 3, end=2 * LINE_END_M),
        ]
    }


def space_by_interval_closed_seam(e8s: ModuleType) -> Mapping[str, Output]:
    """Records the spots a unit circle holds a tenth of its loop apart, and the last-to-first gap.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: The spot count and the distance from the last spot to the first.
    """
    ring = e8s.circle((0.0, 0.0), 1.0)
    spots = np.asarray(e8s.space_by_interval(ring, ring.length() / SEAM_SPOTS))
    return {
        "spots": [len(spots)],
        "pos:seam_gap": np.asarray([np.linalg.norm(spots[0] - spots[-1])]),
    }


def space_with_gaps_closed(e8s: ModuleType) -> Mapping[str, Output]:
    """Records 5 spots around a unit circle with 0.5 m extra after the first.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: The 5 gaps, the last one closing the loop.
    """
    ring = e8s.circle((0.0, 0.0), 1.0)
    spots = e8s.space_with_gaps(ring, GAP_SPOTS, [(0, GAP_EXTRA_M)])
    return {"pos:gaps": _loop_gaps(np.asarray(spots, dtype=np.float64))}


FIX_CASES = (
    Case(area="geo", name="space_along_closed_later_start", run=space_along_closed_later_start),
    Case(area="geo", name="space_along_end_before_start", run=space_along_end_before_start),
    Case(area="geo", name="space_along_end_past_length", run=space_along_end_past_length),
    Case(area="geo", name="space_by_interval_closed_seam", run=space_by_interval_closed_seam),
    Case(area="geo", name="space_with_gaps_closed", run=space_with_gaps_closed),
)
