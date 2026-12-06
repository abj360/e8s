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
    scatter_two_squares(): records how many spots reach the second of two squares 100 m apart
    scatter_two_discs(): records how many spots reach each of two discs 30 m apart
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


def _square(e8s: ModuleType, origin_x: float) -> object:
    side = SQUARE_SIDE_M
    return e8s.region(
        [(origin_x, 0), (origin_x + side, 0), (origin_x + side, side), (origin_x, side)]
    )


def scatter_two_squares(e8s: ModuleType) -> Mapping[str, Output]:
    """Records how many of 10 spots 1 m apart reach each of two squares 100 m apart.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: The spot count in the first square and in the second.
    """
    two = e8s.union(_square(e8s, 0.0), _square(e8s, SECOND_SQUARE_SHIFT_M))
    spots = np.asarray(e8s.scatter(two, SQUARE_SPOTS, 1.0))
    second = int((spots[:, 0] > SQUARE_SIDE_M).sum())
    return {"spots": [len(spots) - second, second]}


def scatter_two_discs(e8s: ModuleType) -> Mapping[str, Output]:
    """Records whether 60 spots 1 m apart fit two discs 30 m apart, and how many reach each.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: The spot count left of the midline and right of it, or the error raised.
    """
    discs = e8s.union(
        e8s.region(e8s.circle((0.0, 0.0), DISC_RADIUS_M)),
        e8s.region(e8s.circle((DISC_CENTRE_DISTANCE_M, 0.0), DISC_RADIUS_M)),
    )
    try:
        spots = np.asarray(e8s.scatter(discs, DISC_SPOTS, 1.0, DISC_SEED))
    except e8s.SpacingError as error:
        return {"spots": [{"error": type(error).__name__, "code": str(error.code.value)}]}
    left = int((spots[:, 0] < DISC_CENTRE_DISTANCE_M / 2).sum())
    return {"spots": [left, len(spots) - left]}


FIX_CASES = (
    Case(area="geo", name="space_along_closed_later_start", run=space_along_closed_later_start),
    Case(area="geo", name="space_along_end_before_start", run=space_along_end_before_start),
    Case(area="geo", name="space_along_end_past_length", run=space_along_end_past_length),
    Case(area="geo", name="space_by_interval_closed_seam", run=space_by_interval_closed_seam),
    Case(area="geo", name="space_with_gaps_closed", run=space_with_gaps_closed),
    Case(area="geo", name="scatter_two_squares", run=scatter_two_squares),
    Case(area="geo", name="scatter_two_discs", run=scatter_two_discs),
)
