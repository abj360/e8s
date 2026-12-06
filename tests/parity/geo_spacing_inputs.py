#!/usr/bin/env python3

"""
geo_spacing_inputs.py --- parity cases for the input types and values that spacing reads
differently from v0.4.0, each recorded as intended

Counts are read as Python reads an index, real numbers as the other geo bindings read them, a
NaN is refused with SchemaError, and a float32 gap is read as a float64 number. v0.4.0 let
numpy's rules decide each of these, case by case.

Contains:
    outcome(): records how many spots a call returned, or the class and code of its error
    spacing_count_types(): records counts given as floats, fractions, text, arrays and more
    spacing_real_types(): records starts, ends, radii and origins of every number type
    spacing_nan_and_float32_inputs(): records NaN candidates and a float32 gap
    spacing_work_caps(): records the step caps and a farthest-point pick refused past its cap,
        on the core side only
    space_along_huge_start(): records 4 spots spaced round a circle from starts of 1e17 m and
        1e308 m
    space_along_negative_start(): records spots spaced on a line and a circle from -10 m
    space_by_interval_negative_start(): records spots 3 m apart on a line from -4 m
    space_with_gaps_backward_gap(): records a negative gap larger than the even step
    scatter_nested_parts(): records a scatter seeded inside both of an invalid area's nested
        parts
    INPUT_CASES: the cases above
"""

import importlib
import math
from collections.abc import Callable, Mapping
from decimal import Decimal
from fractions import Fraction
from types import ModuleType

import numpy as np
import numpy.ma as ma
import shapely
from pydantic import JsonValue

from tests.parity.cases import Case, Output

SQUARE = ((0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0))
CANDIDATES = [(float(i), float(i % 3)) for i in range(10)]
COUNTS: dict[str, object] = {
    "float": 3.0,
    "float32": np.float32(3.0),
    "fraction": Fraction(3),
    "decimal": Decimal(3),
    "text": "3",
    "none": None,
    "nan": math.nan,
    "inf": math.inf,
    "negative": -1,
    "huge": 2**70,
    "one_item_array": np.array([3]),
    "masked": ma.masked_array(3.0, mask=True),
    "complex": complex(3, 0),
    "bool": True,
    "numpy_int": np.int64(3),
    "zero_d_array": np.array(3),
}
REALS: dict[str, object] = {
    "fraction": Fraction(1),
    "decimal": Decimal(1),
    "text": "1",
    "none": None,
    "nan": math.nan,
    "inf": math.inf,
    "one_item_array": np.array([1.0]),
    "masked": ma.masked_array(1.0, mask=True),
    "bool": True,
}
PAIRS: dict[str, object] = {
    "point": None,
    "three": (0.5, 0.5, 1.0),
    "one": (0.5,),
    "text": "ab",
    "nan": (math.nan, 0.0),
}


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
    parts = result if isinstance(result, list) else [result]
    return {"spots": sum(len(np.asarray(part)) for part in parts)}


def spacing_count_types(e8s: ModuleType) -> Mapping[str, Output]:
    """Records fill's n, block's rows, concentric's counts and distribute_on_points's n.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: Per function, one record per count type, in COUNTS order.
    """
    square = e8s.region(SQUARE)
    counts = list(COUNTS.values())
    return {
        "fill": [outcome(e8s.fill, square, 1.0, n=n) for n in counts],
        "block": [outcome(e8s.block, (0.0, 0.0), rows, 2, 1.0) for rows in counts],
        "concentric": [outcome(e8s.concentric, (0.0, 0.0), [1.0], [n]) for n in counts],
        "distribute_on_points": [outcome(e8s.distribute_on_points, CANDIDATES, n) for n in counts],
    }


def spacing_real_types(e8s: ModuleType) -> Mapping[str, Output]:
    """Records space_along's start and end, concentric's radius and start, and the pairs that
    place a block, a ring and a fill.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: Per parameter, one record per number type, in REALS or PAIRS order.
    """
    line, ring = e8s.line((0.0, 0.0), (10.0, 0.0)), e8s.circle((0.0, 0.0), 1.0)
    square = e8s.region(SQUARE)
    reals = list(REALS.values())
    pairs = list({**PAIRS, "point": square.centroid}.values())
    return {
        "start": [outcome(e8s.space_along, line, 3, start=v) for v in reals],
        "end": [outcome(e8s.space_along, line, 3, end=v) for v in reals],
        "ring_start": [outcome(e8s.space_along, ring, 3, start=v, end=2.0) for v in reals],
        "radius": [outcome(e8s.concentric, (0, 0), [v], [4]) for v in reals],
        "start_deg": [outcome(e8s.concentric, (0, 0), [1.0], [4], v) for v in reals],
        "origin": [outcome(e8s.block, v, 2, 2, 1.0) for v in pairs],
        "center": [outcome(e8s.concentric, v, [1.0], [4]) for v in pairs],
        "anchor": [outcome(e8s.fill, square, 1.0, anchor=v) for v in pairs],
    }


def spacing_nan_and_float32_inputs(e8s: ModuleType) -> Mapping[str, Output]:
    """Records NaN candidates, and the spots a float32 gap scatters.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: The records of NaN candidates and the float32-gap spots.
    """
    with_nan = [(0.0, 0.0), (math.nan, 0.0), (9.0, 0.0)]
    square = e8s.region(SQUARE)
    return {
        "nan_candidates": [
            outcome(e8s.distribute_on_points, with_nan, 2),
            outcome(e8s.distribute_on_points, with_nan, 2, "random", 1),
        ],
        "pos:float32_gap": np.asarray(e8s.scatter(square, 3, np.float32(1.5), 2)),
    }


CAPPED_CANDIDATES = 1_000_000
CAPPED_PICKS = 5_001


def spacing_work_caps(e8s: ModuleType) -> Mapping[str, Output]:
    """Records the step caps of scatter and farthest-point picks, and a pick past its cap.

    v0.4.0 has no cap: the same pick runs there for most of a minute, so the oracle side records
    that it did not make the call instead of making it.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: The caps and the refused pick's record, or "not run" on the oracle side.
    """
    try:
        core = importlib.import_module(f"{e8s.__name__}._core.geo")
    except ModuleNotFoundError:
        return {"caps": "not run", "refused": "not run"}
    candidates = np.zeros((CAPPED_CANDIDATES, 2))
    return {
        "caps": [int(core.MAX_SCATTER_STEPS), int(core.MAX_THINNING_STEPS)],
        "refused": outcome(e8s.distribute_on_points, candidates, CAPPED_PICKS),
    }


HUGE_STARTS_M = (1e17, 1e308)
RING_SPOTS = 4


def space_along_huge_start(e8s: ModuleType) -> Mapping[str, Output]:
    """Records the gaps of 4 spots spaced round a unit circle from starts far past its length.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: Per start, the 4 gaps, the last closing the loop, or the error raised.
    """
    ring = e8s.circle((0.0, 0.0), 1.0)
    gaps: list[float] = []
    errors: list[JsonValue] = []
    for start in HUGE_STARTS_M:
        try:
            spots = np.asarray(e8s.space_along(ring, RING_SPOTS, start=start), dtype=np.float64)
        except e8s.E8sError as error:
            errors.append({"error": type(error).__name__, "code": str(error.code.value)})
            continue
        gaps.extend(np.linalg.norm(spots - np.roll(spots, -1, axis=0), axis=1).tolist())
    return {"pos:gaps": np.asarray(gaps, dtype=np.float64), "errors": errors}


NEGATIVE_START_M = -10.0


def space_along_negative_start(e8s: ModuleType) -> Mapping[str, Output]:
    """Records 3 spots spaced from -10 m on a 10 m line and on a unit circle, which wraps.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: One record per curve.
    """
    line, ring = e8s.line((0.0, 0.0), (10.0, 0.0)), e8s.circle((0.0, 0.0), 1.0)
    return {
        "windows": [
            outcome(e8s.space_along, line, 3, start=NEGATIVE_START_M),
            outcome(e8s.space_along, ring, 3, start=NEGATIVE_START_M),
        ]
    }


INTERVAL_START_M = -4.0
INTERVAL_M = 3.0


def space_by_interval_negative_start(e8s: ModuleType) -> Mapping[str, Output]:
    """Records spots 3 m apart spaced from -4 m on a 10 m line.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: The call's record.
    """
    line = e8s.line((0.0, 0.0), (10.0, 0.0))
    return {"windows": [outcome(e8s.space_by_interval, line, INTERVAL_M, start=INTERVAL_START_M)]}


BACKWARD_GAP_M = -30.0


def space_with_gaps_backward_gap(e8s: ModuleType) -> Mapping[str, Output]:
    """Records 3 spots with a -30 m gap after the first, on a 10 m line and a unit circle.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: One record per curve.
    """
    line, ring = e8s.line((0.0, 0.0), (10.0, 0.0)), e8s.circle((0.0, 0.0), 1.0)
    gaps = [(0, BACKWARD_GAP_M)]
    return {
        "windows": [
            outcome(e8s.space_with_gaps, line, 3, gaps),
            outcome(e8s.space_with_gaps, ring, 3, gaps),
        ]
    }


NESTED_GAP_M = 0.6


def scatter_nested_parts(e8s: ModuleType) -> Mapping[str, Output]:
    """Records 2 spots asked of a square nested in another, whose seed lies in both.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: The call's record.
    """
    outer, inner = shapely.box(0, 0, 10, 10), shapely.box(3, 3, 7, 7)
    nested = shapely.MultiPolygon([outer, inner])
    return {"nested": [outcome(e8s.scatter, nested, 2, NESTED_GAP_M, 0)]}


INPUT_CASES = (
    Case(area="geo", name="spacing_count_types", run=spacing_count_types),
    Case(area="geo", name="spacing_real_types", run=spacing_real_types),
    Case(area="geo", name="spacing_nan_and_float32_inputs", run=spacing_nan_and_float32_inputs),
    Case(area="geo", name="spacing_work_caps", run=spacing_work_caps),
    Case(area="geo", name="space_along_huge_start", run=space_along_huge_start),
    Case(area="geo", name="space_along_negative_start", run=space_along_negative_start),
    Case(area="geo", name="scatter_nested_parts", run=scatter_nested_parts),
    Case(
        area="geo",
        name="space_by_interval_negative_start",
        run=space_by_interval_negative_start,
    ),
    Case(area="geo", name="space_with_gaps_backward_gap", run=space_with_gaps_backward_gap),
)
