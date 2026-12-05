#!/usr/bin/env python3

"""
geo_allocations.py --- parity cases for the curve inputs the core refuses before allocating:
break lists past their cap, and sequences that claim more items than they hold

The core bounds the arc lengths a curve's breaks gather when it builds the curve, and refuses
one whose bound passes MAX_CURVE_BREAKS with GeometryError before any list exists; v0.4.0 listed
every use of a shared part, 2**63 for this diamond, and never finished. The cap also refuses
a join that shares nothing deep: 17 rings of a million points, whose list v0.4.0 built. The
core also reserves
a curve's points and parts at the length the sequence claims, so one claiming 2**62 items
raises MemoryError, where v0.4.0 read them as far as they went.

Contains:
    break_count_cap(): records the refusal of a join that reuses one part at each of 63 levels
    flat_join_past_the_break_cap(): records the breaks of 17 joined rings of a million points
    claimed_lengths(): records what curves whose points or parts claim 2**62 items do
    ALLOCATION_CASES: the cases above
"""

import importlib
import math
from collections.abc import Callable, Iterator, Mapping, Sequence
from types import ModuleType
from typing import Any, overload

from pydantic import JsonValue

from tests.parity.cases import Case, Output
from tests.parity.geo_transform_inputs import RING, describe

BREAK_DOUBLINGS = 63
POLYLINE_TOL_M = 0.01
CLAIMED_ITEMS = 2**62
FLAT_RING_POINTS = 1_000_000
FLAT_JOIN_PARTS = 17


class LongSequence(Sequence[object]):
    """Claims CLAIMED_ITEMS items but holds `items`, like a sequence whose length is wrong."""

    def __init__(self, items: tuple[object, ...]) -> None:
        self.items = items

    def __len__(self) -> int:
        return CLAIMED_ITEMS

    def __iter__(self) -> Iterator[object]:
        return iter(self.items)

    @overload
    def __getitem__(self, index: int) -> object: ...

    @overload
    def __getitem__(self, index: slice) -> Sequence[object]: ...

    def __getitem__(self, index: int | slice) -> object | Sequence[object]:
        return self.items[index]


def _has_break_cap(e8s: ModuleType) -> bool:
    try:
        core = importlib.import_module(f"{e8s.__name__}._core.geo")
    except ImportError:
        return False
    return hasattr(core, "MAX_CURVE_BREAKS")


def break_count_cap(e8s: ModuleType) -> Mapping[str, Output]:
    """Records what flattening a join that reuses one part at each of 63 levels does.

    v0.4.0 listed the breaks of every use and never finishes, so on a module with no
    MAX_CURVE_BREAKS (v0.4.0) the case records that it has no cap instead of running the join.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: The class, code, hint and cap of the error, or "uncapped" for v0.4.0.
    """
    if not _has_break_cap(e8s):
        return {"refused": ["uncapped"]}
    root: Any = e8s.Polyline(points=RING, closed=True)
    for _ in range(BREAK_DOUBLINGS):
        root = e8s.CompositeCurve.model_construct(parts=(root, root), closed=False)
    try:
        root.to_polyline(POLYLINE_TOL_M)
    except Exception as error:
        context = getattr(error, "context", {})
        code = getattr(error, "code", None)
        record: dict[str, JsonValue] = {
            "error": type(error).__name__,
            "code": getattr(code, "value", None),
            "hint": getattr(error, "hint", None),
            "cap": context.get("cap"),
        }
        return {"refused": [record]}
    return {"refused": ["ok"]}


def flat_join_past_the_break_cap(e8s: ModuleType) -> Mapping[str, Output]:
    """Records the breaks of a join of 17 rings of a million points: 17,000,035 gathered.

    The list path compiling, make_route and the readers read; v0.4.0 builds it in under a
    second, and the core refuses it, over MAX_CURVE_BREAKS, with nothing shared deep.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: The error class and code raised, or the type, dtype and shape returned.
    """
    turn = 2 * math.pi / FLAT_RING_POINTS
    points = tuple((math.cos(i * turn), math.sin(i * turn)) for i in range(FLAT_RING_POINTS))
    ring = e8s.Polyline.model_construct(points=points, closed=True)
    root = e8s.CompositeCurve.model_construct(parts=(ring,) * FLAT_JOIN_PARTS, closed=False)
    return {"breaks": describe(root._breaks)}


def claimed_lengths(e8s: ModuleType) -> Mapping[str, Output]:
    """Records what measuring curves whose points or parts claim 2**62 items does.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: Per curve kind, the error class raised or the type returned.
    """
    segment = e8s.Segment(a=(0.0, 0.0), b=(1.0, 0.0))
    curves: dict[str, Callable[[], object]] = {
        "polyline": lambda: e8s.Polyline.model_construct(
            points=LongSequence(RING), closed=False
        ).length(),
        "composite": lambda: e8s.CompositeCurve.model_construct(
            parts=LongSequence((segment,)), closed=False
        ).length(),
    }
    return {"lengths": {kind: describe(run) for kind, run in curves.items()}}


ALLOCATION_CASES = (
    Case(area="geo", name="break_count_cap", run=break_count_cap),
    Case(area="geo", name="flat_join_past_the_break_cap", run=flat_join_past_the_break_cap),
    Case(area="geo", name="claimed_lengths", run=claimed_lengths),
)
