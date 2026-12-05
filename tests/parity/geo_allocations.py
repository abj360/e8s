#!/usr/bin/env python3

"""
geo_allocations.py --- parity cases for the curve inputs the core refuses before allocating

The core measures how many arc lengths a curve's breaks gather when it builds the curve, and
refuses one past MAX_CURVE_BREAKS with GeometryError before any list exists; v0.4.0 listed
every use of a shared part, 2**63 for this diamond, and never finished.

Contains:
    break_count_cap(): records the refusal of a join that reuses one part at each of 63 levels
    ALLOCATION_CASES: the cases above
"""

import importlib
from collections.abc import Mapping
from types import ModuleType
from typing import Any

from pydantic import JsonValue

from tests.parity.cases import Case, Output
from tests.parity.geo_transform_inputs import RING

BREAK_DOUBLINGS = 63
POLYLINE_TOL_M = 0.01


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


ALLOCATION_CASES = (Case(area="geo", name="break_count_cap", run=break_count_cap),)
