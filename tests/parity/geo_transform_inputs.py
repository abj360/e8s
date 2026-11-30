#!/usr/bin/env python3

"""
geo_transform_inputs.py --- parity cases for the errors and the inputs of affine maps,
transforms and snapping

`transform_errors` compares every error a refused parameter raises (class, code, message, hint
and context) with v0.4.0's. The two `is_similarity` cases are flipped ledger defects.

Contains:
    transform_errors(): records the errors of refused transform, snap and pick parameters
    is_similarity_scaled_rotation(): asks whether scaled rotations are similarities
    is_similarity_small_anisotropy(): asks whether small non-uniform scales are similarities
    INPUT_CASES: the cases above
"""

import importlib
from collections.abc import Callable, Mapping
from fractions import Fraction
from types import ModuleType

import numpy as np
from pydantic import JsonValue

from tests.parity.cases import Case, Output

POINTS = np.array([[0.0, 0.0], [3.0, 0.0], [0.0, -4.0]])
SCALES = (1e3, 1e5, 1e8)
ROTATION_DEG = 30.0
SMALL_SCALES = ((1e-5, 2e-5), (1e-4, 1.5e-4), (1e-6, 1e-6 * 1.01))


def _error(error: Exception) -> dict[str, JsonValue]:
    record: dict[str, JsonValue] = {"error": type(error).__name__}
    code = getattr(error, "code", None)
    if code is not None:
        record["code"] = code.value
    return record


def _full(run: Callable[[], object]) -> JsonValue:
    try:
        run()
    except Exception as error:
        record = _error(error)
        for field in ("message", "hint", "context"):
            if getattr(error, field, None) is not None:
                record[field] = getattr(error, field)
        return record
    return "ok"


def _refusals(e8s: ModuleType) -> list[Callable[[], object]]:
    p = POINTS
    pick = importlib.import_module(f"{e8s.__name__}.geo.checks").pick
    return [
        lambda: e8s.scale(p, -1.0),
        lambda: e8s.scale(p, -2, 3),
        lambda: e8s.scale(p, Fraction(-1, 2)),
        lambda: e8s.expand(p, -1),
        lambda: e8s.expand(p, -1.5),
        lambda: e8s.contract(p, -2),
        lambda: e8s.contract(p, 3.5, about=(0.0, 0.0)),
        lambda: e8s.contract(p, 5, about=(0.0, 0.0)),
        lambda: e8s.contract(p, Fraction(7, 2), about=(0.0, 0.0)),
        lambda: e8s.set_interval(p, 0.0),
        lambda: e8s.set_interval(p, -1),
        lambda: e8s.set_interval(np.zeros((3, 2)), 1.0),
        lambda: e8s.set_interval(p, 1.0, anchor="middle"),
        lambda: e8s.snap(p, 0.0),
        lambda: e8s.snap(p, -1),
        lambda: e8s.snap(p, 0.5, mode="nearest"),
        lambda: e8s.snap(p, 0.5, axes="z"),
        lambda: e8s.align(p, "z", "mean"),
        lambda: e8s.align(p, "x", "median"),
        lambda: e8s.align(p, "x", "meen"),
        lambda: e8s.distribute(p, "q"),
        lambda: e8s.mirror(p, "z"),
        lambda: e8s.mirror(p, ((1, 1), (1, 1))),
        lambda: e8s.move_to(p, "front-centre", (0.0, 0.0)),
        lambda: e8s.rotate(p, 30.0, about="middle"),
        lambda: e8s.affine(p, [[1.0, 0.0], [0.0, 1.0]]),
        lambda: e8s.affine(p, [[1, 0, 0], [0, 1, 0], [0, 1, 1]]),
        lambda: e8s.affine(p, [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
        lambda: e8s.affine(p, [[1e-7, 0.0, 0.0], [0.0, 1e-7, 0.0]]),
        lambda: e8s.interpolate_forms(p, p[:2], 0.5),
        lambda: e8s.interpolate_forms(p, p, 1.5),
        lambda: e8s.rotate([[1.0, 0.0]], 90.0),
        lambda: e8s.transform_facing(0.0, np.zeros((3, 3))),
        lambda: pick("axis", "z", {"x": 0, "y": 1}),
        lambda: pick("font", "é", {"è": 0, "e": 1, "ê": 2}),
        lambda: pick("note", "it's", {"it is": 0, 'say "x"': 1}),
        lambda: pick("mode", "", {}),
    ]


def transform_errors(e8s: ModuleType) -> Mapping[str, Output]:
    """Records the full error of every refused transform, snap and pick parameter.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: Per call, the class, code, message, hint and context of its error.
    """
    s = e8s.Set(
        id="1",
        counts=0.0,
        placements=(e8s.Placement(entity="L", x=-1.0, y=0.0), e8s.Placement(entity="R", x=1, y=0)),
    )
    records = [_full(run) for run in _refusals(e8s)]
    records.append(_full(lambda: e8s.symmetrize(s, source_side="middle")))
    records.append(_full(lambda: e8s.symmetrize(s, pairs={"L": "R", "R": "L"})))
    return {"errors": records}


def _scaled_rotation(e8s: ModuleType, scale: float) -> np.ndarray:
    matrix: np.ndarray = e8s.rotation_matrix(ROTATION_DEG, (0.0, 0.0))
    matrix[:2, :2] *= scale
    return matrix


def is_similarity_scaled_rotation(e8s: ModuleType) -> Mapping[str, Output]:
    """Asks whether 30 degree rotations scaled by 1e3, 1e5 and 1e8 are similarities.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: The verdict for each scale.
    """
    return {"similar": [bool(e8s.is_similarity(_scaled_rotation(e8s, s))) for s in SCALES]}


def is_similarity_small_anisotropy(e8s: ModuleType) -> Mapping[str, Output]:
    """Asks whether small scales with unequal factors are similarities.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: The verdict for each pair of factors.
    """
    verdicts: list[JsonValue] = [
        bool(e8s.is_similarity(e8s.scale_matrix(sx, sy, (0.0, 0.0)))) for sx, sy in SMALL_SCALES
    ]
    return {"similar": verdicts}


INPUT_CASES = (
    Case(area="geo", name="transform_errors", run=transform_errors),
    Case(area="geo", name="is_similarity_scaled_rotation", run=is_similarity_scaled_rotation),
    Case(area="geo", name="is_similarity_small_anisotropy", run=is_similarity_small_anisotropy),
)
