#!/usr/bin/env python3

"""
geo_parameters.py --- the parity case for how transforms, snapping and matrix builders read
the numbers they are given

Every parameter is given an array of one number, a masked one (masked or not), an object array
of one Fraction, Decimal or text, a list of one, an array of two, None, a complex number, a
Fraction and a float32. The core reads one real number, or an array holding one, as a float,
refuses a masked number and the rest with SchemaError, and reads points and matrices with
masked values as their data, through the public functions too; the case records that as
intended.

Contains:
    parameter_types(): records what each kind of number does to each transform parameter
    PARAMETER_CASES: the case above
"""

from collections.abc import Callable, Mapping
from decimal import Decimal
from fractions import Fraction
from functools import partial
from types import ModuleType

import numpy as np
from pydantic import JsonValue

from tests.parity.cases import Case, Output
from tests.parity.geo_transform_inputs import POINTS, describe

FLOAT32_INTERVAL = 0.3
ONE_MASKED = np.zeros((3, 2), dtype=bool)
ONE_MASKED[0, 1] = True
EYE_MASK_ABOVE = 0.5


def _parameter_calls(e8s: ModuleType) -> dict[str, Callable[[object], object]]:
    p, far = POINTS, (100.0, 0.0)
    return {
        "snap": lambda v: e8s.snap(p, v),
        "align": lambda v: e8s.align(p, "x", v),
        "distribute": lambda v: e8s.distribute(p, "x", v, 4.0),
        "expand": lambda v: e8s.expand(p, v),
        "contract": lambda v: e8s.contract(p, v, about=far),
        "set_interval": lambda v: e8s.set_interval(p, v),
        "interpolate_forms": lambda v: e8s.interpolate_forms(p, p[::-1], v),
        "rotate": lambda v: e8s.rotate(p, v),
        "skew": lambda v: e8s.skew(p, v),
        "shift": lambda v: e8s.shift(p, v, 0.0),
        "scale": lambda v: e8s.scale(p, v),
        "rotation_matrix": lambda v: e8s.rotation_matrix(v, (0, 0)),
        "translation_matrix": lambda v: e8s.translation_matrix(v, 0),
        "transform_facing": lambda v: e8s.transform_facing(v, np.eye(3)),
        "about": lambda v: e8s.rotate(p, 30.0, about=(v, 0.0)),
    }


def parameter_types(e8s: ModuleType) -> Mapping[str, Output]:
    """Records what one-number arrays, lists, None, complex, Fraction and float32 numbers do.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: One outcome per parameter and kind of number, warnings counted as errors, the
            verdict is_similarity gives for an identity with its ones masked, and `pos:` the
            points set_interval gives for a float32 interval.
    """
    kinds: dict[str, object] = {
        "shape_1": np.array([0.5]),
        "shape_1x1": np.array([[0.5]]),
        "masked_1": np.ma.array([0.5]),
        "masked_true": np.ma.array([0.5], mask=[True]),
        "object_fraction": np.array([Fraction(1, 2)], dtype=object),
        "object_decimal": np.array([Decimal("0.5")], dtype=object),
        "object_text": np.array(["0.5"], dtype=object),
        "list_1": [0.5],
        "shape_2": np.array([0.5, 0.5]),
        "none": None,
        "complex": complex(0.5, 1.0),
        "fraction": Fraction(1, 2),
        "float32": np.float32(0.5),
    }
    records: list[JsonValue] = []
    for name, call in _parameter_calls(e8s).items():
        for kind, value in kinds.items():
            records.append([name, kind, describe(partial(call, value))])
    masked_points = np.ma.array(POINTS, mask=ONE_MASKED)
    masked_eye = np.ma.array(np.eye(3), mask=np.eye(3) > EYE_MASK_ABOVE)
    segment = e8s.Segment(a=(0.0, 0.0), b=(1.0, 2.0))
    masked_runs: dict[str, Callable[[], object]] = {
        "rotate_points": lambda: e8s.rotate(masked_points, 30.0),
        "snap_points": lambda: e8s.snap(masked_points, 0.5),
        "affine_matrix": lambda: e8s.affine(POINTS, masked_eye),
        "transform_points_points": lambda: e8s.transform_points(masked_points, np.eye(3)),
        "transform_points_matrix": lambda: e8s.transform_points(POINTS, masked_eye),
        "is_similarity_matrix": lambda: e8s.is_similarity(masked_eye),
        "transform_facing_matrix": lambda: e8s.transform_facing(30.0, masked_eye),
        "transform_curve_matrix": lambda: e8s.transform_curve(segment, masked_eye),
    }
    records += [[label, "masked_true", describe(run)] for label, run in masked_runs.items()]
    narrow = e8s.set_interval(POINTS, np.float32(FLOAT32_INTERVAL))
    return {
        "parameters": records,
        "masked_matrix_is_similarity": bool(e8s.is_similarity(masked_eye)),
        "pos:set_interval_float32": np.asarray(narrow).ravel(),
    }


PARAMETER_CASES = (Case(area="geo", name="parameter_types", run=parameter_types),)
