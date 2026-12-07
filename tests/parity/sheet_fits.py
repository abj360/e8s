#!/usr/bin/env python3

"""
sheet_fits.py --- parity cases for the similarity fit between matched sheet landmarks

Landmarks come from `e8s.seeded_rng(SEED)` on the side under test and are drawn through
tests.parity.draws. Landmark maps use rotations built from a drawn vector and a square root,
never the C library's sine or cosine, and elementwise products, never a matrix product, so the
inputs are the same on every platform.

Contains:
    seeded_landmark_sets(): draws the landmark pairs of the seeded fit case, with their kinds
    similarity_fit_on_seeded_landmarks(): fits seeded landmark sets, mirrored ones included
    similarity_fit_ties(): fits exact ties of the reflection guard and the singular vectors
    similarity_fit_array_layouts(): fits the same landmarks passed in other types and layouts
    similarity_fit_refusals(): records each refusal and the fits at the coordinate limits
"""

import math
from collections.abc import Mapping
from types import ModuleType

import numpy as np
import numpy.typing as npt
from pydantic import JsonValue

from tests.parity.cases import Output
from tests.parity.draws import uniform
from tests.parity.sheet_bounds import SEED, outcome

LANDMARK_SETS = 400
MAX_LANDMARKS = 40
FIELD_HALF_M = 60.0
SCALE_RANGE = (0.25, 4.0)
NOISE_M = 0.01
MIN_TURN_NORM = 0.1
KINDS = (
    "similar",
    "noisy",
    "mirrored_x",
    "mirrored_y",
    "half_turn",
    "collinear",
    "collinear_mirrored",
    "unrelated",
)
TIMED_FITS = 2
BIG = 1e150
LIMIT_DIGITS = 9


def _turn(rng: np.random.Generator) -> tuple[float, float]:
    while True:
        x, y = uniform(rng, -1.0, 1.0), uniform(rng, -1.0, 1.0)
        norm = math.sqrt(x * x + y * y)
        if norm > MIN_TURN_NORM:
            return x / norm, y / norm


def _mapped(rng: np.random.Generator, src: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    cos, sin = _turn(rng)
    scale = uniform(rng, *SCALE_RANGE)
    shift = (uniform(rng, -FIELD_HALF_M, FIELD_HALF_M), uniform(rng, -FIELD_HALF_M, FIELD_HALF_M))
    x = np.multiply(cos, src[:, 0]) - np.multiply(sin, src[:, 1])
    y = np.multiply(sin, src[:, 0]) + np.multiply(cos, src[:, 1])
    return np.stack([np.multiply(scale, x) + shift[0], np.multiply(scale, y) + shift[1]], axis=1)


def _pair(
    rng: np.random.Generator, kind: str, count: int
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    src = uniform(rng, -FIELD_HALF_M, FIELD_HALF_M, (count, 2))
    if kind.startswith("collinear"):
        heading = _turn(rng)
        steps = uniform(rng, -FIELD_HALF_M, FIELD_HALF_M, count)
        src = np.stack(
            [
                np.multiply(steps, heading[0]) + src[0, 0],
                np.multiply(steps, heading[1]) + src[0, 1],
            ],
            axis=1,
        )
    if kind == "unrelated":
        return src, uniform(rng, -FIELD_HALF_M, FIELD_HALF_M, (count, 2))
    dst = _mapped(rng, src)
    if kind == "noisy":
        dst = dst + uniform(rng, -NOISE_M, NOISE_M, (count, 2))
    if kind in ("mirrored_x", "collinear_mirrored"):
        dst = dst * np.array([-1.0, 1.0])
    if kind == "mirrored_y":
        dst = dst * np.array([1.0, -1.0])
    if kind == "half_turn":
        dst = -dst
    return src, dst


def seeded_landmark_sets(
    e8s: ModuleType,
) -> list[tuple[str, npt.NDArray[np.float64], npt.NDArray[np.float64]]]:
    """Draws the seeded landmark pairs, cycling through every kind of map.

    Args:
        e8s: The e8s module under test.

    Returns:
        sets: (kind, src, dst) triples, the same on both sides.
    """
    rng = e8s.seeded_rng(SEED)
    found = []
    for index in range(LANDMARK_SETS):
        kind = KINDS[index % len(KINDS)]
        count = int(rng.integers(2, MAX_LANDMARKS))
        found.append((kind, *_pair(rng, kind, count)))
    return found


def _fits(
    e8s: ModuleType, pairs: list[tuple[object, object]]
) -> tuple[npt.NDArray[np.float64], JsonValue]:
    matrices: list[list[float]] = []
    outcomes: list[JsonValue] = []
    for src, dst in pairs:
        try:
            matrix = e8s.similarity_fit(src, dst)
        except Exception as error:
            context = getattr(error, "context", None)
            outcomes.append(
                {"error": type(error).__name__, "text": str(error), "context": repr(context)}
            )
            continue
        matrices.append([float(v) for v in np.asarray(matrix, dtype=np.float64).ravel()])
        outcomes.append("fit")
    return np.array(matrices, dtype=np.float64).reshape(-1, 9), outcomes


def similarity_fit_on_seeded_landmarks(e8s: ModuleType) -> Mapping[str, Output]:
    """Fits 400 seeded landmark sets: mapped, noisy, mirrored, collinear and unrelated.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: `pos:` the matrices of the accepted fits, in order, and per set "fit" or the
            refusal's record.
    """
    pairs: list[tuple[object, object]] = [(src, dst) for _, src, dst in seeded_landmark_sets(e8s)]
    for _ in range(TIMED_FITS - 1):
        _fits(e8s, pairs)
    matrices, outcomes = _fits(e8s, pairs)
    return {"pos:matrices": matrices, "outcomes": outcomes}


def similarity_fit_ties(e8s: ModuleType) -> Mapping[str, Output]:
    """Fits the exact ties of the SVD's singular vectors and both sides of the reflection guard.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: `pos:` the matrices of the accepted fits and per pair "fit" or its refusal.
    """
    line = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [5.0, 0.0]])
    square = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    bent = line + np.array([[0.0, 0.0], [0.0, 1e-12], [0.0, 0.0], [0.0, 0.0]])
    kinked = line + np.array([[0.0, 0.0], [0.0, 1e-3], [0.0, 0.0], [0.0, 0.0]])
    mirror_x = np.array([-1.0, 1.0])
    pairs: list[tuple[object, object]] = [
        (line, line * mirror_x),
        (line, -line),
        (line, line[::-1].copy()),
        (line, line[:, ::-1].copy()),
        (square, square[:, ::-1] * mirror_x),
        (square, -square),
        (square, square * mirror_x),
        (
            np.array([[-1.0, 0.0], [1.0, 0.0], [-1.0, 0.0], [1.0, 0.0]]),
            np.array([[0.0, -1.0], [0.0, -1.0], [0.0, 1.0], [0.0, 1.0]]),
        ),
        (bent, bent * mirror_x),
        (kinked, kinked * mirror_x),
        (line, line * 3.0),
    ]
    matrices, outcomes = _fits(e8s, pairs)
    return {"pos:matrices": matrices, "outcomes": outcomes}


def similarity_fit_array_layouts(e8s: ModuleType) -> Mapping[str, Output]:
    """Fits one landmark pair passed as lists, tuples, ints, Fortran order and strided views.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: `pos:` the matrix of every accepted layout and per layout "fit" or its refusal.
    """
    src = np.array([[0.0, 0.0], [10.0, 0.0], [3.0, 7.0], [-4.0, 2.0], [6.0, -5.0]])
    dst = np.array([[1.0, 2.0], [1.0, 22.0], [-13.0, 8.0], [-3.0, -6.0], [11.0, 14.0]])
    wide = np.zeros((5, 4))
    wide[:, ::2] = src
    pairs: list[tuple[object, object]] = [
        (src, dst),
        (src.tolist(), dst.tolist()),
        (tuple(map(tuple, src)), tuple(map(tuple, dst))),
        (src.astype(np.int64), dst.astype(np.int32)),
        (np.asfortranarray(src), np.asfortranarray(dst)),
        (wide[:, ::2], dst),
        (src[::-1][::-1], dst.astype(np.float32)),
    ]
    matrices, outcomes = _fits(e8s, pairs)
    return {"pos:matrices": matrices, "outcomes": outcomes}


def _limit_record(e8s: ModuleType, src: object, dst: object) -> JsonValue:
    try:
        matrix = np.asarray(e8s.similarity_fit(src, dst), dtype=np.float64)
    except Exception:
        return outcome(e8s.similarity_fit, src, dst)
    return {
        "finite": bool(np.isfinite(matrix).all()),
        "linear": matrix[:2, :2].round(LIMIT_DIGITS).tolist(),
    }


def similarity_fit_refusals(e8s: ModuleType) -> Mapping[str, Output]:
    """Records every refusal of the fit, in v0.4.0's order of checks, and the fits at the
    coordinate limits, where the translation is rounding noise.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: One record per input pair: the error's class, text and context, or the fit's
            finiteness and its linear part rounded to 9 decimals.
    """
    two = [[0.0, 0.0], [4.0, 0.0]]
    triangle = [[0.0, 0.0], [4.0, 0.0], [0.0, 3.0]]
    pairs: list[tuple[object, object]] = [
        ("ab", "cd"),
        ([[0.0, 0.0], [1.0]], [[0.0, 0.0], [1.0, 1.0]]),
        (two, [[0.0, "x"], [1.0, 1.0]]),
        ({"a": 1}, two),
        (None, two),
        ("1.5", two),
        (np.zeros((2, 3)), np.zeros((2, 3))),
        (np.zeros(4), np.zeros(4)),
        (np.zeros((1, 2, 2)), np.zeros((1, 2, 2))),
        (two, np.zeros((3, 2))),
        (np.empty((0, 2)), np.empty((0, 2))),
        ([[1.0, 2.0]], [[3.0, 4.0]]),
        (two, [[math.nan, 0.0], [1.0, 0.0]]),
        (two, [[math.inf, 0.0], [1.0, 0.0]]),
        ([[-math.inf, 0.0], [1.0, 0.0]], [[1.0, 1.0], [1.0, 1.0]]),
        (two, [[1.0, 1.0], [1.0, 1.0]]),
        ([[1.0, 1.0], [1.0, 1.0]], [[0.0, 0.0], [1e160, 0.0]]),
        ([[0.0, 0.0], [1e160, 0.0]], [[1.0, 1.0], [1.0, 1.0]]),
        ([[0.0, 0.0], [2e-6, 0.0]], two),
        ([[0.0, 0.0], [1.9e-6, 0.0]], two),
        (triangle, [[0.0, 0.0], [-4.0, 0.0], [0.0, 3.0]]),
        ([[0.0, 0.0], [1e160, 0.0]], [[0.0, 0.0], [1e160, 0.0]]),
        ([[0.0, 0.0], [1e200, 0.0]], [[0.0, 0.0], [1e200, 0.0]]),
        ([[1.7e308, 0.0], [1.7e308, 1.0]], two),
        ([[1e308, 0.0], [-1e308, 0.0], [-1e308, 1.0]], triangle),
        ([[0.0, 0.0], [BIG, 0.0]], [[0.0, 0.0], [BIG, 0.0]]),
        ([[0.0, 0.0], [1e154, 0.0]], [[0.0, 0.0], [0.0, 1e154]]),
        ([[0.0, 0.0], [1e155, 0.0]], [[0.0, 0.0], [0.0, 1e155]]),
    ]
    return {"records": [_limit_record(e8s, src, dst) for src, dst in pairs]}
