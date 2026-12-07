#!/usr/bin/env python3

"""
test_similarity_fit_signs.py --- checks the similarity fit against v0.4.0's SVD fit on
sign-flipped, mirrored, reordered, rotated and collinear landmark sets

The singular vectors of an SVD are defined only up to sign, and when the second singular value
is zero its pair of vectors is arbitrary. v0.4.0's fit is checked to give the same matrix under
every such choice, and the library's fit to equal it within 1e-9 m, or to refuse with the code
v0.4.0 refused with.

Contains:
    v040_fit(): fits as v0.4.0 did, from an SVD whose singular vectors may be flipped
    test_fit_matches_v040_on_sign_flipped_and_mirrored_copies: equal matrices or equal refusals
        for copies of a mapped landmark set with x or y negated, the order reversed, or the
        sides swapped
    test_v040_fit_does_not_depend_on_singular_vector_signs: flipping either pair of singular
        vectors leaves v0.4.0's matrix unchanged
    test_collinear_landmarks_fit_as_v040_however_they_are_mirrored: collinear sets have no
        handedness, fit as v0.4.0 fits them, and give the same matrix when the vector of the
        zero singular value is flipped alone
    test_exact_ties_fit_as_v040: a mirrored line, a quarter turn of a square and a zero
        covariance fit as v0.4.0 fits them
"""

import numpy as np
import numpy.typing as npt
import pytest
from hypothesis import assume, given
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from e8s.core.error_codes import ErrorCode
from e8s.core.errors import GeometryError
from e8s.sheet.replace import similarity_fit

type Landmarks = npt.NDArray[np.float64]
type Fit = npt.NDArray[np.float64] | str

COORD = 80.0
MAX_STEP = 20
MATCH_TOL = 1e-9
SPREAD_TOL = 1e-12
RANK_ONE_RATIO = 1e-9
# Within this factor of RANK_ONE_RATIO, v0.4.0 (LAPACK's singular values) and the closed form
# both decide the reflection guard on rounding noise, measured at most 1.6e-7 relative.
GUARD_BAND = 1.0 + 1e-6
# A second singular value this small next to the first is rounding noise of a true zero.
NULL_RATIO = 1e-12
DEGENERATE = "DEGENERATE"

coords = st.floats(min_value=-COORD, max_value=COORD, allow_nan=False)
landmark_sets = st.integers(min_value=2, max_value=9).flatmap(
    lambda n: arrays(np.float64, (n, 2), elements=coords)
)
angles = st.floats(min_value=-180.0, max_value=180.0)
scales = st.floats(min_value=0.25, max_value=4.0)
shifts = st.tuples(coords, coords)
flips = st.tuples(st.booleans(), st.booleans())


def v040_fit(
    src: Landmarks,
    dst: Landmarks,
    flipped: tuple[bool, bool] = (False, False),
    *,
    null_flip: bool = False,
) -> Landmarks:
    """Fits as v0.4.0's `_fit_matrix` did, after flipping chosen singular vectors.

    Args:
        src: Validated (N, 2) landmarks on the old sheet.
        dst: Validated (N, 2) matching landmarks on the new sheet.
        flipped: Whether to negate the first and the second pair of singular vectors (a column
            of u with its row of vt), which leaves the SVD valid.
        null_flip: Whether to negate the second column of u alone, which leaves the SVD valid
            only when the second singular value is zero.

    Returns:
        matrix: v0.4.0's 3x3 affine map.
    """
    mu_src, mu_dst = src.mean(axis=0), dst.mean(axis=0)
    spread = float(((src - mu_src) ** 2).sum()) / len(src)
    covariance = (dst - mu_dst).T @ (src - mu_src) / len(src)
    u, singular, vt = np.linalg.svd(covariance)
    for pair, is_flipped in enumerate(flipped):
        if is_flipped:
            u[:, pair], vt[pair, :] = -u[:, pair], -vt[pair, :]
    if null_flip:
        u[:, 1] = -u[:, 1]
    is_mirrored = np.linalg.det(u) * np.linalg.det(vt) < 0
    if is_mirrored and singular[1] > RANK_ONE_RATIO * singular[0]:
        raise GeometryError("mirrored", hint="keep handedness", code=ErrorCode.REFLECTION)
    keep_handedness = np.diag([1.0, -1.0 if is_mirrored else 1.0])
    rotation = u @ keep_handedness @ vt
    scale = float(np.trace(np.diag(singular) @ keep_handedness)) / spread
    matrix = np.eye(3)
    matrix[:2, :2] = scale * rotation
    matrix[:2, 2] = mu_dst - scale * rotation @ mu_src
    return matrix


def _library_fit(src: Landmarks, dst: Landmarks) -> Fit:
    try:
        return np.asarray(similarity_fit(src, dst), dtype=np.float64)
    except GeometryError as error:
        return str(error.code)


def _expected(src: Landmarks, dst: Landmarks) -> Fit:
    for points in (src, dst):
        if float(((points - points.mean(axis=0)) ** 2).sum()) / len(points) < SPREAD_TOL:
            return DEGENERATE
    try:
        return v040_fit(src, dst)
    except GeometryError as error:
        return str(error.code)


def _singular(src: Landmarks, dst: Landmarks) -> npt.NDArray[np.float64]:
    covariance = (dst - dst.mean(axis=0)).T @ (src - src.mean(axis=0))
    return np.asarray(np.linalg.svd(covariance, compute_uv=False), dtype=np.float64)


def _off_the_guard_band(src: Landmarks, dst: Landmarks) -> bool:
    singular = _singular(src, dst)
    low, high = RANK_ONE_RATIO / GUARD_BAND, RANK_ONE_RATIO * GUARD_BAND
    return not low * singular[0] <= singular[1] <= high * singular[0]


def _mapped(src: Landmarks, deg: float, scale: float, shift: tuple[float, float]) -> Landmarks:
    turn = np.radians(deg)
    rotation = np.array([[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]])
    return np.asarray(scale * src @ rotation.T + np.array(shift), dtype=np.float64)


def _signed(points: Landmarks, flip: tuple[bool, bool]) -> Landmarks:
    signs = np.array([-1.0 if flip[0] else 1.0, -1.0 if flip[1] else 1.0])
    return np.asarray(points * signs, dtype=np.float64)


def _assert_same(found: Fit, expected: Fit) -> None:
    if isinstance(found, str) or isinstance(expected, str):
        assert found == expected
        return
    assert float(np.max(np.abs(found - expected))) <= MATCH_TOL


@given(src=landmark_sets, deg=angles, scale=scales, shift=shifts, flip=flips)
def test_fit_matches_v040_on_sign_flipped_and_mirrored_copies(
    src: Landmarks, deg: float, scale: float, shift: tuple[float, float], flip: tuple[bool, bool]
) -> None:
    dst = _signed(_mapped(src, deg, scale, shift), flip)
    for one, other in ((src, dst), (src[::-1].copy(), dst[::-1].copy()), (dst, src)):
        assume(_off_the_guard_band(one, other))
        _assert_same(_library_fit(one, other), _expected(one, other))


@given(src=landmark_sets, dst=landmark_sets, flipped=flips)
def test_v040_fit_does_not_depend_on_singular_vector_signs(
    src: Landmarks, dst: Landmarks, flipped: tuple[bool, bool]
) -> None:
    rows = min(len(src), len(dst))
    src, dst = src[:rows], dst[:rows]
    expected = _expected(src, dst)
    assume(not isinstance(expected, str) and _off_the_guard_band(src, dst))
    _assert_same(v040_fit(src, dst, flipped), expected)


@given(
    start=st.tuples(coords, coords),
    direction=angles,
    steps=st.lists(st.integers(-MAX_STEP, MAX_STEP), min_size=2, max_size=9, unique=True),
    deg=angles,
    scale=scales,
    shift=shifts,
    flip=flips,
)
def test_collinear_landmarks_fit_as_v040_however_they_are_mirrored(
    start: tuple[float, float],
    direction: float,
    steps: list[int],
    deg: float,
    scale: float,
    shift: tuple[float, float],
    flip: tuple[bool, bool],
) -> None:
    heading = np.array([np.cos(np.radians(direction)), np.sin(np.radians(direction))])
    src = np.array([np.array(start) + step * heading for step in steps], dtype=np.float64)
    dst = _signed(_mapped(src, deg, scale, shift), flip)
    expected = _expected(src, dst)
    assert not isinstance(expected, str)
    singular = _singular(src, dst)
    if singular[1] <= NULL_RATIO * singular[0]:
        _assert_same(v040_fit(src, dst, null_flip=True), expected)
    _assert_same(_library_fit(src, dst), expected)


@pytest.mark.parametrize(
    ("src", "dst"),
    [
        ([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]], [[0.0, 0.0], [-1.0, 0.0], [-2.0, 0.0]]),
        (
            [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]],
            [[0.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [-1.0, 1.0]],
        ),
        (
            [[-1.0, 0.0], [1.0, 0.0], [-1.0, 0.0], [1.0, 0.0]],
            [[0.0, -1.0], [0.0, -1.0], [0.0, 1.0], [0.0, 1.0]],
        ),
    ],
)
def test_exact_ties_fit_as_v040(src: list[list[float]], dst: list[list[float]]) -> None:
    src_a, dst_a = np.array(src), np.array(dst)
    _assert_same(_library_fit(src_a, dst_a), v040_fit(src_a, dst_a))
