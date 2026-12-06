#!/usr/bin/env python3

"""
test_spacing_caps.py --- tests the work caps that bound farthest-point thinning and scatter

Contains:
    test_regression_farthest_point_thinning_refuses_work_past_its_cap: refuses picking more than
        a cast's spots from a million candidates at once instead of running for minutes
    test_regression_farthest_point_thinning_keeps_a_cast_sized_pick: picks all of a thousand
        candidates, far under the cap
    test_regression_scatter_refuses_work_past_its_cap: refuses a fine scatter on a field cut by
        1,200 slits at the cap, about 13 s on macOS arm64, instead of running for minutes
    test_regression_scatter_finishes_legal_fields_under_its_cap: finishes a field cut by 300
        slits and a 10,000-vertex spiky star under the cap
"""

import math
import sys

import numpy as np
import pytest
import shapely

from e8s.core.caps import MAX_POINTS, MAX_SPOTS
from e8s.core.error_codes import ErrorCode
from e8s.core.errors import GeometryError
from e8s.geo.spacing import distribute_on_points, scatter
from tests.helpers import fails_after

CAP_BUDGET_S = 5
SCATTER_BUDGET_S = 90
SMALL_POOL = 1_000
FIELD_LENGTH_M = 109.7
FIELD_WIDTH_M = 48.8
SLIT_MARGIN_M = 2.0
SLIT_WIDTH_M = 0.02
SLIT_GAP_M = 0.12
CAPPED_SLITS = 1_200
LEGAL_SLITS = 300
STAR_VERTICES = 10_000
STAR_RADII_M = (40.0, 50.0)
STAR_GAP_M = 0.15


@fails_after(CAP_BUDGET_S)
@pytest.mark.skipif(sys.platform == "win32", reason="signal timeout")
def test_regression_farthest_point_thinning_refuses_work_past_its_cap() -> None:
    """Refuses MAX_SPOTS + 1 picks from MAX_POINTS candidates before picking any."""
    candidates = np.random.default_rng(1).uniform(0.0, 100.0, size=(MAX_POINTS, 2))
    with pytest.raises(GeometryError) as refused:
        distribute_on_points(candidates, MAX_SPOTS + 1)
    assert refused.value.code == ErrorCode.GEOMETRY
    assert "pick fewer" in refused.value.hint


def test_regression_farthest_point_thinning_keeps_a_cast_sized_pick() -> None:
    """Picks every one of 1,000 candidates: a million steps, far under the cap."""
    candidates = np.random.default_rng(2).uniform(0.0, 100.0, size=(SMALL_POOL, 2))
    assert len(distribute_on_points(candidates, SMALL_POOL)) == SMALL_POOL


def _slit_field(slits: int) -> shapely.Polygon:
    pitch = FIELD_LENGTH_M / (slits + 1)
    holes = [
        [
            (pitch * (k + 1), SLIT_MARGIN_M),
            (pitch * (k + 1) + SLIT_WIDTH_M, SLIT_MARGIN_M),
            (pitch * (k + 1) + SLIT_WIDTH_M, FIELD_WIDTH_M - SLIT_MARGIN_M),
            (pitch * (k + 1), FIELD_WIDTH_M - SLIT_MARGIN_M),
        ]
        for k in range(slits)
    ]
    shell = [(0, 0), (FIELD_LENGTH_M, 0), (FIELD_LENGTH_M, FIELD_WIDTH_M), (0, FIELD_WIDTH_M)]
    return shapely.Polygon(shell, holes)


def _star(vertices: int, radii: tuple[float, float]) -> shapely.Polygon:
    angles = np.linspace(0.0, 2.0 * math.pi, vertices, endpoint=False)
    lengths = np.where(np.arange(vertices) % 2, *radii)
    return shapely.Polygon(np.stack([lengths * np.cos(angles), lengths * np.sin(angles)], axis=1))


@pytest.mark.slow
@fails_after(SCATTER_BUDGET_S)
@pytest.mark.skipif(sys.platform == "win32", reason="signal timeout")
def test_regression_scatter_refuses_work_past_its_cap() -> None:
    """Refuses a 0.12 m scatter on a field cut by 1,200 slits at the cap, after about 13 s.

    The budget leaves about 7 times that, for slower runners under parallel load.
    """
    with pytest.raises(GeometryError) as refused:
        scatter(_slit_field(CAPPED_SLITS), 5, SLIT_GAP_M, seed=1)
    assert refused.value.code == ErrorCode.GEOMETRY
    assert "min_gap" in refused.value.hint


@pytest.mark.slow
@fails_after(SCATTER_BUDGET_S)
@pytest.mark.skipif(sys.platform == "win32", reason="signal timeout")
def test_regression_scatter_finishes_legal_fields_under_its_cap() -> None:
    """Finishes a field cut by 300 slits and a spiky 10,000-vertex star, about 14 s in all.

    A count that weighed a ring's box test like an edge test refused the 300-slit field after
    3.9 s, where v0.4.0 finished in 54 s.
    """
    for area, gap in (
        (_slit_field(LEGAL_SLITS), SLIT_GAP_M),
        (_star(STAR_VERTICES, STAR_RADII_M), STAR_GAP_M),
    ):
        assert len(scatter(area, 5, gap, seed=1)) == 5
