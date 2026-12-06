#!/usr/bin/env python3

"""
test_spacing_caps.py --- tests the work caps that bound farthest-point thinning and scatter

Contains:
    test_regression_farthest_point_thinning_refuses_work_past_its_cap: refuses picking more than
        a cast's spots from a million candidates at once instead of running for minutes
    test_regression_farthest_point_thinning_keeps_a_cast_sized_pick: picks all of a thousand
        candidates, far under the cap
    test_regression_scatter_refuses_work_past_its_cap: refuses a fine scatter on a 200,000-vertex
        star within seconds instead of running for minutes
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
SCATTER_BUDGET_S = 30
SMALL_POOL = 1_000
STAR_SPIKES = 100_000
STAR_RADII_M = (5.0, 9.0)
FINE_GAP_M = 0.05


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


@pytest.mark.slow
@fails_after(SCATTER_BUDGET_S)
@pytest.mark.skipif(sys.platform == "win32", reason="signal timeout")
def test_regression_scatter_refuses_work_past_its_cap() -> None:
    """Refuses a 0.05 m scatter on a 200,000-vertex star, which took 110 s, within seconds.

    The star is a Shapely polygon: region() refuses it at its own validity step cap.
    """
    angles = np.linspace(0.0, 2.0 * math.pi, 2 * STAR_SPIKES, endpoint=False)
    radii = np.where(np.arange(2 * STAR_SPIKES) % 2, *STAR_RADII_M[::-1])
    star = shapely.Polygon(np.stack([radii * np.cos(angles), radii * np.sin(angles)], axis=1))
    with pytest.raises(GeometryError) as refused:
        scatter(star, 5, FINE_GAP_M, seed=1)
    assert refused.value.code == ErrorCode.GEOMETRY
    assert "min_gap" in refused.value.hint
