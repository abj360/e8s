#!/usr/bin/env python3

"""
test_measure_caps.py --- tests the work caps of the measures that find nearest neighbours

Contains:
    test_neighbour_caps_are_exported: exposes the cap, base, factor and share of the core
    test_measures_refuse_points_crowded_round_one_image: refuses mirror_gaps and form_metrics
        on points whose mirror images each meet a ring of points, with GeometryError and a hint
    test_ordinary_layouts_pass_the_neighbour_allowance: measures a ring, a spiral and a
        uniform scatter of many points without reaching the caps
"""

import math

import numpy as np
import pytest

from e8s._core import geo
from e8s.core.errors import GeometryError
from e8s.geo.measure import form_metrics, interval, mirror_gaps

RING_CENTER = (10.0, 0.0)
RING_RADIUS_M = 5.0
CROWDED_POINTS = 128_000
RING_POINTS = 32_000
SPIRAL_POINTS = 32_000
SPIRAL_TURNS = 20
SCATTER_POINTS = 100_000
SEED = 6


def _ring(n: int, center: tuple[float, float]) -> np.ndarray:
    angles = np.arange(n) / n * 2 * math.pi
    x0, y0 = center
    return np.stack([x0 + RING_RADIUS_M * np.cos(angles), y0 + RING_RADIUS_M * np.sin(angles)], 1)


def _crowded_round_one_image(n: int) -> np.ndarray:
    ring = _ring(n // 2, RING_CENTER)
    stacked = np.tile([[-RING_CENTER[0], RING_CENTER[1]]], (n - n // 2, 1))
    return np.concatenate([ring, stacked])


def test_neighbour_caps_are_exported() -> None:
    assert geo.MAX_NEIGHBOUR_STEPS == 1_000_000_000_000
    assert geo.NEIGHBOUR_BASE_STEPS == 2**28
    assert geo.NEIGHBOUR_QUERY_FACTOR == 64
    assert geo.NEIGHBOUR_SHARE_DIVISOR == 8


@pytest.mark.parametrize(
    "measure", [lambda pts: mirror_gaps(pts, 0.0), form_metrics], ids=["mirror_gaps", "metrics"]
)
def test_measures_refuse_points_crowded_round_one_image(measure: object) -> None:
    assert callable(measure)
    with pytest.raises(GeometryError, match="nearest neighbours") as refused:
        measure(_crowded_round_one_image(CROWDED_POINTS))
    assert refused.value.code.value == "GEOMETRY"
    assert "fewer points" in refused.value.hint
    assert refused.value.context["points"] == CROWDED_POINTS


def test_ordinary_layouts_pass_the_neighbour_allowance() -> None:
    ring = _ring(RING_POINTS, (0.0, 0.0))
    assert form_metrics(ring).symmetry_error < RING_RADIUS_M
    turns = np.arange(SPIRAL_POINTS) / SPIRAL_POINTS * SPIRAL_TURNS * 2 * math.pi
    spiral = np.stack([(1 + turns) * np.cos(turns), (1 + turns) * np.sin(turns)], 1)
    assert form_metrics(spiral).length > 0
    scatter = np.random.default_rng(SEED).uniform(0.0, 100.0, (SCATTER_POINTS, 2))
    assert len(interval(scatter, ordered=False).gaps) == SCATTER_POINTS
