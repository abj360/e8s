#!/usr/bin/env python3

"""
test_regions_core.py --- tests the region validity, area and point location the compiled core
computes

Contains:
    test_polygon_defect_names_each_rule_as_geos: names every defect class as GEOS does
    test_locate_points_puts_edges_vertices_and_holes_as_geos: puts vertices and edges on the
        boundary and hole interiors outside, as GEOS covers and contains do
    test_area_matches_shapely: measures polygons with holes and signed rings as Shapely does
"""

import math
from collections.abc import Sequence

import numpy as np
import shapely
import shapely.validation

from e8s._core import geo

BOW_TIE = ((0.0, 0.0), (2.0, 2.0), (2.0, 0.0), (0.0, 2.0))
SQUARE = ((0.0, 0.0), (4.0, 0.0), (4.0, 4.0), (0.0, 4.0))
HOLE = ((1.0, 1.0), (2.0, 1.0), (2.0, 2.0), (1.0, 2.0))

type Ring = Sequence[tuple[float, float]]
type Polygon = tuple[Ring, list[Ring]]


def test_polygon_defect_names_each_rule_as_geos() -> None:
    cases: dict[str | None, Polygon] = {
        None: (SQUARE, [HOLE]),
        "Self-intersection": (BOW_TIE, []),
        "Ring Self-intersection": ([(0, 0), (4, 0), (4, 4), (2, 0), (0, 4)], []),
        "Too few points in geometry component": ([(0, 0), (1, 1), (1, 1)], []),
        "Hole lies outside shell": (SQUARE, [[(5, 5), (6, 5), (6, 6)]]),
        "Holes are nested": (SQUARE, [[(0.5, 0.5), (3.5, 0.5), (3.5, 3.5), (0.5, 3.5)], HOLE]),
        "Interior is disconnected": (SQUARE, [[(0, 2), (2, 0), (2, 2)]]),
        "Invalid Coordinate": ([(0, 0), (math.inf, 0), (1, 1)], []),
    }
    for defect, (shell, holes) in cases.items():
        assert geo.polygon_defect(shell, holes) == defect
        reason = shapely.validation.explain_validity(shapely.Polygon(shell, holes))
        assert reason.startswith(defect or "Valid Geometry")


def test_locate_points_puts_edges_vertices_and_holes_as_geos() -> None:
    points = np.array(
        [[0.5, 0.5], [4.0, 2.0], [4.0, 4.0], [1.5, 1.5], [2.0, 1.5], [5.0, 5.0], [-1e-300, 2.0]]
    )
    found = geo.locate_points(SQUARE, [HOLE], points)
    polygon = shapely.Polygon(SQUARE, [HOLE])
    targets = shapely.points(points)
    expected = shapely.covers(polygon, targets).astype(int) + shapely.contains(
        polygon, targets
    ).astype(int)
    assert found.tolist() == (expected - 1).tolist() == [1, 0, 0, -1, 0, -1, -1]


def test_area_matches_shapely() -> None:
    star = [(math.cos(i * 2.4) * (1 + i % 3), math.sin(i * 2.4) * (1 + i % 3)) for i in range(9)]
    for shell, holes in ((SQUARE, [HOLE]), (star, []), (SQUARE[::-1], [HOLE[::-1]])):
        assert geo.polygon_area(shell, holes) == shapely.Polygon(shell, holes).area
    assert geo.ring_signed_area(SQUARE) == 16.0
    assert geo.ring_signed_area(SQUARE[::-1]) == -16.0
