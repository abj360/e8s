#!/usr/bin/env python3

"""
test_regions_core.py --- tests the region validity, area and point location the compiled core
computes

Contains:
    test_regression_invalid_region_is_refused_without_shapely: refuses a bow-tie Region and
        region() with v0.4.0's errors while Shapely's validity check is unavailable
    test_regression_region_rejects_nan_with_schema_error: refuses a NaN outline coordinate with
        SchemaError, where v0.4.0 raised GeometryError
    test_region_keeps_infinite_coordinates_as_geometry_error: refuses an infinite coordinate
        with v0.4.0's GeometryError and message
    test_regression_region_decides_overflowing_orientations_exactly: accepts and refuses
        outlines past 1e154 m, or 32 orders of magnitude wide, by their exact geometry, where
        v0.4.0's rounded orientations did not, and names the defect when GEOS finds none
    test_regression_millimetre_zero_area_triangle_is_refused: refuses a triangle whose
        determinant is exactly 0 at millimetre coordinates, which v0.4.0's rounded orientation
        accepted
    test_regression_millimetre_point_exactly_on_an_edge_is_covered: puts a point exactly on an
        edge on the boundary, which GEOS covers called outside
    test_regression_refused_overflowing_outline_raises_no_runtime_warning: refuses an outline
        past 1e154 m with GeometryError alone, where v0.4.0's GEOS also warned
    test_regression_region_core_refuses_rings_of_another_shape: refuses arrays whose shape is
        not (N, 2), and objects that are not sequences of points, with SchemaError
    test_polygon_defect_names_each_rule_as_geos: names every defect class as GEOS does
    test_regression_holes_of_one_or_two_points_keep_shapely_message: refuses a hole of one or
        two points with the message Shapely's ring constructor gave
    test_locate_points_puts_edges_vertices_and_holes_as_geos: puts vertices and edges on the
        boundary and hole interiors outside, as GEOS covers and contains do
    test_regression_points_beyond_a_tiny_rings_box_are_not_on_its_edge: puts points beyond the
        box of a ring whose orientation products underflow (sides near 1e-300 m) off its
        boundary, as GEOS covers does, where every edge read them as collinear
    test_area_matches_shapely: measures polygons with holes and signed rings as Shapely does
    test_region_validity_comes_from_the_core: serves region()'s check and its step cap from the
        core
    test_regression_region_holds_17000_holes: accepts 17,000 small holes, as v0.4.0 did, where
        checking every pair of holes passed the step cap
    test_regression_region_holds_30000_holes_in_one_column: accepts 30,000 small holes in one
        column, as v0.4.0 did, where sweeping them kept every hole open
    test_regression_region_model_refuses_past_the_step_cap_with_geometry_error: refuses 6,000
        concentric C-shaped holes with the step cap's GeometryError, which v0.4.0 accepted
    test_regression_validity_refuses_past_its_step_cap_with_geometry_error: refuses a random
        star of 80,000 spikes, which GEOS checked in about 7 s, naming the cap
"""

import math
import warnings
from collections.abc import Callable, Sequence
from fractions import Fraction

import numpy as np
import pytest
import shapely
import shapely.validation

from e8s._core import geo
from e8s.core.errors import GeometryError, SchemaError
from e8s.core.types import Region
from e8s.geo import regions
from e8s.geo.regions import region

BOW_TIE = ((0.0, 0.0), (2.0, 2.0), (2.0, 0.0), (0.0, 2.0))
SQUARE = ((0.0, 0.0), (4.0, 0.0), (4.0, 4.0), (0.0, 4.0))
HOLE = ((1.0, 1.0), (2.0, 1.0), (2.0, 2.0), (1.0, 2.0))
REGION_MESSAGE = "a region must be a simple ring: no self-crossing, holes inside"
LINEARRING_MESSAGE = "A linearring requires at least 4 coordinates."
CAPPED_SPIKES = 80_000
MANY_HOLES = 17_000
COLUMN_HOLES = 30_000
CONCENTRIC_HOLES = 6_000
ZERO_AREA_TRIANGLE = ((40.129, 32.756), (-23.677, -43.527), (24.1775, 13.68525))
QUADRILATERAL = ((-3.909, 2.57), (-0.965, -2.457), (-0.282, -2.171), (1.436, -3.347))
ON_EDGE = (0.09975, -1.86775)
CAPPED_SEED = 7
OVERFLOWING_TRIANGLE = ((4e300, 3e300), (2e300, 1e300), (0.0, 0.0))
WIDE_SPIKE = ((1.0, 4e150), (4e150, 1.0), (2e150, 2e150), (1e150, 1e150))
OVERFLOWING_CROSSING = ((1e300, 2e300), (1.0, 1e300), (4e300, 1e300), (3e300, 1.0))
TINY_TRIANGLE = ((1e-300, 1e-300), (2e-300, 0.0), (3e-300, 2e-300))
TINY_RING_POINTS = 64
TINY_RING = tuple(
    (
        2e-300 + 1e-300 * math.cos(i * math.tau / TINY_RING_POINTS),
        2e-300 + 1e-300 * math.sin(i * math.tau / TINY_RING_POINTS),
    )
    for i in range(TINY_RING_POINTS)
)
UNIT_SQUARE = ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))
TINY_HOLE = ((5e-300, 5e-300), (6e-300, 4e-300), (7e-300, 6e-300))

type Ring = Sequence[tuple[float, float]]
type Polygon = tuple[Ring, list[Ring]]


def test_regression_invalid_region_is_refused_without_shapely(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unavailable(*_: object, **__: object) -> bool:
        raise AssertionError("shapely validity was called")

    monkeypatch.setattr(shapely, "is_valid", unavailable)
    monkeypatch.setattr(shapely.Polygon, "is_valid", property(unavailable))
    with pytest.raises(SchemaError) as refused:
        Region(exterior=BOW_TIE)
    assert refused.value.code.value == "SCHEMA"
    assert REGION_MESSAGE in str(refused.value)
    assert Region(exterior=SQUARE, holes=(HOLE,)).holes == (HOLE,)
    assert region(SQUARE).area == 16.0
    with pytest.raises(GeometryError, match=r"^GEOMETRY: Self-intersection\[1 1\]"):
        region(BOW_TIE)


def test_regression_region_rejects_nan_with_schema_error() -> None:
    with pytest.raises(SchemaError, match="nan"):
        region([(0.0, 0.0), (math.nan, 0.0), (1.0, 1.0)])


def test_region_keeps_infinite_coordinates_as_geometry_error() -> None:
    with pytest.raises(GeometryError, match=r"Invalid Coordinate\[inf 0\]"):
        region([(0.0, 0.0), (math.inf, 0.0), (1.0, 1.0)])


def test_regression_region_decides_overflowing_orientations_exactly() -> None:
    for valid in (OVERFLOWING_TRIANGLE, WIDE_SPIKE):
        assert not shapely.Polygon(valid).is_valid
        assert region(valid).exterior.coords[0] == valid[0]
    assert shapely.Polygon(OVERFLOWING_CROSSING).is_valid
    with pytest.raises(GeometryError, match=r"^GEOMETRY: Self-intersection \(hint"):
        region(OVERFLOWING_CROSSING)


def _exact_turn(a: Sequence[float], b: Sequence[float], c: Sequence[float]) -> Fraction:
    (ax, ay), (bx, by), (cx, cy) = ([Fraction(v) for v in p] for p in (a, b, c))
    return (ax - cx) * (by - cy) - (ay - cy) * (bx - cx)


def test_regression_millimetre_zero_area_triangle_is_refused() -> None:
    assert _exact_turn(*ZERO_AREA_TRIANGLE) == 0
    assert shapely.Polygon(ZERO_AREA_TRIANGLE).is_valid
    assert geo.polygon_defect(ZERO_AREA_TRIANGLE) == "Self-intersection"
    with pytest.raises(GeometryError, match=r"^GEOMETRY: Self-intersection \(hint"):
        region(np.asarray(ZERO_AREA_TRIANGLE))
    with pytest.raises(SchemaError, match=REGION_MESSAGE):
        Region(exterior=ZERO_AREA_TRIANGLE)


def test_regression_millimetre_point_exactly_on_an_edge_is_covered() -> None:
    assert _exact_turn(QUADRILATERAL[3], QUADRILATERAL[0], ON_EDGE) == 0
    assert not shapely.Polygon(QUADRILATERAL).covers(shapely.Point(ON_EDGE))
    assert geo.locate_points(QUADRILATERAL, [], [ON_EDGE]).tolist() == [0]


def test_regression_refused_overflowing_outline_raises_no_runtime_warning() -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(GeometryError, match="Self-intersection"):
            region(np.asarray(OVERFLOWING_CROSSING))
    assert [str(warning.message) for warning in caught] == []


def _loose(function: Callable[..., object]) -> Callable[..., object]:
    """Returns `function` typed to take anything, so a test can pass it what it refuses."""
    return function


def test_regression_region_core_refuses_rings_of_another_shape() -> None:
    refused: tuple[object, ...] = (np.zeros((2, 3, 2)), np.float64(1.0), np.zeros((4, 3)), 5)
    for ring in refused:
        for call in (geo.polygon_defect, geo.polygon_area, geo.ring_signed_area):
            with pytest.raises(SchemaError):
                _loose(call)(ring)
        with pytest.raises(SchemaError):
            _loose(geo.locate_points)(SQUARE, [], ring)
    assert geo.polygon_defect(np.zeros((0, 2))) is None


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


def test_regression_holes_of_one_or_two_points_keep_shapely_message() -> None:
    for hole in (((1.0, 1.0),), ((1.0, 1.0), (2.0, 2.0))):
        with pytest.raises(SchemaError, match=LINEARRING_MESSAGE):
            Region(exterior=SQUARE, holes=(hole,))
    assert Region(exterior=SQUARE, holes=((),)).holes == ((),)
    with pytest.raises(SchemaError, match=REGION_MESSAGE):
        Region(exterior=SQUARE, holes=(((1.0, 1.0), (2.0, 2.0), (1.0, 1.0)),))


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


def test_regression_points_beyond_a_tiny_rings_box_are_not_on_its_edge() -> None:
    hole_left = [(1e-300, 4.5e-300), (1e-300, 5e-300)]
    for shell, holes, points, expected in (
        (TINY_TRIANGLE, [], [(0.0, 0.0)], [-1]),
        (TINY_RING, [], [(0.0, 2.05e-300), (-1.0, 1.5e-300)], [-1, -1]),
        (UNIT_SQUARE, [TINY_HOLE], hole_left, [1, 1]),
    ):
        found = geo.locate_points(shell, holes, points).tolist()
        polygon = shapely.Polygon(shell, holes)
        targets = shapely.points(np.asarray(points))
        covered = shapely.covers(polygon, targets).astype(int)
        contained = shapely.contains(polygon, targets).astype(int)
        assert found == (covered + contained - 1).tolist() == expected


def test_area_matches_shapely() -> None:
    star = [(math.cos(i * 2.4) * (1 + i % 3), math.sin(i * 2.4) * (1 + i % 3)) for i in range(9)]
    for shell, holes in ((SQUARE, [HOLE]), (star, []), (SQUARE[::-1], [HOLE[::-1]])):
        assert geo.polygon_area(shell, holes) == shapely.Polygon(shell, holes).area
    assert geo.ring_signed_area(SQUARE) == 16.0
    assert geo.ring_signed_area(SQUARE[::-1]) == -16.0


def test_region_validity_comes_from_the_core() -> None:
    assert geo.MAX_VALIDITY_STEPS == 2**28
    assert vars(regions)["polygon_defect"] is geo.polygon_defect


def test_regression_region_holds_17000_holes() -> None:
    side = math.isqrt(MANY_HOLES) + 1
    holes = []
    for i in range(MANY_HOLES):
        x, y = (i % side) * 2.0 + 1.0, (i // side) * 2.0 + 1.0
        holes.append(((x, y), (x + 0.5, y), (x + 0.5, y + 0.5)))
    edge = side * 2.0 + 1.0
    shell = ((0.0, 0.0), (edge, 0.0), (edge, edge), (0.0, edge))
    assert len(Region(exterior=shell, holes=tuple(holes)).holes) == MANY_HOLES


def test_regression_region_holds_30000_holes_in_one_column() -> None:
    holes = tuple(
        ((1.0, y), (1.5, y), (1.5, y + 0.5)) for y in (j * 2.0 + 1.0 for j in range(COLUMN_HOLES))
    )
    top = COLUMN_HOLES * 2.0 + 1.0
    shell = ((0.0, 0.0), (3.0, 0.0), (3.0, top), (0.0, top))
    assert len(Region(exterior=shell, holes=holes).holes) == COLUMN_HOLES


@pytest.mark.slow
def test_regression_region_model_refuses_past_the_step_cap_with_geometry_error() -> None:
    holes = []
    for k in range(CONCENTRIC_HOLES):
        a, b = 1.0 + 1.5 * k, 0.5
        lower = ((-a, -a), (a, -a), (a, -a + b), (-a + b, -a + b))
        upper = ((-a + b, a - b), (a, a - b), (a, a), (-a, a))
        holes.append((*lower, *upper))
    edge = max(x for hole in holes for x, _ in hole) + 1.0
    shell = ((-edge, -edge), (edge, -edge), (edge, edge), (-edge, edge))
    with pytest.raises(GeometryError, match="steps") as refused:
        Region(exterior=shell, holes=tuple(holes))
    assert refused.value.context == {"cap": geo.MAX_VALIDITY_STEPS}


@pytest.mark.slow
def test_regression_validity_refuses_past_its_step_cap_with_geometry_error() -> None:
    rng = np.random.default_rng(CAPPED_SEED)
    angles = np.sort(rng.uniform(0.0, 2 * math.pi, CAPPED_SPIKES))
    radii = rng.uniform(1.0, 6.0, CAPPED_SPIKES)
    star = np.column_stack((radii * np.cos(angles), radii * np.sin(angles)))
    with pytest.raises(GeometryError, match="steps") as refused:
        region(star)
    assert refused.value.context == {"cap": geo.MAX_VALIDITY_STEPS}
