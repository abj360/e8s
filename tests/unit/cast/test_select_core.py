#!/usr/bin/env python3

"""
test_select_core.py --- tests of the compiled selection core: hostile input, caches and picks

Contains:
    test_regression_deep_nesting_raises_schema_error_not_a_panic: nesting 100,000 deep raises
        the depth cap's SchemaError from every entry that parses, never a panic
    test_select_converts_each_source_once: a show, set or cast converts once however often
        it is selected from, and an equal but distinct source converts again
    test_spatial_picks_read_each_set_once: near and in_region read a set's points once
    test_near_picks_as_math_dist_and_le_pick: near keeps the spots math.dist(...) <= radius
        keeps, at radii exactly on a distance, for every kind of point and radius
    test_near_raises_the_errors_math_dist_raises: a bad point raises math.dist's own error
    test_in_region_picks_as_shapely_covers_picks: in_region keeps the spots shapely.covers
        keeps, on vertices, edges, holes and multipolygons
    test_regression_spots_leaving_and_returning_keep_dict_order: a long run of removals and
        additions keeps the order a Python dict keeps
"""

import math
from fractions import Fraction

import numpy as np
import pytest
import shapely

from e8s._core import cast as core_cast
from e8s.cast.select import (
    in_region,
    is_label_dependent,
    near,
    normalize_v1_selector,
    parse_selector,
    select,
)
from e8s.choreo.models import Placement, Set
from e8s.core.error_codes import ErrorCode
from e8s.core.errors import SchemaError
from e8s.core.ids import SetId, SpotId
from e8s.core.util import seeded_rng
from tests.fixtures.shows import two_set_show

DEEP = 100_000
SEED = 20261206
SPOTS = 60
DEPTH_MESSAGE = "nesting depth would need 65, over the cap of 64"


def _picked_by_math_dist(set_: Set, point: object, radius: object) -> tuple[str, ...]:
    return tuple(
        p.entity
        for p in set_.placements
        if p.on_field and math.dist(p.point, point) <= radius  # type: ignore[arg-type, operator]
    )


def _distance(a: tuple[float, float], b: object) -> float:
    return math.dist(a, b)  # type: ignore[arg-type]


def _seeded_set() -> Set:
    rng = seeded_rng(SEED)
    coordinates = rng.integers(-8, 9, size=(SPOTS, 2)) / 2.0
    placements = tuple(
        Placement(entity=SpotId(f"S{i}"), x=float(x), y=float(y), on_field=i % 7 != 3)
        for i, (x, y) in enumerate(coordinates)
    )
    return Set(id=SetId("1"), counts=0, placements=placements)


def test_regression_deep_nesting_raises_schema_error_not_a_panic() -> None:
    deep = "(" * DEEP + "T1" + ")" * DEEP
    calls = (
        lambda: select(two_set_show(), deep),
        lambda: parse_selector(deep),
        lambda: normalize_v1_selector(deep),
    )
    for call in calls:
        with pytest.raises(SchemaError) as raised:
            call()
        assert raised.value.code == ErrorCode.SCHEMA
        assert raised.value.message == DEPTH_MESSAGE
    assert is_label_dependent(deep)


def test_select_converts_each_source_once() -> None:
    show = two_set_show()
    sources = (show, show.set("1"), show.cast)
    before = core_cast._cache_stats()["universe"]
    for source in sources:
        for _ in range(3):
            assert select(source, "T1 + T2").ids == ("T1", "T2")
    after = core_cast._cache_stats()["universe"]
    assert after["misses"] - before["misses"] == len(sources)
    assert after["hits"] - before["hits"] == 2 * len(sources)
    select(show.model_copy(), "all")
    assert core_cast._cache_stats()["universe"]["misses"] - after["misses"] == 1


def test_spatial_picks_read_each_set_once() -> None:
    set_ = _seeded_set()
    before = core_cast._cache_stats()["placed"]
    near(set_, (0.0, 0.0), 1.0)
    near(set_, (1.0, 0.0), 2.0)
    in_region(set_, [(0, 0), (1, 0), (1, 1)])
    after = core_cast._cache_stats()["placed"]
    assert after["misses"] - before["misses"] == 1
    assert after["hits"] - before["hits"] == 2


@pytest.mark.parametrize(
    "point",
    [(0.0, 0.0), [0.5, -1.0], (1, 2), np.array([0.25, 0.5]), (math.inf, 0.0), (math.nan, 0.0)],
)
def test_near_picks_as_math_dist_and_le_pick(point: object) -> None:
    set_ = _seeded_set()
    distances = sorted({_distance(p.point, point) for p in set_.placements})
    radii: list[object] = [*distances[:12], 0.0, 2, 3, Fraction(5, 2), np.float64(1.5)]
    radii += [math.nan, math.inf, 2**60, True]
    for radius in radii:
        picked = near(set_, point, radius)  # type: ignore[arg-type]
        assert picked.ids == _picked_by_math_dist(set_, point, radius)


@pytest.mark.parametrize(
    ("point", "error"),
    [
        ((0.0, 0.0, 0.0), ValueError),
        (("a", 0.0), TypeError),
        (5, TypeError),
        ((10**400, 0), OverflowError),
    ],
)
def test_near_raises_the_errors_math_dist_raises(point: object, error: type[Exception]) -> None:
    set_ = _seeded_set()
    with pytest.raises(error) as expected:
        _picked_by_math_dist(set_, point, 1.0)
    with pytest.raises(error) as raised:
        near(set_, point, 1.0)  # type: ignore[arg-type]
    assert str(raised.value) == str(expected.value)


def test_in_region_picks_as_shapely_covers_picks() -> None:
    set_ = _seeded_set()
    square = shapely.Polygon(
        [(-2, -2), (2, -2), (2, 2), (-2, 2)], holes=[[(-1, -1), (1, -1), (1, 1), (-1, 1)]]
    )
    areas = (
        square,
        shapely.Polygon([(0, 0), (3, 0), (0, 3)]),
        shapely.MultiPolygon([square, shapely.Polygon([(2.5, 2.5), (4, 2.5), (4, 4)])]),
        shapely.Polygon(),
    )
    placed = [p for p in set_.placements if p.on_field]
    for area in areas:
        points = shapely.points([p.point for p in placed])
        covered = np.asarray(shapely.covers(area, points), dtype=bool).tolist()
        expected = tuple(p.entity for p, hit in zip(placed, covered, strict=True) if hit)
        assert in_region(set_, area).ids == expected


def test_regression_spots_leaving_and_returning_keep_dict_order() -> None:
    show = two_set_show()
    expr = " + ".join(["all - T2 - T3 + T3"] * 2_000) + " + T2"
    words = expr.split()
    expected: dict[str, None] = dict.fromkeys(show.cast.ids())
    for operator, word in zip(words[1::2], words[2::2], strict=True):
        ids: tuple[str, ...] = show.cast.ids() if word == "all" else (word,)
        if operator == "+":
            expected.update(dict.fromkeys(ids))
            continue
        for spot_id in ids:
            expected.pop(spot_id, None)
    assert select(show, expr).ids == tuple(expected)
