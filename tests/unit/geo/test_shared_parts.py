#!/usr/bin/env python3

"""
test_shared_parts.py --- tests point maps and transforms of joins that reuse one part

Contains:
    test_regression_snap_counts_each_occurrence_of_a_shared_part: a join of one ring twice
        snaps and counts the ring twice, as v0.4.0 did
    test_regression_point_maps_run_once_per_use_of_a_shared_part: a point map runs once per use
        of a part, in depth-first order, through a join and a diamond of shared joins
    test_transform_curve_maps_a_shared_part_as_each_use_would: a diamond maps to the same fields
        as the same curve built without sharing
    test_regression_shared_joins_past_the_mapping_cap_are_refused: a diamond of 63 shared levels
        is refused before any point is mapped, instead of 2**64 rebuilds
    test_regression_many_distinct_parts_map_without_a_cap: a join of 100,001 distinct segments
        snaps and expands, as in v0.4.0; only rebuilds that sharing adds are capped
    test_regression_sharing_just_past_the_cap_is_refused: a join that rebuilds one part
        MAX_SHARED_REBUILDS + 1 times more than it holds is refused, one fewer maps
    test_regression_a_chain_past_the_depth_cap_is_refused_while_mapped: a 200-level chain built
        with model_construct raises GeometryError, never a crash
"""

import numpy as np
import pytest

from e8s.core.errors import GeometryError
from e8s.core.types import Points
from e8s.geo import affine, snapping
from e8s.geo.curves import AnyCurve, CompositeCurve, Polyline, Segment
from e8s.geo.transform_base import MAX_SHARED_REBUILDS, map_curve

RING = Polyline(points=((0.26, 0.0), (1.0, 0.26), (0.0, 1.0)), closed=True)
FLAT_PARTS = 100_001
DIAMOND_STEPS = 3
DEEP_DIAMOND_STEPS = 63
CHAIN_LEVELS = 200


def _join(*parts: AnyCurve) -> CompositeCurve:
    return CompositeCurve.model_construct(parts=parts, closed=True, kind="composite")


def diamond(steps: int) -> CompositeCurve:
    """Builds `steps` levels of joins whose two parts share the level below, without checks."""
    root = _join(RING)
    for _ in range(steps):
        root = _join(_join(root), root)
    return root


def _unshared(curve: AnyCurve) -> AnyCurve:
    if isinstance(curve, CompositeCurve):
        return CompositeCurve(parts=tuple(_unshared(part) for part in curve.parts))
    return curve.model_copy()


def test_regression_snap_counts_each_occurrence_of_a_shared_part() -> None:
    """Counts the ring once per use; the core counted the shared ring once."""
    _, report = snapping.snap(CompositeCurve(parts=(RING, RING)), 0.5)
    assert report.moved == 4


def test_regression_point_maps_run_once_per_use_of_a_shared_part() -> None:
    """Runs a stateful map per use of a part, in v0.4.0's depth-first order."""
    calls: list[int] = []

    def shift(points: Points) -> Points:
        calls.append(len(points))
        moved: Points = points + 1.0
        return moved

    mapped = map_curve(CompositeCurve(parts=(RING, Segment(a=(0.26, 0.0), b=(2.0, 0.0)))), shift)
    assert calls == [3, 2]
    assert isinstance(mapped, CompositeCurve)
    calls.clear()
    mapped = map_curve(CompositeCurve(parts=(RING, RING)), shift)
    assert calls == [3, 3]
    assert isinstance(mapped, CompositeCurve)
    assert [part.model_dump() for part in mapped.parts] == [map_curve(RING, shift).model_dump()] * 2
    calls.clear()
    map_curve(diamond(DIAMOND_STEPS), shift)
    assert calls == [3] * 2**DIAMOND_STEPS


def test_transform_curve_maps_a_shared_part_as_each_use_would() -> None:
    """Maps a shared part once; the result equals the map of the curve built without sharing."""
    matrix = affine.rotation_matrix(30.0, (1.0, 2.0))
    shared = affine.transform_curve(diamond(DIAMOND_STEPS), matrix)
    plain = affine.transform_curve(_unshared(diamond(DIAMOND_STEPS)), matrix)
    assert shared.model_dump() == plain.model_dump()


def test_regression_shared_joins_past_the_mapping_cap_are_refused() -> None:
    """Refuses 2**64 uses before mapping a point; v0.4.0 would rebuild every one of them."""
    calls: list[int] = []

    def count(points: Points) -> Points:
        calls.append(len(points))
        return points

    with pytest.raises(GeometryError) as caught:
        map_curve(diamond(DEEP_DIAMOND_STEPS), count)
    assert caught.value.context["cap"] == MAX_SHARED_REBUILDS
    assert calls == []


def test_regression_a_chain_past_the_depth_cap_is_refused_while_mapped() -> None:
    """Refuses a 200-level chain with GeometryError when the mapped joins are built."""
    curve: AnyCurve = Segment(a=(0.0, 0.0), b=(1.0, 0.0))
    for _ in range(CHAIN_LEVELS):
        curve = CompositeCurve.model_construct(parts=(curve,), closed=False, kind="composite")
    with pytest.raises(GeometryError, match="nest"):
        map_curve(curve, lambda points: points + np.array([1.0, 0.0]))


def _segments(count: int) -> CompositeCurve:
    parts = tuple(Segment(a=(i * 0.01, 0.0), b=((i + 1) * 0.01, 0.0)) for i in range(count))
    return CompositeCurve.model_construct(parts=parts, closed=False, kind="composite")


def test_regression_many_distinct_parts_map_without_a_cap() -> None:
    """Maps 100,001 distinct parts; the first cap counted every curve and refused them."""
    curve = _segments(FLAT_PARTS)
    snapped, report = snapping.snap(curve, 0.5)
    assert isinstance(snapped, CompositeCurve)
    assert len(snapped.parts) == FLAT_PARTS
    assert report.moved > 0
    grown = map_curve(curve, lambda points: points + 1.0)
    assert isinstance(grown, CompositeCurve)
    assert len(grown.parts) == FLAT_PARTS


def _repeated(uses: int) -> CompositeCurve:
    return CompositeCurve.model_construct(parts=(RING,) * uses, closed=True, kind="composite")


def test_regression_sharing_just_past_the_cap_is_refused() -> None:
    """Counts only the rebuilds that sharing adds: the cap passes, one more is refused."""
    calls: list[int] = []

    def count(points: Points) -> Points:
        calls.append(len(points))
        return points

    map_curve(_repeated(MAX_SHARED_REBUILDS + 1), count)
    assert len(calls) == MAX_SHARED_REBUILDS + 1
    calls.clear()
    with pytest.raises(GeometryError, match="sharing") as caught:
        map_curve(_repeated(MAX_SHARED_REBUILDS + 2), count)
    assert caught.value.context["extra"] == MAX_SHARED_REBUILDS + 1
    assert calls == []
