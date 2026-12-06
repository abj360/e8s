"""
spacing.py --- places spots evenly along curves, inside areas, in blocks, rings and scatters

The compiled core computes the arc lengths, lattices, blocks, rings, Bridson samples and picks,
with the same seeds and draw order as numpy's generator. This module checks the caller's numbers
and words their errors, measures curves through the Curve protocol, keeps the exact integer
arithmetic of apportion, and asks Shapely for what stays on GEOS: an area's centroid, its
representative points, its margin and the fit tolerance a fill grows it by.

Contains:
    apportion(): shares n spots across curves by length, above per-curve minimums
    space_along(): spaces n spots evenly by arc length
    space_by_interval(): spaces spots at a fixed interval
    space_proportional(): shares n spots across curves at one interval
    space_with_gaps(): spaces spots evenly with extra room after chosen spots
    fill(): fills an area with a grid, offset or hex lattice
    block(): builds a rectangular block, front row first
    ranks_and_files(): indexes block points by row and column
    concentric(): spaces spots around concentric rings
    scatter(): scatters spots organically with a minimum gap (Bridson Poisson disk)
    distribute_on_points(): picks well-spread spots from candidates
"""

import math
import operator
import sys
from collections.abc import Sequence
from numbers import Integral
from typing import Literal, SupportsIndex

import numpy as np
import shapely
import shapely.affinity
from shapely.errors import GEOSException

from e8s._core.geo import BRIDSON_ATTEMPTS as BRIDSON_ATTEMPTS
from e8s._core.geo import FIT_EPS as FIT_EPS
from e8s._core.geo import HEX_ROW_FACTOR as HEX_ROW_FACTOR
from e8s._core.geo import (
    along_stations,
    block_points,
    bridson_samples,
    farthest_points,
    fill_points,
    gap_stations,
    interval_stations,
    nearest_points,
    random_points,
    require_lattice_size,
    require_sample_bound,
    ring_points,
)
from e8s.core.caps import MAX_POINTS, require_size
from e8s.core.error_codes import ErrorCode
from e8s.core.errors import SpacingError, bounded_repr
from e8s.core.types import Degrees, Meters, Point, Points
from e8s.core.util import as_points, seeded_rng
from e8s.geo.checks import pick, require_finite_as
from e8s.geo.curve_base import Curve
from e8s.geo.regions import Area

INTERVAL_ALIGN_SHARE = {"start": 0.0, "end": 1.0, "center": 0.5}
BLOCK_ANCHORS = {
    "center": ("center", "center"),
    "front-left": ("front", "left"),
    "front-center": ("front", "center"),
    "front-right": ("front", "right"),
    "back-left": ("back", "left"),
    "back-center": ("back", "center"),
    "back-right": ("back", "right"),
}
BLOCK_DEPTH_SHARE = {"front": 0.0, "center": 0.5, "back": 1.0}
BLOCK_WIDTH_SHARE = {"left": 0.0, "center": 0.5, "right": 1.0}

type FillPattern = Literal["grid", "offset", "hex"]
type BlockAnchor = Literal[
    "center", "front-left", "front-center", "front-right", "back-left", "back-center", "back-right"
]


def _require_count(n: int) -> None:
    if n < 1:
        raise SpacingError("need at least 1 spot", hint="pass n >= 1", context={"n": n})


def space_along(
    curve: Curve, n: int, start: Meters = 0.0, end: Meters | None = None, *, endpoints: bool = True
) -> Points:
    """Spaces n spots evenly by arc length between `start` and `end`.

    `end` defaults to the curve's length, and on a closed curve to one full loop past `start`,
    whose spots wrap around the loop. With `endpoints=False`, spots sit at the centers of n
    equal cells. A closed curve spaced over its full length never repeats the start. A negative
    start or an end past the length of an open curve, or an end before the start, raises
    SpacingError, as do more than MAX_POINTS spots, before any spot is computed.

    >>> from e8s.geo.shapes import line
    >>> space_along(line((0, 0), (4, 0)), 3).tolist()
    [[0.0, 0.0], [2.0, 0.0], [4.0, 0.0]]
    """
    _require_count(n)
    require_size(n, MAX_POINTS, what="spots", error=SpacingError)
    length, closed = curve.length(), bool(curve.closed)
    stations = along_stations(length, closed, operator.index(n), start, end, bool(endpoints))
    return curve.point_at(stations)


def _seam_spot(curve: Curve, length: Meters, interval: Meters, max_fit: int) -> int:
    """Returns 1 when the last of `max_fit` spots would land on the first of a closed curve."""
    return int(bool(curve.closed) and max_fit - 1 >= length / interval - FIT_EPS)


def space_by_interval(
    curve: Curve,
    interval: Meters,
    start: Meters = 0.0,
    n: int | None = None,
    align: Literal["start", "end", "center"] = "start",
) -> Points:
    """Spaces spots `interval` meters apart; without n, places as many as fit.

    On a closed curve a run that would close the loop leaves out the spot on the first one. A
    negative start on an open curve raises SpacingError.

    >>> from e8s.geo.shapes import line
    >>> len(space_by_interval(line((0, 0), (9, 0)), 3.0))
    4
    """
    step = require_finite_as(SpacingError, interval, name="interval", low=0.0, low_open=True)
    first = require_finite_as(SpacingError, start, name="start")
    if first < 0 and not curve.closed:
        raise SpacingError(
            f"start {start} m is before the curve's first point",
            hint="pass start >= 0 on an open curve; only a closed curve wraps a start round it",
            context={"start": first},
        )
    length = curve.length()
    available = length - first
    if not math.isfinite(available / step):
        raise SpacingError(
            f"interval {interval} m is too small for {available:.2f} m",
            hint="use a larger interval",
            context={"interval": interval},
        )
    max_fit = math.floor(available / step + FIT_EPS) + 1
    max_fit -= _seam_spot(curve, length, step, max_fit)
    count = max_fit if n is None else n
    if count > max_fit:
        raise SpacingError(
            f"{count} spots at {interval} m do not fit in {available:.2f} m",
            hint=f"use at most {max_fit} spots or a smaller interval",
            context={"max_fit": max_fit, "requested": count},
        )
    _require_count(count)
    require_size(count, MAX_POINTS, what="spots", error=SpacingError)
    share = pick("align", align, INTERVAL_ALIGN_SHARE)
    stations = interval_stations(length, step, first, operator.index(count), share)
    return curve.point_at(stations)


def _count(value: object, name: str) -> int:
    """Reads a count as Python reads an index: ints, numpy ints, bools and 0-d integer arrays.

    A count past the largest allocation size is capped there, so the core raises MemoryError.
    """
    try:
        count = operator.index(value) if isinstance(value, SupportsIndex) else None
    except TypeError:
        count = None
    if count is None:
        raise SpacingError(
            f"{name} must be a whole number",
            hint=f"pass {name} as an int",
            context={"name": name, "value": bounded_repr(value)},
        )
    if count < 0:
        raise SpacingError(
            f"{name} must be >= 0", hint=f"pass {name} >= 0", context={"name": name, "value": count}
        )
    return min(count, sys.maxsize)


def _require_whole(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise SpacingError(
            f"{name} must be a whole number >= 0",
            hint=f"pass {name} as an int >= 0",
            context={"name": name, "value": bounded_repr(value)},
        )
    return int(value)


def _check_minimums(lengths: Sequence[float], minimums: Sequence[int] | None) -> list[int]:
    if minimums is None:
        return [1] * len(lengths)
    if len(minimums) != len(lengths):
        raise SpacingError(
            "minimums and lengths differ in size",
            hint="pass one minimum per curve",
            context={"lengths": len(lengths), "minimums": len(minimums)},
        )
    return [_require_whole(m, f"minimums[{i}]") for i, m in enumerate(minimums)]


def _integer_weights(lengths: Sequence[float]) -> list[int]:
    ratios = [
        require_finite_as(SpacingError, length, name=f"lengths[{i}]", low=0.0).as_integer_ratio()
        for i, length in enumerate(lengths)
    ]
    scale = max((den for _, den in ratios), default=1)
    weights = [num * (scale // den) for num, den in ratios]
    return weights if any(weights) else [1] * len(weights)


def _require_enough(n: int, min_n: int, curves: int) -> None:
    if n and not curves:
        raise SpacingError(
            f"{n} spots have no curve to go on",
            hint="pass at least one curve length, or n = 0",
            context={"n": n},
        )
    if n < min_n:
        raise SpacingError(
            f"{n} spots are fewer than the curves' minimum of {min_n}",
            code=ErrorCode.TOO_FEW_SPOTS,
            hint=f"use n >= {min_n}",
            context={"n": n, "min_n": min_n},
        )


def apportion(lengths: Sequence[float], n: int, minimums: Sequence[int] | None = None) -> list[int]:
    """Shares n spots across curves by length, after each curve gets its minimum.

    Curve i gets `minimums[i] + floor(q_i)` with `q_i = (n - sum(minimums)) * L_i / sum(L)`, or
    an equal share when every length is zero. Leftover spots go one each by larger fraction
    of `q_i`, then longer curve, then lower index. Exact integer arithmetic keeps the sum at n
    for any n, and with equal minimums a longer curve never gets fewer spots.

    Args:
        lengths: Curve lengths in meters, each finite and >= 0.
        n: Total spots to share.
        minimums: Spots each curve gets first; one per curve when None.

    Returns:
        counts: Spots per curve, in curve order, summing to n.

    >>> apportion([4.0, 12.0], 6)
    [2, 4]
    >>> apportion([1.0, 100.0], 6, [3, 2])
    [3, 3]
    """
    total = _require_whole(n, "n")
    weights = _integer_weights(lengths)
    floors = _check_minimums(lengths, minimums)
    min_n = sum(floors)
    _require_enough(total, min_n, len(floors))
    extra, weight_sum = total - min_n, sum(weights)
    remainders = []
    for i, weight in enumerate(weights):
        share, remainder = divmod(extra * weight, weight_sum)
        floors[i] += share
        remainders.append(remainder)
    order = sorted(range(len(weights)), key=lambda i: (-remainders[i], -weights[i], i))
    for i in order[: total - sum(floors)]:
        floors[i] += 1
    return floors


def space_proportional(curves: Sequence[Curve], n: int) -> list[Points]:
    """Shares n spots across curves in proportion to length, so intervals match.

    Counts use largest-remainder apportionment; every curve gets at least one spot, and at
    least one curve must have a length.

    >>> from e8s.geo.shapes import line
    >>> [len(p) for p in space_proportional([line((0, 0), (4, 0)), line((0, 1), (12, 1))], 6)]
    [2, 4]
    """
    lengths = [c.length() for c in curves]
    if lengths and not any(lengths):
        raise SpacingError(
            f"all {len(lengths)} curves have zero length",
            hint="give at least one curve a length > 0",
            context={"curves": len(lengths)},
        )
    counts = apportion(lengths, n)
    return [space_along(curve, k) for curve, k in zip(curves, counts, strict=True)]


def space_with_gaps(curve: Curve, n: int, gaps: Sequence[tuple[int, Meters]]) -> Points:
    """Spaces n spots evenly, adding `extra_m` after the spot at each listed index.

    A closed curve takes one more even step, from the last spot back to the first, so the last
    spot never lands on the first. A negative gap that would move the next spot back onto or
    past the one before it raises SpacingError.

    >>> from e8s.geo.shapes import line
    >>> space_with_gaps(line((0, 0), (10, 0)), 3, [(0, 2.0)])[:, 0].tolist()
    [0.0, 6.0, 10.0]
    """
    _require_count(n)
    extra = np.zeros(max(n - 1, 0))
    for index, meters in gaps:
        if not 0 <= index < n - 1:
            raise SpacingError(f"gap index {index} out of range", hint=f"use 0..{n - 2}")
        extra[index] += meters
    stations = gap_stations(curve.length(), bool(curve.closed), extra)
    return curve.point_at(stations)


def _shrink(area: Area, margin: Meters) -> Area:
    if area.is_empty:
        raise SpacingError("the area to fill is empty", hint="pass an area with positive size")
    if not margin:
        return area
    try:
        return area.buffer(-margin)
    except GEOSException as exc:
        raise SpacingError(
            "margin could not be applied to the area",
            hint="use a smaller finite margin in meters",
            context={"margin": margin},
        ) from exc


def _centroid_of(area: Area) -> Point:
    centroid = area.centroid
    if centroid.is_empty or not (math.isfinite(centroid.x) and math.isfinite(centroid.y)):
        raise SpacingError(
            "the area has no finite centroid to anchor the lattice on",
            hint="pass anchor=(x, y), or an area of ordinary size",
            context={"bounds": bounded_repr(area.bounds)},
        )
    return (centroid.x, centroid.y)


def _polygons(area: object) -> list[shapely.Polygon]:
    """Returns the non-empty polygons of an area, collections walked without recursion."""
    found: list[shapely.Polygon] = []
    pending = [area]
    while pending:
        part = pending.pop()
        if isinstance(part, shapely.Polygon):
            found.extend([] if part.is_empty else [part])
        elif isinstance(part, shapely.MultiPolygon | shapely.GeometryCollection):
            pending.extend(reversed(part.geoms))
    return found


def _rings(area: object) -> list[Points]:
    """Returns every shell and hole of an area's polygons as (N, 2) coordinates."""
    return [
        shapely.get_coordinates(ring)
        for polygon in _polygons(area)
        for ring in (polygon.exterior, *polygon.interiors)
    ]


def _pattern_name(pattern: object) -> str:
    """Names the lattice of a pattern as fill reads it: any pattern but grid and hex offsets."""
    if pattern == "hex":
        return "hex"
    return "grid" if pattern == "grid" else "offset"


def fill(
    area: Area,
    interval: Meters,
    pattern: FillPattern = "grid",
    angle_deg: Degrees = 0.0,
    anchor: Point | None = None,
    n: int | None = None,
    margin: Meters = 0.0,
    *,
    limit: int | None = None,
) -> Points:
    """Fills an area with lattice spots `interval` apart, one lattice point on `anchor`.

    With n, keeps the n spots closest to the anchor (ties broken by position order); n must
    be a whole number. With limit, raises SpacingError TOO_MANY_SPOTS as soon as more than
    `limit` spots fit, before the rest of the lattice is tested, so a caller with room for only
    a few spots never pays for a fine lattice.

    >>> from e8s.geo.regions import region
    >>> len(fill(region([(0, 0), (2, 0), (2, 2), (0, 2)]), 1.0, anchor=(0, 0)))
    9
    """
    step = require_finite_as(SpacingError, interval, name="interval", low=0.0, low_open=True)
    angle = require_finite_as(SpacingError, angle_deg, name="angle_deg")
    require_finite_as(SpacingError, margin, name="margin")
    if anchor is not None:
        require_finite_as(SpacingError, anchor[0], name="anchor.x")
        require_finite_as(SpacingError, anchor[1], name="anchor.y")
    usable = _shrink(area, margin)
    origin = anchor or _centroid_of(usable)
    local_area = shapely.affinity.rotate(usable, -angle_deg, origin=origin)
    bounds = local_area.bounds
    minx, miny, maxx, maxy = bounds
    shifted = (minx - origin[0], miny - origin[1], maxx - origin[0], maxy - origin[1])
    name = _pattern_name(pattern)
    require_lattice_size(shifted, step, name)
    room = None if limit is None else min(_require_whole(limit, "limit"), sys.maxsize)
    inside = _rings(local_area.buffer(FIT_EPS))
    pts = fill_points(inside, bounds, origin, step, name, angle, room)
    if n is None:
        return pts
    count = _count(n, "n")
    if count > len(pts):
        raise SpacingError(
            f"only {len(pts)} spots fit",
            hint="lower n or the interval",
            context={"max_fit": len(pts)},
        )
    return nearest_points(pts, origin, count)


def block(
    origin: Point,
    rows: int,
    cols: int,
    interval: Meters,
    facing: Degrees = 0.0,
    anchor: BlockAnchor = "center",
) -> Points:
    """Builds a rows x cols block, front row first, columns left to right.

    "Front" is the facing direction; left and right are as the audience sees a block
    facing 0°, and the whole frame turns with `facing`. Rows and columns are whole numbers.

    >>> block((0, 0), 1, 2, 1.0, anchor="front-left").tolist()
    [[0.0, 0.0], [1.0, 0.0]]
    """
    if rows < 1 or cols < 1:
        raise SpacingError(
            "block needs rows, cols >= 1",
            hint="fix the block",
            context={"rows": rows, "cols": cols},
        )
    row_count, col_count = _count(rows, "rows"), _count(cols, "cols")
    step = require_finite_as(SpacingError, interval, name="interval", low=0.0, low_open=True)
    turn = require_finite_as(SpacingError, facing, name="facing")
    edge, side = pick("block anchor", anchor, BLOCK_ANCHORS)
    depth, width = BLOCK_DEPTH_SHARE[edge], BLOCK_WIDTH_SHARE[side]
    return block_points(origin, row_count, col_count, step, turn, depth, width)


def ranks_and_files(points: Points, rows: int, cols: int) -> list[list[int]]:
    """Indexes points produced in block order (front row first) by row, then column.

    >>> ranks_and_files(block((0, 0), 2, 2, 1.0), 2, 2)
    [[0, 1], [2, 3]]
    """
    if len(points) != rows * cols:
        raise SpacingError(
            f"{len(points)} points do not make a {rows}x{cols} block",
            hint="pass exactly rows * cols points in block order",
        )
    return [[r * cols + c for c in range(cols)] for r in range(rows)]


def concentric(
    center: Point, radii: Sequence[Meters], counts: Sequence[int], start_deg: Degrees = 0.0
) -> list[Points]:
    """Spaces counts[i] spots evenly around the ring of radii[i], counter-clockwise.

    Counts are whole numbers.

    >>> [len(r) for r in concentric((0, 0), [1.0, 2.0], [3, 6])]
    [3, 6]
    """
    rings = []
    for i, (radius, count) in enumerate(zip(radii, counts, strict=True)):
        _require_count(count)
        spots = _count(count, f"counts[{i}]")
        rings.append(ring_points(center, radius, spots, start_deg))
    return rings


def _validated_seed(seed: int) -> int:
    """Checks a seed as seeded_rng does, so the core draws numpy's stream for it."""
    seeded_rng(seed)
    return int(seed)


def _seed_points(area: Area) -> list[Point]:
    """Returns where Bridson starts: a point inside each polygon, or the representative point."""
    parts = _polygons(area)
    starts = parts if len(parts) > 1 else [area]
    return [(point.x, point.y) for point in (part.representative_point() for part in starts)]


def scatter(area: Area, n: int, min_gap: Meters, seed: int = 0) -> Points:
    """Scatters n spots organically, every pair at least `min_gap` apart.

    Bridson's Poisson-disk sampling fills the area, then farthest-point selection keeps n.
    Each polygon of the area seeds the sampling, so every part of a split area gets spots.
    Each cell of the `min_gap / sqrt(2)` background grid holds at most one sample, so the cells
    covering the bounding box, floor(w / cell) + 1 per axis, bound the sample count; a bound
    over MAX_POINTS is rejected.

    >>> from e8s.geo.regions import region
    >>> len(scatter(region([(0, 0), (10, 0), (10, 10), (0, 10)]), 5, 1.0))
    5
    """
    _require_count(n)
    gap = require_finite_as(SpacingError, min_gap, name="min_gap", low=0.0, low_open=True)
    require_size(n, MAX_POINTS, what="spots", error=SpacingError)
    bounds = area.bounds
    require_sample_bound(bounds, gap)
    stream = _validated_seed(seed)
    candidates = bridson_samples(_rings(area), bounds, _seed_points(area), gap, stream)
    if n > len(candidates):
        raise SpacingError(
            f"only {len(candidates)} spots fit at gap {min_gap} m",
            hint="lower n or min_gap",
            context={"max_fit": len(candidates)},
        )
    return farthest_points(candidates, operator.index(n))


def distribute_on_points(
    candidates: object, n: int, method: Literal["farthest", "random"] = "farthest", seed: int = 0
) -> Points:
    """Picks n well-spread candidates: greedy farthest-point, or a seeded random draw.

    Farthest-point starts from the candidate farthest from the centroid (first index on
    ties), so the result is deterministic. n is a whole number.

    >>> distribute_on_points([(0, 0), (1, 0), (9, 0)], 2).tolist()
    [[0.0, 0.0], [9.0, 0.0]]
    """
    pts = as_points(candidates)
    _require_count(n)
    count = _count(n, "n")
    if count > len(pts):
        raise SpacingError(
            f"only {len(pts)} candidates", hint="lower n", context={"max_fit": len(pts)}
        )
    if method == "random":
        return random_points(pts, count, _validated_seed(seed))
    return farthest_points(pts, count)
