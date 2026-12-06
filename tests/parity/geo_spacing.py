#!/usr/bin/env python3

"""
geo_spacing.py --- parity cases for spacing along curves, area fills, blocks, rings, Bridson
scatter and the picks that thin it

Bridson's samples are compared sample by sample for seeds 0 to 99: every sample a seed keeps,
in the order it was kept, found by asking scatter for more spots than fit and then for exactly
as many as the error names. Counts and every keep or drop decision are identical; positions
differ only in the last bits of sin and cos (the platform's libm against the core's), at most
3.55e-15 m, far inside the 1e-9 m gate.
Fills that keep the n spots nearest the anchor turn by 0 degrees only: a turned lattice breaks
exact distance ties by last bits, which differ between BLAS kernels even in v0.4.0.

Contains:
    SHAPES: the outlines the scatter and fill cases use, with a gap each
    area_of(): builds one of SHAPES with the e8s module under test
    all_samples(): returns every sample a seeded scatter keeps, in the order it kept them
    scatter_samples_seeds_0_to_99(): records every Bridson sample of four shapes, seeds 0 to 99
    scatter_picks(): records the spots scatter and distribute_on_points pick
    fill_lattices(): records grid, offset and hex fills, turned, anchored, shrunk and limited
    space_along_curves(): records spots spaced by count, interval and gaps along open curves
    blocks_and_rings(): records blocks at every anchor and facing, and concentric rings
    space_along_timed(): spaces spots along curves many times, small and large
    fill_timed(): fills a disc, a holed square and a field
    scatter_timed(): scatters spots on a field and a disc
    farthest_timed(): thins 3,000 candidates by farthest-point selection
    SPACING_CASES: the cases above, but for scatter_samples_seeds_0_to_99, which
        cases_geo_scatter.py runs as its own area
"""

from collections.abc import Mapping
from types import ModuleType
from typing import Any

import numpy as np
from pydantic import JsonValue

from tests.parity.cases import Case, Output

SEEDS = range(100)
type Ring = tuple[tuple[float, float], ...]
SHAPES: dict[str, tuple[Ring, Ring, float]] = {
    "square": (((0, 0), (10, 0), (10, 10), (0, 10)), (), 1.0),
    "holed": (((0, 0), (12, 0), (12, 9), (0, 9)), ((3, 3), (7, 3), (7, 6), (3, 6)), 0.8),
    "ell": (((0, 0), (8, 0), (8, 2), (2, 2), (2, 9), (0, 9)), (), 0.5),
    "field": (((0, 0), (109.7, 0), (109.7, 48.8), (0, 48.8)), (), 3.0),
}
DISC_CENTRE = (3.0, 2.0)
DISC_RADIUS_M = 5.0
DISC_GAP_M = 0.7
TOO_MANY = 10**6
PICK_COUNTS = (1, 5, 12)
PICK_SEEDS = (0, 1, 7, 2**70)
GRID_SIDE = 9
FILL_INTERVALS = (1.0, 0.45)
FILL_ANGLES = (0.0, 17.0, 90.0, -30.0)
FILL_PATTERNS = ("grid", "offset", "hex")
FILL_ANCHORS = (None, (0.5, 0.25))
FILL_MARGINS = (0.0, 0.5)
NEAREST_COUNTS = (0, 1, 7, 30)
FILL_LIMIT = 10
SPOT_COUNTS = (1, 2, 7, 50)
INTERVALS = (0.7, 1.3)
ALIGNS = ("start", "center", "end")
BLOCK_ANCHORS = (
    "center",
    "front-left",
    "front-center",
    "front-right",
    "back-left",
    "back-center",
    "back-right",
)
FACINGS = (0.0, 30.0, 90.0, 225.0)
RING_RADII = (1.0, 2.5, 4.0)
RING_COUNTS = (3, 8, 17)
TIMED_REPEATS = 200
TIMED_SPOTS = 20_000
TIMED_CANDIDATES = 3_000
TIMED_PICKS = 100
TIMED_SEED = 20261206


def area_of(e8s: ModuleType, name: str) -> Any:
    """Builds one of SHAPES, or the disc, as the e8s module under test builds regions.

    Args:
        e8s: The e8s module under test.
        name: A key of SHAPES, or "disc".

    Returns:
        area: The Shapely polygon.
    """
    if name == "disc":
        return e8s.region(e8s.circle(DISC_CENTRE, DISC_RADIUS_M))
    shell, hole, _ = SHAPES[name]
    outline = e8s.region(shell)
    return type(outline)(shell, [hole]) if hole else outline


def all_samples(e8s: ModuleType, area: Any, gap: float, seed: int) -> np.ndarray:
    """Returns every sample a seeded scatter keeps, in the order it kept them.

    Args:
        e8s: The e8s module under test.
        area: The area to scatter on.
        gap: The minimum gap.
        seed: The generator seed.

    Returns:
        samples: An (N, 2) array; picking all N keeps them in sample order.
    """
    try:
        e8s.scatter(area, TOO_MANY, gap, seed)
    except e8s.SpacingError as error:
        count = int(error.context["max_fit"])
    return np.asarray(e8s.scatter(area, count, gap, seed), dtype=np.float64)


def scatter_samples_seeds_0_to_99(e8s: ModuleType) -> Mapping[str, Output]:
    """Records every Bridson sample on a square, a holed rectangle, an L and a disc.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: Per shape, every sample of seeds 0 to 99 in order, and each seed's count.
    """
    outputs: dict[str, Output] = {}
    gaps = {name: SHAPES[name][2] for name in ("square", "holed", "ell")} | {"disc": DISC_GAP_M}
    for name, gap in gaps.items():
        area = area_of(e8s, name)
        runs = [all_samples(e8s, area, gap, seed) for seed in SEEDS]
        outputs[f"pos:{name}"] = np.concatenate(runs)
        outputs[f"{name}_counts"] = [len(run) for run in runs]
    return outputs


def scatter_picks(e8s: ModuleType) -> Mapping[str, Output]:
    """Records the spots scatter picks, and those distribute_on_points picks on a tied grid.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: The picked spots of every count, seed and method.
    """
    area = area_of(e8s, "ell")
    picks = [e8s.scatter(area, n, 0.5, seed) for n in PICK_COUNTS for seed in PICK_SEEDS]
    grid = [(x, y) for x in range(GRID_SIDE) for y in range(GRID_SIDE)]
    farthest = [e8s.distribute_on_points(grid, n) for n in (1, 2, 5, 13, GRID_SIDE**2)]
    random = [
        e8s.distribute_on_points(grid, n, "random", seed)
        for n in PICK_COUNTS
        for seed in PICK_SEEDS
    ]
    return {
        "pos:scatter": np.concatenate(picks),
        "pos:farthest": np.concatenate(farthest),
        "pos:random": np.concatenate(random),
    }


def _fill_record(e8s: ModuleType, area: Any, *args: Any, **kwargs: Any) -> tuple[Any, JsonValue]:
    try:
        spots = np.asarray(e8s.fill(area, *args, **kwargs), dtype=np.float64)
    except e8s.E8sError as error:
        return np.zeros((0, 2)), {"error": type(error).__name__, "code": str(error.code.value)}
    return spots, len(spots)


def fill_lattices(e8s: ModuleType) -> Mapping[str, Output]:
    """Records fills of every pattern, turned, anchored and shrunk, with nearest-n and limits.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: Every spot kept, and each fill's count or error.
    """
    spots: list[Any] = []
    counts: list[JsonValue] = []
    for name in ("square", "holed", "ell", "disc"):
        area = area_of(e8s, name)
        for interval in FILL_INTERVALS:
            for pattern in FILL_PATTERNS:
                for angle in FILL_ANGLES:
                    for anchor in FILL_ANCHORS:
                        for margin in FILL_MARGINS:
                            kept, count = _fill_record(
                                e8s, area, interval, pattern, angle, anchor, None, margin
                            )
                            spots.append(kept)
                            counts.append(count)
        for n in NEAREST_COUNTS:
            kept, count = _fill_record(e8s, area, 1.0, "grid", 0.0, (0.5, 0.25), n)
            spots.append(kept)
            counts.append(count)
        kept, count = _fill_record(e8s, area, 0.3, limit=FILL_LIMIT)
        counts.append(count)
    return {"pos:spots": np.concatenate(spots), "counts": counts}


def _curves(e8s: ModuleType) -> list[Any]:
    return [
        e8s.line((0.0, 0.0), (10.0, 0.0)),
        e8s.arc((0.3, 0.7), 2.9, 17.0, -233.0),
        e8s.Polyline(points=[(0, 0), (3, 1), (5, -2), (9, 4), (12, 0)]),
        e8s.SplineCurve(points=((0.0, 0.0), (1.0, 2.1), (2.7, -0.3), (4.1, 1.9))),
    ]


def space_along_curves(e8s: ModuleType) -> Mapping[str, Output]:
    """Records spots spaced by count, window, interval, alignment, gaps and proportion.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: Every spot, and the number each call placed.
    """
    spots: list[Any] = []
    for curve in _curves(e8s):
        length = curve.length()
        for n in SPOT_COUNTS:
            spots.append(e8s.space_along(curve, n))
            spots.append(e8s.space_along(curve, n, endpoints=False))
            spots.append(e8s.space_along(curve, n, 0.2 * length, 0.7 * length))
        for interval in INTERVALS:
            for align in ALIGNS:
                spots.append(e8s.space_by_interval(curve, interval, 0.1, None, align))
                spots.append(e8s.space_by_interval(curve, interval, 0.0, 2, align))
        spots.append(e8s.space_with_gaps(curve, 6, [(0, 0.3), (3, 0.1), (3, 0.2)]))
    ring = e8s.circle((1.0, -2.0), 3.0)
    spots.append(e8s.space_along(ring, 7))
    spots.append(e8s.space_along(ring, 7, endpoints=False))
    spots.append(e8s.space_along(ring, 4, 0.0, 5.0))
    spots.append(e8s.space_by_interval(ring, 1.1))
    spots.extend(e8s.space_proportional(_curves(e8s), 40))
    return {"pos:spots": np.concatenate(spots), "counts": [len(part) for part in spots]}


def blocks_and_rings(e8s: ModuleType) -> Mapping[str, Output]:
    """Records 3 x 4 blocks at every anchor and facing, and three concentric rings.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: The block and ring points, ranks and files of one block.
    """
    blocks = [
        e8s.block((2.0, -1.0), 3, 4, 1.5, facing, anchor)
        for anchor in BLOCK_ANCHORS
        for facing in FACINGS
    ]
    rings = e8s.concentric((1.0, 1.0), list(RING_RADII), list(RING_COUNTS), 15.0)
    ranks: JsonValue = e8s.ranks_and_files(blocks[0], 3, 4)
    return {
        "pos:blocks": np.concatenate(blocks),
        "pos:rings": np.concatenate(rings),
        "ranks": ranks,
    }


def space_along_timed(e8s: ModuleType) -> Mapping[str, Output]:
    """Spaces 3 and 50 spots on a line and an arc 200 times, and 20,000 on a polyline.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: The spots of the last calls.
    """
    line, arc, polyline, _ = _curves(e8s)
    small: list[Any] = []
    for _ in range(TIMED_REPEATS):
        small = [e8s.space_along(line, 3), e8s.space_along(arc, 50)]
    large = e8s.space_along(polyline, TIMED_SPOTS)
    return {"pos:small": np.concatenate(small), "pos:large": np.asarray(large)}


def fill_timed(e8s: ModuleType) -> Mapping[str, Output]:
    """Fills a disc with a turned hex lattice, a holed rectangle and a field with a grid.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: The spots kept.
    """
    spots = [
        e8s.fill(area_of(e8s, "disc"), 0.4, "hex", 30.0),
        e8s.fill(area_of(e8s, "holed"), 0.25),
        e8s.fill(area_of(e8s, "field"), 1.0),
    ]
    return {"pos:spots": np.concatenate(spots)}


def scatter_timed(e8s: ModuleType) -> Mapping[str, Output]:
    """Scatters 40 spots on a field at a 2 m gap and 12 on a disc.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: The spots picked.
    """
    field = e8s.scatter(area_of(e8s, "field"), 40, 2.0, 1)
    disc = e8s.scatter(area_of(e8s, "disc"), 12, DISC_GAP_M, 3)
    return {"pos:spots": np.concatenate([field, disc])}


def farthest_timed(e8s: ModuleType) -> Mapping[str, Output]:
    """Thins 3,000 seeded candidates to 100 by farthest-point selection and by a random draw.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: The spots picked.
    """
    rng = np.random.default_rng(TIMED_SEED)
    candidates = rng.uniform(0.0, 50.0, size=(TIMED_CANDIDATES, 2))
    farthest = e8s.distribute_on_points(candidates, TIMED_PICKS)
    random = e8s.distribute_on_points(candidates, TIMED_PICKS, "random", 4)
    return {"pos:farthest": np.asarray(farthest), "pos:random": np.asarray(random)}


SPACING_CASES = (
    Case(area="geo", name="scatter_picks", run=scatter_picks),
    Case(area="geo", name="fill_lattices", run=fill_lattices),
    Case(area="geo", name="space_along_curves", run=space_along_curves),
    Case(area="geo", name="blocks_and_rings", run=blocks_and_rings),
    Case(area="geo", name="space_along_timed", run=space_along_timed, timed=True),
    Case(area="geo", name="fill_timed", run=fill_timed, timed=True),
    Case(area="geo", name="scatter_timed", run=scatter_timed, timed=True),
    Case(area="geo", name="farthest_timed", run=farthest_timed, timed=True),
)
