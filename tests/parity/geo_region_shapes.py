#!/usr/bin/env python3

"""
geo_region_shapes.py --- timed parity cases for regions built from outlines whose edges run
alongside each other by the thousand (combs, crenellations, spirals and fans), outlines whose
edges turn by right angles or follow a grid (staircases, snapped circles), and Region models with
thousands of holes

Each outline is built the same way on both sides from numpy and math only, and `region()` is
called on it; the verdict is the case's output, and `--speed` compares the time.

Contains:
    comb(): returns a comb of thin triangular teeth
    crenellation(): returns a row of rectangular teeth
    spiral(): returns a strip wound 30 times around a centre
    fan(): returns a star whose points alternate between radii 6 m and 5 cm
    staircase(): returns a staircase of unit steps above a base line
    snapped_circle(): returns a circle of radius 50 m with its points snapped to a grid
    region_combs_timed(), region_crenellations_timed(), region_spirals_timed(),
        region_fans_timed(), region_staircases_timed(), region_snapped_circles_timed(): build
        regions from those outlines at several sizes each
    region_many_holes_timed(): builds Region models holding 10,000 and 17,000 small holes
    REGION_SHAPE_CASES: the cases above
"""

import math
from collections.abc import Callable, Mapping
from types import ModuleType

import numpy as np
import numpy.typing as npt
from pydantic import JsonValue

from tests.parity.cases import Case, Output

TOOTH_HEIGHT_M = 10.0
TOOTH_FOOT_M = 1.0
SPIRAL_TURNS = 30
SPIRAL_WIDTH_M = 0.5
FAN_RADII_M = (6.0, 0.05)
FAN_SEED = 3
COMB_SIZES = (2_000, 20_000)
SPIRAL_SIZES = (4_000, 20_000)
FAN_SIZES = (1_000, 4_000)
STAIR_SIZES = (50, 200, 500, 2_000, 20_000)
SNAP_RADIUS_M = 50.0
SNAPPED = ((2_000, 0.1), (20_000, 0.01))
HOLE_COUNTS = (10_000, 17_000)
HOLE_SIDE_M = 0.5
HOLE_PITCH_M = 2.0

type Outline = npt.NDArray[np.float64]


def comb(n: int) -> Outline:
    """Returns a comb of `n` alternating tips and notches above a base line.

    Args:
        n: The number of tips and notches.

    Returns:
        outline: The comb's points, n + 2 of them.
    """
    top = [(float(i), TOOTH_HEIGHT_M if i % 2 == 0 else TOOTH_FOOT_M) for i in range(n)]
    return np.array([*top, (n - 1.0, 0.0), (0.0, 0.0)])


def crenellation(n: int) -> Outline:
    """Returns a row of n / 4 rectangular teeth, 1 m wide and 1 m apart, above a base line.

    Args:
        n: About the number of points.

    Returns:
        outline: The crenellation's points.
    """
    points: list[tuple[float, float]] = []
    for i in range(n // 4):
        x = i * 2.0
        foot = TOOTH_FOOT_M / 2
        points += [(x, foot), (x, TOOTH_HEIGHT_M), (x + 1, TOOTH_HEIGHT_M), (x + 1, foot)]
    return np.array([*points, (points[-1][0], 0.0), (0.0, 0.0)])


def spiral(n: int) -> Outline:
    """Returns a strip 0.5 m wide wound 30 times around a centre, n points along each side.

    Args:
        n: The points along each side of the strip.

    Returns:
        outline: The strip's points, 2n of them.
    """
    t = np.linspace(0.0, 2 * SPIRAL_TURNS * math.pi, n)
    outer, inner = 1.0 + t, 1.0 + SPIRAL_WIDTH_M + t
    out = np.column_stack((outer * np.cos(t), outer * np.sin(t)))
    back = np.column_stack((inner * np.cos(t), inner * np.sin(t)))[::-1]
    return np.vstack((out, back))


def fan(n: int) -> Outline:
    """Returns a star of n points at seeded angles, alternately 6 m and 5 cm from its centre.

    Args:
        n: The number of points.

    Returns:
        outline: The fan's points.
    """
    angles = np.sort(np.random.default_rng(FAN_SEED).uniform(0.0, 2 * math.pi, n))
    radii = np.where(np.arange(n) % 2 == 0, *FAN_RADII_M)
    return np.column_stack((radii * np.cos(angles), radii * np.sin(angles)))


def staircase(n: int) -> Outline:
    """Returns a staircase of n points rising by unit steps, closed along a base line.

    Args:
        n: The number of points on the stairs.

    Returns:
        outline: The staircase's points, n + 2 of them.
    """
    stairs = [(float(i // 2 + i % 2), float(i // 2)) for i in range(n)]
    return np.array([*stairs, (stairs[-1][0], -1.0), (0.0, -1.0)])


def snapped_circle(n: int, grid: float) -> Outline:
    """Returns n points of a 50 m circle snapped to a square grid, repeated points dropped.

    Args:
        n: The number of points before snapping.
        grid: The grid spacing in meters.

    Returns:
        outline: The snapped points.
    """
    t = np.arange(n) * 2 * math.pi / n
    circle = np.column_stack((SNAP_RADIUS_M * np.cos(t), SNAP_RADIUS_M * np.sin(t)))
    snapped = np.round(circle / grid) * grid
    moves = np.any(np.diff(snapped, axis=0, append=snapped[:1]) != 0, axis=1)
    return snapped[moves]


def _built(e8s: ModuleType, make: Callable[[int], Outline], sizes: tuple[int, ...]) -> Output:
    counts: list[JsonValue] = [len(e8s.region(make(n)).exterior.coords) for n in sizes]
    return counts


def region_combs_timed(e8s: ModuleType) -> Mapping[str, Output]:
    """Builds regions from combs of 2,000 and 20,000 teeth.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: The vertex count of each region built.
    """
    return {"counts": _built(e8s, comb, COMB_SIZES)}


def region_crenellations_timed(e8s: ModuleType) -> Mapping[str, Output]:
    """Builds regions from crenellations of about 2,000 and 20,000 points.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: The vertex count of each region built.
    """
    return {"counts": _built(e8s, crenellation, COMB_SIZES)}


def region_spirals_timed(e8s: ModuleType) -> Mapping[str, Output]:
    """Builds regions from 30-turn spirals of 8,000 and 40,000 points.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: The vertex count of each region built.
    """
    return {"counts": _built(e8s, spiral, SPIRAL_SIZES)}


def region_fans_timed(e8s: ModuleType) -> Mapping[str, Output]:
    """Builds regions from fans of 1,000 and 4,000 points.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: The vertex count of each region built.
    """
    return {"counts": _built(e8s, fan, FAN_SIZES)}


def region_staircases_timed(e8s: ModuleType) -> Mapping[str, Output]:
    """Builds regions from staircases of 50 to 20,000 points.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: The vertex count of each region built.
    """
    return {"counts": _built(e8s, staircase, STAIR_SIZES)}


def region_snapped_circles_timed(e8s: ModuleType) -> Mapping[str, Output]:
    """Builds regions from circles of 2,000 points on a 0.1 m grid and 20,000 on a 1 cm grid.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: The vertex count of each region built.
    """
    counts: list[JsonValue] = [
        len(e8s.region(snapped_circle(n, grid)).exterior.coords) for n, grid in SNAPPED
    ]
    return {"counts": counts}


def _holed(e8s: ModuleType, count: int) -> object:
    side = math.isqrt(count) + 1
    holes = []
    for i in range(count):
        x = (i % side) * HOLE_PITCH_M + 1.0
        y = (i // side) * HOLE_PITCH_M + 1.0
        holes.append(((x, y), (x + HOLE_SIDE_M, y), (x + HOLE_SIDE_M, y + HOLE_SIDE_M)))
    edge = side * HOLE_PITCH_M + 1.0
    shell = ((0.0, 0.0), (edge, 0.0), (edge, edge), (0.0, edge))
    return e8s.Region(exterior=shell, holes=tuple(holes))


def region_many_holes_timed(e8s: ModuleType) -> Mapping[str, Output]:
    """Builds Region models holding 10,000 and 17,000 small triangular holes on a grid.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: "ok" per model, or the error's class.
    """
    outcomes: list[JsonValue] = []
    for count in HOLE_COUNTS:
        try:
            _holed(e8s, count)
        except Exception as error:
            outcomes.append(type(error).__name__)
        else:
            outcomes.append("ok")
    return {"outcomes": outcomes}


REGION_SHAPE_CASES = (
    Case(area="geo", name="region_combs_timed", run=region_combs_timed, timed=True),
    Case(area="geo", name="region_crenellations_timed", run=region_crenellations_timed, timed=True),
    Case(area="geo", name="region_spirals_timed", run=region_spirals_timed, timed=True),
    Case(area="geo", name="region_fans_timed", run=region_fans_timed, timed=True),
    Case(area="geo", name="region_staircases_timed", run=region_staircases_timed, timed=True),
    Case(
        area="geo",
        name="region_snapped_circles_timed",
        run=region_snapped_circles_timed,
        timed=True,
    ),
    Case(area="geo", name="region_many_holes_timed", run=region_many_holes_timed, timed=True),
)
