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
    hole_cells(): returns the grid cells of holes laid out on a grid, in a column or as a plus
    region_many_holes_timed(): builds Region models holding 10,000 to 30,000 small holes
    framed_holes(): returns C-shaped holes with tiny holes in their notches
    region_framed_holes_timed(): builds Region models whose big holes' boxes hold many holes
    concentric_c_holes(): returns C-shaped holes whose boxes nest around one centre
    region_model_step_cap(): records Region() on 6,000 concentric C-shaped holes
    REGION_SHAPE_CASES: the cases above
"""

import math
from collections.abc import Callable, Mapping
from functools import cache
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
STAIR_REPEATS = 20
SNAP_RADIUS_M = 50.0
SNAPPED = ((2_000, 0.1), (20_000, 0.01))
HOLE_LAYOUTS = (
    ("grid", 10_000),
    ("grid", 17_000),
    ("column", 10_000),
    ("column", 17_000),
    ("column", 30_000),
    ("plus", 10_000),
    ("plus", 30_000),
)
HOLE_SIDE_M = 0.5
FRAMED_LAYOUTS = ((17_000, 1), (34_000, 1), (20_000, 4))
FRAMED_SIDE_M = 0.05
CAPPED_HOLES = 6_000
C_THICKNESS_M = 0.5
HOLE_PITCH_M = 2.0

type Outline = npt.NDArray[np.float64]
type Hole = tuple[tuple[float, float], ...]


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


@cache
def _staircases() -> tuple[Outline, ...]:
    return tuple(staircase(n) for n in STAIR_SIZES)


def region_staircases_timed(e8s: ModuleType) -> Mapping[str, Output]:
    """Builds regions from staircases of 52 to 20,002 points, STAIR_REPEATS times over.

    The staircases are built once, outside the timing, since building them in Python costs
    far more than checking them.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: The vertex count of each region built.
    """
    stairs = _staircases()
    counts: list[JsonValue] = []
    for _ in range(STAIR_REPEATS):
        counts = [len(e8s.region(outline).exterior.coords) for outline in stairs]
    return {"counts": counts}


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


def hole_cells(layout: str, count: int) -> list[tuple[int, int]]:
    """Returns the grid cells of `count` holes: a square grid, a column, or a plus of a column
    and a row crossing at its middle.

    Args:
        layout: "grid", "column" or "plus".
        count: The number of holes.

    Returns:
        cells: One (column, row) cell per hole.
    """
    if layout == "grid":
        side = math.isqrt(count) + 1
        return [(i % side, i // side) for i in range(count)]
    if layout == "column":
        return [(0, i) for i in range(count)]
    half = count // 2
    column = [(half // 2, i) for i in range(half)]
    row = [(i, half // 2 + 1) for i in range(count - half) if i != half // 2]
    return column + row


def _holed(e8s: ModuleType, cells: list[tuple[int, int]]) -> object:
    holes = []
    for i, j in cells:
        x, y = i * HOLE_PITCH_M + 1.0, j * HOLE_PITCH_M + 1.0
        holes.append(((x, y), (x + HOLE_SIDE_M, y), (x + HOLE_SIDE_M, y + HOLE_SIDE_M)))
    edge = max(max(i, j) for i, j in cells) * HOLE_PITCH_M + 2.0
    shell = ((0.0, 0.0), (edge, 0.0), (edge, edge), (0.0, edge))
    return e8s.Region(exterior=shell, holes=tuple(holes))


def region_many_holes_timed(e8s: ModuleType) -> Mapping[str, Output]:
    """Builds Region models holding 10,000 to 30,000 small triangular holes laid out on a
    grid, in one column, and as a plus.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: "ok" per model, or the error's class.
    """
    outcomes: list[JsonValue] = []
    for layout, count in HOLE_LAYOUTS:
        try:
            _holed(e8s, hole_cells(layout, count))
        except Exception as error:
            outcomes.append(type(error).__name__)
        else:
            outcomes.append("ok")
    return {"outcomes": outcomes}


def framed_holes(count: int, frames: int) -> list[Hole]:
    """Returns `frames` C-shaped holes side by side, each with count / (2 * frames) vertices
    along its bottom edge and as many tiny holes in its notch: inside its box, outside it.

    Args:
        count: About the number of holes.
        frames: The number of C-shaped holes.

    Returns:
        holes: The holes, each frame before the tiny holes in its notch.
    """
    per = count // (2 * frames)
    side = math.isqrt(per) + 1
    edge = 2.0 * side + 4.0
    holes: list[Hole] = []
    for f in range(frames):
        dx = f * (edge + 1.0)
        bottom = [(dx + 1.0 + (edge - 2.0) * i / per, 1.0) for i in range(per)]
        notch = [(edge - 1.0, 1.0), (edge - 1.0, 1.3), (1.3, 1.3), (1.3, edge - 1.3)]
        notch += [(edge - 1.0, edge - 1.3), (edge - 1.0, edge - 1.0), (1.0, edge - 1.0)]
        holes.append(tuple(bottom + [(dx + x, y) for x, y in notch]))
        step = (edge - 6.0) / side
        for i in range(per):
            x, y = dx + 2.0 + (i % side) * step, 2.0 + (i // side) * step
            holes.append(((x, y), (x + FRAMED_SIDE_M, y), (x + FRAMED_SIDE_M, y + FRAMED_SIDE_M)))
    return holes


def region_framed_holes_timed(e8s: ModuleType) -> Mapping[str, Output]:
    """Builds Region models holding C-shaped holes whose boxes hold thousands of tiny holes:
    one frame with 17,000 or 34,000 holes in all, and four frames with 20,000.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: "ok" per model, or the error's class.
    """
    outcomes: list[JsonValue] = []
    for count, frames in FRAMED_LAYOUTS:
        holes = framed_holes(count, frames)
        right = max(x for hole in holes for x, _ in hole) + 1.0
        top = max(y for hole in holes for _, y in hole) + 1.0
        shell = ((0.0, 0.0), (right, 0.0), (right, top), (0.0, top))
        try:
            e8s.Region(exterior=shell, holes=tuple(holes))
        except Exception as error:
            outcomes.append(type(error).__name__)
        else:
            outcomes.append("ok")
    return {"outcomes": outcomes}


def concentric_c_holes(count: int) -> list[Hole]:
    """Returns `count` C-shaped holes around one centre, each one's box holding the boxes of
    all smaller ones, the rings 1 m apart and never touching.

    Args:
        count: The number of holes.

    Returns:
        holes: The holes, smallest first.
    """
    holes: list[Hole] = []
    for k in range(count):
        a, b = 1.0 + 1.5 * k, C_THICKNESS_M
        holes.append(
            (
                (-a, -a),
                (a, -a),
                (a, -a + b),
                (-a + b, -a + b),
                (-a + b, a - b),
                (a, a - b),
                (a, a),
                (-a, a),
            )
        )
    return holes


def region_model_step_cap(e8s: ModuleType) -> Mapping[str, Output]:
    """Records Region() on 6,000 concentric C-shaped holes, past the core's validity step cap.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: "ok", or the error's class and code with the cap from its context.
    """
    holes = concentric_c_holes(CAPPED_HOLES)
    edge = max(x for hole in holes for x, _ in hole) + 1.0
    shell = ((-edge, -edge), (edge, -edge), (edge, edge), (-edge, edge))
    try:
        e8s.Region(exterior=shell, holes=tuple(holes))
    except Exception as error:
        code = getattr(getattr(error, "code", None), "value", None)
        cap: JsonValue = getattr(error, "context", {}).get("cap")
        return {"refused": [f"{type(error).__name__}:{code}", cap]}
    return {"refused": ["ok"]}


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
    Case(area="geo", name="region_model_step_cap", run=region_model_step_cap),
    Case(
        area="geo",
        name="region_framed_holes_timed",
        run=region_framed_holes_timed,
        timed=True,
    ),
)
