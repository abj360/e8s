#!/usr/bin/env python3

"""
geo_regions.py --- parity cases for regions: validity verdicts, kept rings, area and covers

Outlines come from `random.Random(SEED)`, the same on both sides: random rings on small
integer grids (where edges touch, overlap and run collinear), stars and holes on grids, holes
touching the shell or each other at single points, near-collinear rings nudged by one ulp,
spiky stars of up to 1,500 points, and grid rings scaled by 1e-300 to 1e9. Every verdict, error
message and kept vertex must match v0.4.0's. Area and covers have no public e8s function yet:
the oracle side asks Shapely, the working side the core, as their next callers will.

Contains:
    outlines(): returns the seeded shells and holes every verdict case checks
    region_verdicts(): records what region() returns or raises for every shell
    region_model_verdicts(): records what Region() accepts or raises for every polygon
    region_rings_keep_v040_orientation_and_start(): records the rings region() and Region keep
    region_area(): records polygon and signed ring areas
    region_covers(): records where points lie against polygons: inside, on the edge, outside
    region_non_finite(): records what NaN and infinite outline coordinates raise
    region_orientation_overflow(): records verdicts whose orientations overflow doubles
    region_validity_step_cap(): records region() on a star whose check passes the step cap
    region_validity_timed(), region_model_timed(), region_area_timed(), region_covers_timed():
        the same work at sizes where speed shows
    region_spiky_stars_timed(): builds regions from random stars of 1,024 to 10,000 spikes, whose
        spikes' boxes overlap near the centre
    REGION_CASES: the cases above
"""

import importlib
import math
import random
from collections.abc import Callable, Mapping, Sequence
from functools import partial
from types import ModuleType

import numpy as np
import shapely
from pydantic import JsonValue

from tests.parity.cases import Case, Output

SEED = 20261205
OUTLINES = 4_000
SQUARE = ((0.0, 0.0), (6.0, 0.0), (6.0, 6.0), (0.0, 6.0))
SCALES = (1e-300, 1e-160, 1e-9, 1e-3, 1e3, 1e9)
TIMED_SIZES = (4, 16, 64, 256, 1024, 10_000)
TIMED_REPEATS = 20
COVER_POINTS = 4_000
CAPPED_SPIKES = 40_000
SPIKY_SIZES = (1_024, 4_096, 10_000)

type Ring = list[tuple[float, float]]
type Polygon = tuple[Ring, list[Ring]]


def _grid_ring(rng: random.Random, k: int, span: int) -> Ring:
    return [(float(rng.randint(0, span)), float(rng.randint(0, span))) for _ in range(k)]


def _star(
    rng: random.Random, k: int, centre: tuple[float, float], radii: tuple[float, float]
) -> Ring:
    angles = sorted(rng.random() * 2 * math.pi for _ in range(k))
    ring = []
    for angle in angles:
        r = rng.uniform(*radii)
        ring.append((centre[0] + r * math.cos(angle), centre[1] + r * math.sin(angle)))
    return ring


def _on_grid(ring: Ring) -> Ring:
    return [(float(round(x)), float(round(y))) for x, y in ring]


def _near_collinear(rng: random.Random) -> Ring:
    a, b = rng.uniform(-3, 3), rng.uniform(-1, 1)
    xs = sorted(rng.uniform(0, 10) for _ in range(rng.randint(3, 6)))
    ring = []
    for x in xs:
        y = a * x + b
        if rng.random() < 0.5:
            y = float(np.nextafter(y, rng.choice((np.inf, -np.inf))))
        ring.append((x, y))
    ring += [(rng.uniform(0, 10), rng.uniform(-40, 40)) for _ in range(rng.randint(0, 2))]
    return ring


def _touching_holes(rng: random.Random) -> Polygon:
    shell = _star(rng, rng.randint(3, 9), (0.0, 0.0), (3.0, 6.0))
    k = rng.randrange(len(shell))
    p, q = shell[k], shell[(k + 1) % len(shell)]
    t = rng.choice((0.5, 0.25, rng.random()))
    on = (p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1]))
    holes = [[on, (on[0] * 0.5 + rng.uniform(-0.3, 0.3), on[1] * 0.5), (on[0] * 0.6, on[1] * 0.4)]]
    if rng.random() < 0.5:
        holes.append([on, (on[0] * 0.3, on[1] * 0.6), (on[0] * 0.2, on[1] * 0.2)])
    return shell, holes


def _outline(rng: random.Random, kind: int) -> Polygon:
    if kind == 0:
        return _grid_ring(rng, rng.randint(3, 7), 4), []
    if kind == 1:
        return list(SQUARE), [
            _grid_ring(rng, rng.randint(3, 5), 6) for _ in range(rng.randint(1, 3))
        ]
    if kind == 2:
        shell = _on_grid(_star(rng, rng.randint(3, 12), (0.0, 0.0), (2.0, 6.0)))
        centres = [(float(rng.randint(-2, 2)), float(rng.randint(-2, 2))) for _ in range(3)]
        count = rng.randint(0, 3)
        return shell, [
            _on_grid(_star(rng, rng.randint(3, 6), c, (0.5, 2.5))) for c in centres[:count]
        ]
    if kind == 3:
        shell = _star(rng, rng.randint(3, 40), (0.0, 0.0), (1.0, 6.0))
        centres = [(rng.uniform(-1, 1), rng.uniform(-1, 1)) for _ in range(3)]
        count = rng.randint(0, 3)
        return shell, [_star(rng, rng.randint(3, 8), c, (0.2, 1.5)) for c in centres[:count]]
    if kind == 4:
        span = rng.choice((4, 6))
        corner = float(span)
        shell = [(0.0, 0.0), (corner, 0.0), (corner, corner), (0.0, corner)]
        return shell, [_grid_ring(rng, 3, span) for _ in range(rng.randint(1, 4))]
    if kind == 5:
        scale, offset = rng.choice(SCALES), rng.choice((0.0, 1.0))
        base = _grid_ring(rng, rng.randint(3, 6), 4)
        return [(offset + x * scale, offset + y * scale) for x, y in base], []
    if kind == 6:
        return _near_collinear(rng), []
    if kind == 7:
        return _touching_holes(rng)
    shell = _star(rng, rng.randint(100, 1500), (0.0, 0.0), (rng.uniform(1, 5), 6.0))
    if rng.random() < 0.5:
        shell = [(round(x * 4) / 4, round(y * 4) / 4) for x, y in shell]
    centres = [(rng.uniform(-0.5, 0.5), rng.uniform(-0.5, 0.5)) for _ in range(4)]
    count = rng.randint(0, 4)
    return shell, [_star(rng, rng.randint(3, 50), c, (0.1, 0.9)) for c in centres[:count]]


def outlines() -> list[Polygon]:
    """Returns the seeded shells and holes every verdict case checks.

    Returns:
        polygons: OUTLINES (shell, holes) pairs, one kind after another.
    """
    rng = random.Random(SEED)
    return [_outline(rng, index % 9) for index in range(OUTLINES)]


def _described(error: Exception) -> str:
    code = getattr(getattr(error, "code", None), "value", None)
    return f"{type(error).__name__}:{code}:{error}"


def _outcome(run: Callable[[], object]) -> str:
    try:
        run()
    except Exception as error:
        return _described(error)
    return "ok"


def _kind(run: Callable[[], object]) -> str:
    return ":".join(_outcome(run).split(":")[:2])


def region_verdicts(e8s: ModuleType) -> Mapping[str, Output]:
    """Records what region() returns or raises for every shell, and the vertices it keeps.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: Per shell, "ok" or the error's class, code and message; the kept vertices.
    """
    verdicts: list[JsonValue] = []
    kept: list[np.ndarray] = []
    for shell, _ in outlines():
        try:
            polygon = e8s.region(shell)
        except Exception as error:
            verdicts.append(_described(error))
            continue
        verdicts.append("ok")
        kept.append(np.asarray(polygon.exterior.coords, dtype=np.float64))
    return {"verdicts": verdicts, "pos:kept": np.concatenate(kept)}


def region_model_verdicts(e8s: ModuleType) -> Mapping[str, Output]:
    """Records what Region() accepts or raises for every shell with its holes.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: Per polygon, "ok" or the error's class, code and message.
    """
    verdicts: list[JsonValue] = []
    for shell, holes in outlines():
        rings = tuple(tuple(hole) for hole in holes)
        verdicts.append(_outcome(partial(e8s.Region, exterior=tuple(shell), holes=rings)))
    return {"verdicts": verdicts}


def region_rings_keep_v040_orientation_and_start(e8s: ModuleType) -> Mapping[str, Output]:
    """Records the rings region() returns and Region keeps: every start and both directions.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: The returned shells' vertices and directions; Region's stored rings.
    """
    shell = [(0.0, 0.0), (5.0, 0.0), (5.0, 3.0), (2.0, 4.0), (0.0, 3.0)]
    hole = [(1.0, 1.0), (2.0, 1.0), (2.0, 2.0)]
    shells: list[np.ndarray] = []
    stored: list[np.ndarray] = []
    directions: list[JsonValue] = []
    for start in range(len(shell)):
        turned = shell[start:] + shell[:start]
        for ring, inner in ((turned, hole), (turned[::-1], hole[::-1])):
            for closed in (ring, [*ring, ring[0]]):
                polygon = e8s.region(closed)
                shells.append(np.asarray(polygon.exterior.coords, dtype=np.float64))
                directions.append(bool(polygon.exterior.is_ccw))
                kept = e8s.Region(exterior=tuple(closed), holes=(tuple(inner),))
                rings = (kept.exterior, *kept.holes)
                stored.append(np.asarray([p for r in rings for p in r], dtype=np.float64))
    return {
        "pos:shells": np.concatenate(shells),
        "directions": directions,
        "pos:stored": np.concatenate(stored),
    }


def _core(e8s: ModuleType) -> ModuleType | None:
    try:
        return importlib.import_module(f"{e8s.__name__}._core.geo")
    except ImportError:
        return None


def _valid_polygons() -> list[Polygon]:
    return [
        (shell, holes)
        for shell, holes in outlines()
        if shapely.is_valid(shapely.Polygon(shell, holes))
        and not any(abs(v) < 1e-100 and v for p in shell for v in p)
    ]


def _areas(e8s: ModuleType, polygons: Sequence[Polygon]) -> tuple[list[float], list[float]]:
    core = _core(e8s)
    areas, signed = [], []
    for shell, holes in polygons:
        if core is not None and hasattr(core, "polygon_area"):
            areas.append(core.polygon_area(shell, holes))
            signed.append(core.ring_signed_area(shell))
            continue
        areas.append(shapely.Polygon(shell, holes).area)
        ring = shapely.LinearRing(shell)
        signed.append(shapely.Polygon(shell).area * (1.0 if ring.is_ccw else -1.0))
    return areas, signed


def region_area(e8s: ModuleType) -> Mapping[str, Output]:
    """Records the area of every valid polygon and the signed area of its shell.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: Areas and signed shell areas, gated as values.
    """
    areas, signed = _areas(e8s, _valid_polygons())
    return {"val:areas": np.asarray(areas), "val:signed": np.asarray(signed)}


def _probe_points(rng: random.Random, shell: Ring, holes: list[Ring]) -> list[tuple[float, float]]:
    rings = [shell, *holes]
    points = [p for ring in rings for p in ring]
    for ring in rings:
        for p, q in zip(ring, ring[1:] + ring[:1], strict=True):
            points.append(((p[0] + q[0]) / 2, (p[1] + q[1]) / 2))
    xs = [p[0] for p in shell]
    ys = [p[1] for p in shell]
    for _ in range(20):
        points.append(
            (rng.uniform(min(xs) - 1, max(xs) + 1), rng.uniform(min(ys) - 1, max(ys) + 1))
        )
        points.append((float(rng.randint(-6, 6)), float(rng.randint(-6, 6))))
    return points


def _locate(e8s: ModuleType, shell: Ring, holes: list[Ring], points: object) -> np.ndarray:
    core = _core(e8s)
    if core is not None and hasattr(core, "locate_points"):
        return np.asarray(core.locate_points(shell, holes, points), dtype=np.int64)
    polygon = shapely.Polygon(shell, holes)
    targets = shapely.points(np.asarray(points, dtype=np.float64))
    inside = np.asarray(shapely.covers(polygon, targets), dtype=np.int64)
    within = np.asarray(shapely.contains(polygon, targets), dtype=np.int64)
    return np.asarray(inside + within - 1, dtype=np.int64)


def region_covers(e8s: ModuleType) -> Mapping[str, Output]:
    """Records where vertices, edge midpoints, grid and random points lie against polygons.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: 1 inside, 0 on an edge or vertex, -1 outside or in a hole, for every point.
    """
    rng = random.Random(SEED)
    found = [
        _locate(e8s, shell, holes, _probe_points(rng, shell, holes))
        for shell, holes in _valid_polygons()[::4]
    ]
    return {"locations": np.concatenate(found)}


def region_non_finite(e8s: ModuleType) -> Mapping[str, Output]:
    """Records what region() raises for NaN and infinite coordinates.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: The error class and code per outline.
    """
    shells = {
        "nan": [(0.0, 0.0), (math.nan, 0.0), (1.0, 1.0)],
        "inf": [(0.0, 0.0), (math.inf, 0.0), (1.0, 1.0)],
        "nan_and_crossing": [(0.0, 0.0), (2.0, 2.0), (2.0, 0.0), (0.0, math.nan)],
    }
    return {name: _kind(partial(e8s.region, shell)) for name, shell in shells.items()}


def region_orientation_overflow(e8s: ModuleType) -> Mapping[str, Output]:
    """Records region() verdicts on outlines whose orientation tests overflow doubles.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: Per outline, "ok" or the error's class and code.
    """
    shells = [
        [(2e300, 1e300), (3e300, 1.0), (1.0, 4e300)],
        [(1.0, 1e300), (4e300, 4e300), (1e300, 3e300)],
        [(0.0, 0.0), (1e308, 0.0), (1e308, 1e308)],
        [(-1e308, -1e308), (1e308, -1e308), (1e308, 1e308), (-1e308, 1e308)],
        [(1.0, 4e150), (4e150, 1.0), (2e150, 2e150), (1e150, 1e150)],
        [(1e300, 2e300), (1.0, 1e300), (4e300, 1e300), (3e300, 1.0)],
    ]
    verdicts: list[JsonValue] = [_kind(partial(e8s.region, shell)) for shell in shells]
    return {"verdicts": verdicts}


def region_validity_step_cap(e8s: ModuleType) -> Mapping[str, Output]:
    """Records region() on a random star of 40,000 spikes, past the core's validity step cap.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: "ok", or the error's class and code with the cap from its context.
    """
    rng = random.Random(SEED)
    shell = np.asarray(_star(rng, CAPPED_SPIKES, (0.0, 0.0), (1.0, 6.0)), dtype=np.float64)
    try:
        e8s.region(shell)
    except Exception as error:
        kind = ":".join(_described(error).split(":")[:2])
        return {"refused": [kind, getattr(error, "context", {}).get("cap")]}
    return {"refused": ["ok"]}


def _regular(n: int) -> Ring:
    turn = 2 * math.pi / n
    return [(3 * math.cos(i * turn), 3 * math.sin(i * turn)) for i in range(n)]


def _timed_shells() -> list[Ring]:
    rng = random.Random(SEED)
    shells = [_regular(n) for n in TIMED_SIZES]
    shells += [_star(rng, n, (0.0, 0.0), (4.0, 6.0)) for n in TIMED_SIZES[:-1]]
    return shells


def region_validity_timed(e8s: ModuleType) -> Mapping[str, Output]:
    """Builds regions from regular polygons and stars of 4 to 10,000 points, repeatedly.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: The vertex count of each region built.
    """
    shells = [np.asarray(shell, dtype=np.float64) for shell in _timed_shells()]
    counts: list[JsonValue] = []
    for _ in range(TIMED_REPEATS):
        counts = [len(e8s.region(shell).exterior.coords) for shell in shells]
    return {"counts": counts}


def region_model_timed(e8s: ModuleType) -> Mapping[str, Output]:
    """Builds Region models with and without a hole from the timed shells, repeatedly.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: The ring counts of each model built.
    """
    hole = ((0.5, 0.5), (1.0, 0.5), (1.0, 1.0))
    shells = [tuple(shell) for shell in _timed_shells()]
    rings: list[JsonValue] = []
    for _ in range(TIMED_REPEATS):
        rings = [len(e8s.Region(exterior=shell, holes=(hole,)).holes) for shell in shells]
    return {"rings": rings}


def region_area_timed(e8s: ModuleType) -> Mapping[str, Output]:
    """Measures the timed shells, with a hole, from their coordinates, repeatedly.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: The areas.
    """
    polygons = [(shell, [[(0.5, 0.5), (1.0, 0.5), (1.0, 1.0)]]) for shell in _timed_shells()]
    areas: list[float] = []
    for _ in range(TIMED_REPEATS):
        areas, _ = _areas(e8s, polygons)
    return {"val:areas": np.asarray(areas)}


def region_covers_timed(e8s: ModuleType) -> Mapping[str, Output]:
    """Locates 4,000 points against each timed shell with a hole.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: Where every point lies.
    """
    rng = np.random.default_rng(SEED)
    points = rng.uniform(-7.0, 7.0, size=(COVER_POINTS, 2))
    hole = [(0.5, 0.5), (1.0, 0.5), (1.0, 1.0)]
    found = [_locate(e8s, shell, [hole], points) for shell in _timed_shells()]
    return {"locations": np.concatenate(found)}


def region_spiky_stars_timed(e8s: ModuleType) -> Mapping[str, Output]:
    """Builds regions from random stars of 1,024, 4,096 and 10,000 spikes, radii 1 to 6 m.

    Args:
        e8s: The e8s module under test.

    Returns:
        outputs: The vertex count of each region built.
    """
    rng = random.Random(SEED)
    shells = [
        np.asarray(_star(rng, n, (0.0, 0.0), (1.0, 6.0)), dtype=np.float64) for n in SPIKY_SIZES
    ]
    counts: list[JsonValue] = [len(e8s.region(shell).exterior.coords) for shell in shells]
    return {"counts": counts}


REGION_CASES = (
    Case(area="geo", name="region_verdicts", run=region_verdicts),
    Case(area="geo", name="region_model_verdicts", run=region_model_verdicts),
    Case(
        area="geo",
        name="region_rings_keep_v040_orientation_and_start",
        run=region_rings_keep_v040_orientation_and_start,
    ),
    Case(area="geo", name="region_area", run=region_area),
    Case(area="geo", name="region_covers", run=region_covers),
    Case(area="geo", name="region_non_finite", run=region_non_finite),
    Case(area="geo", name="region_orientation_overflow", run=region_orientation_overflow),
    Case(area="geo", name="region_validity_step_cap", run=region_validity_step_cap),
    Case(area="geo", name="region_validity_timed", run=region_validity_timed, timed=True),
    Case(area="geo", name="region_model_timed", run=region_model_timed, timed=True),
    Case(area="geo", name="region_area_timed", run=region_area_timed, timed=True),
    Case(area="geo", name="region_covers_timed", run=region_covers_timed, timed=True),
    Case(area="geo", name="region_spiky_stars_timed", run=region_spiky_stars_timed, timed=True),
)
