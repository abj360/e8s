#!/usr/bin/env python3

"""
forms_moves.py --- parity cases for the forms area: crossings of straight moves and the swap
repair pass

Inputs come from `e8s.seeded_rng(SEED)` on the side under test; points on a small integer grid
make moves that touch, share ends and overlap, where the crossing test's sign rules matter.

Contains:
    FORBIDDEN_SHARE: the share of pairs a forbidding draw sets to infinity
    solver(): returns one function of the match_solve module under test
    crossings_on_grid_moves(): flags and counts crossings of moves on an integer grid
    crossings_timed(): counts the crossings of 500 seeded moves
    swap_problem(): draws one swap repair problem: costs, points, groups, pins and weights
    swap_repair(): repairs 200 seeded assignments by swaps and moves to free slots
    swap_repair_timed(): repairs one assignment of 30 spots
    MOVE_CASES: the crossing and swap repair cases
"""

import importlib
import math
from collections.abc import Callable, Mapping
from functools import cache
from types import ModuleType
from typing import Any

import numpy as np

from tests.parity.cases import Case, Output
from tests.parity.draws import uniform

SEED = 20261205
SOLVER_MODULE = "choreo.match_solve"
FORBIDDEN_SHARE = 0.15
FIELD_M = 40.0
GRID_MOVES = 300
GRID_SIDE = 4
TIMED_MOVES = 500
SWAP_PROBLEMS = 200
SWAP_MAX_SPOTS = 12
SWAP_MAX_EXTRA = 3
SWAP_GRID = 6
SWAP_FIELD_M = 10.0
SWAP_TIMED_SPOTS = 30
SWAP_TIMED_EXTRA = 5
FROZEN_SHARE = 0.15
MAX_GROUP = 3
CROSSING_WEIGHTS = (0.0, 1.0, 2.5)
SPREAD_WEIGHTS = (0.0, 0.5, 1.0)
CAP_SHARE = 0.85


# Any: the solvers come from the e8s module under test, which has no static type here.
def solver(e8s: ModuleType, name: str) -> Callable[..., Any]:
    """Returns one function of the match_solve module of the e8s under test."""
    module = importlib.import_module(f"{e8s.__name__}.{SOLVER_MODULE}")
    function: Callable[..., Any] = getattr(module, name)
    return function


def crossings_on_grid_moves(e8s: ModuleType) -> Mapping[str, Output]:
    """Flags and counts crossings of moves on a small integer grid, where moves often touch,
    share ends or overlap.

    Returns:
        outputs: Each move's crossing flags against every move, and the crossing count of
            every prefix of the moves.
    """
    rng = e8s.seeded_rng(SEED)
    crossing_mask = solver(e8s, "crossing_mask")
    count_crossings = solver(e8s, "count_crossings")
    starts = rng.integers(0, GRID_SIDE + 1, size=(GRID_MOVES, 2)).astype(np.float64)
    ends = rng.integers(0, GRID_SIDE + 1, size=(GRID_MOVES, 2)).astype(np.float64)
    flags = [crossing_mask(starts[i], ends[i], starts, ends) for i in range(GRID_MOVES)]
    counts = [count_crossings(starts[:k], ends[:k]) for k in range(0, GRID_MOVES + 1, 25)]
    return {
        "flags": np.concatenate(flags).astype(np.int64),
        "counts": np.array(counts, dtype=np.int64),
    }


@cache
def _timed_moves(e8s: ModuleType) -> tuple[np.ndarray, np.ndarray]:
    rng = e8s.seeded_rng(SEED + 1)
    return (
        uniform(rng, -FIELD_M, FIELD_M, (TIMED_MOVES, 2)),
        uniform(rng, -FIELD_M, FIELD_M, (TIMED_MOVES, 2)),
    )


def crossings_timed(e8s: ModuleType) -> Mapping[str, Output]:
    """Counts the crossings of 500 seeded moves."""
    starts, ends = _timed_moves(e8s)
    return {"count": np.array([solver(e8s, "count_crossings")(starts, ends)], dtype=np.int64)}


def _points(rng: np.random.Generator, count: int, *, grid: bool) -> np.ndarray:
    if grid:
        return rng.integers(0, SWAP_GRID + 1, size=(count, 2)).astype(np.float64)
    return uniform(rng, 0.0, SWAP_FIELD_M, (count, 2))


# Any: SwapScore comes from the e8s module under test, which has no static type here.
def swap_problem(
    e8s: ModuleType, rng: np.random.Generator, spots: int, extra: int
) -> tuple[np.ndarray, Any]:
    """Draws one swap repair problem and a starting assignment.

    Args:
        e8s: The e8s module under test.
        rng: The seeded generator both sides draw from in the same order.
        spots: The number of rows.
        extra: The number of slots beyond one per row.

    Returns:
        problem: A starting column per row, and the SwapScore of the problem: distance or
            squared distance costs with a share forbidden, a cap or none, groups, pins and
            crossing and spread weights.
    """
    grid = bool(rng.random() < 0.5)
    starts = _points(rng, spots, grid=grid)
    slots = _points(rng, spots + extra, grid=grid)
    raw = np.linalg.norm(slots[None, :, :] - starts[:, None, :], axis=2)
    cols = rng.permutation(spots + extra)[:spots].astype(np.intp)
    move_cost = raw * raw if rng.random() < 0.5 else raw.copy()
    forbidden = rng.random(raw.shape) < FORBIDDEN_SHARE
    forbidden[np.arange(spots), cols] = False
    move_cost[forbidden] = np.inf
    cap = float(np.max(raw) * CAP_SHARE) if rng.random() < 0.3 else math.inf
    score = solver(e8s, "SwapScore")(
        move_cost,
        raw,
        max(cap, float(raw[np.arange(spots), cols].max())),
        starts,
        slots,
        CROSSING_WEIGHTS[int(rng.integers(0, len(CROSSING_WEIGHTS)))],
        SPREAD_WEIGHTS[int(rng.integers(0, len(SPREAD_WEIGHTS)))],
        rng.integers(-1, MAX_GROUP, size=spots).astype(np.intp),
        rng.random(spots) < FROZEN_SHARE,
    )
    return cols, score


def swap_repair(e8s: ModuleType) -> Mapping[str, Output]:
    """Repairs 200 seeded assignments by first-improvement swaps and moves to free slots.

    Returns:
        outputs: The repaired columns of every problem in turn, and each problem's change count.
    """
    rng = e8s.seeded_rng(SEED + 2)
    improve_by_swaps = solver(e8s, "improve_by_swaps")
    columns: list[np.ndarray] = []
    changes: list[int] = []
    for _ in range(SWAP_PROBLEMS):
        spots = int(rng.integers(2, SWAP_MAX_SPOTS + 1))
        cols, score = swap_problem(e8s, rng, spots, int(rng.integers(0, SWAP_MAX_EXTRA + 1)))
        improved, count = improve_by_swaps(cols, score)
        columns.append(np.asarray(improved, dtype=np.int64))
        changes.append(int(count))
    return {"columns": np.concatenate(columns), "changes": np.array(changes, dtype=np.int64)}


# Any: SwapScore comes from the e8s module under test, which has no static type here.
@cache
def _timed_swaps(e8s: ModuleType) -> tuple[np.ndarray, Any]:
    rng = e8s.seeded_rng(SEED + 3)
    while True:
        cols, score = swap_problem(e8s, rng, SWAP_TIMED_SPOTS, SWAP_TIMED_EXTRA)
        if score.crossing_weight and score.spread_weight:
            return cols, score


def swap_repair_timed(e8s: ModuleType) -> Mapping[str, Output]:
    """Repairs one assignment of 30 spots to 35 slots with crossing and spread penalties."""
    cols, score = _timed_swaps(e8s)
    improved, count = solver(e8s, "improve_by_swaps")(cols, score)
    return {"columns": np.asarray(improved, dtype=np.int64), "changes": np.array([int(count)])}


MOVE_CASES = (
    Case(area="forms", name="crossings_on_grid_moves", run=crossings_on_grid_moves),
    Case(area="forms", name="crossings_timed", run=crossings_timed, timed=True),
    Case(area="forms", name="swap_repair", run=swap_repair),
    Case(area="forms", name="swap_repair_timed", run=swap_repair_timed, timed=True),
)
