#!/usr/bin/env python3

"""
cases_forms.py --- parity cases for the forms area: the assignment solvers of e8s.choreo

Inputs come from `e8s.seeded_rng(SEED)` on the side under test, so the oracle and the working
tree solve the same matrices. The oracle's `solve_sum` is SciPy's `linear_sum_assignment`, so
the dense cases compare the core's choice among equal-cost optima with SciPy's. Each timed
case builds its inputs once per process, so a timed run measures the solvers and not the draw.
Solver outputs are column indices and thresholds taken from the matrix, compared exactly.

Contains:
    outcome(): runs one call and records its result, or the class and code of its error
    forbid(): sets a share of a matrix's costs to infinity
    tie_heavy_matrix(): draws a matrix of integer costs 0 to 3, square for a third of draws
    dense_solver_on_tie_heavy_instances(): solves 10,000 tie-heavy matrices and their transposes
    dense_solver_with_forbidden_pairs(): solves tie-heavy and float matrices with infinite costs
    dense_solver_timed(): solves distance matrices of 300 spots, 200 of 300 and forty 30 x 40
    bottleneck_thresholds(): finds plain and order-preserving thresholds and feasibility
    bottleneck_timed(): finds both thresholds of a 150 x 150 distance matrix
    ordered_solver(): solves increasing-column assignments by total and by largest cost
    ordered_timed(): solves a 300 x 400 increasing-column assignment both ways
    solver_refusals(): records which matrices the min-sum solver refuses, and how
    nan_inputs_raise_schema_errors(): records how every solver meets a NaN input
    ordered_without_columns(): records an ordered solve of rows with no columns
    ordered_combine_names(): records an ordered solve under valid and unknown combine names
    bottleneck_signed_zeros(): finds zero thresholds where every zero cost has one sign
    bottleneck_mixed_zeros(): finds zero thresholds where the zero costs have both signs
    CASES: the forms area's cases, with the crossing and swap repair cases of forms_moves
"""

import math
from collections.abc import Callable, Mapping
from functools import cache
from types import ModuleType

import numpy as np
from pydantic import JsonValue

from tests.parity.cases import Case, Output
from tests.parity.draws import uniform
from tests.parity.forms_moves import FORBIDDEN_SHARE, MOVE_CASES, solver

SEED = 20261204
TIE_INSTANCES = 10_000
TIE_MAX_SIDE = 64
TIE_MAX_COST = 3
SQUARE_SHARE = 1.0 / 3.0
FORBIDDEN_TIE_INSTANCES = 2_000
FORBIDDEN_FLOAT_INSTANCES = 500
FLOAT_MAX_SIDE = 80
FLOAT_MAX_COST = 100.0
REFUSED = -1
FIELD_M = 40.0
TIMED_SQUARE = 300
TIMED_WIDE = (200, 300)
TIMED_SMALL = (30, 40)
TIMED_SMALL_COUNT = 40
THRESHOLD_INSTANCES = 400
THRESHOLD_MAX_SIDE = 24
FEASIBLE_INSTANCES = 600
FEASIBLE_MAX_SIDE = 12
ALLOWED_SHARES = (0.2, 0.5, 0.8)
BOTTLENECK_TIMED_SIDE = 150
ORDERED_INSTANCES = 1_000
ORDERED_MAX_SIDE = 20
ORDERED_TIMED = (300, 400)


def outcome(function: Callable[..., object], *args: object) -> JsonValue:
    """Runs one call and records its result as a list or number, or its error's class and code.

    Args:
        function: The function to call.
        args: Positional arguments of the call.

    Returns:
        outcome: `{"ok": result}`, or `{"error": class name, "code": code or None}`.
    """
    try:
        result = function(*args)
    except Exception as error:
        code = getattr(error, "code", None)
        return {"error": type(error).__name__, "code": None if code is None else str(code)}
    if isinstance(result, tuple):
        return {"ok": [np.asarray(part).tolist() for part in result]}
    return {"ok": np.asarray(result).tolist()}


def tie_heavy_matrix(rng: np.random.Generator) -> np.ndarray:
    """Draws a matrix of integer costs 0 to 3 with 1 to 64 rows and columns, a third square."""
    rows = int(rng.integers(1, TIE_MAX_SIDE + 1))
    cols = rows if rng.random() < SQUARE_SHARE else int(rng.integers(1, TIE_MAX_SIDE + 1))
    return rng.integers(0, TIE_MAX_COST + 1, size=(rows, cols)).astype(np.float64)


def _solve_all(e8s: ModuleType, matrices: list[np.ndarray]) -> dict[str, Output]:
    solve_sum = solver(e8s, "solve_sum")
    columns: list[np.ndarray] = []
    lengths: list[int] = []
    for matrix in matrices:
        for cost in (matrix, np.ascontiguousarray(matrix.T)):
            try:
                found = np.asarray(solve_sum(cost), dtype=np.int64)
            except Exception:
                lengths.append(REFUSED)
                continue
            columns.append(found)
            lengths.append(len(found))
    return {
        "columns": np.concatenate(columns) if columns else np.zeros(0, dtype=np.int64),
        "lengths": np.array(lengths, dtype=np.int64),
    }


def dense_solver_on_tie_heavy_instances(e8s: ModuleType) -> Mapping[str, Output]:
    """Solves 10,000 tie-heavy matrices and the transpose of each.

    Returns:
        outputs: The columns found for every matrix in turn, and how many each matrix gave.
    """
    rng = e8s.seeded_rng(SEED)
    return _solve_all(e8s, [tie_heavy_matrix(rng) for _ in range(TIE_INSTANCES)])


def forbid(rng: np.random.Generator, matrix: np.ndarray) -> np.ndarray:
    """Sets a seeded share of a matrix's costs to infinity, forbidding those pairs."""
    return np.where(rng.random(matrix.shape) < FORBIDDEN_SHARE, np.inf, matrix)


def dense_solver_with_forbidden_pairs(e8s: ModuleType) -> Mapping[str, Output]:
    """Solves tie-heavy and float matrices in which a share of pairs costs infinity.

    Returns:
        outputs: The columns found for every matrix and its transpose, and how many each gave;
            a refused (infeasible) matrix gives -1.
    """
    rng = e8s.seeded_rng(SEED + 1)
    matrices = [forbid(rng, tie_heavy_matrix(rng)) for _ in range(FORBIDDEN_TIE_INSTANCES)]
    for _ in range(FORBIDDEN_FLOAT_INSTANCES):
        shape = rng.integers(1, FLOAT_MAX_SIDE + 1, size=2)
        matrix = uniform(rng, 0.0, FLOAT_MAX_COST, (int(shape[0]), int(shape[1])))
        matrices.append(forbid(rng, matrix))
    return _solve_all(e8s, matrices)


def _distances(rng: np.random.Generator, rows: int, cols: int) -> np.ndarray:
    starts = uniform(rng, -FIELD_M, FIELD_M, (rows, 2))
    slots = uniform(rng, -FIELD_M, FIELD_M, (cols, 2))
    moves = slots[None, :, :] - starts[:, None, :]
    distances: np.ndarray = np.linalg.norm(moves, axis=2)
    return distances


@cache
def _timed_dense(e8s: ModuleType) -> tuple[np.ndarray, ...]:
    rng = e8s.seeded_rng(SEED + 2)
    small = [_distances(rng, *TIMED_SMALL) for _ in range(TIMED_SMALL_COUNT)]
    return (_distances(rng, TIMED_SQUARE, TIMED_SQUARE), _distances(rng, *TIMED_WIDE), *small)


def dense_solver_timed(e8s: ModuleType) -> Mapping[str, Output]:
    """Solves the distance matrices of 300 spots, 200 spots to 300 slots and forty 30 x 40."""
    solve_sum = solver(e8s, "solve_sum")
    found = [np.asarray(solve_sum(cost), dtype=np.int64) for cost in _timed_dense(e8s)]
    return {"columns": np.concatenate(found)}


def _threshold_matrix(rng: np.random.Generator) -> np.ndarray:
    rows = int(rng.integers(0, THRESHOLD_MAX_SIDE + 1))
    cols = int(rng.integers(rows, THRESHOLD_MAX_SIDE + 2))
    if rng.random() < 0.5:
        matrix = rng.integers(0, TIE_MAX_COST + 1, size=(rows, cols)).astype(np.float64)
    else:
        matrix = uniform(rng, 0.0, FLOAT_MAX_COST, (rows, cols))
    return forbid(rng, matrix) if rng.random() < 0.5 else matrix


def bottleneck_thresholds(e8s: ModuleType) -> Mapping[str, Output]:
    """Finds plain and order-preserving thresholds, and the feasibility of allowed-pair masks.

    Returns:
        outputs: The threshold of each matrix without and with order kept, and whether each
            mask (rows above columns and empty ones included) admits a full assignment.
    """
    rng = e8s.seeded_rng(SEED + 3)
    min_max_threshold = solver(e8s, "min_max_threshold")
    is_feasible = solver(e8s, "is_feasible")
    plain: list[float] = []
    ordered: list[float] = []
    for _ in range(THRESHOLD_INSTANCES):
        matrix = _threshold_matrix(rng)
        plain.append(float(min_max_threshold(matrix)))
        ordered.append(float(min_max_threshold(matrix, ordered=True)))
    feasible: list[bool] = []
    for _ in range(FEASIBLE_INSTANCES):
        shape = rng.integers(0, FEASIBLE_MAX_SIDE + 1, size=2)
        share = ALLOWED_SHARES[int(rng.integers(0, len(ALLOWED_SHARES)))]
        feasible.append(bool(is_feasible(rng.random((int(shape[0]), int(shape[1]))) < share)))
    return {
        "plain": np.array(plain, dtype=np.float64),
        "ordered": np.array(ordered, dtype=np.float64),
        "feasible": np.array(feasible, dtype=np.int64),
        "bottleneck_value": [outcome(e8s.bottleneck_value, m) for m in _bottleneck_matrices()],
    }


def _bottleneck_matrices() -> list[list[list[float]]]:
    return [
        [[1.0, 9.0], [2.0, 3.0]],
        [[5.0, 2.0, 7.0], [3.0, 8.0, 4.0]],
        [[math.inf, 1.0], [math.inf, 2.0]],
        [[math.inf, 1.0], [4.0, math.inf]],
        [[2.0, 2.0], [2.0, 2.0]],
    ]


@cache
def _timed_threshold(e8s: ModuleType) -> np.ndarray:
    side = BOTTLENECK_TIMED_SIDE
    return _distances(e8s.seeded_rng(SEED + 4), side, side)


def bottleneck_timed(e8s: ModuleType) -> Mapping[str, Output]:
    """Finds the plain and the order-preserving threshold of a 150 x 150 distance matrix."""
    min_max_threshold = solver(e8s, "min_max_threshold")
    cost = _timed_threshold(e8s)
    found = [min_max_threshold(cost), min_max_threshold(cost, ordered=True)]
    return {"thresholds": np.array(found, dtype=np.float64)}


def ordered_solver(e8s: ModuleType) -> Mapping[str, Output]:
    """Solves increasing-column assignments by total and by largest cost.

    Returns:
        outputs: The columns found for every matrix, by total then by largest cost, and how
            many each gave; no ordered assignment gives 0.
    """
    rng = e8s.seeded_rng(SEED + 5)
    solve_ordered = solver(e8s, "solve_ordered")
    columns: list[np.ndarray] = []
    lengths: list[int] = []
    for _ in range(ORDERED_INSTANCES):
        rows = int(rng.integers(0, ORDERED_MAX_SIDE + 1))
        cols = int(rng.integers(max(rows - 2, 1), ORDERED_MAX_SIDE + 3))
        matrix = rng.integers(0, TIE_MAX_COST + 1, size=(rows, cols)).astype(np.float64)
        if rng.random() < 0.5:
            matrix = forbid(rng, matrix)
        for combine in ("sum", "max"):
            found = np.asarray(solve_ordered(matrix, combine), dtype=np.int64)
            columns.append(found)
            lengths.append(len(found))
    return {"columns": np.concatenate(columns), "lengths": np.array(lengths, dtype=np.int64)}


@cache
def _timed_ordered(e8s: ModuleType) -> np.ndarray:
    return _distances(e8s.seeded_rng(SEED + 6), *ORDERED_TIMED)


def ordered_timed(e8s: ModuleType) -> Mapping[str, Output]:
    """Solves a 300 x 400 increasing-column assignment by total and by largest cost."""
    solve_ordered = solver(e8s, "solve_ordered")
    cost = _timed_ordered(e8s)
    found = [np.asarray(solve_ordered(cost, combine), dtype=np.int64) for combine in ("sum", "max")]
    return {"columns": np.concatenate(found)}


def _refusal_matrices() -> list[np.ndarray]:
    inf, nan = math.inf, math.nan
    matrices = [
        [[nan, 1.0], [1.0, 2.0]],
        [[-inf, 1.0], [1.0, 2.0]],
        [[1.0, inf, nan]],
        [[inf, 1.0], [inf, 2.0]],
        [[inf], [inf]],
        [[inf, inf, inf], [1.0, 2.0, 3.0]],
        [[inf, 1.0], [1.0, inf]],
        [[1e308, 1e308], [1e308, 1e308]],
        [[inf], [1.0]],
    ]
    return [np.array(m, dtype=np.float64) for m in matrices] + [
        np.zeros((0, 3)),
        np.zeros((2, 0)),
    ]


def solver_refusals(e8s: ModuleType) -> Mapping[str, Output]:
    """Records which matrices the min-sum solver refuses, and with which error.

    NaN and negative infinity are invalid costs; rows that cannot all take distinct finite
    columns make the matrix infeasible; positive infinity only forbids a pair.

    Returns:
        outputs: Per matrix, the columns found or the error's class and code.
    """
    solve_sum = solver(e8s, "solve_sum")
    return {"solve_sum": [outcome(solve_sum, m) for m in _refusal_matrices()]}


def nan_inputs_raise_schema_errors(e8s: ModuleType) -> Mapping[str, Output]:
    """Records how each solver meets a NaN cost or point.

    Returns:
        outputs: Per solver, the result or the error's class and code.
    """
    nan = math.nan
    cost = np.array([[1.0, nan, 3.0], [2.0, 1.0, 0.0]])
    point = np.zeros(2)
    moves = np.array([[0.0, 0.0], [nan, 1.0]])
    score = solver(e8s, "SwapScore")(
        cost,
        cost,
        math.inf,
        np.array([[0.0, 0.0], [1.0, 0.0]]),
        np.array([[0.0, 1.0], [1.0, 1.0], [2.0, 1.0]]),
        1.0,
        0.0,
        np.full(2, -1, dtype=np.intp),
        np.zeros(2, dtype=bool),
    )
    improve = solver(e8s, "improve_by_swaps")
    return {
        "solve_ordered": [outcome(solver(e8s, "solve_ordered"), cost)],
        "min_max_threshold": [
            outcome(solver(e8s, "min_max_threshold"), cost),
            outcome(lambda: solver(e8s, "min_max_threshold")(cost, ordered=True)),
        ],
        "bottleneck_value": [outcome(e8s.bottleneck_value, cost)],
        "crossing_mask": [outcome(solver(e8s, "crossing_mask"), point, point, moves, moves)],
        "count_crossings": [outcome(solver(e8s, "count_crossings"), moves, moves[::-1])],
        "improve_by_swaps": [outcome(improve, np.array([0, 2], dtype=np.intp), score)],
    }


def ordered_without_columns(e8s: ModuleType) -> Mapping[str, Output]:
    """Records an ordered solve of rows with no columns, by total and by largest cost.

    Returns:
        outputs: Per call, the result or the error's class and code.
    """
    solve_ordered = solver(e8s, "solve_ordered")
    return {
        "solve_ordered": [
            outcome(solve_ordered, np.zeros((rows, 0)), combine)
            for rows in (1, 2)
            for combine in ("sum", "max")
        ]
    }


COMBINE_NAMES = ("sum", "max", "MAX", "min", "")
# Seeded search result: the smallest total takes columns 0, 1, 2; the smallest largest 1, 2, 3.
COMBINE_COST = ((8.0, 6.0, 7.0, 3.0), (8.0, 1.0, 5.0, 7.0), (8.0, 5.0, 3.0, 3.0))


def ordered_combine_names(e8s: ModuleType) -> Mapping[str, Output]:
    """Records an ordered solve under each name in COMBINE_NAMES, the two valid ones first.

    Returns:
        outputs: Per name, the columns found or the error's class and code.
    """
    solve_ordered = solver(e8s, "solve_ordered")
    cost = np.array(COMBINE_COST)
    return {"solve_ordered": [outcome(solve_ordered, cost, name) for name in COMBINE_NAMES]}


ZERO_SIGNS = ((0.0, 0.0), (-0.0, -0.0), (0.0, -0.0), (-0.0, 0.0))


def _zero_thresholds(e8s: ModuleType, signs: tuple[tuple[float, float], ...]) -> list[JsonValue]:
    min_max_threshold = solver(e8s, "min_max_threshold")
    found: list[JsonValue] = []
    for first, second in signs:
        cost = np.array([[first, 1.0, 3.0], [2.0, second, 3.0]])
        found.extend(repr(float(min_max_threshold(cost, ordered=flag))) for flag in (False, True))
        found.append(repr(float(e8s.bottleneck_value(cost))))
    return found


def bottleneck_signed_zeros(e8s: ModuleType) -> Mapping[str, Output]:
    """Finds zero thresholds where every zero cost has the same sign.

    Returns:
        outputs: Each threshold's text, so the sign of zero is compared.
    """
    return {"thresholds": _zero_thresholds(e8s, ZERO_SIGNS[:2])}


def bottleneck_mixed_zeros(e8s: ModuleType) -> Mapping[str, Output]:
    """Finds zero thresholds where the zero costs have both signs.

    Returns:
        outputs: Each threshold's text, so the sign of zero is compared.
    """
    return {"thresholds": _zero_thresholds(e8s, ZERO_SIGNS[2:])}


CASES = (
    Case(
        area="forms",
        name="dense_solver_on_tie_heavy_instances",
        run=dense_solver_on_tie_heavy_instances,
    ),
    Case(
        area="forms",
        name="dense_solver_with_forbidden_pairs",
        run=dense_solver_with_forbidden_pairs,
    ),
    Case(area="forms", name="dense_solver_timed", run=dense_solver_timed, timed=True),
    Case(area="forms", name="bottleneck_thresholds", run=bottleneck_thresholds),
    Case(area="forms", name="bottleneck_timed", run=bottleneck_timed, timed=True),
    Case(area="forms", name="ordered_solver", run=ordered_solver),
    Case(area="forms", name="ordered_timed", run=ordered_timed, timed=True),
    *MOVE_CASES,
    Case(area="forms", name="solver_refusals", run=solver_refusals),
    Case(
        area="forms",
        name="nan_inputs_raise_schema_errors",
        run=nan_inputs_raise_schema_errors,
    ),
    Case(area="forms", name="ordered_without_columns", run=ordered_without_columns),
    Case(area="forms", name="ordered_combine_names", run=ordered_combine_names),
    Case(area="forms", name="bottleneck_signed_zeros", run=bottleneck_signed_zeros),
    Case(area="forms", name="bottleneck_mixed_zeros", run=bottleneck_mixed_zeros),
)
