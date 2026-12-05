#!/usr/bin/env python3

"""
test_parity_forms.py --- gates the compiled core's assignment solvers, crossing checks and swap
repair against the v0.4.0 oracle

Contains:
    test_dense_solver_matches_scipy_on_tie_heavy_instances: picks SciPy's columns among
        equal-cost optima on 10,000 tie-heavy matrices and their transposes, with forbidden
        pairs and on float distances, as fast or faster
    test_bottleneck_threshold_matches_v040: finds the same plain and order-preserving
        thresholds, feasibility and bottleneck values, as fast or faster
    test_regression_mixed_zero_threshold_is_positive: a zero threshold over zero costs of both
        signs is positive zero, where v0.4.0's sign followed numpy's sort
    test_solver_refuses_an_infeasible_matrix_like_v040: refuses exactly the matrices SciPy
        refused, with MatchError for an infeasible one and SchemaError for NaN or -inf costs
    test_ordered_solver_crossings_and_swaps_match_v040: solves increasing-column assignments,
        flags and counts crossings and repairs by swaps as v0.4.0 did, as fast or faster
    test_regression_solvers_refuse_nan_with_schema_error: every solver refuses a NaN cost or
        point with SchemaError
    test_regression_ordered_solve_without_columns_finds_no_assignment: returns no columns where
        v0.4.0 raised numpy's ValueError
    test_regression_ordered_solve_refuses_an_unknown_combine: refuses with SchemaError the
        names v0.4.0 solved as "max", and solves "sum" and "max" as v0.4.0 did
"""

from collections.abc import Callable

import numpy as np

from e8s._core import forms
from e8s.choreo import match_solve
from tests.parity.run import AreaRun

PREFIX = "forms."
DENSE_CASES = (
    "dense_solver_on_tie_heavy_instances",
    "dense_solver_with_forbidden_pairs",
    "dense_solver_timed",
)
THRESHOLD_CASES = ("bottleneck_thresholds", "bottleneck_timed", "bottleneck_signed_zeros")
MIXED_ZEROS = "bottleneck_mixed_zeros"
MOVE_CASES = (
    "ordered_solver",
    "ordered_timed",
    "crossings_on_grid_moves",
    "crossings_timed",
    "swap_repair",
    "swap_repair_timed",
)
REFUSALS = "solver_refusals"
NAN_INPUTS = "nan_inputs_raise_schema_errors"
NO_COLUMNS = "ordered_without_columns"
COMBINE_NAMES = "ordered_combine_names"
VALID_COMBINES = 2
TIE_INSTANCES = 10_000
ORIENTATIONS = 2
# The refusal case's matrices: NaN, -inf and NaN beside +inf are invalid; then three infeasible.
INVALID = 3
INFEASIBLE = 3
SCHEMA = {"error": "SchemaError", "code": "SCHEMA"}
MATCH = {"error": "MatchError", "code": "MATCH"}


def _passed(run: AreaRun, case: str) -> None:
    report = run.reports[f"{PREFIX}{case}"]
    assert report.discrete_mismatches == ()
    assert report.past_gate == ()


def _served(*names: str) -> None:
    for name in names:
        assert getattr(match_solve, name) is getattr(forms, name)


def test_dense_solver_matches_scipy_on_tie_heavy_instances(
    parity_area: Callable[[str], AreaRun],
) -> None:
    _served("solve_sum")
    run = parity_area("forms")
    for case in DENSE_CASES:
        _passed(run, case)
    lengths = run.core[f"{PREFIX}dense_solver_on_tie_heavy_instances"]["lengths"]
    assert isinstance(lengths, np.ndarray)
    assert lengths.shape == (TIE_INSTANCES * ORIENTATIONS,)


def test_bottleneck_threshold_matches_v040(parity_area: Callable[[str], AreaRun]) -> None:
    _served("is_feasible", "min_max_threshold")
    run = parity_area("forms")
    for case in THRESHOLD_CASES:
        _passed(run, case)


def test_regression_mixed_zero_threshold_is_positive(
    parity_area: Callable[[str], AreaRun],
) -> None:
    run = parity_area("forms")
    _passed(run, MIXED_ZEROS)
    found = run.core[f"{PREFIX}{MIXED_ZEROS}"]["thresholds"]
    assert isinstance(found, list)
    assert found
    assert all(text == "0.0" for text in found)


def test_solver_refuses_an_infeasible_matrix_like_v040(
    parity_area: Callable[[str], AreaRun],
) -> None:
    _served("solve_sum")
    run = parity_area("forms")
    _passed(run, REFUSALS)
    oracle = run.oracle[f"{PREFIX}{REFUSALS}"]["solve_sum"]
    core = run.core[f"{PREFIX}{REFUSALS}"]["solve_sum"]
    assert isinstance(oracle, list)
    assert isinstance(core, list)
    assert len(oracle) == len(core)
    refused = [
        i for i, record in enumerate(oracle) if isinstance(record, dict) and "error" in record
    ]
    assert refused == list(range(INVALID + INFEASIBLE))
    assert all(oracle[i] == {"error": "ValueError", "code": None} for i in refused)
    assert core[:INVALID] == [SCHEMA] * INVALID
    assert core[INVALID : INVALID + INFEASIBLE] == [MATCH] * INFEASIBLE
    assert core[INVALID + INFEASIBLE :] == oracle[INVALID + INFEASIBLE :]


def test_ordered_solver_crossings_and_swaps_match_v040(
    parity_area: Callable[[str], AreaRun],
) -> None:
    _served("solve_ordered", "crossing_mask", "count_crossings", "improve_by_swaps")
    run = parity_area("forms")
    for case in MOVE_CASES:
        _passed(run, case)


def test_regression_solvers_refuse_nan_with_schema_error(
    parity_area: Callable[[str], AreaRun],
) -> None:
    run = parity_area("forms")
    _passed(run, NAN_INPUTS)
    outcomes = run.core[f"{PREFIX}{NAN_INPUTS}"]
    for name in (
        "solve_ordered",
        "min_max_threshold",
        "bottleneck_value",
        "crossing_mask",
        "count_crossings",
        "improve_by_swaps",
    ):
        records = outcomes[name]
        assert isinstance(records, list), name
        assert records, name
        assert all(record == SCHEMA for record in records), name


def test_regression_ordered_solve_without_columns_finds_no_assignment(
    parity_area: Callable[[str], AreaRun],
) -> None:
    run = parity_area("forms")
    _passed(run, NO_COLUMNS)
    oracle = run.oracle[f"{PREFIX}{NO_COLUMNS}"]["solve_ordered"]
    core = run.core[f"{PREFIX}{NO_COLUMNS}"]["solve_ordered"]
    assert isinstance(oracle, list)
    assert oracle == [{"error": "ValueError", "code": None}] * len(oracle)
    assert core == [{"ok": []}] * len(oracle)


def test_regression_ordered_solve_refuses_an_unknown_combine(
    parity_area: Callable[[str], AreaRun],
) -> None:
    run = parity_area("forms")
    _passed(run, COMBINE_NAMES)
    oracle = run.oracle[f"{PREFIX}{COMBINE_NAMES}"]["solve_ordered"]
    core = run.core[f"{PREFIX}{COMBINE_NAMES}"]["solve_ordered"]
    assert isinstance(oracle, list)
    assert isinstance(core, list)
    by_sum, by_max = oracle[:VALID_COMBINES]
    assert by_sum != by_max
    assert oracle[VALID_COMBINES:] == [by_max] * (len(oracle) - VALID_COMBINES)
    assert core[:VALID_COMBINES] == oracle[:VALID_COMBINES]
    assert core[VALID_COMBINES:] == [SCHEMA] * (len(oracle) - VALID_COMBINES)
