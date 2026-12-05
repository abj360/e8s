#!/usr/bin/env python3

"""
test_match_solve_core.py --- tests the rules the compiled core adds to the assignment solvers'
inputs

Contains:
    test_regression_masks_read_any_nonzero_byte_as_true: reads a bool byte other than 0 or 1,
        as numpy allows, as true in an allowed-pair mask and in the pins of a swap repair
    test_regression_masks_must_hold_bools: refuses a float or integer mask, or float pins,
        with SchemaError instead of coercing 0.5 to true
    test_regression_indices_must_be_integers_in_range: refuses float or out-of-range unsigned
        columns and groups with SchemaError instead of wrapping 2**64 - 1 to -1, and reads
        integers of any width
"""

import numpy as np
import pytest

from e8s.choreo.match_solve import SwapScore, improve_by_swaps, is_feasible
from e8s.core.errors import SchemaError

ODD_TRUE_BYTES = (2, 254)
LARGEST_UINT64 = np.iinfo(np.uint64).max
STARTS = np.array([[0.0, 0.0], [0.0, 2.0]])
SLOTS = np.array([[2.0, 0.0], [2.0, 2.0]])
FLAT = np.full((2, 2), 2.0)
CROSSED = np.array([1, 0], dtype=np.intp)


def _odd_bools(flags: list[list[int]]) -> np.ndarray:
    """Builds a bool array whose true entries hold bytes other than 1."""
    raw = np.array(flags, dtype=np.uint8)
    return raw.view(np.bool_)


def test_regression_masks_read_any_nonzero_byte_as_true() -> None:
    for byte in ODD_TRUE_BYTES:
        allowed = _odd_bools([[byte, 0], [0, byte]])
        assert allowed.view(np.uint8).max() == byte
        assert is_feasible(allowed)
        assert not is_feasible(_odd_bools([[byte, 0], [byte, 0]]))
        starts = np.array([[0.0, 0.0], [0.0, 2.0]])
        slots = np.array([[2.0, 0.0], [2.0, 2.0]])
        flat = np.full((2, 2), 2.0)
        groups = np.full(2, -1, dtype=np.intp)
        free = SwapScore(
            flat, flat, np.inf, starts, slots, 1.0, 0.0, groups, _odd_bools([[0, 0]])[0]
        )
        pinned = SwapScore(
            flat, flat, np.inf, starts, slots, 1.0, 0.0, groups, _odd_bools([[byte, 0]])[0]
        )
        crossed = np.array([1, 0], dtype=np.intp)
        assert improve_by_swaps(crossed, free)[0].tolist() == [0, 1]
        assert improve_by_swaps(crossed, pinned)[0].tolist() == [1, 0]


def _score(groups: np.ndarray, frozen: np.ndarray) -> SwapScore:
    """Builds the score of two crossing moves of equal cost, penalizing crossings."""
    return SwapScore(FLAT, FLAT, np.inf, STARTS, SLOTS, 1.0, 0.0, groups, frozen)


def test_regression_masks_must_hold_bools() -> None:
    for mask in (np.array([[0.5, 0.0], [0.0, 1.0]]), np.array([[1, 0], [0, 1]])):
        with pytest.raises(SchemaError, match="the allowed-pair mask must hold bools"):
            is_feasible(mask)
    assert is_feasible([[True, False], [False, True]])
    score = _score(np.full(2, -1, dtype=np.intp), np.array([0.5, 0.0]))
    with pytest.raises(SchemaError, match="frozen must hold bools"):
        improve_by_swaps(CROSSED, score)


def test_regression_indices_must_be_integers_in_range() -> None:
    free = np.zeros(2, dtype=bool)
    wrapping = _score(np.array([LARGEST_UINT64, 0], dtype=np.uint64), free)
    with pytest.raises(SchemaError, match="row_groups holds an integer past"):
        improve_by_swaps(CROSSED, wrapping)
    with pytest.raises(SchemaError, match="row_groups must hold integers"):
        improve_by_swaps(CROSSED, _score(np.array([-1.0, -1.0]), free))
    ungrouped = _score(np.full(2, -1, dtype=np.int8), free)
    with pytest.raises(SchemaError, match="cols holds an integer past"):
        improve_by_swaps(np.array([LARGEST_UINT64, 0], dtype=np.uint64), ungrouped)
    with pytest.raises(SchemaError, match="cols must hold integers"):
        improve_by_swaps(np.array([1.0, 0.0]), ungrouped)
    narrow = _score(np.array([3, 3], dtype=np.uint8), free)
    assert improve_by_swaps(CROSSED.astype(np.int32), narrow)[0].tolist() == [0, 1]
    assert improve_by_swaps(CROSSED.astype(np.uint16), ungrouped)[0].tolist() == [0, 1]
