#!/usr/bin/env python3

"""
test_match_solve_core.py --- tests the rules the compiled core adds to the assignment solvers'
inputs

Contains:
    test_regression_masks_read_any_nonzero_byte_as_true: reads a bool byte other than 0 or 1,
        as numpy allows, as true in an allowed-pair mask and in the pins of a swap repair
"""

import numpy as np

from e8s.choreo.match_solve import SwapScore, improve_by_swaps, is_feasible

ODD_TRUE_BYTES = (2, 254)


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
