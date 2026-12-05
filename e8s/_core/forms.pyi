"""
forms.pyi --- typing stub of e8s._core.forms, the compiled forms and matching of e8s.choreo

Contains:
    solve_sum(): returns the min-sum assignment, SciPy's choice among equal-cost optima
    is_feasible(): reports whether every row can take a distinct allowed column
    min_max_threshold(): returns the smallest achievable largest cost
    solve_ordered(): returns the best assignment whose columns increase with the row
    crossing_mask(): flags which straight moves properly cross one given move
    count_crossings(): counts properly crossing pairs among straight moves
    improve_by_swaps(): lowers penalties by pairwise swaps and moves to free slots
    IMPROVE_TOL, MAX_SWAP_PASSES: the swap repair's improvement margin and pass cap
"""

from typing import Literal

import numpy as np
import numpy.typing as npt

from e8s.choreo.match_solve import SwapScore
from e8s.core.types import Points

__all__ = [
    "IMPROVE_TOL",
    "MAX_SWAP_PASSES",
    "count_crossings",
    "crossing_mask",
    "improve_by_swaps",
    "is_feasible",
    "min_max_threshold",
    "solve_ordered",
    "solve_sum",
]

IMPROVE_TOL: float
MAX_SWAP_PASSES: int

def solve_sum(cost: npt.ArrayLike) -> npt.NDArray[np.intp]: ...
def is_feasible(allowed: npt.ArrayLike) -> bool: ...
def min_max_threshold(cost: npt.ArrayLike, *, ordered: bool = False) -> float: ...
def solve_ordered(
    cost: npt.ArrayLike, combine: Literal["sum", "max"] = "sum"
) -> npt.NDArray[np.intp]: ...
def crossing_mask(
    p: npt.ArrayLike, q: npt.ArrayLike, starts: Points, ends: Points
) -> npt.NDArray[np.bool_]: ...
def count_crossings(starts: Points, ends: Points) -> int: ...
def improve_by_swaps(
    cols: npt.NDArray[np.intp], score: SwapScore
) -> tuple[npt.NDArray[np.intp], int]: ...
