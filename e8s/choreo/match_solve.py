"""
match_solve.py --- exact assignment solvers: min-sum, bottleneck, order-preserving, swap repair

Rows are entities and columns are slots, with rows <= columns. An infinite cost forbids a
pair; a NaN cost or point is refused with SchemaError. Every solver is deterministic for a
given matrix and computes in the compiled core.

Contains:
    is_feasible(): reports whether every row can take a distinct allowed column
    solve_sum(): returns the min-sum assignment, SciPy's linear_sum_assignment choice
    min_max_threshold(): returns the smallest achievable largest cost (threshold search)
    solve_ordered(): returns the best assignment whose columns increase with the row
    crossing_mask(): flags which straight moves properly cross one given move
    count_crossings(): counts properly crossing pairs among straight moves
    SwapScore: holds what the swap repair pass scores an assignment by
    improve_by_swaps(): lowers penalties by pairwise swaps and moves to free slots
    IMPROVE_TOL, MAX_SWAP_PASSES: the swap repair's improvement margin and pass cap
"""

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from e8s._core.forms import IMPROVE_TOL as IMPROVE_TOL
from e8s._core.forms import MAX_SWAP_PASSES as MAX_SWAP_PASSES
from e8s._core.forms import count_crossings as count_crossings
from e8s._core.forms import crossing_mask as crossing_mask
from e8s._core.forms import improve_by_swaps as improve_by_swaps
from e8s._core.forms import is_feasible as is_feasible
from e8s._core.forms import min_max_threshold as min_max_threshold
from e8s._core.forms import solve_ordered as solve_ordered
from e8s._core.forms import solve_sum as solve_sum
from e8s.core.types import Points

type FloatArray = npt.NDArray[np.float64]
type IntArray = npt.NDArray[np.intp]
type BoolArray = npt.NDArray[np.bool_]


@dataclass(frozen=True)
class SwapScore:
    """Holds what the swap repair pass scores an assignment by.

    Attributes:
        move_cost: Objective cost per (row, column); infinity forbids.
        raw_cost: Untransformed cost compared against `cap`.
        cap: Largest raw cost allowed, to keep a bottleneck; infinity when unconstrained.
        starts: Row start points.
        slots: Column points.
        crossing_weight: Penalty per crossing.
        spread_weight: Penalty per meter of mean distance from a group's target centroid.
        row_groups: Group index per row; -1 means no group.
        frozen: Rows the pass may not move (pins).
    """

    move_cost: FloatArray
    raw_cost: FloatArray
    cap: float
    starts: Points
    slots: Points
    crossing_weight: float
    spread_weight: float
    row_groups: IntArray
    frozen: BoolArray
