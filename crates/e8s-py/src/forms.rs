//! forms --- bindings of the forms area: the assignment solvers, crossing checks and swap
//! repair of matching, which fill `e8s._core.forms`
//!
//! Contains:
//!     arrays: reads cost matrices, masks, points and indices, and allocates through numpy
//!     solve_sum(): returns the min-sum assignment, SciPy's choice among equal-cost optima
//!     is_feasible(): reports whether every row can take a distinct allowed column
//!     min_max_threshold(): returns the smallest achievable largest cost
//!     solve_ordered(): returns the best assignment whose columns increase with the row
//!     crossing_mask(): flags which straight moves properly cross one given move
//!     count_crossings(): counts properly crossing pairs among straight moves
//!     improve_by_swaps(): lowers penalties by pairwise swaps and moves to free slots
//!     add_all(): adds every public function and constant of the forms area to a module

mod arrays;

use std::panic::AssertUnwindSafe;

use e8s_core::assign::bottleneck;
use e8s_core::assign::dense::{self, CostMatrix};
use e8s_core::assign::ordered::{self, Combine};
use e8s_core::choreo::matching::solve::{self, require_no_nan_points};
use e8s_core::choreo::matching::swaps::{self, IMPROVE_TOL, MAX_SWAP_PASSES, SwapScore};
use e8s_core::geo::numeric::Point;
use numpy::{PyArray1, PyArrayMethods};
use pyo3::intern;
use pyo3::prelude::*;

use crate::errors::guard;
use arrays::{Read, index_array, read, schema_error, scratch};

const FLOAT: &str = "float64";
const BOOL: &str = "bool_";
const INTP: &str = "intp";
const UINTP: &str = "uintp";

fn costs<'py>(obj: &Bound<'py, PyAny>) -> PyResult<(Read<'py, f64>, usize, usize)> {
    let matrix = read::<f64>(obj, FLOAT)?;
    let (rows, cols) = matrix.matrix_shape("the cost matrix")?;
    Ok((matrix, rows, cols))
}

fn points<'py>(obj: &Bound<'py, PyAny>, what: &str) -> PyResult<(Read<'py, f64>, usize)> {
    let read = read::<f64>(obj, FLOAT)?;
    let count = read.points_count(what)?;
    Ok((read, count))
}

fn as_points(values: &[f64]) -> &[Point] {
    values.as_chunks::<2>().0
}

/// Returns the column for each row minimizing the total cost; needs a feasible matrix.
///
/// A matrix with more rows than columns is solved transposed, and the result lists the column
/// of each assigned row in row order. Among equal-cost optima the choice is SciPy's
/// `linear_sum_assignment`'s. An infinite cost forbids a pair.
///
/// >>> import numpy as np
/// >>> from e8s._core.forms import solve_sum
/// >>> solve_sum(np.array([[1.0, 5.0], [1.0, 2.0]])).tolist()
/// [0, 1]
#[pyfunction]
fn solve_sum<'py>(cost: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyArray1<isize>>> {
    let (matrix, rows, cols) = costs(cost)?;
    let found = {
        let view = matrix.array.try_readonly()?;
        let values = view.as_slice()?;
        guard("solve_sum", || {
            dense::solve_sum(&CostMatrix::new(values, rows, cols)?)
        })?
    };
    index_array(cost.py(), found)
}

/// Reports whether every row can take a distinct allowed column.
///
/// >>> import numpy as np
/// >>> from e8s._core.forms import is_feasible
/// >>> is_feasible(np.array([[True, False], [True, False]]))
/// False
#[pyfunction]
fn is_feasible(allowed: &Bound<'_, PyAny>) -> PyResult<bool> {
    let mask = read::<bool>(allowed, BOOL)?;
    let (rows, cols) = mask.matrix_shape("the allowed-pair mask")?;
    let view = mask.array.try_readonly()?;
    let flags = view.as_slice()?;
    guard("is_feasible", || bottleneck::is_feasible(flags, rows, cols))
}

/// Returns the smallest t such that a full assignment uses only costs <= t.
///
/// Binary search over the sorted unique finite costs, testing each threshold for a full
/// assignment (bipartite feasibility, or the order-preserving DP when `ordered`).
///
/// >>> import numpy as np
/// >>> from e8s._core.forms import min_max_threshold
/// >>> min_max_threshold(np.array([[1.0, 9.0], [2.0, 3.0]]))
/// 3.0
#[pyfunction]
#[pyo3(signature = (cost, *, ordered = false))]
fn min_max_threshold(cost: &Bound<'_, PyAny>, ordered: bool) -> PyResult<f64> {
    let (matrix, rows, cols) = costs(cost)?;
    let buffer = scratch::<f64>(cost.py(), rows.saturating_mul(cols), FLOAT)?;
    let view = matrix.array.try_readonly()?;
    let values = view.as_slice()?;
    let mut work = buffer.try_readwrite()?;
    let found = work.as_slice_mut()?;
    guard(
        "min_max_threshold",
        AssertUnwindSafe(|| {
            bottleneck::min_max_threshold(&CostMatrix::new(values, rows, cols)?, ordered, found)
        }),
    )
}

/// Returns increasing columns minimizing the summed (or largest) cost, by DP in O(n·m).
///
/// `combine` is "sum" or "max". Ties go to the smallest column. Returns an empty array when no
/// ordered assignment exists.
///
/// >>> import numpy as np
/// >>> from e8s._core.forms import solve_ordered
/// >>> solve_ordered(np.array([[0.0, 1.0, 5.0], [9.0, 0.0, 1.0]])).tolist()
/// [0, 1]
#[pyfunction]
#[pyo3(signature = (cost, combine = "sum"))]
fn solve_ordered<'py>(
    cost: &Bound<'py, PyAny>,
    combine: &str,
) -> PyResult<Bound<'py, PyArray1<isize>>> {
    let py = cost.py();
    let combine = match combine {
        "sum" => Combine::Sum,
        "max" => Combine::Max,
        other => {
            return Err(schema_error(
                py,
                format!("combine must be 'sum' or 'max', got {other:?}"),
                "pass combine='sum' for the smallest total or 'max' for the smallest largest cost",
            ));
        }
    };
    let (matrix, rows, cols) = costs(cost)?;
    let buffer = scratch::<usize>(py, rows.saturating_mul(cols), UINTP)?;
    let found = {
        let view = matrix.array.try_readonly()?;
        let values = view.as_slice()?;
        let mut work = buffer.try_readwrite()?;
        let back = work.as_slice_mut()?;
        guard(
            "solve_ordered",
            AssertUnwindSafe(|| {
                ordered::solve_ordered(&CostMatrix::new(values, rows, cols)?, combine, back)
            }),
        )?
    };
    index_array(py, found)
}

/// Flags moves starts[i]→ends[i] that properly cross the move p→q.
///
/// A proper crossing meets strictly inside both moves; touching ends, shared endpoints,
/// collinear overlaps and zero-length moves do not count.
///
/// >>> import numpy as np
/// >>> from e8s._core.forms import crossing_mask
/// >>> crossing_mask(np.array([0.0, 0.0]), np.array([2.0, 2.0]),
/// ...     np.array([[0.0, 2.0]]), np.array([[2.0, 0.0]])).tolist()
/// [True]
#[pyfunction]
fn crossing_mask<'py>(
    p: &Bound<'py, PyAny>,
    q: &Bound<'py, PyAny>,
    starts: &Bound<'py, PyAny>,
    ends: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray1<bool>>> {
    let py = p.py();
    let (p, q) = (
        read::<f64>(p, FLOAT)?.point("p")?,
        read::<f64>(q, FLOAT)?.point("q")?,
    );
    let (starts, ends, count) = moves(starts, ends)?;
    let mut flags = vec![false; count];
    {
        let (starts, ends) = (starts.array.try_readonly()?, ends.array.try_readonly()?);
        let (starts, ends) = (as_points(starts.as_slice()?), as_points(ends.as_slice()?));
        guard(
            "crossing_mask",
            AssertUnwindSafe(|| {
                require_no_nan_points(&[p, q], "move")?;
                require_no_nan_points(starts, "start")?;
                require_no_nan_points(ends, "end")?;
                solve::crossing_mask(p, q, starts, ends, &mut flags);
                Ok(())
            }),
        )?;
    }
    Ok(PyArray1::from_vec(py, flags))
}

type Moves<'py> = (Read<'py, f64>, Read<'py, f64>, usize);

fn moves<'py>(starts: &Bound<'py, PyAny>, ends: &Bound<'py, PyAny>) -> PyResult<Moves<'py>> {
    let (starts, count) = points(starts, "starts")?;
    let (ends, end_count) = points(ends, "ends")?;
    if end_count != count {
        return Err(schema_error(
            starts.array.py(),
            format!("{count} starts but {end_count} ends"),
            "pass one end per start",
        ));
    }
    Ok((starts, ends, count))
}

/// Counts pairs of straight moves that properly cross.
///
/// >>> import numpy as np
/// >>> from e8s._core.forms import count_crossings
/// >>> count_crossings(np.array([[0.0, 0.0], [0.0, 2.0]]), np.array([[2.0, 2.0], [2.0, 0.0]]))
/// 1
#[pyfunction]
fn count_crossings(starts: &Bound<'_, PyAny>, ends: &Bound<'_, PyAny>) -> PyResult<usize> {
    let (starts, ends, _) = moves(starts, ends)?;
    let (starts, ends) = (starts.array.try_readonly()?, ends.array.try_readonly()?);
    let (starts, ends) = (as_points(starts.as_slice()?), as_points(ends.as_slice()?));
    guard("count_crossings", || {
        require_no_nan_points(starts, "start")?;
        require_no_nan_points(ends, "end")?;
        Ok(solve::count_crossings(starts, ends))
    })
}

/// Lowers cost plus crossing and spread penalties by first-improvement swaps.
///
/// Each pass tries every pair swap, then every move to a free slot, in index order, and
/// keeps a change only when the penalized score drops. Stops when a pass changes nothing,
/// or after MAX_SWAP_PASSES passes. `score` is a `SwapScore`.
///
/// Returns:
///     improved: New column per row.
///     changes: Number of accepted swaps and moves.
///
/// >>> import numpy as np
/// >>> from e8s._core.forms import improve_by_swaps
/// >>> from e8s.choreo.match_solve import SwapScore
/// >>> starts = np.array([[0.0, 0.0], [0.0, 2.0]])
/// >>> slots = np.array([[2.0, 0.0], [2.0, 2.0]])
/// >>> flat = np.full((2, 2), 2.0)
/// >>> score = SwapScore(flat, flat, np.inf, starts, slots, 1.0, 0.0,
/// ...     np.full(2, -1, dtype=np.intp), np.zeros(2, dtype=bool))
/// >>> improve_by_swaps(np.array([1, 0], dtype=np.intp), score)[0].tolist()
/// [0, 1]
#[pyfunction]
fn improve_by_swaps<'py>(
    cols: &Bound<'py, PyAny>,
    score: &Bound<'py, PyAny>,
) -> PyResult<(Bound<'py, PyArray1<isize>>, usize)> {
    let py = cols.py();
    let field = |name: &str| score.getattr(name);
    let cols = read::<isize>(cols, INTP)?;
    let (move_cost, rows, slots) = costs(&field("move_cost")?)?;
    let (raw_cost, raw_rows, raw_slots) = costs(&field("raw_cost")?)?;
    let (starts, _) = points(&field("starts")?, "starts")?;
    let (slot_points, _) = points(&field("slots")?, "slots")?;
    let groups = read::<i64>(&field("row_groups")?, "int64")?;
    let frozen = read::<bool>(&field("frozen")?, BOOL)?;
    let cap: f64 = field("cap")?.extract()?;
    let crossing_weight: f64 = field("crossing_weight")?.extract()?;
    let spread_weight: f64 = field("spread_weight")?.extract()?;
    let cols_view = cols.array.try_readonly()?;
    let columns: Vec<usize> = cols_view
        .as_slice()?
        .iter()
        .map(|&col| usize::try_from(col))
        .collect::<Result<_, _>>()
        .map_err(|_| {
            schema_error(
                py,
                "a column index is negative".to_owned(),
                "give each row the index of a slot",
            )
        })?;
    let views = (
        move_cost.array.try_readonly()?,
        raw_cost.array.try_readonly()?,
        starts.array.try_readonly()?,
        slot_points.array.try_readonly()?,
        groups.array.try_readonly()?,
        frozen.array.try_readonly()?,
    );
    let (move_values, raw_values) = (views.0.as_slice()?, views.1.as_slice()?);
    let (start_values, slot_values) = (views.2.as_slice()?, views.3.as_slice()?);
    let (row_groups, frozen) = (views.4.as_slice()?, views.5.as_slice()?);
    let (improved, changes) = guard("improve_by_swaps", || {
        let score = SwapScore {
            move_cost: CostMatrix::new(move_values, rows, slots)?,
            raw_cost: CostMatrix::new(raw_values, raw_rows, raw_slots)?,
            cap,
            starts: as_points(start_values),
            slots: as_points(slot_values),
            crossing_weight,
            spread_weight,
            row_groups,
            frozen,
        };
        swaps::improve_by_swaps(&columns, &score)
    })?;
    Ok((index_array(py, improved)?, changes))
}

/// Adds every public function and constant of the forms area to a module.
///
/// # Errors
///
/// Returns the error of adding a function or constant.
pub fn add_all(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(solve_sum, module)?)?;
    module.add_function(wrap_pyfunction!(is_feasible, module)?)?;
    module.add_function(wrap_pyfunction!(min_max_threshold, module)?)?;
    module.add_function(wrap_pyfunction!(solve_ordered, module)?)?;
    module.add_function(wrap_pyfunction!(crossing_mask, module)?)?;
    module.add_function(wrap_pyfunction!(count_crossings, module)?)?;
    module.add_function(wrap_pyfunction!(improve_by_swaps, module)?)?;
    module.add(intern!(module.py(), "IMPROVE_TOL"), IMPROVE_TOL)?;
    module.add(intern!(module.py(), "MAX_SWAP_PASSES"), MAX_SWAP_PASSES)
}
