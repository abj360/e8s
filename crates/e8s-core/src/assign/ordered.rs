//! ordered --- the order-preserving assignment: increasing columns by dynamic programming
//!
//! Row `i` takes a column greater than row `i - 1`'s. The table and its tie rules are numpy's:
//! prefix minima propagate NaN as `np.minimum.accumulate` does, a prefix minimum points at the
//! first column reaching it, and the last row's best column is `np.argmin`'s.
//!
//! Contains:
//!     Combine: how a row's cost joins the best of the rows before it, by sum or by maximum
//!     solve_ordered(): returns increasing columns minimizing the summed or largest cost
//!     has_ordered_assignment(): reports whether increasing allowed columns exist for all rows

use super::dense::{CostMatrix, Costs};
use crate::base::{CoreError, CoreResult, ErrorCode, ErrorKind};

/// Names how a row's cost joins the best total of the rows before it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Combine {
    /// Adds the costs: the assignment with the smallest total.
    Sum,
    /// Keeps the largest cost: the assignment with the smallest largest cost.
    Max,
}

/// Returns numpy's `minimum` of two floats: NaN if either is NaN, else the smaller, `b` on ties.
fn np_minimum(a: f64, b: f64) -> f64 {
    if a < b || a.is_nan() { a } else { b }
}

/// Returns numpy's `maximum` of two floats: NaN if either is NaN, else the larger, `b` on ties.
fn np_maximum(a: f64, b: f64) -> f64 {
    if a > b || a.is_nan() { a } else { b }
}

/// Returns numpy's `argmin`: the first NaN if any, else the first smallest value.
fn np_argmin(values: &[f64]) -> usize {
    let mut best = 0;
    let Some(&first) = values.first() else {
        return 0;
    };
    let mut low = first;
    if low.is_nan() {
        return 0;
    }
    for (at, &value) in values.iter().enumerate().skip(1) {
        if value < low || value.is_nan() {
            low = value;
            best = at;
            if low.is_nan() {
                break;
            }
        }
    }
    best
}

/// Writes one row of the table from the previous row: `next[j]` joins row `i`'s cost at `j`
/// with the smallest previous entry left of `j` (infinity at `j = 0`), and `back[j]` names the
/// first column holding that smallest entry (0 at `j = 0`).
fn next_row<C: Costs>(
    cost: &C,
    i: usize,
    combine: Combine,
    previous: &[f64],
    next: &mut [f64],
    mut back: Option<&mut [usize]>,
) {
    let mut running = f64::INFINITY;
    let mut arg = 0;
    for (j, slot) in next.iter_mut().enumerate() {
        let (best, from) = if j == 0 {
            (f64::INFINITY, 0)
        } else {
            let left = previous[j - 1];
            if j == 1 {
                running = left;
            } else {
                if left < running {
                    arg = j - 1;
                }
                running = np_minimum(running, left);
            }
            (running, arg)
        };
        let here = cost.at(i, j);
        *slot = match combine {
            Combine::Sum => best + here,
            Combine::Max => np_maximum(best, here),
        };
        if let Some(back) = back.as_deref_mut() {
            back[j] = from;
        }
    }
}

/// Fills the table row by row and returns its last row, writing back pointers when asked.
fn last_row<C: Costs>(cost: &C, combine: Combine, mut back: Option<&mut [usize]>) -> Vec<f64> {
    let cols = cost.cols();
    let mut previous: Vec<f64> = (0..cols).map(|j| cost.at(0, j)).collect();
    let mut next = vec![0.0; cols];
    for i in 1..cost.rows() {
        let row = back
            .as_deref_mut()
            .map(|all| &mut all[i * cols..(i + 1) * cols]);
        next_row(cost, i, combine, &previous, &mut next, row);
        std::mem::swap(&mut previous, &mut next);
    }
    previous
}

/// Returns increasing columns minimizing the summed (or largest) cost, by DP in O(n·m).
///
/// Ties go to the smallest column. Returns an empty array when no ordered assignment exists,
/// a matrix with no columns included. `back` is scratch space of at least rows x columns.
///
/// # Errors
///
/// Returns a SchemaError for a NaN cost, or when `back` is shorter than rows x columns.
pub fn solve_ordered(
    cost: &CostMatrix<'_>,
    combine: Combine,
    back: &mut [usize],
) -> CoreResult<Vec<usize>> {
    cost.require_no_nan()?;
    let (rows, cols) = (cost.rows(), cost.cols());
    if rows == 0 || cols == 0 {
        return Ok(Vec::new());
    }
    let cells = rows * cols;
    let Some(back) = back.get_mut(..cells) else {
        return Err(CoreError::new(
            ErrorKind::Schema,
            ErrorCode::Schema,
            format!("ordered matching needs scratch for {cells} back pointers"),
            "pass scratch space of at least rows x columns",
        ));
    };
    let last = last_row(cost, combine, Some(&mut *back));
    let mut col = np_argmin(&last);
    if !last[col].is_finite() {
        return Ok(Vec::new());
    }
    let mut found = vec![0; rows];
    found[rows - 1] = col;
    for i in (1..rows).rev() {
        col = back[i * cols + col];
        found[i - 1] = col;
    }
    Ok(found)
}

/// Reports whether every row of a view can take an increasing column of finite cost, as the
/// summed table's last row holding a finite entry shows.
#[must_use]
pub fn has_ordered_assignment<C: Costs>(cost: &C) -> bool {
    if cost.rows() == 0 || cost.cols() == 0 {
        return cost.rows() == 0;
    }
    last_row(cost, Combine::Sum, None)
        .iter()
        .any(|value| value.is_finite())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn solve(values: &[f64], rows: usize, cols: usize, combine: Combine) -> Vec<usize> {
        let mut back = vec![0; rows * cols];
        let cost = CostMatrix::new(values, rows, cols).unwrap_or_else(|_| unreachable!());
        solve_ordered(&cost, combine, &mut back).unwrap_or_else(|_| unreachable!())
    }

    #[test]
    fn solves_the_docstring_example() {
        assert_eq!(
            solve(&[0.0, 1.0, 5.0, 9.0, 0.0, 1.0], 2, 3, Combine::Sum),
            [0, 1]
        );
    }

    #[test]
    fn ties_go_to_the_smallest_column() {
        assert_eq!(solve(&[1.0; 6], 2, 3, Combine::Sum), [0, 1]);
        assert_eq!(solve(&[1.0; 6], 2, 3, Combine::Max), [0, 1]);
    }

    #[test]
    fn more_rows_than_columns_or_no_columns_give_no_assignment() {
        assert!(solve(&[1.0, 2.0], 2, 1, Combine::Sum).is_empty());
        assert!(solve(&[], 2, 0, Combine::Sum).is_empty());
    }

    #[test]
    fn negative_infinity_poisons_the_table_as_numpy_does() {
        let inf = f64::INFINITY;
        assert!(solve(&[-inf, 0.0, -inf, 0.0], 2, 2, Combine::Sum).is_empty());
        assert_eq!(solve(&[0.0, inf, inf, 0.0], 2, 2, Combine::Max), [0, 1]);
    }

    #[test]
    fn argmin_takes_the_first_nan_or_the_first_smallest() {
        assert_eq!(np_argmin(&[2.0, 1.0, 1.0]), 1);
        assert_eq!(np_argmin(&[2.0, f64::NAN, 0.0]), 1);
        assert_eq!(np_argmin(&[]), 0);
    }

    #[test]
    fn refuses_nan_and_short_scratch() {
        let cost = CostMatrix::new(&[f64::NAN], 1, 1).unwrap_or_else(|_| unreachable!());
        assert!(solve_ordered(&cost, Combine::Sum, &mut [0]).is_err());
        let cost = CostMatrix::new(&[1.0, 2.0], 1, 2).unwrap_or_else(|_| unreachable!());
        assert!(solve_ordered(&cost, Combine::Sum, &mut [0]).is_err());
    }
}
