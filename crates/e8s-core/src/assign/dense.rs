//! dense --- the min-sum assignment solver: SciPy's rectangular shortest augmenting path
//!
//! `solve_sum` is SciPy 1.18.1's `linear_sum_assignment` (`rectangular_lsap.cpp`, after
//! D. F. Crouse, "On implementing 2D rectangular assignment algorithms", IEEE TAES 52(4),
//! 2016), translated step for step: a tall matrix is solved transposed, the dual variables and
//! the path search visit columns in the same order, and ties resolve the same way, so among
//! equal-cost optima it returns SciPy's choice. An infinite cost forbids a pair.
//!
//! Contains:
//!     Costs: reads one cost by row and column, so a view needs no copy of the matrix
//!     CostMatrix: a row-major matrix of costs, borrowed
//!     CostMatrix::new(): checks that a slice holds rows x columns costs
//!     CostMatrix::require_no_nan(): refuses a NaN cost with a SchemaError
//!     solve_sum(): returns the column of each row in a min-sum assignment
//!     assignment(): returns the column of each row of a wide or square view, or None

// The solver is translated from SciPy, whose licence asks that its notice stay with the code:
//
// Copyright (c) 2001-2002 Enthought, Inc. 2003, SciPy Developers.
// All rights reserved.
//
// Redistribution and use in source and binary forms, with or without modification, are
// permitted provided that the following conditions are met:
//
// 1. Redistributions of source code must retain the above copyright notice, this list of
//    conditions and the following disclaimer.
//
// 2. Redistributions in binary form must reproduce the above copyright notice, this list of
//    conditions and the following disclaimer in the documentation and/or other materials
//    provided with the distribution.
//
// 3. Neither the name of the copyright holder nor the names of its contributors may be used
//    to endorse or promote products derived from this software without specific prior
//    written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS
// OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF
// MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE
// COPYRIGHT OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
// EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
// SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION)
// HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR
// TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
// SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

use crate::base::{CoreError, CoreResult, ErrorCode, ErrorKind};

/// Marks a column or row that has no partner yet (SciPy's -1).
const NONE: usize = usize::MAX;

/// Reads one cost by row and column, so a transposed or thresholded view needs no copy.
pub trait Costs {
    /// Returns the number of rows.
    fn rows(&self) -> usize;
    /// Returns the number of columns.
    fn cols(&self) -> usize;
    /// Returns the cost of pairing row `i` with column `j`.
    fn at(&self, i: usize, j: usize) -> f64;
    /// Returns row `i` as a slice when the view stores it so; the solver then reads it directly.
    fn row(&self, i: usize) -> Option<&[f64]> {
        let _ = i;
        None
    }
}

/// Holds a row-major matrix of costs, borrowed from its caller.
#[derive(Clone, Copy, Debug)]
pub struct CostMatrix<'a> {
    values: &'a [f64],
    rows: usize,
    cols: usize,
}

impl<'a> CostMatrix<'a> {
    /// Checks that `values` holds `rows` x `cols` costs, row after row.
    ///
    /// # Errors
    ///
    /// Returns a SchemaError when the slice's length is not `rows * cols`.
    pub fn new(values: &'a [f64], rows: usize, cols: usize) -> CoreResult<Self> {
        if rows.checked_mul(cols) != Some(values.len()) {
            return Err(CoreError::new(
                ErrorKind::Schema,
                ErrorCode::Schema,
                format!("a {rows} x {cols} cost matrix needs {rows} * {cols} costs"),
                "pass one cost per row and column, row after row",
            )
            .with_context("values", i64::try_from(values.len()).unwrap_or(i64::MAX)));
        }
        Ok(Self { values, rows, cols })
    }

    /// Returns the costs, row after row.
    #[must_use]
    pub const fn values(&self) -> &'a [f64] {
        self.values
    }

    /// Refuses a NaN cost, naming the first one in row-major order.
    ///
    /// # Errors
    ///
    /// Returns a SchemaError naming the row and column of the first NaN.
    pub fn require_no_nan(&self) -> CoreResult<()> {
        self.require_none(f64::is_nan)
    }

    /// Refuses the first cost, in row-major order, that `invalid` flags.
    fn require_none(&self, invalid: impl Fn(f64) -> bool) -> CoreResult<()> {
        let Some(at) = self.values.iter().position(|&value| invalid(value)) else {
            return Ok(());
        };
        let (row, col) = (at / self.cols, at % self.cols);
        let what = if self.values[at].is_nan() {
            "NaN"
        } else {
            "negative infinity"
        };
        Err(CoreError::new(
            ErrorKind::Schema,
            ErrorCode::Schema,
            format!("the cost at row {row}, column {col} is {what}"),
            "give every pair a number, or positive infinity to forbid the pair",
        )
        .with_context("row", i64::try_from(row).unwrap_or(i64::MAX))
        .with_context("column", i64::try_from(col).unwrap_or(i64::MAX)))
    }
}

impl Costs for CostMatrix<'_> {
    fn rows(&self) -> usize {
        self.rows
    }

    fn cols(&self) -> usize {
        self.cols
    }

    #[inline]
    fn at(&self, i: usize, j: usize) -> f64 {
        self.values[i * self.cols + j]
    }

    fn row(&self, i: usize) -> Option<&[f64]> {
        self.values.get(i * self.cols..(i + 1) * self.cols)
    }
}

/// Reads a cost matrix transposed, as SciPy solves a matrix with more rows than columns.
struct Transposed<'a> {
    cost: CostMatrix<'a>,
}

impl Costs for Transposed<'_> {
    fn rows(&self) -> usize {
        self.cost.cols()
    }

    fn cols(&self) -> usize {
        self.cost.rows()
    }

    #[inline]
    fn at(&self, i: usize, j: usize) -> f64 {
        self.cost.at(j, i)
    }
}

/// Holds one column's search state: its index, its dual variable, the row the shortest path
/// so far reaches it from and the row it is paired with.
#[derive(Clone, Copy)]
struct Column {
    col: usize,
    v: f64,
    path: usize,
    row4col: usize,
}

/// Holds the search state of the shortest augmenting path solver.
///
/// Columns, and their shortest path costs, are stored in the order SciPy's `remaining` list
/// visits them, so the path search walks them front to back; a column the search takes is
/// swapped behind the remaining ones, as SciPy moves the last remaining column into its place.
struct Search {
    u: Vec<f64>,
    col4row: Vec<usize>,
    sr: Vec<bool>,
    columns: Vec<Column>,
    shortest: Vec<f64>,
    position: Vec<usize>,
    taken: Vec<usize>,
}

/// Relaxes the remaining columns through row `i` and returns the shortest path cost among them
/// and its position; among equally short columns a free one wins, since it ends the path.
fn scan(
    columns: &mut [Column],
    shortest: &mut [f64],
    i: usize,
    (min_val, ui): (f64, f64),
    cost_at: impl Fn(usize) -> f64,
) -> (f64, usize) {
    let mut index = NONE;
    let mut lowest = f64::INFINITY;
    for (it, (column, best)) in columns.iter_mut().zip(shortest.iter_mut()).enumerate() {
        let r = min_val + cost_at(column.col) - ui - column.v;
        if r < *best {
            column.path = i;
            *best = r;
        }
        if *best < lowest || (*best == lowest && column.row4col == NONE) {
            lowest = *best;
            index = it;
        }
    }
    (lowest, index)
}

impl Search {
    /// Starts with no pairs and the columns in descending order, as SciPy fills `remaining`
    /// (so a constant matrix gets the identity assignment).
    fn new(nr: usize, nc: usize) -> Self {
        Self {
            u: vec![0.0; nr],
            col4row: vec![NONE; nr],
            sr: vec![false; nr],
            columns: (0..nc)
                .rev()
                .map(|col| Column {
                    col,
                    v: 0.0,
                    path: NONE,
                    row4col: NONE,
                })
                .collect(),
            shortest: vec![f64::INFINITY; nc],
            position: (0..nc).rev().collect(),
            taken: Vec::with_capacity(nc),
        }
    }

    fn swap(&mut self, a: usize, b: usize) {
        self.columns.swap(a, b);
        self.shortest.swap(a, b);
        self.position[self.columns[a].col] = a;
        self.position[self.columns[b].col] = b;
    }

    /// Undoes the last search's swaps, newest first, so the columns are back in descending
    /// order, and resets every shortest path cost and visited row.
    fn restart(&mut self) {
        let last = self.columns.len().saturating_sub(1);
        while let Some(index) = self.taken.pop() {
            self.swap(index, last - self.taken.len());
        }
        self.shortest.fill(f64::INFINITY);
        self.sr.fill(false);
    }

    /// Finds the shortest augmenting path from row `i`: its sink column, its length and how
    /// many columns it left unvisited, or None when every remaining column costs infinity.
    fn augmenting_path<C: Costs>(&mut self, cost: &C, mut i: usize) -> Option<(usize, f64, usize)> {
        let mut min_val = 0.0_f64;
        let mut num_remaining = self.columns.len();
        self.restart();
        loop {
            self.sr[i] = true;
            let duals = (min_val, self.u[i]);
            let columns = &mut self.columns[..num_remaining];
            let shortest = &mut self.shortest[..num_remaining];
            let (lowest, index) = match cost.row(i) {
                Some(row) => scan(columns, shortest, i, duals, |j| row[j]),
                None => scan(columns, shortest, i, duals, |j| cost.at(i, j)),
            };
            min_val = lowest;
            if min_val == f64::INFINITY || index == NONE {
                return None;
            }
            num_remaining -= 1;
            self.swap(index, num_remaining);
            self.taken.push(index);
            let taken = self.columns[num_remaining];
            match taken.row4col {
                NONE => return Some((taken.col, min_val, num_remaining)),
                row => i = row,
            }
        }
    }

    /// Updates the dual variables after a path of length `min_val` from `cur_row`; the columns
    /// the path search took are those from `unvisited` on.
    fn update_duals(&mut self, cur_row: usize, min_val: f64, unvisited: usize) {
        self.u[cur_row] += min_val;
        for i in 0..self.u.len() {
            if self.sr[i] && i != cur_row {
                self.u[i] += min_val - self.shortest[self.position[self.col4row[i]]];
            }
        }
        let taken = self.columns[unvisited..].iter_mut();
        for (column, &best) in taken.zip(&self.shortest[unvisited..]) {
            column.v -= min_val - best;
        }
    }

    /// Flips the pairs along the path that ends at `sink`, back to `cur_row`.
    fn augment(&mut self, cur_row: usize, sink: usize) {
        let mut j = sink;
        loop {
            let column = &mut self.columns[self.position[j]];
            let i = column.path;
            column.row4col = i;
            std::mem::swap(&mut self.col4row[i], &mut j);
            if i == cur_row {
                return;
            }
        }
    }
}

/// Returns the column of each row of a view with no more rows than columns, in a min-sum
/// assignment, or None when no full assignment has a finite cost.
#[must_use]
pub fn assignment<C: Costs>(cost: &C) -> Option<Vec<usize>> {
    let (nr, nc) = (cost.rows(), cost.cols());
    let mut search = Search::new(nr, nc);
    for cur_row in 0..nr {
        let (sink, min_val, unvisited) = search.augmenting_path(cost, cur_row)?;
        search.update_duals(cur_row, min_val, unvisited);
        search.augment(cur_row, sink);
    }
    Some(search.col4row)
}

fn infeasible(rows: usize, cols: usize) -> CoreError {
    CoreError::new(
        ErrorKind::Match,
        ErrorCode::Match,
        "no full assignment exists for this cost matrix",
        "give every row a distinct column with a finite cost, or forbid fewer pairs",
    )
    .with_context("rows", i64::try_from(rows).unwrap_or(i64::MAX))
    .with_context("columns", i64::try_from(cols).unwrap_or(i64::MAX))
}

/// Returns the column for each row minimizing the total cost; needs a feasible matrix.
///
/// A matrix with more rows than columns is solved transposed, and the result lists the column
/// of each assigned row in row order. An empty matrix gives no columns.
///
/// # Errors
///
/// Returns a SchemaError for a NaN or negative infinite cost, and a MatchError when no full
/// assignment has a finite cost.
pub fn solve_sum(cost: &CostMatrix<'_>) -> CoreResult<Vec<usize>> {
    let (rows, cols) = (cost.rows, cost.cols);
    if rows == 0 || cols == 0 {
        return Ok(Vec::new());
    }
    cost.require_none(|value| value.is_nan() || value == f64::NEG_INFINITY)?;
    if rows <= cols {
        return assignment(cost).ok_or_else(|| infeasible(rows, cols));
    }
    let row4col = assignment(&Transposed { cost: *cost }).ok_or_else(|| infeasible(rows, cols))?;
    let mut pairs: Vec<(usize, usize)> = row4col
        .into_iter()
        .enumerate()
        .map(|(col, row)| (row, col))
        .collect();
    pairs.sort_unstable();
    Ok(pairs.into_iter().map(|(_, col)| col).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn solve(values: &[f64], rows: usize, cols: usize) -> CoreResult<Vec<usize>> {
        solve_sum(&CostMatrix::new(values, rows, cols)?)
    }

    #[test]
    fn solves_the_docstring_example() {
        assert_eq!(solve(&[1.0, 5.0, 1.0, 2.0], 2, 2), Ok(vec![0, 1]));
    }

    #[test]
    fn a_constant_matrix_gets_the_identity() {
        assert_eq!(solve(&[1.0; 9], 3, 3), Ok(vec![0, 1, 2]));
        assert_eq!(solve(&[0.0; 6], 2, 3), Ok(vec![0, 1]));
    }

    #[test]
    fn a_tall_matrix_lists_the_columns_of_assigned_rows_in_row_order() {
        let inf = f64::INFINITY;
        assert_eq!(solve(&[inf, 1.0], 2, 1), Ok(vec![0]));
        assert_eq!(solve(&[3.0, 1.0, 2.0, 0.0, 9.0, 9.0], 3, 2), Ok(vec![1, 0]));
    }

    #[test]
    fn an_empty_matrix_gives_no_columns() {
        assert_eq!(solve(&[], 0, 3), Ok(vec![]));
        assert_eq!(solve(&[], 2, 0), Ok(vec![]));
    }

    #[test]
    fn infinity_forbids_a_pair_and_refuses_an_infeasible_matrix() {
        let inf = f64::INFINITY;
        assert_eq!(solve(&[inf, 1.0, 1.0, inf], 2, 2), Ok(vec![1, 0]));
        let Err(err) = solve(&[inf, 1.0, inf, 2.0], 2, 2) else {
            unreachable!("an infeasible matrix was solved");
        };
        assert_eq!(
            (err.kind(), err.code()),
            (ErrorKind::Match, ErrorCode::Match)
        );
    }

    #[test]
    fn nan_and_negative_infinity_are_schema_errors() {
        for bad in [f64::NAN, f64::NEG_INFINITY] {
            let Err(err) = solve(&[1.0, 2.0, 3.0, bad], 2, 2) else {
                unreachable!("{bad} was accepted");
            };
            assert_eq!(
                (err.kind(), err.code()),
                (ErrorKind::Schema, ErrorCode::Schema)
            );
            assert!(err.message().contains("row 1, column 1"));
        }
    }

    #[test]
    fn a_short_slice_is_refused() {
        assert!(CostMatrix::new(&[1.0], 2, 2).is_err());
        assert!(CostMatrix::new(&[], usize::MAX, 2).is_err());
    }
}
