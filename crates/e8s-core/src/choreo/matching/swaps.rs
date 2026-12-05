//! swaps --- the swap repair pass: first-improvement pair swaps and moves to free slots
//!
//! A change is kept only when the penalized score of the rows it touches drops by more than
//! IMPROVE_TOL. The score sums the rows' costs, the crossing weight times the crossings of
//! their moves and the spread weight times the spread of their groups; each sum is taken in
//! the order and rounding numpy and Python took it.
//!
//! Contains:
//!     IMPROVE_TOL: how much a change must lower the score to be kept
//!     MAX_SWAP_PASSES: caps the passes over every pair and free slot
//!     SwapScore: holds what the swap repair pass scores an assignment by
//!     SwapScore::check(): checks that the parts agree in size and hold no NaN
//!     improve_by_swaps(): lowers penalties by pairwise swaps and moves to free slots

use super::solve::{crosses, require_no_nan_points};
use crate::assign::dense::{CostMatrix, Costs};
use crate::base::{CoreError, CoreResult, ErrorCode, ErrorKind};
use crate::geo::numeric::Point;

/// How much a change must lower the penalized score to be kept.
pub const IMPROVE_TOL: f64 = 1e-9;
/// Caps the passes over every pair of rows and every free slot.
pub const MAX_SWAP_PASSES: usize = 25;
/// numpy's pairwise summation adds blocks of this many values in 8 running sums.
const PAIRWISE_BLOCK: usize = 128;
const UNROLL: usize = 8;

/// Holds what the swap repair pass scores an assignment by.
#[derive(Clone, Copy, Debug)]
pub struct SwapScore<'a> {
    /// Objective cost per (row, column); infinity forbids.
    pub move_cost: CostMatrix<'a>,
    /// Untransformed cost compared against `cap`.
    pub raw_cost: CostMatrix<'a>,
    /// Largest raw cost allowed, to keep a bottleneck; infinity when unconstrained.
    pub cap: f64,
    /// Row start points.
    pub starts: &'a [Point],
    /// Column points.
    pub slots: &'a [Point],
    /// Penalty per crossing.
    pub crossing_weight: f64,
    /// Penalty per meter of mean distance from a group's target centroid.
    pub spread_weight: f64,
    /// Group index per row; negative means no group.
    pub row_groups: &'a [i64],
    /// Rows the pass may not move (pins): one byte per row, nonzero for a pinned row.
    pub frozen: &'a [u8],
}

fn schema(message: String, hint: &'static str) -> CoreError {
    CoreError::new(ErrorKind::Schema, ErrorCode::Schema, message, hint)
}

impl SwapScore<'_> {
    /// Checks that every part covers the same rows and columns and that no number is NaN.
    ///
    /// # Errors
    ///
    /// Returns a SchemaError naming the first part that disagrees or holds a NaN.
    pub fn check(&self, rows: usize) -> CoreResult<()> {
        let cols = self.slots.len();
        let shaped = |m: &CostMatrix<'_>| m.rows() == rows && m.cols() == cols;
        if !shaped(&self.move_cost) || !shaped(&self.raw_cost) {
            return Err(schema(
                format!("the swap costs must be {rows} x {cols}, one row per spot and slot"),
                "pass costs with one row per assigned spot and one column per slot",
            ));
        }
        if self.starts.len() != rows || self.row_groups.len() != rows || self.frozen.len() != rows {
            return Err(schema(
                format!("starts, groups and pins must each hold {rows} rows"),
                "pass one start, group and pin flag per assigned spot",
            ));
        }
        self.move_cost.require_no_nan()?;
        self.raw_cost.require_no_nan()?;
        require_no_nan_points(self.starts, "start")?;
        require_no_nan_points(self.slots, "slot")?;
        for (field, value) in [
            ("cap", self.cap),
            ("crossing_weight", self.crossing_weight),
            ("spread_weight", self.spread_weight),
        ] {
            if value.is_nan() {
                return Err(schema(
                    format!("{field} is NaN"),
                    "pass a number; an infinite cap means no cap",
                ));
            }
        }
        Ok(())
    }

    fn allowed(&self, row: usize, col: usize) -> bool {
        self.move_cost.at(row, col).is_finite() && self.raw_cost.at(row, col) <= self.cap
    }
}

/// Returns numpy's pairwise sum of `values`, as `np.add.reduce` adds a contiguous array.
fn pairwise_sum(values: &[f64]) -> f64 {
    let n = values.len();
    if n < UNROLL {
        return values.iter().fold(-0.0, |sum, &value| sum + value);
    }
    if n <= PAIRWISE_BLOCK {
        let mut r = [0.0; UNROLL];
        r.copy_from_slice(&values[..UNROLL]);
        let blocks = n - n % UNROLL;
        for chunk in values[UNROLL..blocks].as_chunks::<UNROLL>().0 {
            for (sum, &value) in r.iter_mut().zip(chunk) {
                *sum += value;
            }
        }
        let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for &value in &values[blocks..] {
            res += value;
        }
        return res;
    }
    let mut half = n / 2;
    half -= half % UNROLL;
    pairwise_sum(&values[..half]) + pairwise_sum(&values[half..])
}

/// Holds the assignment being repaired and the score it is judged by.
struct Repair<'a, 'b> {
    score: &'b SwapScore<'a>,
    cols: Vec<usize>,
    spread_points: Vec<Point>,
    norms: Vec<f64>,
}

impl Repair<'_, '_> {
    fn end(&self, row: usize) -> Point {
        self.score.slots[self.cols[row]]
    }

    /// Returns the mean distance of a group's targets from their centroid, 0 for no group.
    fn spread(&mut self, group: i64) -> f64 {
        if group < 0 {
            return 0.0;
        }
        self.spread_points.clear();
        for (row, &g) in self.score.row_groups.iter().enumerate() {
            if g == group {
                self.spread_points.push(self.score.slots[self.cols[row]]);
            }
        }
        let Some((&first, rest)) = self.spread_points.split_first() else {
            return 0.0;
        };
        let count = self.spread_points.len() as f64;
        let sum = rest.iter().fold(first, |s, p| [s[0] + p[0], s[1] + p[1]]);
        let center = [sum[0] / count, sum[1] / count];
        self.norms.clear();
        for point in &self.spread_points {
            let (dx, dy) = (point[0] - center[0], point[1] - center[1]);
            let (xx, yy) = (dx * dx, dy * dy);
            self.norms.push((xx + yy).sqrt());
        }
        pairwise_sum(&self.norms) / count
    }

    fn crossings(&self, rows: &[usize]) -> usize {
        let starts = self.score.starts;
        let mut total = 0;
        for &r in rows {
            let (p, q) = (starts[r], self.end(r));
            for k in (0..self.cols.len()).filter(|k| !rows.contains(k)) {
                total += usize::from(crosses(p, q, starts[k], self.end(k)));
            }
        }
        if let [a, b] = *rows {
            total += usize::from(crosses(starts[a], self.end(a), starts[b], self.end(b)));
        }
        total
    }

    fn penalty(&mut self, rows: &[usize]) -> f64 {
        let score = self.score;
        let mut value = 0.0;
        for &r in rows {
            value += score.move_cost.at(r, self.cols[r]);
        }
        if score.crossing_weight != 0.0 {
            value += score.crossing_weight * self.crossings(rows) as f64;
        }
        if score.spread_weight != 0.0 {
            let mut spreads = 0.0;
            for (at, &r) in rows.iter().enumerate() {
                let group = score.row_groups[r];
                if !rows[..at].iter().any(|&o| score.row_groups[o] == group) {
                    spreads += self.spread(group);
                }
            }
            value += score.spread_weight * spreads;
        }
        value
    }

    fn try_move(&mut self, rows: &[usize], new_cols: &[usize]) -> bool {
        if rows.iter().any(|&r| self.score.frozen[r] != 0) {
            return false;
        }
        if !rows
            .iter()
            .zip(new_cols)
            .all(|(&r, &c)| self.score.allowed(r, c))
        {
            return false;
        }
        let before = self.penalty(rows);
        let old: Vec<usize> = rows.iter().map(|&r| self.cols[r]).collect();
        for (&r, &c) in rows.iter().zip(new_cols) {
            self.cols[r] = c;
        }
        if self.penalty(rows) < before - IMPROVE_TOL {
            return true;
        }
        for (&r, &c) in rows.iter().zip(&old) {
            self.cols[r] = c;
        }
        false
    }

    fn one_pass(&mut self) -> usize {
        let mut changes = 0;
        let n = self.cols.len();
        let mut used = vec![false; self.score.slots.len()];
        for i in 0..n {
            for k in i + 1..n {
                let swapped = [self.cols[k], self.cols[i]];
                changes += usize::from(self.try_move(&[i, k], &swapped));
            }
            used.fill(false);
            for &c in &self.cols {
                used[c] = true;
            }
            let free: Vec<usize> = (0..used.len()).filter(|&j| !used[j]).collect();
            for j in free {
                changes += usize::from(self.try_move(&[i], &[j]));
            }
        }
        changes
    }
}

/// Lowers cost plus crossing and spread penalties by first-improvement swaps.
///
/// Each pass tries every pair swap, then every move to a free slot, in index order, and
/// keeps a change only when the penalized score drops. Stops when a pass changes nothing,
/// or after MAX_SWAP_PASSES passes.
///
/// Returns:
///     improved: New column per row.
///     changes: Number of accepted swaps and moves.
///
/// # Errors
///
/// Returns a SchemaError when the score's parts disagree in size or hold a NaN, or when a
/// column is not a slot.
pub fn improve_by_swaps(cols: &[usize], score: &SwapScore<'_>) -> CoreResult<(Vec<usize>, usize)> {
    score.check(cols.len())?;
    if let Some(&col) = cols.iter().find(|&&col| col >= score.slots.len()) {
        return Err(schema(
            format!("column {col} is not one of the {} slots", score.slots.len()),
            "give each row the index of a slot",
        ));
    }
    let mut repair = Repair {
        score,
        cols: cols.to_vec(),
        spread_points: Vec::new(),
        norms: Vec::new(),
    };
    let mut total = 0;
    for _ in 0..MAX_SWAP_PASSES {
        let changes = repair.one_pass();
        total += changes;
        if changes == 0 {
            break;
        }
    }
    Ok((repair.cols, total))
}

#[cfg(test)]
mod tests {
    use super::*;

    const FLAT: [f64; 4] = [2.0; 4];
    const STARTS: [Point; 2] = [[0.0, 0.0], [0.0, 2.0]];
    const SLOTS: [Point; 2] = [[2.0, 0.0], [2.0, 2.0]];

    fn matrix(values: &[f64], rows: usize, cols: usize) -> CostMatrix<'_> {
        CostMatrix::new(values, rows, cols).unwrap_or_else(|_| unreachable!())
    }

    fn crossing_score<'a>(groups: &'a [i64], frozen: &'a [u8]) -> SwapScore<'a> {
        SwapScore {
            move_cost: matrix(&FLAT, 2, 2),
            raw_cost: matrix(&FLAT, 2, 2),
            cap: f64::INFINITY,
            starts: &STARTS,
            slots: &SLOTS,
            crossing_weight: 1.0,
            spread_weight: 0.0,
            row_groups: groups,
            frozen,
        }
    }

    #[test]
    fn swaps_two_crossing_moves_apart() {
        let score = crossing_score(&[-1, -1], &[0, 0]);
        assert_eq!(improve_by_swaps(&[1, 0], &score), Ok((vec![0, 1], 1)));
    }

    #[test]
    fn a_pinned_row_never_moves() {
        let score = crossing_score(&[-1, -1], &[7, 0]);
        assert_eq!(improve_by_swaps(&[1, 0], &score), Ok((vec![1, 0], 0)));
    }

    #[test]
    fn moves_a_row_to_a_cheaper_free_slot() {
        let costs = [5.0, 1.0, 9.0];
        let slots = [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]];
        let score = SwapScore {
            move_cost: matrix(&costs, 1, 3),
            raw_cost: matrix(&costs, 1, 3),
            cap: f64::INFINITY,
            starts: &[[0.0, 1.0]],
            slots: &slots,
            crossing_weight: 0.0,
            spread_weight: 0.0,
            row_groups: &[-1],
            frozen: &[0],
        };
        assert_eq!(improve_by_swaps(&[0], &score), Ok((vec![1], 1)));
    }

    #[test]
    fn pairwise_sum_matches_numpy_blocks() {
        // np.add.reduce(np.arange(n) * 0.1) for n = 9, 200 and 300.
        let values: Vec<f64> = (0..300).map(|k| f64::from(k) * 0.1).collect();
        assert_eq!(pairwise_sum(&values[..9]), 3.600_000_000_000_000_5);
        assert_eq!(pairwise_sum(&values[..200]), 1990.0);
        assert_eq!(pairwise_sum(&values), 4485.0);
        assert!(pairwise_sum(&[]).is_sign_negative());
    }

    #[test]
    fn refuses_mismatched_parts_nan_and_foreign_columns() {
        let score = crossing_score(&[-1], &[0, 0]);
        assert!(improve_by_swaps(&[1, 0], &score).is_err());
        let mut score = crossing_score(&[-1, -1], &[0, 0]);
        score.cap = f64::NAN;
        assert!(improve_by_swaps(&[1, 0], &score).is_err());
        let score = crossing_score(&[-1, -1], &[0, 0]);
        assert!(improve_by_swaps(&[1, 2], &score).is_err());
    }
}
