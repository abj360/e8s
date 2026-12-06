//! bottleneck --- the smallest achievable largest cost, by binary search over the costs
//!
//! Contains:
//!     is_feasible(): reports whether every row can take a distinct allowed column
//!     feasible(): reports whether a view's rows can all take distinct columns of cost 0
//!     min_max_threshold(): returns the smallest t such that a full assignment uses only costs
//!         <= t, with or without the order of the rows kept

use std::cmp::Ordering;

use super::dense::{CostMatrix, Costs, assignment};
use super::ordered::has_ordered_assignment;
use crate::base::{CoreError, CoreResult, ErrorCode, ErrorKind};

/// Reads an allowed-pair mask as costs: 0 where allowed (any nonzero byte), 1 where blocked.
struct Blocked<'a> {
    allowed: &'a [u8],
    rows: usize,
    cols: usize,
}

impl Costs for Blocked<'_> {
    fn rows(&self) -> usize {
        self.rows
    }

    fn cols(&self) -> usize {
        self.cols
    }

    #[inline]
    fn at(&self, i: usize, j: usize) -> f64 {
        if self.allowed[i * self.cols + j] != 0 {
            0.0
        } else {
            1.0
        }
    }
}

/// Reads a cost matrix as the 0/1 matrix of pairs blocked above a threshold.
struct Above<'a> {
    cost: CostMatrix<'a>,
    threshold: f64,
}

impl Costs for Above<'_> {
    fn rows(&self) -> usize {
        self.cost.rows()
    }

    fn cols(&self) -> usize {
        self.cost.cols()
    }

    #[inline]
    fn at(&self, i: usize, j: usize) -> f64 {
        if self.cost.at(i, j) <= self.threshold {
            0.0
        } else {
            1.0
        }
    }
}

/// Reads a cost matrix as 0 where a pair is within a threshold and infinity elsewhere.
struct Within<'a> {
    cost: CostMatrix<'a>,
    threshold: f64,
}

impl Costs for Within<'_> {
    fn rows(&self) -> usize {
        self.cost.rows()
    }

    fn cols(&self) -> usize {
        self.cost.cols()
    }

    #[inline]
    fn at(&self, i: usize, j: usize) -> f64 {
        if self.cost.at(i, j) <= self.threshold {
            0.0
        } else {
            f64::INFINITY
        }
    }
}

/// Reports whether every row can take a distinct allowed column.
///
/// `allowed` holds one byte per pair, row after row; any nonzero byte allows the pair, as numpy
/// reads a bool byte.
///
/// # Errors
///
/// Returns a SchemaError when `allowed` does not hold `rows` x `cols` flags.
pub fn is_feasible(allowed: &[u8], rows: usize, cols: usize) -> CoreResult<bool> {
    if rows.checked_mul(cols) != Some(allowed.len()) {
        return Err(CoreError::new(
            ErrorKind::Schema,
            ErrorCode::Schema,
            format!("a {rows} x {cols} mask needs {rows} * {cols} flags"),
            "pass one flag per row and column, row after row",
        ));
    }
    Ok(feasible(&Blocked {
        allowed,
        rows,
        cols,
    }))
}

/// Reports whether a view's rows can all take distinct columns of cost 0, solving it as SciPy
/// solved the 0/1 matrix of blocked pairs.
pub fn feasible<C: Costs>(blocked: &C) -> bool {
    let (rows, cols) = (blocked.rows(), blocked.cols());
    if rows == 0 {
        return true;
    }
    if rows > cols {
        return false;
    }
    assignment(blocked).is_some_and(|found| {
        found
            .iter()
            .enumerate()
            .all(|(row, &col)| blocked.at(row, col) == 0.0)
    })
}

fn feasible_under(cost: CostMatrix<'_>, threshold: f64, ordered: bool) -> bool {
    if ordered {
        has_ordered_assignment(&Within { cost, threshold })
    } else {
        feasible(&Above { cost, threshold })
    }
}

/// Writes the distinct finite costs into `values`, sorted ascending, and returns how many.
///
/// Equal costs keep one entry, the last in total order, so a zero is positive when any zero
/// cost is and negative only when every zero cost is.
fn sorted_unique(cost: &CostMatrix<'_>, values: &mut [f64]) -> CoreResult<usize> {
    let mut count = 0;
    for &value in cost.values().iter().filter(|value| value.is_finite()) {
        let Some(slot) = values.get_mut(count) else {
            return Err(CoreError::new(
                ErrorKind::Schema,
                ErrorCode::Schema,
                format!(
                    "the threshold search needs scratch for {} costs",
                    cost.values().len()
                ),
                "pass scratch space of at least rows x columns",
            ));
        };
        *slot = value;
        count += 1;
    }
    let found = &mut values[..count];
    found.sort_unstable_by(f64::total_cmp);
    let mut kept = 0;
    for at in 0..count {
        let repeats = kept > 0 && found[at].partial_cmp(&found[kept - 1]) == Some(Ordering::Equal);
        if !repeats {
            kept += 1;
        }
        found[kept - 1] = found[at];
    }
    Ok(kept)
}

/// Returns the smallest t such that a full assignment uses only costs <= t.
///
/// Binary search over the sorted unique finite costs, testing each threshold for a full
/// assignment (bipartite feasibility, or the order-preserving DP when `ordered`). A matrix
/// with no rows or no finite cost gives 0. `values` is scratch space of at least rows x
/// columns.
///
/// # Errors
///
/// Returns a SchemaError for a NaN cost, or when `values` is shorter than rows x columns.
pub fn min_max_threshold(
    cost: &CostMatrix<'_>,
    ordered: bool,
    values: &mut [f64],
) -> CoreResult<f64> {
    cost.require_no_nan()?;
    let count = sorted_unique(cost, values)?;
    if cost.rows() == 0 || count == 0 {
        return Ok(0.0);
    }
    let (mut lo, mut hi) = (0, count - 1);
    while lo < hi {
        let mid = usize::midpoint(lo, hi);
        if feasible_under(*cost, values[mid], ordered) {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    Ok(values[lo])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn threshold(values: &[f64], rows: usize, cols: usize, ordered: bool) -> f64 {
        let cost = CostMatrix::new(values, rows, cols).unwrap_or_else(|_| unreachable!());
        let mut scratch = vec![0.0; values.len()];
        min_max_threshold(&cost, ordered, &mut scratch).unwrap_or_else(|_| unreachable!())
    }

    #[test]
    fn feasibility_needs_a_distinct_allowed_column_per_row() {
        assert_eq!(is_feasible(&[1, 0, 1, 0], 2, 2), Ok(false));
        assert_eq!(is_feasible(&[1, 1, 1, 0], 2, 2), Ok(true));
        assert_eq!(is_feasible(&[], 0, 4), Ok(true));
        assert_eq!(is_feasible(&[1, 1], 2, 1), Ok(false));
        assert!(is_feasible(&[1], 2, 1).is_err());
    }

    #[test]
    fn any_nonzero_byte_allows_a_pair() {
        assert_eq!(is_feasible(&[2, 0, 0, 254], 2, 2), Ok(true));
        assert_eq!(is_feasible(&[255, 0, 128, 0], 2, 2), Ok(false));
    }

    #[test]
    fn finds_the_docstring_threshold() {
        assert_eq!(threshold(&[1.0, 9.0, 2.0, 3.0], 2, 2, false), 3.0);
    }

    #[test]
    fn keeping_the_order_can_raise_the_threshold() {
        assert_eq!(threshold(&[9.0, 1.0, 1.0, 9.0], 2, 2, false), 1.0);
        assert_eq!(threshold(&[9.0, 1.0, 1.0, 9.0], 2, 2, true), 9.0);
    }

    #[test]
    fn no_rows_or_no_finite_cost_gives_zero() {
        assert_eq!(threshold(&[], 0, 3, false), 0.0);
        assert_eq!(threshold(&[f64::INFINITY; 2], 1, 2, false), 0.0);
    }

    #[test]
    fn an_infeasible_matrix_gives_its_largest_finite_cost() {
        assert_eq!(threshold(&[1.0, 5.0], 2, 1, false), 5.0);
    }

    #[test]
    fn a_zero_threshold_is_positive_unless_every_zero_is_negative() {
        let mixed = threshold(&[0.0, -0.0, -0.0, 2.0], 2, 2, false);
        assert!(mixed == 0.0 && mixed.is_sign_positive());
        let negative = threshold(&[-0.0, 1.0, 2.0, -0.0], 2, 2, false);
        assert!(negative == 0.0 && negative.is_sign_negative());
        let positive = threshold(&[0.0, 1.0, 2.0, 0.0], 2, 2, false);
        assert!(positive == 0.0 && positive.is_sign_positive());
    }

    #[test]
    fn refuses_nan_and_short_scratch() {
        let cost = CostMatrix::new(&[f64::NAN, 1.0], 1, 2).unwrap_or_else(|_| unreachable!());
        assert!(min_max_threshold(&cost, false, &mut [0.0; 2]).is_err());
        let cost = CostMatrix::new(&[1.0, 2.0], 1, 2).unwrap_or_else(|_| unreachable!());
        assert!(min_max_threshold(&cost, false, &mut [0.0]).is_err());
    }
}
