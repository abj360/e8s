//! snapping --- snaps flat point pairs to a grid, lines them up and evens them out
//!
//! Each step follows the numpy expression of `e8s.geo.snapping` element by element: `np.sign`
//! gives +0 for either zero, a mean is numpy's pairwise sum divided by the count, and points
//! keep their order on an axis by a stable sort.
//!
//! Contains:
//!     SNAP_EPS: the nudge that keeps a value on a grid line from rounding off it
//!     SnapMode: rounds half away from zero, down or up to the grid
//!     SnapShift: how many points a snap moved and the largest move
//!     AlignTarget: the coordinate align sets: a number, or the points' mean, min or max
//!     snap_to_grid(): snaps chosen coordinates to multiples of a precision
//!     align_points(): sets one coordinate of every point
//!     distribute_points(): evens points out along one coordinate, keeping their order

use std::cmp::Ordering;

use crate::base::CoreResult;

use super::checks::{require_finite_input, require_finite_result};
use super::font_strokes::pairwise_sum_by;
use super::numeric::linspace_value;
use super::transform::{MOVE_TOL, short_scratch};

/// The nudge, in grid steps, that keeps a value within rounding of a grid line on it.
pub const SNAP_EPS: f64 = 1e-9;
const POINTS: &str = "points";
const SNAPPED: &str = "snapped points";
const SHIFTS: &str = "snap shifts";

/// Rounds a value in grid steps: half away from zero, down, or up.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SnapMode {
    /// `sign(v) * floor(|v| + 0.5 + SNAP_EPS)`.
    Round,
    /// `floor(v + SNAP_EPS)`.
    Floor,
    /// `ceil(v - SNAP_EPS)`.
    Ceil,
}

/// How many points a snap moved by more than `MOVE_TOL`, and the largest move.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SnapShift {
    /// The points moved by more than `MOVE_TOL`.
    pub moved: u64,
    /// The largest distance a point moved, or 0.
    pub max_shift: f64,
}

/// The coordinate align sets every point to.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum AlignTarget {
    /// The mean of the coordinate.
    Mean,
    /// The smallest coordinate.
    Min,
    /// The largest coordinate.
    Max,
    /// A given number.
    Value(f64),
}

fn sign(v: f64) -> f64 {
    if v > 0.0 {
        1.0
    } else if v < 0.0 {
        -1.0
    } else {
        0.0
    }
}

fn grid_steps(v: f64, mode: SnapMode) -> f64 {
    match mode {
        SnapMode::Round => sign(v) * (v.abs() + 0.5 + SNAP_EPS).floor(),
        SnapMode::Floor => (v + SNAP_EPS).floor(),
        SnapMode::Ceil => (v - SNAP_EPS).ceil(),
    }
}

fn require_points(coords: &[f64]) -> CoreResult<()> {
    for value in coords {
        require_finite_input(POINTS, *value)?;
    }
    Ok(())
}

/// Snaps the coordinates `columns` marks (x, then y) to multiples of `precision`.
///
/// # Errors
///
/// Returns a SchemaError for a NaN or infinite input, and a GeometryError for a snapped value,
/// or the distance a point moved, that overflows.
pub fn snap_to_grid(
    coords: &[f64],
    precision: f64,
    mode: SnapMode,
    columns: [bool; 2],
    out: &mut [f64],
) -> CoreResult<SnapShift> {
    require_points(coords)?;
    let precision = require_finite_input("precision", precision)?;
    let mut shift = SnapShift::default();
    for (pair, snapped) in coords
        .as_chunks::<2>()
        .0
        .iter()
        .zip(out.as_chunks_mut::<2>().0)
    {
        for axis in 0..2 {
            snapped[axis] = if columns[axis] {
                let steps = grid_steps(pair[axis] / precision, mode) * precision;
                require_finite_result(SNAPPED, steps)?
            } else {
                pair[axis]
            };
        }
        let (dx, dy) = (snapped[0] - pair[0], snapped[1] - pair[1]);
        let moved = require_finite_result(SHIFTS, (dx * dx + dy * dy).sqrt())?;
        shift.moved += u64::from(moved > MOVE_TOL);
        shift.max_shift = shift.max_shift.max(moved);
    }
    Ok(shift)
}

fn column(coords: &[f64], axis: usize) -> impl Iterator<Item = f64> + '_ {
    coords.iter().skip(axis).step_by(2).copied()
}

fn extreme(coords: &[f64], axis: usize, pick: fn(f64, f64) -> f64) -> Option<f64> {
    column(coords, axis).reduce(pick)
}

/// Sets coordinate `axis` (0 for x, 1 for y) of every point to `target`; no points give no
/// points.
///
/// # Errors
///
/// Returns a SchemaError for a NaN or infinite input or target value.
pub fn align_points(
    coords: &[f64],
    axis: usize,
    target: AlignTarget,
    out: &mut [f64],
) -> CoreResult<()> {
    require_points(coords)?;
    out.copy_from_slice(coords);
    let count = coords.len() / 2;
    if count == 0 {
        return Ok(());
    }
    let value = match target {
        AlignTarget::Mean => pairwise_sum_by(count, &|i| coords[2 * i + axis]) / count as f64,
        AlignTarget::Min => extreme(coords, axis, f64::min).unwrap_or(0.0),
        AlignTarget::Max => extreme(coords, axis, f64::max).unwrap_or(0.0),
        AlignTarget::Value(value) => require_finite_input("value", value)?,
    };
    for slot in out.iter_mut().skip(axis).step_by(2) {
        *slot = value;
    }
    Ok(())
}

/// Evens points out along coordinate `axis` from `start` to `end`, which default to the
/// current extremes; the points keep their order on that axis, ties their input order.
/// `order` is scratch of one index per point, which the caller allocates; an in-place sort by
/// value, then index, gives a stable sort's order with no buffer.
///
/// # Errors
///
/// Returns a SchemaError for a NaN or infinite input, and a GeometryError for a spacing that
/// overflows or an `order` shorter than the points.
pub fn distribute_points(
    coords: &[f64],
    axis: usize,
    start: Option<f64>,
    end: Option<f64>,
    order: &mut [usize],
    out: &mut [f64],
) -> CoreResult<()> {
    require_points(coords)?;
    out.copy_from_slice(coords);
    let count = coords.len() / 2;
    if count == 0 {
        return Ok(());
    }
    let lo = match start {
        Some(value) => require_finite_input("start", value)?,
        None => extreme(coords, axis, f64::min).unwrap_or(0.0),
    };
    let hi = match end {
        Some(value) => require_finite_input("end", value)?,
        None => extreme(coords, axis, f64::max).unwrap_or(0.0),
    };
    let given = order.len();
    let order = order
        .get_mut(..count)
        .ok_or_else(|| short_scratch(count, given))?;
    for (index, slot) in order.iter_mut().enumerate() {
        *slot = index;
    }
    let value = |index: usize| coords[2 * index + axis];
    order.sort_unstable_by(|a, b| {
        value(*a)
            .partial_cmp(&value(*b))
            .unwrap_or(Ordering::Equal)
            .then(a.cmp(b))
    });
    for (rank, index) in order.iter().enumerate() {
        let spread = linspace_value(lo, hi, count, rank);
        out[2 * index + axis] = require_finite_result(SNAPPED, spread)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rounding_is_half_away_from_zero_and_zero_stays_positive() -> CoreResult<()> {
        let mut out = [0.0; 4];
        let shift = snap_to_grid(
            &[-0.25, -0.0, 0.26, 1.0],
            0.5,
            SnapMode::Round,
            [true; 2],
            &mut out,
        )?;
        assert_eq!(out, [-0.5, 0.0, 0.5, 1.0]);
        assert!(out[1].is_sign_positive());
        assert_eq!(shift.moved, 2);
        Ok(())
    }

    #[test]
    fn a_shift_that_overflows_is_refused() {
        let mut out = [0.0; 2];
        let err = snap_to_grid(&[4e299, 0.0], 1e300, SnapMode::Round, [true; 2], &mut out).err();
        assert!(err.is_some_and(|e| e.message().starts_with("snap shifts are not finite")));
    }

    #[test]
    fn floor_and_ceil_nudge_toward_the_grid_line() -> CoreResult<()> {
        let mut out = [0.0; 2];
        snap_to_grid(&[0.3, 0.0], 0.1, SnapMode::Ceil, [true, false], &mut out)?;
        assert!((out[0] - 0.3).abs() < 1e-15);
        snap_to_grid(&[0.3, 0.26], 0.5, SnapMode::Floor, [true, false], &mut out)?;
        assert_eq!(out, [0.0, 0.26]);
        Ok(())
    }

    #[test]
    fn align_sets_one_coordinate() -> CoreResult<()> {
        let mut out = [0.0; 4];
        align_points(&[0.0, 1.0, 2.0, 3.0], 1, AlignTarget::Mean, &mut out)?;
        assert_eq!(out, [0.0, 2.0, 2.0, 2.0]);
        Ok(())
    }

    #[test]
    fn distribute_keeps_order_and_ties() -> CoreResult<()> {
        let (mut out, mut order) = ([0.0; 8], [0; 4]);
        let coords = [4.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 9.0];
        distribute_points(&coords, 0, None, None, &mut order, &mut out)?;
        assert_eq!(out, [4.0, 0.0, 0.0, 0.0, 4.0 / 3.0, 0.0, 8.0 / 3.0, 9.0]);
        Ok(())
    }

    #[test]
    fn distribute_refuses_a_short_order() {
        let (mut out, mut order) = ([0.0; 4], [0; 1]);
        let err = distribute_points(&[1.0, 0.0, 0.0, 0.0], 0, None, None, &mut order, &mut out);
        assert!(err.is_err_and(|e| e.message().contains("needs 2 scratch values, got 1")));
    }
}
