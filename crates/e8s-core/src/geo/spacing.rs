//! spacing --- the arc lengths of spots spaced along a curve, blocks and rings of spots, and the
//! size check on the points a spacing would need
//!
//! Each value follows the numpy expression of `e8s.geo.spacing` element by element, so the
//! arc lengths, and the points a curve gives at them, are the ones v0.4.0 computed.
//!
//! Contains:
//!     FIT_EPS: the share of an interval by which a count of spots still fits
//!     spacing_error(): builds a SpacingError with code SPACING
//!     require_estimate(): refuses an estimated point count that is not finite or over the cap
//!     along_stations(): returns the arc lengths of n spots spaced evenly between two lengths
//!     interval_stations(): returns the arc lengths of spots a fixed interval apart
//!     gap_stations(): returns the arc lengths of spots spaced evenly with extra room after some
//!     block_points(): returns the points of a block, front row first
//!     ring_points(): returns points spaced evenly around a circle, counter-clockwise

use std::borrow::Cow;

use crate::base::caps::{MAX_POINTS, size_error};
use crate::base::numbers::py_float_repr;
use crate::base::units::facing_vector;
use crate::base::{ContextValue, CoreError, CoreResult, ErrorCode, ErrorKind};

use super::alloc::{push, vec_for};
use super::errors::reject_nan;
use super::font_strokes::pairwise_sum;
use super::numeric::{DEG_TO_RAD, Point, remainder};

/// The share of an interval by which a count of spots still fits, so rounding never drops one.
pub const FIT_EPS: f64 = 1e-9;
/// `math.isclose`'s default relative tolerance, which tells a full loop of a closed curve.
const LOOP_REL_TOL: f64 = 1e-9;
const FULL_TURN_DEG: f64 = 360.0;
const STATIONS: &str = "arc lengths";
const POINTS: &str = "points";
const SPOTS: &str = "spots";
/// The largest float whose ceiling is still an i64, for the error's integer context.
const I64_LIMIT: f64 = 9_223_372_036_854_775_807.0;

/// Builds a SpacingError with code SPACING.
#[must_use]
pub fn spacing_error(message: impl Into<String>, hint: impl Into<Cow<'static, str>>) -> CoreError {
    CoreError::new(ErrorKind::Spacing, ErrorCode::Spacing, message, hint)
}

/// Refuses an estimated count of `what` that is not finite, or whose ceiling is negative or
/// over MAX_POINTS, with the message `require_size` words for that ceiling.
///
/// # Errors
///
/// Returns a SpacingError naming `what`, and the ceiling as an exact integer.
pub fn require_estimate(estimate: f64, what: &str) -> CoreResult<()> {
    if !estimate.is_finite() {
        return Err(spacing_error(
            format!("{what} count is not finite"),
            "use a larger gap or a finite area",
        )
        .with_context("what", what));
    }
    let requested = estimate.ceil();
    if (0.0..=MAX_POINTS as f64).contains(&requested) {
        return Ok(());
    }
    let digits = format!("{:.0}", requested + 0.0);
    let (message, hint) = size_error(&digits, &MAX_POINTS.to_string(), requested < 0.0, what);
    let shown = if requested.abs() < I64_LIMIT {
        ContextValue::Int(requested as i64)
    } else {
        ContextValue::Integer(digits)
    };
    Err(spacing_error(message, hint)
        .with_context("what", what)
        .with_context("requested", shown)
        .with_context("cap", MAX_POINTS))
}

fn require_spots(n: usize) -> CoreResult<()> {
    if n == 0 {
        return Err(spacing_error("need at least 1 spot", "pass n >= 1").with_context("n", 0_i64));
    }
    crate::base::caps::require_size(i64::try_from(n).unwrap_or(i64::MAX), MAX_POINTS, SPOTS)
        .map_err(|err| spacing_error(err.message(), err.hint().to_owned()))
}

fn finite_length(what: &'static str, value: f64) -> CoreResult<f64> {
    let value = reject_nan(what, value)?;
    if value.is_finite() {
        return Ok(value);
    }
    Err(spacing_error(
        format!("{what} must be finite, got {}", py_float_repr(value)),
        format!("pass {what} as a finite length in meters"),
    )
    .with_context(what, value))
}

/// Tells whether `a` and `b` are close as `math.isclose(a, b)` decides with its defaults.
fn is_full_loop(a: f64, b: f64) -> bool {
    if a == b {
        return true;
    }
    if a.is_infinite() || b.is_infinite() {
        return false;
    }
    let diff = (b - a).abs();
    diff <= (LOOP_REL_TOL * b).abs() || diff <= (LOOP_REL_TOL * a).abs()
}

/// Returns the end of a spacing: `end` when given, else the curve's length, or one full loop
/// past `start` on a closed curve. A start before an open curve's first point, an end before
/// the start, or an end past an open curve's length is refused.
fn stop_of(length: f64, closed: bool, start: f64, end: Option<f64>) -> CoreResult<f64> {
    if !closed && start < 0.0 {
        return Err(spacing_error(
            format!(
                "start {} m is before the curve's first point",
                py_float_repr(start)
            ),
            "pass start >= 0 on an open curve; only a closed curve wraps a start round its loop",
        )
        .with_context("start", start));
    }
    let stop = match end {
        Some(end) => finite_length("end", end)?,
        None if closed => start + length,
        None => length,
    };
    if stop < start {
        return Err(spacing_error(
            format!(
                "end {} m is before start {} m",
                py_float_repr(stop),
                py_float_repr(start)
            ),
            "pass end >= start, and start within the curve",
        )
        .with_context("start", start)
        .with_context("end", stop));
    }
    if !closed && stop > length {
        return Err(spacing_error(
            format!(
                "end {} m is past the curve's length of {} m",
                py_float_repr(stop),
                py_float_repr(length)
            ),
            "pass end <= the curve's length, or leave end out",
        )
        .with_context("end", stop)
        .with_context("length", length));
    }
    Ok(stop)
}

/// Returns the arc lengths of `n` spots spaced evenly from `start` to `end`.
///
/// `end` defaults to the curve's length, and on a closed curve to one full loop past `start`,
/// so a loop spaced from a later start still closes evenly; a closed curve wraps every arc
/// length onto its loop, a start outside it first, so a start of any size keeps its
/// precision. With `endpoints` false, spots sit at the centers of n equal cells; a
/// closed curve spaced over its full length never repeats the start. One spot sits halfway.
///
/// # Errors
///
/// Returns a SchemaError for a NaN length, start or end, and a SpacingError for n of 0 or over
/// MAX_POINTS, a non-finite length, start or end, a negative start or an end past the length
/// of an open curve, or an end before the start.
pub fn along_stations(
    length: f64,
    closed: bool,
    n: usize,
    start: f64,
    end: Option<f64>,
    endpoints: bool,
) -> CoreResult<Vec<f64>> {
    require_spots(n)?;
    let length = finite_length("length", length)?;
    let start = finite_length("start", start)?;
    let stop = stop_of(length, closed, start, end)?;
    let looped = closed && length > 0.0;
    let wrap = |s: f64| if looped { remainder(s, length) } else { s };
    let rebased = looped && !(0.0..length).contains(&start);
    let (first, span) = if rebased {
        let span = if end.is_some() { stop - start } else { length };
        (remainder(start, length), span)
    } else {
        (start, stop - start)
    };
    let mut stations = vec_for(n, STATIONS)?;
    if n == 1 {
        let middle = if rebased {
            first + span / 2.0
        } else {
            (start + stop) / 2.0
        };
        stations.push(wrap(middle));
        return Ok(stations);
    }
    if !endpoints {
        let step = span / n as f64;
        stations.extend((0..n).map(|k| wrap(first + step * (k as f64 + 0.5))));
        return Ok(stations);
    }
    let divisions = if closed && is_full_loop(span, length) {
        n
    } else {
        n - 1
    } as f64;
    stations.extend((0..n).map(|k| wrap(first + span * k as f64 / divisions)));
    Ok(stations)
}

/// Returns the arc lengths of `count` spots `interval` apart from `start`, shifted by `share`
/// of the room the run leaves on the curve (0 at the start, 1 at the end, 0.5 centred).
///
/// # Errors
///
/// Returns a SchemaError for a NaN input and a SpacingError for a count over MAX_POINTS.
pub fn interval_stations(
    length: f64,
    interval: f64,
    start: f64,
    count: usize,
    share: f64,
) -> CoreResult<Vec<f64>> {
    for (what, value) in [
        ("length", length),
        ("interval", interval),
        ("start", start),
        ("share", share),
    ] {
        reject_nan(what, value)?;
    }
    require_spots(count)?;
    let spare = (length - start) - (count - 1) as f64 * interval;
    let first = start + spare * share;
    let mut stations = vec_for(count, STATIONS)?;
    stations.extend((0..count).map(|k| first + interval * k as f64));
    Ok(stations)
}

/// Returns the arc lengths of spots spaced evenly with `extra[i]` meters added after spot i.
///
/// An open curve holds `extra.len() + 1` spots in that many minus one steps; a closed curve
/// takes one more step back to its first spot, so its last spot never lands on the first.
///
/// # Errors
///
/// Returns a SchemaError for a NaN input, and a SpacingError when the gaps exceed the length
/// or a negative gap would move the next spot back onto or past the one before it.
pub fn gap_stations(length: f64, closed: bool, extra: &[f64]) -> CoreResult<Vec<f64>> {
    reject_nan("length", length)?;
    for &value in extra {
        reject_nan("gap", value)?;
    }
    let steps = if closed {
        extra.len() + 1
    } else {
        extra.len().max(1)
    };
    let step = (length - pairwise_sum(extra)) / steps as f64;
    if step < 0.0 {
        return Err(spacing_error(
            "gaps exceed the curve length",
            "shrink the gaps",
        ));
    }
    for (index, &room) in extra.iter().enumerate() {
        if room < 0.0 && step + room <= 0.0 {
            return Err(spacing_error(
                format!(
                    "the gap of {} m after spot {index} takes the next spot back onto or past \
                     it, since the even step is {} m",
                    py_float_repr(room),
                    py_float_repr(step)
                ),
                "keep every gap above minus the even step, or space fewer spots",
            )
            .with_context("index", i64::try_from(index).unwrap_or(i64::MAX))
            .with_context("gap", room)
            .with_context("step", step));
        }
    }
    let mut stations = vec_for(extra.len() + 1, STATIONS)?;
    stations.push(0.0);
    let mut total = 0.0;
    for &room in extra {
        total += step + room;
        stations.push(total);
    }
    Ok(stations)
}

/// Returns the points of a `rows` x `cols` block `interval` apart, front row first and columns
/// left to right, its frame turned to `facing`; `depth_share` and `width_share` place `origin`
/// at 0 (front, left), 0.5 (center) or 1 (back, right) of the block's depth and width.
///
/// # Errors
///
/// Returns a SchemaError for a NaN input or a non-finite facing, a SpacingError for a block of
/// no rows or columns, and the out-of-memory error when its points cannot be held.
pub fn block_points(
    origin: Point,
    (rows, cols): (usize, usize),
    interval: f64,
    facing: f64,
    (depth_share, width_share): (f64, f64),
) -> CoreResult<Vec<Point>> {
    for value in [origin[0], origin[1], interval, depth_share, width_share] {
        reject_nan("block", value)?;
    }
    if rows == 0 || cols == 0 {
        return Err(spacing_error(
            "block needs rows, cols >= 1",
            "fix the block",
        ));
    }
    let count = rows.saturating_mul(cols);
    let (fx, fy) = facing_vector(facing)?;
    let lateral = [-fy, fx];
    let depth_off = (rows - 1) as f64 * interval * depth_share;
    let width_off = (cols - 1) as f64 * interval * width_share;
    let mut points = vec_for(count, POINTS)?;
    for index in 0..count {
        let (r, c) = (index / cols, index % cols);
        let lateral_pos = c as f64 * interval - width_off;
        let back_pos = r as f64 * interval - depth_off;
        push(
            &mut points,
            [
                (origin[0] + lateral_pos * lateral[0]) - back_pos * fx,
                (origin[1] + lateral_pos * lateral[1]) - back_pos * fy,
            ],
            POINTS,
        )?;
    }
    Ok(points)
}

/// Returns `count` points spaced evenly around the circle of `radius` about `center`,
/// counter-clockwise from `start_deg`.
///
/// # Errors
///
/// Returns a SchemaError for a NaN input, a SpacingError for a count of 0 and the
/// out-of-memory error when the points cannot be held.
pub fn ring_points(
    center: Point,
    radius: f64,
    count: usize,
    start_deg: f64,
) -> CoreResult<Vec<Point>> {
    for value in [center[0], center[1], radius, start_deg] {
        reject_nan("ring", value)?;
    }
    if count == 0 {
        return Err(spacing_error("need at least 1 spot", "pass n >= 1").with_context("n", 0_i64));
    }
    let mut points = vec_for(count, POINTS)?;
    for k in 0..count {
        let theta = (start_deg + FULL_TURN_DEG * k as f64 / count as f64) * DEG_TO_RAD;
        points.push([
            center[0] + radius * libm::cos(theta),
            center[1] + radius * libm::sin(theta),
        ]);
    }
    Ok(points)
}

#[cfg(test)]
mod tests {
    use super::*;

    const TEN: f64 = 10.0;

    #[test]
    fn open_curve_spacing_includes_both_ends() -> CoreResult<()> {
        assert_eq!(
            along_stations(TEN, false, 3, 0.0, None, true)?,
            vec![0.0, 5.0, 10.0]
        );
        assert_eq!(
            along_stations(TEN, false, 2, 0.0, None, false)?,
            vec![2.5, 7.5]
        );
        assert_eq!(along_stations(TEN, false, 1, 0.0, None, true)?, vec![5.0]);
        Ok(())
    }

    #[test]
    fn a_closed_curve_spaced_over_its_loop_never_repeats_the_start() -> CoreResult<()> {
        assert_eq!(
            along_stations(4.0, true, 4, 0.0, None, true)?,
            vec![0.0, 1.0, 2.0, 3.0]
        );
        let nan = along_stations(TEN, false, 3, f64::NAN, None, true);
        assert_eq!(nan.map_err(|e| e.kind()), Err(ErrorKind::Schema));
        let infinite = along_stations(TEN, false, 3, 0.0, Some(f64::INFINITY), true);
        assert_eq!(infinite.map_err(|e| e.kind()), Err(ErrorKind::Spacing));
        Ok(())
    }

    #[test]
    fn closed_curve_wraps_a_full_loop_from_a_later_start() -> CoreResult<()> {
        assert_eq!(
            along_stations(4.0, true, 4, 1.0, None, true)?,
            vec![1.0, 2.0, 3.0, 0.0]
        );
        assert_eq!(along_stations(4.0, true, 1, 1.0, None, true)?, vec![3.0]);
        Ok(())
    }

    #[test]
    fn a_closed_curve_wraps_a_huge_start_before_spacing_from_it() -> CoreResult<()> {
        assert_eq!(
            along_stations(4.0, true, 4, 1e17, None, true)?,
            vec![0.0, 1.0, 2.0, 3.0]
        );
        assert_eq!(
            along_stations(4.0, true, 4, -3.0, None, true)?,
            vec![1.0, 2.0, 3.0, 0.0]
        );
        Ok(())
    }

    #[test]
    fn spacing_refuses_an_end_before_the_start() {
        let backward = along_stations(TEN, false, 3, 8.0, Some(2.0), true);
        assert_eq!(backward.map_err(|e| e.kind()), Err(ErrorKind::Spacing));
        let past_the_end = along_stations(TEN, false, 3, 12.0, None, true);
        assert_eq!(past_the_end.map_err(|e| e.kind()), Err(ErrorKind::Spacing));
    }

    #[test]
    fn spacing_refuses_a_negative_start_on_an_open_curve() {
        let early = along_stations(TEN, false, 3, -10.0, None, true);
        assert_eq!(early.map_err(|e| e.kind()), Err(ErrorKind::Spacing));
        assert!(along_stations(TEN, true, 3, -10.0, None, true).is_ok());
    }

    #[test]
    fn spacing_refuses_an_end_past_an_open_curve() {
        let overlong = along_stations(TEN, false, 3, 0.0, Some(20.0), true);
        assert_eq!(overlong.map_err(|e| e.kind()), Err(ErrorKind::Spacing));
        assert!(along_stations(TEN, true, 3, 0.0, Some(20.0), true).is_ok());
    }

    #[test]
    fn gaps_add_room_after_their_spot() -> CoreResult<()> {
        assert_eq!(gap_stations(TEN, false, &[2.0, 0.0])?, vec![0.0, 6.0, 10.0]);
        assert!(gap_stations(1.0, false, &[2.0]).is_err());
        Ok(())
    }

    #[test]
    fn a_gap_that_steps_back_is_refused() {
        let back = gap_stations(TEN, false, &[-30.0, 0.0]).map_err(|e| e.kind());
        assert_eq!(back, Err(ErrorKind::Spacing));
        let onto = gap_stations(TEN, false, &[0.0, -5.0, 0.0]).map_err(|e| e.kind());
        assert_eq!(onto, Err(ErrorKind::Spacing));
        assert!(gap_stations(0.0, false, &[0.0, 0.0]).is_ok());
    }

    #[test]
    fn closed_gaps_take_one_step_back_to_the_start() -> CoreResult<()> {
        assert_eq!(
            gap_stations(8.0, true, &[0.0, 0.0, 0.0])?,
            vec![0.0, 2.0, 4.0, 6.0]
        );
        assert_eq!(gap_stations(8.0, true, &[])?, vec![0.0]);
        Ok(())
    }

    #[test]
    fn estimates_over_the_cap_show_the_exact_ceiling() {
        let err = require_estimate(1e30, "lattice points").err();
        assert_eq!(
            err.as_ref().map(CoreError::message),
            Some(
                "lattice points would need 1000000000000000019884624838656, over the cap of \
                 1000000"
            )
        );
        let not_finite = require_estimate(f64::INFINITY, "samples").err();
        assert_eq!(
            not_finite.as_ref().map(CoreError::message),
            Some("samples count is not finite")
        );
        assert!(require_estimate(1e6, "samples").is_ok());
    }

    #[test]
    fn blocks_and_rings_place_their_points() -> CoreResult<()> {
        let block = block_points([0.0, 0.0], (1, 2), 1.0, 0.0, (0.0, 0.0))?;
        assert_eq!(block, vec![[0.0, 0.0], [1.0, 0.0]]);
        let ring = ring_points([0.0, 0.0], 2.0, 4, 0.0)?;
        assert_eq!(ring.len(), 4);
        assert!((ring[1][1] - 2.0).abs() < 1e-12);
        Ok(())
    }
}
