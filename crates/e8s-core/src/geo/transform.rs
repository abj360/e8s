//! transform --- the point maps of `e8s.geo.transforms`: pushing points along their rays,
//! respacing ordered points along their polyline, and blending two point sets
//!
//! Points are flat `x, y` pairs; every map writes its result into an output of the same
//! length. Each step follows the numpy expression it replaces, element by element.
//!
//! Contains:
//!     MOVE_TOL: the distance under which a point is on its anchor, or a piece has no length
//!     Contraction: the shown amount and context value of a contraction, for its error
//!     push_radially(): moves points a distance along their rays from an anchor
//!     respace_points(): respaces ordered points a fixed interval apart along their polyline
//!     blend_points(): blends two equal-length point sets

use crate::base::{ContextValue, CoreError, CoreResult, ErrorCode, ErrorKind};

use super::checks::{require_finite_input, require_finite_result};
use super::font_strokes::pairwise_sum;
use super::numeric::{Point, cumulative, interp, norm};

/// The distance, in meters, under which a point is on its anchor or a piece has no length.
pub const MOVE_TOL: f64 = 1e-12;
const POINTS: &str = "points";
const MAPPED: &str = "mapped points";

/// The amount of a contraction as the caller wrote it, and its context value, for the error
/// that refuses a contraction past the closest point.
#[derive(Clone, Debug, PartialEq)]
pub struct Contraction {
    /// The amount as the caller's number formats it, such as `5` or `3.5`.
    pub shown: String,
    /// The amount as the error's context holds it.
    pub context: ContextValue,
}

fn pairs(coords: &[f64]) -> CoreResult<&[Point]> {
    let (points, _) = coords.as_chunks::<2>();
    for value in coords {
        require_finite_input(POINTS, *value)?;
    }
    Ok(points)
}

fn write(out: &mut [f64], index: usize, point: Point) -> CoreResult<()> {
    for (axis, value) in point.into_iter().enumerate() {
        out[2 * index + axis] = require_finite_result(MAPPED, value)?;
    }
    Ok(())
}

fn overshoot(closest: f64, contraction: &Contraction) -> CoreError {
    CoreError::new(
        ErrorKind::Geometry,
        ErrorCode::Geometry,
        format!(
            "cannot contract by {} m: a point is only {closest:.3} m away",
            contraction.shown
        ),
        "contract by at most the distance of the closest point",
    )
    .with_context("max_d", closest)
    .with_context("d", contraction.context.clone())
}

/// Moves every point `d` meters away from `anchor` along its ray (toward it when `d` is
/// negative); points within `MOVE_TOL` of the anchor stay.
///
/// Args:
/// coords: Flat `x, y` pairs.
/// anchor: The point the rays start from.
/// d: The distance to move; negative contracts.
/// contraction: How the caller wrote `-d`, for the error of a contraction past the closest
/// point.
/// out: Receives the moved pairs.
///
/// # Errors
///
/// Returns a SchemaError for a NaN or infinite input, a GeometryError when a contraction
/// passes the closest point that is off the anchor, and one for a result that overflows.
pub fn push_radially(
    coords: &[f64],
    anchor: Point,
    d: f64,
    contraction: &Contraction,
    out: &mut [f64],
) -> CoreResult<()> {
    let points = pairs(coords)?;
    let ox = require_finite_input("about", anchor[0])?;
    let oy = require_finite_input("about", anchor[1])?;
    let d = require_finite_input("d", d)?;
    let offset = |p: &Point| [p[0] - ox, p[1] - oy];
    let closest = points
        .iter()
        .map(|p| norm(offset(p)))
        .filter(|r| *r > MOVE_TOL)
        .fold(f64::INFINITY, f64::min);
    if d < 0.0 && closest.is_finite() && -d > closest {
        return Err(overshoot(closest, contraction));
    }
    for (index, point) in points.iter().enumerate() {
        let away = offset(point);
        let radius = norm(away);
        let moved = if radius > MOVE_TOL {
            [0, 1].map(|axis| point[axis] + away[axis] / radius * d)
        } else {
            *point
        };
        write(out, index, moved)?;
    }
    Ok(())
}

fn no_line(count: usize) -> CoreError {
    CoreError::new(
        ErrorKind::Geometry,
        ErrorCode::Geometry,
        "spots all stand on one point, so they have no line to respace along",
        "spread the spots out first, e.g. with distribute()",
    )
    .with_context("points", i64::try_from(count).unwrap_or(i64::MAX))
}

fn no_direction(count: usize) -> CoreError {
    CoreError::new(
        ErrorKind::Geometry,
        ErrorCode::Geometry,
        "no piece of the line through the spots is long enough to give a direction",
        "spread the spots out first, e.g. with distribute()",
    )
    .with_context("points", i64::try_from(count).unwrap_or(i64::MAX))
}

/// Returns the unit direction of the first piece longer than `MOVE_TOL`, from the start or
/// from the end.
fn end_direction(pieces: &[Point], lengths: &[f64], from_end: bool) -> Option<Point> {
    let mut order: Box<dyn Iterator<Item = usize>> = if from_end {
        Box::new((0..pieces.len()).rev())
    } else {
        Box::new(0..pieces.len())
    };
    let index = order.find(|&i| lengths[i] > MOVE_TOL)?;
    Some([0, 1].map(|axis| pieces[index][axis] / lengths[index]))
}

/// Respaces two or more ordered points `interval` apart along the polyline through them.
///
/// `share` places the anchor that stays fixed: 0 the start, 0.5 the arc-length middle, 1 the
/// end. Stations before the start or past the end extend straight along the first or last
/// piece longer than `MOVE_TOL`.
///
/// # Errors
///
/// Returns a SchemaError for a NaN or infinite input, a GeometryError when the polyline is no
/// longer than `MOVE_TOL` or no piece is, and one for a result that overflows.
pub fn respace_points(
    coords: &[f64],
    interval: f64,
    share: f64,
    out: &mut [f64],
) -> CoreResult<()> {
    let points = pairs(coords)?;
    let interval = require_finite_input("interval", interval)?;
    let pieces: Vec<Point> = points
        .windows(2)
        .map(|pair| [pair[1][0] - pair[0][0], pair[1][1] - pair[0][1]])
        .collect();
    let lengths: Vec<f64> = pieces.iter().map(|piece| norm(*piece)).collect();
    let total = pairwise_sum(&lengths);
    if total <= MOVE_TOL {
        return Err(no_line(points.len()));
    }
    let span = interval * (points.len() - 1) as f64;
    let offset = share * (total - span);
    let cumulative = cumulative(points);
    let along = cumulative.last().copied().unwrap_or(0.0);
    let start =
        end_direction(&pieces, &lengths, false).ok_or_else(|| no_direction(points.len()))?;
    let end = end_direction(&pieces, &lengths, true).ok_or_else(|| no_direction(points.len()))?;
    let (first, last) = (points[0], points[points.len() - 1]);
    let columns: [Vec<f64>; 2] = [0, 1].map(|axis| points.iter().map(|p| p[axis]).collect());
    for index in 0..points.len() {
        let station = offset + interval * index as f64;
        let point = if station < 0.0 {
            [0, 1].map(|axis| first[axis] + station * start[axis])
        } else if station > along {
            [0, 1].map(|axis| last[axis] + (station - along) * end[axis])
        } else {
            [0, 1].map(|axis| interp(station, &cumulative, &columns[axis]))
        };
        write(out, index, point)?;
    }
    Ok(())
}

/// Blends two equal-length point sets: `u = 0` gives `a`, `u = 1` gives `b`.
///
/// # Errors
///
/// Returns a SchemaError for a NaN or infinite input, and a GeometryError for a result that
/// overflows.
pub fn blend_points(a: &[f64], b: &[f64], u: f64, out: &mut [f64]) -> CoreResult<()> {
    let u = require_finite_input("u", u)?;
    let keep = 1.0 - u;
    for ((start, stop), blended) in a.iter().zip(b).zip(out.iter_mut()) {
        let start = require_finite_input(POINTS, *start)?;
        let stop = require_finite_input(POINTS, *stop)?;
        *blended = require_finite_result(MAPPED, keep * start + u * stop)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn contraction(shown: &str) -> Contraction {
        Contraction {
            shown: shown.to_owned(),
            context: ContextValue::Int(5),
        }
    }

    #[test]
    fn pushing_moves_points_off_the_anchor_only() -> CoreResult<()> {
        let mut out = [0.0; 4];
        push_radially(
            &[0.0, 0.0, 3.0, 4.0],
            [0.0, 0.0],
            5.0,
            &contraction("x"),
            &mut out,
        )?;
        assert_eq!(out, [0.0, 0.0, 6.0, 8.0]);
        Ok(())
    }

    #[test]
    fn contracting_past_the_closest_point_names_the_caller_amount() {
        let mut out = [0.0; 2];
        let err = push_radially(&[3.0, 0.0], [0.0, 0.0], -5.0, &contraction("5"), &mut out).err();
        let message = err.map(|e| e.message().to_owned());
        assert_eq!(
            message.as_deref(),
            Some("cannot contract by 5 m: a point is only 3.000 m away")
        );
    }

    #[test]
    fn respacing_extends_past_both_ends() -> CoreResult<()> {
        let mut out = [0.0; 6];
        respace_points(&[0.0, 0.0, 1.0, 0.0, 2.0, 0.0], 2.0, 0.5, &mut out)?;
        assert_eq!(out, [-1.0, 0.0, 1.0, 0.0, 3.0, 0.0]);
        Ok(())
    }

    #[test]
    fn respacing_without_a_long_piece_is_refused() {
        let coords: Vec<f64> = (0..5).flat_map(|i| [f64::from(i) * 4e-13, 0.0]).collect();
        let mut out = vec![0.0; coords.len()];
        let err = respace_points(&coords, 1.0, 0.5, &mut out).err();
        assert!(err.is_some_and(|e| e.message().contains("direction")));
    }

    #[test]
    fn blending_mixes_by_u() -> CoreResult<()> {
        let mut out = [0.0; 2];
        blend_points(&[0.0, 0.0], &[4.0, 2.0], 0.25, &mut out)?;
        assert_eq!(out, [1.0, 0.5]);
        Ok(())
    }
}
