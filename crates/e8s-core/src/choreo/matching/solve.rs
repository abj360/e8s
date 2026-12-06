//! solve --- proper crossings of straight moves, and the NaN check of the points they join
//!
//! A proper crossing meets strictly inside both moves; touching ends, shared endpoints,
//! collinear overlaps and zero-length moves do not count. Each orientation is the sign of a
//! cross product whose two products are rounded before they are subtracted, as numpy rounds
//! them.
//!
//! Contains:
//!     crosses(): reports whether the move s->e properly crosses the move p->q
//!     crossing_mask(): flags which moves properly cross one given move
//!     count_crossings(): counts pairs of straight moves that properly cross
//!     require_no_nan_points(): refuses a NaN coordinate with a SchemaError

use crate::base::{CoreError, CoreResult, ErrorCode, ErrorKind};
use crate::geo::numeric::Point;

/// Returns the sign of the turn a -> b -> c: 1 left, -1 right, 0 straight or undefined.
fn orient(a: Point, b: Point, c: Point) -> i8 {
    let (d1x, d1y) = (b[0] - a[0], b[1] - a[1]);
    let (d2x, d2y) = (c[0] - a[0], c[1] - a[1]);
    let left = d1x * d2y;
    let right = d1y * d2x;
    let turn = left - right;
    if turn > 0.0 {
        1
    } else if turn < 0.0 {
        -1
    } else {
        0
    }
}

/// Reports whether the move s->e properly crosses the move p->q.
#[must_use]
pub fn crosses(p: Point, q: Point, s: Point, e: Point) -> bool {
    orient(p, q, s) * orient(p, q, e) < 0 && orient(s, e, p) * orient(s, e, q) < 0
}

/// Flags moves starts[i]→ends[i] that properly cross the move p→q.
///
/// A proper crossing meets strictly inside both moves; touching ends, shared endpoints,
/// collinear overlaps and zero-length moves do not count.
pub fn crossing_mask(p: Point, q: Point, starts: &[Point], ends: &[Point], out: &mut [bool]) {
    for ((flag, &s), &e) in out.iter_mut().zip(starts).zip(ends) {
        *flag = crosses(p, q, s, e);
    }
}

/// Counts pairs of straight moves that properly cross.
#[must_use]
pub fn count_crossings(starts: &[Point], ends: &[Point]) -> usize {
    let moves = starts.len().min(ends.len());
    let mut total = 0;
    for i in 0..moves {
        for k in i + 1..moves {
            total += usize::from(crosses(starts[i], ends[i], starts[k], ends[k]));
        }
    }
    total
}

/// Refuses a NaN coordinate among `points`, naming `what` and the point's index.
///
/// # Errors
///
/// Returns a SchemaError naming the first point with a NaN coordinate.
pub fn require_no_nan_points(points: &[Point], what: &str) -> CoreResult<()> {
    let Some(at) = points
        .iter()
        .position(|point| point.iter().any(|c| c.is_nan()))
    else {
        return Ok(());
    };
    Err(CoreError::new(
        ErrorKind::Schema,
        ErrorCode::Schema,
        format!("{what} point {at} has a NaN coordinate"),
        "give every point finite or infinite coordinates, never NaN",
    )
    .with_context("what", what)
    .with_context("index", i64::try_from(at).unwrap_or(i64::MAX)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_x_crosses_and_touching_or_collinear_moves_do_not() {
        assert!(crosses([0.0, 0.0], [2.0, 2.0], [0.0, 2.0], [2.0, 0.0]));
        assert!(!crosses([0.0, 0.0], [2.0, 2.0], [2.0, 2.0], [3.0, 0.0]));
        assert!(!crosses([0.0, 0.0], [2.0, 0.0], [1.0, 0.0], [3.0, 0.0]));
        assert!(!crosses([0.0, 0.0], [0.0, 0.0], [-1.0, -1.0], [1.0, 1.0]));
        assert!(!crosses([0.0, 0.0], [2.0, 2.0], [1.0, 1.0], [2.0, 0.0]));
    }

    #[test]
    fn an_undefined_turn_never_crosses() {
        let inf = f64::INFINITY;
        assert!(!crosses([0.0, 0.0], [inf, inf], [0.0, 2.0], [2.0, 0.0]));
    }

    #[test]
    fn counts_each_crossing_pair_once() {
        let starts = [[0.0, 0.0], [0.0, 2.0], [1.0, -1.0]];
        let ends = [[2.0, 2.0], [2.0, 0.0], [1.0, 3.0]];
        assert_eq!(count_crossings(&starts, &ends), 3);
        let mut out = [false; 3];
        crossing_mask(starts[0], ends[0], &starts, &ends, &mut out);
        assert_eq!(out, [false, true, true]);
    }

    #[test]
    fn refuses_a_nan_coordinate() {
        assert!(require_no_nan_points(&[[0.0, 1.0]], "start").is_ok());
        let Err(err) = require_no_nan_points(&[[0.0, 1.0], [f64::NAN, 0.0]], "start") else {
            unreachable!("NaN passed");
        };
        assert_eq!(err.kind(), ErrorKind::Schema);
    }
}
