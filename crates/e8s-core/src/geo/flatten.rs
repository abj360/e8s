//! flatten --- approximates a curve by a polyline whose chords stay within a tolerance
//!
//! Contains:
//!     INITIAL_SPLITS: the equal pieces every span between breaks starts as
//!     MAX_SUBDIVISION_DEPTH: bounds how often one piece is halved
//!     POLYLINE_HINT: the hint of the error for a polyline over its point cap
//!     Curve.chord_error(): returns the largest gap between a piece and its chord at 3 probes
//!     Curve.to_polyline(): returns vertices from start to end within a chord tolerance

use super::curve::{Curve, Shape};
use super::errors::{non_finite, require_geometry_size};
use super::numeric::{Point, is_finite_point, linspace, norm, unique_sorted};
use crate::base::{CoreError, CoreResult, ErrorCode, ErrorKind};

/// The equal pieces every span between breaks starts as.
pub const INITIAL_SPLITS: usize = 8;
/// Bounds how often one piece is halved.
pub const MAX_SUBDIVISION_DEPTH: u32 = 24;
/// The hint of the error for a polyline over its point cap.
pub const POLYLINE_HINT: &str = "pass a larger tol";
const POLYLINE_WHAT: &str = "polyline points";
const OPERATION: &str = "to_polyline";

impl Curve {
    /// Returns the largest distance, at a quarter, half and three quarters of the arc lengths
    /// from `lo` to `hi`, between the curve and the chord from its point at `lo` to `hi`.
    #[must_use]
    pub fn chord_error(&self, lo: f64, hi: f64) -> f64 {
        let span = hi - lo;
        let probes = [
            lo,
            lo + span / 4.0,
            (lo + hi) / 2.0,
            lo + 3.0 * span / 4.0,
            hi,
        ];
        let points = probes.map(|s| self.point(s));
        let [start, .., end] = points;
        let mut error = f64::NEG_INFINITY;
        for (probe, point) in probes.iter().zip(points).skip(1).take(3) {
            let w = (probe - lo) / span;
            let chord = [
                start[0] + w * (end[0] - start[0]),
                start[1] + w * (end[1] - start[1]),
            ];
            let gap = norm([point[0] - chord[0], point[1] - chord[1]]);
            if gap.is_nan() {
                return gap;
            }
            if gap > error {
                error = gap;
            }
        }
        error
    }

    /// Returns vertices from start to end whose chords stay within `tol` of the curve.
    ///
    /// Each span between breaks starts as `INITIAL_SPLITS` pieces; a piece whose chord error
    /// passes `tol` is halved, at most `MAX_SUBDIVISION_DEPTH` times. A polyline returns its
    /// own vertices, closing the loop when closed.
    ///
    /// # Errors
    ///
    /// Returns a GeometryError when `tol` is not a finite number above 0, when the result would
    /// pass `cap` vertices, or when the curve's length, a chord error or a vertex is not finite.
    pub fn to_polyline(&self, tol: f64, cap: i64) -> CoreResult<Vec<Point>> {
        if !(tol.is_finite() && tol > 0.0) {
            return Err(CoreError::new(
                ErrorKind::Geometry,
                ErrorCode::Geometry,
                format!("tol must be a finite number above 0, got {tol}"),
                "pass a tol above 0",
            ));
        }
        if let Shape::Polyline { vertices, .. } = &self.shape {
            return Ok(vertices.clone());
        }
        let length = self.require_finite_length(OPERATION)?;
        let mut breaks = self.breaks();
        breaks.extend([0.0, length]);
        let breaks = unique_sorted(breaks);
        let mut stations = Vec::new();
        stations.extend(breaks.first().copied());
        for span in breaks.windows(2) {
            let edges = linspace(span[0], span[1], INITIAL_SPLITS + 1);
            for piece in edges.windows(2) {
                if piece[1] > piece[0] {
                    self.subdivide(piece[0], piece[1], tol, cap, &mut stations)?;
                }
            }
        }
        let vertices: Vec<Point> = stations.into_iter().map(|s| self.point(s)).collect();
        if vertices.iter().all(|vertex| is_finite_point(*vertex)) {
            Ok(vertices)
        } else {
            Err(non_finite(self.kind.name(), OPERATION))
        }
    }

    /// Appends the end of every accepted piece of `lo..hi` to `stations`, in order.
    fn subdivide(
        &self,
        lo: f64,
        hi: f64,
        tol: f64,
        cap: i64,
        stations: &mut Vec<f64>,
    ) -> CoreResult<()> {
        let mut pending = vec![(lo, hi, 0_u32)];
        while let Some((lo, hi, depth)) = pending.pop() {
            let error = if depth >= MAX_SUBDIVISION_DEPTH {
                0.0
            } else {
                self.chord_error(lo, hi)
            };
            if !error.is_finite() {
                return Err(non_finite(self.kind.name(), OPERATION));
            }
            if error <= tol {
                stations.push(hi);
                let count = i64::try_from(stations.len()).unwrap_or(i64::MAX);
                require_geometry_size(count, cap, POLYLINE_WHAT, Some(POLYLINE_HINT))?;
                continue;
            }
            let mid = (lo + hi) / 2.0;
            pending.push((mid, hi, depth + 1));
            pending.push((lo, mid, depth + 1));
        }
        Ok(())
    }
}
