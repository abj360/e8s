//! measure --- lengths, centroids, bounds, gaps, distances, curvature and mirror symmetry of
//! points, as `e8s.geo.measure` computed them with numpy and scipy
//!
//! Each measure follows its numpy expression element by element: a piece's length is
//! `sqrt(dx * dx + dy * dy)`, a sum over a column or a list of gaps is numpy's pairwise sum,
//! a sum over rows is a running sum, a minimum prefers -0.0 to 0.0 and a maximum 0.0 to -0.0
//! (as numpy's arm64 build does), and a NaN propagates through both. Nearest neighbours come
//! from `neighbours`, and the best mirror axis from `fminbound`, scipy's bounded search.
//!
//! Contains:
//!     STRAIGHT_TOL: the piece length under which a piece is dropped, and the span under which
//!         points are not searched for a mirror axis
//!     polyline_length(): returns the length of points read as an open polyline
//!     segment_lengths(): returns the length of each piece between consecutive points
//!     mean_point(): returns the mean of the points
//!     weighted_centroid(): returns the centroid of a polyline's pieces, weighted by length
//!     bounds(): returns the smallest and largest x and y
//!     GapStats: the mean, minimum, maximum and population standard deviation of gaps
//!     gap_stats(): summarizes gaps
//!     nearest_gaps(): returns each point's distance to its nearest other point
//!     fill_distances(): writes every distance from the points of `a` to those of `b`
//!     mirror_gaps(): returns how far each point mirrored across x = axis lands from the nearest
//!     curvature_range(): returns the smallest and largest turning angle per meter
//!     AxisSearch: the symmetry error and the points the axis search evaluated
//!     symmetry_search(): finds the vertical axis the points mirror best across

use crate::base::{CoreError, CoreResult, ErrorCode, ErrorKind};

use super::alloc::{push, vec_for};
use super::fminbound::{MAX_EVALUATIONS, XATOL, fminbound};
use super::font_strokes::pairwise_sum_by;
use super::neighbours::{NO_SKIP, NearestIndex, Searcher, squared_distance};
use super::numeric::{Point, norm};

/// The piece length under which a piece is dropped from curvature, and the span of x under
/// which points are not searched for a mirror axis.
pub const STRAIGHT_TOL: f64 = 1e-12;
const LENGTHS: &str = "piece lengths";
const GAPS: &str = "gaps";
const PIECES: &str = "pieces";
const EVALUATIONS: &str = "axis evaluations";
/// The neighbour step cap the measures enforce; Rust tests lower it to reach it cheaply.
#[cfg(not(test))]
const MAX_NEIGHBOUR_STEPS_IN_USE: u64 = super::neighbours::MAX_NEIGHBOUR_STEPS;
#[cfg(test)]
const MAX_NEIGHBOUR_STEPS_IN_USE: u64 = TEST_NEIGHBOUR_STEPS;
/// The lowered cap Rust tests use, far above their small inputs' steps.
#[cfg(test)]
const TEST_NEIGHBOUR_STEPS: u64 = 2_000_000;

fn piece(points: &[Point], i: usize) -> Point {
    let (p, q) = (points[i], points[i + 1]);
    [q[0] - p[0], q[1] - p[1]]
}

/// Returns the smaller of two values as numpy's minimum does: a NaN wins, then -0.0 over 0.0.
fn least(a: f64, b: f64) -> f64 {
    if a.is_nan() {
        a
    } else if b.is_nan() || b < a || (b == a && b.is_sign_negative()) {
        b
    } else {
        a
    }
}

/// Returns the larger of two values as numpy's maximum does: a NaN wins, then 0.0 over -0.0.
fn greatest(a: f64, b: f64) -> f64 {
    if a.is_nan() {
        a
    } else if b.is_nan() || b > a || (b == a && a.is_sign_negative()) {
        b
    } else {
        a
    }
}

fn require_finite(points: &[Point]) -> CoreResult<()> {
    let Some(bad) = points.iter().flatten().find(|value| !value.is_finite()) else {
        return Ok(());
    };
    Err(CoreError::new(
        ErrorKind::Schema,
        ErrorCode::Schema,
        format!("points must be finite to find neighbours, got {bad:?}"),
        "pass finite coordinates",
    ))
}

/// Returns the length of points read as an open polyline: numpy's pairwise sum of the pieces.
#[must_use]
pub fn polyline_length(points: &[Point]) -> f64 {
    let pieces = points.len().saturating_sub(1);
    pairwise_sum_by(pieces, &|i| norm(piece(points, i)))
}

/// Returns the length of each piece between consecutive points.
///
/// # Errors
///
/// Returns the out-of-memory error when the lengths cannot be held.
pub fn segment_lengths(points: &[Point]) -> CoreResult<Vec<f64>> {
    let pieces = points.len().saturating_sub(1);
    let mut lengths = vec_for(pieces, LENGTHS)?;
    lengths.extend((0..pieces).map(|i| norm(piece(points, i))));
    Ok(lengths)
}

/// Returns the mean of the points: a running sum of each column divided by the count.
#[must_use]
pub fn mean_point(points: &[Point]) -> Point {
    let count = points.len() as f64;
    let [x, y] = points
        .iter()
        .fold([0.0, 0.0], |[x, y], p| [x + p[0], y + p[1]]);
    [x / count, y / count]
}

/// Returns the centroid of a polyline's pieces: each piece's midpoint weighted by its length,
/// a running sum over the pieces divided by the pairwise sum of the lengths.
#[must_use]
pub fn weighted_centroid(points: &[Point]) -> Point {
    let pieces = points.len().saturating_sub(1);
    let mut sum = [0.0, 0.0];
    for i in 0..pieces {
        let (p, q) = (points[i], points[i + 1]);
        let weight = norm(piece(points, i));
        for axis in 0..2 {
            sum[axis] += (p[axis] + q[axis]) / 2.0 * weight;
        }
    }
    let total = pairwise_sum_by(pieces, &|i| norm(piece(points, i)));
    [sum[0] / total, sum[1] / total]
}

/// Returns `[min_x, min_y, max_x, max_y]` of at least one point.
#[must_use]
pub fn bounds(points: &[Point]) -> [f64; 4] {
    let first = points.first().copied().unwrap_or([f64::NAN, f64::NAN]);
    points.iter().skip(1).fold(
        [first[0], first[1], first[0], first[1]],
        |[x0, y0, x1, y1], p| {
            [
                least(x0, p[0]),
                least(y0, p[1]),
                greatest(x1, p[0]),
                greatest(y1, p[1]),
            ]
        },
    )
}

/// The mean, minimum, maximum and population standard deviation of gaps.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GapStats {
    /// The mean gap.
    pub mean: f64,
    /// The smallest gap.
    pub min: f64,
    /// The largest gap.
    pub max: f64,
    /// The population standard deviation, `sqrt(mean((gap - mean) ** 2))`.
    pub std: f64,
}

/// Summarizes at least one gap as numpy's `mean`, `min`, `max` and `std` do.
#[must_use]
pub fn gap_stats(gaps: &[f64]) -> GapStats {
    let count = gaps.len() as f64;
    let mean = pairwise_sum_by(gaps.len(), &|i| gaps[i]) / count;
    let first = gaps.first().copied().unwrap_or(f64::NAN);
    let (min, max) = gaps.iter().skip(1).fold((first, first), |(low, high), &g| {
        (least(low, g), greatest(high, g))
    });
    let spread = pairwise_sum_by(gaps.len(), &|i| {
        let d = gaps[i] - mean;
        d * d
    });
    GapStats {
        mean,
        min,
        max,
        std: (spread / count).sqrt(),
    }
}

/// Returns each point's distance to its nearest other point; a point at the same place as
/// another is 0 from it, and a lone point is infinitely far.
///
/// # Errors
///
/// Returns a SchemaError for a coordinate that is not finite, and the out-of-memory error when
/// the index or the gaps cannot be held.
pub fn nearest_gaps(points: &[Point]) -> CoreResult<Vec<f64>> {
    require_finite(points)?;
    let index = NearestIndex::build(points)?;
    let mut searcher = index.searcher(MAX_NEIGHBOUR_STEPS_IN_USE)?;
    let mut gaps = vec_for(points.len(), GAPS)?;
    for (i, &p) in points.iter().enumerate() {
        gaps.push(index.nearest(p, i, &mut searcher)?.sqrt());
    }
    Ok(gaps)
}

/// Writes the distance from each point of `a` to each point of `b` into `out`, row by row, as
/// `cdist` computes it: `sqrt(dx * dx + dy * dy)`. `out` holds `a.len() * b.len()` values.
pub fn fill_distances(a: &[Point], b: &[Point], out: &mut [f64]) {
    if b.is_empty() {
        return;
    }
    for (p, row) in a.iter().zip(out.chunks_exact_mut(b.len())) {
        for (q, slot) in b.iter().zip(row) {
            *slot = squared_distance(*p, *q).sqrt();
        }
    }
}

fn mirror_error(axis: f64) -> CoreError {
    CoreError::new(
        ErrorKind::Geometry,
        ErrorCode::Geometry,
        format!("mirroring across x = {axis:?} moves a point past the largest finite coordinate"),
        "mirror across an axis among the points",
    )
    .with_context("axis_x", axis)
}

fn mirrored(p: Point, axis: f64) -> CoreResult<Point> {
    let x = -p[0] + 2.0 * axis;
    if x.is_finite() {
        Ok([x, p[1]])
    } else {
        Err(mirror_error(axis))
    }
}

/// Returns the largest squared gap of the points mirrored across x = `axis` from `index`; a
/// query that cannot raise the largest so far stops at its first point within it.
fn largest_mirror_gap(
    points: &[Point],
    index: &NearestIndex,
    searcher: &mut Searcher,
    axis: f64,
) -> CoreResult<f64> {
    let mut largest = f64::NEG_INFINITY;
    for &p in points {
        let gap = index.nearest_beyond(mirrored(p, axis)?, NO_SKIP, largest, searcher)?;
        largest = greatest(largest, gap);
    }
    Ok(largest)
}

/// Returns how far each point, mirrored across x = `axis`, lands from the nearest point.
///
/// # Errors
///
/// Returns a SchemaError for a coordinate that is not finite, a GeometryError when a mirrored
/// coordinate overflows, and the out-of-memory error when the index or gaps cannot be held.
pub fn mirror_gaps(points: &[Point], axis: f64) -> CoreResult<Vec<f64>> {
    require_finite(points)?;
    let mut images = vec_for(points.len(), GAPS)?;
    for &p in points {
        images.push(mirrored(p, axis)?);
    }
    let index = NearestIndex::build(points)?;
    let mut searcher = index.searcher(MAX_NEIGHBOUR_STEPS_IN_USE)?;
    let mut gaps = vec_for(points.len(), GAPS)?;
    for &q in &images {
        gaps.push(index.nearest(q, NO_SKIP, &mut searcher)?.sqrt());
    }
    Ok(gaps)
}

/// Returns the smallest and largest discrete curvature of points read as a polyline: at each
/// interior point, the turning angle over the mean length of the two pieces meeting there.
/// Pieces no longer than `STRAIGHT_TOL` are dropped first; fewer than two pieces give zero.
///
/// # Errors
///
/// Returns the out-of-memory error when the kept pieces cannot be held.
pub fn curvature_range(points: &[Point]) -> CoreResult<(f64, f64)> {
    let mut kept = vec_for(points.len().saturating_sub(1), PIECES)?;
    for i in 0..points.len().saturating_sub(1) {
        let vector = piece(points, i);
        let length = norm(vector);
        if length > STRAIGHT_TOL {
            push(&mut kept, (vector, length), PIECES)?;
        }
    }
    if kept.len() < 2 {
        return Ok((0.0, 0.0));
    }
    let curvature = |pair: &[(Point, f64)]| {
        let ((a, la), (b, lb)) = (pair[0], pair[1]);
        let cross = a[0] * b[1] - a[1] * b[0];
        let dot = a[0] * b[0] + a[1] * b[1];
        libm::atan2(cross, dot).abs() / ((la + lb) / 2.0)
    };
    let mut values = kept.windows(2).map(curvature);
    let first = values.next().unwrap_or(0.0);
    Ok(values.fold((first, first), |(low, high), k| {
        (least(low, k), greatest(high, k))
    }))
}

/// The symmetry error of points and the points the bounded axis search evaluated.
#[derive(Clone, Debug, PartialEq)]
pub struct AxisSearch {
    /// The smallest largest-mirror-gap over the mean axis, the mid axis and the searched one.
    pub error: f64,
    /// Each axis x the bounded search evaluated, in order, with the largest gap there.
    pub evaluated: Vec<Point>,
}

/// Finds the vertical axis the points mirror best across: the smallest largest mirror gap over
/// the axis through the mean x, the axis midway across, and, when the points span more than
/// `STRAIGHT_TOL` in x, scipy's bounded search between the smallest and largest x.
///
/// # Errors
///
/// Returns a SchemaError for a coordinate that is not finite, a GeometryError when a mirrored
/// coordinate overflows, and the out-of-memory error when the index cannot be held.
pub fn symmetry_search(points: &[Point]) -> CoreResult<AxisSearch> {
    require_finite(points)?;
    if points.is_empty() {
        return Err(CoreError::new(
            ErrorKind::Geometry,
            ErrorCode::Geometry,
            "need at least 1 point to search for a mirror axis",
            "select or pass more spots",
        ));
    }
    let count = points.len();
    let mean = pairwise_sum_by(count, &|i| points[i][0]) / count as f64;
    let [low, _, high, _] = bounds(points);
    let index = NearestIndex::build(points)?;
    let mut searcher = index.searcher(MAX_NEIGHBOUR_STEPS_IN_USE)?;
    let mut error_at = |axis: f64| -> CoreResult<f64> {
        Ok(largest_mirror_gap(points, &index, &mut searcher, axis)?.sqrt())
    };
    let mut errors = vec![error_at(mean)?, error_at((low + high) / 2.0)?];
    let mut evaluated = Vec::new();
    if high - low > STRAIGHT_TOL {
        let found = fminbound(
            |axis| {
                let error = error_at(axis)?;
                push(&mut evaluated, [axis, error], EVALUATIONS)?;
                Ok(error)
            },
            low,
            high,
            XATOL,
            MAX_EVALUATIONS,
        )?;
        errors.push(found.fun);
    }
    let error = errors
        .iter()
        .skip(1)
        .fold(errors[0], |best, &e| if e < best { e } else { best });
    Ok(AxisSearch { error, evaluated })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geo::alloc::TEST_LIMIT_BYTES;

    fn past_the_test_limit() -> Vec<Point> {
        let count = TEST_LIMIT_BYTES / size_of::<f64>() + 2;
        (0..count).map(|i| [i as f64, 0.0]).collect()
    }

    fn assert_kind<T>(result: CoreResult<T>, kind: ErrorKind) {
        assert!(result.is_err_and(|err| err.kind() == kind && !err.hint().is_empty()));
    }

    #[test]
    fn bounds_and_gaps_prefer_negative_zero_low_and_positive_zero_high() {
        let [low_x, low_y, high_x, high_y] = bounds(&[[0.0, -0.0], [-0.0, 0.0]]);
        assert!(low_x.is_sign_negative() && low_y.is_sign_negative());
        assert!(high_x.is_sign_positive() && high_y.is_sign_positive());
        let stats = gap_stats(&[-0.0, 0.0]);
        assert!(stats.min.is_sign_negative() && stats.max.is_sign_positive());
    }

    #[test]
    fn gap_stats_are_numpys_mean_min_max_and_population_std() {
        let stats = gap_stats(&[1.0, 2.0, 3.0, 4.0]);
        assert_eq!((stats.mean, stats.min, stats.max), (2.5, 1.0, 4.0));
        assert_eq!(stats.std, 1.25_f64.sqrt());
    }

    #[test]
    fn lengths_centroids_and_curvature_follow_the_pieces() -> CoreResult<()> {
        let points = [[0.0, 0.0], [4.0, 0.0], [4.0, 2.0]];
        assert_eq!(polyline_length(&points), 6.0);
        assert_eq!(segment_lengths(&points)?, vec![4.0, 2.0]);
        assert_eq!(mean_point(&points), [8.0 / 3.0, 2.0 / 3.0]);
        assert_eq!(weighted_centroid(&points), [16.0 / 6.0, 2.0 / 6.0]);
        let turn = std::f64::consts::FRAC_PI_2 / 3.0;
        assert_eq!(curvature_range(&points)?, (turn, turn));
        assert_eq!(
            curvature_range(&[[0.0, 0.0], [0.0, 0.0], [1.0, 0.0]])?,
            (0.0, 0.0)
        );
        Ok(())
    }

    #[test]
    fn nearest_and_mirror_gaps_measure_to_the_closest_point() -> CoreResult<()> {
        let points = [[-1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [4.0, 4.0]];
        assert_eq!(nearest_gaps(&points)?, vec![2.0, 0.0, 0.0, 5.0]);
        assert_eq!(mirror_gaps(&points, 0.0)?, vec![0.0, 0.0, 0.0, 5.0]);
        let mut out = [0.0; 2];
        fill_distances(&points[..1], &points[2..], &mut out);
        assert_eq!(out, [2.0, 41.0_f64.sqrt()]);
        Ok(())
    }

    #[test]
    fn symmetry_search_finds_the_mirror_axis_of_mirrored_points() -> CoreResult<()> {
        let found = symmetry_search(&[[3.0, 0.0], [5.0, 1.0], [7.0, 0.0]])?;
        assert_eq!(found.error, 0.0);
        assert!(!found.evaluated.is_empty() && found.evaluated.len() <= MAX_EVALUATIONS);
        let straight = symmetry_search(&[[2.0, 0.0], [2.0, 5.0]])?;
        assert!(straight.evaluated.is_empty());
        Ok(())
    }

    fn largest_gap(points: &[Point], axis: f64) -> CoreResult<f64> {
        Ok(mirror_gaps(points, axis)?
            .into_iter()
            .fold(f64::NEG_INFINITY, f64::max))
    }

    #[test]
    fn symmetry_search_keeps_the_largest_gap_and_the_smallest_candidate() -> CoreResult<()> {
        let points = [[0.0, 0.0], [1.0, 0.0], [10.0, 0.0], [2.0, 3.0], [9.0, 0.5]];
        let found = symmetry_search(&points)?;
        for &[axis, error] in &found.evaluated {
            assert_eq!(error, largest_gap(&points, axis)?);
        }
        let mean = points.iter().map(|p| p[0]).sum::<f64>() / points.len() as f64;
        let mut candidates = vec![largest_gap(&points, mean)?, largest_gap(&points, 5.0)?];
        candidates.extend(found.evaluated.iter().map(|&[_, error]| error));
        let smallest = candidates.iter().copied().fold(f64::INFINITY, f64::min);
        let largest = candidates.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        assert!(smallest < largest);
        assert_eq!(found.error, smallest);
        Ok(())
    }

    #[test]
    fn measures_refuse_points_they_cannot_search() {
        assert_kind(symmetry_search(&[]), ErrorKind::Geometry);
        assert_kind(nearest_gaps(&[[0.0, f64::INFINITY]]), ErrorKind::Schema);
        assert_kind(mirror_gaps(&[[f64::NAN, 0.0]], 0.0), ErrorKind::Schema);
        assert_kind(mirror_gaps(&[[-1e308, 0.0]], 1e308), ErrorKind::Geometry);
        assert_kind(
            symmetry_search(&[[-1e308, 0.0], [1e308, 0.0]]),
            ErrorKind::Geometry,
        );
    }

    #[test]
    fn neighbour_measures_refuse_work_past_the_cap() {
        let mut points: Vec<Point> = (0..2_000)
            .map(|i| {
                let angle = f64::from(i) / 2_000.0 * std::f64::consts::TAU;
                [10.0 + 5.0 * angle.cos(), 5.0 * angle.sin()]
            })
            .collect();
        points.extend([[-10.0, 0.0]; 2_000]);
        assert_kind(mirror_gaps(&points, 0.0), ErrorKind::Geometry);
        assert_kind(symmetry_search(&points), ErrorKind::Geometry);
        assert!(nearest_gaps(&points).is_ok());
    }

    #[test]
    fn measures_refuse_lists_too_large_to_hold() {
        let points = past_the_test_limit();
        assert!(segment_lengths(&points).is_err_and(|err| err.is_out_of_memory()));
        assert!(nearest_gaps(&points).is_err_and(|err| err.is_out_of_memory()));
        assert!(mirror_gaps(&points, 0.0).is_err_and(|err| err.is_out_of_memory()));
        assert!(curvature_range(&points).is_err_and(|err| err.is_out_of_memory()));
        assert!(symmetry_search(&points).is_err_and(|err| err.is_out_of_memory()));
    }
}
