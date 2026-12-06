//! select --- picks spots from candidates: well spread, at random, or nearest an anchor
//!
//! Each pick follows the numpy expression of `e8s.geo.spacing` element by element: a mean is a
//! running sum over the rows divided by their count, `np.argmax` takes the first largest value
//! (or the first NaN), `np.minimum` keeps a NaN, distances are `sqrt(dx * dx + dy * dy)`, and the
//! picked candidates come back in candidate order.
//!
//! Contains:
//!     MAX_THINNING_STEPS: bounds the distance updates one farthest-point selection may make
//!     farthest_points(): picks n candidates by greedy farthest-point selection
//!     random_points(): picks n distinct candidates with a seeded draw
//!     nearest_points(): picks the n candidates nearest an anchor, ties by y, then x, then order

use std::cmp::Ordering;

use crate::base::caps::{MAX_POINTS, MAX_SPOTS};
use crate::base::{CoreError, CoreResult, ErrorCode, ErrorKind};
use crate::rng::Pcg64;

use super::alloc::{push, vec_for};
use super::numeric::{Point, norm};
use super::spacing::spacing_error;

/// Bounds the distance updates one farthest-point selection may make, n picks times N
/// candidates: a cast's MAX_SPOTS spots from MAX_POINTS candidates, 5,000,000,000, the largest
/// pick any library caller asks for (about 8 s on macOS arm64). Checked before anything is
/// allocated, from n and N alone.
pub const MAX_THINNING_STEPS: u64 = MAX_SPOTS as u64 * MAX_POINTS as u64;
const PICKED: &str = "picked spots";
const DISTANCES: &str = "candidate distances";

fn too_much_work(n: usize, candidates: usize, steps: u64) -> CoreError {
    CoreError::new(
        ErrorKind::Geometry,
        ErrorCode::Geometry,
        format!(
            "picking {n} of {candidates} candidates needs {steps} steps, over the cap of \
             {MAX_THINNING_STEPS}"
        ),
        "pick fewer spots, or thin the candidates first with method=\"random\"",
    )
    .with_context("n", i64::try_from(n).unwrap_or(i64::MAX))
    .with_context("candidates", i64::try_from(candidates).unwrap_or(i64::MAX))
    .with_context("cap", i64::try_from(MAX_THINNING_STEPS).unwrap_or(i64::MAX))
}

fn too_many(n: usize, candidates: usize) -> CoreError {
    spacing_error(format!("only {candidates} candidates"), "lower n")
        .with_context("max_fit", i64::try_from(candidates).unwrap_or(i64::MAX))
        .with_context("n", i64::try_from(n).unwrap_or(i64::MAX))
}

/// Returns the index of the first NaN, else of the first largest value, as `np.argmax` does.
fn argmax(values: &[f64]) -> usize {
    let mut best = 0;
    for (index, &value) in values.iter().enumerate() {
        if value.is_nan() {
            return index;
        }
        if value > values.get(best).copied().unwrap_or(f64::NEG_INFINITY) {
            best = index;
        }
    }
    best
}

fn distance(p: Point, q: Point) -> f64 {
    norm([p[0] - q[0], p[1] - q[1]])
}

fn in_order(points: &[Point], mut picked: Vec<usize>) -> CoreResult<Vec<Point>> {
    picked.sort_unstable();
    let mut chosen = vec_for(picked.len(), PICKED)?;
    for index in picked {
        if let Some(&p) = points.get(index) {
            push(&mut chosen, p, PICKED)?;
        }
    }
    Ok(chosen)
}

/// Picks `n` candidates by greedy farthest-point selection, in candidate order: first the one
/// farthest from the candidates' mean, then each time the one farthest from all picked so far,
/// the first index winning ties.
///
/// # Errors
///
/// Returns a SpacingError for n of 0 or more than the candidates, a GeometryError when n times
/// the candidates passes MAX_THINNING_STEPS, before anything is allocated, and the
/// out-of-memory error when the distances cannot be held.
pub fn farthest_points(points: &[Point], n: usize) -> CoreResult<Vec<Point>> {
    if n == 0 {
        return Err(spacing_error("need at least 1 spot", "pass n >= 1").with_context("n", 0_i64));
    }
    if n > points.len() {
        return Err(too_many(n, points.len()));
    }
    let steps = (n as u64).saturating_mul(points.len() as u64);
    if steps > MAX_THINNING_STEPS {
        return Err(too_much_work(n, points.len(), steps));
    }
    let count = points.len() as f64;
    let (sum_x, sum_y) = points
        .iter()
        .fold((0.0, 0.0), |(x, y), p| (x + p[0], y + p[1]));
    let mean = [sum_x / count, sum_y / count];
    let mut nearest = vec_for(points.len(), DISTANCES)?;
    nearest.extend(points.iter().map(|&p| distance(p, mean)));
    let first = argmax(&nearest);
    let mut picked = vec_for(n, PICKED)?;
    picked.push(first);
    let anchor = points.get(first).copied().unwrap_or(mean);
    for (slot, &p) in nearest.iter_mut().zip(points) {
        *slot = distance(p, anchor);
    }
    while picked.len() < n {
        let next = argmax(&nearest);
        picked.push(next);
        let pick = points.get(next).copied().unwrap_or(anchor);
        for (slot, &p) in nearest.iter_mut().zip(points) {
            let gap = distance(p, pick);
            if !slot.is_nan() && (gap.is_nan() || gap < *slot) {
                *slot = gap;
            }
        }
    }
    in_order(points, picked)
}

/// Picks `n` distinct candidates with `rng`, as `rng.choice(len, size=n, replace=False)` draws
/// them, in candidate order.
///
/// # Errors
///
/// Returns a SpacingError for n of 0 or more than the candidates, and the generator's
/// SchemaError for a sample over its cap.
pub fn random_points(points: &[Point], n: usize, rng: &mut Pcg64) -> CoreResult<Vec<Point>> {
    if n == 0 {
        return Err(spacing_error("need at least 1 spot", "pass n >= 1").with_context("n", 0_i64));
    }
    if n > points.len() {
        return Err(too_many(n, points.len()));
    }
    in_order(points, rng.choice_without_replacement(points.len(), n)?)
}

fn by_value(a: f64, b: f64) -> Ordering {
    a.partial_cmp(&b).unwrap_or(Ordering::Equal)
}

/// Picks the `n` candidates nearest `anchor`, as a stable sort by distance, then y, then x
/// orders them, and returns them in candidate order.
///
/// # Errors
///
/// Returns a SpacingError for n over the candidates, and the out-of-memory error when the order
/// cannot be held.
pub fn nearest_points(points: &[Point], anchor: Point, n: usize) -> CoreResult<Vec<Point>> {
    if n > points.len() {
        return Err(spacing_error(
            format!("only {} spots fit", points.len()),
            "lower n or the interval",
        )
        .with_context("max_fit", i64::try_from(points.len()).unwrap_or(i64::MAX)));
    }
    let mut keyed = vec_for(points.len(), DISTANCES)?;
    keyed.extend(
        points
            .iter()
            .enumerate()
            .map(|(i, &p)| (distance(p, anchor), p, i)),
    );
    keyed.sort_unstable_by(|a, b| {
        by_value(a.0, b.0)
            .then_with(|| by_value(a.1[1], b.1[1]))
            .then_with(|| by_value(a.1[0], b.1[0]))
            .then_with(|| a.2.cmp(&b.2))
    });
    let mut picked = vec_for(n, PICKED)?;
    picked.extend(keyed.iter().take(n).map(|&(_, _, index)| index));
    in_order(points, picked)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn farthest_points_start_far_from_the_mean() -> CoreResult<()> {
        let picked = farthest_points(&[[0.0, 0.0], [1.0, 0.0], [9.0, 0.0]], 2)?;
        assert_eq!(picked, vec![[0.0, 0.0], [9.0, 0.0]]);
        let ties = farthest_points(&[[-1.0, 0.0], [1.0, 0.0], [0.0, 0.0]], 1)?;
        assert_eq!(ties, vec![[-1.0, 0.0]]);
        Ok(())
    }

    #[test]
    fn farthest_points_refuse_work_past_the_cap() {
        let points = vec![[0.0, 0.0]; 1_000_000];
        let refused = farthest_points(&points, 5_001).err();
        assert_eq!(
            refused.as_ref().map(CoreError::kind),
            Some(ErrorKind::Geometry)
        );
        assert_eq!(MAX_THINNING_STEPS, 5_000_000_000);
    }

    #[test]
    fn nearest_points_break_ties_by_y_then_x() -> CoreResult<()> {
        let points = [[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0], [3.0, 3.0]];
        let picked = nearest_points(&points, [0.0, 0.0], 2)?;
        assert_eq!(picked, vec![[-1.0, 0.0], [0.0, -1.0]]);
        Ok(())
    }

    #[test]
    fn random_points_are_distinct_and_in_order() -> CoreResult<()> {
        let points: Vec<Point> = (0..10).map(|i| [f64::from(i), 0.0]).collect();
        let picked = random_points(&points, 3, &mut Pcg64::from_seed(1))?;
        assert_eq!(picked.len(), 3);
        assert!(picked.windows(2).all(|pair| pair[0][0] < pair[1][0]));
        Ok(())
    }
}
