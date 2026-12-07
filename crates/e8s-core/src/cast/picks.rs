//! picks --- spatial picks of spots: the distance Python's `math.dist` gives, and `near`
//!
//! The distance is the geo area's port of CPython's `vector_norm`, whose exact products use
//! Dekker's split rather than a fused multiply-add, so every platform gives the same bits.
//!
//! Contains:
//!     distance(): returns the Euclidean distance of two points, rounded as `math.dist` rounds it
//!     near(): picks the points at most a radius from a point, in their order

use crate::base::CoreResult;
use crate::geo::alloc::push;
use crate::geo::numeric::dist;

const PICKED: &str = "picked spots";

/// Returns the Euclidean distance of two points, rounded as Python's `math.dist` rounds it.
///
/// An infinite difference gives infinity, else a NaN one gives NaN.
#[must_use]
pub fn distance(p: [f64; 2], q: [f64; 2]) -> f64 {
    dist(p, q)
}

/// Picks the points at most `radius` from `center`, as `math.dist(point, center) <= radius`
/// picks them, in their order.
///
/// Returns the indices of the picked points.
///
/// # Errors
///
/// Returns the out-of-memory error when the picked indices cannot be held.
pub fn near(points: &[[f64; 2]], center: [f64; 2], radius: f64) -> CoreResult<Vec<usize>> {
    let mut picked = Vec::new();
    for (index, &point) in points.iter().enumerate() {
        if distance(point, center) <= radius {
            push(&mut picked, index, PICKED)?;
        }
    }
    Ok(picked)
}
