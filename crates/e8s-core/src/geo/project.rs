//! project --- finds the arc length of the point on a curve closest to a target
//!
//! Contains:
//!     PROJECT_SAMPLES: the evenly spaced arc lengths the scan measures
//!     PROJECT_REFINE_STEPS: the golden-section steps that refine the best sample
//!     GOLDEN: the golden-section ratio, (sqrt(5) - 1) / 2
//!     Curve.project(): returns the arc length of the point closest to a target

use super::curve::Curve;
use super::errors::reject_nan;
use super::numeric::{Point, linspace, norm};
use crate::base::CoreResult;

/// The evenly spaced arc lengths the scan measures.
pub const PROJECT_SAMPLES: usize = 512;
/// The golden-section steps that refine the best sample.
pub const PROJECT_REFINE_STEPS: usize = 60;
/// The golden-section ratio, (sqrt(5) - 1) / 2.
pub const GOLDEN: f64 = 0.618_033_988_749_894_9;

impl Curve {
    /// Returns the arc length of the point on the curve closest to `target`.
    ///
    /// A scan of `PROJECT_SAMPLES` evenly spaced arc lengths finds the best sample, the first
    /// one on a tie; golden-section search then refines it within one sample step either side.
    ///
    /// # Errors
    ///
    /// Returns a SchemaError for a NaN target coordinate and a GeometryError when the length
    /// is not finite.
    pub fn project(&self, target: Point) -> CoreResult<f64> {
        let target = [reject_nan("p", target[0])?, reject_nan("p", target[1])?];
        let total = self.length()?;
        let grid = linspace(0.0, total, PROJECT_SAMPLES);
        let distance = |s: f64| {
            let point = self.point(self.wrap(s));
            norm([point[0] - target[0], point[1] - target[1]])
        };
        let mut best = 0;
        let mut best_distance = f64::INFINITY;
        for (index, s) in grid.iter().enumerate() {
            let here = distance(*s);
            if here.is_nan() {
                best = index;
                break;
            }
            if index == 0 || here < best_distance {
                best = index;
                best_distance = here;
            }
        }
        let step = total / (PROJECT_SAMPLES - 1) as f64;
        let center = grid.get(best).copied().unwrap_or(0.0);
        let (mut lo, mut hi) = (center - step, center + step);
        if !self.closed {
            lo = if 0.0 > lo { 0.0 } else { lo };
            hi = if total < hi { total } else { hi };
        }
        for _ in 0..PROJECT_REFINE_STEPS {
            let (a, b) = (hi - GOLDEN * (hi - lo), lo + GOLDEN * (hi - lo));
            if distance(a) < distance(b) {
                hi = b;
            } else {
                lo = a;
            }
        }
        Ok(self.wrap((lo + hi) / 2.0))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn golden_is_the_float_of_its_formula() {
        assert_eq!(GOLDEN, (5.0_f64.sqrt() - 1.0) / 2.0);
    }

    #[test]
    fn a_point_beside_a_segment_projects_to_its_foot() {
        let Ok(segment) = Curve::segment([0.0, 0.0], [4.0, 0.0]) else {
            unreachable!("a finite segment builds");
        };
        let Ok(s) = segment.project([1.5, 3.0]) else {
            unreachable!("a finite target projects");
        };
        assert!((s - 1.5).abs() < 1e-6);
        assert!(segment.project([f64::NAN, 0.0]).is_err());
    }
}
