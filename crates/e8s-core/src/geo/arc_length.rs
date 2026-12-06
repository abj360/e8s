//! arc_length --- the chord table that maps arc length to the native parameter of a curve
//!
//! Contains:
//!     TABLE_SAMPLES: the default table size of a sampled curve
//!     Table: the native parameters of evenly spaced samples and the arc length at each
//!     Table.build(): samples a native parameterization and sums the chord lengths
//!     Table.length(): returns the arc length at the last sample
//!     Table.parameter(): maps an arc length to the native parameter, as `np.interp` does
//!     Table.arc_length(): maps a native parameter to its arc length, as `np.interp` does
//!     require_table_size(): refuses a table of more than MAX_TABLE samples

use super::errors::require_geometry_size;
use super::native::Native;
use super::numeric::{cumulative, interp, linspace};
use crate::base::CoreResult;
use crate::base::caps::MAX_TABLE;

/// The default table size of a sampled curve.
pub const TABLE_SAMPLES: i64 = 2048;
const TABLE_WHAT: &str = "curve table samples";

/// Refuses a table of a negative size or of more than `MAX_TABLE` samples, before it is built.
///
/// # Errors
///
/// Returns the GeometryError of `require_geometry_size` for "curve table samples".
pub fn require_table_size(samples: i64) -> CoreResult<()> {
    require_geometry_size(samples, MAX_TABLE, TABLE_WHAT, None)
}

/// The native parameters of evenly spaced samples, t from 0 to 1, and the arc length at each.
#[derive(Clone, Debug, PartialEq)]
pub struct Table {
    t: Vec<f64>,
    s: Vec<f64>,
}

impl Table {
    /// Samples `native` at `samples` evenly spaced parameters and sums the chord lengths.
    ///
    /// # Errors
    ///
    /// Returns a GeometryError when `samples` is negative or over `MAX_TABLE`, before any
    /// sample is taken.
    pub fn build(native: &Native, samples: i64) -> CoreResult<Self> {
        require_table_size(samples)?;
        let t = linspace(0.0, 1.0, usize::try_from(samples).unwrap_or_default());
        let points: Vec<_> = t.iter().map(|&at| native.evaluate(at)).collect();
        let s = cumulative(&points)?;
        Ok(Self { t, s })
    }

    /// Returns the arc length at the last sample; NaN or infinite when a chord overflowed.
    #[must_use]
    pub fn length(&self) -> f64 {
        self.s.last().copied().unwrap_or(0.0)
    }

    /// Maps arc length `s` to the native parameter, as `np.interp(s, table_s, table_t)` does.
    #[must_use]
    pub fn parameter(&self, s: f64) -> f64 {
        interp(s, &self.s, &self.t)
    }

    /// Maps native parameter `t` to its arc length, as `np.interp(t, table_t, table_s)` does.
    #[must_use]
    pub fn arc_length(&self, t: f64) -> f64 {
        interp(t, &self.t, &self.s)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_straight_native_has_its_chord_length() {
        let native = Native::Spiral {
            center: [0.0, 0.0],
            r0: 1.0,
            r1: 1.0,
            turns: 1.0,
            start_deg: 0.0,
        };
        let Ok(table) = Table::build(&native, TABLE_SAMPLES) else {
            unreachable!("a 2048-sample table is under the cap");
        };
        assert!((table.length() - 2.0 * std::f64::consts::PI).abs() < 1e-5);
        assert_eq!(table.parameter(-1.0), 0.0);
        assert_eq!(table.parameter(1e9), 1.0);
    }

    #[test]
    fn a_table_over_the_cap_is_refused() {
        let native = Native::Spline {
            segments: Vec::new(),
        };
        let Err(err) = Table::build(&native, MAX_TABLE + 1) else {
            unreachable!("an oversized table was built");
        };
        assert_eq!(
            err.message(),
            "curve table samples would need 1000001, over the cap of 1000000"
        );
    }
}
