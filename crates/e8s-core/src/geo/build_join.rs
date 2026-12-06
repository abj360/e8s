//! build_join --- builds joins and trims of curves, with their depth and break count
//!
//! Contains:
//!     Curve.composite(): joins curves end to end
//!     Curve.trimmed(): views the piece of a curve between two arc lengths

use std::sync::Arc;

use super::alloc::{push, vec_for};
use super::curve::{Curve, Kind, Shape};
use super::errors::{reject_nan, require_depth};
use crate::base::{CoreError, CoreResult, ErrorCode, ErrorKind};

/// The two ends a trim adds to its base's breaks.
const TRIM_ENDS: usize = 2;
const OFFSETS_WHAT: &str = "part offsets";

impl Curve {
    /// Joins `parts` end to end; part i starts at the summed length of the parts before it.
    ///
    /// # Errors
    ///
    /// Returns a GeometryError for no parts, for parts nested `MAX_CURVE_DEPTH` deep, or for a
    /// part whose length is not finite.
    pub fn composite(parts: Vec<Arc<Self>>, closed: bool) -> CoreResult<Self> {
        if parts.is_empty() {
            return Err(CoreError::new(
                ErrorKind::Geometry,
                ErrorCode::Geometry,
                "a composite curve needs parts",
                "pass one or more curves",
            ));
        }
        let depth = nested_depth(parts.iter().map(|part| part.depth))?;
        let mut offsets = vec_for(parts.len().saturating_add(1), OFFSETS_WHAT)?;
        let mut total = 0.0;
        push(&mut offsets, total, OFFSETS_WHAT)?;
        for part in &parts {
            total += part.length()?;
            push(&mut offsets, total, OFFSETS_WHAT)?;
        }
        let break_count = parts.iter().fold(offsets.len(), |count, part| {
            count.saturating_add(part.listed_count())
        });
        Ok(Self {
            kind: Kind::Composite,
            depth,
            closed,
            break_count,
            shape: Shape::Composite { parts, offsets },
        })
    }

    /// Views the piece of `base` from arc length `s0` to `s1`, reversed when `s0 > s1`.
    ///
    /// # Errors
    ///
    /// Returns a SchemaError for a NaN arc length and a GeometryError for a base nested
    /// `MAX_CURVE_DEPTH` deep.
    pub fn trimmed(base: Arc<Self>, s0: f64, s1: f64) -> CoreResult<Self> {
        Ok(Self {
            kind: Kind::Trimmed,
            depth: nested_depth([base.depth])?,
            closed: false,
            break_count: base.listed_count().saturating_add(TRIM_ENDS),
            shape: Shape::Trimmed {
                base,
                s0: reject_nan("s0", s0)?,
                s1: reject_nan("s1", s1)?,
            },
        })
    }
}

/// Returns the nesting depth of a join or trim of curves at `depths`: one more than the deepest.
fn nested_depth(depths: impl IntoIterator<Item = u32>) -> CoreResult<u32> {
    let depth = depths
        .into_iter()
        .max()
        .unwrap_or_default()
        .saturating_add(1);
    require_depth(depth)?;
    Ok(depth)
}

#[cfg(test)]
mod tests {
    use super::super::alloc::TEST_LIMIT_BYTES;
    use super::super::errors::MAX_CURVE_DEPTH;
    use super::*;

    #[test]
    fn a_join_of_more_parts_than_the_test_limit_holds_offsets_for_is_refused() -> CoreResult<()> {
        let part = Arc::new(Curve::segment([0.0, 0.0], [1.0, 0.0])?);
        let parts = vec![part; TEST_LIMIT_BYTES / size_of::<f64>()];
        let Err(err) = Curve::composite(parts, false) else {
            unreachable!("offsets over the test limit were reserved");
        };
        assert!(err.is_out_of_memory(), "{err}");
        Ok(())
    }

    #[test]
    fn a_trim_past_the_depth_cap_is_refused() {
        let Ok(mut curve) = Curve::segment([0.0, 0.0], [1.0, 0.0]).map(Arc::new) else {
            unreachable!("a finite segment builds");
        };
        for level in 1..=MAX_CURVE_DEPTH {
            let Ok(trimmed) = Curve::trimmed(curve, 0.0, 1.0) else {
                unreachable!("level {level} is within the cap");
            };
            assert_eq!(trimmed.depth(), level);
            curve = Arc::new(trimmed);
        }
        let Err(err) = Curve::trimmed(Arc::clone(&curve), 0.0, 1.0) else {
            unreachable!("a trim past the cap was built");
        };
        assert_eq!(err.code(), ErrorCode::Geometry);
        assert!(Curve::composite(vec![curve], false).is_err());
    }

    #[test]
    fn a_join_takes_the_depth_of_its_deepest_part() {
        let Ok(shallow) = Curve::segment([0.0, 0.0], [1.0, 0.0]).map(Arc::new) else {
            unreachable!("a finite segment builds");
        };
        let mut deep = Arc::clone(&shallow);
        for _ in 0..3 {
            let Ok(trimmed) = Curve::trimmed(deep, 0.0, 1.0) else {
                unreachable!("three levels are within the cap");
            };
            deep = Arc::new(trimmed);
        }
        for parts in [
            vec![Arc::clone(&shallow), Arc::clone(&deep)],
            vec![deep, shallow],
        ] {
            let Ok(joined) = Curve::composite(parts, false) else {
                unreachable!("a four-level join builds");
            };
            assert_eq!(joined.depth(), 4);
        }
    }
}
