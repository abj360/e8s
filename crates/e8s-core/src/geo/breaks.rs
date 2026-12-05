//! breaks --- the arc lengths where a curve's pieces meet
//!
//! Every list grows through the fallible helpers, so a join that reuses one part at every
//! level, whose list doubles per level, gets the out-of-memory error once a list cannot grow,
//! instead of aborting the process.
//!
//! Contains:
//!     MAX_CURVE_BREAKS: bounds the arc lengths one curve's breaks gather
//!     BREAKS_HINT: the hint of the error for a curve past MAX_CURVE_BREAKS
//!     Curve.breaks(): returns the arc lengths where the curve's pieces meet

use super::alloc::{collect, extend, reserve};
use super::curve::{BREAK_MERGE_TOL_M, Curve, Shape};
use super::errors::require_geometry_size;
use super::numeric::{linspace_value, unique_sorted};
use crate::base::CoreResult;

const BREAKS_WHAT: &str = "break arc lengths";
/// Bounds the arc lengths one curve's breaks gather before repeats are dropped. A polyline of
/// a million points has a million; this cap holds 16 of them joined. At the cap the list takes
/// about 2 s and 170 MiB (measured 2026-12-04, macOS arm64), and a join that reuses one part
/// at each of 22 levels reaches it.
pub const MAX_CURVE_BREAKS: usize = 1 << 24;
/// The hint of the error for a curve past `MAX_CURVE_BREAKS`.
pub const BREAKS_HINT: &str =
    "join fewer or smaller curves, and stop reusing one join as several parts of the next";

/// Refuses a curve whose breaks gather more than `MAX_CURVE_BREAKS` arc lengths.
fn require_break_count(count: usize) -> CoreResult<()> {
    let requested = i64::try_from(count).unwrap_or(i64::MAX);
    let cap = i64::try_from(MAX_CURVE_BREAKS).unwrap_or(i64::MAX);
    require_geometry_size(requested, cap, BREAKS_WHAT, Some(BREAKS_HINT))
}

impl Curve {
    /// Returns the arc lengths where the curve's pieces meet, from 0 to the length.
    ///
    /// # Errors
    ///
    /// Returns a GeometryError, before any list is built, when the curve gathers more than
    /// `MAX_CURVE_BREAKS` arc lengths, and the out-of-memory error when a list cannot grow.
    pub fn breaks(&self) -> CoreResult<Vec<f64>> {
        require_break_count(self.break_count)?;
        match &self.shape {
            Shape::Polyline { cumulative, .. } => collect(cumulative.iter().copied(), BREAKS_WHAT),
            Shape::Sampled { table, pieces, .. } if *pieces > 0 => {
                let count = pieces.saturating_add(1);
                let at = |index| table.arc_length(linspace_value(0.0, 1.0, count, index));
                collect((0..count).map(at), BREAKS_WHAT)
            }
            Shape::Composite { parts, offsets } => {
                let mut values = collect(offsets.iter().copied(), BREAKS_WHAT)?;
                for (part, offset) in parts.iter().zip(offsets) {
                    let inner = part.breaks()?.into_iter().map(|value| value + offset);
                    extend(&mut values, inner, BREAKS_WHAT)?;
                }
                Ok(unique_sorted(values))
            }
            Shape::Trimmed { base, s0, s1 } => trimmed_breaks(base, *s0, *s1),
            _ => collect([0.0, self.raw_length()].into_iter(), BREAKS_WHAT),
        }
    }
}

/// Returns the breaks of the piece of `base` from `s0` to `s1`, measured from `s0`, dropping
/// inner breaks within `BREAK_MERGE_TOL_M` of either end; the base's list is reused in place.
fn trimmed_breaks(base: &Curve, s0: f64, s1: f64) -> CoreResult<Vec<f64>> {
    let (lo, hi) = if s1 < s0 { (s1, s0) } else { (s0, s1) };
    let mut values = base.breaks()?;
    values.retain(|value| *value > lo + BREAK_MERGE_TOL_M && *value < hi - BREAK_MERGE_TOL_M);
    reserve(&mut values, 2, BREAKS_WHAT)?;
    values.extend([s0, s1]);
    for value in &mut values {
        *value = (*value - s0).abs();
    }
    values.sort_unstable_by(f64::total_cmp);
    Ok(values)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::super::alloc::TEST_LIMIT_BYTES;
    use super::*;
    use crate::base::CoreError;

    fn ring() -> CoreResult<Arc<Curve>> {
        Ok(Arc::new(Curve::polyline(
            &[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]],
            true,
        )?))
    }

    /// A join of `levels` levels, each joining the level below to itself, so its break list
    /// doubles per level.
    fn doubling_join(levels: usize) -> CoreResult<Curve> {
        let mut part = ring()?;
        for _ in 0..levels {
            part = Arc::new(Curve::composite(vec![part.clone(), part], false)?);
        }
        Arc::try_unwrap(part).map_err(|_| CoreError::out_of_memory("shared"))
    }

    #[test]
    fn a_join_lists_its_offsets_and_each_part_shifted_by_its_offset() -> CoreResult<()> {
        let length = 2.0 + 2f64.sqrt();
        let expected = [
            0.0,
            1.0,
            2.0,
            length,
            length + 1.0,
            length + 2.0,
            length + length,
        ];
        assert_eq!(doubling_join(1)?.breaks()?, expected);
        Ok(())
    }

    #[test]
    fn a_join_whose_breaks_double_per_level_refuses_with_out_of_memory() -> CoreResult<()> {
        let levels = (TEST_LIMIT_BYTES / size_of::<f64>()).ilog2() as usize + 1;
        let Err(err) = doubling_join(levels)?.breaks() else {
            unreachable!("a break list over the test limit was built");
        };
        assert!(err.is_out_of_memory());
        Ok(())
    }

    #[test]
    fn a_join_past_the_break_cap_is_refused_before_any_list_is_built() -> CoreResult<()> {
        let join = doubling_join(63)?;
        assert_eq!(join.break_count, usize::MAX);
        let Err(err) = join.breaks() else {
            unreachable!("a join past the break cap listed its breaks");
        };
        assert!(!err.is_out_of_memory(), "{err}");
        assert_eq!(err.kind(), crate::base::ErrorKind::Geometry);
        assert_eq!(err.hint(), BREAKS_HINT);
        Ok(())
    }

    #[test]
    fn a_count_at_the_cap_is_listed_and_one_past_it_is_refused() -> CoreResult<()> {
        let segment = Curve::segment([0.0, 0.0], [1.0, 0.0])?;
        let at_cap = Curve {
            break_count: MAX_CURVE_BREAKS,
            ..segment.clone()
        };
        assert_eq!(at_cap.breaks()?, [0.0, 1.0]);
        let past = Curve {
            break_count: MAX_CURVE_BREAKS + 1,
            ..segment
        };
        assert!(
            past.breaks()
                .is_err_and(|err| err.kind() == crate::base::ErrorKind::Geometry)
        );
        Ok(())
    }

    #[test]
    fn break_counts_bound_every_shape_s_list() -> CoreResult<()> {
        let trim = Curve::trimmed(ring()?, 2.5, 0.5)?;
        for curve in [
            doubling_join(3)?,
            trim,
            Curve::circle([0.0, 0.0], 1.0, 0.0, true)?,
        ] {
            assert!(curve.breaks()?.len() <= curve.break_count);
        }
        Ok(())
    }

    #[test]
    fn a_trim_reuses_its_base_list_and_sorts_the_ends_in() -> CoreResult<()> {
        let trim = Curve::trimmed(ring()?, 2.5, 0.5)?;
        assert_eq!(trim.breaks()?, [0.0, 0.5, 1.5, 2.0]);
        Ok(())
    }
}
