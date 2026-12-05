//! breaks --- the arc lengths where a curve's pieces meet
//!
//! Every list grows through the fallible helpers, so a join that reuses one part at every
//! level, whose list doubles per level, gets the out-of-memory error once a list cannot grow,
//! instead of aborting the process.
//!
//! Contains:
//!     Curve.breaks(): returns the arc lengths where the curve's pieces meet

use super::alloc::{collect, extend, reserve};
use super::curve::{BREAK_MERGE_TOL_M, Curve, Shape};
use super::numeric::{linspace_value, unique_sorted};
use crate::base::CoreResult;

const BREAKS_WHAT: &str = "break arc lengths";

impl Curve {
    /// Returns the arc lengths where the curve's pieces meet, from 0 to the length.
    ///
    /// # Errors
    ///
    /// Returns the out-of-memory error when a list of arc lengths cannot grow.
    pub fn breaks(&self) -> CoreResult<Vec<f64>> {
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
    fn a_trim_reuses_its_base_list_and_sorts_the_ends_in() -> CoreResult<()> {
        let trim = Curve::trimmed(ring()?, 2.5, 0.5)?;
        assert_eq!(trim.breaks()?, [0.0, 0.5, 1.5, 2.0]);
        Ok(())
    }
}
