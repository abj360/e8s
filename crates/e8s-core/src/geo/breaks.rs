//! breaks --- the arc lengths where a curve's pieces meet
//!
//! Every list grows through the fallible helpers. Before any list is built, a curve's upper
//! bound on the list it gathers is checked against MAX_CURVE_BREAKS, so a join that reuses one
//! part at every level, whose list doubles per level, is refused at once.
//!
//! Contains:
//!     MAX_CURVE_BREAKS: caps the arc lengths one curve's breaks may gather in its own list
//!     BREAKS_HINT: the hint of the error for a curve past MAX_CURVE_BREAKS
//!     Curve.breaks(): returns the arc lengths where the curve's pieces meet

use std::sync::Arc;

use super::alloc::{collect, extend, push, reserve};
use super::curve::{BREAK_MERGE_TOL_M, Curve, Shape};
use super::errors::require_geometry_size;
use super::numeric::{linspace_value, unique_sorted};
use crate::base::CoreResult;

const BREAKS_WHAT: &str = "break arc lengths";
const TRIM_ENDS_WHAT: &str = "nested trim ends";
const PENDING_WHAT: &str = "joins and trims waiting for a part";
/// The values of each part's list that repeat an offset of its join: its start and its end.
const ENDS_PER_PART: usize = 2;
/// Bounds a curve's upper bound on the arc lengths its breaks gather in one list before
/// repeats are dropped: 16,777,216 values, a 128 MiB list. A polyline of a million points
/// gathers a million, so 16 of them joined fit. Measured 2026-12-04 on macOS arm64: 16 joined
/// rings of a million points gather 16,000,033 in 0.3 s and 168 MiB of extra peak memory; a
/// ring joined with itself at each of 22 levels gathers 12,582,917 in its outer list, in 3.2 s
/// and 245 MiB for all its levels, and a 23rd level is refused.
pub const MAX_CURVE_BREAKS: usize = 1 << 24;
/// The hint of the error for a curve past `MAX_CURVE_BREAKS`.
pub const BREAKS_HINT: &str =
    "join fewer or smaller curves, and stop reusing one join as several parts of the next";

/// Refuses a curve whose upper bound on the arc lengths it gathers passes `MAX_CURVE_BREAKS`.
fn require_break_count(count: usize) -> CoreResult<()> {
    let requested = i64::try_from(count).unwrap_or(i64::MAX);
    let cap = i64::try_from(MAX_CURVE_BREAKS).unwrap_or(i64::MAX);
    require_geometry_size(requested, cap, BREAKS_WHAT, Some(BREAKS_HINT))
}

impl Curve {
    /// Returns at least how many arc lengths `breaks` returns, saturating at `usize::MAX`.
    ///
    /// A join gathers its offsets and each part's list, then drops repeats. Each part's list
    /// holds its start and its length, which land exactly on the offsets around it, so at least
    /// two repeats per part drop out; a part of zero length lists only zeros, all repeats.
    pub(super) fn listed_count(&self) -> usize {
        match &self.shape {
            Shape::Composite { parts, .. } if self.break_count < usize::MAX => self
                .break_count
                .saturating_sub(parts.len().saturating_mul(ENDS_PER_PART)),
            _ => self.break_count,
        }
    }
}

/// One join or chain of trims whose list waits for the list of a curve inside it.
enum Pending<'a> {
    /// A join gathering its offsets and its parts' lists; `next` is the part being listed.
    Join {
        parts: &'a [Arc<Curve>],
        offsets: &'a [f64],
        next: usize,
        values: Vec<f64>,
    },
    /// A chain of trims, outermost first, waiting for the list of their first base.
    Trims { ends: Vec<(f64, f64)> },
}

impl Curve {
    /// Returns the arc lengths where the curve's pieces meet, from 0 to the length.
    ///
    /// Joins and trims are walked with a list of the ones still waiting, not by recursion, so
    /// listing the breaks of a curve nested `MAX_CURVE_DEPTH` deep takes no more stack than one
    /// curve. Each curve's list is built in the order the recursive definition builds it: a
    /// join lists its offsets, then each part's list shifted by the part's offset, then drops
    /// repeats; a chain of trims cuts its first base's list, innermost trim first.
    ///
    /// # Errors
    ///
    /// Returns a GeometryError, before any list is built, when the curve's upper bound on the
    /// arc lengths it gathers passes `MAX_CURVE_BREAKS`, and the out-of-memory error when a
    /// list cannot grow.
    pub fn breaks(&self) -> CoreResult<Vec<f64>> {
        let mut pending: Vec<Pending<'_>> = Vec::new();
        let mut curve = self;
        loop {
            let mut values = loop {
                require_break_count(curve.break_count)?;
                match &curve.shape {
                    Shape::Composite { parts, offsets } => {
                        let Some(first) = parts.first() else {
                            break unique_sorted(collect(offsets.iter().copied(), BREAKS_WHAT)?);
                        };
                        let values = collect(offsets.iter().copied(), BREAKS_WHAT)?;
                        let join = Pending::Join {
                            parts,
                            offsets,
                            next: 0,
                            values,
                        };
                        push(&mut pending, join, PENDING_WHAT)?;
                        curve = first;
                    }
                    Shape::Trimmed { .. } => {
                        let mut ends = Vec::new();
                        while let Shape::Trimmed { base, s0, s1 } = &curve.shape {
                            push(&mut ends, (*s0, *s1), TRIM_ENDS_WHAT)?;
                            curve = base;
                        }
                        push(&mut pending, Pending::Trims { ends }, PENDING_WHAT)?;
                    }
                    _ => break curve.own_breaks()?,
                }
            };
            loop {
                match pending.last_mut() {
                    None => return Ok(values),
                    Some(Pending::Trims { ends }) => {
                        for &(s0, s1) in ends.iter().rev() {
                            cut_to_piece(&mut values, s0, s1)?;
                        }
                        pending.pop();
                    }
                    Some(Pending::Join {
                        parts,
                        offsets,
                        next,
                        values: gathered,
                    }) => {
                        let offset = offsets.get(*next).copied().unwrap_or_default();
                        let shifted = values.into_iter().map(|value| value + offset);
                        extend(gathered, shifted, BREAKS_WHAT)?;
                        *next += 1;
                        if let Some(part) = parts.get(*next) {
                            curve = part;
                            break;
                        }
                        values = unique_sorted(std::mem::take(gathered));
                        pending.pop();
                    }
                }
            }
        }
    }

    /// Returns the breaks of a curve that holds no other curve.
    fn own_breaks(&self) -> CoreResult<Vec<f64>> {
        match &self.shape {
            Shape::Polyline { cumulative, .. } => collect(cumulative.iter().copied(), BREAKS_WHAT),
            Shape::Sampled { table, pieces, .. } if *pieces > 0 => {
                let count = pieces.saturating_add(1);
                let at = |index| table.arc_length(linspace_value(0.0, 1.0, count, index));
                collect((0..count).map(at), BREAKS_WHAT)
            }
            _ => collect([0.0, self.raw_length()].into_iter(), BREAKS_WHAT),
        }
    }
}

/// Cuts a base's breaks to the piece from `s0` to `s1`, measured from `s0`, dropping inner
/// breaks within `BREAK_MERGE_TOL_M` of either end; the list is reused in place.
fn cut_to_piece(values: &mut Vec<f64>, s0: f64, s1: f64) -> CoreResult<()> {
    let (lo, hi) = if s1 < s0 { (s1, s0) } else { (s0, s1) };
    values.retain(|value| *value > lo + BREAK_MERGE_TOL_M && *value < hi - BREAK_MERGE_TOL_M);
    reserve(values, 2, BREAKS_WHAT)?;
    values.extend([s0, s1]);
    for value in values.iter_mut() {
        *value = (*value - s0).abs();
    }
    values.sort_unstable_by(f64::total_cmp);
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::super::alloc::TEST_LIMIT_BYTES;
    use super::super::errors::MAX_CURVE_DEPTH;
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

    /// Returns the size of the list `breaks` gathers before it drops repeats.
    fn gathered(curve: &Curve) -> CoreResult<usize> {
        let Shape::Composite { parts, offsets } = &curve.shape else {
            return Ok(curve.breaks()?.len());
        };
        let mut size = offsets.len();
        for part in parts {
            size += part.breaks()?.len();
        }
        Ok(size)
    }

    #[test]
    fn a_join_that_reuses_a_part_counts_its_lists_exactly() -> CoreResult<()> {
        for levels in 0..=8 {
            let join = doubling_join(levels)?;
            assert_eq!(join.break_count, gathered(&join)?, "{levels} levels");
            assert_eq!(join.listed_count(), join.breaks()?.len(), "{levels} levels");
            assert_eq!(
                join.listed_count(),
                3 * (1 << levels) + 1,
                "{levels} levels"
            );
        }
        Ok(())
    }

    #[test]
    fn counts_never_fall_below_the_gathered_and_listed_sizes() -> CoreResult<()> {
        let segment = Arc::new(Curve::segment([0.0, 0.0], [1.0, 0.0])?);
        let point = Arc::new(Curve::segment([1.0, 0.0], [1.0, 0.0])?);
        let repeated = Arc::new(Curve::polyline(
            &[[0.0, 0.0], [0.0, 0.0], [2.0, 0.0]],
            false,
        )?);
        let circle = Arc::new(Curve::circle([0.0, 0.0], 1.0, 0.0, true)?);
        let join = Arc::new(Curve::composite(
            vec![
                segment,
                point.clone(),
                repeated.clone(),
                circle.clone(),
                point,
            ],
            false,
        )?);
        let trims = [
            Curve::trimmed(ring()?, 2.5, 0.5)?,
            Curve::trimmed(join.clone(), -1.0, 20.0)?,
            Curve::trimmed(join.clone(), 0.5, 3.5)?,
        ];
        let outer = Curve::composite(
            vec![
                join.clone(),
                Arc::new(Curve::trimmed(join, 3.0, 1.0)?),
                repeated,
                circle,
            ],
            true,
        )?;
        for curve in trims.into_iter().chain([outer, doubling_join(3)?]) {
            assert!(gathered(&curve)? <= curve.break_count, "{curve:?}");
            assert!(curve.breaks()?.len() <= curve.listed_count(), "{curve:?}");
        }
        Ok(())
    }

    /// A thread stack far smaller than a recursive walk of `MAX_CURVE_DEPTH` trims needs in an
    /// unoptimized build, yet ample for one walk that keeps one frame however deep the trims.
    /// The chain is dropped on the test thread: dropping it recurses once per level.
    const SMALL_STACK_BYTES: usize = 32 * 1024;

    #[test]
    fn trims_nested_to_the_depth_cap_list_their_breaks_on_a_small_stack() -> CoreResult<()> {
        let mut curve = ring()?;
        for _ in 0..MAX_CURVE_DEPTH {
            curve = Arc::new(Curve::trimmed(curve, 0.25, 3.0)?);
        }
        let expected = curve.breaks()?;
        let walked = Arc::clone(&curve);
        let listed = std::thread::Builder::new()
            .stack_size(SMALL_STACK_BYTES)
            .spawn(move || walked.breaks())
            .map_err(|err| CoreError::out_of_memory(err.to_string()))?
            .join()
            .map_err(|_| CoreError::out_of_memory("the walk panicked"))??;
        assert_eq!(listed, expected);
        Ok(())
    }

    #[test]
    fn nested_joins_and_trims_list_their_breaks_on_a_small_stack() -> CoreResult<()> {
        for trim_every in [0, 2, 3] {
            let mut curve = ring()?;
            for level in 1..=MAX_CURVE_DEPTH {
                curve = Arc::new(if trim_every > 0 && level % trim_every == 0 {
                    Curve::trimmed(curve, 0.25, 3.0)?
                } else {
                    Curve::composite(vec![curve.clone(), ring()?], false)?
                });
            }
            let expected = curve.breaks()?;
            let walked = Arc::clone(&curve);
            let listed = std::thread::Builder::new()
                .stack_size(SMALL_STACK_BYTES)
                .spawn(move || walked.breaks())
                .map_err(|err| CoreError::out_of_memory(err.to_string()))?
                .join()
                .map_err(|_| CoreError::out_of_memory("the walk panicked"))??;
            assert_eq!(listed, expected, "a trim every {trim_every} levels");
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
