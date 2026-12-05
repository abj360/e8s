//! measures --- converts counts to 1-based measure labels and back, honouring length changes
//!
//! Contains:
//!     MEASURE_TOL: the slack that keeps a count a hair short of a measure line on that line
//!     MeasureSetting: the measure numbering fields, as `e8s.time.models.MeasureSetting` stores them
//!     MeasureLabel: holds the 1-based display label of a count
//!     Segment: a stretch of equal measures from one count onward
//!     Measures: a setting's first measure and its segments, or the refusal of a bad setting
//!     Measures.compile(): checks a setting and cuts it into segments
//!     count_to_measure(): labels a count with its measure and count in measure
//!     measure_to_count(): finds the count where a measure label falls
//!     require_count(): refuses a count before the show start, or NaN
//!     measures_off(): builds the error for a measure lookup while measures are off
//!     not_whole_measure(): builds the error for a measure number that is not an int
//!     measure_beyond_range(): builds the error for a measure number beyond 64 bits

use crate::base::numbers::py_float_repr;
use crate::base::{ContextValue, CoreError, CoreResult, ErrorCode, ErrorKind, require_finite};

use super::describe::py_general;

/// The slack that keeps a count a hair short of a measure line on that line.
pub const MEASURE_TOL: f64 = 1e-9;
const COUNT: &str = "count";
const MEASURE: &str = "measure";
const COUNT_IN_MEASURE: &str = "count_in_measure";

/// Holds the measure numbering fields, as `e8s.time.models.MeasureSetting` stores them.
///
/// Nothing here is checked: `Measures::compile` refuses what cannot be numbered, as the Python
/// lookups do for a setting built without its model's checks.
#[derive(Clone, Debug, PartialEq)]
pub struct MeasureSetting {
    /// Measure length from count 0.
    pub counts_per_measure: f64,
    /// Number of the measure that starts at count 0.
    pub start_measure: i64,
    /// (count, new length) pairs; each starts a new measure at its count.
    pub changes: Vec<(f64, f64)>,
}

/// Holds the display label of a count, e.g. m. 33, count 1.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MeasureLabel {
    /// Measure number.
    pub measure: i64,
    /// 1-based position inside the measure.
    pub count_in_measure: f64,
}

/// A stretch of equal measures from one count onward.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Segment {
    /// Count where the stretch starts.
    pub start: f64,
    /// Length of each of its measures.
    pub length: f64,
    /// Number of its first measure.
    pub first_measure: i64,
}

/// Holds a setting's first measure and its segments, or the refusal of a setting that cannot be
/// numbered, so a lookup raises what the Python lookup raised, in the same order.
#[derive(Clone, Debug, PartialEq)]
pub struct Measures {
    /// Number of the measure that starts at count 0.
    pub start_measure: i64,
    /// The segments in count order, or the error of the setting's check.
    pub segments: CoreResult<Vec<Segment>>,
}

impl Measures {
    /// Checks a setting and cuts it into segments, keeping the refusal of a bad setting.
    #[must_use]
    pub fn compile(setting: &MeasureSetting) -> Self {
        Self {
            start_measure: setting.start_measure,
            segments: require_valid_setting(setting).and_then(|()| segments(setting)),
        }
    }
}

fn require_valid_setting(setting: &MeasureSetting) -> CoreResult<()> {
    let lengths = std::iter::once(setting.counts_per_measure)
        .chain(setting.changes.iter().map(|&(_, length)| length));
    let counts = || setting.changes.iter().map(|&(at_count, _)| at_count);
    let mut is_valid = lengths
        .into_iter()
        .all(|length| length.is_finite() && length > 0.0);
    is_valid = is_valid && counts().all(|at| at.is_finite() && at >= 0.0);
    is_valid = is_valid
        && counts()
            .zip(counts().skip(1))
            .all(|(before, after)| after > before);
    if is_valid {
        return Ok(());
    }
    let changes: Vec<f64> = setting
        .changes
        .iter()
        .flat_map(|&(at, length)| [at, length])
        .collect();
    Err(CoreError::new(
        ErrorKind::Timeline,
        ErrorCode::MeasureLength,
        "measure lengths must be above 0 and change counts must increase from 0",
        "give counts_per_measure and every change length above 0, one change per count",
    )
    .with_context("counts_per_measure", setting.counts_per_measure)
    .with_context("changes", changes))
}

/// Builds the error for a measure number that does not fit in 64 bits.
fn beyond_64_bits(what: &str) -> CoreError {
    CoreError::new(
        ErrorKind::Timeline,
        ErrorCode::Timeline,
        format!("{what} runs past the measure numbers a show can hold"),
        "keep measure numbers within 64 bits: use longer measures or fewer of them",
    )
}

/// Converts a whole float measure count to an int, refusing one beyond 64 bits.
fn whole(value: f64, what: &str) -> CoreResult<i64> {
    // i64::MAX as f64 rounds up to 2**63, which no i64 holds, so the bound is exclusive.
    if !(value >= i64::MIN as f64 && value < i64::MAX as f64) {
        return Err(beyond_64_bits(what));
    }
    Ok(value as i64)
}

fn segments(setting: &MeasureSetting) -> CoreResult<Vec<Segment>> {
    let mut previous = Segment {
        start: 0.0,
        length: setting.counts_per_measure,
        first_measure: setting.start_measure,
    };
    let mut segments = vec![previous];
    for &(at_count, length) in &setting.changes {
        let elapsed = whole(
            ((at_count - previous.start) / previous.length - MEASURE_TOL).ceil(),
            "a measure change",
        )?;
        let first_measure = previous
            .first_measure
            .checked_add(elapsed)
            .ok_or_else(|| beyond_64_bits("a measure change"))?;
        previous = Segment {
            start: at_count,
            length,
            first_measure,
        };
        segments.push(previous);
    }
    Ok(segments)
}

/// Refuses a count before the show start with a TimeRangeError, and NaN with a SchemaError.
///
/// # Errors
///
/// Returns a SchemaError for NaN and a TimeRangeError for a count below 0.
pub fn require_count(c: f64) -> CoreResult<f64> {
    if c.is_nan() {
        return require_finite(COUNT, c);
    }
    if c < 0.0 {
        return Err(CoreError::new(
            ErrorKind::TimeRange,
            ErrorCode::TimeRange,
            format!("count {} is before the show start", py_float_repr(c)),
            "counts start at 0",
        )
        .with_context(COUNT, c));
    }
    Ok(c)
}

/// Labels a count with its measure.
///
/// Count `c` in a segment starting at count `s`, with measure length `m` and first measure `k`,
/// is measure `k + floor((c - s) / m)`, count `(c - s) mod m + 1`.
///
/// ```text
/// >>> from e8s.time.models import MeasureSetting, Timeline, TimelineMode
/// >>> four = MeasureSetting(counts_per_measure=4.0)
/// >>> tl = Timeline(mode=TimelineMode.SECONDS, measures=four)
/// >>> count_to_measure(tl, 130.0)
/// MeasureLabel(measure=33, count_in_measure=3.0)
/// ```
///
/// # Errors
///
/// Returns the error of `require_count`, the setting's refusal, or a TimelineError when the
/// measure number does not fit in 64 bits.
pub fn count_to_measure(measures: &Measures, c: f64) -> CoreResult<MeasureLabel> {
    let c = require_count(c)?;
    let segments = measures.segments.as_ref().map_err(Clone::clone)?;
    let Some(segment) = segments.iter().rev().find(|segment| segment.start <= c) else {
        return Err(beyond_64_bits(COUNT));
    };
    let offset = c - segment.start;
    let index = (offset / segment.length + MEASURE_TOL).floor();
    let measure = whole(index, COUNT)?;
    let in_measure = offset - index * segment.length;
    let in_measure = if in_measure > 0.0 { in_measure } else { 0.0 };
    let measure = segment
        .first_measure
        .checked_add(measure)
        .ok_or_else(|| beyond_64_bits(COUNT))?;
    Ok(MeasureLabel {
        measure,
        count_in_measure: in_measure + 1.0,
    })
}

/// Finds the count where `measure`, `count_in_measure` (both 1-based) falls.
///
/// ```text
/// >>> from e8s.time.models import MeasureSetting, Timeline, TimelineMode
/// >>> four = MeasureSetting(counts_per_measure=4.0)
/// >>> tl = Timeline(mode=TimelineMode.SECONDS, measures=four)
/// >>> measure_to_count(tl, 33, 3.0)
/// 130.0
/// ```
///
/// # Errors
///
/// Returns a SchemaError for a NaN `count_in_measure`, a TimeRangeError for a measure before
/// the first or a count the measure does not hold, and the setting's refusal.
pub fn measure_to_count(
    measures: &Measures,
    measure: i64,
    count_in_measure: f64,
) -> CoreResult<f64> {
    if count_in_measure.is_nan() {
        require_finite(COUNT_IN_MEASURE, count_in_measure)?;
    }
    require_measure(measures.start_measure, measure)?;
    let segments = measures.segments.as_ref().map_err(Clone::clone)?;
    let mut found = None;
    for (index, segment) in segments.iter().enumerate() {
        if segment.first_measure <= measure {
            found = Some((index, *segment));
        }
    }
    let Some((position, segment)) = found else {
        return Err(before_first_measure(measure, measures.start_measure));
    };
    require_count_in_measure(&segment, measure, count_in_measure)?;
    let measures_in = (i128::from(measure) - i128::from(segment.first_measure)) as f64;
    let mut count = segment.start + measures_in * segment.length;
    count += count_in_measure - 1.0;
    let next_start = segments
        .get(position + 1)
        .map_or(f64::INFINITY, |next| next.start);
    if count >= next_start {
        return Err(CoreError::new(
            ErrorKind::TimeRange,
            ErrorCode::TimeRange,
            format!(
                "measure {measure} ends at count {}, before count {}",
                py_float_repr(next_start),
                py_float_repr(count_in_measure)
            ),
            "the measure is shortened by a length change; pick an earlier count",
        )
        .with_context(MEASURE, measure)
        .with_context(COUNT_IN_MEASURE, count_in_measure));
    }
    Ok(count)
}

fn before_first_measure(measure: i64, start_measure: i64) -> CoreError {
    CoreError::new(
        ErrorKind::TimeRange,
        ErrorCode::TimeRange,
        format!("measure {measure} is before the first measure {start_measure}"),
        format!("use measure {start_measure} or later"),
    )
    .with_context(MEASURE, measure)
    .with_context("start_measure", start_measure)
}

fn require_measure(start_measure: i64, measure: i64) -> CoreResult<()> {
    if measure < start_measure {
        return Err(before_first_measure(measure, start_measure));
    }
    Ok(())
}

fn require_count_in_measure(
    segment: &Segment,
    measure: i64,
    count_in_measure: f64,
) -> CoreResult<()> {
    if !(1.0 <= count_in_measure && count_in_measure < segment.length + 1.0) {
        return Err(CoreError::new(
            ErrorKind::TimeRange,
            ErrorCode::TimeRange,
            format!(
                "measure {measure} has no count {}",
                py_float_repr(count_in_measure)
            ),
            format!(
                "use a count from 1 up to but not including {}",
                py_general(segment.length + 1.0)?
            ),
        )
        .with_context(MEASURE, measure)
        .with_context(COUNT_IN_MEASURE, count_in_measure));
    }
    Ok(())
}

/// Builds the error for a measure lookup while measures are off; the binding puts the measure it
/// was given in the context.
#[must_use]
pub fn measures_off() -> CoreError {
    CoreError::new(
        ErrorKind::Timeline,
        ErrorCode::Timeline,
        "measures are off",
        "turn them on with set_measures(tl, MeasureSetting(...))",
    )
    .with_context(MEASURE, ContextValue::Text(String::new()))
}

/// Builds the error for a measure number that is not an int, shown as `shown`; the binding puts
/// the measure it was given in the context.
#[must_use]
pub fn not_whole_measure(shown: &str) -> CoreError {
    CoreError::new(
        ErrorKind::TimeRange,
        ErrorCode::TimeRange,
        format!("measure {shown} is not a whole number"),
        "measures are numbered 1, 2, 3, ...; pass an int",
    )
    .with_context(MEASURE, ContextValue::Text(String::new()))
}

/// Builds the error for a measure number beyond 64 bits, given as its decimal digits.
#[must_use]
pub fn measure_beyond_range(digits: &str) -> CoreError {
    beyond_64_bits(&format!("measure {digits}"))
        .with_context(MEASURE, ContextValue::Integer(digits.to_owned()))
}

#[cfg(test)]
#[path = "measures_tests.rs"]
mod tests;
