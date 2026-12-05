//! measures --- converts counts to 1-based measure labels and back, honouring length changes
//!
//! Contains:
//!     MEASURE_TOL: the slack that keeps a count a hair short of a measure line on that line
//!     MeasureSetting: the measure numbering fields, as `e8s.time.models.MeasureSetting` stores them
//!     MeasureLabel: holds the 1-based display label of a count
//!     Segment: a stretch of equal measures from one count onward
//!     Segments: a setting's segments up to the first whose measure numbers pass 64 bits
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

/// Holds a setting's segments up to its first measure change whose measure numbers pass 64 bits,
/// and the count where that change falls, so counts before it are still labelled.
#[derive(Clone, Debug, PartialEq)]
pub struct Segments {
    /// The segment from count 0.
    pub first: Segment,
    /// The later segments whose measure numbers fit in 64 bits, in count order.
    pub later: Vec<Segment>,
    /// Count of the first change whose measure numbers pass 64 bits, or None when all fit.
    pub beyond: Option<f64>,
}

/// Holds a setting's first measure and its segments, or the refusal of a setting that cannot be
/// numbered, so a lookup raises what the Python lookup raised, in the same order.
#[derive(Clone, Debug, PartialEq)]
pub struct Measures {
    /// Number of the measure that starts at count 0.
    pub start_measure: i64,
    /// The segments, or the error of the setting's check.
    pub segments: CoreResult<Segments>,
}

impl Measures {
    /// Checks a setting and cuts it into segments, keeping the refusal of a bad setting.
    #[must_use]
    pub fn compile(setting: &MeasureSetting) -> Self {
        Self {
            start_measure: setting.start_measure,
            segments: require_valid_setting(setting).map(|()| segments(setting)),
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

/// Builds the error for a measure number that does not fit in 64 bits, naming it as `what`.
fn beyond_64_bits(what: &str) -> CoreError {
    CoreError::new(
        ErrorKind::Timeline,
        ErrorCode::Timeline,
        format!("{what} runs past the measure numbers a show can hold"),
        "keep measure numbers within 64 bits: use longer measures or fewer of them",
    )
}

/// Builds the error for a count whose measure number does not fit in 64 bits.
fn count_beyond_64_bits(c: f64) -> CoreError {
    beyond_64_bits(&format!("count {}", py_float_repr(c))).with_context(COUNT, c)
}

/// Converts a whole float measure count to an int, or None beyond 64 bits.
fn whole(value: f64) -> Option<i64> {
    // i64::MAX as f64 rounds up to 2**63, which no i64 holds, so the bound is exclusive.
    (value >= i64::MIN as f64 && value < i64::MAX as f64).then_some(value as i64)
}

fn segments(setting: &MeasureSetting) -> Segments {
    let first = Segment {
        start: 0.0,
        length: setting.counts_per_measure,
        first_measure: setting.start_measure,
    };
    let mut previous = first;
    let mut later = Vec::with_capacity(setting.changes.len());
    for &(at_count, length) in &setting.changes {
        let elapsed = ((at_count - previous.start) / previous.length - MEASURE_TOL).ceil();
        let first_measure = whole(elapsed).and_then(|n| previous.first_measure.checked_add(n));
        let Some(first_measure) = first_measure else {
            return Segments {
                first,
                later,
                beyond: Some(at_count),
            };
        };
        previous = Segment {
            start: at_count,
            length,
            first_measure,
        };
        later.push(previous);
    }
    Segments {
        first,
        later,
        beyond: None,
    }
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
    if segments.beyond.is_some_and(|start| start <= c) {
        return Err(count_beyond_64_bits(c));
    }
    // The first segment starts at count 0 and `c` is at least 0, so it holds any earlier count.
    let segment = segments
        .later
        .iter()
        .rev()
        .find(|segment| segment.start <= c)
        .unwrap_or(&segments.first);
    let offset = c - segment.start;
    let index = (offset / segment.length + MEASURE_TOL).floor();
    let in_measure = offset - index * segment.length;
    let in_measure = if in_measure > 0.0 { in_measure } else { 0.0 };
    let measure = whole(index)
        .and_then(|n| segment.first_measure.checked_add(n))
        .ok_or_else(|| count_beyond_64_bits(c).with_context("measure_index", index))?;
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
    // The first segment starts at measure start_measure, which require_measure has checked.
    let mut found = (0, segments.first);
    for (index, segment) in segments.later.iter().enumerate() {
        if segment.first_measure <= measure {
            found = (index + 1, *segment);
        }
    }
    let (position, segment) = found;
    require_count_in_measure(&segment, measure, count_in_measure)?;
    let measures_in = (i128::from(measure) - i128::from(segment.first_measure)) as f64;
    let mut count = segment.start + measures_in * segment.length;
    count += count_in_measure - 1.0;
    let after = segments.later.get(position).map(|next| next.start);
    let next_start = after.or(segments.beyond).unwrap_or(f64::INFINITY);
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

fn require_measure(start_measure: i64, measure: i64) -> CoreResult<()> {
    if measure < start_measure {
        return Err(CoreError::new(
            ErrorKind::TimeRange,
            ErrorCode::TimeRange,
            format!("measure {measure} is before the first measure {start_measure}"),
            format!("use measure {start_measure} or later"),
        )
        .with_context(MEASURE, measure)
        .with_context("start_measure", start_measure));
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

/// Builds the error for a measure number beyond 64 bits, given as the field it is read from
/// (`measure` or `start_measure`) and its decimal digits.
#[must_use]
pub fn measure_beyond_range(field: &'static str, digits: &str) -> CoreError {
    beyond_64_bits(&format!("{field} {digits}"))
        .with_context(field, ContextValue::Integer(digits.to_owned()))
}

#[cfg(test)]
#[path = "measures_tests.rs"]
mod tests;
