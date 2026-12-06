//! timeline --- the timeline fields the clock reads, and their flat encoding for the wasm build
//!
//! Contains:
//!     TimelineMode: names how a show is timed: counts, seconds or cues
//!     TempoSection: sets the tempo from a count onward, with an optional linear ramp
//!     Hold: pauses the counts for a number of seconds at one count
//!     Timeline: holds the tempo sections and holds of one timeline, in stored order
//!     Timeline.from_flat(): reads a timeline from its flat encoding of numbers
//!     Timeline.to_flat(): writes a timeline as the flat encoding from_flat reads
//!     wrong_type(): builds the error for a value of a type the time functions cannot read

use crate::base::{CoreError, CoreResult, ErrorCode, ErrorKind};

/// The flat code of a counts-mode timeline.
pub const FLAT_COUNTS: f64 = 0.0;
/// The flat code of a seconds-mode timeline.
pub const FLAT_SECONDS: f64 = 1.0;
/// The flat code of a cue-mode timeline.
pub const FLAT_CUES: f64 = 2.0;
const FLAT_HINT: &str = "encode mode (0 counts, 1 seconds, 2 cues), the section count, four \
     numbers per section, NaN only for a missing ramp_to or ramp_counts, the hold count and two \
     numbers per hold";

/// Names how a show is timed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TimelineMode {
    /// Counts at the tempo of the tempo sections.
    Counts,
    /// Seconds: with no tempo section, one count per second.
    Seconds,
    /// Cues, timed by their own durations.
    Cues,
}

impl TimelineMode {
    /// Returns the mode's stored value, as `TimelineMode.value` holds it.
    #[must_use]
    pub const fn value(self) -> &'static str {
        match self {
            Self::Counts => "counts",
            Self::Seconds => "seconds",
            Self::Cues => "cues",
        }
    }

    /// Returns the mode whose stored value is `value`, or None for any other text.
    #[must_use]
    pub fn from_value(value: &str) -> Option<Self> {
        [Self::Counts, Self::Seconds, Self::Cues]
            .into_iter()
            .find(|mode| mode.value() == value)
    }
}

/// Sets how fast counts go from a count onward, as `e8s.time.models.TempoSection` stores it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TempoSection {
    /// Count where the section starts.
    pub at_count: f64,
    /// Tempo at the start of the section.
    pub counts_per_minute: f64,
    /// Tempo reached at the end of the ramp, or None for a steady tempo.
    pub ramp_to: Option<f64>,
    /// Counts the ramp lasts, or None for a steady tempo.
    pub ramp_counts: Option<f64>,
}

/// Pauses the counts at one count, as `e8s.time.models.Hold` stores it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hold {
    /// Count the hold falls on.
    pub at_count: f64,
    /// Seconds the hold lasts.
    pub seconds: f64,
}

/// Holds the timeline fields the clock reads, in the order the model stores them.
///
/// Nothing here is checked: the clock refuses what it cannot convert when it compiles, as the
/// Python clock does for a timeline built without its model's checks.
#[derive(Clone, Debug, PartialEq)]
pub struct Timeline {
    /// How the show is timed.
    pub mode: TimelineMode,
    /// Tempo sections, in stored order.
    pub tempos: Vec<TempoSection>,
    /// Holds, in stored order.
    pub holds: Vec<Hold>,
}

impl Timeline {
    /// Reads a timeline from its flat encoding: the mode code (0 counts, 1 seconds, 2 cues), the
    /// section count, then `at_count`, `counts_per_minute`, `ramp_to` and `ramp_counts` of each
    /// section (NaN for a missing ramp value, and only there), then the hold count and
    /// `at_count` and `seconds` of each hold.
    ///
    /// # Errors
    ///
    /// Returns a SchemaError for an unknown mode code, a count that is not a whole number at
    /// least 0, a NaN outside a ramp value, too few numbers, or numbers left over.
    pub fn from_flat(flat: &[f64]) -> CoreResult<Self> {
        let mut numbers = flat.iter().copied();
        let mode = match numbers.next() {
            Some(FLAT_COUNTS) => TimelineMode::Counts,
            Some(FLAT_SECONDS) => TimelineMode::Seconds,
            Some(FLAT_CUES) => TimelineMode::Cues,
            _ => return Err(flat_error("the mode code is not 0, 1 or 2")),
        };
        let sections = flat_count(numbers.next(), flat.len())?;
        let mut tempos = Vec::with_capacity(sections);
        for _ in 0..sections {
            let at_count = flat_value(numbers.next())?;
            let counts_per_minute = flat_value(numbers.next())?;
            let ramp_to = flat_number(numbers.next())?;
            let ramp_counts = flat_number(numbers.next())?;
            tempos.push(TempoSection {
                at_count,
                counts_per_minute,
                ramp_to: (!ramp_to.is_nan()).then_some(ramp_to),
                ramp_counts: (!ramp_counts.is_nan()).then_some(ramp_counts),
            });
        }
        let held = flat_count(numbers.next(), flat.len())?;
        let mut holds = Vec::with_capacity(held);
        for _ in 0..held {
            let at_count = flat_value(numbers.next())?;
            let seconds = flat_value(numbers.next())?;
            holds.push(Hold { at_count, seconds });
        }
        if numbers.next().is_some() {
            return Err(flat_error("numbers are left over after the last hold"));
        }
        Ok(Self {
            mode,
            tempos,
            holds,
        })
    }

    /// Writes the timeline as the flat encoding from_flat reads, NaN for a missing ramp value.
    #[must_use]
    pub fn to_flat(&self) -> Vec<f64> {
        let mode = match self.mode {
            TimelineMode::Counts => FLAT_COUNTS,
            TimelineMode::Seconds => FLAT_SECONDS,
            TimelineMode::Cues => FLAT_CUES,
        };
        let mut flat = Vec::with_capacity(3 + 4 * self.tempos.len() + 2 * self.holds.len());
        flat.extend([mode, self.tempos.len() as f64]);
        for section in &self.tempos {
            flat.extend([
                section.at_count,
                section.counts_per_minute,
                section.ramp_to.unwrap_or(f64::NAN),
                section.ramp_counts.unwrap_or(f64::NAN),
            ]);
        }
        flat.push(self.holds.len() as f64);
        for hold in &self.holds {
            flat.extend([hold.at_count, hold.seconds]);
        }
        flat
    }
}

/// Builds the error for a value of a type the time functions cannot read: `what` names the
/// value, `expected` the kind it must be and `found` the Python type it is.
#[must_use]
pub fn wrong_type(what: &str, expected: &str, found: &str) -> CoreError {
    CoreError::new(
        ErrorKind::Schema,
        ErrorCode::Schema,
        format!("{what} must be {expected}, got {found}"),
        format!("pass {expected}"),
    )
    .with_context("field", what)
    .with_context("type", found)
}

fn flat_error(problem: &str) -> CoreError {
    CoreError::new(
        ErrorKind::Schema,
        ErrorCode::Schema,
        format!("cannot read a flat timeline: {problem}"),
        FLAT_HINT,
    )
}

fn flat_number(number: Option<f64>) -> CoreResult<f64> {
    number.ok_or_else(|| flat_error("it ends early"))
}

/// Reads a number that NaN cannot stand for, as it stands only for a missing ramp value.
fn flat_value(number: Option<f64>) -> CoreResult<f64> {
    let value = flat_number(number)?;
    if value.is_nan() {
        return Err(flat_error(
            "a NaN stands where only a ramp value may be missing",
        ));
    }
    Ok(value)
}

/// Reads a section or hold count, refusing one larger than the encoding could hold.
fn flat_count(number: Option<f64>, len: usize) -> CoreResult<usize> {
    let count = flat_number(number)?;
    let is_whole = count.is_finite() && count >= 0.0 && count.fract() == 0.0;
    // Each counted item takes at least two numbers, so a valid count is below the length.
    if !is_whole || count >= len as f64 {
        return Err(flat_error(
            "a count is not a whole number the numbers can hold",
        ));
    }
    Ok(count as usize)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn from_flat_reads_sections_ramps_and_holds() {
        let flat = [
            0.0,
            2.0,
            0.0,
            120.0,
            f64::NAN,
            f64::NAN,
            8.0,
            60.0,
            90.0,
            4.0,
            1.0,
            4.0,
            2.0,
        ];
        let timeline = Timeline::from_flat(&flat);
        let expected = Timeline {
            mode: TimelineMode::Counts,
            tempos: vec![
                TempoSection {
                    at_count: 0.0,
                    counts_per_minute: 120.0,
                    ramp_to: None,
                    ramp_counts: None,
                },
                TempoSection {
                    at_count: 8.0,
                    counts_per_minute: 60.0,
                    ramp_to: Some(90.0),
                    ramp_counts: Some(4.0),
                },
            ],
            holds: vec![Hold {
                at_count: 4.0,
                seconds: 2.0,
            }],
        };
        assert_eq!(timeline, Ok(expected));
    }

    #[test]
    fn from_flat_refuses_truncated_padded_and_bad_counts() {
        for flat in [
            &[][..],
            &[3.0, 0.0, 0.0][..],
            &[1.0, 0.0][..],
            &[1.0, 0.0, 0.0, 0.0][..],
            &[0.0, 1.5, 0.0][..],
            &[0.0, 1e300, 0.0][..],
            &[0.0, -1.0, 0.0][..],
            &[0.0, 1.0, 0.0, 120.0, f64::NAN, f64::NAN][..],
            &[0.0, 1.0, f64::NAN, 120.0, f64::NAN, f64::NAN, 0.0][..],
            &[0.0, 1.0, 0.0, f64::NAN, f64::NAN, f64::NAN, 0.0][..],
            &[0.0, 0.0, 1.0, f64::NAN, 1.0][..],
            &[0.0, 0.0, 1.0, 4.0, f64::NAN][..],
        ] {
            let refused = Timeline::from_flat(flat).map_err(|err| err.code());
            assert_eq!(refused, Err(ErrorCode::Schema), "{flat:?}");
        }
    }

    #[test]
    fn to_flat_writes_what_from_flat_reads() {
        let flat = [
            1.0,
            2.0,
            0.0,
            120.0,
            f64::NAN,
            f64::NAN,
            8.0,
            60.0,
            90.0,
            4.0,
            1.0,
            4.0,
            2.0,
        ];
        let timeline = Timeline::from_flat(&flat);
        let written = timeline.map(|tl| tl.to_flat());
        let bits = |values: &[f64]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        assert_eq!(written.map(|w| bits(&w)), Ok(bits(&flat)));
    }

    #[test]
    fn from_flat_reads_every_mode() {
        for (code, mode) in [
            (FLAT_COUNTS, TimelineMode::Counts),
            (FLAT_SECONDS, TimelineMode::Seconds),
            (FLAT_CUES, TimelineMode::Cues),
        ] {
            let timeline = Timeline::from_flat(&[code, 0.0, 0.0]).map(|tl| tl.mode);
            assert_eq!(timeline, Ok(mode));
            assert_eq!(TimelineMode::from_value(mode.value()), Some(mode));
        }
        assert_eq!(TimelineMode::from_value("beats"), None);
    }
}
