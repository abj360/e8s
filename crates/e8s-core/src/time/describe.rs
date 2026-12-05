//! describe --- renders a count as readable time for the canvas and agent
//!
//! Contains:
//!     TENTHS_PER_SECOND, TENTHS_PER_MINUTE: the tenths of a second and of a minute
//!     TEMPO_DISPLAY_DIGITS: the decimals a described tempo keeps
//!     clock_text(): writes seconds as m:ss.s, keeping the sign
//!     describe_count(): renders a count as count, measure, m:ss.s and tempo

use super::clock::{CompiledClock, count_to_seconds, tempo_at};
use crate::base::CoreResult;
use crate::base::numbers::{DEFAULT_DECIMALS, format_number};
use crate::base::rounding::round_to;

/// The tenths of one second.
pub const TENTHS_PER_SECOND: i64 = 10;
/// The tenths of one minute.
pub const TENTHS_PER_MINUTE: i64 = 600;
/// The decimals a described tempo keeps.
pub const TEMPO_DISPLAY_DIGITS: usize = 1;
/// The significant digits of Python's `g` format, less the one before the point.
const GENERAL_DECIMALS: i32 = 5;
/// Python's `g` format writes an exponent below this decimal exponent.
const GENERAL_LOWEST_EXPONENT: i32 = -4;

/// Writes seconds as m:ss.s, rounding tenths half away from zero and keeping the sign.
///
/// # Errors
///
/// Returns the SchemaError of `round_to` for a value it cannot round.
pub fn clock_text(s: f64) -> CoreResult<String> {
    // round_to keeps at most 28 digits, so the whole number of tenths fits an i128 exactly.
    let tenths = round_to(s * TENTHS_PER_SECOND as f64, 1.0)? as i128;
    let sign = if tenths < 0 { "-" } else { "" };
    let (minutes, rest) = (
        tenths.abs() / i128::from(TENTHS_PER_MINUTE),
        tenths.abs() % i128::from(TENTHS_PER_MINUTE),
    );
    let (whole, tenth) = (
        rest / i128::from(TENTHS_PER_SECOND),
        rest % i128::from(TENTHS_PER_SECOND),
    );
    Ok(format!("{sign}{minutes}:{whole:02}.{tenth}"))
}

/// Writes a float as Python's `format(value, "g")` does, or None where that has an exponent.
fn general_text(value: f64) -> Option<String> {
    let scientific = format!("{value:.5e}");
    let exponent: i32 = scientific.rsplit_once('e')?.1.parse().ok()?;
    if !(GENERAL_LOWEST_EXPONENT..=GENERAL_DECIMALS).contains(&exponent) {
        return None;
    }
    let decimals = usize::try_from(GENERAL_DECIMALS - exponent).ok()?;
    let fixed = format!("{value:.decimals$}");
    if !fixed.contains('.') {
        return Some(fixed);
    }
    Some(fixed.trim_end_matches('0').trim_end_matches('.').to_owned())
}

/// Writes six significant digits, falling back to plain decimals where that is an exponent.
fn plain_number(value: f64) -> CoreResult<String> {
    general_text(value).map_or_else(|| format_number(value, DEFAULT_DECIMALS), Ok)
}

/// Rounds to TEMPO_DISPLAY_DIGITS decimals, half to even on the exact value, as Python's
/// `round(value, 1)` does.
fn round_tempo(value: f64) -> f64 {
    format!("{value:.TEMPO_DISPLAY_DIGITS$}")
        .parse()
        .unwrap_or(value)
}

/// Renders a count as count, measure (when measures are on), m:ss.s and tempo.
///
/// ```text
/// >>> from e8s.time.models import TimelineMode
/// >>> from e8s.time.timeline import new_timeline
/// >>> describe_count(new_timeline(TimelineMode.COUNTS, 120.0), 130.0)
/// 'count 130, 1:05.0, 120 cpm'
/// ```
///
/// `measure` is the measure label's number as text, or None when measures are off.
///
/// # Errors
///
/// Returns the error of `require_in_range` for `c`, or of `round_to` for seconds it cannot
/// round.
pub fn describe_count(clock: &CompiledClock, c: f64, measure: Option<&str>) -> CoreResult<String> {
    let measure = measure.map_or_else(String::new, |label| format!(" (m. {label})"));
    let tempo = round_tempo(tempo_at(clock, c)?);
    let clock = clock_text(count_to_seconds(clock, c)?)?;
    let (count, tempo) = (plain_number(c)?, plain_number(tempo)?);
    Ok(format!("count {count}{measure}, {clock}, {tempo} cpm"))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Prints -3.8 s as -0:03.8, never a floored -1:56.2, and rounds across minutes either way.
    #[test]
    fn test_regression_clock_text_negative_seconds_keeps_the_sign() {
        for (seconds, text) in [
            (-3.8, "-0:03.8"),
            (-59.96, "-1:00.0"),
            (-65.0, "-1:05.0"),
            (-0.04, "0:00.0"),
            (3.8, "0:03.8"),
            (59.96, "1:00.0"),
        ] {
            assert_eq!(clock_text(seconds).as_deref(), Ok(text), "{seconds}");
        }
    }

    #[test]
    fn general_text_matches_python_g() {
        for (value, text) in [
            (0.0, Some("0")),
            (-0.0, Some("-0")),
            (130.0, Some("130")),
            (12.3456789, Some("12.3457")),
            (999_999.4, Some("999999")),
            (0.0001, Some("0.0001")),
            (60.25, Some("60.25")),
            (999_999.5, None),
            (1_234_567.5, None),
            (0.000_099_999_9, None),
        ] {
            assert_eq!(general_text(value).as_deref(), text, "{value}");
        }
    }

    #[test]
    fn plain_number_writes_large_counts_in_full() {
        assert_eq!(plain_number(1_234_567.5).as_deref(), Ok("1234567.5"));
    }

    #[test]
    fn round_tempo_rounds_half_to_even_on_the_exact_value() {
        assert_eq!(round_tempo(60.25), 60.2);
        assert_eq!(round_tempo(60.35), 60.4);
        assert_eq!(round_tempo(0.05), 0.1);
    }
}
