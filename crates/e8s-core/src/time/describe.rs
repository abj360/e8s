//! describe --- renders a count as readable time for the canvas and agent
//!
//! Contains:
//!     TENTHS_PER_SECOND, TENTHS_PER_MINUTE: the tenths of a second and of a minute
//!     TEMPO_DISPLAY_DIGITS: the decimals a described tempo keeps
//!     py_general(): writes a float as Python's `format(value, "g")` does
//!     clock_text(): writes seconds as m:ss.s, keeping the sign
//!     describe_count(): renders a count as count, measure, m:ss.s and tempo

use super::clock::{CompiledClock, count_to_seconds, tempo_at};
use crate::base::numbers::{DEFAULT_DECIMALS, format_number, py_float_repr};
use crate::base::rounding::round_to;
use crate::base::{CoreError, CoreResult, ErrorCode, ErrorKind};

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

/// Cuts the trailing zeros of a fraction, and the point when nothing follows it.
fn trimmed(digits: &str) -> &str {
    if digits.contains('.') {
        digits.trim_end_matches('0').trim_end_matches('.')
    } else {
        digits
    }
}

/// Writes a float as Python's `format(value, "g")` does: six significant digits, an exponent
/// below 1e-4 or from 1e6 on, no trailing zeros, and `nan`, `inf`, `-inf`, `-0` as Python
/// writes them.
///
/// # Errors
///
/// Returns a SchemaError if Rust's exponent text of the value cannot be read back, which no
/// finite float gives; the value is never written in another form.
pub fn py_general(value: f64) -> CoreResult<String> {
    if value.is_nan() {
        return Ok("nan".to_owned());
    }
    if value.is_infinite() {
        return Ok(if value < 0.0 { "-inf" } else { "inf" }.to_owned());
    }
    if value == 0.0 {
        return Ok(if value.is_sign_negative() { "-0" } else { "0" }.to_owned());
    }
    let unreadable = || {
        CoreError::new(
            ErrorKind::Schema,
            ErrorCode::Schema,
            format!("cannot write {} in Python's g format", py_float_repr(value)),
            "pass a float Rust writes in exponent form, as every float is",
        )
    };
    let scientific = format!("{value:.5e}");
    let (mantissa, exponent) = scientific.split_once('e').ok_or_else(unreadable)?;
    let exponent: i32 = exponent.parse().map_err(|_| unreadable())?;
    if (GENERAL_LOWEST_EXPONENT..=GENERAL_DECIMALS).contains(&exponent) {
        let decimals = usize::try_from(GENERAL_DECIMALS - exponent).map_err(|_| unreadable())?;
        return Ok(trimmed(&format!("{value:.decimals$}")).to_owned());
    }
    let sign = if exponent < 0 { '-' } else { '+' };
    Ok(format!("{}e{sign}{:02}", trimmed(mantissa), exponent.abs()))
}

/// Writes six significant digits, falling back to plain decimals where that is an exponent.
fn plain_number(value: f64) -> CoreResult<String> {
    let text = py_general(value)?;
    if text.contains('e') {
        return format_number(value, DEFAULT_DECIMALS);
    }
    Ok(text)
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
    fn py_general_matches_python_g() {
        for (value, text) in [
            (0.0, "0"),
            (-0.0, "-0"),
            (130.0, "130"),
            (12.3456789, "12.3457"),
            (999_999.4, "999999"),
            (0.0001, "0.0001"),
            (60.25, "60.25"),
            (999_999.5, "1e+06"),
            (1_234_567.5, "1.23457e+06"),
            (0.000_099_999_9, "9.99999e-05"),
            (1e-5, "1e-05"),
            (-2.5e-7, "-2.5e-07"),
            (1e16, "1e+16"),
            (1e300, "1e+300"),
            (5e-324, "4.94066e-324"),
            (f64::NAN, "nan"),
            (f64::INFINITY, "inf"),
            (f64::NEG_INFINITY, "-inf"),
        ] {
            assert_eq!(py_general(value).as_deref(), Ok(text), "{value}");
        }
    }

    #[test]
    fn plain_number_writes_infinity_as_python_g_does() {
        assert_eq!(plain_number(f64::INFINITY).as_deref(), Ok("inf"));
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
