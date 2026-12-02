//! svg_tokens --- splits SVG path data into command letters, numbers and arc flags
//!
//! Positions count characters (Python code points), as the errors report them.
//!
//! Contains:
//!     COMMANDS: the command letters path data may use
//!     TOKEN_HINT: the hint of a character that starts no command or number
//!     ARC_FLAG_HINT: the hint of an arc flag other than the digit 0 or 1
//!     Token: one command letter, number or arc flag of path data
//!     Token.text(): returns the token's characters
//!     tokenize(): splits path data, reading each arc flag as one digit
//!     bad_path_data(): reports path data that cannot be read near a position

use super::alloc::push;
use crate::base::text::{TextHost, str_repr, strip};
use crate::base::{CoreError, CoreResult, ErrorCode, ErrorKind};

/// The command letters path data may use.
pub const COMMANDS: &str = "MmLlHhVvCcSsQqTtAaZz";
/// The hint of a character that starts no command or number.
pub const TOKEN_HINT: &str = "use SVG commands M L H V C S Q T A Z and plain ASCII numbers";
/// The hint of an arc flag other than the digit 0 or 1.
pub const ARC_FLAG_HINT: &str = "write each arc flag as the single digit 0 or 1";
const SEPARATORS: [char; 6] = [' ', '\t', '\n', '\r', '\x0c', ','];
/// The argument slots of an arc that hold its large-arc and sweep flags.
const ARC_FLAG_SLOTS: [usize; 2] = [3, 4];
/// The arguments of one arc command.
const ARC_ARITY: usize = 7;
/// The characters an error shows from where reading stopped.
const SHOWN_CHARS: usize = 8;
const TOKENS_WHAT: &str = "path data tokens";

/// One command letter, number or arc flag of path data, as a range of characters.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Token {
    /// Index of the first character.
    pub start: usize,
    /// Index one past the last character.
    pub end: usize,
    /// The letter, when the token is a command.
    pub command: Option<char>,
}

impl Token {
    /// Returns the token's characters.
    #[must_use]
    pub fn text(&self, chars: &[char]) -> String {
        chars
            .get(self.start..self.end)
            .unwrap_or_default()
            .iter()
            .collect()
    }
}

/// Reports path data that cannot be read near `position`, showing `shown`.
///
/// # Errors
///
/// Returns the host's error when `shown` needs Unicode tables it cannot supply.
pub fn bad_path_data(
    host: &dyn TextHost,
    position: usize,
    shown: &str,
    hint: &'static str,
) -> CoreResult<CoreError> {
    Ok(CoreError::new(
        ErrorKind::Schema,
        ErrorCode::Schema,
        format!("bad path data near {}", str_repr(host, shown)?),
        hint,
    )
    .with_context("position", i64::try_from(position).unwrap_or(i64::MAX))
    .with_context("token", shown.to_owned()))
}

fn skip_separators(chars: &[char], mut position: usize) -> usize {
    while chars.get(position).is_some_and(|c| SEPARATORS.contains(c)) {
        position += 1;
    }
    position
}

fn digits_from(chars: &[char], mut position: usize) -> usize {
    while chars.get(position).is_some_and(char::is_ascii_digit) {
        position += 1;
    }
    position
}

/// Returns the end of the number at `start`, matching
/// `[-+]?(?:[0-9]*\.[0-9]+|[0-9]+\.?)(?:[eE][-+]?[0-9]+)?`, or None when none starts there.
fn number_end(chars: &[char], start: usize) -> Option<usize> {
    let mut position = start;
    if chars.get(position).is_some_and(|c| *c == '-' || *c == '+') {
        position += 1;
    }
    let whole = digits_from(chars, position);
    let fraction = if chars.get(whole) == Some(&'.') {
        digits_from(chars, whole + 1)
    } else {
        whole
    };
    let mantissa = if fraction > whole + 1 {
        fraction
    } else if whole > position {
        if chars.get(whole) == Some(&'.') {
            whole + 1
        } else {
            whole
        }
    } else {
        return None;
    };
    if chars.get(mantissa).is_some_and(|c| *c == 'e' || *c == 'E') {
        let mut exponent = mantissa + 1;
        if chars.get(exponent).is_some_and(|c| *c == '-' || *c == '+') {
            exponent += 1;
        }
        let digits = digits_from(chars, exponent);
        if digits > exponent {
            return Some(digits);
        }
    }
    Some(mantissa)
}

fn refuse_at(
    host: &dyn TextHost,
    chars: &[char],
    position: usize,
    hint: &'static str,
) -> CoreResult<Vec<Token>> {
    let end = chars.len().min(position + SHOWN_CHARS);
    let window: String = chars
        .get(position..end)
        .unwrap_or_default()
        .iter()
        .collect();
    let shown = strip(host, &window)?;
    Err(bad_path_data(host, position, shown, hint)?)
}

/// Splits path data into command letters and numbers, reading each arc flag as one digit.
///
/// # Errors
///
/// Returns a SchemaError naming the position and the text there when a character starts no
/// command or number, or an arc flag is not the digit 0 or 1.
pub fn tokenize(host: &dyn TextHost, chars: &[char]) -> CoreResult<Vec<Token>> {
    let mut tokens = Vec::new();
    let mut position = skip_separators(chars, 0);
    let mut is_arc = false;
    let mut slot = 0;
    while let Some(&c) = chars.get(position) {
        let token = if COMMANDS.contains(c) {
            is_arc = c == 'A' || c == 'a';
            slot = 0;
            Token {
                start: position,
                end: position + 1,
                command: Some(c),
            }
        } else if is_arc && ARC_FLAG_SLOTS.contains(&slot) {
            if c != '0' && c != '1' {
                return refuse_at(host, chars, position, ARC_FLAG_HINT);
            }
            Token {
                start: position,
                end: position + 1,
                command: None,
            }
        } else {
            let Some(end) = number_end(chars, position) else {
                return refuse_at(host, chars, position, TOKEN_HINT);
            };
            Token {
                start: position,
                end,
                command: None,
            }
        };
        if token.command.is_none() {
            slot = (slot + 1) % ARC_ARITY;
        }
        push(&mut tokens, token, TOKENS_WHAT)?;
        position = skip_separators(chars, token.end);
    }
    Ok(tokens)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::base::text::StdText;

    fn texts(d: &str) -> Vec<String> {
        let chars: Vec<char> = d.chars().collect();
        tokenize(&StdText, &chars)
            .unwrap_or_default()
            .iter()
            .map(|token| token.text(&chars))
            .collect()
    }

    #[test]
    fn numbers_follow_the_python_pattern() {
        assert_eq!(texts("M5.e3-.5+4"), ["M", "5.e3", "-.5", "+4"]);
        assert_eq!(texts("M1.5.5 2"), ["M", "1.5", ".5", "2"]);
        let chars: Vec<char> = "M2e".chars().collect();
        assert!(
            tokenize(&StdText, &chars).is_err(),
            "an exponent needs digits"
        );
    }

    #[test]
    fn arc_flags_are_one_digit_each() {
        assert_eq!(
            texts("M0 0a1 1 0 01.5.5"),
            ["M", "0", "0", "a", "1", "1", "0", "0", "1", ".5", ".5"]
        );
    }

    #[test]
    fn a_bad_flag_names_its_position() {
        let chars: Vec<char> = "M0 0 A1 1 0 2 0 1 1".chars().collect();
        let Err(err) = tokenize(&StdText, &chars) else {
            unreachable!("flag 2 was accepted");
        };
        assert_eq!(err.message(), "bad path data near '2 0 1 1'");
    }
}
