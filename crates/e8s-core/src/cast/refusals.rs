//! refusals --- the errors a universe raises for a word or listed ID that names nothing
//!
//! Contains:
//!     position_value(): returns a token's position as an error context number
//!     suggestions(): picks the known names close to a name, best first
//!     unknown(): builds the UnknownRefError of a word naming nothing

use super::grammar::Token;
use crate::base::error::{CoreError, CoreResult};
use crate::base::error_codes::{ErrorCode, ErrorKind};
use crate::base::similar::close_matches;
use crate::base::text::{TextHost, str_repr};
use crate::base::text_bytes::{code_points, lossy};

/// Returns a token's position as the number an error's context holds.
pub(super) fn position_value(token: &Token) -> i64 {
    i64::try_from(token.start).unwrap_or(i64::MAX)
}

/// Picks the known names close to `name`, best first, as close_matches picks them.
pub(super) fn suggestions(name: &[u8], known: &[&[u8]]) -> Vec<String> {
    let pool: Vec<Vec<u32>> = known.iter().map(|text| code_points(text)).collect();
    close_matches(&code_points(name), &pool)
        .into_iter()
        .map(|index| lossy(known[index]).into_owned())
        .collect()
}

/// Builds the UnknownRefError of a word naming nothing: `unknown <kind> '<name>'`, close
/// matches or a check hint, and the word's position and name.
pub(super) fn unknown(
    host: &dyn TextHost,
    kind: &'static str,
    name: &[u8],
    known: &[&[u8]],
    token: &Token,
) -> CoreResult<CoreError> {
    let close = suggestions(name, known);
    let hint = if close.is_empty() {
        format!("check the {kind} name")
    } else {
        format!("did you mean {}?", close.join(", "))
    };
    Ok(CoreError::new(
        ErrorKind::UnknownRef,
        ErrorCode::UnknownRef,
        format!("unknown {kind} {}", str_repr(host, &lossy(name))?),
        hint,
    )
    .with_context("position", position_value(token))
    .with_context(kind, lossy(name).into_owned()))
}
