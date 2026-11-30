//! checks --- the error of an unknown named option
//!
//! Contains:
//!     Choice: one named option, its Python repr and its code points
//!     unknown_option(): reports a name that is not one of the options, with close matches

use crate::base::similar::close_matches;
use crate::base::{CoreError, ErrorCode, ErrorKind};

/// One named option: its Python repr and its code points, which order and match it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Choice {
    /// The option's text as Python's `repr` writes it.
    pub repr: String,
    /// The option's code points.
    pub code_points: Vec<u32>,
}

fn listed(reprs: impl Iterator<Item = String>) -> String {
    format!("[{}]", reprs.collect::<Vec<_>>().join(", "))
}

/// Reports a name that is not one of `options`, as `pick` words it: the options in code point
/// order (Python's sort of text) and up to three close matches, best first.
///
/// Args:
/// kind: What the name names, such as "axis"; also the context key.
/// name: The unknown name.
/// shown: The name as context text.
/// options: The known options.
///
/// Returns:
/// error: An UnknownRefError.
#[must_use]
pub fn unknown_option(kind: &str, name: &Choice, shown: String, options: &[Choice]) -> CoreError {
    let mut sorted: Vec<&Choice> = options.iter().collect();
    sorted.sort_by(|a, b| a.code_points.cmp(&b.code_points));
    let pool: Vec<Vec<u32>> = options.iter().map(|c| c.code_points.clone()).collect();
    let matches = close_matches(&name.code_points, &pool);
    let known = listed(sorted.iter().map(|c| c.repr.clone()));
    let close = listed(matches.iter().map(|&index| options[index].repr.clone()));
    CoreError::new(
        ErrorKind::UnknownRef,
        ErrorCode::UnknownRef,
        format!("unknown {kind} {}", name.repr),
        format!("use one of {known}; did you mean {close}?"),
    )
    .with_context(kind.to_owned(), shown)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn choice(text: &str) -> Choice {
        Choice {
            repr: format!("'{text}'"),
            code_points: text.chars().map(u32::from).collect(),
        }
    }

    #[test]
    fn unknown_option_sorts_by_code_point_and_suggests_close_names() {
        let options = [choice("y"), choice("x"), choice("xy")];
        let err = unknown_option("snap axes", &choice("xx"), "xx".to_owned(), &options);
        assert_eq!(err.message(), "unknown snap axes 'xx'");
        assert_eq!(
            err.hint(),
            "use one of ['x', 'xy', 'y']; did you mean ['x', 'xy']?"
        );
        let none = unknown_option("mode", &choice(""), String::new(), &[]);
        assert_eq!(none.hint(), "use one of []; did you mean []?");
    }
}
