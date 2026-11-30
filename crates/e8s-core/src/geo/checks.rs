//! checks --- the input and result checks of affine maps, transforms and snapping, and the
//! error of an unknown named option
//!
//! Every number a transform reads must be finite, so NaN and infinity are refused at the
//! boundary with SchemaError; a result that overflows from finite inputs is refused with
//! GeometryError.
//!
//! Contains:
//!     Choice: one named option, its Python repr and its code points
//!     require_finite_input(): refuses a NaN or infinite input number with SchemaError
//!     require_finite_result(): refuses a result that is not finite with GeometryError
//!     unknown_option(): reports a name that is not one of the options, with close matches

use crate::base::numbers::py_float_repr;
use crate::base::similar::close_matches;
use crate::base::{CoreError, CoreResult, ErrorCode, ErrorKind};

use super::errors::NON_FINITE_HINT;

const NON_FINITE_INPUT_HINT: &str = "replace NaN and infinite values with finite numbers";

/// One named option: its Python repr and its code points, which order and match it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Choice {
    /// The option's text as Python's `repr` writes it.
    pub repr: String,
    /// The option's code points.
    pub code_points: Vec<u32>,
}

/// Refuses a NaN or infinite input number with a SchemaError naming `what`.
///
/// # Errors
///
/// Returns a SchemaError carrying `what` and the refused value as text.
pub fn require_finite_input(what: &'static str, value: f64) -> CoreResult<f64> {
    if value.is_finite() {
        return Ok(value);
    }
    let shown = py_float_repr(value);
    Err(CoreError::new(
        ErrorKind::Schema,
        ErrorCode::Schema,
        format!("{what} must be finite numbers, got {shown}"),
        NON_FINITE_INPUT_HINT,
    )
    .with_context("what", what)
    .with_context("value", shown))
}

/// Refuses a result that is not finite with a GeometryError naming `what`.
///
/// # Errors
///
/// Returns a GeometryError carrying `what`.
pub fn require_finite_result(what: &'static str, value: f64) -> CoreResult<f64> {
    if value.is_finite() {
        return Ok(value);
    }
    Err(CoreError::new(
        ErrorKind::Geometry,
        ErrorCode::Geometry,
        format!("{what} are not finite: the result is not finite"),
        NON_FINITE_HINT,
    )
    .with_context("what", what))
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
    fn finite_inputs_pass_and_others_are_schema_errors() {
        assert_eq!(require_finite_input("points", 1.5), Ok(1.5));
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let err = require_finite_input("points", bad).err();
            assert_eq!(err.map(|e| e.kind()), Some(ErrorKind::Schema));
        }
    }

    #[test]
    fn non_finite_results_are_geometry_errors() {
        let err = require_finite_result("mapped points", f64::INFINITY).err();
        assert_eq!(err.map(|e| e.kind()), Some(ErrorKind::Geometry));
        assert_eq!(require_finite_result("mapped points", -2.0), Ok(-2.0));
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
