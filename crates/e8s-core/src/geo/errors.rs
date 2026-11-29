//! errors --- the GeometryError and ZeroLengthError values the curve core raises
//!
//! Contains:
//!     NON_FINITE_HINT: the hint of every non-finite curve result
//!     ZERO_TANGENT_TOL: the length under which a tangent's direction is undefined
//!     non_finite(): reports a curve operation whose result is not finite
//!     require_geometry_size(): rejects a size that is negative or over its cap as a GeometryError
//!     zero_length_tangent(): reports the undefined tangent of a zero-length piece
//!     reject_nan(): rejects a NaN input number with a SchemaError
//!     MAX_CURVE_DEPTH: bounds how deep joins and trims of curves nest
//!     require_depth(): rejects a curve nested deeper than MAX_CURVE_DEPTH

use std::borrow::Cow;

use crate::base::caps::size_error;
use crate::base::{CoreError, CoreResult, ErrorCode, ErrorKind};

/// The hint of every non-finite curve result.
pub const NON_FINITE_HINT: &str =
    "use smaller coordinates, scales or exponents so every result stays finite";
const NON_FINITE_REASON: &str = "the result is not finite";
/// The length under which a tangent's direction is undefined.
pub const ZERO_TANGENT_TOL: f64 = 1e-15;

/// Bounds how deep joins and trims of curves nest, so no operation on one overflows a stack.
///
/// The binding converts a chain without recursion, and each level of an evaluation stacks up
/// to about 300 bytes (measured on macOS arm64 with the cap lifted: evaluations overflowed a
/// 512 KiB thread stack at about 1,750 levels). At 128 levels every operation on trims, joins
/// and both alternating runs on a 52 KiB thread stack, the stack a curve with no nesting
/// needs, well under musl's 128 KiB thread default. v0.4.0 evaluated trims about 900 levels
/// deep and joins 100 to 300 deep before Python's recursion limit stopped it.
pub const MAX_CURVE_DEPTH: u32 = 128;

/// Reports that `operation` on a curve of `kind` gave a result that is not finite.
#[must_use]
pub fn non_finite(kind: &str, operation: &'static str) -> CoreError {
    CoreError::new(
        ErrorKind::Geometry,
        ErrorCode::Geometry,
        format!("{kind} curve {operation} is not finite: {NON_FINITE_REASON}"),
        NON_FINITE_HINT,
    )
    .with_context("kind", kind.to_owned())
    .with_context("operation", operation)
}

/// Rejects a size that is negative or over its cap, before the caller allocates it.
///
/// # Errors
///
/// Returns a GeometryError carrying `what`, `requested` and `cap`, with `hint` in place of the
/// default hint when one is given.
pub fn require_geometry_size(
    requested: i64,
    cap: i64,
    what: &'static str,
    hint: Option<&'static str>,
) -> CoreResult<()> {
    if (0..=cap).contains(&requested) {
        return Ok(());
    }
    let (message, default_hint) = size_error(
        &requested.to_string(),
        &cap.to_string(),
        requested < 0,
        what,
    );
    let hint: Cow<'static, str> = hint.map_or(Cow::Owned(default_hint), Cow::Borrowed);
    Err(
        CoreError::new(ErrorKind::Geometry, ErrorCode::Geometry, message, hint)
            .with_context("what", what)
            .with_context("requested", requested)
            .with_context("cap", cap),
    )
}

/// Reports the undefined tangent of a piece shorter than `ZERO_TANGENT_TOL`.
#[must_use]
pub fn zero_length_tangent() -> CoreError {
    CoreError::new(
        ErrorKind::ZeroLength,
        ErrorCode::ZeroLength,
        "tangent of a zero-length curve is undefined",
        "give the curve a non-zero length",
    )
}

/// Rejects a NaN input number with a SchemaError; infinities pass, as open curves clamp them.
///
/// # Errors
///
/// Returns a SchemaError naming `field` when `value` is NaN.
pub fn reject_nan(field: &'static str, value: f64) -> CoreResult<f64> {
    if !value.is_nan() {
        return Ok(value);
    }
    Err(CoreError::new(
        ErrorKind::Schema,
        ErrorCode::Schema,
        format!("{field} must be a number, got nan"),
        "pass a number; NaN has no place on a curve",
    )
    .with_context("field", field))
}

/// Rejects a curve whose joins and trims nest deeper than `MAX_CURVE_DEPTH`.
///
/// # Errors
///
/// Returns a GeometryError naming the depth and the cap.
pub fn require_depth(depth: u32) -> CoreResult<()> {
    if depth <= MAX_CURVE_DEPTH {
        return Ok(());
    }
    Err(CoreError::new(
        ErrorKind::Geometry,
        ErrorCode::Geometry,
        format!(
            "curve joins and trims nest {depth} levels deep, over the cap of {MAX_CURVE_DEPTH}"
        ),
        "trim or join the original curve instead of a trim or join of it; substring() of a \
         substring() nests one level deeper each time",
    )
    .with_context("depth", i64::from(depth))
    .with_context("cap", i64::from(MAX_CURVE_DEPTH)))
}
