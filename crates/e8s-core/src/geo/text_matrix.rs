//! text_matrix --- the 3x3 affine products text layout builds, with numpy's error flags
//!
//! Each product and sum notes what `np.errstate(over="raise", invalid="raise")` stops on: a
//! finite operation that overflows to infinity, or one on numbers that gives NaN.
//!
//! Contains:
//!     Matrix: a 3x3 affine matrix in rows
//!     Flags: remembers whether an operation overflowed or was invalid
//!     mat_mul(): multiplies two matrices, row by column, left to right
//!     map_point(): maps one point by a matrix's linear part, then its translation
//!     translation(): builds a translation
//!     rotation(): builds a counter-clockwise rotation about the origin
//!     scale(): builds a uniform scale about the origin

use super::numeric::{DEG_TO_RAD, Point};

/// A 3x3 affine matrix in rows.
pub type Matrix = [[f64; 3]; 3];

const IDENTITY: Matrix = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

/// Remembers whether an operation overflowed or was invalid.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Flags {
    /// Whether a finite operation overflowed, or an operation on numbers gave NaN.
    pub raised: bool,
}

impl Flags {
    fn note(&mut self, a: f64, b: f64, result: f64) -> f64 {
        let overflowed = result.is_infinite() && a.is_finite() && b.is_finite();
        let invalid = result.is_nan() && !a.is_nan() && !b.is_nan();
        self.raised |= overflowed || invalid;
        result
    }

    fn mul(&mut self, a: f64, b: f64) -> f64 {
        self.note(a, b, a * b)
    }

    fn add(&mut self, a: f64, b: f64) -> f64 {
        self.note(a, b, a + b)
    }
}

/// Multiplies two matrices, summing each row-by-column product left to right.
#[must_use]
pub fn mat_mul(a: &Matrix, b: &Matrix, flags: &mut Flags) -> Matrix {
    let mut product = [[0.0; 3]; 3];
    for (row, out) in a.iter().zip(product.iter_mut()) {
        for (column, cell) in out.iter_mut().enumerate() {
            let first = flags.mul(row[0], b[0][column]);
            let second = flags.mul(row[1], b[1][column]);
            let third = flags.mul(row[2], b[2][column]);
            let partial = flags.add(first, second);
            *cell = flags.add(partial, third);
        }
    }
    product
}

/// Maps one point by a matrix's linear part, then adds its translation, as
/// `points @ m[:2, :2].T + m[:2, 2]` does.
#[must_use]
pub fn map_point(point: Point, m: &Matrix, flags: &mut Flags) -> Point {
    [0, 1].map(|axis| {
        let first = flags.mul(point[0], m[axis][0]);
        let second = flags.mul(point[1], m[axis][1]);
        let linear = flags.add(first, second);
        flags.add(linear, m[axis][2])
    })
}

/// Builds a translation by `dx` and `dy`.
#[must_use]
pub const fn translation(dx: f64, dy: f64) -> Matrix {
    [[1.0, 0.0, dx], [0.0, 1.0, dy], [0.0, 0.0, 1.0]]
}

/// Applies a linear part about the origin, as `T(0, 0) @ m @ T(-0, -0)`.
fn about_origin(linear: [[f64; 2]; 2], flags: &mut Flags) -> Matrix {
    let mut m = IDENTITY;
    m[0][..2].copy_from_slice(&linear[0]);
    m[1][..2].copy_from_slice(&linear[1]);
    let shifted = mat_mul(&translation(0.0, 0.0), &m, flags);
    mat_mul(&shifted, &translation(-0.0, -0.0), flags)
}

/// Builds a counter-clockwise rotation by `deg` about the origin.
#[must_use]
pub fn rotation(deg: f64) -> Matrix {
    let rad = deg * DEG_TO_RAD;
    let (c, s) = (libm::cos(rad), libm::sin(rad));
    about_origin([[c, -s], [s, c]], &mut Flags::default())
}

/// Builds a uniform scale by `factor` about the origin.
#[must_use]
pub fn scale(factor: f64, flags: &mut Flags) -> Matrix {
    about_origin([[factor, 0.0], [0.0, factor]], flags)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_infinite_scale_raises_as_numpy_did() {
        let mut flags = Flags::default();
        let _ = scale(f64::INFINITY, &mut flags);
        assert!(flags.raised);
    }

    #[test]
    fn infinity_times_zero_raises_and_times_a_number_does_not() {
        let mut flags = Flags::default();
        let mapped = map_point([f64::INFINITY, 0.0], &scale(2.0, &mut flags), &mut flags);
        assert_eq!(mapped[0], f64::INFINITY);
        assert!(flags.raised, "infinity times zero is invalid");
        let mut flags = Flags::default();
        let m = [[2.0, 0.5, 0.0], [0.5, 2.0, 0.0], [0.0, 0.0, 1.0]];
        let _ = map_point([f64::INFINITY, 1.0], &m, &mut flags);
        assert!(!flags.raised);
    }
}
