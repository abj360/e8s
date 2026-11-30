//! affine --- builds 3x3 affine matrices and maps points, facings and curve frames through them
//!
//! Products are summed row by column, left to right, as `points @ m[:2, :2].T + m[:2, 2]` and
//! `a @ b` round them without a fused multiply-add. The determinant follows `np.linalg.det`: an
//! LU factorization with partial pivoting, then `sign * exp(sum(log|u_ii|))`.
//!
//! Contains:
//!     Matrix: a 3x3 affine matrix in rows
//!     SIMILARITY_TOL: the similarity tolerance, relative to the squared scale factor
//!     FALLBACK_TOL: the chord tolerance of a curve mapped as a dense polyline
//!     translation_matrix(): builds a translation
//!     rotation_matrix(): builds a counter-clockwise rotation about a point
//!     scale_matrix(): builds a scale about a point
//!     mirror_matrix(): builds a reflection across the line through two points
//!     skew_matrix(): builds a shear about a point
//!     is_similarity(): reports whether a map preserves shape (angles and length ratios)
//!     linear_det(): returns the determinant of a matrix's linear part, as numpy computes it
//!     similarity_parts(): returns a map's scale factor and whether it mirrors
//!     map_points(): maps flat x, y pairs through a matrix
//!     transform_facing(): maps a facing through a matrix's linear part
//!     compose(): multiplies two matrices
//!     round_frame(): maps the center and start of an arc, circle or spiral through a similarity
//!     require_finite_matrix(): refuses a NaN or infinite entry among those a map reads
//!     matrix_shape_error(): reports a matrix whose rows a map cannot read

use std::f64::consts::PI;

use crate::base::units::{facing_vector, vector_facing};
use crate::base::{CoreError, CoreResult, ErrorCode, ErrorKind};

use super::checks::{require_finite_input, require_finite_result};
use super::numeric::{DEG_TO_RAD, Point};
use super::text_matrix::{Flags, map_point, mat_mul, translation};

pub use super::text_matrix::Matrix;

/// The similarity tolerance, relative to the squared scale factor, so the test means the same
/// at every scale.
pub const SIMILARITY_TOL: f64 = 1e-9;
/// The chord tolerance, in meters, of a curve that a map cannot keep in its family.
pub const FALLBACK_TOL: f64 = 0.001;
/// The factor `math.degrees` multiplies radians by.
const RAD_TO_DEG: f64 = 180.0 / PI;
const MATRIX_ENTRIES: &str = "matrix entries";
const POINTS: &str = "points";
const MAPPED: &str = "mapped points";

fn finite_matrix(m: Matrix) -> CoreResult<Matrix> {
    for value in m.iter().flatten() {
        require_finite_result(MATRIX_ENTRIES, *value)?;
    }
    Ok(m)
}

/// Refuses a matrix whose first `rows` rows hold a NaN or infinite entry in their first
/// `columns` columns: the entries a map reads.
///
/// # Errors
///
/// Returns a SchemaError naming the matrix entries.
pub fn require_finite_matrix(m: &Matrix, rows: usize, columns: usize) -> CoreResult<()> {
    for row in m.iter().take(rows) {
        for value in row.iter().take(columns) {
            require_finite_input(MATRIX_ENTRIES, *value)?;
        }
    }
    Ok(())
}

fn about(linear: [[f64; 2]; 2], at: Point) -> CoreResult<Matrix> {
    let [x, y] = at.map(|v| require_finite_input("about", v));
    let (x, y) = (x?, y?);
    let mut m = translation(0.0, 0.0);
    m[0][..2].copy_from_slice(&linear[0]);
    m[1][..2].copy_from_slice(&linear[1]);
    let mut flags = Flags::default();
    let shifted = mat_mul(&translation(x, y), &m, &mut flags);
    finite_matrix(mat_mul(&shifted, &translation(-x, -y), &mut flags))
}

/// Builds a translation by `dx` and `dy`.
///
/// # Errors
///
/// Returns a SchemaError when either offset is NaN or infinite.
pub fn translation_matrix(dx: f64, dy: f64) -> CoreResult<Matrix> {
    Ok(translation(
        require_finite_input("dx", dx)?,
        require_finite_input("dy", dy)?,
    ))
}

/// Builds a counter-clockwise rotation by `deg` about `at`.
///
/// # Errors
///
/// Returns a SchemaError for a NaN or infinite input, and a GeometryError when an entry
/// overflows.
pub fn rotation_matrix(deg: f64, at: Point) -> CoreResult<Matrix> {
    let rad = require_finite_input("deg", deg)? * DEG_TO_RAD;
    let (c, s) = (libm::cos(rad), libm::sin(rad));
    about([[c, -s], [s, c]], at)
}

/// Builds a scale by `sx` and `sy` about `at`.
///
/// # Errors
///
/// Returns a SchemaError for a NaN or infinite input, and a GeometryError when an entry
/// overflows.
pub fn scale_matrix(sx: f64, sy: f64, at: Point) -> CoreResult<Matrix> {
    let sx = require_finite_input("sx", sx)?;
    let sy = require_finite_input("sy", sy)?;
    about([[sx, 0.0], [0.0, sy]], at)
}

/// Builds a reflection across the line through `a` and `b`; equal points reflect across the
/// horizontal line through them, as `atan2(0, 0)` is 0.
///
/// # Errors
///
/// Returns a SchemaError for a NaN or infinite input, and a GeometryError when an entry
/// overflows.
pub fn mirror_matrix(a: Point, b: Point) -> CoreResult<Matrix> {
    for value in a.iter().chain(&b) {
        require_finite_input("mirror line", *value)?;
    }
    let angle = libm::atan2(b[1] - a[1], b[0] - a[0]);
    let (c, s) = (libm::cos(2.0 * angle), libm::sin(2.0 * angle));
    about([[c, s], [s, -c]], a)
}

/// Builds a shear about `at`: x shifts by tan(`deg_x`)·y and y by tan(`deg_y`)·x.
///
/// # Errors
///
/// Returns a SchemaError for a NaN or infinite input, and a GeometryError when an entry
/// overflows.
pub fn skew_matrix(deg_x: f64, deg_y: f64, at: Point) -> CoreResult<Matrix> {
    let tan_x = libm::tan(require_finite_input("deg_x", deg_x)? * DEG_TO_RAD);
    let tan_y = libm::tan(require_finite_input("deg_y", deg_y)? * DEG_TO_RAD);
    about([[1.0, tan_x], [tan_y, 1.0]], at)
}

/// Reports whether the linear part L is a similarity: L^T L is s^2 times the identity, both
/// checks judged against `SIMILARITY_TOL` times s^2.
///
/// # Errors
///
/// Returns a SchemaError when an entry of the linear part is NaN or infinite.
pub fn is_similarity(m: &Matrix) -> CoreResult<bool> {
    require_finite_matrix(m, 2, 2)?;
    let gram = |i: usize, j: usize| m[0][i] * m[0][j] + m[1][i] * m[1][j];
    let (g00, g01, g11) = (gram(0, 0), gram(0, 1), gram(1, 1));
    let tolerance = SIMILARITY_TOL * (g00 + g11) / 2.0;
    Ok(g01.abs() <= tolerance && (g00 - g11).abs() <= tolerance)
}

/// The smallest normal double, below which LAPACK divides by a pivot instead of multiplying by
/// its reciprocal.
const SAFE_MIN: f64 = f64::MIN_POSITIVE;

/// Returns the determinant of the linear part as `np.linalg.det` computes it: LU with partial
/// pivoting (the first largest pivot, the column scaled by the pivot's reciprocal), then
/// `sign * exp(log|u11| + log|u22|)`; an exactly zero pivot gives 0.
///
/// # Errors
///
/// Returns a SchemaError when an entry of the linear part is NaN or infinite.
pub fn linear_det(m: &Matrix) -> CoreResult<f64> {
    require_finite_matrix(m, 2, 2)?;
    let [[a, b, _], [c, d, _], _] = *m;
    let swap = c.abs() > a.abs();
    let (u11, u12, below, corner) = if swap { (c, d, a, b) } else { (a, b, c, d) };
    if u11 == 0.0 {
        return Ok(0.0);
    }
    let l21 = if u11.abs() >= SAFE_MIN {
        below * (1.0 / u11)
    } else {
        below / u11
    };
    let u22 = corner - l21 * u12;
    if u22 == 0.0 {
        return Ok(0.0);
    }
    let negatives = usize::from(swap) + usize::from(u11 < 0.0) + usize::from(u22 < 0.0);
    let sign = if negatives % 2 == 1 { -1.0 } else { 1.0 };
    let log_det = 0.0 + libm::log(u11.abs()) + libm::log(u22.abs());
    Ok(sign * libm::exp(log_det))
}

/// Returns a similarity's scale factor, `sqrt(|det|)`, and whether it mirrors (`det < 0`).
///
/// # Errors
///
/// Returns a SchemaError when an entry of the linear part is NaN or infinite.
pub fn similarity_parts(m: &Matrix) -> CoreResult<(f64, bool)> {
    let det = linear_det(m)?;
    Ok((det.abs().sqrt(), det < 0.0))
}

/// Maps flat `x, y` pairs through `m` into `out`, which has the same length.
///
/// # Errors
///
/// Returns a SchemaError for a NaN or infinite point or entry of the first two rows, and a
/// GeometryError for a mapped point that overflows.
pub fn map_points(coords: &[f64], m: &Matrix, out: &mut [f64]) -> CoreResult<()> {
    require_finite_matrix(m, 2, 3)?;
    let mut flags = Flags::default();
    for (pair, mapped) in coords
        .as_chunks::<2>()
        .0
        .iter()
        .zip(out.as_chunks_mut::<2>().0)
    {
        for value in pair {
            require_finite_input(POINTS, *value)?;
        }
        *mapped = map_point(*pair, m, &mut flags);
        for value in mapped.iter() {
            require_finite_result(MAPPED, *value)?;
        }
    }
    Ok(())
}

/// Maps a facing through the linear part of `m`, so it points the same way relative to the
/// mapped picture.
///
/// # Errors
///
/// Returns a SchemaError for a NaN or infinite facing or entry, and a ZeroLengthError when the
/// map collapses the facing's direction.
pub fn transform_facing(theta: f64, m: &Matrix) -> CoreResult<f64> {
    require_finite_matrix(m, 2, 2)?;
    let (fx, fy) = facing_vector(theta)?;
    let v = [0, 1].map(|row| m[row][0] * fx + m[row][1] * fy);
    vector_facing(v[0], v[1]).map_err(|err| {
        if err.kind() != ErrorKind::ZeroLength {
            return err;
        }
        let (message, hint) = (err.message().to_owned(), err.hint().to_owned());
        CoreError::new(ErrorKind::ZeroLength, ErrorCode::ZeroLength, message, hint)
            .with_context("vector", v.to_vec())
    })
}

/// Multiplies `a` by `b`, as `a @ b`.
///
/// # Errors
///
/// Returns a SchemaError for a NaN or infinite entry of either, and a GeometryError for a
/// product entry that overflows.
pub fn compose(a: &Matrix, b: &Matrix) -> CoreResult<Matrix> {
    require_finite_matrix(a, 3, 3)?;
    require_finite_matrix(b, 3, 3)?;
    finite_matrix(mat_mul(a, b, &mut Flags::default()))
}

fn mapped_point(point: Point, m: &Matrix) -> CoreResult<Point> {
    let mut out = [0.0; 2];
    map_points(&point, m, &mut out)?;
    Ok(out)
}

/// Maps the center and the start point of an arc, circle or spiral through a similarity.
///
/// Returns:
/// frame: The scale factor, whether the map mirrors, the mapped center, and the angle in
/// degrees from the mapped center to the mapped start.
///
/// # Errors
///
/// Returns a SchemaError for a NaN or infinite input, and a GeometryError for a mapped point
/// that overflows.
pub fn round_frame(m: &Matrix, center: Point, start: Point) -> CoreResult<(f64, bool, Point, f64)> {
    let (scale, flips) = similarity_parts(m)?;
    let mapped_center = mapped_point(center, m)?;
    let mapped_start = mapped_point(start, m)?;
    let angle = libm::atan2(
        mapped_start[1] - mapped_center[1],
        mapped_start[0] - mapped_center[0],
    );
    Ok((scale, flips, mapped_center, angle * RAD_TO_DEG))
}

/// Builds the error of a map whose first two rows cannot be read.
#[must_use]
pub fn matrix_shape_error(shown: &str, needs: &'static str) -> CoreError {
    CoreError::new(
        ErrorKind::Schema,
        ErrorCode::Schema,
        format!("matrix must be a 2-D array of at least {needs}, got shape {shown}"),
        "pass a 3x3 affine matrix, such as one from rotation_matrix()",
    )
    .with_context("shape", shown.to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    const ORIGIN: Point = [0.0, 0.0];

    #[test]
    fn rotation_turns_counter_clockwise_about_its_point() -> CoreResult<()> {
        let m = rotation_matrix(90.0, [1.0, 1.0])?;
        let mut out = [0.0; 2];
        map_points(&[2.0, 1.0], &m, &mut out)?;
        assert!((out[0] - 1.0).abs() < 1e-15 && (out[1] - 2.0).abs() < 1e-15);
        Ok(())
    }

    #[test]
    fn determinant_follows_numpy_lu_and_logarithms() -> CoreResult<()> {
        assert_eq!(linear_det(&scale_matrix(2.0, 2.0, ORIGIN)?)?, 4.0);
        assert_eq!(linear_det(&scale_matrix(0.0, 2.0, ORIGIN)?)?, 0.0);
        let mirrored = mirror_matrix(ORIGIN, [0.0, 1.0])?;
        assert!(linear_det(&mirrored)? < 0.0);
        let pivoted = [[1.0, 2.0, 0.0], [3.0, 4.0, 0.0], [0.0, 0.0, 1.0]];
        assert!((linear_det(&pivoted)? + 2.0).abs() < 1e-15);
        Ok(())
    }

    #[test]
    fn similarity_is_judged_relative_to_the_scale() -> CoreResult<()> {
        let mut big = rotation_matrix(30.0, ORIGIN)?;
        for row in big.iter_mut().take(2) {
            for value in row.iter_mut().take(2) {
                *value *= 1e5;
            }
        }
        assert!(is_similarity(&big)?);
        assert!(!is_similarity(&scale_matrix(1e-5, 2e-5, ORIGIN)?)?);
        Ok(())
    }

    #[test]
    fn non_finite_inputs_and_overflows_are_refused() {
        let schema = |r: CoreResult<Matrix>| r.err().map(|e| e.kind());
        assert_eq!(
            schema(rotation_matrix(f64::NAN, ORIGIN)),
            Some(ErrorKind::Schema)
        );
        assert_eq!(
            schema(scale_matrix(1e308, 1e308, [2.0, 2.0])),
            Some(ErrorKind::Geometry)
        );
        let mut out = [0.0; 2];
        let shifted = translation(1e308, 0.0);
        let err = map_points(&[1e308, 0.0], &shifted, &mut out).err();
        assert_eq!(err.map(|e| e.kind()), Some(ErrorKind::Geometry));
    }
}
