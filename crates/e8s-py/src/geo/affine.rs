//! affine --- bindings of affine matrices and of mapping points, facings and curve frames,
//! which fill `e8s._core.geo`
//!
//! Contains:
//!     translation_matrix(): builds a translation
//!     rotation_matrix(): builds a counter-clockwise rotation about a point
//!     scale_matrix(): builds a scale about a point
//!     mirror_matrix(): builds a reflection across the line through two points
//!     skew_matrix(): builds a shear about a point
//!     is_similarity(): reports whether a map preserves shape (angles and length ratios)
//!     transform_points(): maps an (N, 2) array
//!     transform_facing(): maps a facing so it points the same way relative to the mapped picture
//!     linear_det(): returns the determinant of a matrix's linear part, as numpy computes it
//!     similarity_parts(): returns a map's scale factor and whether it mirrors
//!     map_ring(): maps a curve's defining points
//!     compose_rows(): multiplies a matrix by a curve's own 3x3 transform
//!     round_frame(): maps the center and start of an arc, circle or spiral through a similarity
//!     add_all(): adds the functions and constants above to a module

use std::panic::AssertUnwindSafe;

use e8s_core::geo::affine::{
    self as core, FALLBACK_TOL, SIMILARITY_TOL, compose, round_frame as frame,
    similarity_parts as parts,
};
use e8s_core::geo::numeric::Point;
use numpy::PyArrayMethods;
use pyo3::exceptions::PyMemoryError;
use pyo3::prelude::*;
use pyo3::types::PyTuple;

use super::arrays::{empty_like_points, matrix_array, matrix_of, pair, points_of, real};
use crate::errors::guard;

/// Builds a translation.
///
/// >>> from e8s.geo.affine import translation_matrix
/// >>> translation_matrix(1, 2)[:2, 2].tolist()
/// [1.0, 2.0]
#[pyfunction]
fn translation_matrix<'py>(
    dx: &Bound<'py, PyAny>,
    dy: &Bound<'_, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let py = dx.py();
    let (dx, dy) = (real(dx, "dx")?, real(dy, "dy")?);
    let m = guard("translation_matrix", || core::translation_matrix(dx, dy))?;
    matrix_array(py, &m)
}

/// Builds a counter-clockwise rotation about a point.
///
/// >>> import numpy as np
/// >>> from e8s.geo.affine import rotation_matrix, transform_points
/// >>> transform_points(np.array([[1.0, 0.0]]), rotation_matrix(90, (0, 0))).round(6).tolist()
/// [[0.0, 1.0]]
#[pyfunction]
fn rotation_matrix<'py>(
    deg: &Bound<'py, PyAny>,
    about: &Bound<'_, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let py = deg.py();
    let (deg, about) = (real(deg, "deg")?, pair(about, "about")?);
    let m = guard("rotation_matrix", || core::rotation_matrix(deg, about))?;
    matrix_array(py, &m)
}

/// Builds a scale about a point.
///
/// >>> from e8s.geo.affine import scale_matrix
/// >>> scale_matrix(2, 3, (0, 0))[:2, :2].tolist()
/// [[2.0, 0.0], [0.0, 3.0]]
#[pyfunction]
fn scale_matrix<'py>(
    sx: &Bound<'py, PyAny>,
    sy: &Bound<'_, PyAny>,
    about: &Bound<'_, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let (x, y, at) = (real(sx, "sx")?, real(sy, "sy")?, pair(about, "about")?);
    let m = guard("scale_matrix", || core::scale_matrix(x, y, at))?;
    matrix_array(sx.py(), &m)
}

/// Builds a reflection across the line through `a` and `b`.
///
/// >>> import numpy as np
/// >>> from e8s.geo.affine import mirror_matrix, transform_points
/// >>> transform_points(np.array([[1.0, 5.0]]), mirror_matrix((0, 0), (0, 1))).round(6).tolist()
/// [[-1.0, 5.0]]
#[pyfunction]
fn mirror_matrix<'py>(a: &Bound<'py, PyAny>, b: &Bound<'_, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let (start, end) = (pair(a, "a")?, pair(b, "b")?);
    let m = guard("mirror_matrix", || core::mirror_matrix(start, end))?;
    matrix_array(a.py(), &m)
}

/// Builds a shear: x shifts by tan(deg_x)·y and y by tan(deg_y)·x, about a point.
///
/// >>> from e8s.geo.affine import skew_matrix
/// >>> skew_matrix(45, 0, (0, 0))[0, 1].round(6)
/// np.float64(1.0)
#[pyfunction]
fn skew_matrix<'py>(
    deg_x: &Bound<'py, PyAny>,
    deg_y: &Bound<'_, PyAny>,
    about: &Bound<'_, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let (x, y) = (real(deg_x, "deg_x")?, real(deg_y, "deg_y")?);
    let at = pair(about, "about")?;
    let m = guard("skew_matrix", || core::skew_matrix(x, y, at))?;
    matrix_array(deg_x.py(), &m)
}

/// Reports whether the map is a rotation, translation, uniform scale or mirror.
///
/// The linear part L is a similarity when L^T L is s^2 times the identity. Both checks are
/// judged against SIMILARITY_TOL times s^2, so rounding in a large map never rejects it and a
/// small non-uniform scale is never accepted.
///
/// >>> from e8s.geo.affine import is_similarity, rotation_matrix, scale_matrix
/// >>> is_similarity(scale_matrix(2, 2, (0, 0))), is_similarity(scale_matrix(2, 1, (0, 0)))
/// (True, False)
/// >>> is_similarity(scale_matrix(1e5, 1e5, (0, 0)) @ rotation_matrix(30, (0, 0)))
/// True
#[pyfunction]
fn is_similarity(matrix: &Bound<'_, PyAny>) -> PyResult<bool> {
    let m = matrix_of(matrix, 2, 2, false)?;
    guard("is_similarity", || core::is_similarity(&m))
}

/// Maps an (N, 2) array of points.
///
/// >>> import numpy as np
/// >>> from e8s.geo.affine import transform_points, translation_matrix
/// >>> transform_points(np.array([[0.0, 0.0]]), translation_matrix(1, 1)).tolist()
/// [[1.0, 1.0]]
#[pyfunction]
fn transform_points<'py>(
    points: &Bound<'py, PyAny>,
    matrix: &Bound<'_, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let m = matrix_of(matrix, 2, 3, false)?;
    let points = points_of(points)?;
    let out = empty_like_points(points.array.py(), &points.shape())?;
    {
        let source = points.array.try_readonly()?;
        let mut target = out.try_readwrite()?;
        let (coords, mapped) = (source.as_slice()?, target.as_slice_mut()?);
        guard(
            "transform_points",
            AssertUnwindSafe(|| core::map_points(coords, &m, mapped)),
        )?;
    }
    Ok(out.into_any())
}

/// Maps a facing through the linear part of the map.
///
/// >>> from e8s.geo.affine import rotation_matrix, transform_facing
/// >>> round(transform_facing(0.0, rotation_matrix(90, (0, 0))), 6)
/// 90.0
#[pyfunction]
fn transform_facing(theta: &Bound<'_, PyAny>, matrix: &Bound<'_, PyAny>) -> PyResult<f64> {
    let theta = real(theta, "theta")?;
    let m = matrix_of(matrix, 2, 2, false)?;
    guard("transform_facing", || core::transform_facing(theta, &m))
}

/// Returns the determinant of a matrix's linear part as `np.linalg.det` computes it.
///
/// >>> from e8s._core.geo import linear_det
/// >>> from e8s.geo.affine import scale_matrix
/// >>> linear_det(scale_matrix(2, 3, (0, 0)))
/// 6.0
#[pyfunction]
fn linear_det(matrix: &Bound<'_, PyAny>) -> PyResult<f64> {
    let m = matrix_of(matrix, 2, 2, false)?;
    guard("linear_det", || core::linear_det(&m))
}

/// Returns a similarity's scale factor, `sqrt(|det|)`, and whether it mirrors.
///
/// >>> from e8s._core.geo import similarity_parts
/// >>> from e8s.geo.affine import mirror_matrix
/// >>> similarity_parts(mirror_matrix((0, 0), (0, 1)))
/// (1.0, True)
#[pyfunction]
fn similarity_parts(matrix: &Bound<'_, PyAny>) -> PyResult<(f64, bool)> {
    let m = matrix_of(matrix, 2, 2, false)?;
    guard("similarity_parts", || parts(&m))
}

/// Returns an empty vector that holds `len` coordinates, reserved fallibly so a sequence too
/// long to copy raises MemoryError instead of aborting.
fn reserved(len: usize) -> PyResult<Vec<f64>> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(len)
        .map_err(|err| PyMemoryError::new_err(format!("cannot copy {len} coordinates: {err}")))?;
    Ok(values)
}

/// Maps a curve's defining points, given as pairs, to a tuple of `(x, y)` float pairs.
///
/// >>> from e8s._core.geo import map_ring
/// >>> from e8s.geo.affine import translation_matrix
/// >>> map_ring(((0, 0), (1, 2)), translation_matrix(1, 0))
/// ((1.0, 0.0), (2.0, 2.0))
#[pyfunction]
fn map_ring<'py>(
    points: &Bound<'py, PyAny>,
    matrix: &Bound<'_, PyAny>,
) -> PyResult<Bound<'py, PyTuple>> {
    let m = matrix_of(matrix, 2, 3, false)?;
    let wanted = points.len()?.saturating_mul(2);
    let mut coords = reserved(wanted)?;
    let mut mapped = reserved(wanted)?;
    for point in points.try_iter()? {
        coords.extend(pair(&point?, "points")?);
    }
    mapped.resize(coords.len(), 0.0);
    guard(
        "map_ring",
        AssertUnwindSafe(|| core::map_points(&coords, &m, &mut mapped)),
    )?;
    let (rows, _) = mapped.as_chunks::<2>();
    PyTuple::new(points.py(), rows.iter().map(|p| (p[0], p[1])))
}

/// Multiplies a matrix by a curve's own 3x3 transform, as `matrix @ transform`, returning the
/// rows as float triples.
///
/// >>> from e8s._core.geo import compose_rows
/// >>> from e8s.geo.affine import translation_matrix
/// >>> compose_rows(translation_matrix(1, 0), ((2, 0, 0), (0, 2, 0), (0, 0, 1)))[0]
/// (2.0, 0.0, 1.0)
#[pyfunction]
fn compose_rows<'py>(
    matrix: &Bound<'py, PyAny>,
    transform: &Bound<'_, PyAny>,
) -> PyResult<Bound<'py, PyTuple>> {
    let a = matrix_of(matrix, 3, 3, true)?;
    let b = matrix_of(transform, 3, 3, true)?;
    let product = guard("compose_rows", || compose(&a, &b))?;
    PyTuple::new(matrix.py(), product.iter().map(|r| (r[0], r[1], r[2])))
}

/// Maps the center and start point of an arc, circle or spiral through a similarity.
///
/// Returns the scale factor, whether the map mirrors, the mapped center, and the angle in
/// degrees from the mapped center to the mapped start.
///
/// >>> from e8s._core.geo import round_frame
/// >>> from e8s.geo.affine import translation_matrix
/// >>> round_frame(translation_matrix(1, 0), (0, 0), (0, 1))
/// (1.0, False, (1.0, 0.0), 90.0)
#[pyfunction]
fn round_frame(
    matrix: &Bound<'_, PyAny>,
    center: &Bound<'_, PyAny>,
    start: &Bound<'_, PyAny>,
) -> PyResult<(f64, bool, (f64, f64), f64)> {
    let m = matrix_of(matrix, 2, 3, false)?;
    let (center, start): (Point, Point) = (pair(center, "center")?, pair(start, "start")?);
    let (scale, flips, at, deg) = guard("round_frame", || frame(&m, center, start))?;
    Ok((scale, flips, (at[0], at[1]), deg))
}

/// Adds the affine functions and constants to `e8s._core.geo`.
///
/// # Errors
///
/// Returns the error of adding any of them.
pub fn add_all(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(translation_matrix, module)?)?;
    module.add_function(wrap_pyfunction!(rotation_matrix, module)?)?;
    module.add_function(wrap_pyfunction!(scale_matrix, module)?)?;
    module.add_function(wrap_pyfunction!(mirror_matrix, module)?)?;
    module.add_function(wrap_pyfunction!(skew_matrix, module)?)?;
    module.add_function(wrap_pyfunction!(is_similarity, module)?)?;
    module.add_function(wrap_pyfunction!(transform_points, module)?)?;
    module.add_function(wrap_pyfunction!(transform_facing, module)?)?;
    module.add_function(wrap_pyfunction!(linear_det, module)?)?;
    module.add_function(wrap_pyfunction!(similarity_parts, module)?)?;
    module.add_function(wrap_pyfunction!(map_ring, module)?)?;
    module.add_function(wrap_pyfunction!(compose_rows, module)?)?;
    module.add_function(wrap_pyfunction!(round_frame, module)?)?;
    module.add("SIMILARITY_TOL", SIMILARITY_TOL)?;
    module.add("FALLBACK_TOL", FALLBACK_TOL)?;
    Ok(())
}
