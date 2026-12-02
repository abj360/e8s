//! svg --- bindings of SVG path data parsing and piece evaluation, which fill `e8s._core.geo`
//!
//! Contains:
//!     point_array(): hands points to numpy as an (N, 2) array without copying them
//!     chars_of(): reads a Python string's characters, a lone surrogate as one U+FFFD
//!     text_of(): reads a Python string as text, a lone surrogate as one U+FFFD
//!     texts_of(): reads Python strings as texts
//!     parsed(): parses path data after checking its length
//!     svg_subpaths(): parses path data into subpath records the svg module builds pieces from
//!     svg_piece_points(): returns a parsed piece's points at parameters 0..1
//!     add_all(): adds the functions and constants above to a module

use e8s_core::base::caps::{MAX_TEXT_CHARS, require_size};
use e8s_core::base::{CoreError, ErrorCode, ErrorKind};
use e8s_core::geo::alloc::collect;
use e8s_core::geo::native::SvgPiece;
use e8s_core::geo::numeric::Point;
use e8s_core::geo::svg::{Subpath, parse_path};
use e8s_core::geo::svg_arc::ARC_FIT_TOL;
use numpy::{AllowTypeChange, PyArray1, PyArray2, PyArrayLike1, PyArrayMethods};
use pyo3::prelude::*;
use pyo3::types::{PyList, PyString, PyTuple};

use super::convert::svg_piece;
use crate::base::host::{code_points_of, run};
use crate::errors::{guard, loaded, to_py_err};

const LINE: u8 = 0;
const QUAD: u8 = 1;
const CUBIC: u8 = 2;
const ARC: u8 = 3;

/// Hands points to numpy as an (N, 2) array without copying them.
pub(super) fn point_array(
    py: Python<'_>,
    points: Vec<Point>,
) -> PyResult<Bound<'_, PyArray2<f64>>> {
    let rows = points.len();
    PyArray1::from_vec(py, points.into_flattened()).reshape([rows, 2])
}

/// Reads a Python string's characters, a lone surrogate as one U+FFFD, so every position
/// still counts Python's characters.
pub(super) fn chars_of(text: &Bound<'_, PyString>) -> PyResult<Vec<char>> {
    Ok(code_points_of(text)?
        .into_iter()
        .map(|point| char::from_u32(point).unwrap_or(char::REPLACEMENT_CHARACTER))
        .collect())
}

pub(super) fn text_of(text: &Bound<'_, PyString>) -> PyResult<String> {
    Ok(chars_of(text)?.into_iter().collect())
}

pub(super) fn texts_of(texts: &[Bound<'_, PyString>]) -> PyResult<Vec<String>> {
    texts.iter().map(text_of).collect()
}

/// Reads path data after checking its length, so oversized data is never copied.
fn path_chars(d: &Bound<'_, PyString>) -> PyResult<Vec<char>> {
    let length = i64::try_from(d.len()?).unwrap_or(i64::MAX);
    guard("svg_subpaths", || {
        require_size(length, MAX_TEXT_CHARS, "SVG path data characters")
    })?;
    chars_of(d)
}

pub(super) fn parsed(d: &Bound<'_, PyString>) -> PyResult<Vec<Subpath>> {
    let chars = path_chars(d)?;
    run(d.py(), "svg_subpaths", |host| parse_path(host, &chars))
}

fn piece_record<'py>(py: Python<'py>, piece: &SvgPiece) -> PyResult<Bound<'py, PyTuple>> {
    let pair = |p: Point| (p[0], p[1]);
    match *piece {
        SvgPiece::Line { start, end } => (LINE, pair(start), pair(end)).into_pyobject(py),
        SvgPiece::Quad {
            start,
            control,
            end,
        } => (QUAD, pair(start), pair(control), pair(end)).into_pyobject(py),
        SvgPiece::Cubic { start, c1, c2, end } => {
            (CUBIC, pair(start), pair(c1), pair(c2), pair(end)).into_pyobject(py)
        }
        SvgPiece::Arc {
            start,
            end,
            center,
            rx,
            ry,
            phi_deg,
            theta1_deg,
            dtheta_deg,
        } => {
            let ends = (pair(start), pair(end), pair(center));
            (
                ARC, ends.0, ends.1, ends.2, rx, ry, phi_deg, theta1_deg, dtheta_deg,
            )
                .into_pyobject(py)
        }
    }
}

/// Parses SVG path data into one `(start, pieces, closed)` record per subpath; each piece is
/// `(kind, *fields)` with kind 0 line, 1 quadratic, 2 cubic, 3 arc, fields in the order of the
/// piece classes of `e8s.geo.svg`.
///
/// >>> from e8s._core.geo import svg_subpaths
/// >>> svg_subpaths("M0 0 L1 0")
/// [((0.0, 0.0), [(0, (0.0, 0.0), (1.0, 0.0))], False)]
#[pyfunction]
fn svg_subpaths<'py>(d: &Bound<'py, PyString>) -> PyResult<Bound<'py, PyList>> {
    let py = d.py();
    let records = PyList::empty(py);
    for subpath in parsed(d)? {
        let pieces = subpath
            .pieces
            .iter()
            .map(|piece| piece_record(py, piece))
            .collect::<PyResult<Vec<_>>>()?;
        let start = (subpath.start[0], subpath.start[1]);
        records.append((start, PyList::new(py, pieces)?, subpath.closed))?;
    }
    Ok(records)
}

/// The numpy dtype kinds of real numbers: bool, signed and unsigned integers, floats.
const REAL_KINDS: &str = "biuf";
const OBJECT_KIND: &str = "O";

fn not_real(u: &Bound<'_, PyAny>) -> PyErr {
    let type_name = u
        .get_type()
        .name()
        .map_or_else(|_| "?".to_owned(), |n| n.to_string());
    let err = CoreError::new(
        ErrorKind::Schema,
        ErrorCode::Schema,
        format!("piece parameters must be a 1-D array of real numbers, got {type_name}"),
        "pass u as a 1-D array or a sequence of numbers from 0 to 1",
    )
    .with_context("type", type_name);
    to_py_err(u.py(), &err)
}

/// Tells whether every item of an object array is a real number (`numbers.Real`).
fn holds_only_reals(array: &Bound<'_, PyAny>) -> PyResult<bool> {
    let real = loaded(array.py(), "numbers")?.getattr("Real")?;
    for item in array.try_iter()? {
        if !item?.is_instance(&real)? {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Reads piece parameters as float64: a 1-D array of a real dtype (or of real Python numbers),
/// or a sequence of real numbers. Text, None, complex and other values are refused with
/// SchemaError; an error raised while numpy reads `u` comes through as it was raised.
fn parameters<'py>(u: &Bound<'py, PyAny>) -> PyResult<PyArrayLike1<'py, f64, AllowTypeChange>> {
    let array = loaded(u.py(), "numpy")?.call_method1("asarray", (u,))?;
    let ndim: usize = array.getattr("ndim")?.extract()?;
    let kind: String = array.getattr("dtype")?.getattr("kind")?.extract()?;
    let is_real = REAL_KINDS.contains(kind.as_str())
        || (kind == OBJECT_KIND && ndim == 1 && holds_only_reals(&array)?);
    if ndim != 1 || kind.len() != 1 || !is_real {
        return Err(not_real(u));
    }
    array.extract()
}

/// Returns a parsed piece's points at parameters 0..1 as an (N, 2) float64 array; the
/// parameters are a 1-D array of any real dtype, or a sequence of numbers.
///
/// >>> import numpy as np
/// >>> from e8s._core.geo import svg_piece_points
/// >>> from e8s.geo.svg import LinePiece
/// >>> svg_piece_points(LinePiece((0.0, 0.0), (2.0, 0.0)), np.array([0.5])).tolist()
/// [[1.0, 0.0]]
#[pyfunction]
fn svg_piece_points<'py>(
    piece: &Bound<'py, PyAny>,
    u: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let core = svg_piece(piece)?;
    let u = parameters(u)?;
    let points = collect(
        u.as_array().iter().map(|t| core.evaluate(*t)),
        "piece points",
    )
    .map_err(|err| to_py_err(piece.py(), &err))?;
    point_array(piece.py(), points)
}

/// Adds the SVG parsing and piece functions, and the arc fit tolerance, to `e8s._core.geo`.
///
/// # Errors
///
/// Returns the error of adding any of them.
pub fn add_all(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(svg_subpaths, module)?)?;
    module.add_function(wrap_pyfunction!(svg_piece_points, module)?)?;
    module.add("ARC_FIT_TOL", ARC_FIT_TOL)
}
