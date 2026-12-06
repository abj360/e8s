//! fonts --- bindings of font stroke sampling and font stroke checks, which fill `e8s._core.geo`
//!
//! Contains:
//!     sample_stroke(): samples each subpath of one stroke into an array of points
//!     sample_subpaths(): samples parsed subpaths into arrays of points
//!     stroke_length(): measures the polyline length of sampled points
//!     check_font_strokes(): checks every stroke of every glyph of a font
//!     stroke_texts(): reads a list of stroke path data into texts reserved fallibly
//!     add_all(): adds the functions and constants above to a module

use e8s_core::geo::font_strokes::{self, SAMPLES_PER_PIECE};
use e8s_core::geo::fonts::{self, MAX_FONT_BYTES, MAX_GLYPH_PIECES, MAX_STROKE_PIECES};
use e8s_core::geo::svg::Subpath;
use numpy::{AllowTypeChange, PyArrayLike2};
use pyo3::prelude::*;
use pyo3::types::{PyList, PyString};

use super::convert::{items_of, svg_piece};
use super::svg::{parsed, point_array, text_of};
use crate::base::host::run;
use crate::errors::to_py_err;

const SUBPATHS_WHAT: &str = "subpaths";
const PIECES_WHAT: &str = "SVG pieces";
const GLYPHS_WHAT: &str = "glyphs";
const STROKES_WHAT: &str = "strokes";

/// Reads a list of stroke path data, each a str, into texts reserved fallibly.
pub(super) fn stroke_texts(strokes: &Bound<'_, PyAny>) -> PyResult<Vec<String>> {
    items_of(strokes, STROKES_WHAT, |stroke| {
        text_of(stroke.cast::<PyString>()?)
    })
}

fn sampled<'py>(py: Python<'py>, subpaths: &[Subpath]) -> PyResult<Bound<'py, PyList>> {
    let samples = font_strokes::sample_subpaths(subpaths).map_err(|err| to_py_err(py, &err))?;
    let arrays = samples
        .into_iter()
        .map(|points| point_array(py, points))
        .collect::<PyResult<Vec<_>>>()?;
    PyList::new(py, arrays)
}

/// Samples each subpath of one stroke into an array of points.
///
/// Args:
///     d: SVG path data of the stroke.
///
/// Returns:
///     subpaths: One (N, 2) array per subpath, N = 9 per drawn piece; empty for a bare move.
///
/// >>> from e8s.geo.font_strokes import sample_stroke
/// >>> [len(points) for points in sample_stroke("M0 0 L1 0 L1 1")]
/// [18]
#[pyfunction]
fn sample_stroke<'py>(d: &Bound<'py, PyString>) -> PyResult<Bound<'py, PyList>> {
    sampled(d.py(), &parsed(d)?)
}

/// Samples parsed subpaths into arrays of points, 9 per drawn piece.
///
/// Args:
///     subpaths: Subpaths as `parse_path` returns them.
///
/// Returns:
///     subpaths: One (N, 2) array per subpath; empty for a bare move.
///
/// >>> from e8s.geo.font_strokes import sample_subpaths
/// >>> from e8s.geo.svg import parse_path
/// >>> [len(points) for points in sample_subpaths(parse_path("M0 0 L1 0"))]
/// [9]
#[pyfunction]
fn sample_subpaths<'py>(subpaths: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyList>> {
    let core = items_of(subpaths, SUBPATHS_WHAT, |subpath| {
        let (x, y): (f64, f64) = subpath.getattr("start")?.extract()?;
        let pieces = items_of(&subpath.getattr("pieces")?, PIECES_WHAT, |piece| {
            svg_piece(&piece)
        })?;
        Ok(Subpath {
            start: [x, y],
            pieces,
            closed: subpath.getattr("closed")?.is_truthy()?,
        })
    })?;
    sampled(subpaths.py(), &core)
}

/// Measures the polyline length of sampled points.
///
/// Args:
///     points: An (N, 2) array in drawing order.
///
/// Returns:
///     length: Sum of the gaps between consecutive points; 0 for fewer than two points.
///
/// >>> from e8s.geo.font_strokes import sample_stroke, stroke_length
/// >>> stroke_length(sample_stroke("M0 0 L3 4")[0])
/// 5.0
#[pyfunction]
fn stroke_length(points: PyArrayLike2<'_, f64, AllowTypeChange>) -> f64 {
    let view = points.as_array();
    let cell = |row: usize, column: usize| view.get((row, column)).copied().unwrap_or(f64::NAN);
    font_strokes::stroke_length_by(view.nrows(), &|row| [cell(row, 0), cell(row, 1)])
}

/// Checks every stroke of every glyph of a font, glyph by glyph: each stroke parses as SVG
/// path data with at most `MAX_STROKE_PIECES` pieces, each glyph has at most
/// `MAX_GLYPH_PIECES`, and then each stroke is one subpath of finite positive length.
///
/// >>> from e8s._core.geo import check_font_strokes
/// >>> check_font_strokes("demo", [("I", ["M0 0 L0 6"])]) is None
/// True
#[pyfunction]
fn check_font_strokes(font: &Bound<'_, PyString>, glyphs: &Bound<'_, PyAny>) -> PyResult<()> {
    let name = text_of(font)?;
    let glyphs = items_of(glyphs, GLYPHS_WHAT, |glyph| {
        let (char, strokes): (Bound<'_, PyString>, Bound<'_, PyAny>) = glyph.extract()?;
        Ok((text_of(&char)?, stroke_texts(&strokes)?))
    })?;
    run(font.py(), "check_font_strokes", |host| {
        fonts::check_font_strokes(host, &name, &glyphs)
    })
}

/// Adds the stroke sampling and font check functions, and the font caps, to `e8s._core.geo`.
///
/// # Errors
///
/// Returns the error of adding any of them.
pub fn add_all(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(sample_stroke, module)?)?;
    module.add_function(wrap_pyfunction!(sample_subpaths, module)?)?;
    module.add_function(wrap_pyfunction!(stroke_length, module)?)?;
    module.add_function(wrap_pyfunction!(check_font_strokes, module)?)?;
    module.add("MAX_FONT_BYTES", MAX_FONT_BYTES)?;
    module.add("MAX_GLYPH_PIECES", MAX_GLYPH_PIECES)?;
    module.add("MAX_STROKE_PIECES", MAX_STROKE_PIECES)?;
    module.add("SAMPLES_PER_PIECE", SAMPLES_PER_PIECE)
}
