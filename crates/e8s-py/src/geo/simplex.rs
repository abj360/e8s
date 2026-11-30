//! simplex --- binds the built-in single-stroke simplex font into `e8s._core.geo`
//!
//! Contains:
//!     glyph_strokes(): returns the strokes of one simplex character on the unit grid
//!     add_all(): adds the function, the read-only glyph tables and the grid to a module

use e8s_core::geo::text::{self, ADVANCE, GLYPH_HEIGHT, GLYPH_WIDTH, Stroke};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyInt, PyString, PyTuple};

use super::svg::text_of;
use crate::base::host::run;
use crate::errors::loaded;

/// Writes a grid number as the table wrote it: a whole number as an int.
fn grid_number<'py>(py: Python<'py>, value: f64) -> PyResult<Bound<'py, PyAny>> {
    if value.fract() == 0.0 {
        return py.get_type::<PyInt>().call1((value,));
    }
    Ok(value.into_pyobject(py)?.into_any())
}

fn glyph_tuple<'py>(py: Python<'py>, strokes: &[Stroke]) -> PyResult<Bound<'py, PyTuple>> {
    let built = strokes
        .iter()
        .map(|stroke| {
            let points = stroke
                .iter()
                .map(|p| PyTuple::new(py, [grid_number(py, p[0])?, grid_number(py, p[1])?]))
                .collect::<PyResult<Vec<_>>>()?;
            PyTuple::new(py, points)
        })
        .collect::<PyResult<Vec<_>>>()?;
    PyTuple::new(py, built)
}

/// Returns the strokes of one character on the 4 x 6 grid; letters are case-insensitive.
///
/// >>> from e8s.geo.text import glyph_strokes
/// >>> len(glyph_strokes("h", "simplex"))
/// 3
#[pyfunction]
fn glyph_strokes<'py>(
    char: &Bound<'py, PyString>,
    font: &Bound<'py, PyString>,
) -> PyResult<Bound<'py, PyTuple>> {
    let py = char.py();
    let (char, font) = (text_of(char)?, text_of(font)?);
    let strokes = run(py, "glyph_strokes", |host| {
        text::glyph_strokes(host, &char, &font)
    })?;
    glyph_tuple(py, &strokes)
}

fn read_only<'py>(py: Python<'py>, table: &Bound<'py, PyDict>) -> PyResult<Bound<'py, PyAny>> {
    loaded(py, "types")?
        .getattr("MappingProxyType")?
        .call1((table,))
}

/// Adds the simplex lookup, the read-only glyph tables and the grid to `e8s._core.geo`.
///
/// # Errors
///
/// Returns the error of adding any of them.
pub fn add_all(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(glyph_strokes, module)?)?;
    let py = module.py();
    let glyphs = PyDict::new(py);
    for (key, strokes) in text::simplex_glyphs() {
        glyphs.set_item(key, glyph_tuple(py, &strokes)?)?;
    }
    let simplex = read_only(py, &glyphs)?;
    let fonts = PyDict::new(py);
    fonts.set_item("simplex", &simplex)?;
    module.add("SIMPLEX", simplex)?;
    module.add("FONTS", read_only(py, &fonts)?)?;
    module.add("GLYPH_WIDTH", GLYPH_WIDTH)?;
    module.add("GLYPH_HEIGHT", GLYPH_HEIGHT)?;
    module.add("ADVANCE", ADVANCE)
}
