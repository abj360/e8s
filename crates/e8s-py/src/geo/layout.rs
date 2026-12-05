//! layout --- binds text layout, which maps placed glyphs' strokes onto the stage plane, into
//! `e8s._core.geo`
//!
//! Contains:
//!     lay_out_strokes(): maps placed glyphs' strokes onto the stage plane
//!     add_all(): adds the function and the layout caps to a module

use e8s_core::geo::text_layout::{
    self, LaidStroke, LayoutFrame, LayoutGlyph, MAX_LAYOUT_CHARS, MAX_LAYOUT_CURVE_PIECES,
    MAX_LAYOUT_EXTENT_M, MAX_LAYOUT_PIECES, Placed,
};
use pyo3::prelude::*;
use pyo3::types::{PyList, PyString, PyTuple};

use super::convert::items_of;
use super::fonts::stroke_texts;
use super::svg::text_of;
use crate::base::host::run;

/// One distinct glyph as Python passes it: character, font URI, scale and strokes.
type GlyphArguments<'py> = (
    Bound<'py, PyString>,
    Bound<'py, PyString>,
    f64,
    Bound<'py, PyAny>,
);
const GLYPHS_WHAT: &str = "glyphs";
const PLACED_WHAT: &str = "placed glyphs";
const ORIGINS_WHAT: &str = "line origins";

const STRAIGHT: u8 = 0;
const CURVED: u8 = 1;

fn stroke_record<'py>(py: Python<'py>, stroke: &LaidStroke) -> PyResult<Bound<'py, PyTuple>> {
    match stroke {
        LaidStroke::Straight { points, closed } => {
            let pairs: Vec<(f64, f64)> = points.iter().map(|p| (p[0], p[1])).collect();
            (STRAIGHT, PyTuple::new(py, pairs)?, *closed).into_pyobject(py)
        }
        LaidStroke::Curved {
            stroke,
            matrix,
            closed,
        } => {
            let rows: Vec<(f64, f64, f64)> = matrix.iter().map(|r| (r[0], r[1], r[2])).collect();
            (CURVED, *stroke, PyTuple::new(py, rows)?, *closed).into_pyobject(py)
        }
    }
}

/// Maps placed glyphs' strokes onto the stage plane: parses each distinct glyph once, refuses
/// text over `MAX_LAYOUT_PIECES` or `MAX_LAYOUT_CURVE_PIECES` before building a stroke, and
/// refuses a stroke reaching past `MAX_LAYOUT_EXTENT_M` from the origin.
///
/// `glyphs` holds `(char, font URI, scale, strokes)` per distinct glyph, `placed` holds
/// `(glyph index, line, x)` per character and `origins` each line's origin. Each placed glyph
/// gets its strokes: `(0, vertices, closed)` when straight, `(1, stroke index, matrix, closed)`
/// when curved.
///
/// >>> from e8s._core.geo import lay_out_strokes
/// >>> lay_out_strokes([("I", "f", 2.0, ["M0 0 L0 1"])], [(0, 0, 0.0)], [(0.0, 0.0)],
/// ...                 (1.0, 0.0), 0.0, height=2.0, letter_spacing=0.0, line_spacing=1.2)
/// [[(0, ((1.0, 0.0), (1.0, 2.0)), False)]]
#[pyfunction]
#[pyo3(signature = (
    glyphs, placed, origins, at, rotation, *, height, letter_spacing, line_spacing
))]
#[expect(
    clippy::too_many_arguments,
    reason = "keyword arguments of one Python call"
)]
fn lay_out_strokes<'py>(
    py: Python<'py>,
    glyphs: &Bound<'py, PyAny>,
    placed: &Bound<'py, PyAny>,
    origins: &Bound<'py, PyAny>,
    at: (f64, f64),
    rotation: f64,
    height: f64,
    letter_spacing: f64,
    line_spacing: f64,
) -> PyResult<Bound<'py, PyList>> {
    let glyphs = items_of(glyphs, GLYPHS_WHAT, |glyph| {
        let (char, font, scale, strokes): GlyphArguments<'py> = glyph.extract()?;
        Ok(LayoutGlyph {
            char: text_of(&char)?,
            font: text_of(&font)?,
            scale,
            strokes: stroke_texts(&strokes)?,
        })
    })?;
    let placed = items_of(placed, PLACED_WHAT, |item| item.extract::<Placed>())?;
    let origins = items_of(origins, ORIGINS_WHAT, |item| {
        let (x, y): (f64, f64) = item.extract()?;
        Ok([x, y])
    })?;
    let frame = LayoutFrame {
        at: [at.0, at.1],
        rotation,
        origins,
        height,
        letter_spacing,
        line_spacing,
    };
    let laid = run(py, "lay_out_strokes", |host| {
        text_layout::lay_out_strokes(host, &glyphs, &placed, &frame)
    })?;
    let records = PyList::empty(py);
    for strokes in &laid {
        let built = strokes
            .iter()
            .map(|stroke| stroke_record(py, stroke))
            .collect::<PyResult<Vec<_>>>()?;
        records.append(PyList::new(py, built)?)?;
    }
    Ok(records)
}

/// Adds text layout and its caps to `e8s._core.geo`.
///
/// # Errors
///
/// Returns the error of adding any of them.
pub fn add_all(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(lay_out_strokes, module)?)?;
    module.add("MAX_LAYOUT_CHARS", MAX_LAYOUT_CHARS)?;
    module.add("MAX_LAYOUT_PIECES", MAX_LAYOUT_PIECES)?;
    module.add("MAX_LAYOUT_CURVE_PIECES", MAX_LAYOUT_CURVE_PIECES)?;
    module.add("MAX_LAYOUT_EXTENT_M", MAX_LAYOUT_EXTENT_M)
}
