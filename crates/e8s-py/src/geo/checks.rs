//! checks --- binds the named-option lookup of the geo area, which fills `e8s._core.geo`
//!
//! Contains:
//!     pick(): looks up a named option, raising UnknownRefError with suggestions
//!     add_all(): adds pick to a module

use e8s_core::geo::checks::{Choice, unknown_option};
use pyo3::prelude::*;
use pyo3::types::PyString;

use crate::base::host::code_points_of;
use crate::errors::to_py_err;

fn choice(text: &Bound<'_, PyString>) -> PyResult<Choice> {
    Ok(Choice {
        repr: text.repr()?.to_string_lossy().into_owned(),
        code_points: code_points_of(text)?,
    })
}

/// Builds the error of a name that is not one of `options`, as `pick` words it; a name or an
/// option that is not text raises TypeError.
fn unknown(kind: &str, name: &Bound<'_, PyAny>, options: &Bound<'_, PyAny>) -> PyResult<PyErr> {
    let known = options
        .try_iter()?
        .map(|key| choice(key?.cast::<PyString>()?))
        .collect::<PyResult<Vec<_>>>()?;
    let text = name.cast::<PyString>()?;
    let shown = text.to_string_lossy().into_owned();
    let err = unknown_option(kind, &choice(text)?, shown, &known);
    Ok(to_py_err(name.py(), &err))
}

/// Looks up a named option; an unknown name raises UnknownRefError with close matches.
///
/// >>> from e8s.geo.checks import pick
/// >>> pick("axis", "x", {"x": 0, "y": 1})
/// 0
#[pyfunction]
fn pick<'py>(
    kind: &str,
    name: &Bound<'py, PyAny>,
    options: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    if options.contains(name)? {
        return options.get_item(name);
    }
    Err(unknown(kind, name, options)?)
}

/// Adds `pick` to the `e8s._core.geo` module.
///
/// # Errors
///
/// Returns the error of adding it.
pub fn add_all(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(pick, module)?)
}
