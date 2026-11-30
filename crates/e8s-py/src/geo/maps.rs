//! maps --- binds the point maps of transforms, which fill `e8s._core.geo`
//!
//! Every map reads points as `np.asarray(points, dtype=float64)` does and returns a new
//! float64 array of the same shape.
//!
//! Contains:
//!     push_radially(): moves points a distance along their rays from an anchor
//!     respace_points(): respaces ordered points a fixed interval apart along their polyline
//!     blend_points(): blends two equal-length point sets
//!     add_all(): adds the functions and constants above to a module

use std::panic::AssertUnwindSafe;

use e8s_core::base::{ContextValue, CoreResult};
use e8s_core::geo::transform::{self as transform, Contraction, MOVE_TOL};
use numpy::{PyArrayDyn, PyArrayMethods};
use pyo3::prelude::*;

use super::arrays::{Points, context_of, empty_like_points, pair, points_of, real, schema_error};
use crate::errors::guard;

/// Runs a core map from the points' coordinates into a new array of the same shape.
fn mapped<'py, T>(
    points: &Points<'py>,
    name: &'static str,
    run: impl FnOnce(&[f64], &mut [f64]) -> CoreResult<T>,
) -> PyResult<(Bound<'py, PyArrayDyn<f64>>, T)> {
    let out = empty_like_points(points.array.py(), &points.shape())?;
    let value = {
        let source = points.array.try_readonly()?;
        let mut target = out.try_readwrite()?;
        let (coords, slots) = (source.as_slice()?, target.as_slice_mut()?);
        guard(name, AssertUnwindSafe(|| run(coords, slots)))?
    };
    Ok((out, value))
}

/// Moves every point `d` meters away from `anchor` along its ray, toward it when `d` is
/// negative; points on the anchor stay, and contracting past the closest point raises.
///
/// >>> import numpy as np
/// >>> from e8s._core.geo import push_radially
/// >>> push_radially(np.array([[2.0, 0.0]]), (0.0, 0.0), 1.0).tolist()
/// [[3.0, 0.0]]
#[pyfunction]
fn push_radially<'py>(
    points: &Bound<'py, PyAny>,
    anchor: &Bound<'_, PyAny>,
    d: &Bound<'_, PyAny>,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    let distance = real(d, "d")?;
    let anchor = pair(anchor, "about")?;
    let contraction = if distance < 0.0 {
        let amount = d.neg()?;
        Contraction {
            shown: amount.str()?.to_string_lossy().into_owned(),
            context: context_of(&amount)?,
        }
    } else {
        Contraction {
            shown: String::new(),
            context: ContextValue::Float(0.0),
        }
    };
    let points = points_of(points)?;
    let run = |coords: &[f64], out: &mut [f64]| {
        transform::push_radially(coords, anchor, distance, &contraction, out)
    };
    Ok(mapped(&points, "push_radially", run)?.0)
}

/// Respaces two or more ordered points `interval` apart along the polyline through them;
/// `share` is 0 to keep the start fixed, 0.5 the arc-length middle, 1 the end.
///
/// >>> import numpy as np
/// >>> from e8s._core.geo import respace_points
/// >>> respace_points(np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]]), 2.0, 0.5).tolist()
/// [[-1.0, 0.0], [1.0, 0.0], [3.0, 0.0]]
#[pyfunction]
fn respace_points<'py>(
    points: &Bound<'py, PyAny>,
    interval: &Bound<'_, PyAny>,
    share: f64,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    let interval = real(interval, "interval")?;
    let points = points_of(points)?;
    let run =
        |coords: &[f64], out: &mut [f64]| transform::respace_points(coords, interval, share, out);
    Ok(mapped(&points, "respace_points", run)?.0)
}

/// Blends two equal-length point sets: `u = 0` gives `a`, `u = 1` gives `b`.
///
/// >>> import numpy as np
/// >>> from e8s._core.geo import blend_points
/// >>> blend_points(np.array([[0.0, 0.0]]), np.array([[4.0, 2.0]]), 0.5).tolist()
/// [[2.0, 1.0]]
#[pyfunction]
fn blend_points<'py>(
    a: &Bound<'py, PyAny>,
    b: &Bound<'_, PyAny>,
    u: &Bound<'_, PyAny>,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    let u = real(u, "u")?;
    let (start, stop) = (points_of(a)?, points_of(b)?);
    if start.shape() != stop.shape() {
        return Err(schema_error(
            a.py(),
            format!(
                "point sets differ in shape: {:?} and {:?}",
                start.shape(),
                stop.shape()
            ),
            "pass point sets of equal shape",
            format!("{:?}", stop.shape()),
        ));
    }
    let other = stop.array.try_readonly()?;
    let other = other.as_slice()?;
    let run = |coords: &[f64], out: &mut [f64]| transform::blend_points(coords, other, u, out);
    Ok(mapped(&start, "blend_points", run)?.0)
}

/// Adds the point maps and their constants to `e8s._core.geo`.
///
/// # Errors
///
/// Returns the error of adding any of them.
pub fn add_all(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(push_radially, module)?)?;
    module.add_function(wrap_pyfunction!(respace_points, module)?)?;
    module.add_function(wrap_pyfunction!(blend_points, module)?)?;
    module.add("MOVE_TOL", MOVE_TOL)
}
