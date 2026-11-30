//! maps --- binds the point maps of transforms and snapping, which fill `e8s._core.geo`
//!
//! Every map reads points as `np.asarray(points, dtype=float64)` does and returns a new
//! float64 array of the same shape.
//!
//! Contains:
//!     push_radially(): moves points a distance along their rays from an anchor
//!     respace_points(): respaces ordered points a fixed interval apart along their polyline
//!     blend_points(): blends two equal-length point sets
//!     snap_to_grid(): snaps coordinates to multiples of a precision, reporting what moved
//!     align_points(): sets one coordinate of every point
//!     distribute_points(): evens points out along one coordinate, keeping their order
//!     add_all(): adds the functions and constants above to a module

use std::panic::AssertUnwindSafe;

use e8s_core::base::{ContextValue, CoreResult};
use e8s_core::geo::snapping::{
    self as snapping, AlignTarget, SNAP_EPS, SnapMode, align_points as align,
    distribute_points as distribute,
};
use e8s_core::geo::transform::{
    self as transform, Contraction, MOVE_TOL, RESPACE_SCRATCH_PER_POINT,
};
use numpy::{PyArrayDyn, PyArrayMethods};
use pyo3::prelude::*;
use pyo3::types::PyString;

use super::arrays::{
    Points, context_of, empty_like_points, pair, points_of, real, schema_error, scratch,
};
use super::checks::choose;
use crate::errors::guard;

const MODES: [&str; 3] = ["round", "floor", "ceil"];
const AXES: [&str; 3] = ["x", "y", "xy"];
const STATS: [&str; 3] = ["mean", "min", "max"];

/// Returns how many points an array of points holds: its size over its two coordinates.
fn point_count(points: &Points<'_>) -> usize {
    points.shape().iter().product::<usize>() / 2
}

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

fn axis_of(py: Python<'_>, axis: i64) -> PyResult<usize> {
    match axis {
        0 => Ok(0),
        1 => Ok(1),
        _ => Err(schema_error(
            py,
            format!("axis must be 0 (x) or 1 (y), got {axis}"),
            "pass 0 for x or 1 for y",
            axis.to_string(),
        )),
    }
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
    let count = point_count(&points);
    let py = points.array.py();
    let out = empty_like_points(py, &points.shape())?;
    let buffer = scratch::<f64>(
        py,
        RESPACE_SCRATCH_PER_POINT.saturating_mul(count),
        "float64",
    )?;
    {
        let source = points.array.try_readonly()?;
        let mut target = out.try_readwrite()?;
        let mut work = buffer.try_readwrite()?;
        let (coords, slots, temp) = (
            source.as_slice()?,
            target.as_slice_mut()?,
            work.as_slice_mut()?,
        );
        guard(
            "respace_points",
            AssertUnwindSafe(|| transform::respace_points(coords, interval, share, temp, slots)),
        )?;
    }
    Ok(out)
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

/// Snaps the coordinates `axes` names to multiples of `precision`, rounding half away from
/// zero, down or up; returns the snapped points, how many moved and the largest move.
///
/// >>> import numpy as np
/// >>> from e8s._core.geo import snap_to_grid
/// >>> points, moved, largest = snap_to_grid(np.array([[0.26, 1.0]]), 0.5, "round", "xy")
/// >>> points.tolist(), moved, round(largest, 2)
/// ([[0.5, 1.0]], 1, 0.24)
#[pyfunction]
fn snap_to_grid<'py>(
    points: &Bound<'py, PyAny>,
    precision: &Bound<'_, PyAny>,
    mode: &Bound<'_, PyAny>,
    axes: &Bound<'_, PyAny>,
) -> PyResult<(Bound<'py, PyArrayDyn<f64>>, u64, f64)> {
    let mode =
        [SnapMode::Round, SnapMode::Floor, SnapMode::Ceil][choose("snap mode", mode, &MODES)?];
    let columns = [[true, false], [false, true], [true, true]][choose("snap axes", axes, &AXES)?];
    let precision = real(precision, "precision")?;
    let points = points_of(points)?;
    let run = |coords: &[f64], out: &mut [f64]| {
        snapping::snap_to_grid(coords, precision, mode, columns, out)
    };
    let (snapped, shift) = mapped(&points, "snap_to_grid", run)?;
    Ok((snapped, shift.moved, shift.max_shift))
}

/// Sets coordinate `axis` (0 for x, 1 for y) of every point to a number, or to the points'
/// `"mean"`, `"min"` or `"max"`.
///
/// >>> import numpy as np
/// >>> from e8s._core.geo import align_points
/// >>> align_points(np.array([[0.0, 1.0], [2.0, 3.0]]), 1, "min").tolist()
/// [[0.0, 1.0], [2.0, 1.0]]
#[pyfunction]
fn align_points<'py>(
    points: &Bound<'py, PyAny>,
    axis: i64,
    value: &Bound<'_, PyAny>,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    let axis = axis_of(points.py(), axis)?;
    let target = if value.is_instance_of::<PyString>() {
        [AlignTarget::Mean, AlignTarget::Min, AlignTarget::Max]
            [choose("align value", value, &STATS)?]
    } else {
        AlignTarget::Value(real(value, "value")?)
    };
    let points = points_of(points)?;
    let run = |coords: &[f64], out: &mut [f64]| align(coords, axis, target, out);
    Ok(mapped(&points, "align_points", run)?.0)
}

/// Evens points out along coordinate `axis` (0 for x, 1 for y) from `start` to `end`, which
/// default to the current extremes, keeping their order on it; ties keep their input order.
///
/// >>> import numpy as np
/// >>> from e8s._core.geo import distribute_points
/// >>> pts = np.array([[4.0, 0.0], [0.0, 0.0], [1.0, 0.0]])
/// >>> distribute_points(pts, 0, None, None).tolist()
/// [[4.0, 0.0], [0.0, 0.0], [2.0, 0.0]]
#[pyfunction]
fn distribute_points<'py>(
    points: &Bound<'py, PyAny>,
    axis: i64,
    start: Option<&Bound<'_, PyAny>>,
    end: Option<&Bound<'_, PyAny>>,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    let axis = axis_of(points.py(), axis)?;
    let start = start.map(|v| real(v, "start")).transpose()?;
    let end = end.map(|v| real(v, "end")).transpose()?;
    let points = points_of(points)?;
    let py = points.array.py();
    let out = empty_like_points(py, &points.shape())?;
    let buffer = scratch::<usize>(py, point_count(&points), "uintp")?;
    {
        let source = points.array.try_readonly()?;
        let mut target = out.try_readwrite()?;
        let mut work = buffer.try_readwrite()?;
        let (coords, slots, order) = (
            source.as_slice()?,
            target.as_slice_mut()?,
            work.as_slice_mut()?,
        );
        guard(
            "distribute_points",
            AssertUnwindSafe(|| distribute(coords, axis, start, end, order, slots)),
        )?;
    }
    Ok(out)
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
    module.add_function(wrap_pyfunction!(snap_to_grid, module)?)?;
    module.add_function(wrap_pyfunction!(align_points, module)?)?;
    module.add_function(wrap_pyfunction!(distribute_points, module)?)?;
    module.add("MOVE_TOL", MOVE_TOL)?;
    module.add("SNAP_EPS", SNAP_EPS)
}
