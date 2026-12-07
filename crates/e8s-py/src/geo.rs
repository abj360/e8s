//! geo --- bindings of the geo area: curve evaluation, arc-length tables, flattening,
//! projection, SVG path data, text, affine maps, transforms, snapping, region checks, spacing,
//! scatter and measures, which fill `e8s._core.geo`
//!
//! Every function takes a curve model and evaluates the core curve converted from it, cached
//! per model instance, so a curve's tables are built once while the model lives.
//!
//! Contains:
//!     affine: binds affine matrices and mapping points, facings and curve frames
//!     arrays: reads points, matrices and numbers, and allocates outputs through numpy
//!     checks: binds the named-option lookup
//!     convert: reads a curve model's fields into a core curve, cached per model instance
//!     fonts: binds font stroke sampling and font stroke checks
//!     layout: binds text layout
//!     maps: binds the point maps of transforms and snapping
//!     measure: binds lengths, extents, gaps, nearest neighbours, distance matrices, curvature
//!         and the mirror-axis search
//!     regions: binds polygon validity, area and point location
//!     simplex: binds the built-in simplex font
//!     spacing: binds spacing along curves, area fills, blocks, rings and scatters
//!     svg: binds SVG path data parsing and piece evaluation
//!     curve_length(): returns a curve's arc length
//!     curve_point_at(): returns points at arc lengths, wrapping closed curves
//!     curve_tangent_at(): returns unit tangents at arc lengths
//!     curve_points(): returns points at arc lengths without wrapping or checks
//!     curve_breaks(): returns the arc lengths where a curve's pieces meet
//!     curve_chord_error(): returns the largest gap between a piece of a curve and its chord
//!     curve_project(): returns the arc length of the point closest to a target
//!     curve_to_polyline(): returns vertices within a chord tolerance, capped in count
//!     add_all(): adds every public function and constant of the geo area to a module

mod affine;
mod arrays;
mod checks;
mod convert;
mod fonts;
mod layout;
mod maps;
mod measure;
mod regions;
mod simplex;
mod spacing;
mod svg;

use e8s_core::geo::arc_length::TABLE_SAMPLES;
use e8s_core::geo::breaks::MAX_CURVE_BREAKS;
use e8s_core::geo::curve::{BREAK_MERGE_TOL_M, DERIVATIVE_STEP};
use e8s_core::geo::errors::MAX_CURVE_DEPTH;
use e8s_core::geo::flatten::{INITIAL_SPLITS, MAX_SUBDIVISION_DEPTH};
use e8s_core::geo::native::{
    KNOT_FLOOR, MAX_BEZIER_DEGREE, SPIRAL_SAMPLES_PER_TURN, SPLINE_SAMPLES_PER_SEGMENT,
    SVG_SAMPLES_PER_PIECE,
};
use e8s_core::geo::numeric::Point;
use e8s_core::geo::project::{GOLDEN, PROJECT_REFINE_STEPS, PROJECT_SAMPLES};
use numpy::ndarray::ArrayView1;
use numpy::{PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1};
use pyo3::prelude::*;

use crate::errors::guard;
use convert::curve_of;

/// Arc lengths read in place: a contiguous array as a slice, any other as a strided view, so
/// none is copied before the core reserves its output.
enum Values<'a> {
    Slice(&'a [f64]),
    View(ArrayView1<'a, f64>),
}

fn values<'a>(s: &'a PyReadonlyArray1<'_, f64>) -> Values<'a> {
    s.as_slice()
        .map_or_else(|_| Values::View(s.as_array()), Values::Slice)
}

/// Hands the core's points to numpy as an (N, 2) array without copying them.
fn point_array(py: Python<'_>, points: Vec<Point>) -> PyResult<Bound<'_, PyArray2<f64>>> {
    let rows = points.len();
    PyArray1::from_vec(py, points.into_flattened()).reshape([rows, 2])
}

/// Returns the arc length of a curve in meters.
///
/// >>> from e8s._core.geo import curve_length
/// >>> from e8s.geo.curves import Segment
/// >>> curve_length(Segment(a=(0, 0), b=(3, 4)))
/// 5.0
#[pyfunction]
fn curve_length(curve: &Bound<'_, PyAny>) -> PyResult<f64> {
    let curve = curve_of(curve)?;
    guard("curve_length", || curve.length())
}

/// Returns points at arc lengths as an (N, 2) array; open curves clamp each arc length to
/// [0, length], closed curves wrap it.
///
/// >>> import numpy as np
/// >>> from e8s._core.geo import curve_point_at
/// >>> from e8s.geo.curves import Segment
/// >>> curve_point_at(Segment(a=(0, 0), b=(4, 0)), np.array([1.0, 9.0])).tolist()
/// [[1.0, 0.0], [4.0, 0.0]]
#[pyfunction]
fn curve_point_at<'py>(
    curve: &Bound<'py, PyAny>,
    s: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let core = curve_of(curve)?;
    let s = values(&s);
    let points = guard("curve_point_at", || match &s {
        Values::Slice(slice) => core.point_at(slice.iter().copied()),
        Values::View(view) => core.point_at(view.iter().copied()),
    })?;
    point_array(curve.py(), points)
}

/// Returns unit tangents at arc lengths as an (N, 2) array, wrapped as `curve_point_at` wraps.
///
/// >>> import numpy as np
/// >>> from e8s._core.geo import curve_tangent_at
/// >>> from e8s.geo.curves import Segment
/// >>> curve_tangent_at(Segment(a=(0, 0), b=(0, 2)), np.array([1.0])).tolist()
/// [[0.0, 1.0]]
#[pyfunction]
fn curve_tangent_at<'py>(
    curve: &Bound<'py, PyAny>,
    s: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let core = curve_of(curve)?;
    let s = values(&s);
    let tangents = guard("curve_tangent_at", || match &s {
        Values::Slice(slice) => core.tangent_at(slice.iter().copied()),
        Values::View(view) => core.tangent_at(view.iter().copied()),
    })?;
    point_array(curve.py(), tangents)
}

/// Returns points at arc lengths as given, with no wrapping and no finiteness check.
///
/// >>> import numpy as np
/// >>> from e8s._core.geo import curve_points
/// >>> from e8s.geo.curves import Segment
/// >>> curve_points(Segment(a=(0, 0), b=(4, 0)), np.array([2.0])).tolist()
/// [[2.0, 0.0]]
#[pyfunction]
fn curve_points<'py>(
    curve: &Bound<'py, PyAny>,
    s: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let core = curve_of(curve)?;
    let s = values(&s);
    let points = guard("curve_points", || match &s {
        Values::Slice(slice) => core.points(slice.iter().copied()),
        Values::View(view) => core.points(view.iter().copied()),
    })?;
    point_array(curve.py(), points)
}

/// Returns the arc lengths where a curve's pieces meet, from 0 to its length.
///
/// >>> from e8s._core.geo import curve_breaks
/// >>> from e8s.geo.curves import Polyline
/// >>> curve_breaks(Polyline(points=((0, 0), (3, 0), (3, 4)))).tolist()
/// [0.0, 3.0, 7.0]
#[pyfunction]
fn curve_breaks<'py>(curve: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let core = curve_of(curve)?;
    let breaks = guard("curve_breaks", || core.breaks())?;
    Ok(PyArray1::from_vec(curve.py(), breaks))
}

/// Returns the largest distance, at a quarter, half and three quarters of the arc lengths
/// from `lo` to `hi`, between a curve and the chord joining its points at `lo` and `hi`.
///
/// >>> from e8s._core.geo import curve_chord_error
/// >>> from e8s.geo.curves import Segment
/// >>> curve_chord_error(Segment(a=(0, 0), b=(4, 0)), 0.0, 4.0)
/// 0.0
#[pyfunction]
fn curve_chord_error(curve: &Bound<'_, PyAny>, lo: f64, hi: f64) -> PyResult<f64> {
    let core = curve_of(curve)?;
    guard("curve_chord_error", || Ok(core.chord_error(lo, hi)))
}

/// Returns the arc length of the point on a curve closest to (`x`, `y`).
///
/// A dense scan finds the best sample, then golden-section search refines it.
///
/// >>> from e8s._core.geo import curve_project
/// >>> from e8s.geo.curves import Segment
/// >>> round(curve_project(Segment(a=(0, 0), b=(4, 0)), 1.5, 3.0), 6)
/// 1.5
#[pyfunction]
fn curve_project(curve: &Bound<'_, PyAny>, x: f64, y: f64) -> PyResult<f64> {
    let core = curve_of(curve)?;
    guard("curve_project", || core.project([x, y]))
}

/// Returns vertices from start to end whose chords stay within `tol` of a curve, refusing a
/// result over `cap` vertices.
///
/// >>> from e8s._core.geo import curve_to_polyline
/// >>> from e8s.geo.curves import Segment
/// >>> curve_to_polyline(Segment(a=(0, 0), b=(4, 0)), 0.01, 1000).shape
/// (9, 2)
#[pyfunction]
fn curve_to_polyline<'py>(
    curve: &Bound<'py, PyAny>,
    tol: f64,
    cap: i64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let core = curve_of(curve)?;
    let vertices = guard("curve_to_polyline", || core.to_polyline(tol, cap))?;
    point_array(curve.py(), vertices)
}

/// Adds every public function and constant of the geo area to the `e8s._core.geo` module.
///
/// # Errors
///
/// Returns the error of adding any of them.
pub fn add_all(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(curve_length, module)?)?;
    module.add_function(wrap_pyfunction!(curve_point_at, module)?)?;
    module.add_function(wrap_pyfunction!(curve_tangent_at, module)?)?;
    module.add_function(wrap_pyfunction!(curve_points, module)?)?;
    module.add_function(wrap_pyfunction!(curve_breaks, module)?)?;
    module.add_function(wrap_pyfunction!(curve_chord_error, module)?)?;
    module.add_function(wrap_pyfunction!(curve_project, module)?)?;
    module.add_function(wrap_pyfunction!(curve_to_polyline, module)?)?;
    let integers = [
        ("TABLE_SAMPLES", TABLE_SAMPLES),
        ("SPLINE_SAMPLES_PER_SEGMENT", SPLINE_SAMPLES_PER_SEGMENT),
        ("SPIRAL_SAMPLES_PER_TURN", SPIRAL_SAMPLES_PER_TURN),
        ("SVG_SAMPLES_PER_PIECE", SVG_SAMPLES_PER_PIECE),
        ("MAX_BEZIER_DEGREE", MAX_BEZIER_DEGREE),
    ];
    for (name, value) in integers {
        module.add(name, value)?;
    }
    module.add("INITIAL_SPLITS", INITIAL_SPLITS)?;
    module.add("MAX_SUBDIVISION_DEPTH", MAX_SUBDIVISION_DEPTH)?;
    module.add("MAX_CURVE_DEPTH", MAX_CURVE_DEPTH)?;
    module.add("MAX_CURVE_BREAKS", MAX_CURVE_BREAKS)?;
    module.add("PROJECT_SAMPLES", PROJECT_SAMPLES)?;
    module.add("PROJECT_REFINE_STEPS", PROJECT_REFINE_STEPS)?;
    module.add("GOLDEN", GOLDEN)?;
    module.add("DERIVATIVE_STEP", DERIVATIVE_STEP)?;
    module.add("KNOT_FLOOR", KNOT_FLOOR)?;
    module.add("BREAK_MERGE_TOL_M", BREAK_MERGE_TOL_M)?;
    svg::add_all(module)?;
    affine::add_all(module)?;
    maps::add_all(module)?;
    regions::add_all(module)?;
    checks::add_all(module)?;
    fonts::add_all(module)?;
    simplex::add_all(module)?;
    spacing::add_all(module)?;
    measure::add_all(module)?;
    layout::add_all(module)
}
