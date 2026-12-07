//! measure --- binds lengths, centroids, bounds, gaps, nearest neighbours, distance matrices,
//! curvature and the mirror-axis search of points
//!
//! Points are read as `np.asarray(obj, dtype=float64)` reads them, with x and y on the last
//! axis; a NaN coordinate raises SchemaError. Gaps and distances come back as float64 arrays.
//!
//! Contains:
//!     polyline_length(): returns the length of points read as an open polyline
//!     mean_point(): returns the mean of the points
//!     weighted_centroid(): returns the centroid of a polyline's pieces, weighted by length
//!     point_bounds(): returns the smallest and largest x and y of the points
//!     interval_gaps(): returns consecutive or nearest-neighbour gaps and their statistics
//!     distance_matrix(): returns every distance from the points of `a` to those of `b`
//!     mirror_gaps(): returns how far each point mirrored across x = axis_x lands from the
//!         nearest point
//!     curvature_range(): returns the smallest and largest discrete curvature of a polyline
//!     symmetry_search(): returns the symmetry error and the axes the bounded search evaluated
//!     add_all(): adds the functions above, the straight tolerance, the search's tolerance and
//!         evaluation cap, and the neighbour work caps to a module

use std::panic::AssertUnwindSafe;

use e8s_core::base::{CoreError, ErrorCode, ErrorKind};
use e8s_core::geo::fminbound::{MAX_EVALUATIONS, XATOL};
use e8s_core::geo::measure::{self, STRAIGHT_TOL};
use e8s_core::geo::neighbours::{
    MAX_NEIGHBOUR_STEPS, NEIGHBOUR_BASE_STEPS, NEIGHBOUR_QUERY_FACTOR, NEIGHBOUR_SHARE_DIVISOR,
};
use numpy::{PyArray1, PyArray2, PyArrayDyn, PyArrayMethods};
use pyo3::prelude::*;

use super::arrays::{empty_like_points, readonly_points, real, slice_of};
use crate::errors::{guard, to_py_err};

type Gaps<'py> = (Bound<'py, PyArray1<f64>>, f64, f64, f64, f64);

fn gaps_array(py: Python<'_>, gaps: Vec<f64>) -> Bound<'_, PyArray1<f64>> {
    PyArray1::from_vec(py, gaps)
}

/// Returns the length of points read as an open polyline: numpy's pairwise sum of the lengths
/// of the pieces between consecutive points.
///
/// >>> from e8s._core.geo import polyline_length
/// >>> polyline_length([(0, 0), (3, 4), (3, 5)])
/// 6.0
#[pyfunction]
fn polyline_length(points: &Bound<'_, PyAny>) -> PyResult<f64> {
    let read = readonly_points(points)?;
    let slice = slice_of(&read)?;
    guard("polyline_length", || Ok(measure::polyline_length(slice)))
}

/// Returns the mean of the points, a running sum of each column over the count.
///
/// >>> from e8s._core.geo import mean_point
/// >>> mean_point([(0, 0), (1, 0), (10, 0)])
/// (3.6666666666666665, 0.0)
#[pyfunction]
fn mean_point(points: &Bound<'_, PyAny>) -> PyResult<(f64, f64)> {
    let read = readonly_points(points)?;
    let slice = slice_of(&read)?;
    let [x, y] = guard("mean_point", || Ok(measure::mean_point(slice)))?;
    Ok((x, y))
}

/// Returns the centroid of a polyline's pieces: each midpoint weighted by its piece's length.
///
/// >>> from e8s._core.geo import weighted_centroid
/// >>> weighted_centroid([(0, 0), (4, 0), (4, 2)])
/// (2.6666666666666665, 0.3333333333333333)
#[pyfunction]
fn weighted_centroid(points: &Bound<'_, PyAny>) -> PyResult<(f64, f64)> {
    let read = readonly_points(points)?;
    let slice = slice_of(&read)?;
    let [x, y] = guard("weighted_centroid", || {
        Ok(measure::weighted_centroid(slice))
    })?;
    Ok((x, y))
}

/// Returns `(min_x, min_y, max_x, max_y)` of at least one point; -0.0 is below 0.0.
///
/// >>> from e8s._core.geo import point_bounds
/// >>> point_bounds([(1, 2), (-3, 5)])
/// (-3.0, 2.0, 1.0, 5.0)
#[pyfunction]
fn point_bounds(points: &Bound<'_, PyAny>) -> PyResult<(f64, f64, f64, f64)> {
    let read = readonly_points(points)?;
    let slice = slice_of(&read)?;
    let [a, b, c, d] = guard("point_bounds", || Ok(measure::bounds(slice)))?;
    Ok((a, b, c, d))
}

/// Returns the gaps between consecutive points when `ordered`, else from each point to its
/// nearest other point, with their mean, minimum, maximum and population standard deviation.
///
/// >>> from e8s._core.geo import interval_gaps
/// >>> gaps, mean, low, high, std = interval_gaps([(3, 0), (0, 0), (1, 0)], False)
/// >>> gaps.tolist(), mean, low, high
/// ([2.0, 1.0, 1.0], 1.3333333333333333, 1.0, 2.0)
#[pyfunction]
fn interval_gaps<'py>(points: &Bound<'py, PyAny>, ordered: bool) -> PyResult<Gaps<'py>> {
    let read = readonly_points(points)?;
    let slice = slice_of(&read)?;
    let (gaps, stats) = guard("interval_gaps", || {
        let gaps = if ordered {
            measure::segment_lengths(slice)?
        } else {
            measure::nearest_gaps(slice)?
        };
        let stats = measure::gap_stats(&gaps);
        Ok((gaps, stats))
    })?;
    let array = gaps_array(points.py(), gaps);
    Ok((array, stats.mean, stats.min, stats.max, stats.std))
}

/// Returns the (len(a), len(b)) matrix of distances from each point of `a` to each of `b`, as
/// `cdist` computes them: `sqrt(dx * dx + dy * dy)`.
///
/// >>> from e8s._core.geo import distance_matrix
/// >>> distance_matrix([(0, 0)], [(3, 4), (0, 1)]).tolist()
/// [[5.0, 1.0]]
#[pyfunction]
fn distance_matrix<'py>(
    a: &Bound<'py, PyAny>,
    b: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    let (read_a, read_b) = (readonly_points(a)?, readonly_points(b)?);
    let (from, to) = (slice_of(&read_a)?, slice_of(&read_b)?);
    let py = a.py();
    if from.len().checked_mul(to.len()).is_none() {
        let err = CoreError::out_of_memory(format!(
            "cannot allocate a {} by {} distance matrix",
            from.len(),
            to.len()
        ));
        return Err(to_py_err(py, &err));
    }
    let out = empty_like_points(py, &[from.len(), to.len()])?;
    {
        let mut target = out.try_readwrite()?;
        let slots = target.as_slice_mut()?;
        guard(
            "distance_matrix",
            AssertUnwindSafe(|| {
                measure::fill_distances(from, to, slots);
                Ok(())
            }),
        )?;
    }
    Ok(out)
}

/// Returns, per point, how far its mirror image across x = `axis_x` lands from the nearest
/// point; the points and the mirrored points must be finite.
///
/// >>> from e8s._core.geo import mirror_gaps
/// >>> mirror_gaps([(-1, 0), (1, 0), (2, 3)], 0.0).tolist()
/// [0.0, 0.0, 3.1622776601683795]
#[pyfunction]
fn mirror_gaps<'py>(
    points: &Bound<'py, PyAny>,
    axis_x: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let read = readonly_points(points)?;
    let slice = slice_of(&read)?;
    let axis = finite_axis(axis_x)?;
    let gaps = guard("mirror_gaps", || measure::mirror_gaps(slice, axis))?;
    Ok(gaps_array(points.py(), gaps))
}

fn finite_axis(axis_x: &Bound<'_, PyAny>) -> PyResult<f64> {
    let axis = real(axis_x, "axis_x")?;
    if axis.is_finite() {
        return Ok(axis);
    }
    let err = CoreError::new(
        ErrorKind::Schema,
        ErrorCode::Schema,
        format!("axis_x must be a finite number, got {axis:?}"),
        "pass the x of a vertical mirror line, such as 0.0",
    );
    Err(to_py_err(axis_x.py(), &err))
}

/// Returns the smallest and largest discrete curvature of points read as a polyline: the
/// turning angle at each interior point over the mean length of its two pieces, pieces no
/// longer than STRAIGHT_TOL dropped first; fewer than two pieces give (0.0, 0.0).
///
/// >>> from e8s._core.geo import curvature_range
/// >>> curvature_range([(0, 0), (1, 0), (2, 0)])
/// (0.0, 0.0)
#[pyfunction]
fn curvature_range(points: &Bound<'_, PyAny>) -> PyResult<(f64, f64)> {
    let read = readonly_points(points)?;
    let slice = slice_of(&read)?;
    guard("curvature_range", || measure::curvature_range(slice))
}

/// Returns the smallest largest mirror gap over the axis through the mean x, the axis midway
/// across and scipy's bounded search between the smallest and largest x, with each axis the
/// search evaluated and its largest gap, in order, as an (N, 2) array.
///
/// >>> from e8s._core.geo import symmetry_search
/// >>> error, evaluated = symmetry_search([(3, 0), (5, 1), (7, 0)])
/// >>> round(error, 6), evaluated.shape[1]
/// (0.0, 2)
#[pyfunction]
fn symmetry_search<'py>(points: &Bound<'py, PyAny>) -> PyResult<(f64, Bound<'py, PyArray2<f64>>)> {
    let read = readonly_points(points)?;
    let slice = slice_of(&read)?;
    let found = guard("symmetry_search", || measure::symmetry_search(slice))?;
    let rows = found.evaluated.len();
    let flat: Vec<f64> = found.evaluated.into_iter().flatten().collect();
    let evaluated = PyArray1::from_vec(points.py(), flat).reshape([rows, 2])?;
    Ok((found.error, evaluated))
}

/// Adds the measure functions, STRAIGHT_TOL, SEARCH_XATOL, MAX_SEARCH_EVALUATIONS and the
/// neighbour work caps.
///
/// # Errors
///
/// Returns the error Python raised while adding a name.
pub fn add_all(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(polyline_length, module)?)?;
    module.add_function(wrap_pyfunction!(mean_point, module)?)?;
    module.add_function(wrap_pyfunction!(weighted_centroid, module)?)?;
    module.add_function(wrap_pyfunction!(point_bounds, module)?)?;
    module.add_function(wrap_pyfunction!(interval_gaps, module)?)?;
    module.add_function(wrap_pyfunction!(distance_matrix, module)?)?;
    module.add_function(wrap_pyfunction!(mirror_gaps, module)?)?;
    module.add_function(wrap_pyfunction!(curvature_range, module)?)?;
    module.add_function(wrap_pyfunction!(symmetry_search, module)?)?;
    module.add("STRAIGHT_TOL", STRAIGHT_TOL)?;
    module.add("SEARCH_XATOL", XATOL)?;
    module.add("MAX_SEARCH_EVALUATIONS", MAX_EVALUATIONS)?;
    module.add("MAX_NEIGHBOUR_STEPS", MAX_NEIGHBOUR_STEPS)?;
    module.add("NEIGHBOUR_BASE_STEPS", NEIGHBOUR_BASE_STEPS)?;
    module.add("NEIGHBOUR_QUERY_FACTOR", NEIGHBOUR_QUERY_FACTOR)?;
    module.add("NEIGHBOUR_SHARE_DIVISOR", NEIGHBOUR_SHARE_DIVISOR)?;
    Ok(())
}
