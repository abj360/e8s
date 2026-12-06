//! regions --- binds polygon validity, area and point location
//!
//! A ring is read from a numpy array of points, as `np.asarray(obj, dtype=float64)` reads it
//! and without a copy when it is already C-contiguous float64, or from a sequence of (x, y)
//! pairs such as a Region's tuples, without numpy. NaN raises SchemaError.
//!
//! Contains:
//!     polygon_defect(): returns the first rule a polygon breaks, or None when it is valid
//!     polygon_area(): returns a polygon's area: its shell's less its holes'
//!     ring_signed_area(): returns a ring's area, positive when it runs counter-clockwise
//!     locate_points(): tells where each point lies against a polygon
//!     add_all(): adds the region functions and their cap to `e8s._core.geo`

use std::panic::AssertUnwindSafe;

use e8s_core::base::CoreResult;
use e8s_core::geo::alloc::{push, vec_for};
use e8s_core::geo::budget::MAX_VALIDITY_STEPS;
use e8s_core::geo::errors::reject_nan;
use e8s_core::geo::locate;
use e8s_core::geo::numeric::Point;
use e8s_core::geo::rings::{self, Location};
use e8s_core::geo::validity;
use numpy::{PyArray1, PyArrayMethods, PyReadonlyArrayDyn, PyUntypedArray, PyUntypedArrayMethods};
use pyo3::prelude::*;

use super::arrays::{pair, points_of, schema_error};
use crate::base::host::repr_of;
use crate::errors::{guard, to_py_err};

const POINTS: &str = "points";
const RING_POINTS: &str = "ring points";
const HOLES: &str = "holes";

/// A ring's coordinates: a numpy array read in place, or pairs copied out of a sequence.
enum Coords<'py> {
    Array(PyReadonlyArrayDyn<'py, f64>),
    Pairs(Vec<Point>),
}

impl Coords<'_> {
    fn points(&self) -> PyResult<&[Point]> {
        match self {
            Self::Array(array) => Ok(array.as_slice()?.as_chunks::<2>().0),
            Self::Pairs(pairs) => Ok(pairs),
        }
    }
}

fn core_err<T>(py: Python<'_>, result: CoreResult<T>) -> PyResult<T> {
    result.map_err(|err| to_py_err(py, &err))
}

/// Reads a ring's coordinates from an (N, 2) array of points or a sequence of (x, y) pairs,
/// refusing any other shape or object with SchemaError.
fn ring_of<'py>(obj: &Bound<'py, PyAny>) -> PyResult<Coords<'py>> {
    let py = obj.py();
    let not_a_ring = |shown: String| {
        schema_error(
            py,
            format!("a ring must be an (N, 2) array or a sequence of (x, y) pairs, got {shown}"),
            "pass the ring's points as (x, y) pairs",
            shown,
        )
    };
    if let Ok(array) = obj.cast::<PyUntypedArray>() {
        if array.ndim() != 2 {
            return Err(not_a_ring(format!("shape {:?}", array.shape())));
        }
        return Ok(Coords::Array(points_of(obj)?.array.try_readonly()?));
    }
    let Ok(items) = obj.try_iter() else {
        return Err(not_a_ring(repr_of(obj)));
    };
    let mut ring = core_err(py, vec_for(obj.len().unwrap_or(0), RING_POINTS))?;
    for item in items {
        core_err(py, push(&mut ring, pair(&item?, POINTS)?, RING_POINTS))?;
    }
    Ok(Coords::Pairs(ring))
}

/// Refuses a NaN coordinate in any of `rings` with SchemaError.
fn reject_nans(py: Python<'_>, rings: &[&Coords<'_>]) -> PyResult<()> {
    for ring in rings {
        for value in ring.points()?.as_flattened() {
            core_err(py, reject_nan(POINTS, *value))?;
        }
    }
    Ok(())
}

/// Reads a polygon and refuses a NaN coordinate in it.
fn checked_polygon_of<'py>(
    exterior: &Bound<'py, PyAny>,
    holes: Option<&Bound<'py, PyAny>>,
) -> PyResult<(Coords<'py>, Vec<Coords<'py>>)> {
    let polygon = polygon_of(exterior, holes)?;
    reject_nans(exterior.py(), &[&polygon.0])?;
    for hole in &polygon.1 {
        reject_nans(exterior.py(), &[hole])?;
    }
    Ok(polygon)
}

/// Reads a polygon's shell and holes.
fn polygon_of<'py>(
    exterior: &Bound<'py, PyAny>,
    holes: Option<&Bound<'py, PyAny>>,
) -> PyResult<(Coords<'py>, Vec<Coords<'py>>)> {
    let shell = ring_of(exterior)?;
    let mut inner = Vec::new();
    if let Some(holes) = holes {
        for hole in holes.try_iter()? {
            let ring = ring_of(&hole?)?;
            core_err(holes.py(), push(&mut inner, ring, HOLES))?;
        }
    }
    Ok((shell, inner))
}

/// Runs `run` on a polygon's shell and holes as slices of points.
fn with_polygon<T>(
    py: Python<'_>,
    (shell, holes): &(Coords<'_>, Vec<Coords<'_>>),
    run: impl FnOnce(&[Point], &[&[Point]]) -> PyResult<T>,
) -> PyResult<T> {
    let mut slices = core_err(py, vec_for(holes.len(), HOLES))?;
    for hole in holes {
        slices.push(hole.points()?);
    }
    run(shell.points()?, &slices)
}

/// Returns the first rule a polygon breaks, named as `shapely.is_valid` and GEOS name it
/// ("Self-intersection", "Ring Self-intersection", "Too few points in geometry component",
/// "Hole lies outside shell", "Holes are nested", "Interior is disconnected" or
/// "Invalid Coordinate"), or None when it is valid; NaN raises SchemaError.
///
/// >>> from e8s._core.geo import polygon_defect
/// >>> polygon_defect([(0, 0), (2, 2), (2, 0), (0, 2)])
/// 'Self-intersection'
/// >>> polygon_defect([(0, 0), (2, 0), (2, 2), (0, 2)], [[(1, 1), (1.5, 1), (1, 1.5)]])
#[pyfunction]
#[pyo3(signature = (exterior, holes = None))]
fn polygon_defect(
    exterior: &Bound<'_, PyAny>,
    holes: Option<&Bound<'_, PyAny>>,
) -> PyResult<Option<&'static str>> {
    let polygon = polygon_of(exterior, holes)?;
    let defect = with_polygon(exterior.py(), &polygon, |shell, holes| {
        guard(
            "polygon_defect",
            AssertUnwindSafe(|| validity::polygon_defect(shell, holes)),
        )
    })?;
    Ok(defect.map(validity::Defect::reason))
}

/// Returns a polygon's area as Shapely's `area` computes it: its shell's less each hole's.
///
/// >>> from e8s._core.geo import polygon_area
/// >>> polygon_area([(0, 0), (4, 0), (4, 4), (0, 4)], [[(1, 1), (2, 1), (2, 2), (1, 2)]])
/// 15.0
#[pyfunction]
#[pyo3(signature = (exterior, holes = None))]
fn polygon_area(exterior: &Bound<'_, PyAny>, holes: Option<&Bound<'_, PyAny>>) -> PyResult<f64> {
    let polygon = checked_polygon_of(exterior, holes)?;
    with_polygon(exterior.py(), &polygon, |shell, holes| {
        Ok(rings::polygon_area(shell, holes))
    })
}

/// Returns a ring's area, positive when it runs counter-clockwise, negative when clockwise.
///
/// >>> from e8s._core.geo import ring_signed_area
/// >>> ring_signed_area([(0, 0), (0, 1), (2, 1), (2, 0)])
/// -2.0
#[pyfunction]
fn ring_signed_area(ring: &Bound<'_, PyAny>) -> PyResult<f64> {
    let coords = ring_of(ring)?;
    reject_nans(ring.py(), &[&coords])?;
    Ok(rings::ring_signed_area(coords.points()?))
}

/// Tells where each point lies against a polygon: 1 inside, 0 on an edge or a vertex of the
/// shell or a hole, -1 outside or inside a hole; `>= 0` is GEOS `covers`, `> 0` `contains`.
///
/// >>> from e8s._core.geo import locate_points
/// >>> square = [(0, 0), (4, 0), (4, 4), (0, 4)]
/// >>> locate_points(square, [], [(1, 1), (4, 2), (5, 5)]).tolist()
/// [1, 0, -1]
#[pyfunction]
fn locate_points<'py>(
    exterior: &Bound<'py, PyAny>,
    holes: &Bound<'py, PyAny>,
    points: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray1<i8>>> {
    let py = exterior.py();
    let polygon = checked_polygon_of(exterior, Some(holes))?;
    let targets = ring_of(points)?;
    reject_nans(py, &[&targets])?;
    let found = with_polygon(py, &polygon, |shell, holes| {
        let targets = targets.points()?;
        let located = guard(
            "locate_points",
            AssertUnwindSafe(|| locate::locate_points(targets, shell, holes)),
        )?;
        let mut found = core_err(py, vec_for(located.len(), POINTS))?;
        found.extend(located.into_iter().map(|at| match at {
            Location::Interior => 1_i8,
            Location::Boundary => 0,
            Location::Exterior => -1,
        }));
        Ok(found)
    })?;
    Ok(PyArray1::from_vec(py, found))
}

/// Adds the region functions and `MAX_VALIDITY_STEPS` to `e8s._core.geo`.
///
/// # Errors
///
/// Returns the error of adding any of them.
pub fn add_all(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(polygon_defect, module)?)?;
    module.add_function(wrap_pyfunction!(polygon_area, module)?)?;
    module.add_function(wrap_pyfunction!(ring_signed_area, module)?)?;
    module.add_function(wrap_pyfunction!(locate_points, module)?)?;
    module.add("MAX_VALIDITY_STEPS", MAX_VALIDITY_STEPS)
}
