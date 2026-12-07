//! sheet --- bindings of the sheet area: the bounds tests and the similarity fit, which fill
//! `e8s._core.sheet`
//!
//! A sheet's outline is read once per Sheet model and its walkable area once per Region model,
//! cached while the model lives. A point is read as a pair of real numbers; NaN, text, more or
//! fewer than two numbers raise SchemaError. Landmark arrays are read as
//! `np.asarray(obj, dtype=float)` reads them.
//!
//! Contains:
//!     on_surface(): reports whether a point lies on the sheet, edge included
//!     walkable(): reports whether a point lies in the walkable area, holes excluded
//!     similarity_fit(): fits the least-squares similarity between matched points, refusing
//!         reflections and degenerate input
//!     _cache_stats(): returns the bounds cache's hits, misses and live entries
//!     add_all(): adds the sheet functions, constants and the private cache hook to a module

use std::collections::HashMap;
use std::sync::{Arc, LazyLock};

use e8s_core::base::{CoreError, CoreResult, ErrorCode, ErrorKind};
use e8s_core::geo::alloc::{push, vec_for};
use e8s_core::geo::numeric::Point;
use e8s_core::sheet::bounds::SheetArea;
use e8s_core::sheet::similarity::{self as core_fit, MIN_SHARED_LANDMARKS};
use e8s_core::sheet::similarity::{RANK_ONE_RATIO, SPREAD_TOL};
use numpy::{
    PyArray1, PyArrayDescrMethods, PyArrayDyn, PyArrayMethods, PyUntypedArray,
    PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyOverflowError, PyTypeError, PyValueError};
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyFloat, PyList, PyMapping, PyString, PyTuple};

use crate::base::host::repr_of;
use crate::cache::{CacheStats, PartCache};
use crate::errors::{guard, loaded, to_py_err};

const COORDINATES: usize = 2;
const POINT_FIELD: &str = "p";
const NUMPY: &str = "numpy";
const MASKED_MODULE: &str = "numpy.ma";
const MATRIX_SIDE: usize = 3;
/// numpy's dtype kinds for bool, signed and unsigned ints, and floats: what `float()` reads.
const REAL_KINDS: &[u8] = b"biuf";
const RING_POINTS: &str = "sheet ring points";
const HOLES: &str = "sheet holes";

static OUTLINES: LazyLock<PartCache<SheetArea>> = LazyLock::new(PartCache::new);
static REGIONS: LazyLock<PartCache<SheetArea>> = LazyLock::new(PartCache::new);

fn schema_error(py: Python<'_>, message: String, hint: &'static str, shown: String) -> PyErr {
    let err = CoreError::new(ErrorKind::Schema, ErrorCode::Schema, message, hint)
        .with_context("got", shown);
    to_py_err(py, &err)
}

fn core_err<T>(py: Python<'_>, result: CoreResult<T>) -> PyResult<T> {
    result.map_err(|err| to_py_err(py, &err))
}

fn type_name(obj: &Bound<'_, PyAny>) -> String {
    obj.get_type()
        .name()
        .map_or_else(|_| "?".to_owned(), |name| name.to_string())
}

/// Reads one real number as `float(obj)` reads it, 0-d arrays of bools, ints and floats
/// included; text, other arrays, masked entries and other objects raise SchemaError naming
/// `field`.
fn real(obj: &Bound<'_, PyAny>, field: &str) -> PyResult<f64> {
    if let Ok(float) = obj.cast::<PyFloat>() {
        return Ok(float.value());
    }
    let py = obj.py();
    let refused = || {
        schema_error(
            py,
            format!("{field} must be a real number, got {}", type_name(obj)),
            "pass an int or a float",
            repr_of(obj),
        )
    };
    if obj.is_instance_of::<PyString>() || obj.is_instance_of::<PyBytes>() {
        return Err(refused());
    }
    if let Ok(array) = obj.cast::<PyUntypedArray>()
        && (array.ndim() != 0
            || !REAL_KINDS.contains(&array.dtype().kind())
            || has_masked_entries(obj)?)
    {
        return Err(refused());
    }
    obj.extract::<f64>().map_err(|err| {
        let conversion = err.is_instance_of::<PyTypeError>(py)
            || err.is_instance_of::<PyValueError>(py)
            || err.is_instance_of::<PyOverflowError>(py);
        if conversion { refused() } else { err }
    })
}

/// Tells whether `obj` is a masked array with at least one masked entry.
fn has_masked_entries(obj: &Bound<'_, PyAny>) -> PyResult<bool> {
    let py = obj.py();
    if obj.cast::<PyUntypedArray>().is_err()
        || obj
            .get_type()
            .is(&loaded(py, NUMPY)?.getattr(intern!(py, "ndarray"))?)
    {
        return Ok(false);
    }
    let masked = loaded(py, MASKED_MODULE)?;
    if !obj.is_instance(&masked.getattr(intern!(py, "MaskedArray"))?)? {
        return Ok(false);
    }
    masked
        .call_method1(intern!(py, "getmaskarray"), (obj,))?
        .call_method0(intern!(py, "any"))?
        .is_truthy()
}

/// Reads a pair of real numbers from a tuple, a list, an array or any iterable of two numbers;
/// a mapping is refused, never read through its keys.
fn pair(obj: &Bound<'_, PyAny>, field: &str) -> PyResult<Point> {
    let not_pair = || {
        schema_error(
            obj.py(),
            format!("{field} must be a pair of numbers, got {}", repr_of(obj)),
            "pass a point as (x, y)",
            repr_of(obj),
        )
    };
    if let Ok(tuple) = obj.cast::<PyTuple>() {
        if tuple.len() != COORDINATES {
            return Err(not_pair());
        }
        return Ok([
            real(&tuple.get_item(0)?, field)?,
            real(&tuple.get_item(1)?, field)?,
        ]);
    }
    if obj.is_instance_of::<PyString>()
        || obj.is_instance_of::<PyBytes>()
        || obj.cast::<PyMapping>().is_ok()
        || has_masked_entries(obj)?
    {
        return Err(not_pair());
    }
    let Ok(items) = obj.try_iter() else {
        return Err(not_pair());
    };
    let mut values = Vec::with_capacity(COORDINATES + 1);
    for item in items.take(COORDINATES + 1) {
        values.push(real(&item?, field)?);
    }
    match values.as_slice() {
        [x, y] => Ok([*x, *y]),
        _ => Err(not_pair()),
    }
}

/// Reads a ring of a sheet model: a sequence of (x, y) pairs.
fn ring(obj: &Bound<'_, PyAny>, field: &str) -> PyResult<Vec<Point>> {
    let py = obj.py();
    let mut points = core_err(py, vec_for(obj.len().unwrap_or(0), RING_POINTS))?;
    for item in obj.try_iter()? {
        core_err(py, push(&mut points, pair(&item?, field)?, RING_POINTS))?;
    }
    Ok(points)
}

fn area(shell: Vec<Point>, holes: Vec<Vec<Point>>) -> PyResult<SheetArea> {
    guard("SheetArea::new", || SheetArea::new(shell, holes))
}

fn outline_of(sheet: &Bound<'_, PyAny>) -> PyResult<SheetArea> {
    let outline = sheet.getattr(intern!(sheet.py(), "outline"))?;
    area(ring(&outline, "outline")?, Vec::new())
}

fn region_of(region: &Bound<'_, PyAny>) -> PyResult<SheetArea> {
    let py = region.py();
    let shell = ring(&region.getattr(intern!(py, "exterior"))?, "exterior")?;
    let mut holes = Vec::new();
    for hole in region.getattr(intern!(py, "holes"))?.try_iter()? {
        core_err(py, push(&mut holes, ring(&hole?, "holes")?, HOLES))?;
    }
    area(shell, holes)
}

fn covers(name: &'static str, area: &Arc<SheetArea>, p: &Bound<'_, PyAny>) -> PyResult<bool> {
    let point = pair(p, POINT_FIELD)?;
    guard(name, || area.covers(point))
}

/// Reports whether `p` lies on the sheet outline or inside it.
///
/// >>> from e8s._core.sheet import on_surface
/// >>> from e8s.sheet.templates import blank_sheet
/// >>> on_surface(blank_sheet(10, 6), (5.0, 6.0)), on_surface(blank_sheet(10, 6), (0.0, -1.0))
/// (True, False)
#[pyfunction]
fn on_surface(sheet: &Bound<'_, PyAny>, p: &Bound<'_, PyAny>) -> PyResult<bool> {
    let area = OUTLINES.get_or_insert_with(sheet, outline_of)?;
    covers("on_surface", &area, p)
}

/// Reports whether `p` lies in the walkable area, holes excluded.
///
/// >>> from e8s._core.sheet import walkable
/// >>> from e8s.sheet.templates import blank_sheet
/// >>> walkable(blank_sheet(10, 6), (1.0, 1.0))
/// True
#[pyfunction]
fn walkable(sheet: &Bound<'_, PyAny>, p: &Bound<'_, PyAny>) -> PyResult<bool> {
    let region = sheet.getattr(intern!(sheet.py(), "walkable"))?;
    let area = REGIONS.get_or_insert_with(&region, region_of)?;
    covers("walkable", &area, p)
}

/// Reads landmarks as `np.asarray(obj, dtype=float)`; numpy's ValueError or TypeError becomes
/// BAD_SHAPE, with numpy's error as its cause.
fn landmarks<'py>(obj: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    if let Ok(array) = obj.cast::<PyArrayDyn<f64>>() {
        return Ok(array.clone());
    }
    let py = obj.py();
    let numpy = loaded(py, NUMPY)?;
    let float64 = numpy.getattr(intern!(py, "float64"))?;
    match numpy.call_method1(intern!(py, "asarray"), (obj, float64)) {
        Ok(array) => Ok(array.cast_into::<PyArrayDyn<f64>>()?),
        Err(cause)
            if cause.is_instance_of::<PyValueError>(py)
                || cause.is_instance_of::<PyTypeError>(py) =>
        {
            let err = CoreError::new(
                ErrorKind::Geometry,
                ErrorCode::BadShape,
                "similarity fit needs two numeric (N, 2) arrays",
                "pass matched (N, 2) arrays of numbers with the same N",
            );
            let raised = to_py_err(py, &err);
            raised.set_cause(py, Some(cause));
            Err(raised)
        }
        Err(other) => Err(other),
    }
}

/// Refuses arrays that are not (N, 2) or differ in shape, naming both shapes in the context.
fn check_shapes(
    src: &Bound<'_, PyArrayDyn<f64>>,
    dst: &Bound<'_, PyArrayDyn<f64>>,
) -> PyResult<()> {
    let (from, to) = (src.shape(), dst.shape());
    if from.len() == 2 && from.get(1) == Some(&COORDINATES) && from == to {
        return Ok(());
    }
    let py = src.py();
    let err = CoreError::new(
        ErrorKind::Geometry,
        ErrorCode::BadShape,
        "similarity fit needs two (N, 2) arrays of the same shape",
        "pass matched (N, 2) point arrays with the same N",
    );
    let raised = to_py_err(py, &err);
    let context = raised.value(py).getattr(intern!(py, "context"))?;
    let context = context.cast::<PyDict>()?;
    context.set_item("src_shape", PyList::new(py, from)?)?;
    context.set_item("dst_shape", PyList::new(py, to)?)?;
    Err(raised)
}

/// Returns a C-contiguous copy of an array, or the array itself when it already is one.
fn contiguous<'py>(array: Bound<'py, PyArrayDyn<f64>>) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    if array.is_c_contiguous() {
        return Ok(array);
    }
    let py = array.py();
    let copy = loaded(py, NUMPY)?.call_method1(intern!(py, "ascontiguousarray"), (&array,))?;
    Ok(copy.cast_into::<PyArrayDyn<f64>>()?)
}

/// Fits the rotation, uniform scale and translation that best maps `src` onto `dst`.
///
/// Least squares over matched rows, without reflection (Umeyama 1991). Raises GeometryError
/// for a bad shape, fewer than two rows, non-finite values, coincident points on either side,
/// or a mirrored landmark set. Collinear landmarks have no handedness and still fit.
///
/// Args:
///     src: (N, 2) points on the old sheet, N >= 2.
///     dst: (N, 2) matching points on the new sheet.
///
/// Returns:
///     matrix: 3x3 affine map.
///
/// >>> import numpy as np
/// >>> from e8s._core.sheet import similarity_fit
/// >>> fit = similarity_fit(np.array([[0.0, 0], [1, 0]]), np.array([[0.0, 1], [2, 1]]))
/// >>> fit.round(6).tolist()
/// [[2.0, 0.0, 0.0], [0.0, 2.0, 1.0], [0.0, 0.0, 1.0]]
#[pyfunction]
fn similarity_fit<'py>(
    src: &Bound<'py, PyAny>,
    dst: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let py = src.py();
    let (src, dst) = (landmarks(src)?, landmarks(dst)?);
    check_shapes(&src, &dst)?;
    let (src, dst) = (contiguous(src)?, contiguous(dst)?);
    let (src, dst) = (src.try_readonly()?, dst.try_readonly()?);
    let (from, to) = (
        src.as_slice()?.as_chunks::<2>().0,
        dst.as_slice()?.as_chunks::<2>().0,
    );
    let matrix = guard("similarity_fit", || core_fit::similarity_fit(from, to))?;
    let flat: Vec<f64> = matrix.iter().flatten().copied().collect();
    Ok(PyArray1::from_vec(py, flat)
        .reshape([MATRIX_SIDE, MATRIX_SIDE])?
        .into_any())
}

/// Returns the bounds cache's `hits`, `misses` and live `entries`, outlines and regions
/// together.
#[pyfunction(name = "_cache_stats")]
fn cache_stats() -> HashMap<&'static str, usize> {
    let (outlines, regions): (CacheStats, CacheStats) = (OUTLINES.stats(), REGIONS.stats());
    HashMap::from([
        ("hits", outlines.hits + regions.hits),
        ("misses", outlines.misses + regions.misses),
        ("entries", outlines.entries + regions.entries),
    ])
}

/// Adds the bounds tests, the similarity fit, its constants and the private hook
/// `_cache_stats` to the `e8s._core.sheet` module.
///
/// # Errors
///
/// Returns the error of adding any of them.
pub fn add_all(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(on_surface, module)?)?;
    module.add_function(wrap_pyfunction!(walkable, module)?)?;
    module.add_function(wrap_pyfunction!(similarity_fit, module)?)?;
    crate::add_hook(module, wrap_pyfunction!(cache_stats, module)?.as_any())?;
    module.add("MIN_SHARED_LANDMARKS", MIN_SHARED_LANDMARKS)?;
    module.add("SPREAD_TOL", SPREAD_TOL)?;
    module.add("RANK_ONE_RATIO", RANK_ONE_RATIO)
}
