//! arrays --- reads points, matrices and numbers for the transform bindings, and allocates
//! their outputs through numpy
//!
//! Points and matrices are read as `np.asarray(obj, dtype=float64)` reads them, so every type
//! v0.4.0 accepted converts the same way. Outputs come from `np.empty`, so an array too large
//! to allocate raises MemoryError instead of aborting.
//!
//! Contains:
//!     Points: a C-contiguous float64 array whose last axis holds x and y
//!     points_of(): reads an array-like of points
//!     readonly_points(): reads an array-like of points read-only, refusing a NaN coordinate
//!     slice_of(): returns the points of such an array as (x, y) pairs
//!     empty_like_points(): allocates an output of the same shape as some points
//!     scratch(): allocates a 1-D scratch buffer through numpy
//!     matrix_of(): reads the rows a map uses from a 2-D matrix-like
//!     matrix_array(): builds a 3x3 float64 array from a core matrix
//!     real(): reads one real number, or an array of one, refusing text and other objects
//!     pair(): reads a pair of real numbers, such as an anchor point
//!     context_of(): returns the error-context value of a Python number
//!     schema_error(): builds a SchemaError for a refused binding input

use e8s_core::base::{ContextValue, CoreError, ErrorCode, ErrorKind};
use e8s_core::geo::affine::{Matrix, matrix_shape_error};
use e8s_core::geo::errors::reject_nan;
use e8s_core::geo::numeric::Point;
use numpy::{
    Element, PyArray1, PyArrayDyn, PyArrayMethods, PyReadonlyArrayDyn, PyUntypedArray,
    PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyOverflowError, PyTypeError, PyValueError};
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes, PyFloat, PyInt, PyString, PyTuple};

use crate::base::host::repr_of;
use crate::errors::{loaded, to_py_err};

const COORDINATES: usize = 2;
const IDENTITY: Matrix = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

/// A C-contiguous float64 array whose last axis holds x and y.
pub struct Points<'py> {
    /// The array, read without a copy when it was already C-contiguous float64.
    pub array: Bound<'py, PyArrayDyn<f64>>,
}

impl Points<'_> {
    /// Returns the array's shape.
    pub fn shape(&self) -> Vec<usize> {
        self.array.shape().to_vec()
    }
}

/// Builds a SchemaError for a refused binding input.
pub fn schema_error(py: Python<'_>, message: String, hint: &'static str, shown: String) -> PyErr {
    let err = CoreError::new(ErrorKind::Schema, ErrorCode::Schema, message, hint)
        .with_context("got", shown);
    to_py_err(py, &err)
}

fn type_name(obj: &Bound<'_, PyAny>) -> String {
    obj.get_type()
        .name()
        .map_or_else(|_| "?".to_owned(), |name| name.to_string())
}

fn shape_text(shape: &[usize]) -> String {
    match shape {
        [one] => format!("({one},)"),
        _ => format!(
            "({})",
            shape
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

/// Refuses a masked number, as NaN is refused: a masked value is marked invalid, and reading
/// the value under the mask would fail open. Points and matrices are read as their data, as
/// v0.4.0's np.asarray read them.
fn require_unmasked(obj: &Bound<'_, PyAny>, field: &str) -> PyResult<()> {
    let py = obj.py();
    let numpy = loaded(py, "numpy")?;
    if obj.get_type().is(&numpy.getattr(intern!(py, "ndarray"))?)
        || obj.cast::<PyUntypedArray>().is_err()
    {
        return Ok(());
    }
    let masked = loaded(py, "numpy.ma")?;
    if !obj.is_instance(&masked.getattr(intern!(py, "MaskedArray"))?)? {
        return Ok(());
    }
    let mask = masked.call_method1(intern!(py, "getmaskarray"), (obj,))?;
    if !mask.call_method0(intern!(py, "any"))?.is_truthy()? {
        return Ok(());
    }
    Err(schema_error(
        py,
        format!("{field} is masked"),
        "pass the number itself, or fill the mask first, e.g. with np.ma.filled",
        repr_of(obj),
    ))
}

fn float_array<'py>(obj: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    if let Ok(array) = obj.cast::<PyArrayDyn<f64>>() {
        return Ok(array.clone());
    }
    let py = obj.py();
    let numpy = loaded(py, "numpy")?;
    let float64 = numpy.getattr(intern!(py, "float64"))?;
    Ok(numpy
        .call_method1(intern!(py, "asarray"), (obj, float64))?
        .cast_into::<PyArrayDyn<f64>>()?)
}

/// Reads an array-like of points as `np.asarray(obj, dtype=float64)` does; its last axis must
/// hold x and y. A masked array is read as its data, as np.asarray reads it.
///
/// # Errors
///
/// Returns a SchemaError for any other shape, and numpy's error for an object it cannot read.
pub fn points_of<'py>(obj: &Bound<'py, PyAny>) -> PyResult<Points<'py>> {
    let py = obj.py();
    let array = float_array(obj)?;
    if array.shape().last() != Some(&COORDINATES) {
        return Err(schema_error(
            py,
            format!(
                "points must be an array whose last axis holds x and y, got shape {}",
                shape_text(array.shape())
            ),
            "pass an (N, 2) array of points",
            shape_text(array.shape()),
        ));
    }
    if array.is_c_contiguous() {
        return Ok(Points { array });
    }
    let copy = loaded(py, "numpy")?.call_method1(intern!(py, "ascontiguousarray"), (&array,))?;
    Ok(Points {
        array: copy.cast_into::<PyArrayDyn<f64>>()?,
    })
}

/// Reads points as `np.asarray(obj, dtype=float64)` does, refusing a NaN coordinate.
///
/// # Errors
///
/// Returns a SchemaError for a shape whose last axis is not x and y or for a NaN coordinate,
/// and numpy's error for an object it cannot read.
pub fn readonly_points<'py>(obj: &Bound<'py, PyAny>) -> PyResult<PyReadonlyArrayDyn<'py, f64>> {
    let array = points_of(obj)?.array.try_readonly()?;
    for &value in array.as_slice()? {
        reject_nan("points", value).map_err(|err| to_py_err(obj.py(), &err))?;
    }
    Ok(array)
}

/// Returns the points of an array read by `readonly_points` as a slice of (x, y) pairs.
///
/// # Errors
///
/// Returns numpy's error when the array is not contiguous.
pub fn slice_of<'a>(array: &'a PyReadonlyArrayDyn<'_, f64>) -> PyResult<&'a [Point]> {
    Ok(array.as_slice()?.as_chunks::<2>().0)
}

/// Allocates an uninitialized float64 output with `shape` through `np.empty`.
///
/// # Errors
///
/// Returns numpy's MemoryError when the array cannot be allocated.
pub fn empty_like_points<'py>(
    py: Python<'py>,
    shape: &[usize],
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    let numpy = loaded(py, "numpy")?;
    let dims = PyTuple::new(py, shape)?;
    Ok(numpy
        .call_method1(intern!(py, "empty"), (dims,))?
        .cast_into::<PyArrayDyn<f64>>()?)
}

/// Allocates an uninitialized 1-D scratch buffer of `len` items of numpy dtype `dtype` through
/// `np.empty`, so a buffer that does not fit raises MemoryError instead of aborting.
///
/// # Errors
///
/// Returns numpy's MemoryError when the buffer cannot be allocated.
pub fn scratch<'py, T: Element>(
    py: Python<'py>,
    len: usize,
    dtype: &str,
) -> PyResult<Bound<'py, PyArray1<T>>> {
    let numpy = loaded(py, "numpy")?;
    let kind = numpy.getattr(dtype)?;
    Ok(numpy
        .call_method1(intern!(py, "empty"), ((len,), kind))?
        .cast_into::<PyArray1<T>>()?)
}

/// Reads the first rows and columns of a 2-D matrix-like, padded from the identity; it must
/// have at least `rows` rows and `columns` columns, or exactly 3 of each when `exact`. A
/// masked array is read as its data, as np.asarray reads it.
///
/// # Errors
///
/// Returns a SchemaError for any other shape, and numpy's error for an object it cannot read.
pub fn matrix_of(
    obj: &Bound<'_, PyAny>,
    rows: usize,
    columns: usize,
    exact: bool,
) -> PyResult<Matrix> {
    let array = float_array(obj)?;
    let shape = array.shape().to_vec();
    let fits = match shape.as_slice() {
        [r, c] if exact => *r == 3 && *c == 3,
        [r, c] => *r >= rows && *c >= columns,
        _ => false,
    };
    if !fits {
        let needs = match (exact, columns) {
            (true, _) => "3x3",
            (false, 3) => "2x3",
            _ => "2x2",
        };
        return Err(to_py_err(
            obj.py(),
            &matrix_shape_error(&shape_text(&shape), needs),
        ));
    }
    let view = array.try_readonly()?;
    let view = view.as_array();
    let mut m = IDENTITY;
    for (i, row) in m.iter_mut().enumerate().take(shape[0]) {
        for (j, cell) in row.iter_mut().enumerate().take(shape[1]) {
            if let Some(value) = view.get([i, j]) {
                *cell = *value;
            }
        }
    }
    Ok(m)
}

/// Builds a 3x3 float64 array from a core matrix.
///
/// # Errors
///
/// Returns numpy's error when the array cannot be built.
pub fn matrix_array<'py>(py: Python<'py>, m: &Matrix) -> PyResult<Bound<'py, PyAny>> {
    let flat: Vec<f64> = m.iter().flatten().copied().collect();
    Ok(PyArray1::from_vec(py, flat).reshape([3, 3])?.into_any())
}

/// The numpy dtype kinds of real numbers: bool, signed and unsigned integers, floats.
const REAL_KINDS: &str = "biuf";
/// The numpy dtype kind of Python objects; a one-item object array is read as its item.
const OBJECT_KIND: &str = "O";

/// Reads a numpy array that holds exactly one real number as that number, as numpy's
/// broadcasting let v0.4.0 use it; a one-item object array is read as that item, if it is a
/// real number and not another array. A masked element is refused.
fn one_number(obj: &Bound<'_, PyAny>, field: &str) -> PyResult<f64> {
    let py = obj.py();
    require_unmasked(obj, field)?;
    let array = loaded(py, "numpy")?.call_method1(intern!(py, "asarray"), (obj,))?;
    let size: usize = array.getattr(intern!(py, "size"))?.extract()?;
    let kind: String = array
        .getattr(intern!(py, "dtype"))?
        .getattr("kind")?
        .extract()?;
    let readable =
        size == 1 && kind.len() == 1 && (REAL_KINDS.contains(kind.as_str()) || kind == OBJECT_KIND);
    if !readable {
        let shape = array.getattr(intern!(py, "shape"))?.repr()?.to_string();
        return Err(schema_error(
            py,
            format!("{field} must be a real number or an array of one number, got shape {shape}"),
            "pass an int, a float or an array holding one real number",
            repr_of(obj),
        ));
    }
    let item = array
        .call_method1(intern!(py, "reshape"), (-1,))?
        .call_method0(intern!(py, "tolist"))?
        .get_item(0)?;
    if item.cast::<PyUntypedArray>().is_ok() {
        return Err(schema_error(
            py,
            format!("{field} must be a real number, got an array inside an array"),
            "pass an int, a float or an array holding one real number",
            repr_of(obj),
        ));
    }
    real(&item, field)
}

/// Reads one real number as `float(obj)` would for a number: ints, floats, bools, numpy
/// scalars, Fractions and Decimals, and a numpy array holding one real number; text and other
/// objects raise SchemaError naming `field`.
///
/// # Errors
///
/// Returns a SchemaError for text, an object that is not a real number, an array that does not
/// hold exactly one real number, or an int too large for a float; other errors raised while
/// converting come through as raised.
pub fn real(obj: &Bound<'_, PyAny>, field: &str) -> PyResult<f64> {
    if let Ok(float) = obj.cast::<PyFloat>() {
        return Ok(float.value());
    }
    if obj.cast::<PyUntypedArray>().is_ok() {
        return one_number(obj, field);
    }
    let refused = |obj: &Bound<'_, PyAny>| {
        schema_error(
            obj.py(),
            format!("{field} must be a real number, got {}", type_name(obj)),
            "pass an int or a float",
            repr_of(obj),
        )
    };
    if obj.is_instance_of::<PyString>() || obj.is_instance_of::<PyBytes>() {
        return Err(refused(obj));
    }
    obj.extract::<f64>().map_err(|err| {
        let py = obj.py();
        let conversion = err.is_instance_of::<PyTypeError>(py)
            || err.is_instance_of::<PyValueError>(py)
            || err.is_instance_of::<PyOverflowError>(py);
        if conversion { refused(obj) } else { err }
    })
}

/// Reads a pair of real numbers, such as an anchor point, from any iterable of two numbers.
///
/// # Errors
///
/// Returns a SchemaError when `obj` is not an iterable of exactly two real numbers.
pub fn pair(obj: &Bound<'_, PyAny>, field: &str) -> PyResult<Point> {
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
    let Ok(items) = obj.try_iter() else {
        return Err(not_pair());
    };
    let mut values = Vec::with_capacity(COORDINATES);
    for item in items.take(COORDINATES + 1) {
        values.push(real(&item?, field)?);
    }
    match values.as_slice() {
        [x, y] => Ok([*x, *y]),
        _ => Err(not_pair()),
    }
}

/// Returns the error-context value of a Python number as an e8s error would hold it.
///
/// # Errors
///
/// Returns Python's error when reading a numpy scalar's item fails.
pub fn context_of(obj: &Bound<'_, PyAny>) -> PyResult<ContextValue> {
    if let Ok(flag) = obj.cast::<PyBool>() {
        return Ok(ContextValue::Bool(flag.is_true()));
    }
    if let Ok(float) = obj.cast::<PyFloat>() {
        return Ok(ContextValue::Float(float.value()));
    }
    if let Ok(int) = obj.cast::<PyInt>() {
        return Ok(int.extract::<i64>().map_or_else(
            |_| ContextValue::Integer(int.to_string()),
            ContextValue::Int,
        ));
    }
    let numpy_scalar = loaded(obj.py(), "numpy")?.getattr(intern!(obj.py(), "generic"))?;
    if obj.is_instance(&numpy_scalar)? {
        let item = obj.call_method0(intern!(obj.py(), "item"))?;
        if !item.is_instance(&numpy_scalar)? {
            return context_of(&item);
        }
    }
    Ok(ContextValue::Text(repr_of(obj)))
}
