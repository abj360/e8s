//! arrays --- reads the cost matrices, masks, points and indices the solver bindings take, and
//! allocates their scratch space and outputs through numpy
//!
//! Each input is read as `np.ascontiguousarray(obj, dtype=...)` reads it, without a copy when it
//! already has that dtype and layout. Scratch space comes from `np.empty`, so a buffer that does
//! not fit raises MemoryError instead of aborting.
//!
//! Contains:
//!     Read: a C-contiguous array read from an array-like, with its shape
//!     read(): reads an array-like as a C-contiguous array of one dtype
//!     mask(): reads an array-like of bools as its bytes, any nonzero byte meaning true
//!     integers(): reads a 1-D array-like of signed or unsigned integers as i64 values
//!     Read::matrix_shape(): checks that the array is 2-D and returns its rows and columns
//!     Read::points_count(): checks that the array is (N, 2) and returns N
//!     Read::point(): checks that the array holds exactly one point and returns it
//!     Read::vector(): checks that the array is 1-D and returns a copy of its values
//!     scratch(): allocates a 1-D scratch buffer through numpy
//!     index_array(): builds an intp array from core indices
//!     schema_error(): builds a SchemaError for a refused input

use e8s_core::base::{CoreError, ErrorCode, ErrorKind};
use e8s_core::geo::numeric::Point;
use numpy::{Element, PyArray1, PyArrayDyn, PyArrayMethods, PyUntypedArrayMethods};
use pyo3::intern;
use pyo3::prelude::*;

use crate::errors::{loaded, to_py_err};

const COORDINATES: usize = 2;
/// The numpy dtype kind of bools.
const BOOL_KIND: &str = "b";
/// The numpy dtype kinds of signed and unsigned integers.
const SIGNED_KIND: &str = "i";
const UNSIGNED_KIND: &str = "u";

/// Builds a SchemaError for a refused input of a solver binding.
pub fn schema_error(py: Python<'_>, message: String, hint: &'static str) -> PyErr {
    to_py_err(
        py,
        &CoreError::new(ErrorKind::Schema, ErrorCode::Schema, message, hint),
    )
}

/// Holds a C-contiguous array read from an array-like, with its shape.
pub struct Read<'py, T: Element> {
    /// The array, the caller's own when it already had this dtype and layout.
    pub array: Bound<'py, PyArrayDyn<T>>,
    /// The array's shape.
    pub shape: Vec<usize>,
}

/// Reads an array-like as `np.ascontiguousarray(obj, dtype=dtype)` does.
///
/// # Errors
///
/// Returns numpy's error for an object it cannot convert.
pub fn read<'py, T: Element>(obj: &Bound<'py, PyAny>, dtype: &str) -> PyResult<Read<'py, T>> {
    if let Ok(array) = obj.cast::<PyArrayDyn<T>>()
        && array.is_c_contiguous()
    {
        let shape = array.shape().to_vec();
        return Ok(Read {
            array: array.clone(),
            shape,
        });
    }
    let py = obj.py();
    let numpy = loaded(py, "numpy")?;
    let kind = numpy.getattr(dtype)?;
    let array = numpy
        .call_method1(intern!(py, "ascontiguousarray"), (obj, kind))?
        .cast_into::<PyArrayDyn<T>>()?;
    let shape = array.shape().to_vec();
    Ok(Read { array, shape })
}

/// Converts an array-like with `np.asarray` and returns it with its dtype kind.
fn with_kind<'py>(obj: &Bound<'py, PyAny>) -> PyResult<(Bound<'py, PyAny>, String)> {
    let py = obj.py();
    let array = loaded(py, "numpy")?.call_method1(intern!(py, "asarray"), (obj,))?;
    let kind = array
        .getattr(intern!(py, "dtype"))?
        .getattr(intern!(py, "kind"))?
        .extract::<String>()?;
    Ok((array, kind))
}

fn kind_error(py: Python<'_>, what: &str, wanted: &str, kind: &str) -> PyErr {
    schema_error(
        py,
        format!("{what} must hold {wanted}, got numpy dtype kind {kind:?}"),
        "pass a numpy array of the dtype the field names, without converting it",
    )
}

/// Reads an array-like of bools as `np.asarray(obj)` reads it, viewed as its bytes: numpy lets
/// a bool byte hold any value, and any nonzero byte means true, so the core reads bytes and
/// never a Rust `bool` that might hold something other than 0 or 1.
///
/// # Errors
///
/// Returns a SchemaError naming `what` when the values are not bools, and numpy's error for an
/// object it cannot convert.
pub fn mask<'py>(obj: &Bound<'py, PyAny>, what: &str) -> PyResult<Read<'py, u8>> {
    let py = obj.py();
    let (array, kind) = with_kind(obj)?;
    if kind != BOOL_KIND {
        return Err(kind_error(py, what, "bools", &kind));
    }
    let numpy = loaded(py, "numpy")?;
    let flags = numpy.call_method1(intern!(py, "ascontiguousarray"), (array,))?;
    let array = flags
        .call_method1(intern!(py, "view"), (numpy.getattr(intern!(py, "uint8"))?,))?
        .cast_into::<PyArrayDyn<u8>>()?;
    let shape = array.shape().to_vec();
    Ok(Read { array, shape })
}

/// Reads a 1-D array-like of signed or unsigned integers as i64 values, refusing an unsigned
/// value past i64's range instead of letting it wrap.
///
/// # Errors
///
/// Returns a SchemaError naming `what` for values that are not integers, an array that is not
/// 1-D or an unsigned value past i64's range, and numpy's error for an object it cannot convert.
pub fn integers(obj: &Bound<'_, PyAny>, what: &str) -> PyResult<Vec<i64>> {
    let py = obj.py();
    let (array, kind) = with_kind(obj)?;
    let values: Vec<i64> = match kind.as_str() {
        SIGNED_KIND => {
            let read = read::<i64>(&array, "int64")?;
            read.vector(what)?.to_vec()
        }
        UNSIGNED_KIND => {
            let read = read::<u64>(&array, "uint64")?;
            let wide = read.vector(what)?;
            wide.iter()
                .map(|&value| i64::try_from(value))
                .collect::<Result<_, _>>()
                .map_err(|_| {
                    schema_error(
                        py,
                        format!("{what} holds an integer past 2**63 - 1"),
                        "pass indices that fit a signed 64-bit integer",
                    )
                })?
        }
        _ => return Err(kind_error(py, what, "integers", &kind)),
    };
    Ok(values)
}

impl<T: Element> Read<'_, T> {
    /// Checks that the array is 2-D and returns its rows and columns.
    ///
    /// # Errors
    ///
    /// Returns a SchemaError naming `what` for an array of any other dimension.
    pub fn matrix_shape(&self, what: &str) -> PyResult<(usize, usize)> {
        match self.shape[..] {
            [rows, cols] => Ok((rows, cols)),
            _ => Err(schema_error(
                self.array.py(),
                format!("{what} must be a 2-D matrix, got shape {:?}", self.shape),
                "pass a 2-D array with one row per spot and one column per slot",
            )),
        }
    }

    /// Checks that the array holds N points as an (N, 2) array and returns N.
    ///
    /// # Errors
    ///
    /// Returns a SchemaError naming `what` for any other shape.
    pub fn points_count(&self, what: &str) -> PyResult<usize> {
        match self.shape[..] {
            [count, COORDINATES] => Ok(count),
            _ => Err(schema_error(
                self.array.py(),
                format!(
                    "{what} must be an (N, 2) array of points, got shape {:?}",
                    self.shape
                ),
                "pass one row of x and y per point",
            )),
        }
    }
}

impl<T: Element + Copy> Read<'_, T> {
    /// Checks that the array is 1-D and returns a copy of its values.
    ///
    /// # Errors
    ///
    /// Returns a SchemaError naming `what` for an array of any other dimension.
    pub fn vector(&self, what: &str) -> PyResult<Vec<T>> {
        if self.shape.len() != 1 {
            return Err(schema_error(
                self.array.py(),
                format!("{what} must be a 1-D array, got shape {:?}", self.shape),
                "pass one value per row",
            ));
        }
        Ok(self.array.try_readonly()?.as_slice()?.to_vec())
    }
}

impl Read<'_, f64> {
    /// Checks that the array holds exactly one point and returns it.
    ///
    /// # Errors
    ///
    /// Returns a SchemaError naming `what` for any other number of values.
    pub fn point(&self, what: &str) -> PyResult<Point> {
        let view = self.array.try_readonly()?;
        match view.as_slice()? {
            &[x, y] => Ok([x, y]),
            _ => Err(schema_error(
                self.array.py(),
                format!(
                    "{what} must be one point (x, y), got shape {:?}",
                    self.shape
                ),
                "pass an array of two numbers",
            )),
        }
    }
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

/// Builds an intp array from core indices.
///
/// # Errors
///
/// Returns a SchemaError when an index does not fit an intp.
pub fn index_array(py: Python<'_>, indices: Vec<usize>) -> PyResult<Bound<'_, PyArray1<isize>>> {
    let converted: Result<Vec<isize>, _> = indices.into_iter().map(isize::try_from).collect();
    let converted = converted.map_err(|_| {
        schema_error(
            py,
            "an index does not fit an intp".to_owned(),
            "use fewer slots",
        )
    })?;
    Ok(PyArray1::from_vec(py, converted))
}
