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
//!     mask(): reads an array-like of flags as its bool bytes, any nonzero byte meaning true
//!     Read::matrix_shape(): checks that the array is 2-D and returns its rows and columns
//!     Read::points_count(): checks that the array is (N, 2) and returns N
//!     Read::point(): checks that the array holds exactly one point and returns it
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

/// Reads an array-like of flags as `np.ascontiguousarray(obj, dtype=np.bool_)` does, viewed as
/// its bytes: numpy lets a bool byte hold any value, and any nonzero byte means true, so the core
/// reads bytes and never a Rust `bool` that might hold something other than 0 or 1.
///
/// # Errors
///
/// Returns numpy's error for an object it cannot convert.
pub fn mask<'py>(obj: &Bound<'py, PyAny>) -> PyResult<Read<'py, u8>> {
    let py = obj.py();
    let numpy = loaded(py, "numpy")?;
    let flags = numpy.call_method1(
        intern!(py, "ascontiguousarray"),
        (obj, numpy.getattr(intern!(py, "bool_"))?),
    )?;
    let array = flags
        .call_method1(intern!(py, "view"), (numpy.getattr(intern!(py, "uint8"))?,))?
        .cast_into::<PyArrayDyn<u8>>()?;
    let shape = array.shape().to_vec();
    Ok(Read { array, shape })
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
