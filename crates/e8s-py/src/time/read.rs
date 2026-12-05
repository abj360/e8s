//! read --- reads the numbers, texts and pairs of time arguments and models, refusing other
//! types with a SchemaError instead of Python's TypeError or OverflowError
//!
//! An int too large for a float reads as an infinity of its sign: it lies past every finite
//! count, so each function refuses or answers it as it does that infinity.
//!
//! Contains:
//!     wrong_kind(): builds the SchemaError for a value that is not of the kind expected
//!     timeline(): reads a `tl` argument, refusing anything but a Timeline model
//!     number(): reads an int or a float as a float
//!     optional_number(): reads None, or an int or a float
//!     field_number(): reads a model field that holds an int or a float
//!     sequence(): iterates the items of a sequence
//!     text(): reads a str
//!     pair(): reads two numbers, as a tuple or list of two
//!     pairs(): reads a sequence of pairs
//!     count(), seconds(), count_in_measure(): read the like-named arguments
//!     with_numbers(): reads a numeric array or a sequence of numbers and hands them on

use e8s_core::time::timeline::wrong_type;
use numpy::{
    PyArray1, PyArrayDescrMethods, PyArrayMethods, PyUntypedArray, PyUntypedArrayMethods, dtype,
};
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyByteArray, PyBytes, PyInt, PyIterator, PyString, PyType};

use crate::base::host::read_text;
use crate::errors::to_py_err;

const A_NUMBER: &str = "an int or a float";
const A_SEQUENCE: &str = "a sequence of numbers";
/// numpy's dtype kinds for bool, signed and unsigned ints, and floats.
const NUMERIC_KINDS: &[u8] = b"biuf";
const MODELS_MODULE: &str = "e8s.time.models";
const TIMELINE_CLASS: &str = "Timeline";

static TIMELINE: PyOnceLock<Py<PyType>> = PyOnceLock::new();

/// Builds the SchemaError for `value`, named `what`, which is not `expected`.
pub fn wrong_kind(value: &Bound<'_, PyAny>, what: &str, expected: &str) -> PyErr {
    let found = value
        .get_type()
        .name()
        .map_or_else(|_| "?".to_owned(), |name| name.to_string());
    to_py_err(value.py(), &wrong_type(what, expected, &found))
}

/// Reads a `tl` argument: a Timeline model, checked or built without its checks.
///
/// # Errors
///
/// Returns a SchemaError naming `tl` for anything else, so a wrong object never reaches a field
/// read or the part cache.
pub fn timeline<'py>(value: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let class = TIMELINE.import(value.py(), MODELS_MODULE, TIMELINE_CLASS)?;
    if value.is_instance(class)? {
        return Ok(value.clone());
    }
    Err(wrong_kind(value, "tl", "a Timeline"))
}

/// Reads an int or a float as a float; an int too large for a float reads as an infinity of its
/// sign.
///
/// # Errors
///
/// Returns a SchemaError naming `what` for any other type.
pub fn number(value: &Bound<'_, PyAny>, what: &str) -> PyResult<f64> {
    if let Ok(number) = value.extract::<f64>() {
        return Ok(number);
    }
    if !value.is_instance_of::<PyInt>() {
        return Err(wrong_kind(value, what, A_NUMBER));
    }
    Ok(if value.gt(0)? {
        f64::INFINITY
    } else {
        f64::NEG_INFINITY
    })
}

/// Reads None, or an int or a float.
///
/// # Errors
///
/// Returns a SchemaError naming `what` for any other type.
pub fn optional_number(value: &Bound<'_, PyAny>, what: &str) -> PyResult<Option<f64>> {
    if value.is_none() {
        return Ok(None);
    }
    number(value, what).map(Some)
}

/// Reads the model field `name` of `part`, an int or a float.
///
/// # Errors
///
/// Returns the error of reading the field, or a SchemaError naming it for another type.
pub fn field_number(part: &Bound<'_, PyAny>, name: &Bound<'_, PyString>) -> PyResult<f64> {
    number(&part.getattr(name)?, &name.to_string_lossy())
}

/// Iterates the items of a sequence.
///
/// # Errors
///
/// Returns a SchemaError naming `what` for a value that cannot be iterated.
pub fn sequence<'py>(value: &Bound<'py, PyAny>, what: &str) -> PyResult<Bound<'py, PyIterator>> {
    value
        .try_iter()
        .map_err(|_| wrong_kind(value, what, "a sequence"))
}

/// Reads a str; a lone surrogate reads as U+FFFD.
///
/// # Errors
///
/// Returns a SchemaError naming `what` for any other type.
pub fn text(value: &Bound<'_, PyAny>, what: &str) -> PyResult<String> {
    let text = value
        .cast::<PyString>()
        .map_err(|_| wrong_kind(value, what, "a str"))?;
    Ok(read_text(text).into_owned())
}

/// Reads two numbers, given as a tuple or list of two.
///
/// # Errors
///
/// Returns a SchemaError naming `what` for anything else.
pub fn pair(value: &Bound<'_, PyAny>, what: &str) -> PyResult<(f64, f64)> {
    let expected = "a pair of numbers";
    let items: Vec<Bound<'_, PyAny>> = match value.try_iter() {
        Ok(items) => items.collect::<PyResult<_>>()?,
        Err(_) => return Err(wrong_kind(value, what, expected)),
    };
    let [first, second] = items.as_slice() else {
        return Err(wrong_kind(value, what, expected));
    };
    Ok((number(first, what)?, number(second, what)?))
}

/// Reads a sequence of pairs of numbers.
///
/// # Errors
///
/// Returns a SchemaError naming `what` for anything but a sequence of pairs.
pub fn pairs(value: &Bound<'_, PyAny>, what: &str) -> PyResult<Vec<(f64, f64)>> {
    let Ok(items) = value.try_iter() else {
        return Err(wrong_kind(value, what, "a sequence of pairs of numbers"));
    };
    items.map(|item| pair(&item?, what)).collect()
}

/// Reads a count argument.
///
/// # Errors
///
/// Returns a SchemaError for anything but an int or a float.
pub fn count(value: &Bound<'_, PyAny>) -> PyResult<f64> {
    number(value, "count")
}

/// Reads a seconds argument.
///
/// # Errors
///
/// Returns a SchemaError for anything but an int or a float.
pub fn seconds(value: &Bound<'_, PyAny>) -> PyResult<f64> {
    number(value, "seconds")
}

/// Reads a count_in_measure argument.
///
/// # Errors
///
/// Returns a SchemaError for anything but an int or a float.
pub fn count_in_measure(value: &Bound<'_, PyAny>) -> PyResult<f64> {
    number(value, "count_in_measure")
}

/// Casts a 1-D numpy array of bools, ints, uints or floats to float64 in one step, as numpy's
/// `astype` rounds each value; any other value, text, bytes and object arrays included, gives
/// None.
fn as_float_array<'py>(values: &Bound<'py, PyAny>) -> PyResult<Option<Bound<'py, PyAny>>> {
    let Ok(array) = values.cast::<PyUntypedArray>() else {
        return Ok(None);
    };
    if array.ndim() != 1 || !NUMERIC_KINDS.contains(&array.dtype().kind()) {
        return Ok(None);
    }
    let py = values.py();
    let cast = values.call_method1(intern!(py, "astype"), (dtype::<f64>(py),))?;
    Ok(Some(cast))
}

/// Reads a numeric array, or a sequence of ints and floats, and hands the numbers to
/// `use_them`; a contiguous float64 array is read in place, any other 1-D bool, int, uint or
/// float array is cast to float64 first, and anything else is read item by item, as `number`
/// reads one value (in one pass where every item converts to a float).
///
/// # Errors
///
/// Returns a SchemaError naming `what` for text, bytes, anything that is not a sequence, or an
/// item that is not an int or a float, or the error of `use_them`.
pub fn with_numbers<T>(
    values: &Bound<'_, PyAny>,
    what: &str,
    use_them: impl FnOnce(&[f64]) -> PyResult<T>,
) -> PyResult<T> {
    if values.is_instance_of::<PyString>()
        || values.is_instance_of::<PyBytes>()
        || values.is_instance_of::<PyByteArray>()
    {
        return Err(wrong_kind(values, what, A_SEQUENCE));
    }
    let cast = match values.cast::<PyArray1<f64>>() {
        Ok(_) => None,
        Err(_) => as_float_array(values)?,
    };
    let values = cast.as_ref().unwrap_or(values);
    if let Ok(array) = values.cast::<PyArray1<f64>>()
        && let Ok(array) = array.try_readonly()
    {
        return match array.as_slice() {
            Ok(slice) => use_them(slice),
            Err(_) => use_them(&array.as_array().iter().copied().collect::<Vec<f64>>()),
        };
    }
    if let Ok(read) = values.extract::<Vec<f64>>() {
        return use_them(&read);
    }
    let Ok(items) = values.try_iter() else {
        return Err(wrong_kind(values, what, A_SEQUENCE));
    };
    let read = items
        .map(|item| number(&item?, what))
        .collect::<PyResult<Vec<f64>>>()?;
    use_them(&read)
}
