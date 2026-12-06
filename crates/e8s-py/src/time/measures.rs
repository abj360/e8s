//! measures --- binds measure labels and lookups, with each setting's segments cached
//!
//! Contains:
//!     label_at(): labels a count with its measure, or None when measures are off
//!     count_to_measure(): labels a count with its measure and count in measure
//!     measure_to_count(): finds the count where a measure label falls
//!     add_functions(): adds the measure functions and MEASURE_TOL to a module

use std::sync::{Arc, LazyLock};

use e8s_core::base::{CoreError, ErrorCode, require_finite};
use e8s_core::time::measures::{
    self as core_measures, MEASURE_TOL, MeasureLabel, MeasureSetting, Measures,
};
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyInt};

use super::read;
use crate::base::host::repr_of;
use crate::cache::PartCache;
use crate::errors::{guard, loaded, to_py_err};

const ERRORS_MODULE: &str = "e8s.core.errors";
const MODELS_MODULE: &str = "e8s.time.models";
const MEASURE: &str = "measure";
const START_MEASURE: &str = "start_measure";

static MEASURES: LazyLock<PartCache<Measures>> = LazyLock::new(PartCache::new);

/// Reads an int field that holds a measure number, refusing one beyond 64 bits with the
/// TimelineError a lookup raises for such a number, never Python's OverflowError.
fn measure_number(int: &Bound<'_, PyAny>, field: &'static str) -> PyResult<i64> {
    let py = int.py();
    int.extract().or_else(|_| {
        if !int.is_instance_of::<PyInt>() {
            return Err(read::wrong_kind(int, field, "an int"));
        }
        let digits = int.str()?.to_string();
        Err(to_py_err(
            py,
            &core_measures::measure_beyond_range(field, &digits),
        ))
    })
}

fn read_setting(part: &Bound<'_, PyAny>) -> PyResult<MeasureSetting> {
    let py = part.py();
    let changes = read::pairs(&part.getattr(intern!(py, "changes"))?, "changes")?;
    let start = part.getattr(intern!(py, START_MEASURE))?;
    Ok(MeasureSetting {
        counts_per_measure: read::field_number(part, intern!(py, "counts_per_measure"))?,
        start_measure: measure_number(&start, START_MEASURE)?,
        changes,
    })
}

/// Returns the measures of a timeline, compiled once per setting, or None when they are off.
fn measures_of<'py>(
    tl: &Bound<'py, PyAny>,
) -> PyResult<Option<(Bound<'py, PyAny>, Arc<Measures>)>> {
    let setting = tl.getattr(intern!(tl.py(), "measures"))?;
    if setting.is_none() {
        return Ok(None);
    }
    let measures = MEASURES
        .get_or_insert_with(&setting, |part| Ok(Measures::compile(&read_setting(part)?)))?;
    Ok(Some((setting, measures)))
}

/// Builds the e8s exception of `err` with the named context entries set to Python objects,
/// bounded as an error's context is, in place of the core's stand-ins.
fn with_objects(
    py: Python<'_>,
    err: &CoreError,
    objects: &[(&str, &Bound<'_, PyAny>)],
) -> PyResult<PyErr> {
    let raised = to_py_err(py, err);
    let given = PyDict::new(py);
    for &(key, object) in objects {
        given.set_item(key, object)?;
    }
    let bounded = loaded(py, ERRORS_MODULE)?
        .getattr(intern!(py, "bounded_context"))?
        .call1((given,))?;
    let context = raised.value(py).getattr(intern!(py, "context"))?;
    let context = context.cast::<PyDict>()?;
    for &(key, _) in objects {
        context.set_item(key, bounded.get_item(key)?)?;
    }
    Ok(raised)
}

/// Builds the e8s exception of a lookup's refusal; a refused setting's context holds the
/// setting's own fields, as the Python lookup reported them.
fn refusal(setting: &Bound<'_, PyAny>, err: &CoreError) -> PyResult<PyErr> {
    let py = setting.py();
    if err.code() != ErrorCode::MeasureLength {
        return Ok(to_py_err(py, err));
    }
    let length = setting.getattr(intern!(py, "counts_per_measure"))?;
    let changes = setting.getattr(intern!(py, "changes"))?;
    with_objects(
        py,
        err,
        &[("counts_per_measure", &length), ("changes", &changes)],
    )
}

/// Labels a count with its measure, or returns None when measures are off.
///
/// # Errors
///
/// Returns a SchemaError for a NaN count, a TimeRangeError for a count below 0, the refusal of
/// a setting that cannot be numbered, or the error of reading the setting.
pub fn label_at(tl: &Bound<'_, PyAny>, c: f64) -> PyResult<Option<MeasureLabel>> {
    guard("count_to_measure", || core_measures::require_count(c))?;
    let Some((setting, measures)) = measures_of(tl)? else {
        return Ok(None);
    };
    match guard("count_to_measure", || {
        Ok(core_measures::count_to_measure(&measures, c))
    })? {
        Ok(label) => Ok(Some(label)),
        Err(err) => Err(refusal(&setting, &err)?),
    }
}

/// Labels a count with its measure; returns None when measures are off.
///
/// Count `c` in a segment starting at count `s`, with measure length `m` and first measure `k`,
/// is measure `k + floor((c - s) / m)`, count `(c - s) mod m + 1`.
///
/// >>> from e8s._core.time import count_to_measure
/// >>> from e8s.time.models import MeasureSetting, Timeline, TimelineMode
/// >>> four = MeasureSetting(counts_per_measure=4.0)
/// >>> tl = Timeline(mode=TimelineMode.SECONDS, measures=four)
/// >>> count_to_measure(tl, 130.0)
/// MeasureLabel(measure=33, count_in_measure=3.0)
#[pyfunction]
fn count_to_measure<'py>(
    #[pyo3(from_py_with = read::timeline)] tl: Bound<'py, PyAny>,
    #[pyo3(from_py_with = read::count)] c: f64,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    let py = tl.py();
    let Some(label) = label_at(&tl, c)? else {
        return Ok(None);
    };
    let fields = PyDict::new(py);
    fields.set_item(intern!(py, "measure"), label.measure)?;
    fields.set_item(intern!(py, "count_in_measure"), label.count_in_measure)?;
    let model = loaded(py, MODELS_MODULE)?.getattr(intern!(py, "MeasureLabel"))?;
    Ok(Some(model.call((), Some(&fields))?))
}

/// Reads a measure number, refusing anything but an int, or an int beyond 64 bits.
fn whole_measure(measure: &Bound<'_, PyAny>) -> PyResult<i64> {
    let py = measure.py();
    if measure.is_instance_of::<PyBool>() || !measure.is_instance_of::<PyInt>() {
        let err = core_measures::not_whole_measure(&repr_of(measure));
        return Err(with_objects(py, &err, &[(MEASURE, measure)])?);
    }
    measure_number(measure, MEASURE)
}

/// Finds the count where `measure`, `count_in_measure` (both 1-based) falls.
///
/// >>> from e8s._core.time import measure_to_count
/// >>> from e8s.time.models import MeasureSetting, Timeline, TimelineMode
/// >>> four = MeasureSetting(counts_per_measure=4.0)
/// >>> tl = Timeline(mode=TimelineMode.SECONDS, measures=four)
/// >>> measure_to_count(tl, 33, 3.0)
/// 130.0
#[pyfunction]
#[pyo3(signature = (tl, measure, count_in_measure = 1.0))]
fn measure_to_count(
    #[pyo3(from_py_with = read::timeline)] tl: Bound<'_, PyAny>,
    measure: &Bound<'_, PyAny>,
    #[pyo3(from_py_with = read::count_in_measure)] count_in_measure: f64,
) -> PyResult<f64> {
    let py = tl.py();
    if count_in_measure.is_nan() {
        guard("measure_to_count", || {
            require_finite("count_in_measure", count_in_measure)
        })?;
    }
    let Some((setting, measures)) = measures_of(&tl)? else {
        let err = core_measures::measures_off();
        return Err(with_objects(py, &err, &[(MEASURE, measure)])?);
    };
    let measure = whole_measure(measure)?;
    let found = guard("measure_to_count", || {
        Ok(core_measures::measure_to_count(
            &measures,
            measure,
            count_in_measure,
        ))
    })?;
    found.or_else(|err| Err(refusal(&setting, &err)?))
}

/// Adds count_to_measure, measure_to_count and MEASURE_TOL to the `e8s._core.time` module.
///
/// # Errors
///
/// Returns the error of adding any of them.
pub fn add_functions(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(count_to_measure, module)?)?;
    module.add_function(wrap_pyfunction!(measure_to_count, module)?)?;
    module.add("MEASURE_TOL", MEASURE_TOL)
}
