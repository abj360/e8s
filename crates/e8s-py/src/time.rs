//! time --- bindings of the time area: the clock that converts counts to seconds and back,
//! measure labels and the timeline checks, which fill `e8s._core.time`
//!
//! Every function takes a Timeline model and works on what is compiled from it, cached per
//! model instance: a timeline compiles its clock and its findings once while it lives, and a
//! measure setting its segments.
//!
//! Contains:
//!     convert: reads a Timeline model into a core timeline and caches its compiled clock
//!     measures: binds count_to_measure() and measure_to_count(), and MEASURE_TOL
//!     validate: binds validate_timeline()
//!     read: reads arguments and model fields, refusing other types with a SchemaError
//!     CompiledClock: answers count and second lookups by binary search over a timeline's pieces
//!     compile_clock(): compiles a timeline into its clock, refusing data that cannot convert
//!     tempo_at(): returns the tempo at a count, including ramps
//!     count_to_seconds(): converts a count to show seconds
//!     seconds_to_count(): converts show seconds to a count; during a hold returns its count
//!     seconds_per_count(): returns the length of one count at a count, for speed checks
//!     describe_count(): renders a count as readable time for the canvas and agent
//!     count_to_seconds_batch(), seconds_to_count_batch(): convert arrays of values in order
//!     _clock_from_flat(): compiles a clock from a flat timeline, to unpickle a CompiledClock
//!     add_all(): adds every public function, class and constant of the time area to a module

mod convert;
mod measures;
mod read;
mod validate;

use std::collections::HashMap;
use std::sync::Arc;

use e8s_core::base::{CoreResult, require_finite};
use e8s_core::time::clock::{self as core_clock, SECONDS_MODE_CPM, require_in_range};
use e8s_core::time::describe::{self as core_describe, TEMPO_DISPLAY_DIGITS};
use e8s_core::time::describe::{TENTHS_PER_MINUTE, TENTHS_PER_SECOND};
use e8s_core::time::pieces::{LOG1P_RATIO, SECONDS_PER_MINUTE};
use e8s_core::time::timeline::Timeline;
use numpy::PyArray1;
use pyo3::intern;
use pyo3::prelude::*;

use crate::errors::{guard, loaded};
use convert::{Compiled, clock_of};

const COUNTS: &str = "counts";
const SECONDS: &str = "seconds";
const TIME_MODULE: &str = "e8s._core.time";
const CLOCK_FROM_FLAT: &str = "_clock_from_flat";

/// Holds a timeline's pieces and running totals, so each lookup is a binary search.
///
/// Built by compile_clock() and read through `Timeline.clock`; the conversion functions use
/// the same cached clock.
///
/// >>> from e8s.time.models import TimelineMode
/// >>> from e8s.time.timeline import new_timeline
/// >>> new_timeline(TimelineMode.COUNTS, 120.0).clock.seconds_at(8.0)
/// 4.0
#[pyclass(name = "CompiledClock", module = "e8s._core.time", frozen)]
pub struct PyCompiledClock {
    clock: Arc<Compiled>,
}

#[pymethods]
impl PyCompiledClock {
    /// Returns the tempo of the piece holding count `c`.
    fn tempo_at(&self, #[pyo3(from_py_with = read::count)] c: f64) -> PyResult<f64> {
        guard("CompiledClock.tempo_at", || {
            Ok(self.clock.tempo_at(require_finite(COUNTS, c)?))
        })
    }

    /// Returns the show seconds at count `c`, with the holds before it.
    fn seconds_at(&self, #[pyo3(from_py_with = read::count)] c: f64) -> PyResult<f64> {
        guard("CompiledClock.seconds_at", || {
            Ok(self.clock.seconds_at(require_finite(COUNTS, c)?))
        })
    }

    /// Returns the count at show second `s`; during a hold, the hold's count.
    fn count_at(&self, #[pyo3(from_py_with = read::seconds)] s: f64) -> PyResult<f64> {
        guard("CompiledClock.count_at", || {
            Ok(self.clock.count_at(require_finite(SECONDS, s)?))
        })
    }

    /// Returns the clock itself: it never changes, so a copy needs no new object.
    fn __copy__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    /// Returns the clock itself: it never changes, so a deep copy needs no new object.
    fn __deepcopy__<'py>(slf: PyRef<'py, Self>, _memo: &Bound<'py, PyAny>) -> PyRef<'py, Self> {
        slf
    }

    /// Pickles the clock as the flat timeline it was compiled from, rebuilt by
    /// `_clock_from_flat`.
    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<(Bound<'py, PyAny>, (Vec<f64>,))> {
        let rebuild = loaded(py, TIME_MODULE)?.getattr(intern!(py, CLOCK_FROM_FLAT))?;
        Ok((rebuild, (self.clock.timeline.to_flat(),)))
    }
}

/// Compiles a clock from a flat timeline, to unpickle a CompiledClock; the numbers are read as
/// a batch reads them, item by item.
#[pyfunction(name = "_clock_from_flat")]
fn clock_from_flat(flat: &Bound<'_, PyAny>) -> PyResult<PyCompiledClock> {
    let compiled = read::with_numbers(flat, "flat", |flat| {
        guard(CLOCK_FROM_FLAT, || {
            Compiled::new(Timeline::from_flat(flat)?)
        })
    })?;
    Ok(PyCompiledClock {
        clock: Arc::new(compiled),
    })
}

/// Checks a count or seconds before the timeline compiles, as the Python clock did.
fn in_range(name: &'static str, value: f64, what: &'static str) -> PyResult<f64> {
    guard(name, || require_in_range(value, what))
}

/// Compiles a timeline into its clock, refusing tempo or hold data that cannot convert.
///
/// Args:
///     tl: Timeline to compile.
///
/// Returns:
///     clock: Pieces and running totals that answer every conversion by binary search.
///
/// >>> from e8s._core.time import compile_clock
/// >>> from e8s.time.models import TimelineMode
/// >>> from e8s.time.timeline import new_timeline
/// >>> compile_clock(new_timeline(TimelineMode.COUNTS, 120.0)).count_at(4.0)
/// 8.0
#[pyfunction]
fn compile_clock(
    #[pyo3(from_py_with = read::timeline)] tl: Bound<'_, PyAny>,
) -> PyResult<PyCompiledClock> {
    Ok(PyCompiledClock {
        clock: clock_of(&tl)?,
    })
}

/// Returns the tempo at a count; ramps change tempo linearly in counts.
///
/// >>> from e8s._core.time import tempo_at
/// >>> from e8s.time.models import TempoSection, Timeline, TimelineMode
/// >>> ramp = TempoSection(at_count=0.0, counts_per_minute=60.0, ramp_to=120.0, ramp_counts=60.0)
/// >>> tempo_at(Timeline(mode=TimelineMode.COUNTS, tempos=(ramp,)), 15.0)
/// 75.0
#[pyfunction]
fn tempo_at(
    #[pyo3(from_py_with = read::timeline)] tl: Bound<'_, PyAny>,
    #[pyo3(from_py_with = read::count)] c: f64,
) -> PyResult<f64> {
    let c = in_range("tempo_at", c, COUNTS)?;
    let clock = clock_of(&tl)?;
    guard("tempo_at", || Ok(clock.tempo_at(c)))
}

/// Converts a count to seconds since the show start, adding holds before `c`.
///
/// A hold at count `h` counts toward every count after `h`, not toward `h` itself.
///
/// >>> from e8s._core.time import count_to_seconds
/// >>> from e8s.time.models import TimelineMode
/// >>> from e8s.time.timeline import new_timeline
/// >>> count_to_seconds(new_timeline(TimelineMode.COUNTS, 120.0), 8.0)
/// 4.0
#[pyfunction]
fn count_to_seconds(
    #[pyo3(from_py_with = read::timeline)] tl: Bound<'_, PyAny>,
    #[pyo3(from_py_with = read::count)] c: f64,
) -> PyResult<f64> {
    let c = in_range("count_to_seconds", c, COUNTS)?;
    let clock = clock_of(&tl)?;
    guard("count_to_seconds", || Ok(clock.seconds_at(c)))
}

/// Converts seconds since the show start to a count; during a hold returns the hold's count.
///
/// >>> from e8s._core.time import seconds_to_count
/// >>> from e8s.time.models import TimelineMode
/// >>> from e8s.time.timeline import new_timeline
/// >>> seconds_to_count(new_timeline(TimelineMode.COUNTS, 120.0), 4.0)
/// 8.0
#[pyfunction]
fn seconds_to_count(
    #[pyo3(from_py_with = read::timeline)] tl: Bound<'_, PyAny>,
    #[pyo3(from_py_with = read::seconds)] s: f64,
) -> PyResult<f64> {
    let s = in_range("seconds_to_count", s, SECONDS)?;
    let clock = clock_of(&tl)?;
    guard("seconds_to_count", || Ok(clock.count_at(s)))
}

/// Returns how long one count lasts at `c`, i.e. 60 / tempo_at(c).
///
/// >>> from e8s._core.time import seconds_per_count
/// >>> from e8s.time.models import TimelineMode
/// >>> from e8s.time.timeline import new_timeline
/// >>> seconds_per_count(new_timeline(TimelineMode.COUNTS, 120.0), 3.0)
/// 0.5
#[pyfunction]
fn seconds_per_count(
    #[pyo3(from_py_with = read::timeline)] tl: Bound<'_, PyAny>,
    #[pyo3(from_py_with = read::count)] c: f64,
) -> PyResult<f64> {
    let c = in_range("seconds_per_count", c, COUNTS)?;
    let clock = clock_of(&tl)?;
    guard("seconds_per_count", || {
        core_clock::seconds_per_count(&clock, c)
    })
}

/// Renders a count as count, measure (when measures are on), m:ss.s and tempo.
///
/// >>> from e8s._core.time import describe_count
/// >>> from e8s.time.models import TimelineMode
/// >>> from e8s.time.timeline import new_timeline
/// >>> describe_count(new_timeline(TimelineMode.COUNTS, 120.0), 130.0)
/// 'count 130, 1:05.0, 120 cpm'
#[pyfunction]
fn describe_count(
    #[pyo3(from_py_with = read::timeline)] tl: Bound<'_, PyAny>,
    #[pyo3(from_py_with = read::count)] c: f64,
) -> PyResult<String> {
    if c.is_nan() {
        guard("describe_count", || require_finite(COUNTS, c))?;
    }
    let measure = measures::label_at(&tl, c)?.map(|label| label.measure.to_string());
    let c = in_range("describe_count", c, COUNTS)?;
    let clock = clock_of(&tl)?;
    guard("describe_count", || {
        core_describe::describe_count(&clock, c, measure.as_deref())
    })
}

/// Converts each value with `convert` after checking them all, then compiling the timeline.
fn batch<'py>(
    name: &'static str,
    tl: &Bound<'py, PyAny>,
    values: &[f64],
    what: &'static str,
    convert: fn(&core_clock::CompiledClock, &[f64]) -> CoreResult<Vec<f64>>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    guard(name, || {
        values
            .iter()
            .try_for_each(|&value| require_in_range(value, what).map(drop))
    })?;
    let clock = clock_of(tl)?;
    let converted = guard(name, || convert(&clock, values))?;
    Ok(PyArray1::from_vec(tl.py(), converted))
}

/// Converts counts to seconds since the show start, in order, as count_to_seconds converts
/// each; the timeline compiles once.
///
/// >>> from e8s._core.time import count_to_seconds_batch
/// >>> from e8s.time.models import TimelineMode
/// >>> from e8s.time.timeline import new_timeline
/// >>> count_to_seconds_batch(new_timeline(TimelineMode.COUNTS, 120.0), [2.0, 8.0]).tolist()
/// [1.0, 4.0]
#[pyfunction]
fn count_to_seconds_batch<'py>(
    #[pyo3(from_py_with = read::timeline)] tl: Bound<'py, PyAny>,
    counts: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    read::with_numbers(counts, COUNTS, |counts| {
        batch(
            "count_to_seconds_batch",
            &tl,
            counts,
            COUNTS,
            core_clock::count_to_seconds_batch,
        )
    })
}

/// Converts seconds since the show start to counts, in order, as seconds_to_count converts
/// each; the timeline compiles once.
///
/// >>> from e8s._core.time import seconds_to_count_batch
/// >>> from e8s.time.models import TimelineMode
/// >>> from e8s.time.timeline import new_timeline
/// >>> seconds_to_count_batch(new_timeline(TimelineMode.COUNTS, 120.0), [1.0, 4.0]).tolist()
/// [2.0, 8.0]
#[pyfunction]
fn seconds_to_count_batch<'py>(
    #[pyo3(from_py_with = read::timeline)] tl: Bound<'py, PyAny>,
    seconds: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    read::with_numbers(seconds, SECONDS, |seconds| {
        batch(
            "seconds_to_count_batch",
            &tl,
            seconds,
            SECONDS,
            core_clock::seconds_to_count_batch,
        )
    })
}

/// Returns the clock cache's `hits`, `misses` and live `entries`.
#[pyfunction(name = "_cache_stats")]
fn cache_stats() -> HashMap<&'static str, usize> {
    let stats = convert::cache_stats();
    HashMap::from([
        ("hits", stats.hits),
        ("misses", stats.misses),
        ("entries", stats.entries),
    ])
}

/// Adds every public function, class and constant of the time area, and the private hooks
/// `_cache_stats` and `_clock_from_flat`, to the `e8s._core.time` module.
///
/// # Errors
///
/// Returns the error of adding any of them.
pub fn add_all(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyCompiledClock>()?;
    module.add_function(wrap_pyfunction!(compile_clock, module)?)?;
    module.add_function(wrap_pyfunction!(tempo_at, module)?)?;
    module.add_function(wrap_pyfunction!(count_to_seconds, module)?)?;
    module.add_function(wrap_pyfunction!(seconds_to_count, module)?)?;
    module.add_function(wrap_pyfunction!(seconds_per_count, module)?)?;
    module.add_function(wrap_pyfunction!(describe_count, module)?)?;
    module.add_function(wrap_pyfunction!(count_to_seconds_batch, module)?)?;
    module.add_function(wrap_pyfunction!(seconds_to_count_batch, module)?)?;
    crate::add_hook(module, wrap_pyfunction!(cache_stats, module)?.as_any())?;
    crate::add_hook(module, wrap_pyfunction!(clock_from_flat, module)?.as_any())?;
    module.add("SECONDS_PER_MINUTE", SECONDS_PER_MINUTE)?;
    module.add("SECONDS_MODE_CPM", SECONDS_MODE_CPM)?;
    module.add("LOG1P_RATIO", LOG1P_RATIO)?;
    module.add("TENTHS_PER_SECOND", TENTHS_PER_SECOND)?;
    module.add("TENTHS_PER_MINUTE", TENTHS_PER_MINUTE)?;
    module.add("TEMPO_DISPLAY_DIGITS", TEMPO_DISPLAY_DIGITS)?;
    measures::add_functions(module)?;
    validate::add_functions(module)
}
