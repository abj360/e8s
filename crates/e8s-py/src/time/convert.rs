//! convert --- reads a Timeline model into a core timeline and caches its compiled clock
//!
//! Contains:
//!     Compiled: holds a timeline's core fields and the clock compiled from them
//!     clock_of(): returns the compiled clock of a Timeline, compiling it on a cache miss
//!     cache_stats(): returns the clock cache's hits, misses and live entries
//!     read_timeline(): reads the mode, tempo sections and holds of a Timeline model

use std::ops::Deref;
use std::sync::{Arc, LazyLock};

use e8s_core::base::{ContextValue, CoreError, CoreResult, ErrorCode, ErrorKind};
use e8s_core::time::clock::{CompiledClock, MALFORMED_SECTION_KEY};
use e8s_core::time::timeline::{Hold, TempoSection, Timeline, TimelineMode};
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyString};

use super::read;
use crate::base::host::repr_of;
use crate::cache::{CacheStats, PartCache};
use crate::errors::{guard, loaded, to_py_err};

const ERRORS_MODULE: &str = "e8s.core.errors";
const MODE_HINT: &str = "use a TimelineMode: counts, seconds or cues";

/// Holds a timeline's core fields and the clock compiled from them, so the clock can be rebuilt
/// from the fields alone; it reads as its clock.
pub struct Compiled {
    /// The timeline fields the clock was compiled from.
    pub timeline: Timeline,
    /// The clock compiled from them.
    pub clock: CompiledClock,
}

impl Compiled {
    /// Compiles a core timeline into its clock, keeping the timeline beside it.
    ///
    /// # Errors
    ///
    /// Returns the error the clock raises for tempo or hold data it cannot convert.
    pub fn new(timeline: Timeline) -> CoreResult<Self> {
        let clock = CompiledClock::compile(&timeline)?;
        Ok(Self { timeline, clock })
    }
}

impl Deref for Compiled {
    type Target = CompiledClock;

    fn deref(&self) -> &CompiledClock {
        &self.clock
    }
}

static CLOCKS: LazyLock<PartCache<Compiled>> = LazyLock::new(PartCache::new);

/// Returns the compiled clock of a Timeline, compiling it while the timeline lives.
///
/// # Errors
///
/// Returns the error of reading a field, or the error the clock raises for tempo or hold data
/// it cannot convert; a refused timeline caches nothing.
pub fn clock_of(timeline: &Bound<'_, PyAny>) -> PyResult<Arc<Compiled>> {
    CLOCKS.get_or_insert_with(timeline, compile)
}

/// Returns the clock cache's hits, misses and live entries.
pub fn cache_stats() -> CacheStats {
    CLOCKS.stats()
}

fn compile(part: &Bound<'_, PyAny>) -> PyResult<Compiled> {
    let timeline = read_timeline(part)?;
    match guard("compile_clock", || Ok(Compiled::new(timeline)))? {
        Ok(compiled) => Ok(compiled),
        Err(err) => Err(refusal(part, &err)?),
    }
}

/// Builds the e8s exception of a refused timeline; a malformed section's context holds the
/// section's fields, as the Python clock reported it, instead of its index.
fn refusal(part: &Bound<'_, PyAny>, err: &CoreError) -> PyResult<PyErr> {
    let py = part.py();
    let raised = to_py_err(py, err);
    let index = err.context().iter().find_map(|(key, value)| match value {
        ContextValue::Int(index) if key == MALFORMED_SECTION_KEY => Some(*index),
        _ => None,
    });
    let Some(index) = index else {
        return Ok(raised);
    };
    let section = part
        .getattr(intern!(py, "tempos"))?
        .get_item(index)?
        .call_method0(intern!(py, "_dumped"))?;
    let context = PyDict::new(py);
    context.set_item(MALFORMED_SECTION_KEY, section)?;
    let bounded = loaded(py, ERRORS_MODULE)?
        .getattr(intern!(py, "bounded_context"))?
        .call1((context,))?;
    raised
        .value(py)
        .getattr(intern!(py, "context"))?
        .cast::<PyDict>()?
        .set_item(
            MALFORMED_SECTION_KEY,
            bounded.get_item(MALFORMED_SECTION_KEY)?,
        )?;
    Ok(raised)
}

/// Reads a timeline's mode; a value that is not one of the mode texts, text or not, gets the
/// hint that names them.
fn read_mode(part: &Bound<'_, PyAny>) -> PyResult<TimelineMode> {
    let py = part.py();
    let value = part.getattr(intern!(py, "mode"))?;
    if value.is_instance_of::<PyString>()
        && let Some(mode) = TimelineMode::from_value(&read::text(&value, "mode")?)
    {
        return Ok(mode);
    }
    let shown = repr_of(&value);
    let err = CoreError::new(
        ErrorKind::Schema,
        ErrorCode::Schema,
        format!("timeline mode {shown} is not counts, seconds or cues"),
        MODE_HINT,
    )
    .with_context("mode", shown);
    Err(to_py_err(py, &err))
}

/// Reads the mode, tempo sections and holds of a Timeline model, refusing an unknown mode.
///
/// # Errors
///
/// Returns a SchemaError for an unknown mode, or the error of reading a field.
pub fn read_timeline(part: &Bound<'_, PyAny>) -> PyResult<Timeline> {
    let py = part.py();
    let mode = read_mode(part)?;
    let mut tempos = Vec::new();
    for section in read::sequence(&part.getattr(intern!(py, "tempos"))?, "tempos")? {
        let section = section?;
        tempos.push(TempoSection {
            at_count: read::field_number(&section, intern!(py, "at_count"))?,
            counts_per_minute: read::field_number(&section, intern!(py, "counts_per_minute"))?,
            ramp_to: read::optional_number(&section.getattr(intern!(py, "ramp_to"))?, "ramp_to")?,
            ramp_counts: read::optional_number(
                &section.getattr(intern!(py, "ramp_counts"))?,
                "ramp_counts",
            )?,
        });
    }
    let mut holds = Vec::new();
    for hold in read::sequence(&part.getattr(intern!(py, "holds"))?, "holds")? {
        let hold = hold?;
        holds.push(Hold {
            at_count: read::field_number(&hold, intern!(py, "at_count"))?,
            seconds: read::field_number(&hold, intern!(py, "seconds"))?,
        });
    }
    Ok(Timeline {
        mode,
        tempos,
        holds,
    })
}
