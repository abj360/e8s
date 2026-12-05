//! convert --- reads a Timeline model into a core timeline and caches its compiled clock
//!
//! Contains:
//!     clock_of(): returns the compiled clock of a Timeline, compiling it on a cache miss
//!     cache_stats(): returns the clock cache's hits, misses and live entries

use std::sync::{Arc, LazyLock};

use e8s_core::base::{ContextValue, CoreError, ErrorCode, ErrorKind};
use e8s_core::time::clock::{CompiledClock, MALFORMED_SECTION_KEY};
use e8s_core::time::timeline::{Hold, TempoSection, Timeline, TimelineMode};
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::cache::{CacheStats, PartCache};
use crate::errors::{guard, loaded, to_py_err};

const ERRORS_MODULE: &str = "e8s.core.errors";
const MODE_HINT: &str = "use a TimelineMode: counts, seconds or cues";

static CLOCKS: LazyLock<PartCache<CompiledClock>> = LazyLock::new(PartCache::new);

/// Returns the compiled clock of a Timeline, compiling it while the timeline lives.
///
/// # Errors
///
/// Returns the error of reading a field, or the error the clock raises for tempo or hold data
/// it cannot convert; a refused timeline caches nothing.
pub fn clock_of(timeline: &Bound<'_, PyAny>) -> PyResult<Arc<CompiledClock>> {
    CLOCKS.get_or_insert_with(timeline, compile)
}

/// Returns the clock cache's hits, misses and live entries.
pub fn cache_stats() -> CacheStats {
    CLOCKS.stats()
}

fn compile(part: &Bound<'_, PyAny>) -> PyResult<CompiledClock> {
    let timeline = read_timeline(part)?;
    match guard("compile_clock", || Ok(CompiledClock::compile(&timeline)))? {
        Ok(clock) => Ok(clock),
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

fn read_timeline(part: &Bound<'_, PyAny>) -> PyResult<Timeline> {
    let py = part.py();
    let value: String = part
        .getattr(intern!(py, "mode"))?
        .getattr(intern!(py, "value"))?
        .extract()?;
    let Some(mode) = TimelineMode::from_value(&value) else {
        let err = CoreError::new(
            ErrorKind::Schema,
            ErrorCode::Schema,
            format!("timeline mode {value:?} is not counts, seconds or cues"),
            MODE_HINT,
        )
        .with_context("mode", value);
        return Err(to_py_err(py, &err));
    };
    let mut tempos = Vec::new();
    for section in part.getattr(intern!(py, "tempos"))?.try_iter()? {
        let section = section?;
        tempos.push(TempoSection {
            at_count: section.getattr(intern!(py, "at_count"))?.extract()?,
            counts_per_minute: section
                .getattr(intern!(py, "counts_per_minute"))?
                .extract()?,
            ramp_to: section.getattr(intern!(py, "ramp_to"))?.extract()?,
            ramp_counts: section.getattr(intern!(py, "ramp_counts"))?.extract()?,
        });
    }
    let mut holds = Vec::new();
    for hold in part.getattr(intern!(py, "holds"))?.try_iter()? {
        let hold = hold?;
        holds.push(Hold {
            at_count: hold.getattr(intern!(py, "at_count"))?.extract()?,
            seconds: hold.getattr(intern!(py, "seconds"))?.extract()?,
        });
    }
    Ok(Timeline {
        mode,
        tempos,
        holds,
    })
}
