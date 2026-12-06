//! validate --- binds the timeline checks, with each timeline's findings cached
//!
//! Contains:
//!     validate_timeline(): checks tempos, ramps, holds, markers, cues, measures and audio
//!     add_functions(): adds validate_timeline to a module

use std::sync::LazyLock;

use e8s_core::time::validate::{
    self as core_validate, AudioTrack, CheckedTimeline, Cue, Issue, Marker, MeasureLengths,
};
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyInt, PyString, PyTuple};

use super::convert::read_timeline;
use super::read;
use crate::base::host::run;
use crate::cache::PartCache;
use crate::errors::loaded;

const VALIDATION_MODULE: &str = "e8s.core.validation";

static FINDINGS: LazyLock<PartCache<Vec<Issue>>> = LazyLock::new(PartCache::new);

fn label(item: &Bound<'_, PyAny>) -> PyResult<String> {
    read::text(&item.getattr(intern!(item.py(), "label"))?, "label")
}

fn items<T>(
    tl: &Bound<'_, PyAny>,
    field: &Bound<'_, PyString>,
    read_item: impl Fn(&Bound<'_, PyAny>) -> PyResult<T>,
) -> PyResult<Vec<T>> {
    let mut found = Vec::new();
    for item in read::sequence(&tl.getattr(field)?, &field.to_string_lossy())? {
        found.push(read_item(&item?)?);
    }
    Ok(found)
}

/// Reads the digits of a setting's first measure number when it is an int past 64 bits; any
/// other value is left to the lookups, which refuse it, as the checks never read it before.
fn start_beyond_range(setting: &Bound<'_, PyAny>) -> PyResult<Option<String>> {
    let start = setting.getattr(intern!(setting.py(), "start_measure"))?;
    if !start.is_instance_of::<PyInt>() || start.extract::<i64>().is_ok() {
        return Ok(None);
    }
    Ok(Some(start.str()?.to_string()))
}

fn read_measures(tl: &Bound<'_, PyAny>) -> PyResult<Option<MeasureLengths>> {
    let py = tl.py();
    let setting = tl.getattr(intern!(py, "measures"))?;
    if setting.is_none() {
        return Ok(None);
    }
    Ok(Some(MeasureLengths {
        counts_per_measure: read::field_number(&setting, intern!(py, "counts_per_measure"))?,
        changes: read::pairs(&setting.getattr(intern!(py, "changes"))?, "changes")?,
        start_beyond_range: start_beyond_range(&setting)?,
    }))
}

fn read_section(track: &Bound<'_, PyAny>) -> PyResult<Option<(f64, f64)>> {
    let section = track.getattr(intern!(track.py(), "section"))?;
    if section.is_none() {
        return Ok(None);
    }
    read::pair(&section, "section").map(Some)
}

fn read_checked(tl: &Bound<'_, PyAny>) -> PyResult<CheckedTimeline> {
    let py = tl.py();
    Ok(CheckedTimeline {
        timeline: read_timeline(tl)?,
        markers: items(tl, intern!(py, "markers"), |marker| {
            Ok(Marker {
                label: label(marker)?,
                at_count: read::field_number(marker, intern!(py, "at_count"))?,
            })
        })?,
        measures: read_measures(tl)?,
        cues: items(tl, intern!(py, "cues"), |cue| {
            Ok(Cue {
                label: label(cue)?,
                estimated_seconds: read::field_number(cue, intern!(py, "estimated_seconds"))?,
            })
        })?,
        audio: items(tl, intern!(py, "audio"), |track| {
            Ok(AudioTrack {
                label: label(track)?,
                section: read_section(track)?,
            })
        })?,
        total_counts: read::optional_number(
            &tl.getattr(intern!(py, "total_counts"))?,
            "total_counts",
        )?,
    })
}

fn findings(part: &Bound<'_, PyAny>) -> PyResult<Vec<Issue>> {
    let checked = read_checked(part)?;
    run(part.py(), "validate_timeline", |host| {
        core_validate::validate_timeline(&checked, host)
    })
}

/// Checks a timeline and reports every structural problem as an issue.
///
/// A Timeline that passed its model's checks gets a report, never an error. A `tl` that is not a
/// Timeline, or one built without its checks (`Timeline.model_construct`) whose fields hold a
/// type the checks cannot read, such as a label that is not text or a mode outside
/// TimelineMode, raises SchemaError.
///
/// >>> from e8s._core.time import validate_timeline
/// >>> from e8s.time.models import TimelineMode
/// >>> from e8s.time.timeline import new_timeline
/// >>> validate_timeline(new_timeline(TimelineMode.COUNTS, 120.0)).ok
/// True
#[pyfunction]
fn validate_timeline<'py>(
    #[pyo3(from_py_with = read::timeline)] tl: Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let py = tl.py();
    let issues = FINDINGS.get_or_insert_with(&tl, findings)?;
    let validation = loaded(py, VALIDATION_MODULE)?;
    let issue_class = validation.getattr(intern!(py, "ValidationIssue"))?;
    let mut built = Vec::with_capacity(issues.len());
    for issue in issues.iter() {
        let fields = PyDict::new(py);
        fields.set_item(intern!(py, "level"), issue.level.value())?;
        fields.set_item(intern!(py, "code"), issue.code.as_str())?;
        fields.set_item(intern!(py, "where"), &issue.place)?;
        fields.set_item(intern!(py, "message"), &issue.message)?;
        fields.set_item(intern!(py, "hint"), &issue.hint)?;
        built.push(issue_class.call((), Some(&fields))?);
    }
    let report = PyDict::new(py);
    report.set_item(intern!(py, "issues"), PyTuple::new(py, built)?)?;
    validation
        .getattr(intern!(py, "ValidationReport"))?
        .call((), Some(&report))
}

/// Adds validate_timeline to the `e8s._core.time` module.
///
/// # Errors
///
/// Returns the error of adding it.
pub fn add_functions(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(validate_timeline, module)?)
}
