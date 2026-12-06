//! validate --- reports structural problems in a timeline as issues, not errors
//!
//! Contains:
//!     Level: whether an issue blocks (`error`) or only informs (`warning`)
//!     Issue: one finding, as `e8s.core.validation.ValidationIssue` holds it
//!     Marker, Cue, AudioTrack: the fields of each item the checks read
//!     MeasureLengths: the measure lengths and change counts the checks read
//!     CheckedTimeline: every timeline field the checks read, unchecked
//!     validate_timeline(): checks tempos, ramps, holds, markers, cues, measures and audio

use std::cmp::Ordering;

use crate::base::numbers::py_float_repr;
use crate::base::text::{TextHost, str_repr};
use crate::base::{CoreResult, ErrorCode};

use super::describe::py_general;
use super::timeline::{Hold, TempoSection, Timeline, TimelineMode};

const USED_TWICE: &str = "label is used twice";
const RENAME_ONE: &str = "rename one";
const START_MEASURE_HINT: &str =
    "use a start_measure from -9223372036854775808 to 9223372036854775807";

/// Says whether an issue blocks (`error`) or only informs (`warning`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Level {
    /// The issue blocks.
    Error,
    /// The issue only informs.
    Warning,
}

impl Level {
    /// Returns the level's stored value, as `ValidationIssue.level` holds it.
    #[must_use]
    pub const fn value(self) -> &'static str {
        match self {
            Self::Error => "error",
            Self::Warning => "warning",
        }
    }
}

/// Describes one structural problem, as `e8s.core.validation.ValidationIssue` holds it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Issue {
    /// Whether the issue blocks or only informs.
    pub level: Level,
    /// Stable issue code.
    pub code: ErrorCode,
    /// Location, e.g. `tempo at 8` or `marker 'hit'`.
    pub place: String,
    /// What is wrong.
    pub message: String,
    /// What would make it valid.
    pub hint: String,
}

impl Issue {
    /// Creates an issue that blocks.
    #[must_use]
    pub fn error(
        code: ErrorCode,
        place: impl Into<String>,
        message: impl Into<String>,
        hint: impl Into<String>,
    ) -> Self {
        Self {
            level: Level::Error,
            code,
            place: place.into(),
            message: message.into(),
            hint: hint.into(),
        }
    }

    /// Creates an issue that only informs.
    #[must_use]
    pub fn warning(
        code: ErrorCode,
        place: impl Into<String>,
        message: impl Into<String>,
        hint: impl Into<String>,
    ) -> Self {
        Self {
            level: Level::Warning,
            ..Self::error(code, place, message, hint)
        }
    }
}

/// Names one moment of the timeline, as the checks read `e8s.time.models.Marker`.
#[derive(Clone, Debug, PartialEq)]
pub struct Marker {
    /// Name of the moment.
    pub label: String,
    /// Count where it happens.
    pub at_count: f64,
}

/// Describes one cue-mode moment, as the checks read `e8s.time.models.Cue`.
#[derive(Clone, Debug, PartialEq)]
pub struct Cue {
    /// Name of the cue.
    pub label: String,
    /// Estimated duration.
    pub estimated_seconds: f64,
}

/// Describes one playback track, as the checks read `e8s.time.models.AudioTrack`.
#[derive(Clone, Debug, PartialEq)]
pub struct AudioTrack {
    /// Name of the track.
    pub label: String,
    /// (start, end) counts the track covers, or None for the whole show.
    pub section: Option<(f64, f64)>,
}

/// Holds the measure lengths and change counts of `e8s.time.models.MeasureSetting`, and its
/// first measure number when that does not fit in 64 bits.
#[derive(Clone, Debug, PartialEq)]
pub struct MeasureLengths {
    /// Measure length from count 0.
    pub counts_per_measure: f64,
    /// (count, new length) pairs.
    pub changes: Vec<(f64, f64)>,
    /// The decimal digits of a first measure number past 64 bits, which every measure lookup
    /// refuses; None when it fits.
    pub start_beyond_range: Option<String>,
}

/// Holds every timeline field the checks read, in stored order and unchecked, so a timeline
/// built without its model's checks is reported, never refused.
#[derive(Clone, Debug, PartialEq)]
pub struct CheckedTimeline {
    /// Mode, tempo sections and holds.
    pub timeline: Timeline,
    /// Named moments.
    pub markers: Vec<Marker>,
    /// Measure lengths, or None when measures are off.
    pub measures: Option<MeasureLengths>,
    /// Cue-mode moments.
    pub cues: Vec<Cue>,
    /// Playback tracks.
    pub audio: Vec<AudioTrack>,
    /// Length of the show in counts, when known.
    pub total_counts: Option<f64>,
}

impl CheckedTimeline {
    fn in_show(&self, c: f64) -> bool {
        c >= 0.0 && self.total_counts.is_none_or(|total| c <= total)
    }
}

fn duplicates<'a>(labels: impl Iterator<Item = &'a str>) -> Vec<&'a str> {
    let mut sorted: Vec<&str> = labels.collect();
    sorted.sort_unstable();
    let mut repeated: Vec<&str> = Vec::new();
    for pair in sorted.windows(2) {
        if let [before, after] = pair
            && before == after
            && repeated.last() != Some(before)
        {
            repeated.push(before);
        }
    }
    repeated
}

fn tempo_place(at_count: f64) -> CoreResult<String> {
    Ok(format!("tempo at {}", py_general(at_count)?))
}

fn tempo_order_issues(tl: &Timeline) -> CoreResult<Vec<Issue>> {
    let Some(first) = tl.tempos.first() else {
        if tl.mode != TimelineMode::Counts {
            return Ok(Vec::new());
        }
        return Ok(vec![Issue::error(
            ErrorCode::TempoMissing,
            "timeline",
            "counts mode has no tempo",
            "add a tempo",
        )]);
    };
    let mut issues = Vec::new();
    if first.at_count != 0.0 {
        issues.push(Issue::error(
            ErrorCode::TempoStart,
            tempo_place(first.at_count)?,
            "first tempo does not start at count 0",
            "add a tempo section at count 0",
        ));
    }
    for pair in tl.tempos.windows(2) {
        if let [before, after] = pair
            && after.at_count <= before.at_count
        {
            issues.push(Issue::error(
                ErrorCode::TempoOrder,
                tempo_place(after.at_count)?,
                format!("follows the section at {}", py_general(before.at_count)?),
                "keep tempo sections in increasing count order, one per count",
            ));
        }
    }
    Ok(issues)
}

fn section_issue(section: &TempoSection, next_start: Option<f64>) -> CoreResult<Option<Issue>> {
    let place = tempo_place(section.at_count)?;
    let ramp_tempo = section.ramp_to.is_none_or(|tempo| tempo > 0.0);
    if !(section.counts_per_minute > 0.0 && ramp_tempo) {
        return Ok(Some(Issue::error(
            ErrorCode::TempoNonpositive,
            place,
            "tempo is not positive",
            "use tempos > 0",
        )));
    }
    if section.ramp_to.is_none() != section.ramp_counts.is_none() {
        return Ok(Some(Issue::error(
            ErrorCode::RampIncomplete,
            place,
            "ramp needs ramp_to and ramp_counts",
            "give both ramp fields or neither",
        )));
    }
    let Some(ramp_counts) = section.ramp_counts else {
        return Ok(None);
    };
    if ramp_counts.partial_cmp(&0.0) != Some(Ordering::Greater) {
        return Ok(Some(Issue::error(
            ErrorCode::RampLength,
            place,
            "ramp has no length",
            "use ramp_counts > 0",
        )));
    }
    let Some(next_start) = next_start else {
        return Ok(None);
    };
    if section.at_count + ramp_counts > next_start {
        return Ok(Some(Issue::warning(
            ErrorCode::RampCut,
            place,
            format!(
                "ramp is cut short by the section at {}",
                py_general(next_start)?
            ),
            "shorten the ramp or move the next section",
        )));
    }
    Ok(None)
}

fn tempo_issues(tl: &Timeline) -> CoreResult<Vec<Issue>> {
    let next_starts = tl
        .tempos
        .iter()
        .skip(1)
        .map(|section| Some(section.at_count));
    let section_issues = tl
        .tempos
        .iter()
        .zip(next_starts.chain([None]))
        .map(|(section, next_start)| section_issue(section, next_start))
        .collect::<CoreResult<Vec<_>>>()?;
    let mut issues = tempo_order_issues(tl)?;
    issues.extend(section_issues.into_iter().flatten());
    Ok(issues)
}

fn hold_place(at_count: f64) -> CoreResult<String> {
    Ok(format!("hold at {}", py_general(at_count)?))
}

/// Orders two counts that are not NaN, keeping 0.0 and -0.0 equal as Python does.
fn count_order(before: &f64, after: &f64) -> Ordering {
    if before < after {
        Ordering::Less
    } else if before > after {
        Ordering::Greater
    } else {
        Ordering::Equal
    }
}

/// Counts the holds at each count, keeping the count first written for equal ones (0.0 and
/// -0.0 are one count, as in a Python dict), in increasing count order.
///
/// A NaN count equals nothing, so it is never counted with another hold.
fn hold_counts(holds: &[Hold]) -> Vec<(f64, usize)> {
    let mut counts: Vec<f64> = holds
        .iter()
        .map(|hold| hold.at_count)
        .filter(|at| !at.is_nan())
        .collect();
    counts.sort_by(count_order);
    let mut grouped: Vec<(f64, usize)> = Vec::new();
    for at in counts {
        match grouped.last_mut() {
            Some((first, seen)) if *first == at => *seen += 1,
            _ => grouped.push((at, 1)),
        }
    }
    grouped
}

fn hold_issues(holds: &[Hold]) -> CoreResult<Vec<Issue>> {
    let mut issues = Vec::new();
    for hold in holds
        .iter()
        .filter(|hold| hold.at_count < 0.0 || hold.seconds < 0.0)
    {
        issues.push(Issue::error(
            ErrorCode::HoldNegative,
            hold_place(hold.at_count)?,
            "hold has a negative count or length",
            "use a count >= 0 and seconds >= 0",
        ));
    }
    for (at, seen) in hold_counts(holds).into_iter().filter(|&(_, seen)| seen > 1) {
        issues.push(Issue::error(
            ErrorCode::HoldOverlap,
            hold_place(at)?,
            format!("{seen} holds share one count"),
            "merge them into one hold",
        ));
    }
    Ok(issues)
}

fn marker_issues(tl: &CheckedTimeline, host: &dyn TextHost) -> CoreResult<Vec<Issue>> {
    let mut issues = Vec::new();
    for marker in tl
        .markers
        .iter()
        .filter(|marker| !tl.in_show(marker.at_count))
    {
        let hint = match tl.total_counts {
            Some(total) => format!("use a count from 0 to {}", py_general(total)?),
            None => "use a count >= 0".to_owned(),
        };
        issues.push(Issue::error(
            ErrorCode::MarkerRange,
            format!("marker {}", str_repr(host, &marker.label)?),
            format!("count {} is outside the show", py_general(marker.at_count)?),
            hint,
        ));
    }
    for label in duplicates(tl.markers.iter().map(|marker| marker.label.as_str())) {
        issues.push(Issue::error(
            ErrorCode::MarkerDuplicate,
            format!("marker {}", str_repr(host, label)?),
            USED_TWICE,
            RENAME_ONE,
        ));
    }
    Ok(issues)
}

fn cue_issues(tl: &CheckedTimeline, host: &dyn TextHost) -> CoreResult<Vec<Issue>> {
    let mut issues = Vec::new();
    for cue in tl.cues.iter().filter(|cue| cue.estimated_seconds < 0.0) {
        issues.push(Issue::error(
            ErrorCode::CueNegative,
            format!("cue {}", str_repr(host, &cue.label)?),
            "estimated duration is negative",
            "estimate 0 seconds or more",
        ));
    }
    for label in duplicates(tl.cues.iter().map(|cue| cue.label.as_str())) {
        issues.push(Issue::error(
            ErrorCode::CueDuplicate,
            format!("cue {}", str_repr(host, label)?),
            USED_TWICE,
            RENAME_ONE,
        ));
    }
    Ok(issues)
}

fn audio_issues(tl: &CheckedTimeline, host: &dyn TextHost) -> CoreResult<Vec<Issue>> {
    let mut issues = Vec::new();
    for track in &tl.audio {
        let Some((start, end)) = track.section else {
            continue;
        };
        if start < end && tl.in_show(start) && tl.in_show(end) {
            continue;
        }
        issues.push(Issue::error(
            ErrorCode::AudioRange,
            format!("audio {}", str_repr(host, &track.label)?),
            format!(
                "section ({}, {}) is not inside the show",
                py_float_repr(start),
                py_float_repr(end)
            ),
            "use a (start, end) section with start < end, both inside the show",
        ));
    }
    for label in duplicates(tl.audio.iter().map(|track| track.label.as_str())) {
        issues.push(Issue::error(
            ErrorCode::AudioDuplicate,
            format!("audio {}", str_repr(host, label)?),
            USED_TWICE,
            RENAME_ONE,
        ));
    }
    Ok(issues)
}

fn measure_issues(measures: Option<&MeasureLengths>) -> Vec<Issue> {
    let Some(measures) = measures else {
        return Vec::new();
    };
    let mut issues = Vec::new();
    let mut lengths = std::iter::once(measures.counts_per_measure)
        .chain(measures.changes.iter().map(|&(_, length)| length));
    let mut starts = measures.changes.iter().map(|&(at, _)| at);
    if !(lengths.all(|length| length > 0.0) && starts.all(|at| at >= 0.0)) {
        issues.push(Issue::error(
            ErrorCode::MeasureLength,
            "measures",
            "a measure length or change count is invalid",
            "use lengths > 0 and change counts >= 0",
        ));
    }
    if let Some(digits) = &measures.start_beyond_range {
        issues.push(Issue::error(
            ErrorCode::Timeline,
            "measures",
            format!("start_measure {digits} runs past the measure numbers a show can hold"),
            START_MEASURE_HINT,
        ));
    }
    issues
}

/// Checks a timeline and reports every structural problem as an issue.
///
/// A timeline read from a checked Timeline model gets a report, never an error; the binding
/// raises SchemaError before this runs for a field it cannot read.
///
/// ```text
/// >>> from e8s.time.models import TimelineMode
/// >>> from e8s.time.timeline import new_timeline
/// >>> validate_timeline(new_timeline(TimelineMode.COUNTS, 120.0)).ok
/// True
/// ```
///
/// Issues come in the order of the checks: tempos, holds, markers, cues, measures, audio.
///
/// # Errors
///
/// Returns the host's error when it cannot write a non-ASCII label as Python's `repr` does.
pub fn validate_timeline(tl: &CheckedTimeline, host: &dyn TextHost) -> CoreResult<Vec<Issue>> {
    let mut issues = tempo_issues(&tl.timeline)?;
    issues.extend(hold_issues(&tl.timeline.holds)?);
    issues.extend(marker_issues(tl, host)?);
    issues.extend(cue_issues(tl, host)?);
    issues.extend(measure_issues(tl.measures.as_ref()));
    issues.extend(audio_issues(tl, host)?);
    Ok(issues)
}

#[cfg(test)]
#[path = "validate_tests.rs"]
mod tests;
