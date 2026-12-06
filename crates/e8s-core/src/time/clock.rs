//! clock --- converts counts to seconds and back through tempo sections, linear ramps and holds
//!
//! A timeline compiles once into a clock: its pieces and running totals, so each conversion is
//! a binary search. Compiling refuses the tempo and hold data the Python clock refused, with
//! the same exception class, code, message and hint.
//!
//! Contains:
//!     SECONDS_MODE_CPM: the tempo of a seconds-mode timeline with no tempo section
//!     CompiledClock: answers count and second lookups by binary search over a timeline's pieces
//!     CompiledClock.compile(): compiles a timeline into its clock
//!     require_in_range(): refuses a count or seconds that is NaN, infinite or negative
//!     tempo_at(): returns the tempo at a count, including ramps
//!     count_to_seconds(): converts a count to show seconds
//!     seconds_to_count(): converts show seconds to a count; during a hold returns its count
//!     seconds_per_count(): returns the length of one count at a count, for speed checks
//!     count_to_seconds_batch(), seconds_to_count_batch(): convert many values, in order

use std::collections::HashMap;

use super::pieces::{Piece, SECONDS_PER_MINUTE, py_min, section_pieces, split_at};
use super::timeline::{Hold, TempoSection, Timeline, TimelineMode};
use crate::base::numbers::py_float_repr;
use crate::base::{CoreError, CoreResult, ErrorCode, ErrorKind, require_finite};

/// The tempo of a seconds-mode timeline with no tempo section: one count per second.
pub const SECONDS_MODE_CPM: f64 = 60.0;
const NO_TEMPO_HINT: &str =
    "add a tempo with add_tempo(); in cue mode time cues with cue_to_seconds()";
const FIRST_TEMPO_HINT: &str = "add a tempo section at count 0";
const ORDER_HINT: &str = "keep tempo sections in increasing count order, one per count";
const MALFORMED_HINT: &str = "tempos must be positive and finite; give both ramp_to and \
     ramp_counts (> 0, finite) or neither";
const HOLD_RANGE_HINT: &str = "holds need a finite count >= 0 and finite seconds >= 0";
const HOLD_OVERLAP_HINT: &str =
    "merge them into one hold, or use add_hold(), which replaces the hold";
/// The context key of a malformed section's index; the binding replaces it with the section.
pub const MALFORMED_SECTION_KEY: &str = "section";

/// Holds a timeline's pieces and running totals, so each lookup is a binary search.
#[derive(Clone, Debug, PartialEq)]
pub struct CompiledClock {
    /// Ramp and steady pieces in count order, cut at every hold count.
    pieces: Vec<Piece>,
    /// Start count of each piece.
    starts: Vec<f64>,
    /// Hold seconds at each piece start; 0 where there is none.
    holds: Vec<f64>,
    /// Seconds before each piece's hold, so piece `i` ends at `elapsed[i + 1]`.
    elapsed: Vec<f64>,
}

/// Returns where `x` goes in sorted `a[lo..hi]`, before equal items, as Python's bisect_left.
fn bisect_left(a: &[f64], x: f64, mut lo: usize, mut hi: usize) -> usize {
    while lo < hi {
        let mid = usize::midpoint(lo, hi);
        if a[mid] < x { lo = mid + 1 } else { hi = mid }
    }
    lo
}

/// Returns where `x` goes in sorted `a`, after equal items, as Python's bisect_right.
fn bisect_right(a: &[f64], x: f64) -> usize {
    let (mut lo, mut hi) = (0, a.len());
    while lo < hi {
        let mid = usize::midpoint(lo, hi);
        if x < a[mid] { hi = mid } else { lo = mid + 1 }
    }
    lo
}

impl CompiledClock {
    /// Compiles a timeline into its clock, refusing tempo or hold data that cannot convert.
    ///
    /// # Errors
    ///
    /// Returns a TimeRangeError for a hold out of range, a TimelineError with code
    /// `HOLD_OVERLAP` for two holds at one count, and a TimelineError for a timeline without
    /// tempo outside seconds mode, a first section not at count 0, sections out of order or a
    /// malformed section (its context names the section's index under `section`).
    pub fn compile(tl: &Timeline) -> CoreResult<Self> {
        let holds = hold_seconds(&tl.holds)?;
        let pieces = pieces(tl)?;
        let hold_seconds: Vec<f64> = pieces
            .iter()
            .map(|piece| holds.get(&count_key(piece.start)).copied().unwrap_or(0.0))
            .collect();
        let mut elapsed = Vec::with_capacity(pieces.len());
        elapsed.push(0.0);
        let mut total = 0.0;
        for (piece, hold) in pieces.iter().zip(&hold_seconds).take(pieces.len() - 1) {
            total = total + hold + piece.seconds_to(piece.end);
            elapsed.push(total);
        }
        Ok(Self {
            starts: pieces.iter().map(|piece| piece.start).collect(),
            pieces,
            holds: hold_seconds,
            elapsed,
        })
    }

    /// Returns the piece at a Python index, where -1 is the last piece.
    fn piece(&self, index: usize) -> &Piece {
        let last = self.pieces.len() - 1;
        &self.pieces[index.checked_sub(1).unwrap_or(last)]
    }

    /// Returns the tempo of the piece holding count `c`.
    #[must_use]
    pub fn tempo_at(&self, c: f64) -> f64 {
        self.piece(bisect_right(&self.starts, c)).tempo_in(c)
    }

    /// Returns the show seconds at count `c`, with the holds before it.
    #[must_use]
    pub fn seconds_at(&self, c: f64) -> f64 {
        let Some(index) = bisect_left(&self.starts, c, 0, self.starts.len()).checked_sub(1) else {
            return 0.0;
        };
        let piece = &self.pieces[index];
        self.elapsed[index] + self.holds[index] + piece.seconds_to(py_min(c, piece.end))
    }

    /// Returns the count at show second `s`; during a hold, the hold's count.
    #[must_use]
    pub fn count_at(&self, s: f64) -> f64 {
        let last = self.pieces.len() - 1;
        let index = bisect_left(&self.elapsed, s, 1, last + 1) - 1;
        let piece = &self.pieces[index];
        let into = s - self.elapsed[index];
        if into <= self.holds[index] {
            return piece.start;
        }
        piece.count_after(into - self.holds[index])
    }
}

/// Keys a hold count as a Python dict keys a float: -0.0 and 0.0 are one key.
fn count_key(count: f64) -> u64 {
    if count == 0.0 {
        0.0_f64.to_bits()
    } else {
        count.to_bits()
    }
}

fn hold_seconds(holds: &[Hold]) -> CoreResult<HashMap<u64, f64>> {
    let mut totals = HashMap::with_capacity(holds.len());
    for hold in holds {
        let is_finite = hold.at_count.is_finite() && hold.seconds.is_finite();
        if !is_finite || hold.at_count < 0.0 || hold.seconds < 0.0 {
            let (at, seconds) = (py_float_repr(hold.at_count), py_float_repr(hold.seconds));
            return Err(CoreError::new(
                ErrorKind::TimeRange,
                ErrorCode::TimeRange,
                format!("hold at count {at} lasting {seconds}s is out of range"),
                HOLD_RANGE_HINT,
            )
            .with_context("at_count", hold.at_count)
            .with_context("seconds", hold.seconds));
        }
        if totals
            .insert(count_key(hold.at_count), hold.seconds)
            .is_some()
        {
            let at = py_float_repr(hold.at_count);
            return Err(CoreError::new(
                ErrorKind::Timeline,
                ErrorCode::HoldOverlap,
                format!("two holds share count {at}"),
                HOLD_OVERLAP_HINT,
            )
            .with_context("at_count", hold.at_count));
        }
    }
    Ok(totals)
}

static SECONDS_MODE_SECTION: TempoSection = TempoSection {
    at_count: 0.0,
    counts_per_minute: SECONDS_MODE_CPM,
    ramp_to: None,
    ramp_counts: None,
};

fn sections(tl: &Timeline) -> CoreResult<&[TempoSection]> {
    if tl.tempos.is_empty() && tl.mode == TimelineMode::Seconds {
        return Ok(std::slice::from_ref(&SECONDS_MODE_SECTION));
    }
    let Some(first) = tl.tempos.first() else {
        let mode = tl.mode.value();
        return Err(CoreError::new(
            ErrorKind::Timeline,
            ErrorCode::Timeline,
            format!("a {mode} timeline without tempo cannot convert counts"),
            NO_TEMPO_HINT,
        )
        .with_context("mode", mode));
    };
    if first.at_count != 0.0 {
        return Err(CoreError::new(
            ErrorKind::Timeline,
            ErrorCode::Timeline,
            format!(
                "first tempo starts at count {}, not 0",
                py_float_repr(first.at_count)
            ),
            FIRST_TEMPO_HINT,
        )
        .with_context("first_at_count", first.at_count));
    }
    let is_increasing = tl
        .tempos
        .windows(2)
        .all(|pair| pair[1].at_count > pair[0].at_count);
    if !is_increasing {
        let counts: Vec<f64> = tl.tempos.iter().map(|section| section.at_count).collect();
        let shown: Vec<String> = counts.iter().map(|&count| py_float_repr(count)).collect();
        return Err(CoreError::new(
            ErrorKind::Timeline,
            ErrorCode::Timeline,
            format!("tempo counts [{}] do not increase", shown.join(", ")),
            ORDER_HINT,
        )
        .with_context("at_counts", counts));
    }
    Ok(&tl.tempos)
}

fn require_valid_section(section: &TempoSection, index: usize) -> CoreResult<()> {
    let is_positive = |value: f64| value.is_finite() && value > 0.0;
    let problems = [
        section.ramp_to.is_some() != section.ramp_counts.is_some(),
        !(is_positive(section.counts_per_minute) && section.ramp_to.is_none_or(is_positive)),
        !section.ramp_counts.is_none_or(is_positive),
        !section.at_count.is_finite(),
    ];
    if problems.contains(&true) {
        return Err(CoreError::new(
            ErrorKind::Timeline,
            ErrorCode::Timeline,
            format!(
                "tempo section at count {} is malformed",
                py_float_repr(section.at_count)
            ),
            MALFORMED_HINT,
        )
        .with_context(
            MALFORMED_SECTION_KEY,
            i64::try_from(index).unwrap_or(i64::MAX),
        ));
    }
    Ok(())
}

/// Splits the timeline into ramp and steady pieces, cut at every hold count.
fn pieces(tl: &Timeline) -> CoreResult<Vec<Piece>> {
    let sections = sections(tl)?;
    let mut pieces = Vec::with_capacity(sections.len() * 2);
    for (index, section) in sections.iter().enumerate() {
        let next_start = sections
            .get(index + 1)
            .map_or(f64::INFINITY, |next| next.at_count);
        require_valid_section(section, index)?;
        pieces.extend(section_pieces(section, next_start));
    }
    let mut cuts: Vec<f64> = tl.holds.iter().map(|hold| hold.at_count).collect();
    cuts.sort_by(f64::total_cmp);
    cuts.dedup_by(|later, earlier| later == earlier);
    Ok(split_at(&pieces, &cuts))
}

/// Refuses a count or seconds that is NaN, infinite or before the show start.
///
/// # Errors
///
/// Returns a SchemaError for NaN and a TimeRangeError for an infinite or negative value; the
/// error names `what`, "counts" or "seconds".
pub fn require_in_range(value: f64, what: &'static str) -> CoreResult<f64> {
    if value.is_nan() {
        return require_finite(what, value);
    }
    if !value.is_finite() || value < 0.0 {
        return Err(CoreError::new(
            ErrorKind::TimeRange,
            ErrorCode::TimeRange,
            format!(
                "{what} {} is not a finite time at or after the show start",
                py_float_repr(value)
            ),
            format!("{what} are finite and start at 0, the show start"),
        )
        .with_context(what, value));
    }
    Ok(value)
}

/// Returns the tempo at a count; ramps change tempo linearly in counts.
///
/// ```text
/// >>> from e8s.time.models import TempoSection, Timeline, TimelineMode
/// >>> ramp = TempoSection(at_count=0.0, counts_per_minute=60.0, ramp_to=120.0, ramp_counts=60.0)
/// >>> tempo_at(Timeline(mode=TimelineMode.COUNTS, tempos=(ramp,)), 15.0)
/// 75.0
/// ```
///
/// # Errors
///
/// Returns the error of `require_in_range` for `c`.
pub fn tempo_at(clock: &CompiledClock, c: f64) -> CoreResult<f64> {
    Ok(clock.tempo_at(require_in_range(c, "counts")?))
}

/// Converts a count to seconds since the show start, adding holds before `c`.
///
/// A hold at count `h` counts toward every count after `h`, not toward `h` itself.
///
/// ```text
/// >>> from e8s.time.models import TimelineMode
/// >>> from e8s.time.timeline import new_timeline
/// >>> count_to_seconds(new_timeline(TimelineMode.COUNTS, 120.0), 8.0)
/// 4.0
/// ```
///
/// # Errors
///
/// Returns the error of `require_in_range` for `c`.
pub fn count_to_seconds(clock: &CompiledClock, c: f64) -> CoreResult<f64> {
    Ok(clock.seconds_at(require_in_range(c, "counts")?))
}

/// Converts seconds since the show start to a count; during a hold returns the hold's count.
///
/// ```text
/// >>> from e8s.time.models import TimelineMode
/// >>> from e8s.time.timeline import new_timeline
/// >>> seconds_to_count(new_timeline(TimelineMode.COUNTS, 120.0), 4.0)
/// 8.0
/// ```
///
/// # Errors
///
/// Returns the error of `require_in_range` for `s`.
pub fn seconds_to_count(clock: &CompiledClock, s: f64) -> CoreResult<f64> {
    Ok(clock.count_at(require_in_range(s, "seconds")?))
}

/// Returns how long one count lasts at `c`, i.e. 60 / tempo_at(c).
///
/// ```text
/// >>> from e8s.time.models import TimelineMode
/// >>> from e8s.time.timeline import new_timeline
/// >>> seconds_per_count(new_timeline(TimelineMode.COUNTS, 120.0), 3.0)
/// 0.5
/// ```
///
/// # Errors
///
/// Returns the error of `require_in_range` for `c`.
pub fn seconds_per_count(clock: &CompiledClock, c: f64) -> CoreResult<f64> {
    Ok(SECONDS_PER_MINUTE / tempo_at(clock, c)?)
}

/// Converts many counts to show seconds, in order, as count_to_seconds converts each.
///
/// # Errors
///
/// Returns the error of the first count `require_in_range` refuses.
pub fn count_to_seconds_batch(clock: &CompiledClock, counts: &[f64]) -> CoreResult<Vec<f64>> {
    counts.iter().map(|&c| count_to_seconds(clock, c)).collect()
}

/// Converts many show seconds to counts, in order, as seconds_to_count converts each.
///
/// # Errors
///
/// Returns the error of the first seconds `require_in_range` refuses.
pub fn seconds_to_count_batch(clock: &CompiledClock, seconds: &[f64]) -> CoreResult<Vec<f64>> {
    seconds
        .iter()
        .map(|&s| seconds_to_count(clock, s))
        .collect()
}
