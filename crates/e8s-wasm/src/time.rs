//! time --- the wasm exports of the time area: the clock's batch conversion
//!
//! Contains:
//!     count_to_seconds_batch(): converts counts to show seconds on a flat-encoded timeline

use e8s_core::time::clock::{self, CompiledClock};
use e8s_core::time::timeline::Timeline;
use wasm_bindgen::prelude::*;

/// Converts counts to show seconds, in order, on a timeline given in its flat encoding.
///
/// The flat encoding is the one `Timeline::from_flat` reads: the mode code, the section count,
/// four numbers per section (NaN for a missing ramp value), the hold count and two numbers per
/// hold. The timeline compiles once per call.
///
/// # Errors
///
/// Throws a JavaScript `Error` with the core error's text for a malformed encoding, a timeline
/// the clock cannot convert, or a count that is NaN, infinite or negative.
#[wasm_bindgen(js_name = countToSecondsBatch)]
pub fn count_to_seconds_batch(timeline: &[f64], counts: &[f64]) -> Result<Vec<f64>, JsError> {
    let timeline = Timeline::from_flat(timeline)?;
    let compiled = CompiledClock::compile(&timeline)?;
    Ok(clock::count_to_seconds_batch(&compiled, counts)?)
}
