//! timeline.rs --- fuzz target for the flat timeline reader, the clock, the timeline checks and
//! the measure lookups after it: any numbers read into a timeline or fail with an error, any
//! timeline compiles or fails with an error, every conversion and description of a compiled
//! clock returns without a panic, the checks report on any timeline built from the numbers, and
//! any measure setting built from them labels and finds counts or fails with an error

#![no_main]

use e8s_core::base::text::StdText;
use e8s_core::time::clock::{
    CompiledClock, count_to_seconds, seconds_per_count, seconds_to_count, tempo_at,
};
use e8s_core::time::describe::describe_count;
use e8s_core::time::measures::{MeasureSetting, Measures, count_to_measure, measure_to_count};
use e8s_core::time::timeline::Timeline;
use e8s_core::time::validate::{
    AudioTrack, CheckedTimeline, Cue, Marker, MeasureLengths, validate_timeline,
};
use libfuzzer_sys::fuzz_target;

const F64_BYTES: usize = 8;
/// Counts and seconds every clock is asked about, beside the fuzzed numbers themselves.
const PROBES: [f64; 7] = [0.0, -0.0, 0.5, 1.0, 4.0, 1e9, f64::MAX];

/// Labels that repeat, so the duplicate checks see repeats.
const LABELS: [&str; 3] = ["a", "it's", "b"];

/// Checks a timeline whose markers, cues, audio, measures and length come from the numbers.
fn check(timeline: &Timeline, numbers: &[f64]) {
    let label = |index: usize| LABELS[index % LABELS.len()].to_owned();
    let pairs: Vec<(f64, f64)> = numbers
        .chunks_exact(2)
        .map(|pair| (pair[0], pair[1]))
        .collect();
    let checked = CheckedTimeline {
        timeline: timeline.clone(),
        markers: numbers
            .iter()
            .enumerate()
            .map(|(index, &at_count)| Marker {
                label: label(index),
                at_count,
            })
            .collect(),
        measures: numbers.first().map(|&counts_per_measure| MeasureLengths {
            counts_per_measure,
            changes: pairs.clone(),
            start_beyond_range: (counts_per_measure < 0.0).then(|| "9223372036854775808".to_owned()),
        }),
        cues: numbers
            .iter()
            .enumerate()
            .map(|(index, &estimated_seconds)| Cue {
                label: label(index),
                estimated_seconds,
            })
            .collect(),
        audio: pairs
            .iter()
            .enumerate()
            .map(|(index, &section)| AudioTrack {
                label: label(index),
                section: Some(section),
            })
            .collect(),
        total_counts: numbers.last().copied(),
    };
    let _ = validate_timeline(&checked, &StdText);
}

/// Labels the probes and numbers with measures built from the numbers, and finds them back.
fn measure(numbers: &[f64]) {
    let Some((&counts_per_measure, rest)) = numbers.split_first() else {
        return;
    };
    let setting = MeasureSetting {
        counts_per_measure,
        start_measure: rest.first().map_or(1, |&start| start as i64),
        changes: rest
            .chunks_exact(2)
            .map(|pair| (pair[0], pair[1]))
            .collect(),
    };
    let measures = Measures::compile(&setting);
    for &value in PROBES.iter().chain(numbers) {
        if let Ok(label) = count_to_measure(&measures, value) {
            let _ = measure_to_count(&measures, label.measure, label.count_in_measure);
        }
        let _ = measure_to_count(&measures, value as i64, value);
    }
}

/// Converts every probe and every fuzzed number both ways, reads tempos and describes counts.
fn convert(clock: &CompiledClock, numbers: &[f64]) {
    for &value in PROBES.iter().chain(numbers) {
        let _ = tempo_at(clock, value);
        let _ = seconds_per_count(clock, value);
        let _ = seconds_to_count(clock, value);
        let _ = describe_count(clock, value, None);
        if let Ok(seconds) = count_to_seconds(clock, value) {
            let _ = seconds_to_count(clock, seconds);
        }
        let _ = (
            clock.tempo_at(value),
            clock.seconds_at(value),
            clock.count_at(value),
        );
    }
}

fuzz_target!(|data: &[u8]| {
    let numbers: Vec<f64> = data
        .chunks_exact(F64_BYTES)
        .map(|chunk| {
            let mut bytes = [0_u8; F64_BYTES];
            bytes.copy_from_slice(chunk);
            f64::from_le_bytes(bytes)
        })
        .collect();
    measure(&numbers);
    let Ok(timeline) = Timeline::from_flat(&numbers) else {
        return;
    };
    check(&timeline, &numbers);
    let Ok(clock) = CompiledClock::compile(&timeline) else {
        return;
    };
    convert(&clock, &numbers);
});
