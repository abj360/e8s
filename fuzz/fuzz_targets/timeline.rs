//! timeline.rs --- fuzz target for the flat timeline reader and the clock after it: any numbers
//! read into a timeline or fail with an error, any timeline compiles or fails with an error, and
//! every conversion and description of a compiled clock returns without a panic

#![no_main]

use e8s_core::time::clock::{
    CompiledClock, count_to_seconds, seconds_per_count, seconds_to_count, tempo_at,
};
use e8s_core::time::describe::describe_count;
use e8s_core::time::timeline::Timeline;
use libfuzzer_sys::fuzz_target;

const F64_BYTES: usize = 8;
/// Counts and seconds every clock is asked about, beside the fuzzed numbers themselves.
const PROBES: [f64; 7] = [0.0, -0.0, 0.5, 1.0, 4.0, 1e9, f64::MAX];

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
    let Ok(timeline) = Timeline::from_flat(&numbers) else {
        return;
    };
    let Ok(clock) = CompiledClock::compile(&timeline) else {
        return;
    };
    convert(&clock, &numbers);
});
