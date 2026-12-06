//! clock_tests --- tests of compiling a clock and converting counts and seconds with it

use super::clock::{
    CompiledClock, MALFORMED_SECTION_KEY, count_to_seconds, count_to_seconds_batch,
    require_in_range, seconds_per_count, seconds_to_count, seconds_to_count_batch, tempo_at,
};
use super::describe::describe_count;
use super::timeline::{Hold, TempoSection, Timeline, TimelineMode};
use crate::base::{ContextValue, CoreError, ErrorCode, ErrorKind};

const TOL: f64 = 1e-9;

fn section(at_count: f64, counts_per_minute: f64) -> TempoSection {
    TempoSection {
        at_count,
        counts_per_minute,
        ramp_to: None,
        ramp_counts: None,
    }
}

fn ramp(at_count: f64, from: f64, to: f64, counts: f64) -> TempoSection {
    TempoSection {
        at_count,
        counts_per_minute: from,
        ramp_to: Some(to),
        ramp_counts: Some(counts),
    }
}

fn counts(tempos: Vec<TempoSection>, holds: Vec<Hold>) -> Timeline {
    Timeline {
        mode: TimelineMode::Counts,
        tempos,
        holds,
    }
}

fn compiled(tl: &Timeline) -> CompiledClock {
    CompiledClock::compile(tl).unwrap_or_else(|err| unreachable!("{err}"))
}

fn refusal(tl: &Timeline) -> CoreError {
    CompiledClock::compile(tl).map_or_else(|err| err, |_| unreachable!("compiled"))
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= TOL
}

#[test]
fn constant_tempo_converts_both_ways() {
    let clock = compiled(&counts(vec![section(0.0, 120.0)], vec![]));
    assert_eq!(count_to_seconds(&clock, 8.0), Ok(4.0));
    assert_eq!(seconds_to_count(&clock, 4.0), Ok(8.0));
    assert_eq!(seconds_per_count(&clock, 3.0), Ok(0.5));
    assert_eq!(count_to_seconds(&clock, 0.0), Ok(0.0));
}

#[test]
fn holds_pause_counts_and_invert_to_their_count() {
    let held = vec![Hold {
        at_count: 4.0,
        seconds: 1.0,
    }];
    let clock = compiled(&counts(vec![section(0.0, 120.0)], held));
    assert_eq!(count_to_seconds(&clock, 4.0), Ok(2.0));
    assert_eq!(count_to_seconds(&clock, 8.0), Ok(5.0));
    for s in [2.0, 2.5, 3.0] {
        assert_eq!(seconds_to_count(&clock, s), Ok(4.0));
    }
}

#[test]
fn ramps_split_at_holds_and_round_trip() {
    let tl = counts(
        vec![ramp(0.0, 60.0, 120.0, 16.0), section(24.0, 90.0)],
        vec![Hold {
            at_count: 8.0,
            seconds: 2.0,
        }],
    );
    let clock = compiled(&tl);
    for c in [0.0, 3.5, 8.0, 8.5, 16.0, 20.0, 24.0, 30.0] {
        let back = count_to_seconds(&clock, c).and_then(|s| seconds_to_count(&clock, s));
        assert!(back.is_ok_and(|back| close(back, c)), "{c}");
    }
    assert_eq!(tempo_at(&clock, 8.0), Ok(90.0));
    assert_eq!(tempo_at(&clock, 30.0), Ok(90.0));
}

#[test]
fn seconds_mode_without_tempo_counts_one_per_second() {
    let tl = Timeline {
        mode: TimelineMode::Seconds,
        tempos: vec![],
        holds: vec![],
    };
    let clock = compiled(&tl);
    assert_eq!(count_to_seconds(&clock, 10.0), Ok(10.0));
    assert_eq!(tempo_at(&clock, 3.0), Ok(60.0));
}

#[test]
fn batches_convert_in_order_and_stop_at_the_first_refusal() {
    let clock = compiled(&counts(vec![section(0.0, 120.0)], vec![]));
    assert_eq!(
        count_to_seconds_batch(&clock, &[2.0, 8.0]),
        Ok(vec![1.0, 4.0])
    );
    assert_eq!(
        seconds_to_count_batch(&clock, &[1.0, 4.0]),
        Ok(vec![2.0, 8.0])
    );
    let refused = count_to_seconds_batch(&clock, &[1.0, -1.0, f64::NAN]).map_err(|e| e.code());
    assert_eq!(refused, Err(ErrorCode::TimeRange));
}

#[test]
fn nan_is_a_schema_error_and_negative_or_infinite_a_time_range_error() {
    let nan = require_in_range(f64::NAN, "counts").map_err(|err| (err.kind(), err.code()));
    assert_eq!(nan, Err((ErrorKind::Schema, ErrorCode::Schema)));
    for value in [-0.5, f64::INFINITY, f64::NEG_INFINITY] {
        let refused = require_in_range(value, "seconds").map_err(|err| err.kind());
        assert_eq!(refused, Err(ErrorKind::TimeRange), "{value}");
    }
    let message = require_in_range(-1.0, "counts").map_err(|err| err.message().to_owned());
    assert_eq!(
        message,
        Err("counts -1.0 is not a finite time at or after the show start".to_owned())
    );
}

#[test]
fn compile_refuses_what_the_python_clock_refuses() {
    let no_tempo = Timeline {
        mode: TimelineMode::Cues,
        tempos: vec![],
        holds: vec![],
    };
    assert_eq!(
        refusal(&no_tempo).message(),
        "a cues timeline without tempo cannot convert counts"
    );
    let late = counts(vec![section(4.0, 120.0)], vec![]);
    assert_eq!(
        refusal(&late).message(),
        "first tempo starts at count 4.0, not 0"
    );
    let unsorted = counts(
        vec![
            section(0.0, 120.0),
            section(16.0, 60.0),
            section(8.0, 240.0),
        ],
        vec![],
    );
    assert_eq!(
        refusal(&unsorted).message(),
        "tempo counts [0.0, 16.0, 8.0] do not increase"
    );
    let overlap = Hold {
        at_count: 4.0,
        seconds: 1.0,
    };
    let overlapping = counts(vec![section(0.0, 120.0)], vec![overlap, overlap]);
    assert_eq!(refusal(&overlapping).code(), ErrorCode::HoldOverlap);
    let negative = Hold {
        at_count: -1.0,
        seconds: 1.0,
    };
    let out_of_range = counts(vec![section(0.0, 120.0)], vec![negative]);
    assert_eq!(refusal(&out_of_range).kind(), ErrorKind::TimeRange);
}

#[test]
fn compile_names_the_index_of_a_malformed_section() {
    let half_ramp = TempoSection {
        ramp_to: Some(140.0),
        ..section(16.0, 120.0)
    };
    for bad in [
        section(16.0, 0.0),
        section(16.0, f64::NAN),
        ramp(16.0, 120.0, f64::INFINITY, 4.0),
        ramp(16.0, 120.0, 90.0, -4.0),
        half_ramp,
    ] {
        let err = refusal(&counts(vec![section(0.0, 120.0), bad], vec![]));
        assert_eq!(err.message(), "tempo section at count 16.0 is malformed");
        let context = err.context().to_vec();
        assert_eq!(
            context,
            vec![(MALFORMED_SECTION_KEY.into(), ContextValue::Int(1))]
        );
    }
}

#[test]
fn hold_at_minus_zero_is_the_hold_at_zero() {
    let held = vec![Hold {
        at_count: -0.0,
        seconds: 3.0,
    }];
    let clock = compiled(&counts(vec![section(0.0, 60.0)], held));
    assert_eq!(count_to_seconds(&clock, 1.0), Ok(4.0));
    assert_eq!(seconds_to_count(&clock, 2.0), Ok(0.0));
}

#[test]
fn speeding_ramp_past_e_709_stays_finite() {
    let clock = compiled(&counts(vec![ramp(0.0, 1e-3, 1e306, 4.0)], vec![]));
    for c in [2.0, 4.0, 5.0] {
        let seconds = count_to_seconds(&clock, c);
        assert!(seconds.as_ref().is_ok_and(|s| s.is_finite()), "{c}");
        let back = seconds.and_then(|s| seconds_to_count(&clock, s));
        assert!(back.is_ok_and(|back| close(back, c)), "{c}");
    }
}

#[test]
fn describe_count_renders_count_time_and_tempo() {
    let clock = compiled(&counts(vec![section(0.0, 120.0)], vec![]));
    let text = describe_count(&clock, 130.0, None);
    assert_eq!(text.as_deref(), Ok("count 130, 1:05.0, 120 cpm"));
    let measured = describe_count(&clock, 9.0, Some("3"));
    assert_eq!(measured.as_deref(), Ok("count 9 (m. 3), 0:04.5, 120 cpm"));
    let tenths = describe_count(&clock, 12.3456789, None);
    assert_eq!(tenths.as_deref(), Ok("count 12.3457, 0:06.2, 120 cpm"));
}
