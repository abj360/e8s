//! validate_tests --- tests that validate_timeline reports each structural problem by code

use super::*;
use crate::base::text::StdText;

fn tempo(at_count: f64, counts_per_minute: f64) -> TempoSection {
    TempoSection {
        at_count,
        counts_per_minute,
        ramp_to: None,
        ramp_counts: None,
    }
}

fn ramp(at_count: f64, ramp_to: Option<f64>, ramp_counts: Option<f64>) -> TempoSection {
    TempoSection {
        ramp_to,
        ramp_counts,
        ..tempo(at_count, 120.0)
    }
}

fn counts(tempos: Vec<TempoSection>) -> CheckedTimeline {
    CheckedTimeline {
        timeline: Timeline {
            mode: TimelineMode::Counts,
            tempos,
            holds: Vec::new(),
        },
        markers: Vec::new(),
        measures: None,
        cues: Vec::new(),
        audio: Vec::new(),
        total_counts: Some(64.0),
    }
}

fn steady() -> CheckedTimeline {
    counts(vec![tempo(0.0, 120.0)])
}

fn issues(tl: &CheckedTimeline) -> Vec<Issue> {
    validate_timeline(tl, &StdText).unwrap_or_default()
}

fn codes(tl: &CheckedTimeline) -> Vec<&'static str> {
    issues(tl).iter().map(|issue| issue.code.as_str()).collect()
}

fn holds(at_counts: &[f64]) -> CheckedTimeline {
    let mut tl = steady();
    tl.timeline.holds = at_counts
        .iter()
        .map(|&at_count| Hold {
            at_count,
            seconds: 1.0,
        })
        .collect();
    tl
}

fn marker(label: &str, at_count: f64) -> Marker {
    Marker {
        label: label.to_owned(),
        at_count,
    }
}

#[test]
fn a_clean_timeline_has_no_issues() {
    let mut tl = counts(vec![ramp(0.0, Some(140.0), Some(8.0)), tempo(16.0, 90.0)]);
    tl.markers = vec![marker("hit", 64.0)];
    tl.audio = vec![AudioTrack {
        label: "a".to_owned(),
        section: Some((0.0, 64.0)),
    }];
    assert_eq!(validate_timeline(&tl, &StdText), Ok(Vec::new()));
}

#[test]
fn tempo_checks_report_missing_start_order_and_sign() {
    assert_eq!(codes(&counts(Vec::new())), ["TEMPO_MISSING"]);
    let mut cues = counts(Vec::new());
    cues.timeline.mode = TimelineMode::Cues;
    assert_eq!(codes(&cues), Vec::<&str>::new());
    assert_eq!(codes(&counts(vec![tempo(4.0, 120.0)])), ["TEMPO_START"]);
    let unordered = counts(vec![
        tempo(0.0, 120.0),
        tempo(16.0, 120.0),
        tempo(8.0, 120.0),
    ]);
    assert_eq!(codes(&unordered), ["TEMPO_ORDER"]);
    assert_eq!(codes(&counts(vec![tempo(0.0, 0.0)])), ["TEMPO_NONPOSITIVE"]);
    assert_eq!(
        codes(&counts(vec![tempo(f64::NAN, 120.0)])),
        ["TEMPO_START"]
    );
}

#[test]
fn ramp_checks_report_incomplete_empty_and_cut_ramps() {
    assert_eq!(
        codes(&counts(vec![ramp(0.0, Some(140.0), None)])),
        ["RAMP_INCOMPLETE"]
    );
    assert_eq!(
        codes(&counts(vec![ramp(0.0, Some(140.0), Some(0.0))])),
        ["RAMP_LENGTH"]
    );
    assert_eq!(
        codes(&counts(vec![ramp(0.0, Some(140.0), Some(f64::NAN))])),
        ["RAMP_LENGTH"]
    );
    let cut = counts(vec![ramp(0.0, Some(140.0), Some(16.0)), tempo(8.0, 120.0)]);
    let found = issues(&cut);
    assert_eq!(found.len(), 1);
    assert_eq!(
        (found[0].level, found[0].code),
        (Level::Warning, ErrorCode::RampCut)
    );
    assert_eq!(found[0].message, "ramp is cut short by the section at 8");
}

#[test]
fn hold_overlaps_keep_the_count_first_written_and_sort_by_count() {
    let found = issues(&holds(&[8.0, -0.0, 8.0, 0.0, 2.0]));
    let places: Vec<(&str, &str)> = found
        .iter()
        .map(|issue| (issue.place.as_str(), issue.message.as_str()))
        .collect();
    assert_eq!(
        places,
        [
            ("hold at -0", "2 holds share one count"),
            ("hold at 8", "2 holds share one count")
        ]
    );
}

#[test]
fn nan_hold_counts_are_never_counted_together() {
    assert_eq!(codes(&holds(&[f64::NAN, f64::NAN])), Vec::<&str>::new());
    assert_eq!(codes(&holds(&[-1.0])), ["HOLD_NEGATIVE"]);
}

#[test]
fn label_checks_report_ranges_and_sorted_duplicates() {
    let mut tl = steady();
    tl.markers = vec![
        marker("b", 1.0),
        marker("it's", 99.0),
        marker("a", 2.0),
        marker("b", 3.0),
        marker("a", 4.0),
        marker("a", 5.0),
    ];
    let places: Vec<String> = issues(&tl).into_iter().map(|issue| issue.place).collect();
    assert_eq!(places, ["marker \"it's\"", "marker 'a'", "marker 'b'"]);
    tl.total_counts = None;
    let found = issues(&tl);
    assert_eq!(found.len(), 2);
    tl.markers = vec![marker("late", -1.0)];
    assert_eq!(issues(&tl)[0].hint, "use a count >= 0");
}

#[test]
fn audio_sections_must_be_ordered_and_inside_the_show() {
    let mut tl = steady();
    tl.audio = vec![AudioTrack {
        label: "a".to_owned(),
        section: Some((32.0, 1e16)),
    }];
    let found = issues(&tl);
    assert_eq!(
        found[0].message,
        "section (32.0, 1e+16) is not inside the show"
    );
}

#[test]
fn checks_report_in_their_order_and_measures_once() {
    let mut tl = counts(vec![tempo(4.0, 120.0)]);
    tl.audio = vec![AudioTrack {
        label: "a".to_owned(),
        section: Some((8.0, 4.0)),
    }];
    tl.measures = Some(MeasureLengths {
        counts_per_measure: -1.0,
        changes: vec![(-2.0, 0.0)],
        start_beyond_range: None,
    });
    tl.cues = vec![Cue {
        label: "c".to_owned(),
        estimated_seconds: -1.0,
    }];
    tl.timeline.holds = vec![Hold {
        at_count: 1.0,
        seconds: -1.0,
    }];
    assert_eq!(
        codes(&tl),
        [
            "TEMPO_START",
            "HOLD_NEGATIVE",
            "CUE_NEGATIVE",
            "MEASURE_LENGTH",
            "AUDIO_RANGE"
        ]
    );
}

#[test]
fn a_non_ascii_label_needs_a_host() {
    let mut tl = steady();
    tl.markers = vec![marker("é", 99.0)];
    assert_eq!(
        validate_timeline(&tl, &StdText).map_err(|err| err.code()),
        Err(ErrorCode::Schema)
    );
}

#[test]
fn a_start_measure_past_64_bits_is_reported_after_the_lengths() {
    let mut tl = steady();
    tl.measures = Some(MeasureLengths {
        counts_per_measure: 0.0,
        changes: Vec::new(),
        start_beyond_range: Some("1180591620717411303424".to_owned()),
    });
    let found = issues(&tl);
    assert_eq!(codes(&tl), ["MEASURE_LENGTH", "TIMELINE"]);
    assert_eq!(found[1].place, "measures");
    assert_eq!(
        found[1].message,
        "start_measure 1180591620717411303424 runs past the measure numbers a show can hold"
    );
    assert_eq!(found[1].hint, START_MEASURE_HINT);
}
