//! measures_tests --- tests of measure labels, measure lookups and the refusals of bad settings

use super::*;

fn compiled(counts_per_measure: f64, start_measure: i64, changes: &[(f64, f64)]) -> Measures {
    Measures::compile(&MeasureSetting {
        counts_per_measure,
        start_measure,
        changes: changes.to_vec(),
    })
}

fn label(measure: i64, count_in_measure: f64) -> CoreResult<MeasureLabel> {
    Ok(MeasureLabel {
        measure,
        count_in_measure,
    })
}

fn code<T>(result: CoreResult<T>) -> Option<ErrorCode> {
    result.err().map(|err| err.code())
}

#[test]
fn count_to_measure_is_one_based() {
    let four = compiled(4.0, 1, &[]);
    assert_eq!(count_to_measure(&four, 0.0), label(1, 1.0));
    assert_eq!(count_to_measure(&four, 3.5), label(1, 4.5));
    assert_eq!(count_to_measure(&four, 4.0), label(2, 1.0));
    assert_eq!(count_to_measure(&four, 130.0), label(33, 3.0));
    assert_eq!(count_to_measure(&four, -0.0), label(1, 1.0));
}

#[test]
fn changes_start_new_measures_on_and_off_the_beat() {
    let on = compiled(4.0, 1, &[(16.0, 3.0)]);
    assert_eq!(count_to_measure(&on, 15.0), label(4, 4.0));
    assert_eq!(count_to_measure(&on, 16.0), label(5, 1.0));
    assert_eq!(count_to_measure(&on, 19.0), label(6, 1.0));
    assert_eq!(measure_to_count(&on, 6, 1.0), Ok(19.0));
    let mid = compiled(4.0, 1, &[(18.0, 3.0)]);
    assert_eq!(count_to_measure(&mid, 17.0), label(5, 2.0));
    assert_eq!(count_to_measure(&mid, 18.0), label(6, 1.0));
    assert_eq!(measure_to_count(&mid, 7, 2.0), Ok(22.0));
    let pickup = compiled(4.0, 0, &[]);
    assert_eq!(count_to_measure(&pickup, 5.0), label(1, 2.0));
}

#[test]
fn measure_to_count_refuses_counts_a_measure_does_not_hold() {
    let four = compiled(4.0, 1, &[]);
    assert_eq!(
        code(measure_to_count(&four, 0, 1.0)),
        Some(ErrorCode::TimeRange)
    );
    assert_eq!(
        code(measure_to_count(&four, 2, 0.5)),
        Some(ErrorCode::TimeRange)
    );
    assert_eq!(
        code(measure_to_count(&four, 2, 5.0)),
        Some(ErrorCode::TimeRange)
    );
    assert_eq!(
        code(measure_to_count(&four, 2, f64::NAN)),
        Some(ErrorCode::Schema)
    );
    let short = compiled(4.0, 1, &[(18.0, 3.0)]);
    let refused = measure_to_count(&short, 5, 4.0).map_err(|err| err.message().to_owned());
    assert_eq!(
        refused,
        Err("measure 5 ends at count 18.0, before count 4.0".to_owned())
    );
}

#[test]
fn count_to_measure_refuses_counts_before_the_start_and_nan() {
    let four = compiled(4.0, 1, &[]);
    let refused = count_to_measure(&four, -1.0).map_err(|err| err.message().to_owned());
    assert_eq!(
        refused,
        Err("count -1.0 is before the show start".to_owned())
    );
    assert_eq!(
        code(count_to_measure(&four, f64::NAN)),
        Some(ErrorCode::Schema)
    );
}

#[test]
fn compile_refuses_settings_that_cannot_be_numbered() {
    for (length, changes) in [
        (0.0, vec![]),
        (-4.0, vec![]),
        (f64::NAN, vec![]),
        (f64::INFINITY, vec![]),
        (4.0, vec![(8.0, 3.0), (4.0, 5.0)]),
        (4.0, vec![(8.0, 3.0), (8.0, 5.0)]),
        (4.0, vec![(-1.0, 3.0)]),
        (4.0, vec![(4.0, 0.0)]),
    ] {
        let measures = compiled(length, 1, &changes);
        assert_eq!(
            code(count_to_measure(&measures, 4.0)),
            Some(ErrorCode::MeasureLength)
        );
        assert_eq!(
            code(measure_to_count(&measures, 2, 1.0)),
            Some(ErrorCode::MeasureLength)
        );
        assert_eq!(
            code(measure_to_count(&measures, 0, 1.0)),
            Some(ErrorCode::TimeRange)
        );
    }
}

#[test]
fn measure_numbers_past_64_bits_are_refused() {
    let tiny = compiled(1e-300, 1, &[]);
    assert_eq!(
        code(count_to_measure(&tiny, 1e300)),
        Some(ErrorCode::Timeline)
    );
    assert_eq!(
        code(count_to_measure(&compiled(4.0, 1, &[]), f64::INFINITY)),
        Some(ErrorCode::Timeline)
    );
    let late = compiled(1e-300, i64::MAX - 1, &[(1.0, 4.0)]);
    assert_eq!(
        late.segments.map_err(|err| err.code()),
        Err(ErrorCode::Timeline)
    );
    let last = compiled(4.0, i64::MAX, &[]);
    assert_eq!(count_to_measure(&last, 1.0), label(i64::MAX, 2.0));
    assert_eq!(
        code(count_to_measure(&last, 4.0)),
        Some(ErrorCode::Timeline)
    );
}

#[test]
fn measure_to_count_spans_the_whole_range_of_measure_numbers() {
    let first = compiled(4.0, i64::MIN, &[]);
    let far = measure_to_count(&first, i64::MAX, 1.0);
    assert_eq!(
        far,
        Ok(((i128::from(i64::MAX) - i128::from(i64::MIN)) as f64) * 4.0)
    );
}

#[test]
fn refusal_hints_write_lengths_as_python_g_does() {
    let thirds = compiled(1.0 / 3.0, 1, &[]);
    let hint = measure_to_count(&thirds, 2, 2.0).map_err(|err| err.hint().to_owned());
    assert_eq!(
        hint,
        Err("use a count from 1 up to but not including 1.33333".to_owned())
    );
}
