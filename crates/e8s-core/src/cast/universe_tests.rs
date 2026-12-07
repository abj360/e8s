//! universe_tests --- tests of resolving selector words and expressions against a universe

use super::evaluate::{OrderedSet, select};
use super::universe::{CastTable, SpotRow, Universe};
use crate::base::error::{ContextValue, CoreError, CoreResult};
use crate::base::error_codes::{ErrorCode, ErrorKind};
use crate::base::text::StdText;

/// Returns a built universe; a test universe never runs out of memory.
fn built(universe: CoreResult<Universe>) -> Universe {
    match universe {
        Ok(universe) => universe,
        Err(err) => unreachable!("a test universe failed to build: {err:?}"),
    }
}

fn bytes(texts: &[&str]) -> Vec<Vec<u8>> {
    texts.iter().map(|text| text.as_bytes().to_vec()).collect()
}

fn spot(id: &str, group: &str, tags: &[&str], shape: &str) -> SpotRow {
    SpotRow {
        id: id.as_bytes().to_vec(),
        group: group.as_bytes().to_vec(),
        tags: bytes(tags),
        shape: shape.as_bytes().to_vec(),
    }
}

/// Builds the cast of the Python select tests: trumpets, tubas and flags.
fn mixed_cast() -> CastTable {
    CastTable {
        groups: bytes(&["trumpets", "tubas", "flags"]),
        spots: vec![
            spot("T1", "trumpets", &["soloist"], "circle"),
            spot("T2", "trumpets", &[], "circle"),
            spot("T10", "trumpets", &[], "circle"),
            spot("TB1", "tubas", &[], "rectangle"),
            spot("flag-1", "flags", &[], "rectangle"),
            spot("flag-2", "flags", &["soloist"], "circle"),
        ],
        selections: vec![(b"front".to_vec(), bytes(&["T2", "flag-1"]))],
    }
}

fn cast_universe() -> Universe {
    let table = mixed_cast();
    let ids = table.spots.iter().map(|row| row.id.clone()).collect();
    built(Universe::new("cast".to_owned(), ids, Some(&table), None))
}

fn show_universe() -> Universe {
    let table = mixed_cast();
    let ids = table.spots.iter().map(|row| row.id.clone()).collect();
    let forms = vec![(b"arc1".to_vec(), bytes(&["T10", "T2", "T1", "ghost"]))];
    built(Universe::new(
        "show".to_owned(),
        ids,
        Some(&table),
        Some(forms),
    ))
}

fn picked(universe: &Universe, text: &str) -> CoreResult<Vec<String>> {
    Ok(select(&StdText, universe, text.as_bytes())?
        .into_iter()
        .map(|number| {
            String::from_utf8_lossy(universe.name(number).unwrap_or_default()).into_owned()
        })
        .collect())
}

fn names(texts: &[&str]) -> CoreResult<Vec<String>> {
    Ok(texts.iter().map(|&text| text.to_owned()).collect())
}

fn refusal(universe: &Universe, text: &str) -> CoreError {
    match picked(universe, text) {
        Ok(found) => unreachable!("{text:?} picked {found:?}"),
        Err(err) => err,
    }
}

#[test]
fn words_resolve_in_their_own_order() {
    let universe = cast_universe();
    assert_eq!(picked(&universe, "T2"), names(&["T2"]));
    assert_eq!(picked(&universe, "all").map(|found| found.len()), Ok(6));
    assert_eq!(picked(&universe, "T1-T10"), names(&["T1", "T2", "T10"]));
    assert_eq!(picked(&universe, "T*"), names(&["T1", "T2", "T10"]));
    assert_eq!(picked(&universe, "flag-*"), names(&["flag-1", "flag-2"]));
    assert_eq!(
        picked(&universe, "group:flags"),
        names(&["flag-1", "flag-2"])
    );
    assert_eq!(picked(&universe, "tag:soloist"), names(&["T1", "flag-2"]));
    assert_eq!(
        picked(&universe, "shape:rectangle"),
        names(&["TB1", "flag-1"])
    );
    assert_eq!(picked(&universe, "sel:front"), names(&["T2", "flag-1"]));
}

#[test]
fn operators_keep_the_left_order_then_new_right_ids() {
    let universe = cast_universe();
    assert_eq!(
        picked(&universe, "T* + TB1"),
        names(&["T1", "T2", "T10", "TB1"])
    );
    assert_eq!(
        picked(&universe, "all - T*"),
        names(&["TB1", "flag-1", "flag-2"])
    );
    assert_eq!(
        picked(&universe, "T10 + T1-T2 + T10"),
        names(&["T10", "T1", "T2"])
    );
    assert_eq!(
        picked(&universe, "(T10 + T2 + T1) & T*"),
        names(&["T10", "T2", "T1"])
    );
    assert_eq!(
        picked(&universe, "(T10 + T2 + T1) - T2"),
        names(&["T10", "T1"])
    );
    assert_eq!(picked(&universe, "T1 - T1 + T1"), names(&["T1"]));
}

#[test]
fn forms_keep_member_order_and_number_outside_ids_after_the_source() {
    let universe = show_universe();
    assert_eq!(
        picked(&universe, "form:arc1"),
        names(&["T10", "T2", "T1", "ghost"])
    );
    assert_eq!(picked(&universe, "form:arc1 - T*"), names(&["ghost"]));
    assert_eq!(universe.source_len(), 6);
    assert_eq!(universe.len(), 7);
}

#[test]
fn unknown_words_suggest_close_matches_at_their_position() {
    let err = refusal(&cast_universe(), "T1 + T3");
    assert_eq!(err.kind(), ErrorKind::UnknownRef);
    assert_eq!(err.message(), "unknown spot 'T3'");
    assert_eq!(err.hint(), "did you mean T2, T1, TB1?");
    assert_eq!(err.context()[0].1, ContextValue::Int(5));
    for text in ["group:drums", "tag:leader", "sel:back", "X*", "T1-T5"] {
        assert_eq!(
            refusal(&cast_universe(), text).code(),
            ErrorCode::UnknownRef,
            "{text}"
        );
    }
}

#[test]
fn kinds_a_source_cannot_answer_raise_schema_errors() {
    assert_eq!(
        refusal(&cast_universe(), "form:arc1").message(),
        "form: needs a Show or Set"
    );
    let set = built(Universe::new(
        "set".to_owned(),
        bytes(&["T1"]),
        None,
        Some(Vec::new()),
    ));
    assert_eq!(
        refusal(&set, "group:flags").hint(),
        "pass the Show or its Cast to select by group, tag, shape or sel"
    );
    assert_eq!(
        refusal(&cast_universe(), "shape:hexagon").message(),
        "unknown shape 'hexagon'"
    );
    assert_eq!(
        refusal(&cast_universe(), "bogus:x").message(),
        "unknown selector kind 'bogus'"
    );
}

#[test]
fn listed_ids_resolve_to_the_source_own_numbers() {
    let universe = show_universe();
    let listed: Vec<&[u8]> = vec![b"T2", b"T1"];
    assert_eq!(universe.check_ids(&StdText, &listed), Ok(vec![1, 0]));
    let Err(err) = universe.check_ids(&StdText, &[b"ghost".as_slice()]) else {
        unreachable!("an ID only a form names passed");
    };
    assert_eq!(err.message(), "unknown spot 'ghost' in the show");
}

#[test]
fn removals_compact_the_order_however_often_spots_leave_and_return() -> CoreResult<()> {
    let numbers: Vec<usize> = (0..50).collect();
    let mut left = OrderedSet::of(&numbers)?;
    let right = OrderedSet::of(&numbers[10..])?;
    for _ in 0..1_000 {
        left.difference(&right);
        assert!(left.marks() <= left.iter().count() + right.iter().count());
        left.union(&right)?;
    }
    assert!(left.marks() <= numbers.len());
    assert_eq!(left.iter().collect::<Vec<_>>(), numbers);
    Ok(())
}

#[test]
fn spots_removed_and_added_back_go_last_as_in_a_python_dict() -> CoreResult<()> {
    let universe = cast_universe();
    let picked = select(
        &StdText,
        &universe,
        b"all - T2 - flag-1 + T2 - T1 + T1 + flag-1",
    )?;
    assert_eq!(picked, vec![2, 3, 5, 1, 0, 4]);
    Ok(())
}

fn plain_universe() -> Universe {
    built(Universe::new(
        "cast".to_owned(),
        bytes(&["T1", "T2", "T3", "T4"]),
        None,
        None,
    ))
}

#[test]
fn removal_chains_past_a_compaction_keep_every_slot_in_step() -> CoreResult<()> {
    let universe = plain_universe();
    let picked = select(&StdText, &universe, b"all - T1 - T2 - T3 + T1 - T4")?;
    assert_eq!(picked, vec![0]);
    assert_eq!(
        select(&StdText, &universe, b"all - T1 - T2 - T3 - T4")?,
        Vec::<usize>::new()
    );
    let picked = select(
        &StdText,
        &universe,
        b"all - T1 - T2 - T3 + T1 + T2 - T4 - T1 + T3",
    )?;
    assert_eq!(picked, vec![1, 2]);
    Ok(())
}

/// Steps a xorshift generator, so the randomized test is the same on every run.
fn next(state: &mut u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state
}

fn drawn_numbers(state: &mut u64, span: u64) -> Vec<usize> {
    let count = next(state) % 6;
    (0..count)
        .filter_map(|_| usize::try_from(next(state) % span).ok())
        .collect()
}

/// Applies one operation to the plain model: an ordered list without repeats, as a dict holds.
fn model_step(model: &mut Vec<usize>, operation: u64, right: &[usize]) {
    match operation {
        0 => {
            for &number in right {
                if !model.contains(&number) {
                    model.push(number);
                }
            }
        }
        1 => model.retain(|number| !right.contains(number)),
        _ => model.retain(|number| right.contains(number)),
    }
}

#[test]
fn ordered_set_operations_match_a_dict_model_through_compactions() -> CoreResult<()> {
    let mut state: u64 = 0x2545_F491_4F6C_DD1D;
    let (mut compactions, mut removals_after_compaction) = (0, 0);
    for _ in 0..1_000 {
        let start = drawn_numbers(&mut state, 12);
        let mut set = OrderedSet::of(&start)?;
        let mut model = Vec::new();
        model_step(&mut model, 0, &start);
        let mut has_compacted = false;
        for _ in 0..60 {
            let operation = next(&mut state) % 3;
            let numbers = drawn_numbers(&mut state, 12);
            let right = OrderedSet::of(&numbers)?;
            let (marks_before, held_before) = (set.marks(), set.iter().count());
            match operation {
                0 => set.union(&right)?,
                1 => set.difference(&right),
                _ => set = set.intersection(&right)?,
            }
            if operation == 1 && set.iter().count() < held_before && has_compacted {
                removals_after_compaction += 1;
            }
            if operation == 1 && set.marks() < marks_before + held_before - set.iter().count() {
                compactions += 1;
                has_compacted = true;
            }
            if operation == 2 {
                has_compacted = false;
            }
            model_step(&mut model, operation, &numbers);
            assert_eq!(set.iter().collect::<Vec<_>>(), model);
        }
    }
    assert!(compactions > 100, "only {compactions} compactions");
    assert!(
        removals_after_compaction > 100,
        "only {removals_after_compaction} later removals"
    );
    Ok(())
}

#[test]
fn a_universe_past_the_memory_limit_raises_out_of_memory_not_an_abort() {
    let ids: Vec<Vec<u8>> = (0..140_000).map(|n| format!("T{n}").into_bytes()).collect();
    let Err(err) = Universe::new("cast".to_owned(), ids, None, None) else {
        unreachable!("140,000 numbers fit under the unit-test memory limit");
    };
    assert!(err.is_out_of_memory());
}
