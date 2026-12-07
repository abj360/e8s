//! grammar_tests --- tests of the selection tokens, the parser, its refusals and v1 rewriting

use super::grammar::{VALID_FORMS, parse_selector};
use super::normalize::{is_label_dependent, normalize_v1_selector};
use crate::base::caps::MAX_DEPTH;
use crate::base::error::{ContextValue, CoreError, CoreResult};
use crate::base::error_codes::ErrorCode;
use crate::base::text::StdText;

fn program(text: &str) -> CoreResult<Vec<String>> {
    let (expr, tokens, parsed) = parse_selector(&StdText, text.as_bytes())?;
    Ok(parsed
        .program
        .iter()
        .map(|&index| {
            let token = tokens[index];
            String::from_utf8_lossy(expr.slice(token.start, token.end)).into_owned()
        })
        .collect())
}

fn refusal(text: &str) -> CoreError {
    match program(text) {
        Ok(found) => unreachable!("{text:?} parsed as {found:?}"),
        Err(err) => err,
    }
}

fn position(err: &CoreError) -> Option<i64> {
    err.context().iter().find_map(|(key, value)| match value {
        ContextValue::Int(at) if key == "position" => Some(*at),
        _ => None,
    })
}

fn normalized(text: &str) -> CoreResult<String> {
    Ok(
        normalize_v1_selector(&StdText, text.as_bytes())?.map_or_else(
            || text.to_owned(),
            |bytes| String::from_utf8_lossy(&bytes).into_owned(),
        ),
    )
}

#[test]
fn programs_list_words_and_operators_in_postfix_order() {
    assert_eq!(
        program("T1 - (T2 + T10) - TB1"),
        Ok(["T1", "T2", "T10", "+", "-", "TB1", "-"]
            .map(String::from)
            .to_vec())
    );
    assert_eq!(
        program("(T1 + T2) & T3"),
        Ok(["T1", "T2", "+", "T3", "&"].map(String::from).to_vec())
    );
    assert_eq!(program("T1-T2"), Ok(vec!["T1-T2".to_owned()]));
    assert_eq!(program("((T1)+(T2))&(T2)").map(|found| found.len()), Ok(5));
}

#[test]
fn bad_tokens_report_their_position_and_the_valid_forms() {
    for (text, at) in [
        ("T1 + ", 5),
        ("T1 T2", 3),
        ("(T1", 3),
        ("T1)", 2),
        ("- T1", 0),
        ("", 0),
        ("T1+T2-T10", 2),
    ] {
        let err = refusal(text);
        assert_eq!(position(&err), Some(at), "{text}");
        assert_eq!(err.hint(), VALID_FORMS, "{text}");
        assert_eq!(err.code(), ErrorCode::Schema, "{text}");
    }
    assert_eq!(refusal("T1 T2").message(), "expected an operator, got 'T2'");
    assert_eq!(refusal("- T1").message(), "unexpected '-'");
    assert_eq!(
        refusal("T1 +T2").message(),
        "operator '+' must be separated by spaces or parentheses"
    );
    assert_eq!(refusal("(T1").message(), "expression ended, expected )");
}

#[test]
fn mixed_operators_name_both_readings() {
    for (text, at, readings) in [
        ("T1 + T2 & T2", 8, "write (T1 + T2) & T2 or T1 + (T2 & T2)"),
        (
            "all - T1 & T2",
            9,
            "write (all - T1) & T2 or all - (T1 & T2)",
        ),
        ("T2 & T2 + T1", 8, "write (T2 & T2) + T1 or T2 & (T2 + T1)"),
        (
            "T* & (T1 + T2 - T10 & T1)",
            20,
            "write (T1 + T2 - T10) & T1 or T1 + T2 - (T10 & T1)",
        ),
        (
            "T1 + T2 & (T2 + T1)",
            8,
            "write (T1 + T2) & (T2 + T1) or T1 + (T2 & (T2 + T1))",
        ),
        ("T1 + T2 &", 8, "write (T1 + T2) & ... or T1 + (T2 & ...)"),
    ] {
        let err = refusal(text);
        assert_eq!(err.code(), ErrorCode::MixedOperators, "{text}");
        assert_eq!(position(&err), Some(at), "{text}");
        assert_eq!(err.hint(), readings, "{text}");
    }
}

#[test]
fn tokens_past_the_memory_limit_raise_out_of_memory_not_an_abort() {
    let words = "T1 + ".repeat(100_000);
    let err = refusal(&format!("{words}T1"));
    assert!(err.is_out_of_memory());
}

#[test]
fn nesting_stops_at_the_depth_cap() {
    let depth = usize::try_from(MAX_DEPTH).unwrap_or(0);
    let at_cap = format!("{}T1{}", "(".repeat(depth), ")".repeat(depth));
    assert_eq!(program(&at_cap), Ok(vec!["T1".to_owned()]));
    let err = refusal(&format!("({at_cap})"));
    assert_eq!(
        err.message(),
        "nesting depth would need 65, over the cap of 64"
    );
}

#[test]
fn deep_nesting_raises_schema_error_not_a_panic() {
    let depth = 10_000;
    let err = refusal(&format!("{}T1{}", "(".repeat(depth), ")".repeat(depth)));
    assert_eq!(err.code(), ErrorCode::Schema);
    assert!(err.message().starts_with("nesting depth would need"));
}

#[test]
fn text_over_the_character_cap_is_refused_before_tokenizing() {
    let err = refusal(&"T1 ".repeat(1_000_000));
    assert!(
        err.message()
            .starts_with("expression characters would need 3000000")
    );
}

#[test]
fn non_ascii_text_without_unicode_tables_fails_closed() {
    assert!(program("T1 + \u{e9}").is_err());
    assert_eq!(
        program("T1 + T2"),
        Ok(["T1", "T2", "+"].map(String::from).to_vec())
    );
}

#[test]
fn v1_text_gets_the_parentheses_of_its_left_to_right_reading() {
    for (stored, expected) in [
        ("T1 + T2 & T2", "(T1 + T2) & T2"),
        ("T1+T2&T2", "(T1 + T2) & T2"),
        ("T1+T2-T10", "T1 + T2-T10"),
        ("T1 -T2", "T1 - T2"),
        ("T1 + T2 & T10 - T1", "((T1 + T2) & T10) - T1"),
        ("(T1)+(T2)&(T2)", "((T1) + (T2)) & (T2)"),
        ("T* & (T1 + T2 & T10)", "T* & ((T1 + T2) & T10)"),
        ("tag:soloist&T*", "tag:soloist & T*"),
        ("T1  +  T2", "T1  +  T2"),
    ] {
        assert_eq!(normalized(stored), Ok(expected.to_owned()), "{stored}");
    }
    for stored in ["", "T1 +", "(T1", "T1)", "T1 T2", "+ T1", "T1 +-T2", "()"] {
        assert!(normalized(stored).is_err(), "{stored}");
    }
}

#[test]
fn label_dependence_follows_the_words() {
    let dependent = |text: &str| is_label_dependent(&StdText, text.as_bytes());
    assert_eq!(dependent("T1-T4 + group:flags"), Ok(true));
    assert_eq!(dependent("T*"), Ok(true));
    assert_eq!(dependent("group:flags - tag:soloist"), Ok(false));
    assert_eq!(dependent("all"), Ok(false));
    assert!(dependent("T1+T2").is_err());
}
