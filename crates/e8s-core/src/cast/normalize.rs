//! normalize --- reads selector text without a show: v1 rewriting and label dependence
//!
//! Contains:
//!     ALL_WORD: the word that names every spot
//!     KIND_SEPARATOR: the character between a word's kind and its name
//!     normalize_v1_selector(): rewrites stored v1 selector text into v2 grammar, same meaning
//!     is_label_dependent(): reports whether an expression names spots by their labels

use super::grammar::{Expression, TokenKind, is_glued, parse, parse_selector, tokenize, tokens};
use crate::base::error::CoreResult;
use crate::base::text::TextHost;
use crate::geo::alloc::{extend, push, vec_for};

const REWRITTEN: &str = "rewritten selector bytes";
const MARKS: &str = "added parentheses";

/// The word that names every spot.
pub const ALL_WORD: &[u8] = b"all";
/// The character between a word's kind and its name, as in `group:trumpets`.
pub const KIND_SEPARATOR: u8 = b':';

/// Rewrites selector text stored before format 2 into v2 grammar with the same meaning.
///
/// Stored text could glue `+`, `&` and a leading `-` to words, and its operators combined left
/// to right at one precedence. Glued operators get spaces, and each level that mixes `&` with
/// `+` or `-` gets the parentheses of that left-to-right reading.
///
/// Returns None for text v2 already reads the same way, which stays as it is.
///
/// # Errors
///
/// Returns the SchemaError of text that never parsed, or of text over MAX_TEXT_CHARS
/// characters.
pub fn normalize_v1_selector(host: &dyn TextHost, bytes: &[u8]) -> CoreResult<Option<Vec<u8>>> {
    let expr = Expression::new(bytes)?;
    let found = tokens(host, &expr)?;
    let parsed = parse(host, &expr, &found, true)?;
    let mut is_glued_text = false;
    for token in &found {
        if token.kind.is_operator() && is_glued(host, &expr, token.start)? {
            is_glued_text = true;
            break;
        }
    }
    if !is_glued_text && parsed.opens.is_empty() {
        return Ok(None);
    }
    let mut opens = vec_for(found.len(), MARKS)?;
    opens.resize(found.len(), 0_usize);
    let mut closes = vec_for(found.len(), MARKS)?;
    closes.resize(found.len(), 0_usize);
    for &index in &parsed.opens {
        opens[index] += 1;
    }
    for &index in &parsed.closes {
        closes[index] += 1;
    }
    let mut text = vec_for(bytes.len(), REWRITTEN)?;
    for (index, token) in found.iter().enumerate() {
        extend(
            &mut text,
            std::iter::repeat_n(b')', closes[index]),
            REWRITTEN,
        )?;
        extend(
            &mut text,
            std::iter::repeat_n(b'(', opens[index]),
            REWRITTEN,
        )?;
        let written = expr.slice(token.start, token.end);
        if token.kind.is_operator() {
            push(&mut text, b' ', REWRITTEN)?;
            extend(&mut text, written.iter().copied(), REWRITTEN)?;
            push(&mut text, b' ', REWRITTEN)?;
        } else {
            extend(&mut text, written.iter().copied(), REWRITTEN)?;
        }
    }
    parse_selector(host, &text)?;
    Ok(Some(text))
}

/// Reports whether an expression names spots by label (IDs, ranges or prefixes).
///
/// Such expressions change meaning when spots are relabeled; group, form, tag, shape, sel and
/// `all` words do not.
///
/// # Errors
///
/// Returns the SchemaError of text over MAX_TEXT_CHARS characters or of a glued operator.
pub fn is_label_dependent(host: &dyn TextHost, bytes: &[u8]) -> CoreResult<bool> {
    let expr = Expression::new(bytes)?;
    Ok(tokenize(host, &expr)?.iter().any(|token| {
        let word = expr.slice(token.start, token.end);
        token.kind == TokenKind::Word && word != ALL_WORD && !word.contains(&KIND_SEPARATOR)
    }))
}
