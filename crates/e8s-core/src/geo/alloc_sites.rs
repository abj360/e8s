//! alloc_sites --- forces the out-of-memory error at each SVG, stroke, font and layout list
//! whose size comes from input, through the unit tests' `TEST_LIMIT_BYTES`
//!
//! Contains:
//!     path_tokens_past_the_limit_are_refused: tokenizing reserves its tokens fallibly
//!     path_pieces_past_the_limit_are_refused: the path builder grows its pieces fallibly
//!     stroke_samples_past_the_limit_are_refused: sampling reserves 9 points per piece fallibly
//!     parsed_strokes_past_the_limit_are_refused: a font check reserves its parsed strokes
//!     laid_glyphs_past_the_limit_are_refused: text layout reserves one entry per placed glyph

use super::alloc::TEST_LIMIT_BYTES;
use super::font_strokes::sample_subpaths;
use super::fonts::check_font_strokes;
use super::native::SvgPiece;
use super::numeric::Point;
use super::svg::{Subpath, parse_path};
use super::svg_tokens::Token;
use super::text_layout::{LayoutFrame, LayoutGlyph, Placed, lay_out_strokes};
use crate::base::CoreResult;
use crate::base::text::StdText;

/// The fewest items of `T` one vector cannot hold within `TEST_LIMIT_BYTES`.
const fn past_limit<T>() -> usize {
    TEST_LIMIT_BYTES / size_of::<T>() + 1
}

fn parsed(d: &str) -> CoreResult<Vec<Subpath>> {
    let chars: Vec<char> = d.chars().collect();
    parse_path(&StdText, &chars)
}

/// Asserts that `result` is the out-of-memory error of the list named `what`.
fn assert_refused<T>(result: CoreResult<T>, what: &str) {
    let Err(err) = result else {
        unreachable!("a list of {what} over the test limit was kept");
    };
    assert!(err.is_out_of_memory(), "{err}");
    assert!(err.message().contains(what), "{err}");
}

#[test]
fn path_tokens_past_the_limit_are_refused() {
    let d = format!("M{}", " 0".repeat(past_limit::<Token>()));
    assert_refused(parsed(&d), "path data tokens");
}

#[test]
fn path_pieces_past_the_limit_are_refused() {
    let pieces = past_limit::<SvgPiece>();
    assert!(2 * (pieces + 4) * size_of::<Token>() < TEST_LIMIT_BYTES);
    let d = format!("M0 0 H{}", " 1 0".repeat(pieces.div_ceil(2)));
    assert_refused(parsed(&d), "path pieces");
}

#[test]
fn stroke_samples_past_the_limit_are_refused() -> CoreResult<()> {
    let pieces = past_limit::<Point>() / 9 + 1;
    let subpaths = parsed(&format!("M0 0 H{}", " 1 0".repeat(pieces.div_ceil(2))))?;
    assert_refused(sample_subpaths(&subpaths), "stroke samples");
    Ok(())
}

#[test]
fn parsed_strokes_past_the_limit_are_refused() {
    let strokes = vec!["M0 0".to_owned(); past_limit::<Vec<Subpath>>()];
    let glyphs = [("I".to_owned(), strokes)];
    assert_refused(
        check_font_strokes(&StdText, "demo", &glyphs),
        "parsed strokes",
    );
}

#[test]
fn laid_glyphs_past_the_limit_are_refused() -> CoreResult<()> {
    let glyph = LayoutGlyph {
        char: "I".to_owned(),
        font: "demo".to_owned(),
        scale: 0.001,
        strokes: vec!["M0 0 L0 1".to_owned()],
    };
    let placed: Vec<Placed> = vec![(0, 0, 0.0); past_limit::<Vec<u8>>()];
    let frame = LayoutFrame {
        at: [0.0, 0.0],
        rotation: 0.0,
        origins: vec![[0.0, 0.0]],
        height: 1.0,
        letter_spacing: 0.0,
        line_spacing: 1.2,
    };
    assert_refused(
        lay_out_strokes(&StdText, &[glyph], &placed, &frame),
        "laid glyphs",
    );
    Ok(())
}
