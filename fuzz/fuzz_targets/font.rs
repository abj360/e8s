//! font.rs --- fuzz target for the single-line font loader's stroke checks: any bytes become a
//! glyph table that is checked as load_font checks it, failing only with errors
//!
//! Input that starts with `{` is read as a font file: strict JSON, then its `glyphs` object.
//! Any other input is read as text: records split by U+001E, each record's first character is
//! the glyph and its lines are the stroke path data, so every input reaches the checks.
//! Seeds and a dictionary are in fuzz/seeds/font and fuzz/dicts/font.dict.

#![no_main]

use e8s_core::base::canonical::Json;
use e8s_core::base::strict_json::parse_strict_json;
use e8s_core::base::text::StdText;
use e8s_core::geo::fonts::{GlyphStrokes, MAX_FONT_BYTES, check_font_strokes};
use libfuzzer_sys::fuzz_target;

const DOCUMENT: &str = "font";
const INT_DIGIT_LIMIT: usize = 4300;
const FONT_NAME: &str = "fuzz";
const RECORD_SEPARATOR: char = '\u{1e}';
const STROKE_SEPARATOR: char = '\n';

fn member<'a>(members: &'a [(String, Json)], key: &str) -> Option<&'a Json> {
    members
        .iter()
        .find_map(|(name, value)| (name == key).then_some(value))
}

fn strokes_of(glyph: &Json) -> Vec<String> {
    let Json::Object(fields) = glyph else {
        return Vec::new();
    };
    let Some(Json::Array(strokes)) = member(fields, "strokes") else {
        return Vec::new();
    };
    strokes
        .iter()
        .filter_map(|stroke| match stroke {
            Json::Text(d) => Some(d.clone()),
            _ => None,
        })
        .collect()
}

fn glyphs_of_document(data: &[u8]) -> Vec<GlyphStrokes> {
    let Ok(Json::Object(document)) = parse_strict_json(data, DOCUMENT, INT_DIGIT_LIMIT, &StdText)
    else {
        return Vec::new();
    };
    let Some(Json::Object(glyphs)) = member(&document, "glyphs") else {
        return Vec::new();
    };
    glyphs
        .iter()
        .map(|(char, glyph)| (char.clone(), strokes_of(glyph)))
        .collect()
}

fn glyphs_of_text(data: &[u8]) -> Vec<GlyphStrokes> {
    String::from_utf8_lossy(data)
        .split(RECORD_SEPARATOR)
        .filter_map(|record| {
            let mut chars = record.chars();
            let glyph = chars.next()?;
            let strokes = chars.as_str().split(STROKE_SEPARATOR).map(str::to_owned);
            Some((glyph.to_string(), strokes.collect()))
        })
        .collect()
}

fuzz_target!(|data: &[u8]| {
    if i64::try_from(data.len()).map_or(true, |size| size > MAX_FONT_BYTES) {
        return;
    }
    let glyphs = if data.first() == Some(&b'{') {
        glyphs_of_document(data)
    } else {
        glyphs_of_text(data)
    };
    let _ = check_font_strokes(&StdText, FONT_NAME, &glyphs);
});
