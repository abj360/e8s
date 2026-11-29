//! font.rs --- fuzz target for the single-line font loader: font file bytes read as strict JSON,
//! then every glyph's strokes checked as the loader checks them, failing only with errors

#![no_main]

use e8s_core::base::canonical::Json;
use e8s_core::base::strict_json::parse_strict_json;
use e8s_core::base::text::StdText;
use e8s_core::geo::fonts::{GlyphStrokes, MAX_FONT_BYTES, check_font_strokes};
use libfuzzer_sys::fuzz_target;

const DOCUMENT: &str = "font";
const INT_DIGIT_LIMIT: usize = 4300;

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

fuzz_target!(|data: &[u8]| {
    if i64::try_from(data.len()).map_or(true, |size| size > MAX_FONT_BYTES) {
        return;
    }
    let Ok(Json::Object(document)) = parse_strict_json(data, DOCUMENT, INT_DIGIT_LIMIT, &StdText)
    else {
        return;
    };
    let name = match member(&document, "name") {
        Some(Json::Text(name)) => name.clone(),
        _ => String::new(),
    };
    let Some(Json::Object(glyphs)) = member(&document, "glyphs") else {
        return;
    };
    let glyphs: Vec<GlyphStrokes> = glyphs
        .iter()
        .map(|(char, glyph)| (char.clone(), strokes_of(glyph)))
        .collect();
    let _ = check_font_strokes(&StdText, &name, &glyphs);
});
