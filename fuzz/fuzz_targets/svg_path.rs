//! svg_path.rs --- fuzz target for the SVG path data parser and the stroke sampling after it:
//! any text parses or fails with an error, and parsed pieces sample without a panic

#![no_main]

use e8s_core::base::text::StdText;
use e8s_core::geo::font_strokes::{sample_subpaths, stroke_length};
use e8s_core::geo::svg::parse_path;
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let chars: Vec<char> = String::from_utf8_lossy(data).chars().collect();
    let Ok(subpaths) = parse_path(&StdText, &chars) else {
        return;
    };
    for points in sample_subpaths(&subpaths) {
        let _ = stroke_length(&points);
    }
});
