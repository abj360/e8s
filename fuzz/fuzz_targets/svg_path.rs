//! svg_path.rs --- fuzz target for the SVG path data parser and the stroke sampling after it:
//! any text parses or fails with an error, parsed pieces connect end to start, a closed subpath
//! ends where it starts, and every subpath samples without a panic or any error but running out
//! of memory

#![no_main]

use e8s_core::base::text::StdText;
use e8s_core::geo::font_strokes::{sample_subpaths, stroke_length};
use e8s_core::geo::numeric::Point;
use e8s_core::geo::svg::{Subpath, parse_path};
use libfuzzer_sys::fuzz_target;

/// Tells whether two points are the same bits, so NaN coordinates compare equal to themselves.
fn same(a: Point, b: Point) -> bool {
    a[0].to_bits() == b[0].to_bits() && a[1].to_bits() == b[1].to_bits()
}

fn has_nan(point: Point) -> bool {
    point[0].is_nan() || point[1].is_nan()
}

/// Asserts that each piece starts where the one before it ended, the first at the subpath's
/// start, and that a closed subpath ends at its start (as numbers: Z draws no line to a start
/// at distance 0, such as -0 from 0) unless a NaN kept Z from measuring it.
fn assert_connected(subpath: &Subpath) {
    let mut at = subpath.start;
    for piece in &subpath.pieces {
        assert!(
            same(piece.start(), at),
            "a piece does not start where the last ended"
        );
        at = piece.end();
    }
    if subpath.closed && !has_nan(at) && !has_nan(subpath.start) {
        assert!(
            at == subpath.start,
            "a closed subpath does not end at its start"
        );
    }
}

fuzz_target!(|data: &[u8]| {
    let chars: Vec<char> = String::from_utf8_lossy(data).chars().collect();
    let Ok(subpaths) = parse_path(&StdText, &chars) else {
        return;
    };
    for subpath in &subpaths {
        assert_connected(subpath);
    }
    let samples = match sample_subpaths(&subpaths) {
        Ok(samples) => samples,
        Err(err) => {
            assert!(err.is_out_of_memory(), "sampling failed with {err}");
            return;
        }
    };
    for points in samples {
        let _ = stroke_length(&points);
    }
});
