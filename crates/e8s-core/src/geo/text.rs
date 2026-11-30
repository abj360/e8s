//! text --- a built-in single-stroke font so letters can be spelled with spots
//!
//! Glyphs sit on a 4 x 6 grid (x right, y up, baseline at 0). Strokes are polylines, which
//! space evenly along their length, unlike filled outline fonts.
//!
//! Contains:
//!     GLYPH_WIDTH: the width of the glyph grid
//!     GLYPH_HEIGHT: the height of the glyph grid
//!     ADVANCE: the distance from one glyph's left edge to the next one's
//!     FONT_NAMES: the names of the built-in fonts, sorted
//!     Stroke: one stroke as grid points
//!     simplex_glyphs(): returns every simplex glyph, in table order
//!     glyph_strokes(): returns the strokes of one character on the unit grid

use super::numeric::Point;
use crate::base::text::{TextHost, str_repr};
use crate::base::{CoreError, CoreResult, ErrorCode, ErrorKind};

/// The width of the glyph grid.
pub const GLYPH_WIDTH: f64 = 4.0;
/// The height of the glyph grid.
pub const GLYPH_HEIGHT: f64 = 6.0;
/// The distance from one glyph's left edge to the next one's.
pub const ADVANCE: f64 = 5.0;
/// The names of the built-in fonts, sorted.
pub const FONT_NAMES: [&str; 1] = ["simplex"];
const GLYPH_HINT: &str = "use A-Z, 0-9, space, '-' or '.'";

/// One stroke as grid points.
pub type Stroke = Vec<Point>;

/// Each simplex glyph as its key and strokes, each stroke written as `x,y` points.
const SIMPLEX: [(&str, &[&str]); 39] = [
    (" ", &[]),
    ("A", &["0,0 2,6 4,0", "1,3 3,3"]),
    ("B", &["0,0 0,6 3,6 4,5 4,4 3,3 0,3", "3,3 4,2 4,1 3,0 0,0"]),
    ("C", &["4,5 3,6 1,6 0,5 0,1 1,0 3,0 4,1"]),
    ("D", &["0,0 0,6 3,6 4,5 4,1 3,0 0,0"]),
    ("E", &["4,6 0,6 0,0 4,0", "0,3 3,3"]),
    ("F", &["4,6 0,6 0,0", "0,3 3,3"]),
    ("G", &["4,5 3,6 1,6 0,5 0,1 1,0 3,0 4,1 4,3 2,3"]),
    ("H", &["0,0 0,6", "4,0 4,6", "0,3 4,3"]),
    ("I", &["1,6 3,6", "2,6 2,0", "1,0 3,0"]),
    ("J", &["4,6 4,1 3,0 1,0 0,1"]),
    ("K", &["0,0 0,6", "4,6 0,2", "1,3 4,0"]),
    ("L", &["0,6 0,0 4,0"]),
    ("M", &["0,0 0,6 2,3 4,6 4,0"]),
    ("N", &["0,0 0,6 4,0 4,6"]),
    ("O", &["1,0 0,1 0,5 1,6 3,6 4,5 4,1 3,0 1,0"]),
    ("P", &["0,0 0,6 3,6 4,5 4,4 3,3 0,3"]),
    ("Q", &["1,0 0,1 0,5 1,6 3,6 4,5 4,1 3,0 1,0", "2,2 4,0"]),
    ("R", &["0,0 0,6 3,6 4,5 4,4 3,3 0,3", "2,3 4,0"]),
    ("S", &["4,5 3,6 1,6 0,5 0,4 1,3 3,3 4,2 4,1 3,0 1,0 0,1"]),
    ("T", &["0,6 4,6", "2,6 2,0"]),
    ("U", &["0,6 0,1 1,0 3,0 4,1 4,6"]),
    ("V", &["0,6 2,0 4,6"]),
    ("W", &["0,6 1,0 2,4 3,0 4,6"]),
    ("X", &["0,6 4,0", "0,0 4,6"]),
    ("Y", &["0,6 2,3 4,6", "2,3 2,0"]),
    ("Z", &["0,6 4,6 0,0 4,0"]),
    ("0", &["1,0 0,1 0,5 1,6 3,6 4,5 4,1 3,0 1,0", "0,1 4,5"]),
    ("1", &["1,5 2,6 2,0", "1,0 3,0"]),
    ("2", &["0,5 1,6 3,6 4,5 4,4 0,0 4,0"]),
    (
        "3",
        &["0,5 1,6 3,6 4,5 4,4 3,3 1,3", "3,3 4,2 4,1 3,0 1,0 0,1"],
    ),
    ("4", &["3,0 3,6 0,2 4,2"]),
    ("5", &["4,6 0,6 0,3 3,3 4,2 4,1 3,0 0,0"]),
    ("6", &["4,5 3,6 1,6 0,5 0,1 1,0 3,0 4,1 4,2 3,3 0,3"]),
    ("7", &["0,6 4,6 1,0"]),
    (
        "8",
        &[
            "1,3 0,4 0,5 1,6 3,6 4,5 4,4 3,3 1,3",
            "1,3 0,2 0,1 1,0 3,0 4,1 4,2 3,3",
        ],
    ),
    ("9", &["4,3 1,3 0,4 0,5 1,6 3,6 4,5 4,1 3,0 1,0"]),
    ("-", &["1,3 3,3"]),
    (".", &["2,0 2,0.5"]),
];

fn stroke(text: &str) -> Stroke {
    text.split(' ')
        .filter_map(|pair| pair.split_once(','))
        .map(|(x, y)| [x.parse().unwrap_or(f64::NAN), y.parse().unwrap_or(f64::NAN)])
        .collect()
}

/// Returns every simplex glyph as its character and strokes, in table order.
#[must_use]
pub fn simplex_glyphs() -> Vec<(&'static str, Vec<Stroke>)> {
    SIMPLEX
        .iter()
        .map(|(key, strokes)| (*key, strokes.iter().map(|text| stroke(text)).collect()))
        .collect()
}

/// Returns the upper case of text, as `str.upper` does for every text whose upper case is a
/// simplex key: those keys are ASCII, and only ASCII letters, `ı` and `ſ` map onto them.
fn upper(text: &str) -> String {
    if text.is_ascii() {
        text.to_ascii_uppercase()
    } else {
        text.to_uppercase()
    }
}

/// Returns the strokes of one character on the 4 x 6 grid; letters are case-insensitive.
///
/// # Errors
///
/// Returns an UnknownRefError for a font other than "simplex" or a character it has no glyph
/// for.
pub fn glyph_strokes(host: &dyn TextHost, char: &str, font: &str) -> CoreResult<Vec<Stroke>> {
    if !FONT_NAMES.contains(&font) {
        return Err(CoreError::new(
            ErrorKind::UnknownRef,
            ErrorCode::UnknownRef,
            format!("unknown font {}", str_repr(host, font)?),
            format!("use one of {FONT_NAMES:?}").replace('"', "'"),
        )
        .with_context("font", font.to_owned()));
    }
    let key = upper(char);
    let Some((_, strokes)) = SIMPLEX.iter().find(|(name, _)| *name == key) else {
        return Err(CoreError::new(
            ErrorKind::UnknownRef,
            ErrorCode::UnknownRef,
            format!(
                "font {} has no glyph for {}",
                str_repr(host, font)?,
                str_repr(host, char)?
            ),
            GLYPH_HINT,
        )
        .with_context("char", char.to_owned()));
    };
    Ok(strokes.iter().map(|text| stroke(text)).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::base::text::StdText;

    #[test]
    fn letters_are_case_insensitive() {
        assert_eq!(
            glyph_strokes(&StdText, "h", "simplex"),
            glyph_strokes(&StdText, "H", "simplex")
        );
        assert_eq!(
            glyph_strokes(&StdText, ".", "simplex").map(|g| g[0][1]),
            Ok([2.0, 0.5])
        );
    }

    #[test]
    fn an_unknown_font_names_the_fonts() {
        let Err(err) = glyph_strokes(&StdText, "A", "serif") else {
            unreachable!("an unknown font was accepted");
        };
        assert_eq!(err.hint(), "use one of ['simplex']");
    }
}
