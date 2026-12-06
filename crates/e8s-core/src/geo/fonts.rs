//! fonts --- checks the strokes of a stroke font: each parses as one subpath of positive length,
//! within the piece caps
//!
//! Contains:
//!     MAX_FONT_BYTES: bounds the size of one font file
//!     MAX_GLYPH_PIECES: bounds the path pieces of one glyph, over all its strokes
//!     MAX_STROKE_PIECES: bounds the path pieces of one stroke
//!     GlyphStrokes: one glyph's character and the path data of its strokes
//!     check_font_strokes(): checks every stroke of every glyph of a font, glyph by glyph

use super::alloc::{push, vec_for};
use super::font_strokes::{sample_subpaths, stroke_length};
use super::svg::{Subpath, parse_path_text};
use crate::base::caps::require_size;
use crate::base::text::{TextHost, str_repr};
use crate::base::{ContextValue, CoreError, CoreResult, ErrorCode, ErrorKind};

/// Bounds the size of one font file, in bytes.
pub const MAX_FONT_BYTES: i64 = 8 * 1024 * 1024;
/// Bounds the path pieces of one glyph, over all its strokes. The most complex bundled glyph,
/// hershey-script "8", has 51 path pieces (measured 2026-11-16); the cap is about 10 times that.
pub const MAX_GLYPH_PIECES: i64 = 512;
/// Bounds the path pieces of one stroke. The longest bundled stroke, hershey-script "Z", has
/// 38 (measured 2026-11-16); the cap is about 10 times that.
pub const MAX_STROKE_PIECES: i64 = 384;
const PARSED_WHAT: &str = "parsed strokes";

/// One glyph's character and the path data of its strokes, in font order.
pub type GlyphStrokes = (String, Vec<String>);

/// Names a stroke of a glyph in an error's context.
struct Where<'a> {
    font: &'a str,
    glyph: &'a str,
    shown: String,
    stroke: usize,
}

impl Where<'_> {
    fn error(&self, message: String, hint: String) -> CoreError {
        self.locate(CoreError::new(
            ErrorKind::Font,
            ErrorCode::BadFont,
            message,
            hint,
        ))
    }

    fn locate(&self, err: CoreError) -> CoreError {
        err.with_context("font", self.font.to_owned())
            .with_context("glyph", self.glyph.to_owned())
            .with_context("stroke", i64::try_from(self.stroke).unwrap_or(i64::MAX))
            .with_context("field", "glyphs")
    }

    /// Rebuilds a size error as a font error, its context first, then the stroke's.
    fn over_cap(&self, sized: &CoreError, message: String, hint: String) -> CoreError {
        let mut err = CoreError::new(ErrorKind::Font, ErrorCode::BadFont, message, hint);
        for (key, value) in sized.context() {
            err = err.with_context(key.clone(), ContextValue::clone(value));
        }
        self.locate(err)
    }
}

fn count_pieces(subpaths: &[Subpath]) -> i64 {
    let pieces: usize = subpaths.iter().map(|subpath| subpath.pieces.len()).sum();
    i64::try_from(pieces).unwrap_or(i64::MAX)
}

/// Parses a glyph's strokes, rejecting one that does not parse or has too many pieces, and
/// a glyph with too many pieces in all.
fn parse_glyph(
    host: &dyn TextHost,
    font: &str,
    (glyph, strokes): &GlyphStrokes,
) -> CoreResult<Vec<Vec<Subpath>>> {
    let shown = str_repr(host, glyph)?;
    let mut parsed = vec_for(strokes.len(), PARSED_WHAT)?;
    let mut pieces = 0_i64;
    for (stroke, d) in strokes.iter().enumerate() {
        let place = Where {
            font,
            glyph,
            shown: shown.clone(),
            stroke,
        };
        let subpaths = parse_path_text(host, d).map_err(|err| {
            if err.kind() != ErrorKind::Schema {
                return err;
            }
            place.error(
                format!(
                    "glyph {shown} stroke {stroke} does not parse: {}",
                    err.message()
                ),
                "write each stroke as SVG path data".to_owned(),
            )
        })?;
        let stroke_pieces = count_pieces(&subpaths);
        require_size(stroke_pieces, MAX_STROKE_PIECES, "stroke path pieces").map_err(|err| {
            place.over_cap(
                &err,
                format!("glyph {shown} stroke {stroke} has over {MAX_STROKE_PIECES} path pieces"),
                format!(
                    "split stroke {stroke} of glyph {shown} into strokes of at most \
                     {MAX_STROKE_PIECES} path pieces"
                ),
            )
        })?;
        pieces += stroke_pieces;
        require_size(pieces, MAX_GLYPH_PIECES, "glyph path pieces").map_err(|err| {
            place.over_cap(
                &err,
                format!("glyph {shown} has over {MAX_GLYPH_PIECES} path pieces"),
                format!("simplify glyph {shown} to at most {MAX_GLYPH_PIECES} path pieces in all"),
            )
        })?;
        push(&mut parsed, subpaths, PARSED_WHAT)?;
    }
    Ok(parsed)
}

fn check_stroke(place: &Where<'_>, subpaths: &[Subpath]) -> CoreResult<()> {
    let (shown, stroke) = (&place.shown, place.stroke);
    if subpaths.len() != 1 {
        return Err(place.error(
            format!(
                "glyph {shown} stroke {stroke} has {} subpaths",
                subpaths.len()
            ),
            "write each stroke as one subpath starting with M".to_owned(),
        ));
    }
    let sampled = sample_subpaths(subpaths)?;
    let points = sampled.first().map_or(&[][..], Vec::as_slice);
    let length = stroke_length(points);
    let is_finite = points.iter().flatten().all(|value| value.is_finite());
    if !is_finite || !(0.0 < length && length < f64::INFINITY) {
        return Err(place.error(
            format!("glyph {shown} stroke {stroke} has no finite positive length"),
            "give each stroke at least two distinct points".to_owned(),
        ));
    }
    Ok(())
}

/// Checks every stroke of every glyph of a font, glyph by glyph: each stroke parses as SVG
/// path data with at most `MAX_STROKE_PIECES` pieces, each glyph has at most
/// `MAX_GLYPH_PIECES`, and then each stroke is one subpath of finite positive length.
///
/// # Errors
///
/// Returns a FontError naming the font, glyph and stroke of the first stroke that fails.
pub fn check_font_strokes(
    host: &dyn TextHost,
    font: &str,
    glyphs: &[GlyphStrokes],
) -> CoreResult<()> {
    for entry in glyphs {
        let parsed = parse_glyph(host, font, entry)?;
        let shown = str_repr(host, &entry.0)?;
        for (stroke, subpaths) in parsed.iter().enumerate() {
            let place = Where {
                font,
                glyph: &entry.0,
                shown: shown.clone(),
                stroke,
            };
            check_stroke(&place, subpaths)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::base::text::StdText;

    fn checked(strokes: &[&str]) -> CoreResult<()> {
        let glyph = (
            "I".to_owned(),
            strokes.iter().map(|d| (*d).to_owned()).collect(),
        );
        check_font_strokes(&StdText, "demo", &[glyph])
    }

    #[test]
    fn a_stroke_of_two_subpaths_is_refused() {
        let Err(err) = checked(&["M0 0 L1 0 M2 0 L3 0"]) else {
            unreachable!("two subpaths were accepted");
        };
        assert_eq!(err.message(), "glyph 'I' stroke 0 has 2 subpaths");
    }

    #[test]
    fn a_glyph_over_the_piece_cap_names_the_cap() {
        let stroke = format!("M0 0{}", " L1 1 L0 0".repeat(150));
        let Err(err) = checked(&[&stroke, &stroke]) else {
            unreachable!("600 pieces were accepted");
        };
        assert_eq!(err.message(), "glyph 'I' has over 512 path pieces");
        assert_eq!(err.context()[1].1, ContextValue::Int(600));
    }

    #[test]
    fn a_stroke_of_one_point_has_no_length() {
        assert!(checked(&["M0 0 L0 0"]).is_err());
        assert_eq!(checked(&["M0 0 L0 6"]), Ok(()));
    }
}
