//! text_layout --- maps placed glyphs' strokes onto the stage plane, within the layout caps
//!
//! The caller places each character along its line and passes the distinct glyphs it used; this
//! module parses each glyph once, checks the piece caps before building any stroke, and maps
//! every stroke by the glyph's matrix: straight strokes to polyline vertices, curved ones to the
//! matrix of an SVG curve. Matrix products follow numpy's floating-point error rules: an
//! overflow or an invalid operation stops the layout as `np.errstate(raise)` did.
//!
//! Contains:
//!     MAX_LAYOUT_CHARS: bounds the characters of one laid-out text
//!     MAX_LAYOUT_EXTENT_M: bounds how far from the origin a laid stroke may reach
//!     MAX_LAYOUT_PIECES: bounds the path pieces of all laid glyphs together
//!     MAX_LAYOUT_CURVE_PIECES: bounds the path pieces of all laid curved strokes together
//!     LayoutGlyph: one distinct glyph of the text, with its font, scale and strokes
//!     Placed: one character's glyph, line and cursor position
//!     LayoutFrame: where the text sits, and the numbers an overflow error names
//!     LaidStroke: one stroke in stage meters, straight or curved
//!     lay_out_strokes(): parses each glyph once, checks the caps, and maps every stroke
//!     format_g(): formats a number as Python's `format(value, ".<precision>g")` does

use super::alloc::{push, try_collect, vec_for};
use super::errors::reject_nan;
use super::native::SvgPiece;
use super::numeric::Point;
use super::svg::{Subpath, parse_path_text};
use super::text_matrix::{Flags, Matrix, map_point, mat_mul, rotation, scale, translation};
use crate::base::caps::require_size;
use crate::base::text::{TextHost, str_repr};
use crate::base::{CoreError, CoreResult, ErrorCode, ErrorKind};

/// Bounds the characters of one laid-out text.
pub const MAX_LAYOUT_CHARS: i64 = 1_000;
/// A stage is ~100 m; squared coordinates stay far below the float range the curve tables square.
pub const MAX_LAYOUT_EXTENT_M: f64 = 1e6;
/// `MAX_LAYOUT_CHARS` copies of the most complex bundled glyph (hershey-script "8", 51 pieces)
/// lay 51,000 pieces (measured 2026-11-16); the cap is about 10 times that.
pub const MAX_LAYOUT_PIECES: i64 = 512_000;
/// A curved stroke becomes an SvgCurve; measuring and placing spots costs about 60 µs per piece
/// against about 1 µs for a straight one (measured 2026-11-17), so this cap keeps the worst
/// legal text to about 4 s. Bundled Relief needs at most 15 per glyph, 15,000 for 1,000 glyphs.
pub const MAX_LAYOUT_CURVE_PIECES: i64 = 60_000;
const EXTENT_PRECISION: usize = 3;
const DEFAULT_G_PRECISION: usize = 6;
const STROKES_WHAT: &str = "glyph strokes";
const LAID_WHAT: &str = "laid glyphs";

/// One distinct glyph of the text: its character, font URI, scale to the cap height and the
/// path data of its strokes.
#[derive(Clone, Debug, PartialEq)]
pub struct LayoutGlyph {
    /// The character, after NFC normalization.
    pub char: String,
    /// URI of the font that drew it.
    pub font: String,
    /// Meters per font unit.
    pub scale: f64,
    /// Path data of each stroke, in font order.
    pub strokes: Vec<String>,
}

/// One character's glyph (an index into the distinct glyphs), line and cursor x in meters.
pub type Placed = (usize, usize, f64);

/// Where the text sits, and the numbers an overflow error names.
#[derive(Clone, Debug, PartialEq)]
pub struct LayoutFrame {
    /// Layout point on the stage plane.
    pub at: Point,
    /// Degrees counter-clockwise about `at`.
    pub rotation: f64,
    /// Each line's origin before rotation: x of its left edge, y of its baseline.
    pub origins: Vec<Point>,
    /// Cap height in meters.
    pub height: f64,
    /// Extra gap between glyphs, in ems.
    pub letter_spacing: f64,
    /// Baseline-to-baseline distance, in ems.
    pub line_spacing: f64,
}

/// One stroke in stage meters.
#[derive(Clone, Debug, PartialEq)]
pub enum LaidStroke {
    /// A straight stroke: its mapped vertices, the last one dropped when closed.
    Straight { points: Vec<Point>, closed: bool },
    /// A curved stroke: the index of its path data in the glyph, and the glyph's matrix.
    Curved {
        stroke: usize,
        matrix: Matrix,
        closed: bool,
    },
}

/// Formats a number as Python's `format(value, f".{precision}g")` does.
#[must_use]
pub fn format_g(value: f64, precision: usize) -> String {
    if !value.is_finite() {
        return if value.is_nan() {
            "nan"
        } else if value > 0.0 {
            "inf"
        } else {
            "-inf"
        }
        .into();
    }
    let digits = precision.max(1);
    let scientific = format!("{:.*e}", digits - 1, value);
    let (mantissa, exponent) = scientific.split_once('e').unwrap_or((&scientific, "0"));
    let exponent: i64 = exponent.parse().unwrap_or(0);
    let limit = i64::try_from(digits).unwrap_or(i64::MAX);
    let trim = |text: &str| -> String {
        if text.contains('.') {
            text.trim_end_matches('0').trim_end_matches('.').to_owned()
        } else {
            text.to_owned()
        }
    };
    if exponent < -4 || exponent >= limit {
        let sign = if exponent < 0 { '-' } else { '+' };
        return format!("{}e{sign}{:02}", trim(mantissa), exponent.abs());
    }
    let decimals = usize::try_from(limit - 1 - exponent).unwrap_or(0);
    trim(&format!("{value:.decimals$}"))
}

fn overflow(frame: &LayoutFrame) -> CoreError {
    CoreError::new(
        ErrorKind::Geometry,
        ErrorCode::Geometry,
        "laid-out text overflows the float range",
        "use a smaller height, spacing or position",
    )
    .with_context("height", frame.height)
    .with_context("at", frame.at.to_vec())
    .with_context("letter_spacing", frame.letter_spacing)
    .with_context("line_spacing", frame.line_spacing)
}

fn unplaced(glyph: usize, line: usize) -> CoreError {
    CoreError::new(
        ErrorKind::Schema,
        ErrorCode::Schema,
        format!("placed glyph {glyph} on line {line} names no glyph or line passed"),
        "place glyphs by their index in the glyph list, on lines with an origin",
    )
    .with_context("glyph", i64::try_from(glyph).unwrap_or(i64::MAX))
    .with_context("line", i64::try_from(line).unwrap_or(i64::MAX))
}

/// Parses each stroke of a glyph, rejecting one that is not one subpath.
fn parse_strokes(host: &dyn TextHost, glyph: &LayoutGlyph) -> CoreResult<Vec<Subpath>> {
    let mut strokes = vec_for(glyph.strokes.len(), STROKES_WHAT)?;
    for d in &glyph.strokes {
        let mut subpaths = parse_path_text(host, d)?;
        if subpaths.len() != 1 {
            return Err(CoreError::new(
                ErrorKind::Font,
                ErrorCode::BadFont,
                format!(
                    "glyph {} has a stroke with {} subpaths",
                    str_repr(host, &glyph.char)?,
                    subpaths.len()
                ),
                "write each stroke as one subpath starting with M",
            )
            .with_context("font", glyph.font.clone())
            .with_context("glyph", glyph.char.clone())
            .with_context("stroke", d.clone()));
        }
        if let Some(subpath) = subpaths.pop() {
            push(&mut strokes, subpath, STROKES_WHAT)?;
        }
    }
    Ok(strokes)
}

fn is_straight(subpath: &Subpath) -> bool {
    subpath
        .pieces
        .iter()
        .all(|piece| matches!(piece, SvgPiece::Line { .. }))
}

fn require_pieces(pieces: i64, cap: i64, what: &'static str, laid: &'static str) -> CoreResult<()> {
    require_size(pieces, cap, laid).map_err(|err| {
        let mut rebuilt = CoreError::new(
            ErrorKind::Schema,
            ErrorCode::Schema,
            format!("the text's glyphs hold over {cap} {what}"),
            format!("shorten the text, or use a font with simpler glyphs ({what})"),
        );
        for (key, value) in err.context() {
            rebuilt = rebuilt.with_context(key.clone(), value.clone());
        }
        rebuilt
    })
}

/// Rejects text whose placed glyphs hold over either piece cap, before any stroke is built.
fn require_caps(parsed: &[Vec<Subpath>], placed: &[Placed]) -> CoreResult<()> {
    let (mut pieces, mut curved) = (0_i64, 0_i64);
    for (glyph, _, _) in placed {
        for subpath in parsed.get(*glyph).into_iter().flatten() {
            let count = i64::try_from(subpath.pieces.len()).unwrap_or(i64::MAX);
            pieces = pieces.saturating_add(count);
            if !is_straight(subpath) {
                curved = curved.saturating_add(count);
            }
        }
    }
    require_pieces(pieces, MAX_LAYOUT_PIECES, "path pieces", "laid path pieces")?;
    require_pieces(
        curved,
        MAX_LAYOUT_CURVE_PIECES,
        "curved path pieces",
        "laid curved path pieces",
    )
}

/// Returns points whose convex hull holds the piece: Bézier control points, an arc's box.
fn piece_hull(piece: &SvgPiece, hull: &mut Vec<Point>) {
    match *piece {
        SvgPiece::Line { end, .. } => hull.push(end),
        SvgPiece::Quad { control, end, .. } => hull.extend([control, end]),
        SvgPiece::Cubic { c1, c2, end, .. } => hull.extend([c1, c2, end]),
        SvgPiece::Arc { center, rx, ry, .. } => {
            let radius = if ry > rx { ry } else { rx };
            for dx in [-radius, radius] {
                for dy in [-radius, radius] {
                    hull.push([center[0] + dx, center[1] + dy]);
                }
            }
        }
    }
}

/// Rejects a stroke whose mapped hull reaches past `MAX_LAYOUT_EXTENT_M` from the origin.
fn require_within_extent(
    host: &dyn TextHost,
    subpath: &Subpath,
    matrix: &Matrix,
    glyph: &LayoutGlyph,
    frame: &LayoutFrame,
) -> CoreResult<()> {
    let mut hull = vec![subpath.start];
    for piece in &subpath.pieces {
        piece_hull(piece, &mut hull);
    }
    let mut flags = Flags::default();
    let mut reach = f64::NEG_INFINITY;
    for point in hull {
        for value in map_point(point, matrix, &mut flags) {
            let size = value.abs();
            if size > reach || size.is_nan() {
                reach = size;
            }
        }
    }
    if flags.raised {
        return Err(overflow(frame));
    }
    if reach <= MAX_LAYOUT_EXTENT_M {
        return Ok(());
    }
    Err(CoreError::new(
        ErrorKind::Geometry,
        ErrorCode::Geometry,
        format!(
            "glyph {} reaches {} m from the origin, over the {} m layout extent",
            str_repr(host, &glyph.char)?,
            format_g(reach, EXTENT_PRECISION),
            format_g(MAX_LAYOUT_EXTENT_M, DEFAULT_G_PRECISION)
        ),
        "use a smaller height or spacing, or fewer lines",
    )
    .with_context("char", glyph.char.clone())
    .with_context("reach", reach)
    .with_context("max_extent", MAX_LAYOUT_EXTENT_M))
}

/// Maps one stroke: a straight one to its vertices (a closed one drops the repeated start),
/// a curved one to the glyph matrix.
fn lay_stroke(index: usize, subpath: &Subpath, matrix: &Matrix) -> LaidStroke {
    if !is_straight(subpath) {
        return LaidStroke::Curved {
            stroke: index,
            matrix: *matrix,
            closed: subpath.closed,
        };
    }
    let mut ends = vec![subpath.start];
    ends.extend(subpath.pieces.iter().map(SvgPiece::end));
    if subpath.closed {
        ends.pop();
    }
    let mut flags = Flags::default();
    let points = ends
        .into_iter()
        .map(|point| map_point(point, matrix, &mut flags))
        .collect();
    LaidStroke::Straight {
        points,
        closed: subpath.closed,
    }
}

/// Rejects a NaN frame number with a SchemaError. Scales, cursors and line origins are derived
/// from the frame by the caller, so a NaN there is a float overflow, raised as one later.
fn reject_nans(frame: &LayoutFrame) -> CoreResult<()> {
    let numbers = [
        ("at", frame.at[0]),
        ("at", frame.at[1]),
        ("rotation", frame.rotation),
        ("height", frame.height),
        ("letter_spacing", frame.letter_spacing),
        ("line_spacing", frame.line_spacing),
    ];
    for (field, value) in numbers {
        reject_nan(field, value)?;
    }
    Ok(())
}

/// Parses each distinct glyph once, rejects text over either piece cap before building a
/// stroke, then maps every placed glyph's strokes onto the stage plane, in placed order.
///
/// Each glyph's matrix is `T(at) R(rotation) T(origin + x) S(scale)`; a stroke whose hull
/// reaches past `MAX_LAYOUT_EXTENT_M` from the origin is refused, so every curve evaluates
/// without overflow.
///
/// # Errors
///
/// Returns a SchemaError for a NaN frame number, the SchemaError of a stroke that does not
/// parse, a FontError for a stroke of other than one subpath, a SchemaError past a piece cap,
/// and a GeometryError for a stroke past the layout extent or a layout that overflows the float
/// range.
pub fn lay_out_strokes(
    host: &dyn TextHost,
    glyphs: &[LayoutGlyph],
    placed: &[Placed],
    frame: &LayoutFrame,
) -> CoreResult<Vec<Vec<LaidStroke>>> {
    reject_nans(frame)?;
    let parsed = try_collect(
        glyphs.iter().map(|glyph| parse_strokes(host, glyph)),
        STROKES_WHAT,
    )?;
    require_caps(&parsed, placed)?;
    let turn = mat_mul(
        &translation(frame.at[0], frame.at[1]),
        &rotation(frame.rotation),
        &mut Flags::default(),
    );
    let mut laid = vec_for(placed.len(), LAID_WHAT)?;
    for &(index, line, x) in placed {
        let (Some(glyph), Some(strokes), Some(origin)) = (
            glyphs.get(index),
            parsed.get(index),
            frame.origins.get(line),
        ) else {
            return Err(unplaced(index, line));
        };
        let mut flags = Flags::default();
        let shift = translation(origin[0] + x, origin[1]);
        let sized = scale(glyph.scale, &mut flags);
        let matrix = mat_mul(&mat_mul(&turn, &shift, &mut flags), &sized, &mut flags);
        if flags.raised || !matrix.iter().flatten().all(|value| value.is_finite()) {
            return Err(overflow(frame));
        }
        for subpath in strokes {
            require_within_extent(host, subpath, &matrix, glyph, frame)?;
        }
        let strokes = strokes
            .iter()
            .enumerate()
            .map(|(stroke, subpath)| lay_stroke(stroke, subpath, &matrix))
            .collect();
        push(&mut laid, strokes, LAID_WHAT)?;
    }
    Ok(laid)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::base::ContextValue;
    use crate::base::text::StdText;

    /// A straight stroke of `pieces` pieces, all past the layout extent, so laying it out would
    /// raise the extent error at once.
    fn far_zigzag(pieces: usize) -> String {
        let steps: String = (0..pieces)
            .map(|i| format!(" L{} {}", 2e6 + (i % 2) as f64, i + 1))
            .collect();
        format!("M2e6 0{steps}")
    }

    #[test]
    fn layout_caps_are_checked_before_any_stroke_is_laid() {
        let pieces = 512;
        let copies = usize::try_from(MAX_LAYOUT_PIECES).unwrap_or(0) / pieces + 1;
        let glyph = LayoutGlyph {
            char: "I".to_owned(),
            font: "far".to_owned(),
            scale: 1.0,
            strokes: vec![far_zigzag(pieces)],
        };
        let placed: Vec<Placed> = (0..copies).map(|index| (0, 0, index as f64)).collect();
        let frame = LayoutFrame {
            at: [0.0, 0.0],
            rotation: 0.0,
            origins: vec![[0.0, 0.0]],
            height: 1.0,
            letter_spacing: 0.0,
            line_spacing: 1.2,
        };
        let Err(err) = lay_out_strokes(&StdText, &[glyph], &placed, &frame) else {
            unreachable!("text over the piece cap was laid out");
        };
        assert_eq!(
            err.message(),
            "the text's glyphs hold over 512000 path pieces"
        );
        let requested = i64::try_from(copies * pieces).unwrap_or(i64::MAX);
        assert!(
            err.context()
                .contains(&("requested".into(), ContextValue::Int(requested)))
        );
    }

    #[test]
    fn format_g_matches_python() {
        assert_eq!(format_g(1.125e6, 3), "1.12e+06");
        assert_eq!(format_g(2.5e6, 3), "2.5e+06");
        assert_eq!(format_g(1e6, 6), "1e+06");
        assert_eq!(format_g(0.000_123_4, 3), "0.000123");
        assert_eq!(format_g(12.5, 3), "12.5");
        assert_eq!(format_g(f64::INFINITY, 3), "inf");
        assert_eq!(format_g(1e-5, 3), "1e-05");
    }
}
