//! svg --- parses SVG path data into line, quadratic, cubic and elliptical arc pieces
//!
//! Contains:
//!     Subpath: the pieces of one M…(Z) run
//!     parse_path(): parses path data into subpaths, supporting M L H V C S Q T A Z
//!     parse_path_text(): parses path data held as text, its length checked before it is copied

use super::alloc::push;
use super::native::SvgPiece;
use super::numeric::{Point, dist};
use super::svg_arc::arc_piece;
use super::svg_tokens::{Token, bad_path_data, tokenize};
use crate::base::caps::{MAX_TEXT_CHARS, require_size};
use crate::base::text::TextHost;
use crate::base::{CoreError, CoreResult, ErrorCode, ErrorKind};

const PATH_CHARS: &str = "SVG path data characters";
const LEADING_MOVE_HINT: &str = "begin path data with M or m, then x and y";
const PIECES_WHAT: &str = "path pieces";
const SUBPATHS_WHAT: &str = "subpaths";

/// The pieces of one subpath: the run from an M command to the next M, or to a Z.
#[derive(Clone, Debug, PartialEq)]
pub struct Subpath {
    /// Point of the opening M command.
    pub start: Point,
    /// Drawn pieces in order.
    pub pieces: Vec<SvgPiece>,
    /// Whether the subpath ended with Z.
    pub closed: bool,
}

/// The arguments each command letter takes.
const fn arity(command: char) -> usize {
    match command.to_ascii_uppercase() {
        'M' | 'L' | 'T' => 2,
        'H' | 'V' => 1,
        'C' => 6,
        'S' | 'Q' => 4,
        'A' => 7,
        _ => 0,
    }
}

/// Accumulates pieces while walking path commands.
struct Builder {
    subpaths: Vec<Subpath>,
    pieces: Vec<SvgPiece>,
    start: Point,
    current: Point,
    last_control: Option<Point>,
    last_command: char,
}

impl Builder {
    fn flush(&mut self, closed: bool) -> CoreResult<()> {
        if !self.pieces.is_empty() {
            let subpath = Subpath {
                start: self.start,
                pieces: std::mem::take(&mut self.pieces),
                closed,
            };
            push(&mut self.subpaths, subpath, SUBPATHS_WHAT)?;
        }
        Ok(())
    }

    fn add(&mut self, piece: SvgPiece, control: Option<Point>) -> CoreResult<()> {
        self.current = piece.end();
        push(&mut self.pieces, piece, PIECES_WHAT)?;
        self.last_control = control;
        Ok(())
    }

    fn line_to(&mut self, end: Point) -> CoreResult<()> {
        self.add(
            SvgPiece::Line {
                start: self.current,
                end,
            },
            None,
        )
    }

    fn reflect(&self, kinds: &str) -> Point {
        match self.last_control {
            Some(control) if kinds.contains(self.last_command) => [
                2.0 * self.current[0] - control[0],
                2.0 * self.current[1] - control[1],
            ],
            _ => self.current,
        }
    }

    fn apply(&mut self, command: char, a: &[f64]) -> CoreResult<()> {
        let upper = command.to_ascii_uppercase();
        let [ox, oy] = if command.is_ascii_lowercase() {
            self.current
        } else {
            [0.0, 0.0]
        };
        let at = |x: usize, y: usize| [a[x] + ox, a[y] + oy];
        match upper {
            'M' => {
                self.flush(false)?;
                self.start = at(0, 1);
                self.current = self.start;
                self.last_control = None;
            }
            'L' => self.line_to(at(0, 1))?,
            'H' => self.line_to([a[0] + ox, self.current[1]])?,
            'V' => self.line_to([self.current[0], a[0] + oy])?,
            'C' => {
                let c2 = at(2, 3);
                let piece = SvgPiece::Cubic {
                    start: self.current,
                    c1: at(0, 1),
                    c2,
                    end: at(4, 5),
                };
                self.add(piece, Some(c2))?;
            }
            'S' => {
                let c2 = at(0, 1);
                let c1 = self.reflect("CS");
                let piece = SvgPiece::Cubic {
                    start: self.current,
                    c1,
                    c2,
                    end: at(2, 3),
                };
                self.add(piece, Some(c2))?;
            }
            'Q' => {
                let control = at(0, 1);
                let piece = SvgPiece::Quad {
                    start: self.current,
                    control,
                    end: at(2, 3),
                };
                self.add(piece, Some(control))?;
            }
            'T' => {
                let control = self.reflect("QT");
                let piece = SvgPiece::Quad {
                    start: self.current,
                    control,
                    end: at(0, 1),
                };
                self.add(piece, Some(control))?;
            }
            'A' => self.arc(a, at(5, 6))?,
            _ => self.close()?,
        }
        self.last_command = upper;
        Ok(())
    }

    fn arc(&mut self, a: &[f64], end: Point) -> CoreResult<()> {
        if dist(self.current, end) == 0.0 {
            return Ok(());
        }
        if a[0] == 0.0 || a[1] == 0.0 {
            return self.line_to(end);
        }
        let radii = [a[0].abs(), a[1].abs()];
        let piece = arc_piece([self.current, end], radii, a[2], a[3] != 0.0, a[4] != 0.0)
            .map_err(|_| arc_error(end))?;
        if let SvgPiece::Arc {
            center,
            theta1_deg,
            dtheta_deg,
            ..
        } = piece
            && ![center[0], center[1], theta1_deg, dtheta_deg]
                .iter()
                .all(|v| v.is_finite())
        {
            return Err(arc_error(end));
        }
        self.add(piece, None)
    }

    fn close(&mut self) -> CoreResult<()> {
        // Compares coordinates, not the distance: an infinite coordinate makes the distance NaN.
        if self.current != self.start {
            self.line_to(self.start)?;
        }
        self.flush(true)?;
        self.current = self.start;
        Ok(())
    }
}

fn arc_error(end: Point) -> CoreError {
    CoreError::new(
        ErrorKind::Schema,
        ErrorCode::Schema,
        "arc radii or coordinates are too large or too small to evaluate",
        "use arc radii and coordinates that keep the arc finite",
    )
    .with_context("command", "A")
    .with_context("end", end.to_vec())
}

fn number(chars: &[char], token: &Token, command: char) -> CoreResult<f64> {
    let text = token.text(chars);
    let value = text.parse::<f64>().unwrap_or(f64::NAN);
    if value.is_finite() {
        return Ok(value);
    }
    Err(CoreError::new(
        ErrorKind::Schema,
        ErrorCode::Schema,
        format!("{command} has a number outside the float range: {text}"),
        "use numbers below 1e308 in magnitude",
    )
    .with_context("command", command.to_string())
    .with_context("token", text))
}

fn missing_command(chars: &[char], token: &Token, index: usize) -> CoreError {
    let text = token.text(chars);
    CoreError::new(
        ErrorKind::Schema,
        ErrorCode::Schema,
        format!("number {text} has no command to apply to"),
        "start the numbers with a command letter; Z takes none",
    )
    .with_context("token", text)
    .with_context("token_index", i64::try_from(index).unwrap_or(i64::MAX))
}

fn too_few_numbers(command: char, count: usize) -> CoreError {
    CoreError::new(
        ErrorKind::Schema,
        ErrorCode::Schema,
        format!("{command} needs {count} numbers"),
        "check the path data argument counts",
    )
    .with_context("command", command.to_string())
}

/// Parses SVG path data into subpaths of drawn pieces; a bare move draws nothing.
///
/// # Errors
///
/// Returns a SchemaError for data over `MAX_TEXT_CHARS` characters, an unreadable character,
/// a bad arc flag, data not starting with M, numbers without a command, too few numbers for a
/// command, a number outside the float range, or an arc too large or small to evaluate.
pub fn parse_path(host: &dyn TextHost, chars: &[char]) -> CoreResult<Vec<Subpath>> {
    let length = i64::try_from(chars.len()).unwrap_or(i64::MAX);
    require_size(length, MAX_TEXT_CHARS, PATH_CHARS)?;
    let tokens = tokenize(host, chars)?;
    if let Some(first) = tokens.first()
        && !matches!(first.command, Some('M' | 'm'))
    {
        return Err(bad_path_data(
            host,
            0,
            &first.text(chars),
            LEADING_MOVE_HINT,
        )?);
    }
    let mut builder = Builder {
        subpaths: Vec::new(),
        pieces: Vec::new(),
        start: [0.0, 0.0],
        current: [0.0, 0.0],
        last_control: None,
        last_command: ' ',
    };
    let mut arguments = Vec::with_capacity(arity('A'));
    let mut index = 0;
    let mut command: Option<char> = None;
    while let Some(token) = tokens.get(index) {
        if token.command.is_some() {
            command = token.command;
            index += 1;
        }
        let Some(letter) = command else {
            return Err(missing_command(chars, token, index));
        };
        let count = arity(letter);
        let words = tokens.get(index..index + count).unwrap_or_default();
        if words.len() < count || words.iter().any(|word| word.command.is_some()) {
            return Err(too_few_numbers(letter, count));
        }
        arguments.clear();
        for word in words {
            arguments.push(number(chars, word, letter)?);
        }
        builder.apply(letter, &arguments)?;
        index += count;
        command = match letter {
            'M' => Some('L'),
            'm' => Some('l'),
            _ if count == 0 => None,
            _ => command,
        };
    }
    builder.flush(false)?;
    Ok(builder.subpaths)
}

/// Parses SVG path data held as text, checking its length in characters before copying it.
///
/// # Errors
///
/// Returns the errors of `parse_path`, the length error before any copy.
pub fn parse_path_text(host: &dyn TextHost, d: &str) -> CoreResult<Vec<Subpath>> {
    let length = i64::try_from(d.chars().count()).unwrap_or(i64::MAX);
    require_size(length, MAX_TEXT_CHARS, PATH_CHARS)?;
    let chars: Vec<char> = d.chars().collect();
    parse_path(host, &chars)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::base::text::StdText;

    fn parsed(d: &str) -> CoreResult<Vec<Subpath>> {
        let chars: Vec<char> = d.chars().collect();
        parse_path(&StdText, &chars)
    }

    #[test]
    fn oversized_text_is_refused_by_its_length() {
        let d = format!("M0 0{}", " ".repeat(1_000_000));
        let Err(err) = parse_path_text(&StdText, &d) else {
            unreachable!("oversized path data was parsed");
        };
        assert_eq!(
            err.message(),
            "SVG path data characters would need 1000004, over the cap of 1000000"
        );
    }

    #[test]
    fn close_adds_the_line_back_to_the_start() {
        let subpaths = parsed("M0 0 L1 0 L1 1 Z").unwrap_or_default();
        assert_eq!(subpaths.len(), 1);
        assert_eq!(subpaths[0].pieces.len(), 3);
        assert!(subpaths[0].closed);
    }

    #[test]
    fn close_reaches_a_start_whose_distance_is_not_a_number() {
        let subpaths = parsed("m0 1e308 v1e308 v1e308 m1 1 l1 1 z").unwrap_or_default();
        let Some(last) = subpaths.last() else {
            unreachable!("no closed subpath");
        };
        assert!(last.closed);
        assert_eq!(last.pieces.last().map(SvgPiece::end), Some(last.start));
        assert_eq!(last.pieces.len(), 2);
    }

    #[test]
    fn close_after_a_bare_move_at_infinity_draws_nothing() {
        let subpaths = parsed("m0 1e308 v1e308 m0 0 z").unwrap_or_default();
        assert_eq!(subpaths.len(), 1);
        let subpaths = parsed("m0 1e308 v1e308 m0 1 v1 z").unwrap_or_default();
        assert_eq!(subpaths.last().map(|s| s.pieces.len()), Some(1));
    }

    #[test]
    fn smooth_curves_reflect_only_a_curve_of_their_kind() {
        let subpaths = parsed("M0 0 Q1 1 2 0 T4 0 L5 0 T6 0").unwrap_or_default();
        let controls: Vec<Point> = subpaths[0]
            .pieces
            .iter()
            .filter_map(|piece| match piece {
                SvgPiece::Quad { control, .. } => Some(*control),
                _ => None,
            })
            .collect();
        assert_eq!(controls, [[1.0, 1.0], [3.0, -1.0], [5.0, 0.0]]);
    }

    #[test]
    fn numbers_after_close_have_no_command() {
        let Err(err) = parsed("M0 0 L1 1 Z 5") else {
            unreachable!("a number after Z was accepted");
        };
        assert_eq!(err.message(), "number 5 has no command to apply to");
    }
}
