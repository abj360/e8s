//! grammar --- the selection language: its tokens, the iterative parser and its refusals
//!
//! Words are found as the pattern `[+\-&()]|[^\s+&()\-][^\s+&()]*` finds them, `\s` being
//! Python's whitespace; positions are character offsets of an `Expression`.
//!
//! Contains:
//!     VALID_FORMS: the hint of every refused token
//!     TokenKind: tells a word, an operator and a parenthesis apart
//!     Token: one word, operator or parenthesis with its character span
//!     tokens(): splits text into tokens, as `re.finditer` with the token pattern does
//!     tokenize(): splits text into tokens, refusing an operator glued to a word
//!     Parsed: a postfix program, with the parentheses a v1 reading adds
//!     parse(): turns tokens into a postfix program, one token at a time
//!     parse_selector(): tokenizes and parses selector text

pub use super::expression::Expression;
use crate::base::caps::{MAX_DEPTH, require_size};
use crate::base::error::{CoreError, CoreResult};
use crate::base::error_codes::{ErrorCode, ErrorKind};
use crate::base::text::{TextHost, str_repr};
use crate::base::text_bytes::{is_python_space, lossy};
use crate::geo::alloc::{push, vec_for};

/// The hint of every refused token: the forms a word may take and how operators join them.
pub const VALID_FORMS: &str = "use T4, T1-T8, T*, all, group:<key>, form:<id>, tag:<tag>, \
shape:circle|rectangle or sel:<name>, joined by + (union), - (difference), & (intersection) and \
parentheses; put spaces or parentheses around operators (T1 + T2 - T3); T2-T3 without spaces is \
a range";

const PLUS: u32 = '+' as u32;
const MINUS: u32 = '-' as u32;
const AND: u32 = '&' as u32;
const OPEN: u32 = '(' as u32;
const CLOSE: u32 = ')' as u32;
const ENDED_TERM: &str = "expression ended, expected a spot, group or (";
const ENDED_CLOSE: &str = "expression ended, expected )";
const MISSING_OPERAND: &str = "...";
const TOKENS: &str = "selector tokens";
const PROGRAM: &str = "selector program steps";
const LEVELS: &str = "parenthesis levels";

/// Tells a word, an operator and a parenthesis apart.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TokenKind {
    /// A word that names spots.
    Word,
    /// `+`, union.
    Plus,
    /// `-`, difference.
    Minus,
    /// `&`, intersection.
    And,
    /// `(`.
    Open,
    /// `)`.
    Close,
}

impl TokenKind {
    fn of(point: u32) -> Option<Self> {
        match point {
            PLUS => Some(Self::Plus),
            MINUS => Some(Self::Minus),
            AND => Some(Self::And),
            OPEN => Some(Self::Open),
            CLOSE => Some(Self::Close),
            _ => None,
        }
    }

    /// Tells whether the token is `+`, `-` or `&`.
    #[must_use]
    pub const fn is_operator(self) -> bool {
        matches!(self, Self::Plus | Self::Minus | Self::And)
    }
}

/// Holds one word, operator or parenthesis with its span in characters.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Token {
    /// What the token is.
    pub kind: TokenKind,
    /// The character offset where the token starts: its position.
    pub start: usize,
    /// The character offset just past the token.
    pub end: usize,
}

/// Tells whether a character ends a word: whitespace, `+`, `&` or a parenthesis.
fn ends_word(host: &dyn TextHost, point: u32) -> CoreResult<bool> {
    Ok(matches!(point, PLUS | AND | OPEN | CLOSE) || is_python_space(host, point)?)
}

/// Splits text into words, operators and parentheses, as `re.finditer` with the token pattern
/// does: whitespace separates tokens and never starts one, and `-` may continue a word.
///
/// # Errors
///
/// Returns the host's error for a non-ASCII character it cannot classify, or the
/// out-of-memory error when the tokens cannot be held.
pub fn tokens(host: &dyn TextHost, expr: &Expression<'_>) -> CoreResult<Vec<Token>> {
    let mut found = Vec::new();
    let mut at = 0;
    while let Some(point) = expr.point(at) {
        if let Some(kind) = TokenKind::of(point) {
            let token = Token {
                kind,
                start: at,
                end: at + 1,
            };
            push(&mut found, token, TOKENS)?;
            at += 1;
            continue;
        }
        if is_python_space(host, point)? {
            at += 1;
            continue;
        }
        let start = at;
        at += 1;
        while let Some(next) = expr.point(at) {
            if ends_word(host, next)? {
                break;
            }
            at += 1;
        }
        let token = Token {
            kind: TokenKind::Word,
            start,
            end: at,
        };
        push(&mut found, token, TOKENS)?;
    }
    Ok(found)
}

/// Tells whether a character beside an operator glues it to a word.
fn glues(host: &dyn TextHost, point: Option<u32>) -> CoreResult<bool> {
    let Some(point) = point else {
        return Ok(false);
    };
    Ok(!is_python_space(host, point)? && point != OPEN && point != CLOSE)
}

/// Tells whether the operator at `position` touches a word on either side.
pub(crate) fn is_glued(
    host: &dyn TextHost,
    expr: &Expression<'_>,
    position: usize,
) -> CoreResult<bool> {
    let before = position.checked_sub(1).and_then(|at| expr.point(at));
    Ok(glues(host, before)? || glues(host, expr.point(position + 1))?)
}

fn position_value(position: usize) -> i64 {
    i64::try_from(position).unwrap_or(i64::MAX)
}

/// Builds the SchemaError of a refused token: its message, VALID_FORMS, its position and the
/// whole expression.
pub(crate) fn bad_token(message: String, position: usize, expr: &Expression<'_>) -> CoreError {
    CoreError::new(ErrorKind::Schema, ErrorCode::Schema, message, VALID_FORMS)
        .with_context("position", position_value(position))
        .with_context("expression", lossy(expr.bytes()).into_owned())
}

/// Writes the text of a token as Python's `repr` does.
pub(crate) fn token_repr(
    host: &dyn TextHost,
    expr: &Expression<'_>,
    token: &Token,
) -> CoreResult<String> {
    str_repr(host, &lossy(expr.slice(token.start, token.end)))
}

/// Splits text into tokens, refusing an operator with a word right before or after it.
///
/// # Errors
///
/// Returns a SchemaError at the first glued operator, or the host's error.
pub fn tokenize(host: &dyn TextHost, expr: &Expression<'_>) -> CoreResult<Vec<Token>> {
    let found = tokens(host, expr)?;
    for token in &found {
        if token.kind.is_operator() && is_glued(host, expr, token.start)? {
            return Err(bad_token(
                format!(
                    "operator {} must be separated by spaces or parentheses",
                    token_repr(host, expr, token)?
                ),
                token.start,
                expr,
            ));
        }
    }
    Ok(found)
}

/// The precedence class of an operator: `&`, or `+` and `-` together.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum OperatorClass {
    And,
    PlusMinus,
}

/// Tracks one parenthesis level by token index: where it opened and where its terms began.
#[derive(Clone, Copy, Debug)]
struct Level {
    opened: usize,
    first: Option<usize>,
    last: usize,
    class: Option<OperatorClass>,
    pending: Option<usize>,
}

impl Level {
    const fn new(opened: usize) -> Self {
        Self {
            opened,
            first: None,
            last: 0,
            class: None,
            pending: None,
        }
    }
}

/// Holds a postfix program of token indices, with the parentheses a v1 reading adds.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Parsed {
    /// Token indices of words and operators in postfix order; an operator combines the two
    /// results before it, left operand first.
    pub program: Vec<usize>,
    /// Token indices that get an added `(` before them, one entry per parenthesis.
    pub opens: Vec<usize>,
    /// Token indices that get an added `)` before them, one entry per parenthesis.
    pub closes: Vec<usize>,
}

/// Turns tokens into a postfix program one token at a time, with an explicit level stack.
struct Parser<'t, 'e> {
    host: &'t dyn TextHost,
    tokens: &'t [Token],
    expr: &'t Expression<'e>,
    wraps_mixes: bool,
    parsed: Parsed,
    levels: Vec<Level>,
}

impl Parser<'_, '_> {
    fn run(mut self) -> CoreResult<Parsed> {
        let mut wants_term = true;
        for index in 0..self.tokens.len() {
            wants_term = if wants_term {
                self.term_token(index)?
            } else {
                self.after_term(index)?
            };
        }
        let end = self.expr.len();
        if wants_term {
            return Err(bad_token(ENDED_TERM.to_owned(), end, self.expr));
        }
        if self.levels.len() > 1 {
            return Err(bad_token(ENDED_CLOSE.to_owned(), end, self.expr));
        }
        Ok(self.parsed)
    }

    fn term_token(&mut self, index: usize) -> CoreResult<bool> {
        let token = self.tokens[index];
        if token.kind == TokenKind::Word {
            push(&mut self.parsed.program, index, PROGRAM)?;
            self.close_term(index)?;
            return Ok(false);
        }
        if token.kind != TokenKind::Open {
            return Err(bad_token(
                format!("unexpected {}", token_repr(self.host, self.expr, &token)?),
                token.start,
                self.expr,
            ));
        }
        require_size(
            position_value(self.levels.len()),
            MAX_DEPTH,
            "nesting depth",
        )?;
        push(&mut self.levels, Level::new(index), LEVELS)?;
        Ok(true)
    }

    fn close_term(&mut self, start: usize) -> CoreResult<()> {
        let Some(level) = self.levels.last_mut() else {
            return Ok(());
        };
        if let Some(pending) = level.pending.take() {
            push(&mut self.parsed.program, pending, PROGRAM)?;
        }
        level.first = Some(level.first.unwrap_or(start));
        level.last = start;
        Ok(())
    }

    fn after_term(&mut self, index: usize) -> CoreResult<bool> {
        let token = self.tokens[index];
        if token.kind == TokenKind::Close && self.levels.len() > 1 {
            if let Some(closed) = self.levels.pop() {
                self.close_term(closed.opened)?;
            }
            return Ok(false);
        }
        if !token.kind.is_operator() {
            return Err(bad_token(
                format!(
                    "expected an operator, got {}",
                    token_repr(self.host, self.expr, &token)?
                ),
                token.start,
                self.expr,
            ));
        }
        let class = if token.kind == TokenKind::And {
            OperatorClass::And
        } else {
            OperatorClass::PlusMinus
        };
        let Some(&level) = self.levels.last() else {
            return Ok(true);
        };
        if level.class.is_some_and(|known| known != class) {
            if !self.wraps_mixes {
                return Err(self.mixed(index, &level)?);
            }
            push(&mut self.parsed.opens, level.first.unwrap_or(0), PROGRAM)?;
            push(&mut self.parsed.closes, index, PROGRAM)?;
        }
        if let Some(open) = self.levels.last_mut() {
            open.class = Some(class);
            open.pending = Some(index);
        }
        Ok(true)
    }

    /// Returns the text of the operand right of the operator at `index`, or `...` when none
    /// follows.
    fn right_operand(&self, index: usize) -> CoreResult<String> {
        let following = &self.tokens[index + 1..];
        let Some(first) = following.first() else {
            return Ok(MISSING_OPERAND.to_owned());
        };
        if !matches!(first.kind, TokenKind::Word | TokenKind::Open) {
            return Ok(MISSING_OPERAND.to_owned());
        }
        let mut depth: i64 = 0;
        for token in following {
            depth += i64::from(token.kind == TokenKind::Open);
            depth -= i64::from(token.kind == TokenKind::Close);
            if depth == 0 {
                return Ok(lossy(self.expr.slice(first.start, token.end)).into_owned());
            }
        }
        self.expr.stripped(self.host, first.start, self.expr.len())
    }

    /// Builds the MIXED_OPERATORS error of the operator at `index`, naming both readings.
    fn mixed(&self, index: usize, level: &Level) -> CoreResult<CoreError> {
        let operator = self.tokens[index];
        let start = self.tokens[level.first.unwrap_or(0)].start;
        let last = self.tokens[level.last].start;
        let left = self.expr.stripped(self.host, start, operator.start)?;
        let tail = self.expr.stripped(self.host, last, operator.start)?;
        let right = self.right_operand(index)?;
        let shown = lossy(self.expr.slice(operator.start, operator.end));
        let other = if level.class == Some(OperatorClass::And) {
            "&"
        } else {
            "+ or -"
        };
        let head = lossy(self.expr.slice(start, last));
        Ok(CoreError::new(
            ErrorKind::Schema,
            ErrorCode::MixedOperators,
            format!(
                "operator {} mixes with {other} at one parenthesis level",
                token_repr(self.host, self.expr, &operator)?
            ),
            format!("write ({left}) {shown} {right} or {head}({tail} {shown} {right})"),
        )
        .with_context("position", position_value(operator.start))
        .with_context("expression", lossy(self.expr.bytes()).into_owned()))
    }
}

/// Turns tokens into a postfix program; `+` and `-` combine left to right, `&` chains with
/// itself, and a level that mixes `&` with `+` or `-` is refused or, with `wraps_mixes`, given
/// the parentheses of the left-to-right reading.
///
/// # Errors
///
/// Returns a SchemaError at the first token out of place, at the end of text that stops short,
/// for nesting deeper than MAX_DEPTH, and (without `wraps_mixes`) MIXED_OPERATORS at the
/// second operator kind of a level.
pub fn parse(
    host: &dyn TextHost,
    expr: &Expression<'_>,
    tokens: &[Token],
    wraps_mixes: bool,
) -> CoreResult<Parsed> {
    let mut levels = vec_for(1, LEVELS)?;
    push(&mut levels, Level::new(0), LEVELS)?;
    Parser {
        host,
        tokens,
        expr,
        wraps_mixes,
        parsed: Parsed::default(),
        levels,
    }
    .run()
}

/// Parses selector text into its tokens and postfix program, checking its syntax but not its
/// words.
///
/// # Errors
///
/// Returns the SchemaError of text over MAX_TEXT_CHARS characters, a glued operator or a
/// syntax error, as `tokenize` and `parse` do.
pub fn parse_selector<'a>(
    host: &dyn TextHost,
    bytes: &'a [u8],
) -> CoreResult<(Expression<'a>, Vec<Token>, Parsed)> {
    let expr = Expression::new(bytes)?;
    let found = tokenize(host, &expr)?;
    let parsed = parse(host, &expr, &found, false)?;
    Ok((expr, found, parsed))
}
