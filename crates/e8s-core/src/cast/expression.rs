//! expression --- selector text as code points, so every position is a character offset
//!
//! Text arrives as text bytes (see `base::text_bytes`) and is read as code points, so every
//! position an error reports is a character offset, as Python's are.
//!
//! Contains:
//!     Expression: selector text as code points, with each character's byte offset
//!     Expression::new(): reads selector text, refusing more than MAX_TEXT_CHARS characters

use crate::base::caps::{MAX_TEXT_CHARS, require_size};
use crate::base::error::CoreResult;
use crate::base::text::TextHost;
use crate::base::text_bytes::{first_char, is_python_space, lossy};
use crate::geo::alloc::{push, vec_for};

const CHARACTERS: &str = "selector characters";

/// Holds selector text as code points, with the byte offset where each character starts.
pub struct Expression<'a> {
    bytes: &'a [u8],
    points: Vec<u32>,
    starts: Vec<usize>,
}

impl<'a> Expression<'a> {
    /// Reads selector text bytes, refusing text of more than MAX_TEXT_CHARS characters before
    /// decoding it.
    ///
    /// # Errors
    ///
    /// Returns require_size's SchemaError for text over MAX_TEXT_CHARS characters, or the
    /// out-of-memory error when its characters cannot be held.
    pub fn new(bytes: &'a [u8]) -> CoreResult<Self> {
        let count = bytes.iter().filter(|&&byte| byte & 0xc0 != 0x80).count();
        require_size(
            i64::try_from(count).unwrap_or(i64::MAX),
            MAX_TEXT_CHARS,
            "expression characters",
        )?;
        let mut points = vec_for(count, CHARACTERS)?;
        let mut starts = vec_for(count + 1, CHARACTERS)?;
        let mut at = 0;
        while let Some((point, length)) = first_char(&bytes[at..]) {
            push(&mut points, point, CHARACTERS)?;
            push(&mut starts, at, CHARACTERS)?;
            at += length;
        }
        push(&mut starts, bytes.len(), CHARACTERS)?;
        Ok(Self {
            bytes,
            points,
            starts,
        })
    }

    /// Returns the number of characters.
    #[must_use]
    pub fn len(&self) -> usize {
        self.points.len()
    }

    /// Tells whether the text is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.points.is_empty()
    }

    /// Returns the text bytes of the characters from `start` up to `end`.
    #[must_use]
    pub fn slice(&self, start: usize, end: usize) -> &'a [u8] {
        let end = end.min(self.len());
        &self.bytes[self.starts[start.min(end)]..self.starts[end]]
    }

    /// Returns the whole text bytes.
    #[must_use]
    pub const fn bytes(&self) -> &'a [u8] {
        self.bytes
    }

    /// Returns the code point at character offset `at`, or None past the end.
    pub(crate) fn point(&self, at: usize) -> Option<u32> {
        self.points.get(at).copied()
    }

    /// Returns `end` moved back over Python whitespace, as `text[start:end].rstrip()` ends.
    fn trimmed_end(&self, host: &dyn TextHost, start: usize, end: usize) -> CoreResult<usize> {
        let mut end = end;
        while end > start && is_python_space(host, self.points[end - 1])? {
            end -= 1;
        }
        Ok(end)
    }

    /// Returns the text from `start` to `end` with trailing whitespace cut, as a string.
    pub(crate) fn stripped(
        &self,
        host: &dyn TextHost,
        start: usize,
        end: usize,
    ) -> CoreResult<String> {
        let end = self.trimmed_end(host, start, end)?;
        Ok(lossy(self.slice(start, end)).into_owned())
    }
}
