//! evaluate --- runs a parsed selector on a universe with one explicit stack
//!
//! Contains:
//!     OrderedSet: spot numbers in insertion order, with constant-time membership and removal
//!     evaluate(): runs a postfix program on ordered sets of spot numbers
//!     select(): parses selector text and resolves it against a universe

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

use super::grammar::{Expression, Parsed, Token, TokenKind, parse_selector};
use super::universe::Universe;
use crate::base::error::{CoreError, CoreResult};
use crate::base::text::TextHost;
use crate::geo::alloc::{push, vec_for};

/// Marks a removed entry of an ordered set's order.
const REMOVED: usize = usize::MAX;
/// Spreads spot numbers over the hash table: the 64-bit golden-ratio multiplier.
const SPREAD: u64 = 0x9e37_79b9_7f4a_7c15;
const SPOT_NUMBERS: &str = "spot numbers";
const OPERANDS: &str = "selector operands";

/// Hashes a spot number by one multiplication; numbers are dense, so this spreads them well.
#[derive(Default)]
struct NumberHasher(u64);

impl Hasher for NumberHasher {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.0 = (self.0.rotate_left(8) ^ u64::from(byte)).wrapping_mul(SPREAD);
        }
    }

    fn write_usize(&mut self, value: usize) {
        self.0 = (value as u64).wrapping_mul(SPREAD);
    }
}

type Slots = HashMap<usize, usize, BuildHasherDefault<NumberHasher>>;

/// Holds spot numbers in insertion order, as a Python dict holds its keys.
///
/// A removed number leaves a mark in the order, so removal costs no shift; adding it back
/// appends it at the end. A removal that leaves more marks than numbers compacts the order,
/// so its length stays within twice the numbers held, however long the expression.
#[derive(Default)]
pub struct OrderedSet {
    order: Vec<usize>,
    slots: Slots,
    marks: usize,
}

impl OrderedSet {
    /// Builds a set of `numbers`, keeping each number's first place.
    ///
    /// # Errors
    ///
    /// Returns the out-of-memory error when the set cannot be held.
    pub fn of(numbers: &[usize]) -> CoreResult<Self> {
        let mut set = Self {
            order: vec_for(numbers.len(), SPOT_NUMBERS)?,
            slots: Slots::default(),
            marks: 0,
        };
        set.reserve_slots(numbers.len())?;
        for &number in numbers {
            set.insert(number)?;
        }
        Ok(set)
    }

    fn reserve_slots(&mut self, additional: usize) -> CoreResult<()> {
        self.slots.try_reserve(additional).map_err(|err| {
            CoreError::out_of_memory(format!(
                "cannot allocate {additional} more {SPOT_NUMBERS}: {err}"
            ))
        })
    }

    fn insert(&mut self, number: usize) -> CoreResult<()> {
        if !self.slots.contains_key(&number) {
            self.slots.insert(number, self.order.len());
            push(&mut self.order, number, SPOT_NUMBERS)?;
        }
        Ok(())
    }

    fn contains(&self, number: usize) -> bool {
        self.slots.contains_key(&number)
    }

    /// Returns the numbers in order.
    pub fn iter(&self) -> impl Iterator<Item = usize> + '_ {
        self.order
            .iter()
            .copied()
            .filter(|&number| number != REMOVED)
    }

    /// Returns the number of marks the order holds, for tests of its compaction.
    #[cfg(test)]
    pub(crate) const fn marks(&self) -> usize {
        self.marks
    }

    /// Adds the numbers of `right` that are new, in their order.
    pub(crate) fn union(&mut self, right: &Self) -> CoreResult<()> {
        self.reserve_slots(right.slots.len())?;
        for number in right.iter() {
            self.insert(number)?;
        }
        Ok(())
    }

    /// Removes the numbers of `right`, then compacts the order once marks outnumber numbers.
    pub(crate) fn difference(&mut self, right: &Self) {
        for number in right.iter() {
            if let Some(slot) = self.slots.remove(&number) {
                self.order[slot] = REMOVED;
                self.marks += 1;
            }
        }
        if self.marks > self.slots.len() {
            self.compact();
        }
    }

    /// Drops the marks from the order, keeping the numbers' order and their slots in step.
    fn compact(&mut self) {
        self.order.retain(|&number| number != REMOVED);
        for (slot, &number) in self.order.iter().enumerate() {
            self.slots.insert(number, slot);
        }
        self.marks = 0;
    }

    /// Keeps, in order, only the numbers `right` holds too.
    pub(crate) fn intersection(&self, right: &Self) -> CoreResult<Self> {
        let mut kept = vec_for(self.slots.len().min(right.slots.len()), SPOT_NUMBERS)?;
        for number in self.iter().filter(|&number| right.contains(number)) {
            push(&mut kept, number, SPOT_NUMBERS)?;
        }
        Self::of(&kept)
    }
}

/// Runs a postfix program on ordered sets of spot numbers with one explicit stack.
///
/// A result keeps its left operand's order, then adds new numbers from the right in their
/// order. `+` and `-` edit the left operand in place and cost only the size of the right one.
///
/// # Errors
///
/// Returns the error of the first word, in program order, that does not resolve, or the
/// out-of-memory error when a result cannot be held.
pub fn evaluate(
    host: &dyn TextHost,
    universe: &Universe,
    expr: &Expression<'_>,
    tokens: &[Token],
    parsed: &Parsed,
) -> CoreResult<Vec<usize>> {
    let mut stack: Vec<OrderedSet> = Vec::new();
    for &index in &parsed.program {
        let token = &tokens[index];
        if token.kind == TokenKind::Word {
            let found = OrderedSet::of(&universe.resolve_word(host, expr, token)?)?;
            push(&mut stack, found, OPERANDS)?;
            continue;
        }
        let (Some(right), Some(left)) = (stack.pop(), stack.last_mut()) else {
            return Ok(Vec::new());
        };
        match token.kind {
            TokenKind::Plus => left.union(&right)?,
            TokenKind::Minus => left.difference(&right),
            _ => *left = left.intersection(&right)?,
        }
    }
    let Some(result) = stack.first() else {
        return Ok(Vec::new());
    };
    let mut picked = vec_for(result.slots.len(), SPOT_NUMBERS)?;
    for number in result.iter() {
        push(&mut picked, number, SPOT_NUMBERS)?;
    }
    Ok(picked)
}

/// Resolves selector text against a universe: the numbers of the picked spots, in order.
///
/// `+` and `-` apply left to right; `&` chains with itself but needs parentheses to mix with
/// `+` or `-`. Ranges keep range order and skip missing middle labels; other words keep the
/// universe's order; `form:` keeps member order.
///
/// # Errors
///
/// Returns the SchemaError of a syntax error before any word resolves, then the error of the
/// first word that does not.
pub fn select(host: &dyn TextHost, universe: &Universe, bytes: &[u8]) -> CoreResult<Vec<usize>> {
    let (expr, tokens, parsed) = parse_selector(host, bytes)?;
    evaluate(host, universe, &expr, &tokens, &parsed)
}
