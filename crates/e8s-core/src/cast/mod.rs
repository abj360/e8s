//! cast --- spots, groups and the selection grammar of the `e8s.cast` package
//!
//! Contains:
//!     expression: selector text as code points, so every position is a character offset
//!     grammar: the selection language's tokens, its iterative parser and its refusals
//!     normalize: reads selector text without a show: v1 rewriting and label dependence
//!     universe: what a selector resolves against: spot IDs, cast tables and forms
//!     reserve: fallible copies and table rows for building a universe
//!     refusals: the errors a universe raises for a word or ID that names nothing
//!     evaluate: runs a parsed selector on a universe with one explicit stack
//!     picks: spatial picks of spots, with the distance Python's `math.dist` gives

pub mod evaluate;
pub mod expression;
pub mod grammar;
pub mod normalize;
pub mod picks;
mod refusals;
pub mod reserve;
pub mod universe;

#[cfg(test)]
mod grammar_tests;
#[cfg(test)]
mod picks_tests;
#[cfg(test)]
mod universe_tests;
