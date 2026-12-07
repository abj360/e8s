//! cast --- spots, groups and the selection grammar of the `e8s.cast` package
//!
//! Contains:
//!     expression: selector text as code points, so every position is a character offset
//!     grammar: the selection language's tokens, its iterative parser and its refusals
//!     normalize: reads selector text without a show: v1 rewriting and label dependence

pub mod expression;
pub mod grammar;
pub mod normalize;

#[cfg(test)]
mod grammar_tests;
