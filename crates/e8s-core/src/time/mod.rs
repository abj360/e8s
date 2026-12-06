//! time --- the count timeline and its clock, from the `e8s.time` package
//!
//! Contains:
//!     clock: compiles a timeline into its clock and converts counts and seconds with it
//!     describe: renders a count as readable time for the canvas and agent
//!     measures: converts counts to 1-based measure labels and back, honouring length changes
//!     pieces: the ramp and steady pieces a clock is cut into, and the seconds each one takes
//!     timeline: the timeline fields the clock reads, and their flat encoding for the wasm build
//!     validate: reports structural problems in a timeline as issues, not errors

pub mod clock;
pub mod describe;
pub mod measures;
pub mod pieces;
pub mod timeline;
pub mod validate;

#[cfg(test)]
mod clock_tests;
