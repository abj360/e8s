//! time --- the count timeline and its clock, from the `e8s.time` package
//!
//! Contains:
//!     clock: compiles a timeline into its clock and converts counts and seconds with it
//!     describe: renders a count as readable time for the canvas and agent
//!     pieces: the ramp and steady pieces a clock is cut into, and the seconds each one takes
//!     timeline: the timeline fields the clock reads, and their flat encoding for the wasm build

pub mod clock;
pub mod describe;
pub mod pieces;
pub mod timeline;

#[cfg(test)]
mod clock_tests;
