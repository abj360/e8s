//! sheet --- sheet templates, coordinate systems and bounds of the `e8s.sheet` package
//!
//! Contains:
//!     bounds: tells whether a point lies on a sheet's outline or walkable area, edges included
//!     similarity: fits the least-squares similarity between two sets of matched sheet points

pub mod bounds;
pub mod similarity;
