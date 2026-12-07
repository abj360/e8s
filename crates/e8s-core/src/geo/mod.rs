//! geo --- curves, shapes, regions, spacing and transforms of the `e8s.geo` package
//!
//! Contains:
//!     alloc: reserves the vectors whose size comes from input, refusing what does not fit
//!     affine: builds affine matrices and maps points, facings and curve frames through them
//!     area: locates points against an area of many rings, as a prepared GEOS geometry does
//!     arc_length: the chord table that maps arc length to a curve's native parameter
//!     box_grid: finds, for each box, the boxes that may hold it, through a grid of cells
//!     breaks: the arc lengths where a curve's pieces meet
//!     build: converts the fields of each curve model into a curve
//!     build_join: builds joins and trims of curves, with their depth and break count
//!     budget: the step budget that bounds one polygon validity check
//!     chains: cuts a polygon's rings into monotone chains and pairs two chains' segments
//!     checks: the input and result checks of transforms, and the unknown-option error
//!     curve: the eleven curve kinds and their arc-length evaluation
//!     errors: the GeometryError and ZeroLengthError values the curve core raises
//!     flatten: approximates a curve by a polyline within a chord tolerance
//!     fminbound: minimizes a function on an interval by Brent's method, as scipy's bounded
//!         `minimize_scalar` does
//!     font_strokes: samples font stroke path data into points for measuring
//!     fonts: checks the strokes of a stroke font
//!     locate: locates many points against a polygon through an index of its edges by height
//!     lattice: fills an area with a grid, offset or hex lattice of spots
//!     measure: lengths, centroids, bounds, gaps, distances, curvature and mirror symmetry
//!     neighbours: finds the distance from a point to its nearest neighbour through a k-d tree
//!     native: the native parameterizations of the sampled curve kinds
//!     numeric: the array rules the curve port keeps from numpy and CPython
//!     predicates: exact orientation of three points, and the segment and angle tests on it
//!     project: finds the arc length of the point on a curve closest to a target
//!     rings: the rings of a polygon: their cleaned vertices, area and where a point lies
//!     scatter: samples an area by Bridson's Poisson-disk method, every pair a minimum gap apart
//!     select: picks spots from candidates: well spread, at random, or nearest an anchor
//!     snapping: snaps points to a grid, lines them up and evens them out
//!     spacing: the arc lengths of spots spaced along a curve, blocks and rings of spots
//!     svg: parses SVG path data into line, quadratic, cubic and elliptical arc pieces
//!     svg_arc: converts an SVG arc from endpoint to center parameterization
//!     svg_tokens: splits SVG path data into command letters, numbers and arc flags
//!     sweep: finds the segment pairs of a polygon's rings whose boxes meet, within a budget
//!     text: the built-in single-stroke simplex font
//!     text_layout: maps placed glyphs' strokes onto the stage plane, within the layout caps
//!     text_matrix: the 3x3 affine products text layout builds, with numpy's error flags
//!     transform: pushes points along rays, respaces them along a polyline and blends them
//!     validity: decides whether a polygon is valid as `shapely.is_valid` decides it

pub mod affine;
pub mod alloc;
#[cfg(test)]
mod alloc_sites;
pub mod arc_length;
pub mod area;
pub mod box_grid;
pub mod breaks;
pub mod budget;
pub mod build;
pub mod build_join;
pub mod chains;
pub mod checks;
pub mod curve;
pub mod errors;
pub mod flatten;
pub mod fminbound;
#[cfg(test)]
mod fminbound_cases;
pub mod font_strokes;
pub mod fonts;
pub mod lattice;
pub mod locate;
pub mod measure;
pub mod native;
pub mod neighbours;
pub mod numeric;
pub mod predicates;
pub mod project;
pub mod rings;
pub mod scatter;
pub mod select;
pub mod snapping;
pub mod spacing;
pub mod svg;
pub mod svg_arc;
pub mod svg_tokens;
pub mod sweep;
pub mod text;
pub mod text_layout;
pub mod text_matrix;
pub mod transform;
pub mod validity;
