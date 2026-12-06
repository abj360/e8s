//! lattice --- fills an area with a grid, offset or hex lattice of spots
//!
//! The lattice is laid in the area's own frame, turned by the fill angle about the anchor, one
//! lattice point on the anchor, and its points are kept where they lie inside the area. Each
//! value follows the numpy expression of `e8s.geo.spacing.fill` element by element; the row and
//! column numbers are Python integers there, which every float here holds exactly or rounds as
//! Python's `float()` rounds them.
//!
//! Contains:
//!     HEX_ROW_FACTOR: the row step of a hex lattice, as a share of the interval
//!     LATTICE_ROW_PAD: the rows the size estimate adds beyond the area's height
//!     LATTICE_COL_PAD: the columns the size estimate adds beyond the area's width
//!     Pattern: a grid, an offset grid whose odd rows shift by half, or a hex lattice
//!     Pattern::named(): reads a pattern by name; any name but grid and hex shifts odd rows
//!     Axis: the lattice numbers along one axis: the first and how many
//!     lattice_estimate(): bounds the lattice points that cover a box, from its size alone
//!     lattice_axes(): returns the row step and the row and column numbers that cover a box
//!     require_lattice_size(): refuses a box whose lattice estimate is over MAX_POINTS
//!     fill_points(): returns the lattice points inside an area, turned back by the fill angle

use crate::base::{CoreResult, ErrorCode, ErrorKind};

use super::alloc::{push, vec_for};
use super::area::AreaIndex;
use super::errors::reject_nan;
use super::numeric::{DEG_TO_RAD, Point};
use super::rings::Location;
use super::spacing::require_estimate;

/// The row step of a hex lattice as a share of the interval: `math.sqrt(3) / 2`.
pub const HEX_ROW_FACTOR: f64 = 0.866_025_403_784_438_6;
/// The rows the size estimate adds beyond the area's height: the builder's two extra rows
/// below and three above, so the estimate bounds what it lays.
pub const LATTICE_ROW_PAD: f64 = 5.0;
/// The columns the size estimate adds beyond the area's width: three extra on either side
/// and one for the ceiling.
pub const LATTICE_COL_PAD: f64 = 7.0;
const ROWS_BELOW: f64 = 1.0;
const ROWS_ABOVE: f64 = 2.0;
const COLS_BEFORE: f64 = 2.0;
const COLS_AFTER: f64 = 3.0;
const LATTICE_POINTS: &str = "lattice points";
const KEPT: &str = "kept spots";

/// A grid, an offset grid whose odd rows shift by half an interval, or a hex lattice.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pattern {
    /// Rows and columns `interval` apart.
    Grid,
    /// A grid whose odd rows shift by half an interval.
    Offset,
    /// An offset grid whose rows are `interval * HEX_ROW_FACTOR` apart.
    Hex,
}

impl Pattern {
    /// Reads a pattern by name as `fill` did: "grid" and "hex" name themselves, and any other
    /// name lays an offset grid.
    #[must_use]
    pub fn named(name: &str) -> Self {
        match name {
            "grid" => Self::Grid,
            "hex" => Self::Hex,
            _ => Self::Offset,
        }
    }

    fn row_step(self, interval: f64) -> f64 {
        if self == Self::Hex {
            interval * HEX_ROW_FACTOR
        } else {
            interval
        }
    }
}

/// The lattice numbers along one axis: `first + k` for k in `0..count`, where `first` is the
/// Python integer the builder starts from, held as a float.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Axis {
    /// The floor (or ceiling) the numbers count from, before the pad below.
    pub base: f64,
    /// How far below `base` the first number lies.
    pub below: f64,
    /// How many numbers the axis holds.
    pub count: usize,
}

impl Axis {
    fn spanning(low: f64, high: f64, below: f64, above: f64) -> Self {
        let base = low.floor();
        let span = (high.ceil() - base) + (above + below);
        let count = if span > 0.0 { span as usize } else { 0 };
        Self { base, below, count }
    }

    /// Returns the k-th number as `float(base - below + k)` rounds it.
    #[must_use]
    pub fn at(&self, k: usize) -> f64 {
        self.base + (k as f64 - self.below)
    }
}

/// Bounds the lattice points that cover the box `(min_x, min_y, max_x, max_y)`, measured from
/// the anchor: the rows and columns of its height and width plus their pads.
#[must_use]
pub fn lattice_estimate(bounds: [f64; 4], interval: f64, pattern: Pattern) -> f64 {
    let [min_x, min_y, max_x, max_y] = bounds;
    let row_step = pattern.row_step(interval);
    let rows = max_y / row_step - min_y / row_step + LATTICE_ROW_PAD;
    let cols = max_x / interval - min_x / interval + LATTICE_COL_PAD;
    rows * cols
}

/// Returns the row step and the row and column numbers whose lattice covers the box: one row
/// below and two above it, two columns before and three after.
#[must_use]
pub fn lattice_axes(bounds: [f64; 4], interval: f64, pattern: Pattern) -> (f64, Axis, Axis) {
    let [min_x, min_y, max_x, max_y] = bounds;
    let row_step = pattern.row_step(interval);
    let rows = Axis::spanning(min_y / row_step, max_y / row_step, ROWS_BELOW, ROWS_ABOVE);
    let cols = Axis::spanning(min_x / interval, max_x / interval, COLS_BEFORE, COLS_AFTER);
    (row_step, rows, cols)
}

/// Refuses a box, measured from the anchor, whose lattice estimate is not finite or is over
/// MAX_POINTS, before any point is laid.
///
/// # Errors
///
/// Returns the SpacingError `require_estimate` words for "lattice points".
pub fn require_lattice_size(bounds: [f64; 4], interval: f64, pattern: Pattern) -> CoreResult<()> {
    require_estimate(lattice_estimate(bounds, interval, pattern), LATTICE_POINTS)
}

/// What `fill_points` lays and keeps.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Fill {
    /// The area's box in its own frame, `(min_x, min_y, max_x, max_y)`.
    pub bounds: [f64; 4],
    /// The anchor: one lattice point lies on it, and the frame turns about it.
    pub origin: Point,
    /// The distance between neighbouring columns, and rows of a grid.
    pub interval: f64,
    /// The lattice laid.
    pub pattern: Pattern,
    /// The angle the frame is turned by, counter-clockwise in degrees.
    pub angle_deg: f64,
    /// The most spots the caller has room for, or None for no limit.
    pub limit: Option<usize>,
}

fn too_many(limit: usize) -> crate::base::CoreError {
    crate::base::CoreError::new(
        ErrorKind::Spacing,
        ErrorCode::TooManySpots,
        format!("more than {limit} spots fit in the area"),
        "use a larger interval or a smaller area, or make room for more spots",
    )
    .with_context("limit", i64::try_from(limit).unwrap_or(i64::MAX))
}

/// Returns the lattice points that lie inside the area, row by row, turned back by the fill
/// angle about the anchor. `rings` are the area's rings in its own frame: the lattice keeps a
/// point inside them, not on them, so a caller passes the area grown by the fit tolerance.
///
/// With a limit, raises as soon as one more spot than the limit is kept, before the rest of the
/// lattice is tested.
///
/// # Errors
///
/// Returns a SchemaError for a NaN input, the SpacingError of `require_lattice_size`, a
/// SpacingError TOO_MANY_SPOTS past the limit, and the out-of-memory error when the points
/// cannot be held.
pub fn fill_points(rings: &[&[Point]], fill: &Fill) -> CoreResult<Vec<Point>> {
    let Fill {
        bounds,
        origin,
        interval,
        pattern,
        angle_deg,
        limit,
    } = *fill;
    for value in [origin[0], origin[1], interval, angle_deg] {
        reject_nan("fill", value)?;
    }
    let shifted = [
        bounds[0] - origin[0],
        bounds[1] - origin[1],
        bounds[2] - origin[0],
        bounds[3] - origin[1],
    ];
    require_lattice_size(shifted, interval, pattern)?;
    let (row_step, rows, cols) = lattice_axes(shifted, interval, pattern);
    require_estimate(rows.count as f64 * cols.count as f64, LATTICE_POINTS)?;
    let area = AreaIndex::of(rings)?;
    let mut kept: Vec<Point> = vec_for(0, KEPT)?;
    for i in 0..rows.count {
        let r = rows.at(i);
        let shift = if pattern != Pattern::Grid && libm::fmod(r, 2.0) != 0.0 {
            interval / 2.0
        } else {
            0.0
        };
        let y = r * row_step + origin[1];
        for j in 0..cols.count {
            let p = [(cols.at(j) * interval + shift) + origin[0], y];
            if area.locate(p) != Location::Interior {
                continue;
            }
            push(&mut kept, p, KEPT)?;
            if let Some(limit) = limit
                && kept.len() > limit
            {
                return Err(too_many(limit));
            }
        }
    }
    let radians = angle_deg * DEG_TO_RAD;
    let (cos, sin) = (libm::cos(radians), libm::sin(radians));
    for p in &mut kept {
        let (x, y) = (p[0] - origin[0], p[1] - origin[1]);
        *p = [
            x * cos + y * -sin + origin[0],
            x * sin + y * cos + origin[1],
        ];
    }
    Ok(kept)
}

#[cfg(test)]
mod tests {
    use super::*;

    const LATTICE_BOUNDS: [[f64; 4]; 6] = [
        [-0.01, -0.01, 2.01, 2.01],
        [-0.001, -0.001, 997.9, 997.9],
        [0.5, 0.5, 1.5, 1.5],
        [-3.2, -7.9, 11.1, 5.05],
        [0.0, 0.0, 3.0, 3.0],
        [-0.01, -0.01, 166_000.01, 2.01],
    ];
    const PATTERNS: [Pattern; 3] = [Pattern::Grid, Pattern::Offset, Pattern::Hex];

    #[test]
    fn hex_row_factor_is_half_the_root_of_three() {
        assert_eq!(HEX_ROW_FACTOR, 3.0_f64.sqrt() / 2.0);
    }

    /// Estimates at least the rows times columns that the lattice builder generates.
    #[test]
    fn test_regression_fill_estimate_bounds_the_lattice() {
        for bounds in LATTICE_BOUNDS {
            for pattern in PATTERNS {
                let (_, rows, cols) = lattice_axes(bounds, 1.0, pattern);
                let laid = rows.count as f64 * cols.count as f64;
                assert!(lattice_estimate(bounds, 1.0, pattern) >= laid);
            }
        }
    }

    /// Refuses bounds whose lattice has 1,162,049 points, over the cap of 1,000,000.
    #[test]
    fn test_regression_fill_refuses_a_lattice_just_over_the_cap() {
        let refused = require_lattice_size([-0.01, -0.01, 166_000.01, 2.01], 1.0, Pattern::Grid);
        assert_eq!(refused.map_err(|e| e.kind()), Err(ErrorKind::Spacing));
    }

    #[test]
    fn axes_count_as_python_ranges() {
        let (_, rows, cols) = lattice_axes([-0.01, -0.01, 2.01, 2.01], 1.0, Pattern::Grid);
        assert_eq!((rows.at(0), rows.count), (-2.0, 7));
        assert_eq!((cols.at(0), cols.count), (-3.0, 9));
        assert_eq!(Pattern::named("diagonal"), Pattern::Offset);
        let far = lattice_axes([-1e308, 0.0, 10.0 - 1e308, 10.0], 1.0, Pattern::Grid).2;
        assert_eq!((far.at(0), far.count), (-1e308, 5));
    }

    #[test]
    fn a_square_keeps_its_inner_points_and_refuses_past_its_limit() -> CoreResult<()> {
        let ring = [
            [-0.5, -0.5],
            [2.5, -0.5],
            [2.5, 2.5],
            [-0.5, 2.5],
            [-0.5, -0.5],
        ];
        let fill = Fill {
            bounds: [-0.5, -0.5, 2.5, 2.5],
            origin: [0.0, 0.0],
            interval: 1.0,
            pattern: Pattern::Grid,
            angle_deg: 0.0,
            limit: None,
        };
        assert_eq!(fill_points(&[&ring], &fill)?.len(), 9);
        let limited = Fill {
            limit: Some(4),
            ..fill
        };
        let refused = fill_points(&[&ring], &limited).map_err(|e| e.code());
        assert_eq!(refused, Err(ErrorCode::TooManySpots));
        Ok(())
    }
}
