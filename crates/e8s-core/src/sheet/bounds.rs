//! bounds --- tells whether a point lies on a sheet's surface or in its walkable area, the
//! boundary included
//!
//! A sheet area is a shell and its holes, read once from the sheet's model. A point is covered
//! when it lies inside the area or on any of its rings: GEOS `covers`, decided by the parity of
//! ray crossings with exact orientation tests.
//!
//! Contains:
//!     SheetArea: the rings of a sheet's outline or walkable area
//!     SheetArea::new(): keeps an area's shell and holes, refusing a NaN coordinate
//!     SheetArea::covers(): tells whether a point lies on the area, its boundary included

use crate::base::{CoreError, CoreResult, ErrorCode, ErrorKind};
use crate::geo::alloc::{push, vec_for};
use crate::geo::area::AreaIndex;
use crate::geo::numeric::Point;
use crate::geo::rings::Location;

const RINGS: &str = "sheet area rings";
const POINT_FIELD: &str = "p";
const RING_FIELD: &str = "ring points";

/// The rings of a sheet's outline or walkable area: the shell first, then each hole.
#[derive(Clone, Debug, PartialEq)]
pub struct SheetArea {
    rings: Vec<Vec<Point>>,
}

fn not_a_number(field: &'static str) -> CoreError {
    CoreError::new(
        ErrorKind::Schema,
        ErrorCode::Schema,
        format!("{field} must be a number, got nan"),
        "pass coordinates as numbers in meters; NaN marks no place on a sheet",
    )
    .with_context("field", field)
}

impl SheetArea {
    /// Keeps an area's shell and holes, each a ring of points, closed or not.
    ///
    /// # Errors
    ///
    /// Returns a SchemaError for a NaN coordinate, or the out-of-memory error when the rings
    /// cannot be held.
    pub fn new(shell: Vec<Point>, holes: Vec<Vec<Point>>) -> CoreResult<Self> {
        let mut rings = vec_for(holes.len().saturating_add(1), RINGS)?;
        push(&mut rings, shell, RINGS)?;
        for hole in holes {
            push(&mut rings, hole, RINGS)?;
        }
        if rings.iter().flatten().flatten().any(|value| value.is_nan()) {
            return Err(not_a_number(RING_FIELD));
        }
        Ok(Self { rings })
    }

    /// Tells whether `p` lies on the area: inside it or on any of its rings, never inside a
    /// hole. An infinite coordinate is off every area.
    ///
    /// # Errors
    ///
    /// Returns a SchemaError for a NaN coordinate, or the out-of-memory error when the rings'
    /// index cannot be held.
    pub fn covers(&self, p: Point) -> CoreResult<bool> {
        if p.iter().any(|value| value.is_nan()) {
            return Err(not_a_number(POINT_FIELD));
        }
        let mut slices = vec_for(self.rings.len(), RINGS)?;
        slices.extend(self.rings.iter().map(Vec::as_slice));
        Ok(AreaIndex::of(&slices)?.locate(p) != Location::Exterior)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SQUARE: [Point; 4] = [[-5.0, 0.0], [5.0, 0.0], [5.0, 6.0], [-5.0, 6.0]];
    const HOLE: [Point; 4] = [[-1.0, 1.0], [1.0, 1.0], [1.0, 2.0], [-1.0, 2.0]];

    fn holed() -> CoreResult<SheetArea> {
        SheetArea::new(SQUARE.to_vec(), vec![HOLE.to_vec()])
    }

    #[test]
    fn edges_and_vertices_are_covered_and_a_hair_outside_is_not() -> CoreResult<()> {
        let area = SheetArea::new(SQUARE.to_vec(), Vec::new())?;
        for p in [[5.0, 6.0], [0.0, 0.0], [-5.0, 3.0], [1.0, 1.0]] {
            assert!(area.covers(p)?, "{p:?}");
        }
        for p in [
            [5.0, 6.000_000_000_000_001],
            [0.0, -1e-300],
            [-5.000_000_000_000_001, 3.0],
        ] {
            assert!(!area.covers(p)?, "{p:?}");
        }
        Ok(())
    }

    #[test]
    fn holes_are_off_the_area_and_their_edges_on_it() -> CoreResult<()> {
        let area = holed()?;
        assert!(!area.covers([0.0, 1.5])?);
        assert!(area.covers([1.0, 1.5])?);
        assert!(area.covers([-1.0, 2.0])?);
        assert!(area.covers([0.0, 0.5])?);
        Ok(())
    }

    #[test]
    fn infinite_points_are_off_and_nan_is_refused() -> CoreResult<()> {
        let area = holed()?;
        assert!(!area.covers([f64::INFINITY, 1.0])?);
        assert!(!area.covers([0.0, f64::NEG_INFINITY])?);
        let refused = area.covers([f64::NAN, 1.0]);
        assert!(matches!(refused, Err(err) if err.code() == ErrorCode::Schema));
        let ring = SheetArea::new(vec![[0.0, 0.0], [1.0, f64::NAN], [0.0, 1.0]], Vec::new());
        assert!(matches!(ring, Err(err) if err.code() == ErrorCode::Schema));
        Ok(())
    }
}
