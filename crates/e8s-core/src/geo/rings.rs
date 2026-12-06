//! rings --- the rings of a polygon: their cleaned vertices, area and where a point lies
//!
//! A ring arrives as its coordinates, closed or not; the ring closes back to its first point
//! as Shapely closes it. Areas follow the shoelace sum taken about the first vertex, over the
//! coordinates as given, so repeated points change nothing; a signed area takes its sign from
//! the exact turn at the ring's lowest vertex, as Shapely's `is_ccw` does for simple rings.
//! Locating a point counts the ring's crossings of a ray toward +x with exact orientations, so a
//! point on an edge or a vertex is on the boundary, as GEOS `covers` treats it. A point beyond
//! a ring's box is outside before any edge is tested, as in GEOS.
//!
//! Contains:
//!     Envelope: the bounding box of a ring
//!     Ring: a ring's vertices without consecutive repeats, closed once
//!     Ring::from_coords(): cleans a ring's coordinates, refusing NaN
//!     Envelope::of_points(): returns the box of a run of points
//!     Ring::vertex_count(), vertex(), segment(), neighbours(), envelope(): read the cleaned ring
//!     Location: where a point lies against an area: inside, on the boundary or outside
//!     ring_signed_area(): returns a ring's area, positive when it runs counter-clockwise
//!     polygon_area(): returns a polygon's area: its shell's less its holes'
//!     closed_at(), closed_len(): read a ring's coordinates as closed back to the first
//!     locate_in_ring(): tells where a point lies against the area a ring encloses
//!     locate_in_boxed_ring(): does so given the ring's box, outside for a point beyond it
//!     parity(): turns a count of ray crossings into inside or outside
//!     ray_step(): steps the ray-crossing count over one edge
//!     locate_in_polygon(): tells where a point lies against a polygon with holes

use crate::base::CoreResult;

use super::alloc::vec_for;
use super::errors::reject_nan;
use super::numeric::Point;
use super::predicates::{Turn, orientation};

const COORDINATES: &str = "polygon coordinates";
const VERTICES: &str = "ring vertices";

/// The bounding box of a ring.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Envelope {
    /// The smallest x.
    pub min_x: f64,
    /// The largest x.
    pub max_x: f64,
    /// The smallest y.
    pub min_y: f64,
    /// The largest y.
    pub max_y: f64,
}

impl Envelope {
    /// The box of no points, which every box covers.
    pub const EMPTY: Self = Self {
        min_x: f64::INFINITY,
        max_x: f64::NEG_INFINITY,
        min_y: f64::INFINITY,
        max_y: f64::NEG_INFINITY,
    };

    /// Returns the box grown to hold `p`.
    #[must_use]
    pub fn with(self, p: Point) -> Self {
        Self {
            min_x: self.min_x.min(p[0]),
            max_x: self.max_x.max(p[0]),
            min_y: self.min_y.min(p[1]),
            max_y: self.max_y.max(p[1]),
        }
    }

    /// Returns the box of the segment from `a` to `b`.
    #[must_use]
    pub fn of_segment(a: Point, b: Point) -> Self {
        Self::EMPTY.with(a).with(b)
    }

    /// Returns the box of a run of points; empty when there are none.
    #[must_use]
    pub fn of_points(points: &[Point]) -> Self {
        points.iter().fold(Self::EMPTY, |acc, p| acc.with(*p))
    }

    /// Returns the smallest box holding both boxes.
    #[must_use]
    pub fn union(self, other: Self) -> Self {
        Self {
            min_x: self.min_x.min(other.min_x),
            max_x: self.max_x.max(other.max_x),
            min_y: self.min_y.min(other.min_y),
            max_y: self.max_y.max(other.max_y),
        }
    }

    /// Returns the box's low and high ends along an axis: 0 for x, 1 for y.
    #[must_use]
    pub const fn along(&self, axis: usize) -> (f64, f64) {
        if axis == 0 {
            (self.min_x, self.max_x)
        } else {
            (self.min_y, self.max_y)
        }
    }

    /// Tells whether the two closed boxes share a point.
    #[must_use]
    pub fn meets(&self, other: &Self) -> bool {
        self.min_x <= other.max_x
            && other.min_x <= self.max_x
            && self.min_y <= other.max_y
            && other.min_y <= self.max_y
    }

    /// Tells whether the closed box holds `p`.
    #[must_use]
    pub fn holds(&self, p: Point) -> bool {
        p[0] >= self.min_x && p[0] <= self.max_x && p[1] >= self.min_y && p[1] <= self.max_y
    }

    /// Tells whether this box holds every point of `other`.
    #[must_use]
    pub fn covers(&self, other: &Self) -> bool {
        other.min_x >= self.min_x
            && other.max_x <= self.max_x
            && other.min_y >= self.min_y
            && other.max_y <= self.max_y
    }
}

/// A ring's vertices without consecutive repeats, closed once by repeating the first: segment
/// `i` runs from vertex `i` to vertex `i + 1`.
#[derive(Clone, Debug, PartialEq)]
pub struct Ring {
    /// The vertices, in the given order from the given first point, then the first again.
    pub points: Vec<Point>,
    /// Whether every coordinate is finite.
    pub finite: bool,
}

impl Ring {
    /// Cleans a ring's coordinates: drops each point equal to the one before it and the points
    /// that close the ring back to its first, then closes it once.
    ///
    /// # Errors
    ///
    /// Returns a SchemaError for a NaN coordinate, and the out-of-memory error when the
    /// vertices cannot be held.
    pub fn from_coords(coords: &[Point]) -> CoreResult<Self> {
        let mut points = vec_for(coords.len().saturating_add(1), VERTICES)?;
        let mut finite = true;
        for &p in coords {
            if !(p[0].is_finite() && p[1].is_finite()) {
                reject_nan(COORDINATES, p[0])?;
                reject_nan(COORDINATES, p[1])?;
                finite = false;
            }
            if points.last() != Some(&p) {
                points.push(p);
            }
        }
        while points.len() > 1 && points.first() == points.last() {
            points.pop();
        }
        if let Some(&first) = points.first() {
            points.push(first);
        }
        Ok(Self { points, finite })
    }

    /// Returns the box of the vertices.
    #[must_use]
    pub fn envelope(&self) -> Envelope {
        Envelope::of_points(&self.points)
    }

    /// Returns how many distinct vertices, and so segments, the ring has.
    #[must_use]
    pub fn vertex_count(&self) -> usize {
        self.points.len().saturating_sub(1)
    }

    /// Returns vertex `i`, counting around the ring.
    #[must_use]
    pub fn vertex(&self, i: usize) -> Point {
        let n = self.vertex_count().max(1);
        self.points.get(i % n).copied().unwrap_or([0.0, 0.0])
    }

    /// Returns the ends of segment `i`, for `i` below the vertex count.
    #[must_use]
    pub fn segment(&self, i: usize) -> (Point, Point) {
        let at = |k: usize| self.points.get(k).copied().unwrap_or([0.0, 0.0]);
        (at(i), at(i + 1))
    }

    /// Returns the vertex before `i` and the one after it, around the ring.
    #[must_use]
    pub fn neighbours(&self, i: usize) -> (Point, Point) {
        let n = self.vertex_count().max(1);
        (self.vertex(i + n - 1), self.vertex(i + 1))
    }
}

/// Returns the coordinate at `i` of the ring closed back to its first point.
pub fn closed_at(coords: &[Point], i: usize) -> Point {
    coords
        .get(i)
        .or_else(|| coords.first())
        .copied()
        .unwrap_or([0.0, 0.0])
}

/// Returns how many coordinates the ring has once closed back to its first point.
pub fn closed_len(coords: &[Point]) -> usize {
    match (coords.first(), coords.last()) {
        (Some(first), Some(last)) if first != last => coords.len() + 1,
        _ => coords.len(),
    }
}

/// Returns the shoelace sum about the first vertex, `sum((x[i] - x[0]) * (y[i+1] - y[i-1]))
/// / 2`, over the coordinates closed back to the first: the area, signed by direction as far
/// as rounding allows.
fn shoelace(coords: &[Point]) -> f64 {
    let n = closed_len(coords);
    if n < 3 {
        return 0.0;
    }
    let x0 = closed_at(coords, 0)[0];
    let mut sum = 0.0;
    for i in 1..n - 1 {
        let x = closed_at(coords, i)[0] - x0;
        sum += x * (closed_at(coords, i + 1)[1] - closed_at(coords, i - 1)[1]);
    }
    sum / 2.0
}

/// Returns the turn a ring makes at its lowest vertex (the leftmost of the lowest), between
/// the nearest different vertices on either side: exact, and the ring's direction when it is
/// simple.
fn turn_at_lowest(coords: &[Point]) -> Turn {
    let n = closed_len(coords).saturating_sub(1);
    let lowest = (0..n).min_by(|&i, &j| {
        let (p, q) = (closed_at(coords, i), closed_at(coords, j));
        p[1].total_cmp(&q[1]).then(p[0].total_cmp(&q[0]))
    });
    let Some(lowest) = lowest else {
        return Turn::Collinear;
    };
    let at = closed_at(coords, lowest);
    let before = (1..n)
        .map(|k| closed_at(coords, (lowest + n - k) % n))
        .find(|p| *p != at);
    let after = (1..n)
        .map(|k| closed_at(coords, (lowest + k) % n))
        .find(|p| *p != at);
    match (before, after) {
        (Some(before), Some(after)) => orientation(before, at, after),
        _ => Turn::Collinear,
    }
}

/// Returns a ring's area, positive when it runs counter-clockwise and negative when it runs
/// clockwise: the size of the shoelace sum about the first vertex, over the coordinates closed
/// back to the first, signed by the exact turn at the lowest vertex, as Shapely's `is_ccw`
/// decides direction for simple rings (rings that touch or cross themselves may differ); a ring
/// with no turn there keeps the sum's own sign.
#[must_use]
pub fn ring_signed_area(coords: &[Point]) -> f64 {
    let sum = shoelace(coords);
    match turn_at_lowest(coords) {
        Turn::Left => sum.abs(),
        Turn::Right => -sum.abs(),
        Turn::Collinear => sum,
    }
}

/// Returns a polygon's area: its shell's area less each hole's, in order, every ring counted
/// whichever way it runs.
#[must_use]
pub fn polygon_area(shell: &[Point], holes: &[&[Point]]) -> f64 {
    let mut area = shoelace(shell).abs();
    for hole in holes {
        area -= shoelace(hole).abs();
    }
    area
}

/// Where a point lies against an area.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Location {
    /// Inside the area, off its boundary.
    Interior,
    /// On an edge or a vertex.
    Boundary,
    /// Outside the area.
    Exterior,
}

/// Tells where `p` lies against the area a ring of coordinates encloses, closed back to its
/// first point; repeated points are harmless.
#[must_use]
pub fn locate_in_ring(p: Point, coords: &[Point]) -> Location {
    locate_in_boxed_ring(p, coords, &Envelope::of_points(coords))
}

/// Tells where `p` lies against the area a ring encloses, given the ring's box: a point beyond
/// the box is outside before any edge is tested. Orientation products underflow to zero for
/// sides under about 1e-154 m, which would put such a point on an edge it does not touch; GEOS
/// tests each ring's box first too.
#[must_use]
pub fn locate_in_boxed_ring(p: Point, coords: &[Point], envelope: &Envelope) -> Location {
    if !envelope.holds(p) {
        return Location::Exterior;
    }
    let n = closed_len(coords);
    let mut crossings = 0_usize;
    for i in 0..n.saturating_sub(1) {
        if ray_step(
            p,
            closed_at(coords, i),
            closed_at(coords, i + 1),
            &mut crossings,
        ) {
            return Location::Boundary;
        }
    }
    parity(crossings)
}

/// Returns inside for an odd count of crossings, outside for an even one.
#[must_use]
pub const fn parity(crossings: usize) -> Location {
    if crossings % 2 == 1 {
        Location::Interior
    } else {
        Location::Exterior
    }
}

/// Steps the ray-crossing count over the edge from `a` to `b`: returns true when `p` lies on
/// the edge, else adds one to `crossings` when the edge crosses the ray from `p` toward +x,
/// counting an edge's lower end in and its upper end out.
#[must_use]
pub fn ray_step(p: Point, a: Point, b: Point, crossings: &mut usize) -> bool {
    if a[0] < p[0] && b[0] < p[0] {
        return false;
    }
    if p == a || p == b {
        return true;
    }
    if a[1] == p[1] && b[1] == p[1] {
        return p[0] >= a[0].min(b[0]) && p[0] <= a[0].max(b[0]);
    }
    if (a[1] > p[1]) == (b[1] > p[1]) {
        return false;
    }
    let turn = orientation(a, b, p);
    if turn == Turn::Collinear {
        return true;
    }
    if (turn == Turn::Left) == (b[1] > a[1]) {
        *crossings += 1;
    }
    false
}

/// Tells where `p` lies against a polygon with holes: on a hole's boundary is on the
/// polygon's, inside a hole is outside the polygon.
#[must_use]
pub fn locate_in_polygon(p: Point, shell: &[Point], holes: &[&[Point]]) -> Location {
    match locate_in_ring(p, shell) {
        Location::Interior => {}
        other => return other,
    }
    for hole in holes {
        match locate_in_ring(p, hole) {
            Location::Interior => return Location::Exterior,
            Location::Boundary => return Location::Boundary,
            Location::Exterior => {}
        }
    }
    Location::Interior
}

#[cfg(test)]
mod tests {
    use super::*;

    const SQUARE: [Point; 4] = [[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 4.0]];

    #[test]
    fn from_coords_drops_repeats_and_the_closing_point() -> CoreResult<()> {
        let coords = [
            [0.0, 0.0],
            [4.0, 0.0],
            [4.0, 0.0],
            [4.0, 4.0],
            [0.0, 0.0],
            [-0.0, 0.0],
        ];
        let ring = Ring::from_coords(&coords)?;
        assert_eq!(
            ring.points,
            vec![[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 0.0]]
        );
        assert_eq!(ring.vertex_count(), 3);
        assert!(ring.finite);
        Ok(())
    }

    #[test]
    fn from_coords_refuses_nan() {
        let refused = Ring::from_coords(&[[0.0, 0.0], [f64::NAN, 1.0], [1.0, 1.0]]);
        assert!(refused.is_err());
    }

    #[test]
    fn signed_area_follows_the_direction_and_ignores_closure() {
        assert!((ring_signed_area(&SQUARE) - 16.0).abs() < 1e-12);
        let mut closed = SQUARE.to_vec();
        closed.reverse();
        closed.push(closed[0]);
        assert!((ring_signed_area(&closed) + 16.0).abs() < 1e-12);
        assert!(ring_signed_area(&[[0.0, 0.0], [1.0, 1.0]]).abs() < 1e-300);
    }

    #[test]
    fn signed_area_takes_its_sign_from_the_exact_turn() {
        let flat = [[0.0, 0.0], [3.0, 1.0], [6.0, 2.0 + 4.0 * f64::EPSILON]];
        assert!(ring_signed_area(&flat) > 0.0);
        let back: Vec<Point> = flat.iter().rev().copied().collect();
        assert!(ring_signed_area(&back) < 0.0);
        let repeated = [[1.0, 0.0], [1.0, 0.0], [2.0, 1.0], [0.0, 1.0], [1.0, 0.0]];
        assert!(ring_signed_area(&repeated) > 0.0);
    }

    #[test]
    fn polygon_area_subtracts_holes() {
        let hole: &[Point] = &[[1.0, 1.0], [1.0, 2.0], [2.0, 2.0], [2.0, 1.0]];
        assert!((polygon_area(&SQUARE, &[hole]) - 15.0).abs() < 1e-12);
    }

    #[test]
    fn locate_puts_edges_and_vertices_on_the_boundary() {
        assert_eq!(locate_in_ring([2.0, 2.0], &SQUARE), Location::Interior);
        assert_eq!(locate_in_ring([4.0, 2.0], &SQUARE), Location::Boundary);
        assert_eq!(locate_in_ring([2.0, 0.0], &SQUARE), Location::Boundary);
        assert_eq!(locate_in_ring([4.0, 4.0], &SQUARE), Location::Boundary);
        assert_eq!(locate_in_ring([5.0, 4.0], &SQUARE), Location::Exterior);
        assert_eq!(locate_in_ring([-1.0, 4.0], &SQUARE), Location::Exterior);
        assert_eq!(locate_in_ring([-1.0, 0.0], &SQUARE), Location::Exterior);
    }

    #[test]
    fn locate_treats_holes_as_outside() {
        let hole: &[Point] = &[[1.0, 1.0], [2.0, 1.0], [2.0, 2.0], [1.0, 2.0]];
        let at = |p: Point| locate_in_polygon(p, &SQUARE, &[hole]);
        assert_eq!(at([1.5, 1.5]), Location::Exterior);
        assert_eq!(at([2.0, 1.5]), Location::Boundary);
        assert_eq!(at([3.0, 3.0]), Location::Interior);
    }
}
