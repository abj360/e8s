//! validity --- decides whether a polygon is valid as `shapely.is_valid` decides it
//!
//! A polygon is valid when every coordinate is finite; every ring keeps at least three points
//! once consecutive repeats and the closing point are dropped; no ring crosses or overlaps
//! itself or another ring, nor touches itself; two rings touch at single points without
//! crossing there; each hole lies inside the shell and outside every other hole; and the
//! touches never cut the interior in two: the graph joining each ring to the points it
//! touches others at has no cycle. Every test is exact, through `predicates`.
//!
//! Contains:
//!     Defect: the first rule a polygon breaks, named as GEOS names it
//!     Defect::reason(): returns the name GEOS gives the defect
//!     polygon_defect(): returns the first rule a polygon breaks, or None when it is valid

use std::cmp::Ordering;

use crate::base::CoreResult;

use super::alloc::{push, vec_for};
use super::box_grid::BoxGrid;
use super::budget::{Budget, MAX_VALIDITY_STEPS};
use super::chains::{Segment, chains_of};
use super::locate::RingIndex;
use super::numeric::Point;
use super::predicates::{SegmentMeet, angle_order, meet_in_boxes};
use super::rings::{Envelope, Location, Ring};
use super::sweep::for_each_pair;

const MIN_RING_VERTICES: usize = 3;
const RINGS: &str = "polygon rings";
const TOUCHES: &str = "ring touches";

/// The first rule a polygon breaks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Defect {
    /// A coordinate is infinite.
    InvalidCoordinate,
    /// A ring has fewer than three points once repeats are dropped.
    TooFewPoints,
    /// Two edges cross or overlap, or two rings cross where they touch.
    SelfIntersection,
    /// A ring touches itself.
    RingSelfIntersection,
    /// A hole lies outside the shell.
    HoleOutsideShell,
    /// A hole lies inside another hole.
    NestedHoles,
    /// Touching rings cut the interior in two.
    DisconnectedInterior,
}

impl Defect {
    /// Returns the name GEOS gives the defect, the start of `explain_validity`'s text.
    #[must_use]
    pub const fn reason(self) -> &'static str {
        match self {
            Self::InvalidCoordinate => "Invalid Coordinate",
            Self::TooFewPoints => "Too few points in geometry component",
            Self::SelfIntersection => "Self-intersection",
            Self::RingSelfIntersection => "Ring Self-intersection",
            Self::HoleOutsideShell => "Hole lies outside shell",
            Self::NestedHoles => "Holes are nested",
            Self::DisconnectedInterior => "Interior is disconnected",
        }
    }
}

/// A point where two different rings touch, with the segment of each that holds it.
#[derive(Clone, Copy, Debug)]
struct Touch {
    rings: [usize; 2],
    segments: [usize; 2],
    at: Point,
}

/// Returns the first rule a polygon breaks, or None when it is valid. The shell and each hole
/// are coordinates, closed or not; an empty hole is ignored.
///
/// # Errors
///
/// Returns a SchemaError for a NaN coordinate, a GeometryError when the check would spend
/// more than `MAX_VALIDITY_STEPS`, and the out-of-memory error when its lists cannot be held.
pub fn polygon_defect(shell: &[Point], holes: &[&[Point]]) -> CoreResult<Option<Defect>> {
    let mut rings = vec_for(holes.len().saturating_add(1), RINGS)?;
    push(&mut rings, Ring::from_coords(shell)?, RINGS)?;
    for hole in holes.iter().filter(|hole| !hole.is_empty()) {
        push(&mut rings, Ring::from_coords(hole)?, RINGS)?;
    }
    if shell.is_empty() {
        return Ok((rings.len() > 1).then_some(Defect::HoleOutsideShell));
    }
    if rings.iter().any(|ring| !ring.finite) {
        return Ok(Some(Defect::InvalidCoordinate));
    }
    if rings
        .iter()
        .any(|ring| ring.vertex_count() < MIN_RING_VERTICES)
    {
        return Ok(Some(Defect::TooFewPoints));
    }
    let mut budget = Budget::new(MAX_VALIDITY_STEPS);
    let mut touches = Vec::new();
    if let Some(defect) = crossing_defect(&rings, &mut budget, &mut touches)? {
        return Ok(Some(defect));
    }
    if touches.iter().any(|touch| crosses_at(&rings, touch)) {
        return Ok(Some(Defect::SelfIntersection));
    }
    if let Some(defect) = hole_defect(&rings, &mut budget)? {
        return Ok(Some(defect));
    }
    if splits_interior(rings.len(), &touches)? {
        return Ok(Some(Defect::DisconnectedInterior));
    }
    Ok(None)
}

/// Tells whether segments `i` and `j` of a ring of `m` segments follow each other around it.
fn adjacent(i: usize, j: usize, m: usize) -> bool {
    (i + 1) % m == j || (j + 1) % m == i
}

/// Tests every pair of segments whose boxes meet, listing the touches between rings.
fn crossing_defect(
    rings: &[Ring],
    budget: &mut Budget,
    touches: &mut Vec<Touch>,
) -> CoreResult<Option<Defect>> {
    let chains = chains_of(rings)?;
    let mut found = None;
    let mut visit = |p: &Segment, q: &Segment| -> CoreResult<bool> {
        let (a, i, b, j) = (p.ring, p.index, q.ring, q.index);
        let how = meet_in_boxes(p.a, p.b, q.a, q.b);
        let m = || rings.get(a).map_or(0, Ring::vertex_count);
        let defect = match how {
            SegmentMeet::Apart => None,
            SegmentMeet::Cross | SegmentMeet::Overlap => Some(Defect::SelfIntersection),
            SegmentMeet::Touch(_) if a == b && adjacent(i, j, m()) => None,
            SegmentMeet::Touch(_) if a == b => Some(Defect::RingSelfIntersection),
            SegmentMeet::Touch(at) => {
                let touch = Touch {
                    rings: [a, b],
                    segments: [i, j],
                    at,
                };
                push(touches, touch, TOUCHES)?;
                None
            }
        };
        found = defect;
        Ok(found.is_some())
    };
    for_each_pair(rings, &chains, budget, &mut visit)?;
    Ok(found)
}

/// Returns the two vertices next to `at` along `ring`, which holds it on segment `i`.
fn around(ring: &Ring, i: usize, at: Point) -> (Point, Point) {
    let (a, b) = ring.segment(i);
    if at == a {
        ring.neighbours(i)
    } else if at == b {
        ring.neighbours(i + 1)
    } else {
        (a, b)
    }
}

/// Tells whether the two rings of a touch cross there: whether one ring's two edges out of
/// the point lie on different sides of the other's, or an edge of each runs the same way.
fn crosses_at(rings: &[Ring], touch: &Touch) -> bool {
    let [a, b] = touch.rings;
    let [i, j] = touch.segments;
    let (Some(ring_a), Some(ring_b)) = (rings.get(a), rings.get(b)) else {
        return false;
    };
    let at = touch.at;
    let (a1, a2) = around(ring_a, i, at);
    let (b1, b2) = around(ring_b, j, at);
    let (low, high) = match angle_order(at, a1, a2) {
        Ordering::Greater => (a2, a1),
        _ => (a1, a2),
    };
    let mut inside = [false; 2];
    for (slot, b) in inside.iter_mut().zip([b1, b2]) {
        let from_low = angle_order(at, low, b);
        let to_high = angle_order(at, b, high);
        if from_low == Ordering::Equal || to_high == Ordering::Equal {
            return true;
        }
        *slot = from_low == Ordering::Less && to_high == Ordering::Less;
    }
    inside[0] != inside[1]
}

/// Returns where the first vertex of `ring` off the boundary of `outer` lies against it, or
/// None when every vertex is on that boundary.
fn side_of(
    ring: &Ring,
    outer: &RingIndex<'_>,
    budget: &mut Budget,
) -> CoreResult<Option<Location>> {
    for &p in ring.points.iter().take(ring.vertex_count()) {
        budget.spend_many(i64::try_from(outer.cost(p[1])).unwrap_or(i64::MAX))?;
        match outer.locate(p) {
            Location::Boundary => {}
            other => return Ok(Some(other)),
        }
    }
    Ok(None)
}

/// Tells whether a hole lies outside the shell or inside another hole. Rings that neither
/// cross nor overlap lie wholly on one side of each other, so one vertex off the other's
/// boundary decides.
fn hole_defect(rings: &[Ring], budget: &mut Budget) -> CoreResult<Option<Defect>> {
    let Some((shell, holes)) = rings.split_first() else {
        return Ok(None);
    };
    if holes.is_empty() {
        return Ok(None);
    }
    let shell_box = shell.envelope();
    let shell_index = RingIndex::of(&shell.points)?;
    let mut boxes = vec_for(holes.len(), RINGS)?;
    boxes.extend(holes.iter().map(Ring::envelope));
    for (hole, hole_box) in holes.iter().zip(&boxes) {
        budget.spend()?;
        let outside = !shell_box.covers(hole_box)
            || side_of(hole, &shell_index, budget)? == Some(Location::Exterior);
        if outside {
            return Ok(Some(Defect::HoleOutsideShell));
        }
    }
    nested_hole(holes, &boxes, budget)
}

/// Tells whether a hole lies inside another. Only a hole whose box holds the other's can hold
/// it, and such a box covers the other's low corner, so each hole is tested only against the
/// holes a grid of the boxes lists in its low corner's cell. A holder is indexed by height
/// bands the first time it is needed, so a test costs only its band's edges.
fn nested_hole(
    holes: &[Ring],
    boxes: &[Envelope],
    budget: &mut Budget,
) -> CoreResult<Option<Defect>> {
    let grid = BoxGrid::new(boxes)?;
    let mut indexes: Vec<Option<RingIndex<'_>>> = vec_for(holes.len(), RINGS)?;
    indexes.extend(holes.iter().map(|_| None));
    for (a, (inner, inner_box)) in holes.iter().zip(boxes).enumerate() {
        for &b in grid.holders_of(inner_box) {
            let (Some(outer), Some(outer_box)) = (holes.get(b), boxes.get(b)) else {
                continue;
            };
            if b == a {
                continue;
            }
            budget.spend()?;
            if !outer_box.covers(inner_box) {
                continue;
            }
            let Some(slot) = indexes.get_mut(b) else {
                continue;
            };
            if slot.is_none() {
                *slot = Some(RingIndex::of(&outer.points)?);
            }
            if let Some(index) = slot.as_ref()
                && side_of(inner, index, budget)? == Some(Location::Interior)
            {
                return Ok(Some(Defect::NestedHoles));
            }
        }
    }
    Ok(None)
}

/// Returns the root of `node`'s set in a union-find forest, halving the path on the way.
fn find(parents: &mut [usize], mut node: usize) -> usize {
    while let Some(&parent) = parents.get(node) {
        if parent == node {
            break;
        }
        let grand = parents.get(parent).copied().unwrap_or(parent);
        if let Some(slot) = parents.get_mut(node) {
            *slot = grand;
        }
        node = grand;
    }
    node
}

/// Tells whether touches cut the interior in two: whether the graph joining each ring to
/// each distinct point it touches another ring at holds a cycle.
fn splits_interior(ring_count: usize, touches: &[Touch]) -> CoreResult<bool> {
    let mut visits = vec_for(touches.len().saturating_mul(2), TOUCHES)?;
    for touch in touches {
        let at = [touch.at[0] + 0.0, touch.at[1] + 0.0];
        visits.push((at, touch.rings[0]));
        visits.push((at, touch.rings[1]));
    }
    visits.sort_unstable_by(|(p, r), (q, s)| {
        p[0].total_cmp(&q[0])
            .then(p[1].total_cmp(&q[1]))
            .then(r.cmp(s))
    });
    visits.dedup();
    let mut parents = vec_for(ring_count.saturating_add(visits.len()), TOUCHES)?;
    parents.extend(0..ring_count.saturating_add(visits.len()));
    let mut point_node = ring_count;
    let mut previous: Option<Point> = None;
    for &(at, ring) in &visits {
        if previous.is_some_and(|p| p != at) {
            point_node += 1;
        }
        previous = Some(at);
        let (x, y) = (find(&mut parents, ring), find(&mut parents, point_node));
        if x == y {
            return Ok(true);
        }
        if let Some(slot) = parents.get_mut(x) {
            *slot = y;
        }
    }
    Ok(false)
}

#[cfg(test)]
mod tests {
    use super::*;

    const SQUARE: [Point; 4] = [[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 4.0]];

    fn check(shell: &[Point], holes: &[&[Point]]) -> Option<Defect> {
        polygon_defect(shell, holes).unwrap_or(Some(Defect::InvalidCoordinate))
    }

    #[test]
    fn single_rings_follow_geos() {
        assert_eq!(check(&SQUARE, &[]), None);
        let bowtie = [[0.0, 0.0], [2.0, 2.0], [2.0, 0.0], [0.0, 2.0]];
        assert_eq!(check(&bowtie, &[]), Some(Defect::SelfIntersection));
        let spike = [[0.0, 0.0], [2.0, 0.0], [1.0, 0.0], [1.0, 1.0]];
        assert_eq!(check(&spike, &[]), Some(Defect::SelfIntersection));
        let touch = [[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [2.0, 0.0], [0.0, 4.0]];
        assert_eq!(check(&touch, &[]), Some(Defect::RingSelfIntersection));
        let few = [[0.0, 0.0], [1.0, 1.0], [1.0, 1.0]];
        assert_eq!(check(&few, &[]), Some(Defect::TooFewPoints));
        let flat = [[0.0, 0.0], [2.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 4.0]];
        assert_eq!(check(&flat, &[]), None);
        let infinite = [[0.0, 0.0], [f64::INFINITY, 0.0], [1.0, 1.0]];
        assert_eq!(check(&infinite, &[]), Some(Defect::InvalidCoordinate));
    }

    #[test]
    fn holes_follow_geos() {
        let inner: &[Point] = &[[1.0, 1.0], [2.0, 1.0], [2.0, 2.0], [1.0, 2.0]];
        assert_eq!(check(&SQUARE, &[inner]), None);
        let outside: &[Point] = &[[5.0, 5.0], [6.0, 5.0], [6.0, 6.0]];
        assert_eq!(check(&SQUARE, &[outside]), Some(Defect::HoleOutsideShell));
        let one_touch: &[Point] = &[[0.0, 2.0], [1.0, 1.0], [1.0, 3.0]];
        assert_eq!(check(&SQUARE, &[one_touch]), None);
        let two_touches: &[Point] = &[[0.0, 2.0], [2.0, 0.0], [2.0, 2.0]];
        let split = Some(Defect::DisconnectedInterior);
        assert_eq!(check(&SQUARE, &[two_touches]), split);
        let big: &[Point] = &[[0.5, 0.5], [3.5, 0.5], [3.5, 3.5], [0.5, 3.5]];
        assert_eq!(check(&SQUARE, &[big, inner]), Some(Defect::NestedHoles));
        let left: &[Point] = &[[0.0, 2.0], [1.0, 1.0], [2.0, 2.0], [1.0, 3.0]];
        let right: &[Point] = &[[2.0, 2.0], [3.0, 1.0], [4.0, 2.0], [3.0, 3.0]];
        assert_eq!(check(&SQUARE, &[left, right]), split);
        let a: &[Point] = &[[0.0, 0.0], [2.0, 1.0], [1.0, 1.0]];
        let b: &[Point] = &[[0.0, 0.0], [1.0, 2.0], [1.0, 1.5]];
        assert_eq!(check(&SQUARE, &[a, b]), None);
        assert_eq!(check(&SQUARE, &[&[]]), None);
    }

    /// Returns small triangular holes at the given grid cells, 2 m apart.
    fn holes_at(cells: impl Iterator<Item = (u32, u32)>) -> Vec<Vec<Point>> {
        cells
            .map(|(i, j)| {
                let (x, y) = (f64::from(i) * 2.0 + 1.0, f64::from(j) * 2.0 + 1.0);
                vec![[x, y], [x + 0.5, y], [x + 0.5, y + 0.5]]
            })
            .collect()
    }

    /// Returns the steps checking the holes against a shell around them spends, and the verdict.
    fn hole_steps(holes: &[Vec<Point>]) -> CoreResult<(i64, Option<Defect>)> {
        let edge = holes
            .iter()
            .flatten()
            .fold(0.0_f64, |acc, p| acc.max(p[0]).max(p[1]))
            + 1.0;
        let shell = vec![[0.0, 0.0], [edge, 0.0], [edge, edge], [0.0, edge]];
        let mut rings = vec![Ring::from_coords(&shell)?];
        for hole in holes {
            rings.push(Ring::from_coords(hole)?);
        }
        let mut budget = Budget::new(MAX_VALIDITY_STEPS);
        let found = hole_defect(&rings, &mut budget)?;
        let mut left = 0_i64;
        while budget.spend().is_ok() {
            left += 1;
        }
        Ok((MAX_VALIDITY_STEPS - left, found))
    }

    /// Returns a C-shaped hole with `count / 2` vertices along its bottom edge, and
    /// `count / 2 - 1` tiny holes in its notch: inside its box, outside the hole.
    fn frame_with_holes_inside(count: u32) -> Vec<Vec<Point>> {
        let (m, side) = (count / 2, (count / 2).isqrt() + 1);
        let edge = 2.0 * f64::from(side) + 4.0;
        let mut frame: Vec<Point> = (0..m)
            .map(|i| [1.0 + (edge - 2.0) * f64::from(i) / f64::from(m), 1.0])
            .collect();
        frame.extend([
            [edge - 1.0, 1.0],
            [edge - 1.0, 1.3],
            [1.3, 1.3],
            [1.3, edge - 1.3],
            [edge - 1.0, edge - 1.3],
            [edge - 1.0, edge - 1.0],
            [1.0, edge - 1.0],
        ]);
        let step = (edge - 6.0) / f64::from(side);
        let mut holes = vec![frame];
        holes.extend((0..m - 1).map(|i| {
            let (x, y) = (
                2.0 + f64::from(i % side) * step,
                2.0 + f64::from(i / side) * step,
            );
            vec![[x, y], [x + 0.05, y], [x + 0.05, y + 0.05]]
        }));
        holes
    }

    #[test]
    fn many_holes_are_checked_in_near_linear_steps() -> CoreResult<()> {
        let count = 2_500_u32;
        let half = count / 2;
        let layouts = [
            holes_at((0..count).map(|i| (i % 50, i / 50))),
            holes_at((0..count).map(|i| (0, i))),
            holes_at((0..count).map(|i| (i, 0))),
            holes_at(
                (0..half)
                    .map(|i| (half / 2, i))
                    .chain((0..half).map(|i| (i, half / 2 + 1))),
            ),
        ];
        for holes in &layouts {
            let (spent, found) = hole_steps(holes)?;
            assert_eq!(found, None);
            assert!(spent < 40 * i64::from(count), "{spent} steps");
        }
        let (spent, found) = hole_steps(&frame_with_holes_inside(count))?;
        assert_eq!(found, None);
        assert!(spent < 40 * i64::from(count), "{spent} steps");
        let mut grid = layouts[0].clone();
        grid.push(vec![[10.6, 10.6], [14.4, 10.6], [14.4, 14.4], [10.6, 14.4]]);
        assert_eq!(hole_steps(&grid)?.1, Some(Defect::NestedHoles));
        let mut column = layouts[1].clone();
        column.push(vec![[0.6, 100.6], [1.9, 100.6], [1.9, 102.4], [0.6, 102.4]]);
        assert_eq!(hole_steps(&column)?.1, Some(Defect::NestedHoles));
        Ok(())
    }

    #[test]
    fn rings_crossing_at_a_shared_vertex_are_refused() {
        let through: &[Point] = &[[0.0, 0.0], [1.0, 1.0], [0.0, 4.0], [-1.0, 2.0]];
        assert_eq!(check(&SQUARE, &[through]), Some(Defect::SelfIntersection));
    }
}
