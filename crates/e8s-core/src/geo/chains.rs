//! chains --- cuts a polygon's rings into monotone chains and pairs two chains' segments
//!
//! Each ring is cut into chains: runs of segments that all head the same way in x and in y. No
//! two segments of one chain share a point except neighbours at their common vertex, so only
//! segments of different chains are paired. Within two chains, binary search keeps only the
//! segments in the overlap of their boxes, and those are paired by walking both along an axis
//! both move along.
//!
//! Contains:
//!     Segment: one segment of a ring, with its ends
//!     Chain: a run of segments of one ring that all head the same way in x and in y
//!     chains_of(): cuts rings into chains
//!     walk(): pairs the segments of two chains whose boxes meet

use crate::base::CoreResult;

use super::alloc::push;
use super::budget::Budget;
use super::numeric::Point;
use super::rings::{Envelope, Ring};

/// Two chains holding at most this many segment pairs are paired directly, with no search.
const SHORT_PAIRS: usize = 16;
const CHAINS: &str = "ring chains";

/// One segment of a ring, with its ends.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Segment {
    /// The index of the ring.
    pub ring: usize,
    /// The index of the segment in the ring: it runs from vertex `index` to `index + 1`.
    pub index: usize,
    /// The segment's first end.
    pub a: Point,
    /// The segment's last end.
    pub b: Point,
}

/// Returns segment `index` of the ring numbered `number`.
fn segment_of(ring: &Ring, number: usize, index: usize) -> Segment {
    let (a, b) = ring.segment(index);
    Segment {
        ring: number,
        index,
        a,
        b,
    }
}

/// A run of segments `start..end` of one ring that all head the same way in x and in y (each
/// rising, falling or still), so the run is monotone in both and no two of its segments meet
/// except neighbours at their common vertex.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Chain {
    /// The index of the ring.
    pub ring: usize,
    /// The first segment.
    pub start: usize,
    /// One past the last segment.
    pub end: usize,
    /// How x moves along the chain: 1 rising, -1 falling, 0 still.
    pub dx: i8,
    /// How y moves along the chain.
    pub dy: i8,
    /// The box of the chain's vertices.
    pub envelope: Envelope,
}

impl Chain {
    const fn way(&self, axis: usize) -> i8 {
        if axis == 0 { self.dx } else { self.dy }
    }
}

fn sign(from: f64, to: f64) -> i8 {
    if to > from {
        1
    } else if to < from {
        -1
    } else {
        0
    }
}

fn heading(a: Point, b: Point) -> (i8, i8) {
    (sign(a[0], b[0]), sign(a[1], b[1]))
}

/// Records the chain of segments `start..end` of ring `index`; it is monotone in x and y, so
/// its first and last vertices bound it.
fn close_chain(
    chains: &mut Vec<Chain>,
    ring: (usize, &Ring),
    (start, end): (usize, usize),
    (dx, dy): (i8, i8),
) -> CoreResult<()> {
    let (first, last) = (ring.1.vertex(start), ring.1.segment(end - 1).1);
    let chain = Chain {
        ring: ring.0,
        start,
        end,
        dx,
        dy,
        envelope: Envelope::of_segment(first, last),
    };
    push(chains, chain, CHAINS)
}

/// Cuts every ring into chains, in ring order.
///
/// # Errors
///
/// Returns the out-of-memory error when the chains cannot be held.
pub fn chains_of(rings: &[Ring]) -> CoreResult<Vec<Chain>> {
    let mut chains = Vec::new();
    for (index, ring) in rings.iter().enumerate() {
        let mut start = 0;
        let mut way = (0, 0);
        for (i, pair) in ring.points.windows(2).enumerate() {
            let next = heading(pair[0], pair[1]);
            if i > start && next != way {
                close_chain(&mut chains, (index, ring), (start, i), way)?;
                start = i;
            }
            way = next;
        }
        let end = ring.vertex_count();
        if end > start {
            close_chain(&mut chains, (index, ring), (start, end), way)?;
        }
    }
    Ok(chains)
}

/// Returns the first `k` in `low..high` for which `before(k)` is false, where it is true for a
/// prefix of the range.
fn first_after(low: usize, high: usize, before: impl Fn(usize) -> bool) -> usize {
    let (mut low, mut high) = (low, high);
    while low < high {
        let middle = low + (high - low) / 2;
        if before(middle) {
            low = middle + 1;
        } else {
            high = middle;
        }
    }
    low
}

/// Returns the segments of a chain whose span on each axis it moves along meets `window`.
fn within(ring: &Ring, chain: &Chain, window: &Envelope) -> (usize, usize) {
    let (mut low, mut high) = (chain.start, chain.end);
    for axis in 0..2 {
        let way = f64::from(chain.way(axis));
        if way == 0.0 {
            continue;
        }
        let bounds = if axis == 0 {
            (window.min_x, window.max_x)
        } else {
            (window.min_y, window.max_y)
        };
        let (from, to) = if way > 0.0 {
            (bounds.0, bounds.1)
        } else {
            (-bounds.1, -bounds.0)
        };
        let at = |k: usize| way * ring.points.get(k).map_or(0.0, |p| p[axis]);
        let first = first_after(low, high, |k| at(k + 1) < from);
        let end = first_after(first, high, |k| at(k) <= to);
        (low, high) = (first, end);
    }
    (low, high)
}

/// The segments `start..end` of one chain, read in order of rising coordinate on one axis.
struct Run<'a> {
    ring: &'a Ring,
    index: usize,
    start: usize,
    end: usize,
    rising: bool,
}

impl Run<'_> {
    fn len(&self) -> usize {
        self.end - self.start
    }

    /// Returns the segment at position `k` and its box.
    fn piece(&self, k: usize) -> (Segment, Envelope) {
        let index = if self.rising {
            self.start + k
        } else {
            self.end - 1 - k
        };
        let (a, b) = self.ring.segment(index);
        let segment = Segment {
            ring: self.index,
            index,
            a,
            b,
        };
        (segment, Envelope::of_segment(a, b))
    }
}

fn overlap(c: &Envelope, d: &Envelope) -> Envelope {
    Envelope {
        min_x: c.min_x.max(d.min_x),
        max_x: c.max_x.min(d.max_x),
        min_y: c.min_y.max(d.min_y),
        max_y: c.max_y.min(d.max_y),
    }
}

/// Pairs the segments of two chains whose boxes meet: those inside the overlap of the chains'
/// boxes, walked together along an axis both chains move along, or all paired when none is or
/// the chains are short. Two chains of one segment each are the two segments, whose boxes, the
/// chains' boxes, the caller found meeting.
pub fn walk(
    rings: &[Ring],
    c: &Chain,
    d: &Chain,
    budget: &mut Budget,
    visit: &mut impl FnMut(&Segment, &Segment) -> CoreResult<bool>,
) -> CoreResult<bool> {
    let (Some(ring_c), Some(ring_d)) = (rings.get(c.ring), rings.get(d.ring)) else {
        return Ok(false);
    };
    if c.end - c.start == 1 && d.end - d.start == 1 {
        budget.spend()?;
        return visit(
            &segment_of(ring_c, c.ring, c.start),
            &segment_of(ring_d, d.ring, d.start),
        );
    }
    let short = (c.end - c.start).saturating_mul(d.end - d.start) <= SHORT_PAIRS;
    let ((c0, c1), (d0, d1)) = if short {
        ((c.start, c.end), (d.start, d.end))
    } else {
        let window = overlap(&c.envelope, &d.envelope);
        (within(ring_c, c, &window), within(ring_d, d, &window))
    };
    let axis = (0..2).find(|&a| !short && c.way(a) != 0 && d.way(a) != 0);
    let along = axis.unwrap_or(0);
    let run = |ring, index, (start, end), way: i8| Run {
        ring,
        index,
        start,
        end,
        rising: way >= 0,
    };
    let runs = (
        run(ring_c, c.ring, (c0, c1), c.way(along)),
        run(ring_d, d.ring, (d0, d1), d.way(along)),
    );
    let low = |b: &Envelope| b.along(along).0;
    let high = |b: &Envelope| b.along(along).1;
    let mut first_d = 0;
    let mut steps = 0_i64;
    let mut stopped = false;
    'pairs: for k in 0..runs.0.len() {
        let (sc, box_c) = runs.0.piece(k);
        if axis.is_some() {
            while first_d < runs.1.len() && high(&runs.1.piece(first_d).1) < low(&box_c) {
                first_d += 1;
            }
        }
        for k_d in first_d..runs.1.len() {
            let (sd, box_d) = runs.1.piece(k_d);
            if axis.is_some() && low(&box_d) > high(&box_c) {
                break;
            }
            steps += 1;
            if box_c.meets(&box_d) && visit(&sc, &sd)? {
                stopped = true;
                break 'pairs;
            }
        }
    }
    budget.spend_many(steps)?;
    Ok(stopped)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ring(points: &[[f64; 2]]) -> CoreResult<Ring> {
        Ring::from_coords(points)
    }

    #[test]
    fn a_square_cuts_into_one_chain_per_side() -> CoreResult<()> {
        let square = ring(&[[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 4.0]])?;
        let chains = chains_of(std::slice::from_ref(&square))?;
        let runs: Vec<_> = chains
            .iter()
            .map(|c| (c.start, c.end, c.dx, c.dy))
            .collect();
        assert_eq!(
            runs,
            vec![(0, 1, 1, 0), (1, 2, 0, 1), (2, 3, -1, 0), (3, 4, 0, -1)]
        );
        Ok(())
    }
}
