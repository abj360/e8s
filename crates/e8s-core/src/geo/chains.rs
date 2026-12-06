//! chains --- cuts a polygon's rings into monotone chains and pairs two chains' segments
//!
//! Each ring is cut into chains: runs of at most `MAX_CHAIN_SEGMENTS` segments that all head into
//! one quadrant. No two segments of one chain share a point except neighbours at their common
//! vertex, so only segments of different chains are paired. Two chains are paired by
//! halving: a run's box is the box of its end vertices, so runs far apart are set aside in one
//! test, and only single segments whose boxes meet reach the visitor.
//!
//! Contains:
//!     MAX_CHAIN_SEGMENTS: bounds the segments of one chain
//!     Segment: one segment of a ring, with its ends
//!     Chain: a run of segments of one ring that all head into one quadrant
//!     chains_of(): cuts rings into chains
//!     walk(): pairs the segments of two chains whose boxes meet

use crate::base::{CoreError, CoreResult, ErrorCode, ErrorKind};

use super::alloc::push;
use super::budget::Budget;
use super::numeric::Point;
use super::rings::{Envelope, Ring};

/// Two runs holding at most this many segment pairs are paired directly, with no more halving.
const DIRECT_PAIRS: usize = 8;
/// Room for the pairs of runs that halving keeps pending: each halving adds one, and a pair of
/// chains of at most `MAX_CHAIN_SEGMENTS` segments each is halved at most twice its base-2
/// logarithm deep.
const HALVING_STACK: usize = 2 * MAX_CHAIN_SEGMENTS.ilog2() as usize + 2;
/// The most segments one chain holds: a longer monotone run is cut, so chain boxes stay tight
/// around curves that wind inside each other, such as the turns of a spiral.
pub const MAX_CHAIN_SEGMENTS: usize = 128;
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

/// A run of segments `start..end` of one ring that all head into one quadrant: x never falls
/// (or never rises) and y never falls (or never rises) along it, and no segment is still.
///
/// So along the run one of x + y, x - y, -x + y or -x - y strictly rises: each segment raises
/// it, as each moves by at least one of its two coordinates and neither moves against the
/// quadrant. Then a segment's points hold values between those at its two ends, and two
/// segments of the run meet only where neighbours share a vertex. And the run's box is the box
/// of its two end vertices, as x and y are each monotone along it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Chain {
    /// The index of the ring.
    pub ring: usize,
    /// The first segment.
    pub start: usize,
    /// One past the last segment.
    pub end: usize,
    /// The quadrant the run heads into: bit 0 set when x never falls, bit 1 when y never falls.
    pub quadrant: u8,
    /// The box of the chain's vertices.
    pub envelope: Envelope,
}

/// Returns the quadrant a segment from `a` to `b` heads into: bit 0 set when x does not fall,
/// bit 1 when y does not fall.
fn quadrant(a: Point, b: Point) -> u8 {
    u8::from(b[0] >= a[0]) | (u8::from(b[1] >= a[1]) << 1)
}

/// Records the chain of segments `start..end` of ring `index`; it is monotone in x and y, so
/// its first and last vertices bound it.
fn close_chain(
    chains: &mut Vec<Chain>,
    ring: (usize, &Ring),
    (start, end): (usize, usize),
    quadrant: u8,
) -> CoreResult<()> {
    let (first, last) = (ring.1.vertex(start), ring.1.segment(end - 1).1);
    let chain = Chain {
        ring: ring.0,
        start,
        end,
        quadrant,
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
        let mut way = 0;
        for (i, pair) in ring.points.windows(2).enumerate() {
            let next = quadrant(pair[0], pair[1]);
            if i > start && (next != way || i - start == MAX_CHAIN_SEGMENTS) {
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

/// Reports a pair of chains halved deeper than `HALVING_STACK` holds, which chains of at most
/// `MAX_CHAIN_SEGMENTS` segments never are: refused rather than paired in part.
#[cold]
fn halving_overflow() -> CoreError {
    CoreError::new(
        ErrorKind::Geometry,
        ErrorCode::Geometry,
        format!("two chains need more than {HALVING_STACK} pending halvings to pair"),
        "pass chains of at most MAX_CHAIN_SEGMENTS segments",
    )
    .with_context("cap", i64::try_from(HALVING_STACK).unwrap_or(i64::MAX))
}

/// Returns the box of the segments `start..end` of a chain: monotone in x and y, it is the
/// box of the run's first and last vertices.
fn run_box(ring: &Ring, (start, end): (usize, usize)) -> Envelope {
    Envelope::of_segment(ring.vertex(start), ring.segment(end - 1).1)
}

/// Pairs the segments of two chains whose boxes meet, by halving: a pair of runs whose boxes
/// meet is split at the middle of the longer run until the two hold at most `DIRECT_PAIRS`
/// segment pairs, which are then tested one by one. A run's
/// box comes from its two end vertices, so a pair of runs far apart is set aside in one test.
/// Two chains of one segment each are the two segments, whose boxes, the chains' boxes, the
/// caller found meeting.
///
/// # Errors
///
/// Returns a GeometryError once `budget` is spent or when the chains are longer than
/// `MAX_CHAIN_SEGMENTS` and need more halvings than it allows, or the visitor's error.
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
        let (p, q) = (
            segment_of(ring_c, c.ring, c.start),
            segment_of(ring_d, d.ring, d.start),
        );
        return visit(&p, &q);
    }
    let mut pending = [((0, 0), (0, 0)); HALVING_STACK];
    halve(rings, (c, d), &mut pending, budget, visit)
}

/// The pair of runs, of the first and the second chain, that halving keeps pending.
type Runs = ((usize, usize), (usize, usize));

/// Pairs the segments of two chains by halving, keeping pending pairs of runs in `pending`.
///
/// # Errors
///
/// Returns a GeometryError once `budget` is spent or when halving needs more pending pairs
/// than `pending` holds, or the visitor's error.
fn halve(
    rings: &[Ring],
    (c, d): (&Chain, &Chain),
    pending: &mut [Runs],
    budget: &mut Budget,
    visit: &mut impl FnMut(&Segment, &Segment) -> CoreResult<bool>,
) -> CoreResult<bool> {
    let (Some(ring_c), Some(ring_d)) = (rings.get(c.ring), rings.get(d.ring)) else {
        return Ok(false);
    };
    let Some(first) = pending.first_mut() else {
        return Err(halving_overflow());
    };
    *first = ((c.start, c.end), (d.start, d.end));
    let mut depth = 1;
    let mut steps = 0_i64;
    while depth > 0 {
        depth -= 1;
        let Some(&(rc, rd)) = pending.get(depth) else {
            return Err(halving_overflow());
        };
        steps += 1;
        if !run_box(ring_c, rc).meets(&run_box(ring_d, rd)) {
            continue;
        }
        let (len_c, len_d) = (rc.1 - rc.0, rd.1 - rd.0);
        if len_c * len_d <= DIRECT_PAIRS {
            for i in rc.0..rc.1 {
                let p = segment_of(ring_c, c.ring, i);
                let box_p = Envelope::of_segment(p.a, p.b);
                for j in rd.0..rd.1 {
                    let q = segment_of(ring_d, d.ring, j);
                    steps += 1;
                    if box_p.meets(&Envelope::of_segment(q.a, q.b)) && visit(&p, &q)? {
                        budget.spend_many(steps)?;
                        return Ok(true);
                    }
                }
            }
            continue;
        }
        let halves = if len_c >= len_d {
            let middle = rc.0 + len_c / 2;
            [((rc.0, middle), rd), ((middle, rc.1), rd)]
        } else {
            let middle = rd.0 + len_d / 2;
            [(rc, (rd.0, middle)), (rc, (middle, rd.1))]
        };
        for half in halves {
            let Some(slot) = pending.get_mut(depth) else {
                return Err(halving_overflow());
            };
            *slot = half;
            depth += 1;
        }
    }
    budget.spend_many(steps)?;
    Ok(false)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ring(points: &[[f64; 2]]) -> CoreResult<Ring> {
        Ring::from_coords(points)
    }

    #[test]
    fn long_monotone_runs_are_cut_at_the_chain_cap() -> CoreResult<()> {
        let long = MAX_CHAIN_SEGMENTS * 2 + 5;
        let mut points: Vec<[f64; 2]> = (0..=long)
            .map(|i| {
                let t = f64::from(u32::try_from(i).unwrap_or(0));
                [t, t * t]
            })
            .collect();
        points.push([0.0, 1e9]);
        let chains = chains_of(&[ring(&points)?])?;
        let lengths: Vec<usize> = chains.iter().map(|c| c.end - c.start).collect();
        assert_eq!(&lengths[..3], &[MAX_CHAIN_SEGMENTS, MAX_CHAIN_SEGMENTS, 5]);
        Ok(())
    }

    #[test]
    fn halving_past_its_room_is_refused_not_paired_in_part() -> CoreResult<()> {
        let n = 64_u32;
        let rows: Vec<[f64; 2]> = (0..=n)
            .map(|i| [f64::from(i), f64::from(i)])
            .chain((0..n).rev().map(|i| [f64::from(i) + 0.5, f64::from(i)]))
            .collect();
        let rings = [ring(&rows)?];
        let chains = chains_of(&rings)?;
        let (c, d) = (chains[0], chains[1]);
        let mut budget = Budget::new(i64::MAX);
        let mut room = [((0, 0), (0, 0)); 3];
        let refused = halve(&rings, (&c, &d), &mut room, &mut budget, &mut |_, _| {
            Ok(false)
        });
        let message = refused
            .err()
            .map(|e| e.message().to_owned())
            .unwrap_or_default();
        assert!(message.contains("halvings"), "{message}");
        let mut budget = Budget::new(i64::MAX);
        assert!(!walk(&rings, &c, &d, &mut budget, &mut |_, _| Ok(false))?);
        Ok(())
    }

    #[test]
    fn a_square_cuts_into_one_chain_per_quadrant() -> CoreResult<()> {
        let square = ring(&[[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 4.0]])?;
        let chains = chains_of(std::slice::from_ref(&square))?;
        let runs: Vec<_> = chains
            .iter()
            .map(|c| (c.start, c.end, c.quadrant))
            .collect();
        assert_eq!(runs, vec![(0, 2, 3), (2, 3, 2), (3, 4, 1)]);
        Ok(())
    }

    #[test]
    fn a_staircase_is_one_chain_whose_segments_meet_only_neighbours() -> CoreResult<()> {
        let mut stairs: Vec<[f64; 2]> = (0..41_u32)
            .map(|i| [f64::from(i / 2 + i % 2), f64::from(i / 2)])
            .collect();
        stairs.extend([[20.0, -1.0], [0.0, -1.0]]);
        let rings = [ring(&stairs)?];
        let chains = chains_of(&rings)?;
        assert_eq!((chains[0].start, chains[0].end), (0, 40));
        for i in 0..40 {
            for j in i + 2..40 {
                let (p, q) = (rings[0].segment(i), rings[0].segment(j));
                let met = crate::geo::predicates::meet(p.0, p.1, q.0, q.1);
                assert_eq!(met, crate::geo::predicates::SegmentMeet::Apart, "{i} {j}");
            }
        }
        let corner = Envelope::of_segment(rings[0].vertex(0), rings[0].vertex(40));
        let all = rings[0].points[..=40]
            .iter()
            .fold(Envelope::EMPTY, |acc, p| acc.with(*p));
        assert_eq!(corner, all);
        Ok(())
    }
}
