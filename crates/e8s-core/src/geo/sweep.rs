//! sweep --- finds the segment pairs of a polygon's rings whose boxes meet, within a budget
//!
//! Chains whose boxes meet are found by sweeping along the axis their boxes crowd least, in
//! strips across it, and their segments are paired by `chains::walk`.
//!
//! Contains:
//!     for_each_pair(): calls a visitor with every pair of segments whose boxes meet

use crate::base::CoreResult;

use super::alloc::{push, vec_for};
use super::budget::Budget;
use super::chains::{Chain, Segment, walk};
use super::rings::{Envelope, Ring};

/// The sweep cuts its span across into the square root of the chain count over this many
/// strips.
const STRIP_DIVISOR: usize = 2;
/// The most strips the sweep cuts its span across into.
const MAX_STRIPS: usize = 64;
const SWEEP: &str = "chain sweep";

/// A chain still open in the sweep: where it ends along the sweep, and its extent across.
#[derive(Clone, Copy)]
struct Open {
    end: f64,
    low: f64,
    high: f64,
    chain: usize,
}

/// Returns the sum of the chains' extents along `axis` over the span of all of them: how many
/// chains a sweep along it keeps open, on average.
fn crowding(chains: &[Chain], all: &Envelope, axis: usize) -> f64 {
    let (low, high) = all.along(axis);
    let total: f64 = chains
        .iter()
        .map(|c| c.envelope.along(axis))
        .map(|(a, b)| b - a)
        .sum();
    total / (high - low)
}

/// Equal strips of the span across the sweep.
#[derive(Clone, Copy)]
struct Strips {
    floor: f64,
    width: f64,
    count: usize,
}

impl Strips {
    fn new(floor: f64, ceiling: f64, count: usize) -> Self {
        let width = (ceiling - floor) / f64::from(u32::try_from(count).unwrap_or(1));
        Self {
            floor,
            width,
            count,
        }
    }

    /// Returns the strip that holds `value`; the map rises with `value`.
    fn of(&self, value: f64) -> usize {
        if self.width.is_nan() || self.width <= 0.0 {
            return 0;
        }
        let at = ((value - self.floor) / self.width).floor();
        if at <= 0.0 {
            0
        } else {
            (at as usize).min(self.count - 1)
        }
    }

    /// Returns how many strips the chains reach into, summed over the chains.
    fn memberships(&self, chains: &[Chain], across: usize) -> usize {
        chains
            .iter()
            .map(|c| c.envelope.along(across))
            .map(|(low, high)| self.of(high) - self.of(low) + 1)
            .sum()
    }
}

/// Chooses the strips: from the square root of the chain count over `STRIP_DIVISOR`, at most
/// `MAX_STRIPS`, halving down to one, the count whose estimated work is least. The work of `s`
/// strips holding `m` memberships is `m` to list them plus `open * m * m / s` box tests, where
/// `open` is the share of chains a sweep keeps open at once; tall chains that reach into every
/// strip make more strips cost more.
fn choose_strips(chains: &[Chain], all: &Envelope, axis: usize) -> Strips {
    let across = 1 - axis;
    let (floor, ceiling) = all.along(across);
    let n = chains.len().max(1);
    let open = crowding(chains, all, axis) / f64::from(u32::try_from(n).unwrap_or(u32::MAX));
    let work = |strips: &Strips| {
        let m = f64::from(u32::try_from(strips.memberships(chains, across)).unwrap_or(u32::MAX));
        let s = f64::from(u32::try_from(strips.count).unwrap_or(1));
        m + open.max(0.0) * m * m / s
    };
    let mut count = (n.isqrt() / STRIP_DIVISOR).clamp(1, MAX_STRIPS);
    let mut best = Strips::new(floor, ceiling, count);
    let mut least = work(&best);
    while count > 1 {
        count /= 2;
        let candidate = Strips::new(floor, ceiling, count);
        let cost = work(&candidate);
        if cost < least {
            (best, least) = (candidate, cost);
        }
    }
    best
}

/// Returns the axis to sweep along: the one on which the chains' extents, summed, cover the
/// span of all chains the fewest times over, so the fewest chains are open at once.
fn sweep_axis(chains: &[Chain], all: &Envelope) -> usize {
    usize::from(crowding(chains, all, 1) < crowding(chains, all, 0))
}

/// Calls `visit` once for every pair of segments of different chains whose boxes meet; a
/// visitor returning `true` stops the search.
///
/// The span across the less crowded axis is cut into strips. In each strip, the chains that
/// reach into it are swept in order of their low end along that axis, each tested against the
/// chains still open there; a pair is walked only in the strip where the overlap of their
/// extents across starts, so it is walked once.
///
/// # Errors
///
/// Returns a GeometryError once `budget` is spent, the visitor's error, or the out-of-memory
/// error when the sweep's lists cannot be held.
pub fn for_each_pair(
    rings: &[Ring],
    chains: &[Chain],
    budget: &mut Budget,
    visit: &mut impl FnMut(&Segment, &Segment) -> CoreResult<bool>,
) -> CoreResult<bool> {
    let all = chains
        .iter()
        .fold(Envelope::EMPTY, |acc, c| acc.union(c.envelope));
    let axis = sweep_axis(chains, &all);
    let across = 1 - axis;
    let grid = choose_strips(chains, &all, axis);
    let strips = grid.count;
    let strip_of = |value: f64| grid.of(value);
    let mut order = vec_for(chains.len(), SWEEP)?;
    order.extend(0..chains.len());
    let first = |i: &usize| chains.get(*i).map_or(0.0, |c| c.envelope.along(axis).0);
    order.sort_unstable_by(|a, b| first(a).total_cmp(&first(b)).then(a.cmp(b)));
    let mut members: Vec<Vec<usize>> = vec_for(strips, SWEEP)?;
    if strips == 1 {
        members.push(order);
    } else {
        members.extend((0..strips).map(|_| Vec::new()));
        for &next in &order {
            let Some(c) = chains.get(next) else {
                continue;
            };
            let (low, high) = c.envelope.along(across);
            for strip in strip_of(low)..=strip_of(high) {
                budget.spend()?;
                if let Some(list) = members.get_mut(strip) {
                    push(list, next, SWEEP)?;
                }
            }
        }
    }
    let mut open: Vec<Open> = vec_for(chains.len(), SWEEP)?;
    for (strip, list) in members.iter().enumerate() {
        open.clear();
        for &next in list {
            let Some(c) = chains.get(next) else {
                continue;
            };
            let (start, end) = c.envelope.along(axis);
            let (low, high) = c.envelope.along(across);
            let mut k = 0;
            while let Some(o) = open.get(k).copied() {
                if o.end < start {
                    open.swap_remove(k);
                    continue;
                }
                k += 1;
                budget.spend()?;
                if o.low > high || o.high < low || strip_of(o.low.max(low)) != strip {
                    continue;
                }
                if let Some(other) = chains.get(o.chain)
                    && walk(rings, other, c, budget, visit)?
                {
                    return Ok(true);
                }
            }
            open.push(Open {
                end,
                low,
                high,
                chain: next,
            });
        }
    }
    Ok(false)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geo::budget::MAX_VALIDITY_STEPS;
    use crate::geo::chains::chains_of;

    fn ring(points: &[[f64; 2]]) -> CoreResult<Ring> {
        Ring::from_coords(points)
    }

    fn bounds(chains: &[Chain]) -> Envelope {
        chains
            .iter()
            .fold(Envelope::EMPTY, |acc, c| acc.union(c.envelope))
    }

    fn pairs(rings: &[Ring]) -> CoreResult<Vec<(usize, usize, usize, usize)>> {
        let chains = chains_of(rings)?;
        let mut found = Vec::new();
        let mut budget = Budget::new(MAX_VALIDITY_STEPS);
        for_each_pair(rings, &chains, &mut budget, &mut |p, q| {
            let (a, i, b, j) = (p.ring, p.index, q.ring, q.index);
            found.push(if (a, i) < (b, j) {
                (a, i, b, j)
            } else {
                (b, j, a, i)
            });
            Ok(false)
        })?;
        found.sort_unstable();
        Ok(found)
    }

    #[test]
    fn neighbours_across_chains_are_paired() -> CoreResult<()> {
        let square = ring(&[[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 4.0]])?;
        let found = pairs(&[square])?;
        assert_eq!(
            found,
            vec![(0, 0, 0, 1), (0, 0, 0, 3), (0, 1, 0, 2), (0, 2, 0, 3)]
        );
        Ok(())
    }

    fn brute_pairs(rings: &[Ring]) -> CoreResult<Vec<(usize, usize, usize, usize)>> {
        let chains = chains_of(rings)?;
        let chain_of = |i: usize| chains.iter().position(|c| (c.start..c.end).contains(&i));
        let mut brute = Vec::new();
        let m = rings[0].vertex_count();
        for i in 0..m {
            for j in i + 1..m {
                let (a, b) = rings[0].segment(i);
                let (c, d) = rings[0].segment(j);
                let meets = Envelope::of_segment(a, b).meets(&Envelope::of_segment(c, d));
                if chain_of(i) != chain_of(j) && meets {
                    brute.push((0, i, 0, j));
                }
            }
        }
        Ok(brute)
    }

    #[test]
    fn the_sweep_finds_the_same_pairs_as_testing_every_box() -> CoreResult<()> {
        let upright: Vec<[f64; 2]> = (0..200)
            .map(|i| [if i % 2 == 0 { 0.0 } else { 1.0 }, f64::from(i)])
            .chain([[-5.0, 199.0], [-5.0, 0.0]])
            .collect();
        let lying: Vec<[f64; 2]> = upright.iter().map(|p| [p[1], p[0]]).collect();
        for zigzag in [upright, lying] {
            let rings = [ring(&zigzag)?];
            assert!(chains_of(&rings)?.len() > 100);
            assert_eq!(pairs(&rings)?, brute_pairs(&rings)?);
        }
        Ok(())
    }

    #[test]
    fn tall_chains_keep_one_strip_and_short_ones_get_more() -> CoreResult<()> {
        let teeth: Vec<[f64; 2]> = (0..400)
            .flat_map(|i| {
                let x = f64::from(i) * 2.0;
                [[x, 0.5], [x, 10.0], [x + 1.0, 10.0], [x + 1.0, 0.5]]
            })
            .chain([[799.0, 0.0], [0.0, 0.0]])
            .collect();
        let tall = chains_of(&[ring(&teeth)?])?;
        let all = bounds(&tall);
        assert_eq!(choose_strips(&tall, &all, sweep_axis(&tall, &all)).count, 1);
        let mut seed = 11_u64;
        let mut next = || {
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            f64::from(u32::try_from(seed >> 40).unwrap_or(0)) / f64::from(1_u32 << 24)
        };
        let spikes: Vec<[f64; 2]> = (0..2_000)
            .map(|i| {
                let angle = f64::from(i) * std::f64::consts::TAU / 2_000.0;
                let radius = 1.0 + 5.0 * next();
                [radius * angle.cos(), radius * angle.sin()]
            })
            .collect();
        let short = chains_of(&[ring(&spikes)?])?;
        let all = bounds(&short);
        assert!(choose_strips(&short, &all, sweep_axis(&short, &all)).count > 1);
        assert_eq!(pairs(&[ring(&teeth)?])?, brute_pairs(&[ring(&teeth)?])?);
        Ok(())
    }

    #[test]
    fn the_sweep_runs_along_the_less_crowded_axis() -> CoreResult<()> {
        let comb: Vec<[f64; 2]> = (0..50)
            .flat_map(|i| {
                let y = f64::from(i) * 2.0;
                [[0.0, y], [100.0, y], [100.0, y + 1.0], [0.0, y + 1.0]]
            })
            .collect();
        let chains = chains_of(&[ring(&comb)?])?;
        assert_eq!(sweep_axis(&chains, &bounds(&chains)), 1);
        let turned: Vec<[f64; 2]> = comb.iter().map(|p| [p[1], p[0]]).collect();
        let turned = chains_of(&[ring(&turned)?])?;
        assert_eq!(sweep_axis(&turned, &bounds(&turned)), 0);
        Ok(())
    }
}
