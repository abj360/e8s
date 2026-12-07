//! neighbours --- finds the distance from a point to its nearest neighbour through a k-d tree
//!
//! A squared distance is `dx * dx + dy * dy`, rounded after each operation, with no fused
//! multiply-add: the formula `cdist` and numpy use. scipy's `cKDTree` reached the same minimum
//! (its arm64 build fuses the second product, a last-bit difference). A query returns the
//! smallest squared distance, not a point, so its answer does not depend on which of several
//! equally near points the search meets first. A box is skipped when `ox * ox + oy * oy`, its
//! offsets from the query along each axis, is at least the best distance found; rounding is
//! monotone, so a skipped box never holds a nearer point. A query's work, the boxes it pops
//! and the points it compares, is charged to its `Searcher`, which refuses the queries of a call
//! once they spend more than a running allowance per query or more than a cap in all.
//!
//! Contains:
//!     LEAF_SIZE: the most points a leaf of the tree holds
//!     NO_SKIP: the index a query passes to skip no point
//!     MAX_NEIGHBOUR_STEPS: bounds the weighted work of the nearest-neighbour queries of one call
//!     NEIGHBOUR_BASE_STEPS, NEIGHBOUR_QUERY_FACTOR: set the running allowance of those queries
//!     BOX_WEIGHT, POINT_WEIGHT: weigh a popped box and a compared point
//!     squared_distance(): returns dx * dx + dy * dy between two points
//!     NearestIndex: a k-d tree over points that answers nearest-distance queries
//!     NearestIndex::build(): builds the tree, holding its arrays fallibly
//!     NearestIndex::nearest(): returns the smallest squared distance from a query to a point
//!     NearestIndex::nearest_beyond(): returns that distance when above a bound, stopping early
//!         otherwise
//!     NearestIndex::searcher(): returns a reusable query state sized for the tree
//!     Searcher: a query stack and the work its queries spent against a cap
//!     Searcher::steps(): returns the weighted work spent so far

use crate::base::{CoreError, CoreResult, ErrorCode, ErrorKind};

use super::alloc::{push, vec_for};
use super::numeric::Point;

/// The most points a leaf of the tree holds; scanning a leaf costs less than descending further.
pub const LEAF_SIZE: usize = 16;
/// The index a query passes to skip no point.
pub const NO_SKIP: usize = usize::MAX;
const ENTRIES: &str = "neighbour index points";
const NODES: &str = "neighbour index nodes";
const FRAMES: &str = "neighbour search frames";
/// Bounds the weighted work the nearest-neighbour queries of one call may spend, in steps: a
/// popped box weighs `BOX_WEIGHT` and a compared point `POINT_WEIGHT`, so a step takes about
/// 0.3 ns on macOS arm64 (Apple M4; 0.27 to 0.36 ns on the step-heavy runs below, up to 1.4 ns
/// where cache misses dominate a run of few steps). The queries of a call are refused with a
/// GeometryError once they spend more than this cap in all, or more than their running
/// allowance: `NEIGHBOUR_BASE_STEPS`, plus per query made so far `NEIGHBOUR_QUERY_FACTOR *
/// (isqrt(n) + LEAF_SIZE) + n / NEIGHBOUR_SHARE_DIVISOR` over a tree of n points. A query
/// meets about `sqrt(n)` boxes near a two-dimensional layout and a share of the points along
/// a curve; one that meets most points every time (many points mirrored onto the center of a
/// ring) passes the allowance and is refused early. The count, not the time, is the cap: it
/// is the same on every platform. The cap is 52,000,000,000 steps, about 13 s of step-heavy
/// work on the M4 (the scatter cap's ceiling); slower machines take proportionally longer.
/// Measured there at MAX_POINTS (1,000,000 points), the mirror-axis search of form_metrics
/// spends, as share of the cap, peak share of the running allowance and time:
///
/// - grid 11%, 0.2%, 3.1 s; uniform scatter 13%, 0.2%, 6.4 s; 50 clusters 39%, 0.7%, 8.0 s;
///   20-turn spiral 55%, 27%, 9.3 s; all finish
/// - a circle needs 247% and is refused at the cap after about 18 s; curves of that many
///   points, 200 times MAX_SPOTS, cost a share of all points per query
/// - nearest gaps of each layout: at most 1.8% of the allowance, under 0.5 s
/// - half on a ring, half stacked on its center's mirror: form_metrics finishes at 64,000
///   points (7.7 s; v0.4.0 took 25 s at 32,000) and is refused at 128,000 (after 1.8 s) and
///   at the cap at 1,000,000; mirror_gaps across that mirror is refused from about 17,000 to
///   18,000 points that crowd one mirror image, while 16,000 finish in 0.10 s and 10,000 use
///   60% of the allowance (v0.4.0 took 1.1 s at 32,000)
pub const MAX_NEIGHBOUR_STEPS: u64 = 52_000_000_000;
/// The steps the queries of a call may always spend, about 80 ms on the M4.
pub const NEIGHBOUR_BASE_STEPS: u64 = 1 << 28;
/// The allowance per query in units of `isqrt(n) + LEAF_SIZE` steps over a tree of n points.
pub const NEIGHBOUR_QUERY_FACTOR: u64 = 64;
/// The share of a tree's n points, n / 8, a query may also meet on average.
pub const NEIGHBOUR_SHARE_DIVISOR: u64 = 8;
/// The weight of popping one box of the tree, about 5 ns.
pub const BOX_WEIGHT: u64 = 16;
/// The weight of comparing one point of a leaf, about 0.3 ns.
pub const POINT_WEIGHT: u64 = 1;

/// Returns `dx * dx + dy * dy` from `q` to `p`, each operation rounded.
#[must_use]
pub fn squared_distance(q: Point, p: Point) -> f64 {
    let dx = q[0] - p[0];
    let dy = q[1] - p[1];
    dx * dx + dy * dy
}

#[derive(Clone, Copy)]
struct Entry {
    point: Point,
    index: usize,
}

#[derive(Clone, Copy)]
enum Node {
    Leaf {
        first: usize,
        end: usize,
    },
    Split {
        axis: usize,
        at: f64,
        low: usize,
        high: usize,
    },
}

/// One pending box of a query: its node and the query's offsets from it along x and y.
#[derive(Clone, Copy)]
pub struct Frame {
    node: usize,
    offsets: Point,
}

/// A query stack and the work its queries spent against a cap.
pub struct Searcher {
    frames: Vec<Frame>,
    boxes: u64,
    points: u64,
    queries: u64,
    per_query: u64,
    tree_points: usize,
    cap: u64,
}

impl Searcher {
    /// Returns the weighted work spent so far, saturating rather than wrapping.
    #[must_use]
    pub const fn steps(&self) -> u64 {
        self.boxes
            .saturating_mul(BOX_WEIGHT)
            .saturating_add(self.points.saturating_mul(POINT_WEIGHT))
    }

    /// Returns the steps the queries made so far may spend: the running allowance, at most
    /// the cap.
    #[must_use]
    pub const fn allowed(&self) -> u64 {
        let running =
            NEIGHBOUR_BASE_STEPS.saturating_add(self.queries.saturating_mul(self.per_query));
        if running < self.cap {
            running
        } else {
            self.cap
        }
    }

    fn check(&self) -> CoreResult<()> {
        let allowed = self.allowed();
        if self.steps() <= allowed {
            return Ok(());
        }
        Err(CoreError::new(
            ErrorKind::Geometry,
            ErrorCode::Geometry,
            format!(
                "finding nearest neighbours among {} points needs more than {allowed} steps \
                 after {} queries",
                self.tree_points, self.queries
            ),
            "measure fewer points, or points not crowded at one distance from many others \
             (such as many points mirrored onto the center of a ring)",
        )
        .with_context("allowed", i64::try_from(allowed).unwrap_or(i64::MAX))
        .with_context("cap", i64::try_from(self.cap).unwrap_or(i64::MAX))
        .with_context(
            "points",
            i64::try_from(self.tree_points).unwrap_or(i64::MAX),
        ))
    }
}

/// A k-d tree over points that answers nearest-distance queries.
pub struct NearestIndex {
    entries: Vec<Entry>,
    nodes: Vec<Node>,
    depth: usize,
}

fn widest_axis(entries: &[Entry]) -> usize {
    let mut low = [f64::INFINITY; 2];
    let mut high = [f64::NEG_INFINITY; 2];
    for entry in entries {
        for axis in 0..2 {
            low[axis] = low[axis].min(entry.point[axis]);
            high[axis] = high[axis].max(entry.point[axis]);
        }
    }
    usize::from(high[1] - low[1] > high[0] - low[0])
}

impl NearestIndex {
    /// Builds the tree over `points`, holding its arrays fallibly; the points must be finite.
    ///
    /// # Errors
    ///
    /// Returns the out-of-memory error when the tree's arrays cannot be held.
    pub fn build(points: &[Point]) -> CoreResult<Self> {
        let mut entries = vec_for(points.len(), ENTRIES)?;
        entries.extend(
            points
                .iter()
                .enumerate()
                .map(|(index, &point)| Entry { point, index }),
        );
        let mut nodes = vec_for(2 * points.len().div_ceil(LEAF_SIZE / 2) + 1, NODES)?;
        let mut pending = vec_for(1, NODES)?;
        push(
            &mut nodes,
            Node::Leaf {
                first: 0,
                end: entries.len(),
            },
            NODES,
        )?;
        pending.push((0_usize, 0_usize, entries.len(), 1_usize));
        let mut depth = 1;
        while let Some((node, first, end, level)) = pending.pop() {
            depth = depth.max(level);
            let Some(range) = entries.get_mut(first..end) else {
                continue;
            };
            if range.len() <= LEAF_SIZE {
                continue;
            }
            let axis = widest_axis(range);
            let half = range.len() / 2;
            let (_, middle, _) =
                range.select_nth_unstable_by(half, |a, b| a.point[axis].total_cmp(&b.point[axis]));
            let at = middle.point[axis];
            let (low, high) = (nodes.len(), nodes.len() + 1);
            push(
                &mut nodes,
                Node::Leaf {
                    first,
                    end: first + half,
                },
                NODES,
            )?;
            push(
                &mut nodes,
                Node::Leaf {
                    first: first + half,
                    end,
                },
                NODES,
            )?;
            if let Some(slot) = nodes.get_mut(node) {
                *slot = Node::Split {
                    axis,
                    at,
                    low,
                    high,
                };
            }
            push(&mut pending, (low, first, first + half, level + 1), NODES)?;
            push(&mut pending, (high, first + half, end, level + 1), NODES)?;
        }
        Ok(Self {
            entries,
            nodes,
            depth,
        })
    }

    /// Returns a query state whose stack has room for every box one query can leave pending
    /// and whose queries may spend the running allowance, at most `cap` weighted steps in all.
    ///
    /// # Errors
    ///
    /// Returns the out-of-memory error when the stack cannot be held.
    pub fn searcher(&self, cap: u64) -> CoreResult<Searcher> {
        let count = self.entries.len() as u64;
        let per_query = NEIGHBOUR_QUERY_FACTOR
            .saturating_mul(count.isqrt() + LEAF_SIZE as u64)
            .saturating_add(count / NEIGHBOUR_SHARE_DIVISOR);
        Ok(Searcher {
            frames: vec_for(self.depth + 1, FRAMES)?,
            boxes: 0,
            points: 0,
            queries: 0,
            per_query,
            tree_points: self.entries.len(),
            cap,
        })
    }

    /// Returns the smallest squared distance from `q` to a point of the tree other than the one
    /// at input index `skip` (`NO_SKIP` skips none), or infinity when there is none or every
    /// distance overflows. `searcher` comes from `searcher()` and is reused between queries.
    ///
    /// # Errors
    ///
    /// Returns a GeometryError once the queries made through `searcher` spend more than its
    /// allowance; the check follows each query, which pops each box at most once.
    pub fn nearest(&self, q: Point, skip: usize, searcher: &mut Searcher) -> CoreResult<f64> {
        self.nearest_beyond(q, skip, f64::NEG_INFINITY, searcher)
    }

    /// Returns what `nearest` returns when that is above `bound`, and otherwise some squared
    /// distance at most `bound`: the search stops at the first leaf that holds a point within
    /// `bound`. A caller after the largest nearest distance passes the largest found so far,
    /// so a query that cannot raise it ends early and the largest comes out the same.
    ///
    /// # Errors
    ///
    /// Returns a GeometryError once the queries made through `searcher` spend more than its
    /// allowance.
    pub fn nearest_beyond(
        &self,
        q: Point,
        skip: usize,
        bound: f64,
        searcher: &mut Searcher,
    ) -> CoreResult<f64> {
        let mut best = f64::INFINITY;
        let stack = &mut searcher.frames;
        stack.clear();
        stack.push(Frame {
            node: 0,
            offsets: [0.0, 0.0],
        });
        while let Some(Frame { node, offsets }) = stack.pop() {
            searcher.boxes += 1;
            let [ox, oy] = offsets;
            if ox * ox + oy * oy >= best {
                continue;
            }
            match self.nodes.get(node) {
                Some(&Node::Leaf { first, end }) => {
                    let leaf = self.entries.get(first..end).unwrap_or_default();
                    searcher.points += leaf.len() as u64;
                    for entry in leaf {
                        let d2 = squared_distance(q, entry.point);
                        if d2 < best && entry.index != skip {
                            best = d2;
                        }
                    }
                    if best <= bound {
                        break;
                    }
                }
                Some(&Node::Split {
                    axis,
                    at,
                    low,
                    high,
                }) => {
                    let diff = q[axis] - at;
                    let (near, far) = if diff <= 0.0 {
                        (low, high)
                    } else {
                        (high, low)
                    };
                    let mut far_offsets = offsets;
                    far_offsets[axis] = diff.abs();
                    stack.push(Frame {
                        node: far,
                        offsets: far_offsets,
                    });
                    stack.push(Frame {
                        node: near,
                        offsets,
                    });
                }
                None => {}
            }
        }
        searcher.queries += 1;
        searcher.check()?;
        Ok(best)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn brute(points: &[Point], q: Point, skip: usize) -> f64 {
        points
            .iter()
            .enumerate()
            .filter(|(index, _)| *index != skip)
            .map(|(_, &p)| squared_distance(q, p))
            .fold(f64::INFINITY, f64::min)
    }

    fn lcg(state: &mut u64) -> f64 {
        *state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (*state >> 11) as f64 / (1_u64 << 53) as f64
    }

    #[test]
    fn nearest_matches_a_scan_of_every_point() -> CoreResult<()> {
        let mut state = 7;
        for n in [1_usize, 2, 15, 16, 17, 100, 1_000] {
            let mut points = Vec::new();
            for _ in 0..n {
                let x = (lcg(&mut state) * 20.0).floor() / 4.0;
                points.push([x, lcg(&mut state) * 10.0]);
            }
            let tree = NearestIndex::build(&points)?;
            let mut stack = tree.searcher(u64::MAX)?;
            for (index, &p) in points.iter().enumerate() {
                assert_eq!(
                    tree.nearest(p, index, &mut stack)?,
                    brute(&points, p, index)
                );
                let q = [p[0] + 0.3, -p[1]];
                assert_eq!(
                    tree.nearest(q, NO_SKIP, &mut stack)?,
                    brute(&points, q, NO_SKIP)
                );
            }
        }
        Ok(())
    }

    #[test]
    fn duplicates_and_grids_answer_zero_and_the_spacing() -> CoreResult<()> {
        let mut grid = Vec::new();
        for i in 0..20 {
            for j in 0..20 {
                grid.push([f64::from(i), f64::from(j)]);
            }
        }
        grid.push([3.0, 4.0]);
        let tree = NearestIndex::build(&grid)?;
        let mut stack = tree.searcher(u64::MAX)?;
        assert_eq!(tree.nearest([3.0, 4.0], 400, &mut stack)?, 0.0);
        assert_eq!(tree.nearest([0.0, 0.0], 0, &mut stack)?, 1.0);
        assert_eq!(tree.nearest([0.5, 0.5], NO_SKIP, &mut stack)?, 0.5);
        Ok(())
    }

    #[test]
    fn overflowing_and_missing_neighbours_are_infinite() -> CoreResult<()> {
        let points = [[-1e308, 0.0], [1e308, 0.0]];
        let tree = NearestIndex::build(&points)?;
        let mut stack = tree.searcher(u64::MAX)?;
        assert_eq!(tree.nearest(points[0], 0, &mut stack)?, f64::INFINITY);
        let lone = NearestIndex::build(&[[1.0, 1.0]])?;
        assert_eq!(lone.nearest([1.0, 1.0], 0, &mut stack)?, f64::INFINITY);
        let empty = NearestIndex::build(&[])?;
        assert_eq!(
            empty.nearest([0.0, 0.0], NO_SKIP, &mut stack)?,
            f64::INFINITY
        );
        Ok(())
    }

    #[test]
    fn the_search_stack_never_grows_past_the_searcher() -> CoreResult<()> {
        let points: Vec<Point> = (0..5_000)
            .map(|i| [f64::from(i % 71), f64::from(i)])
            .collect();
        let tree = NearestIndex::build(&points)?;
        let mut stack = tree.searcher(u64::MAX)?;
        let room = stack.frames.capacity();
        for &p in &points {
            tree.nearest(p, NO_SKIP, &mut stack)?;
        }
        assert_eq!(stack.frames.capacity(), room);
        Ok(())
    }

    #[test]
    fn nearest_beyond_answers_exactly_above_its_bound() -> CoreResult<()> {
        let mut state = 11;
        let points: Vec<Point> = (0..2_000)
            .map(|_| [lcg(&mut state) * 30.0, lcg(&mut state) * 10.0])
            .collect();
        let tree = NearestIndex::build(&points)?;
        let mut searcher = tree.searcher(u64::MAX)?;
        let mut largest = f64::NEG_INFINITY;
        let mut exact_largest = f64::NEG_INFINITY;
        for &p in &points {
            let q = [40.0 - p[0], p[1]];
            let exact = tree.nearest(q, NO_SKIP, &mut searcher)?;
            let found = tree.nearest_beyond(q, NO_SKIP, largest, &mut searcher)?;
            if exact > largest {
                assert_eq!(found, exact);
            } else {
                assert!(found <= largest);
            }
            largest = largest.max(found);
            exact_largest = exact_largest.max(exact);
        }
        assert_eq!(largest, exact_largest);
        Ok(())
    }

    fn ring(n: usize) -> Vec<Point> {
        (0..n)
            .map(|i| {
                let angle = i as f64 / n as f64 * std::f64::consts::TAU;
                [5.0 * angle.cos(), 5.0 * angle.sin()]
            })
            .collect()
    }

    #[test]
    fn the_allowance_grows_by_a_fixed_share_per_query() -> CoreResult<()> {
        let points = ring(4_000);
        let tree = NearestIndex::build(&points)?;
        let mut searcher = tree.searcher(u64::MAX)?;
        assert_eq!(searcher.allowed(), NEIGHBOUR_BASE_STEPS);
        tree.nearest(points[0], 0, &mut searcher)?;
        let per_query = NEIGHBOUR_QUERY_FACTOR * (63 + LEAF_SIZE as u64) + 4_000 / 8;
        assert_eq!(searcher.allowed(), NEIGHBOUR_BASE_STEPS + per_query);
        assert!(searcher.steps() > 0 && searcher.steps() < per_query);
        let capped = tree.searcher(10)?;
        assert_eq!(capped.allowed(), 10);
        Ok(())
    }

    #[test]
    fn queries_that_meet_every_point_are_refused_past_the_cap() -> CoreResult<()> {
        let points = ring(4_000);
        let tree = NearestIndex::build(&points)?;
        let mut searcher = tree.searcher(200_000)?;
        let mut answered = 0;
        let refused = loop {
            match tree.nearest([0.0, 0.0], NO_SKIP, &mut searcher) {
                Ok(_) => answered += 1,
                Err(err) => break err,
            }
            assert!(answered < 100, "the cap never refused a query");
        };
        assert!(answered > 0);
        assert_eq!(refused.kind(), ErrorKind::Geometry);
        assert!(
            refused
                .message()
                .contains("nearest neighbours among 4000 points")
        );
        assert!(refused.hint().contains("fewer points"));
        assert!(searcher.steps() > 200_000);
        Ok(())
    }

    #[test]
    fn a_tree_too_large_to_hold_is_refused() {
        let points = vec![[0.0, 0.0]; 70_000];
        assert!(NearestIndex::build(&points).is_err_and(|err| err.is_out_of_memory()));
    }
}
