//! neighbours --- finds the distance from a point to its nearest neighbour through a k-d tree
//!
//! A squared distance is `dx * dx + dy * dy`, rounded after each operation, with no fused
//! multiply-add: the formula `cdist` and numpy use. scipy's `cKDTree` reached the same minimum
//! (its arm64 build fuses the second product, a last-bit difference). A query returns the
//! smallest squared distance, not a point, so its answer does not depend on which of several
//! equally near points the search meets first. A box is skipped when `ox * ox + oy * oy`, its
//! offsets from the query along each axis, is at least the best distance found; rounding is
//! monotone, so a skipped box never holds a nearer point.
//!
//! Contains:
//!     LEAF_SIZE: the most points a leaf of the tree holds
//!     NO_SKIP: the index a query passes to skip no point
//!     squared_distance(): returns dx * dx + dy * dy between two points
//!     NearestIndex: a k-d tree over points that answers nearest-distance queries
//!     NearestIndex::build(): builds the tree, holding its arrays fallibly
//!     NearestIndex::nearest(): returns the smallest squared distance from a query to a point
//!     NearestIndex::searcher(): returns a reusable query stack sized for the tree

use crate::base::CoreResult;

use super::alloc::{push, vec_for};
use super::numeric::Point;

/// The most points a leaf of the tree holds; scanning a leaf costs less than descending further.
pub const LEAF_SIZE: usize = 16;
/// The index a query passes to skip no point.
pub const NO_SKIP: usize = usize::MAX;
const ENTRIES: &str = "neighbour index points";
const NODES: &str = "neighbour index nodes";
const FRAMES: &str = "neighbour search frames";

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

    /// Returns an empty query stack with room for every box one query can leave pending.
    ///
    /// # Errors
    ///
    /// Returns the out-of-memory error when the stack cannot be held.
    pub fn searcher(&self) -> CoreResult<Vec<Frame>> {
        vec_for(self.depth + 1, FRAMES)
    }

    /// Returns the smallest squared distance from `q` to a point of the tree other than the one
    /// at input index `skip` (`NO_SKIP` skips none), or infinity when there is none or every
    /// distance overflows. `stack` comes from `searcher()` and is reused between queries.
    #[must_use]
    pub fn nearest(&self, q: Point, skip: usize, stack: &mut Vec<Frame>) -> f64 {
        let mut best = f64::INFINITY;
        stack.clear();
        stack.push(Frame {
            node: 0,
            offsets: [0.0, 0.0],
        });
        while let Some(Frame { node, offsets }) = stack.pop() {
            let [ox, oy] = offsets;
            if ox * ox + oy * oy >= best {
                continue;
            }
            match self.nodes.get(node) {
                Some(&Node::Leaf { first, end }) => {
                    for entry in self.entries.get(first..end).unwrap_or_default() {
                        let d2 = squared_distance(q, entry.point);
                        if d2 < best && entry.index != skip {
                            best = d2;
                        }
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
        best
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
            let mut stack = tree.searcher()?;
            for (index, &p) in points.iter().enumerate() {
                assert_eq!(tree.nearest(p, index, &mut stack), brute(&points, p, index));
                let q = [p[0] + 0.3, -p[1]];
                assert_eq!(
                    tree.nearest(q, NO_SKIP, &mut stack),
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
        let mut stack = tree.searcher()?;
        assert_eq!(tree.nearest([3.0, 4.0], 400, &mut stack), 0.0);
        assert_eq!(tree.nearest([0.0, 0.0], 0, &mut stack), 1.0);
        assert_eq!(tree.nearest([0.5, 0.5], NO_SKIP, &mut stack), 0.5);
        Ok(())
    }

    #[test]
    fn overflowing_and_missing_neighbours_are_infinite() -> CoreResult<()> {
        let points = [[-1e308, 0.0], [1e308, 0.0]];
        let tree = NearestIndex::build(&points)?;
        let mut stack = tree.searcher()?;
        assert_eq!(tree.nearest(points[0], 0, &mut stack), f64::INFINITY);
        let lone = NearestIndex::build(&[[1.0, 1.0]])?;
        assert_eq!(lone.nearest([1.0, 1.0], 0, &mut stack), f64::INFINITY);
        let empty = NearestIndex::build(&[])?;
        assert_eq!(
            empty.nearest([0.0, 0.0], NO_SKIP, &mut stack),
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
        let mut stack = tree.searcher()?;
        let room = stack.capacity();
        for &p in &points {
            let _ = tree.nearest(p, NO_SKIP, &mut stack);
        }
        assert_eq!(stack.capacity(), room);
        Ok(())
    }

    #[test]
    fn a_tree_too_large_to_hold_is_refused() {
        let points = vec![[0.0, 0.0]; 70_000];
        assert!(NearestIndex::build(&points).is_err_and(|err| err.is_out_of_memory()));
    }
}
