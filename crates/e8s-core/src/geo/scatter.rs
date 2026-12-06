//! scatter --- samples an area by Bridson's Poisson-disk method, every pair a minimum gap apart
//!
//! The draws, their order and every test are `e8s.geo.spacing`'s: an active sample is drawn by
//! `integers(len(active))`, each of its 30 candidates by two `random()` draws (radius, then
//! angle), a candidate is kept when it lies in the box, inside the area and at least the gap
//! from every sample in the 5 x 5 cells around its own, and a sample with no kept candidate
//! leaves the active list, which keeps its order. A seeded generator therefore yields
//! v0.4.0's samples point for point. The active list is held as alive flags over the samples
//! in a Fenwick tree, so drawing and dropping its k-th member take logarithmic time.
//!
//! Contains:
//!     BRIDSON_ATTEMPTS: the candidates tried around an active sample before it is dropped
//!     SCATTER_STEPS_PER_TRY: the average steps one try may spend within the scatter cap
//!     MAX_SCATTER_STEPS: bounds the operations one scatter may spend
//!     sample_bound(): bounds the samples a gap allows in a box: its cells, one sample each
//!     require_sample_bound(): refuses a box and gap whose sample bound is over MAX_POINTS
//!     py_floor_div(): divides and floors as Python's `//` does for floats
//!     bridson(): samples an area from its seeds with a seeded generator

use std::f64::consts::{PI, SQRT_2};

use crate::base::caps::MAX_POINTS;
use crate::base::{CoreError, CoreResult, ErrorCode, ErrorKind};
use crate::rng::Pcg64;

use super::alloc::{push, vec_for};
use super::area::AreaIndex;
use super::errors::reject_nan;
use super::numeric::{Point, dist};
use super::rings::Location;
use super::spacing::require_estimate;

/// The candidates tried around an active sample before it is dropped.
pub const BRIDSON_ATTEMPTS: usize = 30;
/// The steps one Bridson try may spend on average within MAX_SCATTER_STEPS: its 25 grid cells
/// and the area's rings and edges that its height reaches.
pub const SCATTER_STEPS_PER_TRY: u64 = 256;
/// Bounds the operations one scatter may spend: a step per box test, per ring and edge a point
/// location tests, and per grid cell a gap test reads. It is MAX_POINTS samples, each with up to
/// BRIDSON_ATTEMPTS tries and the one that drops it, at SCATTER_STEPS_PER_TRY steps a try:
/// 7,936,000,000. Measured on macOS arm64: a 109.7 x 48.8 m field at the smallest gap the
/// sample cap allows (0.11 m) spends 323 million (4% of the cap), a regular 10,000-gon of
/// radius 50 m at 0.15 m 244 million (3%), 10,000 unit squares at 0.3 m 857 million (11%),
/// and a 10,000-vertex star of radial spikes (radii 40 and 50 m) at 0.15 m 5.0 billion (63%),
/// the most of any outline measured. A 200,000-vertex star at 0.05 m, which ran for 110 s
/// uncapped, is refused at the cap after about 17 s.
pub const MAX_SCATTER_STEPS: u64 =
    MAX_POINTS as u64 * (BRIDSON_ATTEMPTS as u64 + 1) * SCATTER_STEPS_PER_TRY;
/// The cells searched on each side of a candidate's own: two, since a sample closer than the
/// gap lies at most two cells of `gap / sqrt(2)` away.
const REACH: i64 = 2;
/// The grid cells a candidate's gap test reads: its own and two on every side.
const NEIGHBOUR_CELLS: u64 = 25;
/// The scatter step cap the core enforces; Rust tests lower it to reach it cheaply.
#[cfg(not(test))]
const MAX_SCATTER_STEPS_IN_USE: u64 = MAX_SCATTER_STEPS;
#[cfg(test)]
const MAX_SCATTER_STEPS_IN_USE: u64 = TEST_SCATTER_STEPS;
/// The lowered cap Rust tests use, far above their small samples' steps.
#[cfg(test)]
const TEST_SCATTER_STEPS: u64 = 200_000;
const SAMPLES: &str = "samples";
const CELLS: &str = "sample cells";
const ACTIVE: &str = "active samples";

fn axis_cells(extent_in_cells: f64) -> f64 {
    if extent_in_cells.is_finite() {
        extent_in_cells.floor() + 1.0
    } else {
        extent_in_cells
    }
}

/// Bounds the samples a gap allows in the box `(min_x, min_y, max_x, max_y)`: each cell of the
/// `min_gap / sqrt(2)` grid holds at most one, and `floor(w / cell) + 1` cells cover each axis.
#[must_use]
pub fn sample_bound(bounds: [f64; 4], min_gap: f64) -> f64 {
    let [min_x, min_y, max_x, max_y] = bounds;
    let cell = min_gap / SQRT_2;
    axis_cells((max_x - min_x) / cell) * axis_cells((max_y - min_y) / cell)
}

/// Refuses a box and gap whose sample bound is not finite or is over MAX_POINTS.
///
/// # Errors
///
/// Returns the SpacingError `require_estimate` words for "samples".
pub fn require_sample_bound(bounds: [f64; 4], min_gap: f64) -> CoreResult<()> {
    require_estimate(sample_bound(bounds, min_gap), SAMPLES)
}

/// Divides `a` by `b` and floors as Python's `a // b` does for floats: from the exact
/// remainder, so a quotient that rounds up to a whole number still floors below it.
#[must_use]
pub fn py_floor_div(a: f64, b: f64) -> f64 {
    let rest = libm::fmod(a, b);
    let mut div = (a - rest) / b;
    if rest != 0.0 && ((b < 0.0) != (rest < 0.0)) {
        div -= 1.0;
    }
    if div == 0.0 {
        return libm::copysign(0.0, a / b);
    }
    let floor = div.floor();
    if div - floor > 0.5 {
        floor + 1.0
    } else {
        floor
    }
}

/// The samples kept so far, in order, and the background grid that holds the last sample kept
/// in each cell, padded by `REACH` cells on every side; a sample beyond the padding is listed
/// apart and checked against every candidate.
struct Grid {
    min: Point,
    max: Point,
    cell: f64,
    min_gap: f64,
    columns: i64,
    rows: i64,
    cells: Vec<u32>,
    outside: Vec<u32>,
    samples: Vec<Point>,
}

const EMPTY_CELL: u32 = u32::MAX;

impl Grid {
    fn new(bounds: [f64; 4], min_gap: f64) -> CoreResult<Self> {
        let cell = min_gap / SQRT_2;
        let along = |extent: f64| axis_cells(extent / cell) as i64 + 2 * REACH;
        let (columns, rows) = (along(bounds[2] - bounds[0]), along(bounds[3] - bounds[1]));
        let size = usize::try_from(columns.saturating_mul(rows)).unwrap_or(usize::MAX);
        let mut cells = vec_for(size, CELLS)?;
        cells.resize(size, EMPTY_CELL);
        Ok(Self {
            min: [bounds[0], bounds[1]],
            max: [bounds[2], bounds[3]],
            cell,
            min_gap,
            columns,
            rows,
            cells,
            outside: Vec::new(),
            samples: Vec::new(),
        })
    }

    fn key(&self, p: Point) -> (i64, i64) {
        (
            py_floor_div(p[0] - self.min[0], self.cell) as i64,
            py_floor_div(p[1] - self.min[1], self.cell) as i64,
        )
    }

    fn slot(&self, (kx, ky): (i64, i64)) -> Option<usize> {
        let (col, row) = (kx.saturating_add(REACH), ky.saturating_add(REACH));
        if !(0..self.columns).contains(&col) || !(0..self.rows).contains(&row) {
            return None;
        }
        usize::try_from(row * self.columns + col).ok()
    }

    fn sample(&self, index: u32) -> Option<Point> {
        self.samples.get(index as usize).copied()
    }

    fn in_box(&self, p: Point) -> bool {
        self.min[0] <= p[0] && p[0] <= self.max[0] && self.min[1] <= p[1] && p[1] <= self.max[1]
    }

    fn clear_of_neighbours(&self, p: Point) -> bool {
        let (kx, ky) = self.key(p);
        let near = |q: Option<Point>| q.is_some_and(|q| dist(p, q) < self.min_gap);
        for i in -REACH..=REACH {
            for j in -REACH..=REACH {
                let held = self
                    .slot((kx + i, ky + j))
                    .and_then(|at| self.cells.get(at));
                if let Some(&index) = held
                    && near(self.sample(index))
                {
                    return false;
                }
            }
        }
        !self.outside.iter().any(|&index| near(self.sample(index)))
    }

    fn add(&mut self, p: Point) -> CoreResult<()> {
        let index = u32::try_from(self.samples.len()).unwrap_or(EMPTY_CELL);
        push(&mut self.samples, p, SAMPLES)?;
        match self.slot(self.key(p)).and_then(|at| self.cells.get_mut(at)) {
            Some(cell) => *cell = index,
            None => push(&mut self.outside, index, SAMPLES)?,
        }
        Ok(())
    }
}

/// The active samples, as alive flags over every sample in a Fenwick tree of alive counts.
struct Active {
    tree: Vec<u32>,
    alive: Vec<bool>,
    count: usize,
}

impl Active {
    fn new() -> Self {
        Self {
            tree: vec![0],
            alive: Vec::new(),
            count: 0,
        }
    }

    fn update(&mut self, slot: usize, delta: i64) {
        let mut at = slot + 1;
        while let Some(node) = self.tree.get_mut(at) {
            *node = (i64::from(*node) + delta) as u32;
            at += at.isolate_lowest_one();
        }
    }

    fn push(&mut self) -> CoreResult<()> {
        if self.alive.len() + 1 >= self.tree.len() {
            let capacity = (self.tree.len() * 2).max(2);
            let mut tree = vec_for(capacity, ACTIVE)?;
            tree.resize(capacity, 0);
            self.tree = tree;
            for slot in 0..self.alive.len() {
                if self.alive[slot] {
                    self.update(slot, 1);
                }
            }
        }
        push(&mut self.alive, true, ACTIVE)?;
        self.update(self.alive.len() - 1, 1);
        self.count += 1;
        Ok(())
    }

    fn drop_slot(&mut self, slot: usize) {
        if let Some(flag) = self.alive.get_mut(slot)
            && *flag
        {
            *flag = false;
            self.update(slot, -1);
            self.count -= 1;
        }
    }

    /// Returns the slot of the alive sample at position `index` of the active list.
    fn nth(&self, index: usize) -> usize {
        let (mut at, mut left) = (0_usize, index as u64);
        let mut step = (self.tree.len() - 1).next_power_of_two();
        while step > 0 {
            let next = at + step;
            if let Some(&node) = self.tree.get(next)
                && u64::from(node) <= left
            {
                at = next;
                left -= u64::from(node);
            }
            step /= 2;
        }
        at
    }
}

/// Counts the operations one scatter spends and refuses it once they pass its cap.
struct Steps {
    count: u64,
    cap: u64,
}

impl Steps {
    const fn new(cap: u64) -> Self {
        Self { count: 0, cap }
    }

    fn check(&self) -> CoreResult<()> {
        if self.count <= self.cap {
            return Ok(());
        }
        Err(CoreError::new(
            ErrorKind::Geometry,
            ErrorCode::Geometry,
            format!("scattering on this area needs more than {} steps", self.cap),
            "use a larger min_gap, or an area with fewer vertices",
        )
        .with_context("cap", i64::try_from(self.cap).unwrap_or(i64::MAX)))
    }
}

/// Samples an area by Bridson's method from `seeds`, every pair at least `min_gap` apart.
///
/// `bounds` is the area's box; `rings` are every shell and hole of it. The first seed is kept
/// as given, each later one only where a candidate would be. Samples come in the order they
/// were kept.
///
/// # Errors
///
/// Returns a SchemaError for a NaN input, the SpacingError of `require_sample_bound`, a
/// GeometryError once the scatter spends more than MAX_SCATTER_STEPS, checked after every
/// try, and the out-of-memory error when the samples cannot be held.
pub fn bridson(
    rings: &[&[Point]],
    bounds: [f64; 4],
    seeds: &[Point],
    min_gap: f64,
    rng: &mut Pcg64,
) -> CoreResult<Vec<Point>> {
    reject_nan("min_gap", min_gap)?;
    for seed in seeds {
        reject_nan("seed point", seed[0])?;
        reject_nan("seed point", seed[1])?;
    }
    require_sample_bound(bounds, min_gap)?;
    let area = AreaIndex::of(rings)?;
    let mut grid = Grid::new(bounds, min_gap)?;
    let mut steps = Steps::new(MAX_SCATTER_STEPS_IN_USE);
    let fits = |grid: &Grid, p: Point, steps: &mut Steps| {
        steps.count += 1;
        if !grid.in_box(p) {
            return false;
        }
        if area.locate_counting(p, &mut steps.count) != Location::Interior {
            return false;
        }
        steps.count += NEIGHBOUR_CELLS + grid.outside.len() as u64;
        grid.clear_of_neighbours(p)
    };
    let mut active = Active::new();
    for (index, &seed) in seeds.iter().enumerate() {
        if index == 0 || fits(&grid, seed, &mut steps) {
            grid.add(seed)?;
            active.push()?;
        }
    }
    while active.count > 0 {
        let index = rng.integers(active.count as u64)? as usize;
        let slot = active.nth(index);
        let Some(base) = grid.samples.get(slot).copied() else {
            break;
        };
        let mut kept = false;
        for _ in 0..BRIDSON_ATTEMPTS {
            let radius = min_gap * (1.0 + rng.random());
            let theta = 2.0 * PI * rng.random();
            let p = [
                base[0] + radius * libm::cos(theta),
                base[1] + radius * libm::sin(theta),
            ];
            let kept_here = fits(&grid, p, &mut steps);
            steps.check()?;
            if kept_here {
                grid.add(p)?;
                active.push()?;
                kept = true;
                break;
            }
        }
        if !kept {
            active.drop_slot(slot);
        }
    }
    Ok(grid.samples)
}

#[cfg(test)]
mod tests {
    use super::*;

    const SQUARE: [Point; 5] = [[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 4.0], [0.0, 0.0]];

    /// Bounds samples by floor(w / cell) + 1 per axis, so an exact multiple gains a cell.
    #[test]
    fn test_scatter_sample_bound_counts_the_exact_multiple_cell() {
        let cell_m = 2.0;
        assert_eq!(sample_bound([0.0, 0.0, 4.0, 4.0], cell_m * SQRT_2), 9.0);
    }

    #[test]
    fn floor_division_follows_python() {
        assert_eq!(py_floor_div(7.0, 2.0), 3.0);
        assert_eq!(py_floor_div(-7.0, 2.0), -4.0);
        assert_eq!(py_floor_div(0.0, 2.0), 0.0);
        assert_eq!(py_floor_div(1.0, 0.1), 9.0);
    }

    #[test]
    fn the_active_list_keeps_its_order_as_members_leave() -> CoreResult<()> {
        let mut active = Active::new();
        for _ in 0..10 {
            active.push()?;
        }
        active.drop_slot(3);
        active.drop_slot(0);
        assert_eq!(active.count, 8);
        let order: Vec<usize> = (0..active.count).map(|i| active.nth(i)).collect();
        assert_eq!(order, vec![1, 2, 4, 5, 6, 7, 8, 9]);
        Ok(())
    }

    #[test]
    fn scatter_refuses_work_past_its_cap() {
        let mut rng = Pcg64::from_seed(1);
        let bounds = [0.0, 0.0, 4.0, 4.0];
        let refused = bridson(&[&SQUARE], bounds, &[[2.0, 2.0]], 0.02, &mut rng);
        let err = refused.err();
        assert_eq!(err.as_ref().map(CoreError::kind), Some(ErrorKind::Geometry));
        assert_eq!(
            err.as_ref().map(CoreError::message),
            Some("scattering on this area needs more than 200000 steps")
        );
    }

    #[test]
    fn the_scatter_cap_holds_its_derivation() {
        assert_eq!(MAX_SCATTER_STEPS, 7_936_000_000);
    }

    #[test]
    fn samples_keep_the_gap_inside_the_area() -> CoreResult<()> {
        let mut rng = Pcg64::from_seed(3);
        let bounds = [0.0, 0.0, 4.0, 4.0];
        let samples = bridson(&[&SQUARE], bounds, &[[2.0, 2.0]], 1.0, &mut rng)?;
        assert!(samples.len() > 4);
        for (i, p) in samples.iter().enumerate() {
            assert!(samples[..i].iter().all(|q| dist(*p, *q) >= 1.0));
        }
        Ok(())
    }
}
