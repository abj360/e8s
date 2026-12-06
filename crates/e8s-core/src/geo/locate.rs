//! locate --- locates many points against a polygon through an index of its edges by height
//!
//! Each ring of more than `MIN_INDEXED_EDGES` edges is cut into bands of equal height, and
//! every edge is listed in each band its height range reaches; a point is tested against the
//! edges of its own band only, which hold every edge that could touch it or cross its ray.
//! A point beyond a ring's box is outside before any edge is tested.
//! A ring whose edges would fill more than `MAX_BAND_ENTRIES_PER_EDGE` band entries per edge
//! halves its band count until they fit, down to one band, which scans every edge.
//!
//! Contains:
//!     MIN_INDEXED_EDGES: the edge count from which a ring is banded
//!     MAX_BAND_ENTRIES_PER_EDGE: bounds the band entries a ring's index holds per edge
//!     Bands: a ring's edges listed by the bands of height they reach
//!     RingIndex: a ring indexed for locating points, banded or scanned whole
//!     RingIndex::of(), locate(), cost(): index a ring, locate a point, bound the work
//!     locate_points(): tells where each point lies against a polygon with holes

use crate::base::CoreResult;

use super::alloc::vec_for;
use super::numeric::Point;
use super::rings::{
    Envelope, Location, closed_at, closed_len, locate_in_boxed_ring, parity, ray_step,
};

/// The edge count from which a ring is banded; smaller rings are scanned whole.
pub const MIN_INDEXED_EDGES: usize = 32;
/// Bounds the band entries a ring's index holds per edge, so its memory stays linear.
pub const MAX_BAND_ENTRIES_PER_EDGE: usize = 8;
const BANDS: &str = "ring bands";
const FOUND: &str = "point locations";

/// A ring's edges listed by the bands of height they reach.
pub struct Bands<'a> {
    coords: &'a [Point],
    envelope: Envelope,
    low: f64,
    high: f64,
    scale: f64,
    count: usize,
    starts: Vec<usize>,
    edges: Vec<usize>,
}

impl<'a> Bands<'a> {
    /// Returns the band of height `y`; the map rises with `y`, so an edge listed from the band
    /// of its lower end to the band of its upper end is in the band of every height it reaches.
    fn band(&self, y: f64) -> usize {
        let at = ((y - self.low) * self.scale).floor();
        if at.is_nan() || at <= 0.0 {
            return 0;
        }
        let last = self.count - 1;
        if at >= f64::from(u32::try_from(last).unwrap_or(u32::MAX)) {
            return last;
        }
        at as usize
    }

    /// Returns the first and last band an edge's height range reaches.
    fn reach(&self, edge: usize) -> (usize, usize) {
        let (a, b) = (
            closed_at(self.coords, edge),
            closed_at(self.coords, edge + 1),
        );
        (self.band(a[1].min(b[1])), self.band(a[1].max(b[1])))
    }

    /// Bands a ring, or returns None when it is too small or too flat to gain from bands.
    fn build(coords: &'a [Point], envelope: Envelope) -> CoreResult<Option<Self>> {
        let edges = closed_len(coords).saturating_sub(1);
        if edges < MIN_INDEXED_EDGES {
            return Ok(None);
        }
        let (low, high) = envelope.along(1);
        let mut bands = Self {
            coords,
            envelope,
            low,
            high,
            scale: 0.0,
            count: edges / 2,
            starts: Vec::new(),
            edges: Vec::new(),
        };
        let limit = edges.saturating_mul(MAX_BAND_ENTRIES_PER_EDGE);
        let total = loop {
            if bands.count < 2 {
                return Ok(None);
            }
            bands.scale = f64::from(u32::try_from(bands.count).unwrap_or(u32::MAX)) / (high - low);
            if !(bands.scale.is_finite() && bands.scale > 0.0) {
                return Ok(None);
            }
            let total: usize = (0..edges)
                .map(|e| bands.reach(e))
                .map(|(from, to)| to - from + 1)
                .sum();
            if total <= limit {
                break total;
            }
            bands.count /= 2;
        };
        bands.fill(edges, total)?;
        Ok(Some(bands))
    }

    /// Lists each edge in every band it reaches, band by band.
    fn fill(&mut self, edges: usize, total: usize) -> CoreResult<()> {
        let mut starts = vec_for(self.count + 1, BANDS)?;
        starts.resize(self.count + 1, 0);
        for edge in 0..edges {
            let (from, to) = self.reach(edge);
            for band in from..=to {
                if let Some(slot) = starts.get_mut(band + 1) {
                    *slot += 1;
                }
            }
        }
        for band in 0..self.count {
            let before = starts.get(band).copied().unwrap_or(0);
            if let Some(slot) = starts.get_mut(band + 1) {
                *slot += before;
            }
        }
        let mut next = starts.clone();
        let mut listed = vec_for(total, BANDS)?;
        listed.resize(total, 0);
        for edge in 0..edges {
            let (from, to) = self.reach(edge);
            for band in from..=to {
                if let Some(at) = next.get_mut(band) {
                    if let Some(slot) = listed.get_mut(*at) {
                        *slot = edge;
                    }
                    *at += 1;
                }
            }
        }
        self.starts = starts;
        self.edges = listed;
        Ok(())
    }

    /// Returns the range of `edges` listing the band of height `y`, empty outside the ring.
    fn listed(&self, y: f64) -> (usize, usize) {
        if y.is_nan() || y < self.low || y > self.high {
            return (0, 0);
        }
        let band = self.band(y);
        (
            self.starts.get(band).copied().unwrap_or(0),
            self.starts.get(band + 1).copied().unwrap_or(0),
        )
    }

    /// Tells where `p` lies against the area the ring encloses, from its band's edges.
    fn locate(&self, p: Point) -> Location {
        if !self.envelope.holds(p) {
            return Location::Exterior;
        }
        let (from, to) = self.listed(p[1]);
        let mut crossings = 0_usize;
        for &edge in self.edges.get(from..to).unwrap_or(&[]) {
            let (a, b) = (
                closed_at(self.coords, edge),
                closed_at(self.coords, edge + 1),
            );
            if ray_step(p, a, b, &mut crossings) {
                return Location::Boundary;
            }
        }
        parity(crossings)
    }
}

/// A ring located against through its bands, or scanned whole when small or flat.
pub enum RingIndex<'a> {
    /// The ring's edges listed by bands of height.
    Banded(Bands<'a>),
    /// The ring's coordinates, scanned edge by edge, and their box.
    Whole(&'a [Point], Envelope),
}

impl<'a> RingIndex<'a> {
    /// Indexes a ring's coordinates, closed or not.
    ///
    /// # Errors
    ///
    /// Returns the out-of-memory error when the bands cannot be held.
    pub fn of(coords: &'a [Point]) -> CoreResult<Self> {
        let envelope = Envelope::of_points(coords);
        Ok(Bands::build(coords, envelope)?.map_or(Self::Whole(coords, envelope), Self::Banded))
    }

    /// Tells where `p` lies against the area the ring encloses.
    #[must_use]
    pub fn locate(&self, p: Point) -> Location {
        match self {
            Self::Banded(bands) => bands.locate(p),
            Self::Whole(coords, envelope) => locate_in_boxed_ring(p, coords, envelope),
        }
    }

    /// Returns how many edges locating a point at height `y` tests: a bound on its work.
    #[must_use]
    pub fn cost(&self, y: f64) -> usize {
        match self {
            Self::Banded(bands) => {
                let (from, to) = bands.listed(y);
                to - from
            }
            Self::Whole(coords, _) => coords.len(),
        }
    }
}

/// Tells where each point lies against a polygon with holes, as `locate_in_polygon` does one
/// point: on a hole's boundary is on the polygon's, inside a hole is outside the polygon.
///
/// # Errors
///
/// Returns the out-of-memory error when the bands or the locations cannot be held.
pub fn locate_points(
    points: &[Point],
    shell: &[Point],
    holes: &[&[Point]],
) -> CoreResult<Vec<Location>> {
    let outer = RingIndex::of(shell)?;
    let mut inner = vec_for(holes.len(), BANDS)?;
    for hole in holes {
        inner.push(RingIndex::of(hole)?);
    }
    let mut found = vec_for(points.len(), FOUND)?;
    for &p in points {
        let mut at = outer.locate(p);
        if at == Location::Interior {
            for hole in &inner {
                match hole.locate(p) {
                    Location::Interior => at = Location::Exterior,
                    Location::Boundary => at = Location::Boundary,
                    Location::Exterior => continue,
                }
                break;
            }
        }
        found.push(at);
    }
    Ok(found)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geo::rings::locate_in_polygon;

    fn regular(n: u32, radius: f64, centre: Point) -> Vec<Point> {
        (0..n)
            .map(|i| f64::from(i) * std::f64::consts::TAU / f64::from(n))
            .map(|t| [centre[0] + radius * t.cos(), centre[1] + radius * t.sin()])
            .collect()
    }

    #[test]
    fn banded_rings_locate_as_scanned_ones() -> CoreResult<()> {
        let shell = regular(400, 5.0, [0.0, 0.0]);
        let mut comb: Vec<Point> = (0..40)
            .flat_map(|i| {
                let x = f64::from(i) * 0.25;
                [[x, -4.0], [x, 4.0], [x + 0.125, 4.0], [x + 0.125, -4.0]]
            })
            .collect();
        comb.push([10.0, -4.5]);
        let hole = regular(64, 1.0, [0.5, 0.5]);
        let mut points: Vec<Point> = shell.iter().chain(&hole).chain(&comb).copied().collect();
        for i in -60..=60 {
            for j in -60..=60 {
                points.push([f64::from(i) / 10.0, f64::from(j) / 10.0]);
            }
        }
        for ring in [&shell, &comb] {
            let found = locate_points(&points, ring, &[&hole])?;
            assert!(matches!(RingIndex::of(ring)?, RingIndex::Banded(_)));
            for (p, at) in points.iter().zip(found) {
                assert_eq!(at, locate_in_polygon(*p, ring, &[&hole]), "{p:?}");
            }
        }
        Ok(())
    }

    #[test]
    fn points_beyond_a_tiny_rings_box_lie_off_its_boundary() -> CoreResult<()> {
        let triangle = [[1e-300, 1e-300], [2e-300, 0.0], [3e-300, 2e-300]];
        let banded = regular(64, 1e-300, [2e-300, 2e-300]);
        let square = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
        let hole: &[Point] = &[[5e-300, 5e-300], [6e-300, 4e-300], [7e-300, 6e-300]];
        assert!(matches!(RingIndex::of(&banded)?, RingIndex::Banded(_)));
        let left = [[0.0, 0.0], [0.0, 2.05e-300], [-1.0, 1.5e-300]];
        for ring in [&triangle[..], &banded] {
            let found = locate_points(&left, ring, &[])?;
            assert_eq!(found, [Location::Exterior; 3]);
            for p in left {
                assert_eq!(locate_in_polygon(p, ring, &[]), Location::Exterior);
            }
        }
        let inside = [[1e-300, 4.5e-300], [1e-300, 5e-300]];
        assert_eq!(
            locate_points(&inside, &square, &[hole])?,
            [Location::Interior; 2]
        );
        Ok(())
    }

    #[test]
    fn tall_edges_shrink_the_bands_to_fit() -> CoreResult<()> {
        let mut ring: Vec<Point> = (0..100).map(|i| [f64::from(i), 0.0]).collect();
        ring.extend(
            (0..100)
                .rev()
                .map(|i| [f64::from(i), 1e6 + f64::from(i % 2)]),
        );
        let Some(bands) = Bands::build(&ring, Envelope::of_points(&ring))? else {
            return Ok(());
        };
        assert!(bands.edges.len() <= (ring.len()) * MAX_BAND_ENTRIES_PER_EDGE);
        Ok(())
    }
}
