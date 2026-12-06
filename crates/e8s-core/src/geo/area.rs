//! area --- locates points against an area of many rings by the parity of their ray crossings
//!
//! A point lies on the area's boundary when it lies on any ring, and inside when it lies inside
//! an odd number of rings: the parity of ray crossings over every ring of every polygon. For a
//! valid area that is the usual answer, inside a shell and outside its holes, and it is GEOS's.
//! For an invalid area it is not always GEOS's: a prepared GEOS geometry answers its first
//! query with union semantics and later ones, once its index is built, with crossing parity, so
//! where two parts overlap or nest GEOS's answer depends on the query's order, and this one
//! never does: a point inside two overlapping parts, or a part and a part nested in it, is
//! outside. Each ring is indexed by height. An area of many rings also lists each ring in the
//! bands of height its box reaches, so a point is tested against the rings of its own band
//! only.
//!
//! Contains:
//!     MIN_BANDED_RINGS: the ring count from which an area lists its rings by band
//!     AreaIndex: the rings of an area, each with its box and its index by height
//!     AreaIndex::of(): indexes the rings of an area
//!     AreaIndex::locate(): tells where a point lies against the area
//!     LocateWork: the rings and edges point location has tested
//!     AreaIndex::locate_counting(): locates a point and counts the rings and edges it tests

use crate::base::CoreResult;

use super::alloc::{push, vec_for};
use super::locate::{MAX_BAND_ENTRIES_PER_EDGE, RingIndex};
use super::numeric::Point;
use super::rings::{Envelope, Location};

/// The ring count from which an area lists its rings by band; fewer are scanned in turn.
pub const MIN_BANDED_RINGS: usize = 16;
const RINGS: &str = "area rings";
const BANDS: &str = "area ring bands";

/// The rings listed by the bands of height their boxes reach.
struct RingBands {
    low: f64,
    high: f64,
    scale: f64,
    count: usize,
    starts: Vec<usize>,
    members: Vec<usize>,
}

impl RingBands {
    fn band(&self, y: f64) -> usize {
        let at = ((y - self.low) * self.scale).floor();
        if at.is_nan() || at <= 0.0 {
            return 0;
        }
        let last = self.count - 1;
        if at >= last as f64 { last } else { at as usize }
    }

    fn reach(&self, envelope: &Envelope) -> (usize, usize) {
        (self.band(envelope.min_y), self.band(envelope.max_y))
    }

    /// Lists rings by band, or returns None when they are too few or too flat to gain.
    fn build(envelopes: &[Envelope]) -> CoreResult<Option<Self>> {
        if envelopes.len() < MIN_BANDED_RINGS {
            return Ok(None);
        }
        let whole = envelopes
            .iter()
            .fold(Envelope::EMPTY, |all, env| all.union(*env));
        let mut bands = Self {
            low: whole.min_y,
            high: whole.max_y,
            scale: 0.0,
            count: envelopes.len(),
            starts: Vec::new(),
            members: Vec::new(),
        };
        let limit = envelopes.len().saturating_mul(MAX_BAND_ENTRIES_PER_EDGE);
        let total = loop {
            if bands.count < 2 {
                return Ok(None);
            }
            bands.scale = bands.count as f64 / (bands.high - bands.low);
            if !(bands.scale.is_finite() && bands.scale > 0.0) {
                return Ok(None);
            }
            let total: usize = envelopes
                .iter()
                .map(|env| bands.reach(env))
                .map(|(from, to)| to - from + 1)
                .sum();
            if total <= limit {
                break total;
            }
            bands.count /= 2;
        };
        let mut starts = vec_for(bands.count + 1, BANDS)?;
        starts.resize(bands.count + 1, 0);
        for env in envelopes {
            let (from, to) = bands.reach(env);
            for slot in starts.get_mut(from + 1..=to + 1).unwrap_or(&mut []) {
                *slot += 1;
            }
        }
        for band in 1..starts.len() {
            let before = starts.get(band - 1).copied().unwrap_or(0);
            if let Some(slot) = starts.get_mut(band) {
                *slot += before;
            }
        }
        let mut next = vec_for(starts.len(), BANDS)?;
        next.extend_from_slice(&starts);
        let mut members = vec_for(total, BANDS)?;
        members.resize(total, 0);
        for (ring, env) in envelopes.iter().enumerate() {
            let (from, to) = bands.reach(env);
            for at in next.get_mut(from..=to).unwrap_or(&mut []) {
                if let Some(slot) = members.get_mut(*at) {
                    *slot = ring;
                }
                *at += 1;
            }
        }
        bands.starts = starts;
        bands.members = members;
        Ok(Some(bands))
    }

    /// Returns the rings whose boxes may reach height `y`.
    fn at(&self, y: f64) -> &[usize] {
        if y.is_nan() || y < self.low || y > self.high {
            return &[];
        }
        let band = self.band(y);
        let from = self.starts.get(band).copied().unwrap_or(0);
        let to = self.starts.get(band + 1).copied().unwrap_or(0);
        self.members.get(from..to).unwrap_or(&[])
    }
}

/// The work point location has done: the rings whose boxes it tested, and the edges it tested
/// in rings scanned whole and in rings indexed by bands of height.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LocateWork {
    /// Rings whose box was tested against a point.
    pub rings: u64,
    /// Edges tested in rings scanned whole, read in order from the ring's coordinates.
    pub scanned_edges: u64,
    /// Edges tested in rings indexed by bands, each read through the band's edge list.
    pub banded_edges: u64,
}

/// The rings of an area, each with its box and its index by height.
pub struct AreaIndex<'a> {
    rings: Vec<(Envelope, RingIndex<'a>)>,
    bands: Option<RingBands>,
}

impl<'a> AreaIndex<'a> {
    /// Indexes the rings of an area: every shell and hole of every polygon, in any order.
    ///
    /// # Errors
    ///
    /// Returns the out-of-memory error when the ring indexes cannot be held.
    pub fn of(rings: &[&'a [Point]]) -> CoreResult<Self> {
        let mut indexed = vec_for(rings.len(), RINGS)?;
        let mut envelopes = vec_for(rings.len(), RINGS)?;
        for ring in rings {
            let envelope = ring.iter().fold(Envelope::EMPTY, |env, &p| env.with(p));
            push(&mut indexed, (envelope, RingIndex::of(ring)?), RINGS)?;
            envelopes.push(envelope);
        }
        let bands = RingBands::build(&envelopes)?;
        Ok(Self {
            rings: indexed,
            bands,
        })
    }

    fn ring_location(&self, ring: usize, p: Point, work: &mut LocateWork) -> Location {
        work.rings += 1;
        match self.rings.get(ring) {
            Some((env, index)) if p[1] >= env.min_y && p[1] <= env.max_y && p[0] <= env.max_x => {
                let cost = index.cost(p[1]) as u64;
                if matches!(index, RingIndex::Banded(_)) {
                    work.banded_edges += cost;
                } else {
                    work.scanned_edges += cost;
                }
                index.locate(p)
            }
            _ => Location::Exterior,
        }
    }

    /// Tells where `p` lies against the area: on it when on any ring, inside when inside an
    /// odd number of rings, else outside.
    #[must_use]
    pub fn locate(&self, p: Point) -> Location {
        self.locate_counting(p, &mut LocateWork::default())
    }

    /// Locates `p` as `locate` does, adding to `work` the rings whose boxes it tests and the
    /// edges it tests: counts of operations, the same on every platform.
    pub fn locate_counting(&self, p: Point, work: &mut LocateWork) -> Location {
        let mut inside = false;
        let mut step = |at: Location| match at {
            Location::Boundary => true,
            Location::Interior => {
                inside = !inside;
                false
            }
            Location::Exterior => false,
        };
        let on_boundary = match &self.bands {
            Some(bands) => bands
                .at(p[1])
                .iter()
                .any(|&ring| step(self.ring_location(ring, p, work))),
            None => (0..self.rings.len()).any(|ring| step(self.ring_location(ring, p, work))),
        };
        if on_boundary {
            Location::Boundary
        } else if inside {
            Location::Interior
        } else {
            Location::Exterior
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SHELL: [Point; 5] = [
        [0.0, 0.0],
        [10.0, 0.0],
        [10.0, 10.0],
        [0.0, 10.0],
        [0.0, 0.0],
    ];
    const HOLE: [Point; 5] = [[3.0, 3.0], [7.0, 3.0], [7.0, 7.0], [3.0, 7.0], [3.0, 3.0]];
    const FAR: [Point; 4] = [[20.0, 0.0], [24.0, 0.0], [24.0, 4.0], [20.0, 0.0]];

    fn square(x: f64, y: f64) -> Vec<Point> {
        vec![
            [x, y],
            [x + 1.0, y],
            [x + 1.0, y + 1.0],
            [x, y + 1.0],
            [x, y],
        ]
    }

    #[test]
    fn holes_and_parts_locate_by_crossing_parity() -> CoreResult<()> {
        let area = AreaIndex::of(&[&SHELL, &HOLE, &FAR])?;
        assert_eq!(area.locate([1.0, 1.0]), Location::Interior);
        assert_eq!(area.locate([5.0, 5.0]), Location::Exterior);
        assert_eq!(area.locate([3.0, 5.0]), Location::Boundary);
        assert_eq!(area.locate([23.0, 1.0]), Location::Interior);
        assert_eq!(area.locate([15.0, 1.0]), Location::Exterior);
        Ok(())
    }

    #[test]
    fn overlapping_shells_cancel_as_geos_counts_them() -> CoreResult<()> {
        let area = AreaIndex::of(&[&SHELL, &SHELL])?;
        assert_eq!(area.locate([1.0, 1.0]), Location::Exterior);
        let none = AreaIndex::of(&[])?;
        assert_eq!(none.locate([1.0, 1.0]), Location::Exterior);
        Ok(())
    }

    #[test]
    fn banded_areas_locate_as_scanned_ones() -> CoreResult<()> {
        let squares: Vec<Vec<Point>> = (0..40)
            .map(|i| square(f64::from(i % 7) * 2.0, f64::from(i / 7) * 2.0))
            .collect();
        let rings: Vec<&[Point]> = squares.iter().map(Vec::as_slice).collect();
        let banded = AreaIndex::of(&rings)?;
        assert!(banded.bands.is_some());
        let scanned = AreaIndex {
            bands: None,
            ..AreaIndex::of(&rings)?
        };
        for i in 0..300 {
            let p = [f64::from(i % 30) * 0.5, f64::from(i / 30) * 1.25];
            assert_eq!(banded.locate(p), scanned.locate(p));
        }
        Ok(())
    }
}
