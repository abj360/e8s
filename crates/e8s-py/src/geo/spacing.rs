//! spacing --- binds spacing along curves, area fills, blocks, rings and scatters
//!
//! Points, rings and candidates are read as `np.asarray(obj, dtype=float64)` reads them, with
//! x and y on the last axis; a NaN coordinate raises SchemaError. Points come back as (N, 2)
//! float64 arrays and arc lengths as 1-D ones.
//!
//! Contains:
//!     along_stations(): returns the arc lengths of n spots spaced evenly along a curve
//!     interval_stations(): returns the arc lengths of spots a fixed interval apart
//!     gap_stations(): returns the arc lengths of spots spaced evenly with extra room
//!     block_points(): returns the points of a block, front row first
//!     ring_points(): returns points spaced evenly around a circle
//!     require_lattice_size(): refuses a fill whose lattice would pass MAX_POINTS
//!     fill_points(): returns the lattice points inside an area
//!     nearest_points(): picks the points nearest an anchor
//!     require_sample_bound(): refuses a scatter whose sample bound would pass MAX_POINTS
//!     bridson_samples(): samples an area by Bridson's method from its seeds
//!     farthest_points(): picks well-spread candidates by greedy farthest-point selection
//!     random_points(): picks distinct candidates with a seeded draw
//!     add_all(): adds the functions above and their constants (the fit tolerance, hex row step,
//!         Bridson attempts and the scatter and thinning step caps) to a module

use std::panic::AssertUnwindSafe;

use e8s_core::base::{CoreError, CoreResult, ErrorCode, ErrorKind};
use e8s_core::geo::alloc::{push, vec_for};
use e8s_core::geo::errors::reject_nan;
use e8s_core::geo::lattice::{self, Fill, HEX_ROW_FACTOR, Pattern};
use e8s_core::geo::numeric::Point;
use e8s_core::geo::scatter::{self, BRIDSON_ATTEMPTS, MAX_SCATTER_STEPS};
use e8s_core::geo::select::{self, MAX_THINNING_STEPS};
use e8s_core::geo::spacing::{self, FIT_EPS};
use e8s_core::rng::Pcg64;
use numpy::{PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArrayDyn};
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyInt};

use super::arrays::{pair, points_of, real};
use crate::errors::{guard, to_py_err};

type Bounds = (f64, f64, f64, f64);
const WORD_BYTES: usize = 4;
const RINGS: &str = "area rings";
const SEED_WORDS: &str = "seed words";

fn points_array(py: Python<'_>, points: Vec<Point>) -> PyResult<Bound<'_, PyArray2<f64>>> {
    let rows = points.len();
    PyArray1::from_vec(py, points.into_flattened()).reshape([rows, 2])
}

fn box_of((min_x, min_y, max_x, max_y): Bounds) -> [f64; 4] {
    [min_x, min_y, max_x, max_y]
}

/// Reads points as `np.asarray(obj, dtype=float64)` does, refusing a NaN coordinate.
fn readonly_points<'py>(obj: &Bound<'py, PyAny>) -> PyResult<PyReadonlyArrayDyn<'py, f64>> {
    let array = points_of(obj)?.array.try_readonly()?;
    for &value in array.as_slice()? {
        reject_nan("points", value).map_err(|err| to_py_err(obj.py(), &err))?;
    }
    Ok(array)
}

fn slice_of<'a>(array: &'a PyReadonlyArrayDyn<'_, f64>) -> PyResult<&'a [Point]> {
    Ok(array.as_slice()?.as_chunks::<2>().0)
}

fn core_err<T>(py: Python<'_>, result: CoreResult<T>) -> PyResult<T> {
    result.map_err(|err| to_py_err(py, &err))
}

/// Reads a sequence of rings, each an array-like of points, holding them fallibly.
fn rings_of<'py>(rings: &Bound<'py, PyAny>) -> PyResult<Vec<PyReadonlyArrayDyn<'py, f64>>> {
    let py = rings.py();
    let mut read = Vec::new();
    for ring in rings.try_iter()? {
        core_err(py, push(&mut read, readonly_points(&ring?)?, RINGS))?;
    }
    Ok(read)
}

/// Returns each ring's points as a slice, in a list reserved fallibly.
fn slices_of<'a>(
    py: Python<'_>,
    read: &'a [PyReadonlyArrayDyn<'_, f64>],
) -> PyResult<Vec<&'a [Point]>> {
    let mut slices = core_err(py, vec_for(read.len(), RINGS))?;
    for ring in read {
        slices.push(slice_of(ring)?);
    }
    Ok(slices)
}

/// Returns the 32-bit words of a non-negative int seed, least significant first, as numpy's
/// `SeedSequence` splits it.
fn seed_words(seed: &Bound<'_, PyInt>) -> PyResult<Vec<u32>> {
    let py = seed.py();
    let bits: usize = seed.call_method0(intern!(py, "bit_length"))?.extract()?;
    if seed.lt(0)? {
        let err = CoreError::new(
            ErrorKind::Schema,
            ErrorCode::Schema,
            "seed must be a non-negative integer",
            "pass an int such as 0 or 42",
        );
        return Err(to_py_err(py, &err));
    }
    let size = bits.div_ceil(8).max(1).next_multiple_of(WORD_BYTES);
    let bytes = seed
        .call_method1(intern!(py, "to_bytes"), (size, intern!(py, "little")))?
        .cast_into::<PyBytes>()?;
    let chunks = bytes.as_bytes().as_chunks::<WORD_BYTES>().0;
    let mut words = core_err(py, vec_for(chunks.len(), SEED_WORDS))?;
    words.extend(chunks.iter().map(|word| u32::from_le_bytes(*word)));
    Ok(words)
}

fn generator(seed: &Bound<'_, PyInt>) -> PyResult<Pcg64> {
    let words = seed_words(seed)?;
    Ok(match seed.extract::<u64>() {
        Ok(small) => Pcg64::from_seed(small),
        Err(_) => Pcg64::from_seed_words(&words),
    })
}

/// Returns the arc lengths of `n` spots spaced evenly from `start` to `end` on a curve of
/// `length`; `end` defaults to the length, or one loop past `start` on a closed curve, whose
/// arc lengths wrap onto its loop.
///
/// >>> from e8s._core.geo import along_stations
/// >>> along_stations(4.0, True, 4, 1.0, None, True).tolist()
/// [1.0, 2.0, 3.0, 0.0]
#[pyfunction]
#[pyo3(signature = (length, closed, n, start, end, endpoints))]
fn along_stations<'py>(
    py: Python<'py>,
    length: f64,
    closed: bool,
    n: usize,
    start: &Bound<'py, PyAny>,
    end: Option<&Bound<'py, PyAny>>,
    endpoints: bool,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let start = real(start, "start")?;
    let end = end.map(|end| real(end, "end")).transpose()?;
    let stations = guard("along_stations", || {
        spacing::along_stations(length, closed, n, start, end, endpoints)
    })?;
    Ok(PyArray1::from_vec(py, stations))
}

/// Returns the arc lengths of `count` spots `interval` apart from `start` on a curve of
/// `length`, shifted by `share` of the room they leave.
///
/// >>> from e8s._core.geo import interval_stations
/// >>> interval_stations(10.0, 4.0, 0.0, 2, 0.5).tolist()
/// [3.0, 7.0]
#[pyfunction]
fn interval_stations(
    py: Python<'_>,
    length: f64,
    interval: f64,
    start: f64,
    count: usize,
    share: f64,
) -> PyResult<Bound<'_, PyArray1<f64>>> {
    let stations = guard("interval_stations", || {
        spacing::interval_stations(length, interval, start, count, share)
    })?;
    Ok(PyArray1::from_vec(py, stations))
}

/// Returns the arc lengths of spots spaced evenly on a curve of `length` with `extra[i]` meters
/// after spot i; a closed curve takes one more step, back to its first spot.
///
/// >>> import numpy as np
/// >>> from e8s._core.geo import gap_stations
/// >>> gap_stations(10.0, False, np.array([2.0, 0.0])).tolist()
/// [0.0, 6.0, 10.0]
#[pyfunction]
fn gap_stations<'py>(
    py: Python<'py>,
    length: f64,
    closed: bool,
    extra: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let extra = extra.as_slice()?;
    let stations = guard("gap_stations", || {
        spacing::gap_stations(length, closed, extra)
    })?;
    Ok(PyArray1::from_vec(py, stations))
}

/// Returns the points of a `rows` x `cols` block `interval` apart about `origin`, front row
/// first, its frame turned to `facing`; the shares place `origin` across its depth and width.
///
/// >>> from e8s._core.geo import block_points
/// >>> block_points((0, 0), 1, 2, 1.0, 0.0, 0.0, 0.0).tolist()
/// [[0.0, 0.0], [1.0, 0.0]]
#[pyfunction]
#[pyo3(signature = (origin, rows, cols, interval, facing, depth_share, width_share))]
fn block_points<'py>(
    origin: &Bound<'py, PyAny>,
    rows: usize,
    cols: usize,
    interval: f64,
    facing: f64,
    depth_share: f64,
    width_share: f64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let at = pair(origin, "origin")?;
    let points = guard("block_points", || {
        spacing::block_points(
            at,
            (rows, cols),
            interval,
            facing,
            (depth_share, width_share),
        )
    })?;
    points_array(origin.py(), points)
}

/// Returns `count` points spaced evenly around the circle of `radius` about `center`,
/// counter-clockwise from `start_deg`.
///
/// >>> from e8s._core.geo import ring_points
/// >>> ring_points((0, 0), 1.0, 2, 0.0).round(9).tolist()
/// [[1.0, 0.0], [-1.0, 0.0]]
#[pyfunction]
fn ring_points<'py>(
    center: &Bound<'py, PyAny>,
    radius: &Bound<'py, PyAny>,
    count: usize,
    start_deg: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let at = pair(center, "center")?;
    let (radius, start_deg) = (real(radius, "radius")?, real(start_deg, "start_deg")?);
    let points = guard("ring_points", || {
        spacing::ring_points(at, radius, count, start_deg)
    })?;
    points_array(center.py(), points)
}

/// Refuses a fill whose lattice over `bounds`, measured from the anchor, would hold more than
/// MAX_POINTS points or a count that is not finite, with SpacingError.
///
/// >>> from e8s._core.geo import require_lattice_size
/// >>> require_lattice_size((-1.0, -1.0, 1.0, 1.0), 1.0, "grid")
#[pyfunction]
fn require_lattice_size(bounds: Bounds, interval: f64, pattern: &str) -> PyResult<()> {
    guard("require_lattice_size", || {
        lattice::require_lattice_size(box_of(bounds), interval, Pattern::named(pattern))
    })
}

/// Returns the lattice points `interval` apart, one on `origin`, that lie inside `rings` (an
/// area's rings in its own frame, `bounds` its box), turned back by `angle_deg` about
/// `origin`; past `limit` spots raises SpacingError TOO_MANY_SPOTS at once.
///
/// >>> import numpy as np
/// >>> from e8s._core.geo import fill_points
/// >>> ring = np.array([(-0.5, -0.5), (2.5, -0.5), (2.5, 2.5), (-0.5, 2.5), (-0.5, -0.5)])
/// >>> len(fill_points([ring], (-0.5, -0.5, 2.5, 2.5), (0, 0), 1.0, "grid", 0.0, None))
/// 9
#[pyfunction]
#[pyo3(signature = (rings, bounds, origin, interval, pattern, angle_deg, limit))]
fn fill_points<'py>(
    rings: &Bound<'py, PyAny>,
    bounds: Bounds,
    origin: &Bound<'py, PyAny>,
    interval: f64,
    pattern: &str,
    angle_deg: f64,
    limit: Option<usize>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let read = rings_of(rings)?;
    let slices = slices_of(rings.py(), &read)?;
    let fill = Fill {
        bounds: box_of(bounds),
        origin: pair(origin, "anchor")?,
        interval,
        pattern: Pattern::named(pattern),
        angle_deg,
        limit,
    };
    let points = guard(
        "fill_points",
        AssertUnwindSafe(|| lattice::fill_points(&slices, &fill)),
    )?;
    points_array(rings.py(), points)
}

/// Picks the `n` points nearest `anchor`, ties by y, then x, then order, in their own order.
///
/// >>> from e8s._core.geo import nearest_points
/// >>> nearest_points([(5, 0), (1, 0), (2, 0)], (0, 0), 2).tolist()
/// [[1.0, 0.0], [2.0, 0.0]]
#[pyfunction]
fn nearest_points<'py>(
    points: &Bound<'py, PyAny>,
    anchor: &Bound<'py, PyAny>,
    n: usize,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let read = readonly_points(points)?;
    let (slice, at) = (slice_of(&read)?, pair(anchor, "anchor")?);
    let picked = guard("nearest_points", || select::nearest_points(slice, at, n))?;
    points_array(points.py(), picked)
}

/// Refuses a scatter whose Poisson-disk sample bound over `bounds` passes MAX_POINTS or is not
/// finite, with SpacingError.
///
/// >>> from e8s._core.geo import require_sample_bound
/// >>> require_sample_bound((0.0, 0.0, 10.0, 10.0), 1.0)
#[pyfunction]
fn require_sample_bound(bounds: Bounds, min_gap: f64) -> PyResult<()> {
    guard("require_sample_bound", || {
        scatter::require_sample_bound(box_of(bounds), min_gap)
    })
}

/// Samples the area of `rings` (every shell and hole), whose box is `bounds`, by Bridson's
/// method from `seeds`, every pair at least `min_gap` apart, with the generator of `seed`.
///
/// >>> import numpy as np
/// >>> from e8s._core.geo import bridson_samples
/// >>> ring = np.array([(0, 0), (4, 0), (4, 4), (0, 4), (0, 0)], dtype=float)
/// >>> len(bridson_samples([ring], (0.0, 0.0, 4.0, 4.0), [(2, 2)], 1.0, 3)) > 4
/// True
#[pyfunction]
fn bridson_samples<'py>(
    rings: &Bound<'py, PyAny>,
    bounds: Bounds,
    seeds: &Bound<'py, PyAny>,
    min_gap: f64,
    seed: &Bound<'py, PyInt>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let read = rings_of(rings)?;
    let slices = slices_of(rings.py(), &read)?;
    let starts = readonly_points(seeds)?;
    let starts = slice_of(&starts)?;
    let mut rng = generator(seed)?;
    let samples = guard(
        "bridson_samples",
        AssertUnwindSafe(|| scatter::bridson(&slices, box_of(bounds), starts, min_gap, &mut rng)),
    )?;
    points_array(rings.py(), samples)
}

/// Picks `n` candidates by greedy farthest-point selection, in candidate order.
///
/// >>> from e8s._core.geo import farthest_points
/// >>> farthest_points([(0, 0), (1, 0), (9, 0)], 2).tolist()
/// [[0.0, 0.0], [9.0, 0.0]]
#[pyfunction]
fn farthest_points<'py>(
    candidates: &Bound<'py, PyAny>,
    n: usize,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let read = readonly_points(candidates)?;
    let slice = slice_of(&read)?;
    let picked = guard("farthest_points", || select::farthest_points(slice, n))?;
    points_array(candidates.py(), picked)
}

/// Picks `n` distinct candidates with the generator of `seed`, in candidate order.
///
/// >>> from e8s._core.geo import random_points
/// >>> len(random_points([(0, 0), (1, 0), (9, 0)], 2, 1))
/// 2
#[pyfunction]
fn random_points<'py>(
    candidates: &Bound<'py, PyAny>,
    n: usize,
    seed: &Bound<'py, PyInt>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let read = readonly_points(candidates)?;
    let slice = slice_of(&read)?;
    let mut rng = generator(seed)?;
    let picked = guard(
        "random_points",
        AssertUnwindSafe(|| select::random_points(slice, n, &mut rng)),
    )?;
    points_array(candidates.py(), picked)
}

/// Adds the spacing functions and their constants to a module.
///
/// # Errors
///
/// Returns the error of adding any of them.
pub fn add_all(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(along_stations, module)?)?;
    module.add_function(wrap_pyfunction!(interval_stations, module)?)?;
    module.add_function(wrap_pyfunction!(gap_stations, module)?)?;
    module.add_function(wrap_pyfunction!(block_points, module)?)?;
    module.add_function(wrap_pyfunction!(ring_points, module)?)?;
    module.add_function(wrap_pyfunction!(require_lattice_size, module)?)?;
    module.add_function(wrap_pyfunction!(fill_points, module)?)?;
    module.add_function(wrap_pyfunction!(nearest_points, module)?)?;
    module.add_function(wrap_pyfunction!(require_sample_bound, module)?)?;
    module.add_function(wrap_pyfunction!(bridson_samples, module)?)?;
    module.add_function(wrap_pyfunction!(farthest_points, module)?)?;
    module.add_function(wrap_pyfunction!(random_points, module)?)?;
    module.add("FIT_EPS", FIT_EPS)?;
    module.add("HEX_ROW_FACTOR", HEX_ROW_FACTOR)?;
    module.add("BRIDSON_ATTEMPTS", BRIDSON_ATTEMPTS)?;
    module.add("MAX_SCATTER_STEPS", MAX_SCATTER_STEPS)?;
    module.add("MAX_THINNING_STEPS", MAX_THINNING_STEPS)
}
