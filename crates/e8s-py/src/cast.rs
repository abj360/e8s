//! cast --- bindings of the cast area: the selection language and the spatial picks, which fill
//! `e8s._core.cast`
//!
//! A source's universe (its spot IDs, cast tables and forms) converts once per Show, Set or Cast
//! while the source lives, and a set's on-field points once per Set, so a selection reads only
//! its own text.
//!
//! Contains:
//!     Universe: the spot IDs, cast tables and forms a selector resolves against
//!     Universe.resolve(): resolves selector text to the picked spot IDs
//!     Universe.validated(): checks listed spot IDs and returns the universe's own
//!     universe_of(): returns the universe of a show, set or cast, converted once per source
//!     selector_program(): parses selector text into its postfix program
//!     normalize_v1_selector(): rewrites stored v1 selector text into v2 grammar, same meaning
//!     is_label_dependent(): reports whether an expression names spots by their labels
//!     placed_points(): returns the IDs and points of a set's on-field placements
//!     near(): picks on-field spots within a radius of a point
//!     _cache_stats(): returns the hits, misses and live entries of the area's caches
//!     add_all(): adds every public function and class of the cast area to a module

use std::collections::HashMap;
use std::panic::AssertUnwindSafe;
use std::sync::{Arc, LazyLock};

use e8s_core::base::CoreError;
use e8s_core::cast::evaluate::select;
use e8s_core::cast::grammar::parse_selector;
use e8s_core::cast::normalize;
use e8s_core::cast::picks;
use e8s_core::cast::reserve::copied;
use e8s_core::cast::universe::{CastTable, NamedIds, SpotRow, Universe};
use e8s_core::geo::alloc::{push, vec_for};
use numpy::PyArray1;
use numpy::PyArrayMethods;
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::{PyFloat, PyInt, PyList, PyString, PyTuple};

use crate::base::host::{run, text_bytes, text_from_bytes};
use crate::cache::{CacheStats, PartCache};
use crate::errors::{guard, to_py_err};

const POINT_COLUMNS: usize = 2;
const TABLE_BYTES: &str = "universe table entries";
const PLACED_SPOTS: &str = "placed spots";
/// The largest integer below which every integer converts to a float exactly: 2**53.
const EXACT_INT_LIMIT: u64 = 1 << 53;

/// Holds a converted universe and the Python string of each ID it numbers.
struct Converted {
    universe: Universe,
    names: Vec<Py<PyString>>,
}

/// Holds a set's on-field placements: their IDs as a tuple and their points.
struct Placed {
    ids: Py<PyTuple>,
    points: Vec<[f64; 2]>,
}

static UNIVERSES: LazyLock<PartCache<Converted>> = LazyLock::new(PartCache::new);
static PLACED: LazyLock<PartCache<Placed>> = LazyLock::new(PartCache::new);

/// Raises a core error, such as running out of memory, as its e8s or Python exception.
fn raised(py: Python<'_>) -> impl Fn(CoreError) -> PyErr + '_ {
    move |err| to_py_err(py, &err)
}

/// Returns an empty vector with room for the items an object says it holds, reserved fallibly.
fn room_for<T>(items: &Bound<'_, PyAny>, what: &str) -> PyResult<Vec<T>> {
    vec_for(items.len().unwrap_or_default(), what).map_err(raised(items.py()))
}

/// Reads a string's text bytes into a buffer reserved for them.
fn owned_bytes(text: &Bound<'_, PyAny>) -> PyResult<Vec<u8>> {
    copied(&text_bytes(text.cast::<PyString>()?)?, TABLE_BYTES).map_err(raised(text.py()))
}

/// Reads every string of an iterable into its own buffer, in order.
fn all_bytes(items: &Bound<'_, PyAny>) -> PyResult<Vec<Vec<u8>>> {
    let mut read = room_for(items, TABLE_BYTES)?;
    for item in items.try_iter()? {
        push(&mut read, owned_bytes(&item?)?, TABLE_BYTES).map_err(raised(items.py()))?;
    }
    Ok(read)
}

/// Reads a mapping of names to ID lists, in its order.
fn named_ids(mapping: &Bound<'_, PyAny>) -> PyResult<NamedIds> {
    let py = mapping.py();
    let mut named = room_for(mapping, TABLE_BYTES)?;
    for pair in mapping.call_method0(intern!(py, "items"))?.try_iter()? {
        let (name, members): (Bound<'_, PyAny>, Bound<'_, PyAny>) = pair?.extract()?;
        let row = (owned_bytes(&name)?, all_bytes(&members)?);
        push(&mut named, row, TABLE_BYTES).map_err(raised(py))?;
    }
    Ok(named)
}

/// Reads a Cast model's groups, spots and named selections.
fn cast_table(cast: &Bound<'_, PyAny>) -> PyResult<CastTable> {
    let py = cast.py();
    let listed = cast.getattr(intern!(py, "spots"))?;
    let mut spots = room_for(&listed, TABLE_BYTES)?;
    for spot in listed.try_iter()? {
        let spot = spot?;
        let row = SpotRow {
            id: owned_bytes(&spot.getattr(intern!(py, "id"))?)?,
            group: owned_bytes(&spot.getattr(intern!(py, "group"))?)?,
            tags: all_bytes(&spot.getattr(intern!(py, "tags"))?)?,
            shape: owned_bytes(
                &spot
                    .getattr(intern!(py, "shape"))?
                    .getattr(intern!(py, "kind"))?,
            )?,
        };
        push(&mut spots, row, TABLE_BYTES).map_err(raised(py))?;
    }
    Ok(CastTable {
        groups: all_bytes(&cast.getattr(intern!(py, "groups"))?)?,
        spots,
        selections: named_ids(&cast.getattr(intern!(py, "selections"))?)?,
    })
}

/// Converts the `(ids, source, cast, forms)` parts `build` returns for a source.
fn convert_universe(source: &Bound<'_, PyAny>, build: &Bound<'_, PyAny>) -> PyResult<Converted> {
    let py = source.py();
    let (ids, label, cast, forms): (
        Bound<'_, PyAny>,
        Bound<'_, PyString>,
        Bound<'_, PyAny>,
        Bound<'_, PyAny>,
    ) = build.call1((source,))?.extract()?;
    let mut names = room_for(&ids, TABLE_BYTES)?;
    let mut keys = room_for(&ids, TABLE_BYTES)?;
    for id in ids.try_iter()? {
        let id = id?;
        push(&mut keys, owned_bytes(&id)?, TABLE_BYTES).map_err(raised(py))?;
        push(
            &mut names,
            id.cast_into::<PyString>()?.unbind(),
            TABLE_BYTES,
        )
        .map_err(raised(py))?;
    }
    let table = if cast.is_none() {
        None
    } else {
        Some(cast_table(&cast)?)
    };
    let forms = if forms.is_none() {
        None
    } else {
        Some(named_ids(&forms)?)
    };
    let source_name = label.to_string_lossy().into_owned();
    let universe = guard(
        "universe_of",
        AssertUnwindSafe(|| Universe::new(source_name, keys, table.as_ref(), forms)),
    )?;
    for number in universe.source_len()..universe.len() {
        let extra = universe.name(number).unwrap_or_default();
        let name = text_from_bytes(py, extra)?.unbind();
        push(&mut names, name, TABLE_BYTES).map_err(raised(py))?;
    }
    Ok(Converted { universe, names })
}

/// Tells whether an object supports weak references, so the part caches can hold it.
fn is_weakly_referable(part: &Bound<'_, PyAny>) -> PyResult<bool> {
    let offset: isize = part
        .get_type()
        .getattr(intern!(part.py(), "__weakrefoffset__"))?
        .extract()?;
    Ok(offset != 0)
}

/// Returns the cached value of a part, or, for a part no weak reference can follow, one
/// converted for this call alone.
fn cached<T: Send + Sync + 'static>(
    cache: &PartCache<T>,
    part: &Bound<'_, PyAny>,
    convert: impl FnOnce(&Bound<'_, PyAny>) -> PyResult<T>,
) -> PyResult<Arc<T>> {
    if is_weakly_referable(part)? {
        return cache.get_or_insert_with(part, convert);
    }
    Ok(Arc::new(convert(part)?))
}

/// Holds the spot IDs, cast tables and forms a selector resolves against, converted once per
/// source.
///
/// >>> from e8s._core.cast import universe_of
/// >>> from e8s.examples import two_set_show
/// >>> parts = lambda cast: (cast.ids(), "cast", cast, None)
/// >>> universe_of(two_set_show().cast, parts).resolve("T1-T4 - (T2 + T3)")
/// ('T1', 'T4')
#[pyclass(name = "Universe", module = "e8s._core.cast", frozen)]
pub struct PyUniverse {
    converted: Arc<Converted>,
}

#[pymethods]
impl PyUniverse {
    /// Resolves selector text to the picked spot IDs, in selection order.
    fn resolve<'py>(
        &self,
        py: Python<'py>,
        expr: &Bound<'py, PyString>,
    ) -> PyResult<Bound<'py, PyTuple>> {
        let bytes = text_bytes(expr)?;
        let universe = &self.converted.universe;
        let picked = run(py, "select", |host| select(host, universe, &bytes))?;
        self.ids(py, &picked)
    }

    /// Checks that every listed ID is in the source and returns the universe's own IDs.
    fn validated<'py>(&self, ids: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyTuple>> {
        let py = ids.py();
        let listed = all_bytes(ids)?;
        let views: Vec<&[u8]> = listed.iter().map(Vec::as_slice).collect();
        let universe = &self.converted.universe;
        let numbers = run(py, "select", |host| universe.check_ids(host, &views))?;
        self.ids(py, &numbers)
    }
}

impl PyUniverse {
    fn ids<'py>(&self, py: Python<'py>, numbers: &[usize]) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(
            py,
            numbers
                .iter()
                .map(|&number| self.converted.names[number].bind(py)),
        )
    }
}

/// Returns the universe of a show, set or cast, converting what `build` returns for it once
/// while the source lives.
///
/// >>> from e8s._core.cast import universe_of
/// >>> from e8s.examples import two_set_show
/// >>> parts = lambda cast: (cast.ids(), "cast", cast, None)
/// >>> universe_of(two_set_show().cast, parts).resolve("all")
/// ('T1', 'T2', 'T3', 'T4')
#[pyfunction]
fn universe_of(source: &Bound<'_, PyAny>, build: &Bound<'_, PyAny>) -> PyResult<PyUniverse> {
    let converted = cached(&UNIVERSES, source, |part| convert_universe(part, build))?;
    Ok(PyUniverse { converted })
}

/// Parses selector text into its postfix program, checking its syntax but not its words.
///
/// Returns each word and operator in postfix order, with its character position.
///
/// >>> from e8s._core.cast import selector_program
/// >>> selector_program("(T1 + T2) & T3")
/// [('T1', 1), ('T2', 6), ('+', 4), ('T3', 12), ('&', 10)]
#[pyfunction]
fn selector_program<'py>(text: &Bound<'py, PyString>) -> PyResult<Bound<'py, PyList>> {
    let py = text.py();
    let bytes = text_bytes(text)?;
    let (expr, tokens, parsed) = run(py, "parse_selector", |host| parse_selector(host, &bytes))?;
    let list = PyList::empty(py);
    for &index in &parsed.program {
        let token = tokens[index];
        let word = text_from_bytes(py, expr.slice(token.start, token.end))?;
        list.append((word, token.start))?;
    }
    Ok(list)
}

/// Rewrites selector text stored before format 2 into v2 grammar with the same meaning.
///
/// Stored text could glue `+`, `&` and a leading `-` to words, and its operators combined left
/// to right at one precedence. Glued operators get spaces, and each level that mixes `&` with
/// `+` or `-` gets the parentheses of that left-to-right reading. Text v2 already reads the
/// same way is returned unchanged; text that never parsed raises SchemaError.
///
/// >>> from e8s._core.cast import normalize_v1_selector
/// >>> normalize_v1_selector("T1+T2&T2"), normalize_v1_selector("T1 + T2-T4")
/// ('(T1 + T2) & T2', 'T1 + T2-T4')
#[pyfunction]
fn normalize_v1_selector<'py>(text: &Bound<'py, PyString>) -> PyResult<Bound<'py, PyString>> {
    let py = text.py();
    let bytes = text_bytes(text)?;
    match run(py, "normalize_v1_selector", |host| {
        normalize::normalize_v1_selector(host, &bytes)
    })? {
        Some(rewritten) => text_from_bytes(py, &rewritten),
        None => Ok(text.clone()),
    }
}

/// Reports whether an expression names spots by label (IDs, ranges or prefixes).
///
/// Such expressions change meaning when spots are relabeled; group, form, tag, shape, sel and
/// `all` words do not.
///
/// >>> from e8s._core.cast import is_label_dependent
/// >>> is_label_dependent("group:trumpets - T3")
/// True
#[pyfunction]
fn is_label_dependent(text: &Bound<'_, PyString>) -> PyResult<bool> {
    let bytes = text_bytes(text)?;
    run(text.py(), "is_label_dependent", |host| {
        normalize::is_label_dependent(host, &bytes)
    })
}

/// Reads a set's on-field placements: their IDs, in placement order, and their points.
fn convert_placed(set_: &Bound<'_, PyAny>) -> PyResult<Placed> {
    let py = set_.py();
    let placements = set_.getattr(intern!(py, "placements"))?;
    let mut ids = room_for(&placements, PLACED_SPOTS)?;
    let mut points = room_for(&placements, PLACED_SPOTS)?;
    for placement in placements.try_iter()? {
        let placement = placement?;
        if !placement.getattr(intern!(py, "on_field"))?.is_truthy()? {
            continue;
        }
        let (x, y): (f64, f64) = placement.getattr(intern!(py, "point"))?.extract()?;
        let entity = placement.getattr(intern!(py, "entity"))?;
        push(&mut ids, entity, PLACED_SPOTS).map_err(raised(py))?;
        push(&mut points, [x, y], PLACED_SPOTS).map_err(raised(py))?;
    }
    Ok(Placed {
        ids: PyTuple::new(py, ids)?.unbind(),
        points,
    })
}

/// Returns the IDs and points of a set's on-field placements, in placement order.
///
/// >>> from e8s._core.cast import placed_points
/// >>> from e8s.examples import two_set_show
/// >>> ids, points = placed_points(two_set_show().set("1"))
/// >>> ids, points.shape
/// (('T1', 'T2', 'T3', 'T4'), (4, 2))
#[pyfunction]
fn placed_points<'py>(
    set_: &Bound<'py, PyAny>,
) -> PyResult<(Bound<'py, PyTuple>, Bound<'py, PyAny>)> {
    let py = set_.py();
    let placed = cached(&PLACED, set_, convert_placed)?;
    let rows = placed.points.len();
    let mut flat = vec_for(rows.saturating_mul(POINT_COLUMNS), PLACED_SPOTS).map_err(raised(py))?;
    for &coordinate in placed.points.iter().flatten() {
        push(&mut flat, coordinate, PLACED_SPOTS).map_err(raised(py))?;
    }
    let array = PyArray1::from_vec(py, flat).reshape([rows, POINT_COLUMNS])?;
    Ok((placed.ids.bind(py).clone(), array.into_any()))
}

/// Reads `point` as math.dist reads it, after a call of math.dist itself has accepted it; None
/// for a point that is neither a tuple nor a list, which math.dist reads anew on every call.
fn plain_center(
    dist: &Bound<'_, PyAny>,
    first: [f64; 2],
    point: &Bound<'_, PyAny>,
) -> PyResult<Option<[f64; 2]>> {
    let is_plain = point.is_instance_of::<PyTuple>() || point.is_instance_of::<PyList>();
    if !is_plain {
        return Ok(None);
    }
    dist.call1(((first[0], first[1]), point))?;
    let (x, y): (f64, f64) = (point.get_item(0)?.extract()?, point.get_item(1)?.extract()?);
    Ok(Some([x, y]))
}

/// Reads a radius that compares with a float as its own value does: an exact float, or an
/// exact int no larger than 2**53, which converts to a float exactly; None for any other.
fn plain_radius(radius: &Bound<'_, PyAny>) -> PyResult<Option<f64>> {
    if radius.is_exact_instance_of::<PyFloat>() {
        return Ok(Some(radius.extract()?));
    }
    if !radius.is_exact_instance_of::<PyInt>() {
        return Ok(None);
    }
    let is_exact = radius
        .extract::<i64>()
        .is_ok_and(|value| value.unsigned_abs() <= EXACT_INT_LIMIT);
    if !is_exact {
        return Ok(None);
    }
    Ok(Some(radius.extract()?))
}

/// Picks on-field spots at most `radius` meters from a point, in placement order, as
/// `math.dist(placement.point, point) <= radius` picks them.
///
/// >>> from e8s._core.cast import near
/// >>> from e8s.examples import two_set_show
/// >>> near(two_set_show().set("1"), (3.0, 5.0), 1.0)
/// ('T2', 'T3')
#[pyfunction]
fn near<'py>(
    set_: &Bound<'py, PyAny>,
    point: &Bound<'py, PyAny>,
    radius: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyTuple>> {
    let py = set_.py();
    let placed = cached(&PLACED, set_, convert_placed)?;
    let Some(&first) = placed.points.first() else {
        return Ok(PyTuple::empty(py));
    };
    let dist = py
        .import(intern!(py, "math"))?
        .getattr(intern!(py, "dist"))?;
    let center = plain_center(&dist, first, point)?;
    let threshold = plain_radius(radius)?;
    let picked = match (center, threshold) {
        (Some(center), Some(threshold)) => guard(
            "near",
            AssertUnwindSafe(|| picks::near(&placed.points, center, threshold)),
        )?,
        _ => picked_one_by_one(&placed.points, &dist, point, center, radius)?,
    };
    let ids = placed.ids.bind(py);
    PyTuple::new(
        py,
        picked
            .iter()
            .map(|&index| ids.get_item(index))
            .collect::<PyResult<Vec<_>>>()?,
    )
}

/// Picks points by Python's own `math.dist` and `<=` where the point or the radius is not a
/// plain float pair or float, so every conversion and comparison runs as it ran in Python.
fn picked_one_by_one(
    points: &[[f64; 2]],
    dist: &Bound<'_, PyAny>,
    point: &Bound<'_, PyAny>,
    center: Option<[f64; 2]>,
    radius: &Bound<'_, PyAny>,
) -> PyResult<Vec<usize>> {
    let py = point.py();
    let mut picked = Vec::new();
    for (index, &[x, y]) in points.iter().enumerate() {
        let gap = match center {
            Some(center) => PyFloat::new(py, picks::distance([x, y], center)).into_any(),
            None => dist.call1(((x, y), point))?,
        };
        if gap.le(radius)? {
            picked.push(index);
        }
    }
    Ok(picked)
}

/// Returns the hits, misses and live entries of the universe and placed-point caches.
#[pyfunction(name = "_cache_stats")]
fn cache_stats() -> HashMap<&'static str, HashMap<&'static str, usize>> {
    let shown = |stats: CacheStats| {
        HashMap::from([
            ("hits", stats.hits),
            ("misses", stats.misses),
            ("entries", stats.entries),
        ])
    };
    HashMap::from([
        ("universe", shown(UNIVERSES.stats())),
        ("placed", shown(PLACED.stats())),
    ])
}

/// Adds every public function and class of the cast area, and the private hook
/// `_cache_stats`, to the `e8s._core.cast` module.
///
/// # Errors
///
/// Returns the error of adding any of them.
pub fn add_all(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyUniverse>()?;
    module.add_function(wrap_pyfunction!(universe_of, module)?)?;
    module.add_function(wrap_pyfunction!(selector_program, module)?)?;
    module.add_function(wrap_pyfunction!(normalize_v1_selector, module)?)?;
    module.add_function(wrap_pyfunction!(is_label_dependent, module)?)?;
    module.add_function(wrap_pyfunction!(placed_points, module)?)?;
    module.add_function(wrap_pyfunction!(near, module)?)?;
    crate::add_hook(module, wrap_pyfunction!(cache_stats, module)?.as_any())
}
