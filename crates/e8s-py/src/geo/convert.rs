//! convert --- reads a curve model's fields into a core curve, cached per model instance
//!
//! Contains:
//!     KNOWN_KINDS: lists the curve classes the core evaluates
//!     curve_of(): returns the core curve of a curve model, converting it on a cache miss
//!     items_of(): reads a sequence into a vector reserved fallibly for its length

use std::collections::HashSet;
use std::sync::{Arc, LazyLock};

use e8s_core::base::{CoreError, ErrorCode, ErrorKind};
use e8s_core::geo::alloc::{extend, push, vec_for};
use e8s_core::geo::curve::Curve;
use e8s_core::geo::errors::require_depth;
use e8s_core::geo::native::SvgPiece;
use e8s_core::geo::numeric::Point;
use pyo3::exceptions::PyTypeError;
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::PyString;

use crate::cache::PartCache;
use crate::errors::{guard, to_py_err};

/// Lists the curve classes the core evaluates, in the order the hint names them.
pub const KNOWN_KINDS: &str = "Segment, Polyline, ArcCurve, CircleCurve, EllipseCurve, \
     SplineCurve, BezierCurve, SvgCurve, SpiralCurve, CompositeCurve, TrimmedCurve";
const AFFINE_ROWS: usize = 2;
const PARTS_WHAT: &str = "curve parts";
const POINTS_WHAT: &str = "curve points";
const PIECES_WHAT: &str = "SVG pieces";
const ROWS_WHAT: &str = "transform rows";

static CURVES: LazyLock<PartCache<Curve>> = LazyLock::new(PartCache::new);

/// Returns the core curve of a curve model, converting it, and its parts, on a cache miss.
///
/// A join or trim missing from the cache is converted without recursion: its uncached joins
/// and trims are listed by an iterative post-order walk and converted innermost first, so each
/// finds its parts cached and the stack holds one conversion at a time, however deep the
/// nesting and however its parts are shared.
///
/// # Errors
///
/// Returns a GeometryError for a model of no known kind or nested past `MAX_CURVE_DEPTH`, a
/// SchemaError for a NaN field, or the error of reading a field or of the core's conversion.
pub fn curve_of(curve: &Bound<'_, PyAny>) -> PyResult<Arc<Curve>> {
    CURVES.get_or_insert_with(curve, |curve| {
        for nested in nested_innermost_first(curve)? {
            CURVES.get_or_insert_with(&nested, convert)?;
        }
        convert(curve)
    })
}

/// Returns the parts of a join, or the base of a trim, or None for a curve of no parts.
fn nested_parts<'py>(curve: &Bound<'py, PyAny>) -> PyResult<Option<Vec<Bound<'py, PyAny>>>> {
    let kind = curve
        .getattr(intern!(curve.py(), "kind"))
        .ok()
        .and_then(|kind| kind.cast_into::<PyString>().ok());
    let Some(kind) = kind else {
        return Ok(None);
    };
    match kind.to_str()? {
        "composite" => Ok(Some(items_of(&curve.getattr("parts")?, PARTS_WHAT, Ok)?)),
        "trimmed" => Ok(Some(vec![curve.getattr("base")?])),
        _ => Ok(None),
    }
}

/// Lists the uncached joins and trims nested inside `curve`, each once, every one after all the
/// joins and trims inside it: an iterative post-order walk.
///
/// A node is pushed once to expand and once more to be listed after its parts, so a part
/// shared by several joins is listed before the first of them. The walk stops at parts already
/// cached. It refuses a nesting past `MAX_CURVE_DEPTH` as soon as a path reaches it: a path is
/// never longer than the nesting, and the core refuses the longest path exactly when it builds
/// each join or trim.
fn nested_innermost_first<'py>(curve: &Bound<'py, PyAny>) -> PyResult<Vec<Bound<'py, PyAny>>> {
    let py = curve.py();
    let refused = |err: CoreError| to_py_err(py, &err);
    let mut listed = HashSet::new();
    let mut found = Vec::new();
    let mut pending: Vec<(Bound<'py, PyAny>, u32, bool)> = Vec::new();
    let outer = nested_parts(curve)?.unwrap_or_default();
    extend(
        &mut pending,
        outer.into_iter().map(|part| (part, 1, false)),
        PARTS_WHAT,
    )
    .map_err(refused)?;
    while let Some((part, level, is_expanded)) = pending.pop() {
        let key = part.as_ptr().addr();
        if is_expanded {
            listed
                .try_reserve(1)
                .map_err(|err| refused(CoreError::out_of_memory(format!("{PARTS_WHAT}: {err}"))))?;
            if listed.insert(key) {
                push(&mut found, part, PARTS_WHAT).map_err(refused)?;
            }
            continue;
        }
        if listed.contains(&key) || CURVES.peek(&part).is_some() {
            continue;
        }
        let Some(inner) = nested_parts(&part)? else {
            continue;
        };
        let next = level.saturating_add(1);
        require_depth(next).map_err(|err| to_py_err(curve.py(), &err))?;
        push(&mut pending, (part, level, true), PARTS_WHAT).map_err(refused)?;
        let inner = inner.into_iter().map(|inner| (inner, next, false));
        extend(&mut pending, inner, PARTS_WHAT).map_err(refused)?;
    }
    Ok(found)
}

fn point(curve: &Bound<'_, PyAny>, field: &str) -> PyResult<Point> {
    let (x, y): (f64, f64) = curve.getattr(field)?.extract()?;
    Ok([x, y])
}

/// Reads every item of a sequence into a vector reserved fallibly for the sequence's length, so
/// a sequence too long to copy raises MemoryError instead of aborting; one without a length
/// grows fallibly as it is read. Text is refused with TypeError, as pyo3's list extraction
/// refuses it, so a string is never read as a list of characters.
pub(super) fn items_of<'py, T>(
    sequence: &Bound<'py, PyAny>,
    what: &str,
    mut read: impl FnMut(Bound<'py, PyAny>) -> PyResult<T>,
) -> PyResult<Vec<T>> {
    let py = sequence.py();
    if sequence.is_instance_of::<PyString>() {
        return Err(PyTypeError::new_err(format!(
            "{what} must be a sequence, not a str"
        )));
    }
    let refused = |err: CoreError| to_py_err(py, &err);
    let room = sequence.len().unwrap_or_default();
    let mut items = vec_for(room, what).map_err(refused)?;
    for item in sequence.try_iter()? {
        push(&mut items, read(item?)?, what).map_err(refused)?;
    }
    Ok(items)
}

fn points(curve: &Bound<'_, PyAny>, field: &str) -> PyResult<Vec<Point>> {
    items_of(&curve.getattr(field)?, POINTS_WHAT, |item| {
        let (x, y): (f64, f64) = item.extract()?;
        Ok([x, y])
    })
}

fn number(curve: &Bound<'_, PyAny>, field: &str) -> PyResult<f64> {
    curve.getattr(field)?.extract()
}

fn flag(curve: &Bound<'_, PyAny>, field: &str) -> PyResult<bool> {
    curve.getattr(field)?.is_truthy()
}

/// Describes a model whose kind the core does not evaluate, as `substring` does.
fn unknown_kind(curve: &Bound<'_, PyAny>, kind: Option<&str>) -> PyErr {
    let type_name = curve
        .get_type()
        .name()
        .map_or_else(|_| "curve".to_owned(), |name| name.to_string());
    let mut err = CoreError::new(
        ErrorKind::Geometry,
        ErrorCode::Geometry,
        format!("{type_name} is not a known curve kind"),
        format!("use one of {KNOWN_KINDS}"),
    );
    if let Some(kind) = kind {
        err = err.with_context("kind", kind.to_owned());
    }
    to_py_err(curve.py(), &err)
}

/// Converts one model whose nested joins and trims are already cached.
fn convert(curve: &Bound<'_, PyAny>) -> PyResult<Curve> {
    let kind = curve
        .getattr(intern!(curve.py(), "kind"))
        .ok()
        .and_then(|kind| kind.cast_into::<PyString>().ok());
    let Some(kind) = kind else {
        return Err(unknown_kind(curve, None));
    };
    match kind.to_str()? {
        "composite" => convert_composite(curve),
        "trimmed" => convert_trimmed(curve),
        other => convert_part_free(curve, other),
    }
}

#[inline(never)]
fn convert_composite(curve: &Bound<'_, PyAny>) -> PyResult<Curve> {
    let parts = items_of(&curve.getattr("parts")?, PARTS_WHAT, |part| curve_of(&part))?;
    let closed = flag(curve, "closed")?;
    guard("curve_of", move || Curve::composite(parts, closed))
}

#[inline(never)]
fn convert_trimmed(curve: &Bound<'_, PyAny>) -> PyResult<Curve> {
    let base = curve_of(&curve.getattr("base")?)?;
    let (s0, s1) = (number(curve, "s0")?, number(curve, "s1")?);
    guard("curve_of", move || Curve::trimmed(base, s0, s1))
}

/// Converts a curve kind that holds no other curve, kept out of line so its locals never sit
/// on the stack of a chain's conversion.
#[inline(never)]
fn convert_part_free(curve: &Bound<'_, PyAny>, kind: &str) -> PyResult<Curve> {
    match kind {
        "segment" => {
            let (a, b) = (point(curve, "a")?, point(curve, "b")?);
            guard("curve_of", || Curve::segment(a, b))
        }
        "polyline" => {
            let (vertices, closed) = (points(curve, "points")?, flag(curve, "closed")?);
            guard("curve_of", || Curve::polyline(&vertices, closed))
        }
        "arc" => {
            let center = point(curve, "center")?;
            let (radius, start) = (number(curve, "radius")?, number(curve, "start_deg")?);
            let sweep = number(curve, "sweep_deg")?;
            guard("curve_of", || Curve::arc(center, radius, start, sweep))
        }
        "circle" => {
            let center = point(curve, "center")?;
            let (radius, start) = (number(curve, "radius")?, number(curve, "start_deg")?);
            let ccw = flag(curve, "ccw")?;
            guard("curve_of", || Curve::circle(center, radius, start, ccw))
        }
        "ellipse" => {
            let center = point(curve, "center")?;
            let (rx, ry) = (number(curve, "rx")?, number(curve, "ry")?);
            let rotation = number(curve, "rotation_deg")?;
            guard("curve_of", || Curve::ellipse(center, rx, ry, rotation))
        }
        "spline" => {
            let (through, alpha) = (points(curve, "points")?, number(curve, "alpha")?);
            let closed = flag(curve, "closed")?;
            guard("curve_of", || Curve::spline(&through, alpha, closed))
        }
        "bezier" => {
            let control = points(curve, "control")?;
            guard("curve_of", || Curve::bezier(&control))
        }
        "svg" => convert_svg(curve),
        "spiral" => {
            let center = point(curve, "center")?;
            let (r0, r1) = (number(curve, "r0")?, number(curve, "r1")?);
            let (turns, start) = (number(curve, "turns")?, number(curve, "start_deg")?);
            guard("curve_of", || Curve::spiral(center, r0, r1, turns, start))
        }
        other => Err(unknown_kind(curve, Some(other))),
    }
}

#[inline(never)]
fn convert_svg(curve: &Bound<'_, PyAny>) -> PyResult<Curve> {
    let subpath = curve.getattr("_subpath")?;
    let pieces = items_of(&subpath.getattr("pieces")?, PIECES_WHAT, |piece| {
        svg_piece(&piece)
    })?;
    let rows = items_of(&curve.getattr("transform")?, ROWS_WHAT, |row| {
        row.extract::<(f64, f64, f64)>()
    })?;
    let mut transform = [[0.0; 3]; AFFINE_ROWS];
    for (row, (a, b, c)) in transform.iter_mut().zip(rows) {
        *row = [a, b, c];
    }
    let closed = flag(curve, "closed")?;
    guard("curve_of", move || Curve::svg(pieces, transform, closed))
}

pub(super) fn svg_piece(piece: &Bound<'_, PyAny>) -> PyResult<SvgPiece> {
    let name = piece.get_type().name()?;
    Ok(match name.to_str()? {
        "LinePiece" => SvgPiece::Line {
            start: point(piece, "start")?,
            end: point(piece, "end")?,
        },
        "QuadPiece" => SvgPiece::Quad {
            start: point(piece, "start")?,
            control: point(piece, "control")?,
            end: point(piece, "end")?,
        },
        "CubicPiece" => SvgPiece::Cubic {
            start: point(piece, "start")?,
            c1: point(piece, "c1")?,
            c2: point(piece, "c2")?,
            end: point(piece, "end")?,
        },
        "ArcPiece" => SvgPiece::Arc {
            start: point(piece, "start")?,
            end: point(piece, "end")?,
            center: point(piece, "center")?,
            rx: number(piece, "rx")?,
            ry: number(piece, "ry")?,
            phi_deg: number(piece, "phi_deg")?,
            theta1_deg: number(piece, "theta1_deg")?,
            dtheta_deg: number(piece, "dtheta_deg")?,
        },
        other => {
            let err = CoreError::new(
                ErrorKind::Geometry,
                ErrorCode::Geometry,
                format!("an SVG piece of type {other} is not one the core evaluates"),
                "use the pieces parse_path makes: LinePiece, QuadPiece, CubicPiece, ArcPiece",
            )
            .with_context("piece", other.to_owned());
            return Err(to_py_err(piece.py(), &err));
        }
    })
}
