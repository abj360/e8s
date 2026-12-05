//! build --- converts the fields of each curve model into a curve with its compiled tables
//!
//! The models validate their fields first; these constructors still reject NaN and refuse
//! shapes the evaluation cannot hold, so no input reaches an index out of range.
//!
//! Contains:
//!     Curve.segment(): builds a straight line from `a` to `b`
//!     Curve.polyline(): builds straight pieces through points, closing the loop when asked
//!     Curve.arc(): builds a circular arc
//!     Curve.circle(): builds a full circle in either direction
//!     Curve.ellipse(): builds a counter-clockwise oval with rotated axes
//!     Curve.spline(): builds a Catmull-Rom spline through points
//!     Curve.bezier(): builds a Bézier curve from its control points
//!     Curve.svg(): builds one SVG subpath under an affine map
//!     Curve.spiral(): builds an Archimedean spiral
//!     Curve.composite(): joins curves end to end
//!     Curve.trimmed(): views the piece of a curve between two arc lengths

use std::sync::Arc;

use super::alloc::{collect, push, try_collect, vec_for};
use super::arc_length::{TABLE_SAMPLES, Table, require_table_size};
use super::curve::{Curve, Kind, Shape};
use super::errors::{reject_nan, require_depth, require_geometry_size};
use super::native::{
    MAX_BEZIER_DEGREE, Native, SPIRAL_SAMPLES_PER_TURN, SPLINE_SAMPLES_PER_SEGMENT,
    SVG_SAMPLES_PER_PIECE, SplineSegment, SvgPiece, binomials,
};
use super::numeric::{DEG_TO_RAD, Point, cumulative, dist};
use crate::base::{CoreError, CoreResult, ErrorCode, ErrorKind};

const FULL_TURN_RAD: f64 = 2.0 * std::f64::consts::PI;
const MIN_POINTS: usize = 2;
/// The breaks of a curve of one piece: its start and its length.
const ONE_PIECE_BREAKS: usize = 2;
/// The two ends a trim adds to its base's breaks.
const TRIM_ENDS: usize = 2;
const VERTICES_WHAT: &str = "polyline vertices";
const OFFSETS_WHAT: &str = "part offsets";

fn point(field: &'static str, value: Point) -> CoreResult<Point> {
    Ok([reject_nan(field, value[0])?, reject_nan(field, value[1])?])
}

fn points(field: &'static str, values: &[Point]) -> CoreResult<Vec<Point>> {
    try_collect(values.iter().map(|value| point(field, *value)), field)
}

fn too_few(kind: Kind, count: usize) -> CoreError {
    CoreError::new(
        ErrorKind::Geometry,
        ErrorCode::Geometry,
        format!("a {} needs at least {MIN_POINTS} points", kind.name()),
        "pass two or more points",
    )
    .with_context("points", i64::try_from(count).unwrap_or(i64::MAX))
}

fn require_points(kind: Kind, count: usize) -> CoreResult<()> {
    if count < MIN_POINTS {
        return Err(too_few(kind, count));
    }
    Ok(())
}

fn samples_per(per_piece: i64, pieces: usize) -> i64 {
    i64::try_from(pieces)
        .unwrap_or(i64::MAX)
        .saturating_mul(per_piece)
        .saturating_add(1)
}

fn sampled(
    kind: Kind,
    closed: bool,
    native: Native,
    samples: i64,
    pieces: usize,
) -> CoreResult<Curve> {
    let table = Table::build(&native, samples)?;
    let break_count = if pieces > 0 {
        pieces.saturating_add(1)
    } else {
        ONE_PIECE_BREAKS
    };
    Ok(Curve {
        kind,
        depth: 0,
        closed,
        break_count,
        shape: Shape::Sampled {
            native,
            table,
            pieces,
        },
    })
}

impl Curve {
    /// Builds a straight line from `a` to `b`; its length is `math.dist(a, b)`.
    ///
    /// # Errors
    ///
    /// Returns a SchemaError for a NaN coordinate.
    pub fn segment(a: Point, b: Point) -> CoreResult<Self> {
        let (a, b) = (point("a", a)?, point("b", b)?);
        Ok(Self {
            kind: Kind::Segment,
            depth: 0,
            closed: false,
            break_count: ONE_PIECE_BREAKS,
            shape: Shape::Segment {
                a,
                b,
                length: dist(a, b),
            },
        })
    }

    /// Builds straight pieces through `vertices`; a closed polyline adds a piece back to the
    /// first vertex, which the list does not repeat.
    ///
    /// # Errors
    ///
    /// Returns a SchemaError for a NaN coordinate and a GeometryError for fewer than 2 points.
    pub fn polyline(vertices: &[Point], closed: bool) -> CoreResult<Self> {
        require_points(Kind::Polyline, vertices.len())?;
        let given = vertices;
        let room = given.len().saturating_add(usize::from(closed));
        let mut vertices = vec_for(room, VERTICES_WHAT)?;
        for vertex in given {
            push(&mut vertices, point("points", *vertex)?, VERTICES_WHAT)?;
        }
        if closed && let Some(first) = vertices.first().copied() {
            push(&mut vertices, first, VERTICES_WHAT)?;
        }
        let cumulative = cumulative(&vertices)?;
        let xs = collect(vertices.iter().map(|vertex| vertex[0]), VERTICES_WHAT)?;
        let ys = collect(vertices.iter().map(|vertex| vertex[1]), VERTICES_WHAT)?;
        Ok(Self {
            kind: Kind::Polyline,
            depth: 0,
            closed,
            break_count: cumulative.len(),
            shape: Shape::Polyline {
                xs,
                ys,
                vertices,
                cumulative,
            },
        })
    }

    /// Builds a circular arc; its length is the radius times the absolute sweep in radians.
    ///
    /// # Errors
    ///
    /// Returns a SchemaError for a NaN field.
    pub fn arc(center: Point, radius: f64, start_deg: f64, sweep_deg: f64) -> CoreResult<Self> {
        let radius = reject_nan("radius", radius)?;
        let sweep_deg = reject_nan("sweep_deg", sweep_deg)?;
        Ok(Self {
            kind: Kind::Arc,
            depth: 0,
            closed: false,
            break_count: ONE_PIECE_BREAKS,
            shape: Shape::CircularArc {
                center: point("center", center)?,
                radius,
                start_deg: reject_nan("start_deg", start_deg)?,
                sweep_deg,
                length: radius * (sweep_deg.abs() * DEG_TO_RAD),
            },
        })
    }

    /// Builds a full circle, counter-clockwise unless `ccw` is false.
    ///
    /// # Errors
    ///
    /// Returns a SchemaError for a NaN field.
    pub fn circle(center: Point, radius: f64, start_deg: f64, ccw: bool) -> CoreResult<Self> {
        let radius = reject_nan("radius", radius)?;
        Ok(Self {
            kind: Kind::Circle,
            depth: 0,
            closed: true,
            break_count: ONE_PIECE_BREAKS,
            shape: Shape::Circle {
                center: point("center", center)?,
                radius,
                start_deg: reject_nan("start_deg", start_deg)?,
                sign: if ccw { 1.0 } else { -1.0 },
                length: FULL_TURN_RAD * radius,
            },
        })
    }

    /// Builds a counter-clockwise oval whose axes turn by `rotation_deg`.
    ///
    /// # Errors
    ///
    /// Returns a SchemaError for a NaN field.
    pub fn ellipse(center: Point, rx: f64, ry: f64, rotation_deg: f64) -> CoreResult<Self> {
        let native = Native::Ellipse {
            center: point("center", center)?,
            rx: reject_nan("rx", rx)?,
            ry: reject_nan("ry", ry)?,
            rotation_deg: reject_nan("rotation_deg", rotation_deg)?,
        };
        sampled(Kind::Ellipse, true, native, TABLE_SAMPLES, 0)
    }

    /// Builds a Catmull-Rom spline through `through`, with knot exponent `alpha`; open ends
    /// get mirrored phantom controls, a closed spline wraps its controls around.
    ///
    /// # Errors
    ///
    /// Returns a SchemaError for a NaN field, and a GeometryError for fewer than 2 points or a
    /// table over `MAX_TABLE` samples.
    pub fn spline(through: &[Point], alpha: f64, closed: bool) -> CoreResult<Self> {
        require_points(Kind::Spline, through.len())?;
        for value in through {
            point("points", *value)?;
        }
        let alpha = reject_nan("alpha", alpha)?;
        let count = if closed {
            through.len()
        } else {
            through.len() - 1
        };
        let samples = samples_per(SPLINE_SAMPLES_PER_SEGMENT, count);
        require_table_size(samples)?;
        let through = points("points", through)?;
        let controls = spline_controls(&through, closed);
        let segments = controls
            .windows(4)
            .take(count)
            .filter_map(|window| <[Point; 4]>::try_from(window).ok())
            .map(|window| SplineSegment::new(window, alpha))
            .collect();
        sampled(
            Kind::Spline,
            closed,
            Native::Spline { segments },
            samples,
            count,
        )
    }

    /// Builds a Bézier curve of degree `control.len() - 1` with exact binomial coefficients.
    ///
    /// # Errors
    ///
    /// Returns a SchemaError for a NaN coordinate, and a GeometryError for fewer than 2 points
    /// or a degree over `MAX_BEZIER_DEGREE`.
    pub fn bezier(control: &[Point]) -> CoreResult<Self> {
        require_points(Kind::Bezier, control.len())?;
        let degree = control.len() - 1;
        let requested = i64::try_from(degree).unwrap_or(i64::MAX);
        require_geometry_size(requested, MAX_BEZIER_DEGREE, "Bézier degree", None)?;
        let native = Native::Bezier {
            control: points("control", control)?,
            binomials: binomials(degree),
        };
        sampled(Kind::Bezier, false, native, TABLE_SAMPLES, 0)
    }

    /// Builds one SVG subpath, mapped onto the stage plane by the top two rows of an affine
    /// matrix.
    ///
    /// # Errors
    ///
    /// Returns a SchemaError for a NaN field, and a GeometryError for a subpath with no piece
    /// or a table over `MAX_TABLE` samples.
    pub fn svg(pieces: Vec<SvgPiece>, transform: [[f64; 3]; 2], closed: bool) -> CoreResult<Self> {
        if pieces.is_empty() {
            return Err(CoreError::new(
                ErrorKind::Geometry,
                ErrorCode::Geometry,
                "an SvgCurve needs at least one drawn piece",
                "draw at least one segment after the M command",
            ));
        }
        for value in transform.iter().flatten() {
            reject_nan("transform", *value)?;
        }
        let count = pieces.len();
        let samples = samples_per(SVG_SAMPLES_PER_PIECE, count);
        require_table_size(samples)?;
        let native = Native::Svg { pieces, transform };
        sampled(Kind::Svg, closed, native, samples, count)
    }

    /// Builds an Archimedean spiral whose radius runs from `r0` to `r1` over `turns`
    /// counter-clockwise turns.
    ///
    /// # Errors
    ///
    /// Returns a SchemaError for a NaN field, and a GeometryError for turns that are not a
    /// finite number above 0 or a table over `MAX_TABLE` samples.
    pub fn spiral(center: Point, r0: f64, r1: f64, turns: f64, start_deg: f64) -> CoreResult<Self> {
        let turns = reject_nan("turns", turns)?;
        if !(turns.is_finite() && turns > 0.0) {
            return Err(CoreError::new(
                ErrorKind::Geometry,
                ErrorCode::Geometry,
                format!("turns must be a finite number above 0, got {turns}"),
                "give turns as a finite number above 0",
            ));
        }
        let whole_turns = libm::ceil(turns);
        let samples = if whole_turns < (i64::MAX / SPIRAL_SAMPLES_PER_TURN) as f64 {
            (SPIRAL_SAMPLES_PER_TURN * whole_turns as i64).saturating_add(1)
        } else {
            i64::MAX
        };
        let native = Native::Spiral {
            center: point("center", center)?,
            r0: reject_nan("r0", r0)?,
            r1: reject_nan("r1", r1)?,
            turns,
            start_deg: reject_nan("start_deg", start_deg)?,
        };
        sampled(Kind::Spiral, false, native, samples, 0)
    }

    /// Joins `parts` end to end; part i starts at the summed length of the parts before it.
    ///
    /// # Errors
    ///
    /// Returns a GeometryError for no parts, for parts nested `MAX_CURVE_DEPTH` deep, or for a
    /// part whose length is not finite.
    pub fn composite(parts: Vec<Arc<Self>>, closed: bool) -> CoreResult<Self> {
        if parts.is_empty() {
            return Err(CoreError::new(
                ErrorKind::Geometry,
                ErrorCode::Geometry,
                "a composite curve needs parts",
                "pass one or more curves",
            ));
        }
        let depth = nested_depth(parts.iter().map(|part| part.depth))?;
        let mut offsets = vec_for(parts.len().saturating_add(1), OFFSETS_WHAT)?;
        let mut total = 0.0;
        push(&mut offsets, total, OFFSETS_WHAT)?;
        for part in &parts {
            total += part.length()?;
            push(&mut offsets, total, OFFSETS_WHAT)?;
        }
        let break_count = parts.iter().fold(offsets.len(), |count, part| {
            count.saturating_add(part.break_count)
        });
        Ok(Self {
            kind: Kind::Composite,
            depth,
            closed,
            break_count,
            shape: Shape::Composite { parts, offsets },
        })
    }

    /// Views the piece of `base` from arc length `s0` to `s1`, reversed when `s0 > s1`.
    ///
    /// # Errors
    ///
    /// Returns a SchemaError for a NaN arc length and a GeometryError for a base nested
    /// `MAX_CURVE_DEPTH` deep.
    pub fn trimmed(base: Arc<Self>, s0: f64, s1: f64) -> CoreResult<Self> {
        Ok(Self {
            kind: Kind::Trimmed,
            depth: nested_depth([base.depth])?,
            closed: false,
            break_count: base.break_count.saturating_add(TRIM_ENDS),
            shape: Shape::Trimmed {
                base,
                s0: reject_nan("s0", s0)?,
                s1: reject_nan("s1", s1)?,
            },
        })
    }
}

/// Returns the nesting depth of a join or trim of curves at `depths`: one more than the deepest.
fn nested_depth(depths: impl IntoIterator<Item = u32>) -> CoreResult<u32> {
    let depth = depths
        .into_iter()
        .max()
        .unwrap_or_default()
        .saturating_add(1);
    require_depth(depth)?;
    Ok(depth)
}

/// Returns the spline's controls: the points with a phantom at each open end mirrored through
/// the end point, or wrapped around for a closed spline.
fn spline_controls(through: &[Point], closed: bool) -> Vec<Point> {
    let mut controls = Vec::with_capacity(through.len() + 3);
    if closed {
        controls.extend(through.last().copied());
        controls.extend_from_slice(through);
        controls.extend(through.iter().take(2).copied());
        return controls;
    }
    let mirror = |end: Point, next: Point| [2.0 * end[0] - next[0], 2.0 * end[1] - next[1]];
    if let ([first, second, ..], [.., before, last]) = (through, through) {
        controls.push(mirror(*first, *second));
        controls.extend_from_slice(through);
        controls.push(mirror(*last, *before));
    }
    controls
}

#[cfg(test)]
mod tests {
    use super::super::alloc::TEST_LIMIT_BYTES;
    use super::super::errors::MAX_CURVE_DEPTH;
    use super::*;

    #[test]
    fn a_polyline_over_the_test_limit_is_refused_with_out_of_memory() {
        let count = TEST_LIMIT_BYTES / size_of::<Point>() + 1;
        let vertices: Vec<Point> = (0..count).map(|i| [i as f64, 0.0]).collect();
        for closed in [false, true] {
            let Err(err) = Curve::polyline(&vertices, closed) else {
                unreachable!("a polyline over the test limit was copied");
            };
            assert!(err.is_out_of_memory(), "{err}");
        }
    }

    #[test]
    fn a_spline_over_the_table_cap_is_refused_before_its_points_are_copied() {
        let count = TEST_LIMIT_BYTES / size_of::<Point>() + 1;
        let through: Vec<Point> = (0..count).map(|i| [i as f64, 0.0]).collect();
        let Err(err) = Curve::spline(&through, 0.5, false) else {
            unreachable!("a spline over the table cap was built");
        };
        assert!(!err.is_out_of_memory(), "{err}");
        assert_eq!(err.kind(), crate::base::ErrorKind::Geometry);
    }

    #[test]
    fn a_join_of_more_parts_than_the_test_limit_holds_offsets_for_is_refused() -> CoreResult<()> {
        let part = Arc::new(Curve::segment([0.0, 0.0], [1.0, 0.0])?);
        let parts = vec![part; TEST_LIMIT_BYTES / size_of::<f64>()];
        let Err(err) = Curve::composite(parts, false) else {
            unreachable!("offsets over the test limit were reserved");
        };
        assert!(err.is_out_of_memory(), "{err}");
        Ok(())
    }

    #[test]
    fn a_trim_past_the_depth_cap_is_refused() {
        let Ok(mut curve) = Curve::segment([0.0, 0.0], [1.0, 0.0]).map(Arc::new) else {
            unreachable!("a finite segment builds");
        };
        for level in 1..=MAX_CURVE_DEPTH {
            let Ok(trimmed) = Curve::trimmed(curve, 0.0, 1.0) else {
                unreachable!("level {level} is within the cap");
            };
            assert_eq!(trimmed.depth(), level);
            curve = Arc::new(trimmed);
        }
        let Err(err) = Curve::trimmed(Arc::clone(&curve), 0.0, 1.0) else {
            unreachable!("a trim past the cap was built");
        };
        assert_eq!(err.code(), ErrorCode::Geometry);
        assert!(Curve::composite(vec![curve], false).is_err());
    }

    #[test]
    fn a_join_takes_the_depth_of_its_deepest_part() {
        let Ok(shallow) = Curve::segment([0.0, 0.0], [1.0, 0.0]).map(Arc::new) else {
            unreachable!("a finite segment builds");
        };
        let mut deep = Arc::clone(&shallow);
        for _ in 0..3 {
            let Ok(trimmed) = Curve::trimmed(deep, 0.0, 1.0) else {
                unreachable!("three levels are within the cap");
            };
            deep = Arc::new(trimmed);
        }
        for parts in [
            vec![Arc::clone(&shallow), Arc::clone(&deep)],
            vec![deep, shallow],
        ] {
            let Ok(joined) = Curve::composite(parts, false) else {
                unreachable!("a four-level join builds");
            };
            assert_eq!(joined.depth(), 4);
        }
    }
}
