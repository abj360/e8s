//! curve --- the eleven curve kinds and their arc-length evaluation on the stage plane
//!
//! Every curve is parameterized by arc length s in meters. Exact kinds (segments, polylines,
//! arcs, circles) evaluate their formulas; sampled kinds map s to a native parameter through
//! their chord table; joins and trims dispatch to their parts. Evaluation is element by
//! element, so a batch of arc lengths gives exactly the points of each one alone.
//!
//! Contains:
//!     Kind: names the eleven curve kinds as their models' `kind` fields do
//!     Kind.name(): returns the kind's name, such as "segment"
//!     Curve: one curve, converted from its model, with its compiled tables
//!     Curve.kind(): returns the curve's kind
//!     Curve.depth(): returns how deep joins and trims nest in the curve
//!     Curve.is_closed(): tells whether the curve loops back to its start
//!     Curve.raw_length(): returns the arc length, unchecked
//!     Curve.wrap(): clamps an arc length to an open curve or wraps it around a closed one
//!     Curve.point(): returns the point at an arc length already wrapped, unchecked
//!     Curve.tangent(): returns the unit tangent at an arc length already wrapped
//!     Curve.breaks(): returns the arc lengths where the curve's pieces meet
//!     Curve.length(): returns the arc length, raising GeometryError when it is not finite
//!     Curve.point_at(): returns points at arc lengths, wrapping closed curves
//!     Curve.tangent_at(): returns unit tangents at arc lengths
//!     Curve.points(): returns points at arc lengths without wrapping or checks

use std::sync::Arc;

use super::arc_length::Table;
use super::errors::{ZERO_TANGENT_TOL, non_finite, reject_nan, zero_length_tangent};
use super::numeric::{
    DEG_TO_RAD, Point, clip, index_at_or_below, interp, is_finite_point, linspace, norm, remainder,
    unique_sorted,
};
use crate::base::CoreResult;

/// The step of a finite-difference tangent, as a share of the length and at least in meters.
pub const DERIVATIVE_STEP: f64 = 1e-6;
/// How close to a trim end an inner break of the base is merged away, in meters: breaks this
/// close are float noise from two arc-length sums, and keeping them would make discrete
/// outputs depend on the platform.
pub const BREAK_MERGE_TOL_M: f64 = 1e-9;
const TURN_DEG: f64 = 360.0;

/// Names the eleven curve kinds as their models' `kind` fields do.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// A straight line between two points.
    Segment,
    /// Straight pieces through points, optionally closed.
    Polyline,
    /// A circular arc.
    Arc,
    /// A full circle.
    Circle,
    /// A rotated oval.
    Ellipse,
    /// A centripetal Catmull-Rom spline.
    Spline,
    /// A Bézier curve of any degree.
    Bezier,
    /// One SVG subpath under an affine map.
    Svg,
    /// An Archimedean spiral.
    Spiral,
    /// Curves joined end to end.
    Composite,
    /// A piece of another curve.
    Trimmed,
}

impl Kind {
    /// Returns the kind's name, as the model's `kind` field spells it.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Segment => "segment",
            Self::Polyline => "polyline",
            Self::Arc => "arc",
            Self::Circle => "circle",
            Self::Ellipse => "ellipse",
            Self::Spline => "spline",
            Self::Bezier => "bezier",
            Self::Svg => "svg",
            Self::Spiral => "spiral",
            Self::Composite => "composite",
            Self::Trimmed => "trimmed",
        }
    }
}

/// The geometry of one curve and the values compiled from it.
#[derive(Clone, Debug, PartialEq)]
pub(super) enum Shape {
    Segment {
        a: Point,
        b: Point,
        length: f64,
    },
    Polyline {
        vertices: Vec<Point>,
        xs: Vec<f64>,
        ys: Vec<f64>,
        cumulative: Vec<f64>,
    },
    CircularArc {
        center: Point,
        radius: f64,
        start_deg: f64,
        sweep_deg: f64,
        length: f64,
    },
    Circle {
        center: Point,
        radius: f64,
        start_deg: f64,
        sign: f64,
        length: f64,
    },
    Sampled {
        native: super::native::Native,
        table: Table,
        pieces: usize,
    },
    Composite {
        parts: Vec<Arc<Curve>>,
        offsets: Vec<f64>,
    },
    Trimmed {
        base: Arc<Curve>,
        s0: f64,
        s1: f64,
    },
}

/// One curve converted from its model, with its compiled tables.
#[derive(Clone, Debug, PartialEq)]
pub struct Curve {
    pub(super) kind: Kind,
    pub(super) depth: u32,
    pub(super) closed: bool,
    pub(super) shape: Shape,
}

fn unit(vector: Point) -> CoreResult<Point> {
    let length = norm(vector);
    if length < ZERO_TANGENT_TOL {
        return Err(zero_length_tangent());
    }
    Ok([vector[0] / length, vector[1] / length])
}

fn circle_point(center: Point, radius: f64, theta_deg: f64) -> Point {
    let theta = theta_deg * DEG_TO_RAD;
    [
        center[0] + radius * libm::cos(theta),
        center[1] + radius * libm::sin(theta),
    ]
}

fn circle_tangent(theta_deg: f64, sign: f64) -> Point {
    let theta = theta_deg * DEG_TO_RAD;
    [-libm::sin(theta) * sign, libm::cos(theta) * sign]
}

/// Returns the part holding arc length `s` and `s` measured from that part's start.
fn part_at<'a>(parts: &'a [Arc<Curve>], offsets: &[f64], s: f64) -> Option<(&'a Curve, f64)> {
    let last = parts.len().checked_sub(1)?;
    let index = index_at_or_below(offsets, s).unwrap_or(0).min(last);
    Some((parts.get(index)?, s - offsets.get(index)?))
}

impl Curve {
    /// Returns the curve's kind.
    #[must_use]
    pub const fn kind(&self) -> Kind {
        self.kind
    }

    /// Returns how deep joins and trims nest in the curve: 0 for a curve of no parts.
    #[must_use]
    pub const fn depth(&self) -> u32 {
        self.depth
    }

    /// Tells whether the curve loops back to its start.
    #[must_use]
    pub const fn is_closed(&self) -> bool {
        self.closed
    }

    /// Returns the arc length in meters, NaN or infinite when evaluation overflowed.
    #[must_use]
    pub fn raw_length(&self) -> f64 {
        match &self.shape {
            Shape::Segment { length, .. }
            | Shape::CircularArc { length, .. }
            | Shape::Circle { length, .. } => *length,
            Shape::Polyline { cumulative, .. } => cumulative.last().copied().unwrap_or(0.0),
            Shape::Sampled { table, .. } => table.length(),
            Shape::Composite { offsets, .. } => offsets.last().copied().unwrap_or(0.0),
            Shape::Trimmed { s0, s1, .. } => (s1 - s0).abs(),
        }
    }

    /// Wraps arc length `s` around a closed curve of positive length, and clamps it to
    /// `[0, length]` otherwise.
    #[must_use]
    pub fn wrap(&self, s: f64) -> f64 {
        let total = self.raw_length();
        if self.closed && total > 0.0 {
            remainder(s, total)
        } else {
            clip(s, 0.0, total)
        }
    }

    /// Returns the point at arc length `s`, which the caller has wrapped; unchecked.
    #[must_use]
    pub fn point(&self, s: f64) -> Point {
        match &self.shape {
            Shape::Segment { a, b, length } => {
                let u = if *length > 0.0 { s / length } else { 0.0 };
                [a[0] + u * (b[0] - a[0]), a[1] + u * (b[1] - a[1])]
            }
            Shape::Polyline {
                xs, ys, cumulative, ..
            } => [interp(s, cumulative, xs), interp(s, cumulative, ys)],
            Shape::CircularArc {
                center,
                radius,
                start_deg,
                sweep_deg,
                length,
            } => circle_point(*center, *radius, start_deg + sweep_deg * s / length),
            Shape::Circle {
                center,
                radius,
                start_deg,
                sign,
                length,
            } => circle_point(*center, *radius, start_deg + sign * TURN_DEG * s / length),
            Shape::Sampled { native, table, .. } => native.evaluate(table.parameter(s)),
            Shape::Composite { parts, offsets } => part_at(parts, offsets, s)
                .map_or([f64::NAN; 2], |(part, local)| part.point(part.wrap(local))),
            Shape::Trimmed { base, s0, s1 } => {
                let sign = if s1 >= s0 { 1.0 } else { -1.0 };
                base.point(base.wrap(s0 + sign * s))
            }
        }
    }

    /// Returns the unit tangent at arc length `s`, which the caller has wrapped.
    ///
    /// # Errors
    ///
    /// Returns a ZeroLengthError where the direction is shorter than 1e-15.
    pub fn tangent(&self, s: f64) -> CoreResult<Point> {
        match &self.shape {
            Shape::Segment { a, b, .. } => unit([b[0] - a[0], b[1] - a[1]]),
            Shape::Polyline {
                vertices,
                cumulative,
                ..
            } => {
                let last = cumulative.len().saturating_sub(2);
                let index = index_at_or_below(cumulative, s).unwrap_or(0).min(last);
                match (vertices.get(index), vertices.get(index + 1)) {
                    (Some(a), Some(b)) => unit([b[0] - a[0], b[1] - a[1]]),
                    _ => Err(zero_length_tangent()),
                }
            }
            Shape::CircularArc {
                start_deg,
                sweep_deg,
                length,
                ..
            } => Ok(circle_tangent(
                start_deg + sweep_deg * s / length,
                libm::copysign(1.0, *sweep_deg),
            )),
            Shape::Circle {
                start_deg,
                sign,
                length,
                ..
            } => Ok(circle_tangent(
                start_deg + sign * TURN_DEG * s / length,
                *sign,
            )),
            Shape::Sampled { .. } => self.difference_tangent(s),
            Shape::Composite { parts, offsets } => match part_at(parts, offsets, s) {
                Some((part, local)) => part.tangent(part.wrap(local)),
                None => Err(zero_length_tangent()),
            },
            Shape::Trimmed { base, s0, s1 } => {
                let sign = if s1 >= s0 { 1.0 } else { -1.0 };
                let [x, y] = base.tangent(base.wrap(s0 + sign * s))?;
                Ok([sign * x, sign * y])
            }
        }
    }

    /// Returns the unit chord between points a small step before and after arc length `s`.
    fn difference_tangent(&self, s: f64) -> CoreResult<Point> {
        let total = self.raw_length();
        let scaled = DERIVATIVE_STEP * total;
        let h = if DERIVATIVE_STEP > scaled {
            DERIVATIVE_STEP
        } else {
            scaled
        };
        let (lo, hi) = if self.closed {
            (self.wrap(s - h), self.wrap(s + h))
        } else {
            (clip(s - h, 0.0, total), clip(s + h, 0.0, total))
        };
        let (a, b) = (self.point(lo), self.point(hi));
        unit([b[0] - a[0], b[1] - a[1]])
    }

    /// Returns the arc lengths where the curve's pieces meet, from 0 to the length.
    #[must_use]
    pub fn breaks(&self) -> Vec<f64> {
        match &self.shape {
            Shape::Polyline { cumulative, .. } => cumulative.clone(),
            Shape::Sampled { table, pieces, .. } if *pieces > 0 => linspace(0.0, 1.0, pieces + 1)
                .into_iter()
                .map(|t| table.arc_length(t))
                .collect(),
            Shape::Composite { parts, offsets } => {
                let mut values = offsets.clone();
                for (part, offset) in parts.iter().zip(offsets) {
                    values.extend(part.breaks().into_iter().map(|value| value + offset));
                }
                unique_sorted(values)
            }
            Shape::Trimmed { base, s0, s1 } => trimmed_breaks(base, *s0, *s1),
            _ => vec![0.0, self.raw_length()],
        }
    }

    /// Returns the arc length in meters.
    ///
    /// # Errors
    ///
    /// Returns a GeometryError when evaluation overflows, so the length would not be finite.
    pub fn length(&self) -> CoreResult<f64> {
        let length = self.raw_length();
        if length.is_finite() {
            Ok(length)
        } else {
            Err(non_finite(self.kind.name(), "length"))
        }
    }

    /// Returns points at arc lengths; open curves clamp each one to [0, length], closed curves
    /// wrap it.
    ///
    /// # Errors
    ///
    /// Returns a SchemaError for a NaN arc length and a GeometryError when the length or a
    /// point is not finite.
    pub fn point_at(&self, s: &[f64]) -> CoreResult<Vec<Point>> {
        self.require_finite_length("point_at")?;
        let mut points = Vec::with_capacity(s.len());
        for &value in s {
            let point = self.point(self.wrap(reject_nan("s", value)?));
            if !is_finite_point(point) {
                return Err(non_finite(self.kind.name(), "point_at"));
            }
            points.push(point);
        }
        Ok(points)
    }

    /// Returns unit tangents at arc lengths, wrapped as `point_at` wraps them.
    ///
    /// # Errors
    ///
    /// Returns a SchemaError for a NaN arc length, a ZeroLengthError where the curve has no
    /// direction and a GeometryError when the length or a tangent is not finite.
    pub fn tangent_at(&self, s: &[f64]) -> CoreResult<Vec<Point>> {
        self.require_finite_length("tangent_at")?;
        let mut tangents = Vec::with_capacity(s.len());
        for &value in s {
            let tangent = self.tangent(self.wrap(reject_nan("s", value)?))?;
            if !is_finite_point(tangent) {
                return Err(non_finite(self.kind.name(), "tangent_at"));
            }
            tangents.push(tangent);
        }
        Ok(tangents)
    }

    /// Returns points at arc lengths as given, with no wrapping and no finiteness check.
    ///
    /// # Errors
    ///
    /// Returns a SchemaError for a NaN arc length.
    pub fn points(&self, s: &[f64]) -> CoreResult<Vec<Point>> {
        s.iter()
            .map(|&value| Ok(self.point(reject_nan("s", value)?)))
            .collect()
    }

    /// Raises the non-finite GeometryError of `operation` when the length is not finite.
    pub(super) fn require_finite_length(&self, operation: &'static str) -> CoreResult<f64> {
        let length = self.raw_length();
        if length.is_finite() {
            Ok(length)
        } else {
            Err(non_finite(self.kind.name(), operation))
        }
    }
}

/// Returns the breaks of the piece of `base` from `s0` to `s1`, measured from `s0`, dropping
/// inner breaks within `BREAK_MERGE_TOL_M` of either end.
fn trimmed_breaks(base: &Curve, s0: f64, s1: f64) -> Vec<f64> {
    let (lo, hi) = if s1 < s0 { (s1, s0) } else { (s0, s1) };
    let inner = base
        .breaks()
        .into_iter()
        .filter(|value| *value > lo + BREAK_MERGE_TOL_M && *value < hi - BREAK_MERGE_TOL_M);
    let mut values: Vec<f64> = [s0, s1]
        .into_iter()
        .chain(inner)
        .map(|value| (value - s0).abs())
        .collect();
    values.sort_by(f64::total_cmp);
    values
}

#[cfg(test)]
mod tests {
    use super::super::numeric::power;
    use super::*;

    #[test]
    fn exponent_two_is_an_exact_square() {
        let awkward = [0x3FA3_DADA_A956_3010, 0x3FD6_E74F_70D7_FE2C].map(f64::from_bits);
        for base in [0.1, 0.7, 1.3, -2.5, awkward[0], awkward[1]] {
            assert_eq!(power(base, 2.0).to_bits(), (base * base).to_bits());
        }
    }

    #[test]
    fn kind_names_match_the_model_kind_fields() {
        let names = [
            Kind::Segment,
            Kind::Polyline,
            Kind::Arc,
            Kind::Circle,
            Kind::Ellipse,
            Kind::Spline,
            Kind::Bezier,
            Kind::Svg,
            Kind::Spiral,
            Kind::Composite,
            Kind::Trimmed,
        ]
        .map(Kind::name);
        assert_eq!(
            names,
            [
                "segment",
                "polyline",
                "arc",
                "circle",
                "ellipse",
                "spline",
                "bezier",
                "svg",
                "spiral",
                "composite",
                "trimmed"
            ]
        );
    }
}
