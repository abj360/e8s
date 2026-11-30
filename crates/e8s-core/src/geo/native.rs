//! native --- the native parameterizations t in [0, 1] of the sampled curve kinds
//!
//! Contains:
//!     SPLINE_SAMPLES_PER_SEGMENT: table samples per spline segment
//!     SPIRAL_SAMPLES_PER_TURN: table samples per spiral turn
//!     SVG_SAMPLES_PER_PIECE: table samples per SVG piece
//!     KNOT_FLOOR: the smallest knot gap of a Catmull-Rom segment
//!     MAX_BEZIER_DEGREE: bounds the degree of one Bézier curve
//!     SvgPiece: one drawn piece of an SVG subpath
//!     SvgPiece.start(): returns the piece's first point
//!     SvgPiece.end(): returns the piece's last point
//!     SvgPiece.evaluate(): returns the piece's point at a parameter 0..1
//!     SplineSegment: one Catmull-Rom segment with its four controls and knots
//!     Native: the native parameterization of an ellipse, spline, Bézier, SVG or spiral curve
//!     Native.evaluate(): returns the point at native parameter t
//!     binomials(): returns the binomial coefficients of one degree as exact integers

use super::numeric::{DEG_TO_RAD, Point, norm, power};

/// Table samples per spline segment.
pub const SPLINE_SAMPLES_PER_SEGMENT: i64 = 256;
/// Table samples per spiral turn.
pub const SPIRAL_SAMPLES_PER_TURN: i64 = 1024;
/// Table samples per SVG piece.
pub const SVG_SAMPLES_PER_PIECE: i64 = 256;
/// The smallest knot gap of a Catmull-Rom segment, so coincident points never divide by zero.
pub const KNOT_FLOOR: f64 = 1e-9;
/// Bounds the degree of one Bézier curve. Parsing every stroke of every bundled font gives
/// only line and cubic pieces, so the largest degree in use is 3; the cap is 10 times that.
pub const MAX_BEZIER_DEGREE: i64 = 30;
const TURN_DEG: f64 = 360.0;
const FULL_TURN_RAD: f64 = 2.0 * std::f64::consts::PI;
const CUBE: f64 = 3.0;

/// One drawn piece of an SVG subpath, in SVG units.
#[derive(Clone, Debug, PartialEq)]
pub enum SvgPiece {
    /// A straight piece from `start` to `end`.
    Line { start: Point, end: Point },
    /// A quadratic Bézier piece.
    Quad {
        start: Point,
        control: Point,
        end: Point,
    },
    /// A cubic Bézier piece.
    Cubic {
        start: Point,
        c1: Point,
        c2: Point,
        end: Point,
    },
    /// An elliptical arc in center parameterization, from `start` to `end`.
    Arc {
        start: Point,
        end: Point,
        center: Point,
        rx: f64,
        ry: f64,
        phi_deg: f64,
        theta1_deg: f64,
        dtheta_deg: f64,
    },
}

impl SvgPiece {
    /// Returns the piece's first point.
    #[must_use]
    pub const fn start(&self) -> Point {
        match *self {
            Self::Line { start, .. }
            | Self::Quad { start, .. }
            | Self::Cubic { start, .. }
            | Self::Arc { start, .. } => start,
        }
    }

    /// Returns the piece's last point.
    #[must_use]
    pub const fn end(&self) -> Point {
        match *self {
            Self::Line { end, .. }
            | Self::Quad { end, .. }
            | Self::Cubic { end, .. }
            | Self::Arc { end, .. } => end,
        }
    }

    /// Returns the piece's point at parameter `u` in 0..1.
    #[must_use]
    pub fn evaluate(&self, u: f64) -> Point {
        match *self {
            Self::Line { start, end } => {
                [0, 1].map(|axis| start[axis] + u * (end[axis] - start[axis]))
            }
            Self::Quad {
                start,
                control,
                end,
            } => {
                let rest = 1.0 - u;
                let (a, b, c) = (power(rest, 2.0), 2.0 * rest * u, power(u, 2.0));
                [0, 1].map(|axis| a * start[axis] + b * control[axis] + c * end[axis])
            }
            Self::Cubic { start, c1, c2, end } => {
                let rest = 1.0 - u;
                let a = power(rest, CUBE);
                let b = 3.0 * power(rest, 2.0) * u;
                let c = 3.0 * rest * power(u, 2.0);
                let d = power(u, CUBE);
                [0, 1].map(|axis| a * start[axis] + b * c1[axis] + c * c2[axis] + d * end[axis])
            }
            Self::Arc {
                center,
                rx,
                ry,
                phi_deg,
                theta1_deg,
                dtheta_deg,
                ..
            } => {
                let theta = (theta1_deg + dtheta_deg * u) * DEG_TO_RAD;
                let phi = phi_deg * DEG_TO_RAD;
                let (cos_phi, sin_phi) = (libm::cos(phi), libm::sin(phi));
                let x = rx * libm::cos(theta);
                let y = ry * libm::sin(theta);
                [
                    center[0] + cos_phi * x - sin_phi * y,
                    center[1] + sin_phi * x + cos_phi * y,
                ]
            }
        }
    }
}

/// One Catmull-Rom segment: its four controls and the knots t1, t2 and t3 (t0 is 0).
#[derive(Clone, Debug, PartialEq)]
pub struct SplineSegment {
    controls: [Point; 4],
    knots: [f64; 3],
}

impl SplineSegment {
    /// Builds the segment through `controls[1]` and `controls[2]`, with knot gaps of the chord
    /// lengths raised to `alpha`, each at least `KNOT_FLOOR`.
    #[must_use]
    pub fn new(controls: [Point; 4], alpha: f64) -> Self {
        let gap = |a: Point, b: Point| {
            let raised = power(norm([b[0] - a[0], b[1] - a[1]]), alpha);
            if raised >= KNOT_FLOOR || raised.is_nan() {
                raised
            } else {
                KNOT_FLOOR
            }
        };
        let [p0, p1, p2, p3] = controls;
        let gaps = [gap(p0, p1), gap(p1, p2), gap(p2, p3)];
        let knots = [gaps[0], gaps[0] + gaps[1], gaps[0] + gaps[1] + gaps[2]];
        Self { controls, knots }
    }

    /// Returns the point at fraction `u` of the segment, by the Barry-Goldman pyramid.
    #[must_use]
    pub fn evaluate(&self, u: f64) -> Point {
        let t0 = 0.0;
        let [t1, t2, t3] = self.knots;
        let [p0, p1, p2, p3] = self.controls;
        let t = t1 + u * (t2 - t1);
        let blend = |a: Point, b: Point, lo: f64, hi: f64| -> Point {
            let (wa, wb) = ((hi - t) / (hi - lo), (t - lo) / (hi - lo));
            [wa * a[0] + wb * b[0], wa * a[1] + wb * b[1]]
        };
        let a1 = blend(p0, p1, t0, t1);
        let a2 = blend(p1, p2, t1, t2);
        let a3 = blend(p2, p3, t2, t3);
        let b1 = blend(a1, a2, t0, t2);
        let b2 = blend(a2, a3, t1, t3);
        blend(b1, b2, t1, t2)
    }
}

/// The native parameterization of a sampled curve kind, evaluated at t in [0, 1].
#[derive(Clone, Debug, PartialEq)]
pub enum Native {
    /// A counter-clockwise ellipse with rotated axes.
    Ellipse {
        center: Point,
        rx: f64,
        ry: f64,
        rotation_deg: f64,
    },
    /// A Catmull-Rom spline, one segment per equal share of t.
    Spline { segments: Vec<SplineSegment> },
    /// A Bézier curve with its exact binomial coefficients.
    Bezier {
        control: Vec<Point>,
        binomials: Vec<f64>,
    },
    /// An SVG subpath, one piece per equal share of t, under an affine map.
    Svg {
        pieces: Vec<SvgPiece>,
        transform: [[f64; 3]; 2],
    },
    /// An Archimedean spiral.
    Spiral {
        center: Point,
        r0: f64,
        r1: f64,
        turns: f64,
        start_deg: f64,
    },
}

/// Splits t into the index of one of `count` equal shares and the fraction inside it, as
/// `min(int(t * count), count - 1)` and `t * count - index`.
fn share(t: f64, count: usize) -> (usize, f64) {
    let scaled = t * count as f64;
    let last = count.saturating_sub(1);
    let index = if scaled >= 0.0 {
        (scaled.trunc() as usize).min(last)
    } else {
        0
    };
    (index, scaled - index as f64)
}

impl Native {
    /// Returns the point at native parameter `t`.
    #[must_use]
    pub fn evaluate(&self, t: f64) -> Point {
        match self {
            Self::Ellipse {
                center,
                rx,
                ry,
                rotation_deg,
            } => {
                let angle = FULL_TURN_RAD * t;
                let (x, y) = (rx * libm::cos(angle), ry * libm::sin(angle));
                let rad = rotation_deg * DEG_TO_RAD;
                let (c, s) = (libm::cos(rad), libm::sin(rad));
                [x * c + y * -s + center[0], x * s + y * c + center[1]]
            }
            Self::Spline { segments } => {
                let (index, u) = share(t, segments.len());
                segments
                    .get(index)
                    .map_or([f64::NAN; 2], |segment| segment.evaluate(u))
            }
            Self::Bezier { control, binomials } => bezier_point(control, binomials, t),
            Self::Svg { pieces, transform } => {
                let (index, u) = share(t, pieces.len());
                let [x, y] = pieces
                    .get(index)
                    .map_or([f64::NAN; 2], |piece| piece.evaluate(u));
                let [row_x, row_y] = transform;
                [
                    x * row_x[0] + y * row_x[1] + row_x[2],
                    x * row_y[0] + y * row_y[1] + row_y[2],
                ]
            }
            Self::Spiral {
                center,
                r0,
                r1,
                turns,
                start_deg,
            } => {
                let theta = (start_deg + TURN_DEG * turns * t) * DEG_TO_RAD;
                let radius = r0 + (r1 - r0) * t;
                [
                    center[0] + radius * libm::cos(theta),
                    center[1] + radius * libm::sin(theta),
                ]
            }
        }
    }
}

/// Returns the Bézier point at `t` as the sum, in control order, of each control point
/// weighted by its Bernstein basis value.
fn bezier_point(control: &[Point], binomials: &[f64], t: f64) -> Point {
    let degree = control.len().saturating_sub(1);
    let mut point = [0.0, 0.0];
    for (k, (p, binomial)) in control.iter().zip(binomials).enumerate() {
        let basis = binomial * power(t, k as f64) * power(1.0 - t, (degree - k) as f64);
        point = [point[0] + basis * p[0], point[1] + basis * p[1]];
    }
    point
}

/// Returns the binomial coefficients C(degree, k) for k = 0..=degree, exact integers as floats.
///
/// Each coefficient up to degree 60 fits in 64 bits and below 2**53 up to degree 55, so every
/// one under the degree cap converts to a float exactly.
#[must_use]
pub fn binomials(degree: usize) -> Vec<f64> {
    let mut row: Vec<u64> = vec![1];
    for _ in 0..degree {
        let mut next = Vec::with_capacity(row.len() + 1);
        next.push(1);
        next.extend(row.windows(2).map(|pair| {
            pair.iter()
                .fold(0_u64, |sum, value| sum.saturating_add(*value))
        }));
        next.push(1);
        row = next;
    }
    row.into_iter().map(|value| value as f64).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn binomials_are_exact_integers() {
        assert_eq!(binomials(0), vec![1.0]);
        assert_eq!(binomials(3), vec![1.0, 3.0, 3.0, 1.0]);
        let row = binomials(30);
        assert_eq!(row[15], 155_117_520.0);
        assert_eq!(row.iter().sum::<f64>(), 1_073_741_824.0);
    }

    #[test]
    fn share_puts_t_one_in_the_last_share() {
        assert_eq!(share(1.0, 4), (3, 1.0));
        assert_eq!(share(0.0, 4), (0, 0.0));
        assert_eq!(share(0.5, 4), (2, 0.0));
    }

    #[test]
    fn spline_segment_passes_through_its_inner_controls() {
        let segment = SplineSegment::new([[-1.0, 0.0], [0.0, 0.0], [1.0, 1.0], [2.0, 1.0]], 0.5);
        assert_eq!(segment.evaluate(0.0), [0.0, 0.0]);
        let end = segment.evaluate(1.0);
        assert!((end[0] - 1.0).abs() < 1e-15 && (end[1] - 1.0).abs() < 1e-15);
    }
}
