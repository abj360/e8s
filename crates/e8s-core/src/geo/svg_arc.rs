//! svg_arc --- converts an SVG arc from endpoint to center parameterization (SVG spec F.6.5)
//!
//! Each step is CPython's float arithmetic in the same order, so a square that overflows or a
//! division by zero fails where Python raised.
//!
//! Contains:
//!     ARC_FIT_TOL: the relative margin within which radii count as exactly reaching the endpoint
//!     RAD_TO_DEG: the factor `math.degrees` multiplies radians by
//!     arc_piece(): converts an arc's endpoints, radii, rotation and flags to its center form

use super::native::SvgPiece;
use super::numeric::{DEG_TO_RAD, Point};

/// Radii that exactly reach the endpoint give one center, the chord midpoint. Radii scaled to
/// fit, or written back from such an arc, land under 4 ulps either side of fitting (worst
/// measured), and the general formula then moves the center by the square root of that rounding
/// error. 16 ulps covers that residue while the snap moves a center by at most
/// sqrt(16 * eps) * r, about 6e-8 r.
pub const ARC_FIT_TOL: f64 = 16.0 * f64::EPSILON;
/// The factor `math.degrees` multiplies radians by.
pub const RAD_TO_DEG: f64 = 180.0 / std::f64::consts::PI;

/// The Python exception an arc step raised: a square that overflowed or a division by zero.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ArcFailed;

/// Squares as Python's `x ** 2` does, failing where a finite base overflows.
fn squared(x: f64) -> Result<f64, ArcFailed> {
    let square = x * x;
    if x.is_finite() && square.is_infinite() {
        return Err(ArcFailed);
    }
    Ok(square)
}

/// Divides as Python's float `/` does, failing on a zero divisor.
fn divided(numerator: f64, divisor: f64) -> Result<f64, ArcFailed> {
    if divisor == 0.0 {
        return Err(ArcFailed);
    }
    Ok(numerator / divisor)
}

/// Returns Python's `max(value, 0.0)`: the value unless 0.0 is greater, so NaN stays.
fn at_least_zero(value: f64) -> f64 {
    if 0.0 > value { 0.0 } else { value }
}

fn angle(u: Point, v: Point) -> f64 {
    libm::atan2(u[0] * v[1] - u[1] * v[0], u[0] * v[0] + u[1] * v[1]) * RAD_TO_DEG
}

fn center_factor(rx: f64, ry: f64, x1: f64, y1: f64) -> Result<f64, ArcFailed> {
    let (rx2, ry2, x12, y12) = (squared(rx)?, squared(ry)?, squared(x1)?, squared(y1)?);
    let numerator = at_least_zero(rx2 * ry2 - rx2 * y12 - ry2 * x12);
    Ok(divided(numerator, rx2 * y12 + ry2 * x12)?.sqrt())
}

/// Converts an arc from `p1` to `p2` with radii `rx` and `ry` (both above 0), rotated
/// `phi_deg`, to its center parameterization; radii too small to reach `p2` are scaled up.
///
/// # Errors
///
/// Returns `ArcFailed` where Python raised OverflowError or ZeroDivisionError.
pub fn arc_piece(
    [p1, p2]: [Point; 2],
    [rx, ry]: [f64; 2],
    phi_deg: f64,
    large: bool,
    sweep: bool,
) -> Result<SvgPiece, ArcFailed> {
    let phi = phi_deg * DEG_TO_RAD;
    let (cos_phi, sin_phi) = (libm::cos(phi), libm::sin(phi));
    let (dx, dy) = ((p1[0] - p2[0]) / 2.0, (p1[1] - p2[1]) / 2.0);
    let x1 = cos_phi * dx + sin_phi * dy;
    let y1 = -sin_phi * dx + cos_phi * dy;
    let scale = divided(squared(x1)?, squared(rx)?)? + divided(squared(y1)?, squared(ry)?)?;
    let (rx, ry) = if scale > 1.0 {
        (rx * scale.sqrt(), ry * scale.sqrt())
    } else {
        (rx, ry)
    };
    let factor = if scale >= 1.0 - ARC_FIT_TOL {
        0.0
    } else {
        center_factor(rx, ry, x1, y1)?
    };
    let factor = if large == sweep { -factor } else { factor };
    let (cx1, cy1) = (factor * rx * y1 / ry, -factor * ry * x1 / rx);
    let center = [
        cos_phi * cx1 - sin_phi * cy1 + (p1[0] + p2[0]) / 2.0,
        sin_phi * cx1 + cos_phi * cy1 + (p1[1] + p2[1]) / 2.0,
    ];
    let from = [(x1 - cx1) / rx, (y1 - cy1) / ry];
    let theta1 = angle([1.0, 0.0], from);
    let mut dtheta = angle(from, [(-x1 - cx1) / rx, (-y1 - cy1) / ry]);
    if !sweep && dtheta > 0.0 {
        dtheta -= 360.0;
    } else if sweep && dtheta < 0.0 {
        dtheta += 360.0;
    }
    Ok(SvgPiece::Arc {
        start: p1,
        end: p2,
        center,
        rx,
        ry,
        phi_deg,
        theta1_deg: theta1,
        dtheta_deg: dtheta,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn center(piece: &SvgPiece) -> Point {
        match piece {
            SvgPiece::Arc { center, .. } => *center,
            _ => [f64::NAN; 2],
        }
    }

    #[test]
    fn radii_that_reach_the_endpoint_center_on_the_chord_midpoint() {
        let piece = arc_piece([[0.0, 0.0], [2.0, 0.0]], [0.5, 0.5], 0.0, false, true);
        assert_eq!(piece.map(|piece| center(&piece)), Ok([1.0, 0.0]));
    }

    #[test]
    fn an_overflowing_square_fails_as_python_raised() {
        let piece = arc_piece([[0.0, 0.0], [1e300, 0.0]], [1.0, 1.0], 0.0, false, true);
        assert_eq!(piece, Err(ArcFailed));
    }

    #[test]
    fn a_radius_whose_square_underflows_divides_by_zero() {
        let piece = arc_piece([[0.0, 0.0], [1.0, 0.0]], [1e-200, 1.0], 0.0, false, true);
        assert_eq!(piece, Err(ArcFailed));
    }
}
