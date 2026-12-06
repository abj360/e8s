//! predicates --- exact orientation of three points, and the segment and angle tests built on it
//!
//! `orientation()` first evaluates the determinant in doubles with a proven error bound, the
//! filter every robust geometry library uses; only an uncertain or overflowed case is decided
//! exactly, by summing the six coordinate products as integers. Every answer is exact except
//! where products underflow: the filter's shortcuts return the sign of the rounded determinant
//! when one of its two products is zero or the two have opposite signs, so a triangle whose
//! products both underflow to zero (sides under about 1e-154 m) is collinear. GEOS's
//! double-double orientation answers differently there: on 60,000 seeded triangles with sides
//! near 1e-154 m, 629 that GEOS refused were accepted and 28 that it accepted were refused.
//!
//! Contains:
//!     Turn: the side of a directed line a point lies on
//!     orientation(): returns the side of the line from `a` to `b` that `c` lies on, exactly
//!     SegmentMeet: how two segments meet: not at all, crossing, at one point or overlapping
//!     meet(): classifies how two segments meet
//!     meet_in_boxes(): classifies how two segments whose boxes meet meet
//!     in_envelope(): tells whether a point lies in the bounding box of a segment
//!     angle_order(): orders two directions out of a common point by their angle

use std::cmp::Ordering;

use super::numeric::Point;

/// Shewchuk's bound on the relative error of the double determinant, `(3 + 16 eps) eps`.
const ORIENTATION_ERROR_BOUND: f64 = (3.0 + 16.0 * f64::EPSILON / 2.0) * (f64::EPSILON / 2.0);
/// The smallest error bound the one-side shortcut trusts, far above the products that underflow.
const SURE_SIDE_FLOOR: f64 = 1e-250;
/// The 64-bit words that hold the widest exact sum of six coordinate products: the products'
/// exponents span at most 4,090 bits, plus 106 bits of mantissa and room for carries.
const EXACT_WORDS: usize = 72;
const WORD_BITS: i32 = 64;
const MANTISSA_BITS: u64 = 52;
const EXPONENT_MASK: u64 = 0x7ff;
const EXPONENT_BIAS: i32 = 1075;
const SUBNORMAL_EXPONENT: i32 = -1074;

/// The side of a directed line a point lies on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Turn {
    /// To the left: the three points turn counter-clockwise.
    Left,
    /// On the line.
    Collinear,
    /// To the right: the three points turn clockwise.
    Right,
}

impl Turn {
    fn of(det: f64) -> Self {
        if det > 0.0 {
            Self::Left
        } else if det < 0.0 {
            Self::Right
        } else {
            Self::Collinear
        }
    }

    fn sign(self) -> i8 {
        match self {
            Self::Left => 1,
            Self::Collinear => 0,
            Self::Right => -1,
        }
    }
}

/// Returns the side of the line from `a` to `b` that `c` lies on, from the sign of
/// `(ax - cx)(by - cy) - (ay - cy)(bx - cx)`; finite inputs never overflow it.
#[must_use]
#[inline]
pub fn orientation(a: Point, b: Point, c: Point) -> Turn {
    let left = (a[0] - c[0]) * (b[1] - c[1]);
    let right = (a[1] - c[1]) * (b[0] - c[0]);
    if !(left.is_finite() && right.is_finite()) {
        return exact_orientation(a, b, c);
    }
    let det = left - right;
    let sum = if left > 0.0 {
        if right <= 0.0 {
            return Turn::of(det);
        }
        left + right
    } else if left < 0.0 {
        if right >= 0.0 {
            return Turn::of(det);
        }
        -left - right
    } else {
        return Turn::of(det);
    };
    let bound = ORIENTATION_ERROR_BOUND * sum;
    if det >= bound || -det >= bound {
        return Turn::of(det);
    }
    exact_orientation(a, b, c)
}

/// A double split into `sign * mantissa * 2**exponent`, with an integer mantissa.
#[derive(Clone, Copy)]
struct Parts {
    negative: bool,
    mantissa: u64,
    exponent: i32,
}

/// Splits a nonzero double into its sign, integer mantissa and binary exponent; None for zero.
fn parts(value: f64) -> Option<Parts> {
    if value == 0.0 {
        return None;
    }
    let bits = value.to_bits();
    let biased = (bits >> MANTISSA_BITS) & EXPONENT_MASK;
    let fraction = bits & ((1 << MANTISSA_BITS) - 1);
    let (mantissa, exponent) = if biased == 0 {
        (fraction, SUBNORMAL_EXPONENT)
    } else {
        let biased = i32::try_from(biased).unwrap_or(0);
        (fraction | (1 << MANTISSA_BITS), biased - EXPONENT_BIAS)
    };
    Some(Parts {
        negative: value.is_sign_negative(),
        mantissa,
        exponent,
    })
}

/// One exact product `sign * mantissa * 2**exponent` with a mantissa of up to 106 bits.
#[derive(Clone, Copy)]
struct Product {
    negative: bool,
    mantissa: u128,
    exponent: i32,
}

/// Returns the exact product of two doubles, negated when `negate`; None when either is zero.
fn product(x: f64, y: f64, negate: bool) -> Option<Product> {
    let (x, y) = (parts(x)?, parts(y)?);
    Some(Product {
        negative: x.negative ^ y.negative ^ negate,
        mantissa: u128::from(x.mantissa) * u128::from(y.mantissa),
        exponent: x.exponent + y.exponent,
    })
}

/// Adds `value * 2**shift` into a little-endian sum of 64-bit words.
fn add_shifted(sum: &mut [u64; EXACT_WORDS], value: u128, shift: i32) {
    let word = usize::try_from(shift / WORD_BITS).unwrap_or(EXACT_WORDS);
    let bit = shift % WORD_BITS;
    let low = u64::try_from(value & u128::from(u64::MAX)).unwrap_or(0);
    let high = u64::try_from(value >> WORD_BITS).unwrap_or(0);
    let pieces = if bit == 0 {
        [low, high, 0]
    } else {
        [
            low << bit,
            (high << bit) | (low >> (WORD_BITS - bit)),
            high >> (WORD_BITS - bit),
        ]
    };
    let mut carry = 0_u64;
    for (offset, slot) in sum.iter_mut().skip(word).enumerate() {
        let piece = pieces.get(offset).copied().unwrap_or(0);
        if piece == 0 && carry == 0 && offset >= pieces.len() {
            break;
        }
        let (partial, first) = slot.overflowing_add(piece);
        let (total, second) = partial.overflowing_add(carry);
        *slot = total;
        carry = u64::from(first) + u64::from(second);
    }
}

/// Decides the orientation exactly: the determinant expands into six products of input
/// coordinates, `ax*by - ax*cy - cx*by - ay*bx + ay*cx + cy*bx`, summed as integers.
#[cold]
#[inline(never)]
fn exact_orientation(a: Point, b: Point, c: Point) -> Turn {
    let terms = [
        product(a[0], b[1], false),
        product(a[0], c[1], true),
        product(c[0], b[1], true),
        product(a[1], b[0], true),
        product(a[1], c[0], false),
        product(c[1], b[0], false),
    ];
    let Some(lowest) = terms.iter().flatten().map(|term| term.exponent).min() else {
        return Turn::Collinear;
    };
    let (mut positive, mut negative) = ([0_u64; EXACT_WORDS], [0_u64; EXACT_WORDS]);
    for term in terms.iter().flatten() {
        let target = if term.negative {
            &mut negative
        } else {
            &mut positive
        };
        add_shifted(target, term.mantissa, term.exponent - lowest);
    }
    match positive.iter().rev().cmp(negative.iter().rev()) {
        Ordering::Greater => Turn::Left,
        Ordering::Less => Turn::Right,
        Ordering::Equal => Turn::Collinear,
    }
}

/// How two segments meet.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SegmentMeet {
    /// They share no point.
    Apart,
    /// They cross at one point inside both.
    Cross,
    /// They share exactly this point, an endpoint of at least one of them.
    Touch(Point),
    /// They are collinear and share more than one point.
    Overlap,
}

/// Tells whether `p` lies in the closed bounding box of the segment from `a` to `b`.
#[must_use]
pub fn in_envelope(p: Point, a: Point, b: Point) -> bool {
    p[0] >= a[0].min(b[0])
        && p[0] <= a[0].max(b[0])
        && p[1] >= a[1].min(b[1])
        && p[1] <= a[1].max(b[1])
}

/// Tells whether the bounding boxes of the segments `p1`-`p2` and `q1`-`q2` share no point.
fn boxes_apart(p1: Point, p2: Point, q1: Point, q2: Point) -> bool {
    p1[0].max(p2[0]) < q1[0].min(q2[0])
        || q1[0].max(q2[0]) < p1[0].min(p2[0])
        || p1[1].max(p2[1]) < q1[1].min(q2[1])
        || q1[1].max(q2[1]) < p1[1].min(p2[1])
}

/// Classifies how the segment from `p1` to `p2` meets the one from `q1` to `q2`, both of
/// non-zero length, from the four exact orientations of each end against the other segment.
#[must_use]
#[inline]
pub fn meet(p1: Point, p2: Point, q1: Point, q2: Point) -> SegmentMeet {
    if boxes_apart(p1, p2, q1, q2) {
        return SegmentMeet::Apart;
    }
    meet_in_boxes(p1, p2, q1, q2)
}

/// Tells whether `q1` and `q2` surely lie strictly on one side of the line from `p1` to `p2`:
/// both determinants `(p2 - p1) x (q - p1)` pass the filter's error bound with one sign. A
/// sure answer is the exact one. Bounds under `SURE_SIDE_FLOOR` say nothing, so products near
/// underflow are left to `orientation()` and its shortcuts.
#[inline]
fn surely_one_side(p1: Point, p2: Point, q1: Point, q2: Point) -> bool {
    let (dx, dy) = (p2[0] - p1[0], p2[1] - p1[1]);
    let side = |q: Point| {
        let (left, right) = (dx * (q[1] - p1[1]), dy * (q[0] - p1[0]));
        (
            left - right,
            ORIENTATION_ERROR_BOUND * (left.abs() + right.abs()),
        )
    };
    let ((d1, b1), (d2, b2)) = (side(q1), side(q2));
    let sure = b1 >= SURE_SIDE_FLOOR && b2 >= SURE_SIDE_FLOOR && b1.is_finite() && b2.is_finite();
    sure && ((d1 > b1 && d2 > b2) || (d1 < -b1 && d2 < -b2))
}

/// Classifies how two segments whose bounding boxes meet meet, as `meet()` does.
#[must_use]
#[inline]
pub fn meet_in_boxes(p1: Point, p2: Point, q1: Point, q2: Point) -> SegmentMeet {
    if surely_one_side(p1, p2, q1, q2) || surely_one_side(q1, q2, p1, p2) {
        return SegmentMeet::Apart;
    }
    let pq1 = orientation(p1, p2, q1).sign();
    let pq2 = orientation(p1, p2, q2).sign();
    if pq1 * pq2 > 0 {
        return SegmentMeet::Apart;
    }
    let qp1 = orientation(q1, q2, p1).sign();
    let qp2 = orientation(q1, q2, p2).sign();
    if qp1 * qp2 > 0 {
        return SegmentMeet::Apart;
    }
    if pq1 == 0 && pq2 == 0 && qp1 == 0 && qp2 == 0 {
        return collinear_meet(p1, p2, q1, q2);
    }
    if pq1 != 0 && pq2 != 0 && qp1 != 0 && qp2 != 0 {
        return SegmentMeet::Cross;
    }
    let at = if p1 == q1 || p1 == q2 {
        p1
    } else if p2 == q1 || p2 == q2 {
        p2
    } else if pq1 == 0 {
        q1
    } else if pq2 == 0 {
        q2
    } else if qp1 == 0 {
        p1
    } else {
        p2
    };
    SegmentMeet::Touch(at)
}

/// Classifies two collinear segments whose boxes meet: by which ends lie in the other's box.
#[cold]
fn collinear_meet(p1: Point, p2: Point, q1: Point, q2: Point) -> SegmentMeet {
    let q1_in_p = in_envelope(q1, p1, p2);
    let q2_in_p = in_envelope(q2, p1, p2);
    let p1_in_q = in_envelope(p1, q1, q2);
    let p2_in_q = in_envelope(p2, q1, q2);
    if (q1_in_p && q2_in_p) || (p1_in_q && p2_in_q) {
        return SegmentMeet::Overlap;
    }
    let ends = [
        (q1_in_p && p1_in_q, q1, p1, q2_in_p || p2_in_q),
        (q1_in_p && p2_in_q, q1, p2, q2_in_p || p1_in_q),
        (q2_in_p && p1_in_q, q2, p1, q1_in_p || p2_in_q),
        (q2_in_p && p2_in_q, q2, p2, q1_in_p || p1_in_q),
    ];
    for (meets, q, p, more) in ends {
        if meets {
            return if q == p && !more {
                SegmentMeet::Touch(q)
            } else {
                SegmentMeet::Overlap
            };
        }
    }
    SegmentMeet::Apart
}

/// Returns 0 for a direction in the upper half-plane around `center` (or along +x), else 1.
fn half(center: Point, p: Point) -> u8 {
    if p[1] > center[1] || (p[1] == center[1] && p[0] > center[0]) {
        0
    } else {
        1
    }
}

/// Orders the directions from `center` to `u` and to `v` by their angle counter-clockwise from
/// +x; `Equal` means the two directions coincide. Neither point may equal `center`.
#[must_use]
pub fn angle_order(center: Point, u: Point, v: Point) -> Ordering {
    let (hu, hv) = (half(center, u), half(center, v));
    if hu != hv {
        return hu.cmp(&hv);
    }
    match orientation(center, u, v) {
        Turn::Left => Ordering::Less,
        Turn::Right => Ordering::Greater,
        Turn::Collinear => Ordering::Equal,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn orientation_signs_follow_the_turn() {
        assert_eq!(orientation([0.0, 0.0], [1.0, 0.0], [0.0, 1.0]), Turn::Left);
        assert_eq!(
            orientation([0.0, 0.0], [1.0, 0.0], [0.0, -1.0]),
            Turn::Right
        );
        assert_eq!(
            orientation([0.0, 0.0], [1.0, 0.0], [5.0, 0.0]),
            Turn::Collinear
        );
    }

    #[test]
    fn orientation_is_exact_near_collinear() {
        let (a, b) = ([0.5, 0.5], [12.0, 12.0]);
        let mut c = [24.0, 24.0];
        assert_eq!(orientation(a, b, c), Turn::Collinear);
        c[1] = f64::from_bits(c[1].to_bits() + 1);
        assert_eq!(orientation(a, b, c), Turn::Left);
        c[1] = f64::from_bits(24.0_f64.to_bits() - 1);
        assert_eq!(orientation(a, b, c), Turn::Right);
    }

    #[test]
    fn orientation_survives_overflowing_products() {
        let a = [-1e308, -1e308];
        let b = [1e308, 1e308];
        assert_eq!(orientation(a, b, [0.0, 0.0]), Turn::Collinear);
        assert_eq!(orientation(a, b, [0.0, 1e-300]), Turn::Left);
        assert_eq!(orientation(a, b, [1e-300, 0.0]), Turn::Right);
        assert_eq!(
            orientation([0.0, 0.0], [1e308, 0.0], [1e308, 1e308]),
            Turn::Left
        );
    }

    #[test]
    fn orientation_calls_an_underflowed_triangle_collinear() {
        let turn = orientation([0.0, 0.0], [1e-300, 0.0], [1e-300, 1e-300]);
        assert_eq!(turn, Turn::Collinear);
    }

    #[test]
    fn exact_orientation_handles_widely_spread_exponents() {
        let turn = exact_orientation([0.0, 0.0], [1e300, 1e-300], [1e-300, 5e-324]);
        assert_eq!(turn, Turn::Left);
        let flat = exact_orientation([1.0, 1.0], [3.0, 3.0], [-7.0, -7.0]);
        assert_eq!(flat, Turn::Collinear);
    }

    #[test]
    fn meet_classifies_crossings_touches_and_overlaps() {
        let o = [0.0, 0.0];
        assert_eq!(
            meet(o, [2.0, 2.0], [0.0, 2.0], [2.0, 0.0]),
            SegmentMeet::Cross
        );
        assert_eq!(
            meet(o, [2.0, 0.0], [1.0, 0.0], [1.0, 1.0]),
            SegmentMeet::Touch([1.0, 0.0])
        );
        assert_eq!(
            meet(o, [2.0, 0.0], [1.0, 0.0], [3.0, 0.0]),
            SegmentMeet::Overlap
        );
        assert_eq!(
            meet(o, [2.0, 0.0], [2.0, 0.0], [3.0, 0.0]),
            SegmentMeet::Touch([2.0, 0.0])
        );
        assert_eq!(
            meet(o, [1.0, 0.0], [2.0, 0.0], [3.0, 0.0]),
            SegmentMeet::Apart
        );
        assert_eq!(
            meet(o, [1.0, 1.0], [2.0, 0.0], [3.0, 1.0]),
            SegmentMeet::Apart
        );
    }

    #[test]
    fn one_side_shortcut_agrees_with_exact_orientations() {
        let mut seed = 7_u64;
        let mut next = || {
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            f64::from(u32::try_from(seed >> 40).unwrap_or(0)) / f64::from(1_u32 << 24)
        };
        let mut sure = 0;
        for round in 0..20_000 {
            let (p1, p2, q1) = ([next(), next()], [next(), next()], [next(), next()]);
            let q2 = if round % 2 == 0 {
                [next(), next()]
            } else {
                let along = next();
                [
                    p1[0] + along * (p2[0] - p1[0]),
                    p1[1] + along * (p2[1] - p1[1]),
                ]
            };
            if surely_one_side(p1, p2, q1, q2) {
                sure += 1;
                let (a, b) = (orientation(p1, p2, q1), orientation(p1, p2, q2));
                assert!(a == b && a != Turn::Collinear);
            }
        }
        assert!(sure > 4_000);
        let tiny = [[0.0, 0.0], [1e-300, 0.0], [0.0, 1e-300], [1e-300, 1e-300]];
        assert!(!surely_one_side(tiny[0], tiny[1], tiny[2], tiny[3]));
    }

    #[test]
    fn angle_order_sorts_directions_counter_clockwise_from_east() {
        let c = [0.0, 0.0];
        assert_eq!(angle_order(c, [1.0, 0.0], [0.0, 1.0]), Ordering::Less);
        assert_eq!(angle_order(c, [0.0, -1.0], [-1.0, 0.0]), Ordering::Greater);
        assert_eq!(angle_order(c, [-1.0, 0.0], [0.0, -1.0]), Ordering::Less);
        assert_eq!(angle_order(c, [2.0, 2.0], [1.0, 1.0]), Ordering::Equal);
    }
}
