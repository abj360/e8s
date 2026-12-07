//! picks --- spatial picks of spots: the distance Python's `math.dist` gives, and `near`
//!
//! Contains:
//!     distance(): returns the Euclidean distance of two points, rounded as `math.dist` rounds it
//!     near(): picks the points at most a radius from a point, in their order

/// The smallest positive normal double, which scales subnormal coordinates up to normals.
const SMALLEST_NORMAL: f64 = f64::MIN_POSITIVE;
/// The binary exponent below which `2^-exponent` overflows a double.
const LOWEST_SCALABLE_EXPONENT: i32 = -1023;

/// Holds a double-length value: its rounded sum and the rounding error left over.
#[derive(Clone, Copy)]
struct DoubleLength {
    hi: f64,
    lo: f64,
}

/// Adds two doubles exactly, as their rounded sum and its error; `a` is the larger.
fn fast_sum(a: f64, b: f64) -> DoubleLength {
    let hi = a + b;
    DoubleLength {
        hi,
        lo: (a - hi) + b,
    }
}

/// Multiplies two doubles exactly, as their rounded product and its error, through a correctly
/// rounded fused multiply-add.
fn exact_product(x: f64, y: f64) -> DoubleLength {
    let hi = x * y;
    DoubleLength {
        hi,
        lo: libm::fma(x, y, -hi),
    }
}

/// Returns the length of a two-component vector with non-negative finite components, as
/// CPython's `vector_norm` computes it: scaled to a power of two, squared and summed in double
/// length, then corrected once by the derivative of the square root.
fn norm_of_finite(components: [f64; 2], max: f64) -> f64 {
    let (_, max_exponent) = libm::frexp(max);
    if max_exponent < LOWEST_SCALABLE_EXPONENT {
        let scaled = components.map(|value| value / SMALLEST_NORMAL);
        return SMALLEST_NORMAL * norm_of_finite(scaled, max / SMALLEST_NORMAL);
    }
    let scale = libm::ldexp(1.0, -max_exponent);
    let (mut sum, mut low_products, mut low_sums) = (1.0, 0.0, 0.0);
    for value in components {
        let square = exact_product(value * scale, value * scale);
        let added = fast_sum(sum, square.hi);
        sum = added.hi;
        low_products += square.lo;
        low_sums += added.lo;
    }
    let mut root = libm::sqrt(sum - 1.0 + (low_products + low_sums));
    let square = exact_product(-root, root);
    let added = fast_sum(sum, square.hi);
    sum = added.hi;
    low_products += square.lo;
    low_sums += added.lo;
    let error = sum - 1.0 + (low_products + low_sums);
    root += error / (2.0 * root);
    root / scale
}

/// Returns the Euclidean distance of two points, rounded as Python's `math.dist` rounds it.
///
/// An infinite difference gives infinity, else a NaN one gives NaN.
#[must_use]
pub fn distance(p: [f64; 2], q: [f64; 2]) -> f64 {
    let mut max = 0.0_f64;
    let mut has_nan = false;
    let mut components = [0.0; 2];
    for (component, (pi, qi)) in components.iter_mut().zip(p.into_iter().zip(q)) {
        let difference = (pi - qi).abs();
        *component = difference;
        has_nan |= difference.is_nan();
        if difference > max {
            max = difference;
        }
    }
    if max.is_infinite() {
        return max;
    }
    if has_nan {
        return f64::NAN;
    }
    if max == 0.0 {
        return max;
    }
    norm_of_finite(components, max)
}

/// Picks the points at most `radius` from `center`, as `math.dist(point, center) <= radius`
/// picks them, in their order.
///
/// Returns the indices of the picked points.
#[must_use]
pub fn near(points: &[[f64; 2]], center: [f64; 2], radius: f64) -> Vec<usize> {
    points
        .iter()
        .enumerate()
        .filter(|&(_, &point)| distance(point, center) <= radius)
        .map(|(index, _)| index)
        .collect()
}
