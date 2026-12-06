//! numeric --- the array rules the curve port keeps from numpy and CPython, element by element
//!
//! Contains:
//!     Point: a point or vector on the stage plane, `[x, y]` in meters
//!     DEG_TO_RAD: the factor `np.radians` and `math.radians` multiply degrees by
//!     power(): raises a base to an exponent, squaring exactly as numpy does for `** 2`
//!     linspace(): returns evenly spaced values as `np.linspace` computes them
//!     linspace_value(): returns one of those values, with no allocation
//!     interp(): interpolates one value as `np.interp` does, edge rules included
//!     index_at_or_below(): returns the last index whose value is at most a key
//!     clip(): clamps a value as `np.clip` does
//!     remainder(): returns the remainder with the divisor's sign, as `np.mod` does
//!     norm(): returns a vector's length as `np.linalg.norm` computes it
//!     dist(): returns the distance between two points as `math.dist` computes it
//!     cumulative(): returns 0 then the running sums of the piece lengths of a point list
//!     unique_sorted(): sorts values and drops repeats, as `np.unique` does
//!     is_finite_point(): tells whether both coordinates of a point are finite

use std::f64::consts::PI;

use super::alloc::{push, vec_for};
use crate::base::CoreResult;

/// A point or vector on the stage plane, `[x, y]` in meters.
pub type Point = [f64; 2];

/// The factor `np.radians` and `math.radians` multiply degrees by.
pub const DEG_TO_RAD: f64 = PI / 180.0;

/// Raises `base` to `exponent` with numpy's exact shortcuts: `** 2` is `base * base`, `** 0.5`
/// is the square root, `** 1` is the base and `** 0` is 1; any other exponent uses `libm::pow`.
#[must_use]
pub fn power(base: f64, exponent: f64) -> f64 {
    if exponent == 2.0 {
        base * base
    } else if exponent == 1.0 {
        base
    } else if exponent == 0.0 {
        1.0
    } else if exponent == 0.5 {
        base.sqrt()
    } else if exponent == -1.0 {
        1.0 / base
    } else {
        libm::pow(base, exponent)
    }
}

/// Returns value `index` of `count` evenly spaced values from `start` to `stop`, as
/// `np.linspace` computes it: `index * step + start`, the last value `stop`.
#[must_use]
pub fn linspace_value(start: f64, stop: f64, count: usize, index: usize) -> f64 {
    if count <= 1 {
        return start;
    }
    if index + 1 == count {
        return stop;
    }
    let div = (count - 1) as f64;
    let delta = stop - start;
    let step = delta / div;
    let index = index as f64;
    if step == 0.0 {
        index / div * delta + start
    } else {
        index * step + start
    }
}

/// Returns `count` evenly spaced values from `start` to `stop`, as `np.linspace` computes them:
/// `i * step + start`, with the last value set to `stop`.
#[must_use]
pub fn linspace(start: f64, stop: f64, count: usize) -> Vec<f64> {
    (0..count)
        .map(|index| linspace_value(start, stop, count, index))
        .collect()
}

/// Returns the last index whose value is at most `key` in nondecreasing `values`, or None when
/// every value is above it; `np.searchsorted(values, key, side="right") - 1`.
#[must_use]
pub fn index_at_or_below(values: &[f64], key: f64) -> Option<usize> {
    values.partition_point(|value| *value <= key).checked_sub(1)
}

/// Interpolates `x` in the table `xp` to `fp` as `np.interp` does.
///
/// Below the first node it returns `fp[0]`, above the last `fp[-1]`. On a node, or on the
/// last node of a run of equal nodes, it returns that node's value without the formula. Inside
/// a piece it computes `slope * (x - xp[j]) + fp[j]` with a separate multiply and add, and
/// falls back to the far node when that is NaN. A NaN `x` comes back as NaN.
#[must_use]
pub fn interp(x: f64, xp: &[f64], fp: &[f64]) -> f64 {
    if x.is_nan() {
        return x;
    }
    let (Some(first), Some(last)) = (fp.first(), fp.last()) else {
        return f64::NAN;
    };
    let Some(j) = index_at_or_below(xp, x) else {
        return *first;
    };
    let (Some(&x0), Some(&y0)) = (xp.get(j), fp.get(j)) else {
        return *last;
    };
    let (Some(&x1), Some(&y1)) = (xp.get(j + 1), fp.get(j + 1)) else {
        return if x > x0 { *last } else { y0 };
    };
    if x0 == x {
        return y0;
    }
    let slope = (y1 - y0) / (x1 - x0);
    let value = slope * (x - x0) + y0;
    if !value.is_nan() {
        return value;
    }
    let value = slope * (x - x1) + y1;
    if value.is_nan() && y0 == y1 {
        y0
    } else {
        value
    }
}

/// Clamps `value` into `[low, high]` as `np.clip` does: NaN stays NaN, and a value equal to a
/// bound comes back as that bound.
#[must_use]
pub fn clip(value: f64, low: f64, high: f64) -> f64 {
    if value.is_nan() {
        return value;
    }
    let raised = if value > low { value } else { low };
    if raised < high { raised } else { high }
}

/// Returns the remainder of `value / divisor` with the divisor's sign, as `np.mod` does; an
/// exact zero remainder is `+0.0` for a positive divisor.
#[must_use]
pub fn remainder(value: f64, divisor: f64) -> f64 {
    let rest = libm::fmod(value, divisor);
    if divisor == 0.0 {
        return rest;
    }
    if rest == 0.0 {
        return libm::copysign(0.0, divisor);
    }
    if (divisor < 0.0) == (rest < 0.0) {
        rest
    } else {
        rest + divisor
    }
}

/// Returns a vector's length as `np.linalg.norm` computes it: `sqrt(x * x + y * y)`.
#[must_use]
pub fn norm(vector: Point) -> f64 {
    let [x, y] = vector;
    (x * x + y * y).sqrt()
}

/// The exponent of `frexp` below which scaling by a power of two would overflow.
const SUBNORMAL_EXPONENT: i32 = -1023;

/// Veltkamp's splitter, 2**27 + 1: it cuts a double into two halves of 26 bits.
const SPLITTER: f64 = 134_217_729.0;

/// Splits `x` into a high and a low half whose products with another half are exact.
fn split(x: f64) -> (f64, f64) {
    let t = x * SPLITTER;
    let high = t - (t - x);
    (high, x - high)
}

/// Splits `a * b` into its rounded product and the exact error of that rounding, by Dekker's
/// TwoProduct: the same pair CPython's `dl_mul` gets from a fused multiply-add, without one.
fn exact_product(a: f64, b: f64) -> (f64, f64) {
    let product = a * b;
    let (a_high, a_low) = split(a);
    let (b_high, b_low) = split(b);
    let error = a_low * b_low - (((product - a_high * b_high) - a_low * b_high) - a_high * b_low);
    (product, error)
}

/// Splits `a + b`, where `|a| >= |b|`, into its rounded sum and the exact error of it.
fn exact_sum(a: f64, b: f64) -> (f64, f64) {
    let high = a + b;
    (high, (a - high) + b)
}

/// Returns the length of a vector of non-negative parts as CPython's `vector_norm` computes
/// it: scaled, squared and summed without loss, then corrected once.
fn vector_norm(parts: [f64; 2], max: f64) -> f64 {
    if max.is_infinite() {
        return max;
    }
    if parts.iter().any(|part| part.is_nan()) {
        return f64::NAN;
    }
    if max == 0.0 {
        return max;
    }
    let (_, exponent) = libm::frexp(max);
    if exponent < SUBNORMAL_EXPONENT {
        let scaled = parts.map(|part| part / f64::MIN_POSITIVE);
        return f64::MIN_POSITIVE * vector_norm(scaled, max / f64::MIN_POSITIVE);
    }
    let scale = libm::ldexp(1.0, -exponent);
    let (mut csum, mut frac1, mut frac2) = (1.0, 0.0, 0.0);
    for part in parts {
        let x = part * scale;
        let (square, square_error) = exact_product(x, x);
        let (sum, sum_error) = exact_sum(csum, square);
        csum = sum;
        frac1 += square_error;
        frac2 += sum_error;
    }
    let mut h = (csum - 1.0 + (frac1 + frac2)).sqrt();
    let (square, square_error) = exact_product(-h, h);
    let (sum, sum_error) = exact_sum(csum, square);
    frac1 += square_error;
    frac2 += sum_error;
    let x = sum - 1.0 + (frac1 + frac2);
    h += x / (2.0 * h);
    h / scale
}

/// Returns the distance from `p` to `q` as CPython's `math.dist` computes it.
#[must_use]
pub fn dist(p: Point, q: Point) -> f64 {
    let parts = [(p[0] - q[0]).abs(), (p[1] - q[1]).abs()];
    let max = parts
        .iter()
        .fold(0.0, |max: f64, part| if *part > max { *part } else { max });
    vector_norm(parts, max)
}

/// Returns 0 then the running sums of the lengths of the pieces between consecutive points.
///
/// # Errors
///
/// Returns the out-of-memory error when the sums cannot be reserved.
pub fn cumulative(points: &[Point]) -> CoreResult<Vec<f64>> {
    const WHAT: &str = "running lengths";
    let mut sums = vec_for(points.len().max(1), WHAT)?;
    let mut total = 0.0;
    push(&mut sums, total, WHAT)?;
    for pair in points.windows(2) {
        if let [a, b] = pair {
            total += norm([b[0] - a[0], b[1] - a[1]]);
            push(&mut sums, total, WHAT)?;
        }
    }
    Ok(sums)
}

/// Sorts values and drops exact repeats, as `np.unique` does.
#[must_use]
pub fn unique_sorted(mut values: Vec<f64>) -> Vec<f64> {
    values.sort_unstable_by(f64::total_cmp);
    values.dedup_by(|later, earlier| later == earlier);
    values
}

/// Tells whether both coordinates of a point are finite.
#[must_use]
pub fn is_finite_point(point: Point) -> bool {
    point[0].is_finite() && point[1].is_finite()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn linspace_sets_the_last_value_to_stop() {
        assert_eq!(linspace(0.0, 1.0, 5), vec![0.0, 0.25, 0.5, 0.75, 1.0]);
        assert_eq!(linspace(0.3, 0.3, 3), vec![0.3, 0.3, 0.3]);
        assert_eq!(linspace(2.0, 5.0, 1), vec![2.0]);
        assert!(linspace(0.0, 1.0, 0).is_empty());
    }

    #[test]
    fn interp_keeps_the_edge_rules() {
        let xp = [0.0, 1.0, 1.0, 3.0];
        let fp = [0.0, 10.0, 20.0, 40.0];
        assert_eq!(interp(-1.0, &xp, &fp), 0.0);
        assert_eq!(interp(4.0, &xp, &fp), 40.0);
        assert_eq!(interp(3.0, &xp, &fp), 40.0);
        assert_eq!(interp(1.0, &xp, &fp), 20.0);
        assert_eq!(interp(2.0, &xp, &fp), 30.0);
        assert!(interp(f64::NAN, &xp, &fp).is_nan());
    }

    #[test]
    fn remainder_takes_the_divisor_sign() {
        assert_eq!(remainder(-1.0, 4.0), 3.0);
        assert_eq!(remainder(9.0, 4.0), 1.0);
        assert!(remainder(-8.0, 4.0).is_sign_positive());
        assert!(remainder(f64::INFINITY, 4.0).is_nan());
    }

    #[test]
    fn clip_returns_the_bound_it_meets() {
        assert_eq!(clip(-2.0, 0.0, 1.0), 0.0);
        assert!(clip(-0.0, 0.0, 1.0).is_sign_positive());
        assert_eq!(clip(5.0, 0.0, 1.0), 1.0);
        assert!(clip(f64::NAN, 0.0, 1.0).is_nan());
    }

    #[test]
    fn dist_is_correctly_rounded_where_the_plain_formula_is_not() {
        assert_eq!(dist([0.0, 0.0], [3.0, 4.0]), 5.0);
        assert_eq!(dist([0.0, 0.0], [1e-320, 0.0]), 1e-320);
        assert_eq!(dist([1e308, 0.0], [-1e308, 0.0]), f64::INFINITY);
        assert_eq!(dist([0.0, 0.0], [1e200, 1e200]), 1.414_213_562_373_095e200);
    }

    /// Builds a float of either sign with random mantissa bits and a binary exponent in
    /// [-450, 450]: the split cannot overflow, and the product's rounding error stays a normal
    /// float, so it is exact (a subnormal error loses bits with any method).
    fn spread(bits: u64) -> f64 {
        let exponent = (bits >> 52) % 901 + 1023 - 450;
        f64::from_bits((bits & 0x800F_FFFF_FFFF_FFFF) | (exponent << 52))
    }

    #[test]
    fn exact_product_matches_the_fused_error_free_product() {
        let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
        for _ in 0..1_000_000 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let a = spread(state);
            let b = spread(state.rotate_left(29));
            let high = a * b;
            assert_eq!(exact_product(a, b), (high, libm::fma(a, b, -high)));
        }
    }

    #[test]
    fn unique_sorted_drops_repeats() {
        assert_eq!(unique_sorted(vec![3.0, 1.0, 3.0, 2.0]), vec![1.0, 2.0, 3.0]);
    }
}
