//! font_strokes --- samples font stroke path data into points for measuring
//!
//! Contains:
//!     SAMPLES_PER_PIECE: the points sampled on each drawn piece of a stroke
//!     sample_subpaths(): samples parsed subpaths into points, 9 per drawn piece
//!     stroke_length(): measures the polyline length of sampled points
//!     pairwise_sum(): sums values in numpy's pairwise order

use super::numeric::{Point, linspace};
use super::svg::Subpath;

/// The points sampled on each drawn piece of a stroke.
pub const SAMPLES_PER_PIECE: usize = 9;
/// numpy sums blocks of up to this many values with eight running partial sums.
const PAIRWISE_BLOCK: usize = 128;
/// The partial sums numpy keeps inside one block.
const UNROLL: usize = 8;

/// Samples parsed subpaths into points, 9 per drawn piece; a bare move gives no points.
#[must_use]
pub fn sample_subpaths(subpaths: &[Subpath]) -> Vec<Vec<Point>> {
    let parameters = linspace(0.0, 1.0, SAMPLES_PER_PIECE);
    subpaths
        .iter()
        .map(|subpath| {
            subpath
                .pieces
                .iter()
                .flat_map(|piece| parameters.iter().map(|u| piece.evaluate(*u)))
                .collect()
        })
        .collect()
}

/// Sums values in numpy's pairwise order, so the total is the one `ndarray.sum` gives.
#[must_use]
pub fn pairwise_sum(values: &[f64]) -> f64 {
    let n = values.len();
    if n < UNROLL {
        return values.iter().fold(0.0, |total, value| total + value);
    }
    if n <= PAIRWISE_BLOCK {
        let mut partial = [0.0; UNROLL];
        partial.copy_from_slice(&values[..UNROLL]);
        let whole = n - n % UNROLL;
        for block in values[UNROLL..whole].as_chunks::<UNROLL>().0 {
            for (sum, value) in partial.iter_mut().zip(block) {
                *sum += value;
            }
        }
        let [a, b, c, d, e, f, g, h] = partial;
        let total = ((a + b) + (c + d)) + ((e + f) + (g + h));
        return values[whole..]
            .iter()
            .fold(total, |total, value| total + value);
    }
    let half = n / 2;
    let half = half - half % UNROLL;
    pairwise_sum(&values[..half]) + pairwise_sum(&values[half..])
}

/// Measures the polyline length of sampled points, as the sum of the gaps between neighbors.
#[must_use]
pub fn stroke_length(points: &[Point]) -> f64 {
    if points.len() < 2 {
        return 0.0;
    }
    let gaps: Vec<f64> = points
        .windows(2)
        .map(|pair| libm::hypot(pair[1][0] - pair[0][0], pair[1][1] - pair[0][1]))
        .collect();
    pairwise_sum(&gaps)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pairwise_sum_keeps_numpy_blocks() {
        let values: Vec<f64> = (0..300).map(|i| f64::from(i) * 0.1 + 1e15).collect();
        let half = pairwise_sum(&values[..144]) + pairwise_sum(&values[144..]);
        assert_eq!(pairwise_sum(&values), half);
        assert_eq!(pairwise_sum(&[1.0, 2.0, 3.0]), 6.0);
    }

    #[test]
    fn a_three_four_stroke_measures_five() {
        assert_eq!(stroke_length(&[[0.0, 0.0], [3.0, 4.0]]), 5.0);
        assert_eq!(stroke_length(&[[1.0, 1.0]]), 0.0);
    }
}
