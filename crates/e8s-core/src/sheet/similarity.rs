//! similarity --- fits the least-squares similarity between two sets of matched sheet points
//!
//! The fit is Umeyama's: the rotation, uniform scale and translation that best map the source
//! landmarks onto the target ones, keeping handedness. In two dimensions it has a closed form.
//! The covariance `C` of the centred landmarks splits into a rotation part `[[p, -q], [q, p]]`
//! and a reflection part `[[r, s], [s, -r]]`; with `A = hypot(p, q)` and `B = hypot(r, s)`, the
//! singular values of `C` are `A + B` and `|A - B|`, and its SVD's two orthogonal factors
//! reflect between them exactly when `A < B`. Whatever signs an SVD gives its singular vectors,
//! and whichever it picks for a zero singular value, the fitted linear map is
//! `2 * [[p, -q], [q, p]] / spread`. A set is refused as mirrored when `A < B` and the smaller
//! singular value passes `RANK_ONE_RATIO` of the larger; below that, a mirror is rounding noise
//! of collinear landmarks, which have no handedness.
//!
//! The checks run in the order the Python fit ran them: count, finiteness, then the spread of
//! the source and of the target. Means sum each column in row order and spreads sum the squared
//! deviations in numpy's pairwise order, so the spread compared with `SPREAD_TOL` is the one
//! `((points - mean) ** 2).sum() / n` gave. Any overflow, where numpy raised its floating point
//! error, refuses the fit with NOT_FINITE.
//!
//! Contains:
//!     MIN_SHARED_LANDMARKS: the fewest matched landmarks a fit takes
//!     SPREAD_TOL: the mean squared spread below which landmarks sit on top of each other
//!     RANK_ONE_RATIO: the share of the larger singular value a mirrored set's smaller one must
//!         pass to be refused
//!     similarity_fit(): fits the least-squares similarity between matched points, refusing
//!         reflections and degenerate input

use crate::base::{CoreError, CoreResult, ErrorCode, ErrorKind};
use crate::geo::affine::Matrix;
use crate::geo::font_strokes::pairwise_sum_by;
use crate::geo::numeric::Point;

/// The fewest matched landmarks a fit takes.
pub const MIN_SHARED_LANDMARKS: usize = 2;
/// The mean squared spread, in square meters, below which landmarks sit on top of each other.
pub const SPREAD_TOL: f64 = 1e-12;
/// The share of the larger singular value a mirrored set's smaller one must pass to be refused.
pub const RANK_ONE_RATIO: f64 = 1e-9;
const OVERFLOW_HINT: &str = "use coordinates in meters on the sheet, well below 1e150";
const SPREAD_HINT: &str = "match two or more landmarks that are not on top of each other";

fn overflowed() -> CoreError {
    CoreError::new(
        ErrorKind::Geometry,
        ErrorCode::NotFinite,
        "similarity fit overflowed on these coordinates",
        OVERFLOW_HINT,
    )
}

/// The column means and the mean squared spread of one side's landmarks.
struct Side {
    mean: Point,
    spread: f64,
}

/// Returns each column's sum in row order, divided by the row count, as `mean(axis=0)` does.
fn column_means(points: &[Point]) -> Point {
    let mut sums = points.first().copied().unwrap_or([0.0, 0.0]);
    for point in points.iter().skip(1) {
        sums[0] += point[0];
        sums[1] += point[1];
    }
    let count = points.len() as f64;
    [sums[0] / count, sums[1] / count]
}

/// Measures one side's spread, refusing it when it overflows or the landmarks coincide.
fn side_of(points: &[Point], name: &'static str) -> CoreResult<Side> {
    let mean = column_means(points);
    let squared = |index: usize| {
        let deviation = points[index / 2][index % 2] - mean[index % 2];
        deviation * deviation
    };
    let spread = pairwise_sum_by(points.len() * 2, &squared) / points.len() as f64;
    if !spread.is_finite() {
        return Err(overflowed());
    }
    if spread < SPREAD_TOL {
        return Err(CoreError::new(
            ErrorKind::Geometry,
            ErrorCode::Degenerate,
            format!("{name} landmarks sit on top of each other"),
            SPREAD_HINT,
        )
        .with_context("side", name));
    }
    Ok(Side { mean, spread })
}

/// Validates matched landmarks in the Python fit's order and measures both sides.
fn checked_sides(src: &[Point], dst: &[Point]) -> CoreResult<(Side, Side)> {
    if src.len() != dst.len() {
        return Err(CoreError::new(
            ErrorKind::Geometry,
            ErrorCode::BadShape,
            "similarity fit needs two (N, 2) arrays of the same shape",
            "pass matched (N, 2) point arrays with the same N",
        ));
    }
    if src.len() < MIN_SHARED_LANDMARKS {
        return Err(CoreError::new(
            ErrorKind::Geometry,
            ErrorCode::TooFewPoints,
            "similarity fit needs at least two matched points",
            SPREAD_HINT,
        )
        .with_context("count", i64::try_from(src.len()).unwrap_or(i64::MAX)));
    }
    if src
        .iter()
        .chain(dst)
        .flatten()
        .any(|value| !value.is_finite())
    {
        return Err(CoreError::new(
            ErrorKind::Geometry,
            ErrorCode::NotFinite,
            "similarity fit needs finite coordinates",
            "remove NaN and infinite landmark coordinates",
        ));
    }
    Ok((side_of(src, "src")?, side_of(dst, "dst")?))
}

/// Returns the covariance of the centred landmarks, `C[i][j]` the mean of target axis `i`
/// times source axis `j`.
fn covariance(src: &[Point], dst: &[Point], sides: &(Side, Side)) -> [[f64; 2]; 2] {
    let (from, to) = (sides.0.mean, sides.1.mean);
    let mut sums = [[0.0; 2]; 2];
    for (s, d) in src.iter().zip(dst) {
        let s = [s[0] - from[0], s[1] - from[1]];
        let d = [d[0] - to[0], d[1] - to[1]];
        for (row, d_value) in sums.iter_mut().zip(d) {
            for (sum, s_value) in row.iter_mut().zip(s) {
                *sum += d_value * s_value;
            }
        }
    }
    let count = src.len() as f64;
    sums.map(|row| row.map(|sum| sum / count))
}

/// Fits the rotation, uniform scale and translation that best map `src` onto `dst`.
///
/// Least squares over matched rows, without reflection (Umeyama 1991). Refuses a length
/// mismatch, fewer than two rows, non-finite values, coincident points on either side, a
/// mirrored landmark set, or coordinates whose squares overflow. Collinear landmarks have no
/// handedness and still fit.
///
/// # Errors
///
/// Returns a GeometryError with code BAD_SHAPE, TOO_FEW_POINTS, NOT_FINITE, DEGENERATE or
/// REFLECTION.
pub fn similarity_fit(src: &[Point], dst: &[Point]) -> CoreResult<Matrix> {
    let sides = checked_sides(src, dst)?;
    let [[a, b], [c, d]] = covariance(src, dst, &sides);
    let (twice_p, twice_q) = (a + d, c - b);
    let rotation_norm = libm::hypot(twice_p, twice_q);
    let reflection_norm = libm::hypot(a - d, b + c);
    let singular_sum = rotation_norm + reflection_norm;
    if !singular_sum.is_finite() {
        return Err(overflowed());
    }
    let is_mirrored = rotation_norm < reflection_norm;
    if is_mirrored && reflection_norm - rotation_norm > RANK_ONE_RATIO * singular_sum {
        return Err(CoreError::new(
            ErrorKind::Geometry,
            ErrorCode::Reflection,
            "landmarks are mirrored between the sheets",
            "similarity fits keep handedness; check the landmark pairing; to fit a deliberate \
             mirror, reflect one set first with e8s.geo.transforms.mirror",
        ));
    }
    let spread = sides.0.spread;
    let (along, across) = (twice_p / spread, (b - c) / spread);
    let (turn, from, to) = (twice_q / spread, sides.0.mean, sides.1.mean);
    let matrix = [
        [along, across, to[0] - (along * from[0] + across * from[1])],
        [turn, along, to[1] - (turn * from[0] + along * from[1])],
        [0.0, 0.0, 1.0],
    ];
    if matrix.iter().flatten().any(|value| !value.is_finite()) {
        return Err(overflowed());
    }
    Ok(matrix)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::base::ContextValue;

    fn code_of(result: CoreResult<Matrix>) -> Option<ErrorCode> {
        result.err().map(|err| err.code())
    }

    #[test]
    fn fits_a_doubling_and_a_shift_exactly() -> CoreResult<()> {
        let fit = similarity_fit(&[[0.0, 0.0], [1.0, 0.0]], &[[0.0, 1.0], [2.0, 1.0]])?;
        assert_eq!(fit, [[2.0, 0.0, 0.0], [0.0, 2.0, 1.0], [0.0, 0.0, 1.0]]);
        Ok(())
    }

    #[test]
    fn two_points_and_collinear_points_fit_without_handedness() -> CoreResult<()> {
        let two = similarity_fit(&[[0.0, 0.0], [1.0, 0.0]], &[[0.0, 0.0], [0.0, 2.0]])?;
        assert_eq!(
            [two[0][0], two[0][1], two[1][0], two[1][1]],
            [0.0, -2.0, 2.0, 0.0]
        );
        let line = [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]];
        let mirrored = line.map(|[x, y]| [-x, y]);
        let fit = similarity_fit(&line, &mirrored)?;
        assert_eq!(
            [fit[0][0], fit[0][1], fit[1][0], fit[1][1]],
            [-1.0, 0.0, 0.0, -1.0]
        );
        Ok(())
    }

    #[test]
    fn refusals_carry_the_python_codes_in_order() {
        let two = [[0.0, 0.0], [4.0, 0.0]];
        let same = [[1.0, 1.0], [1.0, 1.0]];
        let triangle = [[0.0, 0.0], [4.0, 0.0], [0.0, 3.0]];
        let mirrored = [[0.0, 0.0], [-4.0, 0.0], [0.0, 3.0]];
        let huge = [[0.0, 0.0], [1e160, 0.0]];
        assert_eq!(
            code_of(similarity_fit(&two, &triangle)),
            Some(ErrorCode::BadShape)
        );
        assert_eq!(
            code_of(similarity_fit(&[], &[])),
            Some(ErrorCode::TooFewPoints)
        );
        let nan = [[f64::NAN, 0.0], [1.0, 0.0]];
        assert_eq!(
            code_of(similarity_fit(&two, &nan)),
            Some(ErrorCode::NotFinite)
        );
        assert_eq!(
            code_of(similarity_fit(&two, &same)),
            Some(ErrorCode::Degenerate)
        );
        assert_eq!(
            code_of(similarity_fit(&huge, &same)),
            Some(ErrorCode::NotFinite)
        );
        assert_eq!(
            code_of(similarity_fit(&same, &huge)),
            Some(ErrorCode::Degenerate)
        );
        assert_eq!(
            code_of(similarity_fit(&triangle, &mirrored)),
            Some(ErrorCode::Reflection)
        );
    }

    /// A cross whose target is mirrored in x and squashed in y to `ratio` of x: its smaller
    /// singular value is `ratio` of the larger, and its singular values sum to 4.
    fn squashed_mirror(ratio: f64) -> CoreResult<Matrix> {
        let src = [[-1.0, 0.0], [1.0, 0.0], [0.0, -1.0], [0.0, 1.0]];
        let dst = [
            [4.0, 0.0],
            [-4.0, 0.0],
            [0.0, -4.0 * ratio],
            [0.0, 4.0 * ratio],
        ];
        similarity_fit(&src, &dst)
    }

    #[test]
    fn the_reflection_guard_turns_at_rank_one_ratio() -> CoreResult<()> {
        let margin = 1e-5;
        assert_eq!(
            code_of(squashed_mirror(RANK_ONE_RATIO * (1.0 + margin))),
            Some(ErrorCode::Reflection)
        );
        let fit = squashed_mirror(RANK_ONE_RATIO * (1.0 - margin))?;
        assert!((fit[0][0] + 2.0).abs() < 1e-8, "{fit:?}");
        assert_eq!([fit[0][1], fit[1][0]], [0.0, 0.0]);
        Ok(())
    }

    #[test]
    fn a_mirror_tied_exactly_with_rank_one_ratio_fits() -> CoreResult<()> {
        let (u, w): (f64, f64) = (2.042_810_365_310_288, 2.042_810_365_310_288e-9);
        let src = [[-1.0, 0.0], [1.0, 0.0], [0.0, -1.0], [0.0, 1.0]];
        let dst = [[u, 0.0], [-u, 0.0], [0.0, -w], [0.0, w]];
        let [a, d] = [-(u + u) / 4.0, (w + w) / 4.0];
        let (rotation, reflection) = ((a + d).abs(), (a - d).abs());
        assert_eq!(
            (reflection - rotation).to_bits(),
            (RANK_ONE_RATIO * (rotation + reflection)).to_bits()
        );
        similarity_fit(&src, &dst)?;
        Ok(())
    }

    /// Two landmarks `half_gap` either side of the origin: their spread is `half_gap` squared.
    fn pair_apart(half_gap: f64) -> [Point; 2] {
        [[-half_gap, 0.0], [half_gap, 0.0]]
    }

    #[test]
    fn a_spread_of_exactly_spread_tol_fits_and_one_ulp_less_is_degenerate() -> CoreResult<()> {
        let at_tol: f64 = 1e-6;
        assert_eq!((at_tol * at_tol).to_bits(), SPREAD_TOL.to_bits());
        let wide = pair_apart(1.0);
        similarity_fit(&pair_apart(at_tol), &wide)?;
        similarity_fit(&wide, &pair_apart(at_tol))?;
        let below = pair_apart(9.999_999_999_999_997e-7);
        assert_eq!(
            code_of(similarity_fit(&below, &wide)),
            Some(ErrorCode::Degenerate)
        );
        assert_eq!(
            code_of(similarity_fit(&wide, &below)),
            Some(ErrorCode::Degenerate)
        );
        Ok(())
    }

    #[test]
    fn a_degenerate_side_is_named_in_the_message_and_context() {
        let (wide, same) = (pair_apart(1.0), [[1.0, 1.0], [1.0, 1.0]]);
        for (src, dst, side) in [(&same, &wide, "src"), (&wide, &same, "dst")] {
            let refused = similarity_fit(src, dst).err();
            let message = refused.as_ref().map(CoreError::message);
            let expected = format!("{side} landmarks sit on top of each other");
            assert_eq!(message, Some(expected.as_str()));
            let context = refused.as_ref().map(CoreError::context);
            assert!(
                matches!(context, Some([(key, ContextValue::Text(text))])
                    if key.as_ref() == "side" && text == side),
                "{context:?}"
            );
        }
    }

    #[test]
    fn a_zero_covariance_fits_to_the_target_mean() -> CoreResult<()> {
        let src = [[-1.0, 0.0], [1.0, 0.0], [-1.0, 0.0], [1.0, 0.0]];
        let dst = [[0.0, -1.0], [0.0, -1.0], [0.0, 1.0], [0.0, 1.0]];
        let fit = similarity_fit(&src, &dst)?;
        assert_eq!(fit, [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]]);
        Ok(())
    }

    #[test]
    fn spreads_sum_in_numpy_pairwise_order() -> CoreResult<()> {
        let points: Vec<Point> = (0..300).map(|i| [f64::from(i) * 0.1, 1e8]).collect();
        let side = side_of(&points, "src")?;
        let mean = column_means(&points);
        let flat: Vec<f64> = points
            .iter()
            .flat_map(|p| [p[0] - mean[0], p[1] - mean[1]])
            .map(|v| v * v)
            .collect();
        let expected = crate::geo::font_strokes::pairwise_sum(&flat) / 300.0;
        assert_eq!(side.spread.to_bits(), expected.to_bits());
        Ok(())
    }
}
