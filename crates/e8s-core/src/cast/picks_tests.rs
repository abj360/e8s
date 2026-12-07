//! picks_tests --- tests of the `math.dist` distance and the near pick

use super::picks::{distance, near};

#[test]
fn distances_are_exact_where_the_root_is() {
    assert_eq!(distance([3.0, 4.0], [0.0, 0.0]), 5.0);
    assert_eq!(distance([0.0, 0.0], [0.0, 0.0]), 0.0);
    assert_eq!(distance([1.0, 1.0], [1.0, -1.0]), 2.0);
    assert_eq!(distance([-1.0, 0.0], [2.0, 4.0]), 5.0);
}

#[test]
fn distances_follow_math_dist_on_infinities_and_nan() {
    assert_eq!(
        distance([0.0, f64::NAN], [f64::INFINITY, 0.0]),
        f64::INFINITY
    );
    assert!(distance([0.0, f64::NAN], [1.0, 0.0]).is_nan());
    assert!(distance([f64::INFINITY, 0.0], [f64::INFINITY, 0.0]).is_nan());
}

#[test]
fn subnormal_distances_scale_to_normals_first() {
    let tiny = f64::from_bits(1);
    assert_eq!(distance([tiny, 0.0], [0.0, 0.0]), tiny);
    assert_eq!(distance([3.0 * tiny, 4.0 * tiny], [0.0, 0.0]), 5.0 * tiny);
    assert_eq!(distance([3e300, 4e300], [0.0, 0.0]), 5e300);
}

#[test]
fn near_counts_the_radius_as_inside_and_keeps_order() {
    let points = [[3.0, 4.0], [0.0, 1.0], [5.0, 0.1], [-3.0, -4.0]];
    assert_eq!(near(&points, [0.0, 0.0], 5.0), Ok(vec![0, 1, 3]));
    assert_eq!(near(&points, [0.0, 0.0], f64::NAN), Ok(Vec::new()));
    assert_eq!(
        near(&points, [f64::INFINITY, 0.0], f64::INFINITY),
        Ok(vec![0, 1, 2, 3])
    );
}
