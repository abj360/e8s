//! fminbound_cases --- checks the Brent port against the points scipy 1.18's bounded
//! `minimize_scalar` evaluated, bit for bit
//!
//! Each list holds the bits of every x scipy passed to the function, in order, recorded from
//! the v0.4.0 oracle's scipy with functions built from +, -, * and abs only, so no libm
//! difference can enter.
//!
//! Contains:
//!     every_evaluation_matches_scipy: evaluates the same points in the same order and ends
//!         on scipy's x, value and status

use super::fminbound::{Bounded, MAX_EVALUATIONS, Status, XATOL, fminbound};
use crate::base::CoreResult;

// scipy parabola: status 0, x 0x3fd3333333333333, fun 0x0000000000000000
const PARABOLA: [u64; 6] = [
    0x3fd8722191a02d60,
    0x3fe3c6ef372fe94f,
    0x3fce3779b97f4a7c,
    0x3fd3333333333333,
    0x3fd33341331e04f0,
    0x3fd3332533486176,
];
// scipy vee: status 0, x 0x3fe666674854deba, fun 0x3e9c3dcf0a800000
const VEE: [u64; 19] = [
    0x3fe8722191a02d60,
    0x3ff3c6ef372fe94f,
    0x3fde3779b97f4a7c,
    0x3fe82c813c9f2aa6,
    0x3fe568575dc05333,
    0x3fe30061ac554c37,
    0x3fe631509e6ab553,
    0x3fe69290adec1e45,
    0x3fe670ff77ef09c8,
    0x3fe6649d7e8b8f6b,
    0x3fe651052ea7a4fc,
    0x3fe6642892419cdb,
    0x3fe66823249e18ff,
    0x3fe66b8590f69fc7,
    0x3fe666674854deba,
    0x3fe6666045300a35,
    0x3fe666c44404a822,
    0x3fe6668acc87e0b9,
    0x3fe6666e4b79b33f,
];
// scipy flat: status 0, x 0x4013ffff0c817a23, fun 0x3ff0000000000000
const FLAT: [u64; 29] = [
    0x3ffe8ea9f60838b8,
    0x4008b8ab04fbe3a2,
    0x400e8ea9f60838b8,
    0x401115008779d575,
    0x40123254738a46e7,
    0x4012e2ac13ef8e8d,
    0x40134fa85f9ab85a,
    0x40139303b454d634,
    0x4013bca4ab45e227,
    0x4013d65f090ef40e,
    0x4013e645a236ee1a,
    0x4013f01966d805f4,
    0x4013f62c3b5ee825,
    0x4013f9ed2b791dcf,
    0x4013fc3f0fe5ca57,
    0x4013fdae1b935378,
    0x4013fe90f45276de,
    0x4013ff1d2740dc9a,
    0x4013ff73cd119a45,
    0x4013ffa95a2f4256,
    0x4013ffca72e257f0,
    0x4013ffdee74cea66,
    0x4013ffeb8b956d89,
    0x4013fff35bb77cdc,
    0x4013fff82fddf0ac,
    0x4013fffb2bd98c2f,
    0x4013fffd0404647c,
    0x4013fffe27d527b3,
    0x4013ffff0c817a23,
];
// scipy quartic: status 0, x 0x3ff6a09d1945a483, fun 0x3dab1bec796a1c20
const QUARTIC: [u64; 11] = [
    0x3ff255992d382208,
    0x3ffdaa66d2c7ddf6,
    0x3fe6a99b4b1f77dc,
    0x3ff4b98d1cdd6787,
    0x3ff5dd67900c4ce5,
    0x3ff700032aa099c1,
    0x3ff6a361d3f3cb50,
    0x3ff69ef79cc9e963,
    0x3ff6a0a09db00a05,
    0x3ff6a09d1945a483,
    0x3ff6a09994db3fe1,
];
// scipy edge: status 0, x 0x3feffff37fc98114, fun 0xbfeffff37fc98114
const EDGE: [u64; 25] = [
    0x3fd8722191a02d60,
    0x3fe3c6ef372fe94f,
    0x3fe8722191a02d60,
    0x3feb54cda58fbbee,
    0x3fed1d53ec107172,
    0x3fee3779b97f4a7c,
    0x3feee5da329126f6,
    0x3fef519f86ee2385,
    0x3fef943aaba30370,
    0x3fefbd64db4b2015,
    0x3fefd6d5d057e35b,
    0x3fefe68f0af33cb9,
    0x3feff046c564a6a2,
    0x3feff648458e9618,
    0x3feff9fe7fd6108b,
    0x3feffc49c5b8858d,
    0x3feffdb4ba1d8afd,
    0x3feffe950b9afa8f,
    0x3fefff1fae82906d,
    0x3fefff755d186a22,
    0x3fefffaa516a264c,
    0x3fefffcb0bae43d7,
    0x3fefffdf45bbe276,
    0x3fefffebc5f26161,
    0x3feffff37fc98114,
];
// scipy nan: status 2, x 0x3fd8722191a02d60, fun 0x7ff8000000000000
const NAN: [u64; 25] = [
    0x3fd8722191a02d60,
    0x3fe3c6ef372fe94f,
    0x3fce3779b97f4a7c,
    0x3fde3779b97f4a7b,
    0x3fd4e115049ec259,
    0x3fdaa66d2c7ddf73,
    0x3fd715609f7c746c,
    0x3fd949ac3a5a267f,
    0x3fd7eceb48366d8a,
    0x3fd8c475f0f066a9,
    0x3fd83f3fa786a6d3,
    0x3fd8919406d6e01c,
    0x3fd85eb21cbd598f,
    0x3fd87e2491f40c4b,
    0x3fd86ab51d11387a,
    0x3fd876b81d651765,
    0x3fd86f4ba8d6227f,
    0x3fd873e2349b0c85,
    0x3fd8710c4bd101a4,
    0x3fd872cceecbe0c9,
    0x3fd871b7a8fcb50d,
    0x3fd8726306286875,
    0x3fd871f91d84f022,
    0x3fd8723a920d2b37,
    0x3fd872121df1edf9,
];
// scipy capped: status 1, x 0x3fd3333333333333, fun 0x0000000000000000
const CAPPED: [u64; 5] = [
    0x3fd8722191a02d60,
    0x3fe3c6ef372fe94f,
    0x3fce3779b97f4a7c,
    0x3fd3333333333333,
    0x3fd33341331e04f0,
];
// scipy equal: status 0, x 0x3ff0000000000000, fun 0x3fdf5c28f5c28f5b
const EQUAL: [u64; 1] = [0x3ff0000000000000];
// scipy overflow: status 0, x 0x3fdffffb39a0a0c5, fun 0xbfdffffb39a0a0c5
const OVERFLOW: [u64; 25] = [
    0x3fd8722191a02d60,
    0x3fe3c6ef372fe94f,
    0x3fce3779b97f4a7c,
    0x3fde3779b97f4a7b,
    0x3fe0e44323405ac1,
    0x3fdc032e1ea19868,
    0x3fdf943aaba3036f,
    0x3fe035e2aa2e7e47,
    0x3fdf0f0462394399,
    0x3fdfe68f0af33cb8,
    0x3fe00cb87a8661a2,
    0x3fdfc71c95bc89fc,
    0x3fdff9fe7fd61089,
    0x3fe00300c014f7ba,
    0x3fdff2920b471ba3,
    0x3fdffe950b9afa8e,
    0x3fe000b57a3282b7,
    0x3fdffcd468a01b69,
    0x3fdfffaa516a264a,
    0x3fe0002ad74aecd9,
    0x3fdfff4068c6adf7,
    0x3fdfffebc5f2615f,
    0x3fe0000a1d06cf4e,
    0x3fdfffd2c5856388,
    0x3fdffffb39a0a0c5,
];

fn run(
    f: fn(f64) -> f64,
    low: f64,
    high: f64,
    max_evaluations: usize,
) -> CoreResult<(Vec<u64>, Bounded)> {
    let mut seen = Vec::new();
    let found = fminbound(
        |x| {
            seen.push(x.to_bits());
            Ok(f(x))
        },
        low,
        high,
        XATOL,
        max_evaluations,
    )?;
    Ok((seen, found))
}

fn check(expected: &[u64], (seen, found): (Vec<u64>, Bounded), x: u64, fun: u64, status: Status) {
    assert_eq!(seen, expected);
    assert_eq!(found.evaluations, expected.len());
    assert_eq!(found.x.to_bits(), x);
    assert_eq!(found.fun.to_bits(), fun);
    assert_eq!(found.status, status);
}

#[test]
fn every_evaluation_matches_scipy() -> CoreResult<()> {
    let parabola = |x: f64| (x - 0.3) * (x - 0.3);
    let all = MAX_EVALUATIONS;
    check(
        &PARABOLA,
        run(parabola, 0.0, 1.0, all)?,
        0x3fd3_3333_3333_3333,
        0,
        Status::Converged,
    );
    check(
        &VEE,
        run(|x| (x - 0.7).abs(), 0.0, 2.0, all)?,
        0x3fe6_6667_4854_deba,
        0x3e9c_3dcf_0a80_0000,
        Status::Converged,
    );
    check(
        &FLAT,
        run(|_| 1.0, 0.0, 5.0, all)?,
        0x4013_ffff_0c81_7a23,
        0x3ff0_0000_0000_0000,
        Status::Converged,
    );
    check(
        &QUARTIC,
        run(|x| (x * x - 2.0) * (x * x - 2.0), 0.0, 3.0, all)?,
        0x3ff6_a09d_1945_a483,
        0x3dab_1bec_796a_1c20,
        Status::Converged,
    );
    check(
        &EDGE,
        run(|x| -x, 0.0, 1.0, all)?,
        0x3fef_fff3_7fc9_8114,
        0xbfef_fff3_7fc9_8114,
        Status::Converged,
    );
    check(
        &NAN,
        run(|_| f64::NAN, 0.0, 1.0, all)?,
        0x3fd8_7221_91a0_2d60,
        0x7ff8_0000_0000_0000,
        Status::NotANumber,
    );
    check(
        &CAPPED,
        run(parabola, 0.0, 1.0, 5)?,
        0x3fd3_3333_3333_3333,
        0,
        Status::MaxEvaluations,
    );
    check(
        &EQUAL,
        run(parabola, 1.0, 1.0, all)?,
        0x3ff0_0000_0000_0000,
        0x3fdf_5c28_f5c2_8f5b,
        Status::Converged,
    );
    check(
        &OVERFLOW,
        run(|x| if x > 0.5 { f64::INFINITY } else { -x }, 0.0, 1.0, all)?,
        0x3fdf_fffb_39a0_a0c5,
        0xbfdf_fffb_39a0_a0c5,
        Status::Converged,
    );
    Ok(())
}

#[test]
fn bounds_that_are_not_finite_or_inverted_are_refused() {
    for (low, high) in [(f64::NAN, 1.0), (0.0, f64::INFINITY), (2.0, 1.0)] {
        assert!(fminbound(Ok, low, high, XATOL, MAX_EVALUATIONS).is_err());
    }
}

#[test]
fn an_error_from_the_function_stops_the_search() {
    let mut calls = 0;
    let outcome = fminbound(
        |x| {
            calls += 1;
            if calls == 3 {
                Err(crate::base::CoreError::out_of_memory("stop"))
            } else {
                Ok(x)
            }
        },
        0.0,
        1.0,
        XATOL,
        MAX_EVALUATIONS,
    );
    assert!(outcome.is_err_and(|err| err.is_out_of_memory()));
    assert_eq!(calls, 3);
}
