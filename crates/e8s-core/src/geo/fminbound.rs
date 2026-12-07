//! fminbound --- minimizes a function of one number on a closed interval by Brent's method, as
//! scipy's bounded `minimize_scalar` does
//!
//! A line-for-line port of scipy 1.18's `_minimize_scalar_bounded`: the same golden-section and
//! parabolic steps, the same tolerances and the same stopping rules, so a function that returns
//! the same values is evaluated at the same points in the same order and the same minimum comes
//! back. numpy's rules are kept where the source uses them: `np.sign` of NaN is NaN and
//! `np.maximum` keeps a NaN. Every search stops after `max_evaluations` evaluations.
//!
//! Contains:
//!     XATOL: the absolute tolerance in x that `minimize_scalar` uses by default
//!     MAX_EVALUATIONS: the evaluations `minimize_scalar` allows by default, its `maxiter`
//!     Status: how a search ended
//!     Bounded: the point a search ends on, its value and the evaluations it took
//!     fminbound(): minimizes a function on an interval by Brent's method

use crate::base::{CoreError, CoreResult, ErrorCode, ErrorKind};

/// The absolute tolerance in x that `minimize_scalar` uses by default.
pub const XATOL: f64 = 1e-5;
/// The evaluations `minimize_scalar` allows by default, its `maxiter`.
pub const MAX_EVALUATIONS: usize = 500;
/// scipy's estimate of the double precision epsilon, whose square root scales the tolerance.
const EPS_ESTIMATE: f64 = 2.2e-16;

/// How a search ended, as scipy's `status` reports it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    /// The interval shrank within the tolerance.
    Converged,
    /// The search stopped at `max_evaluations`.
    MaxEvaluations,
    /// The point or a value it ended on is NaN.
    NotANumber,
}

/// The point a search ends on, its value and the evaluations it took.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bounded {
    /// The best point found, scipy's `x`.
    pub x: f64,
    /// The value at `x`, scipy's `fun`.
    pub fun: f64,
    /// The evaluations made, scipy's `nfev`.
    pub evaluations: usize,
    /// How the search ended.
    pub status: Status,
}

fn sign(value: f64) -> f64 {
    if value > 0.0 {
        1.0
    } else if value < 0.0 {
        -1.0
    } else if value == 0.0 {
        0.0
    } else {
        value
    }
}

fn step_sign(value: f64) -> f64 {
    sign(value) + if value == 0.0 { 1.0 } else { 0.0 }
}

fn maximum(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else if a >= b {
        a
    } else {
        b
    }
}

fn bounds_error(low: f64, high: f64) -> CoreError {
    CoreError::new(
        ErrorKind::Geometry,
        ErrorCode::Geometry,
        format!("cannot search between {low:?} and {high:?}"),
        "search between finite bounds, the lower one first",
    )
}

/// The three best points so far and their values: scipy's `xf`, `nfc` and `fulc`.
struct Bracket {
    xf: f64,
    fx: f64,
    nfc: f64,
    fnfc: f64,
    fulc: f64,
    ffulc: f64,
}

impl Bracket {
    /// Returns the parabolic step through the three points, or None when it does not fit
    /// inside (a, b) or would not shrink the last steps; updates `e` and `rat` as scipy does.
    fn parabolic(&self, a: f64, b: f64, e: &mut f64, rat: f64) -> Option<f64> {
        let Self {
            xf,
            fx,
            nfc,
            fnfc,
            fulc,
            ffulc,
        } = *self;
        let mut r = (xf - nfc) * (fx - ffulc);
        let mut q = (xf - fulc) * (fx - fnfc);
        let mut p = (xf - fulc) * q - (xf - nfc) * r;
        q = 2.0 * (q - r);
        if q > 0.0 {
            p = -p;
        }
        q = q.abs();
        r = *e;
        *e = rat;
        let fits = p.abs() < (0.5 * q * r).abs() && p > q * (a - xf) && p < q * (b - xf);
        fits.then(|| (p + 0.0) / q)
    }

    fn accept(&mut self, x: f64, fu: f64, a: &mut f64, b: &mut f64) {
        if fu <= self.fx {
            if x >= self.xf {
                *a = self.xf;
            } else {
                *b = self.xf;
            }
            (self.fulc, self.ffulc) = (self.nfc, self.fnfc);
            (self.nfc, self.fnfc) = (self.xf, self.fx);
            (self.xf, self.fx) = (x, fu);
            return;
        }
        if x < self.xf {
            *a = x;
        } else {
            *b = x;
        }
        if fu <= self.fnfc || self.nfc == self.xf {
            (self.fulc, self.ffulc) = (self.nfc, self.fnfc);
            (self.nfc, self.fnfc) = (x, fu);
        } else if fu <= self.ffulc || self.fulc == self.xf || self.fulc == self.nfc {
            (self.fulc, self.ffulc) = (x, fu);
        }
    }
}

/// Minimizes `f` on `[low, high]` by Brent's method, as scipy's bounded `minimize_scalar` does
/// with `xatol` and `maxiter = max_evaluations`: the same points evaluated in the same order.
///
/// # Errors
///
/// Returns a GeometryError for a bound that is not finite or a lower bound above the upper
/// one, and any error `f` returns, at the evaluation that returned it.
pub fn fminbound<F>(
    mut f: F,
    low: f64,
    high: f64,
    xatol: f64,
    max_evaluations: usize,
) -> CoreResult<Bounded>
where
    F: FnMut(f64) -> CoreResult<f64>,
{
    if !(low.is_finite() && high.is_finite()) || low > high {
        return Err(bounds_error(low, high));
    }
    let sqrt_eps = EPS_ESTIMATE.sqrt();
    let golden_mean = 0.5 * (3.0 - 5.0_f64.sqrt());
    let (mut a, mut b) = (low, high);
    let start = a + golden_mean * (b - a);
    let (mut rat, mut e) = (0.0_f64, 0.0_f64);
    let mut x = start;
    let first = f(x)?;
    let mut bracket = Bracket {
        xf: start,
        fx: first,
        nfc: start,
        fnfc: first,
        fulc: start,
        ffulc: first,
    };
    let mut evaluations = 1;
    let mut fu = f64::INFINITY;
    let mut status = Status::Converged;
    let mut xm = 0.5 * (a + b);
    let mut tol1 = sqrt_eps * bracket.xf.abs() + xatol / 3.0;
    let mut tol2 = 2.0 * tol1;
    while (bracket.xf - xm).abs() > (tol2 - 0.5 * (b - a)) {
        let xf = bracket.xf;
        let mut golden = true;
        if e.abs() > tol1
            && let Some(step) = bracket.parabolic(a, b, &mut e, rat)
        {
            golden = false;
            rat = step;
            x = xf + rat;
            if (x - a) < tol2 || (b - x) < tol2 {
                rat = tol1 * step_sign(xm - xf);
            }
        }
        if golden {
            e = if xf >= xm { a - xf } else { b - xf };
            rat = golden_mean * e;
        }
        x = xf + step_sign(rat) * maximum(rat.abs(), tol1);
        fu = f(x)?;
        evaluations += 1;
        bracket.accept(x, fu, &mut a, &mut b);
        xm = 0.5 * (a + b);
        tol1 = sqrt_eps * bracket.xf.abs() + xatol / 3.0;
        tol2 = 2.0 * tol1;
        if evaluations >= max_evaluations {
            status = Status::MaxEvaluations;
            break;
        }
    }
    if bracket.xf.is_nan() || bracket.fx.is_nan() || fu.is_nan() {
        status = Status::NotANumber;
    }
    Ok(Bounded {
        x: bracket.xf,
        fun: bracket.fx,
        evaluations,
        status,
    })
}
