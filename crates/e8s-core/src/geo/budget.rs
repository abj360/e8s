//! budget --- the step budget that bounds one polygon validity check
//!
//! Every box test and segment pair a validity check makes spends one step, so a contrived
//! outline that would need quadratic work is refused instead of running for minutes.
//!
//! Contains:
//!     MAX_VALIDITY_STEPS: bounds the box tests and segment pairs one validity check may spend
//!     Budget: counts the steps a check has left
//!     Budget::spend(), Budget::spend_many(): spend one step or several, refusing past the cap

use crate::base::{CoreError, CoreResult, ErrorCode, ErrorKind};

/// Bounds the box tests and segment pairs one validity check may spend; spending it takes about
/// 3 s on macOS arm64. Steps per point measured for the edge search: a regular 10,000-gon 0.3,
/// an 8,000-point crenellation 3.5, an 8,000-point comb 3.0, a 16,000-point two-arm spiral 14.
/// A random star of 8,000 spikes, whose spikes' boxes all overlap near its centre, spends about
/// 720 per point (5.8 million), growing with the square of the spikes: one of 80,000 spikes
/// passes the cap after about 3 s, where GEOS accepted it in about 7 s.
pub const MAX_VALIDITY_STEPS: i64 = 1 << 28;

/// Reports a spent budget.
#[cold]
fn spent() -> CoreError {
    CoreError::new(
        ErrorKind::Geometry,
        ErrorCode::Geometry,
        format!("checking this outline needs more than {MAX_VALIDITY_STEPS} steps"),
        "use fewer points, or split the outline into simpler regions",
    )
    .with_context("cap", MAX_VALIDITY_STEPS)
}

/// Counts the steps a validity check has left.
#[derive(Debug)]
pub struct Budget {
    left: i64,
}

impl Budget {
    /// Returns a budget of `steps` steps.
    #[must_use]
    pub const fn new(steps: i64) -> Self {
        Self { left: steps }
    }

    /// Spends one step.
    ///
    /// # Errors
    ///
    /// Returns a GeometryError naming the cap once the budget is spent.
    #[inline]
    pub fn spend(&mut self) -> CoreResult<()> {
        if self.left == 0 {
            return Err(spent());
        }
        self.left -= 1;
        Ok(())
    }

    /// Spends `steps` steps at once, such as a point test against a ring of that many points.
    ///
    /// # Errors
    ///
    /// Returns a GeometryError naming the cap when fewer than `steps` steps are left.
    pub fn spend_many(&mut self, steps: i64) -> CoreResult<()> {
        if steps > self.left {
            self.left = 0;
            return Err(spent());
        }
        self.left -= steps;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_spent_budget_refuses_with_the_cap() {
        let mut budget = Budget::new(3);
        assert!(budget.spend_many(2).is_ok());
        assert!(budget.spend().is_ok());
        let refused = budget.spend().err().map(|e| e.message().to_owned());
        assert!(
            refused
                .unwrap_or_default()
                .contains(&MAX_VALIDITY_STEPS.to_string())
        );
        assert!(Budget::new(4).spend_many(5).is_err());
    }
}
