//! assign --- the assignment solvers that form matching uses
//!
//! Contains:
//!     dense: the min-sum solver, SciPy's shortest augmenting path
//!     bottleneck: the smallest achievable largest cost, by threshold search
//!     ordered: the order-preserving assignment, by dynamic programming

pub mod bottleneck;
pub mod dense;
pub mod ordered;
