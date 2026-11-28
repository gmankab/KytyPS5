//! Comparison toolbox for every verification stage (ARCHITECTURE §12): image compare, pass
//! reports, first-divergence search, frame summaries and the regression ratchet.

#![forbid(unsafe_code)]

/// Errors of this crate.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("{0}")]
    Invalid(String),
}
