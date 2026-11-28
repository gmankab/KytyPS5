// SPDX-License-Identifier: GPL-2.0-only
//! First-pictures harness (milestone M4): runs one golden pass of a trace through PSVI's own
//! stages on the device and compares the result with the golden pass image.
//!
//! - [`drive`]: scan + resolve up to the pass (adapter to psvi-scan / psvi-resolve).
#![forbid(unsafe_code)]

pub mod drive;

/// The crate's error type.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("{0}")]
    Stage(String),
    #[error("{0}")]
    Input(String),
}
