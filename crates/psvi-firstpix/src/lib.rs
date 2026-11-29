// SPDX-License-Identifier: GPL-2.0-only
//! First-pictures harness (milestone M4): runs one golden pass of a trace through PSVI's own
//! stages on the device and compares the result with the golden pass image.
//!
//! - [`drive`]: scan + resolve up to the pass (adapter to psvi-scan / psvi-resolve).
//! - [`modules`]: compiled-module facts from the store (adapter to psvi-shader).
//! - [`bind`]: descriptor materialisation of a resolved stage (descriptors.cpp semantics).
//! - [`pipes`]: pipelines through psvi-compile's store compiler.
//! - [`state`]: dynamic state from the register snapshot.
//! - [`gold`]: golden pass, expected and start images (adapter to psvi-trace).
//! - [`tex`]: textures (golden / GPU-state inputs, detiled guest textures) and samplers.
//! - [`frame`]: the run: plan -> record -> submit -> readback -> compare.
//! - [`report`], [`safety`]: comparison/PNGs; CPU caps, kernel-log watch.
//! - [`summary`]: whole-frame summary, ratchet file, progress meter.
#![forbid(unsafe_code)]

pub mod bind;
pub mod drive;
pub mod frame;
pub mod gold;
pub mod modules;
pub mod pipes;
pub mod report;
pub mod safety;
pub mod state;
pub mod summary;
pub mod tex;

/// The crate's error type.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("{0}")]
    Stage(String),
    #[error("{0}")]
    Input(String),
}
