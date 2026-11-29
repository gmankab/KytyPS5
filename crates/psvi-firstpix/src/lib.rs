// SPDX-License-Identifier: GPL-2.0-only
//! First-pictures harness (milestone M4): runs one golden pass of a trace through PSVI's own
//! stages on the device and compares the result with the golden pass image.
//!
//! - [`drive`]: scan + resolve up to the pass (adapter to psvi-scan / psvi-resolve).
//! - [`modules`]: compiled-module facts from the store (adapter to psvi-shader).
//! - [`live`]: call programs emitted live from resolve's call link (feature `call-link-emit`).
//! - [`bind`]: descriptor materialisation of a resolved stage (descriptors.cpp semantics).
//! - [`pipes`]: pipelines through psvi-compile's store compiler.
//! - [`contract`]: pipeline key and dynamic state from resolve's contract output.
//! - [`gold`]: golden pass, expected and start images (adapter to psvi-trace).
//! - [`tex`]: textures (golden / GPU-state inputs, detiled guest textures) and samplers.
//! - [`frame`]: the run: plan -> record -> submit -> readback -> compare.
//! - [`report`], [`safety`]: comparison/PNGs; CPU caps, kernel-log watch.
//! - [`srt`]: flattened SRTs against the reference's (pointer-like words; the SRT guard).
//! - [`upstream`]: side effects of skipped passes (upstream-missing passes).
//! - [`summary`]: whole-frame summary, ratchet file, progress meter.
#![forbid(unsafe_code)]

pub mod bind;
pub mod clear;
pub mod contract;
pub mod drive;
pub mod frame;
pub mod gold;
pub mod live;
pub mod modules;
pub mod pipes;
pub mod report;
pub mod safety;
pub mod srt;
pub mod summary;
pub mod tex;
pub mod upstream;

/// The crate's error type.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("{0}")]
    Stage(String),
    #[error("{0}")]
    Input(String),
}
