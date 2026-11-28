//! Comparison toolbox for every verification stage (ARCHITECTURE §12).
//!
//! - [`texel`]: decoding of every texel format the golden set uses (8-bit, 10-10-10-2,
//!   11-11-10 float, 16/32-bit float and integer, depth / stencil aspects, BC blocks as bytes).
//! - [`compare`]: image compare with named tolerance presets (exact, 1 LSB, float epsilon):
//!   per-channel max / mean difference, PSNR, count and bounding box of failing texels.
//! - [`export`]: tone-mapped PNGs, diff images, side-by-side pictures.
//! - [`pass`]: the rendered-target interchange format and the per-pass report.
//! - [`diverge`]: first-divergence search over register state, bindings and pass images.
//! - [`summary`]: frame summary table, JSON for regression tracking, and the ratchet file.
//! - [`stats`]: golden-set statistics (pass kinds, draw types, GPU-written inputs, ranking).
//! - [`regs`]: register-state level over a trace with psvi-scan's verifier.

#![forbid(unsafe_code)]

pub mod compare;
pub mod diverge;
pub mod export;
pub mod pass;
pub mod regs;
pub mod stats;
pub mod summary;
pub mod texel;

pub use compare::{BBox, ChannelStats, CompareResult, ImageRef, Tolerance, compare};
pub use pass::{
    LoadedPass, PassReport, PassVerdict, RenderedPass, RenderedTarget, TargetVerdict,
    TolerancePolicy, pass_report,
};

/// Errors of this crate.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("{0}")]
    Invalid(String),
    #[error("trace: {0}")]
    Trace(#[from] psvi_trace::Error),
}
