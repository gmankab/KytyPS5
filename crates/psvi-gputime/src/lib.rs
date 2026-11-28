//! Per-region GPU timing (ARCHITECTURE §11, §12 "GPU timing per program").
//!
//! - [`model`]: categories, attribution, busy/gap union, per-window and run totals, top-N
//!   programs, and the report lines of the unmerged KytyPS5 GPU-timing work (`[gpu-time]`,
//!   `[gpu-time-cat]`, `[gpu-time-hist]`, `[gpu-time-top]`, `[gpu-time-total]`,
//!   `[gpu-time-total-top]`) in the same formats, so its `gtsum.py` summarises PSVI logs.
//! - [`record`]: regions written as timestamps by the record stage on psvi-vk's
//!   [`psvi_vk::TimestampPool`], resolved when the timeline reports the batch done.
//!
//! Program names are title-identifying and are never part of this crate's data: callers may
//! load a hash-to-name table at run time into [`model::Reporter::names`].

#![forbid(unsafe_code)]

pub mod model;
pub mod record;

pub use model::{BufferKind, Category, Op, Reporter, ResolvedBuffer, Window};
pub use record::{BufferRegions, GpuTimer, RecordedRegions};

/// Errors of this crate.
#[derive(Debug, thiserror::Error)]
pub enum GpuTimeError {
    #[error("GPU timestamps are not usable on this device")]
    Unavailable,
    #[error(transparent)]
    Vk(#[from] psvi_vk::VkError),
}
