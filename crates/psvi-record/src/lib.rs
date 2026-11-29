// SPDX-License-Identifier: GPL-2.0-only
//! RECORD stage and SUBMIT glue (ARCHITECTURE §4.1): a planned frame (psvi-plan's nodes,
//! passes, barrier sets and submit batches) plus the per-op record input becomes Vulkan command
//! buffers, recorded in parallel on per-thread command pools, executed in plan order and
//! submitted in the plan's batches with a timeline value each. Labels and other host actions
//! are completed by the backend's one completion executor (psvi-backend `complete`).
//!
//! - [`input`]: the record input (plain data, aligned with the plan input's ops).
//! - [`resources`]: plan resource ids -> Vulkan handles (runtime table).
//! - [`pipelines`]: per-frame pipeline slots with the first-seen policy (psvi-compile adapter).
//! - [`record`]: one node / pass chunk -> command buffer, with state deduplication.
//! - [`stage`]: the frame driver (jobs, workers, reorder buffer, batches, timing).
//! - [`reorder`]: the ordered reorder buffer between record workers and the submit thread.
//! - [`upload`]: the frame's upload arena (CPU side).
//! - [`bind`]: descriptor materialisation of a resolved stage (descriptors.cpp semantics).
//! - [`lower`]: device-free lowering of draws/dispatches (caps, mesh, guard jobs, indices,
//!   draw offsets, depth-block clear facts).
//! - [`dynamic`]: the contract's dynamic state in record terms.
//! - [`check`]: CPU validation of ranges and indirect arguments.
//! - [`guard`]: the indirect guard (GPU clamp of GPU-written indirect records).
//! - [`device`]: psvi-pipeline's device wrapper on the recording context (scoped adoption).
//! - [`vkmap`]: plan stage/access/layout vocabulary -> synchronization2.
//! - [`golden`]: golden pass data of a capture (first-pixels harness), image metrics.
//! - [`resolve_boundary`]: what is taken from psvi-resolve's output (one module).
//!
//! `unsafe` is confined to [`vkx`] (raw `ash` calls the wrapper does not offer yet) and the
//! one constructor in [`record`] that wraps a recording command buffer; each block states its
//! contract.
#![deny(unsafe_code)]
#![deny(unsafe_op_in_unsafe_fn)]
#![warn(clippy::undocumented_unsafe_blocks)]

pub mod bind;
pub mod check;
#[allow(unsafe_code)]
pub mod device;
pub mod dynamic;
pub mod golden;
pub mod guard;
pub mod input;
pub mod lower;
pub mod pipelines;
#[allow(unsafe_code)]
pub mod record;
pub mod reorder;
pub mod resolve_boundary;
pub mod resources;
#[allow(unsafe_code)]
pub mod sets;
pub mod stage;
pub mod upload;
pub mod vkmap;
pub mod vkx;

pub use input::RecordInput;
pub use resources::ResourceTable;
#[cfg(feature = "gputime")]
pub use stage::FrameTiming;
pub use stage::{FrameIn, FrameReport, LabelSink, RecordConfig, RecordStage};

/// Aspect bits of the plan vocabulary.
pub use psvi_ir::plan::input::aspect;

/// The crate's error type.
#[derive(Debug, thiserror::Error)]
pub enum RecordError {
    #[error("vulkan: {0}")]
    Vk(#[from] psvi_vk::VkError),
    #[error("record input op {op}: {what}")]
    Input { op: u32, what: &'static str },
    #[error("label table: {0}")]
    Sync(String),
    #[error("recording aborted")]
    Aborted,
    #[error("{0}")]
    Other(String),
}
