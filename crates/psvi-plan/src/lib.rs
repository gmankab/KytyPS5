//! PLAN stage: resolved ops in publish order -> render passes, compute groups, minimal barrier
//! sets and submit batches (ARCHITECTURE §4.1). Pure logic over plain data; no Vulkan.
//!
//! - [`model`]: the input (ops with access sets) and the shared access semantics.
//! - [`plan`]: the output (nodes, barriers, passes, batches).
//! - [`Planner`]: the stage itself (serial, state carried across calls).
//! - [`reference`]: the obviously-correct per-op planner (full barrier around every op).
//! - [`check`]: an abstract executor that proves a plan safe.
//! - [`synth`]: synthetic frames shaped like the measured title frames, and random streams.
//! - [`codec`]: compact binary form for `--stage plan` replay.
//!
//! # The title's sync packets
//! - **Drain** (label write immediately waited on by the same queue): an ordering point, not a
//!   wait. Its label is signalled when the batch containing it completes.
//! - **Cache actions (ACQUIRE_MEM), partial flushes (EVENT_WRITE), PFP_SYNC_ME, drains, general
//!   waits** are the title's barrier hints. With `HintPolicy::Derive` (default) barriers come only
//!   from access sets; the hints delimit wildcard epochs: a hazard involving a page-table
//!   (wildcard) access gets a barrier (one full barrier) only when a hint lies between the two
//!   accesses, because the title must itself be race-free between its own barriers. Hazards
//!   between known accesses are always ordered. `HintPolicy::Force` turns every hint group into a
//!   full barrier (bisect switch). `WildcardOrdering::Strict` treats every op boundary as a hint.
//! - **General waits** start a new submit batch (`Batch::wait`). **Labels** are batch-cut
//!   candidates (size heuristic in [`Config`]); every label is signalled when its batch completes.
//!
//! # Contract for the record stage
//! Nodes are independently recordable. A node is: its leading non-GPU ops, `pre`, the ops,
//! `post`. A pass node's op range may be split into several secondary command buffers (no
//! barrier inside a pass). Folded clears (`LoadOp::Clear { op }`) are not recorded as ops.
#![forbid(unsafe_code)]

pub mod check;
pub mod codec;
pub mod explain;
mod fxmap;
pub mod model;
pub mod plan;
mod planner;
pub mod reference;
pub mod synth;

pub use check::{Checker, Violation};
pub use model::PlanInput;
pub use plan::Plan;
pub use planner::{Config, Footprint, HintPolicy, KnownOrdering, Planner, WildcardOrdering};

#[derive(Debug, thiserror::Error)]
pub enum PlanError {
    #[error("op {op}: access range outside the access table")]
    AccessIndex { op: u32 },
    #[error("op {op}: target index outside the target table")]
    TargetIndex { op: u32 },
    /// The input violates the contract (`psvi_ir::plan::input::PlanInput::validate`).
    #[error("input: {0}")]
    Input(#[from] psvi_ir::IrError),
    #[error("bad stream header")]
    BadHeader,
    #[error("unsupported stream version {0}")]
    Version(u32),
    #[error("decode: {0}")]
    Decode(#[from] postcard::Error),
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
}
