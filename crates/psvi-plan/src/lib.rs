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
#![forbid(unsafe_code)]

pub mod check;
pub mod codec;
mod fxmap;
pub mod model;
pub mod plan;
mod planner;
pub mod reference;
pub mod synth;

pub use check::{Checker, Violation};
pub use model::PlanInput;
pub use plan::Plan;
pub use planner::{Config, HintPolicy, Planner, WildcardOrdering};

#[derive(Debug, thiserror::Error)]
pub enum PlanError {
    #[error("op {op}: access range outside the access table")]
    AccessIndex { op: u32 },
    #[error("op {op}: target index outside the target table")]
    TargetIndex { op: u32 },
    #[error("bad stream header")]
    BadHeader,
    #[error("unsupported stream version {0}")]
    Version(u32),
    #[error("decode: {0}")]
    Decode(#[from] postcard::Error),
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
}
