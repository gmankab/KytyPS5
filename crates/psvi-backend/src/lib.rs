//! The reloadable PSVI backend (ARCHITECTURE §3.2, §4.4 layer 4).
//!
//! Built as a `cdylib` (loaded and hot-reloaded by `psvi-replayd`, later by KytyPS5) and as an
//! `rlib` (tests, in-process use). The C interface ([`ffi`], layouts in `psvi_host::abi`) is
//! narrow: version handshake, create/destroy a context, feed intake events, run or step,
//! fetch results as JSON bytes. All state lives in the context ([`Backend`]); there are no
//! statics, so dropping the context and unloading the library leaves nothing behind.
//!
//! Work is a pipeline of [`Stage`]s with serialisable inputs and outputs: intake (validates and
//! counts events) -> SCAN ([`stages::ScanStage`]: `psvi_scan::Scanner` over the host's guest
//! memory as of each event). Results carry the scan counters, per-segment register hashes, the
//! self-containment report and, with `verify_oracle` in the config, the comparison with a
//! KytyPS5 oracle dump (ARCHITECTURE §12).
//!
//! The full chain (resolve -> plan -> record -> submit -> complete) is [`chain::Chain`], with
//! resolve / record / submit as trait-object slots supplied by the host; [`plan_adapter`] turns
//! resolved ops (`psvi_ir::resolved`) into plan input (`psvi_ir::plan`); [`labels`] hands plan
//! labels to `psvi-sync`'s label table; [`lane::safe_lane`] is the one safe-lane boundary.
//! [`complete::CompleteStage`] executes the non-draw ops' host actions in op order (null
//! rendering: right after resolve).
//!
//! `unsafe` appears only in [`ffi`], at the C boundary.

#![deny(unsafe_code)]

pub mod chain;
pub mod complete;
pub mod ffi;
#[cfg(feature = "gpu")]
pub mod gpu_sync;
pub mod labels;
pub mod lane;
mod pipeline;
pub mod plan_adapter;
#[cfg(feature = "render")]
pub mod render;
pub mod stage;
pub mod stages;

pub use pipeline::{Backend, Config, Results, SelfContainment, StageTime, VerifyResult};
pub use stage::{DynStage, Stage, StageCx};

/// Identifies this build in results (edit to tell builds apart in A/B runs).
pub const BACKEND_NAME: &str = "psvi-backend/m2-scan";

/// Errors of the backend.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("bad config: {0}")]
    Config(String),
    #[error("bad intake events: {0}")]
    Events(String),
    #[error("stage {stage}: {msg}")]
    Stage { stage: &'static str, msg: String },
    #[error("serialisation: {0}")]
    Serde(String),
}
