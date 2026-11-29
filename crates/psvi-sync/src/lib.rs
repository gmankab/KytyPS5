//! Event-driven completion and label model (ARCHITECTURE §6), independent of Vulkan.
//!
//! - [`ReorderBuffer`]: workers produce out of order, one consumer takes strictly in sequence.
//! - [`LabelTable`]: guest label writes scheduled against a completion value, applied in order by
//!   one completion thread blocked in a [`CompletionSource`], with address-keyed parked waiters.
//! - [`label`]: the guest's 56-bit wrap-aware label predicate [K4 §1].
//!
//! Nothing here polls: every blocking operation parks on a condition variable or in the source.
//! Under `--cfg loom` the primitives are loom's, for the model tests in `tests/loom.rs`.

#![forbid(unsafe_code)]
// `GuestSyncSink` is deprecated for other crates; this crate still provides it.
#![allow(deprecated)]

mod error;
pub mod label;
mod prims;
mod reorder;
mod table;

pub use error::SyncError;
pub use label::label_reached;
pub use reorder::ReorderBuffer;
#[allow(deprecated)]
pub use table::GuestSyncSink;
pub use table::{CompletionSource, HostSync, LabelStats, LabelTable, LabelTableConfig, LabelWrite, Width};
