//! Counters and observability (ARCHITECTURE §12).
//!
//! - [`Registry`]: named counters, peak gauges and histograms, reachable from the context value
//!   that owns it (no globals). Handles ([`Counter`], [`Gauge`], [`Histogram`]) are cheap clones
//!   of one atomic each; adding costs one relaxed `fetch_add`.
//! - [`StageStats`]: the per-stage set (ops, busy microseconds, queue depth, latency histogram).
//! - [`FrameAggregator`]: per-frame deltas of every counter at each flip, kept in a bounded ring.
//! - [`PerfSummary`]: the KytyPS5 `PerfSummary ...` line, same syntax and the same keys
//!   (reference: `common/perfSummary.cpp` `Print`), driven by the caller's tick (no thread), so
//!   the reference's A/B scripts (`abrun.sh`, `abrun_multi.sh --report`, `replay.sh`) read PSVI
//!   logs unchanged.
//! - [`Toggles`]: the reference's runtime-toggle file (`common/runtimeToggles.h`): `name=0|1`
//!   lines, re-read by a caller-driven tick at most every 250 ms, values cached per tick.

#![forbid(unsafe_code)]

mod frame;
mod registry;
mod summary;
mod toggles;

pub use frame::{FrameAggregator, FrameRecord, WindowStats};
pub use registry::{
    Counter, Gauge, HISTOGRAM_BUCKETS, Histogram, HistogramSnapshot, Registry, Snapshot, StageStats,
};
pub use summary::{
    CostSample, GAUGE_KEYS, PerfSummary, REFERENCE_COUNTER_KEYS, format_summary_line,
};
pub use toggles::{ToggleSnapshot, Toggles, find_toggle};

/// Errors of this crate.
#[derive(Debug, thiserror::Error)]
pub enum StatsError {
    #[error("counter name {0:?} is not a plain key (allowed: a-z, 0-9, _)")]
    BadName(String),
    #[error("toggle file: {0}")]
    Io(#[from] std::io::Error),
}
