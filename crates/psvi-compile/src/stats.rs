//! Service counters: lock-free updates, plain-data snapshots.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::sync::{AtomicU64, Mutex, Ordering, lock};

/// Compile-time histogram buckets: bucket `i` counts compiles of `[2^i, 2^(i+1))` microseconds.
pub const HIST_BUCKETS: usize = 32;

#[derive(Default)]
pub(crate) struct Stats {
    pub requests: [AtomicU64; 3],
    pub dedup_hits: AtomicU64,
    pub ready_hits: AtomicU64,
    pub compiled: AtomicU64,
    pub fast_compiled: AtomicU64,
    pub upgrades: AtomicU64,
    pub priority_bumps: AtomicU64,
    pub hitches: AtomicU64,
    pub hitch_ns: AtomicU64,
    pub skipped_draws: AtomicU64,
    pub hist: [AtomicU64; HIST_BUCKETS],
    pub safe_lane: Mutex<BTreeMap<String, u64>>,
}

impl Stats {
    pub fn record_compile(&self, ns: u64) {
        let us = (ns / 1000).max(1);
        let b = (63 - us.leading_zeros() as usize).min(HIST_BUCKETS - 1);
        self.hist[b].fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_safe_lane(&self, reason: &str) {
        *lock(&self.safe_lane).entry(reason.to_string()).or_default() += 1;
    }

    pub fn snapshot(&self) -> StatsSnapshot {
        let l = |a: &AtomicU64| a.load(Ordering::Relaxed);
        StatsSnapshot {
            requests_needed_now: l(&self.requests[0]),
            requests_registered: l(&self.requests[1]),
            requests_predicted: l(&self.requests[2]),
            dedup_hits: l(&self.dedup_hits),
            ready_hits: l(&self.ready_hits),
            compiled: l(&self.compiled),
            fast_compiled: l(&self.fast_compiled),
            upgrades: l(&self.upgrades),
            priority_bumps: l(&self.priority_bumps),
            hitches: l(&self.hitches),
            hitch_ms: l(&self.hitch_ns) as f64 / 1e6,
            skipped_draws: l(&self.skipped_draws),
            compile_us_log2_hist: self.hist.iter().map(l).collect(),
            safe_lane_by_reason: lock(&self.safe_lane).clone(),
        }
    }
}

/// Counter snapshot.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct StatsSnapshot {
    pub requests_needed_now: u64,
    pub requests_registered: u64,
    pub requests_predicted: u64,
    /// Requests that found an existing handle (in flight or done).
    pub dedup_hits: u64,
    /// Requests that found a ready result.
    pub ready_hits: u64,
    pub compiled: u64,
    pub fast_compiled: u64,
    /// Optimised builds swapped in after a fast build.
    pub upgrades: u64,
    pub priority_bumps: u64,
    /// Waits on the frame path for a result that was not ready.
    pub hitches: u64,
    pub hitch_ms: f64,
    pub skipped_draws: u64,
    /// Bucket i: compiles of [2^i, 2^(i+1)) us.
    pub compile_us_log2_hist: Vec<u64>,
    pub safe_lane_by_reason: BTreeMap<String, u64>,
}
