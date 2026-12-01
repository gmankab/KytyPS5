//! `PSVI_DIAG_CPU_WRITES=1`: where the render thread's `cpu_writes` step (PSVI-STEPS) goes,
//! as a `PSVI-CPUW` JSON line every 5 s (per collect that reported something, and per second):
//!
//! - `source_ms`: the CPU-write source's collect (Windows: compare of watched pages, scan of the
//!   fault bits, re-protect system calls; Linux: the write-protect tracker), plus the content
//!   watch of uncovered pages;
//! - `lower_ms`: the renderer's side (`Lowering::memory_changed_ranges`: texture-cache
//!   invalidation, arena ranges marked for refresh, carried taint healed);
//! - `pages_ms`: the page list and the overlay;
//! - `resolve_ms`: `ResolveStage::cpu_wrote` (heap tables, GPU-written set, CPU-owned pages);
//! - what was reported: ranges, MiB, of those the MiB some arena extent holds (re-read before
//!   the next op) and the cache images retired.
//!
//! On Windows the CPU-write source adds a `PSVI-CPUW-CLASS` line (by memory class and block,
//! `crate::win_writes`).

use std::time::{Duration, Instant};

#[derive(Debug)]
pub struct CpuWriteSteps {
    since: Instant,
    applies: u64,
    reported: u64,
    ns: [u64; 4],
    ranges: u64,
    bytes: u64,
    arena_bytes: u64,
    images: u64,
}

impl CpuWriteSteps {
    /// On with `PSVI_DIAG_CPU_WRITES=1`.
    pub fn from_env() -> Option<Self> {
        std::env::var("PSVI_DIAG_CPU_WRITES").is_ok_and(|v| v == "1").then(Self::new)
    }

    pub fn new() -> Self {
        Self {
            since: Instant::now(),
            applies: 0,
            reported: 0,
            ns: [0; 4],
            ranges: 0,
            bytes: 0,
            arena_bytes: 0,
            images: 0,
        }
    }

    /// One apply: the instants after the source, the renderer's side, the page list, resolve
    /// (`t[0]` is the start); `ranges` reported, `arena_bytes` of them under arena extents,
    /// `images` retired from the texture cache.
    pub fn note(&mut self, t: [Instant; 5], ranges: &[(u64, u64)], arena_bytes: u64, images: u64) {
        self.applies += 1;
        for i in 0..4 {
            self.ns[i] += t[i + 1].saturating_duration_since(t[i]).as_nanos() as u64;
        }
        if !ranges.is_empty() {
            self.reported += 1;
        }
        self.ranges += ranges.len() as u64;
        self.bytes += ranges.iter().map(|r| r.1.saturating_sub(r.0)).sum::<u64>();
        self.arena_bytes += arena_bytes;
        self.images += images;
    }

    /// The line, every 5 s (counters start over).
    pub fn line(&mut self) -> Option<String> {
        let dt = self.since.elapsed();
        if dt < Duration::from_secs(5) {
            return None;
        }
        let s = dt.as_secs_f64();
        let per = self.reported.max(1) as f64;
        let ms = |n: u64| n as f64 / 1e6;
        let mib = |b: u64| b as f64 / (1 << 20) as f64;
        let l = format!(
            "PSVI-CPUW {{\"secs\":{s:.1},\"applies\":{},\"reported\":{},\"per_report\":{{\"source_ms\":{:.3},\"lower_ms\":{:.3},\"pages_ms\":{:.3},\"resolve_ms\":{:.3},\"ranges\":{:.1},\"mib\":{:.2},\"arena_mib\":{:.2},\"images\":{:.2}}},\"per_sec\":{{\"ms\":{:.2},\"mib\":{:.2}}}}}",
            self.applies,
            self.reported,
            ms(self.ns[0]) / per,
            ms(self.ns[1]) / per,
            ms(self.ns[2]) / per,
            ms(self.ns[3]) / per,
            self.ranges as f64 / per,
            mib(self.bytes) / per,
            mib(self.arena_bytes) / per,
            self.images as f64 / per,
            ms(self.ns.iter().sum()) / s,
            mib(self.bytes) / s,
        );
        *self = Self::new();
        Some(l)
    }
}

impl Default for CpuWriteSteps {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn line_after_five_seconds() {
        let mut d = CpuWriteSteps::new();
        let t0 = Instant::now();
        let t = [t0, t0 + Duration::from_millis(2), t0 + Duration::from_millis(3), t0 + Duration::from_millis(3), t0 + Duration::from_millis(4)];
        d.note(t, &[(0x1000, 0x3000), (0x8000, 0x9000)], 0x1000, 2);
        assert!(d.line().is_none());
        d.since -= Duration::from_secs(6);
        let l = d.line().expect("line");
        assert!(l.starts_with("PSVI-CPUW {"), "{l}");
        let j: serde_json::Value = serde_json::from_str(&l["PSVI-CPUW ".len()..]).expect("json");
        assert_eq!(j["reported"], 1);
        assert_eq!(j["per_report"]["ranges"], 2.0);
        assert!((j["per_report"]["source_ms"].as_f64().unwrap() - 2.0).abs() < 1e-9);
        assert!((j["per_report"]["lower_ms"].as_f64().unwrap() - 1.0).abs() < 1e-9);
        assert!(d.line().is_none(), "counters start over");
    }
}
