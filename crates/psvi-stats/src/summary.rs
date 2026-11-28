//! The `PerfSummary` line of KytyPS5 (`common/perfSummary.cpp`, `Print`, lines 223-314).
//!
//! The syntax and key set are kept identical so that the reference's tooling works on PSVI runs:
//! - `abrun.sh` (python block) matches `PerfSummary t=(\d+) secs=([\d.]+) (.*)` and reads
//!   `gpu_instr_user/op`, `gpu_cpu_us/op`, `draws`, `dispatches`;
//! - `abrun_multi.sh` (`report`) matches `PerfSummary t=(\d+) secs=([\d.]+) (.*?)(?: \| |$)`
//!   (absolute values only, before the first ` | `) and reads `secs`, `flips`, `gpu_cpu_ms`,
//!   `gpu_instr_user`, `barriers`, `rb_wait_us`, `draws`, `dispatches`;
//! - `replay.sh` (line 48) greps the `PerfSummary total` line for `total t=`, `flips=`, `draws=`,
//!   `dispatches=`, `gpu_cpu_ms=`, `gpu_instr_user=`.
//!
//! In PSVI the "GPU thread" fields (`gpu_cpu_ms`, `gpu_instr_*`, `gpu_csw_*`) describe whatever
//! the caller's [`CostSample`] says: by convention the CPU time of the pipeline threads that
//! replace KytyPS5's GPU command thread (scan .. submit). Unknown values print `na` as the
//! reference does without the interfaces.

use crate::registry::{Registry, Snapshot};

/// KytyPS5 `g_names` (perfSummary.cpp:38-74), in `Counter` order.
#[rustfmt::skip]
pub const REFERENCE_COUNTER_KEYS: &[&str] = &[
    "flips", "draws", "dispatches", "indirect_dispatches", "write_faults",
    "read_faults", "buf_readbacks", "tex_readbacks", "tex_lookups", "buf_lookups",
    "desc_writes", "heap_desc_writes", "pipe_lookups", "pipe_created", "amm_maps",
    "amm_unmaps", "gpu_unmaps", "heap_rebinds", "heap_lookups", "heap_range_skips",
    "depth_recreates", "depth_recreate_us", "img_created", "img_destroyed", "park_hits",
    "park_misses", "park_cap_evicts", "barriers", "layout_transitions",
    "rb_calls", "rb_batches", "rb_submits", "rb_fused",
    "rb_extra_bufs", "rb_neighbour", "rb_handler_us", "rb_flush_us", "rb_submit_us",
    "rb_wait_us", "rb_copy_us", "rb_write_calls", "rb_write_us",
    "rb_queue_ticks", "rb_prod_done", "rb_prod_pending", "rb_prod_open", "rb_after_ticks",
    "rb_prod_wait_us",
    "rb_path_cq", "rb_path_cq_wait_us", "rb_path_cq_total_us",
    "rb_path_fused", "rb_path_fused_wait_us", "rb_path_fused_total_us",
    "rb_path_det", "rb_path_det_wait_us", "rb_path_det_total_us",
    "rb_path_flush", "rb_path_flush_wait_us", "rb_path_flush_total_us",
    "rb_cq_submits", "rb_cq_fence_us", "rb_cq_gpu_busy",
    "zc_resolve_us", "zc_release_us", "zc_fences", "zc_fence_skips", "zc_fence_us",
    "zc_read_waits", "zc_wait_us", "zc_wait_drops", "zc_state_kib",
    "zc_open_waits", "zc_saved",
    "f_wait_gpu_us", "f_wait_guest_us", "f_materialize_us",
    "f_module_lookups", "f_module_hits", "f_module_misses",
    "f_handler_us", "f_invalidate_us", "f_protect_us", "f_lock_wait_us", "f_fast_skips",
    "f_storm_marked", "f_storm_kept", "f_storm_expired",
    "rec_records", "rec_drains", "rec_drain_us",
    "rb_o_guest_calls", "rb_o_guest_waits", "rb_o_guest_wait_us", "rb_o_srt_calls",
    "rb_o_srt_waits", "rb_o_srt_wait_us", "rb_o_pm4_calls", "rb_o_pm4_waits",
    "rb_o_pm4_wait_us", "rb_o_cmdwr_calls", "rb_o_cmdwr_waits", "rb_o_cmdwr_wait_us",
    "rb_o_args_calls", "rb_o_args_waits", "rb_o_args_wait_us", "rb_o_shader_calls",
    "rb_o_shader_waits", "rb_o_shader_wait_us", "rb_o_tex_calls", "rb_o_tex_waits",
    "rb_o_tex_wait_us", "rb_o_other_calls", "rb_o_other_waits", "rb_o_other_wait_us",
    "rb_tick_early", "rb_tick_skipped", "rb_hot_notes", "rb_hot_flushes",
    "rb_mirror_hits", "rb_mirror_misses", "rb_mirror_wait_us", "rb_mirror_copies",
    "la_jobs", "la_resolved", "la_resolve_fails", "la_resolve_heap", "la_resolve_us", "la_dropped",
    "la_lookups", "la_hits", "la_miss_none", "la_miss_changed", "la_miss_gpu", "la_miss_unread",
    "la_reval_us", "la_reval_bytes", "la_verified", "la_verify_mismatches",
    "heap_rebind_us", "heap_dcc_fast_kept", "heap_dcc_fast_slow", "heap_dcc_fast_mismatch",
    "heap_probes_skipped", "heap_probes_updated", "heap_probe_ns",
    "alias_evicts", "alias_keeps", "alias_publishes", "alias_stale_reads",
    "mesh_ind_gpu", "mesh_ind_gpu_records", "mesh_ind_gpu_passes",
];

/// KytyPS5 `g_gauge_names` (perfSummary.cpp:33).
pub const GAUGE_KEYS: &[&str] = &["park_mb_peak", "vram_mb_peak"];

/// Cumulative cost figures since the start, supplied by the caller at each report (this crate
/// reads no OS interfaces). `None` prints `na`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CostSample {
    pub gpu_cpu_ms: Option<f64>,
    pub gpu_instr_user: Option<u64>,
    pub gpu_instr_kernel: Option<u64>,
    pub gpu_csw_vol: u64,
    pub gpu_csw_invol: u64,
    pub proc_cpu_ms: f64,
    pub proc_minflt: u64,
    pub proc_majflt: u64,
    pub proc_csw_vol: u64,
    pub proc_csw_invol: u64,
    /// The recording thread (`rec_cpu_ms`, `rec_busy`); printed only when known.
    pub rec_cpu_ms: Option<f64>,
}

fn diff_opt_u(a: Option<u64>, b: Option<u64>) -> Option<u64> {
    Some(b?.saturating_sub(a?))
}

/// One summary line, formatted exactly as `Print` does (perfSummary.cpp:223-314). `deltas` are
/// the interval values of `names` (flips first, as in the reference), `gauges` the interval
/// peaks of `gauge_names`. Ends with a newline.
#[allow(clippy::too_many_arguments)]
pub fn format_summary_line(
    tag: &str,
    secs: f64,
    names: &[String],
    deltas: &[u64],
    gauge_names: &[String],
    gauges: &[u64],
    from: &CostSample,
    to: &CostSample,
) -> String {
    use std::fmt::Write;
    let count = |key: &str| -> u64 {
        names
            .iter()
            .position(|n| n == key)
            .and_then(|i| deltas.get(i).copied())
            .unwrap_or(0)
    };
    let flips = count("flips");
    let draws = count("draws");
    let ops = draws + count("dispatches");
    let frames = if flips != 0 { flips as f64 } else { 1.0 };
    let gpu_ms = match (from.gpu_cpu_ms, to.gpu_cpu_ms) {
        (Some(a), Some(b)) => Some(b - a),
        _ => None,
    };
    let user = diff_opt_u(from.gpu_instr_user, to.gpu_instr_user);
    let kernel = diff_opt_u(from.gpu_instr_kernel, to.gpu_instr_kernel);
    let csw_vol = to.gpu_csw_vol.saturating_sub(from.gpu_csw_vol);
    let csw_invol = to.gpu_csw_invol.saturating_sub(from.gpu_csw_invol);
    let proc_ms = to.proc_cpu_ms - from.proc_cpu_ms;
    let minflt = to.proc_minflt.saturating_sub(from.proc_minflt);
    let majflt = to.proc_majflt.saturating_sub(from.proc_majflt);

    let mut line = String::with_capacity(8192);
    line.push_str("PerfSummary ");
    let _ = write!(line, "{tag} secs={secs:.1}");
    for (n, v) in names.iter().zip(deltas) {
        let _ = write!(line, " {n}={v}");
    }
    for (n, v) in gauge_names.iter().zip(gauges) {
        let _ = write!(line, " {n}={v}");
    }
    match gpu_ms {
        Some(ms) => {
            let _ = write!(line, " gpu_cpu_ms={ms:.0}");
        }
        None => line.push_str(" gpu_cpu_ms=na"),
    }
    if let (Some(a), Some(b)) = (from.rec_cpu_ms, to.rec_cpu_ms) {
        let rec = b - a;
        let busy = rec / if secs > 0.0 { secs * 1e3 } else { 1.0 };
        let _ = write!(line, " rec_cpu_ms={rec:.0} rec_busy={busy:.3}");
    }
    match user {
        Some(u) => {
            let _ = write!(line, " gpu_instr_user={u}");
        }
        None => line.push_str(" gpu_instr_user=na"),
    }
    match kernel {
        Some(k) => {
            let _ = write!(line, " gpu_instr_kernel={k}");
        }
        None => line.push_str(" gpu_instr_kernel=na"),
    }
    let _ = write!(line, " gpu_csw_vol={csw_vol} gpu_csw_invol={csw_invol}");
    let _ = write!(
        line,
        " proc_cpu_ms={proc_ms:.0} proc_minflt={minflt} proc_majflt={majflt}"
    );
    let _ = write!(
        line,
        " proc_csw_vol={} proc_csw_invol={}",
        to.proc_csw_vol.saturating_sub(from.proc_csw_vol),
        to.proc_csw_invol.saturating_sub(from.proc_csw_invol)
    );
    let g = gpu_ms.unwrap_or(0.0);
    let fps = flips as f64 / if secs > 0.0 { secs } else { 1.0 };
    let _ = write!(line, " | fps={fps:.2} gpu_cpu_ms/f={:.2}", g / frames);
    if let Some(u) = user {
        let _ = write!(line, " gpu_Minstr_user/f={:.2}", u as f64 / frames * 1e-6);
    }
    if let Some(k) = kernel {
        let _ = write!(line, " gpu_Minstr_kernel/f={:.2}", k as f64 / frames * 1e-6);
    }
    let _ = write!(
        line,
        " gpu_csw_vol/f={:.1} gpu_csw_invol/f={:.1}",
        csw_vol as f64 / frames,
        csw_invol as f64 / frames
    );
    // The reference skips index 0 (flips) here.
    for (n, v) in names.iter().zip(deltas).skip(1) {
        let _ = write!(line, " {n}/f={:.1}", *v as f64 / frames);
    }
    let _ = write!(
        line,
        " proc_cpu_ms/f={:.1} proc_minflt/f={:.0} proc_majflt/f={:.1}",
        proc_ms / frames,
        minflt as f64 / frames,
        majflt as f64 / frames
    );
    let calls = count("rb_calls");
    if calls != 0 {
        let _ = write!(
            line,
            " rb_per_fault_us={:.1}",
            count("rb_handler_us") as f64 / calls as f64
        );
    }
    let batches = count("rb_batches");
    if batches != 0 {
        let _ = write!(
            line,
            " rb_submits/batch={:.2}",
            count("rb_submits") as f64 / batches as f64
        );
    }
    if ops != 0 {
        let _ = write!(line, " | gpu_cpu_us/op={:.1}", g * 1e3 / ops as f64);
        if let Some(u) = user {
            let _ = write!(line, " gpu_instr_user/op={:.0}", u as f64 / ops as f64);
        }
        if let Some(k) = kernel {
            let _ = write!(line, " gpu_instr_kernel/op={:.0}", k as f64 / ops as f64);
        }
    }
    line.push('\n');
    line
}

/// The interval reporter. The caller ticks it (from a thread it already has, e.g. the
/// completion thread once per batch or the presenter once per flip); it never starts a thread.
#[derive(Debug)]
pub struct PerfSummary {
    registry: Registry,
    period: u32,
    start_s: f64,
    index: u64,
    first: (Snapshot, CostSample),
    last: (Snapshot, CostSample, f64),
    total_printed: bool,
}

impl PerfSummary {
    /// Period from a `KYTY_PERF_SUMMARY`-style setting (perfSummary.cpp:538-546): empty or `0`
    /// is off, `n >= 2` is every n s, anything else on (10 s).
    pub fn period_from_setting(value: &str) -> Option<u32> {
        if value.is_empty() || value.starts_with('0') {
            return None;
        }
        let digits: String = value.chars().take_while(|c| c.is_ascii_digit()).collect();
        match digits.parse::<u64>() {
            Ok(n) if n >= 2 => Some(n.min(u32::MAX as u64) as u32),
            _ => Some(10),
        }
    }

    pub fn new(registry: Registry, period_s: u32, now_s: f64, cost: CostSample) -> Self {
        let first = registry.take();
        Self {
            registry,
            period: period_s.max(1),
            start_s: now_s,
            index: 0,
            first: (first.clone(), cost),
            last: (first, cost, now_s),
            total_printed: false,
        }
    }

    pub fn period(&self) -> u32 {
        self.period
    }

    /// Time of the next report (seconds, the caller's clock).
    pub fn next_due(&self) -> f64 {
        self.start_s + ((self.index + 1) * self.period as u64) as f64
    }

    /// Returns the line for the interval that ended, if one is due at `now_s`. The tag is
    /// `t=<index*period>` as in the reference (perfSummary.cpp:563), `secs` the measured span.
    pub fn tick(&mut self, now_s: f64, cost: impl FnOnce() -> CostSample) -> Option<String> {
        if self.total_printed || now_s < self.next_due() {
            return None;
        }
        self.index += 1;
        let tag = format!("t={}", self.index * self.period as u64);
        Some(self.report(&tag, now_s, cost()))
    }

    /// Forces an interval line now (for tests and shutdown flushes) with the given tag index.
    fn report(&mut self, tag: &str, now_s: f64, cost: CostSample) -> String {
        let now = self.registry.take();
        let (prev, prev_cost, prev_t) = &self.last;
        let line = format_summary_line(
            tag,
            now_s - prev_t,
            &self.registry.counter_names(),
            &now.delta(prev),
            &self.registry.gauge_names(),
            &now.gauges,
            prev_cost,
            &cost,
        );
        self.last = (now, cost, now_s);
        line
    }

    /// The `PerfSummary total t=<secs>` line over the whole run (once; `None` afterwards).
    pub fn total(&mut self, now_s: f64, cost: CostSample) -> Option<String> {
        if self.total_printed {
            return None;
        }
        self.total_printed = true;
        let now = self.registry.snapshot();
        let secs = now_s - self.start_s;
        let tag = format!("total t={secs:.0}");
        Some(format_summary_line(
            &tag,
            secs,
            &self.registry.counter_names(),
            &now.delta(&self.first.0),
            &self.registry.gauge_names(),
            &self.registry.run_peaks(),
            &self.first.1,
            &cost,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keys_match_reference_count() {
        // Counter::Count in perfSummary.h has 153 entries (one name each in g_names).
        assert_eq!(REFERENCE_COUNTER_KEYS.len(), 153);
        let mut seen = std::collections::HashSet::new();
        assert!(REFERENCE_COUNTER_KEYS.iter().all(|k| seen.insert(*k)));
    }

    #[test]
    fn period_setting() {
        assert_eq!(PerfSummary::period_from_setting(""), None);
        assert_eq!(PerfSummary::period_from_setting("0"), None);
        assert_eq!(PerfSummary::period_from_setting("1"), Some(10));
        assert_eq!(PerfSummary::period_from_setting("5"), Some(5));
        assert_eq!(PerfSummary::period_from_setting("yes"), Some(10));
    }

    #[test]
    fn line_shape() {
        let r = Registry::new();
        r.counter("flips").unwrap().add(20);
        r.counter("draws").unwrap().add(1000);
        r.counter("dispatches").unwrap().add(500);
        let c0 = CostSample {
            gpu_cpu_ms: Some(0.0),
            gpu_instr_user: Some(0),
            ..Default::default()
        };
        let mut p = PerfSummary::new(r.clone(), 5, 100.0, c0);
        r.counter("flips").unwrap().add(10);
        r.counter("draws").unwrap().add(3000);
        assert!(p.tick(104.0, || c0).is_none());
        let c1 = CostSample {
            gpu_cpu_ms: Some(150.0),
            gpu_instr_user: Some(3_000_000),
            ..Default::default()
        };
        let line = p.tick(105.0, || c1).unwrap();
        assert!(line.starts_with("PerfSummary t=5 secs=5.0 flips=10 draws=3000 dispatches=0 "));
        assert!(line.contains(" gpu_cpu_ms=150 "));
        assert!(line.contains(" gpu_instr_kernel=na "));
        assert!(line.contains(" | fps=2.00 gpu_cpu_ms/f=15.00 gpu_Minstr_user/f=0.30 "));
        assert!(line.contains(" draws/f=300.0 "));
        assert!(line.ends_with(" | gpu_cpu_us/op=50.0 gpu_instr_user/op=1000\n"));
        let total = p.total(105.0, c1).unwrap();
        assert!(total.starts_with("PerfSummary total t=5 secs=5.0 flips=10 draws=3000 "));
        assert!(p.total(106.0, c1).is_none());
    }
}
