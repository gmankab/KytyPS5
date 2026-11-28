//! The scan thread: drains the queue in order, runs the engine, reports per interval.

use crate::Config;
use crate::abi::PsviFfiCounters;
use crate::cputime::thread_cpu_ns;
use crate::engine::{Engine, Stats};
use crate::host::{HostLog, HostMemory};
use crate::intake::{Intake, Msg};
use psvi_scan::C;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::mpsc::{Receiver, TryRecvError};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// What the scan thread publishes for readers on other threads.
#[derive(Default)]
pub struct Published {
    pub counters: PsviFfiCounters,
    pub json: String,
}

pub struct Worker {
    pub cfg: Config,
    pub rx: Receiver<Msg>,
    pub intake: Arc<Intake>,
    pub mem: HostMemory,
    pub log: HostLog,
    pub published: Arc<Mutex<Published>>,
}

/// The per-interval baseline.
#[derive(Default)]
struct Mark {
    stats: Stats,
    cpu_ns: u64,
    hook_samples: u64,
    hook_ns: u64,
    at_s: f64,
}

struct Run {
    engine: Engine,
    start: Instant,
    cpu0: u64,
    depth_max: u64,
    last: Mark,
    reports: u64,
}

fn per(x: u64, frames: u64) -> f64 {
    if frames == 0 {
        x as f64
    } else {
        x as f64 / frames as f64
    }
}

impl Worker {
    pub fn run(self) {
        let mut r = Run {
            engine: Engine::new(self.cfg.scan_config()),
            start: Instant::now(),
            cpu0: thread_cpu_ns().unwrap_or(0),
            depth_max: 0,
            last: Mark::default(),
            reports: 0,
        };
        let poll = Duration::from_micros(self.cfg.poll_us.clamp(10, 100_000));
        let interval = Duration::from_secs_f64(self.cfg.report_seconds.max(0.5));
        let mut next_report = Instant::now() + interval;
        let mut since_check = 0u32;
        loop {
            match self.rx.try_recv() {
                Ok(Msg::Event { ev, at }) => {
                    let depth = self.depth(&r);
                    r.depth_max = r.depth_max.max(depth);
                    r.engine.process(&ev, at, &self.mem);
                    self.intake.processed.store(r.engine.processed(), Relaxed);
                    since_check += 1;
                    if since_check >= 256 {
                        since_check = 0;
                        if Instant::now() >= next_report {
                            self.report(&mut r, false);
                            next_report += interval;
                        }
                    }
                }
                Ok(Msg::Reset) => r.engine.reset(),
                Ok(Msg::Stop) | Err(TryRecvError::Disconnected) => break,
                Err(TryRecvError::Empty) => {
                    if Instant::now() >= next_report {
                        self.report(&mut r, false);
                        next_report += interval;
                    }
                    std::thread::sleep(poll);
                }
            }
        }
        self.report(&mut r, true);
    }

    fn depth(&self, r: &Run) -> u64 {
        let offered = self.intake.seq.load(Relaxed);
        let dropped = self.intake.dropped.load(Relaxed);
        let _ = r;
        offered
            .saturating_sub(dropped)
            .saturating_sub(self.intake.processed.load(Relaxed))
    }

    fn report(&self, r: &mut Run, last: bool) {
        r.reports += 1;
        let now_s = r.start.elapsed().as_secs_f64();
        let stats = r.engine.stats();
        let cpu = thread_cpu_ns().unwrap_or(0).saturating_sub(r.cpu0);
        let hs = self.intake.hook_samples.load(Relaxed);
        let hns = self.intake.hook_ns_total.load(Relaxed);
        let d = diff(&stats, &r.last.stats);
        let c = &d.counters;
        let frames = c.get(C::EvSuspendPoint);
        let ops = c.get(C::Draws) + c.get(C::Dispatches);
        let dcpu = cpu.saturating_sub(r.last.cpu_ns);
        let dhs = hs.saturating_sub(r.last.hook_samples);
        let dhns = hns.saturating_sub(r.last.hook_ns);
        let lag = &d.lag_us;
        let on = u8::from(self.intake.enabled.load(Relaxed));
        let line = format!(
            "PSVI t={now_s:.1} dt={:.1} on={on} frames={frames} ev={} rel/f={:.1} seg/f={:.1} draws/f={:.0} disp/f={:.0} \
             lbl/f={:.1} eop/f={:.1} drains/f={:.1} waits/f={:.1} unsup={} unk_op={} absent={} cond_exec={} csub={} \
             rel_unmatched={} rel_other={} rel_walked={} seg_err={} placeholder={} tail_mism={} resync={} drop={} \
             qmax={} lag_us_p50={} p99={} max_interval={} scan_cpu_ms={:.1} scan_cpu_ms/f={:.3} busy_ms/f={:.3} scan_ns/op={:.0} hook_ns={:.0} rbw_seg/f={:.1}",
            now_s - r.last.at_s,
            d.processed,
            per(c.get(C::EvRelease), frames),
            per(c.get(C::Segments), frames),
            per(c.get(C::Draws), frames),
            per(c.get(C::Dispatches), frames),
            per(c.get(C::LabelWrites), frames),
            per(c.get(C::Labels), frames),
            per(c.get(C::Drains), frames),
            per(c.get(C::Waits), frames),
            c.get(C::Unsupported),
            c.unknown_opcodes.iter().sum::<u64>(),
            c.get(C::ExpectedAbsentSeen),
            c.kind("COND_EXEC"),
            c.get(C::EvComputeSubmit),
            c.get(C::ReleasesUnmatched),
            c.get(C::ReleasesMismatched),
            c.get(C::ReleasesAlreadyWalked),
            c.get(C::SegError),
            c.get(C::PlaceholderLabels),
            c.get(C::TailMismatch),
            d.resyncs,
            self.intake.dropped.load(Relaxed),
            r.depth_max,
            lag.quantile(0.5),
            lag.quantile(0.99),
            r.engine.take_lag_max(),
            dcpu as f64 / 1e6,
            per(dcpu, frames) / 1e6,
            per(d.busy_ns, frames) / 1e6,
            if ops == 0 {
                0.0
            } else {
                d.busy_ns as f64 / ops as f64
            },
            if dhs == 0 {
                0.0
            } else {
                dhns as f64 / dhs as f64
            },
            per(d.rbw_segments, frames),
        );
        self.log.line(&line);
        let json = self.json(r, &stats, cpu, last);
        if last || r.reports % self.cfg.json_every.max(1) == 0 {
            self.log.line(&format!("PSVI-JSON {json}"));
        }
        if let Ok(mut p) = self.published.lock() {
            p.counters = self.counters(r, &stats, cpu);
            p.json = json;
        }
        r.last = Mark {
            stats,
            cpu_ns: cpu,
            hook_samples: hs,
            hook_ns: hns,
            at_s: now_s,
        };
        r.depth_max = 0;
    }

    fn counters(&self, r: &Run, s: &Stats, cpu: u64) -> PsviFfiCounters {
        let c = &s.counters;
        let offered = self.intake.seq.load(Relaxed);
        let dropped = self.intake.dropped.load(Relaxed);
        PsviFfiCounters {
            events_enqueued: offered.saturating_sub(dropped),
            events_dropped: dropped,
            events_processed: s.processed,
            queue_depth: self.depth(r),
            queue_depth_max: r.depth_max,
            frames: c.get(C::EvSuspendPoint),
            releases: c.get(C::EvRelease),
            segments: c.get(C::Segments),
            draws: c.get(C::Draws),
            dispatches: c.get(C::Dispatches),
            unsupported_ops: c.get(C::Unsupported),
            unknown_opcodes: c.unknown_opcodes.iter().sum(),
            releases_unmatched: c.get(C::ReleasesUnmatched),
            segment_errors: c.get(C::SegError),
            resyncs: s.resyncs,
            hook_samples: self.intake.hook_samples.load(Relaxed),
            hook_ns_total: self.intake.hook_ns_total.load(Relaxed),
            hook_ns_max: self.intake.hook_ns_max.load(Relaxed),
            scan_thread_cpu_ns: cpu,
            scan_busy_ns: s.busy_ns,
            lag_us_max: s.lag_us.max,
        }
    }

    fn json(&self, r: &Run, s: &Stats, cpu: u64, last: bool) -> String {
        let hook_hist: Vec<u64> = self
            .intake
            .hook_hist
            .iter()
            .map(|a| a.load(Relaxed))
            .collect();
        let rbw: Vec<(String, u16, u64)> = r
            .engine
            .read_before_write(64)
            .into_iter()
            .map(|(reg, n)| (format!("{:?}", reg.space), reg.offset, n))
            .collect();
        let (fault_pages, fault_top) = self.mem.fault_pages(32);
        let fault_top: Vec<(String, u64)> = fault_top
            .into_iter()
            .map(|(p, n)| (format!("{p:#x}"), n))
            .collect();
        let v = serde_json::json!({
            "read_fault_pages": fault_pages,
            "read_fault_top": fault_top,
            "t": r.start.elapsed().as_secs_f64(),
            "final": last,
            "enabled": self.intake.enabled.load(Relaxed),
            "offered": self.intake.seq.load(Relaxed),
            "dropped": self.intake.dropped.load(Relaxed),
            "processed": s.processed,
            "invalid": s.invalid,
            "scan_errors": s.scan_errors,
            "resyncs": s.resyncs,
            "resets": s.resets,
            "busy_ns": s.busy_ns,
            "scan_thread_cpu_ns": cpu,
            "rbw_segments": s.rbw_segments,
            "rbw_registers": r.engine.read_before_write_len(),
            "rbw_top": rbw,
            "lag_us": s.lag_us,
            "hook_ns_hist_log2": hook_hist,
            "hook_samples": self.intake.hook_samples.load(Relaxed),
            "hook_ns_total": self.intake.hook_ns_total.load(Relaxed),
            "hook_ns_max": self.intake.hook_ns_max.load(Relaxed),
            "counters": s.counters.entries(),
        });
        v.to_string()
    }
}

fn diff(now: &Stats, then: &Stats) -> Stats {
    Stats {
        counters: now.counters.since(&then.counters),
        processed: now.processed - then.processed.min(now.processed),
        invalid: now.invalid.saturating_sub(then.invalid),
        scan_errors: now.scan_errors.saturating_sub(then.scan_errors),
        resyncs: now.resyncs.saturating_sub(then.resyncs),
        resets: now.resets.saturating_sub(then.resets),
        busy_ns: now.busy_ns.saturating_sub(then.busy_ns),
        rbw_segments: now.rbw_segments.saturating_sub(then.rbw_segments),
        lag_us: now.lag_us.since(&then.lag_us),
    }
}
