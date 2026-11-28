//! The LEGACY engine (option `engine = 1`): the observer's first version, which drove
//! `psvi_scan::Scanner` directly instead of the backend pipeline, with every guest read copied
//! through the host callback. Kept only as a measured factor in the live/replay comparison;
//! the default path is the backend pipeline (`worker`).

use crate::hist::Hist;
use psvi_ir::{IntakeEvent, IntakeKind, RegRef, SegmentOutput};
use psvi_pm4::walk::CommandMemory;
use psvi_scan::{C, Counters, ScanConfig, Scanner};
use std::collections::BTreeMap;
use std::time::Instant;

/// Dwords of a released REWIND (2) plus the chaining INDIRECT_BUFFER after it (4).
pub const REWIND_AND_CHAIN_DWORDS: u32 = 6;

/// Element-wise `a += b`.
pub fn add_counters(a: &mut Counters, b: &Counters) {
    let add = |x: &mut Vec<u64>, y: &Vec<u64>| {
        if x.len() < y.len() {
            x.resize(y.len(), 0);
        }
        for (p, q) in x.iter_mut().zip(y) {
            *p += q;
        }
    };
    add(&mut a.scalars, &b.scalars);
    add(&mut a.packet_kinds, &b.packet_kinds);
    add(&mut a.unsupported, &b.unsupported);
    add(&mut a.unknown_opcodes, &b.unknown_opcodes);
}

/// Cumulative engine statistics (diffed per report interval).
#[derive(Clone, Debug, Default)]
pub struct Stats {
    pub counters: Counters,
    pub processed: u64,
    pub invalid: u64,
    pub scan_errors: u64,
    pub resyncs: u64,
    pub resets: u64,
    pub busy_ns: u64,
    /// Segments with at least one read-before-write register.
    pub rbw_segments: u64,
    /// Release (and submit) enqueue to scan done, µs.
    pub lag_us: Hist,
}

pub struct Engine {
    cfg: ScanConfig,
    scanner: Scanner,
    /// Counters of scanners replaced by a reset.
    retired: Counters,
    stats: Stats,
    /// Self-containment set: register -> segments in which it was read before written.
    rbw: BTreeMap<RegRef, u64>,
    lag_max_interval: u64,
}

impl Engine {
    pub fn new(cfg: ScanConfig) -> Self {
        Self {
            scanner: Scanner::new(cfg.clone()),
            cfg,
            retired: Counters::default(),
            stats: Stats::default(),
            rbw: BTreeMap::new(),
            lag_max_interval: 0,
        }
    }

    /// Starts over with a fresh scan state; counters keep accumulating.
    pub fn reset(&mut self) {
        let old = std::mem::replace(&mut self.scanner, Scanner::new(self.cfg.clone()));
        add_counters(&mut self.retired, old.counters());
        self.stats.resets += 1;
    }

    /// Scans one event with guest memory "now".
    pub fn process<M: CommandMemory>(&mut self, ev: &IntakeEvent, enqueued: Instant, mem: &M) {
        self.stats.processed += 1;
        if ev.validate().is_err() {
            self.stats.invalid += 1;
            return;
        }
        let t = Instant::now();
        let unmatched = self.scanner.counters().get(C::ReleasesUnmatched);
        self.scan(ev, mem);
        // A release no parked walk waits for (the submit that started the chain was missed,
        // e.g. after a reset): resume the chain at the released REWIND itself.
        if let IntakeKind::Release { rewind } = ev.intake_kind()
            && self.scanner.counters().get(C::ReleasesUnmatched) > unmatched
        {
            self.stats.resyncs += 1;
            let sub = IntakeEvent::submit(ev.seq, 1, 0, rewind, REWIND_AND_CHAIN_DWORDS);
            self.scan(&sub, mem);
        }
        self.stats.busy_ns += t.elapsed().as_nanos() as u64;
        if ev.exposes_commands() {
            let us = enqueued.elapsed().as_micros() as u64;
            self.stats.lag_us.add(us);
            self.lag_max_interval = self.lag_max_interval.max(us);
        }
    }

    fn scan<M: CommandMemory>(&mut self, ev: &IntakeEvent, mem: &M) {
        let Self {
            scanner,
            stats,
            rbw,
            ..
        } = self;
        let mut sink = |o: &SegmentOutput| {
            if !o.verify.read_before_write.is_empty() {
                stats.rbw_segments += 1;
                for r in &o.verify.read_before_write {
                    *rbw.entry(*r).or_default() += 1;
                }
            }
        };
        if scanner.on_event(ev, mem, &mut sink).is_err() {
            stats.scan_errors += 1;
        }
    }

    /// Cumulative statistics.
    pub fn stats(&self) -> Stats {
        let mut s = self.stats.clone();
        s.counters = self.retired.clone();
        add_counters(&mut s.counters, self.scanner.counters());
        s
    }

    /// The self-containment set, most frequent first.
    pub fn read_before_write(&self, max: usize) -> Vec<(RegRef, u64)> {
        let mut v: Vec<(RegRef, u64)> = self.rbw.iter().map(|(r, n)| (*r, *n)).collect();
        v.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        v.truncate(max);
        v
    }

    /// The largest lag since the last call, µs.
    pub fn take_lag_max(&mut self) -> u64 {
        std::mem::take(&mut self.lag_max_interval)
    }

    /// Events taken so far (cheap; no counter copy).
    pub fn processed(&self) -> u64 {
        self.stats.processed
    }

    /// Takes the self-containment counts gathered since the last call.
    pub fn take_read_before_write(&mut self) -> Vec<(RegRef, u64)> {
        std::mem::take(&mut self.rbw).into_iter().collect()
    }

    pub fn read_before_write_len(&self) -> usize {
        self.rbw.len()
    }
}
