//! Drives the scan over a KytyPS5 capture: reconstructs the intake event stream from the call
//! records (Submit, ReleaseRewind, SuspendPoint, FrameEnd, Shader) with guest memory as of each
//! call, the way the capture tools walk it, and gathers per-frame figures for the cross-check
//! against docs/evidence E3.

use crate::counters::{C, Counters};
use crate::mem::{CaptureMem, PageStore, Recorder, Replay};
use crate::scan::{ScanConfig, ScanError, Scanner};
use psvi_capture::{Call, Capture};
use psvi_ir::state::{Group, GroupId, SnapshotId, regs as irregs};
use psvi_ir::{IntakeEvent, IntakeKind, Op, SegmentOutput};
use std::cell::RefCell;
use std::collections::HashMap;
use std::time::{Duration, Instant};

/// The intake events of a capture, in call order (`origin` = call index).
pub fn intake_events(cap: &Capture) -> Result<Vec<IntakeEvent>, ScanError> {
    let mut out = Vec::new();
    for rec in cap.calls() {
        let rec = rec.map_err(|e| ScanError::Capture(e.to_string()))?;
        let origin = u64::from(rec.index);
        let seq = out.len() as u64;
        let kind = match rec.call() {
            Call::Submit {
                queue,
                address,
                dwords,
            } => IntakeEvent::submit(seq, origin, queue, address, dwords).kind,
            Call::ReleaseRewind { rewind } => IntakeKind::Release { rewind },
            Call::SuspendPoint => IntakeKind::SuspendPoint,
            Call::FrameEnd { flip } => IntakeKind::Flip { flip },
            Call::Shader(s) => IntakeKind::ShaderRegistered {
                address: s.address,
                shader_type: s.shader_type,
                code_bytes: s.code_size_bytes,
            },
            _ => continue,
        };
        out.push(IntakeEvent::new(seq, origin, kind));
    }
    Ok(out)
}

#[derive(Clone, Debug)]
pub struct RunOptions {
    pub scan: ScanConfig,
    /// Stop after this many frames (counted by suspend points).
    pub max_frames: Option<u32>,
    /// Also record the pages read and re-run the scan from memory, to time the scan alone.
    pub measure: bool,
    /// Replay passes over the recorded pages (the fastest is reported).
    pub replay_repeat: u32,
}

impl Default for RunOptions {
    fn default() -> Self {
        Self {
            scan: ScanConfig::default(),
            max_frames: None,
            measure: true,
            replay_repeat: 3,
        }
    }
}

/// Per-frame figures.
#[derive(Clone, Debug, Default)]
pub struct FrameReport {
    /// `None`: events before the first suspend point.
    pub index: Option<u32>,
    pub counters: Counters,
    /// Render-target changes between consecutive draws of a queue (E3 §3 key: CB_COLOR0-7_BASE,
    /// DB_Z_READ_BASE, DB_Z_INFO).
    pub rt_changes: u64,
    pub distinct_rt_sets: u64,
    /// Scan time over the capture view, and over recorded pages (if measured).
    pub scan_time: Duration,
    pub replay_time: Option<Duration>,
}

impl FrameReport {
    pub fn ops(&self) -> u64 {
        self.counters.get(C::Draws) + self.counters.get(C::Dispatches)
    }
}

#[derive(Clone, Debug, Default)]
pub struct RunReport {
    pub frames: Vec<FrameReport>,
    pub total: Counters,
    pub events: usize,
    pub scan_time: Duration,
    pub replay_time: Option<Duration>,
    /// Page versions recorded and their bytes.
    pub recorded_pages: (usize, usize),
    pub table_cache_entries: usize,
}

/// Tracks render-target tuples per queue from the segment outputs.
#[derive(Default)]
struct RtTracker {
    snap_rt: HashMap<SnapshotId, GroupId>,
    rt_key: HashMap<GroupId, [u32; 10]>,
    last: HashMap<u32, [u32; 10]>,
    sets: std::collections::HashSet<[u32; 10]>,
    changes: u64,
}

impl RtTracker {
    fn segment(&mut self, out: &SegmentOutput) {
        for v in out
            .groups
            .iter()
            .filter(|v| v.group == Group::RenderTargets)
        {
            let vals = out.group_values(v);
            let at = |o: u32| {
                Group::RenderTargets
                    .position(psvi_ir::RegSpace::Context, o)
                    .and_then(|p| vals.get(p).copied())
                    .unwrap_or(0)
            };
            let mut k = [0u32; 10];
            for (i, slot) in k.iter_mut().enumerate().take(8) {
                *slot = at(irregs::CB_COLOR0_BASE + irregs::CB_COLOR_STRIDE * i as u32);
            }
            k[8] = at(irregs::DB_Z_READ_BASE);
            k[9] = at(irregs::DB_Z_INFO);
            self.rt_key.insert(v.id, k);
        }
        for s in &out.snapshots {
            self.snap_rt.insert(s.id, s.group(Group::RenderTargets));
        }
        for op in &out.ops {
            if let Op::Draw(d) = op {
                let Some(k) = self
                    .snap_rt
                    .get(&d.snapshot)
                    .and_then(|g| self.rt_key.get(g))
                    .copied()
                else {
                    continue;
                };
                self.sets.insert(k);
                if let Some(prev) = self.last.insert(out.segment.queue, k)
                    && prev != k
                {
                    self.changes += 1;
                }
            }
        }
    }

    fn take_frame(&mut self) -> (u64, u64) {
        let r = (self.changes, self.sets.len() as u64);
        self.changes = 0;
        self.sets.clear();
        r
    }
}

/// Runs the scan over a capture. `on_segment(frame, output)` sees every segment.
pub fn run_capture(
    cap: &Capture,
    opts: &RunOptions,
    mut on_segment: impl FnMut(Option<u32>, &SegmentOutput),
) -> Result<RunReport, ScanError> {
    let events = intake_events(cap)?;
    // Frame of each event; events up to the cut.
    let mut frame_of = Vec::with_capacity(events.len());
    let mut frame: Option<u32> = None;
    let mut cut = events.len();
    for (i, e) in events.iter().enumerate() {
        if e.kind == IntakeKind::SuspendPoint {
            let next = frame.map_or(0, |f| f + 1);
            if opts.max_frames.is_some_and(|m| next >= m) {
                cut = i;
                break;
            }
            frame = Some(next);
        }
        frame_of.push(frame);
    }
    let events = &events[..cut];

    let store = RefCell::new(PageStore::new());
    let mut scanner = Scanner::new(opts.scan.clone());
    let mut rt = RtTracker::default();
    let mut report = RunReport {
        events: events.len(),
        ..Default::default()
    };
    let mut cur = FrameReport {
        index: frame_of.first().copied().flatten(),
        ..Default::default()
    };
    let mut at_frame_start = Counters::default();
    let finish =
        |cur: &mut FrameReport, scanner: &Scanner, rt: &mut RtTracker, at: &mut Counters| {
            cur.counters = scanner.counters().since(at);
            *at = scanner.counters().clone();
            (cur.rt_changes, cur.distinct_rt_sets) = rt.take_frame();
        };
    for (i, ev) in events.iter().enumerate() {
        if frame_of[i] != cur.index {
            finish(&mut cur, &scanner, &mut rt, &mut at_frame_start);
            report.frames.push(std::mem::take(&mut cur));
            cur.index = frame_of[i];
        }
        let f = frame_of[i];
        let t = Instant::now();
        let mut sink = |out: &SegmentOutput| {
            rt.segment(out);
            on_segment(f, out);
        };
        if opts.measure {
            let mem = Recorder::new(CaptureMem(cap.memory_at(ev.origin as u32)), ev.seq, &store);
            scanner.on_event(ev, &mem, &mut sink)?;
        } else {
            let mem = CaptureMem(cap.memory_at(ev.origin as u32));
            scanner.on_event(ev, &mem, &mut sink)?;
        }
        let dt = t.elapsed();
        cur.scan_time += dt;
        report.scan_time += dt;
    }
    finish(&mut cur, &scanner, &mut rt, &mut at_frame_start);
    report.frames.push(cur);
    report.total = scanner.counters().clone();
    report.table_cache_entries = scanner.table_cache_len();

    if opts.measure {
        // Second pass over the recorded pages: the scan's own cost.
        let store = store.into_inner();
        report.recorded_pages = store.stats();
        let mut best: Option<(Duration, Vec<Duration>)> = None;
        let mut final_counters = None;
        for _ in 0..opts.replay_repeat.max(1) {
            let mut scanner = Scanner::new(opts.scan.clone());
            let mut per_frame = vec![Duration::ZERO; report.frames.len()];
            let mut fi = 0usize;
            let mut idx = frame_of.first().copied().flatten();
            let mut total = Duration::ZERO;
            for (i, ev) in events.iter().enumerate() {
                if frame_of[i] != idx {
                    fi += 1;
                    idx = frame_of[i];
                }
                let mem = Replay {
                    store: &store,
                    event: ev.seq,
                };
                let t = Instant::now();
                scanner.on_event(ev, &mem, &mut |_: &SegmentOutput| {})?;
                let dt = t.elapsed();
                if let Some(f) = per_frame.get_mut(fi) {
                    *f += dt;
                }
                total += dt;
            }
            if best.as_ref().is_none_or(|(b, _)| total < *b) {
                best = Some((total, per_frame));
            }
            final_counters = Some(scanner.counters().clone());
        }
        let (total, per_frame) = best.unwrap_or_default();
        for (f, t) in report.frames.iter_mut().zip(per_frame) {
            f.replay_time = Some(t);
        }
        let scanner_counters = final_counters.unwrap_or_default();
        report.replay_time = Some(total);
        if scanner_counters != report.total {
            return Err(ScanError::Format(
                "replay over recorded pages diverged from the capture run".into(),
            ));
        }
    }
    Ok(report)
}
