//! The full pipeline skeleton (ARCHITECTURE §4.1): typed stage slots for
//! intake -> scan -> resolve -> plan -> record -> submit -> complete.
//!
//! Scan and plan are this crate's own stages. Resolve, record and submit are trait objects
//! ([`ResolveSlot`], [`RecordSlot`], [`SubmitSlot`]) supplied by the host or by a feature, so
//! the backend does not depend on their implementations (the translator in particular lives in
//! the host process, B3). Complete is the label table of `psvi-sync` driven by the host's
//! [`GuestSync`], plus [`RetireHook`]s for deferred GPU-object destruction (the compile
//! service's `seal_retired` / `retire_before`).
//!
//! Frames: ops are planned per frame, the frame of an op being its [`psvi_ir::OpId::frame`]
//! (the flip packet ends a frame). A frame is planned when the first op of the next frame
//! arrives, or on [`Chain::finish`].

use crate::Error;
use crate::labels::{self, BatchActions};
use crate::lane::{LaneOp, SafeLane, safe_lane};
use crate::plan_adapter::{AdapterStats, PlanAdapter};
use crate::stage::{Stage, StageCx};
use crate::stages::{IntakeStage, ScanStage, ScanStageConfig};
use psvi_host::{GuestSync, IntakeEvent};
use psvi_ir::plan::input::{HostAction, PlanInput};
use psvi_ir::plan::output::{Plan, PlanStats};
use psvi_ir::resolved::{ResolvedKind, ResolvedSegment, ShaderWork};
use psvi_ir::{SafeReason, SegmentOutput, Span32};
use psvi_sync::{LabelTable, LabelTableConfig};
use serde::{Deserialize, Serialize};
use std::sync::Arc;

/// The resolve stage as the backend sees it: scan segment in, resolved segment out (every op).
pub trait ResolveSlot {
    fn name(&self) -> &'static str {
        "resolve"
    }
    /// Resolves every op of `scan` into `out` (which the caller cleared with `begin`).
    fn resolve(
        &mut self,
        cx: &StageCx<'_>,
        scan: &SegmentOutput,
        out: &mut ResolvedSegment,
    ) -> Result<(), Error>;
}

/// A resolver for hosts without a translator: non-draw ops are converted exactly; draws and
/// dispatches carry no bindings and an unknown access set (`SafeReason::UnknownAccess`), so the
/// plan treats them as wildcard reads and writes.
#[derive(Default)]
pub struct NonDrawResolve;

impl ResolveSlot for NonDrawResolve {
    fn name(&self) -> &'static str {
        "resolve-nondraw"
    }

    fn resolve(
        &mut self,
        _cx: &StageCx<'_>,
        scan: &SegmentOutput,
        out: &mut ResolvedSegment,
    ) -> Result<(), Error> {
        for (i, (op, id)) in scan.ops.iter().zip(scan.op_ids()).enumerate() {
            if out.push_scan_op_id(scan, i, id) {
                continue;
            }
            let (snapshot, draw) = match op {
                psvi_ir::Op::Draw(d) => (d.snapshot, true),
                psvi_ir::Op::Dispatch(d) => (d.snapshot, false),
                _ => continue,
            };
            let w = ShaderWork {
                snapshot,
                stages: Span32::EMPTY,
                accesses: Span32::EMPTY,
                uploads: Span32::EMPTY,
                indirect: None,
                targets: None,
                state: None,
            };
            let kind = if draw {
                ResolvedKind::Draw(w)
            } else {
                ResolvedKind::Dispatch(w)
            };
            out.push_op(
                id,
                op.packet(),
                kind,
                &[SafeReason::UnknownAccess],
            );
        }
        Ok(())
    }
}

/// A planned frame handed to record.
pub struct PlannedFrame<'a> {
    pub frame: u32,
    pub input: &'a PlanInput,
    pub plan: &'a Plan,
}

/// One recorded batch (opaque token of the recorded command buffers, owned by the recorder).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RecordedBatch {
    /// Index into `Plan::batches`.
    pub batch: u32,
    pub token: u64,
}

/// The record stage: a planned frame -> recorded batches (one per plan batch).
pub trait RecordSlot {
    fn record(&mut self, frame: &PlannedFrame<'_>) -> Result<Vec<RecordedBatch>, Error>;
}

/// The submit stage: submits a recorded batch, returns the completion (timeline) value it
/// signals.
pub trait SubmitSlot {
    fn submit(&mut self, batch: &RecordedBatch) -> Result<u64, Error>;
}

/// Deferred destruction keyed by completion values (e.g. `psvi_compile::PipelineStore`).
pub trait RetireHook: Send + Sync {
    /// Objects dropped so far are sealed with `timeline_value` (call after each submission).
    fn seal_retired(&self, timeline_value: u64);
    /// Destroys what the GPU is done with (call on completion). Returns how many.
    fn retire_before(&self, completed: u64) -> usize;
}

/// Per-frame results.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct FrameReport {
    pub frame: u32,
    pub plan_ops: u32,
    pub plan: PlanStats,
    /// `Some(true)` when the checker proved the plan safe, `Some(false)` on violations.
    pub checked: Option<bool>,
    pub violations: u32,
    pub label_writes: u32,
    pub mem_writes: u32,
    pub submitted_batches: u32,
}

/// Results of the chain so far.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChainReport {
    pub segments: u64,
    pub resolved_ops: u64,
    pub frames: Vec<FrameReport>,
    pub adapter: AdapterStats,
    /// Safe-lane ops from resolve (and scan) reasons.
    pub lane: SafeLane,
}

/// Switches of the chain.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ChainConfig {
    pub scan: ScanStageConfig,
    pub plan: PlanConfig,
    /// Run psvi-plan's checker on every planned frame (slow; verify mode).
    pub check: bool,
    /// Keep each frame's plan input and plan (tests, `--stage` dumps).
    pub keep_frames: bool,
}

/// Planner switches that are plain data (mirrors `psvi_plan::Config` defaults).
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct PlanConfig {
    /// Treat every op boundary as a hint (bisect switch).
    pub strict_wildcards: bool,
}

/// The pipeline.
pub struct Chain<'h> {
    intake: IntakeStage,
    scan: ScanStage,
    resolve: Box<dyn ResolveSlot + 'h>,
    adapter: PlanAdapter,
    planner: psvi_plan::Planner,
    checker: Option<psvi_plan::Checker>,
    record: Option<Box<dyn RecordSlot + 'h>>,
    submit: Option<Box<dyn SubmitSlot + 'h>>,
    labels: Arc<LabelTable>,
    retire: Vec<Arc<dyn RetireHook + 'h>>,
    cfg: ChainConfig,
    frame: Option<u32>,
    input: PlanInput,
    plan: Plan,
    resolved: ResolvedSegment,
    /// Kept frames (with `keep_frames`).
    pub kept: Vec<(PlanInput, Plan)>,
    /// Memory writes waiting for completion: completion value, write, `Data` payload.
    pending_writes: Vec<(u64, psvi_ir::resolved::MemWrite, Vec<u32>)>,
    /// Executes due memory writes for hosts with guest memory access ([`Chain::complete_with`]).
    complete: crate::complete::CompleteStage,
    report: ChainReport,
}

impl<'h> Chain<'h> {
    pub fn new(cfg: ChainConfig, resolve: Box<dyn ResolveSlot + 'h>) -> Self {
        let wildcard = if cfg.plan.strict_wildcards {
            psvi_plan::WildcardOrdering::Strict
        } else {
            psvi_plan::WildcardOrdering::TitleSyncPoints
        };
        Self {
            intake: IntakeStage,
            scan: ScanStage::new(cfg.scan.clone(), None),
            resolve,
            adapter: PlanAdapter::new(),
            planner: psvi_plan::Planner::new(psvi_plan::Config {
                wildcard,
                ..Default::default()
            }),
            checker: cfg.check.then(|| psvi_plan::Checker::new(wildcard)),
            record: None,
            submit: None,
            labels: Arc::new(LabelTable::new(LabelTableConfig::default())),
            retire: Vec::new(),
            cfg,
            frame: None,
            input: PlanInput::default(),
            plan: Plan::default(),
            resolved: ResolvedSegment::default(),
            kept: Vec::new(),
            pending_writes: Vec::new(),
            complete: crate::complete::CompleteStage::default(),
            report: ChainReport::default(),
        }
    }

    pub fn with_record(mut self, r: Box<dyn RecordSlot + 'h>) -> Self {
        self.record = Some(r);
        self
    }

    pub fn with_submit(mut self, s: Box<dyn SubmitSlot + 'h>) -> Self {
        self.submit = Some(s);
        self
    }

    pub fn with_retire_hook(mut self, h: Arc<dyn RetireHook + 'h>) -> Self {
        self.retire.push(h);
        self
    }

    /// The label table the complete stage drives.
    pub fn label_table(&self) -> &Arc<LabelTable> {
        &self.labels
    }

    pub fn report(&self) -> &ChainReport {
        &self.report
    }

    /// Feeds intake events through intake, scan, resolve and (per completed frame) plan,
    /// record and submit.
    pub fn run(&mut self, cx: &StageCx<'_>, events: Vec<IntakeEvent>) -> Result<(), Error> {
        let intake = self.intake.run(cx, events)?;
        let mut segs: Vec<SegmentOutput> = Vec::new();
        for ev in &intake.events {
            segs.clear();
            self.scan
                .scan_event(cx, ev, &mut |o: &SegmentOutput| segs.push(o.clone()))?;
            for s in &segs {
                self.segment(cx, s)?;
            }
        }
        Ok(())
    }

    /// One scan segment through resolve and the frame accumulator.
    pub fn segment(&mut self, cx: &StageCx<'_>, seg: &SegmentOutput) -> Result<(), Error> {
        self.report.segments += 1;
        let mut out = std::mem::take(&mut self.resolved);
        out.begin(seg);
        self.resolve.resolve(cx, seg, &mut out)?;
        self.report.resolved_ops += out.ops.len() as u64;
        let mut start = 0;
        for i in 0..out.ops.len() {
            let op = out.ops[i];
            if let Some(reason) = op.safe {
                let host = match op.kind {
                    ResolvedKind::Unsupported { dwords, .. } => HostAction::RawRange { dwords },
                    ResolvedKind::MemWrite(m) => HostAction::MemWrite(m),
                    _ => HostAction::None,
                };
                safe_lane(
                    &mut self.report.lane,
                    &LaneOp {
                        id: op.id,
                        packet: op.packet,
                        reason,
                        host,
                    },
                );
            }
            if self.frame.is_some_and(|f| op.id.frame != f) {
                self.adapter
                    .append_ops(&out, &out.ops[start..i], &mut self.input);
                start = i;
                self.finish_frame()?;
            }
            self.frame = Some(op.id.frame);
        }
        self.adapter
            .append_ops(&out, &out.ops[start..], &mut self.input);
        self.resolved = out;
        Ok(())
    }

    /// Plans (and records / submits) the frame accumulated so far.
    pub fn finish_frame(&mut self) -> Result<(), Error> {
        let Some(frame) = self.frame else {
            return Ok(());
        };
        let stage_err = |stage: &'static str, msg: String| Error::Stage { stage, msg };
        self.planner
            .plan(&self.input, &mut self.plan)
            .map_err(|e| stage_err("plan", e.to_string()))?;
        let mut fr = FrameReport {
            frame,
            plan_ops: self.input.ops.len() as u32,
            plan: self.plan.stats.clone(),
            ..Default::default()
        };
        if let Some(c) = self.checker.as_mut() {
            match c.check(&self.input, &self.plan) {
                Ok(_) => fr.checked = Some(true),
                Err(v) => {
                    fr.checked = Some(false);
                    fr.violations = v.len() as u32;
                }
            }
        }
        let recorded = match self.record.as_mut() {
            Some(r) => r.record(&PlannedFrame {
                frame,
                input: &self.input,
                plan: &self.plan,
            })?,
            None => Vec::new(),
        };
        for (bi, b) in self.plan.batches.iter().enumerate() {
            let rb = recorded.iter().find(|r| r.batch as usize == bi);
            let actions: BatchActions = match (self.submit.as_mut(), rb) {
                (Some(s), Some(rb)) => {
                    let v = s.submit(rb)?;
                    for h in &self.retire {
                        h.seal_retired(v);
                    }
                    fr.submitted_batches += 1;
                    let a = labels::schedule_batch(&self.labels, v, &self.input, &self.plan, b)
                        .map_err(|e| stage_err("submit", e.to_string()))?;
                    let words = &self.input.words;
                    self.pending_writes.extend(a.mem_writes.iter().map(|m| {
                        let payload = match m.source {
                            psvi_ir::resolved::MemWriteSource::Data(s) => s.get(words).to_vec(),
                            _ => Vec::new(),
                        };
                        (v, *m, payload)
                    }));
                    a
                }
                _ => labels::batch_actions(&self.input, &self.plan, b),
            };
            fr.label_writes += actions.labels.len() as u32;
            fr.mem_writes += actions.mem_writes.len() as u32;
        }
        self.report.frames.push(fr);
        self.report.adapter = self.adapter.stats.clone();
        if self.cfg.keep_frames {
            self.kept
                .push((std::mem::take(&mut self.input), self.plan.clone()));
        }
        self.input = PlanInput::default();
        self.frame = None;
        Ok(())
    }

    /// Plans the last (partial) frame.
    pub fn finish(&mut self) -> Result<(), Error> {
        self.finish_frame()
    }

    /// The complete stage for a host with guest memory access: GPU work up to `reached` is
    /// done. Writes due labels through the host, performs due memory writes through
    /// [`crate::complete::CompleteStage`] (WRITE_DATA / DMA / COPY_DATA / timestamps / GDS as
    /// the reference CP) and runs the retire hooks. Returns the label writes issued.
    pub fn complete_with(&mut self, reached: u64, host: &dyn crate::complete::CompleteHost) -> usize {
        let n = self.labels.apply_through_host(reached, host);
        let due = self.pending_writes.partition_point(|(v, _, _)| *v <= reached);
        for (_, m, words) in self.pending_writes.drain(..due) {
            self.complete.mem_write_now(host, 0, m, &words);
        }
        for h in &self.retire {
            h.retire_before(reached);
        }
        n
    }

    /// The complete stage's counters ([`Chain::complete_with`]).
    pub fn complete_stats(&self) -> &crate::complete::CompleteStats {
        &self.complete.stats
    }

    /// The complete stage for a host that can only write labels: as [`Chain::complete_with`],
    /// but due memory writes cannot be performed and go to the safe lane (counted).
    pub fn complete(&mut self, reached: u64, host: &dyn GuestSync) -> usize {
        let n = self.labels.apply_through_host(reached, host);
        let due = self.pending_writes.partition_point(|(v, _, _)| *v <= reached);
        for (_, m, _) in self.pending_writes.drain(..due) {
            safe_lane(
                &mut self.report.lane,
                &LaneOp {
                    id: psvi_ir::OpId::default(),
                    packet: 0,
                    reason: SafeReason::MemWriteUnsupported,
                    host: HostAction::MemWrite(m),
                },
            );
        }
        for h in &self.retire {
            h.retire_before(reached);
        }
        n
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicU64, Ordering};

    /// A resolver that emits a fixed frame sequence (no scan needed).
    fn seg(frame: u32, seq: u32) -> SegmentOutput {
        let mut o = SegmentOutput::default();
        o.segment.seq = seq;
        o.frame = frame;
        o.ops = vec![
            psvi_ir::Op::LabelWrite {
                packet: 0x100,
                address: 0xE000,
                data: psvi_ir::DataSource::Imm64(u64::from(seq) + 1),
                event_type: 5,
                gcr_cntl: 0,
                dst_sel: 0,
                int_sel: 0,
            },
            psvi_ir::Op::Flip {
                packet: 0x110,
                handle: 0,
                buffer_index: 0,
                flip_mode: 0,
                flip_arg: 0,
                label: 0,
            },
        ];
        o
    }

    struct Rec;
    impl RecordSlot for Rec {
        fn record(&mut self, f: &PlannedFrame<'_>) -> Result<Vec<RecordedBatch>, Error> {
            Ok((0..f.plan.batches.len() as u32)
                .map(|b| RecordedBatch {
                    batch: b,
                    token: u64::from(f.frame),
                })
                .collect())
        }
    }
    struct Sub(u64);
    impl SubmitSlot for Sub {
        fn submit(&mut self, _: &RecordedBatch) -> Result<u64, Error> {
            self.0 += 1;
            Ok(self.0)
        }
    }
    #[derive(Default)]
    struct Hook(AtomicU64, AtomicU64);
    impl RetireHook for Hook {
        fn seal_retired(&self, v: u64) {
            self.0.store(v, Ordering::Relaxed);
        }
        fn retire_before(&self, c: u64) -> usize {
            self.1.store(c, Ordering::Relaxed);
            0
        }
    }
    #[derive(Default)]
    struct Guest(Mutex<Vec<(u64, u64)>>);
    impl GuestSync for Guest {
        fn write_label(&self, a: u64, v: u64) -> Result<(), psvi_host::MemError> {
            self.0.lock().unwrap().push((a, v));
            Ok(())
        }
        fn write_label32(&self, a: u64, v: u32) -> Result<(), psvi_host::MemError> {
            self.0.lock().unwrap().push((a, u64::from(v)));
            Ok(())
        }
        fn wake(&self, _: u64) {}
    }

    #[test]
    fn frames_flow_to_submit_and_labels_complete_through_the_host() {
        let hook = Arc::new(Hook::default());
        let mut c = Chain::new(
            ChainConfig {
                check: true,
                ..Default::default()
            },
            Box::new(NonDrawResolve),
        )
        .with_record(Box::new(Rec))
        .with_submit(Box::new(Sub(0)))
        .with_retire_hook(hook.clone());
        let mem = psvi_host::FlatGuestMemory::default();
        let cx = StageCx { memory: &mem };
        // Segment 0 is frame 0 (label, flip); its flip ends frame 0, so segment 1 is frame 1.
        c.segment(&cx, &seg(0, 0)).unwrap();
        c.segment(&cx, &seg(1, 1)).unwrap();
        c.finish().unwrap();
        let r = c.report();
        assert_eq!(r.frames.len(), 2);
        assert!(r.frames.iter().all(|f| f.checked == Some(true)));
        assert_eq!(r.frames[0].label_writes, 1);
        assert!(r.frames[0].submitted_batches >= 1);
        assert_eq!(r.adapter.presents, 2);
        assert!(hook.0.load(Ordering::Relaxed) >= 2);
        let g = Guest::default();
        let n = c.complete(u64::MAX >> 1, &g);
        assert_eq!(n, 1, "coalesced to the newest value per address");
        assert_eq!(*g.0.lock().unwrap(), vec![(0xE000, 2)]);
        assert_eq!(hook.1.load(Ordering::Relaxed), u64::MAX >> 1);
    }

    #[derive(Default)]
    struct Mem(Mutex<std::collections::BTreeMap<u64, u8>>);
    impl GuestSync for Mem {
        fn write_label(&self, a: u64, v: u64) -> Result<(), psvi_host::MemError> {
            crate::complete::CompleteHost::write(self, a, &v.to_le_bytes())
        }
        fn write_label32(&self, a: u64, v: u32) -> Result<(), psvi_host::MemError> {
            crate::complete::CompleteHost::write(self, a, &v.to_le_bytes())
        }
        fn wake(&self, _: u64) {}
    }
    impl crate::complete::CompleteHost for Mem {
        fn read(&self, a: u64, out: &mut [u8]) -> Result<(), psvi_host::MemError> {
            let m = self.0.lock().unwrap();
            for (i, b) in out.iter_mut().enumerate() {
                *b = m.get(&(a + i as u64)).copied().unwrap_or(0);
            }
            Ok(())
        }
        fn write(&self, a: u64, d: &[u8]) -> Result<(), psvi_host::MemError> {
            let mut m = self.0.lock().unwrap();
            for (i, b) in d.iter().enumerate() {
                m.insert(a + i as u64, *b);
            }
            Ok(())
        }
        fn gpu_clock(&self) -> u64 {
            0
        }
        fn interrupt(&self, _: u32, _: u32) {}
        fn flip(&self, _: u32, _: &psvi_ir::resolved::FlipRequest) {}
        fn wait_flip_done(&self, _: i32, _: Option<u64>) -> bool {
            true
        }
    }

    #[test]
    fn memory_writes_execute_at_completion() {
        let mut c = Chain::new(ChainConfig::default(), Box::new(NonDrawResolve))
            .with_record(Box::new(Rec))
            .with_submit(Box::new(Sub(0)));
        let mut s = seg(0, 0);
        s.payload = vec![0x11, 0x22];
        s.ops.insert(
            1,
            psvi_ir::Op::WriteData {
                packet: 0x108,
                dst_sel: 2,
                control: 2 << 8,
                address: 0x7000,
                payload_start: 0,
                len: 2,
            },
        );
        let mem = psvi_host::FlatGuestMemory::default();
        c.segment(&StageCx { memory: &mem }, &s).unwrap();
        c.finish().unwrap();
        assert_eq!(c.report().frames[0].mem_writes, 1);
        let host = Mem::default();
        c.complete_with(u64::MAX >> 1, &host);
        let mut b = [0u8; 8];
        crate::complete::CompleteHost::read(&host, 0x7000, &mut b).unwrap();
        assert_eq!(b, [0x11, 0, 0, 0, 0x22, 0, 0, 0]);
        assert_eq!(c.complete_stats().write_data, 1);
        assert_eq!(c.report().lane.executed + c.report().lane.skipped, 0);
    }
}
