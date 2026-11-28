//! M1 stages: intake (events -> walk jobs) and walk statistics (the trivial scan-level stage).

use crate::Error;
use crate::stage::{Stage, StageCx};
use psvi_host::{At, EventKind, IntakeEvent, PmMemory};
use psvi_pm4::{
    CommandMemory, DecodeOptions, Decoded, Flow, PacketCtx, RegisterShadow, Visitor, WalkEnd,
    Walker,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Serialisable mirror of [`IntakeEvent`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Event {
    pub seq: u64,
    pub kind: u16,
    pub queue: u16,
    pub flags: u32,
    pub frame: u32,
    pub addr: u64,
    pub dwords: u64,
    pub aux: u64,
}

impl From<IntakeEvent> for Event {
    fn from(e: IntakeEvent) -> Self {
        Self {
            seq: e.seq,
            kind: e.kind,
            queue: e.queue,
            flags: e.flags,
            frame: e.frame,
            addr: e.addr,
            dwords: e.dwords,
            aux: e.aux,
        }
    }
}

/// A command range to walk.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WalkJob {
    pub seq: u64,
    pub frame: u32,
    pub queue: u16,
    pub release: bool,
    pub addr: u64,
    pub dwords: u32,
}

/// Intake output: jobs plus counts of the events that need no walk.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct IntakeOut {
    pub jobs: Vec<WalkJob>,
    pub events: u64,
    pub flips: u64,
    pub suspend_points: u64,
    pub shaders: u64,
    /// Releases whose range the converter could not determine.
    pub unknown_ranges: u64,
}

/// Turns intake events into walk jobs.
#[derive(Default)]
pub struct IntakeStage;

impl Stage for IntakeStage {
    type Input = Vec<Event>;
    type Output = IntakeOut;

    fn name(&self) -> &'static str {
        "intake"
    }

    fn items(&self, input: &Self::Input) -> u64 {
        input.len() as u64
    }

    fn run(&mut self, _cx: &StageCx<'_>, input: Vec<Event>) -> Result<IntakeOut, Error> {
        let mut out = IntakeOut {
            events: input.len() as u64,
            ..Default::default()
        };
        for e in input {
            match EventKind::from_raw(e.kind) {
                k if k.walks() => {
                    if e.dwords == 0 || e.dwords > u64::from(u32::MAX) {
                        out.unknown_ranges += u64::from(k == EventKind::Release);
                        continue;
                    }
                    out.jobs.push(WalkJob {
                        seq: e.seq,
                        frame: e.frame,
                        queue: e.queue,
                        release: k == EventKind::Release,
                        addr: e.addr,
                        dwords: e.dwords as u32,
                    });
                }
                EventKind::Flip => out.flips += 1,
                EventKind::SuspendPoint => out.suspend_points += 1,
                EventKind::ShaderRegistration => out.shaders += 1,
                _ => {}
            }
        }
        Ok(out)
    }
}

/// Per-segment result of the walk stage.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SegmentStats {
    pub seq: u64,
    pub frame: u32,
    pub queue: u16,
    pub packets: u64,
    pub dwords: u64,
    pub draws: u32,
    pub dispatches: u32,
    pub reg_writes: u32,
    pub table_faults: u32,
    /// How the walk ended: "rewind", "done", or the failure.
    pub end: String,
    /// Register shadow hash (this queue's shadow) after the segment.
    pub reg_hash: u64,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct WalkOut {
    pub segments: Vec<SegmentStats>,
}

/// Walks each job with psvi-pm4, applying register writes to one shadow per queue.
#[derive(Default)]
pub struct WalkStatsStage {
    walker: Walker,
    shadows: BTreeMap<u16, RegisterShadow>,
}

struct Count<'a> {
    shadow: &'a mut RegisterShadow,
    mem: &'a dyn CommandMemory,
    s: SegmentStats,
}

impl Visitor for Count<'_> {
    fn packet(&mut self, _ctx: &PacketCtx, d: &Decoded<'_>) -> Flow {
        self.s.draws += u32::from(d.packet.is_draw());
        self.s.dispatches += u32::from(d.packet.is_dispatch());
        let st = self.shadow.apply(&d.packet, Some(self.mem));
        self.s.reg_writes += st.direct + st.indirect;
        self.s.table_faults += u32::from(st.table_fault);
        Flow::Continue
    }
}

impl Stage for WalkStatsStage {
    type Input = Vec<WalkJob>;
    type Output = WalkOut;

    fn name(&self) -> &'static str {
        "walk"
    }

    fn items(&self, input: &Self::Input) -> u64 {
        input.len() as u64
    }

    fn run(&mut self, cx: &StageCx<'_>, input: Vec<WalkJob>) -> Result<WalkOut, Error> {
        let mut out = WalkOut {
            segments: Vec::with_capacity(input.len()),
        };
        for job in input {
            let at = At::new(cx.memory, job.seq);
            let pm = PmMemory(&at);
            let shadow = self.shadows.entry(job.queue).or_default();
            self.walker.opts = DecodeOptions {
                compute_queue: job.queue != 0,
            };
            let mut v = Count {
                shadow,
                mem: &pm,
                s: SegmentStats {
                    seq: job.seq,
                    frame: job.frame,
                    queue: job.queue,
                    ..Default::default()
                },
            };
            let sum = self.walker.walk(&pm, job.addr, job.dwords, &mut v);
            let mut s = v.s;
            s.packets = sum.packets;
            s.dwords = sum.dwords;
            s.end = match sum.end {
                WalkEnd::Done => "done".into(),
                WalkEnd::Suspended { .. } => "rewind".into(),
                WalkEnd::Fault { at, addr } => format!("fault at {at:#x} reading {addr:#x}"),
                WalkEnd::Error { at, error } => format!("decode error at {at:#x}: {error:?}"),
                WalkEnd::Stopped { at } => format!("stopped at {at:#x}"),
                WalkEnd::CondExecOverrun { at } => format!("cond-exec overrun at {at:#x}"),
                WalkEnd::Limit { at } => format!("limit at {at:#x}"),
            };
            s.reg_hash = self.shadows.get(&job.queue).map_or(0, RegisterShadow::hash);
            out.segments.push(s);
        }
        Ok(out)
    }
}
