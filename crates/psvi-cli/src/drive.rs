//! Replays the PM4 a capture submitted, in call order: each Submit starts a walk at its
//! command buffer, each ReleaseRewind resumes at the released REWIND, with guest memory as of
//! that call. One persistent register shadow per queue carries state across walks.

use psvi_capture::{Call, Capture, GuestMemory};
use psvi_pm4::{
    ApplyStats, CommandMemory, DecodeOptions, Decoded, Flow, Packet, PacketCtx, RegisterShadow,
    Visitor, WalkEnd, WalkSummary, Walker,
};
use std::collections::{BTreeMap, HashMap, HashSet};

/// Guest memory as the walker sees it (psvi-capture implements the walker's memory trait).
pub type Mem<'a> = GuestMemory<'a>;

/// Which frame a call belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Slot {
    /// Before the first frame boundary.
    Pre,
    Frame(u32),
}

impl std::fmt::Display for Slot {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Slot::Pre => write!(f, "pre"),
            Slot::Frame(n) => write!(f, "{n}"),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SegmentKind {
    Submit,
    Release,
}

#[derive(Clone, Copy, Debug)]
pub struct Segment {
    pub slot: Slot,
    pub kind: SegmentKind,
    pub call: u32,
    pub queue: u32,
    pub start: u64,
}

/// Receives the walked packets.
pub trait Sink {
    fn segment_start(&mut self, _seg: &Segment) {}
    /// After the register effect was applied to `shadow`.
    fn packet(
        &mut self,
        seg: &Segment,
        ctx: &PacketCtx,
        d: &Decoded<'_>,
        apply: &ApplyStats,
        shadow: &RegisterShadow,
        mem: &Mem<'_>,
    ) -> Flow;
    fn segment_end(&mut self, _seg: &Segment, _summary: &WalkSummary) {}
    /// A call record (every record, in order, before it is acted on).
    fn call(&mut self, _slot: Slot, _index: u32, _call: &Call<'_>) {}
}

/// Release bookkeeping.
#[derive(Clone, Debug, Default)]
pub struct DriveReport {
    pub submits: u64,
    pub releases: u64,
    /// Releases of a REWIND some earlier walk had already passed as released.
    pub releases_already_walked: u64,
    /// Releases of a REWIND no walk had stopped at.
    pub releases_unmatched: u64,
    /// REWINDs still waiting for a release at the end.
    pub pending_at_end: u64,
    /// Walk ends by kind.
    pub ends: BTreeMap<&'static str, u64>,
    /// First few abnormal ends, for the report.
    pub problems: Vec<String>,
}

pub fn end_name(e: &WalkEnd) -> &'static str {
    match e {
        WalkEnd::Done => "done",
        WalkEnd::Suspended { .. } => "suspended",
        WalkEnd::Stopped { .. } => "stopped",
        WalkEnd::Fault { .. } => "fault",
        WalkEnd::Error { .. } => "decode-error",
        WalkEnd::CondExecOverrun { .. } => "cond-exec-overrun",
        WalkEnd::Limit { .. } => "limit",
    }
}

struct Adapter<'s, 'm, S: Sink> {
    sink: &'s mut S,
    seg: Segment,
    shadow: &'s mut RegisterShadow,
    mem: &'s Mem<'m>,
    passed: &'s mut HashSet<u64>,
}

impl<S: Sink> Visitor for Adapter<'_, '_, S> {
    fn packet(&mut self, ctx: &PacketCtx, d: &Decoded<'_>) -> Flow {
        if let Packet::Rewind { released: true, .. } = d.packet
            && !(self.seg.kind == SegmentKind::Release && ctx.address == self.seg.start)
        {
            self.passed.insert(ctx.address);
        }
        let apply = self
            .shadow
            .apply(&d.packet, Some(self.mem as &dyn CommandMemory));
        self.sink
            .packet(&self.seg, ctx, d, &apply, self.shadow, self.mem)
    }
}

/// Slot of each call index.
pub fn slots(cap: &Capture) -> Vec<Slot> {
    let mut out = vec![Slot::Pre; cap.num_calls() as usize];
    for f in cap.frames() {
        for s in
            &mut out[f.first_call as usize..(f.end_call as usize).min(cap.num_calls() as usize)]
        {
            *s = Slot::Frame(f.index);
        }
    }
    // Records after the last frame (End) belong to it.
    if let Some(last) = cap.frames().last() {
        for s in &mut out[(last.end_call as usize).min(cap.num_calls() as usize)..] {
            *s = Slot::Frame(last.index);
        }
    }
    out
}

/// Drives every call with index < `end_call`.
pub fn drive<S: Sink>(
    cap: &Capture,
    end_call: u32,
    sink: &mut S,
) -> Result<DriveReport, psvi_capture::Error> {
    let slots = slots(cap);
    let mut shadows: BTreeMap<u32, RegisterShadow> = BTreeMap::new();
    let mut walkers: HashMap<bool, Walker> = HashMap::new();
    let mut pending: HashMap<u64, u32> = HashMap::new();
    let mut passed: HashSet<u64> = HashSet::new();
    let mut rep = DriveReport::default();
    for i in 0..end_call.min(cap.num_calls()) {
        let rec = cap.call(i)?;
        let call = rec.call();
        let slot = slots[i as usize];
        sink.call(slot, i, &call);
        // The one capture-call -> event mapping (psvi-trace), so kind numbers are defined once.
        let Some(ev) = psvi_trace::convert::capture_event(i, &rec) else {
            continue;
        };
        let (kind, queue, start, dwords) = match ev.kind {
            psvi_trace::format::kind::SUBMIT | psvi_trace::format::kind::COMPUTE_SUBMIT => {
                rep.submits += 1;
                (
                    SegmentKind::Submit,
                    u32::from(ev.queue),
                    ev.addr,
                    ev.dwords as u32,
                )
            }
            psvi_trace::format::kind::RELEASE => {
                let rewind = ev.addr;
                rep.releases += 1;
                if passed.remove(&rewind) {
                    rep.releases_already_walked += 1;
                    continue;
                }
                let queue = match pending.remove(&rewind) {
                    Some(q) => q,
                    None => {
                        rep.releases_unmatched += 1;
                        0
                    }
                };
                // The REWIND and the INDIRECT_BUFFER after it (KytyPS5 ReleaseRewind).
                (SegmentKind::Release, queue, rewind, 6)
            }
            _ => continue,
        };
        let seg = Segment {
            slot,
            kind,
            call: i,
            queue,
            start,
        };
        let mem = cap.memory_at(i);
        let compute = queue != 0;
        let walker = walkers.entry(compute).or_insert_with(|| {
            Walker::new(DecodeOptions {
                compute_queue: compute,
            })
        });
        let shadow = shadows.entry(queue).or_default();
        sink.segment_start(&seg);
        let mut adapter = Adapter {
            sink: &mut *sink,
            seg,
            shadow,
            mem: &mem,
            passed: &mut passed,
        };
        let summary = walker.walk(&mem, start, dwords, &mut adapter);
        *rep.ends.entry(end_name(&summary.end)).or_default() += 1;
        match summary.end {
            WalkEnd::Suspended { rewind } => {
                pending.insert(rewind, queue);
            }
            WalkEnd::Done => {}
            e => {
                if rep.problems.len() < 8 {
                    rep.problems.push(format!(
                        "call {i} ({kind:?} q{queue:#x} at {start:#x}): {e:?}"
                    ));
                }
            }
        }
        sink.segment_end(&seg, &summary);
    }
    rep.pending_at_end = pending.len() as u64;
    Ok(rep)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stats::StatsSink;
    use psvi_capture::synth::{SynthCall, SynthCapture, direct_range};
    use psvi_pm4::encode::Builder;
    use psvi_pm4::{RegSpace, Stage};

    fn bytes(dw: &[u32]) -> Vec<u8> {
        dw.iter().flat_map(|d| d.to_le_bytes()).collect()
    }

    /// Submit -> unreleased REWIND; the guest then writes the next buffer and releases it.
    #[test]
    fn submit_and_rewind_release_chain() {
        let base = 0x10_0000_0000u64;
        let at = |dw: u64| base + dw * 4;
        // Buffer 0: shader address, dispatch, REWIND (unreleased), IB chain to buffer 1.
        let mut b0 = Builder::new();
        b0.push(Packet::SetReg {
            space: RegSpace::Sh,
            index_form: false,
            offset: Stage::Cs.pgm_lo(),
            values: &[0x100, 0],
        });
        b0.push(Packet::DispatchDirect {
            x: 1,
            y: 1,
            z: 1,
            initiator: 1,
        });
        let rewind = at(b0.pos() as u64);
        b0.push(Packet::Rewind {
            released: false,
            offload: false,
        });
        b0.push(Packet::IndirectBuffer {
            address: at(256),
            dwords: 0,
            chain: true,
            control: 0,
        });
        // Buffer 1 (written later): a draw.
        let mut b1 = Builder::new();
        b1.push(Packet::DrawIndexAuto {
            vertex_count: 3,
            initiator: 2,
        });
        let mut mem = bytes(&b0.dw);
        mem.resize(8192, 0);
        let mut s = SynthCapture {
            chunk_bytes: 4096,
            ..Default::default()
        };
        s.add_range(direct_range(base, 8192, 0), mem);
        s.push(SynthCall::Start(1));
        s.push(SynthCall::SuspendPoint);
        s.push(SynthCall::Submit {
            queue: 0,
            address: base,
            dwords: b0.dw.len() as u32,
        });
        // The guest writes buffer 1, patches the IB size and releases the REWIND.
        let mut patched = b0.dw.clone();
        let r = ((rewind - base) / 4) as usize;
        patched[r + 1] |= 0x8000_0000;
        patched[r + 2 + 3] |= b1.dw.len() as u32;
        let mut page = bytes(&patched);
        page.resize(1024, 0);
        page.extend(bytes(&b1.dw));
        s.push(SynthCall::Memory(vec![(base, page)]));
        s.push(SynthCall::ReleaseRewind(rewind));
        s.push(SynthCall::End);
        let dir = std::env::temp_dir().join(format!("psvi-cli-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        s.write(&dir).unwrap();
        let opts = psvi_capture::OpenOptions {
            cache_dir: None,
            ..Default::default()
        };
        let cap = Capture::open_with(&dir, &opts).unwrap();
        let mut sink = StatsSink::default();
        let rep = drive(&cap, cap.num_calls(), &mut sink).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(
            (rep.submits, rep.releases, rep.releases_unmatched),
            (1, 1, 0)
        );
        assert_eq!(rep.ends.get("suspended"), Some(&1));
        assert_eq!(rep.ends.get("done"), Some(&1));
        let f = &sink.frames[&Slot::Frame(0)];
        assert_eq!(
            (f.draws, f.dispatch_direct, f.rewinds_passed, f.ib_chain),
            (1, 1, 1, 1)
        );
        assert!(f.shaders.contains(&(Stage::Cs, 0x100 << 8)));
    }
}
