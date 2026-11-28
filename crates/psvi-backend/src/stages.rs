//! M2 stages: intake (events -> validated scan input) and SCAN (`psvi_scan::Scanner` over the
//! host's guest memory as of each event). Inputs and outputs are plain serde data
//! (ARCHITECTURE §4.4 rule 2), so either stage can be replayed from a recorded input.

use crate::Error;
use crate::stage::{Stage, StageCx};
use psvi_host::{At, EventKind, IntakeEvent, PmMemory, event_flags};
use psvi_ir::{EopLabel, RegHashes, RegRef, SegmentEnd, SegmentOutput, SegmentStart};
use psvi_scan::verify::{OracleDump, Verifier, VerifyReport, rerun_for_diff};
use psvi_scan::{ScanConfig, Scanner};
use serde::{Deserialize, Serialize};
use std::borrow::Cow;
use std::cell::Cell;

/// Intake output: the events for the scan (in order, invalid ones dropped) and counts.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct IntakeOut {
    pub events: Vec<IntakeEvent>,
    pub received: u64,
    /// Events that expose commands (submit, compute submit, release).
    pub walks: u64,
    pub flips: u64,
    pub suspend_points: u64,
    pub shaders: u64,
    /// Events whose fields failed validation (unaligned address, oversized submit): dropped.
    pub invalid: u64,
    /// Releases the trace converter found no suspended walk for (informational; the scan
    /// decides from memory).
    pub orphan_releases: u64,
}

/// Validates and counts intake events; passes them on in publish order.
#[derive(Default)]
pub struct IntakeStage;

impl Stage for IntakeStage {
    type Input = Vec<IntakeEvent>;
    type Output = IntakeOut;

    fn name(&self) -> &'static str {
        "intake"
    }

    fn items(&self, input: &Self::Input) -> u64 {
        input.len() as u64
    }

    fn run(&mut self, _cx: &StageCx<'_>, input: Vec<IntakeEvent>) -> Result<IntakeOut, Error> {
        let mut out = IntakeOut {
            received: input.len() as u64,
            events: Vec::with_capacity(input.len()),
            ..Default::default()
        };
        for e in input {
            if e.validate().is_err() {
                out.invalid += 1;
                continue;
            }
            match e.event_kind() {
                k if k.walks() => {
                    out.walks += 1;
                    if k == EventKind::Release && e.flags & event_flags::ORPHAN_RELEASE != 0 {
                        out.orphan_releases += 1;
                    }
                }
                EventKind::Flip => out.flips += 1,
                EventKind::SuspendPoint => out.suspend_points += 1,
                EventKind::ShaderRegistration => out.shaders += 1,
                _ => {}
            }
            out.events.push(e);
        }
        Ok(out)
    }
}

/// What the results interface keeps per segment.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SegmentSummary {
    /// Scan segment number (publish order over all queues).
    pub seq: u32,
    /// The intake event that exposed it.
    pub event_seq: u64,
    pub queue: u32,
    pub start: Option<SegmentStart>,
    pub end: Option<SegmentEnd>,
    /// First walked address.
    pub addr: u64,
    pub packets: u32,
    pub dwords: u32,
    pub ops: u32,
    pub draws: u32,
    pub dispatches: u32,
    pub label: Option<EopLabel>,
    /// The queue's register-file hashes after the segment (oracle definition; zero when
    /// `hash_segments` is off).
    pub reg_hashes: RegHashes,
    /// Self-containment: consumed registers read before this segment wrote them.
    pub read_before_write: Vec<RegRef>,
}

impl SegmentSummary {
    pub fn of(out: &SegmentOutput) -> Self {
        let s = &out.segment;
        Self {
            seq: s.seq,
            event_seq: s.event_seq,
            queue: s.queue,
            start: s.start,
            end: s.end,
            addr: s.spans.first().map_or(0, |sp| sp.addr),
            packets: s.packets,
            dwords: s.dwords,
            ops: out.ops.len() as u32,
            draws: out.draws() as u32,
            dispatches: out.dispatches() as u32,
            label: s.label,
            reg_hashes: out.verify.reg_hashes_after,
            read_before_write: out.verify.read_before_write.clone(),
        }
    }
}

/// Scan output of one batch.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScanOut {
    pub segments: Vec<SegmentSummary>,
    /// Full stage outputs (only with [`ScanStageConfig::full_outputs`]: `--stage` dumps).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub outputs: Vec<SegmentOutput>,
}

/// Switches of the scan stage. Defaults are the production configuration: no verification
/// outputs (REVIEW-1 F3); a configured oracle forces the verification outputs on.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ScanStageConfig {
    /// Register-file hashes after every segment (verify output).
    pub hash_segments: bool,
    /// Register-file hashes at every draw / dispatch (forced on when verifying).
    pub hash_every_op: bool,
    /// Self-containment check (consumed registers read before written per segment).
    pub self_containment: bool,
    /// Keep full `SegmentOutput`s in the stage output.
    pub full_outputs: bool,
    /// Apply state resets to the resolving register view (`psvi_scan::ScanConfig`).
    pub apply_resets: bool,
}

impl Default for ScanStageConfig {
    fn default() -> Self {
        Self {
            hash_segments: false,
            hash_every_op: false,
            self_containment: false,
            full_outputs: false,
            apply_resets: true,
        }
    }
}

/// The SCAN stage: one [`Scanner`] fed in publish order, optionally compared with a KytyPS5
/// oracle dump as it goes ([`Verifier`]).
pub struct ScanStage {
    cfg: ScanConfig,
    stage_cfg: ScanStageConfig,
    scanner: Scanner,
    verify: Option<Verifier>,
    /// Events seen (kept only while verifying: the readable diff of a first mismatch needs a
    /// second pass).
    history: Vec<IntakeEvent>,
}

impl ScanStage {
    pub fn new(stage_cfg: ScanStageConfig, oracle: Option<OracleDump>) -> Self {
        let verify = oracle.is_some();
        let cfg = ScanConfig {
            hash_segments: stage_cfg.hash_segments || verify,
            hash_every_op: stage_cfg.hash_every_op || verify,
            self_containment: stage_cfg.self_containment,
            apply_resets: stage_cfg.apply_resets,
            // Hashes are only meaningful in the oracle's (raw) definition.
            raw_shadow: verify || stage_cfg.hash_segments || stage_cfg.hash_every_op,
            ..ScanConfig::production()
        };
        Self {
            scanner: Scanner::new(cfg.clone()),
            cfg,
            stage_cfg,
            verify: oracle.map(Verifier::new),
            history: Vec::new(),
        }
    }

    /// Scans one event (no verification bookkeeping), handing every segment to `sink`.
    pub fn scan_event(
        &mut self,
        cx: &StageCx<'_>,
        ev: &IntakeEvent,
        sink: &mut dyn FnMut(&SegmentOutput),
    ) -> Result<(), Error> {
        let mem = Mem::new(cx, ev.seq);
        self.scanner
            .on_event(ev, &mem, &mut |o: &SegmentOutput| sink(o))
            .map_err(|e| Error::Stage {
                stage: "scan",
                msg: e.to_string(),
            })
    }

    pub fn scanner(&self) -> &Scanner {
        &self.scanner
    }

    pub fn verifying(&self) -> bool {
        self.verify.is_some()
    }

    /// The verify report so far; first runs the second pass for the readable register diff of
    /// a first op mismatch, if one is pending.
    pub fn verify_report(&mut self, cx: &StageCx<'_>) -> Result<Option<VerifyReport>, Error> {
        let Some(v) = self.verify.as_mut() else {
            return Ok(None);
        };
        if let Some((q, n)) = v.diff_request() {
            let (before, at) =
                rerun_for_diff(&self.cfg, &self.history, |ev| Mem::new(cx, ev.seq), q, n).map_err(
                    |e| Error::Stage {
                        stage: "scan",
                        msg: e.to_string(),
                    },
                )?;
            match at {
                Some(at) => v.fill_op_diff(before.as_ref(), &at),
                // Not reached again (cannot happen with deterministic memory): give up on it.
                None => v.fill_op_diff(None, &psvi_scan::regfile::RegFile::new()),
            }
        }
        Ok(Some(v.report()))
    }
}

/// Guest memory as of one event, as the walker reads it. Remembers the last guest page the
/// host lent as a borrowed slice, so repeated reads in one page (indirect tables, packets)
/// cost no host call; pages do not change within an event.
struct Mem<'a> {
    timeline: &'a dyn psvi_host::MemoryTimeline,
    seq: u64,
    page: Cell<Option<(u64, &'a [u8])>>,
}

const PAGE: u64 = psvi_host::PAGE_BYTES;

impl<'a> Mem<'a> {
    fn new(cx: &StageCx<'a>, seq: u64) -> Self {
        Self {
            timeline: cx.memory,
            seq,
            page: Cell::new(None),
        }
    }

    /// The page at `page` (page-aligned) borrowed from the host, if it lends it.
    #[inline]
    fn page(&self, page: u64) -> Option<&'a [u8]> {
        if let Some((p, b)) = self.page.get()
            && p == page
        {
            return Some(b);
        }
        match self.timeline.view_at(self.seq, page, PAGE as usize) {
            Ok(Cow::Borrowed(b)) if b.len() == PAGE as usize => {
                self.page.set(Some((page, b)));
                Some(b)
            }
            _ => None,
        }
    }
}

impl psvi_pm4::CommandMemory for Mem<'_> {
    fn read_dwords(&self, addr: u64, out: &mut [u32]) -> Result<(), psvi_pm4::MemFault> {
        let page = addr & !(PAGE - 1);
        let off = (addr - page) as usize;
        let len = out.len() * 4;
        // Within one page: served from the borrowed page.
        if off + len <= PAGE as usize
            && let Some(b) = self.page(page)
        {
            for (d, c) in out.iter_mut().zip(b[off..off + len].chunks_exact(4)) {
                *d = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            }
            return Ok(());
        }
        let at = At::new(self.timeline, self.seq);
        psvi_pm4::CommandMemory::read_dwords(&PmMemory(&at), addr, out)
    }
}

impl Stage for ScanStage {
    type Input = Vec<IntakeEvent>;
    type Output = ScanOut;

    fn name(&self) -> &'static str {
        "scan"
    }

    fn items(&self, input: &Self::Input) -> u64 {
        input.len() as u64
    }

    fn run(&mut self, cx: &StageCx<'_>, input: Vec<IntakeEvent>) -> Result<ScanOut, Error> {
        let mut out = ScanOut::default();
        let full = self.stage_cfg.full_outputs;
        for ev in &input {
            let mem = Mem::new(cx, ev.seq);
            let verify = &mut self.verify;
            let mut sink = |o: &SegmentOutput| {
                out.segments.push(SegmentSummary::of(o));
                if full {
                    out.outputs.push(o.clone());
                }
                if let Some(v) = verify.as_mut() {
                    v.segment(o);
                }
            };
            self.scanner
                .on_event(ev, &mem, &mut sink)
                .map_err(|e| Error::Stage {
                    stage: "scan",
                    msg: e.to_string(),
                })?;
            if let Some(v) = self.verify.as_mut() {
                v.after_event(&self.scanner);
            }
        }
        if self.verify.is_some() {
            self.history.extend(input);
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use psvi_pm4::CommandMemory;

    #[test]
    fn page_cached_memory_reads_within_and_across_pages() {
        let m = psvi_host::FlatGuestMemory {
            base: 0x10_000,
            bytes: (0..3 * 4096u32).map(|i| (i / 4) as u8).collect(),
        };
        let cx = StageCx { memory: &m };
        let mem = Mem::new(&cx, 0);
        let mut d = [0u32; 4];
        mem.read_dwords(0x10_010, &mut d).unwrap();
        let want = |a: u64| {
            let b = ((a - 0x10_000) / 4) as u8;
            u32::from_le_bytes([b; 4])
        };
        assert_eq!(d, [0x10_010, 0x10_014, 0x10_018, 0x10_01c].map(want));
        // Served from the cached page, then across a page border (host path).
        mem.read_dwords(0x10_ff0, &mut d).unwrap();
        assert_eq!(d, [0x10_ff0, 0x10_ff4, 0x10_ff8, 0x10_ffc].map(want));
        mem.read_dwords(0x10_ff8, &mut d).unwrap();
        assert_eq!(d, [0x10_ff8, 0x10_ffc, 0x11_000, 0x11_004].map(want));
        assert!(mem.read_dwords(0x12_ff8, &mut d).is_err());
        assert!(mem.read_dwords(0x0f_000, &mut d).is_err());
    }
}
