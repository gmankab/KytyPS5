//! The COMPLETE stage for "PSVI drives, null rendering" (ARCHITECTURE §4.1 complete, §6).
//!
//! Executes, in op order, what the non-draw ops of a resolved segment (`psvi_ir::resolved`)
//! require of the host when the batch holding them completes: label writes (32- and 64-bit,
//! through [`psvi_host::GuestSync`] with waiter wake-up), command-stream memory writes
//! (WRITE_DATA, DMA_DATA, COPY_DATA, timestamp RELEASE_MEM), occlusion/type-1 query dumps
//! (EVENT_WRITE 0x39), end-of-pipe interrupts, flips and "safe for rendering" waits, and
//! general GPU waits (WAIT_REG_MEM on memory). Drains are ordering points: their label is
//! written in order like any other label (the following same-queue wait is part of the drain
//! idiom and holds by construction).
//!
//! With null rendering a batch completes as soon as its ops are scanned, so the host calls
//! [`CompleteStage::run`] right after resolve. A general wait whose predicate does not hold
//! returns [`Step::Blocked`]: the caller keeps the segment (and everything after it) queued and
//! calls `run` again from the blocked op when something may have changed (an intake event, a
//! write-watch notification, or its back-off timer). Nothing here sleeps or polls.
//!
//! Semantics follow the reference command processor (KytyPS5, `src/graphics/guest_gpu/`), cited
//! per handler below as `graphicsRun.cpp:<line>` / `pm4Handlers.cpp:<line>` of its null-GPU
//! path (commit 98dc4e47), so the guest sees exactly what it sees under the reference's
//! `KYTY_NULL_GPU=1`.

use psvi_host::{GuestSync, MemError};
use psvi_ir::resolved::{
    FlipRequest, LabelTarget, MemWrite, MemWriteSource, ResolvedKind, ResolvedSegment, WaitCond,
    Width,
};
use psvi_ir::{DataSource, Op, SegmentOutput};
use serde::{Deserialize, Serialize};

/// GDS size the reference models (64 KiB; `graphicsRun.cpp:462` `NullGdsDwords`).
pub const GDS_DWORDS: usize = 0x10000 / 4;

/// What the complete stage needs from the host beyond label writes. Every call happens on the
/// thread that runs the stage, with no lock of this crate held.
pub trait CompleteHost: GuestSync {
    /// Writes a 32-bit label (the per-context drain counters are 32-bit, K4 §6.1). A 64-bit
    /// store there would clobber the next word.
    fn write_label32(&self, addr: u64, value: u32) -> Result<(), MemError>;
    /// Reads guest memory (fault-free).
    fn read(&self, addr: u64, out: &mut [u8]) -> Result<(), MemError>;
    /// Writes guest memory (a GPU write as the CPU must see it).
    fn write(&self, addr: u64, data: &[u8]) -> Result<(), MemError>;
    /// The GPU reference clock (100 MHz in the reference, `sync.cpp` `ReadReferenceClock`).
    fn gpu_clock(&self) -> u64;
    /// An end-of-pipe interrupt (`RenderContext::TriggerInterrupt`).
    fn interrupt(&self, queue: u32, context_id: u32);
    /// The flip packet reached completion: reserve + complete the flip in the guest-visible
    /// flip bookkeeping (labels, flip status, flip events).
    fn flip(&self, queue: u32, flip: &FlipRequest);
    /// "Safe for rendering": `true` when no pending flip names the buffer (the host may block
    /// for a bounded time before answering `false`).
    fn wait_flip_done(&self, buffer_index: i32, label: Option<u64>) -> bool;
}

/// Switches.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct CompleteConfig {
    /// Per-DB step of the synthetic occlusion counter (reference default 2^20,
    /// `graphicsRun.cpp:1701-1705`, env `KYTY_SYNTHETIC_OCCLUSION_STEP`).
    pub occlusion_step: u64,
    /// Answer occlusion/type-1 dumps with the reference clock instead of the synthetic counter
    /// (bit 63 set either way; K4 §7 names the 0x39 pools "type-1 queries").
    pub occlusion_timestamps: bool,
}

impl Default for CompleteConfig {
    fn default() -> Self {
        Self {
            occlusion_step: 1 << 20,
            occlusion_timestamps: false,
        }
    }
}

/// Counters (cumulative).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompleteStats {
    pub ops: u64,
    pub labels64: u64,
    pub labels32: u64,
    pub drains: u64,
    /// 64-bit label writes whose value is behind the previous one at that address under the
    /// guest's 56-bit predicate (should stay 0: the title hands out increasing values).
    pub label_regressions: u64,
    pub timestamps: u64,
    pub write_data: u64,
    pub dma: u64,
    pub copy_data: u64,
    pub mem_bytes: u64,
    pub gds_ops: u64,
    pub occlusion_dumps: u64,
    pub interrupts: u64,
    pub events: u64,
    pub flips: u64,
    pub flip_waits: u64,
    pub flip_waits_blocked: u64,
    pub waits: u64,
    /// Waits that did not hold on first evaluation.
    pub waits_blocked: u64,
    /// Re-evaluations of a blocked wait.
    pub wait_retries: u64,
    pub host_errors: u64,
    /// Ops the stage cannot execute (counted, skipped).
    pub unsupported: u64,
}

/// Result of [`CompleteStage::run`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step {
    /// Every op of the segment from the start op on was executed.
    Done,
    /// Op `op` (index into the segment's ops) waits; nothing at or after it ran.
    Blocked { op: usize, wait: Blocker },
}

/// What a blocked op waits for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Blocker {
    /// A WAIT_REG_MEM predicate (value read last).
    Memory { cond: WaitCond, value: u64 },
    /// A display buffer still on screen.
    Flip { buffer_index: i32 },
}

/// `TestWaitRegMemValue` (`graphicsRun.cpp:349-360`): `(value & mask) <function> reference`.
#[must_use]
pub fn wait_holds(function: u8, value: u64, reference: u64, mask: u64) -> Option<bool> {
    let v = value & mask;
    Some(match function {
        0 => true,
        1 => v < reference,
        2 => v <= reference,
        3 => v == reference,
        4 => v != reference,
        5 => v >= reference,
        6 => v > reference,
        _ => return None,
    })
}

/// The stage's state: the GDS model, the synthetic occlusion counter, the last 64-bit label value
/// per address (regression check), counters.
pub struct CompleteStage {
    cfg: CompleteConfig,
    gds: Vec<u32>,
    occlusion_counter: u64,
    last64: rustc_hash::FxHashMap<u64, u64>,
    scratch: Vec<u8>,
    /// (segment, op) of the op that returned `Blocked` last: a later run starting there is a
    /// retry.
    blocked_at: Option<(u32, usize)>,
    pub stats: CompleteStats,
}

impl Default for CompleteStage {
    fn default() -> Self {
        Self::new(CompleteConfig::default())
    }
}

impl CompleteStage {
    pub fn new(cfg: CompleteConfig) -> Self {
        Self {
            cfg,
            gds: vec![0; GDS_DWORDS],
            occlusion_counter: 0,
            last64: Default::default(),
            scratch: Vec::new(),
            blocked_at: None,
            stats: CompleteStats::default(),
        }
    }

    /// The GDS model (tests, diagnostics).
    pub fn gds(&self) -> &[u32] {
        &self.gds
    }

    /// Executes ops `from..` of `res` (the resolved form of `scan`; index-aligned through
    /// `OpId::op`). Draws and dispatches are skipped (null rendering).
    pub fn run(
        &mut self,
        host: &dyn CompleteHost,
        scan: &SegmentOutput,
        res: &ResolvedSegment,
        from: usize,
    ) -> Step {
        let queue = res.queue;
        for (i, op) in res.ops.iter().enumerate().skip(from) {
            let sop = scan.ops.get(op.id.op as usize);
            if let Some(step) = self.exec(host, queue, res.segment, &res.words, i, from, op.packet, op.kind, sop) {
                return step;
            }
        }
        Step::Done
    }

    /// Null rendering without a resolve stage: executes ops `from..` of the scan output
    /// directly (the same conversion as `ResolvedSegment::push_scan_op`, without op ids, so it
    /// stays linear in the segment length).
    /// Performs one memory write of a completed batch (the chain's complete slot): `words` is
    /// the payload of a `Data` source (its span is ignored). No scan op: interrupt selector 0.
    pub fn mem_write_now(&mut self, host: &dyn CompleteHost, queue: u32, m: MemWrite, words: &[u32]) {
        let mut m = m;
        if let MemWriteSource::Data(_) = m.source {
            m.source = MemWriteSource::Data(psvi_ir::Span32::new(0, words.len() as u32));
        }
        self.mem_write(host, queue, words, 0, m, None);
        self.stats.ops += 1;
    }

    pub fn run_scan(&mut self, host: &dyn CompleteHost, scan: &SegmentOutput, from: usize) -> Step {
        let queue = scan.segment.queue;
        let seg = scan.segment.seq;
        for (i, op) in scan.ops.iter().enumerate().skip(from) {
            let Some((kind, words)) = scan_kind(scan, op) else {
                continue;
            };
            let words: &[u32] = words.unwrap_or(&[]);
            let kind = match kind {
                ResolvedKind::MemWrite(mut m) => {
                    if let MemWriteSource::Data(_) = m.source {
                        m.source = MemWriteSource::Data(psvi_ir::Span32::new(0, words.len() as u32));
                    }
                    ResolvedKind::MemWrite(m)
                }
                k => k,
            };
            if let Some(step) = self.exec(host, queue, seg, words, i, from, op.packet(), kind, Some(op)) {
                return step;
            }
        }
        Step::Done
    }

    #[allow(clippy::too_many_arguments)]
    fn exec(
        &mut self,
        host: &dyn CompleteHost,
        queue: u32,
        segment: u32,
        words: &[u32],
        i: usize,
        from: usize,
        packet: u64,
        kind: ResolvedKind,
        sop: Option<&Op>,
    ) -> Option<Step> {
        let res_segment = segment;
        {
            let retry = i == from && self.blocked_at == Some((res_segment, i));
            match kind {
                ResolvedKind::Draw(_) | ResolvedKind::Dispatch(_) => return None,
                ResolvedKind::Label(l) => self.release_mem_label(host, queue, l, sop),
                ResolvedKind::Drain(l) => {
                    self.stats.drains += 1;
                    // The release's interrupt selector (scan op): as a RELEASE_MEM with data.
                    let int_sel = match sop {
                        Some(Op::Drain { int_sel, .. }) => *int_sel,
                        _ => 0,
                    };
                    if !(l.address == 0 || int_sel == 4 || (int_sel == 1 && queue == 0)) {
                        self.label(host, l);
                    }
                    self.interrupt(host, queue, int_sel, sop);
                }
                ResolvedKind::Wait(c) => {
                    if let Some(w) = self.wait(host, c, retry) {
                        self.blocked_at = Some((res_segment, i));
                        return Some(Step::Blocked { op: i, wait: w });
                    }
                }
                ResolvedKind::Event {
                    event_type,
                    address,
                    ..
                } => self.event(host, event_type, address),
                ResolvedKind::EventOnly { .. } => self.release_mem_other(host, queue, sop),
                ResolvedKind::MemWrite(m) => self.mem_write(host, queue, words, packet, m, sop),
                ResolvedKind::Flip(f) => {
                    self.stats.flips += 1;
                    host.flip(queue, &f);
                }
                ResolvedKind::WaitFlipDone {
                    buffer_index,
                    label,
                } => {
                    if !retry {
                        self.stats.flip_waits += 1;
                    }
                    if !host.wait_flip_done(buffer_index, label) {
                        if !retry {
                            self.stats.flip_waits_blocked += 1;
                        }
                        self.blocked_at = Some((res_segment, i));
                        return Some(Step::Blocked {
                            op: i,
                            wait: Blocker::Flip { buffer_index },
                        });
                    }
                }
                ResolvedKind::Unsupported { .. } => self.unsupported(host, packet),
                ResolvedKind::CacheAction { .. }
                | ResolvedKind::PfpSync
                | ResolvedKind::StateReset(_) => {}
            }
            if retry {
                self.blocked_at = None;
            }
            self.stats.ops += 1;
        }
        None
    }

    fn err<T>(&mut self, r: Result<T, MemError>) -> Option<T> {
        match r {
            Ok(v) => Some(v),
            Err(_) => {
                self.stats.host_errors += 1;
                None
            }
        }
    }

    fn label(&mut self, host: &dyn CompleteHost, l: LabelTarget) {
        match l.width {
            Width::U64 => {
                self.stats.labels64 += 1;
                if let Some(&old) = self.last64.get(&l.address)
                    && old != l.value
                    && psvi_sync::label_reached(old, l.value)
                {
                    self.stats.label_regressions += 1;
                }
                self.last64.insert(l.address, l.value);
                let r = host.write_label(l.address, l.value);
                if self.err(r).is_some() {
                    host.wake(l.address);
                }
            }
            Width::U32 => {
                self.stats.labels32 += 1;
                let r = host.write_label32(l.address, l.value as u32);
                self.err(r);
            }
        }
    }

    /// RELEASE_MEM with immediate data (`graphicsRun.cpp:1507-1566`): interrupt selector 4
    /// writes no label, selector 1 none on a graphics queue; selectors 1, 2 (and 4) raise the
    /// interrupt after the write.
    fn release_mem_label(
        &mut self,
        host: &dyn CompleteHost,
        queue: u32,
        l: LabelTarget,
        sop: Option<&Op>,
    ) {
        let int_sel = match sop {
            Some(Op::LabelWrite { int_sel, .. }) => *int_sel,
            _ => 0,
        };
        let no_data = l.address == 0 || int_sel == 4 || (int_sel == 1 && queue == 0);
        if !no_data {
            self.label(host, l);
        }
        self.interrupt(host, queue, int_sel, sop);
    }

    fn interrupt(&mut self, host: &dyn CompleteHost, queue: u32, int_sel: u8, sop: Option<&Op>) {
        if int_sel != 0 && int_sel != 3 {
            self.stats.interrupts += 1;
            // The context id is not in the scan op; the title uses no GPU interrupts (K4 §4.5),
            // so 0 is passed (counted, visible in the stats if it ever happens).
            let _ = sop;
            host.interrupt(queue, 0);
        }
    }

    /// RELEASE_MEM without immediate data and not a GDS read or timestamp: an event only (or an
    /// unsupported data selector).
    fn release_mem_other(&mut self, host: &dyn CompleteHost, queue: u32, sop: Option<&Op>) {
        let Some(Op::LabelWrite { data, int_sel, .. }) = sop else {
            self.stats.events += 1;
            return;
        };
        match data {
            DataSource::Other(_) => self.stats.unsupported += 1,
            _ => self.stats.events += 1,
        }
        self.interrupt(host, queue, *int_sel, sop);
    }

    /// WAIT_REG_MEM on memory (`graphicsRun.cpp:366-383`): evaluated against guest memory now.
    fn wait(&mut self, host: &dyn CompleteHost, c: WaitCond, retry: bool) -> Option<Blocker> {
        if retry {
            self.stats.wait_retries += 1;
        } else {
            self.stats.waits += 1;
        }
        let value = match c.width {
            Width::U32 => {
                let mut b = [0u8; 4];
                let r = host.read(c.address, &mut b);
                self.err(r)?;
                u64::from(u32::from_le_bytes(b))
            }
            Width::U64 => {
                let mut b = [0u8; 8];
                let r = host.read(c.address, &mut b);
                self.err(r)?;
                u64::from_le_bytes(b)
            }
        };
        match wait_holds(c.function, value, c.reference, c.mask) {
            Some(true) => None,
            Some(false) => {
                if !retry {
                    self.stats.waits_blocked += 1;
                }
                Some(Blocker::Memory { cond: c, value })
            }
            None => {
                self.stats.unsupported += 1;
                None
            }
        }
    }

    /// EVENT_WRITE (`graphicsRun.cpp:1634-1720`): only 0x39 (occlusion / type-1 query dump)
    /// writes memory: 16 DB slots of begin/end pairs, `results[db * 2] = bit63 | counter`, the
    /// counter advancing by the step per dump.
    fn event(&mut self, host: &dyn CompleteHost, event_type: u8, address: Option<u64>) {
        self.stats.events += 1;
        let Some(addr) = address.filter(|_| event_type == 0x39) else {
            return;
        };
        if addr == 0 || addr & 7 != 0 {
            self.stats.unsupported += 1;
            return;
        }
        const READY: u64 = 1 << 63;
        let counter = if self.cfg.occlusion_timestamps {
            host.gpu_clock() & (READY - 1)
        } else {
            self.occlusion_counter
        };
        let v = (READY | counter).to_le_bytes();
        let mut ok = true;
        for db in 0..16u64 {
            ok &= host.write(addr + db * 16, &v).is_ok();
        }
        if !ok {
            self.stats.host_errors += 1;
        }
        self.occlusion_counter = (self.occlusion_counter + self.cfg.occlusion_step) & (READY - 1);
        self.stats.occlusion_dumps += 1;
    }

    fn mem_write(
        &mut self,
        host: &dyn CompleteHost,
        queue: u32,
        words: &[u32],
        packet: u64,
        m: MemWrite,
        sop: Option<&Op>,
    ) {
        match m.source {
            MemWriteSource::GpuClock => {
                // RELEASE_MEM data_sel 3 (`graphicsRun.cpp:1541-1545`), unless the interrupt
                // selector suppresses the data.
                let int_sel = match sop {
                    Some(Op::LabelWrite { int_sel, .. }) => *int_sel,
                    _ => 0,
                };
                if !(m.dst == 0 || int_sel == 4 || (int_sel == 1 && queue == 0)) {
                    self.stats.timestamps += 1;
                    let v = host.gpu_clock().to_le_bytes();
                    let r = host.write(m.dst, &v);
                    self.err(r);
                }
                self.interrupt(host, queue, int_sel, sop);
            }
            MemWriteSource::Data(span) => {
                self.stats.write_data += 1;
                let _ = packet;
                let words = span.get(words);
                self.write_data(host, m.control, m.dst, words);
            }
            MemWriteSource::Gds { first, count } => {
                // RELEASE_MEM data_sel 5 (`graphicsRun.cpp:1548-1554`).
                let int_sel = match sop {
                    Some(Op::LabelWrite { int_sel, .. }) => *int_sel,
                    _ => 0,
                };
                if !(int_sel == 4 || (int_sel == 1 && queue == 0)) {
                    let first = usize::from(first).min(GDS_DWORDS);
                    let count = usize::from(count).min(GDS_DWORDS - first);
                    let mut out = Vec::with_capacity(count * 4);
                    for d in &self.gds[first..first + count] {
                        out.extend_from_slice(&d.to_le_bytes());
                    }
                    self.stats.gds_ops += 1;
                    let r = host.write(m.dst, &out);
                    self.err(r);
                }
                self.interrupt(host, queue, int_sel, sop);
            }
            MemWriteSource::Copy { src } => {
                self.stats.dma += 1;
                self.dma(host, m.dst_sel, m.dst, m.src_sel, src, m.bytes);
            }
        }
    }

    /// WRITE_DATA (`pm4Handlers.cpp:1409-1418` -> `graphicsRun.cpp:500-547`).
    fn write_data(&mut self, host: &dyn CompleteHost, control: u32, dst: u64, words: &[u32]) {
        let dst_sel = ((control >> 30) & 1) | ((control >> 7) & 0x1e);
        let one_addr = (control >> 16) & 1 != 0;
        match dst_sel {
            0 | 2 | 4 | 5 => {}
            6 => {
                self.stats.gds_ops += 1;
                let mut d = dst;
                for &w in words {
                    if let Some(slot) = self.gds.get_mut((d & 0xffff) as usize) {
                        *slot = w;
                    }
                    d += u64::from(!one_addr);
                }
                return;
            }
            _ => {
                self.stats.unsupported += 1;
                return;
            }
        }
        if one_addr {
            // Every dword to the same address: the last one stays.
            if let Some(w) = words.last() {
                self.stats.mem_bytes += 4;
                let r = host.write(dst, &w.to_le_bytes());
                self.err(r);
            }
            return;
        }
        self.scratch.clear();
        for w in words {
            self.scratch.extend_from_slice(&w.to_le_bytes());
        }
        self.stats.mem_bytes += self.scratch.len() as u64;
        let r = host.write(dst, &self.scratch);
        self.err(r);
    }

    /// DMA_DATA (`graphicsRun.cpp:580-603` selector checks, `NullDmaData` 471-498): dst 2 =
    /// nowhere (needs src 3); 0/3 memory, 1 GDS (byte offsets); src 2 = immediate dword fill.
    fn dma(&mut self, host: &dyn CompleteHost, dst_sel: u8, dst: u64, src_sel: u8, src: u64, n: u32) {
        if n == 0 {
            return;
        }
        if dst_sel == 2 {
            if src_sel != 3 {
                self.stats.unsupported += 1;
            }
            return;
        }
        let gds_sel = |s: u8| match s {
            0 | 3 => Some(false),
            1 => Some(true),
            _ => None,
        };
        let Some(dst_gds) = gds_sel(dst_sel) else {
            self.stats.unsupported += 1;
            return;
        };
        let src_gds = if src_sel == 2 {
            false
        } else {
            match gds_sel(src_sel) {
                Some(g) => g,
                None => {
                    self.stats.unsupported += 1;
                    return;
                }
            }
        };
        let gds_bytes = (GDS_DWORDS * 4) as u64;
        let mut n = u64::from(n);
        if dst_gds {
            if dst >= gds_bytes {
                return;
            }
            n = n.min(gds_bytes - dst);
        }
        // Source bytes.
        let mut buf = std::mem::take(&mut self.scratch);
        buf.clear();
        if src_sel == 2 {
            let v = (src as u32).to_le_bytes();
            for _ in 0..n / 4 {
                buf.extend_from_slice(&v);
            }
        } else if src_gds {
            if src >= gds_bytes {
                buf.resize(n as usize, 0);
            } else {
                n = n.min(gds_bytes - src);
                buf.extend((src..src + n).map(|b| self.gds_byte(b)));
            }
        } else {
            buf.resize(n as usize, 0);
            let r = host.read(src, &mut buf);
            if self.err(r).is_none() {
                self.scratch = buf;
                return;
            }
        }
        if dst_gds || src_gds {
            self.stats.gds_ops += 1;
        }
        self.stats.mem_bytes += buf.len() as u64;
        if dst_gds {
            for (k, b) in buf.iter().enumerate() {
                self.set_gds_byte(dst + k as u64, *b);
            }
        } else if !buf.is_empty() {
            let r = host.write(dst, &buf);
            self.err(r);
        }
        self.scratch = buf;
    }

    fn gds_byte(&self, b: u64) -> u8 {
        let w = self.gds.get((b / 4) as usize).copied().unwrap_or(0);
        w.to_le_bytes()[(b % 4) as usize]
    }

    fn set_gds_byte(&mut self, b: u64, v: u8) {
        if let Some(w) = self.gds.get_mut((b / 4) as usize) {
            let mut x = w.to_le_bytes();
            x[(b % 4) as usize] = v;
            *w = u32::from_le_bytes(x);
        }
    }

    /// Packets the scan hands to the safe lane: COPY_DATA is executed (`pm4Handlers.cpp:647-681`:
    /// reference-clock sources, else mapped onto DMA_DATA); everything else is counted.
    fn unsupported(&mut self, host: &dyn CompleteHost, packet: u64) {
        let mut b = [0u8; 24];
        let r = host.read(packet, &mut b);
        let Some(()) = self.err(r) else { return };
        let dw: Vec<u32> = b
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let Ok(d) = psvi_pm4::decode(&dw, psvi_pm4::DecodeOptions::default()) else {
            self.stats.unsupported += 1;
            return;
        };
        let psvi_pm4::Packet::CopyData {
            src_sel,
            dst_sel,
            src,
            dst,
            control,
        } = d.packet
        else {
            self.stats.unsupported += 1;
            return;
        };
        self.stats.copy_data += 1;
        let bytes = if (control >> 16) & 1 != 0 { 8u32 } else { 4 };
        let clock_dst = match src_sel {
            9 => Some(2),
            18 => Some(4),
            _ => None,
        };
        if let Some(want) = clock_dst {
            if dst_sel != want || dst == 0 || dst & u64::from(bytes - 1) != 0 {
                self.stats.unsupported += 1;
                return;
            }
            let v = host.gpu_clock().to_le_bytes();
            let r = host.write(dst, &v[..bytes as usize]);
            self.err(r);
            return;
        }
        let dma_src = match src_sel {
            2 | 4 | 5 => 3,
            3 | 6 | 7 => 1,
            10 | 11 => 2,
            _ => {
                self.stats.unsupported += 1;
                return;
            }
        };
        let dma_dst = match dst_sel {
            2 | 4 => 3,
            6 => 1,
            _ => {
                self.stats.unsupported += 1;
                return;
            }
        };
        if dma_src == 2 && bytes == 8 {
            self.stats.unsupported += 1;
            return;
        }
        self.dma(host, dma_dst, dst, dma_src, src, bytes);
    }
}

/// The resolved kind of a non-draw scan op (and the WRITE_DATA payload), as
/// `ResolvedSegment::push_scan_op` converts it. `None` for draws and dispatches.
fn scan_kind<'a>(scan: &'a SegmentOutput, op: &Op) -> Option<(ResolvedKind, Option<&'a [u32]>)> {
    let w = |is64: bool| if is64 { Width::U64 } else { Width::U32 };
    let lt = |address, value, width| LabelTarget {
        address,
        value,
        width,
        urgent: false,
    };
    Some(match *op {
        Op::Draw(_) | Op::Dispatch(_) => return None,
        Op::LabelWrite {
            address,
            data,
            event_type,
            ..
        } => (
            match data {
                DataSource::Imm32(v) => ResolvedKind::Label(lt(address, u64::from(v), Width::U32)),
                DataSource::Imm64(v) => ResolvedKind::Label(lt(address, v, Width::U64)),
                DataSource::GpuClock => ResolvedKind::MemWrite(MemWrite {
                    dst: address,
                    bytes: 8,
                    source: MemWriteSource::GpuClock,
                    dst_sel: 0,
                    src_sel: 3,
                    control: 0,
                }),
                DataSource::Gds { first, count } => ResolvedKind::MemWrite(MemWrite {
                    dst: address,
                    bytes: u32::from(count) * 4,
                    source: MemWriteSource::Gds { first, count },
                    dst_sel: 0,
                    src_sel: 5,
                    control: 0,
                }),
                DataSource::None | DataSource::Other(_) => ResolvedKind::EventOnly { event_type },
            },
            None,
        ),
        Op::Drain {
            address,
            value,
            is64,
            ..
        } => (ResolvedKind::Drain(lt(address, value, w(is64))), None),
        Op::WaitRegMem {
            address,
            reference,
            mask,
            function,
            is64,
            memory,
            ..
        } => (
            if memory {
                ResolvedKind::Wait(WaitCond {
                    address,
                    reference,
                    mask,
                    function,
                    width: w(is64),
                    memory,
                })
            } else {
                ResolvedKind::Unsupported {
                    dwords: 0,
                    reason: psvi_ir::SafeReason::WaitUnsupported,
                }
            },
            None,
        ),
        Op::EventWrite {
            event_type,
            event_index,
            address,
            ..
        } => (
            ResolvedKind::Event {
                event_type,
                event_index,
                address,
            },
            None,
        ),
        Op::WriteData {
            dst_sel,
            control,
            address,
            payload_start,
            len,
            ..
        } => {
            let s = payload_start as usize;
            let words = scan.payload.get(s..s.saturating_add(len as usize)).unwrap_or(&[]);
            (
                ResolvedKind::MemWrite(MemWrite {
                    dst: address,
                    bytes: len.saturating_mul(4),
                    source: MemWriteSource::Data(psvi_ir::Span32::EMPTY),
                    dst_sel,
                    src_sel: 0,
                    control,
                }),
                Some(words),
            )
        }
        Op::DmaData {
            src_sel,
            dst_sel,
            src,
            dst,
            bytes,
            ..
        } => (
            ResolvedKind::MemWrite(MemWrite {
                dst,
                bytes,
                source: MemWriteSource::Copy { src },
                dst_sel,
                src_sel,
                control: 0,
            }),
            None,
        ),
        Op::Flip {
            handle,
            buffer_index,
            flip_mode,
            flip_arg,
            label,
            ..
        } => (
            ResolvedKind::Flip(FlipRequest {
                handle,
                buffer_index,
                flip_mode,
                flip_arg,
                label,
            }),
            None,
        ),
        Op::WaitFlipDone {
            buffer_index,
            label,
            ..
        } => (
            ResolvedKind::WaitFlipDone {
                buffer_index,
                label,
            },
            None,
        ),
        Op::Unsupported { dwords, reason, .. } => (
            ResolvedKind::Unsupported {
                dwords,
                reason: psvi_ir::SafeReason::from(reason),
            },
            None,
        ),
        Op::AcquireMem { .. }
        | Op::PfpSyncMe { .. }
        | Op::QueueReset { .. }
        | Op::ContextState { .. } => (ResolvedKind::PfpSync, None),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chain::{NonDrawResolve, ResolveSlot};
    use crate::stage::StageCx;
    use psvi_ir::resolved::Width;
    use std::collections::BTreeMap;
    use std::sync::Mutex;

    /// A host with flat memory and a log of every guest-visible action, in order.
    #[derive(Default)]
    struct Mock {
        mem: Mutex<BTreeMap<u64, u8>>,
        log: Mutex<Vec<String>>,
        clock: std::sync::atomic::AtomicU64,
        flip_busy: std::sync::atomic::AtomicBool,
    }

    impl Mock {
        fn put(&self, addr: u64, data: &[u8]) {
            let mut m = self.mem.lock().unwrap();
            for (i, b) in data.iter().enumerate() {
                m.insert(addr + i as u64, *b);
            }
        }
        fn get(&self, addr: u64, n: usize) -> Vec<u8> {
            let m = self.mem.lock().unwrap();
            (0..n as u64)
                .map(|i| m.get(&(addr + i)).copied().unwrap_or(0))
                .collect()
        }
        fn u64_at(&self, a: u64) -> u64 {
            u64::from_le_bytes(self.get(a, 8).try_into().unwrap())
        }
        fn u32_at(&self, a: u64) -> u32 {
            u32::from_le_bytes(self.get(a, 4).try_into().unwrap())
        }
        fn log(&self) -> Vec<String> {
            self.log.lock().unwrap().clone()
        }
        fn note(&self, s: String) {
            self.log.lock().unwrap().push(s);
        }
    }

    impl GuestSync for Mock {
        fn write_label(&self, addr: u64, value: u64) -> Result<(), MemError> {
            self.put(addr, &value.to_le_bytes());
            self.note(format!("label64 {addr:#x}={value:#x}"));
            Ok(())
        }
        fn wake(&self, addr: u64) {
            self.note(format!("wake {addr:#x}"));
        }
    }

    impl CompleteHost for Mock {
        fn write_label32(&self, addr: u64, value: u32) -> Result<(), MemError> {
            self.put(addr, &value.to_le_bytes());
            self.note(format!("label32 {addr:#x}={value:#x}"));
            Ok(())
        }
        fn read(&self, addr: u64, out: &mut [u8]) -> Result<(), MemError> {
            if addr < 0x1000 {
                return Err(MemError::Unmapped { addr });
            }
            out.copy_from_slice(&self.get(addr, out.len()));
            Ok(())
        }
        fn write(&self, addr: u64, data: &[u8]) -> Result<(), MemError> {
            self.put(addr, data);
            self.note(format!("write {addr:#x}+{}", data.len()));
            Ok(())
        }
        fn gpu_clock(&self) -> u64 {
            self.clock
                .fetch_add(100, std::sync::atomic::Ordering::Relaxed)
                + 1000
        }
        fn interrupt(&self, queue: u32, ctx: u32) {
            self.note(format!("interrupt {queue} {ctx}"));
        }
        fn flip(&self, _queue: u32, f: &FlipRequest) {
            self.note(format!("flip {} {}", f.buffer_index, f.flip_arg));
        }
        fn wait_flip_done(&self, buffer_index: i32, _label: Option<u64>) -> bool {
            let busy = self.flip_busy.load(std::sync::atomic::Ordering::Relaxed);
            self.note(format!("waitflip {buffer_index} {}", !busy));
            !busy
        }
    }

    fn seg(ops: Vec<Op>, payload: Vec<u32>) -> SegmentOutput {
        SegmentOutput {
            ops,
            payload,
            ..Default::default()
        }
    }

    fn resolve(s: &SegmentOutput) -> ResolvedSegment {
        let mem = psvi_host::FlatGuestMemory::default();
        let cx = StageCx { memory: &mem };
        let mut r = ResolvedSegment::default();
        r.begin(s);
        NonDrawResolve.resolve(&cx, s, &mut r).unwrap();
        r
    }

    fn label(packet: u64, address: u64, data: DataSource, int_sel: u8) -> Op {
        Op::LabelWrite {
            packet,
            address,
            data,
            event_type: 0x28,
            gcr_cntl: 0,
            dst_sel: 0,
            int_sel,
        }
    }

    fn run_all(st: &mut CompleteStage, h: &Mock, s: &SegmentOutput) -> Step {
        let r = resolve(s);
        st.run(h, s, &r, 0)
    }

    #[test]
    fn labels_both_widths_in_order_with_wake() {
        let h = Mock::default();
        let mut st = CompleteStage::default();
        let s = seg(
            vec![
                label(0x9000, 0x2000, DataSource::Imm64(5), 0),
                Op::Drain {
                    release_packet: 0x9020,
                    wait_packet: 0x9040,
                    address: 0x3000,
                    value: 7,
                    is64: false,
                    event_type: 0x14,
                    gcr_cntl: 0,
                    int_sel: 0,
                },
                label(0x9060, 0x3004, DataSource::Imm32(9), 0),
                label(0x9080, 0x2000, DataSource::Imm64(6), 0),
            ],
            vec![],
        );
        h.put(0x3004, &[0xaa; 8]);
        assert_eq!(run_all(&mut st, &h, &s), Step::Done);
        assert_eq!(
            h.log(),
            vec![
                "label64 0x2000=0x5",
                "wake 0x2000",
                "label32 0x3000=0x7",
                "label32 0x3004=0x9",
                "label64 0x2000=0x6",
                "wake 0x2000"
            ]
        );
        // A 32-bit label leaves the next word alone.
        assert_eq!(h.get(0x3008, 4), vec![0xaa; 4]);
        assert_eq!(st.stats.labels64, 2);
        assert_eq!(st.stats.labels32, 2);
        assert_eq!(st.stats.drains, 1);
        assert_eq!(st.stats.label_regressions, 0);
    }

    #[test]
    fn interrupt_selectors_match_the_reference() {
        let h = Mock::default();
        let mut st = CompleteStage::default();
        // int_sel 1 on graphics: no data, interrupt; 2: data + interrupt; 3: data only;
        // 4: interrupt only.
        let s = seg(
            vec![
                label(0x9000, 0x2000, DataSource::Imm64(1), 1),
                label(0x9020, 0x2008, DataSource::Imm64(2), 2),
                label(0x9040, 0x2010, DataSource::Imm64(3), 3),
                label(0x9060, 0x2018, DataSource::Imm64(4), 4),
            ],
            vec![],
        );
        run_all(&mut st, &h, &s);
        let l = h.log();
        let labels: Vec<_> = l.iter().filter(|x| x.starts_with("label")).collect();
        assert_eq!(labels, ["label64 0x2008=0x2", "label64 0x2010=0x3"]);
        assert_eq!(l.iter().filter(|x| x.starts_with("interrupt")).count(), 3);
        assert_eq!(st.stats.interrupts, 3);
    }

    #[test]
    fn timestamps_and_occlusion_dumps() {
        let h = Mock::default();
        let mut st = CompleteStage::default();
        let s = seg(
            vec![
                label(0x9000, 0x4000, DataSource::GpuClock, 0),
                Op::EventWrite {
                    packet: 0x9020,
                    event_type: 0x39,
                    event_index: 1,
                    address: Some(0x5000),
                },
                Op::EventWrite {
                    packet: 0x9030,
                    event_type: 0x39,
                    event_index: 1,
                    address: Some(0x5008),
                },
                Op::EventWrite {
                    packet: 0x9040,
                    event_type: 0x07,
                    event_index: 4,
                    address: None,
                },
            ],
            vec![],
        );
        run_all(&mut st, &h, &s);
        assert_eq!(h.u64_at(0x4000), 1000);
        for db in 0..16 {
            let begin = h.u64_at(0x5000 + db * 16);
            let end = h.u64_at(0x5008 + db * 16);
            assert_eq!(begin >> 63, 1, "ready bit");
            assert_eq!(end >> 63, 1);
            assert_eq!((end - begin), 1 << 20, "one step per DB");
        }
        assert_eq!(st.stats.occlusion_dumps, 2);
        assert_eq!(st.stats.timestamps, 1);
    }

    #[test]
    fn write_data_memory_one_address_and_gds() {
        let h = Mock::default();
        let mut st = CompleteStage::default();
        // Control dwords from the scan op (no packet re-read): memory = dst_sel bits 8-11 = 2
        // (reference dst_sel 4), one address = bit 16, GDS = bits 8-11 = 3 (reference 6).
        let s = seg(
            vec![
                Op::WriteData {
                    packet: 0x9000,
                    dst_sel: 2,
                    control: 2 << 8,
                    address: 0x6000,
                    payload_start: 0,
                    len: 3,
                },
                Op::WriteData {
                    packet: 0x9100,
                    dst_sel: 2,
                    control: (2 << 8) | (1 << 16),
                    address: 0x6100,
                    payload_start: 3,
                    len: 2,
                },
                Op::WriteData {
                    packet: 0x9200,
                    dst_sel: 3,
                    control: 3 << 8,
                    address: 4,
                    payload_start: 5,
                    len: 2,
                },
            ],
            vec![1, 2, 3, 0x11, 0x22, 0x77, 0x88],
        );
        run_all(&mut st, &h, &s);
        assert_eq!(
            (h.u32_at(0x6000), h.u32_at(0x6004), h.u32_at(0x6008)),
            (1, 2, 3)
        );
        assert_eq!(h.u32_at(0x6100), 0x22);
        assert_eq!(h.u32_at(0x6104), 0);
        assert_eq!(&st.gds()[4..6], &[0x77, 0x88]);
        assert_eq!(st.stats.write_data, 3);
    }

    #[test]
    fn gds_release_and_drain_interrupt_selector_from_the_scan_op() {
        let h = Mock::default();
        let mut st = CompleteStage::default();
        let drain = |packet: u64, address: u64, int_sel: u8| Op::Drain {
            release_packet: packet,
            wait_packet: packet + 0x20,
            address,
            value: 7,
            is64: false,
            event_type: 0x14,
            gcr_cntl: 0,
            int_sel,
        };
        let s = seg(
            vec![
                Op::WriteData {
                    packet: 0x9000,
                    dst_sel: 3,
                    control: 3 << 8,
                    address: 2,
                    payload_start: 0,
                    len: 2,
                },
                // GDS dwords 2..4 to 0x7000 (no packet re-read: nothing is in memory at 0x9100).
                label(0x9100, 0x7000, DataSource::Gds { first: 2, count: 2 }, 0),
                // INT_SEL 4: no write, interrupt raised.
                drain(0x9200, 0x3000, 4),
                drain(0x9300, 0x3004, 0),
            ],
            vec![0xaa, 0xbb],
        );
        assert_eq!(run_all(&mut st, &h, &s), Step::Done);
        assert_eq!((h.u32_at(0x7000), h.u32_at(0x7004)), (0xaa, 0xbb));
        assert_eq!((h.u32_at(0x3000), h.u32_at(0x3004)), (0, 7));
        assert_eq!(st.stats.interrupts, 1);
        assert_eq!(st.stats.gds_ops, 2);
    }

    #[test]
    fn dma_fill_copy_and_gds_round_trip() {
        let h = Mock::default();
        let mut st = CompleteStage::default();
        h.put(0x7000, &[1, 2, 3, 4, 5, 6, 7, 8]);
        let dma = |src_sel, dst_sel, src, dst, bytes| Op::DmaData {
            packet: 0x9000,
            src_sel,
            dst_sel,
            src,
            dst,
            bytes,
        };
        let s = seg(
            vec![
                // Immediate fill of 10 bytes: two whole dwords.
                dma(2, 0, 0xdead_beef, 0x7100, 10),
                // Memory -> memory.
                dma(0, 3, 0x7000, 0x7200, 8),
                // Memory -> GDS byte 8, then GDS -> memory.
                dma(0, 1, 0x7000, 8, 8),
                dma(1, 0, 8, 0x7300, 8),
                // Nowhere (GL2 prefetch).
                dma(3, 2, 0x7000, 0, 8),
                // Zero bytes: nothing.
                dma(0, 0, 0x7000, 0x7400, 0),
            ],
            vec![],
        );
        run_all(&mut st, &h, &s);
        assert_eq!(h.u32_at(0x7100), 0xdead_beef);
        assert_eq!(h.u32_at(0x7104), 0xdead_beef);
        assert_eq!(h.get(0x7108, 2), vec![0, 0]);
        assert_eq!(h.get(0x7200, 8), vec![1, 2, 3, 4, 5, 6, 7, 8]);
        assert_eq!(h.get(0x7300, 8), vec![1, 2, 3, 4, 5, 6, 7, 8]);
        assert_eq!(h.get(0x7400, 4), vec![0; 4]);
        assert_eq!(st.stats.unsupported, 0);
        assert_eq!(st.stats.dma, 6);
    }

    #[test]
    fn copy_data_from_the_safe_lane() {
        let h = Mock::default();
        let mut st = CompleteStage::default();
        // COPY_DATA: header, control, src lo/hi, dst lo/hi. src_sel 9 (ref clock) -> dst_sel 2.
        let hdr = (3u32 << 30) | (4 << 16) | (0x40 << 8);
        // src_sel (bits 0-3 << 1 | bit 30) = 9, dst_sel (bits 8-11 << 1) = 2, 8 bytes (bit 16).
        let ctl = 4u32 | (1 << 8) | (1 << 16) | (1 << 30);
        let pk: Vec<u8> = [hdr, ctl, 0, 0, 0x8000, 0]
            .iter()
            .flat_map(|d| d.to_le_bytes())
            .collect();
        h.put(0x9000, &pk);
        let s = seg(
            vec![Op::Unsupported {
                packet: 0x9000,
                dwords: 6,
                reason: psvi_ir::UnsupportedReason::CopyData,
            }],
            vec![],
        );
        run_all(&mut st, &h, &s);
        assert_eq!(st.stats.copy_data, 1, "{:?}", st.stats);
        assert_eq!(h.u64_at(0x8000), 1000);
    }

    #[test]
    fn general_wait_blocks_until_memory_holds_then_resumes_in_order() {
        let h = Mock::default();
        let mut st = CompleteStage::default();
        let s = seg(
            vec![
                label(0x9000, 0x2000, DataSource::Imm64(1), 0),
                Op::WaitRegMem {
                    packet: 0x9020,
                    address: 0x2100,
                    reference: 3,
                    mask: 0xffff_ffff,
                    function: 5,
                    is64: false,
                    memory: true,
                },
                label(0x9040, 0x2000, DataSource::Imm64(2), 0),
            ],
            vec![],
        );
        let r = resolve(&s);
        let step = st.run(&h, &s, &r, 0);
        let Step::Blocked { op, wait } = step else {
            panic!("{step:?}")
        };
        assert_eq!(op, 1);
        assert!(matches!(wait, Blocker::Memory { value: 0, .. }));
        assert_eq!(h.u64_at(0x2000), 1, "nothing after the wait ran");
        // Still not satisfied.
        assert!(matches!(st.run(&h, &s, &r, op), Step::Blocked { op: 1, .. }));
        // The CPU writes the word; the retry passes and the rest runs.
        h.put(0x2100, &4u32.to_le_bytes());
        assert_eq!(st.run(&h, &s, &r, op), Step::Done);
        assert_eq!(h.u64_at(0x2000), 2);
        assert_eq!(st.stats.waits, 1);
        assert_eq!(st.stats.waits_blocked, 1);
        assert_eq!(st.stats.wait_retries, 2);
    }

    #[test]
    fn wait_functions() {
        for (f, v, want) in [
            (0, 9, true),
            (1, 2, true),
            (1, 3, false),
            (2, 3, true),
            (3, 3, true),
            (3, 4, false),
            (4, 4, true),
            (5, 3, true),
            (5, 2, false),
            (6, 3, false),
            (6, 4, true),
        ] {
            assert_eq!(wait_holds(f, v, 3, u64::MAX), Some(want), "f{f} v{v}");
        }
        assert_eq!(wait_holds(7, 0, 0, 0), None);
        assert_eq!(wait_holds(3, 0x1_0003, 3, 0xffff), Some(true), "mask");
    }

    #[test]
    fn flips_and_safe_for_rendering() {
        let h = Mock::default();
        let mut st = CompleteStage::default();
        let s = seg(
            vec![
                Op::WaitFlipDone {
                    packet: 0x9000,
                    buffer_index: 1,
                    label: Some(0x2200),
                },
                Op::Flip {
                    packet: 0x9100,
                    handle: 1,
                    buffer_index: 1,
                    flip_mode: 1,
                    flip_arg: 77,
                    label: 0,
                },
            ],
            vec![],
        );
        let r = resolve(&s);
        h.flip_busy.store(true, std::sync::atomic::Ordering::Relaxed);
        assert!(matches!(
            st.run(&h, &s, &r, 0),
            Step::Blocked {
                op: 0,
                wait: Blocker::Flip { buffer_index: 1 }
            }
        ));
        h.flip_busy.store(false, std::sync::atomic::Ordering::Relaxed);
        assert_eq!(st.run(&h, &s, &r, 0), Step::Done);
        let l = h.log();
        assert_eq!(l.last().unwrap(), "flip 1 77");
        assert_eq!(st.stats.flips, 1);
        assert_eq!(st.stats.flip_waits_blocked, 1);
    }

    /// Ordering across batches: a later segment completes only after the earlier one, and the
    /// guest's 56-bit wrap-aware predicate sees a monotonic label across the counter wrap.
    #[test]
    fn ordering_across_batches_and_label_wrap() {
        use psvi_sync::label::{LABEL_COUNTER_MASK, label_counter, make_label, next_label};
        use psvi_sync::label_reached;
        let h = Mock::default();
        let mut st = CompleteStage::default();
        let mut v = make_label(0, LABEL_COUNTER_MASK - 2);
        let mut segs = Vec::new();
        for k in 0..6 {
            v = next_label(v);
            let mut ops = vec![label(0x9000 + k * 0x100, 0x2000, DataSource::Imm64(v), 0)];
            if k == 2 {
                // Batch 2 waits for a CPU word: batches 3.. must not overtake it.
                ops.insert(
                    0,
                    Op::WaitRegMem {
                        packet: 0x8f00,
                        address: 0x2100,
                        reference: 1,
                        mask: 1,
                        function: 3,
                        is64: false,
                        memory: true,
                    },
                );
            }
            segs.push((seg(ops, vec![]), v));
        }
        // A driver like the live worker: a FIFO, resumed from the blocked op.
        let mut fifo: std::collections::VecDeque<(SegmentOutput, ResolvedSegment, usize, u64)> =
            segs.into_iter()
                .map(|(s, v)| {
                    let r = resolve(&s);
                    (s, r, 0, v)
                })
                .collect();
        let mut seen = Vec::new();
        let mut drive = |fifo: &mut std::collections::VecDeque<_>, seen: &mut Vec<u64>| {
            while let Some((s, r, from, v)) = fifo.front_mut() {
                match st.run(&h, s, r, *from) {
                    Step::Done => {
                        seen.push(*v);
                        fifo.pop_front();
                    }
                    Step::Blocked { op, .. } => {
                        *from = op;
                        break;
                    }
                }
            }
        };
        drive(&mut fifo, &mut seen);
        assert_eq!(seen.len(), 2, "stops at the wait in batch 2");
        let waiting_for = fifo.back().unwrap().3;
        assert!(!label_reached(h.u64_at(0x2000), waiting_for));
        h.put(0x2100, &1u32.to_le_bytes());
        drive(&mut fifo, &mut seen);
        assert_eq!(seen.len(), 6);
        // Values crossed the 56-bit wrap and each satisfies all earlier targets.
        assert!(seen.windows(2).all(|w| label_reached(w[1], w[0])));
        assert!(seen.iter().any(|x| label_counter(*x) < 4), "wrapped");
        assert!(label_reached(h.u64_at(0x2000), seen[0]));
        assert_eq!(st.stats.label_regressions, 0);
        // A real regression is counted.
        let s = seg(vec![label(0x9900, 0x2000, DataSource::Imm64(seen[0]), 0)], vec![]);
        run_all(&mut st, &h, &s);
        assert_eq!(st.stats.label_regressions, 1);
        let _ = Width::U64;
    }

    #[test]
    fn host_errors_are_counted_not_fatal() {
        let h = Mock::default();
        let mut st = CompleteStage::default();
        let s = seg(
            vec![
                Op::WaitRegMem {
                    packet: 0x10,
                    address: 0x10,
                    reference: 0,
                    mask: 1,
                    function: 3,
                    is64: true,
                    memory: true,
                },
                Op::DmaData {
                    packet: 0x20,
                    src_sel: 0,
                    dst_sel: 0,
                    src: 0x20,
                    dst: 0x7000,
                    bytes: 4,
                },
            ],
            vec![],
        );
        assert_eq!(run_all(&mut st, &h, &s), Step::Done);
        assert_eq!(st.stats.host_errors, 2);
    }
    #[test]
    fn run_scan_matches_the_resolved_path() {
        let ops = vec![
            label(0x9000, 0x2000, DataSource::Imm64(5), 2),
            label(0x9020, 0x4000, DataSource::GpuClock, 0),
            Op::Drain {
                release_packet: 0x9040,
                wait_packet: 0x9060,
                address: 0x3000,
                value: 7,
                is64: false,
                event_type: 0x14,
                gcr_cntl: 0,
                int_sel: 0,
            },
            Op::EventWrite {
                packet: 0x9080,
                event_type: 0x39,
                event_index: 1,
                address: Some(0x5000),
            },
            Op::WriteData {
                packet: 0x9100,
                dst_sel: 2,
                control: 2 << 8,
                address: 0x6000,
                payload_start: 0,
                len: 2,
            },
            Op::DmaData {
                packet: 0x9200,
                src_sel: 2,
                dst_sel: 0,
                src: 0x55,
                dst: 0x7000,
                bytes: 8,
            },
            Op::Flip {
                packet: 0x9300,
                handle: 1,
                buffer_index: 0,
                flip_mode: 1,
                flip_arg: 3,
                label: 0,
            },
        ];
        let s = seg(ops, vec![9, 8]);
        let (a, b) = (Mock::default(), Mock::default());
        for h in [&a, &b] {
            h.put(0x9104, &(2u32 << 8).to_le_bytes());
        }
        let mut sa = CompleteStage::default();
        let mut sb = CompleteStage::default();
        assert_eq!(run_all(&mut sa, &a, &s), Step::Done);
        assert_eq!(sb.run_scan(&b, &s, 0), Step::Done);
        assert_eq!(a.log(), b.log());
        assert_eq!(sa.stats, sb.stats);
        assert_eq!(b.u32_at(0x6004), 8);
    }
}
