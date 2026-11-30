//! The SCAN stage: one serial pass over released command ranges in publish order.
//!
//! Each intake event that exposes commands (submit, release) walks the queue's chain with
//! guest memory *as of that event* until the next unreleased REWIND or the buffer end. Released
//! bytes are final (K1 §3, K2 §7), so everything the scan reads there is final too: register
//! payloads (user data is written into packets after the AGC call returns, K2 §2G), indirect
//! tables (filled before the next draw is recorded, K2 §2F) and the segment's end-of-pipe label
//! (patched just before release, K2 §2C, K4 §2.1).
//!
//! Per queue the scan keeps the real register file in execution order (K3 §3: state is
//! inherited across lists), applies direct and indirect writes, versions the state groups, and
//! emits one [`SegmentOutput`] per segment. No allocation per packet in the steady state: all
//! buffers live in the [`Scanner`] and are reused.

use crate::counters::{C, Counters};
use crate::kinds;
use crate::regfile::{RegFile, WORDS, set_range};
use crate::tables::{Lookup, TableCache};
use psvi_ir::state::{
    self as irs, GROUP_COUNT, Group, GroupId, GroupVersion, SnapshotId, StateSnapshot, UdStage,
};
use psvi_ir::{
    DataSource, DispatchKind, DispatchRecord, DrawKind, DrawRecord, EopLabel, IntakeEvent,
    IntakeKind, Op, OpHash, RegRef, SegmentEnd, SegmentOutput, SegmentStart, Span,
    UnsupportedReason, UserDataRef,
};
use psvi_pm4::decode::{DecodeOptions, Decoded, DispatchArgs, Packet};
use psvi_pm4::regs::{self, RegSpace};
use psvi_pm4::walk::{
    BufferKind, CommandMemory, Flow, PacketCtx, Visitor, WalkEnd, WalkLimits, Walker,
};
use psvi_title::ScanProfile;
use std::collections::VecDeque;

/// Budgets that bound the work one segment may cause (guest input is untrusted).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Budgets {
    pub max_packets_per_segment: u64,
    pub max_buffers_per_segment: u64,
    pub max_ops_per_segment: usize,
    pub max_call_depth: usize,
    /// Submits waiting behind a parked walk of the same queue.
    pub max_pending_submits: usize,
    pub table_cache_entries: usize,
    pub table_cache_pairs: usize,
    /// Released REWINDs remembered as passed (for matching later release events).
    pub max_passed_rewinds: usize,
}

impl Default for Budgets {
    fn default() -> Self {
        Self {
            max_packets_per_segment: 4_000_000,
            max_buffers_per_segment: 200_000,
            max_ops_per_segment: 1_000_000,
            max_call_depth: 8,
            max_pending_submits: 64,
            table_cache_entries: 1 << 17,
            table_cache_pairs: 1 << 23,
            max_passed_rewinds: 4096,
        }
    }
}

/// Scan configuration. Two presets: [`ScanConfig::production`] (= `Default`: no verification
/// outputs, resets applied) and [`ScanConfig::verify`] (every verification output, plus the raw
/// register shadow the oracle hashes are defined on).
///
/// # State resets (REVIEW-1 S9)
/// The scan keeps two views of a queue's registers when needed:
/// - the **resolving view**: the register file snapshots and user data are cut from. With
///   `apply_resets` (default) CLEAR_STATE / context-state / queue-reset packets act on it as on
///   the old renderer's decoded state (reset to zero, forget written bits, push / pop the
///   context file);
/// - the **raw shadow**: the oracle's definition (PSVIORACLE §1.1), which never resets. Every
///   verification output (segment / op hashes, register captures, self-containment) is computed
///   on it, so verify runs stay comparable to the oracle.
///
/// With `apply_resets` off the two are the same file (the pre-contract behaviour). With
/// `apply_resets` on and `raw_shadow` off (production) only the resolving view exists and the
/// verification outputs, if enabled anyway, describe it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScanConfig {
    pub profile: ScanProfile,
    pub budgets: Budgets,
    /// Hash the register files at every draw / dispatch (verify output; costs a few µs per op
    /// when registers changed). Off in production.
    pub hash_every_op: bool,
    /// Hash the register files after every segment (verify output). Off in production.
    pub hash_segments: bool,
    /// Apply state-reset packets to the resolving view (module docs). On by default; the
    /// packets are always emitted as ops too.
    pub apply_resets: bool,
    /// Keep the oracle-comparable raw register shadow next to the resolving view (module docs).
    /// On in the verify preset.
    pub raw_shadow: bool,
    /// Self-containment check (`SegmentVerify::read_before_write`, ARCHITECTURE §12): consumed
    /// registers read before the segment wrote them. A verify output: off in production.
    pub self_containment: bool,
}

impl Default for ScanConfig {
    fn default() -> Self {
        Self::production()
    }
}

impl ScanConfig {
    /// Production: no verification outputs; resets applied to the resolving view.
    pub fn production() -> Self {
        Self {
            profile: ScanProfile::title(),
            budgets: Budgets::default(),
            hash_every_op: false,
            hash_segments: false,
            apply_resets: true,
            raw_shadow: false,
            self_containment: false,
        }
    }

    /// Verification: segment and op hashes, self-containment, raw shadow; resets applied to the
    /// resolving view only.
    pub fn verify() -> Self {
        Self::production().with_verify()
    }

    /// This configuration with every verification output on (budgets and profile kept).
    pub fn with_verify(mut self) -> Self {
        self.hash_every_op = true;
        self.hash_segments = true;
        self.self_containment = true;
        self.raw_shadow = true;
        self
    }

    /// Whether a separate raw shadow is kept.
    pub fn keeps_raw_shadow(&self) -> bool {
        self.apply_resets && self.raw_shadow
    }
}

/// Errors of the scan crate (the scan itself records guest-input problems in its output instead).
#[derive(Debug, thiserror::Error)]
pub enum ScanError {
    #[error("ir: {0}")]
    Ir(#[from] psvi_ir::IrError),
    #[error("capture: {0}")]
    Capture(String),
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
    #[error("format: {0}")]
    Format(String),
}

const NO_GROUP: u8 = 0xff;

fn space_ir(s: RegSpace) -> irs::RegSpace {
    match s {
        RegSpace::Context => irs::RegSpace::Context,
        RegSpace::Sh => irs::RegSpace::Sh,
        RegSpace::Uconfig => irs::RegSpace::Uconfig,
    }
}

fn space_pm4(s: irs::RegSpace) -> RegSpace {
    match s {
        irs::RegSpace::Context => RegSpace::Context,
        irs::RegSpace::Sh => RegSpace::Sh,
        irs::RegSpace::Uconfig => RegSpace::Uconfig,
    }
}

/// A bitset per register file.
#[derive(Clone, Debug)]
struct Bits([Vec<u64>; 3]);

impl Bits {
    fn new() -> Self {
        Self([vec![0; WORDS[0]], vec![0; WORDS[1]], vec![0; WORDS[2]]])
    }

    fn clear(&mut self) {
        for v in &mut self.0 {
            v.fill(0);
        }
    }
}

/// Static lookup tables built once.
struct Tables {
    /// Group per register (NO_GROUP: none), for the context and SH files and the UC window.
    group_cx: Vec<u8>,
    group_sh: Vec<u8>,
    /// Consumed-mask parts (see `psvi_ir::Consumed`).
    cx_slot: [Vec<u64>; 8],
    cx_all: Vec<u64>,
    sh_gfx: Vec<u64>,
    sh_cs: Vec<u64>,
    expected_absent: Vec<bool>,
}

impl Tables {
    fn new(profile: &ScanProfile) -> Self {
        let mut group_cx = vec![NO_GROUP; regs::CX_NUM];
        let mut group_sh = vec![NO_GROUP; regs::SH_NUM];
        for g in Group::ALL {
            for r in g.ranges() {
                for o in r.start..r.end {
                    match r.space {
                        irs::RegSpace::Context => group_cx[o as usize] = g.index() as u8,
                        irs::RegSpace::Sh => group_sh[o as usize] = g.index() as u8,
                        irs::RegSpace::Uconfig => {}
                    }
                }
            }
        }
        let mut cx_slot: [Vec<u64>; 8] = std::array::from_fn(|_| vec![0u64; WORDS[0]]);
        for o in 0..regs::CX_NUM as u32 {
            if let Some(s) = irs::color_slot(o) {
                cx_slot[s as usize][o as usize / 64] |= 1 << (o % 64);
            }
        }
        let mut sh_gfx = vec![0u64; WORDS[1]];
        let mut sh_cs = vec![0u64; WORDS[1]];
        for o in 0..regs::SH_NUM as u32 {
            if UdStage::of_sh(o).is_some() {
                continue;
            }
            let m = if o < 0x200 { &mut sh_gfx } else { &mut sh_cs };
            m[o as usize / 64] |= 1 << (o % 64);
        }
        let mut expected_absent = vec![false; kinds::COUNT];
        for n in &profile.expected_absent {
            if let Some(i) = kinds::by_name(n) {
                expected_absent[i] = true;
            }
        }
        Self {
            group_cx,
            group_sh,
            cx_slot,
            cx_all: vec![!0u64; WORDS[0]],
            sh_gfx,
            sh_cs,
            expected_absent,
        }
    }

    #[inline]
    fn group(&self, s: RegSpace, o: usize) -> u8 {
        match s {
            RegSpace::Context => self.group_cx[o],
            RegSpace::Sh => self.group_sh[o],
            RegSpace::Uconfig => {
                if (irs::UC_WINDOW.0 as usize..irs::UC_WINDOW.1 as usize).contains(&o) {
                    Group::Uconfig.index() as u8
                } else {
                    NO_GROUP
                }
            }
        }
    }
}

/// Command-processor draw state (not registers).
#[derive(Clone, Copy, Debug, Default)]
struct CpState {
    draw_base: u64,
    dispatch_base: u64,
    index_base: u64,
    index_size: u32,
    index_type: u32,
    instances: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Status {
    Idle,
    /// Parked on `rewind`; `end` = end of the buffer holding it.
    Suspended {
        rewind: u64,
        end: u64,
    },
    Faulted,
}

/// Current group versions of a queue.
struct GroupStore {
    ids: [GroupId; GROUP_COUNT],
    values: [Vec<u32>; GROUP_COUNT],
    valid: [bool; GROUP_COUNT],
    dirty: u16,
    snapshot: Option<StateSnapshot>,
}

impl GroupStore {
    fn new() -> Self {
        Self {
            ids: [GroupId(0); GROUP_COUNT],
            values: std::array::from_fn(|i| vec![0; Group::ALL[i].len()]),
            valid: [false; GROUP_COUNT],
            dirty: 0,
            snapshot: None,
        }
    }
}

/// Cached consumed masks.
struct ConsumedCache {
    cx_key: Option<u8>,
    cx: Vec<u64>,
    sh_key: Option<(bool, [u8; 4])>,
    sh: Vec<u64>,
}

struct QueueState {
    id: u32,
    compute: bool,
    /// The resolving view (resets applied when configured).
    regs: RegFile,
    /// The raw shadow (never reset), when kept separately (`ScanConfig::keeps_raw_shadow`).
    raw: Option<Box<RegFile>>,
    seg_written: Bits,
    seg_rbw: Bits,
    cp: CpState,
    status: Status,
    pending: VecDeque<(u64, u32, u64)>,
    groups: GroupStore,
    consumed: ConsumedCache,
    /// Consumed keys already checked in this segment (candidates only shrink within a
    /// segment until a reset, so a repeated key cannot find anything new).
    checked_draw: Option<(u8, [u8; 4])>,
    checked_dispatch: Option<[u8; 4]>,
    /// Released REWINDs a walk passed without parking (a later release of them is a no-op).
    passed: Vec<u64>,
    /// Draws and dispatches seen on this queue.
    ops_seen: u64,
}

impl QueueState {
    fn new(id: u32, raw_shadow: bool) -> Self {
        Self {
            id,
            compute: id != psvi_ir::intake::GRAPHICS_QUEUE,
            regs: RegFile::new(),
            raw: raw_shadow.then(|| Box::new(RegFile::new())),
            seg_written: Bits::new(),
            seg_rbw: Bits::new(),
            cp: CpState {
                instances: 1,
                ..Default::default()
            },
            status: Status::Idle,
            pending: VecDeque::new(),
            groups: GroupStore::new(),
            consumed: ConsumedCache {
                cx_key: None,
                cx: vec![0; WORDS[0]],
                sh_key: None,
                sh: vec![0; WORDS[1]],
            },
            passed: Vec::new(),
            ops_seen: 0,
            checked_draw: None,
            checked_dispatch: None,
        }
    }

    /// The file verification outputs are computed on (raw shadow if kept, else the view).
    fn shadow(&self) -> &RegFile {
        self.raw.as_deref().unwrap_or(&self.regs)
    }

    fn shadow_mut(&mut self) -> &mut RegFile {
        match self.raw.as_deref_mut() {
            Some(r) => r,
            None => &mut self.regs,
        }
    }

    /// After a reset: every group is dirty and every consumed key must be re-checked.
    fn after_reset(&mut self) {
        self.groups.dirty = (1u16 << GROUP_COUNT) - 1;
        self.checked_draw = None;
        self.checked_dispatch = None;
    }
}

#[derive(Default)]
struct Ids {
    group: u32,
    snapshot: u32,
    segment: u32,
    /// Flip packets walked so far = the current frame index (`psvi_ir::id`).
    frame: u32,
}

/// The scan stage. Feed it intake events in publish order with guest memory as of each event.
pub struct Scanner {
    cfg: ScanConfig,
    tables: Tables,
    walker_gfx: Walker,
    walker_cs: Walker,
    queues: Vec<QueueState>,
    cache: TableCache,
    ids: Ids,
    out: SegmentOutput,
    counters: Counters,
    stack: Vec<(u64, u32)>,
    /// Register files to capture at (queue, n-th draw / dispatch of that queue), for verify.
    capture: Vec<((u32, u64), Option<RegFile>)>,
}

impl Scanner {
    pub fn new(cfg: ScanConfig) -> Self {
        let tables = Tables::new(&cfg.profile);
        let cache = TableCache::new(
            cfg.budgets.table_cache_entries,
            cfg.budgets.table_cache_pairs,
        );
        Self {
            tables,
            walker_gfx: Walker::new(DecodeOptions {
                compute_queue: false,
            }),
            walker_cs: Walker::new(DecodeOptions {
                compute_queue: true,
            }),
            queues: Vec::new(),
            cache,
            ids: Ids::default(),
            out: SegmentOutput::default(),
            counters: Counters::default(),
            stack: Vec::with_capacity(16),
            capture: Vec::new(),
            cfg,
        }
    }

    pub fn config(&self) -> &ScanConfig {
        &self.cfg
    }

    pub fn counters(&self) -> &Counters {
        &self.counters
    }

    /// Number of decoded tables in the cache.
    pub fn table_cache_len(&self) -> usize {
        self.cache.len()
    }

    /// The resolving view of a queue's registers (resets applied when configured).
    pub fn resolving_file(&self, queue: u32) -> Option<&RegFile> {
        self.queues.iter().find(|q| q.id == queue).map(|q| &q.regs)
    }

    /// The current frame index (flip packets walked so far).
    pub fn frame(&self) -> u32 {
        self.ids.frame
    }

    /// The raw-shadow register file of a queue (for dumps and verification; the resolving view
    /// when no separate shadow is kept).
    pub fn register_file(&self, queue: u32) -> Option<&RegFile> {
        self.queues
            .iter()
            .find(|q| q.id == queue)
            .map(|q| q.shadow())
    }

    /// Queues seen so far.
    /// Requests a copy of the register file of `queue` at its `nth` draw / dispatch (0-based,
    /// after the register writes before it). Collect it with [`Self::captured`].
    pub fn capture_at(&mut self, queue: u32, nth: u64) {
        self.capture.push(((queue, nth), None));
    }

    /// The register file captured for (queue, nth), if that op was reached.
    pub fn captured(&self, queue: u32, nth: u64) -> Option<&RegFile> {
        self.capture
            .iter()
            .find(|(k, _)| *k == (queue, nth))
            .and_then(|(_, r)| r.as_ref())
    }

    pub fn queues(&self) -> Vec<u32> {
        self.queues.iter().map(|q| q.id).collect()
    }

    fn queue_index(&mut self, id: u32) -> usize {
        if let Some(i) = self.queues.iter().position(|q| q.id == id) {
            return i;
        }
        self.queues
            .push(QueueState::new(id, self.cfg.keeps_raw_shadow()));
        self.queues.len() - 1
    }

    /// Processes one intake event; `sink` receives every segment it produced, in order.
    pub fn on_event<M: CommandMemory, F: FnMut(&SegmentOutput)>(
        &mut self,
        ev: &IntakeEvent,
        mem: &M,
        sink: &mut F,
    ) -> Result<(), ScanError> {
        self.counters.inc(C::Events);
        let kind = ev.intake_kind();
        match kind {
            IntakeKind::Submit {
                queue,
                addr,
                dwords,
            }
            | IntakeKind::ComputeSubmit {
                queue,
                addr,
                dwords,
            } => {
                self.counters
                    .inc(if matches!(kind, IntakeKind::Submit { .. }) {
                        C::EvSubmit
                    } else {
                        C::EvComputeSubmit
                    });
                let qi = self.queue_index(queue);
                let q = &mut self.queues[qi];
                if matches!(q.status, Status::Suspended { .. }) {
                    self.counters.inc(C::SubmitsQueued);
                    if q.pending.len() < self.cfg.budgets.max_pending_submits {
                        q.pending.push_back((addr, dwords, ev.seq));
                    }
                    return Ok(());
                }
                self.run(
                    qi,
                    ev.seq,
                    addr,
                    buffer_end(addr, dwords),
                    SegmentStart::Submit,
                    mem,
                    sink,
                );
            }
            IntakeKind::Release { rewind } => {
                self.counters.inc(C::EvRelease);
                let at = self.queues.iter().position(|q| {
                    q.status
                        == Status::Suspended {
                            rewind,
                            end: q_end(q),
                        }
                });
                let qi = match at {
                    Some(i) => i,
                    None => {
                        if let Some(q) = self.queues.iter_mut().find(|q| q.passed.contains(&rewind))
                        {
                            q.passed.retain(|&r| r != rewind);
                            self.counters.inc(C::ReleasesAlreadyWalked);
                            return Ok(());
                        }
                        // Not parked there: try the graphics queue's parked walk (memory decides).
                        match self.queues.iter().position(|q| {
                            !q.compute && matches!(q.status, Status::Suspended { .. })
                        }) {
                            Some(i) => {
                                self.counters.inc(C::ReleasesMismatched);
                                i
                            }
                            None => {
                                let faulted =
                                    self.queues.iter().any(|q| q.status == Status::Faulted);
                                self.counters.inc(if faulted {
                                    C::ReleasesOnFaulted
                                } else {
                                    C::ReleasesUnmatched
                                });
                                return Ok(());
                            }
                        }
                    }
                };
                let Status::Suspended { rewind: at, end } = self.queues[qi].status else {
                    unreachable!()
                };
                // Resume to the end of the buffer holding the REWIND (bounded like a submit).
                let dwords = (end.saturating_sub(at) / 4).clamp(2, 0xf_ffff) as u32;
                self.run(
                    qi,
                    ev.seq,
                    at,
                    buffer_end(at, dwords),
                    SegmentStart::Release,
                    mem,
                    sink,
                );
            }
            IntakeKind::Flip { .. } => self.counters.inc(C::EvFlip),
            IntakeKind::SuspendPoint => self.counters.inc(C::EvSuspendPoint),
            IntakeKind::ShaderRegistered { .. } => self.counters.inc(C::EvShader),
            IntakeKind::Other(_) => {}
        }
        Ok(())
    }

    /// Walks one segment of queue `qi`, then any submits queued behind it.
    #[allow(clippy::too_many_arguments)]
    fn run<M: CommandMemory, F: FnMut(&SegmentOutput)>(
        &mut self,
        qi: usize,
        event_seq: u64,
        start: u64,
        end: u64,
        kind: SegmentStart,
        mem: &M,
        sink: &mut F,
    ) {
        let (mut start, mut end, mut kind) = (start, end, kind);
        loop {
            self.walk_segment(qi, event_seq, start, end, kind, mem, sink);
            let q = &mut self.queues[qi];
            if q.status != Status::Idle {
                return;
            }
            match q.pending.pop_front() {
                Some((a, n, _)) => {
                    (start, end, kind) = (a, buffer_end(a, n), SegmentStart::Queued);
                }
                None => return,
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn walk_segment<M: CommandMemory, F: FnMut(&SegmentOutput)>(
        &mut self,
        qi: usize,
        event_seq: u64,
        start: u64,
        end: u64,
        kind: SegmentStart,
        mem: &M,
        sink: &mut F,
    ) {
        let Scanner {
            cfg,
            tables,
            walker_gfx,
            walker_cs,
            queues,
            cache,
            ids,
            out,
            counters,
            stack,
            capture,
        } = self;
        // Other queues' state does not change during this walk.
        let others: Vec<StateSnapshot> = queues
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != qi)
            .filter_map(|(_, q)| q.groups.snapshot)
            .collect();
        let others = others.into_iter();
        let q = &mut queues[qi];
        out.clear();
        out.segment.event_seq = event_seq;
        out.segment.queue = q.id;
        out.segment.start = Some(kind);
        out.frame = ids.frame;
        q.seg_written.clear();
        q.seg_rbw.clear();
        q.checked_draw = None;
        q.checked_dispatch = None;
        let walker = if q.compute { walker_cs } else { walker_gfx };
        walker.limits = WalkLimits {
            max_packets: cfg.budgets.max_packets_per_segment,
            max_depth: cfg.budgets.max_call_depth,
            max_buffers: cfg.budgets.max_buffers_per_segment,
            ..WalkLimits::default()
        };
        stack.clear();
        let mut pass = Pass {
            mem,
            q,
            out,
            cache,
            counters,
            ids,
            cfg,
            tables,
            stack,
            resume_at: if kind == SegmentStart::Release {
                Some(start)
            } else {
                None
            },
            pending_release: None,
            tail: None,
            stopped: None,
            capture,
        };
        let summary = walker.resume(mem, start, end, &mut pass);
        let Pass {
            q,
            out,
            counters,
            ids,
            stack,
            tail,
            stopped,
            cfg,
            ..
        } = pass;

        // Segment end and queue status.
        let end = match summary.end {
            WalkEnd::Suspended { rewind } => {
                // The buffer holding the REWIND (pop finished calls).
                while stack.len() > 1 && !contains(stack[stack.len() - 1], rewind) {
                    stack.pop();
                }
                if stack.len() > 1 {
                    q.status = Status::Faulted;
                    push_unsupported(out, counters, rewind, 2, UnsupportedReason::SuspendedInCall);
                    SegmentEnd::SuspendedInCall { rewind }
                } else {
                    let end = stack
                        .last()
                        .filter(|b| contains(**b, rewind))
                        .map_or(rewind + 24, |b| b.0 + u64::from(b.1) * 4);
                    q.status = Status::Suspended { rewind, end };
                    SegmentEnd::Suspended { rewind }
                }
            }
            WalkEnd::Done => {
                q.status = Status::Idle;
                SegmentEnd::Done
            }
            WalkEnd::Stopped { at } => {
                q.status = Status::Faulted;
                let reason = stopped.unwrap_or(UnsupportedReason::Budget);
                push_unsupported(out, counters, at, 1, reason);
                SegmentEnd::Limit { at }
            }
            WalkEnd::Fault { at, addr } => {
                q.status = Status::Faulted;
                push_unsupported(out, counters, at, 1, UnsupportedReason::MemoryFault);
                SegmentEnd::Fault { at, addr }
            }
            WalkEnd::Error { at, .. } => {
                q.status = Status::Faulted;
                push_unsupported(out, counters, at, 1, UnsupportedReason::DecodeError);
                SegmentEnd::DecodeError { at }
            }
            WalkEnd::CondExecOverrun { at } => {
                q.status = Status::Faulted;
                push_unsupported(out, counters, at, 5, UnsupportedReason::CondExec);
                SegmentEnd::DecodeError { at }
            }
            WalkEnd::Limit { at } => {
                q.status = Status::Faulted;
                push_unsupported(out, counters, at, 1, UnsupportedReason::Budget);
                SegmentEnd::Limit { at }
            }
        };
        if out.segment.packets == 0
            && matches!(end, SegmentEnd::Suspended { .. })
            && kind == SegmentStart::Release
        {
            counters.inc(C::EmptyResumes);
            return;
        }
        counters.add(C::Packets, u64::from(out.segment.packets));
        counters.add(C::Dwords, u64::from(out.segment.dwords));
        match end {
            SegmentEnd::Suspended { .. } => counters.inc(C::SegSuspended),
            SegmentEnd::Done => counters.inc(C::SegDone),
            _ => counters.inc(C::SegError),
        }
        if let Some((label, (event_type, data_sel))) = tail
            && !end.is_error()
        {
            counters.inc(C::Labels);
            if let Some(t) = &cfg.profile.tail {
                if event_type != t.event_type || data_sel != t.data_sel {
                    counters.inc(C::TailMismatch);
                }
                if label.value == t.placeholder {
                    counters.inc(C::PlaceholderLabels);
                }
            }
            out.segment.label = Some(label);
        }
        out.segment.end = Some(end);
        out.segment.seq = ids.segment;
        ids.segment += 1;
        if cfg.hash_segments {
            out.verify.reg_hashes_after = q.shadow_mut().hashes();
        }
        counters.inc(C::Segments);
        if out.ops.iter().any(|o| o.is_draw_or_dispatch()) {
            counters.inc(C::SegmentsWithOps);
        }
        out.retire = retire_watermark(others.chain(q.groups.snapshot));
        debug_assert!(out.validate().is_ok(), "{:?}", out.validate());
        sink(out);
    }
}

/// The retirement watermark over all queues (`psvi_ir::RetireWatermark`): the minimum of each
/// queue's current snapshot and current group versions (one current snapshot per queue that has
/// state).
fn retire_watermark(snapshots: impl Iterator<Item = StateSnapshot>) -> psvi_ir::RetireWatermark {
    let mut w = psvi_ir::RetireWatermark {
        snapshots_before: SnapshotId(u32::MAX),
        groups_before: [GroupId(u32::MAX); GROUP_COUNT],
    };
    let mut any = false;
    for s in snapshots {
        any = true;
        w.snapshots_before = w.snapshots_before.min(s.id);
        for (g, id) in w.groups_before.iter_mut().zip(s.groups) {
            *g = (*g).min(id);
        }
    }
    if any {
        w
    } else {
        psvi_ir::RetireWatermark::default()
    }
}

/// Exclusive end of a buffer of `dwords` dwords at `addr`.
fn buffer_end(addr: u64, dwords: u32) -> u64 {
    addr.saturating_add(u64::from(dwords) * 4)
}

fn q_end(q: &QueueState) -> u64 {
    match q.status {
        Status::Suspended { end, .. } => end,
        _ => 0,
    }
}

fn contains(b: (u64, u32), addr: u64) -> bool {
    addr >= b.0 && addr < b.0 + u64::from(b.1) * 4
}

fn push_unsupported(
    out: &mut SegmentOutput,
    counters: &mut Counters,
    packet: u64,
    dwords: u32,
    reason: UnsupportedReason,
) {
    counters.inc(C::Unsupported);
    counters.unsupported[reason.index()] += 1;
    out.ops.push(Op::Unsupported {
        packet,
        dwords,
        reason,
    });
}

#[derive(Clone, Copy)]
struct PendingRelease {
    op: usize,
    packet: u64,
    address: u64,
    value: u64,
    is64: bool,
    event_type: u8,
    gcr_cntl: u16,
    int_sel: u8,
}

/// The visitor for one segment walk.
struct Pass<'a, M: CommandMemory> {
    mem: &'a M,
    q: &'a mut QueueState,
    out: &'a mut SegmentOutput,
    cache: &'a mut TableCache,
    counters: &'a mut Counters,
    ids: &'a mut Ids,
    cfg: &'a ScanConfig,
    tables: &'a Tables,
    stack: &'a mut Vec<(u64, u32)>,
    resume_at: Option<u64>,
    pending_release: Option<PendingRelease>,
    /// Candidate end-of-pipe label (only NOPs followed it so far), with its event type and
    /// data_sel.
    tail: Option<(EopLabel, (u32, u32))>,
    stopped: Option<UnsupportedReason>,
    capture: &'a mut Vec<((u32, u64), Option<RegFile>)>,
}

impl<M: CommandMemory> Pass<'_, M> {
    fn unsupported(&mut self, packet: u64, dwords: u32, reason: UnsupportedReason) {
        push_unsupported(self.out, self.counters, packet, dwords, reason);
    }

    /// A direct register write packet (the hot path).
    #[inline]
    fn write_run(&mut self, space: RegSpace, offset: u32, values: &[u32]) {
        let q = &mut *self.q;
        let fit = q.regs.write_run(space, offset, values);
        if let Some(r) = q.raw.as_deref_mut() {
            r.write_run(space, offset, values);
        }
        if fit < values.len() {
            self.counters
                .add(C::RegOutOfRange, (values.len() - fit) as u64);
        }
        if fit == 0 {
            return;
        }
        let (o, s) = (offset as usize, space.index());
        set_range(&mut q.seg_written.0[s], o, o + fit);
        let mut ungrouped = 0u64;
        for r in o..o + fit {
            let g = self.tables.group(space, r);
            if g != NO_GROUP {
                q.groups.dirty |= 1 << g;
            } else {
                ungrouped += 1;
            }
        }
        let (c, extra) = match space {
            RegSpace::Context => (C::RegCxDirect, None),
            RegSpace::Sh => (C::RegShDirect, Some(C::RegShUserData)),
            RegSpace::Uconfig => (C::RegUcDirect, Some(C::RegUcOutsideWindow)),
        };
        self.counters.add(c, fit as u64);
        if let Some(e) = extra
            && ungrouped > 0
        {
            self.counters.add(e, ungrouped);
        }
    }

    /// Emits new group versions / a new snapshot if registers changed since the last op.
    fn flush_state(&mut self) -> SnapshotId {
        let g = &mut self.q.groups;
        let all_valid = g.valid.iter().all(|v| *v);
        if g.dirty == 0 && all_valid {
            if let Some(s) = g.snapshot {
                return s.id;
            }
        }
        let mut changed = false;
        for gi in 0..GROUP_COUNT {
            if g.dirty & (1 << gi) == 0 && g.valid[gi] {
                continue;
            }
            let group = Group::ALL[gi];
            let cur = &mut g.values[gi];
            let mut same = g.valid[gi];
            let mut at = 0;
            for r in group.ranges() {
                let file = self.q.regs.values(space_pm4(r.space));
                let src = &file[r.start as usize..r.end as usize];
                let dst = &mut cur[at..at + r.len()];
                if same && src != dst {
                    same = false;
                }
                if !same {
                    dst.copy_from_slice(src);
                }
                at += r.len();
            }
            if !same {
                // Ranges before the first differing one were not copied; they were equal.
                let id = GroupId(self.ids.group);
                self.ids.group += 1;
                g.ids[gi] = id;
                g.valid[gi] = true;
                let start = self.out.group_values.len() as u32;
                self.out.group_values.extend_from_slice(cur);
                self.out.groups.push(GroupVersion {
                    group,
                    id,
                    start,
                    len: cur.len() as u32,
                });
                self.counters.inc(C::GroupVersions);
                self.counters.inc(match group {
                    Group::RenderTargets => C::RtGroupVersions,
                    Group::Viewport => C::GvViewport,
                    Group::Raster => C::GvRaster,
                    Group::GfxShaders => C::GvGfxShaders,
                    Group::Compute => C::GvCompute,
                    Group::MiscContext => C::GvMiscContext,
                    Group::Uconfig => C::GvUconfig,
                    Group::GfxPrograms => C::GvGfxPrograms,
                    Group::PsInterface => C::GvPsInterface,
                    Group::ComputeProgram => C::GvComputeProgram,
                });
                self.counters.add(C::GroupWords, cur.len() as u64);
                changed = true;
            }
        }
        g.dirty = 0;
        if changed || g.snapshot.is_none() {
            let s = StateSnapshot {
                id: SnapshotId(self.ids.snapshot),
                groups: g.ids,
            };
            self.ids.snapshot += 1;
            g.snapshot = Some(s);
            self.out.snapshots.push(s);
            self.counters.inc(C::Snapshots);
        }
        g.snapshot.map(|s| s.id).unwrap_or_default()
    }

    fn ud_count(&self, stage: UdStage) -> u8 {
        let v = self.q.regs.get(RegSpace::Sh, stage.rsrc2());
        let mut c = (v >> 1) & 0x1f;
        if stage != UdStage::Cs {
            c |= ((v >> 27) & 1) << 5;
        }
        c.min(stage.words()) as u8
    }

    /// Copies the used user-data words of the stages into the output.
    fn user_data(&mut self, dispatch: bool) -> UserDataRef {
        let mut r = UserDataRef {
            start: self.out.user_data.len() as u32,
            counts: [0; 4],
        };
        let stages: &[UdStage] = if dispatch {
            &[UdStage::Cs]
        } else {
            &UdStage::GRAPHICS
        };
        let hs_en = self
            .q
            .regs
            .get(RegSpace::Context, irs::regs::VGT_SHADER_STAGES_EN)
            & 4
            != 0;
        for &s in stages {
            if s == UdStage::Hs && !hs_en {
                continue;
            }
            let n = self.ud_count(s);
            r.counts[s.index()] = n;
            let base = s.base() as usize;
            let file = self.q.regs.values(RegSpace::Sh);
            self.out
                .user_data
                .extend_from_slice(&file[base..base + usize::from(n)]);
        }
        r
    }

    /// Self-containment: records consumed registers read before this segment wrote them.
    fn check_consumed(&mut self, dispatch: bool, color_slots: u8, counts: [u8; 4]) {
        if dispatch {
            if self.q.checked_dispatch == Some(counts) {
                return;
            }
            self.q.checked_dispatch = Some(counts);
        } else {
            if self.q.checked_draw == Some((color_slots, counts)) {
                return;
            }
            self.q.checked_draw = Some((color_slots, counts));
        }
        let cc = &mut self.q.consumed;
        if !dispatch && cc.cx_key != Some(color_slots) {
            cc.cx.copy_from_slice(&self.tables.cx_all);
            for (s, slot_mask) in self.tables.cx_slot.iter().enumerate().take(8) {
                if color_slots & (1 << s) == 0 {
                    for (w, m) in cc.cx.iter_mut().zip(slot_mask) {
                        *w &= !m;
                    }
                }
            }
            cc.cx_key = Some(color_slots);
        }
        if cc.sh_key != Some((dispatch, counts)) {
            cc.sh.copy_from_slice(if dispatch {
                &self.tables.sh_cs
            } else {
                &self.tables.sh_gfx
            });
            for s in UdStage::ALL {
                if (s == UdStage::Cs) != dispatch {
                    continue;
                }
                for wi in 0..u32::from(counts[s.index()]) {
                    let o = (s.base() + wi) as usize;
                    cc.sh[o / 64] |= 1 << (o % 64);
                }
            }
            cc.sh_key = Some((dispatch, counts));
        }
        let mut cx = [0u64; WORDS[0]];
        cx.copy_from_slice(&self.q.consumed.cx);
        let mut sh = [0u64; WORDS[1]];
        sh.copy_from_slice(&self.q.consumed.sh);
        let q = &mut *self.q;
        let mut scan =
            |s: usize, w: usize, consumed: u64, out: &mut Vec<RegRef>, counters: &mut Counters| {
                let c = consumed
                    & q.shadow().written(RegSpace::ALL[s])[w]
                    & !q.seg_written.0[s][w]
                    & !q.seg_rbw.0[s][w];
                if c != 0 {
                    q.seg_rbw.0[s][w] |= c;
                    let mut m = c;
                    while m != 0 {
                        let b = m.trailing_zeros() as usize;
                        m &= m - 1;
                        let space = RegSpace::ALL[s];
                        out.push(RegRef {
                            space: space_ir(space),
                            offset: (w * 64 + b) as u16,
                        });
                        counters.inc(C::ReadBeforeWrite);
                    }
                }
            };
        let rbw = &mut self.out.verify.read_before_write;
        if !dispatch {
            for (w, &c) in cx.iter().enumerate() {
                scan(0, w, c, rbw, self.counters);
            }
            for w in (irs::UC_WINDOW.0 as usize / 64)..(irs::UC_WINDOW.1 as usize / 64) {
                scan(2, w, !0, rbw, self.counters);
            }
        }
        for (w, &c) in sh.iter().enumerate() {
            scan(1, w, c, rbw, self.counters);
        }
    }

    fn op_hash(&mut self) {
        let nth = self.q.ops_seen;
        self.q.ops_seen += 1;
        if !self.capture.is_empty() {
            let key = (self.q.id, nth);
            for (k, slot) in self.capture.iter_mut() {
                if *k == key {
                    *slot = Some(self.q.shadow().clone());
                }
            }
        }
        if self.cfg.hash_every_op {
            let op = self.out.ops.len() as u32 - 1;
            let hashes = self.q.shadow_mut().hashes();
            self.out.verify.op_hashes.push(OpHash { op, hashes });
        }
    }

    fn draw(&mut self, packet: u64, kind: DrawKind, initiator: u32) {
        let snapshot = self.flush_state();
        let user_data = self.user_data(false);
        let color_slots = psvi_ir::Consumed::slots_of_target_mask(
            self.q
                .regs
                .get(RegSpace::Context, irs::regs::CB_TARGET_MASK),
        );
        if self.cfg.self_containment {
            self.check_consumed(false, color_slots, user_data.counts);
        }
        let cp = self.q.cp;
        self.out.ops.push(Op::Draw(DrawRecord {
            packet,
            kind,
            initiator,
            snapshot,
            user_data,
            instances: cp.instances,
            index_type: cp.index_type,
            index_base: cp.index_base,
            index_buffer_size: cp.index_size,
            color_slots,
        }));
        self.counters.inc(C::Draws);
        self.counters.inc(match kind {
            DrawKind::IndexAuto { .. } => C::DrawIndexAuto,
            DrawKind::Index { .. } => C::DrawIndex,
            DrawKind::IndexOffset { .. } => C::DrawIndexOffset,
            DrawKind::Indirect { .. } => C::DrawIndirect,
            DrawKind::IndexIndirect { .. } => C::DrawIndexIndirect,
        });
        self.op_hash();
    }

    fn dispatch(&mut self, packet: u64, kind: DispatchKind, initiator: u32) {
        let snapshot = self.flush_state();
        let user_data = self.user_data(true);
        if self.cfg.self_containment {
            self.check_consumed(true, 0, user_data.counts);
        }
        self.out.ops.push(Op::Dispatch(DispatchRecord {
            packet,
            kind,
            initiator,
            snapshot,
            user_data,
        }));
        self.counters.inc(C::Dispatches);
        self.counters
            .inc(if matches!(kind, DispatchKind::Direct { .. }) {
                C::DispatchDirect
            } else {
                C::DispatchIndirect
            });
        self.op_hash();
    }

    fn indirect(&mut self, packet: u64, space: RegSpace, table: u64, count: u32) {
        self.counters.inc(C::TableUses);
        if count == 0 {
            return;
        }
        let n = count as usize * 2;
        self.cache.raw.clear();
        self.cache.raw.resize(n, 0);
        if self.mem.read_dwords(table, &mut self.cache.raw).is_err() {
            self.counters.inc(C::TableFaults);
            self.unsupported(packet, 5, UnsupportedReason::MemoryFault);
            return;
        }
        let tables = self.tables;
        let (e, how, reset) = self
            .cache
            .lookup(space, table, |o| tables.group(space, o as usize));
        match how {
            Lookup::Hit => self.counters.inc(C::TableHits),
            Lookup::Miss { changed } => {
                self.counters.inc(C::TableMisses);
                if changed {
                    self.counters.inc(C::TableContentChanges);
                }
            }
        }
        if reset {
            self.counters.inc(C::TableCacheResets);
        }
        self.counters.add(C::TablePairs, u64::from(count));
        self.counters.add(C::RegSkipped, u64::from(e.skipped));
        self.counters
            .add(C::RegOutOfRange, u64::from(e.out_of_range));
        let q = &mut *self.q;
        let s = space.index();
        q.regs.write_pairs(
            space,
            &self.cache.pairs[e.start as usize..(e.start + e.len) as usize],
        );
        let masks =
            &self.cache.masks[e.masks_start as usize..(e.masks_start + e.masks_len) as usize];
        q.regs.mark_written(space, masks);
        if let Some(r) = q.raw.as_deref_mut() {
            r.write_pairs(
                space,
                &self.cache.pairs[e.start as usize..(e.start + e.len) as usize],
            );
            r.mark_written(space, masks);
        }
        let seg = &mut q.seg_written.0[s];
        for &(w, m) in masks {
            if let Some(x) = seg.get_mut(w as usize) {
                *x |= m;
            }
        }
        q.groups.dirty |= e.groups;
        let c = match space {
            RegSpace::Context => C::RegCxIndirect,
            RegSpace::Sh => C::RegShIndirect,
            RegSpace::Uconfig => C::RegUcIndirect,
        };
        self.counters.add(c, u64::from(e.len));
        if space == RegSpace::Uconfig {
            self.counters
                .add(C::RegUcOutsideWindow, u64::from(e.ungrouped));
        }
    }

    /// A packet that resets register files.
    fn state_reset(&mut self, packet: &Packet<'_>) {
        if self.cfg.apply_resets {
            self.q.regs.apply_reset(packet);
            self.q.after_reset();
        }
    }
}

impl<M: CommandMemory> Visitor for Pass<'_, M> {
    fn buffer(&mut self, kind: BufferKind, address: u64, dwords: u32, _depth: usize) {
        match kind {
            BufferKind::Start => {
                self.stack.clear();
                self.stack.push((address, dwords));
            }
            BufferKind::Call => self.stack.push((address, dwords)),
            BufferKind::Chain | BufferKind::Branch => match self.stack.last_mut() {
                Some(t) => *t = (address, dwords),
                None => self.stack.push((address, dwords)),
            },
        }
        if kind == BufferKind::Chain {
            self.counters.inc(C::Chains);
        }
    }

    fn packet(&mut self, ctx: &PacketCtx, d: &Decoded<'_>) -> Flow {
        let addr = ctx.address;
        let size = d.size as u32;
        if self.stack.len() > ctx.depth + 1 {
            self.stack.truncate(ctx.depth + 1);
        }
        // Spans: maximal contiguous runs of walked packets.
        let seg = &mut self.out.segment;
        match seg.spans.last_mut() {
            Some(s) if s.end() == addr => s.dwords += size,
            _ => seg.spans.push(Span { addr, dwords: size }),
        }
        seg.packets += 1;
        seg.dwords += size;
        let k = kinds::index(&d.packet);
        self.counters.packet_kinds[k] += 1;
        if self.tables.expected_absent[k] {
            self.counters.inc(C::ExpectedAbsentSeen);
        }
        if d.predicated {
            self.unsupported(addr, size, UnsupportedReason::Predicated);
        }

        // Drain / tail tracking: which packets keep a pending release or tail candidate.
        let keeps_release = matches!(
            d.packet,
            Packet::Agc(_) | Packet::Nop { .. } | Packet::Filler
        ) && self.cfg.profile.drain.allow_markers_between;
        let keeps_tail = matches!(d.packet, Packet::Nop { .. } | Packet::Filler);
        if !keeps_tail && !matches!(d.packet, Packet::ReleaseMem { .. }) {
            self.tail = None;
        }

        match d.packet {
            Packet::SetReg {
                space,
                offset,
                values,
                ..
            } => {
                if offset == space.nop_offset() {
                    self.counters.inc(C::RegSkipped);
                } else {
                    self.write_run(space, offset, values);
                }
            }
            Packet::SetRegIndirect {
                space,
                table,
                count,
            } => self.indirect(addr, space, table, count),
            Packet::DrawIndexAuto {
                vertex_count,
                initiator,
            } => self.draw(addr, DrawKind::IndexAuto { vertex_count }, initiator),
            Packet::DrawIndex2 {
                max_index_count,
                index_address,
                index_count,
                initiator,
            } => self.draw(
                addr,
                DrawKind::Index {
                    index_address,
                    index_count,
                    max_index_count,
                },
                initiator,
            ),
            Packet::DrawIndexOffset2 {
                max_index_count,
                index_offset,
                index_count,
                initiator,
            } => self.draw(
                addr,
                DrawKind::IndexOffset {
                    index_offset,
                    index_count,
                    max_index_count,
                },
                initiator,
            ),
            Packet::DrawIndirect {
                indexed,
                data_offset,
                vertex_offset_reg,
                instance_offset_reg,
                index_offset_reg,
                initiator,
            } => {
                let base = self.q.cp.draw_base;
                let kind = if indexed {
                    DrawKind::IndexIndirect {
                        base,
                        data_offset,
                        vertex_offset_reg,
                        instance_offset_reg,
                        index_offset_reg,
                    }
                } else {
                    DrawKind::Indirect {
                        base,
                        data_offset,
                        vertex_offset_reg,
                        instance_offset_reg,
                    }
                };
                self.draw(addr, kind, initiator);
            }
            Packet::DrawIndexMultiInst { .. } | Packet::DrawIndirectMulti { .. } => {
                self.unsupported(addr, size, UnsupportedReason::MultiDraw)
            }
            Packet::DispatchDirect { x, y, z, initiator } => {
                self.dispatch(addr, DispatchKind::Direct { x, y, z }, initiator)
            }
            Packet::DispatchIndirect { args, initiator } => {
                let kind = match args {
                    DispatchArgs::Offset(offset) => DispatchKind::Indirect {
                        base: self.q.cp.dispatch_base,
                        offset,
                    },
                    DispatchArgs::Address(address) => DispatchKind::IndirectAddress { address },
                };
                self.dispatch(addr, kind, initiator);
            }
            Packet::SetBase {
                index,
                address,
                shader_type,
            } => {
                if index != 1 || shader_type > 1 {
                    self.counters.inc(C::SetBaseUnusual);
                }
                if shader_type == 0 {
                    self.q.cp.draw_base = address;
                } else {
                    self.q.cp.dispatch_base = address;
                }
            }
            Packet::IndexBase { address } => self.q.cp.index_base = address,
            Packet::IndexBufferSize { count } => self.q.cp.index_size = count,
            Packet::IndexType { value } => self.q.cp.index_type = value,
            Packet::NumInstances { count } => self.q.cp.instances = count,
            Packet::ReleaseMem {
                event_type,
                gcr_cntl,
                dst_sel,
                int_sel,
                data_sel,
                address,
                data,
                ..
            } => {
                let source = match data_sel {
                    0 => DataSource::None,
                    1 => DataSource::Imm32(data as u32),
                    2 => DataSource::Imm64(data),
                    3 => DataSource::GpuClock,
                    5 => DataSource::Gds {
                        first: data as u16,
                        count: (data >> 16) as u16,
                    },
                    o => DataSource::Other(o as u8),
                };
                self.out.ops.push(Op::LabelWrite {
                    packet: addr,
                    address,
                    data: source,
                    event_type: event_type as u8,
                    gcr_cntl: gcr_cntl as u16,
                    dst_sel: dst_sel as u8,
                    int_sel: int_sel as u8,
                });
                self.counters.inc(C::LabelWrites);
                let imm = match source {
                    DataSource::Imm32(v) => Some((u64::from(v), false)),
                    DataSource::Imm64(v) => Some((v, true)),
                    _ => None,
                };
                self.pending_release = imm.map(|(value, is64)| PendingRelease {
                    op: self.out.ops.len() - 1,
                    packet: addr,
                    address,
                    value,
                    is64,
                    event_type: event_type as u8,
                    gcr_cntl: gcr_cntl as u16,
                    int_sel: int_sel as u8,
                });
                self.tail = imm.map(|(value, is64)| {
                    (
                        EopLabel {
                            packet: addr,
                            address,
                            value,
                            is64,
                        },
                        (event_type, data_sel),
                    )
                });
                return self.budget();
            }
            Packet::WaitRegMem {
                is64,
                control,
                function,
                address,
                reference,
                mask,
                ..
            } => {
                let memory = (control >> 4) & 1 != 0;
                let drain = self.pending_release.filter(|r| {
                    let width = if is64 { u64::MAX } else { u64::from(u32::MAX) };
                    function == self.cfg.profile.drain.function
                        && memory == self.cfg.profile.drain.memory_space
                        && r.address == address
                        && r.value & mask & width == reference
                        && r.op + 1 == self.out.ops.len()
                });
                if let Some(r) = drain {
                    self.out.ops[r.op] = Op::Drain {
                        release_packet: r.packet,
                        wait_packet: addr,
                        address,
                        value: r.value,
                        is64: r.is64,
                        event_type: r.event_type,
                        gcr_cntl: r.gcr_cntl,
                        int_sel: r.int_sel,
                    };
                    self.counters.inc(C::Drains);
                    self.counters.dec(C::LabelWrites); // the label write became a drain
                } else {
                    self.out.ops.push(Op::WaitRegMem {
                        packet: addr,
                        address,
                        reference,
                        mask,
                        function: function as u8,
                        is64,
                        memory,
                    });
                    self.counters.inc(C::Waits);
                }
                self.pending_release = None;
                return self.budget();
            }
            Packet::EventWrite {
                event_type,
                event_index,
                address,
            } => {
                self.out.ops.push(Op::EventWrite {
                    packet: addr,
                    event_type: event_type as u8,
                    event_index: event_index as u8,
                    address,
                });
                self.counters.inc(C::EventWrites);
            }
            Packet::AcquireMem {
                coher_cntl,
                size: bytes,
                base,
                gcr_cntl,
                ..
            } => {
                self.out.ops.push(Op::AcquireMem {
                    packet: addr,
                    coher_cntl,
                    gcr_cntl,
                    base,
                    size: bytes,
                });
                self.counters.inc(C::AcquireMems);
            }
            Packet::PfpSyncMe => {
                self.out.ops.push(Op::PfpSyncMe { packet: addr });
                self.counters.inc(C::PfpSyncMes);
            }
            Packet::WriteData {
                control,
                dst_sel,
                address,
                data,
            } => {
                let payload_start = self.out.payload.len() as u32;
                self.out.payload.extend_from_slice(data);
                self.out.ops.push(Op::WriteData {
                    packet: addr,
                    dst_sel: dst_sel as u8,
                    control,
                    address,
                    payload_start,
                    len: data.len() as u32,
                });
                self.counters.inc(C::WriteDatas);
            }
            Packet::DmaData {
                src_sel,
                dst_sel,
                src,
                dst,
                bytes,
                ..
            } => {
                self.out.ops.push(Op::DmaData {
                    packet: addr,
                    src_sel: src_sel as u8,
                    dst_sel: dst_sel as u8,
                    src,
                    dst,
                    bytes,
                });
                self.counters.inc(C::DmaDatas);
            }
            Packet::Flip {
                handle,
                buffer_index,
                flip_mode,
                flip_arg,
                label,
            } => {
                self.out.ops.push(Op::Flip {
                    packet: addr,
                    handle,
                    buffer_index,
                    flip_mode,
                    flip_arg,
                    label,
                });
                self.counters.inc(C::Flips);
                // The flip packet ends the frame (`psvi_ir::id`).
                self.ids.frame = self.ids.frame.wrapping_add(1);
            }
            Packet::WaitFlipDone {
                buffer_index,
                label,
            } => {
                self.out.ops.push(Op::WaitFlipDone {
                    packet: addr,
                    buffer_index,
                    label,
                });
                self.counters.inc(C::WaitFlipDones);
            }
            Packet::ResetQueue { op } => {
                self.state_reset(&d.packet);
                self.out.ops.push(Op::QueueReset { packet: addr, op });
                self.counters.inc(C::QueueResets);
            }
            Packet::ContextState { op, .. } => {
                self.state_reset(&d.packet);
                self.out.ops.push(Op::ContextState { packet: addr, op });
                self.counters.inc(C::ContextStates);
            }
            Packet::ClearState { .. } => {
                self.state_reset(&d.packet);
                self.out.ops.push(Op::ContextState {
                    packet: addr,
                    op: 0,
                });
                self.counters.inc(C::ContextStates);
            }
            Packet::Rewind { .. } => {
                // Released (unreleased ones end the walk before the visitor sees them).
                self.counters.inc(C::RewindsPassed);
                if self.resume_at != Some(addr) {
                    let q = &mut *self.q;
                    if q.passed.len() >= self.cfg.budgets.max_passed_rewinds {
                        q.passed.clear();
                    }
                    q.passed.push(addr);
                }
            }
            Packet::IndirectBuffer { chain: false, .. } => {
                self.unsupported(addr, size, UnsupportedReason::IbCall)
            }
            Packet::IndirectBuffer { chain: true, .. } => {}
            Packet::Branch { .. } => self.unsupported(addr, size, UnsupportedReason::Branch),
            Packet::CondExec { exec_dwords, .. } => {
                self.unsupported(addr, size + exec_dwords, UnsupportedReason::CondExec)
            }
            Packet::SetPredication { .. } => {
                self.unsupported(addr, size, UnsupportedReason::SetPredication)
            }
            Packet::MemSemaphore { .. } => {
                self.unsupported(addr, size, UnsupportedReason::MemSemaphore)
            }
            Packet::CopyData {
                src_sel,
                dst_sel,
                src,
                dst,
                control,
            } => {
                self.out.ops.push(Op::CopyData {
                    packet: addr,
                    src_sel: src_sel as u8,
                    dst_sel: dst_sel as u8,
                    src,
                    dst,
                    control,
                });
            }
            Packet::GetLodStats { .. } => {
                self.unsupported(addr, size, UnsupportedReason::GetLodStats)
            }
            Packet::Pssr { .. } => self.unsupported(addr, size, UnsupportedReason::Pssr),
            Packet::Unknown { opcode, .. } => {
                self.counters.unknown_opcodes[usize::from(opcode)] += 1;
                self.unsupported(addr, size, UnsupportedReason::UnknownOpcode);
            }
            Packet::Malformed { .. } => self.unsupported(addr, size, UnsupportedReason::Malformed),
            Packet::Filler
            | Packet::Nop { .. }
            | Packet::PushMarker { .. }
            | Packet::PopMarker { .. }
            | Packet::NopCustom { .. }
            | Packet::Agc(_) => {}
        }
        if !keeps_release {
            self.pending_release = None;
        }
        self.budget()
    }
}

impl<M: CommandMemory> Pass<'_, M> {
    #[inline]
    fn budget(&mut self) -> Flow {
        if self.out.ops.len() > self.cfg.budgets.max_ops_per_segment {
            self.stopped = Some(UnsupportedReason::Budget);
            return Flow::Stop;
        }
        Flow::Continue
    }
}
