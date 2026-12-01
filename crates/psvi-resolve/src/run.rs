//! The parity and timing harness: drives the resolve stage over a capture from PSVI's own scan
//! output and compares every resolved stage with the oracle.
//!
//! Inputs, all from PSVI: `psvi-scan` over the capture (ops in publish order, state snapshots,
//! user data), the capture's shader registrations, guest memory through `psvi-guestmap`, the
//! shader store / recipes for programs. The oracle is only the comparison target (matched to
//! our ops by packet address and occurrence order).
//!
//! Guest-memory timing is a capture-replay concern, not a resolve input: the command-chain walk
//! in [`crate::chain`] counts the packets the old renderer's replay executed before each op, and
//! the late-memory policy applies every memory record whose GPU-progress wait that count passes
//! (the replay's pacing), plus the command processor's own memory writes in stream order.

use crate::chain::{self, CpWrite};
use crate::derive::{self, GuestBytes, HostConfig, ShaderLookup, ShaderMapping, StageDesc};
use crate::heap::HeapRows;
use crate::oracle::{Oracle, STATUS_EXECUTED};
use crate::programs::Programs;
use crate::resolve::MapReader;
use crate::stage::{OpInput, ResolveStage};
use crate::verify::{Diff, compare};
use crate::{Error, Result};
use psvi_capture::{Call, Capture};
use psvi_guestmap::GuestMap;
use psvi_ir::{Op, SnapshotId, UserDataRef};
use psvi_shader::{Descriptor, Plan, ProgramKey, WalkScratch, WalkerGuard};
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::sync::Arc;
use std::time::{Duration, Instant};

#[derive(Clone, Debug)]
pub struct RunConfig {
    /// Frames to scan and resolve (counted by the scan's suspend points; `None` = all).
    pub max_frames: Option<u32>,
    /// Stop after this many resolved ops (0 = all).
    pub max_ops: usize,
    pub timing_threads: Vec<usize>,
    pub timing_repeats: usize,
    /// Frame whose resolved stages are kept for timing (and the census).
    pub timing_frame: Option<u32>,
    pub census: bool,
    /// Oracle ops whose record differs between two oracle runs (unstable in the old renderer).
    pub unstable: HashSet<u64>,
    pub examples_per_class: usize,
    pub late_memory: bool,
    pub late_slack: u64,
    pub cp_writes: bool,
    pub host: HostConfig,
    /// Unused since the stage answers walks with `psvi-imageheap-core` (change-driven tables);
    /// kept for the command line.
    pub full_heap_refresh: bool,
    /// A second oracle run of the same capture: per op ordinal and slot, (snapshot hash,
    /// specialization hash). A stage that differs from the main oracle but equals this run is
    /// classified as an oracle instability.
    pub alt: HashMap<u64, [(u64, u64); 4]>,
    /// Whole-stage timing passes over the timing frame (0 = none).
    pub stage_repeats: usize,
    /// Stage timing with resident memory: no walker guard, direct table reads.
    pub direct_stage_timing: bool,
    /// Batched contract-path passes over the timing frame at these thread counts (outputs
    /// compared byte for byte with the 1-thread pass).
    pub scale_threads: Vec<usize>,
    /// Memory as of each segment's release (implies `late_memory = false`) and a census of the
    /// walker loads whose bytes differ from the paced memory ([`MemDiff`]).
    pub memory_diff: bool,
    /// Classify every stage that differs from the oracle by cause ([`crate::why`]).
    pub why: bool,
    /// GPU-dependence check at page level from the capture's final GPU write-back.
    pub gpu_pages_from_capture: bool,
    /// Walker override (`None`: `PSVI_WALK`).
    pub walk: Option<crate::rwalk::WalkMode>,
    /// Every unflagged op is walked again over frame-end and capture-end memory: an op whose
    /// result changes through bytes that are not late CPU writes must have been flagged
    /// GPU-dependent ([`FrameStats::late_unflagged_differ`]).
    pub late_check: bool,
    /// Do not hand the command-chunk pool to the stage as memory no shader writes.
    pub gpu_writes_pool: bool,
    /// Count every command-processor write as GPU-written (the behaviour before the
    /// data-source model; `--cp-writes-gpu`).
    pub cp_writes_gpu: bool,
    /// Live-like: command-processor writes are NOT applied to the memory view; the stage's
    /// overlay supplies data/fill writes in stream order, copies count as GPU-written
    /// (`--live-cp`).
    pub live_cp: bool,
    /// Background plan prewarm pool and head start (s) before the first op.
    pub prewarm: Option<std::sync::Arc<crate::prewarm::Prewarm>>,
    pub prewarm_head_start: f64,
}

impl Default for RunConfig {
    fn default() -> Self {
        Self {
            max_frames: None,
            max_ops: 0,
            timing_threads: Vec::new(),
            timing_repeats: 3,
            timing_frame: None,
            census: false,
            unstable: HashSet::new(),
            examples_per_class: 4,
            late_memory: true,
            late_slack: 0,
            cp_writes: true,
            host: HostConfig {
                cpu_reads_thread_dimension_args: true,
                ..HostConfig::default()
            },
            full_heap_refresh: false,
            alt: HashMap::new(),
            stage_repeats: 0,
            direct_stage_timing: true,
            scale_threads: Vec::new(),
            memory_diff: false,
            why: false,
            gpu_pages_from_capture: false,
            walk: None,
            late_check: false,
            gpu_writes_pool: false,
            cp_writes_gpu: false,
            live_cp: false,
            prewarm: None,
            prewarm_head_start: 0.0,
        }
    }
}

/// The latest call whose memory the GPU may already see at an op: the call before the first
/// memory record (after `call`) whose wait needs more than `packets` executed packets.
pub fn late_ordinal(cap: &Capture, waits: &[(u32, u64)], call: u32, packets: u64) -> u32 {
    let i = waits.partition_point(|&(c, _)| c <= call);
    for &(c, n) in &waits[i..] {
        if n > packets {
            return c.saturating_sub(1).max(call);
        }
    }
    cap.num_calls().saturating_sub(1)
}

/// (call, packets completed) of every memory record, per pacing queue (0 graphics, 1.. compute).
pub fn memory_waits(cap: &Capture) -> HashMap<u32, Vec<(u32, u64)>> {
    let mut v: HashMap<u32, Vec<(u32, u64)>> = HashMap::new();
    for i in 0..cap.num_calls() {
        if cap.call_kind(i) != Some(psvi_capture::CallKind::Memory) {
            continue;
        }
        if let Ok(rec) = cap.call(i) {
            for w in rec
                .waits()
                .filter(|w| w.kind == psvi_capture::WaitKind::Packets)
            {
                v.entry(w.queue).or_default().push((i, w.completed));
            }
        }
    }
    v
}

/// One draw/dispatch as the scan emitted it.
#[derive(Clone, Debug)]
pub struct ScanOp {
    /// Suspend points the scan passed before the op's segment (`None`: before the first).
    pub frame: Option<u32>,
    pub queue: u32,
    /// Call that published the op's segment.
    pub call: u32,
    pub op: Op,
    pub snapshot: SnapshotId,
    /// User-data words (`ud` range) and per-stage counts.
    pub ud_start: usize,
    pub ud: UserDataRef,
}

impl ScanOp {
    pub fn packet(&self) -> u64 {
        self.op.packet()
    }
}

/// Shader registrations of the capture and code hashes from guest memory (computed once per
/// shader, from the memory of its first use).
#[derive(Default)]
pub struct Registry {
    pub maps: HashMap<u64, ShaderMapping>,
    hashes: RefCell<HashMap<u64, Option<u64>>>,
}

impl Registry {
    pub fn from_capture(cap: &Capture) -> Self {
        let mut maps = HashMap::new();
        for rec in cap.calls().flatten() {
            if let Call::Shader(s) = rec.call() {
                maps.insert(
                    s.address,
                    ShaderMapping {
                        address: s.address,
                        binary_type: s.shader_type,
                        user_data: s.user_data,
                        input_semantics: s.input_semantics,
                        num_input_semantics: s.num_input_semantics,
                        code_size_bytes: s.code_size_bytes,
                        scratch_size_dwords: s.scratch_size_dwords,
                        code_hash: s.code_hash,
                    },
                );
            }
        }
        Self {
            maps,
            hashes: RefCell::new(HashMap::new()),
        }
    }
    pub fn len(&self) -> usize {
        self.maps.len()
    }
    pub fn is_empty(&self) -> bool {
        self.maps.is_empty()
    }
    /// A lookup reading code through `mem`.
    pub fn with<'a>(&'a self, mem: &'a dyn GuestBytes) -> RegistryView<'a> {
        RegistryView { reg: self, mem }
    }
}

/// [`Registry`] with the guest memory to hash code from.
pub struct RegistryView<'a> {
    reg: &'a Registry,
    mem: &'a dyn GuestBytes,
}

impl ShaderLookup for RegistryView<'_> {
    fn mapping(&self, address: u64) -> Option<ShaderMapping> {
        self.reg.maps.get(&address).copied()
    }
    fn code_hash(&mut self, address: u64) -> Option<u64> {
        if let Some(h) = self.reg.hashes.borrow().get(&address) {
            return *h;
        }
        let h = self
            .reg
            .maps
            .get(&address)
            .and_then(|m| derive::compute_code_hash(m, self.mem));
        self.reg.hashes.borrow_mut().insert(address, h);
        h
    }
}

/// Mismatch classes: count, count in unstable ops, examples.
pub type Classes = BTreeMap<&'static str, (usize, usize, Vec<String>)>;

/// Per-frame parity.
#[derive(Clone, Debug, Default)]
pub struct FrameStats {
    pub scan_ops: usize,
    pub resolved_ops: usize,
    pub skipped_zero_work: usize,
    /// Oracle ops (executed, with stages) of the frame.
    pub oracle_ops: usize,
    pub ops_compared: usize,
    pub ops_exact: usize,
    pub stages_compared: usize,
    pub stages_exact: usize,
    pub heap_stages: usize,
    pub heap_exact: usize,
    pub keys_exact: usize,
    pub user_data_exact: usize,
    /// Stages resolved through a live call-program link.
    pub live_call_links: usize,
    pub classes: Classes,
    /// Graphics pipeline keys built from the resolved draw state vs the oracle's key hash.
    pub keys: KeyParity,
    /// Module parity by stage kind (mesh, vertex, pixel, compute): (compared, equal).
    pub modules: [(usize, usize); 4],
    /// Stages whose module differs from the oracle's: flagged by the GPU-dependence check,
    /// by a self-check (and not the former), by neither.
    pub module_flagged_gpu: usize,
    pub module_flagged_check: usize,
    pub module_unflagged: usize,
    /// Ops with `WalkReadsGpuMemory`, and of them ops that equal the oracle.
    pub gpu_dependent_ops: usize,
    pub gpu_dependent_exact: usize,
    /// Late-memory check (`RunConfig::late_check`): resolved ops, ops flagged GPU-dependent,
    /// unflagged ops whose late-memory walk differs (at the frame end or the capture end) with
    /// at least one changed byte not explained by a late CPU write, and unflagged ops whose
    /// late walk differs only through late CPU writes.
    pub late_ops: usize,
    pub late_flagged: usize,
    pub late_unflagged_differ: usize,
    pub late_unflagged_differ_cpu: usize,
    /// Unflagged ops whose late walk differs only through later CP data writes (and late CPU
    /// writes): ring reuse, not GPU results.
    pub late_cp_explained: usize,
    /// [`Self::late_unflagged_differ`] ops whose release-time result also differs from the
    /// oracle (the missed dependences).
    pub late_unflagged_differ_inexact: usize,
    /// Uniform fills: detected (buffer, image), oracle-consumed ops (status 14), detected and
    /// consumed, detected but executed by the reference, consumed but not detected.
    pub fill_detected: [usize; 2],
    pub fill_consumed: usize,
    pub fill_agree: usize,
    pub fill_extra: usize,
    pub fill_missed: usize,
    pub fill_examples: Vec<String>,
    pub late_examples: Vec<String>,
    /// Self-check failures per bit (`work::check`): all compared stages / stages that equal
    /// the oracle (false alarms).
    pub check_fail: [usize; 7],
    pub check_fail_exact: [usize; 7],
    /// Op-level self-check failures per bit: all compared ops / ops equal to the oracle.
    pub op_check_fail: [usize; 7],
    pub op_check_fail_exact: [usize; 7],
    /// Zero-work decisions vs the oracle: skipped and the oracle skipped / skipped but the
    /// oracle executed; executed because the arguments may be GPU-written (and of those, the
    /// oracle executed).
    pub zero_skip_agree: usize,
    pub zero_skip_oracle_exec: usize,
    pub zero_unknown_exec: usize,
    pub zero_unknown_oracle_exec: usize,
}

/// Pipeline-key parity of a frame's executed draws.
#[derive(Clone, Debug, Default)]
pub struct KeyParity {
    /// Executed draws with an oracle key.
    pub draws: usize,
    /// Our key (our draw state, our module ids) has the oracle's hash.
    pub exact: usize,
    /// Our draw state with the oracle's module ids has the oracle's hash.
    pub exact_with_oracle_ids: usize,
    /// No draw state (derivation failed, op not emitted) or the key could not be built.
    pub no_state: usize,
    /// The oracle's key bytes not in the store (fields cannot be compared).
    pub unknown_reference: usize,
    /// Differing fields (draw state with the oracle's module ids) -> draws.
    pub fields: BTreeMap<String, usize>,
    /// Dynamic state vs the oracle's record: viewport 0, scissor 0, viewport count.
    pub viewport_mismatch: usize,
    pub scissor_mismatch: usize,
    pub viewport_count_mismatch: usize,
    pub examples: Vec<String>,
}

impl FrameStats {
    fn note(
        &mut self,
        class: &'static str,
        unstable: bool,
        example: impl FnOnce() -> String,
        max: usize,
    ) {
        let e = self.classes.entry(class).or_default();
        e.0 += 1;
        if unstable {
            e.1 += 1;
        }
        if e.2.len() < max {
            e.2.push(example());
        }
    }
}

/// A recorded image-heap answer (for timing replays without the table work).
pub type HeapAnswer = (u32, Arc<[Descriptor]>);

/// One stage walk prepared for re-running (timing, census).
#[derive(Clone)]
pub struct Job {
    pub op: usize,
    pub plan: Arc<Plan>,
    pub user_data: Vec<u32>,
    pub shader_base: u64,
    pub workgroup_counts: Option<[u32; 3]>,
    pub indirect_args_address: u64,
    pub heap: Vec<HeapAnswer>,
}

#[derive(Default)]
pub struct Report {
    pub frames: BTreeMap<u32, FrameStats>,
    pub scan_time: Duration,
    pub resolve_time: Duration,
    pub heap_time: Duration,
    pub heap: psvi_imageheap_core::mirror::Counters,
    pub shaders_registered: usize,
    pub oracle_unmatched_ops: usize,
    pub frame_offset_mismatches: usize,
    pub jobs: Vec<Job>,
    pub timing_ops: usize,
    pub map_populated_bytes: u64,
    pub chain_problems: Vec<String>,
    pub counters: crate::stage::StageCounters,
    /// (group versions, snapshots, register files) the stage held after the parity pass.
    pub snapshots_held: (usize, usize, usize),
    /// Scaling passes: every thread count's output equal to the 1-thread output.
    pub scale_identical: Option<bool>,
    /// Accesses and upload ranges of the timing frame's ops.
    pub access_count: usize,
    pub upload_count: usize,
    /// Release-time vs paced memory census (`memory_diff`).
    pub memdiff: MemDiff,
    /// Mismatch causes (`why`).
    pub why: crate::why::Why,
}

/// Walker loads that read different bytes at the segment's release than in the paced replay
/// (memory records in (release, paced] wrote them), by region of the address.
#[derive(Clone, Debug, Default)]
pub struct MemDiff {
    pub stages: usize,
    /// Stages with at least one differing load.
    pub stages_with_diff: usize,
    /// Stages that differ from the oracle (release-time memory), and of those the ones with a
    /// differing load.
    pub stages_mismatch: usize,
    pub stages_mismatch_with_diff: usize,
    /// Region -> (differing loads, stages with one, stages with one that differ from the oracle).
    pub by_region: BTreeMap<&'static str, (usize, usize, usize)>,
    /// Distinct differing pages per region.
    pub pages: BTreeMap<&'static str, BTreeSet<u64>>,
    /// Stages that differ from the oracle without a differing walker load: (with an image
    /// heap whose descriptor pool the CPU rewrote in (release, paced], other image-heap stages,
    /// the rest).
    pub mismatch_heap_pool_rewritten: usize,
    pub mismatch_heap_other: usize,
    pub mismatch_other: usize,
}

/// Regions the memory census tells apart.
struct Regions {
    chunk_pool: Option<crate::census::PoolBounds>,
    texture_pool: (u64, u64),
    buffer_pool: (u64, u64),
    /// Page -> call ordinals of the memory records that wrote it.
    written: HashMap<u64, Vec<u32>>,
    /// Ordinals of memory records that wrote a texture-descriptor pool page.
    pool_writes: Vec<u32>,
}

impl Regions {
    fn new(cap: &Capture, ordinal: u32) -> Self {
        let m = cap.memory_at(ordinal);
        let pool = |g: psvi_title::DescriptorPoolGlobals| {
            let base = m.read_u64(psvi_title::guest(g.base_u64)).unwrap_or(0);
            let el = u64::from(m.read_u32(psvi_title::guest(g.element_u32)).unwrap_or(0));
            let n = u64::from(m.read_u32(psvi_title::guest(g.count_u32)).unwrap_or(0));
            (base, base + el * n)
        };
        let mut written: HashMap<u64, Vec<u32>> = HashMap::new();
        for i in 0..cap.num_calls() {
            if let Ok(pages) = crate::census::written_pages(cap, i..i + 1) {
                for p in pages {
                    written.entry(p).or_default().push(i);
                }
            }
        }
        let texture_pool = pool(psvi_title::TEXTURE_DESCRIPTOR_POOL);
        let mut pool_writes: Vec<u32> = written
            .iter()
            .filter(|(p, _)| **p + crate::census::PAGE > texture_pool.0 && **p < texture_pool.1)
            .flat_map(|(_, v)| v.iter().copied())
            .collect();
        pool_writes.sort_unstable();
        pool_writes.dedup();
        Self {
            chunk_pool: crate::census::PoolBounds::read(cap, ordinal),
            texture_pool,
            buffer_pool: pool(psvi_title::BUFFER_DESCRIPTOR_POOL),
            written,
            pool_writes,
        }
    }

    /// A memory record in (from, to] wrote the page of `a`.
    fn written_between(&self, a: u64, from: u32, to: u32) -> bool {
        self.written
            .get(&(a & !(crate::census::PAGE - 1)))
            .is_some_and(|v| v.iter().any(|&o| o > from && o <= to))
    }

    fn class(&self, a: u64, gpu_written: bool) -> &'static str {
        if gpu_written {
            "gpu-written (earlier op's shader writes)"
        } else if self.chunk_pool.is_some_and(|p| p.contains(a)) {
            "command-chunk pool"
        } else if a >= self.texture_pool.0 && a < self.texture_pool.1 {
            "texture-descriptor pool"
        } else if a >= self.buffer_pool.0 && a < self.buffer_pool.1 {
            "buffer-view pool"
        } else {
            "other CPU-written"
        }
    }
}

fn apply_cp(map: &GuestMap<'_>, w: &CpWrite) -> Option<(u64, u64)> {
    match w {
        CpWrite::Data { address, bytes } => {
            map.write(*address, bytes);
            Some((*address, bytes.len() as u64))
        }
        CpWrite::Fill { dst, value, bytes } => {
            let b: Vec<u8> = (0..*bytes as usize)
                .map(|i| value.to_le_bytes()[i % 4])
                .collect();
            map.write(*dst, &b);
            Some((*dst, u64::from(*bytes)))
        }
        CpWrite::Copy { dst, src, bytes } => {
            if *bytes <= 64 << 20 {
                let mut b = vec![0u8; *bytes as usize];
                if map.read(*src, &mut b) {
                    map.write(*dst, &b);
                    return Some((*dst, u64::from(*bytes)));
                }
            }
            None
        }
    }
}

/// Runs the scan, then resolves every draw/dispatch in publish order.
pub fn run(
    cap: &Capture,
    oracle: Option<&Oracle>,
    programs: &Programs,
    cfg: &RunConfig,
) -> Result<Report> {
    let mut rep = Report::default();
    // ---- 1. scan ----
    let t = Instant::now();
    let events =
        psvi_scan::capture::intake_events(cap).map_err(|e| Error::Capture(e.to_string()))?;
    let mut ops: Vec<ScanOp> = Vec::new();
    // Stream position (segment seq, op index) of every op (the CP overlay's order).
    let mut op_pos: Vec<(u32, u32)> = Vec::new();
    let mut ud: Vec<u32> = Vec::new();
    let opts = psvi_scan::capture::RunOptions {
        scan: psvi_scan::ScanConfig {
            hash_segments: false,
            self_containment: false,
            ..Default::default()
        },
        max_frames: cfg.max_frames,
        measure: false,
        replay_repeat: 1,
    };
    let mut segs: Vec<(usize, psvi_ir::SegmentOutput)> = Vec::new();
    psvi_scan::capture::run_capture(cap, &opts, |frame, out| {
        if cfg.live_cp {
            // The CP overlay reads each segment's write packets.
            let mut keep = out.clone();
            keep.user_data.clear();
            segs.push((ops.len(), keep));
        } else if !out.groups.is_empty() || !out.snapshots.is_empty() {
            let mut keep = out.clone();
            keep.ops.clear();
            keep.user_data.clear();
            keep.payload.clear();
            segs.push((ops.len(), keep));
        }
        let call = events
            .get(out.segment.event_seq as usize)
            .map_or(0, |e| e.origin);
        for (op, id) in out.ops.iter().zip(out.op_ids()) {
            let (snapshot, r) = match op {
                Op::Draw(d) => (d.snapshot, d.user_data),
                Op::Dispatch(d) => (d.snapshot, d.user_data),
                _ => continue,
            };
            op_pos.push((id.segment, id.op));
            let start = ud.len();
            let s = r.start as usize;
            ud.extend_from_slice(out.user_data.get(s..s + r.total() as usize).unwrap_or(&[]));
            ops.push(ScanOp {
                frame,
                queue: out.segment.queue,
                call,
                op: *op,
                snapshot,
                ud_start: start,
                ud: r,
            });
        }
    })
    .map_err(|e| Error::Capture(e.to_string()))?;
    rep.scan_time = t.elapsed();

    // ---- 2. memory pacing (capture replay model) ----
    let chain =
        chain::scan(cap, cap.num_calls(), None).map_err(|e| Error::Capture(e.to_string()))?;
    rep.chain_problems = chain.problems.clone();
    let mut by_addr = chain.by_address();
    let site_of: Vec<Option<usize>> = ops
        .iter()
        .map(|o| by_addr.get_mut(&o.packet()).and_then(|q| q.pop_front()))
        .collect();
    let waits = memory_waits(cap);
    let no_waits = Vec::new();

    // ---- 3. oracle matching (comparison only) ----
    let mut oracle_of: Vec<Option<usize>> = vec![None; ops.len()];
    if let Some(o) = oracle {
        let mut q: HashMap<u64, VecDeque<usize>> = HashMap::new();
        for (i, r) in o.ops.iter().enumerate() {
            q.entry(r.packet_addr).or_default().push_back(i);
        }
        for (i, op) in ops.iter().enumerate() {
            oracle_of[i] = q.get_mut(&op.packet()).and_then(|v| v.pop_front());
        }
        let matched: HashSet<usize> = oracle_of.iter().flatten().copied().collect();
        rep.oracle_unmatched_ops = (0..o.ops.len()).filter(|i| !matched.contains(i)).count();
        for (i, op) in o.ops.iter().enumerate() {
            if op.status == STATUS_EXECUTED && op.flags & 8 != 0 {
                let _ = i;
                rep.frames.entry(op.frame).or_default().oracle_ops += 1;
            }
        }
    }

    // ---- 4. resolve ----
    let t = Instant::now();
    let registry = Registry::from_capture(cap);
    rep.shaders_registered = registry.len();
    let ref_keys = if oracle.is_some() {
        store_graphics_keys(programs)
    } else {
        HashMap::new()
    };
    let regions = (cfg.memory_diff || cfg.why || cfg.late_check)
        .then(|| Regions::new(cap, ops.first().map_or(0, |o| o.call)));
    // Why-analysis: end of each frame (first call of the next frame's first op) and of the
    // capture; whether an earlier op of the frame stores through device addresses.
    let last_call = cap.num_calls().saturating_sub(1);
    let mut frame_end: HashMap<u32, u32> = HashMap::new();
    for o in &ops {
        let f = o.frame.unwrap_or(0);
        if f > 0 {
            frame_end.entry(f - 1).or_insert(o.call);
        }
    }
    let mut late_frame = crate::why::LatePages::new(last_call);
    let mut late_end = crate::why::LatePages::new(last_call);
    let mut why_scratch = if cfg.why {
        Some(WalkScratch::new()?)
    } else {
        None
    };
    let mut pt_writer = false;
    let mut why = crate::why::Why::default();
    let mut late_scratch = if cfg.late_check {
        Some(WalkScratch::new()?)
    } else {
        None
    };
    // Memory records after the capture's last guest call are the recorder's GPU write-back;
    // records up to it are CPU writes (late-memory check).
    let last_release = (0..cap.num_calls())
        .rev()
        .find(|&c| {
            cap.call(c).is_ok_and(|r| {
                matches!(
                    r.call(),
                    psvi_capture::Call::Submit { .. }
                        | psvi_capture::Call::ReleaseRewind { .. }
                        | psvi_capture::Call::SuspendPoint
                        | psvi_capture::Call::FrameEnd { .. }
                )
            })
        })
        .unwrap_or(0);
    let mut lc_frame = crate::why::LatePages::new(last_call);
    let mut lc_end = crate::why::LatePages::new(last_call);
    let mut stage = ResolveStage::new(programs, cfg.host)?;
    if let Some(w) = cfg.walk {
        stage.walk = w;
    }
    // Memory identity from the capture's mappings (`PSVI_NO_ALIASES=1`: guest addresses only).
    let aliases = std::sync::Arc::new(psvi_guestmap::alias_map(cap));
    if std::env::var_os("PSVI_NO_ALIASES").is_none() {
        stage.set_aliases(Some(aliases.clone()));
    }
    let mut alias_report =
        std::env::var_os("PSVI_ALIAS_REPORT").map(|p| (p, crate::aliasdep::AliasReport::default()));
    if cfg.gpu_pages_from_capture {
        // Records after the last release can only be the recorder's GPU write-back: the
        // pages the GPU modified (the stand-in for a GPU-side dirty-page record).
        let last_release = ops.iter().map(|o| o.call).max().unwrap_or(0);
        let pages = crate::census::written_pages(cap, last_release + 1..cap.num_calls())
            .map_err(|e| Error::Capture(e.to_string()))?;
        stage.gpu_pages = Some(pages.into_iter().collect());
    }
    stage.verify = oracle.is_some();
    if cfg.live_cp {
        stage.cp_overlay = true;
    }
    if !cfg.gpu_writes_pool
        && let Some(p) = crate::census::PoolBounds::read(cap, ops.first().map_or(0, |o| o.call))
    {
        stage.cpu_only.push(p.cpu_only());
        println!("command-chunk pool {:#x}+{:#x} is cpu_only (class A)", p.base, p.total);
    }
    if std::env::var_os("PSVI_DEP_LOG").is_some() {
        stage.write_log = Some(Vec::new());
    }
    // Timing passes resolve the timing frame's ops again: keep their snapshots.
    stage.keep_snapshots(cfg.timing_frame.is_some());
    stage.prewarm = cfg.prewarm.clone();
    for m in registry.maps.values() {
        stage.register_shader(*m);
    }
    let first_call = ops.first().map_or(0, |o| o.call);
    let mut map = GuestMap::new(cap, first_call)?;
    if cfg.prewarm.is_some() {
        stage.prewarm_registered(&MapReader(&map));
        if cfg.prewarm_head_start > 0.0 {
            std::thread::sleep(Duration::from_secs_f64(cfg.prewarm_head_start));
        }
    }
    let _ = psvi_shader::install_walker_fault_handler();
    let mut next_cp = 0usize;
    let mut cur_frame: Option<u32> = ops.first().and_then(|o| o.frame);
    let mut next_seg = 0usize;
    let mut done = 0usize;
    let mut heap_ns = 0u64;
    let ex = cfg.examples_per_class;
    // Diagnostic: per-op dump of the oracle record and our stages (`PSVI_DUMP_OPS=ord,ord`).
    let dump_ops: HashSet<u64> = std::env::var("PSVI_DUMP_OPS")
        .ok()
        .map(|v| v.split(',').filter_map(|x| x.trim().parse().ok()).collect())
        .unwrap_or_default();
    let find_dispatch: Option<[u32; 3]> = std::env::var("PSVI_FIND_DISPATCH").ok().and_then(|v| {
        let p: Vec<u32> = v.split(',').filter_map(|x| x.trim().parse().ok()).collect();
        (p.len() == 3).then(|| [p[0], p[1], p[2]])
    });
    // Diagnostic: per compared op "ordinal gpu_dependent exact" (`PSVI_FLAG_LIST=<file>`).
    let mut flag_list = std::env::var_os("PSVI_FLAG_LIST")
        .and_then(|p| std::fs::File::create(p).ok())
        .map(std::io::BufWriter::new);
    // Diagnostic: pages whose CPU memory records are reported (`PSVI_TRACE_PAGES=hex,hex`).
    let trace_pages: HashSet<u64> = std::env::var("PSVI_TRACE_PAGES")
        .ok()
        .map(|v| {
            v.split(',')
                .filter_map(|x| u64::from_str_radix(x.trim().trim_start_matches("0x"), 16).ok())
                .map(|p| p & !0xfff)
                .collect()
        })
        .unwrap_or_default();
    let mut red = Redundancy::default();
    for (i, op) in ops.iter().enumerate() {
        if cfg.max_ops != 0 && done >= cfg.max_ops {
            break;
        }
        while next_seg < segs.len() && segs[next_seg].0 <= i {
            stage.add_segment(&segs[next_seg].1);
            next_seg += 1;
        }
        // Frame boundary: the GPU thread's suspend point ages the heap tables.
        if op.frame != cur_frame {
            let steps = op
                .frame
                .unwrap_or(0)
                .saturating_sub(cur_frame.unwrap_or(0))
                .max(1);
            for _ in 0..steps {
                stage.suspend_point();
            }
            cur_frame = op.frame;
            pt_writer = false;
        }
        let frame = op.frame.unwrap_or(0);
        let orec = oracle_of[i].and_then(|k| oracle.map(|o| &o.ops[k]));
        let unstable = orec.is_some_and(|r| cfg.unstable.contains(&r.ordinal));
        let fs_frame = orec.map_or(frame, |r| r.frame);
        if orec.is_some_and(|r| r.frame != frame) {
            rep.frame_offset_mismatches += 1;
        }
        let oracle_executed = orec.is_some_and(|r| r.status == STATUS_EXECUTED && r.flags & 8 != 0);
        // Memory as of the op (capture replay pacing).
        let site = site_of[i].map(|s| &chain.sites[s]);
        let late_memory = cfg.late_memory && !cfg.memory_diff;
        let paced = |s: &chain::OpSite| {
            let q = if s.queue == 0 {
                0
            } else {
                s.queue.saturating_sub(0x20) + 1
            };
            late_ordinal(
                cap,
                waits.get(&q).unwrap_or(&no_waits),
                s.call,
                s.packets_before + cfg.late_slack,
            )
        };
        let want = match site {
            Some(s) if late_memory => paced(s),
            Some(s) => s.call,
            None => op.call,
        };
        if want > map.ordinal() {
            let mut pages = map.advance(want)?;
            if let Some(wb) = &stage.gpu_pages {
                // The recorder's GPU write-back is GPU data, not a CPU write.
                let (gpu, cpu): (Vec<u64>, Vec<u64>) =
                    pages.iter().partition(|p| wb.contains(&(*p & !0xfff)));
                stage.memory_replaced(&gpu);
                pages = cpu;
            }
            for p in pages
                .iter()
                .filter(|p| trace_pages.contains(&(*p & !0xfff)))
            {
                eprintln!("TRACE page {p:#x}: CPU memory record before op {i} (call {want})");
            }
            stage.cpu_wrote(&pages);
        }
        if cfg.cp_writes
            && let Some(si) = site_of[i]
        {
            while next_cp < chain.cp_writes.len() && chain.cp_writes[next_cp].before_site <= si {
                let w = &chain.cp_writes[next_cp].write;
                // Data source before the write lands (a copy reads its source first).
                let data = match w {
                    CpWrite::Data { .. } | CpWrite::Fill { .. } => crate::stage::CpData::Known,
                    CpWrite::Copy { src, .. } => crate::stage::CpData::Copy { src: *src },
                };
                if cfg.live_cp {
                    if let CpWrite::Copy { dst, bytes, .. } = w {
                        stage.cp_wrote(*dst, u64::from(*bytes));
                    }
                    next_cp += 1;
                    continue;
                }
                match apply_cp(&map, w) {
                    Some((a, n)) if !cfg.cp_writes_gpu => {
                        stage.cp_wrote_applied(a, n, data);
                    }
                    Some((a, n)) => {
                        stage.cp_wrote(a, n);
                    }
                    None => {
                        // Not applied (copy too large / source unreadable): unknown bytes.
                        if let CpWrite::Copy { dst, bytes, .. } = w {
                            stage.cp_wrote(*dst, u64::from(*bytes));
                        }
                    }
                }
                next_cp += 1;
            }
        }
        let fstats = rep.frames.entry(fs_frame).or_default();
        fstats.scan_ops += 1;
        let reader = MapReader(&map);
        let load = |a| map.guard_load(a);
        let inp = OpInput {
            index: i as u32,
            queue: op.queue,
            op: &op.op,
            snapshot: op.snapshot,
            user_data: &ud[op.ud_start..op.ud_start + op.ud.total() as usize],
            counts: op.ud.counts,
        };
        let unknown_before = stage.counters.zero_work_unknown;
        let out = WalkerGuard::scoped(map.guard_counts(), &load, || {
            stage.resolve_op_at(&reader, &inp, op_pos.get(i).copied())
        })?;
        if stage.counters.zero_work_unknown > unknown_before {
            fstats.zero_unknown_exec += 1;
            fstats.zero_unknown_oracle_exec += usize::from(oracle_executed);
        }

        heap_ns += out.heap_ns;
        let Some(rop) = &out.op else {
            fstats.skipped_zero_work += 1;
            if oracle_executed {
                fstats.zero_skip_oracle_exec += 1;
            } else {
                fstats.zero_skip_agree += 1;
            }
            if oracle_executed {
                fstats.note(
                    "skipped_but_oracle_executed",
                    unstable,
                    || {
                        let args = match op.op {
                            Op::Dispatch(d) => match d.kind {
                                psvi_ir::DispatchKind::Indirect { base, offset } => {
                                    base.wrapping_add(u64::from(offset))
                                }
                                psvi_ir::DispatchKind::IndirectAddress { address } => address,
                                _ => 0,
                            },
                            _ => 0,
                        };
                        let mut ours = [0u32; 3];
                        map.read_dwords(args, &mut ours);
                        let mut end = [0u32; 3];
                        let _ = cap.memory_at(last_call).read_dwords(args, &mut end);
                        format!(
                            "op {i} packet {:#x} args {args:#x}: ours {ours:?} capture-end {end:?} gpu-written {} | oracle ordinal {} args {:#x} params {:?}",
                            op.packet(),
                            stage.dirty.overlaps(args, 12),
                            orec.map_or(0, |r| r.ordinal),
                            orec.map_or(0, |r| r.indirect_args_addr),
                            orec.map(|r| r.params)
                        )
                    },
                    ex,
                );
            }
            continue;
        };
        done += 1;
        fstats.resolved_ops += 1;
        if let (Some((_, r)), Some(seg)) = (&mut alias_report, &out.segment) {
            r.op(
                &aliases,
                seg,
                i as u32,
                orec.map_or(u64::MAX, |o| o.ordinal),
                fs_frame,
            );
        }
        if let Some(e) = &out.derive_error {
            if oracle_executed {
                fstats.ops_compared += 1;
                fstats.note(
                    "derive_failed",
                    unstable,
                    || format!("op {i} packet {:#x}: {e:?}", op.packet()),
                    ex,
                );
            }
            continue;
        }
        let keep_job = cfg.timing_frame == Some(frame);
        if keep_job {
            rep.timing_ops += 1;
            rep.access_count += rop.accesses.len();
            rep.upload_count += rop.uploads.len();
        }
        let mut op_exact = true;
        let mut compared = false;
        let mut mismatch_slots: Vec<u8> = Vec::new();
        let op_reasons: Vec<psvi_ir::SafeReason> = out
            .segment
            .as_ref()
            .and_then(|s| s.ops.first().map(|o| o.reasons.get(&s.reasons).to_vec()))
            .unwrap_or_default();
        let gpu_dep = out.segment.as_ref().is_some_and(|s| {
            s.ops.first().is_some_and(|o| match o.kind {
                psvi_ir::resolved::ResolvedKind::Draw(w)
                | psvi_ir::resolved::ResolvedKind::Dispatch(w) => w.gpu_dependent,
                _ => false,
            })
        });
        let self_check = op_reasons.contains(&psvi_ir::SafeReason::SelfCheckFailed);
        if let (Some(r), true) = (orec, oracle_executed) {
            for (slot_i, slot) in r.slots.iter().enumerate() {
                if slot.present()
                    && !out
                        .stages
                        .iter()
                        .any(|s| usize::from(s.desc.slot) == slot_i)
                {
                    op_exact = false;
                    compared = true;
                    fstats.stages_compared += 1;
                    fstats.note(
                        "stage_missing",
                        unstable,
                        || format!("op {} slot {slot_i} stage {}", r.ordinal, slot.stage_type),
                        ex,
                    );
                }
            }
        }
        for st in &out.stages {
            let sd = &st.desc;
            if st.live_call {
                fstats.live_call_links += 1;
            }
            if keep_job && let (Some(plan), Some(Ok(_))) = (&st.plan, &st.walk) {
                rep.jobs.push(Job {
                    op: i,
                    plan: plan.clone(),
                    user_data: sd.user_data.clone(),
                    shader_base: sd.code_addr,
                    workgroup_counts: sd.workgroup_counts,
                    indirect_args_address: sd.indirect_args,
                    heap: st.heap.clone(),
                });
            }
            let Some((slot, ord)) = orec
                .filter(|_| oracle_executed)
                .map(|r| (&r.slots[usize::from(sd.slot)], r.ordinal))
            else {
                continue;
            };
            compared = true;
            fstats.stages_compared += 1;
            let mut diffs: Vec<Diff> = Vec::new();
            if !slot.present() {
                diffs.push(Diff {
                    class: "stage_extra",
                    detail: format!("op {ord} slot {} stage {}", sd.slot, sd.stage),
                });
            } else {
                let osnap = oracle.and_then(|o| o.snaps.get(&(ord, u32::from(sd.slot))));
                if slot.program_key_hash == st.key_hash {
                    fstats.keys_exact += 1;
                } else {
                    let theirs = programs.get_key(slot.program_key_hash);
                    let direct = theirs.is_some_and(|t| mesh_drawn_direct(&st.key, t));
                    diffs.push(Diff {
                        // A class of its own: the cause is how the capture was recorded.
                        class: if direct {
                            "program_key_mesh_drawn_direct"
                        } else {
                            "program_key"
                        },
                        detail: key_diff(&st.key, theirs, slot.code_hash, slot.user_data_count)
                            + if direct { MESH_DIRECT_REASON } else { "" },
                    });
                }
                if let Some(sn) = osnap {
                    if sn.user_data == sd.user_data {
                        fstats.user_data_exact += 1;
                    } else {
                        diffs.push(Diff {
                            class: "user_data",
                            detail: format!(
                                "len ours {} oracle {}",
                                sd.user_data.len(),
                                sn.user_data.len()
                            ),
                        });
                    }
                }
                match &st.walk {
                    None => diffs.push(Diff {
                        class: "no_program",
                        detail: format!(
                            "stage {} code {:016x} key {:016x}",
                            sd.stage, sd.code_hash, st.key_hash
                        ),
                    }),
                    Some(Err(e)) => diffs.push(Diff {
                        class: "walk_failed",
                        detail: e.clone(),
                    }),
                    Some(Ok(r)) => match osnap {
                        Some(sn) => {
                            for mut d in compare(r, sn, slot.module_id) {
                                if d.class == "module_not_compiled" || d.class == "module_id" {
                                    d.detail.push_str(&format!(" window {:?}", sd.push_window));
                                }
                                diffs.push(d);
                            }
                        }
                        None => diffs.push(Diff {
                            class: "no_oracle_snapshot",
                            detail: String::new(),
                        }),
                    },
                }
                if !diffs.is_empty()
                    && let (Some(Ok(r)), Some(alt)) = (&st.walk, cfg.alt.get(&ord))
                {
                    let (snap_hash, spec_hash) = alt[usize::from(sd.slot)];
                    if xxhash_rust::xxh3::xxh3_64(&r.core) == snap_hash
                        && xxhash_rust::xxh3::xxh3_64(&r.specialization_oracle) == spec_hash
                    {
                        let classes: Vec<&str> = diffs.iter().map(|d| d.class).collect();
                        diffs = vec![Diff {
                            class: "oracle_unstable_matches_other_run",
                            detail: format!("main oracle differs in {classes:?}"),
                        }];
                    }
                }
            }
            if !diffs.is_empty() {
                mismatch_slots.push(sd.slot);
            }
            if let (Some(ws), Some(rg), Some(Ok(r)), Some(plan), Some(o)) =
                (why_scratch.as_mut(), &regions, &st.walk, &st.plan, oracle)
                && !diffs.is_empty()
                && let Some(sn) = o.snaps.get(&(ord, u32::from(sd.slot)))
            {
                let module = diffs.iter().any(|d| d.class == "module_id");
                let kind = match sd.stage {
                    crate::derive::stage::MESH => "mesh",
                    crate::derive::stage::VERTEX => "vertex",
                    crate::derive::stage::PIXEL => "pixel",
                    _ => "compute",
                };
                let m = crate::why::MemCtx {
                    cap,
                    at: map.ordinal(),
                    dirty: &stage.dirty,
                    pt_writer,
                    texture_pool: rg.texture_pool,
                    buffer_pool: rg.buffer_pool,
                    chunk_pool: rg.chunk_pool,
                    written: &rg.written,
                };
                let case = crate::why::StageCase {
                    plan,
                    key: &st.key,
                    user_data: &sd.user_data,
                    shader_base: sd.code_addr,
                    workgroup_counts: sd.workgroup_counts,
                    indirect_args: sd.indirect_args,
                    heap: &st.heap,
                    ours: r,
                    snap: sn,
                    oracle_module: slot.module_id,
                };
                late_frame.set(*frame_end.get(&frame).unwrap_or(&last_call));
                let (cause, detail, delay) = crate::why::classify(
                    ws,
                    &map,
                    &mut [&mut late_frame, &mut late_end],
                    &m,
                    &case,
                );
                let classes: Vec<&str> = diffs.iter().map(|d| d.class).collect();
                let first = diffs
                    .iter()
                    .find(|d| d.class == "specialization")
                    .or(diffs.first())
                    .map(|d| d.detail.clone())
                    .unwrap_or_default();
                why.note(
                    kind,
                    &cause,
                    module,
                    format!(
                        "op {ord} f{frame} code {:016x} {classes:?} {first} | {detail}",
                        sd.code_hash
                    ),
                    ex,
                );
                if let Some(d) = delay {
                    let e = why.delay.entry(cause).or_default();
                    e.0 += d;
                    e.1 = e.1.max(d);
                    e.2 += 1;
                }
            }
            finish_stage(fstats, &diffs, unstable, !st.heap.is_empty(), ex, ord, sd);
            op_exact &= diffs.is_empty();
            if slot.present()
                && let Some(Ok(r)) = &st.walk
            {
                let k = match sd.stage {
                    crate::derive::stage::MESH => 0,
                    crate::derive::stage::VERTEX => 1,
                    crate::derive::stage::PIXEL => 2,
                    _ => 3,
                };
                fstats.modules[k].0 += 1;
                if r.module_id == Some(slot.module_id) {
                    fstats.modules[k].1 += 1;
                } else if gpu_dep {
                    fstats.module_flagged_gpu += 1;
                } else if self_check {
                    fstats.module_flagged_check += 1;
                } else {
                    fstats.module_unflagged += 1;
                    fstats.note(
                        "module_mismatch_unflagged",
                        unstable,
                        || format!("op {ord} slot {} stage {}", sd.slot, sd.stage),
                        ex,
                    );
                }
                for b in 0..7 {
                    if st.checks & (1 << b) != 0 {
                        fstats.check_fail[b] += 1;
                        if diffs.is_empty() {
                            fstats.check_fail_exact[b] += 1;
                        }
                    }
                }
            }
        }
        red.op(frame, &out);
        if let (Some(ls), Some(rg), Some(r), Some(o)) =
            (late_scratch.as_mut(), &regions, orec, oracle)
        {
            fstats.late_ops += 1;
            if gpu_dep {
                fstats.late_flagged += 1;
            } else {
                // (Never earlier than the op's own memory point: the pacing can run past the
                // frame's last call, and older memory is not "late".)
                lc_frame.set((*frame_end.get(&frame).unwrap_or(&last_call)).max(map.ordinal()));
                // Later CP writes with data in the stream (after this op's site).
                let here = site_of[i].unwrap_or(usize::MAX);
                let cp_later = |a: u64| {
                    !cfg.cp_writes_gpu
                        && chain.cp_writes.iter().any(|e| {
                            e.before_site > here
                                && match &e.write {
                                    CpWrite::Data { address, bytes } => {
                                        a >= *address && a < address + bytes.len() as u64
                                    }
                                    CpWrite::Fill { dst, bytes, .. } => {
                                        a >= *dst && a < dst + u64::from(*bytes)
                                    }
                                    CpWrite::Copy { dst, bytes, .. } => {
                                        a >= *dst && a < dst + u64::from(*bytes)
                                    }
                                }
                        })
                };
                let (mut gpu, mut cpu) = (false, false);
                for st in &out.stages {
                    let (Some(plan), Some(Ok(w))) = (&st.plan, &st.walk) else {
                        continue;
                    };
                    let Some(sn) = o.snaps.get(&(r.ordinal, u32::from(st.desc.slot))) else {
                        continue;
                    };
                    let case = crate::why::StageCase {
                        plan,
                        key: &st.key,
                        user_data: &st.desc.user_data,
                        shader_base: st.desc.code_addr,
                        workgroup_counts: st.desc.workgroup_counts,
                        indirect_args: st.desc.indirect_args,
                        heap: &st.heap,
                        ours: w,
                        snap: sn,
                        oracle_module: 0,
                    };
                    for late in [&mut lc_frame, &mut lc_end] {
                        let c = crate::why::late_check(
                            ls,
                            &map,
                            late,
                            cap,
                            map.ordinal(),
                            last_release,
                            &rg.written,
                            &cp_later,
                            &case,
                        );
                        if c.differs {
                            fstats.late_cp_explained +=
                                usize::from(c.cp_late > 0 && c.cpu_late + c.cp_late >= c.changed);
                            if c.cpu_late + c.cp_late < c.changed {
                                gpu = true;
                                if fstats.late_examples.len() < ex {
                                    fstats.late_examples.push(format!(
                                        "op {} slot {} code {:016x}: {} changed dwords ({} late CPU) at call {}",
                                        r.ordinal, st.desc.slot, st.desc.code_hash, c.changed, c.cpu_late, late.at
                                    ));
                                }
                            } else {
                                cpu = true;
                            }
                        }
                    }
                }
                fstats.late_unflagged_differ += usize::from(gpu);
                // A late difference on an op whose release walk equals the oracle is no missed
                // dependence (e.g. a descriptor ring the command processor rewrites later).
                fstats.late_unflagged_differ_inexact += usize::from(gpu && !op_exact);
                fstats.late_unflagged_differ_cpu += usize::from(cpu && !gpu);
            }
        }
        // Diagnostic: direct dispatches with these group counts (`PSVI_FIND_DISPATCH=x,y,z`):
        // our keys and module ids against the oracle record.
        if let (Some(g), Op::Dispatch(d)) = (&find_dispatch, &op.op)
            && let psvi_ir::DispatchKind::Direct { x, y, z } = d.kind
            && [x, y, z] == *g
        {
            eprintln!(
                "FIND op {i} pos {:?} oracle {:?} frame {frame} initiator {:#x}: ours {:?}; oracle {:?}",
                op_pos.get(i),
                orec.map(|r| r.ordinal),
                d.initiator,
                out.stages
                    .iter()
                    .map(|st| format!(
                        "key {:016x} module {:x?}",
                        st.key_hash,
                        st.walk
                            .as_ref()
                            .and_then(|w| w.as_ref().ok())
                            .and_then(|w| w.module_id)
                    ))
                    .collect::<Vec<_>>(),
                orec.map(|r| format!(
                    "key {:016x} module {:016x}",
                    r.slots[0].program_key_hash, r.slots[0].module_id
                ))
            );
        }
        if let Some(f) = &out.fill {
            fstats.fill_detected[usize::from(f.kind == crate::fill::FillKind::Image)] += 1;
        }
        if let Some(r) = orec {
            let consumed = r.status == crate::oracle::STATUS_CONSUMED;
            fstats.fill_consumed += usize::from(consumed);
            match (consumed, &out.fill) {
                (true, Some(_)) => fstats.fill_agree += 1,
                (false, Some(f)) => {
                    fstats.fill_extra += 1;
                    if fstats.fill_examples.len() < ex {
                        fstats.fill_examples.push(format!(
                            "op {} detected {:?} {:#x}+{:#x}, oracle status {}",
                            r.ordinal, f.kind, f.base, f.bytes, r.status
                        ));
                    }
                }
                (true, None) if matches!(op.op, Op::Dispatch(_)) => {
                    fstats.fill_missed += 1;
                    if fstats.fill_examples.len() < 2 * ex {
                        fstats.fill_examples.push(format!(
                            "op {} consumed by the reference, not detected",
                            r.ordinal
                        ));
                    }
                }
                _ => {}
            }
        }
        if let Some(r) = orec
            && dump_ops.contains(&r.ordinal)
        {
            dump_op(
                r,
                oracle,
                &out,
                &stage.dirty,
                i,
                map.ordinal(),
                op.call,
                gpu_dep,
                programs,
            );
            let args = match op.op {
                Op::Dispatch(d) => match d.kind {
                    psvi_ir::DispatchKind::Indirect { base, offset } => {
                        base.wrapping_add(u64::from(offset))
                    }
                    psvi_ir::DispatchKind::IndirectAddress { address } => address,
                    _ => 0,
                },
                _ => 0,
            };
            for st in &out.stages {
                let Some(Ok(w)) = &st.walk else { continue };
                for &a in &w.load_addrs {
                    let a = a & !3;
                    let (mut x, mut y, mut f) = ([0u32; 1], [0u32; 1], [0u32; 1]);
                    map.read_dwords(a, &mut x);
                    let _ = cap.memory_at(last_call).read_dwords(a, &mut y);
                    let fe = *frame_end.get(&frame).unwrap_or(&last_call);
                    let _ = cap.memory_at(fe).read_dwords(a, &mut f);
                    if x != y || x != f {
                        let writer = stage
                            .write_log
                            .as_ref()
                            .and_then(|l| l.iter().rev().find(|r| r.0 < a + 4 && r.1 > a).copied());
                        eprintln!(
                            "  slot {} load {a:#x}: now {:#x} frame end {:#x} capture end {:#x} GPU-written {} newest writer {writer:x?}",
                            st.desc.slot,
                            x[0],
                            f[0],
                            y[0],
                            stage.dirty.overlaps(a, 4)
                        );
                    }
                }
            }
            if args != 0 {
                let mut ours = [0u32; 3];
                map.read_dwords(args, &mut ours);
                let mut rel = [0u32; 3];
                let _ = cap.memory_at(op.call).read_dwords(args, &mut rel);
                let mut end = [0u32; 3];
                let _ = cap.memory_at(last_call).read_dwords(args, &mut end);
                let writer = stage.write_log.as_ref().and_then(|l| {
                    l.iter()
                        .rev()
                        .find(|x| x.0 < args + 12 && x.1 > args)
                        .copied()
                });
                let first_rec = (0..cap.num_calls()).find(|&c| {
                    let mut v = [0u32; 3];
                    cap.memory_at(c).read_dwords(args, &mut v).is_ok() && v == ours
                });
                eprintln!(
                    "  indirect args {args:#x}: now {ours:?} at release {rel:?} capture end {end:?} GPU-written {} newest writer {writer:x?} oracle params {:?}; first call whose memory holds these values {first_rec:?}",
                    stage.dirty.overlaps(args, 12),
                    r.params
                );
            }
        }
        if let (Some(rg), Some(s)) = (&regions, site) {
            let late = paced(s);
            let md = &mut rep.memdiff;
            for st in &out.stages {
                let Some(Ok(w)) = &st.walk else { continue };
                md.stages += 1;
                let mismatch = mismatch_slots.contains(&st.desc.slot);
                md.stages_mismatch += usize::from(mismatch);
                let mut seen: Vec<&'static str> = Vec::new();
                for &a in &w.load_addrs {
                    if late <= want || !rg.written_between(a, want, late) {
                        continue;
                    }
                    let (mut x, mut y) = ([0u8; 4], [0u8; 4]);
                    let ok_x = map.read(a, &mut x);
                    let ok_y = cap.memory_at(late).read(a, &mut y).is_ok();
                    if !ok_x || !ok_y || x == y {
                        continue;
                    }
                    let class = rg.class(a, stage.dirty.overlaps(a, 4));
                    let e = md.by_region.entry(class).or_default();
                    e.0 += 1;
                    md.pages.entry(class).or_default().insert(a & !0xfff);
                    if !seen.contains(&class) {
                        seen.push(class);
                        e.1 += 1;
                        e.2 += usize::from(mismatch);
                    }
                }
                if !seen.is_empty() {
                    md.stages_with_diff += 1;
                    md.stages_mismatch_with_diff += usize::from(mismatch);
                } else if mismatch {
                    if st.heap.is_empty() {
                        md.mismatch_other += 1;
                    } else if rg.pool_writes.iter().any(|&o| o > want && o <= late) {
                        md.mismatch_heap_pool_rewritten += 1;
                    } else {
                        md.mismatch_heap_other += 1;
                    }
                }
            }
        }
        if let (Some(r), true, Op::Draw(_)) = (orec, oracle_executed, &op.op)
            && r.pipeline_key_hash != 0
            && !unstable
        {
            key_check(&mut fstats.keys, r, &out, &ref_keys, ex);
        }
        if compared {
            fstats.ops_compared += 1;
            if op_exact {
                fstats.ops_exact += 1;
            }
            for b in 0..7 {
                if out.checks & (1 << b) != 0 {
                    fstats.op_check_fail[b] += 1;
                    fstats.op_check_fail_exact[b] += usize::from(op_exact);
                }
            }
            if gpu_dep {
                fstats.gpu_dependent_ops += 1;
                fstats.gpu_dependent_exact += usize::from(op_exact);
            }
            if let (Some(f), Some(r)) = (flag_list.as_mut(), orec) {
                use std::io::Write;
                let _ = writeln!(
                    f,
                    "{} {} {}",
                    r.ordinal,
                    u8::from(gpu_dep),
                    u8::from(op_exact)
                );
            }
        }
        if let Some(seg) = &out.segment {
            pt_writer |= seg
                .accesses
                .iter()
                .any(|a| a.write && a.usage == psvi_ir::resolved::AccessUsage::PageTable);
        }
    }
    rep.resolve_time = t.elapsed();
    red.report();
    if let Some((path, r)) = &alias_report {
        let st = aliases.stats();
        let head = format!(
            "alias map: generation {} {:?}\nops touching aliased memory: {}; cross-address dependencies: {} uses, {} distinct (frame, reader, writer) pairs\n",
            aliases.generation(),
            st,
            r.ops_in_aliased,
            r.hits,
            r.pairs()
        );
        let head = head + &r.liveness();
        eprint!("{head}");
        let _ = std::fs::write(path, head + &r.lines);
    }
    if let Some(log) = &stage.write_log {
        dep_report(&stage.dep_log, log, &ops);
        let pool = crate::census::PoolBounds::read(cap, ops.first().map_or(0, |o| o.call));
        let rg = Regions::new(cap, ops.first().map_or(0, |o| o.call));
        let mut cls: BTreeMap<&str, (usize, HashSet<u32>)> = BTreeMap::new();
        for &(o, a, _) in &stage.dep_log {
            let c = if pool.is_some_and(|p| p.contains(a)) {
                "chunk pool"
            } else if a >= rg.texture_pool.0 && a < rg.texture_pool.1 {
                "texture pool"
            } else if a >= rg.buffer_pool.0 && a < rg.buffer_pool.1 {
                "buffer pool"
            } else {
                "other"
            };
            let e = cls.entry(c).or_default();
            e.0 += 1;
            e.1.insert(o);
        }
        eprintln!(
            "  chunk pool {pool:x?} texture pool {:x?} buffer pool {:x?}",
            rg.texture_pool, rg.buffer_pool
        );
        for (c, (n, s)) in &cls {
            eprintln!("  dependent dwords in {c}: {n} in {} ops", s.len());
        }
    }
    rep.why = why;
    rep.snapshots_held = stage.snapshot_counts();
    // Whole-stage timing: the timing frame's ops again, memory resident (populated by the
    // parity pass), no verification bytes, single thread.
    if let Some(tf) = cfg.timing_frame
        && cfg.stage_repeats > 0
    {
        stage.verify = false;
        stage.direct_reads = cfg.direct_stage_timing;
        let idx: Vec<usize> = (0..ops.len())
            .filter(|&i| ops[i].frame.unwrap_or(0) == tf)
            .collect();
        let reader = MapReader(&map);
        let mut best = Duration::MAX;
        let a0 = 0u64;
        let mut acq = 0u64;
        let load = |a| map.guard_load(a);
        let pass = |stage: &mut ResolveStage<'_>| -> (Duration, u64) {
            let a = 0u64;
            let t = Instant::now();
            for &i in &idx {
                let op = &ops[i];
                let inp = OpInput {
                    index: i as u32,
                    queue: op.queue,
                    op: &op.op,
                    snapshot: op.snapshot,
                    user_data: &ud[op.ud_start..op.ud_start + op.ud.total() as usize],
                    counts: op.ud.counts,
                };
                let _ = stage.resolve_op(&reader, &inp);
            }
            (t.elapsed(), a)
        };
        perf_ctl("enable");
        for _ in 0..cfg.stage_repeats {
            let (e, ac) = if cfg.direct_stage_timing {
                pass(&mut stage)
            } else {
                WalkerGuard::scoped(map.guard_counts(), &load, || pass(&mut stage))?
            };
            if e < best {
                best = e;
                acq = ac;
            }
        }
        perf_ctl("disable");
        let _ = a0;
        println!(
            "STAGE TIMING frame {tf}: {} ops, best of {}: {:.2} ms = {:.2} us/op single thread (image-heap acquire {:.2} ms of it)",
            idx.len(),
            cfg.stage_repeats,
            best.as_secs_f64() * 1e3,
            best.as_secs_f64() * 1e6 / idx.len().max(1) as f64,
            acq as f64 / 1e6
        );
    }
    if let Some(tf) = cfg.timing_frame
        && !cfg.scale_threads.is_empty()
    {
        rep.scale_identical = Some(scale(&mut stage, &ops, &ud, tf, &map, cfg)?);
    }
    rep.heap_time = Duration::from_nanos(heap_ns);
    rep.heap = stage.heap.lock().unwrap().counters;
    rep.counters = stage.counters;
    if stage.walk != crate::rwalk::WalkMode::C {
        let c = &stage.counters;
        println!(
            "WALKER {:?}: stages walked by Rust {}, left to C (uncovered/too deep) {}, verify compared {} differing {}",
            stage.walk, c.rust_walks, c.rust_fallback, c.verify_compared, c.verify_diffs
        );
    }
    {
        let c = &stage.counters;
        let l = programs.live().stats();
        println!(
            "CP OVERLAY: {} entries collected, now {:?} (settled, pending)\nVARIANT stages (variant table): {}\nCP WRITES with CPU-known data (not GPU-written): {}{}\nLIVE TRANSLATION: stages no program {}, translated-live stages {} (module not emitted {}), known programs under a new specialization {} (stored module by formula {}); live keys {}: translated {}, call programs {}, failed {} ({:.1} ms); modules emitted {} (failed {}, id != key formula {}, by serial walks {}; {:.1} ms)",
            c.cp_overlay_entries,
            stage.cp_overlay_len(),
            c.variant_stages,
            c.cp_known,
            if cfg.cp_writes_gpu {
                " (--cp-writes-gpu: all counted GPU-written)"
            } else {
                ""
            },
            c.no_program,
            c.live_programs,
            c.live_emit_failed,
            c.live_new_spec,
            l.store_probes,
            l.programs,
            l.translated,
            l.call_programs,
            l.failed,
            l.translate_ns as f64 / 1e6,
            l.emitted,
            l.emit_failed,
            l.id_formula_mismatch,
            l.serial_emits,
            l.emit_ns as f64 / 1e6
        );
        if let Some(p) = &cfg.prewarm {
            let s = p.stats();
            let (fg, wait) = programs.foreground();
            println!(
                "PREWARM: queued {}, prewarmed {}, lowered {}, skipped {}, still queued {}; foreground first sights {}, foreground wait {:.1} ms",
                s.queued,
                s.prewarmed,
                s.lowered,
                s.skipped,
                p.pending(),
                fg,
                wait
            );
        }
        println!(
            "WALK CACHE: stage hits {}, C plans loaded for a fallback {}, first sights served {}",
            c.cache_hits,
            c.cache_plan_loads,
            programs.walk_cache_stats().1
        );
        let fs = programs.first_sight();
        println!(
            "FIRST SIGHT: store plan loads {} ({:.1} ms, max {:.1} ms), recipe translations {} ({:.1} ms, max {:.1} ms), Rust lowerings {} ({:.1} ms, max {:.1} ms), walk-cache reads {} ({:.1} ms, max {:.1} ms; cache entries {})",
            fs[0].0,
            fs[0].1 as f64 / 1e6,
            fs[0].2 as f64 / 1e6,
            fs[1].0,
            fs[1].1 as f64 / 1e6,
            fs[1].2 as f64 / 1e6,
            fs[2].0,
            fs[2].1 as f64 / 1e6,
            fs[2].2 as f64 / 1e6,
            fs[3].0,
            fs[3].1 as f64 / 1e6,
            fs[3].2 as f64 / 1e6,
            programs.walk_cache_stats().0
        );
        for (h, e) in programs.live().failures().iter().take(8) {
            println!("    live key {h:016x} failed: {e}");
        }
        let keys = programs.live().keys();
        if !keys.is_empty() {
            println!(
                "    live keys: {}",
                keys.iter()
                    .map(|(h, f, k)| format!("{h:016x}/{f}:{k}"))
                    .collect::<Vec<_>>()
                    .join(" ")
            );
        }
    }
    rep.map_populated_bytes = map.populated_bytes();
    if !cfg.timing_threads.is_empty() && !rep.jobs.is_empty() {
        timing(&rep.jobs, rep.timing_ops, &map, cfg)?;
    }
    Ok(rep)
}

fn finish_stage(
    fs: &mut FrameStats,
    diffs: &[Diff],
    unstable: bool,
    heap: bool,
    ex: usize,
    ord: u64,
    sd: &StageDesc,
) {
    if heap {
        fs.heap_stages += 1;
    }
    if diffs.is_empty() {
        fs.stages_exact += 1;
        if heap {
            fs.heap_exact += 1;
        }
        return;
    }
    let mut seen = HashSet::new();
    for d in diffs {
        if seen.insert(d.class) {
            fs.note(
                d.class,
                unstable,
                || {
                    format!(
                        "op {ord} slot {} stage {} code {:016x}: {}",
                        sd.slot, sd.stage, sd.code_hash, d.detail
                    )
                },
                ex,
            );
        }
    }
}

/// Vertex/mesh key static word 9: indirect vertex (bit 0), instance (bit 8), draw (bit 16) and
/// indirect-buffer (bit 17) flags (`derive::vertex_key`).
const KEY_WORD_INDIRECT: usize = 9;
const KEY_INDIRECT_DRAW_BITS: u32 = (1 << 16) | (1 << 17);

const MESH_DIRECT_REASON: &str = " -- the reference drew this indirect draw direct (no \
     indirect-draw/indirect-buffer bits in key word 9): the capture was most likely recorded \
     with KYTY_MESH_INDIRECT_GPU=0, which neither header records; re-record without it \
     (README: Recording a capture)";

/// True when the keys differ only in the indirect-draw bits of word 9, ours having them and the
/// reference not: the emulator read the indirect arguments on the CPU and drew direct
/// (`KYTY_MESH_INDIRECT_GPU=0` at recording time).
fn mesh_drawn_direct(ours: &ProgramKey, theirs: &ProgramKey) -> bool {
    let (a, b) = (&ours.static_state, &theirs.static_state);
    ours.stage == theirs.stage
        && ours.hash == theirs.hash
        && a.len() == b.len()
        && a.get(KEY_WORD_INDIRECT)
            .zip(b.get(KEY_WORD_INDIRECT))
            .is_some_and(|(&x, &y)| {
                x & KEY_INDIRECT_DRAW_BITS == KEY_INDIRECT_DRAW_BITS
                    && y == x & !KEY_INDIRECT_DRAW_BITS
            })
        && a.iter()
            .zip(b)
            .enumerate()
            .all(|(k, (x, y))| k == KEY_WORD_INDIRECT || x == y)
}

fn key_diff(ours: &ProgramKey, theirs: Option<&ProgramKey>, code_hash: u64, udc: u32) -> String {
    let Some(t) = theirs else {
        return format!(
            "oracle key unknown to store/recipes (code ours {:016x} oracle {code_hash:016x}, udc ours {} oracle {udc})",
            ours.hash, ours.user_data_count
        );
    };
    if t.stage != ours.stage || t.hash != ours.hash || t.user_data_count != ours.user_data_count {
        return format!(
            "stage {}/{} code {:016x}/{:016x} udc {}/{}",
            ours.stage, t.stage, ours.hash, t.hash, ours.user_data_count, t.user_data_count
        );
    }
    let n = ours.static_state.len().max(t.static_state.len());
    let words: Vec<String> = (0..n)
        .filter(|&k| ours.static_state.get(k) != t.static_state.get(k))
        .take(6)
        .map(|k| {
            format!(
                "[{k}] {:x?}/{:x?}",
                ours.static_state.get(k),
                t.static_state.get(k)
            )
        })
        .collect();
    format!(
        "static (ours/oracle, len {}/{}): {}",
        ours.static_state.len(),
        t.static_state.len(),
        words.join(" ")
    )
}

/// Contract-path passes over one frame (memory resident): wall time per frame at each thread
/// count, the serial pre/post-pass shares, and byte equality with the 1-thread output.
fn scale(
    stage: &mut ResolveStage<'_>,
    ops: &[ScanOp],
    ud: &[u32],
    tf: u32,
    map: &GuestMap<'_>,
    cfg: &RunConfig,
) -> Result<bool> {
    stage.verify = false;
    stage.direct_reads = cfg.direct_stage_timing;
    stage.skip_loads = std::env::var_os("PSVI_SKIP_LOADS").is_some();
    let mut all_same = true;
    // Whole-page reads in place (the walkers' page fast path); the map is not written here.
    let reader = crate::resolve::PagedReader::new(map);
    let idx: Vec<usize> = (0..ops.len())
        .filter(|&i| ops[i].frame.unwrap_or(0) == tf)
        .collect();
    let reps = cfg.timing_repeats.max(1);
    let mut out = psvi_ir::resolved::ResolvedSegment::default();
    // One pass: pre-pass (items), parallel phase + post-pass (resolve_items).
    let pass = |stage: &mut ResolveStage<'_>,
                out: &mut psvi_ir::resolved::ResolvedSegment|
     -> (Duration, Duration, u64) {
        out.clear();
        let t = Instant::now();
        let items: Vec<crate::work::Item<'_>> = idx
            .iter()
            .filter_map(|&i| {
                let op = &ops[i];
                Some(crate::work::Item {
                    id: psvi_ir::OpId::new(0, i as u32, op.queue, op.frame.unwrap_or(0)),
                    index: i as u32,
                    packet: op.packet(),
                    op: &op.op,
                    snapshot: op.snapshot,
                    regs: stage.regs(op.snapshot)?,
                    user_data: &ud[op.ud_start..op.ud_start + op.ud.total() as usize],
                    counts: op.ud.counts,
                })
            })
            .collect();
        let pre = t.elapsed();
        let res = stage.resolve_items(&reader, &items, out);
        let el = t.elapsed();
        // Digest of the per-op results beyond the segment (output index, checks, derive
        // errors, the GPU loads of dependent ops).
        let mut h = std::collections::hash_map::DefaultHasher::new();
        for r in &res {
            use std::hash::Hash;
            r.out.hash(&mut h);
            r.checks.hash(&mut h);
            format!("{:?}", r.derive_error).hash(&mut h);
            for g in &r.gpu_loads {
                (g.address, g.bytes).hash(&mut h);
            }
        }
        (el, pre, std::hash::Hasher::finish(&h))
    };
    // Warm until the state repeats (GPU-written set, heap state), then take the reference.
    stage.threads = 1;
    let mut reference = psvi_ir::resolved::ResolvedSegment::default();
    pass(stage, &mut reference);
    pass(stage, &mut reference);
    let ref_digest = pass(stage, &mut out).2;
    {
        // The serial post-pass of earlier versions must give the same bytes and results.
        let keep = stage.serial_post;
        stage.serial_post = true;
        let mut old = psvi_ir::resolved::ResolvedSegment::default();
        let d = pass(stage, &mut old).2;
        stage.serial_post = keep;
        println!(
            "  serial (reference) post-pass: output identical {}, per-op results identical {}",
            old == reference,
            d == ref_digest
        );
        all_same &= old == reference && d == ref_digest;
    }
    println!(
        "  output per op: {:.0} spec bytes, {:.0} words, {:.1} accesses ({} B each), {:.1} stages ({} B each), {:.1} images ({} B each)",
        out.bytes.len() as f64 / idx.len().max(1) as f64,
        out.words.len() as f64 / idx.len().max(1) as f64,
        out.accesses.len() as f64 / idx.len().max(1) as f64,
        std::mem::size_of::<psvi_ir::resolved::GuestAccess>(),
        out.stages.len() as f64 / idx.len().max(1) as f64,
        std::mem::size_of::<psvi_ir::resolved::StageBinding>(),
        out.images.len() as f64 / idx.len().max(1) as f64,
        std::mem::size_of::<psvi_ir::resolved::ImageBinding>(),
    );
    println!(
        "SCALING frame {tf}: {} ops ({} emitted); 1-thread passes repeat exactly: {}",
        idx.len(),
        out.ops.len(),
        out == reference
    );
    {
        // Render-target set changes between consecutive draws (pass-boundary candidates).
        let (mut changes, mut draws, mut with_depth, mut ro_depth) =
            (0usize, 0usize, 0usize, 0usize);
        let mut prev = None;
        for o in &reference.ops {
            if let psvi_ir::resolved::ResolvedKind::Draw(w) = &o.kind {
                draws += 1;
                let key = w.targets.map(|t| {
                    (
                        t.color.map(|c| c.map(|c| (c.image, c.window))),
                        t.depth.map(|d| (d.image, d.window)),
                    )
                });
                if let Some(t) = &w.targets {
                    with_depth += usize::from(t.depth.is_some());
                    ro_depth += usize::from(t.depth.is_some_and(|d| d.depth_read_only));
                }
                if prev != Some(key) {
                    changes += 1;
                    prev = Some(key);
                }
            }
        }
        println!(
            "  render targets: {draws} draws, {changes} target-set changes (image identity + window), {with_depth} with depth ({ro_depth} read-only)"
        );
    }
    for &n in &cfg.scale_threads {
        stage.threads = n;
        let c0 = stage.counters;
        let ph0 = stage.phase_ns;
        let mut best = Duration::MAX;
        let mut best_pre = Duration::ZERO;
        let mut same = true;
        // Thread count whose passes an outside perf counts (PSVI_PERF_N, default 1).
        let counted = std::env::var("PSVI_PERF_N")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1usize)
            == n
            && std::env::var_os("PSVI_PERF_POST").is_none();
        let pp = std::env::var("PSVI_PERF_POST").unwrap_or_default();
        stage.post_hook_serial_only = pp == "serial" || pp == "serial-noredo";
        stage.post_hook_no_redo = pp == "serial-noredo";
        stage.post_pass_hook = (std::env::var_os("PSVI_PERF_POST").is_some()
            && std::env::var("PSVI_PERF_N")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(1usize)
                == n)
            .then_some(perf_ctl as fn(&str));
        for _ in 0..reps {
            if counted {
                perf_ctl("enable");
            }
            let (e, pre, d) = pass(stage, &mut out);
            if counted {
                perf_ctl("disable");
            }
            same &= out == reference && d == ref_digest;
            all_same &= same;
            if e < best {
                best = e;
                best_pre = pre;
            }
        }
        let c = stage.counters;
        let ph = stage.phase_ns;
        let k = (reps * idx.len()).max(1) as f64;
        println!(
            "  {n} thread(s): best wall {:.2} ms/frame = {:.2} us/op; pre-pass {:.3} us/op (best pass), parallel {:.2} us/op, post-pass {:.3} us/op of which serial redos {:.3} (means); serial redos/op: calls {:.4} unknown {:.4} mismatch {:.4}; output identical to 1 thread: {same}",
            best.as_secs_f64() * 1e3,
            best.as_secs_f64() * 1e6 / idx.len().max(1) as f64,
            best_pre.as_secs_f64() * 1e6 / idx.len().max(1) as f64,
            (ph[0] - ph0[0]) as f64 / 1e3 / k,
            (ph[1] - ph0[1]) as f64 / 1e3 / k,
            (ph[2] - ph0[2]) as f64 / 1e3 / k,
            (c.serial_calls - c0.serial_calls) as f64 / k,
            (c.serial_unknown - c0.serial_unknown) as f64 / k,
            (c.serial_mismatch - c0.serial_mismatch) as f64 / k,
        );
    }
    stage.threads = 1;
    Ok(all_same && !reference.ops.is_empty())
}

/// Enables/disables an outside `perf stat --control fifo:CTL,ACK -D -1` around a measured section
/// (paths from PSVI_PERF_CTL / PSVI_PERF_ACK; no-op when unset).
pub fn perf_ctl(cmd: &str) {
    use std::io::{Read, Write};
    let (Some(c), Some(a)) = (
        std::env::var_os("PSVI_PERF_CTL"),
        std::env::var_os("PSVI_PERF_ACK"),
    ) else {
        return;
    };
    if let Ok(mut f) = std::fs::OpenOptions::new().write(true).open(c) {
        let _ = writeln!(f, "{cmd}");
    }
    if let Ok(mut f) = std::fs::File::open(a) {
        let mut b = [0u8; 5];
        let _ = f.read(&mut b);
    }
}

/// Replays recorded image-heap answers in order (timing without the table work).
struct RecordedHeap<'a> {
    answers: &'a [HeapAnswer],
    next: std::sync::atomic::AtomicUsize,
}

impl psvi_shader::ImageHeapSource for RecordedHeap<'_> {
    fn acquire(
        &self,
        _request: &psvi_shader::ImageHeapRequest,
    ) -> Option<psvi_shader::ImageHeapView<'_>> {
        let i = self.next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let (n, k) = self.answers.get(i)?;
        Some(psvi_shader::ImageHeapView {
            slots: crate::heap::FAKE_SLOTS,
            slot_count: *n,
            kinds: k,
        })
    }
}

/// `direct`: memory is resident and unguarded: table reads dereference guest addresses directly.
fn walk_job(
    s: &mut WalkScratch,
    j: &Job,
    map: &GuestMap<'_>,
    rows: &HeapRows,
    direct: bool,
) -> bool {
    let reader = MapReader(map);
    let hs = RecordedHeap {
        answers: &j.heap,
        next: Default::default(),
    };
    let input = psvi_shader::WalkInput {
        flags: if direct {
            psvi_shader::WALK_DIRECT_TABLE_READS
        } else {
            0
        },
        user_data: &j.user_data,
        shader_base: j.shader_base,
        memory: if direct { None } else { Some(&reader) },
        workgroup_counts: j.workgroup_counts,
        indirect_args_address: j.indirect_args_address,
        image_heap: Some(&hs),
        heap_rows: Some(rows),
    };
    s.walk(&j.plan, &input).is_ok()
}

fn timing(jobs: &[Job], ops: usize, map: &GuestMap<'_>, cfg: &RunConfig) -> Result<()> {
    let rows = &HeapRows::default();
    let load = |a| map.guard_load(a);
    let mut s = WalkScratch::new()?;
    let warm = Instant::now();
    WalkerGuard::scoped(map.guard_counts(), &load, || {
        for j in jobs {
            walk_job(&mut s, j, map, rows, false);
        }
    })?;
    let warm = warm.elapsed();
    println!(
        "TIMING ({} stage walks over {ops} ops; memory resident after a warm pass of {:.1} ms)",
        jobs.len(),
        warm.as_secs_f64() * 1e3
    );
    println!(
        "  -- resident, unguarded, direct table reads; image-heap answers replayed (mirror steady state) --"
    );
    let reps = cfg.timing_repeats.max(1);
    if let Ok(cls) = std::env::var("PSVI_PROFILE_JOBS") {
        // Profiling aid: loop over one class of walks only (heap / nonheap).
        let heap = cls == "heap";
        if std::env::var_os("PSVI_PROFILE_STATS").is_some() {
            let mut seen = HashSet::new();
            for j in jobs.iter().filter(|j| j.heap.is_empty() != heap) {
                if !seen.insert(Arc::as_ptr(&j.plan) as usize) {
                    continue;
                }
                let i = j.plan.info().unwrap_or_default();
                let reader = MapReader(map);
                let hs = RecordedHeap {
                    answers: &j.heap,
                    next: Default::default(),
                };
                let input = psvi_shader::WalkInput {
                    flags: psvi_shader::WALK_DIRECT_TABLE_READS,
                    user_data: &j.user_data,
                    shader_base: j.shader_base,
                    memory: None,
                    workgroup_counts: j.workgroup_counts,
                    indirect_args_address: j.indirect_args_address,
                    image_heap: Some(&hs),
                    heap_rows: Some(rows),
                };
                let _ = &reader;
                let t = Instant::now();
                let r = s.walk(&j.plan, &input);
                if let Err(e) = &r {
                    println!(
                        "plan {:016x} st{} srt_reads {} b/i/s {}/{}/{} sources {} | ERR {e}",
                        i.shader_hash,
                        i.stage,
                        i.srt_read_count,
                        i.buffer_count,
                        i.image_count,
                        i.sampler_count,
                        i.descriptor_source_count
                    );
                }
                if let Ok(o) = r {
                    println!(
                        "plan {:016x} st{} srt_reads {} b/i/s {}/{}/{} sources {} | flat {} loads {} out b/i/s {}/{}/{} spec {} tables {} heapans {} | {:.1} us",
                        i.shader_hash,
                        i.stage,
                        i.srt_read_count,
                        i.buffer_count,
                        i.image_count,
                        i.sampler_count,
                        i.descriptor_source_count,
                        o.flattened_srt().len(),
                        o.walker_loads().len() / 2,
                        o.buffers().len(),
                        o.images().len(),
                        o.samplers().len(),
                        o.specialization().len(),
                        o.indirect_tables().len(),
                        j.heap.len(),
                        t.elapsed().as_secs_f64() * 1e6
                    );
                }
            }
        }
        perf_ctl("enable");
        let t = Instant::now();
        let mut n = 0u64;
        for _ in 0..reps {
            for j in jobs
                .iter()
                .filter(|j| cls == "all" || j.heap.is_empty() != heap)
            {
                walk_job(&mut s, j, map, rows, true);
                n += 1;
            }
        }
        perf_ctl("disable");
        println!(
            "PROFILE {cls}: {n} walks, {:.2} us/walk",
            t.elapsed().as_secs_f64() * 1e6 / n.max(1) as f64
        );
        return Ok(());
    }
    let mut best: Vec<u64> = vec![u64::MAX; jobs.len()];
    let mut fails = 0;
    for _ in 0..reps {
        for (k, j) in jobs.iter().enumerate() {
            let t = Instant::now();
            if !walk_job(&mut s, j, map, rows, true) {
                fails += 1;
            }
            best[k] = best[k].min(t.elapsed().as_nanos() as u64);
        }
    }
    let mut cls = [(0u64, 0u64); 2];
    for (k, j) in jobs.iter().enumerate() {
        let c = &mut cls[usize::from(!j.heap.is_empty())];
        c.0 += 1;
        c.1 += best[k];
    }
    let total: u64 = cls.iter().map(|c| c.1).sum();
    println!(
        "  1 thread (best of {reps}): {:.2} us/op, {:.2} us/stage walk; failed walks {}",
        total as f64 / 1e3 / ops.max(1) as f64,
        total as f64 / 1e3 / jobs.len() as f64,
        fails / reps
    );
    for (i, name) in ["non-heap", "heap"].iter().enumerate() {
        let (n, ns) = cls[i];
        if n > 0 {
            println!(
                "    {name:>8}: {n:>6} walks, {:>7.2} us/walk, {:>5.1}% of walks, {:>5.1}% of walk time",
                ns as f64 / 1e3 / n as f64,
                100.0 * n as f64 / jobs.len() as f64,
                100.0 * ns as f64 / total.max(1) as f64
            );
        }
    }
    let mut sorted = best.clone();
    sorted.sort_unstable();
    let pct = |p: f64| sorted[((sorted.len() as f64 - 1.0) * p) as usize] as f64 / 1e3;
    println!(
        "    per-walk us: p50 {:.2} p90 {:.2} p99 {:.2} max {:.2}",
        pct(0.5),
        pct(0.9),
        pct(0.99),
        pct(1.0)
    );
    for &n in &cfg.timing_threads {
        let mut best_wall = Duration::MAX;
        for _ in 0..reps {
            let t = Instant::now();
            std::thread::scope(|sc| {
                for w in 0..n {
                    sc.spawn(move || {
                        let mut s = WalkScratch::new().expect("scratch");
                        for j in jobs.iter().skip(w).step_by(n) {
                            walk_job(&mut s, j, map, rows, true);
                        }
                    });
                }
            });
            best_wall = best_wall.min(t.elapsed());
        }
        println!(
            "  {n} thread(s): frame wall {:.2} ms -> {:.2} us/op effective ({:.2} us/op per thread)",
            best_wall.as_secs_f64() * 1e3,
            best_wall.as_secs_f64() * 1e6 / ops.max(1) as f64,
            best_wall.as_secs_f64() * 1e6 * n as f64 / ops.max(1) as f64
        );
    }
    Ok(())
}

/// Graphics pipeline keys of the store by XXH3 of their bytes (the oracle's key hash).
fn store_graphics_keys(
    programs: &Programs,
) -> HashMap<u64, psvi_pipeline::key::GraphicsPipelineKey> {
    let mut keys = HashMap::new();
    let store = programs.store();
    let Ok(info) = store.info() else {
        return keys;
    };
    for i in 0..info.record_count {
        if let Ok(r) = store.record(i)
            && r.kind == psvi_shader::RecordKind::GraphicsPipeline
            && let Ok(k) = psvi_pipeline::key::GraphicsPipelineKey::from_bytes(&r.pipeline_key)
        {
            keys.insert(xxhash_rust::xxh3::xxh3_64(&r.pipeline_key), k);
        }
    }
    keys
}

/// Builds the draw's pipeline key from its resolved draw state and compares it with the
/// oracle's key hash; on a mismatch, decodes both and counts the differing fields.
fn key_check(
    kp: &mut KeyParity,
    r: &crate::oracle::OpRecord,
    out: &crate::stage::OpOutcome,
    ref_keys: &HashMap<u64, psvi_pipeline::key::GraphicsPipelineKey>,
    ex: usize,
) {
    kp.draws += 1;
    let state = out.segment.as_ref().and_then(|s| {
        s.ops.first().and_then(|o| match o.kind {
            psvi_ir::resolved::ResolvedKind::Draw(w) => w.state.map(|st| (s, st)),
            _ => None,
        })
    });
    let Some((seg, st)) = state else {
        kp.no_state += 1;
        if kp.examples.len() < ex * 4 {
            kp.examples.push(format!("op {}: no draw state", r.ordinal));
        }
        return;
    };
    let vps = st.dynamic.viewports.get(&seg.viewports);
    if let Some(v) = vps.first() {
        // -0.0 and 0.0 compare equal (the reference stores computed floats).
        let same = |a: u32, b: u32| a == b || f32::from_bits(a) == f32::from_bits(b);
        if !(0..6).all(|i| same(v.viewport[i], r.viewport[i])) {
            kp.viewport_mismatch += 1;
        }
        let sc = [
            v.scissor_offset[0] as u32,
            v.scissor_offset[1] as u32,
            v.scissor_extent[0],
            v.scissor_extent[1],
        ];
        if sc != r.scissor {
            kp.scissor_mismatch += 1;
            if kp.examples.len() < ex * 4 {
                kp.examples.push(format!(
                    "op {}: scissor ours {sc:?} reference {:?}",
                    r.ordinal, r.scissor
                ));
            }
        }
    }
    if vps.len() as u32 != r.viewport_count {
        kp.viewport_count_mismatch += 1;
    }
    let mut ours = [0u64; 4];
    for s in &out.stages {
        if let Some(Ok(w)) = &s.walk {
            let i = if s.desc.slot == 3 {
                3
            } else {
                usize::from(s.desc.slot).min(2)
            };
            ours[i] = w.module_id.unwrap_or(0);
        }
    }
    let mut theirs = [0u64; 4];
    for (i, sl) in r.slots.iter().enumerate() {
        if sl.present() {
            theirs[i] = sl.module_id;
        }
    }
    let build = |ids| crate::draw_state::key_inputs(seg, &st, ids).build();
    let Ok(key) = build(ours) else {
        kp.no_state += 1;
        if kp.examples.len() < ex * 4 {
            kp.examples.push(format!(
                "op {}: key not buildable: {:?}",
                r.ordinal,
                build(ours).err()
            ));
        }
        return;
    };
    if key.hash() == r.pipeline_key_hash {
        kp.exact += 1;
        kp.exact_with_oracle_ids += 1;
        return;
    }
    let Ok(key2) = build(theirs) else { return };
    if key2.hash() == r.pipeline_key_hash {
        kp.exact_with_oracle_ids += 1;
        *kp.fields
            .entry("stage_ids (module id parity)".into())
            .or_default() += 1;
        return;
    }
    let Some(rk) = ref_keys.get(&r.pipeline_key_hash) else {
        kp.unknown_reference += 1;
        return;
    };
    let diff = crate::draw_state::key_diff(&key2, rk);
    for d in &diff {
        *kp.fields.entry(d.clone()).or_default() += 1;
    }
    if kp.examples.len() < ex * 4 {
        kp.examples.push(format!(
            "op {} {:?}: ours {:?} / {:?} / {:?}, reference {:?} / {:?} / {:?}",
            r.ordinal,
            diff,
            key2.rendering,
            key2.static_params.color_mask,
            key2.static_params.samples,
            rk.rendering,
            rk.static_params.color_mask,
            rk.static_params.samples
        ));
    }
}

/// `PSVI_DUMP_OPS` output: the oracle record of one op and what resolve made of it.
#[allow(clippy::too_many_arguments)]
fn dump_op(
    r: &crate::oracle::OpRecord,
    oracle: Option<&Oracle>,
    out: &crate::stage::OpOutcome,
    dirty: &crate::dirty::GpuDirty,
    i: usize,
    at: u32,
    release: u32,
    gpu_dep: bool,
    programs: &Programs,
) {
    eprintln!(
        "DUMP op {} (scan {i}) frame {} kind {} opcode {:#x} status {} flags {:#x} packet {:#x} memory at call {at} (release {release}) gpu_dependent {gpu_dep} derive {:?}",
        r.ordinal, r.frame, r.kind, r.opcode, r.status, r.flags, r.packet_addr, out.derive_error
    );
    for (k, sl) in r.slots.iter().enumerate() {
        if sl.stage_type != crate::oracle::NONE32
            || sl.module_id != 0 && sl.module_id != crate::oracle::NONE64
        {
            eprintln!(
                "  oracle slot {k}: present {} stage {} code {:016x} key {:016x} module {:016x} spec {:016x} flags {:#x} snapshot {}",
                sl.present(),
                sl.stage_type,
                sl.code_hash,
                sl.program_key_hash,
                sl.module_id,
                sl.specialization_hash,
                sl.flags,
                oracle.is_some_and(|o| o.snaps.contains_key(&(r.ordinal, k as u32)))
            );
        }
    }
    for st in &out.stages {
        let sd = &st.desc;
        let (module, loads, ndirty) = match &st.walk {
            Some(Ok(w)) => (
                w.module_id,
                w.load_addrs.len(),
                w.load_addrs
                    .iter()
                    .filter(|&&a| dirty.overlaps(a & !3, 4))
                    .count(),
            ),
            _ => (None, 0, 0),
        };
        eprintln!(
            "  ours slot {} stage {} code {:016x} key {:016x} module {:x?} live_call {} walk {} heap answers {} loads {loads} (GPU-written {ndirty}) window {:?}",
            sd.slot,
            sd.stage,
            sd.code_hash,
            st.key_hash,
            module,
            st.live_call,
            match &st.walk {
                None => "no program".to_string(),
                Some(Err(e)) => format!("failed: {e}"),
                Some(Ok(_)) => "ok".into(),
            },
            st.heap.len(),
            sd.push_window
        );
        if let (Some(Ok(w)), Some(o)) = (&st.walk, oracle)
            && let Some(sn) = o.snaps.get(&(r.ordinal, u32::from(sd.slot)))
        {
            for d in compare(w, sn, r.slots[usize::from(sd.slot)].module_id) {
                eprintln!("    diff {}: {}", d.class, d.detail);
            }
        }
        if let Some(Ok(w)) = &st.walk
            && let Ok(s) = psvi_shader::Specialization::decode(&w.specialization)
        {
            eprintln!("    spec {s:?}");
        }
        if let Some(Ok(w)) = &st.walk {
            for (k, (b, r)) in w.buffers.iter().zip(&w.buffer_ranges).enumerate() {
                eprintln!(
                    "    buffer[{k}] {:08x?} range {:#x}+{:#x} read {} written {} atomic {}",
                    b, r.address, r.bytes, r.access.read, r.access.written, r.access.atomic
                );
            }
            if let Some(f) = w.module_id.and_then(|m| programs.facts(m)) {
                eprintln!(
                    "    module facts: device_address {} address_writes {} buffers {}",
                    f.device_address, f.address_writes, f.buffer_count
                );
            }
        }
    }
}

/// `PSVI_DEP_LOG`: which GPU writes make ops GPU-dependent (writer range sizes, writers).
fn dep_report(dep: &[crate::stage::DepRecord], log: &[(u64, u64, u32)], ops: &[ScanOp]) {
    let mut ops_by_bucket: BTreeMap<u32, HashSet<u32>> = BTreeMap::new();
    let mut op_max: HashMap<u32, u64> = HashMap::new();
    let mut op_min: HashMap<u32, u64> = HashMap::new();
    let mut writers: HashMap<(u32, u64, u64), (usize, HashSet<u32>)> = HashMap::new();
    for &(o, _a, w) in dep {
        let bytes = w.map_or(0, |w| w.1 - w.0);
        let b = 64 - bytes.leading_zeros();
        ops_by_bucket.entry(b).or_default().insert(o);
        let e = op_min.entry(o).or_insert(u64::MAX);
        *e = (*e).min(bytes);
        let e = op_max.entry(o).or_insert(0);
        *e = (*e).max(bytes);
        if let Some(w) = w {
            let e = writers.entry((w.2, w.0, w.1 - w.0)).or_default();
            e.0 += 1;
            e.1.insert(o);
        }
    }
    eprintln!(
        "DEPLOG: {} GPU-dependent ops, {} dependent dwords, {} write records",
        op_max.len(),
        dep.len(),
        log.len()
    );
    for (b, s) in &ops_by_bucket {
        eprintln!("  writer range < 2^{b} bytes: {} ops", s.len());
    }
    let mut mins: BTreeMap<u32, usize> = BTreeMap::new();
    for v in op_min.values() {
        *mins.entry(64 - v.leading_zeros()).or_default() += 1;
    }
    for (b, n) in &mins {
        eprintln!("  smallest covering writer < 2^{b} bytes: {n} ops");
    }
    let mut ws: Vec<_> = writers.into_iter().collect();
    ws.sort_by_key(|(_, v)| std::cmp::Reverse(v.1.len()));
    for ((wi, base, bytes), (n, s)) in ws.iter().take(25) {
        let kind = ops
            .get(*wi as usize)
            .map(|o| match o.op {
                Op::Draw(_) => "draw",
                Op::Dispatch(_) => "dispatch",
                _ => "other",
            })
            .unwrap_or("cp");
        eprintln!(
            "  writer op {wi} ({kind}) range {base:#x}+{bytes:#x}: {n} dwords in {} ops",
            s.len()
        );
    }
}

/// Redundancy of resolved bindings (lead's question): per stage, the full binding tuple
/// (module, descriptors, flattened SRT, user data), the resource part (module, descriptors),
/// and the walk inputs (code address, user data, dispatch facts); how often each equals the
/// previous op's (same slot), is unique in its frame, or recurs from the previous frame.
#[derive(Default)]
struct Redundancy {
    frame: Option<u32>,
    prev_slot: HashMap<u8, [u64; 4]>,
    cur: [HashMap<u64, usize>; 4],
    last: [HashSet<u64>; 4],
    rows: Vec<String>,
    stages: usize,
    eq_prev: [usize; 4],
    differ_constants_only: usize,
    differ_resources: usize,
    heap_stages: usize,
}

impl Redundancy {
    fn op(&mut self, frame: u32, out: &crate::stage::OpOutcome) {
        if self.frame != Some(frame) {
            self.flush();
            self.frame = Some(frame);
        }
        let h = |f: &dyn Fn(&mut xxhash_rust::xxh3::Xxh3)| {
            let mut x = xxhash_rust::xxh3::Xxh3::new();
            f(&mut x);
            x.digest()
        };
        for st in &out.stages {
            let Some(Ok(w)) = &st.walk else { continue };
            let sd = &st.desc;
            let words = |x: &mut xxhash_rust::xxh3::Xxh3, v: &[u32]| {
                for d in v {
                    x.update(&d.to_le_bytes());
                }
            };
            let res = h(&|x| {
                x.update(&w.module_id.unwrap_or(0).to_le_bytes());
                for b in &w.buffers {
                    words(x, b);
                }
                for (i, n) in &w.images {
                    words(x, i);
                    x.update(&n.to_le_bytes());
                }
                for s in &w.samplers {
                    words(x, s);
                }
            });
            let full = h(&|x| {
                x.update(&res.to_le_bytes());
                words(x, &w.flat_srt);
                words(x, &sd.user_data);
            });
            let input = h(&|x| {
                x.update(&st.key_hash.to_le_bytes());
                x.update(&sd.code_addr.to_le_bytes());
                words(x, &sd.user_data);
                x.update(
                    &format!(
                        "{:?}{:?}{}",
                        sd.push_window, sd.workgroup_counts, sd.indirect_args
                    )
                    .into_bytes(),
                );
            });
            let tex = h(&|x| {
                x.update(&w.module_id.unwrap_or(0).to_le_bytes());
                for (i, n) in &w.images {
                    words(x, i);
                    x.update(&n.to_le_bytes());
                }
                for s in &w.samplers {
                    words(x, s);
                }
            });
            self.stages += 1;
            self.heap_stages += usize::from(!st.heap.is_empty());
            let keys = [full, res, input, tex];
            if let Some(p) = self.prev_slot.get(&sd.slot) {
                for k in 0..4 {
                    self.eq_prev[k] += usize::from(p[k] == keys[k]);
                }
                if p[0] != full {
                    if p[1] == res {
                        self.differ_constants_only += 1;
                    } else {
                        self.differ_resources += 1;
                    }
                }
            }
            self.prev_slot.insert(sd.slot, keys);
            for (cur, key) in self.cur.iter_mut().zip(keys) {
                *cur.entry(key).or_default() += 1;
            }
        }
    }

    fn flush(&mut self) {
        let Some(f) = self.frame else { return };
        let n = self.stages.max(1) as f64;
        let pct = |a: usize| 100.0 * a as f64 / n;
        let mut cols = Vec::new();
        for (k, name) in [
            "full tuple",
            "resources",
            "walk inputs",
            "module+textures+samplers",
        ]
        .iter()
        .enumerate()
        {
            let unique_once = self.cur[k].values().filter(|&&c| c == 1).count();
            let distinct = self.cur[k].len();
            let from_prev: usize = self.cur[k]
                .iter()
                .filter(|(h, _)| self.last[k].contains(h))
                .map(|(_, c)| *c)
                .sum();
            cols.push(format!(
                "{name}: equal to previous op {:.1}%, distinct {distinct} ({:.1}%), occurring once {:.1}%, recurring from the previous frame {:.1}%",
                pct(self.eq_prev[k]),
                pct(distinct),
                pct(unique_once),
                if self.last[k].is_empty() { f64::NAN } else { pct(from_prev) }
            ));
        }
        self.rows.push(format!(
            "  frame {f}: {} stages ({} with heap); differing from the previous op of the slot: constants only {:.1}%, resources {:.1}%\n    {}",
            self.stages,
            self.heap_stages,
            pct(self.differ_constants_only),
            pct(self.differ_resources),
            cols.join("\n    ")
        ));
        for k in 0..4 {
            self.last[k] = std::mem::take(&mut self.cur[k]).into_keys().collect();
        }
        self.stages = 0;
        self.heap_stages = 0;
        self.eq_prev = [0; 4];
        self.differ_constants_only = 0;
        self.differ_resources = 0;
        self.prev_slot.clear();
    }

    fn report(&mut self) {
        self.flush();
        if std::env::var_os("PSVI_REDUNDANCY").is_some() {
            println!("REDUNDANCY (per stage)");
            for r in &self.rows {
                println!("{r}");
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(word9: u32, word0: u32) -> ProgramKey {
        let mut static_state = vec![0u32; 12];
        static_state[0] = word0;
        static_state[KEY_WORD_INDIRECT] = word9;
        ProgramKey {
            stage: 1,
            user_data_count: 16,
            hash: 0x1234,
            static_state,
        }
    }

    #[test]
    fn mesh_drawn_direct_detects_cpu_indirect_reference() {
        // The tester's case: PSVI 0x3ffff, reference 0xffff.
        assert!(mesh_drawn_direct(&key(0x3ffff, 0), &key(0xffff, 0)));
        assert!(mesh_drawn_direct(&key(0x30000, 0), &key(0, 0)));
        // Other differences, the reverse direction or only one bit: not this cause.
        assert!(!mesh_drawn_direct(&key(0x3ffff, 0), &key(0xffff, 1)));
        assert!(!mesh_drawn_direct(&key(0xffff, 0), &key(0x3ffff, 0)));
        assert!(!mesh_drawn_direct(&key(0x1ffff, 0), &key(0xffff, 0)));
        assert!(!mesh_drawn_direct(&key(0x3ffff, 0), &key(0x3ffff, 0)));
        let mut short = key(0xffff, 0);
        short.static_state.truncate(5);
        assert!(!mesh_drawn_direct(&key(0x3ffff, 0), &short));
    }
}
