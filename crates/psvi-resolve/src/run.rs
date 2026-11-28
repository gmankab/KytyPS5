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
use crate::derive::{self, GuestBytes, HostConfig, OpKind, ShaderLookup, ShaderMapping, StageDesc};
use crate::heap::{HeapRows, HeapState, HeapWalk};
use crate::oracle::{Oracle, STATUS_EXECUTED};
use crate::programs::Programs;
use crate::regs::SnapshotStore;
use crate::resolve::{MapReader, StageRequest, resolve_stage};
use crate::verify::{Diff, compare};
use crate::{Error, Result};
use psvi_capture::{Call, Capture};
use psvi_guestmap::GuestMap;
use psvi_ir::{DispatchKind, DrawKind, Op, SnapshotId, UdStage, UserDataRef};
use psvi_shader::{Descriptor, Plan, ProgramKey, WalkScratch, WalkerGuard};
use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::sync::{Arc, Mutex};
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
    /// Image heap: re-read whole tables per draw (the old renderer's refresh) instead of the
    /// written-page mirror.
    pub full_heap_refresh: bool,
    /// A second oracle run of the same capture: per op ordinal and slot, (snapshot hash,
    /// specialization hash). A stage that differs from the main oracle but equals this run is
    /// classified as an oracle instability.
    pub alt: HashMap<u64, [(u64, u64); 4]>,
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
            host: HostConfig::default(),
            full_heap_refresh: false,
            alt: HashMap::new(),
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
            for w in rec.waits().filter(|w| w.kind == psvi_capture::WaitKind::Packets) {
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
    fn user<'a>(&self, all: &'a [u32], s: UdStage) -> &'a [u32] {
        let r = UserDataRef { start: self.ud_start as u32, ..self.ud }.range(s);
        all.get(r).unwrap_or(&[])
    }
}

/// Shader registrations of the capture and code hashes from guest memory (computed once per
/// shader, from the memory of its first use).
#[derive(Default)]
pub struct Registry {
    maps: HashMap<u64, ShaderMapping>,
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
                    },
                );
            }
        }
        Self { maps, hashes: RefCell::new(HashMap::new()) }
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
    fn code_hash(&self, address: u64) -> Option<u64> {
        if let Some(h) = self.reg.hashes.borrow().get(&address) {
            return *h;
        }
        let h = self.reg.maps.get(&address).and_then(|m| derive::compute_code_hash(m, self.mem));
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
}

impl FrameStats {
    fn note(&mut self, class: &'static str, unstable: bool, example: impl FnOnce() -> String, max: usize) {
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
    pub heap: crate::heap::HeapCounters,
    pub shaders_registered: usize,
    pub oracle_unmatched_ops: usize,
    pub frame_offset_mismatches: usize,
    pub jobs: Vec<Job>,
    pub timing_ops: usize,
    pub map_populated_bytes: u64,
    pub chain_problems: Vec<String>,
}

fn apply_cp(map: &GuestMap<'_>, heap: &mut HeapState, w: &CpWrite) {
    match w {
        CpWrite::Data { address, bytes } => {
            map.write(*address, bytes);
            heap.note_range(*address, bytes.len() as u64);
        }
        CpWrite::Fill { dst, value, bytes } => {
            let b: Vec<u8> = (0..*bytes as usize).map(|i| value.to_le_bytes()[i % 4]).collect();
            map.write(*dst, &b);
            heap.note_range(*dst, u64::from(*bytes));
        }
        CpWrite::Copy { dst, src, bytes } => {
            if *bytes <= 64 << 20 {
                let mut b = vec![0u8; *bytes as usize];
                if map.read(*src, &mut b) {
                    map.write(*dst, &b);
                    heap.note_range(*dst, u64::from(*bytes));
                }
            }
        }
    }
}

const SH_NOP: u16 = 0x280;
const SH_USER_DATA_GS_0: u16 = 0x8C;

/// `IndirectDrawOffsets`: the GS user-data slots an indirect draw patches, or `None` when the
/// draw needs the CPU path (index offset or draw index patched, or a slot out of range).
fn indirect_offsets(vertex: u16, instance: u16, index: Option<u16>) -> Option<(u8, u8)> {
    if index.is_some_and(|i| i != SH_NOP) {
        return None;
    }
    let mut out = (0xffu8, 0xffu8);
    for (loc, slot) in [(vertex, &mut out.0), (instance, &mut out.1)] {
        if loc == SH_NOP {
            continue;
        }
        let i = loc.wrapping_sub(SH_USER_DATA_GS_0);
        if i >= 32 {
            return None;
        }
        *slot = i as u8;
    }
    Some(out)
}

/// Runs the scan, then resolves every draw/dispatch in publish order.
pub fn run(cap: &Capture, oracle: Option<&Oracle>, programs: &Programs, cfg: &RunConfig) -> Result<Report> {
    let mut rep = Report::default();
    // ---- 1. scan ----
    let t = Instant::now();
    let events = psvi_scan::capture::intake_events(cap).map_err(|e| Error::Capture(e.to_string()))?;
    let mut store = SnapshotStore::default();
    let mut ops: Vec<ScanOp> = Vec::new();
    let mut ud: Vec<u32> = Vec::new();
    let opts = psvi_scan::capture::RunOptions {
        scan: psvi_scan::ScanConfig { hash_segments: false, self_containment: false, ..Default::default() },
        max_frames: cfg.max_frames,
        measure: false,
        replay_repeat: 1,
    };
    psvi_scan::capture::run_capture(cap, &opts, |frame, out| {
        store.add_segment(out);
        let call = events.get(out.segment.event_seq as usize).map_or(0, |e| e.origin);
        for op in &out.ops {
            let (snapshot, r) = match op {
                Op::Draw(d) => (d.snapshot, d.user_data),
                Op::Dispatch(d) => (d.snapshot, d.user_data),
                _ => continue,
            };
            let start = ud.len();
            let s = r.start as usize;
            ud.extend_from_slice(out.user_data.get(s..s + r.total() as usize).unwrap_or(&[]));
            ops.push(ScanOp { frame, queue: out.segment.queue, call, op: *op, snapshot, ud_start: start, ud: r });
        }
    })
    .map_err(|e| Error::Capture(e.to_string()))?;
    rep.scan_time = t.elapsed();

    // ---- 2. memory pacing (capture replay model) ----
    let chain = chain::scan(cap, cap.num_calls(), None).map_err(|e| Error::Capture(e.to_string()))?;
    rep.chain_problems = chain.problems.clone();
    let mut by_addr = chain.by_address();
    let site_of: Vec<Option<usize>> = ops.iter().map(|o| by_addr.get_mut(&o.packet()).and_then(|q| q.pop_front())).collect();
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
    let first_call = ops.first().map_or(0, |o| o.call);
    let mut map = GuestMap::new(cap, first_call)?;
    let _ = psvi_shader::install_walker_fault_handler();
    let mut scratch = WalkScratch::new()?;
    let heap = Mutex::new(HeapState::new());
    let mut dirty = crate::dirty::GpuDirty::default();
    heap.lock().unwrap().full_refresh = cfg.full_heap_refresh;
    let rows = HeapRows::default();
    let mut calls: HashMap<u64, Option<psvi_shader::CallProgram>> = HashMap::new();
    let mut next_cp = 0usize;
    let mut cur_frame: Option<u32> = ops.first().and_then(|o| o.frame);
    let mut done = 0usize;
    let mut heap_ns = 0u64;
    let ex = cfg.examples_per_class;
    for (i, op) in ops.iter().enumerate() {
        if cfg.max_ops != 0 && done >= cfg.max_ops {
            break;
        }
        // Frame boundary: the GPU thread's suspend point ages the heap tables.
        if op.frame != cur_frame {
            let steps = op.frame.unwrap_or(0).saturating_sub(cur_frame.unwrap_or(0)).max(1);
            for _ in 0..steps {
                heap.lock().unwrap().suspend_point();
            }
            cur_frame = op.frame;
        }
        let frame = op.frame.unwrap_or(0);
        let orec = oracle_of[i].and_then(|k| oracle.map(|o| &o.ops[k]));
        let unstable = orec.is_some_and(|r| cfg.unstable.contains(&r.ordinal));
        let fs_frame = orec.map_or(frame, |r| r.frame);
        if orec.is_some_and(|r| r.frame != frame) {
            rep.frame_offset_mismatches += 1;
        }
        let oracle_executed = orec.is_some_and(|r| r.status == STATUS_EXECUTED && r.flags & 8 != 0);
        // Memory as of the op.
        let site = site_of[i].map(|s| &chain.sites[s]);
        let want = match site {
            Some(s) if cfg.late_memory => {
                let q = if s.queue == 0 { 0 } else { s.queue.saturating_sub(0x20) + 1 };
                late_ordinal(cap, waits.get(&q).unwrap_or(&no_waits), s.call, s.packets_before + cfg.late_slack)
            }
            Some(s) => s.call,
            None => op.call,
        };
        if want > map.ordinal() {
            let pages = map.advance(want)?;
            heap.lock().unwrap().note_written(&pages);
            dirty.cpu_wrote_pages(&pages);
        }
        if cfg.cp_writes
            && let Some(si) = site_of[i]
        {
            let mut h = heap.lock().unwrap();
            while next_cp < chain.cp_writes.len() && chain.cp_writes[next_cp].before_site <= si {
                apply_cp(&map, &mut h, &chain.cp_writes[next_cp].write);
                next_cp += 1;
            }
        }
        let fstats = rep.frames.entry(fs_frame).or_default();
        fstats.scan_ops += 1;
        let Some(regs) = store.file(op.snapshot) else {
            fstats.note("no_snapshot", unstable, || format!("op {i}"), ex);
            continue;
        };
        let reader = MapReader(&map);
        // Op kind; zero-work ops are not resolved (the old renderer returns before the lookup).
        let kind = match op.op {
            Op::Dispatch(d) => {
                let (groups, args) = match d.kind {
                    DispatchKind::Direct { x, y, z } => ([x, y, z], 0u64),
                    DispatchKind::Indirect { base, offset } => ([0; 3], base.wrapping_add(u64::from(offset))),
                    DispatchKind::IndirectAddress { address } => ([0; 3], address),
                };
                let mut g = groups;
                let mut indirect_args = args;
                if args != 0 {
                    let mut a = [0u32; 3];
                    let ok = crate::heap::TableReader::read_dwords(&reader, args, &mut a);
                    if d.initiator & (1 << 5) != 0 {
                        g = a; // the command processor reads the args and dispatches directly
                        indirect_args = 0;
                    } else if ok && !dirty.overlaps(args, 12) && a.contains(&0) {
                        g = [0; 3]; // arguments the CPU wrote: zero work
                        indirect_args = 0;
                    }
                }
                if g.contains(&0) && indirect_args == 0 {
                    fstats.skipped_zero_work += 1;
                    if oracle_executed {
                        fstats.note("skipped_but_oracle_executed", unstable, || format!("op {i} packet {:#x}", op.packet()), ex);
                    }
                    continue;
                }
                OpKind::Dispatch { initiator: d.initiator, groups: g, indirect_args }
            }
            Op::Draw(d) => {
                let (indirect, offsets) = match d.kind {
                    DrawKind::Indirect { vertex_offset_reg, instance_offset_reg, .. } => {
                        indirect_offsets(vertex_offset_reg, instance_offset_reg, None).map_or((false, (0xff, 0xff)), |o| (true, o))
                    }
                    DrawKind::IndexIndirect { vertex_offset_reg, instance_offset_reg, index_offset_reg, .. } => {
                        indirect_offsets(vertex_offset_reg, instance_offset_reg, index_offset_reg).map_or((false, (0xff, 0xff)), |o| (true, o))
                    }
                    _ => (false, (0xff, 0xff)),
                };
                OpKind::Draw { indirect, offsets }
            }
            _ => continue,
        };
        heap.lock().unwrap().begin_draw();
        done += 1;
        fstats.resolved_ops += 1;
        let lookup = registry.with(&reader);
        let stages = match kind {
            OpKind::Dispatch { .. } => derive::derive_compute(&regs, op.user(&ud, UdStage::Cs), kind, &cfg.host, &lookup).map(|s| vec![s]),
            OpKind::Draw { .. } => derive::derive_graphics(&regs, op.user(&ud, UdStage::Gs), op.user(&ud, UdStage::Ps), kind, &cfg.host, &lookup, &reader).map(|g| g.stages),
        };
        let stages = match stages {
            Ok(s) => s,
            Err(e) => {
                if oracle_executed {
                    fstats.ops_compared += 1;
                    fstats.note("derive_failed", unstable, || format!("op {i} packet {:#x}: {e:?}", op.packet()), ex);
                }
                continue;
            }
        };
        let keep_job = cfg.timing_frame == Some(frame);
        let g = WalkerGuard::install(map.guard_counts(), Box::new(|a| map.guard_load(a)))?;
        let mut op_exact = true;
        let mut compared = false;
        if let (Some(r), true) = (orec, oracle_executed) {
            // Stages the oracle has that we did not derive.
            for (slot_i, slot) in r.slots.iter().enumerate() {
                if slot.present() && !stages.iter().any(|s| usize::from(s.slot) == slot_i) {
                    op_exact = false;
                    compared = true;
                    fstats.stages_compared += 1;
                    fstats.note("stage_missing", unstable, || format!("op {} slot {slot_i} stage {}", r.ordinal, slot.stage_type), ex);
                }
            }
        }
        // The old renderer binds the pixel stage first; the vertex stage gets the push-data
        // window the pixel module leaves.
        let mut stages = stages;
        stages.sort_by_key(|s| std::cmp::Reverse(s.slot));
        let mut window_end: Option<u32> = None;
        for sd in &mut stages {
            if sd.slot != 3
                && let Some(e) = window_end
            {
                sd.push_window.1 = e;
            }
            let sd = &*sd;
            let key = ProgramKey { stage: sd.stage, user_data_count: sd.user_data.len() as u32, hash: sd.code_hash, static_state: sd.static_state.clone() };
            let key_hash = key.packed_hash();
            let oslot = orec.filter(|_| oracle_executed).map(|r| (&r.slots[usize::from(sd.slot)], r.ordinal));
            let osnap = oslot.and_then(|(_, ord)| oracle.and_then(|o| o.snaps.get(&(ord, u32::from(sd.slot)))));
            let mut diffs: Vec<Diff> = Vec::new();
            if let Some((slot, ord)) = oslot {
                compared = true;
                fstats.stages_compared += 1;
                if !slot.present() {
                    diffs.push(Diff { class: "stage_extra", detail: format!("op {ord} slot {} stage {}", sd.slot, sd.stage) });
                } else {
                    if slot.program_key_hash == key_hash {
                        fstats.keys_exact += 1;
                    } else {
                        let theirs = programs.get_key(slot.program_key_hash);
                        diffs.push(Diff { class: "program_key", detail: key_diff(&key, theirs, slot.code_hash, slot.user_data_count) });
                    }
                    if let Some(sn) = osnap {
                        if sn.user_data == sd.user_data {
                            fstats.user_data_exact += 1;
                        } else {
                            let k = sn.user_data.iter().zip(&sd.user_data).position(|(a, b)| a != b).unwrap_or(sn.user_data.len().min(sd.user_data.len()));
                            diffs.push(Diff { class: "user_data", detail: format!("len ours {} oracle {}, first diff [{k}]", sd.user_data.len(), sn.user_data.len()) });
                        }
                    }
                }
            }
            // Program lookup by our key; programs with GPU-selected calls are linked and
            // translated live (the old renderer never stores them).
            let mut function_code: Option<Vec<u32>> = None;
            let prog_plan: Arc<Plan> = match programs.get(key_hash) {
                Some(p) => p.plan,
                None => match call_plan(&mut calls, &registry, &reader, sd, &key, key_hash, programs.profile) {
                    Some((plan, code)) => {
                        function_code = Some(code);
                        fstats.live_call_links += 1;
                        plan
                    }
                    None => {
                        if oslot.is_some_and(|(s, _)| s.present()) {
                            diffs.push(Diff { class: "no_program", detail: format!("stage {} code {:016x} key {key_hash:016x}", sd.stage, sd.code_hash) });
                        }
                        finish_stage(fstats, &diffs, unstable, false, ex, orec.map_or(0, |r| r.ordinal), sd);
                        op_exact &= diffs.is_empty() || oslot.is_none();
                        continue;
                    }
                },
            };
            let req = StageRequest { user_data: &sd.user_data, shader_base: sd.code_addr, workgroup_counts: sd.workgroup_counts, indirect_args_address: sd.indirect_args };
            let hw = HeapWalk::new(&heap, &reader);
            let th = Instant::now();
            let mut result = resolve_stage(&mut scratch, &prog_plan, &key, None, Some(&reader), 0, Some(&hw), Some(&rows), &req, None);
            if let Ok(r) = &mut result {
                // FindModule over the compiled modules (known from the recipes); a call program's
                // module is compiled live: its id includes the linked function code (push data
                // at the window's start, as compute modules with buffers take it).
                r.module_id = match &function_code {
                    Some(code) => key.module_id_with_code(sd.push_window.0, &r.specialization, code).ok(),
                    None => programs.module_for(key_hash, sd.stage, sd.push_window, &r.specialization),
                };
                if sd.slot == 3 {
                    window_end = r.module_id.and_then(|m| programs.layout(m)).map(|l| l.0).filter(|&p| p != u32::MAX);
                }
            }
            let acquired = hw.acquired.load(std::sync::atomic::Ordering::Relaxed) > 0;
            if acquired {
                heap_ns += th.elapsed().as_nanos() as u64;
            }
            let answers = hw.answers();
            if let Ok(r) = &result {
                for br in &r.buffer_ranges {
                    if (br.access.written || br.access.atomic) && br.address != 0 && br.bytes <= 1 << 32 {
                        dirty.add(br.address, br.bytes);
                    }
                }
            }
            if let Some((slot, _)) = oslot.filter(|(s, _)| s.present()) {
                match &result {
                    Ok(r) => {
                        if let Some(sn) = osnap {
                            for mut d in compare(r, sn, slot.module_id) {
                                if d.class == "module_not_compiled" || d.class == "module_id" {
                                    d.detail.push_str(&format!(" window {:?}", sd.push_window));
                                }
                                diffs.push(d);
                            }
                        } else {
                            diffs.push(Diff { class: "no_oracle_snapshot", detail: String::new() });
                        }
                    }
                    Err(e) => diffs.push(Diff { class: "walk_failed", detail: e.to_string() }),
                }
            }
            if !diffs.is_empty()
                && let (Ok(r), Some(alt)) = (&result, orec.and_then(|o| cfg.alt.get(&o.ordinal)))
            {
                let (snap_hash, spec_hash) = alt[usize::from(sd.slot)];
                if xxhash_rust::xxh3::xxh3_64(&r.core) == snap_hash && xxhash_rust::xxh3::xxh3_64(&r.specialization_oracle) == spec_hash {
                    let classes: Vec<&str> = diffs.iter().map(|d| d.class).collect();
                    diffs = vec![Diff { class: "oracle_unstable_matches_other_run", detail: format!("main oracle differs in {classes:?}") }];
                }
            }
            if keep_job {
                rep.jobs.push(Job {
                    op: i,
                    plan: prog_plan.clone(),
                    user_data: sd.user_data.clone(),
                    shader_base: sd.code_addr,
                    workgroup_counts: sd.workgroup_counts,
                    indirect_args_address: sd.indirect_args,
                    heap: answers,
                });
            }
            if oslot.is_some() {
                finish_stage(fstats, &diffs, unstable, acquired, ex, orec.map_or(0, |r| r.ordinal), sd);
                op_exact &= diffs.is_empty();
            }
        }
        drop(g);
        if compared {
            fstats.ops_compared += 1;
            if op_exact {
                fstats.ops_exact += 1;
            }
        }
        if keep_job {
            rep.timing_ops += 1;
        }
    }
    rep.resolve_time = t.elapsed();
    rep.heap_time = Duration::from_nanos(heap_ns);
    rep.heap = heap.lock().unwrap().counters;
    rep.map_populated_bytes = map.populated_bytes();
    if !cfg.timing_threads.is_empty() && !rep.jobs.is_empty() {
        timing(&rep.jobs, rep.timing_ops, &map, &rows, cfg)?;
    }
    Ok(rep)
}

/// A call program's plan for this stage's inputs (created and translated on first use).
fn call_plan(
    calls: &mut HashMap<u64, Option<psvi_shader::CallProgram>>,
    registry: &Registry,
    reader: &MapReader<'_, '_>,
    sd: &StageDesc,
    key: &ProgramKey,
    key_hash: u64,
    profile: psvi_shader::HostProfile,
) -> Option<(Arc<Plan>, Vec<u32>)> {
    let cf = sd.compute?;
    let cp = calls.entry(key_hash).or_insert_with(|| {
        let map = registry.with(reader).mapping(sd.code_addr)?;
        let code = derive::code_words(&map, reader)?;
        let fields = psvi_shader::ComputeInputFields {
            threads_num: cf.threads_num,
            lds_size_dwords: cf.lds_size_dwords,
            scratch_size_dwords: cf.scratch_size_dwords,
            host_subgroup_size: cf.host_subgroup_size,
            wave_size: cf.wave_size,
            workgroup_counts: cf.workgroup_counts,
            indirect_args_address: cf.indirect_args_address,
            thread_ids_num: cf.thread_ids_num as i32,
            workgroup_register: cf.workgroup_register as i32,
            float_mode: cf.float_mode as u8,
            group_id: cf.group_id.map(|g| g as u8),
            dispatch_thread_dimensions: u8::from(cf.dispatch_thread_dimensions),
            lds_storage: u8::from(cf.lds_storage),
            tg_size_en: u8::from(cf.tg_size_en),
            ..Default::default()
        };
        let info = psvi_shader::compute_input_info(&fields).ok()?;
        let input = psvi_shader::TranslateInput {
            stage: sd.stage,
            code: &code,
            back_code: &[],
            input_info: &info,
            user_data: &sd.user_data,
            user_data_count: sd.user_data.len() as u32,
            user_data_base: 0,
            wave_size: sd.wave_size,
            shader_hash: sd.code_hash,
            static_state: &key.static_state,
        };
        psvi_shader::CallProgram::new(&input, profile).ok()
    });
    let link = cp.as_mut()?.link(&sd.user_data, sd.code_addr, reader).ok()?;
    Some((Arc::new(link.plan), link.function_code))
}

fn finish_stage(fs: &mut FrameStats, diffs: &[Diff], unstable: bool, heap: bool, ex: usize, ord: u64, sd: &StageDesc) {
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
            fs.note(d.class, unstable, || format!("op {ord} slot {} stage {} code {:016x}: {}", sd.slot, sd.stage, sd.code_hash, d.detail), ex);
        }
    }
}

fn key_diff(ours: &ProgramKey, theirs: Option<&ProgramKey>, code_hash: u64, udc: u32) -> String {
    let Some(t) = theirs else {
        return format!("oracle key unknown to store/recipes (code ours {:016x} oracle {code_hash:016x}, udc ours {} oracle {udc})", ours.hash, ours.user_data_count);
    };
    if t.stage != ours.stage || t.hash != ours.hash || t.user_data_count != ours.user_data_count {
        return format!("stage {}/{} code {:016x}/{:016x} udc {}/{}", ours.stage, t.stage, ours.hash, t.hash, ours.user_data_count, t.user_data_count);
    }
    let n = ours.static_state.len().max(t.static_state.len());
    let words: Vec<String> = (0..n)
        .filter(|&k| ours.static_state.get(k) != t.static_state.get(k))
        .take(6)
        .map(|k| format!("[{k}] {:x?}/{:x?}", ours.static_state.get(k), t.static_state.get(k)))
        .collect();
    format!("static (ours/oracle, len {}/{}): {}", ours.static_state.len(), t.static_state.len(), words.join(" "))
}

/// Replays recorded image-heap answers in order (timing without the table work).
struct RecordedHeap<'a> {
    answers: &'a [HeapAnswer],
    next: std::sync::atomic::AtomicUsize,
}

impl psvi_shader::ImageHeapSource for RecordedHeap<'_> {
    fn acquire(&self, _request: &psvi_shader::ImageHeapRequest) -> Option<psvi_shader::ImageHeapView<'_>> {
        let i = self.next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let (n, k) = self.answers.get(i)?;
        Some(psvi_shader::ImageHeapView { slots: crate::heap::FAKE_SLOTS, slot_count: *n, kinds: k })
    }
}

/// `direct`: memory is resident and unguarded: table reads dereference guest addresses directly.
fn walk_job(s: &mut WalkScratch, j: &Job, map: &GuestMap<'_>, rows: &HeapRows, direct: bool) -> bool {
    let reader = MapReader(map);
    let hs = RecordedHeap { answers: &j.heap, next: Default::default() };
    let input = psvi_shader::WalkInput {
        flags: if direct { psvi_shader::WALK_DIRECT_TABLE_READS } else { 0 },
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

fn timing(jobs: &[Job], ops: usize, map: &GuestMap<'_>, rows: &HeapRows, cfg: &RunConfig) -> Result<()> {
    let g = WalkerGuard::install(map.guard_counts(), Box::new(|a| map.guard_load(a)))?;
    let warm = Instant::now();
    let mut s = WalkScratch::new()?;
    for j in jobs {
        walk_job(&mut s, j, map, rows, false);
    }
    let warm = warm.elapsed();
    println!("TIMING ({} stage walks over {ops} ops; memory resident after a warm pass of {:.1} ms)", jobs.len(), warm.as_secs_f64() * 1e3);
    drop(g);
    println!("  -- resident, unguarded, direct table reads; image-heap answers replayed (mirror steady state) --");
    let reps = cfg.timing_repeats.max(1);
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
    println!("    per-walk us: p50 {:.2} p90 {:.2} p99 {:.2} max {:.2}", pct(0.5), pct(0.9), pct(0.99), pct(1.0));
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
