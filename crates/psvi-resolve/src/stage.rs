//! The RESOLVE stage: a serial pre-pass, a parallel per-op phase ([`crate::work`]) and a serial
//! post-pass, over batches of draws/dispatches.
//!
//! - **Pre-pass** (serial, [`ResolveStage::items`]): state snapshots -> register files (built
//!   once per snapshot), op identity, user data. Shader registrations and segments are taken in
//!   order through [`ResolveStage::register_shader`] / [`ResolveStage::add_segment`].
//! - **Parallel phase** ([`crate::work::Shared::resolve`], `&self`, one [`Worker`] per thread):
//!   derivation, program lookup, the walk and the binding output. Order-dependent answers come
//!   from read-only state: the latest image-heap answer per request and the known heap-row roots.
//! - **Post-pass** (serial, in op order): the zero-work decision of indirect dispatches (needs the
//!   GPU-written set), image-heap bookkeeping (`begin_draw`, every acquisition replayed on the
//!   real image heap (`psvi-imageheap-core`); an op whose answers differ is walked again serially), heap-row
//!   allocation, code-hash cache inserts, live call-program links (serial walks), the GPU-written
//!   set, counters, and the copy into the output segment in op order.
//!
//! Exactness: every walk input is either immutable during a batch (programs, registrations,
//! memory, register files) or replayed and compared in the post-pass (heap answers, row bits,
//! code hashes); an op whose replay differs is resolved again serially with the real state, so
//! the output equals a serial run's byte for byte. Memory must not change during a batch.
//!
//! The legacy per-op interface ([`ResolveStage::resolve_op`], old `output` types) is a batch of
//! one op on one thread.

use crate::derive::{DeriveError, HostConfig, ShaderMapping, StageDesc};
use crate::dirty::GpuDirty;
use crate::heap::{HeapAnswers, HeapSource, RowSource, RowState, Tables, heap_key, same_answer};
use crate::output::{self as old};
use crate::programs::Programs;
use crate::regs::{RegFile, SnapshotStore};
use crate::work::{CallLinker, Item, Shared, StageDetail, StageMemory, Worker, ZeroCheck};
use psvi_ir::resolved::{GuestAccess, IndirectArgs, ResolvedKind, ResolvedSegment, ShaderWork};
use psvi_ir::{Op, OpId, SegmentOutput, SnapshotId, Span32, UserDataRef};
use psvi_shader::{Plan, ProgramKey};
use rustc_hash::FxHashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

pub use crate::work::StageMemory as Memory;
pub use crate::work::indirect_offsets;

/// Per-stage detail (legacy name).
pub type StageResult = StageDetail;

/// One draw/dispatch as the scan emitted it (legacy per-op interface).
#[derive(Clone, Copy, Debug)]
pub struct OpInput<'a> {
    pub index: u32,
    pub queue: u32,
    pub op: &'a Op,
    pub snapshot: SnapshotId,
    /// The op's user-data words (all stages, `UdStage::ALL` order) and counts.
    pub user_data: &'a [u32],
    pub counts: [u8; 4],
}

/// What [`ResolveStage::resolve_op`] produced.
pub struct OpOutcome {
    /// `None`: zero-work op (the old renderer returns before the program lookup).
    pub op: Option<old::ResolvedOp>,
    pub stages: Vec<StageResult>,
    pub derive_error: Option<DeriveError>,
    /// Nanoseconds spent in walks that acquired an image heap.
    pub heap_ns: u64,
    /// The op in the contract form (a one-op segment), when it was emitted.
    pub segment: Option<ResolvedSegment>,
    /// Failed self-checks (`work::check` bits, all stages and the op-level checks).
    pub checks: u32,
}

/// Counters of a stage instance.
#[derive(Clone, Copy, Debug, Default)]
pub struct StageCounters {
    pub ops: u64,
    pub zero_work: u64,
    pub stages: u64,
    pub no_program: u64,
    pub walk_failed: u64,
    pub live_links: u64,
    /// `PSVI_WALK` counters (see `work::OpCounters`).
    pub rust_walks: u64,
    pub rust_fallback: u64,
    pub verify_compared: u64,
    pub verify_diffs: u64,
    /// Ops the post-pass walked again serially: call programs / heap or row answers that the
    /// parallel walk could not have / answers that differed on replay.
    pub serial_calls: u64,
    pub serial_unknown: u64,
    pub serial_mismatch: u64,
    /// Ops whose walk loaded memory an earlier GPU op writes (`WalkReadsGpuMemory`).
    pub gpu_dependent: u64,
    /// Indirect dispatches whose arguments read zero on the CPU but may be GPU-written: executed
    /// (through the indirect clamp) instead of skipped.
    pub zero_work_unknown: u64,
}

/// Per-op result of a batch beyond the output segment.
#[derive(Default)]
pub struct OpResult {
    /// Index of the op in the output segment (`None`: zero work, not emitted).
    pub out: Option<u32>,
    pub derive_error: Option<DeriveError>,
    pub details: Vec<StageDetail>,
    /// Failed self-checks (`work::check` bits).
    pub checks: u32,
    /// GPU-dependent ops: the walk's loads that overlap the GPU-written set (what a consumer
    /// that defers the op must bring back from the GPU before it resolves the op again).
    pub gpu_loads: Vec<psvi_ir::resolved::GuestRange>,
}

/// Call programs linked live (serial).
struct Calls<'a> {
    calls: &'a mut FxHashMap<u64, Option<psvi_shader::CallProgram>>,
    shaders: &'a FxHashMap<u64, ShaderMapping>,
    profile: psvi_shader::HostProfile,
}

impl CallLinker for Calls<'_> {
    fn link(
        &mut self,
        sd: &StageDesc,
        key: &ProgramKey,
        key_hash: u64,
        mem: &dyn StageMemory,
    ) -> Option<(Arc<Plan>, u64, Vec<u32>)> {
        let cf = sd.compute?;
        let cp = self.calls.entry(key_hash).or_insert_with(|| {
            let map = self.shaders.get(&sd.code_addr)?;
            let code = crate::derive::code_words(map, mem)?;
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
            psvi_shader::CallProgram::new(&input, self.profile).ok()
        });
        let link = cp.as_mut()?.link(&sd.user_data, sd.code_addr, mem).ok()?;
        Some((Arc::new(link.plan), link.link_id, link.function_code))
    }
}

/// Diagnostic: (op index, load address, newest write (start, end, writer index) covering it).
pub type DepRecord = (u32, u64, Option<(u64, u64, u32)>);

pub struct ResolveStage<'p> {
    programs: &'p Programs,
    pub host: HostConfig,
    snapshots: SnapshotStore,
    shaders: FxHashMap<u64, ShaderMapping>,
    hashes: FxHashMap<u64, Option<u64>>,
    /// The image heap (`psvi-imageheap-core`; owned by the post-pass, a mutex only so serial
    /// walks reach it through the translator's callback). Table changes reported through
    /// [`Self::cpu_wrote`] / [`Self::cp_wrote`] / [`Self::memory_replaced`] are applied at the
    /// next batch, with that batch's memory.
    pub heap: Mutex<psvi_imageheap_core::Mirror>,
    /// Guest ranges written since the last batch, for the heap (`[start, end)`).
    heap_changes: Vec<(u64, u64)>,
    heap_answers: HeapAnswers,
    rows: Mutex<RowState>,
    /// GPU-written ranges (only for the zero-work decision of indirect dispatches and the
    /// legacy `host_only` flags; the contract output leaves `host_only` to the plan side).
    pub dirty: GpuDirty,
    /// Pages the CPU wrote since the last op that stores through device addresses (whose
    /// targets are unknown): only bytes there are known to be what the GPU will read.
    cpu_owned: rustc_hash::FxHashSet<u64>,
    /// Pages known to hold GPU-written bytes (a GPU-side dirty-page record). `None`: every
    /// byte of a range an earlier op may write counts (bindings give ranges, not the bytes the
    /// shader stores: a compute binding can cover a whole heap).
    pub gpu_pages: Option<rustc_hash::FxHashSet<u64>>,
    calls: FxHashMap<u64, Option<psvi_shader::CallProgram>>,
    workers: Vec<Worker>,
    /// Produce the oracle-format bytes per stage (verification only).
    pub verify: bool,
    /// Guest memory is mapped, resident and unprotected: the materializer dereferences table
    /// addresses directly instead of calling the reader.
    pub direct_reads: bool,
    /// Measurement only: walks without the load list (GPU dependence is not computed; never
    /// set this where `gpu_dependent` is consumed).
    pub skip_loads: bool,
    /// Worker threads of the parallel phase (1 = the calling thread only).
    pub threads: usize,
    pub counters: StageCounters,
    /// Which walker runs (`PSVI_WALK=c|rust|verify`, read at construction; default C).
    pub walk: crate::rwalk::WalkMode,
    /// Nanoseconds in the parallel phase, in the post-pass, and in serial redos inside the
    /// post-pass (cumulative).
    pub phase_ns: [u64; 3],
    /// Frame of the last committed op (image-heap ageing by `OpId::frame`).
    last_frame: Option<psvi_ir::FrameIndex>,
    /// The current batch produces stage detail.
    detail: bool,
    /// Called with "enable" / "disable" around each post-pass (measurement hook).
    pub post_pass_hook: Option<fn(&str)>,
    /// Guest ranges no shader writes (memory class A of ARCHITECTURE §7: the command-chunk
    /// pool, whose released bytes the GPU only reads; title facts handed in by the host).
    /// Shader write ranges are clipped against them before they enter the GPU-written set, so
    /// a binding that spans the pool (a raw buffer based at the pool) does not make every
    /// constant there GPU-written. Command-processor writes are not clipped.
    pub cpu_only: Vec<(u64, u64)>,
    /// Diagnostic: every GPU write range with the writing op's index (start, end, index).
    pub write_log: Option<Vec<(u64, u64, u32)>>,
    /// Diagnostic: per GPU-dependent op, (op index, load address, newest writer covering it).
    pub dep_log: Vec<DepRecord>,
    /// Memory identity (host-provided, [`Self::set_aliases`]): the GPU-written set and the
    /// CPU-owned pages are keyed canonically, and the output carries canonical ranges / bases.
    aliases: Option<Arc<psvi_ir::alias::AliasMap>>,
    canon_scratch: Vec<(u64, u64)>,
}

impl<'p> ResolveStage<'p> {
    pub fn new(programs: &'p Programs, host: HostConfig) -> crate::Result<Self> {
        Ok(Self {
            programs,
            host,
            snapshots: SnapshotStore::default(),
            shaders: FxHashMap::default(),
            hashes: FxHashMap::default(),
            heap: Mutex::new(crate::heap::placeholder_mirror()),
            heap_changes: Vec::new(),
            heap_answers: HeapAnswers::default(),
            rows: Mutex::new(RowState::default()),
            dirty: GpuDirty::default(),
            cpu_owned: Default::default(),
            gpu_pages: None,
            calls: FxHashMap::default(),
            workers: vec![Worker::new()?],
            verify: false,
            direct_reads: false,
            skip_loads: false,
            threads: 1,
            counters: StageCounters::default(),
            phase_ns: [0; 3],
            walk: crate::rwalk::WalkMode::from_env(),
            last_frame: None,
            detail: false,
            post_pass_hook: None,
            cpu_only: Vec::new(),
            write_log: None,
            dep_log: Vec::new(),
            aliases: None,
            canon_scratch: Vec::new(),
        })
    }

    /// The guest's memory identity (offline: `psvi_guestmap::alias_map` of the capture; live:
    /// kept current from the host's mapping events). Call before the first op and again after
    /// every mapping change (a new generation); `None` or an identity map: guest addresses are
    /// the identity.
    pub fn set_aliases(&mut self, aliases: Option<Arc<psvi_ir::alias::AliasMap>>) {
        let aliases = aliases.filter(|m| !m.is_identity());
        self.dirty.set_aliases(aliases.clone());
        self.aliases = aliases;
    }

    /// The memory identity in use.
    pub fn aliases(&self) -> Option<&Arc<psvi_ir::alias::AliasMap>> {
        self.aliases.as_ref()
    }

    /// Canonical page of a guest page address (itself without aliasing).
    fn canon_page(&self, page: u64) -> u64 {
        self.aliases
            .as_ref()
            .map_or(page, |m| m.canonical_addr(page) & !0xfff)
    }

    pub fn name(&self) -> &'static str {
        "resolve"
    }

    /// A shader registration (intake event / capture record).
    pub fn register_shader(&mut self, m: ShaderMapping) {
        self.shaders.insert(m.address, m);
        self.hashes.remove(&m.address);
    }

    pub fn shader_count(&self) -> usize {
        self.shaders.len()
    }

    /// Takes the state versions and snapshots of a scan segment (before its ops are resolved).
    pub fn add_segment(&mut self, out: &SegmentOutput) {
        self.snapshots.add_segment(out);
    }

    /// A suspend point the GPU thread processed (frame boundary).
    pub fn suspend_point(&mut self) {
        self.heap_state().suspend_point();
    }

    fn heap_state(&mut self) -> &mut psvi_imageheap_core::Mirror {
        self.heap.get_mut().unwrap_or_else(|e| e.into_inner())
    }

    /// Replaces the image heap (e.g. one whose slot store is the device's slot arena, so the
    /// flattened SRTs carry real slot addresses). Call before the first op.
    pub fn set_heap(&mut self, heap: psvi_imageheap_core::Mirror) {
        self.heap = Mutex::new(heap);
        self.heap_answers.clear();
    }

    fn note_heap_pages(&mut self, pages: &[u64]) {
        for &p in pages {
            let p = p & !0xfff;
            match self.heap_changes.last_mut() {
                Some(l) if l.1 == p => l.1 = p + 0x1000,
                _ => self.heap_changes.push((p, p + 0x1000)),
            }
        }
    }

    /// Applies the table changes reported since the last batch (memory as of the batch).
    fn apply_heap_changes(&mut self, mem: &dyn StageMemory) {
        if self.heap_changes.is_empty() {
            return;
        }
        let changes = std::mem::take(&mut self.heap_changes);
        let heap = self.heap.get_mut().unwrap_or_else(|e| e.into_inner());
        for (a, b) in changes {
            let _ = heap.apply_written(a..b, &Tables(mem));
        }
    }

    /// Guest pages (4 KiB addresses) the CPU wrote since the last call.
    pub fn cpu_wrote(&mut self, pages: &[u64]) {
        self.note_heap_pages(pages);
        self.dirty.cpu_wrote_pages(pages);
        for &p in pages {
            let c = self.canon_page(p & !0xfff);
            self.cpu_owned.insert(c);
        }
    }

    /// Guest pages whose bytes changed without a CPU write (GPU results written back): the
    /// image heap re-reads them; ownership stays GPU.
    pub fn memory_replaced(&mut self, pages: &[u64]) {
        self.note_heap_pages(pages);
    }

    /// A range the command processor wrote (WRITE_DATA, DMA, COPY_DATA, labels ahead of the
    /// op in the stream). On the live path these land in guest memory only when the batch
    /// completes, after resolve: for the zero-work and GPU-dependence decisions they are
    /// GPU-written like shader stores.
    pub fn cp_wrote(&mut self, address: u64, bytes: u64) {
        if bytes != 0 {
            self.heap_changes
                .push((address, address.saturating_add(bytes)));
        }
        self.dirty.add(address, bytes);
        if let Some(log) = &mut self.write_log {
            log.push((address, address + bytes, u32::MAX));
        }
        let mut p = address & !0xfff;
        while p < address.saturating_add(bytes) {
            let c = self.canon_page(p);
            self.cpu_owned.remove(&c);
            p += 0x1000;
        }
    }

    /// Keep every snapshot (ignore the segments' retirement watermarks): for harnesses that
    /// resolve old ops again.
    pub fn keep_snapshots(&mut self, keep: bool) {
        self.snapshots.keep_all = keep;
    }

    /// (group versions, snapshots, register files) held.
    pub fn snapshot_counts(&self) -> (usize, usize, usize) {
        self.snapshots.len()
    }

    /// The register file of a snapshot (pre-pass; built once per snapshot).
    pub fn regs(&mut self, id: SnapshotId) -> Option<Arc<RegFile>> {
        self.snapshots.file(id)
    }

    /// Pre-pass: the items of a segment's draws/dispatches (`None` for other ops).
    pub fn items<'a>(&mut self, seg: &'a SegmentOutput, first_index: u32) -> Vec<Option<Item<'a>>> {
        let mut index = first_index;
        seg.ops
            .iter()
            .zip(seg.op_ids())
            .map(|(op, id)| {
                let (snapshot, r) = match op {
                    Op::Draw(d) => (d.snapshot, d.user_data),
                    Op::Dispatch(d) => (d.snapshot, d.user_data),
                    _ => return None,
                };
                let s = r.start as usize;
                let ud = seg.user_data.get(s..s + r.total() as usize).unwrap_or(&[]);
                let it = self.item(id, index, op, snapshot, ud, r);
                index += 1;
                it
            })
            .collect()
    }

    fn item<'a>(
        &mut self,
        id: OpId,
        index: u32,
        op: &'a Op,
        snapshot: SnapshotId,
        user_data: &'a [u32],
        r: UserDataRef,
    ) -> Option<Item<'a>> {
        Some(Item {
            id,
            index,
            packet: op.packet(),
            op,
            snapshot,
            regs: self.snapshots.file(snapshot)?,
            user_data,
            counts: r.counts,
        })
    }

    /// The stage on a whole scan segment with memory as of now: every op of the segment in
    /// `out` (draws/dispatches resolved, the others converted).
    pub fn run(
        &mut self,
        mem: &dyn StageMemory,
        seg: &SegmentOutput,
        first_index: u32,
        out: &mut ResolvedSegment,
    ) -> Vec<OpResult> {
        self.add_segment(seg);
        let items = self.items(seg, first_index);
        let work: Vec<Item<'_>> = items.iter().flatten().cloned().collect();
        out.begin(seg);
        let mut results = Vec::with_capacity(work.len());
        let mut wi = 0;
        // Draws/dispatches are batched; the other ops are converted in place, in order.
        let mut batch_out = ResolvedSegment::default();
        let batch = self.resolve_items(mem, &work, &mut batch_out);
        for (i, (it, id)) in items.iter().zip(seg.op_ids()).enumerate() {
            match it {
                None => {
                    out.push_scan_op_id(seg, i, id);
                }
                Some(_) => {
                    let r = &batch[wi];
                    if let Some(k) = r.out {
                        crate::merge::append_op(out, &batch_out, &batch_out.ops[k as usize]);
                    }
                    wi += 1;
                }
            }
        }
        results.extend(batch);
        results
    }

    /// Resolves a batch of items (memory must not change during the call). Ops are appended to
    /// `out` in item order (zero-work ops are not emitted; see [`OpResult::out`]).
    pub fn resolve_items(
        &mut self,
        mem: &dyn StageMemory,
        items: &[Item<'_>],
        out: &mut ResolvedSegment,
    ) -> Vec<OpResult> {
        self.resolve_items_with(mem, items, out, None)
    }

    fn resolve_items_with(
        &mut self,
        mem: &dyn StageMemory,
        items: &[Item<'_>],
        out: &mut ResolvedSegment,
        mut legacy: Option<&mut Vec<old::GuestAccess>>,
    ) -> Vec<OpResult> {
        self.apply_heap_changes(mem);
        let threads = self.threads.clamp(1, 64).min(items.len().max(1));
        while self.workers.len() < threads + 1 {
            match Worker::new() {
                Ok(w) => self.workers.push(w),
                Err(_) => break,
            }
        }
        let threads = threads.min(self.workers.len().saturating_sub(1)).max(1);
        let detail = self.verify || legacy.is_some();
        self.detail = detail;
        let t_par = std::time::Instant::now();
        // ---- parallel phase (workers 0..threads; the last worker is kept for serial redos) ----
        let heap_answers = &self.heap_answers;
        let rows_guard = self.rows.lock().unwrap_or_else(|e| e.into_inner());
        let shared = Shared {
            programs: self.programs,
            host: self.host,
            shaders: &self.shaders,
            hashes: &self.hashes,
            heap: HeapSource::Frozen(heap_answers),
            rows: RowSource::Frozen(&rows_guard),
            detail,
            oracle_bytes: self.verify,
            direct_reads: self.direct_reads,
            skip_loads: self.skip_loads,
        };
        for w in self.workers.iter_mut() {
            w.heap_ns = 0;
            walk: self.walk,
        }
        let (par, _serial) = self.workers.split_at_mut(threads);
        for w in par.iter_mut() {
            w.clear();
        }
        if threads == 1 {
            let w = &mut par[0];
            for (k, it) in items.iter().enumerate() {
                shared.resolve(w, mem, it, k as u32, None);
            }
        } else {
            let next = AtomicUsize::new(0);
            const CHUNK: usize = 8;
            std::thread::scope(|sc| {
                for w in par.iter_mut() {
                    let (shared, next) = (&shared, &next);
                    sc.spawn(move || {
                        loop {
                            let s = next.fetch_add(CHUNK, Ordering::Relaxed);
                            if s >= items.len() {
                                break;
                            }
                            for (k, it) in items.iter().enumerate().skip(s).take(CHUNK) {
                                shared.resolve(w, mem, it, k as u32, None);
                            }
                        }
                    });
                }
            });
        }
        drop(rows_guard);
        if let Some(h) = self.post_pass_hook {
            h("enable");
        }
        let t_post = std::time::Instant::now();
        self.phase_ns[0] += (t_post - t_par).as_nanos() as u64;
        // ---- post-pass, in item order ----
        let mut at: Vec<(u16, u32)> = vec![(u16::MAX, 0); items.len()];
        for (wi, w) in self.workers[..threads].iter().enumerate() {
            for (oi, o) in w.ops.iter().enumerate() {
                if let Some(slot) = at.get_mut(o.item as usize) {
                    *slot = (wi as u16, oi as u32);
                }
            }
        }
        let mut results = Vec::with_capacity(items.len());
        for (k, it) in items.iter().enumerate() {
            let (wi, oi) = at[k];
            results.push(self.commit(
                mem,
                it,
                k as u32,
                wi as usize,
                oi as usize,
                threads,
                out,
                legacy.as_deref_mut(),
            ));
        }
        self.phase_ns[1] += t_post.elapsed().as_nanos() as u64;
        if let Some(h) = self.post_pass_hook {
            h("disable");
        }
        results
    }

    /// Image-heap ageing at frame boundaries (`OpId::frame`, the scan's flip-based frame):
    /// one `suspend_point` per frame passed since the last op.
    fn age_to(&mut self, frame: psvi_ir::FrameIndex) {
        match self.last_frame {
            Some(l) if frame > l => {
                for _ in 0..(frame - l).min(64) {
                    self.heap_state().suspend_point();
                }
                self.last_frame = Some(frame);
            }
            None => self.last_frame = Some(frame),
            _ => {}
        }
    }

    /// Post-pass of one op: decisions in op order, replay of order-dependent answers, output.
    #[allow(clippy::too_many_arguments)]
    fn commit(
        &mut self,
        mem: &dyn StageMemory,
        it: &Item<'_>,
        k: u32,
        mut wi: usize,
        mut oi: usize,
        threads: usize,
        out: &mut ResolvedSegment,
        legacy: Option<&mut Vec<old::GuestAccess>>,
    ) -> OpResult {
        let mut res = OpResult::default();
        self.age_to(it.id.frame);
        let serial_w = threads; // the worker kept for serial redos
        if wi >= threads {
            // Not produced (cannot happen unless a worker failed): resolve serially.
            self.redo(mem, it, k, serial_w);
            wi = serial_w;
            oi = self.workers[wi].ops.len() - 1;
        } else if self.workers[wi].ops[oi].serial {
            // The zero-work facts do not depend on the walk; a serial redo must not walk an op
            // the post-pass then skips, so decide first.
            if self.zero_work(self.workers[wi].ops[oi].zero) {
                self.counters.zero_work += 1;
                return res;
            }
            self.counters.serial_calls += u64::from(self.workers[wi].ops[oi].stages.is_empty());
            self.counters.serial_unknown += u64::from(!self.workers[wi].ops[oi].stages.is_empty());
            self.heap_state().begin_draw();
            self.counters.ops += 1;
            self.redo(mem, it, k, serial_w);
            return self.finish(
                mem,
                it,
                serial_w,
                self.workers[serial_w].ops.len() - 1,
                out,
                legacy,
                false,
                res,
            );
        }
        if self.zero_work(self.workers[wi].ops[oi].zero) {
            self.counters.zero_work += 1;
            return res;
        }
        self.heap_state().begin_draw();
        self.counters.ops += 1;
        // Replay the heap and row acquisitions on the real state.
        let mut same = true;
        {
            let w = &self.workers[wi];
            let o = &w.ops[oi];
            let heap = self.heap.get_mut().unwrap_or_else(|e| e.into_inner());
            for e in o.heap.get(&w.heap_log) {
                let real = heap
                    .acquire(&e.request, &Tables(mem))
                    .map(|a| ((a.slot_count, a.kinds), a.slots));
                if let Some(a) = &real {
                    self.heap_answers.insert(heap_key(&e.request), a.clone());
                }
                if !same_answer(real.as_ref().map(|r| &r.0), e.answer.as_ref())
                    || real.as_ref().is_some_and(|r| r.1 != e.slots)
                {
                    same = false;
                    break;
                }
            }
            if same {
                let rows = self.rows.get_mut().unwrap_or_else(|e| e.into_inner());
                for e in o.rows.get(&w.row_log) {
                    if Some(rows.acquire(e.shader, e.source, e.count)) != e.first {
                        same = false;
                        break;
                    }
                }
            }
        }
        if !same {
            self.counters.serial_mismatch += 1;
            self.redo(mem, it, k, serial_w);
            wi = serial_w;
            oi = self.workers[wi].ops.len() - 1;
        }
        res = self.finish(mem, it, wi, oi, out, legacy, true, res);
        res
    }

    /// Resolves `it` serially on worker `w` with the real heap/row state and the call linker.
    fn redo(&mut self, mem: &dyn StageMemory, it: &Item<'_>, k: u32, w: usize) {
        let t = std::time::Instant::now();
        self.redo_inner(mem, it, k, w);
        self.phase_ns[2] += t.elapsed().as_nanos() as u64;
    }

    fn redo_inner(&mut self, mem: &dyn StageMemory, it: &Item<'_>, k: u32, w: usize) {
        let detail = self.detail;
        let mut calls = Calls {
            calls: &mut self.calls,
            shaders: &self.shaders,
            profile: self.programs.profile,
        };
        let shared = Shared {
            programs: self.programs,
            host: self.host,
            shaders: &self.shaders,
            hashes: &self.hashes,
            heap: HeapSource::Live(&self.heap, mem),
            rows: RowSource::Live(&self.rows),
            detail,
            oracle_bytes: self.verify,
            direct_reads: self.direct_reads,
            skip_loads: self.skip_loads,
        };
        let worker = &mut self.workers[w];
        if worker.ops.len() > 4096 {
            walk: self.walk,
            worker.clear();
        }
        shared.resolve(worker, mem, it, k, Some(&mut calls));
        // Answers the serial walk got are the latest ones.
        let heap = worker.ops.last().map(|o| o.heap).unwrap_or_default();
        for e in heap.get(&worker.heap_log) {
            if let Some(a) = &e.answer {
                self.heap_answers
                    .insert(heap_key(&e.request), (a.clone(), e.slots));
            }
        }
    }

    /// Zero work only from bytes known to be what the GPU reads: never from a range an earlier
    /// op writes on the GPU, nor from a page the CPU has not written since the last op that
    /// stores through device addresses (its targets are unknown). Otherwise the op executes
    /// (the GPU reads its arguments, through the indirect clamp).
    fn zero_work(&mut self, z: ZeroCheck) -> bool {
        match z {
            ZeroCheck::Works => false,
            ZeroCheck::Always => true,
            ZeroCheck::Args { address, ok, zero } => {
                if !(ok && zero) {
                    return false;
                }
                let known = !self.dirty.overlaps(address, 12)
                    && self.cpu_owned.contains(&self.canon_page(address & !0xfff))
                    && self
                        .cpu_owned
                        .contains(&self.canon_page((address + 11) & !0xfff));
                if !known {
                    self.counters.zero_work_unknown += 1;
                }
                known
            }
        }
    }

    /// Output of one op (code hashes, GPU-written set, counters, copy into `out`).
    #[allow(clippy::too_many_arguments)]
    fn finish(
        &mut self,
        _mem: &dyn StageMemory,
        it: &Item<'_>,
        wi: usize,
        oi: usize,
        out: &mut ResolvedSegment,
        legacy: Option<&mut Vec<old::GuestAccess>>,
        _parallel: bool,
        mut res: OpResult,
    ) -> OpResult {
        let w = &mut self.workers[wi];
        // Taken, not cloned (a WorkOp carries the draw state): each op is finished once.
        let o = std::mem::take(&mut w.ops[oi]);
        for &(a, h) in o.hashes.get(&w.hashes) {
            self.hashes.entry(a).or_insert(h);
        }
        self.counters.stages += u64::from(o.counters.stages);
        self.counters.no_program += u64::from(o.counters.no_program);
        self.counters.walk_failed += u64::from(o.counters.walk_failed);
        self.counters.live_links += u64::from(o.counters.live_links);
        res.derive_error = o.derive_error;
        res.checks = o.checks;
        if !o.details.is_empty() {
        self.counters.rust_walks += u64::from(o.counters.rust_walks);
        self.counters.rust_fallback += u64::from(o.counters.rust_fallback);
        self.counters.verify_compared += u64::from(o.counters.verify_compared);
        self.counters.verify_diffs += u64::from(o.counters.verify_diffs);
            let s = o.details.start as usize;
            res.details = w.details.drain(s..s + o.details.len as usize).collect();
            // Later ops' detail spans shift; detail is only used with batches the caller reads
            // op by op (legacy, verify), so fix the spans of the remaining ops.
            for later in w.ops.iter_mut().skip(oi + 1) {
                if later.details.start as usize >= s + o.details.len as usize {
                    later.details.start -= o.details.len;
                }
            }
        }
        let a = &w.arena;
        // Contract op: stages, accesses (host_only left to the plan side), reasons.
        let stages_before = out.stages.len();
        for sb in o.stages.get(&a.stages) {
            crate::merge::append_stage(out, a, sb);
        }
        let acc_before = out.accesses.len();
        let mut legacy = legacy;
        // A walk that loaded memory an earlier GPU op writes saw CPU bytes the GPU replaces:
        // its descriptors and specialization (so the module) are not known before the producer
        // completed (checked before this op's own writes enter the set).
        let gpu_pages = &self.gpu_pages;
        let in_gpu_pages = |r: &psvi_ir::resolved::GuestRange| {
            gpu_pages.as_ref().is_none_or(|p| {
                let mut a = r.address & !0xfff;
                while a < r.address + r.bytes {
                    if p.contains(&a) {
                        return true;
                    }
                    a += 0x1000;
                }
                false
            })
        };
        let gpu_dependent = !self.dirty.is_empty()
            && o.marks.get(&w.marks).iter().any(|m| {
                m.loads
                    .get(&w.loads)
                    .iter()
                    .any(|r| self.dirty.overlaps(r.address, r.bytes) && in_gpu_pages(r))
            });
        if gpu_dependent {
            self.counters.gpu_dependent += 1;
            for m in o.marks.get(&w.marks) {
                for r in m.loads.get(&w.loads) {
                    if self.dirty.overlaps(r.address, r.bytes) && in_gpu_pages(r) {
                        res.gpu_loads.push(*r);
                    }
                }
            }
            if let Some(log) = &self.write_log {
                for m in o.marks.get(&w.marks) {
                    for r in m.loads.get(&w.loads) {
                        let mut a = r.address;
                        while a < r.address + r.bytes {
                            if self.dirty.overlaps(a, 4) {
                                let wr = log.iter().rev().find(|x| x.0 < a + 4 && x.1 > a).copied();
                                self.dep_log.push((it.index, a, wr));
                            }
                            a += 4;
                        }
                    }
                }
            }
        }
        for (si, m) in o.marks.get(&w.marks).iter().enumerate() {
            let accs = m.accesses.get(&a.accesses);
            out.accesses.extend_from_slice(accs);
            if let Some(l) = legacy.as_deref_mut() {
                let slot = o.stages.get(&a.stages).get(si).map_or(0, |s| s.slot);
                for g in accs {
                    l.push(legacy_access(g, slot, &self.dirty));
                }
            }
            for r in m.writes.get(&w.writes) {
                self.dirty.add_clipped(r.address, r.bytes, &self.cpu_only);
                if let Some(log) = &mut self.write_log {
                    log.push((r.address, r.address + r.bytes, it.index));
                }
            }
            if accs
                .iter()
                .any(|g| g.write && g.usage == psvi_ir::resolved::AccessUsage::PageTable)
            {
                self.cpu_owned.clear();
            }
        }
        if let Some(ai) = o.args_access {
            let g = a.accesses[ai as usize];
            out.accesses.push(g);
            if let Some(l) = legacy {
                l.push(legacy_access(&g, 0xff, &self.dirty));
            }
        }
        // Memory identity, translated once here: canonical pieces of every access in aliased
        // memory, canonical bases of images and targets there.
        if let Some(m) = &self.aliases {
            out.alias_generation = m.generation();
            let scratch = &mut self.canon_scratch;
            for i in acc_before..out.accesses.len() {
                let g = out.accesses[i];
                // Descriptors without a real size: their first 64 MiB (what consumers bind).
                let bytes = if g.range.bytes >= 0xffff_ff00 {
                    g.range.bytes.min(64 << 20)
                } else {
                    g.range.bytes
                };
                if !m.may_alias(g.range.address, bytes) {
                    continue;
                }
                scratch.clear();
                m.canonical(g.range.address, bytes, scratch);
                out.push_canon(i, scratch);
                if let Some((k, _)) = g.image {
                    out.push_canon_base(k.address, m.canonical_addr(k.address));
                }
            }
            if let Some(t) = &o.targets {
                let mut bases: [u64; 11] = [0; 11];
                for (j, c) in t.color.iter().enumerate() {
                    if let Some(c) = c {
                        bases[j] = c.image.address;
                        if let Some((r, _)) = c.resolve {
                            bases[8] = r.address;
                        }
                    }
                }
                if let Some(d) = &t.depth {
                    bases[9] = d.image.address;
                    bases[10] = d.stencil_address;
                }
                for b in bases {
                    if b != 0 && m.may_alias(b, 1) {
                        out.push_canon_base(b, m.canonical_addr(b));
                    }
                }
            }
        }
        let reasons = o.reasons.get(&a.reasons);
        let work = ShaderWork {
            snapshot: it.snapshot,
            stages: Span32::since(&out.stages, stages_before),
            accesses: Span32::since(&out.accesses, acc_before),
            uploads: Span32::new(out.uploads.len() as u32, 0),
            indirect: (o.indirect_args != 0).then_some(IndirectArgs {
                address: o.indirect_args,
                bytes: 12,
            }),
            targets: o.targets,
            state: o.state.map(|mut st| {
                st.colors = copy_span(&mut out.color_states, &a.color_states, st.colors);
                st.vertex_buffers = copy_span(
                    &mut out.vertex_buffers,
                    &a.vertex_buffers,
                    st.vertex_buffers,
                );
                st.vertex_resources =
                    copy_span(&mut out.vertex_state, &a.vertex_state, st.vertex_resources);
                st.dynamic.viewports =
                    copy_span(&mut out.viewports, &a.viewports, st.dynamic.viewports);
                st.dynamic.clip_planes =
                    copy_span(&mut out.words, &a.words, st.dynamic.clip_planes);
                st
            }),
            gpu_dependent,
        };
        let kind = if o.dispatch {
            ResolvedKind::Dispatch(work)
        } else {
            ResolvedKind::Draw(work)
        };
        res.out = Some(out.ops.len() as u32);
        let before = out.reasons.len();
        out.reasons.extend_from_slice(reasons);
        out.ops.push(psvi_ir::resolved::ResolvedOp {
            id: it.id,
            packet: it.packet,
            kind,
            safe: out.reasons.get(before).copied(),
            reasons: Span32::since(&out.reasons, before),
        });
        res
    }

    /// Resolves one draw/dispatch (legacy interface: a batch of one, old output types).
    pub fn resolve_op(&mut self, mem: &dyn StageMemory, inp: &OpInput<'_>) -> OpOutcome {
        let mut outcome = OpOutcome {
            op: None,
            stages: Vec::new(),
            derive_error: None,
            heap_ns: 0,
            segment: None,
            checks: 0,
        };
        let r = UserDataRef {
            start: 0,
            counts: inp.counts,
        };
        let Some(item) = self.item(
            OpId::new(0, inp.index, inp.queue, 0),
            inp.index,
            inp.op,
            inp.snapshot,
            inp.user_data,
            r,
        ) else {
            outcome.derive_error = Some(DeriveError::Unsupported("unknown snapshot"));
            return outcome;
        };
        let threads = std::mem::replace(&mut self.threads, 1);
        let mut seg = ResolvedSegment::default();
        let mut accesses = Vec::new();
        let mut res = self.resolve_items_with(
            mem,
            std::slice::from_ref(&item),
            &mut seg,
            Some(&mut accesses),
        );
        self.threads = threads;
        outcome.heap_ns = self.workers.iter().map(|w| w.heap_ns).sum();
        let Some(r) = res.pop() else {
            return outcome;
        };
        outcome.derive_error = r.derive_error;
        outcome.stages = r.details;
        outcome.checks = r.checks;
        let Some(k) = r.out else {
            return outcome;
        };
        let op = &seg.ops[k as usize];
        let mut rop = crate::merge::legacy_op(&seg, op, inp.index, inp.queue);
        if let (Op::Draw(d), None) = (inp.op, &outcome.derive_error) {
            legacy_targets(&item.regs, &mut accesses);
            rop.class = old::OpClass::Draw {
                indirect: matches!(
                    d.kind,
                    psvi_ir::DrawKind::Indirect { .. } | psvi_ir::DrawKind::IndexIndirect { .. }
                ),
            };
        }
        for st in &outcome.stages {
            if let Some(b) = rop.stages.iter_mut().find(|b| b.slot == st.desc.slot) {
                b.workgroup_counts = st.desc.workgroup_counts;
                b.indirect_args = st.desc.indirect_args;
            }
        }
        rop.uploads = accesses
            .iter()
            .filter(|a| a.host_only)
            .map(|a| a.range)
            .collect();
        rop.uploads.sort_by_key(|r| r.address);
        rop.uploads.dedup();
        rop.accesses = accesses;
        if let Some(e) = &outcome.derive_error {
            rop.unresolved
                .push(old::Unresolved::Derive(format!("{e:?}")));
        }
        for st in &outcome.stages {
            match &st.walk {
                None => rop.unresolved.push(old::Unresolved::NoProgram {
                    stage: st.desc.stage,
                    code_hash: st.desc.code_hash,
                }),
                Some(Err(e)) => rop.unresolved.push(old::Unresolved::WalkFailed {
                    slot: st.desc.slot,
                    reason: e.clone(),
                }),
                Some(Ok(_)) => {}
            }
        }
        outcome.op = Some(rop);
        outcome.segment = Some(seg);
        outcome
    }
}

fn legacy_access(g: &GuestAccess, slot: u8, dirty: &GpuDirty) -> old::GuestAccess {
    use psvi_ir::resolved::AccessUsage as U;
    let usage = match g.usage {
        U::UniformBuffer | U::StorageBuffer => old::Usage::Buffer,
        U::Sampled | U::StorageImage | U::ImageHeap => old::Usage::Image,
        U::Vertex => old::Usage::Vertex,
        U::Index => old::Usage::Index,
        U::IndirectArgs | U::PageTable => old::Usage::IndirectArgs,
    };
    old::GuestAccess {
        range: old::GuestRange {
            address: g.range.address,
            bytes: g.range.bytes,
        },
        read: g.read,
        write: g.write,
        usage,
        slot,
        host_only: !g.write && !dirty.overlaps(g.range.address, g.range.bytes),
        image: g.image.map(|(_, w)| {
            [
                u16::from(w.mip_base),
                u16::from(w.mip_count),
                w.layer_base,
                w.layer_count,
            ]
        }),
    }
}

fn legacy_targets(f: &RegFile, out: &mut Vec<old::GuestAccess>) {
    let mask = f.cx(crate::derive::reg::CB_TARGET_MASK);
    for slot in 0..8usize {
        if (mask >> (slot * 4)) & 0xf == 0 {
            continue;
        }
        let Some(t) = psvi_desc::target::ColorTarget::decode(&f.cx, slot) else {
            continue;
        };
        if t.is_disabled() {
            continue;
        }
        let bpe = t
            .format(true)
            .and_then(|(_, g)| g.info())
            .map_or(4, |i| u64::from(i.element_bytes));
        let bytes = u64::from(t.width) * u64::from(t.height) * bpe * u64::from(t.depth.max(1));
        out.push(old::GuestAccess {
            range: old::GuestRange {
                address: t.base,
                bytes,
            },
            read: false,
            write: true,
            usage: old::Usage::ColorTarget,
            slot: 0xff,
            host_only: false,
            image: Some([
                t.mip_level as u16,
                1,
                t.slice_start as u16,
                (t.slice_max.saturating_sub(t.slice_start) + 1) as u16,
            ]),
        });
    }
    let d = psvi_desc::target::DepthTarget::decode(&f.cx);
    if !d.is_disabled() {
        let bpe = if d.z_format == 1 { 2 } else { 4 };
        let bytes = u64::from(d.width) * u64::from(d.height) * bpe;
        out.push(old::GuestAccess {
            range: old::GuestRange {
                address: if d.z_write != 0 { d.z_write } else { d.z_read },
                bytes,
            },
            read: true,
            write: !d.z_read_only,
            usage: old::Usage::DepthTarget,
            slot: 0xff,
            host_only: false,
            image: Some([0, 1, 0, 1]),
        });
    }
}

fn copy_span<T: Clone>(dst: &mut Vec<T>, src: &[T], s: Span32) -> Span32 {
    let before = dst.len();
    dst.extend_from_slice(s.get(src));
    Span32::since(dst, before)
}
