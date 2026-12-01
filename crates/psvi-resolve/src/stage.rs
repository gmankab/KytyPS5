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
use crate::post::{Emit, View, WriteIndex};
use crate::programs::Programs;
use crate::regs::{RegFile, SnapshotStore};
use crate::work::{
    CallLinker, Item, PostFacts, Shared, StageDetail, StageMemory, Worker, ZeroCheck,
};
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
    /// A uniform-fill dispatch the reference consumes instead of executing (`crate::fill`).
    pub fill: Option<crate::fill::ComputeFill>,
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
    /// Stages whose program was translated live / whose live module could not be emitted.
    pub live_programs: u64,
    pub live_emit_failed: u64,
    pub live_new_spec: u64,
    pub variant_stages: u64,
    /// Walk-cache hits / C plans loaded for a cached program's C fallback.
    pub cache_hits: u64,
    pub cache_plan_loads: u64,
    /// Stages not ready: a stored program's plan, lowering or module facts still loading on
    /// the first-sight loader.
    pub first_sight_pending: u64,
    /// Command-processor writes with CPU-known data (not GPU-written).
    pub cp_known: u64,
    /// CP overlay entries collected from scan segments.
    pub cp_overlay_entries: u64,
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
    /// Thread-dimension dispatches whose arguments, read on the CPU, are GPU-written at the
    /// op's point of the stream (counted in `gpu_dependent` too).
    pub gpu_dependent_args: u64,
    /// Ops in `gpu_dependent` that only a device-address writer's wildcard flags (no load
    /// overlaps a known write range); the rest (`gpu_dependent - gpu_dependent_ptw`) are
    /// flagged by write ranges.
    pub gpu_dependent_ptw: u64,
    /// Ops whose device-address writes entered the GPU-written set as the wildcard.
    pub pt_wildcards: u64,
    /// Stages with device-address write use by bound ([`crate::work::PtReach`]): unbounded /
    /// bounded by module facts / without a module.
    pub pt_unbounded: u64,
    pub pt_bounded: u64,
    pub pt_no_module: u64,
    /// Written stray V#s entered with their capped range / write ranges clipped to the binding
    /// cap.
    pub stray_capped: u64,
    pub writes_capped: u64,
}

/// End of the "all guest memory" range a device-address writer is given (48-bit GPU VA).
const PT_WILDCARD_END: u64 = 1 << 48;

/// The wildcard of a device-address writer as canonical pieces: all GPU memory
/// `[0, PT_WILDCARD_END)` except the CPU-only ranges (no shader writes them, as for bound
/// writes). A CPU-only range in aliased memory is not cut out (its other addresses are not
/// covered by the fact).
fn wildcard_pieces(
    aliases: Option<&psvi_ir::alias::AliasMap>,
    cpu_only: &[(u64, u64)],
    out: &mut Vec<(u64, u64)>,
) {
    let mut holes: Vec<(u64, u64)> = cpu_only
        .iter()
        .copied()
        .filter(|&(a, b)| a < b && aliases.is_none_or(|m| !m.may_alias(a, b - a)))
        .collect();
    holes.sort_unstable();
    let mut at = 0u64;
    for (a, b) in holes {
        if a > at {
            out.push((at, a.min(PT_WILDCARD_END)));
        }
        at = at.max(b);
        if at >= PT_WILDCARD_END {
            return;
        }
    }
    out.push((at, PT_WILDCARD_END));
}

/// Where the data of a command-processor write comes from ([`ResolveStage::cp_wrote_applied`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CpData {
    /// In the packet (immediate data, fill value): known at release.
    Known,
    /// Copied from guest memory at `src` (GPU-written iff the source is).
    Copy { src: u64 },
    /// Produced by the GPU (timestamp, query result, unknown source).
    Gpu,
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
    /// A uniform-fill dispatch the reference consumes instead of executing (`crate::fill`).
    pub fill: Option<crate::fill::ComputeFill>,
    /// GPU-dependent ops: the walk's loads that overlap the GPU-written set (what a consumer
    /// that defers the op must bring back from the GPU before it resolves the op again).
    pub gpu_loads: Vec<psvi_ir::resolved::GuestRange>,
    /// With [`ResolveStage::keep_walk`]: every load of the walk inside the GPU-page filter
    /// (guest ranges, walk order), whether or not it overlapped the GPU-written set. A consumer
    /// that defers ops judges the walk against its own, stream-ordered set with these.
    pub loads: Vec<psvi_ir::resolved::GuestRange>,
    /// With [`ResolveStage::keep_walk`]: the canonical ranges `(start, end)` this walk's writes
    /// added to the GPU-written set ([`ResolveStage::dirty`]).
    pub writes: Vec<(u64, u64)>,
}

/// A call program's translation for the serial linker: done, or (background mode) still
/// running on the translator pool.
enum CallCell {
    Ready(Option<psvi_shader::CallProgram>),
    /// The pool job's result once it is done (`Some(None)`: the translation failed).
    Pending(Arc<std::sync::Mutex<Option<Option<psvi_shader::CallProgram>>>>),
}

/// Call programs linked live (serial).
struct Calls<'a> {
    calls: &'a mut FxHashMap<u64, CallCell>,
    shaders: &'a FxHashMap<u64, ShaderMapping>,
    profile: psvi_shader::HostProfile,
    /// Background mode (a translator pool): a call program's translation runs there, not on
    /// the serial (render) thread; its stages are not ready until it is done.
    live: &'a crate::live::Live,
}

/// The owned input of a call program's translation.
struct CallInput {
    stage: u32,
    code: Vec<u32>,
    info: Vec<u8>,
    user_data: Vec<u32>,
    wave_size: u32,
    shader_hash: u64,
    static_state: Vec<u32>,
    flags: u32,
}

impl CallInput {
    fn translate(&self, profile: psvi_shader::HostProfile) -> Option<psvi_shader::CallProgram> {
        let input = psvi_shader::TranslateInput {
            stage: self.stage,
            code: &self.code,
            back_code: &[],
            input_info: &self.info,
            user_data: &self.user_data,
            user_data_count: self.user_data.len() as u32,
            user_data_base: 0,
            wave_size: self.wave_size,
            shader_hash: self.shader_hash,
            static_state: &self.static_state,
        };
        psvi_shader::CallProgram::new_flags(&input, self.flags, profile).ok()
    }
}

impl Calls<'_> {
    /// The translated call program of `entry`, translating it on first use from `input` (read
    /// on this thread; background mode: translated on the translator pool, `None` until done).
    fn program(
        &mut self,
        entry: u64,
        input: impl FnOnce() -> Option<CallInput>,
    ) -> Option<&mut psvi_shader::CallProgram> {
        if let Some(CallCell::Pending(slot)) = self.calls.get(&entry) {
            let done = slot.lock().unwrap_or_else(|e| e.into_inner()).take();
            match done {
                Some(cp) => {
                    self.calls.insert(entry, CallCell::Ready(cp));
                }
                None => {
                    self.live.note_not_ready();
                    return None;
                }
            }
        }
        if !self.calls.contains_key(&entry) {
            let cell = match input() {
                None => CallCell::Ready(None),
                Some(input) if self.live.background() => {
                    let slot = Arc::new(std::sync::Mutex::new(None));
                    let (job_slot, profile) = (Arc::clone(&slot), self.profile);
                    let queued = self.live.spawn(Box::new(move || {
                        let cp = input.translate(profile);
                        *job_slot.lock().unwrap_or_else(|e| e.into_inner()) = Some(cp);
                    }));
                    if queued {
                        self.calls.insert(entry, CallCell::Pending(slot));
                        self.live.note_not_ready();
                        return None;
                    }
                    // (The pool stopped: as a failed translation.)
                    CallCell::Ready(None)
                }
                Some(input) => CallCell::Ready(input.translate(self.profile)),
            };
            self.calls.insert(entry, cell);
        }
        match self.calls.get_mut(&entry) {
            Some(CallCell::Ready(Some(cp))) => Some(cp),
            _ => None,
        }
    }
}

impl CallLinker for Calls<'_> {
    fn link(
        &mut self,
        sd: &StageDesc,
        key: &ProgramKey,
        key_hash: u64,
        flags: u32,
        mem: &dyn StageMemory,
    ) -> Option<(Arc<Plan>, u64, Vec<u32>)> {
        let cf = sd.compute?;
        // (Variants live under their own entry.)
        let entry = key_hash ^ (u64::from(flags) << 56);
        let shaders = self.shaders;
        // The guest code is read here (the memory view is this thread's).
        let cp = self.program(entry, || {
            let map = shaders.get(&sd.code_addr)?;
            Some(CallInput {
                stage: sd.stage,
                code: crate::derive::code_words(map, mem)?,
                info: cf.input_info().ok()?,
                user_data: sd.user_data.clone(),
                wave_size: sd.wave_size,
                shader_hash: sd.code_hash,
                static_state: key.static_state.clone(),
                flags,
            })
        })?;
        let link = cp.link(&sd.user_data, sd.code_addr, mem).ok()?;
        Some((Arc::new(link.plan), link.link_id, link.function_code))
    }
}

#[cfg(test)]
mod call_tests {
    use super::*;

    /// `s_endpgm` compute: no GPU-selected calls, so its call-program translation fails.
    fn endpgm() -> CallInput {
        let f = psvi_shader::ComputeInputFields {
            threads_num: [64, 1, 1],
            wave_size: 64,
            host_subgroup_size: 64,
            ..Default::default()
        };
        CallInput {
            stage: 3,
            code: vec![0xbf81_0000],
            info: psvi_shader::compute_input_info(&f).unwrap(),
            user_data: Vec::new(),
            wave_size: 64,
            shader_hash: 0x5701e,
            static_state: vec![64, 1],
            flags: 0,
        }
    }

    #[test]
    fn background_call_translations_run_on_the_pool() {
        if !psvi_shader::available() {
            eprintln!("SKIP: psvi-shader built against the stub (set KYTY_SHADER_LIB_DIR)");
            return;
        }
        let _ = psvi_shader::init(false, true);
        let shaders = FxHashMap::default();
        let mut map = FxHashMap::default();
        let mut live = crate::live::Live::default();
        live.set_background(1);
        let profile = psvi_shader::default_profile();
        let mut calls = Calls {
            calls: &mut map,
            shaders: &shaders,
            profile,
            live: &live,
        };
        // Queued, not translated here; the input is read once.
        let mut reads = 0;
        assert!(
            calls
                .program(7, || {
                    reads += 1;
                    Some(endpgm())
                })
                .is_none()
        );
        assert!(matches!(calls.calls.get(&7), Some(CallCell::Pending(_))));
        let t = std::time::Instant::now();
        while matches!(calls.calls.get(&7), Some(CallCell::Pending(_))) {
            assert!(t.elapsed().as_secs() < 60, "the pool never translated");
            assert!(
                calls
                    .program(7, || {
                        reads += 1;
                        None
                    })
                    .is_none()
            );
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        assert_eq!(reads, 1);
        // Its answer is the calling thread's: no call program.
        let sync = endpgm().translate(profile).is_some();
        assert!(matches!(calls.calls.get(&7), Some(CallCell::Ready(cp)) if cp.is_some() == sync));
        assert!(live.stats().not_ready >= 1);
        // Without a pool: translated on the calling thread at once.
        let plain = crate::live::Live::default();
        let mut map2 = FxHashMap::default();
        let mut c2 = Calls {
            calls: &mut map2,
            shaders: &shaders,
            profile,
            live: &plain,
        };
        assert_eq!(c2.program(7, || Some(endpgm())).is_some(), sync);
        assert!(matches!(c2.calls.get(&7), Some(CallCell::Ready(_))));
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
    calls: FxHashMap<u64, CallCell>,
    workers: Vec<Worker>,
    /// Produce the oracle-format bytes per stage (verification only).
    pub verify: bool,
    /// Guest memory is mapped, resident and unprotected: the materializer dereferences table
    /// addresses directly instead of calling the reader.
    pub direct_reads: bool,
    /// Measurement only: walks without the load list (GPU dependence is not computed; never
    /// set this where `gpu_dependent` is consumed).
    pub skip_loads: bool,
    /// Which walker runs (`PSVI_WALK=c|rust|verify`, read at construction; default C).
    pub walk: crate::rwalk::WalkMode,
    /// Worker threads of the parallel phase (1 = the calling thread only).
    pub threads: usize,
    pub counters: StageCounters,
    /// Nanoseconds in the parallel phase, in the post-pass, and in serial redos inside the
    /// post-pass (cumulative).
    pub phase_ns: [u64; 3],
    /// Frame of the last committed op (image-heap ageing by `OpId::frame`).
    last_frame: Option<psvi_ir::FrameIndex>,
    /// The current batch produces stage detail.
    detail: bool,
    /// Called with "enable" / "disable" around each post-pass (measurement hook).
    pub post_pass_hook: Option<fn(&str)>,
    /// With [`Self::post_pass_hook`]: count only the serial parts of the restructured
    /// post-pass (sweep, write index, GPU-written set update, the final concatenation of the
    /// per-thread segments), not the output work done on the calling thread or the workers.
    pub post_hook_serial_only: bool,
    /// With [`Self::post_hook_serial_only`]: leave the serial redos (walks) out as well.
    pub post_hook_no_redo: bool,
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
    /// Use the serial post-pass of earlier versions for every batch (`PSVI_RESOLVE_SERIAL_POST=1`
    /// at construction; reference for the restructured one, which detail / legacy / write-log
    /// batches use anyway).
    pub serial_post: bool,
    /// The current batch uses the restructured post-pass (facts from the parallel phase).
    fast_post: bool,
    /// Every stage with a page-table write access counts as writing all guest memory, also
    /// those whose module facts bound it and those without a module
    /// (`PSVI_RESOLVE_PT_WRITES=all` at construction; measurement of the most conservative
    /// rule). Without it the wildcard goes in for unbounded device-address writers only
    /// ([`crate::work::PtReach::Unbounded`]: address writes, or facts unknown).
    pub pt_writes_everywhere: bool,
    /// Indices into the batch's write list of the wildcard pieces (fast post-pass).
    batch_wild: Vec<usize>,
    /// Results carry every load and every write of the walk ([`OpResult::loads`],
    /// [`OpResult::writes`]); off by default (the deferred resolve of the live entry sets it).
    pub keep_walk: bool,
    /// A CPU write to a page clears the page's GPU-written state (off by default since
    /// 2026-11-29; `PSVI_RESOLVE_CPU_CLEARS=1` at construction turns it on): a CPU write after
    /// the release does not order the GPU's writes before it, and page-level records cleared
    /// bytes the CPU never wrote (58 unflagged stages with stale descriptors on psvi-gold-1b
    /// frame 0, now 0).
    pub cpu_writes_clear_gpu: bool,
    /// Command-processor data writes are overlaid on the walk's memory view in stream order
    /// (`crate::overlay`; live path: they land in guest memory only at completion).
    /// `PSVI_RESOLVE_CP_OVERLAY=1` at construction, or set before the first segment.
    pub cp_overlay: bool,
    /// Background plan prewarm (`crate::prewarm`; `None`: off).
    pub prewarm: Option<Arc<crate::prewarm::Prewarm>>,
    prewarm_new: Vec<u64>,
    ov_pending: Vec<crate::overlay::OvEntry>,
    ov_settled: crate::overlay::Settled,
    ov_trust: crate::overlay::Settled,
    windex: WriteIndex,
    locals: Vec<ResolvedSegment>,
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
            walk: crate::rwalk::WalkMode::from_env(),
            threads: 1,
            counters: StageCounters::default(),
            phase_ns: [0; 3],
            last_frame: None,
            detail: false,
            post_pass_hook: None,
            post_hook_serial_only: false,
            post_hook_no_redo: false,
            cpu_only: Vec::new(),
            write_log: None,
            dep_log: Vec::new(),
            aliases: None,
            canon_scratch: Vec::new(),
            serial_post: std::env::var_os("PSVI_RESOLVE_SERIAL_POST").is_some(),
            fast_post: false,
            cpu_writes_clear_gpu: std::env::var("PSVI_RESOLVE_CPU_CLEARS").as_deref() == Ok("1"),
            cp_overlay: std::env::var("PSVI_RESOLVE_CP_OVERLAY").as_deref() == Ok("1"),
            prewarm: None,
            prewarm_new: Vec::new(),
            ov_pending: Vec::new(),
            ov_settled: Default::default(),
            ov_trust: Default::default(),
            pt_writes_everywhere: std::env::var("PSVI_RESOLVE_PT_WRITES").as_deref() == Ok("all"),
            batch_wild: Vec::new(),
            keep_walk: false,
            windex: WriteIndex::default(),
            locals: Vec::new(),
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

    /// The programs this stage resolves with (store, recipes, live translations and their
    /// module table: [`Programs::live_module`]).
    pub fn programs(&self) -> &'p Programs {
        self.programs
    }

    /// A shader registration (intake event / capture record).
    pub fn register_shader(&mut self, m: ShaderMapping) {
        self.shaders.insert(m.address, m);
        self.hashes.remove(&m.address);
        if self.prewarm.is_some() {
            self.prewarm_new.push(m.address);
        }
    }

    /// Queues the programs of the shaders registered since the last call on the prewarm pool
    /// (most recently registered first); code hashes from `mem`. Called at every batch start;
    /// a host may call it right after a burst of registrations.
    pub fn prewarm_registered(&mut self, mem: &dyn StageMemory) {
        let Some(pool) = self.prewarm.clone() else {
            return;
        };
        let mut keys = Vec::new();
        for a in std::mem::take(&mut self.prewarm_new).into_iter().rev() {
            let h = match self.hashes.get(&a) {
                Some(h) => *h,
                None => {
                    let h = self
                        .shaders
                        .get(&a)
                        .and_then(|m| crate::derive::compute_code_hash(m, mem));
                    self.hashes.insert(a, h);
                    h
                }
            };
            if let Some(h) = h {
                keys.extend_from_slice(self.programs.keys_of_code(h));
            }
        }
        pool.push_front(&keys);
    }

    pub fn shader_count(&self) -> usize {
        self.shaders.len()
    }

    /// Takes the state versions and snapshots of a scan segment (before its ops are resolved).
    pub fn add_segment(&mut self, out: &SegmentOutput) {
        self.snapshots.add_segment(out);
        if self.cp_overlay {
            let v = crate::overlay::collect(out);
            if let Some(t) = std::env::var("PSVI_OV_TRACE")
                .ok()
                .and_then(|x| u64::from_str_radix(x.trim_start_matches("0x"), 16).ok())
            {
                for e in v.iter().filter(|e| e.address <= t && t < e.end()) {
                    eprintln!(
                        "OVTRACE entry pos {:?} {:#x}+{}",
                        e.pos,
                        e.address,
                        e.data.len()
                    );
                }
            }
            self.counters.cp_overlay_entries += v.len() as u64;
            self.ov_pending.extend(v);
        }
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
        if self.cpu_writes_clear_gpu {
            self.dirty.cpu_wrote_pages(pages);
        }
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
    ///
    /// Returns whether the range entered the GPU-written set (false: its data is known
    /// through the overlay).
    pub fn cp_wrote(&mut self, address: u64, bytes: u64) -> bool {
        if bytes != 0 {
            self.heap_changes
                .push((address, address.saturating_add(bytes)));
        }
        // With the overlay its data writes are known (walks read them in stream order).
        if self.cp_overlay {
            let mut rest = Vec::new();
            crate::overlay::uncovered(
                &self.ov_settled,
                &self.ov_pending,
                (u32::MAX, u32::MAX),
                address,
                bytes,
                &mut rest,
            );
            if rest.is_empty() {
                self.counters.cp_known += 1;
                return false;
            }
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
        true
    }

    /// A command-processor write whose bytes the caller's memory view ALREADY holds (applied
    /// in stream order before the next op, as the offline drives do), by where its data comes
    /// from. Data in the packet (WRITE_DATA, RELEASE_MEM immediate data, DMA fill) and copies
    /// from memory no earlier GPU op writes are known when the commands are released: the
    /// range is not GPU-written (and bytes it overwrites stop being GPU-written). A copy from
    /// GPU-written memory, or data the GPU produces (timestamps, query results), is
    /// GPU-written as with [`Self::cp_wrote`]. A view that does NOT hold the bytes (the live
    /// path: they land at completion) must keep using [`Self::cp_wrote`].
    ///
    /// Returns `Some(true)` when the range entered the GPU-written set, `Some(false)` when it
    /// left it, `None` when the set did not change.
    pub fn cp_wrote_applied(&mut self, address: u64, bytes: u64, data: CpData) -> Option<bool> {
        let gpu = match data {
            CpData::Known => false,
            CpData::Gpu => true,
            CpData::Copy { src } => self.dirty.overlaps(src, bytes),
        };
        if gpu {
            return self.cp_wrote(address, bytes).then_some(true);
        }
        self.counters.cp_known += 1;
        if bytes != 0 {
            self.heap_changes
                .push((address, address.saturating_add(bytes)));
        }
        self.dirty.remove(address, bytes);
        if let Some(log) = &mut self.write_log {
            log.push((address, address + bytes, u32::MAX - 1));
        }
        // (CPU-owned pages: unchanged; the zero-work decision stays as conservative as before.)
        let mut p = address & !0xfff;
        while p < address.saturating_add(bytes) {
            let c = self.canon_page(p);
            self.cpu_owned.remove(&c);
            p += 0x1000;
        }
        Some(false)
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
        legacy: Option<&mut Vec<old::GuestAccess>>,
    ) -> Vec<OpResult> {
        if !self.prewarm_new.is_empty() {
            self.prewarm_registered(mem);
        }
        let r = self.resolve_items_inner(mem, items, out, legacy);
        // Overlay entries before every op still to come become settled bytes.
        if let Some(last) = items.iter().map(|it| (it.id.segment, it.id.op)).max()
            && !self.ov_pending.is_empty()
        {
            let (done, rest): (Vec<_>, Vec<_>) = std::mem::take(&mut self.ov_pending)
                .into_iter()
                .partition(|e| e.pos <= last);
            for e in done {
                self.ov_settled.insert(e.address, &e.data);
                if e.trusted {
                    self.ov_trust.insert(e.address, &e.data);
                } else {
                    self.ov_trust.remove(e.address, e.end());
                }
            }
            self.ov_pending = rest;
        }
        r
    }

    /// Removes overlay bytes in `[a, b)` written by entries positioned before `writer` (a
    /// shader write committed over them: the bytes are the GPU's again).
    fn cut_overlay(&mut self, a: u64, b: u64, writer: (u32, u32)) {
        if !self.cp_overlay || a >= b {
            return;
        }
        // The bytes stay the walks' view; they stop being CPU-known.
        self.ov_trust.remove(a, b);
        for e in self.ov_pending.iter_mut() {
            if e.pos < writer && e.address < b && a < e.end() {
                e.trusted = false;
            }
        }
    }

    /// The consumer's report that the real command-processor writes of every segment up to
    /// `segment` (seq) have landed in guest memory: their overlay entries are dropped (the
    /// settled bytes are dropped wholesale when nothing is pending before it).
    pub fn retire_cp_overlay(&mut self, segment: u32) {
        self.ov_pending.retain(|e| e.pos.0 > segment);
        if self.ov_pending.is_empty() {
            self.ov_settled = Default::default();
            self.ov_trust = Default::default();
        }
    }

    /// Overlay size (settled intervals, pending entries).
    pub fn cp_overlay_len(&self) -> (usize, usize) {
        (self.ov_settled.len(), self.ov_pending.len())
    }

    fn resolve_items_inner(
        &mut self,
        mem: &dyn StageMemory,
        items: &[Item<'_>],
        out: &mut ResolvedSegment,
        mut legacy: Option<&mut Vec<old::GuestAccess>>,
    ) -> Vec<OpResult> {
        // CP overlay writes that became visible: the image heap re-reads those tables through
        // the overlay (as of the batch's first op).
        let first = items.iter().map(|it| (it.id.segment, it.id.op)).min();
        if self.cp_overlay
            && let Some(first) = first
        {
            // Copies that became visible: data from the source as of the copy, if CPU-known.
            for k in 0..self.ov_pending.len() {
                let e = &self.ov_pending[k];
                let Some((src, n)) = e.copy.filter(|_| e.pos < first) else {
                    continue;
                };
                let pos = e.pos;
                let mut pieces = Vec::new();
                crate::overlay::uncovered(
                    &self.ov_trust,
                    &self.ov_pending,
                    pos,
                    src,
                    u64::from(n),
                    &mut pieces,
                );
                let gpu = pieces.iter().any(|&(a, b)| self.dirty.overlaps(a, b));
                let mut data = vec![0u8; n as usize];
                let ok = !gpu && {
                    let view = crate::overlay::OverlayMem {
                        inner: mem,
                        settled: &self.ov_settled,
                        entries: &self.ov_pending,
                        upto: pos,
                    };
                    crate::derive::GuestBytes::read(&view, src, &mut data)
                };
                let e = &mut self.ov_pending[k];
                e.copy = None;
                if ok {
                    e.data = data;
                }
            }
            for e in self.ov_pending.iter_mut() {
                if !e.heaped && e.pos < first {
                    e.heaped = true;
                    self.heap_changes.push((e.address, e.end()));
                }
            }
            let ovm = crate::overlay::OverlayMem {
                inner: mem,
                settled: &self.ov_settled,
                entries: &self.ov_pending,
                upto: first,
            };
            if !self.heap_changes.is_empty() {
                let changes = std::mem::take(&mut self.heap_changes);
                let heap = self.heap.get_mut().unwrap_or_else(|e| e.into_inner());
                for (a, b) in changes {
                    let _ = heap.apply_written(a..b, &Tables(&ovm));
                }
            }
        }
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
        let fast_post = !detail && self.write_log.is_none() && !self.serial_post;
        self.fast_post = fast_post;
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
            walk: self.walk,
            post: fast_post.then(|| PostFacts {
                aliases: self.aliases.as_deref(),
                dirty: &self.dirty,
                gpu_pages: self.gpu_pages.as_ref(),
                cpu_only: &self.cpu_only,
            }),
            overlay: self.cp_overlay.then_some(crate::overlay::OvRefs {
                settled: &self.ov_settled,
                trust: &self.ov_trust,
                pending: &self.ov_pending,
            }),
        };
        for w in self.workers.iter_mut() {
            w.heap_ns = 0;
        }
        let (par, serial) = self.workers.split_at_mut(threads);
        for w in par.iter_mut() {
            w.clear();
        }
        if fast_post {
            // Serial redos stay referenced until the output phase.
            if let Some(w) = serial.first_mut() {
                w.clear();
            }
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
        if fast_post {
            self.post_fast(mem, items, &at, threads, out, &mut results);
            self.phase_ns[1] += t_post.elapsed().as_nanos() as u64;
            if let Some(h) = self.post_pass_hook {
                h("disable");
            }
            return results;
        }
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

    /// The restructured post-pass: a serial sweep in item order over compact per-op facts
    /// (zero work, heap / row replay and serial redos, code hashes, CPU-owned pages, the list
    /// of emitted writes), then GPU dependence and the output in parallel.
    fn post_fast(
        &mut self,
        mem: &dyn StageMemory,
        items: &[Item<'_>],
        at: &[(u16, u32)],
        threads: usize,
        out: &mut ResolvedSegment,
        results: &mut Vec<OpResult>,
    ) {
        let mut emits: Vec<Emit> = Vec::with_capacity(items.len());
        let mut bw: Vec<(u64, u64, u32)> = Vec::new();
        let mut zw = ZeroWork::default();
        self.batch_wild.clear();
        // The diagnostic split needs the ranges-only view when a wildcard is in the set (batch
        // start) or enters it in this batch.
        let split_at_start = self.dirty.has_wildcard();
        for (k, it) in items.iter().enumerate() {
            let (wi, oi) = at[k];
            let r = self.sweep_one(
                mem,
                it,
                k as u32,
                wi as usize,
                oi as usize,
                threads,
                &mut emits,
                &mut bw,
                &mut zw,
            );
            results.push(r);
        }
        let mut ix = std::mem::take(&mut self.windex);
        ix.build(&bw);
        // Without wildcards in the batch the write index is also the ranges-only one.
        let ix_ranges = (!self.batch_wild.is_empty()).then(|| {
            let wild = std::mem::take(&mut self.batch_wild);
            let mut k = 0;
            let plain: Vec<(u64, u64, u32)> = bw
                .iter()
                .enumerate()
                .filter(|&(i, _)| {
                    if wild.get(k) == Some(&i) {
                        k += 1;
                        false
                    } else {
                        true
                    }
                })
                .map(|(_, &x)| x)
                .collect();
            let mut r = WriteIndex::default();
            r.build(&plain);
            // Ranges first (into both views), then the wildcards (the whole set only).
            let dirty = &mut self.dirty;
            r.union(|a, b| dirty.add_canonical(a, b - a));
            for &i in &wild {
                dirty.add_wildcard_canonical(bw[i].0, bw[i].1 - bw[i].0);
            }
            self.batch_wild = wild;
            r
        });
        if ix_ranges.is_none() {
            let dirty = &mut self.dirty;
            ix.union(|a, b| dirty.add_canonical(a, b - a));
        }
        if self.cp_overlay
            && let Some(last) = items.iter().map(|it| (it.id.segment, it.id.op)).max()
        {
            for &(a, b, _) in &bw {
                self.cut_overlay(a, b, last);
            }
        }
        let hook = self.post_pass_hook.filter(|_| self.post_hook_serial_only);
        if let Some(h) = hook {
            h("disable");
        }
        let mut locals = std::mem::take(&mut self.locals);
        let views: Vec<View<'_>> = self.workers[..=threads.min(self.workers.len() - 1)]
            .iter()
            .map(|w| View {
                arena: &w.arena,
                ops: &w.ops,
                marks: &w.marks,
                loads: &w.loads,
                load_flags: &w.load_flags,
                canon: &w.canon,
                bases: &w.bases,
            })
            .collect();
        let aliases = self.aliases.as_deref();
        let split = split_at_start || ix_ranges.is_some();
        let (dependent, dependent_ptw) = output_phase(
            &views,
            &emits,
            &ix,
            split.then(|| ix_ranges.as_ref().unwrap_or(&ix)),
            aliases,
            self.keep_walk,
            threads,
            out,
            results,
            &mut locals,
            hook,
        );
        drop(views);
        self.counters.gpu_dependent += dependent;
        self.counters.gpu_dependent_ptw += dependent_ptw;
        self.windex = ix;
        self.locals = locals;
    }

    /// One op of the serial sweep (see [`Self::post_fast`]).
    #[allow(clippy::too_many_arguments)]
    fn sweep_one(
        &mut self,
        mem: &dyn StageMemory,
        it: &Item<'_>,
        k: u32,
        mut wi: usize,
        mut oi: usize,
        threads: usize,
        emits: &mut Vec<Emit>,
        bw: &mut Vec<(u64, u64, u32)>,
        zw: &mut ZeroWork,
    ) -> OpResult {
        let res = OpResult::default();
        self.age_to(it.id.frame);
        let serial_w = threads;
        if wi >= threads {
            self.redo(mem, it, k, serial_w);
            wi = serial_w;
            oi = self.workers[wi].ops.len() - 1;
        } else if self.workers[wi].ops[oi].serial {
            if self.zero_work_batch(self.workers[wi].ops[oi].zero, bw, zw) {
                self.counters.zero_work += 1;
                return res;
            }
            self.counters.serial_calls += u64::from(self.workers[wi].ops[oi].stages.is_empty());
            self.counters.serial_unknown += u64::from(!self.workers[wi].ops[oi].stages.is_empty());
            self.heap_state().begin_draw();
            self.counters.ops += 1;
            self.redo(mem, it, k, serial_w);
            let oi = self.workers[serial_w].ops.len() - 1;
            return self.note_emit(it, k, serial_w, oi, emits, bw, res);
        }
        if self.zero_work_batch(self.workers[wi].ops[oi].zero, bw, zw) {
            self.counters.zero_work += 1;
            return res;
        }
        self.heap_state().begin_draw();
        self.counters.ops += 1;
        let mut same = true;
        {
            let w = &self.workers[wi];
            let o = &w.ops[oi];
            if !o.heap.is_empty() {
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
            }
            if same && !o.rows.is_empty() {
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
        self.note_emit(it, k, wi, oi, emits, bw, res)
    }

    /// The serial bookkeeping of an emitted op (code hashes, counters, CPU-owned pages, its
    /// writes in emission order).
    #[allow(clippy::too_many_arguments)]
    fn note_emit(
        &mut self,
        it: &Item<'_>,
        k: u32,
        wi: usize,
        oi: usize,
        emits: &mut Vec<Emit>,
        bw: &mut Vec<(u64, u64, u32)>,
        mut res: OpResult,
    ) -> OpResult {
        let w = &mut self.workers[wi];
        let o = &mut w.ops[oi];
        for &(a, h) in o.hashes.get(&w.hashes) {
            self.hashes.entry(a).or_insert(h);
        }
        let c = &mut self.counters;
        c.stages += u64::from(o.counters.stages);
        c.no_program += u64::from(o.counters.no_program);
        c.walk_failed += u64::from(o.counters.walk_failed);
        c.live_links += u64::from(o.counters.live_links);
        c.live_programs += u64::from(o.counters.live_programs);
        c.live_emit_failed += u64::from(o.counters.live_emit_failed);
        c.live_new_spec += u64::from(o.counters.live_new_spec);
        c.variant_stages += u64::from(o.counters.variant_stages);
        c.cache_hits += u64::from(o.counters.cache_hits);
        c.cache_plan_loads += u64::from(o.counters.cache_plan_loads);
        c.first_sight_pending += u64::from(o.counters.first_sight_pending);
        c.rust_walks += u64::from(o.counters.rust_walks);
        c.rust_fallback += u64::from(o.counters.rust_fallback);
        c.verify_compared += u64::from(o.counters.verify_compared);
        c.verify_diffs += u64::from(o.counters.verify_diffs);
        c.pt_unbounded += u64::from(o.counters.pt_unbounded);
        c.pt_bounded += u64::from(o.counters.pt_bounded);
        c.pt_no_module += u64::from(o.counters.pt_no_module);
        c.stray_capped += u64::from(o.counters.stray_capped);
        c.writes_capped += u64::from(o.counters.writes_capped);
        res.derive_error = o.derive_error.take();
        res.checks = o.checks;
        res.fill = o.fill;
        if o.pt_write {
            self.cpu_owned.clear();
        }
        let order = emits.len() as u32;
        if o.pt_unbounded || (o.pt_write && self.pt_writes_everywhere) {
            self.counters.pt_wildcards += 1;
            let k = bw.len();
            let mut pieces = Vec::new();
            wildcard_pieces(self.aliases.as_deref(), &self.cpu_only, &mut pieces);
            for (a, b) in pieces {
                self.batch_wild.push(bw.len());
                bw.push((a, b, order));
            }
            if self.keep_walk {
                res.writes.extend(bw[k..].iter().map(|&(a, b, _)| (a, b)));
            }
        }
        for &(a, n) in o.cwrites.get(&w.cwrites) {
            bw.push((a, a + n, order));
            if self.keep_walk {
                res.writes.push((a, a + n));
            }
        }
        res.out = Some(order);
        emits.push(Emit {
            item: k,
            wi: wi as u16,
            oi: oi as u32,
            order,
            id: it.id,
            packet: it.packet,
            snapshot: it.snapshot,
        });
        res
    }

    /// [`Self::zero_work`] inside the restructured sweep: the GPU-written set is the one of the
    /// batch start plus the writes of the ops emitted so far (fed into `zw` on demand).
    fn zero_work_batch(&mut self, z: ZeroCheck, bw: &[(u64, u64, u32)], zw: &mut ZeroWork) -> bool {
        match z {
            ZeroCheck::Works => false,
            ZeroCheck::Always => true,
            ZeroCheck::Args { address, ok, zero } => {
                if !(ok && zero) {
                    return false;
                }
                // Cheapest conditions first (the result is their conjunction): the batch's
                // writes are fed into the set only when the page conditions hold.
                let known = self.cpu_owned.contains(&self.canon_page(address & !0xfff))
                    && self
                        .cpu_owned
                        .contains(&self.canon_page((address + 11) & !0xfff))
                    && !self.dirty.overlaps(address, 12);
                if !known {
                    self.counters.zero_work_unknown += 1;
                    return false;
                }
                for &(a, b, _) in &bw[zw.fed..] {
                    zw.set.add_canonical(a, b - a);
                }
                zw.fed = bw.len();
                let in_batch = !zw.set.is_empty() && {
                    self.canon_scratch.clear();
                    match &self.aliases {
                        Some(m) => m.canonical(address, 12, &mut self.canon_scratch),
                        None => self.canon_scratch.push((address, 12)),
                    }
                    self.canon_scratch
                        .iter()
                        .any(|&(a, n)| zw.set.overlaps_canonical(a, n))
                };
                if in_batch {
                    self.counters.zero_work_unknown += 1;
                }
                !in_batch
            }
        }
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
        let hook = self.post_pass_hook.filter(|_| self.post_hook_no_redo);
        if let Some(h) = hook {
            h("disable");
        }
        self.redo_inner(mem, it, k, w);
        if let Some(h) = hook {
            h("enable");
        }
        self.phase_ns[2] += t.elapsed().as_nanos() as u64;
    }

    fn redo_inner(&mut self, mem: &dyn StageMemory, it: &Item<'_>, k: u32, w: usize) {
        let detail = self.detail;
        let mut calls = Calls {
            calls: &mut self.calls,
            shaders: &self.shaders,
            profile: self.programs.profile,
            live: self.programs.live(),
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
            walk: self.walk,
            post: self.fast_post.then(|| PostFacts {
                aliases: self.aliases.as_deref(),
                dirty: &self.dirty,
                gpu_pages: self.gpu_pages.as_ref(),
                cpu_only: &self.cpu_only,
            }),
            overlay: self.cp_overlay.then_some(crate::overlay::OvRefs {
                settled: &self.ov_settled,
                trust: &self.ov_trust,
                pending: &self.ov_pending,
            }),
        };
        let worker = &mut self.workers[w];
        if !self.fast_post && worker.ops.len() > 4096 {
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
        self.counters.live_programs += u64::from(o.counters.live_programs);
        self.counters.live_emit_failed += u64::from(o.counters.live_emit_failed);
        self.counters.live_new_spec += u64::from(o.counters.live_new_spec);
        self.counters.variant_stages += u64::from(o.counters.variant_stages);
        self.counters.cache_hits += u64::from(o.counters.cache_hits);
        self.counters.cache_plan_loads += u64::from(o.counters.cache_plan_loads);
        self.counters.first_sight_pending += u64::from(o.counters.first_sight_pending);
        self.counters.rust_walks += u64::from(o.counters.rust_walks);
        self.counters.rust_fallback += u64::from(o.counters.rust_fallback);
        self.counters.verify_compared += u64::from(o.counters.verify_compared);
        self.counters.verify_diffs += u64::from(o.counters.verify_diffs);
        self.counters.pt_unbounded += u64::from(o.counters.pt_unbounded);
        self.counters.pt_bounded += u64::from(o.counters.pt_bounded);
        self.counters.pt_no_module += u64::from(o.counters.pt_no_module);
        self.counters.stray_capped += u64::from(o.counters.stray_capped);
        self.counters.writes_capped += u64::from(o.counters.writes_capped);
        res.derive_error = o.derive_error;
        res.checks = o.checks;
        res.fill = o.fill;
        if !o.details.is_empty() {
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
        // Thread-dimension arguments the walk took from the CPU copy
        // (`cpu_reads_thread_dimension_args`: the op's kind no longer names them) are a load of
        // the walk like any other: the renderer dispatches with the bytes guest memory holds, so
        // GPU-written arguments make the op GPU-dependent (they were in no stage's load list).
        let cpu_args = (o.indirect_args != 0 && o.args_from_cpu)
            .then_some(psvi_ir::resolved::GuestRange {
                address: o.indirect_args,
                bytes: 12,
            })
            .filter(|r| in_gpu_pages(r));
        let args_dirty = cpu_args.is_some_and(|r| self.dirty.overlaps(r.address, r.bytes));
        if args_dirty {
            self.counters.gpu_dependent_args += 1;
        }
        let gpu_dependent = args_dirty
            || !self.dirty.is_empty()
                && o.marks.get(&w.marks).iter().any(|m| {
                    m.loads
                        .get(&w.loads)
                        .iter()
                        .any(|r| self.dirty.overlaps(r.address, r.bytes) && in_gpu_pages(r))
                });
        if self.keep_walk {
            res.loads.extend(cpu_args);
            for m in o.marks.get(&w.marks) {
                res.loads
                    .extend(m.loads.get(&w.loads).iter().filter(|r| in_gpu_pages(r)));
                for r in m.writes.get(&w.writes) {
                    let k = res.writes.len();
                    GpuDirty::clipped_pieces(
                        self.aliases.as_deref(),
                        r.address,
                        r.bytes,
                        &self.cpu_only,
                        &mut res.writes,
                    );
                    for p in &mut res.writes[k..] {
                        p.1 += p.0;
                    }
                }
            }
        }
        if gpu_dependent {
            self.counters.gpu_dependent += 1;
            // Diagnostic split: flagged by a known write range, or only by a wildcard.
            if self.dirty.has_wildcard() {
                let mut sp = Vec::new();
                let by_range = cpu_args
                    .is_some_and(|r| self.dirty.overlaps_ranges_with(r.address, r.bytes, &mut sp))
                    || o.marks.get(&w.marks).iter().any(|m| {
                        m.loads.get(&w.loads).iter().any(|r| {
                            in_gpu_pages(r)
                                && self.dirty.overlaps_ranges_with(r.address, r.bytes, &mut sp)
                        })
                    });
                if !by_range {
                    self.counters.gpu_dependent_ptw += 1;
                }
            }
            if args_dirty {
                res.gpu_loads.extend(cpu_args);
            }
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
                if self.cp_overlay {
                    let pos = (it.id.segment, it.id.op);
                    if let Some(t) = std::env::var("PSVI_OV_TRACE")
                        .ok()
                        .and_then(|x| u64::from_str_radix(x.trim_start_matches("0x"), 16).ok())
                        && r.address <= t
                        && t < r.address + r.bytes
                    {
                        eprintln!(
                            "OVTRACE cut by op {:?} write {:#x}+{:#x}",
                            pos, r.address, r.bytes
                        );
                    }
                    self.ov_trust.remove(r.address, r.address + r.bytes);
                    for e in self.ov_pending.iter_mut() {
                        if e.pos < pos && e.address < r.address + r.bytes && r.address < e.end() {
                            e.trusted = false;
                        }
                    }
                }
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
        // Device-address writes, after the op's bound writes (the op's own loads were judged
        // above).
        if o.pt_unbounded || (o.pt_write && self.pt_writes_everywhere) {
            self.counters.pt_wildcards += 1;
            let mut pieces = Vec::new();
            wildcard_pieces(self.aliases.as_deref(), &self.cpu_only, &mut pieces);
            for &(a, b) in &pieces {
                self.dirty.add_wildcard_canonical(a, b - a);
                if let Some(log) = &mut self.write_log {
                    log.push((a, b, it.index));
                }
            }
            if self.keep_walk {
                res.writes.extend(pieces);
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

    /// The program key hashes of one draw/dispatch's stages, appended to `out`: derivation
    /// only, with memory as of now (no program is loaded, nothing is walked, the stage's
    /// state is unchanged apart from the snapshot lookup). A harness that resolves ops one at
    /// a time ([`Self::resolve_op`]) collects the keys of all its ops first and loads those
    /// programs on every thread ([`Programs::warm`]) instead of serially on first sight. A hint:
    /// an op whose memory differs when it is resolved may use another key. Call it after
    /// [`Self::add_segment`] of the op's segment, as for `resolve_op`.
    pub fn program_keys(&mut self, mem: &dyn StageMemory, inp: &OpInput<'_>, out: &mut Vec<u64>) {
        let Some(item) = self.item(
            OpId::new(0, inp.index, inp.queue, 0),
            inp.index,
            inp.op,
            inp.snapshot,
            inp.user_data,
            UserDataRef {
                start: 0,
                counts: inp.counts,
            },
        ) else {
            return;
        };
        crate::work::program_keys(&item, &self.host, &self.shaders, &self.hashes, mem, out);
    }

    /// Resolves one draw/dispatch (legacy interface: a batch of one, old output types).
    pub fn resolve_op(&mut self, mem: &dyn StageMemory, inp: &OpInput<'_>) -> OpOutcome {
        self.resolve_op_at(mem, inp, None)
    }

    /// [`Self::resolve_op`] with the op's stream position (segment seq, op index in the
    /// segment): the command-processor overlay orders by it.
    pub fn resolve_op_at(
        &mut self,
        mem: &dyn StageMemory,
        inp: &OpInput<'_>,
        pos: Option<(u32, u32)>,
    ) -> OpOutcome {
        let mut outcome = OpOutcome {
            op: None,
            stages: Vec::new(),
            derive_error: None,
            heap_ns: 0,
            segment: None,
            checks: 0,
            fill: None,
        };
        let r = UserDataRef {
            start: 0,
            counts: inp.counts,
        };
        let (seg, idx) = pos.unwrap_or((0, inp.index));
        let Some(item) = self.item(
            OpId::new(seg, idx, inp.queue, 0),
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
        outcome.fill = r.fill;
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

/// The batch's writes as fed to the zero-work decisions so far.
#[derive(Default)]
struct ZeroWork {
    set: GpuDirty,
    fed: usize,
}

/// Emitted ops below this count are output on the calling thread.
const PARALLEL_OUTPUT_MIN: usize = 512;

/// GPU dependence and output of the emitted ops (in parallel for large batches: per-thread
/// segments, rebased and appended in order). Returns the number of GPU-dependent ops and, of
/// those, the ones only a wildcard flags (`ix_ranges`: the batch's write index without
/// wildcards, `None` when no wildcard is in the set: then none are).
#[allow(clippy::too_many_arguments)]
fn output_phase(
    views: &[View<'_>],
    emits: &[Emit],
    ix: &WriteIndex,
    ix_ranges: Option<&WriteIndex>,
    aliases: Option<&psvi_ir::alias::AliasMap>,
    keep_walk: bool,
    threads: usize,
    out: &mut ResolvedSegment,
    results: &mut [OpResult],
    locals: &mut Vec<ResolvedSegment>,
    hook: Option<fn(&str)>,
) -> (u64, u64) {
    let generation = aliases.map(|m| m.generation());
    let uploads_len = out.uploads.len() as u32;
    let base_ops = out.ops.len() as u32;
    let run = |dst: &mut ResolvedSegment, emits: &[Emit], results: &mut [OpResult], first: u32| {
        let mut scratch = Vec::new();
        let (mut n, mut n_ptw) = (0u64, 0u64);
        for e in emits {
            let v = &views[e.wi as usize];
            let o = &v.ops[e.oi as usize];
            let r = &mut results[(e.item - first) as usize];
            r.out = Some(base_ops + e.order);
            let dep = crate::post::gpu_dependence(
                v,
                o,
                e.order,
                ix,
                aliases,
                &mut scratch,
                Some(&mut r.gpu_loads),
            );
            if keep_walk {
                crate::post::walk_loads(v, o, &mut r.loads);
            }
            n += u64::from(dep);
            if dep
                && let Some(ixr) = ix_ranges
                && !crate::post::range_dependence(v, o, e.order, ixr, aliases, &mut scratch)
            {
                n_ptw += 1;
            }
            crate::post::emit_op(dst, v, o, e, dep, generation, uploads_len);
        }
        (n, n_ptw)
    };
    let t = threads.max(1);
    if t == 1 || emits.len() < PARALLEL_OUTPUT_MIN {
        return run(out, emits, results, 0);
    }
    while locals.len() < t {
        locals.push(ResolvedSegment::default());
    }
    // Contiguous chunks of emitted ops; each owns the results of its item range.
    let per = emits.len().div_ceil(t);
    let mut jobs = Vec::with_capacity(t);
    let mut rest: &mut [OpResult] = results;
    let mut first = 0u32;
    for (c, chunk) in emits.chunks(per).enumerate() {
        let end = emits
            .get((c + 1) * per)
            .map_or(first as usize + rest.len(), |e| e.item as usize);
        let (mine, tail) = rest.split_at_mut(end - first as usize);
        jobs.push((chunk, mine, first));
        rest = tail;
        first = end as u32;
    }
    let mut dependent = (0u64, 0u64);
    std::thread::scope(|sc| {
        let hs: Vec<_> = jobs
            .into_iter()
            .zip(locals.iter_mut())
            .map(|((chunk, mine, first), local)| {
                sc.spawn(move || {
                    local.clear();
                    run(local, chunk, mine, first)
                })
            })
            .collect();
        for h in hs {
            let (n, p) = h.join().unwrap_or((0, 0));
            dependent.0 += n;
            dependent.1 += p;
        }
    });
    let used = emits.len().div_ceil(per);
    let mut bases = Vec::with_capacity(used);
    let mut b = crate::post::Bases::of(out);
    for l in &locals[..used] {
        bases.push(b);
        b = b.plus(crate::post::Bases::of(l));
    }
    std::thread::scope(|sc| {
        for (l, b) in locals[..used].iter_mut().zip(&bases) {
            sc.spawn(move || crate::post::rebase(l, b));
        }
    });
    if let Some(h) = hook {
        h("enable");
    }
    for l in &locals[..used] {
        crate::post::append_segment(out, l);
    }
    if let Some(g) = generation {
        out.alias_generation = g;
    }
    dependent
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::post::{View, gpu_dependence, range_dependence};
    use crate::work::{PtReach, StageMark, WorkOp, bound_write_range, load_flag, pt_reach};
    use psvi_ir::resolved::{GuestRange, PageTableUse};

    /// A V# (dwords 0..4) with base `base`, stride `stride` and `records` records.
    fn vsharp(base: u64, stride: u32, records: u32) -> [u32; 4] {
        [
            base as u32,
            ((base >> 32) as u32 & 0xffff) | (stride << 16),
            records,
            0,
        ]
    }

    /// One emitted op with one stage whose walk loaded `loads` (flags as the parallel phase
    /// sets them against the batch-start set `start`).
    struct OneOp {
        arena: ResolvedSegment,
        ops: Vec<WorkOp>,
        marks: Vec<StageMark>,
        loads: Vec<GuestRange>,
        flags: Vec<u8>,
    }

    impl OneOp {
        fn new(loads: &[(u64, u64)], start: &GpuDirty) -> Self {
            let loads: Vec<GuestRange> = loads
                .iter()
                .map(|&(address, bytes)| GuestRange { address, bytes })
                .collect();
            let mut sp = Vec::new();
            let flags = loads
                .iter()
                .map(|r| {
                    let mut f = load_flag::IN_GPU_PAGES;
                    if start.overlaps_with(r.address, r.bytes, &mut sp) {
                        f |= load_flag::DIRTY_AT_START;
                        if start.overlaps_ranges_with(r.address, r.bytes, &mut sp) {
                            f |= load_flag::RANGE_DIRTY_AT_START;
                        }
                    }
                    f
                })
                .collect();
            let marks = vec![StageMark {
                loads: Span32 {
                    start: 0,
                    len: loads.len() as u32,
                },
                ..Default::default()
            }];
            let ops = vec![WorkOp {
                marks: Span32 { start: 0, len: 1 },
                ..Default::default()
            }];
            Self {
                arena: ResolvedSegment::default(),
                ops,
                marks,
                loads,
                flags,
            }
        }

        fn view(&self) -> View<'_> {
            View {
                arena: &self.arena,
                ops: &self.ops,
                marks: &self.marks,
                loads: &self.loads,
                load_flags: &self.flags,
                canon: &[],
                bases: &[],
            }
        }
    }

    /// (dependent, dependent through a known write range) of a reader emitted at `order` after
    /// the batch's writes `bw` (`wild`: indices of wildcard pieces), against the batch-start set.
    fn judge(
        start: &GpuDirty,
        bw: &[(u64, u64, u32)],
        wild: &[usize],
        order: u32,
        loads: &[(u64, u64)],
    ) -> (bool, bool) {
        let op = OneOp::new(loads, start);
        let v = op.view();
        let mut ix = WriteIndex::default();
        ix.build(bw);
        let plain: Vec<_> = bw
            .iter()
            .enumerate()
            .filter(|(i, _)| !wild.contains(i))
            .map(|(_, &x)| x)
            .collect();
        let mut ixr = WriteIndex::default();
        ixr.build(&plain);
        let mut sp = Vec::new();
        let dep = gpu_dependence(&v, &op.ops[0], order, &ix, None, &mut sp, None);
        let by_range = range_dependence(&v, &op.ops[0], order, &ixr, None, &mut sp);
        (dep, by_range)
    }

    #[test]
    fn page_table_reach_follows_the_lowering_bound() {
        // No device-address writes: no page-table use or read-only use.
        assert_eq!(pt_reach(PageTableUse::None, Some(1), None), PtReach::None);
        assert_eq!(
            pt_reach(PageTableUse::ReadOnly, Some(1), Some(true)),
            PtReach::None
        );
        // Facts that say the module stores through device addresses: unbounded.
        assert_eq!(
            pt_reach(PageTableUse::ReadWrite, Some(1), Some(true)),
            PtReach::Unbounded
        );
        // Call program (use unknown at walk time): its module's facts decide.
        assert_eq!(
            pt_reach(PageTableUse::Unknown, Some(1), Some(false)),
            PtReach::Bounded
        );
        assert_eq!(
            pt_reach(PageTableUse::Unknown, Some(1), Some(true)),
            PtReach::Unbounded
        );
        // A module whose facts are unknown: any memory.
        assert_eq!(
            pt_reach(PageTableUse::Unknown, Some(1), None),
            PtReach::Unbounded
        );
        // No module: the lowering refuses the op (Refusal::NoModule), it writes nothing.
        assert_eq!(
            pt_reach(PageTableUse::Unknown, None, None),
            PtReach::NoModule
        );
        assert_eq!(
            pt_reach(PageTableUse::ReadWrite, None, Some(true)),
            PtReach::NoModule
        );
    }

    #[test]
    fn host_emitted_facts_bound_call_program_writers_once_known() {
        use crate::emitted::EmittedFacts;
        use crate::work::stage_pt_reach;
        use psvi_pipeline::bind_facts::BindFacts;
        let reg = EmittedFacts::default();
        let reach = |id: u64| {
            stage_pt_reach(PageTableUse::Unknown, Some(id), None, |m| {
                reg.address_writes(m)
            })
        };
        // Walked before the emission finished: unknown, the wildcard.
        assert_eq!(reach(7), PtReach::Unbounded);
        // The host emitted it: a module without address writes is bounded by its ranges...
        reg.insert(
            7,
            Arc::new(BindFacts {
                has_address_writes: false,
                ..Default::default()
            }),
        );
        assert_eq!(reach(7), PtReach::Bounded);
        // ...one with address writes stays unbounded.
        reg.insert(
            8,
            Arc::new(BindFacts {
                has_address_writes: true,
                ..Default::default()
            }),
        );
        assert_eq!(reach(8), PtReach::Unbounded);
        // The walk's own facts come first; read-only page-table use never looks.
        assert_eq!(
            stage_pt_reach(PageTableUse::Unknown, Some(9), Some(false), |_| Some(true)),
            PtReach::Bounded
        );
        assert_eq!(
            stage_pt_reach(PageTableUse::ReadOnly, Some(8), None, |_| panic!(
                "looked up"
            )),
            PtReach::None
        );
        // A wildcard that entered before the facts arrived stays: later readers are flagged.
        let mut d = GpuDirty::default();
        let mut p = Vec::new();
        wildcard_pieces(None, &[], &mut p);
        for &(a, b) in &p {
            d.add_wildcard_canonical(a, b - a);
        }
        assert_eq!(reach(7), PtReach::Bounded);
        assert!(d.overlaps(0x4000_0000, 4));
    }

    #[test]
    fn wildcard_is_all_gpu_memory_but_cpu_only_ranges() {
        let mut p = Vec::new();
        wildcard_pieces(None, &[], &mut p);
        assert_eq!(p, vec![(0, PT_WILDCARD_END)]);
        p.clear();
        wildcard_pieces(None, &[(0x9000, 0xa000), (0x1000, 0x2000)], &mut p);
        assert_eq!(
            p,
            vec![(0, 0x1000), (0x2000, 0x9000), (0xa000, PT_WILDCARD_END)]
        );
        // A CPU-only range in aliased memory is not cut out.
        use psvi_ir::alias::{AliasMap, PhysMapping};
        let g = 0x1_0000u64;
        let m = AliasMap::from_mappings([
            PhysMapping {
                va: 0xfb00_0000,
                len: g,
                phys: 0,
            },
            PhysMapping {
                va: 0xfc00_0000,
                len: g,
                phys: 0,
            },
        ]);
        p.clear();
        wildcard_pieces(
            Some(&m),
            &[(0xfb00_0000, 0xfb00_0000 + g), (0x1000, 0x2000)],
            &mut p,
        );
        assert_eq!(p, vec![(0, 0x1000), (0x2000, PT_WILDCARD_END)]);
    }

    #[test]
    fn device_address_writer_makes_a_later_reader_gpu_dependent() {
        // Serial post-pass: the writer's wildcard enters the set; a later reader of any byte
        // outside the CPU-only ranges is GPU-dependent, flagged by the wildcard only.
        let mut d = GpuDirty::default();
        let pool = [(0x10_0000u64, 0x20_0000u64)];
        let mut p = Vec::new();
        wildcard_pieces(None, &pool, &mut p);
        for &(a, b) in &p {
            d.add_wildcard_canonical(a, b - a);
        }
        let mut sp = Vec::new();
        assert!(d.overlaps(0x7000_0000, 16));
        assert!(!d.overlaps_ranges_with(0x7000_0000, 16, &mut sp));
        // The CPU-only pool stays CPU-known.
        assert!(!d.overlaps(0x18_0000, 16));

        // Restructured post-pass, writer and reader in one batch: the writer (order 0) writes
        // the wildcard, the reader (order 1) loads a table no bound write covers.
        let start = GpuDirty::default();
        let bw: Vec<(u64, u64, u32)> = p.iter().map(|&(a, b)| (a, b, 0)).collect();
        let wild: Vec<usize> = (0..bw.len()).collect();
        assert_eq!(
            judge(&start, &bw, &wild, 1, &[(0x7000_0000, 16)]),
            (true, false)
        );
        // A reader emitted before the writer is not.
        let bw1: Vec<(u64, u64, u32)> = p.iter().map(|&(a, b)| (a, b, 1)).collect();
        assert_eq!(
            judge(&start, &bw1, &wild, 0, &[(0x7000_0000, 16)]),
            (false, false)
        );
        // A reader of the CPU-only pool is not.
        assert_eq!(
            judge(&start, &bw, &wild, 1, &[(0x18_0000, 16)]),
            (false, false)
        );
        // Writer in an earlier batch: the batch-start set holds the wildcard.
        assert_eq!(judge(&d, &[], &[], 0, &[(0x7000_0000, 16)]), (true, false));
        // A bound write range of an earlier op makes the reader dependent by range.
        let bw2 = [(0x7000_0000, 0x7000_1000, 0)];
        assert_eq!(
            judge(&start, &bw2, &[], 1, &[(0x7000_0000, 16)]),
            (true, true)
        );
    }

    #[test]
    fn write_ranges_end_at_the_binding_cap() {
        // A bounded V# of 2 GiB (stride 16, 2^27 records): the lowering binds 1 GiB of it.
        let base = 0x2_0000_0000u64;
        let v = vsharp(base, 16, 1 << 27);
        let (r, capped) = bound_write_range(&v, base, 16 << 27);
        assert!(capped);
        assert_eq!(r.bytes, psvi_ir::resolved::MAX_BOUND_BUFFER);
        // The same cap as the lowering's binding (one shared function).
        assert_eq!(r.bytes, psvi_ir::resolved::buffer_cap(&v));
        let mut d = GpuDirty::default();
        d.add(r.address, r.bytes);
        // A reader inside the binding is GPU-dependent, one beyond the cap is not.
        assert!(d.overlaps(base + (512 << 20), 16));
        assert!(!d.overlaps(base + (1536 << 20), 16));
        assert!(!d.overlaps(base + (1 << 30), 4));
        assert!(d.overlaps(base + (1 << 30) - 4, 4));
        // Unbounded V# (NUM_RECORDS all ones, stride 0): 256 MiB.
        let u = vsharp(base, 0, u32::MAX);
        let (r, capped) = bound_write_range(&u, base, u64::from(u32::MAX));
        assert!(capped);
        assert_eq!(r.bytes, psvi_ir::resolved::MAX_UNBOUNDED_BUFFER);
        // A range within the cap is unchanged.
        let s = vsharp(base, 4, 1024);
        assert_eq!(
            bound_write_range(&s, base, 4096),
            (
                GuestRange {
                    address: base,
                    bytes: 4096
                },
                false
            )
        );
    }

    #[test]
    fn without_wildcards_the_set_is_unchanged() {
        // No device-address writer: the ranges-only view is the set (no copy kept), and a
        // reader is flagged by ranges exactly as before.
        let mut d = GpuDirty::default();
        d.add(0x1000, 0x1000);
        d.add_clipped(0x4000, 0x4000, &[(0x5000, 0x6000)]);
        assert!(!d.has_wildcard());
        let mut sp = Vec::new();
        for &(a, n) in &[
            (0x1000u64, 4u64),
            (0x2000, 4),
            (0x4ffc, 8),
            (0x5000, 0x1000),
            (0x7ffc, 4),
        ] {
            assert_eq!(
                d.overlaps(a, n),
                d.overlaps_ranges_with(a, n, &mut sp),
                "{a:#x}"
            );
        }
        assert_eq!(judge(&d, &[], &[], 0, &[(0x1800, 4)]), (true, true));
        assert_eq!(judge(&d, &[], &[], 0, &[(0x5000, 4)]), (false, false));
    }

    #[test]
    fn removals_reach_both_views() {
        let mut d = GpuDirty::default();
        d.add(0x1000, 0x1000);
        d.add_wildcard_canonical(0, 1 << 40);
        d.add(0x8000, 0x1000);
        let mut sp = Vec::new();
        assert!(d.overlaps_ranges_with(0x1000, 4, &mut sp));
        assert!(d.overlaps_ranges_with(0x8000, 4, &mut sp));
        assert!(!d.overlaps_ranges_with(0x20000, 4, &mut sp));
        // Bytes brought back (or written by CPU-known command-processor data) leave both.
        d.remove(0x8000, 0x1000);
        assert!(!d.overlaps(0x8000, 0x1000));
        assert!(!d.overlaps_ranges_with(0x8000, 0x1000, &mut sp));
        assert!(d.overlaps(0x9000, 4));
    }
}
