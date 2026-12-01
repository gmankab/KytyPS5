//! The parallel part of the stage: one draw/dispatch from its pre-pass item to its output in a
//! worker's arena.
//!
//! [`Shared::resolve`] is `&self` over read-only state ([`Shared`] is `Sync`): shader
//! registrations, code hashes known so far, programs, the latest image-heap answers and heap-row
//! roots. Everything order-dependent is left to the stage's serial post-pass, which gets from each
//! op: the image-heap and heap-row acquisitions in order (with the answers the walk used), the
//! code hashes it computed, the GPU writes per stage, the dispatch-argument zero-work facts, and
//! whether the op must be redone serially (a call program to link, an unknown heap root).
//!
//! Per-worker state ([`Worker`]): the translator's walk scratch and the output arena (a
//! `psvi_ir::resolved::ResolvedSegment` used as flat tables plus side tables), reused across
//! batches: no allocation per op in steady state except what the derivation and the translator
//! do internally.

use crate::derive::{
    self, DeriveError, GuestBytes, HostConfig, OpKind, ShaderLookup, ShaderMapping, StageDesc,
};
use crate::heap::{
    HeapAnswer, HeapEntry, HeapSource, RecordingHeap, RecordingRows, RowEntry, RowSource,
    TableReader,
};
use crate::programs::{Programs, Ready};
use crate::regs::RegFile;
use crate::resolve::{ResolvedStage, vsharp_range};
use crate::rwalk::{self, WalkMode};
use psvi_ir::plan::input::{aspect, shader as shader_bits};
use psvi_ir::resolved::{
    AccessUsage, BindAccess, BufferBinding, GuestAccess, GuestRange, HeapUse, ImageBinding,
    ImageKey, ImageWindow, ModuleRef, PageTableUse, ResolvedSegment, StageBinding,
};
use psvi_ir::{
    DispatchKind, DrawKind, Op, OpId, SafeReason, SnapshotId, Span32, UdStage, UserDataRef,
};
use psvi_shader::{GuestReader, Plan, ProgramKey, Specialization, WalkInput, WalkScratch};
use rustc_hash::FxHashMap;
use std::sync::Arc;

/// Guest memory as the stage reads it (all three views of the same bytes).
pub trait StageMemory: GuestReader + GuestBytes + TableReader + Sync {}
impl<T: GuestReader + GuestBytes + TableReader + Sync> StageMemory for T {}

/// One draw/dispatch with every order-dependent input resolved by the pre-pass.
#[derive(Clone, Debug)]
pub struct Item<'a> {
    pub id: OpId,
    /// Index of the op in the caller's numbering (harness: publish order over all queues).
    pub index: u32,
    pub packet: u64,
    pub op: &'a Op,
    pub snapshot: SnapshotId,
    pub regs: Arc<RegFile>,
    /// The op's user-data words (all stages, `UdStage::ALL` order) and counts.
    pub user_data: &'a [u32],
    pub counts: [u8; 4],
}

impl Item<'_> {
    fn user(&self, s: UdStage) -> &[u32] {
        let r = UserDataRef {
            start: 0,
            counts: self.counts,
        }
        .range(s);
        self.user_data.get(r).unwrap_or(&[])
    }
}

/// Read-only inputs of a batch's parallel phase.
#[derive(Clone, Copy)]
pub struct Shared<'a> {
    pub programs: &'a Programs,
    pub host: HostConfig,
    pub shaders: &'a FxHashMap<u64, ShaderMapping>,
    pub hashes: &'a FxHashMap<u64, Option<u64>>,
    pub heap: HeapSource<'a>,
    pub rows: RowSource<'a>,
    /// Produce per-stage detail ([`StageDetail`]).
    pub detail: bool,
    /// Detail includes the oracle-format bytes (verification).
    pub oracle_bytes: bool,
    /// Memory is mapped, resident and unprotected: table reads dereference guest addresses.
    pub direct_reads: bool,
    /// Measurement only: walks without the load list (GPU dependence is then not computed).
    pub skip_loads: bool,
    /// Which walker runs (`PSVI_WALK`).
    pub walk: WalkMode,
    /// Post-pass facts computed per op in the parallel phase ([`PostFacts`]); `None`: the
    /// post-pass computes everything itself (detail / legacy / diagnostic batches).
    pub post: Option<PostFacts<'a>>,
    /// The command-processor write overlay (`ResolveStage::cp_overlay`; `None`: off).
    pub overlay: Option<crate::overlay::OvRefs<'a>>,
}

/// Read-only state of the batch start that the per-op post-pass facts are computed from: the
/// memory identity, the GPU-written set as of the batch start, the GPU-page filter and the
/// CPU-only ranges (write clipping).
#[derive(Clone, Copy)]
pub struct PostFacts<'a> {
    pub aliases: Option<&'a psvi_ir::alias::AliasMap>,
    pub dirty: &'a crate::dirty::GpuDirty,
    pub gpu_pages: Option<&'a rustc_hash::FxHashSet<u64>>,
    pub cpu_only: &'a [(u64, u64)],
}

/// Load flags ([`Worker::load_flags`], one per load range).
pub mod load_flag {
    /// The load touches a page the GPU-page filter names (always set without a filter).
    pub const IN_GPU_PAGES: u8 = 1;
    /// The load overlaps the GPU-written set as of the batch start.
    pub const DIRTY_AT_START: u8 = 2;
    /// The load overlaps a known write range (not only a device-address wildcard) as of the
    /// batch start (diagnostic split of [`DIRTY_AT_START`]; equal to it while no wildcard was
    /// added, `GpuDirty::has_wildcard`).
    pub const RANGE_DIRTY_AT_START: u8 = 4;
}

/// Detail of one stage (verification, timing jobs).
pub struct StageDetail {
    pub desc: StageDesc,
    pub key: ProgramKey,
    pub key_hash: u64,
    /// `None`: no program (neither stored nor a call program).
    pub walk: Option<Result<ResolvedStage, String>>,
    pub plan: Option<Arc<Plan>>,
    pub heap: Vec<HeapAnswer>,
    pub live_call: bool,
    /// Failed self-checks ([`check`] bits).
    pub checks: u32,
}

/// Self-check bits: the selected module's expectations against the draw/dispatch (no oracle).
pub mod check {
    /// The module was compiled for another stage.
    pub const STAGE: u32 = 1 << 0;
    /// Buffer / image counts differ from the walk's (`SAMPLERS` is kept for the bit layout and
    /// never set).
    pub const BUFFERS: u32 = 1 << 1;
    pub const IMAGES: u32 = 1 << 2;
    pub const SAMPLERS: u32 = 1 << 3;
    /// Wave size differs from the stage's.
    pub const WAVE: u32 = 1 << 4;
    /// Mesh launch: the module's key holds other launch info than the draw state, or a mesh
    /// launch without primitives per group / with an indirect-buffer flag on a direct draw.
    pub const MESH_LAUNCH: u32 = 1 << 5;
    /// Stage linkage (kept for the bit layout, never set: the module info's export mask and
    /// input count do not describe the linkage; measured false alarms).
    pub const LINKAGE: u32 = 1 << 6;
    /// Names for counters, by bit.
    pub const NAMES: [&str; 7] = [
        "stage",
        "buffer_count",
        "image_count",
        "sampler_count",
        "wave_size",
        "mesh_launch",
        "linkage",
    ];
}

/// The dispatch facts the zero-work decision needs (it depends on the GPU-written set, which
/// the post-pass owns).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ZeroCheck {
    /// Not a candidate: the op does work.
    #[default]
    Works,
    /// Zero work regardless of memory ownership.
    Always,
    /// Arguments at an address the CPU read (`ok`) and found a zero count in (`zero`): zero work
    /// unless the GPU wrote them.
    Args { address: u64, ok: bool, zero: bool },
}

/// What the post-pass needs per resolved stage.
#[derive(Clone, Copy, Debug, Default)]
pub struct StageMark {
    /// The stage's accesses (arena `accesses`).
    pub accesses: Span32,
    /// Ranges the stage writes (worker `writes`).
    pub writes: Span32,
    /// Guest ranges the walk loaded (worker `loads`, coalesced): a load from memory an earlier
    /// GPU op writes makes the stage's bindings and module unknown on the CPU.
    pub loads: Span32,
}

/// Per-op counters.
#[derive(Clone, Copy, Debug, Default)]
pub struct OpCounters {
    pub stages: u32,
    pub no_program: u32,
    pub walk_failed: u32,
    pub live_links: u32,
    /// Stages whose program was translated live (neither stored nor in the recipes) / whose
    /// live module could not be emitted.
    pub live_programs: u32,
    pub live_emit_failed: u32,
    /// Stages of known programs under a specialization no compiled module has, answered by
    /// a stored module with the formula's id or a module emitted live.
    pub live_new_spec: u32,
    /// Stages walked with a variant plan (variant table).
    pub variant_stages: u32,
    /// Stages whose walk program came from the persistent cache / whose cached walk fell back
    /// to the C walker (the C plan loaded then).
    pub cache_hits: u32,
    pub cache_plan_loads: u32,
    /// Stages not ready because a stored program's plan, lowering or module facts were still
    /// loading on the first-sight loader (`crate::firstsight`).
    pub first_sight_pending: u32,
    /// `PSVI_WALK`: stages the Rust walker resolved / left to the C walker (uncovered, too
    /// deep) / compared with the C walker (verify) / found different.
    pub rust_walks: u32,
    pub rust_fallback: u32,
    pub verify_compared: u32,
    pub verify_diffs: u32,
    /// Stages that may write through device addresses ([`PtReach`]): unbounded (the GPU-written
    /// set gets the wildcard) / bounded by their module's facts (no address writes: their bound
    /// ranges) / without a module (not rendered).
    pub pt_unbounded: u32,
    pub pt_bounded: u32,
    pub pt_no_module: u32,
    /// Written V#s the walk could not place (stray descriptors) entered with their capped range.
    pub stray_capped: u32,
    /// Written buffer ranges clipped to the binding cap (`psvi_ir::resolved::buffer_cap`).
    pub writes_capped: u32,
}

/// What a stage may write through device addresses (the page table), for resolve's GPU-written
/// set. The bound is the one the lowering can give a RENDERED op: it renders a stage only with
/// a module and that module's facts (`Refusal::NoModule` / `Refusal::NoFacts` otherwise, in
/// psvi-backend `render::lower`), and a module without address writes stores only through its
/// bound buffers and images (the lowering's `PageTableWrites::Excluded`). An op that is not
/// rendered writes nothing; the lowering's taint covers its consumers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PtReach {
    /// No device-address writes (no page-table use, read-only use, or facts that say so).
    None,
    /// Page-table use unknown at walk time (call program), but the module's facts say it does
    /// not store through device addresses: its writes are its bound ranges.
    Bounded,
    /// No module (translation pending, no link): the lowering refuses the op, it writes nothing.
    NoModule,
    /// Stores through device addresses (facts), or the module's facts are unknown: any GPU
    /// memory (the wildcard).
    Unbounded,
}

/// [`PtReach`] of a stage from its page-table use, module id and the module's facts as known
/// (`addr_writes`: `has_address_writes` of the module, `None`: no facts).
pub fn pt_reach(
    page_table: PageTableUse,
    module_id: Option<u64>,
    addr_writes: Option<bool>,
) -> PtReach {
    match page_table {
        PageTableUse::None | PageTableUse::ReadOnly => PtReach::None,
        PageTableUse::ReadWrite | PageTableUse::Unknown => match (module_id, addr_writes) {
            (None, _) => PtReach::NoModule,
            (Some(_), Some(false)) => PtReach::Bounded,
            (Some(_), Some(true) | None) => PtReach::Unbounded,
        },
    }
}

/// [`pt_reach`] of a walked stage: the address-write fact comes from the facts the walk found
/// (`walk_facts`), else from every record known now (`lookup`: `Programs::address_writes`, which
/// includes the call-program modules the host emitted), looked up only for stages that may
/// write through the page table. A module whose facts are not known yet is unbounded for this
/// walk, also if they arrive later.
pub fn stage_pt_reach(
    page_table: PageTableUse,
    module_id: Option<u64>,
    walk_facts: Option<bool>,
    lookup: impl Fn(u64) -> Option<bool>,
) -> PtReach {
    let addr_writes = match page_table {
        PageTableUse::ReadWrite | PageTableUse::Unknown => {
            module_id.and_then(|m| walk_facts.or_else(|| lookup(m)))
        }
        PageTableUse::None | PageTableUse::ReadOnly => None,
    };
    pt_reach(page_table, module_id, addr_writes)
}

/// The guest range a written V# can reach on the GPU: the descriptor's range clipped to what the
/// lowering binds of it (`psvi_ir::resolved::buffer_cap`); a shader cannot store beyond its
/// binding. Returns the range and whether the cap clipped it.
pub fn bound_write_range(vsharp: &[u32; 4], address: u64, bytes: u64) -> (GuestRange, bool) {
    let cap = psvi_ir::resolved::buffer_cap(vsharp);
    (
        GuestRange {
            address,
            bytes: bytes.min(cap),
        },
        bytes > cap,
    )
}

/// One op in a worker's arena.
#[derive(Clone, Debug, Default)]
pub struct WorkOp {
    /// Position of the item in the batch.
    pub item: u32,
    pub dispatch: bool,
    pub indirect: bool,
    pub zero: ZeroCheck,
    pub derive_error: Option<DeriveError>,
    /// Arena `stages`; `marks` has one entry per stage, same order.
    pub stages: Span32,
    pub marks: Span32,
    /// The indirect dispatch-argument access (arena `accesses`), if any.
    pub args_access: Option<u32>,
    pub indirect_args: u64,
    /// The walk took the dispatch arguments at `indirect_args` from the CPU copy
    /// (`cpu_reads_thread_dimension_args`): a load of the walk.
    pub args_from_cpu: bool,
    pub reasons: Span32,
    pub heap: Span32,
    pub rows: Span32,
    pub hashes: Span32,
    pub details: Span32,
    /// Must be redone serially (call program, unknown heap root, too many acquisitions).
    pub serial: bool,
    /// Draws: the render-target set.
    pub targets: Option<psvi_ir::resolved::RenderTargets>,
    /// Draws: the draw state (spans into the worker arena).
    pub state: Option<psvi_ir::resolved::DrawState>,
    pub counters: OpCounters,
    /// Failed self-checks of the op ([`check`] bits, all stages and the linkage).
    pub checks: u32,
    /// Post-pass facts ([`PostFacts`]): canonical pieces of the op's output accesses (worker
    /// `canon`, access index relative to the op's first output access), canonical bases (worker
    /// `bases`), the canonical clipped write pieces (worker `cwrites`), and whether a stage
    /// writes through device addresses (`PageTable` write access).
    pub canon: Span32,
    pub bases: Span32,
    pub cwrites: Span32,
    pub pt_write: bool,
    /// A stage's device-address writes are unbounded ([`PtReach::Unbounded`]): the op writes
    /// the wildcard (all GPU memory outside the CPU-only ranges).
    pub pt_unbounded: bool,
    /// A uniform-fill dispatch the reference consumes (`crate::fill`).
    pub fill: Option<crate::fill::ComputeFill>,
    /// The facts were computed (an op that returned early has none and needs none).
    pub facts: bool,
}

/// A live call-program link (serial only).
pub trait CallLinker {
    /// The plan, link id and linked function code for this stage, or `None`.
    fn link(
        &mut self,
        sd: &StageDesc,
        key: &ProgramKey,
        key_hash: u64,
        flags: u32,
        mem: &dyn StageMemory,
    ) -> Option<(Arc<Plan>, u64, Vec<u32>)>;
}

/// Per-worker state.
pub struct Worker {
    scratch: WalkScratch,
    /// The Rust walker's per-thread state (`PSVI_WALK=rust|verify`).
    rust: psvi_walk::WalkContext,
    pub(crate) arena: ResolvedSegment,
    pub(crate) ops: Vec<WorkOp>,
    pub(crate) marks: Vec<StageMark>,
    pub(crate) writes: Vec<GuestRange>,
    pub(crate) loads: Vec<GuestRange>,
    pub(crate) heap_log: Vec<HeapEntry>,
    pub(crate) row_log: Vec<RowEntry>,
    pub(crate) hashes: Vec<(u64, Option<u64>)>,
    pub(crate) details: Vec<StageDetail>,
    /// Post-pass facts ([`WorkOp::canon`] and the following fields; `load_flags` parallel to
    /// `loads`).
    pub(crate) canon: Vec<psvi_ir::resolved::CanonRange>,
    pub(crate) bases: Vec<psvi_ir::resolved::CanonBase>,
    pub(crate) cwrites: Vec<(u64, u64)>,
    pub(crate) load_flags: Vec<u8>,
    scratch_pieces: Vec<(u64, u64)>,
    /// Decoded image identity by descriptor content (a pure function of the words; textures
    /// recur thousands of times per frame while their tables move).
    images: FxHashMap<([u32; 8], u32), (ImageKey, ImageWindow, GuestRange)>,
    /// Image-heap walks timed (ns), for the harness.
    pub heap_ns: u64,
}

impl Worker {
    pub fn new() -> crate::Result<Self> {
        Ok(Self {
            scratch: WalkScratch::new()?,
            rust: psvi_walk::WalkContext::new(psvi_walk::Config::from_env()),
            arena: ResolvedSegment::default(),
            ops: Vec::new(),
            marks: Vec::new(),
            writes: Vec::new(),
            loads: Vec::new(),
            heap_log: Vec::new(),
            row_log: Vec::new(),
            hashes: Vec::new(),
            details: Vec::new(),
            canon: Vec::new(),
            bases: Vec::new(),
            cwrites: Vec::new(),
            load_flags: Vec::new(),
            scratch_pieces: Vec::new(),
            images: FxHashMap::default(),
            heap_ns: 0,
        })
    }

    /// Forgets the previous batch (keeps capacity).
    pub fn clear(&mut self) {
        self.arena.clear();
        self.ops.clear();
        self.marks.clear();
        self.writes.clear();
        self.loads.clear();
        self.heap_log.clear();
        self.row_log.clear();
        self.hashes.clear();
        self.details.clear();
        self.canon.clear();
        self.bases.clear();
        self.cwrites.clear();
        self.load_flags.clear();
    }
}

/// Whether a stage carries what its live translation input is made of (compute and graphics
/// stages of the derivation do).
fn has_live_input(sd: &StageDesc) -> bool {
    sd.compute.is_some() || sd.graphics.is_some()
}

/// The translation input of a stage whose program is translated live: the guest code (and a split
/// NGG program's GS back half), the stage's input info as the translator library builds it from
/// the derived fields, the user data and wave size as the reference's `GetProgramImpl` passes them
/// (user SGPRs from s8 for a separate vertex shader, from s0 for mesh and pixel stages, whose
/// user data already holds the reference's leading slots).
fn live_input(
    sd: &StageDesc,
    shaders: &FxHashMap<u64, ShaderMapping>,
    mem: &dyn StageMemory,
) -> Result<crate::live::LiveInput, String> {
    let code_of = |addr: u64| -> Result<Vec<u32>, String> {
        let map = shaders
            .get(&addr)
            .ok_or("no shader registration at the code address")?;
        derive::code_words(map, mem).ok_or_else(|| "shader code unreadable".to_string())
    };
    let (input_info, user_data_base) = match (&sd.compute, sd.graphics.as_deref()) {
        (Some(cf), _) => (cf.input_info(), 0),
        (None, Some(g)) => (
            g.input_info(),
            match g {
                derive::GraphicsFields::Vertex(_) if sd.stage == derive::stage::VERTEX => 8,
                _ => 0,
            },
        ),
        (None, None) => return Err("no live translation input".into()),
    };
    let code = code_of(sd.code_addr)?;
    let back_code = if sd.back_addr != 0 {
        code_of(sd.back_addr)?
    } else {
        Vec::new()
    };
    let input_info = input_info.map_err(|e| format!("input info: {e}"))?;
    Ok(crate::live::LiveInput {
        code,
        back_code,
        input_info,
        user_data: sd.user_data.clone(),
        user_data_base,
        wave_size: sd.wave_size,
        flags: 0,
    })
}

/// The program key hashes of one draw/dispatch's stages, by derivation only (as
/// [`Shared::resolve`] forms them): no program is loaded and nothing is walked. For hosts that
/// load the programs of many ops ahead on several threads (`Programs::warm`). Memory is read
/// as of now (shader code hashes, CPU-read dispatch arguments), so a key may differ from the
/// one the op has when it is resolved: the caller treats the list as a hint.
pub(crate) fn program_keys(
    it: &Item<'_>,
    host: &HostConfig,
    shaders: &FxHashMap<u64, ShaderMapping>,
    hashes: &FxHashMap<u64, Option<u64>>,
    mem: &dyn StageMemory,
    out: &mut Vec<u64>,
) {
    let regs = &*it.regs;
    let kind = match *it.op {
        Op::Dispatch(d) => {
            let (groups, args) = match d.kind {
                DispatchKind::Direct { x, y, z } => ([x, y, z], 0u64),
                DispatchKind::Indirect { base, offset } => {
                    ([0; 3], base.wrapping_add(u64::from(offset)))
                }
                DispatchKind::IndirectAddress { address } => ([0; 3], address),
            };
            let mut g = groups;
            let mut indirect_args = args;
            if args != 0 && host.cpu_reads_thread_dimension_args && d.initiator & (1 << 5) != 0 {
                let mut a = [0u32; 3];
                let _ = TableReader::read_dwords(mem, args, &mut a);
                g = a;
                indirect_args = 0;
            }
            if g.contains(&0) && args == 0 {
                return;
            }
            OpKind::Dispatch {
                initiator: d.initiator,
                groups: g,
                indirect_args,
            }
        }
        Op::Draw(d) => {
            let (indirect, offsets) = match d.kind {
                DrawKind::Indirect {
                    vertex_offset_reg,
                    instance_offset_reg,
                    ..
                } => indirect_offsets(vertex_offset_reg, instance_offset_reg, None)
                    .map_or((false, (0xff, 0xff)), |o| (true, o)),
                DrawKind::IndexIndirect {
                    vertex_offset_reg,
                    instance_offset_reg,
                    index_offset_reg,
                    ..
                } => indirect_offsets(vertex_offset_reg, instance_offset_reg, index_offset_reg)
                    .map_or((false, (0xff, 0xff)), |o| (true, o)),
                _ => (false, (0xff, 0xff)),
            };
            OpKind::Draw { indirect, offsets }
        }
        _ => return,
    };
    let mut new = Vec::new();
    let mut lookup = Lookup {
        maps: shaders,
        hashes,
        new: &mut new,
        mem,
    };
    let stages = match kind {
        OpKind::Dispatch { .. } => {
            derive::derive_compute(regs, it.user(UdStage::Cs), kind, host, &mut lookup)
                .map(|s| vec![s])
        }
        OpKind::Draw { .. } => derive::derive_graphics(
            regs,
            it.user(UdStage::Gs),
            it.user(UdStage::Ps),
            kind,
            host,
            &mut lookup,
            mem,
        )
        .map(|g| g.stages),
    };
    for sd in stages.unwrap_or_default() {
        out.push(ProgramKey::packed_hash_of(
            sd.stage,
            sd.code_hash,
            sd.user_data.len() as u32,
            &sd.static_state,
        ));
    }
}

struct Lookup<'a> {
    maps: &'a FxHashMap<u64, ShaderMapping>,
    hashes: &'a FxHashMap<u64, Option<u64>>,
    new: &'a mut Vec<(u64, Option<u64>)>,
    mem: &'a dyn GuestBytes,
}

impl ShaderLookup for Lookup<'_> {
    fn mapping(&self, address: u64) -> Option<ShaderMapping> {
        self.maps.get(&address).copied()
    }
    fn code_hash(&mut self, address: u64) -> Option<u64> {
        if let Some(h) = self.hashes.get(&address) {
            return *h;
        }
        if let Some((_, h)) = self.new.iter().find(|(a, _)| *a == address) {
            return *h;
        }
        let h = self
            .maps
            .get(&address)
            .and_then(|m| derive::compute_code_hash(m, self.mem));
        self.new.push((address, h));
        h
    }
}

const SH_NOP: u16 = 0x280;
const SH_USER_DATA_GS_0: u16 = 0x8C;

/// `IndirectDrawOffsets`: the GS user-data slots an indirect draw patches, or `None` when the
/// draw needs the CPU path (index offset patched, or a slot out of range).
pub fn indirect_offsets(vertex: u16, instance: u16, index: Option<u16>) -> Option<(u8, u8)> {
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

fn bind_access(a: psvi_shader::Access) -> BindAccess {
    BindAccess {
        read: a.read,
        written: a.written,
        atomic: a.atomic,
    }
}

/// Identity, window and conservative byte range of a T#.
pub fn image_key(t: &[u32; 8], dword_count: u32) -> (ImageKey, ImageWindow, GuestRange) {
    let d = psvi_desc::texture::TextureDescriptor::decode(t, dword_count);
    let bpe = d
        .format
        .info()
        .map_or(4, |i| u64::from(i.element_bytes.max(1)));
    let (w, h) = (u64::from(d.width.max(1)), u64::from(d.height.max(1)));
    let layers = u64::from(d.depth) + 1;
    let msaa = matches!(
        d.image_type,
        psvi_desc::texture::ImageType::COLOR_2D_MSAA
            | psvi_desc::texture::ImageType::COLOR_2D_MSAA_ARRAY
    );
    let mut bytes = 0u64;
    for m in 0..=u32::from(d.last_level).min(15) {
        bytes += (w >> m).max(1) * (h >> m).max(1) * bpe;
    }
    let key = ImageKey {
        address: d.base,
        format: u32::from(d.format.0),
        width: d.width,
        height: d.height,
        layers: layers as u32,
        mips: if msaa { 1 } else { d.max_mip.saturating_add(1) },
        samples: if msaa { 1u8 << d.last_level.min(4) } else { 1 },
        tile_mode: d.tile_mode.0,
    };
    let window = ImageWindow {
        mip_base: if msaa { 0 } else { d.base_level },
        mip_count: if msaa {
            1
        } else {
            d.last_level.saturating_sub(d.base_level) + 1
        },
        layer_base: d.base_array,
        layer_count: d.depth.saturating_sub(d.base_array) + 1,
        aspects: aspect::COLOR,
    };
    (
        key,
        window,
        GuestRange {
            address: d.base,
            bytes: bytes.saturating_mul(layers).min(1 << 34),
        },
    )
}

/// Arena state at the start of an op (for rollback when the op must be redone serially).
struct Mark {
    sizes: [usize; 19],
}

fn mark(w: &Worker) -> Mark {
    let a = &w.arena;
    Mark {
        sizes: [
            a.stages.len(),
            a.accesses.len(),
            a.buffers.len(),
            a.images.len(),
            a.samplers.len(),
            a.vertex_resources.len(),
            a.heap.len(),
            a.heap_kinds.len(),
            a.words.len(),
            a.bytes.len(),
            a.reasons.len(),
            w.marks.len(),
            w.writes.len(),
            w.heap_log.len(),
            w.row_log.len(),
            w.loads.len(),
            w.canon.len(),
            w.bases.len(),
            w.cwrites.len(),
        ],
    }
}

fn rollback(w: &mut Worker, m: &Mark) {
    let s = m.sizes;
    let a = &mut w.arena;
    a.stages.truncate(s[0]);
    a.accesses.truncate(s[1]);
    a.buffers.truncate(s[2]);
    a.images.truncate(s[3]);
    a.samplers.truncate(s[4]);
    a.vertex_resources.truncate(s[5]);
    a.heap.truncate(s[6]);
    a.heap_kinds.truncate(s[7]);
    a.words.truncate(s[8]);
    a.bytes.truncate(s[9]);
    a.reasons.truncate(s[10]);
    w.marks.truncate(s[11]);
    w.writes.truncate(s[12]);
    w.heap_log.truncate(s[13]);
    w.row_log.truncate(s[14]);
    w.loads.truncate(s[15]);
    w.canon.truncate(s[16]);
    w.bases.truncate(s[17]);
    w.cwrites.truncate(s[18]);
}

/// Appends the walk's load addresses as coalesced dword runs.
pub(crate) fn push_loads(out: &mut Vec<GuestRange>, loads: &[u64]) {
    let mut cur: Option<(u64, u64)> = None;
    for c in loads.chunks_exact(2) {
        let a = c[0] & !3;
        match &mut cur {
            Some((s, e)) if a >= *s && a <= *e => *e = (*e).max(a + 4),
            Some((s, e)) => {
                out.push(GuestRange {
                    address: *s,
                    bytes: *e - *s,
                });
                *s = a;
                *e = a + 4;
            }
            None => cur = Some((a, a + 4)),
        }
    }
    if let Some((s, e)) = cur {
        out.push(GuestRange {
            address: s,
            bytes: e - s,
        });
    }
}

impl Shared<'_> {
    /// Resolves one draw/dispatch into `w` (appends one [`WorkOp`]). `calls`: the serial call
    /// linker; without it an op that needs a live call program is flagged `serial`.
    pub fn resolve(
        &self,
        w: &mut Worker,
        mem: &dyn StageMemory,
        it: &Item<'_>,
        item: u32,
        mut calls: Option<&mut dyn CallLinker>,
    ) {
        // Command-processor data writes ahead of the op in the stream (live overlay).
        let upto = (it.id.segment, it.id.op);
        let ov = self.overlay.filter(|o| o.active(upto));
        let ovm;
        let mem: &dyn StageMemory = match ov {
            Some(o) => {
                ovm = crate::overlay::OverlayMem {
                    inner: mem,
                    settled: o.settled,
                    entries: o.pending,
                    upto,
                };
                &ovm
            }
            None => mem,
        };
        let direct_reads = self.direct_reads && ov.is_none();
        let mut ov_ok = true;
        let start = mark(w);
        let mut op = WorkOp {
            item,
            hashes: Span32::new(w.hashes.len() as u32, 0),
            details: Span32::new(w.details.len() as u32, 0),
            heap: Span32::new(w.heap_log.len() as u32, 0),
            rows: Span32::new(w.row_log.len() as u32, 0),
            stages: Span32::new(w.arena.stages.len() as u32, 0),
            marks: Span32::new(w.marks.len() as u32, 0),
            reasons: Span32::new(w.arena.reasons.len() as u32, 0),
            ..Default::default()
        };
        let regs = &*it.regs;
        // Group counts as dispatched, when CPU-known (uniform-fill detection).
        let mut raw_groups: Option<[u32; 3]> = None;
        let kind = match *it.op {
            Op::Dispatch(d) => {
                op.dispatch = true;
                let (groups, args) = match d.kind {
                    DispatchKind::Direct { x, y, z } => ([x, y, z], 0u64),
                    DispatchKind::Indirect { base, offset } => {
                        ([0; 3], base.wrapping_add(u64::from(offset)))
                    }
                    DispatchKind::IndirectAddress { address } => ([0; 3], address),
                };
                let mut g = groups;
                let mut indirect_args = args;
                if args != 0 {
                    let mut a = [0u32; 3];
                    let ok = TableReader::read_dwords(mem, args, &mut a);
                    // Zero work only if the post-pass knows the bytes are the GPU's (never
                    // from a range an earlier GPU op writes): also when the walk takes the
                    // counts from the CPU copy below.
                    op.zero = ZeroCheck::Args {
                        address: args,
                        ok,
                        zero: a.contains(&0),
                    };
                    if self.host.cpu_reads_thread_dimension_args && d.initiator & (1 << 5) != 0 {
                        g = a; // the old renderer's CP reads the args and dispatches directly (parity only)
                        indirect_args = 0;
                        op.args_from_cpu = true;
                    }
                }
                raw_groups = (indirect_args == 0).then_some(g);
                if g.contains(&0) && args == 0 {
                    op.zero = ZeroCheck::Always;
                    w.ops.push(op);
                    return;
                }
                // The output keeps the arguments indirect (the GPU reads them, through the
                // clamp); the walk sees what the parity configuration gives it.
                op.indirect = args != 0;
                op.indirect_args = args;
                OpKind::Dispatch {
                    initiator: d.initiator,
                    groups: g,
                    indirect_args,
                }
            }
            Op::Draw(d) => {
                let (indirect, offsets) = match d.kind {
                    DrawKind::Indirect {
                        vertex_offset_reg,
                        instance_offset_reg,
                        ..
                    } => indirect_offsets(vertex_offset_reg, instance_offset_reg, None)
                        .map_or((false, (0xff, 0xff)), |o| (true, o)),
                    DrawKind::IndexIndirect {
                        vertex_offset_reg,
                        instance_offset_reg,
                        index_offset_reg,
                        ..
                    } => indirect_offsets(vertex_offset_reg, instance_offset_reg, index_offset_reg)
                        .map_or((false, (0xff, 0xff)), |o| (true, o)),
                    _ => (false, (0xff, 0xff)),
                };
                op.indirect = matches!(
                    d.kind,
                    DrawKind::Indirect { .. } | DrawKind::IndexIndirect { .. }
                );
                op.targets = crate::targets::render_targets(
                    regs,
                    self.host.z16_stencil_format,
                    self.host.r4g4b4a4_render_targets,
                );
                OpKind::Draw { indirect, offsets }
            }
            _ => {
                op.derive_error = Some(DeriveError::Unsupported("not a draw or dispatch"));
                w.ops.push(op);
                return;
            }
        };
        let hashes_before = w.hashes.len();
        let mut lookup = Lookup {
            maps: self.shaders,
            hashes: self.hashes,
            new: &mut w.hashes,
            mem,
        };
        let mut draw_facts: Option<derive::DrawFacts> = None;
        let stages = match kind {
            OpKind::Dispatch { .. } => {
                derive::derive_compute(regs, it.user(UdStage::Cs), kind, &self.host, &mut lookup)
                    .map(|s| vec![s])
            }
            OpKind::Draw { .. } => derive::derive_graphics(
                regs,
                it.user(UdStage::Gs),
                it.user(UdStage::Ps),
                kind,
                &self.host,
                &mut lookup,
                mem,
            )
            .map(|g| {
                draw_facts = Some(g.facts);
                g.stages
            }),
        };
        op.hashes = Span32::since(&w.hashes, hashes_before);
        let mut stages = match stages {
            Ok(s) => s,
            Err(e) => {
                w.arena.reasons.push(SafeReason::DeriveFailed);
                op.reasons = Span32::since(&w.arena.reasons, op.reasons.start as usize);
                op.derive_error = Some(e);
                if let Some(pf) = &self.post {
                    // (A draw's render targets are known before the derivation.)
                    post_facts(pf, w, &mut op, ov, upto);
                }
                w.ops.push(op);
                return;
            }
        };
        // The old renderer binds the pixel stage first; the vertex stage gets the push-data
        // window the pixel module leaves.
        stages.sort_by_key(|s| std::cmp::Reverse(s.slot));
        let mut window_end: Option<u32> = None;
        // A draw's pixel stage without a module: the reference compiles no vertex module for it
        // (its window would be unknown), so neither does a live emission here.
        let mut pixel_unknown = stages.iter().any(|s| s.slot == 3);
        let mut outputs = crate::draw_state::ModuleOutputs::default();
        let mut op_checks = 0u32;
        let compute = op.dispatch;
        for mut sd in stages {
            op.counters.stages += 1;
            if sd.slot != 3
                && let Some(e) = window_end
            {
                sd.push_window.1 = e;
            }
            let key_hash = ProgramKey::packed_hash_of(
                sd.stage,
                sd.code_hash,
                sd.user_data.len() as u32,
                &sd.static_state,
            );
            let key = || ProgramKey {
                stage: sd.stage,
                user_data_count: sd.user_data.len() as u32,
                hash: sd.code_hash,
                static_state: sd.static_state.clone(),
            };
            // Program lookup by our key; programs with GPU-selected calls are linked and
            // translated live (the old renderer never stores them): serial only.
            let mut function_code: Option<(u64, Vec<u32>)> = None;
            // Borrowed from the programs (no shared refcount traffic per stage); owned only for
            // a live call-program link.
            let linked_plan: Arc<Plan>;
            // A live-linked call program's plan lowered for the Rust walker (CP overlay only).
            let linked_fast: Option<Arc<psvi_walk::fast::Fast>>;
            // The CP overlay needs the Rust walker (the x86 walker reads the SRT at guest
            // addresses, past any reader).
            let want_fast = self.walk != WalkMode::C || ov.is_some();
            // Persistent walk cache (Rust walker, no detail): the C plan is loaded only when a
            // walk falls back to the C walker.
            let cached = (self.walk != WalkMode::C)
                .then(|| self.programs.cached_walk(key_hash))
                .flatten();
            let stored = if cached.is_some() {
                None
            } else {
                match self.programs.plan_and_fast_ready(key_hash, want_fast) {
                    Ready::Done(s) => s,
                    // A stored program whose plan (or lowering) the first-sight loader is
                    // loading: not ready this frame, like a program still translating.
                    Ready::Pending => {
                        op.counters.first_sight_pending += 1;
                        w.arena.reasons.push(SafeReason::NoProgram);
                        if self.detail {
                            w.details.push(StageDetail {
                                key: key(),
                                key_hash,
                                desc: sd,
                                walk: None,
                                plan: None,
                                heap: Vec::new(),
                                live_call: false,
                                checks: 0,
                            });
                        }
                        continue;
                    }
                }
            };
            // Variant table: translate flags of a call program the table selects.
            let call_flags = self
                .programs
                .variants()
                .and_then(|t| t.lookup(sd.code_hash))
                .filter(|e| e.status != crate::variant::VariantStatus::Default)
                .map_or(0, |e| e.flags);
            // Neither stored nor in the recipes: translated live on this worker (compute and
            // graphics stages; a compute program with GPU-selected calls stays with the serial
            // linker, a graphics one has no program).
            let live = match stored {
                None if has_live_input(&sd) && cached.is_none() => {
                    self.programs
                        .live_program(key_hash, key, || live_input(&sd, self.shaders, mem))
                }
                _ => None,
            };
            let live_plan = live.as_ref().and_then(|l| l.plan());
            let live_failed = live
                .as_ref()
                .is_some_and(|l| live_plan.is_none() && !l.is_call());
            let mut fast = None;
            let plan: Option<&Arc<Plan>> = if let Some(c) = cached {
                fast = Some(&c.fast);
                op.counters.cache_hits += 1;
                None
            } else {
                Some(match (stored, live_plan) {
                    (Some((p, f)), _) => {
                        fast = f;
                        p
                    }
                    (None, Some(p)) => {
                        if want_fast && let Some(l) = &live {
                            match self.programs.live().fast_ready(l) {
                                Ready::Done(f) => fast = f,
                                // Lowering on the translator pool: not ready this frame.
                                Ready::Pending => {
                                    op.counters.first_sight_pending += 1;
                                    w.arena.reasons.push(SafeReason::NoProgram);
                                    continue;
                                }
                            }
                        }
                        op.counters.live_programs += 1;
                        p
                    }
                    (None, None) => {
                        let linked = if sd.compute.is_some() && !live_failed {
                            match calls.as_deref_mut() {
                                Some(c) => c.link(&sd, &key(), key_hash, call_flags, mem),
                                None => {
                                    // A call program needs the serial linker.
                                    rollback(w, &start);
                                    w.details.truncate(op.details.start as usize);
                                    w.hashes.truncate(hashes_before);
                                    let mut o = WorkOp {
                                        item,
                                        serial: true,
                                        zero: op.zero,
                                        dispatch: op.dispatch,
                                        ..Default::default()
                                    };
                                    o.hashes = Span32::new(hashes_before as u32, 0);
                                    w.ops.push(o);
                                    return;
                                }
                            }
                        } else {
                            None
                        };
                        match linked {
                            Some((plan, link, code)) => {
                                function_code = Some((link, code));
                                op.counters.live_links += 1;
                                linked_plan = plan;
                                &linked_plan
                            }
                            None => {
                                op.counters.no_program += 1;
                                w.arena.reasons.push(SafeReason::NoProgram);
                                if self.detail {
                                    w.details.push(StageDetail {
                                        key: key(),
                                        key_hash,
                                        desc: sd,
                                        walk: None,
                                        plan: None,
                                        heap: Vec::new(),
                                        live_call: false,
                                        checks: 0,
                                    });
                                }
                                continue;
                            }
                        }
                    }
                })
            };
            // GPU-side selection (variant table, off by default): the variant translation's
            // plan replaces the default one (not for live-linked call programs).
            let variant = if function_code.is_none() {
                self.programs
                    .variant_program(key_hash, sd.code_hash, key, || {
                        live_input(&sd, self.shaders, mem)
                    })
            } else {
                None
            };
            let plan: Option<&Arc<Plan>> = match variant.as_ref().and_then(|v| v.plan()) {
                Some(p) => {
                    fast = if want_fast {
                        variant.as_ref().and_then(|v| v.fast())
                    } else {
                        None
                    };
                    op.counters.variant_stages += 1;
                    Some(p)
                }
                None => plan,
            };
            let mut heap = RecordingHeap::new(self.heap);
            let rows = RecordingRows::new(self.rows);
            let mut rheap = RecordingHeap::new(self.heap);
            let mut rrows = RecordingRows::new(self.rows);
            // Parallel-phase walks read the frozen heap answers; an op whose walk misses one is
            // redone serially and this walk discarded, like the emulator's lookahead walks
            // (lookahead.cpp, DecliningImageHeap), which are speculative too: a materialization
            // failure such a walk hits is not logged (it would name a failure the op never has).
            let speculative = matches!(self.heap, HeapSource::Frozen(_));
            let walk_flags = if direct_reads {
                psvi_shader::WALK_DIRECT_TABLE_READS
            } else {
                0
            } | if self.skip_loads {
                psvi_shader::WALK_SKIP_LOADS
            } else {
                0
            } | if speculative {
                psvi_shader::WALK_SPECULATIVE
            } else {
                0
            };
            let input = WalkInput {
                flags: walk_flags,
                user_data: &sd.user_data,
                shader_base: sd.code_addr,
                memory: if direct_reads {
                    None
                } else {
                    Some(mem as &dyn GuestReader)
                },
                workgroup_counts: sd.workgroup_counts,
                indirect_args_address: sd.indirect_args,
                image_heap: Some(&heap),
                heap_rows: Some(&rows),
            };
            let timed = self.detail.then(std::time::Instant::now);
            // PSVI_WALK=rust|verify: the compiled Rust walk program (live call programs and
            // uncovered plans keep the C walk).
            if function_code.is_some() {
                linked_fast = if ov.is_some() {
                    plan.and_then(|p| rwalk::lower_plan(p)).map(Arc::new)
                } else {
                    None
                };
                fast = linked_fast.as_ref();
            }
            let mut rust_out = None;
            if let Some(f) = fast {
                w.rust.config.record_values = self.detail || self.walk == WalkMode::Verify;
                // A parallel walk that misses a frozen heap answer is discarded (its op is redone
                // serially below): it stops there instead of reading and scanning the whole
                // descriptor heap the heap would have answered for. (`verify` keeps walking:
                // it compares both walkers' results.)
                let hp = rwalk::Heap {
                    heap: &rheap,
                    discard: speculative && calls.is_none() && self.walk != WalkMode::Verify,
                };
                let rw = rwalk::Rows(&rrows);
                let rin = psvi_walk::Inputs {
                    user_data: &sd.user_data,
                    shader_base: sd.code_addr,
                    indirect_args_address: sd.indirect_args,
                    workgroup_counts: sd.workgroup_counts,
                    image_heap: Some(&hp),
                    heap_rows: Some(&rw),
                };
                let t_walk = slow_walk_ms().map(|_| std::time::Instant::now());
                let r = w.rust.walk_fast(f, &rin, &rwalk::Mem(mem), false);
                if let (Some(t), Some(lim)) = (t_walk, slow_walk_ms()) {
                    log_slow_walk("rust", t, lim, it.index, sd.code_hash, key_hash, r.is_ok());
                }
                match r {
                    Err(psvi_walk::WalkError::Uncovered(_) | psvi_walk::WalkError::TooDeep) => {
                        op.counters.rust_fallback += 1;
                    }
                    r => rust_out = Some(r),
                }
            }
            let use_rust = rust_out.is_some() && (self.walk == WalkMode::Rust || ov.is_some());
            if ov.is_some() && !use_rust {
                // This stage's walk did not see the overlay: its loads stay as memory gives them.
                ov_ok = false;
            }
            let walk: Result<rwalk::Out<'_>, String> = if use_rust {
                op.counters.rust_walks += 1;
                match rust_out.take() {
                    Some(Ok(o)) => {
                        let h = rwalk::spec_hash(o.specialization());
                        Ok(rwalk::Out::R(o, h))
                    }
                    Some(Err(e)) => Err(e.to_string()),
                    None => Err(String::new()),
                }
            } else {
                // (A cached program whose Rust walk fell back: its C plan now.)
                let p = match plan {
                    Some(p) => Ready::Done(Some(p)),
                    None => {
                        op.counters.cache_plan_loads += 1;
                        self.programs.plan_ready(key_hash)
                    }
                };
                let t_walk = slow_walk_ms().map(|_| std::time::Instant::now());
                let c = match p {
                    Ready::Done(Some(p)) => w.scratch.walk(p, &input),
                    Ready::Done(None) => Err(psvi_shader::Error::Argument("no plan".into())),
                    // (The first-sight loader loads it: the stage fails this frame.)
                    Ready::Pending => {
                        op.counters.first_sight_pending += 1;
                        Err(psvi_shader::Error::Argument(
                            "plan loading (first sight)".into(),
                        ))
                    }
                };
                if let (Some(t), Some(lim)) = (t_walk, slow_walk_ms()) {
                    log_slow_walk("c", t, lim, it.index, sd.code_hash, key_hash, c.is_ok());
                }
                if let Some(r) = &rust_out {
                    op.counters.verify_compared += 1;
                    if let Some(what) = rwalk::same(&c, r) {
                        op.counters.verify_diffs += 1;
                        if self.detail {
                            let (a, b) = match (&c, r) {
                                (Ok(c), Ok(r)) => {
                                    (c.specialization().to_vec(), r.specialization().to_vec())
                                }
                                _ => (Vec::new(), Vec::new()),
                            };
                            let k = a.iter().zip(&b).position(|(x, y)| x != y);
                            eprintln!(
                                "WALK VERIFY op {} stage {:016x}: {what} (c {} r {} bytes, first diff {k:?}: {:x?} / {:x?})",
                                it.index,
                                sd.code_hash,
                                a.len(),
                                b.len(),
                                k.map(|k| &a[k.saturating_sub(4)..(k + 8).min(a.len())]),
                                k.map(|k| &b[k.saturating_sub(4)..(k + 8).min(b.len())])
                            );
                        }
                    }
                }
                c.map(rwalk::Out::C).map_err(|e| e.to_string())
            };
            let heap_start = w.heap_log.len();
            let (acquired, ok_heap, ok_rows) = if use_rust {
                let a = rheap.acquired() > 0;
                (a, rheap.drain(&mut w.heap_log), rrows.drain(&mut w.row_log))
            } else {
                let mut rows = rows;
                let a = heap.acquired() > 0;
                (a, heap.drain(&mut w.heap_log), rows.drain(&mut w.row_log))
            };
            if let (Some(t), true) = (timed, acquired) {
                w.heap_ns += t.elapsed().as_nanos() as u64;
            }
            let frozen_miss = matches!(self.heap, HeapSource::Frozen(_))
                && w.heap_log[heap_start..].iter().any(|e| e.answer.is_none())
                || matches!(self.rows, RowSource::Frozen(_))
                    && w.row_log[op.rows.start as usize..]
                        .iter()
                        .any(|e| e.first.is_none());
            if !ok_heap || !ok_rows || (frozen_miss && calls.is_none()) {
                // Answers the frozen state cannot give: the post-pass redoes the op serially
                // (its acquisitions are kept for nothing; the serial walk makes them again).
                op.serial = true;
            }
            let out = match walk {
                Ok(o) => o,
                Err(e) => {
                    if relog_failed_walk(speculative && !use_rust, op.serial, true)
                        && let Some(p) =
                            plan.or_else(|| self.programs.plan_ready(key_hash).done().flatten())
                    {
                        // A speculative walk that is not redone: walk again unflagged, so the
                        // translator logs why it failed (same inputs, same result).
                        let heap = RecordingHeap::new(self.heap);
                        let rows = RecordingRows::new(self.rows);
                        let input = WalkInput {
                            flags: walk_flags & !psvi_shader::WALK_SPECULATIVE,
                            user_data: &sd.user_data,
                            shader_base: sd.code_addr,
                            memory: if direct_reads {
                                None
                            } else {
                                Some(mem as &dyn GuestReader)
                            },
                            workgroup_counts: sd.workgroup_counts,
                            indirect_args_address: sd.indirect_args,
                            image_heap: Some(&heap),
                            heap_rows: Some(&rows),
                        };
                        let _ = w.scratch.walk(p, &input);
                    }
                    op.counters.walk_failed += 1;
                    w.arena.reasons.push(SafeReason::WalkFailed);
                    if self.detail {
                        let answers = w.heap_log[heap_start..]
                            .iter()
                            .filter_map(|e| e.answer.clone())
                            .collect();
                        w.details.push(StageDetail {
                            key: key(),
                            key_hash,
                            desc: sd,
                            walk: Some(Err(e)),
                            plan: plan.cloned(),
                            heap: answers,
                            live_call: function_code.is_some(),
                            checks: 0,
                        });
                    }
                    continue;
                }
            };
            // Uniform fill (reference: consumed instead of executed; dispatches only, CPU-known
            // group counts).
            if let (Op::Dispatch(d), Some(cf)) = (it.op, sd.compute)
                && let Some(groups) = raw_groups
            {
                let uf = out.uniform_fill();
                if uf.kind != 0 {
                    let bufs: Vec<[u32; 4]> = out
                        .buffers()
                        .iter()
                        .map(|b| [b.dwords[0], b.dwords[1], b.dwords[2], b.dwords[3]])
                        .collect();
                    let imgs: Vec<[u32; 8]> = out.images().iter().map(|t| t.dwords).collect();
                    op.fill = crate::fill::detect(
                        &uf,
                        &bufs,
                        &imgs,
                        &crate::fill::Dispatch {
                            initiator: d.initiator,
                            groups,
                            threads: cf.threads_num,
                        },
                        out.has_specialization_reads(),
                    );
                }
            }
            // FindModule over the compiled modules (known from the recipes); a call program's
            // module is compiled live: its id includes the linked function code.
            let spec = out.specialization();
            let spec_hash = out.specialization_hash();
            let live = variant.clone().or_else(|| live.clone());
            let wait_for_pixel = sd.slot != 3 && !compute && pixel_unknown;
            let (module_id, facts) = match (&function_code, &live) {
                (Some((_, code)), _) => {
                    let m = key()
                        .module_id_with_code(sd.push_window.0, spec, code)
                        .ok()
                        .and_then(|id| psvi_shader::module_id_variant(id, call_flags).ok());
                    if call_flags != 0 {
                        op.counters.variant_stages += 1;
                    }
                    (m, m.and_then(|m| self.programs.facts(m)))
                }
                // A vertex stage whose pixel module is not known: nothing to emit yet.
                (None, Some(_)) if wait_for_pixel => {
                    self.programs.live().note_not_ready();
                    (None, None)
                }
                // Translated live: the module is emitted for this specialization on first use.
                (None, Some(lp)) => {
                    // (A live id is in the live table: its facts never wait for the loader.)
                    let m = self.programs.live().module(
                        key_hash,
                        lp,
                        spec,
                        spec_hash,
                        sd.push_window,
                        self.programs.profile,
                        calls.is_some(),
                    );
                    if m.is_none() {
                        op.counters.live_emit_failed += 1;
                    }
                    (m, m.and_then(|m| self.programs.facts(m)))
                }
                (None, None) => match self.programs.module_and_facts(
                    key_hash,
                    sd.stage,
                    sd.push_window,
                    spec_hash,
                ) {
                    Ready::Done(Some((m, f))) => (Some(m), f),
                    // The candidates' facts are loading (first-sight loader): not ready.
                    Ready::Pending => {
                        op.counters.first_sight_pending += 1;
                        self.programs.live().note_not_ready();
                        (None, None)
                    }
                    Ready::Done(None) if wait_for_pixel => {
                        self.programs.live().note_not_ready();
                        (None, None)
                    }
                    // No compiled module for this specialization: the reference compiles one.
                    Ready::Done(None) => {
                        let r = self.programs.module_new_spec(
                            key_hash,
                            key,
                            sd.stage,
                            sd.push_window,
                            spec,
                            spec_hash,
                            || live_input(&sd, self.shaders, mem),
                            has_live_input(&sd),
                            calls.is_some(),
                        );
                        if r.is_some() {
                            op.counters.live_new_spec += 1;
                        }
                        r.map_or((None, None), |(m, f)| (Some(m), f))
                    }
                },
            };
            let mut checks = 0u32;
            if let Some(f) = facts {
                if f.stage != sd.stage {
                    checks |= check::STAGE;
                }
                if f.buffer_count as usize != out.buffers().len() {
                    checks |= check::BUFFERS;
                }
                if f.image_count as usize != out.images().len() {
                    checks |= check::IMAGES;
                }
                // (Sampler counts are not compared: image-heap kinds and sampled-image pairs
                // bind samplers the walk does not list; measured false alarms.)
                if f.wave_size != 0 && sd.wave_size != 0 && f.wave_size != sd.wave_size {
                    checks |= check::WAVE;
                }
            }
            if sd.slot == 3 {
                pixel_unknown = facts.is_none();
                window_end = facts.map(|f| f.push_start).filter(|&p| p != u32::MAX);
                outputs.pixel_mrt = facts.map(|f| f.mrt_mask);
            } else {
                outputs.viewport_index = facts.is_some_and(|f| f.viewport_index);
            }
            let page_table = match (function_code.is_some(), facts) {
                (true, _) | (false, None) => PageTableUse::Unknown,
                (false, Some(f)) if !f.device_address => PageTableUse::None,
                (false, Some(f)) if f.address_writes => PageTableUse::ReadWrite,
                _ => PageTableUse::ReadOnly,
            };
            // The module's address-write fact from every record known now (also call-program
            // modules the host emitted: `Programs::emitted`); looked up only for stages that
            // may write through the page table.
            let reach = stage_pt_reach(
                page_table,
                module_id,
                facts.map(|f| f.address_writes),
                |m| self.programs.address_writes(m),
            );
            match reach {
                PtReach::None => {}
                PtReach::Bounded => op.counters.pt_bounded += 1,
                PtReach::NoModule => op.counters.pt_no_module += 1,
                PtReach::Unbounded => {
                    op.counters.pt_unbounded += 1;
                    op.pt_unbounded = true;
                }
            }
            let stage_bits = if compute {
                shader_bits::COMPUTE
            } else if sd.slot == 3 {
                shader_bits::FRAGMENT
            } else {
                shader_bits::PRE_RASTER
            };
            let a = &mut w.arena;
            let acc_before = a.accesses.len();
            let writes_before = w.writes.len();
            // Binding snapshot.
            let words_before = a.words.len();
            a.words.extend_from_slice(&sd.user_data);
            let user_data = Span32::since(&a.words, words_before);
            let bytes_before = a.bytes.len();
            a.bytes.extend_from_slice(spec);
            let specialization = Span32::since(&a.bytes, bytes_before);
            let words_before = a.words.len();
            a.words.extend_from_slice(out.flattened_srt());
            let flat_srt = Span32::since(&a.words, words_before);
            // Access of walk-appended resources is their indirect root's (decoded only then).
            let (bufs, imgs, smps) = (out.buffers(), out.images(), out.samplers());
            let (bacc, iacc): (&[psvi_shader::Access], &[psvi_shader::Access]) =
                match (plan, cached) {
                    (Some(p), _) => (p.buffer_access(), p.image_access()),
                    (None, Some(c)) => (&c.buffers, &c.images),
                    (None, None) => (&[], &[]),
                };
            let decoded = if bufs.len() > bacc.len() || imgs.len() > iacc.len() {
                Specialization::decode(spec).ok()
            } else {
                None
            };
            let buf_before = a.buffers.len();
            for (i, d) in bufs.iter().enumerate() {
                let root = if i < bacc.len() {
                    i
                } else {
                    decoded
                        .as_ref()
                        .and_then(|s| s.buffers.get(i))
                        .map_or(usize::MAX, |s| s.indirect_root as usize)
                };
                let access = bacc.get(root).copied().unwrap_or_default();
                let (address, bytes) = vsharp_range(&d.dwords);
                let range = GuestRange { address, bytes };
                a.buffers.push(BufferBinding {
                    vsharp: [d.dwords[0], d.dwords[1], d.dwords[2], d.dwords[3]],
                    range,
                    access: bind_access(access),
                });
                let write = access.written || access.atomic;
                if address != 0 && bytes != 0 && !plausible_range(address, bytes) {
                    // Not a buffer the shader can reach on the console (a store through it
                    // would fault): the walk read data words as a descriptor on a path the
                    // shader does not take, or the record count is not a size. The access is
                    // unknown guest memory (the page-table wildcard), never a huge range that
                    // would overlap every other access.
                    a.accesses.push(GuestAccess {
                        range: GuestRange::default(),
                        read: true,
                        write,
                        usage: AccessUsage::PageTable,
                        stages: stage_bits,
                        host_only: false,
                        image: None,
                    });
                } else if address != 0 && bytes != 0 {
                    a.accesses.push(GuestAccess {
                        range,
                        read: access.read || access.atomic || !write,
                        write,
                        usage: if write {
                            AccessUsage::StorageBuffer
                        } else {
                            AccessUsage::UniformBuffer
                        },
                        stages: stage_bits,
                        host_only: false,
                        image: None,
                    });
                }
                if write && address != 0 {
                    // What the GPU can write through the V#: its binding (capped). A stray
                    // descriptor (implausible range) is still bound by the lowering if the op
                    // renders (or refused by its descriptor guard: no writes), so its reach is
                    // its capped range, not all memory.
                    let (r, capped) = bound_write_range(
                        &[d.dwords[0], d.dwords[1], d.dwords[2], d.dwords[3]],
                        address,
                        bytes,
                    );
                    if !plausible_range(address, bytes) {
                        op.counters.stray_capped += 1;
                    } else if capped {
                        op.counters.writes_capped += 1;
                    }
                    w.writes.push(r);
                }
            }
            let buffers = Span32::since(&a.buffers, buf_before);
            let img_before = a.images.len();
            for (k, d) in imgs.iter().enumerate() {
                let root = if k < iacc.len() {
                    k
                } else {
                    decoded
                        .as_ref()
                        .and_then(|s| s.images.get(k))
                        .map_or(usize::MAX, |s| s.indirect_root as usize)
                };
                let access = iacc.get(root).copied().unwrap_or(psvi_shader::Access {
                    read: true,
                    written: false,
                    atomic: false,
                });
                if w.images.len() > 1 << 16 {
                    w.images.clear();
                }
                let (ikey, window, range) = *w
                    .images
                    .entry((d.dwords, d.dword_count))
                    .or_insert_with(|| image_key(&d.dwords, d.dword_count));
                a.images.push(ImageBinding {
                    tsharp: d.dwords,
                    dword_count: d.dword_count,
                    key: ikey,
                    window,
                    access: bind_access(access),
                });
                if d.dwords.iter().all(|&x| x == 0) {
                    continue;
                }
                let write = access.written || access.atomic;
                a.accesses.push(GuestAccess {
                    range,
                    read: !write || access.read,
                    write,
                    usage: if write {
                        AccessUsage::StorageImage
                    } else {
                        AccessUsage::Sampled
                    },
                    stages: stage_bits,
                    host_only: false,
                    image: Some((ikey, window)),
                });
            }
            let images = Span32::since(&a.images, img_before);
            let smp_before = a.samplers.len();
            a.samplers.extend(
                smps.iter()
                    .map(|d| [d.dwords[0], d.dwords[1], d.dwords[2], d.dwords[3]]),
            );
            let samplers = Span32::since(&a.samplers, smp_before);
            let vr_before = a.vertex_resources.len();
            a.vertex_resources.extend_from_slice(&sd.vertex_resources);
            for v in &sd.vertex_resources {
                let (address, bytes) = vsharp_range(&[v[0], v[1], v[2], v[3], 0, 0, 0, 0]);
                if address != 0 && bytes != 0 {
                    a.accesses.push(GuestAccess {
                        range: GuestRange { address, bytes },
                        read: true,
                        write: false,
                        usage: AccessUsage::Vertex,
                        stages: stage_bits,
                        host_only: false,
                        image: None,
                    });
                }
            }
            let vertex_resources = Span32::since(&a.vertex_resources, vr_before);
            let heap_before = a.heap.len();
            for e in &w.heap_log[heap_start..] {
                if let Some((n, kinds)) = &e.answer {
                    let kb = a.heap_kinds.len();
                    a.heap_kinds.extend(kinds.iter().map(|d| d.dwords));
                    a.heap.push(HeapUse {
                        table: GuestRange {
                            address: e.request.base,
                            bytes: e.request.size & !3,
                        },
                        slot_count: *n,
                        kinds: Span32::since(&a.heap_kinds, kb),
                    });
                }
            }
            let heap = Span32::since(&a.heap, heap_before);
            // Wildcards for the planner: images selected through the bindless heap (always a
            // read: heap views are sampled) and guest memory reached through device addresses
            // (a write only when the module's facts say it stores through one).
            if !heap.is_empty() {
                a.accesses.push(GuestAccess {
                    range: GuestRange::default(),
                    read: true,
                    write: false,
                    usage: AccessUsage::ImageHeap,
                    stages: stage_bits,
                    host_only: false,
                    image: None,
                });
            }
            if page_table != PageTableUse::None {
                a.accesses.push(GuestAccess {
                    range: GuestRange::default(),
                    read: true,
                    write: matches!(page_table, PageTableUse::ReadWrite | PageTableUse::Unknown),
                    usage: AccessUsage::PageTable,
                    stages: stage_bits,
                    host_only: false,
                    image: None,
                });
            }
            a.stages.push(StageBinding {
                slot: sd.slot,
                stage: sd.stage,
                code_addr: sd.code_addr,
                module: ModuleRef {
                    module_id,
                    program_key_hash: key_hash,
                    specialization,
                    specialization_hash: spec_hash,
                },
                user_data,
                push_window: sd.push_window,
                buffers,
                images,
                samplers,
                flat_srt,
                heap,
                vertex_resources,
                page_table,
                call_link: function_code.as_ref().map_or(0, |c| c.0),
            });
            let loads_before = w.loads.len();
            out.push_loads(&mut w.loads);
            // Serial post-pass: bytes an overlay entry visible to the op covers are CPU-known
            // (entries are cut by every later-committed shader write over them).
            if let (Some(o), None, true) = (ov, &self.post, use_rust) {
                let mut keep = Vec::new();
                for r in &w.loads[loads_before..] {
                    let mut p = Vec::new();
                    crate::overlay::uncovered(o.trust, o.pending, upto, r.address, r.bytes, &mut p);
                    keep.extend(
                        p.into_iter()
                            .map(|(address, bytes)| GuestRange { address, bytes }),
                    );
                }
                w.loads.truncate(loads_before);
                w.loads.extend(keep);
            }
            w.marks.push(StageMark {
                accesses: Span32::since(&a.accesses, acc_before),
                writes: Span32::since(&w.writes, writes_before),
                loads: Span32::since(&w.loads, loads_before),
            });
            op_checks |= checks;
            if self.detail {
                // A cached program: the Rust walk's stage from the cached access lists (its C
                // plan only when the walk fell back to the C walker).
                let plan = plan.or_else(|| match &out {
                    rwalk::Out::C(_) => self.programs.plan(key_hash),
                    rwalk::Out::R(..) => None,
                });
                let staged = match plan {
                    Some(p) => Some(out.stage(p, self.oracle_bytes)),
                    None => out.stage_access(bacc, iacc, self.oracle_bytes),
                };
                let Some(mut r) = staged else {
                    continue;
                };
                r.module_id = module_id;
                let answers = w.heap_log[heap_start..]
                    .iter()
                    .filter_map(|e| e.answer.clone())
                    .collect();
                w.details.push(StageDetail {
                    key: key(),
                    key_hash,
                    desc: sd,
                    walk: Some(Ok(r)),
                    plan: plan.cloned(),
                    heap: answers,
                    live_call: function_code.is_some(),
                    checks,
                });
            }
        }
        if let (Some(facts), Op::Draw(d)) = (&draw_facts, it.op) {
            let direct = !matches!(
                d.kind,
                DrawKind::Indirect { .. } | DrawKind::IndexIndirect { .. }
            );
            if let Some(m) = facts.mesh_launch
                && (m.primitives_per_group == 0
                    || m.threads == 0
                    || m.wave_size == 0
                    || m.threads % m.wave_size != 0
                    || (m.indirect_buffer && direct))
            {
                op_checks |= check::MESH_LAUNCH;
            }
        }
        if op_checks != 0 {
            w.arena.reasons.push(SafeReason::SelfCheckFailed);
        }
        op.checks = op_checks;
        if op.indirect_args != 0 {
            op.args_access = Some(w.arena.accesses.len() as u32);
            w.arena.accesses.push(GuestAccess {
                range: GuestRange {
                    address: op.indirect_args,
                    bytes: 12,
                },
                read: true,
                write: false,
                usage: AccessUsage::IndirectArgs,
                stages: 0,
                host_only: false,
                image: None,
            });
        }
        if let (Some(facts), Op::Draw(d)) = (&draw_facts, it.op) {
            let mut notes = Vec::new();
            op.state = Some(crate::draw_state::draw_state(
                regs,
                d,
                facts,
                outputs,
                &self.host,
                &mut w.arena,
                &mut notes,
            ));
        }
        op.stages = Span32::since(&w.arena.stages, op.stages.start as usize);
        op.marks = Span32::since(&w.marks, op.marks.start as usize);
        op.heap = Span32::since(&w.heap_log, op.heap.start as usize);
        op.rows = Span32::since(&w.row_log, op.rows.start as usize);
        op.reasons = Span32::since(&w.arena.reasons, op.reasons.start as usize);
        op.details = Span32::since(&w.details, op.details.start as usize);
        if let Some(pf) = &self.post {
            post_facts(pf, w, &mut op, ov.filter(|_| ov_ok), upto);
        }
        w.ops.push(op);
    }
}

/// Whether a failed walk is walked again unflagged for the translator's log: only a speculative
/// (C) walk whose op is not redone serially. A walk the serial post-pass redoes stays quiet.
fn relog_failed_walk(speculative: bool, redone: bool, failed: bool) -> bool {
    speculative && !redone && failed
}

/// Descriptors without a real size: their first 64 MiB (what consumers bind).
#[inline]
pub(crate) fn canon_bytes(bytes: u64) -> u64 {
    if bytes >= 0xffff_ff00 {
        bytes.min(64 << 20)
    } else {
        bytes
    }
}

/// The op's post-pass facts (see [`WorkOp::canon`]): the canonical form of its output
/// accesses and bases, its canonical clipped writes, and per load whether it lies in the
/// GPU-page filter and overlaps the GPU-written set of the batch start.
fn post_facts(
    pf: &PostFacts<'_>,
    w: &mut Worker,
    op: &mut WorkOp,
    ov: Option<crate::overlay::OvRefs<'_>>,
    upto: (u32, u32),
) {
    op.facts = true;
    let a = &w.arena;
    // Accesses in output order: per stage mark, then the dispatch-argument access.
    let canon_before = w.canon.len();
    let bases_before = w.bases.len();
    let marks = op.marks.get(&w.marks);
    if let Some(m) = pf.aliases {
        let mut rel = 0u32;
        let scratch = &mut w.scratch_pieces;
        let mut one = |g: &GuestAccess,
                       rel: u32,
                       canon: &mut Vec<psvi_ir::resolved::CanonRange>,
                       bases: &mut Vec<psvi_ir::resolved::CanonBase>| {
            let bytes = canon_bytes(g.range.bytes);
            if !m.may_alias(g.range.address, bytes) {
                return;
            }
            scratch.clear();
            m.canonical(g.range.address, bytes, scratch);
            if !(scratch.len() == 1 && scratch[0] == (g.range.address, g.range.bytes)) {
                for &(address, bytes) in scratch.iter() {
                    canon.push(psvi_ir::resolved::CanonRange {
                        access: rel,
                        range: GuestRange { address, bytes },
                    });
                }
            }
            if let Some((k, _)) = g.image {
                let c = m.canonical_addr(k.address);
                if c != k.address {
                    bases.push(psvi_ir::resolved::CanonBase {
                        address: k.address,
                        canonical: c,
                    });
                }
            }
        };
        for mk in marks {
            for g in mk.accesses.get(&a.accesses) {
                one(g, rel, &mut w.canon, &mut w.bases);
                rel += 1;
            }
        }
        if let Some(ai) = op.args_access {
            one(&a.accesses[ai as usize], rel, &mut w.canon, &mut w.bases);
        }
        if let Some(t) = &op.targets {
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
                    let c = m.canonical_addr(b);
                    if c != b {
                        w.bases.push(psvi_ir::resolved::CanonBase {
                            address: b,
                            canonical: c,
                        });
                    }
                }
            }
        }
    }
    op.canon = Span32::since(&w.canon, canon_before);
    op.bases = Span32::since(&w.bases, bases_before);
    // Writes (canonical, clipped against the CPU-only ranges) and the page-table store flag.
    let cw_before = w.cwrites.len();
    for mk in marks {
        for r in mk.writes.get(&w.writes) {
            crate::dirty::GpuDirty::clipped_pieces(
                pf.aliases,
                r.address,
                r.bytes,
                pf.cpu_only,
                &mut w.cwrites,
            );
        }
        if mk
            .accesses
            .get(&a.accesses)
            .iter()
            .any(|g| g.write && g.usage == AccessUsage::PageTable)
        {
            op.pt_write = true;
        }
    }
    op.cwrites = Span32::since(&w.cwrites, cw_before);
    // Loads: GPU-page filter and the GPU-written set of the batch start.
    w.load_flags.resize(w.loads.len(), 0);
    for mk in marks {
        let s = mk.loads.start as usize;
        for (i, r) in mk.loads.get(&w.loads).iter().enumerate() {
            let in_pages = pf.gpu_pages.is_none_or(|p| {
                let mut x = r.address & !0xfff;
                while x < r.address + r.bytes {
                    if p.contains(&x) {
                        return true;
                    }
                    x += 0x1000;
                }
                false
            });
            let mut f = 0u8;
            if in_pages {
                f |= load_flag::IN_GPU_PAGES;
                // Bytes an overlay entry covers are CPU-known as of the batch start (writes of
                // earlier ops of this batch are still checked through the write index).
                // Diagnostic split (only after a wildcard entered the set): the load is covered
                // by a known write range, or only by a wildcard.
                let wild = pf.dirty.has_wildcard();
                let sp = &mut w.scratch_pieces;
                let (dirty, range_dirty) = match ov {
                    Some(o) => {
                        let mut p = Vec::new();
                        crate::overlay::uncovered(
                            o.trust, o.pending, upto, r.address, r.bytes, &mut p,
                        );
                        let d = p.iter().any(|&(a, n)| pf.dirty.overlaps_with(a, n, sp));
                        let rd = d
                            && (!wild
                                || p.iter()
                                    .any(|&(a, n)| pf.dirty.overlaps_ranges_with(a, n, sp)));
                        (d, rd)
                    }
                    None => {
                        let d = pf.dirty.overlaps_with(r.address, r.bytes, sp);
                        let rd =
                            d && (!wild || pf.dirty.overlaps_ranges_with(r.address, r.bytes, sp));
                        (d, rd)
                    }
                };
                if dirty {
                    f |= load_flag::DIRTY_AT_START;
                }
                if range_dirty {
                    f |= load_flag::RANGE_DIRTY_AT_START;
                }
            }
            w.load_flags[s + i] = f;
        }
    }
}

/// End of the guest GPU address space a buffer can reach (the platform's mappings end below
/// 2^43 on every capture; descriptors read from data words land far above).
const GUEST_VA_END: u64 = 1 << 44;

/// Whether a buffer descriptor's range is one the shader can reach: at most 4 GiB (the record
/// count is 32 bits and real buffers stay below that) and inside the guest address space.
pub(crate) fn plausible_range(address: u64, bytes: u64) -> bool {
    bytes <= 1 << 32
        && address
            .checked_add(bytes)
            .is_some_and(|e| e <= GUEST_VA_END)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_failed_speculative_walks_that_stand_are_walked_again() {
        // Parallel walk that missed a frozen heap answer: redone serially, stays quiet.
        assert!(!relog_failed_walk(true, true, true));
        // Parallel walk that failed on its own: walked again for the translator's message.
        assert!(relog_failed_walk(true, false, true));
        // Walks that succeeded, and serial (unflagged) walks, which log themselves.
        assert!(!relog_failed_walk(true, false, false));
        assert!(!relog_failed_walk(false, false, true));
        assert!(!relog_failed_walk(false, true, true));
        // The flag the parallel walks pass is the C interface's speculative walk.
        assert_eq!(psvi_shader::WALK_SPECULATIVE, 1 << 2);
    }
}

/// `PSVI_DIAG_SLOW_WALK_MS=<ms>` (opt-in): walks that take longer are logged (`DIAG-WALK`).
fn slow_walk_ms() -> Option<u64> {
    static MS: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *MS.get_or_init(|| {
        std::env::var("PSVI_DIAG_SLOW_WALK_MS")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .filter(|&v: &u64| v > 0)
    })
}

#[allow(clippy::too_many_arguments)]
fn log_slow_walk(kind: &str, t: std::time::Instant, lim: u64, index: u32, code: u64, key: u64, ok: bool) {
    let ms = t.elapsed().as_secs_f64() * 1e3;
    if ms > lim as f64 {
        eprintln!("DIAG-WALK {kind} {ms:.0} ms op {index} code {code:016x} key {key:016x} ok={ok}");
    }
}
