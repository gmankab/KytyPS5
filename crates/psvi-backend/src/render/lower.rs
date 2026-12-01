//! CPU half of the shared renderer: resolved draws/dispatches (the resolve contract) become plan
//! ops with access sets and record ops, per planning unit, with no device involved. The device
//! half ([`super::device`]) creates what a unit asks for ([`UnitNeeds`]), plans, records and
//! submits.
//!
//! The logic is the offline harness's (psvi-firstpix frame.rs `run`, CPU preparation and the
//! per-pass plan/record input construction), restated over the contract and split into
//! "prepare one op" ([`Lowering::push`]) and "build one unit" ([`Lowering::build_unit`]).

use ash::vk;
use psvi_ir::plan::input::{
    Access, AccessKind, Attachment, DepthUse, ImageRange, Layout, OpKind, PlanInput, Range,
    TargetSet, Usage, access_flags, shader,
};
use psvi_ir::resolved::{ResolvedKind, ResolvedOp, ResolvedSegment, ShaderWork};
use psvi_ir::{DispatchKind, DrawKind, Op};
use psvi_pipeline::bind_facts::BindFacts;
use psvi_pipeline::key::GraphicsPipelineKey;
use psvi_record::aspect;
use psvi_record::bind::{
    self, ARENA, BoundBuffer, FAULT_BUFFER, GuestRead, PAGE_TABLE, StageView, WHOLE,
};
use psvi_record::dynamic::{Dynamic, dynamic};
use psvi_record::guard::SLOT_BYTES;
use psvi_record::input::{
    Clear, ClearValue, Copy, CopyRegion, DescKind, Dispatch, DispatchArgs, Draw, DrawArgs,
    ImageUseLayout, IndexBuffer, RecOp, RecordInput, Span, VertexBuffer,
};
use psvi_record::lower::{
    self as rl, DbRegs, GuardUse, LowerError, MeshParams, MeshPush, PUSH_CLIP_PLANES,
    PUSH_OBJECT_ID, index_elem, mesh,
};
use psvi_record::upload::Arena;
use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::Arc;

use super::tex::{Deferred, Region, Seeds, TargetRef, TexSource, Textures, format_aspects};

/// The indirect guard's slot buffer (clamped records) and job buffer.
pub const GUARD: u32 = 53;
pub const GUARD_JOBS: u32 = 54;
/// The unit's loop report buffer (`psvi_pipeline::fuel`: word 0 is 1 once a loop cap fired).
pub const LOOP_REPORT: u32 = 55;
/// First render-target resource id.
pub const TARGET_ID0: u32 = 100;
/// Most render targets alive at once.
pub const MAX_TARGETS: u32 = 900;
/// Most array layers a render target image holds.
pub const MAX_TARGET_LAYERS: u32 = 64;
/// Unit-local staging buffers (target start contents) and readback buffers.
pub const STAGING_ID0: u32 = 1000;
pub const READBACK_ID0: u32 = 2000;
/// Shared heap textures (`TexSource::Heap`; persistent, like targets): `HEAP_SHARED_ID0 +
/// slot`, below [`TEX_IMG0`] (readbacks of a unit stay below it).
pub const HEAP_SHARED_ID0: u32 = TEX_IMG0 - super::heap::MAX_SHARED as u32;
/// First texture image resource id (frame-local).
pub const TEX_IMG0: u32 = 3000;
/// First view id of the persistent texture cache (frame views stay below it).
pub const CACHE_VIEW0: u32 = 1 << 18;

/// Module facts by module id (the host loads them from its shader store).
pub trait ModuleSource {
    fn facts(&self, module_id: u64) -> Option<Arc<BindFacts>>;
    /// Where the module's loop trip count comes from, when it is a flattened-SRT word
    /// ([`psvi_pipeline::trip::srt_trip`]); hosts that do not read the SPIR-V say `None` and
    /// the loop budget charges the cap.
    fn loop_trip(&self, _module_id: u64) -> Option<psvi_pipeline::trip::SrtTrip> {
        None
    }
}

/// Environment: the loop budget of one unit in loop iterations (`0` = off).
pub const LOOP_BUDGET_ENV: &str = "PSVI_RENDER_LOOP_BUDGET";

/// Default loop budget of one unit. An estimate, not a measurement: a card that makes on the
/// order of 1e9 simple loop iterations a second stays well under a second per unit, far from
/// the 2 s after which Windows resets the card. To be calibrated on the bench.
pub const DEFAULT_LOOP_BUDGET: u64 = 400_000_000;

/// The loop bound taken for a module whose facts do not carry one: the worst module of the
/// run-01 store at the default cap (80 loops x 65,536).
pub const UNKNOWN_LOOP_BOUND: u64 = 80 * 65_536;

/// The loop iterations one invocation is charged with in the budget. `BindFacts::loop_bound`
/// is `fuel::iteration_bound`: a cap for every loop and every call site of a loop-containing
/// function, which grows with the module's shape even when no cap ever fires. The reference
/// charges one counter to the whole invocation (all its counted loops together,
/// `SpirvEmitter.h`: "all its loops together"; `spirvEmitterProgram.cpp` `EmitLoopFuelGuard`:
/// one `loop_fuel_variable` advanced by every counted loop). So the cap is a per-invocation
/// trip count, and that is what the cost estimate uses. A smaller bound in the facts (a module
/// with no loops, or a host that knows the trip counts) is kept.
fn loop_budget_bound(facts: &BindFacts) -> u64 {
    let cap = psvi_pipeline::fuel::FuelConfig::from_env().map_or(u64::MAX, u64::from);
    facts.loop_bound.unwrap_or(UNKNOWN_LOOP_BOUND).min(cap)
}

/// Environment: the most loop iterations one op may cost when the host splits units (`0` =
/// no ceiling). Unset: [`DEFAULT_LOOP_CEILING_UNITS`] loop budgets.
pub const LOOP_CEILING_ENV: &str = "PSVI_RENDER_LOOP_CEILING";

/// Default ceiling of one op, in loop budgets. The cost is a worst case (every invocation
/// runs the whole loop cap), not a measurement: the reference has no budget at all, only the
/// per-invocation loop cap, and the ops the budget refused in the title's world frames (up
/// to 524,288 invocations x 65,536: 86 budgets; one such page-table writer refused at 64
/// budgets tainted all memory for the rest of the run) report no cap firing (3,882 loop
/// reports of a world run, none with a cap fired). 256 budgets admit them; a dispatch whose
/// worst case is larger still is refused.
pub const DEFAULT_LOOP_CEILING_UNITS: u64 = 256;

fn loop_ceiling_from_env(budget: u64) -> u64 {
    std::env::var(LOOP_CEILING_ENV)
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(budget.saturating_mul(DEFAULT_LOOP_CEILING_UNITS))
}

fn loop_budget_from_env() -> u64 {
    std::env::var(LOOP_BUDGET_ENV)
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(DEFAULT_LOOP_BUDGET)
}

/// What a pipeline is built from.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum PipelineDesc {
    Graphics {
        key: Box<GraphicsPipelineKey>,
        /// Rect-list parameters of the pixel module (only for rect-list keys).
        rect: Vec<psvi_pipeline::bind_facts::RectParam>,
    },
    Compute {
        module_id: u64,
    },
}

/// Turns pipeline descriptions into keys of the host's pipeline source (interned; a new
/// description starts its compile at once, off the frame path).
pub trait PipelineRequests {
    fn request(&self, desc: &PipelineDesc) -> u64;
}

/// Registers of the draw's state snapshot the renderer reads besides the contract (until the
/// contract carries them: contract request in the backend README).
#[derive(Clone, Copy, Debug, Default)]
pub struct RegFacts {
    pub db: DbRegs,
    /// GE_INDX_OFFSET.
    pub index_offset: u32,
    /// VGT_PRIMITIVE_TYPE & 0x3f.
    pub prim_type: u32,
    /// Colour targets with DCC per slot: (metadata address, CB_COLOR_CLEAR_WORD1:0).
    pub dcc: [Option<(u64, u64)>; 8],
    /// COMPUTE_NUM_THREAD_X/Y/Z as written (the work group's threads per axis; all zero: not
    /// known). A USE_THREAD_DIMENSIONS dispatch launches `ceil(threads / these)` groups
    /// ([`thread_groups`]).
    pub num_threads: [u32; 3],
}

/// COMPUTE_NUM_THREAD_X (sh register; Y and Z follow).
pub const COMPUTE_NUM_THREAD_X: u32 = 0x207;

/// The work groups of a DISPATCH_INITIATOR.USE_THREAD_DIMENSIONS dispatch of `threads` per axis,
/// as the reference's command processor launches them (renderCompute.cpp: `threads / size`
/// rounded up, a size of 0 counting as 1; the translated module masks the threads past the
/// extent). With the group size not known (`num_threads` all zero) the thread counts are
/// returned (the old launch: every thread a group, the extra ones masked).
#[must_use]
pub fn thread_groups(threads: [u32; 3], num_threads: [u32; 3]) -> [u32; 3] {
    if num_threads == [0; 3] {
        return threads;
    }
    std::array::from_fn(|a| threads[a].div_ceil(num_threads[a].max(1)))
}

impl RegFacts {
    /// The DCC facts of the colour targets from the context registers (`cx(offset)`).
    pub fn dcc_from_cx(cx: impl Fn(u32) -> u32) -> [Option<(u64, u64)>; 8] {
        let regs: Vec<u32> = (0..0x400u32).map(&cx).collect();
        let mut out = [None; 8];
        for (s, o) in out.iter_mut().enumerate() {
            if let Some(c) = psvi_desc::target::ColorTarget::decode(&regs, s)
                && !c.is_disabled()
                && c.dcc_enable
                && c.dcc != 0
            {
                *o = Some((
                    c.dcc,
                    u64::from(regs[0x323 + s * 15]) | (u64::from(regs[0x324 + s * 15]) << 32),
                ));
            }
        }
        out
    }
}

/// The device's upload arena of the open frame, for decisions that read GPU-written bytes
/// (DCC metadata keys): reads wait until the GPU completed everything submitted.
pub trait ArenaAccess {
    fn read(&mut self, offset: u64, bytes: u64) -> Option<Vec<u8>>;
    /// Several ranges at once (a device copies them into host-cached memory in one submit:
    /// CPU reads from mapped VRAM are slow).
    fn read_many(&mut self, ranges: &[(u64, u64)]) -> Option<Vec<Vec<u8>>> {
        ranges.iter().map(|&(o, n)| self.read(o, n)).collect()
    }
    fn fill(&mut self, offset: u64, bytes: u64, value: u8);
}

/// One resolved draw/dispatch handed to the renderer.
#[derive(Clone, Copy)]
pub struct OpIn<'a> {
    /// Caller's identity of the op (diagnostics; the replay uses the oracle ordinal).
    pub tag: u64,
    pub seg: &'a ResolvedSegment,
    pub op: &'a ResolvedOp,
    /// The scan op (draw kind, instances, index state, dispatch kind).
    pub scan: &'a Op,
    pub regs: RegFacts,
    /// Dispatches the translator proved to be a uniform buffer fill (base, bytes, value).
    pub fill: Option<(u64, u64, u32)>,
}

/// Diagnostics (`PSVI_DIAG_PTW`, off by default): when on, every refusal's text is kept in
/// [`DIAG_LAST_REFUSAL`] so a host can name why an op it sees refused was refused.
pub static DIAG_LAST_REFUSAL_ON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
pub static DIAG_LAST_REFUSAL: std::sync::Mutex<String> = std::sync::Mutex::new(String::new());

/// Why an op was not rendered (each counted; ops after it that read what it writes are
/// refused as upstream-missing).
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum Refusal {
    #[error("not a draw or dispatch")]
    NotShaderWork,
    #[error("safe-lane reason {0:?} from resolve")]
    Resolve(psvi_ir::SafeReason),
    #[error("walk depends on GPU-written memory (gpu_dependent): refused by policy")]
    GpuDependent,
    #[error("slot {0}: no compiled module (needs a live translation)")]
    NoModule(u8),
    #[error("module {0:016x}: no binding facts")]
    NoFacts(u64),
    #[error("needs the image heap (no host heap slot)")]
    ImageHeap,
    #[error("mesh module without mesh launch info")]
    NoMeshLaunch,
    #[error("no draw state in the contract")]
    NoDrawState,
    #[error("pipeline key: {0}")]
    Key(String),
    #[error("bind: {0}")]
    Bind(String),
    #[error("lower: {0}")]
    Lower(String),
    #[error("texture: {0}")]
    Texture(String),
    #[error("{0}")]
    NotWired(String),
    #[error("upstream-missing: reads what refused op {0} should have written")]
    Upstream(u64),
    /// [`TaintCarry`]: reads what a refused op of an earlier frame should have written and
    /// nothing wrote since.
    #[error("upstream-missing (carried): reads what refused op {0} of an earlier frame should have written")]
    Carried(u64),
    #[error("refused by the host: {0}")]
    Host(String),
    #[error("render targets: {0}")]
    Targets(String),
    #[error("descriptor guard: {0}")]
    Descriptor(String),
}

impl Refusal {
    /// A short category (counters).
    pub fn category(&self) -> &'static str {
        match self {
            Self::NotShaderWork => "not-shader-work",
            Self::Resolve(_) => "resolve-safe-lane",
            Self::GpuDependent => "gpu-dependent",
            Self::NoModule(_) => "no-module",
            Self::NoFacts(_) => "no-facts",
            Self::ImageHeap => "image-heap",
            Self::NoMeshLaunch => "no-mesh-launch",
            Self::NoDrawState => "no-draw-state",
            Self::Key(_) => "pipeline-key",
            Self::Bind(_) => "bind",
            Self::Lower(_) => "lower",
            Self::Texture(_) => "texture",
            Self::NotWired(_) => "not-wired",
            Self::Upstream(_) => "upstream-missing",
            Self::Carried(_) => "upstream-carried",
            Self::Host(_) => "host",
            Self::Targets(_) => "targets",
            Self::Descriptor(_) => "descriptor",
        }
    }
}

impl From<LowerError> for Refusal {
    fn from(e: LowerError) -> Self {
        Refusal::Lower(e.to_string())
    }
}

/// Policy for ops whose walk read GPU-written memory (`ShaderWork::gpu_dependent`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuDependentPolicy {
    /// Refuse (safe lane) and taint what they write: can never run a variant chosen from
    /// stale memory. The live default until the GPU-side walk exists.
    Refuse,
    /// Render as resolved (only when the host vouches for the module, e.g. the offline replay's
    /// late-memory resolve plus the module-equality check).
    Render,
}

/// A render target of the renderer (persistent across units and frames).
#[derive(Clone, Debug)]
pub struct TargetSlot {
    pub address: u64,
    pub width: u32,
    pub height: u32,
    /// The attachment view format (colour) / depth-stencil format.
    pub format: vk::Format,
    pub aspects: u8,
    pub id: u32,
    /// Canonical address (identity; `address` is what is read and compared).
    pub canon: u64,
    /// Defined in the plan (and created on the device) already.
    pub defined: bool,
    /// Some op binds it as a storage image.
    pub storage: bool,
    /// Frame of the last use (ageing).
    pub last_frame: u32,
    /// False once retired (the slot may be reused).
    pub alive: bool,
    /// Guest tile mode (raw SW_MODE) of the attachment that bound it; `None`: not known (the
    /// target cannot be reloaded from guest memory).
    pub tile: Option<u8>,
    /// Buffer writes of the frame (`Lowering::target_writes`) the image has seen: later ones
    /// over its memory make it stale.
    pub synced: usize,
    /// Guest address of the attachment that last bound it. Equal to `address` unless a draw
    /// through an aliased mapping (the same canonical address) reached it: a host presenting
    /// the buffer at `address` can then tell the image holds another surface's draws.
    pub drawn_at: u64,
    /// Array layers of the image (1: a plain 2D target). One device image holds every layer of
    /// a guest array surface, as the reference's texture cache holds one image per surface;
    /// draws render one layer through a per-layer attachment view, textures see all layers.
    pub layers: u32,
    /// Guest bytes between two layers (0 for a single layer).
    pub layer_stride: u64,
    /// GPU-written since the image last took guest memory (a draw rendered it or an op stored
    /// to it): the reference's `IsGpuModified`, which decides whether a buffer write starting
    /// inside the image refreshes it (textureCache.cpp InvalidateMemoryFromGPU).
    pub gpu_written: bool,
}

/// One prepared op.
#[derive(Clone, Debug)]
struct Prep {
    tag: u64,
    pipeline: u64,
    descs: Vec<psvi_record::input::Desc>,
    push: Vec<u32>,
    draw_args: Option<DrawArgs>,
    dispatch: Option<[u32; 3]>,
    state: Option<Dynamic>,
    buffers: Vec<BoundBuffer>,
    vertex: Vec<u64>,
    index: Option<IndexBuffer>,
    views: Vec<(usize, u8)>,
    compute: bool,
    program: u64,
    page_table: bool,
    /// The op's stages bind the loop report buffer / one of its modules has loops.
    loop_report: bool,
    loops: bool,
    mesh: Option<MeshPush>,
    mesh_params: Option<u64>,
    guard: Option<GuardUse>,
    /// Loop iterations the op can make at most (invocations x the modules' per-invocation loop
    /// bound, [`loop_budget_bound`]); 0 for ops the loop budget does not cover.
    cost: u64,
    /// The mesh module reads its draw parameters from a task payload (`mesh_task`): the
    /// pipeline's task stage forwards the guard slot of the draw's record.
    task: bool,
    writes_memory: bool,
    db_clear: Option<(u8, f32, u32)>,
    db_values: (f32, u32),
    htile: Option<(u64, bool)>,
    xor: bool,
    fill: Option<(u64, u64, u32)>,
    planes: (u64, u64),
    /// Target set of a draw (indices into the target table: colour slots, depth).
    targets: TargetSetRef,
    /// Samples through the image heap (set 1).
    heap: bool,
    /// Colour targets with DCC: (slot, metadata address, clear words).
    dcc: Vec<(u8, u64, u64)>,
    /// Module ids per stage slot (pre-submit log).
    modules: [u64; 4],
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct TargetSetRef {
    color: [Option<u32>; 8],
    depth: Option<u32>,
    /// The array layer each attachment renders (`CB_COLOR_VIEW` / `DB_DEPTH_VIEW` slice start).
    color_layer: [u16; 8],
    depth_layer: u16,
}

impl Prep {
    fn writes(&self, address: u64, len: u64) -> bool {
        self.writes_memory
            || self
                .buffers
                .iter()
                .any(|b| b.written && address < b.guest + b.bytes && b.guest < address + len)
    }
}

/// What a unit needs created on the device before it runs.
#[derive(Default, Debug)]
pub struct UnitNeeds {
    /// Targets to create (indices into the target table).
    pub new_targets: Vec<u32>,
    /// Target start contents and seed textures of the frame table: (staging id, target index
    /// or `u32::MAX` for a texture, aspect, bytes).
    pub target_starts: Vec<(u32, u32, u8, Vec<u8>)>,
    /// Texture images `[first, len)` of the frame table to create (views likewise).
    pub new_images: std::ops::Range<usize>,
    pub new_views: std::ops::Range<usize>,
    pub new_samplers: std::ops::Range<usize>,
    /// Texture ids of the previous frame retired at the start of this unit.
    pub retired_images: Vec<u32>,
    /// Texture-cache images / views (indices into [`Lowering::cache`]) whose guest memory
    /// changed while an earlier unit was open: no op of this unit binds them, so the device half
    /// destroys them before it runs (in-flight work of earlier units keeps them alive through
    /// the deferred destruction).
    pub cache_retired_images: Vec<usize>,
    pub cache_retired_views: Vec<usize>,
    /// Heap-table images / views evicted while an earlier unit was open (their elements were
    /// released by the mirror): destroyed by the device half like the cache's.
    pub heap_retired_images: Vec<usize>,
    pub heap_retired_views: Vec<usize>,
    /// Guard slots used by the unit and their jobs (device addresses filled at device time).
    pub guard: Vec<GuardUse>,
    /// First arena word of the guard's source binding (job source words are relative to it).
    pub guard_source_word: u32,
    /// Per guard record: an op of the unit writes it (pre-submit log).
    pub guard_written: Vec<bool>,
    /// Ops reading through the page table: the device half keeps the table current.
    pub page_table: bool,
    /// Ops bind the loop report buffer: the device half provides it and reads it back.
    pub loop_report: bool,
    /// Tags of the rendered ops with loops in a module (the ops a fired cap can come from).
    pub loop_tags: Vec<u64>,
    /// (op index in the unit's plan input, arena offset of the 6-dword block, index offset)
    /// of indirect-buffer mesh parameter blocks whose index address is patched at device time.
    pub mesh_blocks: Vec<(u64, Option<u64>)>,
    /// Push-word patches at device time: (push table start, patch).
    pub push_patches: Vec<(u32, PushPatch)>,
    /// Readbacks: (readback id, target index, aspect, array layer, bytes).
    pub readbacks: Vec<(u32, u32, u8, u32, u64)>,
    /// Caller tags of the rendered ops, in order (pre-submit log, reports).
    pub tags: Vec<u64>,
    /// Per rendered op (pre-submit log): tag, module ids per stage slot, compute, indirect
    /// (through the guard), direct group counts / draw count.
    pub op_info: Vec<OpInfo>,
}

/// One rendered op of a unit, as the pre-submit log names it.
#[derive(Clone, Copy, Debug, Default)]
pub struct OpInfo {
    pub tag: u64,
    /// Index of the op in the unit's plan input (maps breadcrumb nodes to ops).
    pub op_index: u32,
    pub modules: [u64; 4],
    pub compute: bool,
    pub indirect: bool,
    pub dims: [u32; 3],
}

impl std::fmt::Display for OpInfo {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}:{}", self.tag, if self.compute { "cs" } else { "gfx" })?;
        for m in self.modules.iter().filter(|m| **m != 0) {
            write!(f, ":{m:016x}")?;
        }
        if self.indirect {
            write!(f, ":ind")
        } else if self.compute {
            write!(f, ":{}x{}x{}", self.dims[0], self.dims[1], self.dims[2])
        } else {
            Ok(())
        }
    }
}

/// Push dwords 0..5 that need a device address.
#[derive(Clone, Copy, Debug)]
pub enum PushPatch {
    /// Mesh push data with the index at an arena offset.
    Mesh(MeshPush),
    /// The arena address of a parameter block.
    ArenaBlock(u64),
    /// The mesh parameters of a guard slot.
    GuardSlot(u32),
    /// The task stage's guard slot: its mesh parameters and launch.
    TaskSlot(u32),
}

/// One built unit.
#[derive(Default)]
pub struct Unit {
    pub pi: PlanInput,
    pub ri: RecordInput,
    pub needs: UnitNeeds,
    /// Ops rendered (draws + dispatches) and HTile dispatches turned into clears.
    pub ops: u32,
    pub htile_clears: u32,
    pub fills_applied: u32,
}

/// Counters.
#[derive(Clone, Debug, Default)]
pub struct LowerStats {
    pub pushed: u64,
    pub prepared: u64,
    /// Refusals per category.
    pub refused: std::collections::BTreeMap<&'static str, u64>,
    pub examples: Vec<String>,
    pub units: u64,
    pub frames: u64,
    pub targets_created: u64,
    pub targets_retired: u64,
    pub textures: u64,
    pub arena_bytes_max: u64,
    /// "frame region full" refusals: before staging (the region was 7/8 full) / after staging
    /// (the op's own bytes would have overfilled it: they were given back), and the bytes
    /// given back.
    pub frame_full_before: u64,
    pub frame_full_rolled_back: u64,
    pub frame_full_rolled_back_bytes: u64,
    /// The most frame-region bytes one op staged (refresh before it included).
    pub op_frame_bytes_max: u64,
    /// Ops logged for staging 16 MiB or more (the first 40 are).
    pub large_ops: u64,
    /// Indirect dispatches whose thread dimensions (read from guest memory) were over the caps,
    /// and those of them refused as a consequence of a refused producer of the arguments.
    pub dims_over_cap: u64,
    pub dims_over_cap_upstream: u64,
    /// Indirect thread-dimension dispatches whose arguments came from the GPU's bytes
    /// ([`Lower::dims_from_gpu`]), and those of them whose guest-memory words differed (the
    /// CPU read would have dispatched stale or garbage counts).
    pub dims_from_gpu: u64,
    pub dims_from_gpu_differ: u64,
    /// Indirect thread-dimension dispatches lowered with no host wait
    /// ([`Lowering::thread_dims_device`]: a `GuardJob::ThreadDims` slot), and those the GPU
    /// could not feed (the module has no extent binding or the device cannot bind the slot):
    /// dispatched directly with read words, as [`ThreadDimsSource::Arena`] does.
    pub dims_device: u64,
    pub dims_device_unbound: u64,

}

/// Settings of the CPU half.
#[derive(Clone, Debug)]
pub struct LowerConfig {
    pub gpu_dependent: GpuDependentPolicy,
    /// The host binds the image heap (set 1) for heap modules ([`super::heap::HeapHost`]).
    pub heap: bool,
    /// Bytes the heap textures may hold (residency budget).
    pub heap_budget: u64,
    /// Frames a render target may go unused before it is retired.
    pub target_max_age: u32,
    /// Sampled CPU-written textures go through the persistent texture cache (detiled and
    /// uploaded once, reused across ops and frames until their memory changes) instead of the
    /// frame's upload arena.
    pub texture_cache: bool,
}

/// Default bytes of the arena's persistent region (guest copies kept across frames).
pub const ARENA_PERSIST_BYTES: u64 = 2048 << 20;
/// Default bytes of each of the arena's two frame regions.
pub const ARENA_FRAME_BYTES: u64 = 512 << 20;
/// The largest arena (one device buffer; RADV caps maxBufferSize at 4 GiB).
pub const ARENA_MAX_BYTES: u64 = 4 << 30;
/// The smallest arena [`arena_max_for_device`] gives.
pub const ARENA_MIN_BYTES: u64 = 1 << 30;

/// The arena's budget (bytes, for [`Lowering::configure_arena_max`]) on a device whose VRAM
/// room (the driver's budget) is `room` bytes: a quarter of it, at most [`ARENA_MAX_BYTES`],
/// at least [`ARENA_MIN_BYTES`]; `room == 0` (not known) gives [`ARENA_MAX_BYTES`]. The
/// arena is allocated whole at the start; a fixed 4 GiB took 4,032 of the 10,259 MiB the
/// l2_texcache1 run held on a 16 GiB card, beside the image heap and the caches.
pub fn arena_max_for_device(room: u64) -> u64 {
    if room == 0 {
        return ARENA_MAX_BYTES;
    }
    (room / 4).clamp(ARENA_MIN_BYTES, ARENA_MAX_BYTES)
}

impl Default for LowerConfig {
    fn default() -> Self {
        Self {
            gpu_dependent: GpuDependentPolicy::Refuse,
            heap: false,
            heap_budget: 6144 << 20,
            target_max_age: 8,
            texture_cache: true,
        }
    }
}

/// Why the page-table writes of an op cannot be bounded: a refused one taints all guest memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PtUnbounded {
    /// A written buffer whose V# the walk could not place (an implausible descriptor; resolve
    /// records it as a page-table write with no range).
    StrayDescriptor,
    /// A stage that may write through the page table has no compiled module (its translation
    /// is pending): whether and where it writes is not known.
    NoModule,
    /// The stage's module facts are not known to the lowering yet.
    NoFacts,
    /// The module writes through device addresses (ranges no walk names).
    AddressWrites,
}

/// What an op may write through the page table (device addresses), beyond its bound buffers
/// and images ([`Lowering::page_table_writes`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PageTableWrites {
    /// No page-table write access.
    None,
    /// Resolve marked page-table writes for want of facts (module not compiled at walk time,
    /// call program), and every such stage's module is known not to write through device
    /// addresses: the op's writes are its bound ranges.
    Excluded,
    Unbounded(PtUnbounded),
}

/// Refused ops with page-table write accesses by bound (cumulative): bounded ones tainted only
/// their bound ranges, unbounded ones all guest memory (the old rule).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PtwStats {
    pub bounded: u64,
    pub stray: u64,
    pub no_module: u64,
    pub no_facts: u64,
    pub address_writes: u64,
}

impl PtwStats {
    pub fn unbounded(&self) -> u64 {
        self.stray + self.no_module + self.no_facts + self.address_writes
    }
    fn count(&mut self, p: PageTableWrites) {
        match p {
            PageTableWrites::None => {}
            PageTableWrites::Excluded => self.bounded += 1,
            PageTableWrites::Unbounded(PtUnbounded::StrayDescriptor) => self.stray += 1,
            PageTableWrites::Unbounded(PtUnbounded::NoModule) => self.no_module += 1,
            PageTableWrites::Unbounded(PtUnbounded::NoFacts) => self.no_facts += 1,
            PageTableWrites::Unbounded(PtUnbounded::AddressWrites) => self.address_writes += 1,
        }
    }
}

/// [`Lowering::page_table_writes`] with the facts lookup `addr_writes` (module id ->
/// `has_address_writes`, `None`: unknown).
///
/// Resolve adds one range-less page-table access per stage whose page-table use is
/// `ReadWrite`/`Unknown` (written for those) and one per written buffer whose V# it could not
/// place. The latter writes somewhere no fact bounds, so more written page-table accesses than
/// such stages means unbounded. Otherwise each such stage's module decides: compiled, known,
/// and without address writes, the stage's writes are its bound buffers and images (the access
/// list the program's plan classified, as for every rendered op).
pub fn page_table_writes_with(
    seg: &ResolvedSegment,
    w: &ShaderWork,
    addr_writes: impl Fn(u64) -> Option<bool>,
) -> PageTableWrites {
    use psvi_ir::resolved::{AccessUsage, PageTableUse};
    let pt = seg
        .op_accesses(w)
        .iter()
        .filter(|a| a.write && a.usage == AccessUsage::PageTable)
        .count();
    if pt == 0 {
        return PageTableWrites::None;
    }
    let stages = w.stages.get(&seg.stages);
    let writing: Vec<_> = stages
        .iter()
        .filter(|sb| matches!(sb.page_table, PageTableUse::ReadWrite | PageTableUse::Unknown))
        .collect();
    if pt > writing.len() {
        return PageTableWrites::Unbounded(PtUnbounded::StrayDescriptor);
    }
    for sb in writing {
        let Some(mid) = sb.module.module_id else {
            return PageTableWrites::Unbounded(PtUnbounded::NoModule);
        };
        match addr_writes(mid) {
            None => return PageTableWrites::Unbounded(PtUnbounded::NoFacts),
            Some(true) => return PageTableWrites::Unbounded(PtUnbounded::AddressWrites),
            Some(false) => {}
        }
    }
    PageTableWrites::Excluded
}

/// At most this many expired carried-taint ranges are remembered ([`Lowering::expired`]);
/// beyond it the record starts over.
const EXPIRED_MAX: usize = 1 << 18;

/// Taint of refused ops (upstream-missing, transitive). The frame's taint is reset per frame;
/// the carried taint ([`TaintCarry`]) uses the same sets across frames.
#[derive(Default)]
struct Taint {
    /// Guest ranges (lo -> (hi, op)), disjoint (a later writer replaces the overlapped part).
    ranges: std::collections::BTreeMap<u64, (u64, u64)>,
    /// Image addresses written by refused ops.
    images: HashMap<u64, u64>,
    /// Any refused op wrote through the page table (all guest memory).
    all: Option<u64>,
}

impl Taint {
    fn clear(&mut self) {
        self.ranges.clear();
        self.images.clear();
        self.all = None;
    }
    fn is_empty(&self) -> bool {
        self.ranges.is_empty() && self.images.is_empty() && self.all.is_none()
    }
    /// Bytes of the tainted ranges.
    fn bytes(&self) -> u64 {
        self.ranges.iter().map(|(l, (h, _))| h - l).sum()
    }
    /// Taints `[lo, hi)` for refused op `op` (overlapped parts of older entries go to `op`).
    fn insert(&mut self, lo: u64, hi: u64, op: u64) {
        if lo >= hi {
            return;
        }
        self.remove_range(lo, hi);
        self.ranges.insert(lo, (hi, op));
    }
    /// Drops `[lo, hi)` from the tainted ranges (entries partly inside keep their remainders).
    /// Returns the bytes dropped.
    fn remove_range(&mut self, lo: u64, hi: u64) -> u64 {
        if lo >= hi {
            return 0;
        }
        // Disjoint entries ordered by `lo` are ordered by `hi` too: walk back from `hi` while
        // the entries still end above `lo`.
        let hit: Vec<(u64, (u64, u64))> = self
            .ranges
            .range(..hi)
            .rev()
            .take_while(|(_, (h, _))| *h > lo)
            .map(|(l, v)| (*l, *v))
            .collect();
        let mut dropped = 0;
        for (l, (h, op)) in hit {
            self.ranges.remove(&l);
            dropped += h.min(hi) - l.max(lo);
            if l < lo {
                self.ranges.insert(l, (lo, op));
            }
            if h > hi {
                self.ranges.insert(hi, (h, op));
            }
        }
        dropped
    }
    fn hit_range(&self, lo: u64, hi: u64) -> Option<u64> {
        if let Some(op) = self.all {
            return Some(op);
        }
        // Disjoint: only the last entry starting before `hi` can reach above `lo`.
        self.ranges
            .range(..hi)
            .next_back()
            .filter(|(_, (h, _))| *h > lo)
            .map(|(_, (_, op))| *op)
    }
}

/// Whether the taint of refused ops outlives its frame.
///
/// The frame's taint is reset at every frame start: the harness's model, where each frame starts
/// from memory that holds every earlier write (a capture's memory, golden images). A host whose
/// GPU-written bytes persist on the GPU instead (the persistent arena and render targets of drive
/// mode, where guest memory never receives GPU results) must keep the taint of a refused op's
/// writes until something writes those bytes: a rendered op, a CPU write the arena takes from
/// guest memory ([`Lowering::memory_changed`]: the CPU wrote last), or the host
/// ([`Lowering::host_provided`]). Frame start does not heal them, and neither does an extent
/// re-read from guest memory without a CPU write (guest memory lacks the GPU's results).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TaintCarry {
    /// Per frame only (the harness's model; offline default).
    #[default]
    Off,
    /// Carried and counted, readers are not refused for it (diagnostics, A/B runs).
    Observe,
    /// Carried: ops whose exact reads (bound buffers and images, indirect records, indices)
    /// hit it are refused (`upstream-carried`). Wildcard reads (page table, image heap) and
    /// page-table writes are counted but not carried into refusals: one unhealed range would
    /// refuse every such reader in every later frame.
    Refuse,
    /// [`Self::Refuse`] with wildcard reads refused and page-table writes carried too.
    Strict,
}

impl TaintCarry {
    /// `PSVI_RENDER_TAINT_CARRY`: unset / `1` / `refuse`, `0` / `observe`, `strict`, `off`.
    pub fn parse(v: Option<&str>) -> Result<Self, String> {
        match v.map(str::trim) {
            None | Some("" | "1" | "refuse") => Ok(Self::Refuse),
            Some("0" | "observe") => Ok(Self::Observe),
            Some("strict") => Ok(Self::Strict),
            Some("off") => Ok(Self::Off),
            Some(o) => Err(format!("PSVI_RENDER_TAINT_CARRY={o}: expected 1|refuse, 0|observe, strict or off")),
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Observe => "observe",
            Self::Refuse => "refuse",
            Self::Strict => "strict",
        }
    }
}

/// The carried taint at the last frame start ([`TaintCarry`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CarriedFrame {
    pub ranges: u64,
    pub bytes: u64,
    pub images: u64,
    /// A refused page-table write is carried (strict only).
    pub all: bool,
}

/// Counters of the carried taint (cumulative).
#[derive(Clone, Debug, Default)]
pub struct CarryStats {
    /// Ops refused for carried taint alone (the frame's own taint did not refuse them).
    pub refused: u64,
    /// Ops that read carried taint and were not refused for it: observe mode, or wildcard
    /// reads under `refuse`.
    pub unrefused: u64,
    /// Of `unrefused`: through a wildcard read.
    pub unrefused_wildcard: u64,
    /// Carried bytes healed by rendered writes / by CPU writes (`memory_changed`) / by
    /// host-supplied bytes; carried images healed.
    pub healed_bytes: u64,
    pub healed_cpu_bytes: u64,
    pub healed_host_bytes: u64,
    pub healed_images: u64,
    /// Frames that ended with a refused page-table write not carried (all but strict).
    pub page_table_dropped: u64,
    /// Carried bytes / images / all-memory taints dropped at a frame start because their
    /// refusal is older than [`Lowering::taint_carry_frames`] frames.
    pub expired_bytes: u64,
    pub expired_images: u64,
    pub expired_all: u64,
    /// Carried hits, the first per reading module and read kind: frame, op tag, module, the
    /// op's kind (group counts), the producer's tag, the verdict.
    pub examples: Vec<String>,
    modules_seen: HashSet<(u64, bool)>,
    /// Examples a host has logged already.
    pub examples_logged: usize,
}

/// The CPU half.
pub struct Lowering {
    pub cfg: LowerConfig,
    pub arena: Arena,
    pub textures: Textures,
    pub targets: Vec<TargetSlot>,
    free_target_ids: Vec<u32>,
    next_target_id: u32,
    preps: Vec<Prep>,
    guard_slots: u32,
    frame: Option<u32>,
    /// Texture images / views / samplers already created (frame table indices).
    images_made: usize,
    views_made: usize,
    samplers_made: usize,
    /// Texture ids live from the previous frame (retired at the next unit).
    stale_images: Vec<u32>,
    taint: Taint,
    /// Taint kept across frames ([`TaintCarry`]): refused writes not written since.
    carried: Taint,
    /// Carried taint ranges that expired ([`Self::taint_carry_frames`]) and no rendered op wrote
    /// since (attribution only: a reader of them is a consequence of the refusal, not a root).
    expired: Taint,
    /// `Some(n)`: a carried taint is carried into the `n` frames after the refusal that made it
    /// and then expires, unless a later refusal took it again (rendered and CPU writes heal it
    /// earlier as always) (`PSVI_RENDER_TAINT_CARRY_FRAMES`; `None`: until written).
    pub taint_carry_frames: Option<u32>,
    /// The frame count ([`LowerStats::frames`]) of each refused op's taint (op tag), while the
    /// carried taint refers to it (with [`Self::taint_carry_frames`] only).
    carried_born: HashMap<u64, u64>,
    /// The producer whose taint the host's next refusal is a consequence of
    /// ([`Self::refuse_host_consequence`]).
    consequence_of: Option<u64>,
    /// Consequences' carried taint is as old as their producer's (`PSVI_RENDER_CHAIN_EXPIRE`;
    /// off: born at their own refusal, the old rule).
    pub consequence_age: bool,
    /// Whether the taint outlives its frame (default off: the harness's per-frame model).
    pub taint_carry: TaintCarry,
    pub carry_stats: CarryStats,
    /// The carried taint at the last frame start.
    pub carry_last: CarriedFrame,
    /// Refused page-table writers are bounded by their modules' facts
    /// ([`Self::writes_anywhere`]; off, `PSVI_RENDER_PTW_BOUND=0` in the live entry: every one
    /// taints all memory, the old rule; the counters classify either way).
    pub ptw_bound: bool,
    pub ptw_stats: PtwStats,
    /// Diagnostics (a host's refusal-chain roots): when on, [`Self::last_refusal`] keeps the
    /// tag and reason of the latest refusal.
    pub keep_last_refusal: bool,
    pub last_refusal: Option<(u64, Refusal)>,
    /// Upstream-missing refusals of the frame's taint (cumulative): (exact reads hit a tainted
    /// range, only wildcard reads (page table / image heap) did).
    pub upstream_split: (u64, u64),
    /// `has_address_writes` of the modules seen by [`Self::push`] (facts are immutable per id).
    addr_writes: HashMap<u64, bool>,
    /// HTile addresses and depth/stencil planes seen at draws (persistent).
    metas: HashSet<u64>,
    planes: BTreeSet<(u64, u8)>,
    meta_pending: HashSet<u64>,
    /// Uniform fills over depth/stencil planes not applied yet: (plane, aspect) -> (value,
    /// bytes the fill covers from the plane's address on).
    fill_pending: HashMap<(u64, u8), (u32, u64)>,
    /// Array targets whose image needed more layers after it was made (counted; a layer beyond
    /// the image renders into a target of its own at the layer's guest address).
    pub layers_short: u64,
    readbacks: Vec<(u32, u8, u32)>,
    /// Host-supplied target contents queued at a position of the open unit: (prepared ops
    /// before it, target index, aspect, bytes).
    contents: Vec<(usize, u32, u8, u32, Vec<u8>)>,
    /// Image-heap residency (with `cfg.heap`).
    pub heap: Option<super::heap::HeapCpu>,
    /// The persistent texture cache (sampled CPU-written textures; views at [`CACHE_VIEW0`]).
    pub cache: Textures,
    pub(crate) cache_images_made: usize,
    pub(crate) cache_views_made: usize,
    pub cache_stats: CacheStats,
    /// Per cache image (index): the last frame an op bound it and its device bytes (counted in
    /// `cache_live_bytes` until it is retired).
    cache_meta: Vec<(u32, u64)>,
    /// Device bytes of the cache images not retired (VRAM and host memory).
    pub cache_live_bytes: u64,
    /// Cap of `cache_live_bytes` (0: none; the host sets it from the device's VRAM budget):
    /// above it each built unit retires the least recently bound images that no op of the
    /// current frame binds (the reference's texture-cache garbage collector, LRU by tick).
    pub cache_budget: u64,
    /// The frame in which nothing more could be evicted (no rescan until the next frame).
    cache_evict_blocked: Option<u32>,
    /// Cache images invalidated while the open unit is being prepared (its ops may bind them):
    /// destroyed at the unit after the next built one.
    cache_retire_open: super::tex::Retired,
    /// Cache images invalidated while the last built unit was open: destroyed at the next unit.
    cache_retire_ready: super::tex::Retired,
    /// Heap evictions handed over one unit late, as the cache's.
    heap_retire_ready: super::tex::Retired,
    /// Guest buffers written by rendered ops of the frame: address -> (unit, max bytes) (DCC
    /// metadata writers).
    written: HashMap<u64, (u64, u64)>,
    /// The DCC metadata address and clear words of each colour target (target index ->
    /// (metadata address, clear words)), as the draws binding it reported them. A target
    /// fast-cleared and then sampled before it is bound again materialises its clear at the
    /// first texture use through this table.
    target_dcc: HashMap<u32, (u64, u64)>,
    /// Buffer writes of rendered ops of the frame in queue order: (guest lo, hi, unit). A
    /// render target whose whole memory a later write covers is reloaded before its next use.
    target_writes: Vec<(u64, u64, u64)>,
    /// The op tag of each `target_writes` entry (diagnostics).
    target_write_tags: Vec<u64>,
    /// Reload stale targets (`PSVI_TARGET_RELOAD=0` turns it off: comparison runs).
    pub target_reload: bool,
    /// Targets reloaded from the arena after buffer writes over their memory; stale targets
    /// not reloaded (written in the same unit, not in the arena, no guest layout).
    pub target_reloads: u64,
    pub target_reload_skipped: u64,
    /// Seed availability per surface (seeds are static per frame).
    seeded: HashMap<(u64, u32, u32), bool>,
    /// Sampled surfaces the last [`Self::push`] bound with contents from guest memory (no
    /// target, seed or heap image): the host judges whether guest memory holds them.
    pub sampled_guest: Vec<super::tex::GuestSample>,
    /// Fill [`Self::sampled_guest`] (the host's `PSVI_RENDER_TEX_SOURCES` diagnostic).
    pub record_sampled_guest: bool,
    pub dcc_cleared: u64,
    pub dcc_checked: u64,
    pub stats: LowerStats,
    /// Queue-ordered copies inside the arena (refreshes of changed guest bytes, retired copies
    /// moved into their replacement), each before the prepared op at its position.
    arena_copies: Vec<(usize, psvi_record::upload::ArenaCopy)>,
    /// Upload counters of the last finished frame.
    pub arena_last: psvi_record::upload::ArenaStats,
    /// Image-heap ops declare one class-level read (the planner's heap wildcard) instead of a
    /// read of every render target the heap shows. Default off until a GPU run verified it.
    pub heap_wildcard: bool,
    /// Ops declare their guest buffers' arena ranges (tracked) and their CPU data as one
    /// host-only read of the frame region, instead of the harness's whole-arena read. Default
    /// off until a GPU run verified it.
    pub precise_arena_reads: bool,
    /// Caller tags of the ops rendered in the open frame (built units), in order.
    pub rendered_tags: Vec<u64>,
    /// Indirect thread-dimension dispatches are dispatched directly with their arguments read
    /// from guest memory (the reference's command processor; resolve configured with
    /// `cpu_reads_thread_dimension_args`).
    pub thread_dims_from_memory: bool,
    /// The arguments of the NEXT op's indirect thread-dimension dispatch as the GPU holds them
    /// (argument address, words), set by the host just before it pushes the op: after every
    /// earlier op completed, the words read back from the upload arena (where any GPU write of
    /// them lands, also through the address page table, whose writes the taint does not see).
    /// Taken by that op (any op clears it); an address other than the op's is ignored, and the
    /// op then reads guest memory as before.
    pub dims_from_gpu: Option<(u64, [u32; 3])>,
    /// Indirect thread-dimension dispatches not dispatched directly ([`Self::dims_from_gpu`]
    /// unset for the op, [`Self::thread_dims_from_memory`] off) stay indirect with thread
    /// counts ([`ThreadDimsSource::Device`]): guarded by `GuardJob::ThreadDims`, the module's
    /// extent binding bound to the guard slot ([`Self::thread_dims_on_device`]). An op whose
    /// module reads the extent from host-written shader data (no extent binding) is dispatched
    /// directly as with [`Self::thread_dims_from_memory`] (the host reads the words back for
    /// such ops: [`Self::thread_dims_device_fed`]); a module that does not read the extent at
    /// all needs the groups only and no binding.
    pub thread_dims_device: bool,
    /// Buffer descriptors are checked before an op is lowered ([`descriptor_insane`]): a V#
    /// whose base is not readable guest memory, or whose extent is implausible, refuses the op
    /// (a walk that read stale or wrong descriptor words; a GPU run on such words wrote to
    /// bogus addresses and looped forever). Default on.
    pub descriptor_guard: bool,
    /// Cap of every guarded indirect record (vertices/indices per draw and over its instances,
    /// work groups / mesh groups in total); `None`: the global caps only.
    pub indirect_cap: Option<u32>,
    /// Loop budget of one unit ([`LOOP_BUDGET_ENV`]; 0 = off): the loop iterations its compute
    /// ops can make at most, invocations x one loop cap per invocation ([`loop_budget_bound`])
    /// summed. The host flushes once [`Self::loop_budget_full`] (half the budget), so units
    /// stay small. A watchdog, not a gate: an op whose worst case is over half the budget is
    /// still rendered when the host splits units (the unit ends right after it), up to
    /// [`Self::loop_ceiling`]; a host that cannot split ([`Self::loop_budget_hard`]) refuses
    /// it. Guarded indirect dispatches get their group cap lowered to what that limit allows.
    /// Draws are not covered.
    pub loop_budget: u64,
    /// The most one op may cost when the host splits units ([`LOOP_CEILING_ENV`]; 0 = none).
    pub loop_ceiling: u64,
    /// The host does not flush on [`Self::loop_budget_full`] (it submits whole groups): an op
    /// over half the budget, or one that would bring the open unit over it, is refused.
    pub loop_budget_hard: bool,
    /// Ops the loop budget refused / indirect dispatches whose group cap it lowered / ops over
    /// half the budget rendered in a unit that ends with them.
    pub loop_budget_refused: u64,
    pub loop_budget_capped: u64,
    pub loop_budget_alone: u64,
    /// Stages whose loop budget came from a flattened-SRT trip count ([`ModuleSource::loop_trip`]).
    pub loop_budget_srt_bounded: u64,
    /// Every stage binds the loop report buffer (`psvi_pipeline::fuel::report_enabled` when
    /// the lowering was made: the layouts carry the binding then).
    pub loop_report: bool,
    /// Diagnostics: every guarded indirect mesh record is printed (`[mesh-dry]`) with the
    /// groups the guard launches from the record's CPU-visible words, with the group step
    /// before and after d63b0b4, against the device limits.
    pub mesh_dump: bool,
    /// Budgets of one unit's guarded indirect records (shared out over its records).
    pub guard_caps: psvi_record::guard::UnitCaps,
    /// Storage-buffer binding offsets are multiples of this: the replay device's
    /// `minStorageBufferOffsetAlignment` ([`super::Renderer::new`] sets it from the device
    /// half; without one, [`bind::STORAGE_OFFSET_ALIGN`]).
    pub storage_align: u64,
}

/// The draw of a guarded indirect mesh record in guard slot `slot`: the slot's launch read by
/// `vkCmdDrawMeshTasksIndirectEXT` (indirect-buffer modules: renderDraw.cpp's prepass path), or
/// one task workgroup whose task stage forwards the slot (task-payload modules:
/// `drawMeshTasksEXT(records, 1, 1)` with gpu_mesh_indirect.task).
fn guarded_mesh_args(task: bool, slot: u32) -> DrawArgs {
    let offset = u64::from(slot) * SLOT_BYTES;
    if task {
        DrawArgs::MeshTask { res: GUARD, offset }
    } else {
        DrawArgs::MeshIndirect { res: GUARD, offset }
    }
}

/// One `[mesh-dry]` line: the indirect mesh record at `a` as guest memory holds it, its groups
/// under the guard's formula with the fixed group step (`ppg * input primitive step`) and with
/// the old one (the step alone), and whether the guard zeroes it (device limits 65535 per
/// dimension, 2^22 in total).
fn mesh_dry_line(tag: u64, mem: &dyn GuestRead, ml: &psvi_ir::resolved::MeshLaunch, a: u64, indexed: bool) -> String {
    let mut b = [0u8; 20];
    let n = if indexed { 20 } else { 16 };
    if !mem.read(a, &mut b[..n]) {
        return format!("[mesh-dry] tag {tag} record {a:#x}: unreadable");
    }
    let w: Vec<u32> = b[..n].chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let prim = rl::mesh::input_primitive_size(ml);
    let new_step = rl::mesh_group_step(ml);
    let old_step = rl::mesh::input_primitive_step(ml).max(1);
    let vertices = w[0].min(1 << 24);
    let instances = w[1];
    let groups = |step: u32| if vertices < prim { 0 } else { (vertices - prim) / step + 1 };
    let verdict = |g: u32| {
        if g > rl::MAX_GROUPS || instances > rl::MAX_GROUPS || u64::from(g) * u64::from(instances) > rl::MAX_TOTAL_GROUPS {
            "ZEROED"
        } else {
            "ok"
        }
    };
    let (gn, go) = (groups(new_step), groups(old_step));
    format!(
        "[mesh-dry] tag {tag} record {a:#x} words {w:08x?} ppg {} input_prim {} prim_size {prim} | fixed: step {new_step} groups {gn} x inst {instances} = {} {} | old: step {old_step} groups {go} = {} {}",
        ml.primitives_per_group,
        ml.input_primitive,
        u64::from(gn) * u64::from(instances),
        verdict(gn),
        u64::from(go) * u64::from(instances),
        verdict(go)
    )
}

/// Largest plausible buffer extent of one V# with a stride (`stride * num_records`): larger
/// strided extents are not buffers the title binds (raw buffers with stride 0 may be unbounded,
/// the binding clamps those).
pub const MAX_STRIDED_EXTENT: u64 = 2 << 30;

/// Why a stage's buffer descriptor is not sane, if it is not: the base (48 bits) must be
/// readable guest memory, a strided extent at most [`MAX_STRIDED_EXTENT`] (record counts from
/// 2^30 up are taken as unbounded), and the extent must
/// not wrap the 48-bit address space. Null descriptors (base 0 or no records) are sane.
#[must_use]
pub fn descriptor_insane(v: &[u32; 4], range: &psvi_ir::resolved::GuestRange, mem: &dyn GuestRead) -> Option<String> {
    let base = u64::from(v[0]) | (u64::from(v[1] & 0xffff) << 32);
    let stride = u64::from((v[1] >> 16) & 0x3fff);
    let records = u64::from(v[2]);
    if range.address == 0 || range.bytes == 0 || records == 0 {
        return None;
    }
    let extent = if stride == 0 { records } else { stride * records };
    // Record counts from 2^30 up are the "unbounded" idiom (the binding clamps them).
    if stride != 0 && records < (1 << 30) && extent > MAX_STRIDED_EXTENT {
        return Some(format!("V# {v:08x?}: {extent:#x} bytes (stride {stride} x {records} records)"));
    }
    if base.saturating_add(extent.min(range.bytes)) > (1u64 << 48) {
        // The title's absent buffer: base at the top of the address space (all ones), one
        // record; no guest memory is mapped there, so the binding is null (reads zero, drops
        // writes; `psvi_record::bind` clamps a binding to readable memory), as the reference
        // binds a buffer it finds no memory for. A wrapping extent from a mapped base stays
        // refused (a corrupt descriptor).
        if mem.readable_len(range.address, 1) == 0 && mem.readable_len(base, 1) == 0 {
            return None;
        }
        return Some(format!("V# {v:08x?}: extent wraps the address space"));
    }
    if mem.readable_len(range.address, 1) == 0 {
        return Some(format!("V# {v:08x?}: base {:#x} not in mapped guest memory", range.address));
    }
    None
}

/// The binding cap of access `a` of `w` when it is a buffer access through one of the op's
/// V#s ([`psvi_record::bind::buffer_cap`]: unbounded V#s are clamped to 256 MiB, as the
/// reference does, bounded ones bound below 1 GiB); `u64::MAX` for every other access.
fn access_cap(seg: &ResolvedSegment, w: &ShaderWork, a: &psvi_ir::resolved::GuestAccess) -> u64 {
    use psvi_ir::resolved::AccessUsage as U;
    if !matches!(a.usage, U::StorageBuffer | U::UniformBuffer) {
        return u64::MAX;
    }
    w.stages
        .get(&seg.stages)
        .iter()
        .flat_map(|sb| sb.buffers.get(&seg.buffers))
        .find(|bb| bb.range == a.range)
        .map_or(u64::MAX, |bb| psvi_record::bind::buffer_cap(&bb.vsharp))
}

/// The canonical pieces `[lo, hi)` of access `index` (`a`, an access of `w`) cut at the
/// access's binding cap ([`access_cap`]): what the op can reach through that binding, rendered
/// (its binding is cut the same way) or not. A refused op taints, a reader is judged by, and a
/// rendered writer heals these bytes; an unbounded V# (4 GiB by its record count) no longer
/// taints 4 GiB for as long as nothing writes all of it.
pub fn access_pieces(
    seg: &ResolvedSegment,
    w: &ShaderWork,
    index: usize,
    a: &psvi_ir::resolved::GuestAccess,
    mut f: impl FnMut(u64, u64),
) {
    let mut left = access_cap(seg, w, a);
    for r in seg.canonical_ranges(index) {
        if left == 0 {
            break;
        }
        let n = r.bytes.max(1).min(left);
        left -= n;
        f(r.address, r.address.saturating_add(n));
    }
}

/// The refused op whose tainted writes an op's contract reads reach (`t`: the frame's or the
/// carried taint). `wildcards`: page-table reads (any guest memory) and image-heap reads (any
/// image) count too; else only reads with exact ranges.
fn upstream_in(t: &Taint, seg: &ResolvedSegment, w: &ShaderWork, wildcards: bool) -> Option<u64> {
    if t.ranges.is_empty() && t.all.is_none() {
        return None;
    }
    let first = w.accesses.start as usize;
    for (i, a) in seg.op_accesses(w).iter().enumerate() {
        if !a.read {
            continue;
        }
        match a.usage {
            // Device-address reads may reach any guest memory.
            psvi_ir::resolved::AccessUsage::PageTable => {
                if !wildcards {
                    continue;
                }
                if let Some(op) = t.all {
                    return Some(op);
                }
                if let Some((_, (_, op))) = t.ranges.iter().next() {
                    return Some(*op);
                }
            }
            // Image-heap reads may reach any image.
            psvi_ir::resolved::AccessUsage::ImageHeap => {
                if !wildcards {
                    continue;
                }
                if let Some(op) = t.all.or_else(|| t.images.values().next().copied()) {
                    return Some(op);
                }
            }
            _ => {
                let mut hit = None;
                access_pieces(seg, w, first + i, a, |lo, hi| {
                    if hit.is_none() {
                        hit = t.hit_range(lo, hi);
                    }
                });
                if hit.is_some() {
                    return hit;
                }
            }
        }
    }
    None
}

/// Upstream-missing check of the ranges the command processor reads for `scan`: indirect
/// draw/dispatch records and index buffers (canonical where the segment knows the alias).
fn fixed_function_upstream_in(t: &Taint, seg: &ResolvedSegment, scan: &Op) -> Option<u64> {
    if t.ranges.is_empty() && t.all.is_none() {
        return None;
    }
    let mut ranges: Vec<(u64, u64)> = Vec::new();
    match scan {
        Op::Draw(d) => {
            let elem = u64::from(index_elem(d.index_type));
            match d.kind {
                DrawKind::Index {
                    index_address,
                    index_count,
                    ..
                } => ranges.push((index_address, u64::from(index_count) * elem)),
                DrawKind::IndexOffset {
                    index_offset,
                    index_count,
                    ..
                } => ranges.push((
                    d.index_base.wrapping_add(u64::from(index_offset) * elem),
                    u64::from(index_count) * elem,
                )),
                DrawKind::Indirect { base, data_offset, .. } => {
                    ranges.push((base.wrapping_add(u64::from(data_offset)), 16));
                }
                DrawKind::IndexIndirect { base, data_offset, .. } => {
                    ranges.push((base.wrapping_add(u64::from(data_offset)), 20));
                    ranges.push((d.index_base, u64::from(d.index_buffer_size) * elem));
                }
                DrawKind::IndexAuto { .. } => {}
            }
        }
        Op::Dispatch(d) => match d.kind {
            DispatchKind::Indirect { base, offset } => {
                ranges.push((base.wrapping_add(u64::from(offset)), 12));
            }
            DispatchKind::IndirectAddress { address } => ranges.push((address, 12)),
            _ => {}
        },
        _ => {}
    }
    for (a, n) in ranges {
        if n == 0 {
            continue;
        }
        if let Some(op) = t.all {
            return Some(op);
        }
        let a = seg.canonical_base(a);
        if let Some(op) = t.hit_range(a, a.saturating_add(n)) {
            return Some(op);
        }
    }
    None
}

/// The switch that picks where indirect thread-dimension dispatches read their arguments (the
/// live host and the offline replay read the same variable).
pub const THREAD_DIMS_ENV: &str = "PSVI_RENDER_THREAD_DIMS";

/// Where an indirect thread-dimension dispatch (DISPATCH_INITIATOR bit 5) takes its three
/// argument words from. The reference's command processor reads them on the CPU and dispatches
/// directly; only that direct variant is in the reference's store.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ThreadDimsSource {
    /// Dispatched directly with the words as the GPU holds them: the host submits, waits for
    /// every submitted unit and reads them back from the upload arena
    /// ([`super::Renderer::read_back_thread_dims`]); guest memory when no extent holds them.
    Arena,
    /// Dispatched directly with the words read from guest memory.
    Guest,
    /// Kept indirect (group counts through the indirect guard; their variant needs a live
    /// translation).
    Gpu,
    /// Kept indirect with no host wait: the indirect guard turns the GPU's thread counts into
    /// the work groups on the GPU (`GuardJob::ThreadDims`, groups over the cap launch nothing)
    /// and the module reads its thread extent from the guard slot through its extent binding
    /// ([`Lowering::thread_dims_device`]). Needs modules translated with
    /// `KYTY_GPU_INDIRECT_THREAD_DIM=1`; an op whose module has no extent binding is rendered as
    /// [`Self::Arena`] renders it (the host's readback).
    Device,
}

impl ThreadDimsSource {
    /// On since the mesh-output clamp (gold-1b frame 0 ran whole on the GPU with it, no hang).
    pub const DEFAULT: Self = Self::Arena;

    /// `arena`, `guest`, `gpu`, `device`; anything else (or unset): [`Self::DEFAULT`].
    pub fn from_value(v: Option<&str>) -> Self {
        match v {
            Some("arena") => Self::Arena,
            Some("guest") => Self::Guest,
            Some("gpu") => Self::Gpu,
            Some("device") => Self::Device,
            _ => Self::DEFAULT,
        }
    }

    /// [`THREAD_DIMS_ENV`].
    pub fn from_env() -> Self {
        Self::from_value(std::env::var(THREAD_DIMS_ENV).ok().as_deref())
    }

    /// [`Lowering::thread_dims_from_memory`]: dispatched directly with read arguments.
    pub fn direct(self) -> bool {
        !matches!(self, Self::Gpu | Self::Device)
    }

    /// The host reads the GPU's words back before such an op ([`Lowering::dims_from_gpu`]);
    /// with [`Self::Device`] only before an op whose module has no extent binding.
    pub fn reads_arena(self) -> bool {
        matches!(self, Self::Arena | Self::Device)
    }

    /// [`Lowering::thread_dims_device`]: the GPU turns the counts into the dispatch.
    pub fn device(self) -> bool {
        self == Self::Device
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Arena => "arena",
            Self::Guest => "guest",
            Self::Gpu => "gpu",
            Self::Device => "device",
        }
    }
}

/// The argument address of an indirect thread-dimension dispatch (initiator bit 5, dword
/// aligned); `None` for any other op.
pub fn indirect_thread_dims_address(op: &Op) -> Option<u64> {
    let Op::Dispatch(d) = op else { return None };
    if d.initiator & (1 << 5) == 0 {
        return None;
    }
    let a = match d.kind {
        DispatchKind::Indirect { base, offset } => base.wrapping_add(u64::from(offset)),
        DispatchKind::IndirectAddress { address } => address,
        DispatchKind::Direct { .. } => return None,
    };
    (a % 4 == 0).then_some(a)
}

/// Three little-endian dwords (exactly 12 bytes).
pub fn dims_words(b: &[u8]) -> Option<[u32; 3]> {
    (b.len() == 12).then(|| [0, 1, 2].map(|i| u32::from_le_bytes([b[4 * i], b[4 * i + 1], b[4 * i + 2], b[4 * i + 3]])))
}

/// Three dispatch argument dwords at `a` (guest memory).
fn read_dims(mem: &dyn GuestRead, a: u64) -> Result<[u32; 3], Refusal> {
    let mut b = [0u8; 12];
    if a % 4 != 0 || !mem.read(a, &mut b) {
        return Err(Refusal::Lower(format!("thread-dimension arguments at {a:#x} unreadable")));
    }
    Ok(dims_words(&b).unwrap_or_default())
}

/// Texture-cache counters.
#[derive(Clone, Copy, Debug, Default)]
pub struct CacheStats {
    pub lookups: u64,
    pub created: u64,
    pub invalidated: u64,
    /// Invalidated images handed to a unit for destruction ([`UnitNeeds::cache_retired_images`]).
    pub retired: u64,
    /// Images retired by the budget (least recently bound first) and their bytes.
    pub evicted: u64,
    pub evicted_bytes: u64,
    /// Frames in which the images bound by the frame alone exceeded the budget.
    pub over_budget_frames: u64,
}

/// A position in the open unit ([`Lowering::mark`]).
#[derive(Clone, Copy, Debug)]
pub struct UnitMark {
    preps: usize,
    guard_slots: u32,
    contents: usize,
}

/// `GuestRead` over the host's memory for one op.
impl Lowering {
    pub fn new(cfg: LowerConfig) -> Self {
        let heap = cfg
            .heap
            .then(|| super::heap::HeapCpu::new(cfg.heap_budget));
        // Per-frame arena until a GPU run verified the persistent one ([`Self::configure_arena`]).
        let arena = Arena::new(256);
        Self {
            cfg,
            arena,
            textures: {
                let mut t = Textures::default();
                t.stage_seeds = true;
                t.stage_guest = true;
                t
            },
            targets: Vec::new(),
            free_target_ids: Vec::new(),
            next_target_id: TARGET_ID0,
            preps: Vec::new(),
            guard_slots: 0,
            frame: None,
            images_made: 0,
            views_made: 0,
            samplers_made: 0,
            stale_images: Vec::new(),
            taint: Taint::default(),
            carried: Taint::default(),
            expired: Taint::default(),
            taint_carry_frames: None,
            carried_born: HashMap::new(),
            consequence_of: None,
            consequence_age: false,
            taint_carry: TaintCarry::Off,
            carry_stats: CarryStats::default(),
            carry_last: CarriedFrame::default(),
            ptw_bound: true,
            ptw_stats: PtwStats::default(),
            keep_last_refusal: false,
            last_refusal: None,
            upstream_split: (0, 0),
            addr_writes: HashMap::new(),
            metas: HashSet::new(),
            planes: BTreeSet::new(),
            meta_pending: HashSet::new(),
            fill_pending: HashMap::new(),
            layers_short: 0,
            readbacks: Vec::new(),
            contents: Vec::new(),
            heap,
            cache: {
                let mut t = Textures::default();
                t.linear = true;
                t
            },
            cache_images_made: 0,
            cache_views_made: 0,
            cache_stats: CacheStats::default(),
            cache_meta: Vec::new(),
            cache_live_bytes: 0,
            // Offline replays: PSVI_RENDER_TEXCACHE_MIB (the live host sets it before every submit).
            cache_budget: std::env::var("PSVI_RENDER_TEXCACHE_MIB")
                .ok()
                .and_then(|v| v.parse::<u64>().ok())
                .map_or(0, |m| m << 20),
            cache_evict_blocked: None,
            cache_retire_open: Default::default(),
            cache_retire_ready: Default::default(),
            heap_retire_ready: Default::default(),
            written: HashMap::new(),
            target_dcc: HashMap::new(),
            target_writes: Vec::new(),
            target_write_tags: Vec::new(),
            target_reload: std::env::var_os("PSVI_TARGET_RELOAD").is_none_or(|v| v != "0"),
            target_reloads: 0,
            target_reload_skipped: 0,
            seeded: HashMap::new(),
            sampled_guest: Vec::new(),
            record_sampled_guest: false,
            dcc_cleared: 0,
            dcc_checked: 0,
            stats: LowerStats::default(),
            arena_copies: Vec::new(),
            arena_last: Default::default(),
            heap_wildcard: false,
            precise_arena_reads: false,
            rendered_tags: Vec::new(),
            thread_dims_from_memory: false,
            dims_from_gpu: None,
            thread_dims_device: false,
            descriptor_guard: true,
            indirect_cap: None,
            loop_budget: loop_budget_from_env(),
            loop_ceiling: loop_ceiling_from_env(loop_budget_from_env()),
            loop_budget_hard: false,
            loop_budget_refused: 0,
            loop_budget_capped: 0,
            loop_budget_alone: 0,
            loop_budget_srt_bounded: 0,
            loop_report: psvi_pipeline::fuel::report_enabled(),
            mesh_dump: false,
            guard_caps: psvi_record::guard::UnitCaps::default(),
            storage_align: bind::STORAGE_OFFSET_ALIGN,
        }
    }

    /// Arena layout (before the first op): persistent guest copies (ARCHITECTURE section 7,
    /// class B) in a region of `persist_bytes`, two frame regions of `frame_bytes`;
    /// `persist_bytes == 0`: per-frame arena (everything copied again every frame, the
    /// harness's model, the default until a GPU run verified the persistent arena; then
    /// [`ARENA_PERSIST_BYTES`] / [`ARENA_FRAME_BYTES`] are the intended sizes).
    pub fn configure_arena(&mut self, persist_bytes: u64, frame_bytes: u64) {
        debug_assert!(self.arena.end() == 0 && self.arena.guest_copies().is_empty());
        // One device buffer. RADV caps maxBufferSize at 4 GiB (0xfffffffc), so the default
        // keeps the whole arena under it; NVIDIA allows larger buffers and the arena is
        // addressed through SPV_KHR_physical_storage_buffer (64-bit addresses, no 4 GiB range
        // limit), so PSVI_RENDER_ARENA_MAX_MIB can raise the budget where the title streams
        // more than a gigabyte into one frame. The extent region still gives way to the two
        // frame regions, which take at most half the budget each.
        let total = std::env::var("PSVI_RENDER_ARENA_MAX_MIB")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .map_or(ARENA_MAX_BYTES, |mib| mib << 20);
        self.configure_arena_max(persist_bytes, frame_bytes, total);
    }

    /// [`Self::configure_arena`] under an explicit budget of `total_bytes` for the whole arena
    /// (64 MiB of it stay unused), e.g. [`arena_max_for_device`].
    pub fn configure_arena_max(&mut self, persist_bytes: u64, frame_bytes: u64, total_bytes: u64) {
        debug_assert!(self.arena.end() == 0 && self.arena.guest_copies().is_empty());
        let max = total_bytes.saturating_sub(64 << 20);
        let frame_bytes = frame_bytes.min(max / 2);
        let persist_bytes = if persist_bytes == 0 {
            0
        } else {
            persist_bytes.min(max - 2 * frame_bytes)
        };
        self.arena = Arena::with_regions(256, persist_bytes, frame_bytes);
    }

    /// The current position of the open unit.
    pub fn mark(&self) -> UnitMark {
        UnitMark {
            preps: self.preps.len(),
            guard_slots: self.guard_slots,
            contents: self.contents.len(),
        }
    }

    /// Drops every op prepared since `m` (they are not rendered; the caller refuses them with
    /// [`Self::refuse_host`] so their side effects taint later readers). Returns how many.
    /// Arena bytes and textures stay (guest copies may be shared).
    pub fn rollback(&mut self, m: UnitMark) -> usize {
        let n = self.preps.len().saturating_sub(m.preps);
        self.preps.truncate(m.preps);
        self.guard_slots = m.guard_slots;
        self.contents.truncate(m.contents);
        for c in &mut self.arena_copies {
            c.0 = c.0.min(m.preps);
        }
        self.stats.prepared -= n as u64;
        n
    }

    /// The target-table index of a render target, created (with its start contents from the
    /// seeds) when unknown. `format`: the attachment view format (colour) or the depth-stencil
    /// format. Hosts that know targets ahead (the offline replay) declare them so heap elements
    /// and seeds can refer to them before their first draw.
    /// `layers`: the array layers the image must hold at least (1: a plain target).
    pub fn ensure_target(
        &mut self,
        address: u64,
        width: u32,
        height: u32,
        format: vk::Format,
        color: bool,
        layers: u32,
    ) -> Result<u32, Refusal> {
        let layers = layers.clamp(1, MAX_TARGET_LAYERS);
        // The slice stride of the guest layout (colour tile mode not known here: a draw binding
        // the target sets it).
        let stride = if color {
            0
        } else {
            let key = psvi_ir::resolved::ImageKey {
                address,
                format: 0,
                width,
                height,
                layers,
                mips: 1,
                samples: 1,
                tile_mode: 0,
            };
            layer_offset(&key, 1, format, false).unwrap_or(0)
        };
        self.target(address, address, width, height, format, color, (layers, stride))
    }

    /// Queues host-supplied contents for a target's aspect at the current position of the open
    /// unit (offline: golden images of a pass the replay did not render).
    pub fn host_contents(&mut self, target: u32, aspect: u8, bytes: Vec<u8>) {
        self.host_contents_layer(target, aspect, 0, bytes);
    }

    /// [`Self::host_contents`] for array layer `layer` of the target.
    pub fn host_contents_layer(&mut self, target: u32, aspect: u8, layer: u32, bytes: Vec<u8>) {
        self.contents.push((self.preps.len(), target, aspect, layer, bytes));
    }

    /// Copies the union of guest buffer ranges (address, bytes) into the arena before the ops
    /// that bind them are pushed: one copy per overlapping group (GPU writes through one binding
    /// reach every reader of the same bytes). The host passes the ranges of a released batch
    /// (offline: of the whole window). Returns (copies, bytes).
    pub fn reserve_ranges(&mut self, ranges: &mut [(u64, u64)], mem: &dyn GuestRead) -> (usize, u64) {
        self.refresh_arena(mem);
        self.arena.unit_open = !self.preps.is_empty();
        let r = self.arena.reserve_union(
            ranges,
            |a, n| mem.readable_len(a, n.min(psvi_record::bind::MAX_BUFFER)),
            |a, out| mem.read(a, out),
        );
        self.queue_arena_copies();
        r
    }

    /// Would mapping these guest ranges merge or grow an arena extent? A host flushes the open
    /// unit first when it would and ops are prepared (page-table readers earlier in the unit
    /// must not see the merged extent before its bytes moved over).
    pub fn reserve_would_retire(&mut self, ranges: &[(u64, u64)]) -> bool {
        !self.preps.is_empty() && self.arena.would_retire(ranges)
    }

    /// The memory identity of guest addresses (aliased pages share one arena place).
    pub fn set_aliases(&mut self, aliases: Option<std::sync::Arc<psvi_ir::alias::AliasMap>>) {
        // Live render targets keep their identity across a new map: their canonical address is
        // recomputed from the guest address they were made for. Otherwise the first map with
        // aliasing (the host's census can arrive after rendering started) gives a surface a new
        // canonical address, its next draw makes a second target for the same guest surface,
        // and passes that sample by guest address keep reading the old one (a frozen picture).
        for t in self.targets.iter_mut().filter(|t| t.alive) {
            t.canon = aliases
                .as_ref()
                .map_or(t.address, |m| m.canonical_addr(t.address));
        }
        self.arena.set_aliases(aliases);
    }

    /// Re-reads guest bytes reported changed under live arena copies (before the next op).
    fn refresh_arena(&mut self, mem: &dyn GuestRead) {
        if self.arena.has_dirty() {
            self.arena.refresh(|a, out| mem.read(a, out));
            self.queue_arena_copies();
        }
    }

    fn queue_arena_copies(&mut self) {
        let pos = self.preps.len();
        for c in self.arena.take_gpu_copies() {
            self.arena_copies.push((pos, c));
        }
    }

    /// Class A guest ranges (address, bytes; e.g. the command-chunk pool): their copies are
    /// per frame, never kept in the persistent region.
    pub fn set_transient_ranges(&mut self, ranges: Vec<(u64, u64)>) {
        self.arena.set_transient_ranges(ranges);
    }

    /// Is `op` refused by [`Self::push`] before anything of it is bound, whatever the state
    /// of the unit (a safe-lane reason of resolve; a GPU-dependent walk under
    /// [`GpuDependentPolicy::Refuse`])? Hosts leave such ops out of [`Self::reserve_ranges`]:
    /// their buffer ranges were read from memory the CPU side does not hold (stale descriptors
    /// can name gigabytes) and nothing binds them.
    pub fn refused_up_front(&self, op: &ResolvedOp) -> bool {
        let Some(w) = op.kind.shader_work() else {
            return false;
        };
        let refuse_dependent = self.cfg.gpu_dependent == GpuDependentPolicy::Refuse;
        match op.safe {
            Some(r) if r != psvi_ir::SafeReason::WalkReadsGpuMemory => true,
            Some(_) => refuse_dependent,
            None => w.gpu_dependent && refuse_dependent,
        }
    }

    /// Guest buffer ranges an op binds (V# range clipped to the binding cap): what
    /// [`Self::reserve_ranges`] takes.
    pub fn bound_ranges(seg: &ResolvedSegment, w: &ShaderWork, out: &mut Vec<(u64, u64)>) {
        for sb in w.stages.get(&seg.stages) {
            for bb in sb.buffers.get(&seg.buffers) {
                if bb.range.address != 0 && bb.range.bytes != 0 {
                    out.push((
                        bb.range.address,
                        bb.range.bytes.min(psvi_record::bind::buffer_cap(&bb.vsharp)),
                    ));
                }
            }
        }
    }

    /// The live render target at `address` (any extent): (width, height, format), for
    /// diagnostics.
    pub fn target_at(&self, address: u64) -> Option<(u32, u32, vk::Format)> {
        self.targets
            .iter()
            .find(|t| t.alive && (t.address == address || t.canon == address))
            .map(|t| (t.width, t.height, t.format))
    }

    /// Whether a live render target has `address` as its own address (not only as its canonical
    /// one): the match heap elements and textures use.
    pub fn target_at_address(&self, address: u64) -> bool {
        self.targets.iter().any(|t| t.alive && t.address == address)
    }

    /// Image-heap elements the host's mirror created: resolved (residency) in rank order under
    /// the budget. Directly bound texture addresses can be hinted with [`Self::heap_hint_direct`].
    pub fn heap_admit(
        &mut self,
        keys: &[super::heap::HeapKey],
        mem: &dyn GuestRead,
        seeds: &dyn Seeds,
    ) {
        let trefs = self.target_refs();
        if let Some(h) = self.heap.as_mut() {
            // The heap table's images up to the device watermark exist on the device: they
            // must not grow in the CPU table (tex.rs materialise).
            h.tex.frozen = h.tex.frozen.max(h.images_made);
            h.record_admitted = self.record_sampled_guest;
            h.admit(keys, mem, &trefs, seeds);
            self.textures.heap_shared = h.shared_shapes();
        }
    }

    /// Before the host's mirror freezes a batch: heap elements built from guest memory whose
    /// render target appeared since are resolved again ([`super::heap::HeapCpu::readmit`]).
    /// Returns the keys whose element changed since the last call (also those changed inside
    /// [`Self::heap_admit`]); the host moves their slots to new elements.
    pub fn heap_readmit(&mut self, mem: &dyn GuestRead, seeds: &dyn Seeds) -> Vec<super::heap::HeapKey> {
        let trefs = self.target_refs();
        let Some(h) = self.heap.as_mut() else {
            return Vec::new();
        };
        h.tex.frozen = h.tex.frozen.max(h.images_made);
        h.readmit(mem, &trefs, seeds);
        std::mem::take(&mut h.readmitted)
    }

    /// Heap elements now built from guest memory although a live render target of their
    /// surface holds their binding: (total, of them shared with storage bindings).
    pub fn heap_guest_under_targets(&self) -> (u64, u64) {
        self.heap
            .as_ref()
            .map_or((0, 0), |h| h.guest_under_targets(&self.target_refs()))
    }

    /// Surfaces some op binds as a storage image (T# words, dword count), before
    /// [`Self::heap_admit`]: their heap textures are shared with the direct bindings, so heap
    /// elements see what those ops write.
    /// Diagnostic: a T#'s decode (image identity, view) as text.
    #[must_use]
    pub fn describe_tsharp(t: &[u32; 8], n: u32) -> String {
        let d = psvi_desc::texture::TextureDescriptor::decode(t, n);
        match d.binding(psvi_desc::texture::TextureUsage::default()) {
            Ok(b) => format!("{:?} view {:?}", b.image, b.view),
            Err(e) => format!("decode error {e:?}"),
        }
    }

    pub fn heap_hint_storage<'t>(&mut self, tsharps: impl IntoIterator<Item = (&'t [u32; 8], u32)>) {
        if let Some(h) = self.heap.as_mut() {
            for (t, n) in tsharps {
                let d = psvi_desc::texture::TextureDescriptor::decode(t, n);
                if d.is_null() {
                    continue;
                }
                if let Ok(b) = d.binding(psvi_desc::texture::TextureUsage::default()) {
                    h.storage_hint.insert((b.image.address, b.image.width, b.image.height));
                }
            }
        }
    }

    /// Guest memory `[lo, hi)` changed: cached textures over it are read again at their next
    /// binding (offline, capture memory is static within a frame; live, the host's write
    /// detection calls this).
    ///
    /// Carried taint over `[lo, hi)` is healed: the arena replaces its bytes there with guest
    /// memory's (the CPU wrote last), so they no longer depend on a refused producer (a rendered
    /// producer's bytes there are replaced the same way). The frame's own taint stays.
    pub fn memory_changed(&mut self, lo: u64, hi: u64) {
        self.invalidate_cache(lo, hi);
        self.arena.memory_changed(lo, hi);
        if !self.carried.ranges.is_empty() {
            self.carry_stats.healed_cpu_bytes += self.carried.remove_range(lo, hi);
        }
        if !self.expired.ranges.is_empty() {
            self.expired.remove_range(lo, hi);
        }
    }

    /// [`Self::memory_changed`] for every range of one collect of CPU writes: the same effect as
    /// one call per range, with the texture cache searched once for all of them
    /// ([`super::tex::Textures::invalidate_ranges`]) instead of once per range.
    pub fn memory_changed_ranges(&mut self, ranges: &[(u64, u64)]) {
        if ranges.is_empty() {
            return;
        }
        let mut r = self.cache.invalidate_ranges(ranges);
        self.cache_stats.invalidated += r.images.len() as u64;
        self.cache_unlive(&r.images);
        self.cache_retire_open.append(&mut r);
        for &(lo, hi) in ranges {
            self.arena.memory_changed(lo, hi);
            if !self.carried.ranges.is_empty() {
                self.carry_stats.healed_cpu_bytes += self.carried.remove_range(lo, hi);
            }
            if !self.expired.ranges.is_empty() {
                self.expired.remove_range(lo, hi);
            }
        }
    }

    /// The host supplies the bytes of guest range `[lo, hi)` (canonical addresses) that a refused
    /// op should have written (offline shortcut: a pass kept off the GPU whose outputs come from
    /// the capture's write-back): the range is no longer tainted and the arena re-reads it from
    /// the memory passed with the next op.
    pub fn host_provided(&mut self, lo: u64, hi: u64) {
        self.carry_stats.healed_host_bytes += self.carried.remove_range(lo, hi);
        self.expired.remove_range(lo, hi);
        self.memory_changed(lo, hi);
        self.taint.remove_range(lo, hi);
    }

    /// [`Self::host_provided`] for a range whose bytes the host supplied before (unchanged
    /// since): only the taint of a later refused writer is dropped, nothing is read again.
    pub fn host_provided_again(&mut self, lo: u64, hi: u64) {
        self.taint.remove_range(lo, hi);
        self.carry_stats.healed_host_bytes += self.carried.remove_range(lo, hi);
        self.expired.remove_range(lo, hi);
    }

    /// [`Self::host_provided`] for the page-table writes of refused ops: the host vouches that
    /// every range later ops read holds what those writes left (it supplied the ranges with
    /// [`Self::host_provided`]); the "all memory" taint is dropped.
    pub fn host_provided_page_table(&mut self) {
        self.taint.all = None;
        self.carried.all = None;
    }

    /// Drops the taint of `[lo, hi)` (canonical) without re-reading memory: the host supplied
    /// the contents another way (a golden target image over that memory).
    pub fn untaint(&mut self, lo: u64, hi: u64) {
        self.taint.remove_range(lo, hi);
        self.carry_stats.healed_host_bytes += self.carried.remove_range(lo, hi);
        self.expired.remove_range(lo, hi);
    }

    /// The refused op whose writes cover some byte of `[lo, hi)` (canonical), page-table
    /// writes included: the arena's bytes there are not what the reference's GPU left (a host
    /// reading them back for a GPU-dependent resolve must not use them). Carried taint counts
    /// unless the carry is off or only observed.
    pub fn tainted(&self, lo: u64, hi: u64) -> Option<u64> {
        self.taint.hit_range(lo, hi).or_else(|| {
            matches!(self.taint_carry, TaintCarry::Refuse | TaintCarry::Strict)
                .then(|| self.carried.hit_range(lo, hi))
                .flatten()
        })
    }

    /// Whether a refused op wrote the image at `address` (its contents are incomplete: a host
    /// should not present it): in the open frame, or carried from an earlier one.
    pub fn image_tainted(&self, address: u64) -> bool {
        self.taint.images.contains_key(&address)
            || (matches!(self.taint_carry, TaintCarry::Refuse | TaintCarry::Strict)
                && self.carried.images.contains_key(&address))
    }

    /// Diagnostics: what is tainted now (ranges, images, all-memory) with a few examples.
    pub fn taint_summary(&self) -> String {
        let mut s = format!(
            "{} ranges {:x?}, {} images {:x?}, all {:?}",
            self.taint.ranges.len(),
            self.taint.ranges.iter().take(4).collect::<Vec<_>>(),
            self.taint.images.len(),
            self.taint.images.iter().take(4).collect::<Vec<_>>(),
            self.taint.all
        );
        if self.taint_carry != TaintCarry::Off {
            s += &format!(
                "; carried ({}): {} ranges {} bytes {:x?}, {} images, all {:?}",
                self.taint_carry.name(),
                self.carried.ranges.len(),
                self.carried.bytes(),
                self.carried.ranges.iter().take(4).collect::<Vec<_>>(),
                self.carried.images.len(),
                self.carried.all
            );
        }
        s
    }

    /// [`Self::host_provided`] for an image a refused op wrote (canonical base), whose contents
    /// the host supplies (a target's end image, or guest memory the texture is read from).
    pub fn host_provided_image(&mut self, base: u64) {
        self.taint.images.remove(&base);
        self.carried.images.remove(&base);
    }

    /// Guest memory `[lo, hi)` now holds bytes read back from the arena (deferred resolve):
    /// cached textures over it are read again; the arena already holds the bytes.
    pub fn gpu_bytes_in_guest(&mut self, lo: u64, hi: u64) {
        self.invalidate_cache(lo, hi);
    }

    /// Texture-cache images over `[lo, hi)` are read again at their next binding; the old ones
    /// are queued for destruction once no unit still to run binds them (the open unit's ops
    /// may: they go at the unit after it).
    fn invalidate_cache(&mut self, lo: u64, hi: u64) {
        let mut r = self.cache.invalidate(lo, hi);
        self.cache_stats.invalidated += r.images.len() as u64;
        self.cache_unlive(&r.images);
        self.cache_retire_open.append(&mut r);
    }

    /// Cache view `v` is bound by an op of the current frame: its image is recently used (new
    /// images are counted in `cache_live_bytes` here).
    pub fn cache_touch(&mut self, v: usize) {
        let frame = self.frame.unwrap_or(0);
        while self.cache_meta.len() < self.cache.images.len() {
            let i = self.cache_meta.len();
            let t = &self.cache.images[i];
            let b = match &t.deferred {
                _ if self.cache.is_retired(i) => 0,
                // The detiled bytes (BC formats: their block size, not 4 bytes a texel).
                Some(super::tex::Deferred::Linear(l)) => l.len() as u64,
                _ => t.bytes(),
            };
            self.cache_live_bytes += b;
            self.cache_meta.push((frame, b));
        }
        if let Some(m) = self.cache.views.get(v).and_then(|tv| self.cache_meta.get_mut(tv.image)) {
            m.0 = frame;
        }
    }

    /// Retired cache images leave `cache_live_bytes`.
    fn cache_unlive(&mut self, images: &[usize]) {
        for &i in images {
            if let Some(m) = self.cache_meta.get_mut(i) {
                self.cache_live_bytes = self.cache_live_bytes.saturating_sub(m.1);
                m.1 = 0;
            }
        }
    }

    /// Above `cache_budget`: retires the least recently bound cache images that no op of the
    /// current frame bound (those may be bound by the open unit) until the rest fits. They
    /// are destroyed like invalidated ones (two units late, after the GPU work that used them).
    fn evict_cache(&mut self) {
        if self.cache_budget == 0 || self.cache_live_bytes <= self.cache_budget {
            return;
        }
        let frame = self.frame.unwrap_or(0);
        if self.cache_evict_blocked == Some(frame) {
            return;
        }
        let mut c: Vec<(u32, usize, u64)> = self
            .cache_meta
            .iter()
            .enumerate()
            .filter(|&(i, m)| {
                m.0 < frame
                    && m.1 > 0
                    && !self.cache.is_retired(i)
                    && matches!(self.cache.images[i].source, TexSource::Guest | TexSource::Null)
            })
            .map(|(i, m)| (m.0, i, m.1))
            .collect();
        c.sort_unstable();
        let mut left = self.cache_live_bytes;
        let mut pick = Vec::new();
        for (_, i, b) in c {
            if left <= self.cache_budget {
                break;
            }
            left -= b;
            pick.push(i);
        }
        if left > self.cache_budget {
            self.cache_evict_blocked = Some(frame);
            self.cache_stats.over_budget_frames += 1;
        }
        if pick.is_empty() {
            return;
        }
        let mut r = self.cache.retire_images(&pick);
        self.cache_stats.evicted += r.images.len() as u64;
        self.cache_stats.evicted_bytes += self.cache_live_bytes.saturating_sub(left);
        self.cache_unlive(&r.images);
        self.cache_retire_open.append(&mut r);
    }

    /// Texture-cache images alive: created and not handed to the device half for destruction
    /// (invalidated ones still bound by an open or built unit included).
    pub fn cache_images_alive(&self) -> usize {
        self.cache.images.len() - self.cache.released_count()
    }

    /// Texture addresses some op binds directly (heap rank 1).
    pub fn heap_hint_direct(&mut self, addresses: impl IntoIterator<Item = u64>) {
        if let Some(h) = self.heap.as_mut() {
            h.direct.extend(addresses);
        }
    }

    /// Ops prepared for the open unit.
    pub fn pending(&self) -> usize {
        self.preps.len()
    }

    /// Loop iterations the open unit's compute ops can make at most.
    pub fn pending_cost(&self) -> u64 {
        self.preps.iter().fold(0u64, |a, p| a.saturating_add(p.cost))
    }

    /// The open unit reached half the loop budget: the host flushes it before the next op
    /// (one op takes at most half, so no unit exceeds the budget).
    pub fn loop_budget_full(&self) -> bool {
        self.loop_budget != 0 && self.pending_cost() >= self.loop_budget / 2
    }

    /// Starts frame `frame` when it differs from the current one: the arena and the texture
    /// table are per frame (the device half must keep the previous frame's arena alive until
    /// its work completed), unused targets age out. Returns true on a new frame.
    pub fn begin_frame(&mut self, frame: u32) -> bool {
        if self.frame == Some(frame) {
            return false;
        }
        debug_assert!(self.preps.is_empty(), "flush the unit before a new frame");
        self.frame = Some(frame);
        self.stats.frames += 1;
        self.stats.arena_bytes_max = self
            .stats
            .arena_bytes_max
            .max(self.arena.bytes.len() as u64);
        self.arena_last = self.arena.take_stats();
        self.arena.reset();
        self.rendered_tags.clear();
        self.arena_copies.clear();
        self.stale_images = (0..self.images_made as u32)
            .filter(|&i| {
                !matches!(
                    self.textures.images[i as usize].source,
                    TexSource::Target(_) | TexSource::Heap(_)
                )
            })
            .map(|i| TEX_IMG0 + i)
            .collect();
        self.textures.reset_frame();
        self.written.clear();
        self.target_writes.clear();
        self.target_write_tags.clear();
        for t in &mut self.targets {
            t.synced = 0;
        }
        self.seeded.clear();
        self.images_made = 0;
        self.views_made = 0;
        // The frame's taint ends here; the carried taint keeps every refused write not written
        // since (it was updated with the frame's refusals and rendered writes as they came).
        if self.taint_carry != TaintCarry::Off {
            if self.taint.all.is_some() && self.carried.all.is_none() {
                self.carry_stats.page_table_dropped += 1;
            }
            self.expire_carried();
            self.carry_last = CarriedFrame {
                ranges: self.carried.ranges.len() as u64,
                bytes: self.carried.bytes(),
                images: self.carried.images.len() as u64,
                all: self.carried.all.is_some(),
            };
        }
        self.taint.clear();
        true
    }

    /// What op `w` of `seg` may write through the page table, from the module facts seen so
    /// far ([`page_table_writes_with`]).
    pub fn page_table_writes(&self, seg: &ResolvedSegment, w: &ShaderWork) -> PageTableWrites {
        page_table_writes_with(seg, w, |m| self.addr_writes.get(&m).copied())
    }

    /// A refused op `w` of `seg` taints all guest memory: it has page-table write accesses and
    /// they are unbounded (or [`Self::ptw_bound`] is off: the old rule).
    pub fn writes_anywhere(&self, seg: &ResolvedSegment, w: &ShaderWork) -> bool {
        match self.page_table_writes(seg, w) {
            PageTableWrites::None => false,
            PageTableWrites::Excluded => !self.ptw_bound,
            PageTableWrites::Unbounded(_) => true,
        }
    }

    /// Takes note of the address-write facts of the op's modules (only for ops with page-table
    /// write accesses: the others need none). A module whose facts are missing is not noted
    /// (they may arrive later).
    fn note_addr_writes(&mut self, seg: &ResolvedSegment, w: &ShaderWork, modules: &dyn ModuleSource) {
        self.note_module_facts(seg, w, |m| modules.facts(m).map(|f| f.has_address_writes));
    }

    /// [`Self::note_addr_writes`] with the lookup `addr_writes` (module id ->
    /// `has_address_writes`, `None`: no record): the host feeds the facts of the module records
    /// it knows (store, live-emitted and call-program modules) before an op is lowered, so an op
    /// refused before lowering (or whose module the lowering never saw) is bounded by them too.
    pub fn note_module_facts(&mut self, seg: &ResolvedSegment, w: &ShaderWork, addr_writes: impl Fn(u64) -> Option<bool>) {
        let pt = seg
            .op_accesses(w)
            .iter()
            .any(|a| a.write && a.usage == psvi_ir::resolved::AccessUsage::PageTable);
        if !pt {
            return;
        }
        for sb in w.stages.get(&seg.stages) {
            if let Some(mid) = sb.module.module_id
                && !self.addr_writes.contains_key(&mid)
                && let Some(f) = addr_writes(mid)
            {
                self.addr_writes.insert(mid, f);
            }
        }
    }

    fn refuse(&mut self, op: &OpIn<'_>, w: Option<&ShaderWork>, r: Refusal) -> Refusal {
        let hinted = self.consequence_of.take();
        if DIAG_LAST_REFUSAL_ON.load(std::sync::atomic::Ordering::Relaxed)
            && let Ok(mut g) = DIAG_LAST_REFUSAL.lock()
        {
            *g = format!("op {}: {r}", op.tag);
        }
        *self.stats.refused.entry(r.category()).or_default() += 1;
        if self.keep_last_refusal {
            self.last_refusal = Some((op.tag, r.clone()));
        }
        if self.stats.examples.len() < 40 {
            self.stats.examples.push(format!("op {}: {r}", op.tag));
        }
        // Taint the op's side-effect writes (storage buffers, storage images, page-table
        // writes; render targets are not side effects: their contents stay what earlier ops left).
        // Identity is canonical (aliased guest memory: one physical page under several
        // addresses): taint by canonical pieces and canonical image bases.
        // The carried taint takes the same writes (page-table writes only when strict).
        // Page-table writes taint all memory only when they are unbounded: a stage whose module
        // is known not to write through device addresses writes only its bound ranges.
        if let Some(w) = w {
            let carry = self.taint_carry != TaintCarry::Off;
            if carry && self.taint_carry_frames.is_some() {
                // A consequence (refused for a producer's taint) is as old as its producer's
                // refusal: its taint expires with the root's, so a chain dies after the carry
                // frames unless a new original root refuses (else each frame's consequences
                // re-taint what they write and the chain never ends).
                let producer = match &r {
                    Refusal::Upstream(t) | Refusal::Carried(t) => Some(*t),
                    _ => hinted,
                };
                let born = producer
                    .filter(|_| self.consequence_age)
                    .and_then(|t| self.carried_born.get(&t).copied())
                    .unwrap_or(self.stats.frames);
                self.carried_born.insert(op.tag, born);
            }
            self.ptw_stats.count(self.page_table_writes(op.seg, w));
            let anywhere = self.writes_anywhere(op.seg, w);
            let first = w.accesses.start as usize;
            for (i, a) in op.seg.op_accesses(w).iter().enumerate() {
                if !a.write {
                    continue;
                }
                match a.usage {
                    psvi_ir::resolved::AccessUsage::PageTable => {
                        if !anywhere {
                            continue;
                        }
                        self.taint.all = Some(op.tag);
                        if self.taint_carry == TaintCarry::Strict {
                            self.carried.all = Some(op.tag);
                        }
                    }
                    psvi_ir::resolved::AccessUsage::ImageHeap => {}
                    u => {
                        if matches!(
                            u,
                            psvi_ir::resolved::AccessUsage::Sampled
                                | psvi_ir::resolved::AccessUsage::StorageImage
                        ) {
                            let base = op.seg.canonical_base(a.range.address);
                            self.taint.images.insert(base, op.tag);
                            if carry {
                                self.carried.images.insert(base, op.tag);
                            }
                        }
                        let (taint, carried) = (&mut self.taint, &mut self.carried);
                        access_pieces(op.seg, w, first + i, a, |lo, hi| {
                            taint.insert(lo, hi, op.tag);
                            if carry {
                                carried.insert(lo, hi, op.tag);
                            }
                        });
                    }
                }
            }
        }
        r
    }

    /// [`Self::taint_carry_frames`]: drops the carried taint whose refusal is more than `n`
    /// frames old (it was carried into `n` later frames) (the bytes are then whatever the arena and the targets hold, as the reference, which
    /// never refuses, would read them). Called at a frame start.
    fn expire_carried(&mut self) {
        let Some(n) = self.taint_carry_frames else {
            return;
        };
        let now = self.stats.frames;
        let born = &self.carried_born;
        // A tag without a birth frame (taken before the setting) counts as old.
        let old = |tag: &u64| born.get(tag).is_none_or(|&f| now.saturating_sub(f) > u64::from(n));
        let stats = &mut self.carry_stats;
        let mut gone = Vec::new();
        self.carried.ranges.retain(|lo, (hi, tag)| {
            let keep = !old(tag);
            if !keep {
                stats.expired_bytes += *hi - *lo;
                gone.push((*lo, *hi, *tag));
            }
            keep
        });
        if self.expired.ranges.len() + gone.len() > EXPIRED_MAX {
            self.expired.clear();
        }
        for (lo, hi, tag) in gone {
            self.expired.insert(lo, hi, tag);
        }
        self.carried.images.retain(|_, tag| {
            let keep = !old(tag);
            if !keep {
                stats.expired_images += 1;
            }
            keep
        });
        if self.carried.all.is_some_and(|t| old(&t)) {
            self.carried.all = None;
            stats.expired_all += 1;
        }
        let live: HashSet<u64> = self
            .carried
            .ranges
            .values()
            .map(|v| v.1)
            .chain(self.carried.images.values().copied())
            .chain(self.carried.all)
            .collect();
        self.carried_born.retain(|t, _| live.contains(t));
    }

    /// A prepared (rendered) op wrote its side-effect ranges and images: carried taint there is
    /// healed (partial overlaps keep their remainders). Page-table writes heal nothing (their
    /// ranges are unknown). The frame's own taint is not healed (per-frame rule unchanged).
    fn heal_carried(&mut self, seg: &ResolvedSegment, w: &ShaderWork) {
        if self.carried.ranges.is_empty() && self.carried.images.is_empty() && self.expired.ranges.is_empty() {
            return;
        }
        let first = w.accesses.start as usize;
        for (i, a) in seg.op_accesses(w).iter().enumerate() {
            if !a.write {
                continue;
            }
            match a.usage {
                psvi_ir::resolved::AccessUsage::PageTable | psvi_ir::resolved::AccessUsage::ImageHeap => {}
                u => {
                    if matches!(
                        u,
                        psvi_ir::resolved::AccessUsage::Sampled | psvi_ir::resolved::AccessUsage::StorageImage
                    ) && self.carried.images.remove(&seg.canonical_base(a.range.address)).is_some()
                    {
                        self.carry_stats.healed_images += 1;
                    }
                    let (carried, expired, stats) = (&mut self.carried, &mut self.expired, &mut self.carry_stats);
                    access_pieces(seg, w, first + i, a, |lo, hi| {
                        stats.healed_bytes += carried.remove_range(lo, hi);
                        expired.remove_range(lo, hi);
                    });
                }
            }
        }
    }

    /// An indirect dispatch whose thread dimensions, read from guest memory, are over the caps.
    /// When a refused op of this frame (or one whose taint is carried, wildcards included)
    /// should have written the arguments, the op is a consequence of that refusal
    /// (`upstream-missing` / `upstream-carried`), not a root of its own; otherwise the cap
    /// refusal names the arguments' address. `PSVI_RENDER_DIAG_ARGS=1` logs each (first 64).
    /// The guard of an indirect thread-dimension dispatch at `a` whose counts the GPU turns
    /// into the dispatch ([`ThreadDimsSource::Device`]): a `GuardJob::ThreadDims` slot (work
    /// groups `ceil(threads / num_threads)` under the caps of `check_dispatch`, computed on the
    /// GPU from the arena's words when the guard runs: right before the op, or in front of the
    /// unit when no op of the unit writes them), and the module's extent binding
    /// (`descs[extent_desc]`) bound to that slot; a module that does not read the extent
    /// (`extent_in_shader_data` false, no binding) gets the groups only. Refused when the
    /// module reads the extent from host-written shader data (only the readback path can feed
    /// it) or the device's storage offset alignment does not allow the slot binding; with
    /// [`Self::thread_dims_device`] such ops never get here (they are dispatched directly:
    /// [`Self::thread_dims_device_fed`]).
    fn thread_dims_on_device(
        &mut self,
        descs: &mut [psvi_record::input::Desc],
        extent_desc: Option<usize>,
        extent_in_shader_data: bool,
        a: u64,
        num_threads: [u32; 3],
        module: u64,
        mem: &dyn GuestRead,
    ) -> Result<GuardUse, Refusal> {
        if extent_desc.is_none() && extent_in_shader_data {
            return Err(Refusal::Lower(format!(
                "indirect thread dimensions at {a:#x}: module {module:016x} reads its thread extent from shader data, it has no thread-extent binding (translate with KYTY_GPU_INDIRECT_THREAD_DIM=1, or {THREAD_DIMS_ENV}=arena)"
            )));
        }
        let g = rl::thread_dims_guard(&mut self.arena, mem, a, num_threads, &mut self.guard_slots)?;
        let Some(d) = extent_desc.and_then(|i| descs.get_mut(i)) else {
            // The module never reads the extent: the groups are all it needs.
            self.stats.dims_device += 1;
            return Ok(g);
        };
        let Some((offset, range)) = psvi_record::guard::thread_extent_binding(g.slot, self.storage_align) else {
            return Err(Refusal::Lower(format!(
                "indirect thread dimensions at {a:#x}: storage offset alignment {} is over {} (the extent binding of a guard slot); {THREAD_DIMS_ENV}=arena",
                self.storage_align,
                psvi_record::guard::THREAD_EXTENT_MAX_ALIGN
            )));
        };
        d.kind = DescKind::Buffer {
            res: GUARD,
            offset,
            range,
        };
        self.stats.dims_device += 1;
        Ok(g)
    }

    /// Whether the GPU turns the thread counts of `op` into its dispatch
    /// ([`Self::thread_dims_device`]): an indirect thread-dimension dispatch whose compute
    /// module has the extent binding, on a device that can bind a guard slot to it, or does
    /// not read the thread extent at all (it needs the group counts only). The host
    /// asks before it pushes the op: `true` needs no words (and no wait); for `false` it reads
    /// the words back as [`ThreadDimsSource::Arena`] does ([`Self::dims_from_gpu`]).
    #[must_use]
    pub fn thread_dims_device_fed(&self, op: &OpIn<'_>, modules: &dyn ModuleSource) -> bool {
        let bindable = self.storage_align <= psvi_record::guard::THREAD_EXTENT_MAX_ALIGN;
        self.thread_dims_device
            && indirect_thread_dims_address(op.scan).is_some()
            && op.op.kind.shader_work().is_some_and(|w| {
                let stages = w.stages.get(&op.seg.stages);
                !stages.is_empty()
                    && stages.iter().all(|sb| {
                        sb.module.module_id.and_then(|m| modules.facts(m)).is_some_and(|f| {
                            if f.has_thread_extent_binding() {
                                bindable
                            } else {
                                !f.reads_thread_extent_from_shader_data()
                            }
                        })
                    })
            })
    }

    fn dims_over_cap(&mut self, op: &OpIn<'_>, d: &psvi_ir::DispatchRecord, e: LowerError) -> Refusal {
        let a = match d.kind {
            DispatchKind::Indirect { base, offset } => base.wrapping_add(u64::from(offset)),
            DispatchKind::IndirectAddress { address } => address,
            DispatchKind::Direct { .. } => return e.into(),
        };
        let c = op.seg.canonical_base(a);
        let now = self.taint.hit_range(c, c + 12);
        let carried = (self.taint_carry != TaintCarry::Off).then(|| self.carried.hit_range(c, c + 12)).flatten();
        let expired = self
            .expired
            .ranges
            .range(..c + 12)
            .next_back()
            .filter(|(_, (h, _))| *h > c)
            .map(|(_, (_, op))| *op);
        self.stats.dims_over_cap += 1;
        if std::env::var_os("PSVI_RENDER_DIAG_ARGS").is_some() && self.stats.dims_over_cap <= 64 {
            eprintln!(
                "[psvi-render] dims over the cap: op {} args {a:#x} (canonical {c:#x}): {e}; frame taint {now:?} carried {carried:?} expired {expired:?} arena covered {} of 12",
                op.tag,
                self.arena.covered(c, 12)
            );
        }
        match (now, carried) {
            (Some(p), _) => {
                self.stats.dims_over_cap_upstream += 1;
                Refusal::Upstream(p)
            }
            (None, Some(p)) => {
                self.stats.dims_over_cap_upstream += 1;
                Refusal::Carried(p)
            }
            (None, None) => match expired {
                // The producer's carried taint expired: still its consequence.
                Some(p) => {
                    self.stats.dims_over_cap_upstream += 1;
                    Refusal::Carried(p)
                }
                None => Refusal::Lower(format!("{e} (thread dimensions read at {a:#x})")),
            },
        }
    }

    /// The carried-taint check of an op the frame's taint let through: refuses it
    /// (`upstream-carried`) when its mode says so, else counts the hit.
    fn carried_upstream(&mut self, op: &OpIn<'_>, w: &ShaderWork) -> Option<Refusal> {
        if self.taint_carry == TaintCarry::Off || self.carried.is_empty() {
            return None;
        }
        let exact = upstream_in(&self.carried, op.seg, w, false)
            .or_else(|| fixed_function_upstream_in(&self.carried, op.seg, op.scan));
        let (producer, wildcard) = match exact {
            Some(p) => (p, false),
            None => (upstream_in(&self.carried, op.seg, w, true)?, true),
        };
        let refuse = match self.taint_carry {
            TaintCarry::Off | TaintCarry::Observe => false,
            TaintCarry::Refuse => !wildcard,
            TaintCarry::Strict => true,
        };
        // One example per reading module (the first stage's), so a later frame's readers are
        // not crowded out by the loading frames'.
        let module = w.stages.get(&op.seg.stages).iter().find_map(|sb| sb.module.module_id).unwrap_or(0);
        if self.carry_stats.examples.len() < 256 && self.carry_stats.modules_seen.insert((module, wildcard)) {
            let what = if wildcard { "wildcard read" } else { "read" };
            let verdict = if refuse { "refused" } else { "not refused" };
            let kind = match op.scan {
                Op::Dispatch(d) => format!("dispatch {:?}", d.kind),
                Op::Draw(d) => format!("draw {:?}", d.kind),
                _ => "op".into(),
            };
            self.carry_stats.examples.push(format!(
                "frame {} op {} module {module:016x} {kind}: {what} of carried taint of refused op {producer}: {verdict}",
                self.frame.unwrap_or(0),
                op.tag
            ));
        }
        if refuse {
            self.carry_stats.refused += 1;
            Some(Refusal::Carried(producer))
        } else {
            self.carry_stats.unrefused += 1;
            if wildcard {
                self.carry_stats.unrefused_wildcard += 1;
            }
            None
        }
    }

    /// Refuses an op the host rejects (e.g. a module-equality check) and taints its writes.
    pub fn refuse_host(&mut self, op: &OpIn<'_>, why: String) -> Refusal {
        let w = op.op.kind.shader_work().copied();
        self.refuse(op, w.as_ref(), Refusal::Host(why))
    }

    /// [`Self::refuse_host`] for a consequence of refused op `producer`'s taint (the host
    /// found it, e.g. a deferred resolve's piece a refused producer wrote): its taint is as old
    /// as the producer's ([`Self::taint_carry_frames`]).
    pub fn refuse_host_consequence(&mut self, op: &OpIn<'_>, why: String, producer: Option<u64>) -> Refusal {
        self.consequence_of = producer;
        self.refuse_host(op, why)
    }

    /// The array shape a draw's attachment asks for: (layers the image needs, guest slice
    /// stride, the layer the draw renders). Layers: the key's (`DB_DEPTH_VIEW` slice max + 1,
    /// `CB_COLOR_ATTRIB` slices), at least the rendered layer + 1, at least what the seeds or
    /// textures of the surface show (the reference grows its image when an array texture of
    /// more layers is bound: the whole array is one image). A stride that is not known keeps a
    /// single layer and renders layer 0.
    #[allow(clippy::too_many_arguments)]
    fn array_shape(
        &self,
        image: &psvi_ir::resolved::ImageKey,
        layer: u16,
        format: vk::Format,
        color: bool,
        seeds: &dyn Seeds,
    ) -> (u32, u64, u16) {
        let Some(stride) = layer_offset(image, 1, format, color) else {
            return (1, 0, 0);
        };
        let want = image.layers.max(u32::from(layer) + 1).max(1);
        let a = if color { aspect::COLOR } else { aspect::DEPTH };
        let hint = seeds
            .target_layers(image.address, image.width, image.height, a)
            .unwrap_or(1)
            .max(self.textures.layers_of(image.address, image.width, image.height))
            .max(
                self.heap
                    .as_ref()
                    .map_or(1, |h| h.tex.layers_of(image.address, image.width, image.height)),
            )
            .min(MAX_TARGET_LAYERS);
        (want.max(hint).min(MAX_TARGET_LAYERS), stride, layer)
    }

    /// The target and layer a draw renders for an attachment of array shape `(layers, stride,
    /// layer)` ([`Self::array_shape`]): the array's target, or, when its image was made with
    /// fewer layers, a single-layer target at the layer's guest address (counted in
    /// `layers_short`).
    fn bind_layer(
        &mut self,
        address: u64,
        canon: u64,
        (width, height): (u32, u32),
        format: vk::Format,
        color: bool,
        (layers, stride, layer): (u32, u64, u16),
    ) -> Result<(u32, u16), Refusal> {
        let i = self.target(address, canon, width, height, format, color, (layers, stride))?;
        if u32::from(layer) < self.targets[i as usize].layers || stride == 0 {
            return Ok((i, if stride == 0 { 0 } else { layer }));
        }
        let off = u64::from(layer) * stride;
        let j = self.target(address + off, canon + off, width, height, format, color, (1, 0))?;
        Ok((j, 0))
    }

    /// The target-table index of a guest target, created on first sight.
    #[allow(clippy::too_many_arguments)]
    fn target(
        &mut self,
        address: u64,
        canon: u64,
        width: u32,
        height: u32,
        format: vk::Format,
        color: bool,
        (layers, stride): (u32, u64),
    ) -> Result<u32, Refusal> {
        let frame = self.frame.unwrap_or(0);
        // Same surface: the same canonical address, or the same guest address (a segment resolved
        // under an older alias map carries the canonical address of that map).
        let found = self.targets.iter().position(|t| {
            t.alive
                && (t.canon == canon || t.address == address)
                && t.width == width
                && t.height == height
                && (if color {
                    t.aspects == aspect::COLOR && t.format == format
                } else {
                    t.aspects != aspect::COLOR
                })
        });
        if let Some(i) = found {
            let t = &mut self.targets[i];
            if t.layers < layers {
                if t.defined {
                    // The device image exists with fewer layers (the reference recreates it
                    // larger and copies the old layers over: not done here; the caller renders
                    // a layer beyond the image into a target of its own, `bind_layer`).
                    self.layers_short += 1;
                } else {
                    t.layers = layers;
                }
            }
            if t.layer_stride == 0 && t.layers > 1 {
                t.layer_stride = stride;
            }
            t.last_frame = frame;
            t.drawn_at = address;
            return Ok(i as u32);
        }
        let id = match self.free_target_ids.pop() {
            Some(id) => id,
            None => {
                if self.next_target_id >= TARGET_ID0 + MAX_TARGETS {
                    return Err(Refusal::Targets("too many render targets".into()));
                }
                self.next_target_id += 1;
                self.next_target_id - 1
            }
        };
        let aspects = if color {
            aspect::COLOR
        } else {
            format_aspects(format)
        };
        let slot = TargetSlot {
            address,
            canon,
            width,
            height,
            format,
            aspects,
            id,
            defined: false,
            storage: false,
            last_frame: frame,
            alive: true,
            tile: None,
            synced: 0,
            drawn_at: address,
            layers: layers.max(1),
            layer_stride: if layers > 1 { stride } else { 0 },
            gpu_written: false,
        };
        self.stats.targets_created += 1;
        if let Some(i) = self.targets.iter().position(|t| !t.alive) {
            self.targets[i] = slot;
            return Ok(i as u32);
        }
        self.targets.push(slot);
        Ok(self.targets.len() as u32 - 1)
    }

    fn target_refs(&self) -> Vec<TargetRef> {
        self.targets
            .iter()
            .map(|t| TargetRef {
                address: if t.alive { t.address } else { u64::MAX },
                width: t.width,
                height: t.height,
                format: t.format,
                aspect: if t.aspects == aspect::COLOR {
                    aspect::COLOR
                } else if t.aspects & aspect::DEPTH != 0 {
                    aspect::DEPTH
                } else {
                    aspect::STENCIL
                },
                layers: t.layers.max(1),
            })
            .collect()
    }

    /// Prepares one op for the open unit. On refusal nothing of the op is recorded.
    pub fn push(
        &mut self,
        op: &OpIn<'_>,
        mem: &dyn GuestRead,
        modules: &dyn ModuleSource,
        pipelines: &dyn PipelineRequests,
        seeds: &dyn Seeds,
    ) -> Result<(), Refusal> {
        self.stats.pushed += 1;
        self.sampled_guest.clear();
        let Some(w) = op.op.kind.shader_work().copied() else {
            return Err(Refusal::NotShaderWork);
        };
        self.note_addr_writes(op.seg, &w, modules);
        if let Some(r) = op.op.safe {
            // A GPU-dependent walk is governed by the gpu_dependent policy below; every other
            // safe-lane reason of resolve refuses the op.
            let dependent_only = r == psvi_ir::SafeReason::WalkReadsGpuMemory;
            if !dependent_only || self.cfg.gpu_dependent == GpuDependentPolicy::Refuse {
                let reason = if dependent_only {
                    Refusal::GpuDependent
                } else {
                    Refusal::Resolve(r)
                };
                return Err(self.refuse(op, Some(&w), reason));
            }
        }
        if w.gpu_dependent && self.cfg.gpu_dependent == GpuDependentPolicy::Refuse {
            return Err(self.refuse(op, Some(&w), Refusal::GpuDependent));
        }
        if let Some(o) = upstream_in(&self.taint, op.seg, &w, false) {
            self.upstream_split.0 += 1;
            return Err(self.refuse(op, Some(&w), Refusal::Upstream(o)));
        }
        if let Some(o) = upstream_in(&self.taint, op.seg, &w, true) {
            self.upstream_split.1 += 1;
            return Err(self.refuse(op, Some(&w), Refusal::Upstream(o)));
        }
        // What the command processor reads (indirect records, index buffers) is not always in
        // the contract's accesses: a draw whose record or indices a refused op should have
        // written is refused too, never drawn with whatever bytes the arena holds.
        if let Some(o) = fixed_function_upstream_in(&self.taint, op.seg, op.scan) {
            return Err(self.refuse(op, Some(&w), Refusal::Upstream(o)));
        }
        // The same for refused writes of earlier frames nothing wrote since ([`TaintCarry`]).
        if let Some(r) = self.carried_upstream(op, &w) {
            return Err(self.refuse(op, Some(&w), r));
        }
        if self.descriptor_guard {
            for sb in w.stages.get(&op.seg.stages) {
                for bb in sb.buffers.get(&op.seg.buffers) {
                    if let Some(why) = descriptor_insane(&bb.vsharp, &bb.range, mem) {
                        let r = Refusal::Descriptor(format!("slot {}: {why}", sb.slot));
                        return Err(self.refuse(op, Some(&w), r));
                    }
                }
            }
        }
        // The frame region (SRTs, shader data, staging, overflow extents) is nearly full: the op
        // is refused (taints its writes) instead of the unit failing at upload time.
        if let Some(cap) = self.arena.frame_capacity()
            && self.arena.bytes.len() as u64 > cap - cap / 8
        {
            let r = Refusal::Lower(format!(
                "frame region full ({} of {} MiB)",
                self.arena.bytes.len() >> 20,
                cap >> 20
            ));
            self.stats.frame_full_before += 1;
            return Err(self.refuse(op, Some(&w), r));
        }
        // Lowering works on copies; on refusal the arena/texture growth is rolled back.
        let before = self.arena.bytes.len() as u64;
        self.refresh_arena(mem);
        self.arena.unit_open = !self.preps.is_empty();
        let mark = (self.arena.bytes.len(), self.guard_slots);
        let tex_mark = self.textures.mark();
        let tex_bytes0 = self.textures.linear_bytes + self.textures.detiled_bytes;
        let overflow0 = self.arena.stats.overflow_bytes;
        self.arena.begin_op();
        let mut r = self.prepare(op, &w, mem, modules, pipelines, seeds);
        let grown = self.arena.bytes.len() as u64 - before;
        // Diagnostics of a large op: texels of new frame-table textures, transient extents.
        let why = |l: &Self| {
            format!(
                "{} new frame-table textures with {} MiB texels, {} MiB transient extents",
                l.textures.images.len().saturating_sub(tex_mark.images()),
                (l.textures.linear_bytes + l.textures.detiled_bytes - tex_bytes0) >> 20,
                (l.arena.stats.overflow_bytes - overflow0) >> 20
            )
        };
        self.stats.op_frame_bytes_max = self.stats.op_frame_bytes_max.max(grown);
        // The op's own bytes (SRTs, shader data, texels, transient extents) would overfill the
        // frame region: they are given back (with the extents and frame-table textures it made)
        // and the op is refused, instead of the unit failing at upload time. A sixteenth stays
        // free for what the unit adds when it is built.
        if let Some(cap) = self.arena.frame_capacity()
            && self.arena.bytes.len() as u64 > cap - cap / 16
        {
            let op_bytes = self.arena.op_frame_bytes();
            let what = why(self);
            let released = self.arena.rollback_op();
            self.textures.rollback_to(tex_mark);
            self.stats.frame_full_rolled_back += 1;
            self.stats.frame_full_rolled_back_bytes += released;
            if self.stats.frame_full_rolled_back <= 20 {
                eprintln!(
                    "[psvi-render] frame region full: op {} staged {} MiB ({} MiB with the refresh before it; {what}; ok={}), region {} of {} MiB: given back, op refused",
                    op.tag,
                    op_bytes >> 20,
                    grown >> 20,
                    r.is_ok(),
                    (mark.0 as u64 + op_bytes) >> 20,
                    cap >> 20
                );
            }
            r = Err(Refusal::Lower(format!(
                "frame region full ({} MiB staged by the op, {} of {} MiB)",
                op_bytes >> 20,
                (mark.0 as u64 + op_bytes) >> 20,
                cap >> 20
            )));
        } else {
            self.arena.commit_op();
            if grown >= 16 << 20 && self.stats.large_ops < 40 {
                self.stats.large_ops += 1;
                eprintln!(
                    "[psvi-render] op {} staged {} MiB in the frame region ({}; now {} MiB)",
                    op.tag,
                    grown >> 20,
                    why(self),
                    self.arena.bytes.len() >> 20
                );
            }
        }
        // Copies the op's bindings caused (retired copies moved over) go before it either way.
        self.queue_arena_copies();
        // Alias-split bindings the op writes: back into their homes after it (a refused op
        // wrote nothing).
        let split_backs = self.arena.take_split_writebacks();
        match r {
            Ok(p) => {
                self.preps.push(p);
                let pos = self.preps.len();
                self.arena_copies.extend(split_backs.into_iter().map(|c| (pos, c)));
                self.stats.prepared += 1;
                // A host that drops the op after all (rollback, pipeline not ready) refuses it
                // with [`Self::refuse_host`], which taints these writes again.
                self.heal_carried(op.seg, &w);
                Ok(())
            }
            Err(r) => {
                // The arena keeps the bytes (guest copies may be shared); slots are released.
                let _ = mark.0;
                self.guard_slots = mark.1;
                Err(self.refuse(op, Some(&w), r))
            }
        }
    }

    #[allow(clippy::too_many_lines)]
    fn prepare(
        &mut self,
        op: &OpIn<'_>,
        w: &ShaderWork,
        mem: &dyn GuestRead,
        modules: &dyn ModuleSource,
        pipelines: &dyn PipelineRequests,
        seeds: &dyn Seeds,
    ) -> Result<Prep, Refusal> {
        let seg = op.seg;
        let compute = matches!(op.op.kind, ResolvedKind::Dispatch(_));
        // Render targets first (textures may sample them).
        let mut tset = TargetSetRef::default();
        if !compute {
            if let Some(rt) = &w.targets {
                for c in rt.color.iter().flatten() {
                    let f = vk::Format::from_raw(c.view_format);
                    let shape = self.array_shape(&c.image, c.window.layer_base, f, true, seeds);
                    let (i, layer) = self.bind_layer(
                        c.image.address,
                        seg.canonical_base(c.image.address),
                        (c.image.width, c.image.height),
                        f,
                        true,
                        shape,
                    )?;
                    self.targets[i as usize].tile = Some(c.image.tile_mode);
                    if color_bound(seg, u32::from(c.slot), w.state.as_ref()) {
                        tset.color[usize::from(c.slot.min(7))] = Some(i);
                        tset.color_layer[usize::from(c.slot.min(7))] = layer;
                    }
                }
                if let Some(d) = rt.depth.as_ref().filter(|d| depth_bound(d, w.state.as_ref())) {
                    let f = vk::Format::from_raw(d.view_format);
                    let shape = self.array_shape(&d.image, d.window.layer_base, f, false, seeds);
                    let (i, layer) = self.bind_layer(
                        d.image.address,
                        seg.canonical_base(d.image.address),
                        (d.image.width, d.image.height),
                        f,
                        false,
                        shape,
                    )?;
                    self.targets[i as usize].tile = Some(d.image.tile_mode);
                    tset.depth = Some(i);
                    tset.depth_layer = layer;
                }
            }
        }
        let trefs = self.target_refs();
        let rendering: Vec<u32> = tset
            .color
            .iter()
            .flatten()
            .copied()
            .chain(tset.depth)
            .collect();

        let mut descs = Vec::new();
        let mut push = vec![0u32; 32];
        let mut any_push = false;
        let mut page_table = false;
        let mut any_xor = false;
        let mut addr_writes = false;
        let mut buffers = Vec::new();
        let mut stage_ids = [0u64; 4];
        let mut rect = Vec::new();
        let mut views = Vec::new();
        let mut program = 0u64;
        let mut uses_heap = false;
        let mut task = false;
        // DISPATCH_INITIATOR.USE_THREAD_DIMENSIONS (bit 5) of a direct dispatch: the packet's
        // sizes are thread counts (the shader data carries them).
        // With `thread_dims_from_memory` an INDIRECT dispatch with bit 5 is what the reference's
        // command processor makes of it: the arguments read from guest memory (resolve read them
        // too: its walk selected the direct variant from them; GPU-written arguments make the
        // walk GPU-dependent, so the host brought the GPU's bytes back first) and dispatched
        // directly.
        // With `dims_from_gpu` set for this op's argument address, those words (the GPU's)
        // replace the guest-memory read.
        // Without `thread_dims_from_memory` the dispatch stays indirect
        // (`ThreadDimsSource::Gpu`), or the GPU turns the counts into the dispatch
        // (`ThreadDimsSource::Device`, below); an op `Device` cannot feed (its module has no
        // extent binding) is rendered as `Arena` renders it: the host's words, else guest memory.
        let gpu_dims = self.dims_from_gpu.take();
        let unfed = self.thread_dims_device
            && indirect_thread_dims_address(op.scan).is_some()
            && !self.thread_dims_device_fed(op, modules);
        if unfed {
            self.stats.dims_device_unbound += 1;
        }
        let from_memory = self.thread_dims_from_memory || unfed;
        let mut dims_or_gpu = |a: u64| -> Result<Option<[u32; 3]>, Refusal> {
            match gpu_dims {
                Some((ga, words)) if ga == a => {
                    self.stats.dims_from_gpu += 1;
                    if read_dims(mem, a).ok() != Some(words) {
                        self.stats.dims_from_gpu_differ += 1;
                    }
                    Ok(Some(words))
                }
                _ if from_memory => read_dims(mem, a).map(Some),
                _ => Ok(None),
            }
        };
        let thread_dims = match op.scan {
            Op::Dispatch(d) if d.initiator & (1 << 5) != 0 => match d.kind {
                DispatchKind::Direct { x, y, z } => Some([x, y, z]),
                DispatchKind::Indirect { base, offset } => {
                    dims_or_gpu(base.wrapping_add(u64::from(offset)))?
                }
                DispatchKind::IndirectAddress { address } => dims_or_gpu(address)?,
            },
            _ => None,
        };
        // The compute module's thread-extent binding (index into `descs`), and whether it
        // reads the extent from host-written shader data instead.
        let mut extent_desc: Option<usize> = None;
        let mut extent_in_shader_data = false;
        let (mut loop_bound, mut budget_bound, mut local_size) = (0u64, 0u64, 0u32);
        let mut vs_facts: Option<Arc<BindFacts>> = None;
        let mut vs_user: &[u32] = &[];
        let mut vs_vertex: &[[u32; 4]] = &[];
        for sb in w.stages.get(&seg.stages) {
            let Some(mid) = sb.module.module_id else {
                return Err(Refusal::NoModule(sb.slot));
            };
            stage_ids[usize::from(sb.slot.min(3))] = mid;
            let m = modules.facts(mid).ok_or(Refusal::NoFacts(mid))?;
            loop_bound = loop_bound.max(m.loop_bound.unwrap_or(UNKNOWN_LOOP_BOUND));
            let view = StageView::of(seg, sb);
            // A trip count in the flattened SRT bounds the loop with the words bound here.
            let stage_budget = loop_budget_bound(&m);
            let stage_budget = match modules
                .loop_trip(mid)
                .and_then(|t| t.bound(view.flat_srt))
            {
                Some(b) if b < stage_budget && m.loop_bound != Some(0) => {
                    self.loop_budget_srt_bounded += 1;
                    b
                }
                _ => stage_budget,
            };
            budget_bound = budget_bound.max(stage_budget);
            local_size = local_size.max(m.local_size);
            if m.is_mesh() && w.state.and_then(|s| s.mesh_launch).is_none() {
                return Err(Refusal::NoMeshLaunch);
            }
            if m.uses_image_heap() {
                if !self.cfg.heap {
                    return Err(Refusal::ImageHeap);
                }
                uses_heap = true;
            }
            any_xor |= m.has_xor();
            task |= m.mesh_task;
            if sb.slot == 3 {
                rect = m.rect.clone();
            }
            if sb.slot == 3 || program == 0 {
                program = m.shader_hash;
            }
            if sb.slot == 0 {
                vs_facts = Some(Arc::clone(&m));
                vs_user = view.user_data;
                vs_vertex = view.vertex_resources;
            }
            let mut sd = bind::stage_descs_with(
                &view,
                &m,
                &mut self.arena,
                mem,
                thread_dims,
                self.storage_align,
            )
            .map_err(|e| Refusal::Bind(e.to_string()))?;
            if self.loop_report {
                // The stage's report binding (every layout has it: PipelineLayoutDesc::build).
                let group = psvi_pipeline::layout::Stage::from_raw(m.stage)
                    .map_or(0, psvi_pipeline::layout::Stage::binding_group);
                sd.descs.push(psvi_record::input::Desc {
                    binding: (psvi_pipeline::fuel::REPORT_BINDING_BASE + group) as u16,
                    element: 0,
                    kind: DescKind::Buffer {
                        res: LOOP_REPORT,
                        offset: 0,
                        range: psvi_pipeline::fuel::REPORT_BYTES,
                    },
                });
            }
            let smask = if compute {
                shader::COMPUTE
            } else if sb.slot == 3 {
                shader::FRAGMENT
            } else {
                shader::PRE_RASTER
            };
            for ir in &sd.images {
                // Sampled CPU-written textures: the persistent cache.
                let cached = self.cfg.texture_cache
                    && !ir.storage
                    && Textures::binding_surface(ir).is_some_and(|(a, w, h)| {
                        !trefs
                            .iter()
                            .any(|t| t.address == a && t.width == w && t.height == h)
                            && !self.textures.has_surface(a, w, h)
                            && !*self
                                .seeded
                                .entry((a, w, h))
                                .or_insert_with(|| seeds.has_texture(a, w, h))
                    });
                if cached {
                    if self.record_sampled_guest
                        && let Some(mut g) = super::tex::GuestSample::of(&ir.tsharp, ir.dword_count)
                            .map(|g| g.with_targets(&trefs))
                    {
                        g.cached = true;
                        self.sampled_guest.push(g);
                    }
                    self.cache_stats.lookups += 1;
                    let n = self.cache.images.len();
                    let v = self
                        .cache
                        .image(ir, &mut self.arena, mem, &[], &[], &super::NoSeeds)
                        .map_err(|e| Refusal::Texture(format!("slot {}: {e}", sb.slot)))?;
                    self.cache_stats.created += (self.cache.images.len() - n) as u64;
                    self.cache_touch(v);
                    let depth = self.cache.images[self.cache.views[v].image].aspect != aspect::COLOR;
                    if std::env::var_os("PSVI_RENDER_DESC_LOG").is_some() {
                        let tv = &self.cache.views[v];
                        eprintln!(
                            "[desc] op {} slot {} binding {} element {} kind {} numeric {} flags {:#x} cached T# {:08x?} -> view {:?} image {} {:?}",
                            op.tag,
                            sb.slot,
                            sd.descs[ir.desc].binding,
                            sd.descs[ir.desc].element,
                            ir.resource.binding_kind,
                            ir.resource.numeric_class,
                            ir.resource.flags,
                            ir.tsharp,
                            tv.format,
                            tv.image,
                            self.cache.images[tv.image].format
                        );
                    }
                    sd.descs[ir.desc].kind = DescKind::SampledImage {
                        view: CACHE_VIEW0 + v as u32,
                        layout: if depth {
                            ImageUseLayout::DepthReadOnly
                        } else {
                            ImageUseLayout::ShaderReadOnly
                        },
                    };
                    continue;
                }
                let v = self
                    .textures
                    .image(ir, &mut self.arena, mem, &trefs, &rendering, seeds)
                    .map_err(|e| Refusal::Texture(format!("slot {}: {e}", sb.slot)))?;
                let depth =
                    self.textures.images[self.textures.views[v].image].aspect != aspect::COLOR;
                if self.record_sampled_guest
                    && !ir.storage
                    && self.textures.images[self.textures.views[v].image].source == TexSource::Guest
                    && let Some(mut g) = super::tex::GuestSample::of(&ir.tsharp, ir.dword_count)
                        .map(|g| g.with_targets(&trefs))
                {
                    let img = self.textures.views[v].image;
                    g.psvi_written = self.textures.views.iter().any(|tv| tv.image == img && tv.storage);
                    self.sampled_guest.push(g);
                }
                // Diagnostic `PSVI_RENDER_DESC_LOG=1`: each direct image binding (op, binding,
                // the module's resource facts, the T#, the view and image it resolved to).
                if std::env::var_os("PSVI_RENDER_DESC_LOG").is_some() {
                    let tv = &self.textures.views[v];
                    let ti = &self.textures.images[tv.image];
                    eprintln!(
                        "[desc] op {} slot {} binding {} element {} kind {} numeric {} flags {:#x} storage {} T# {:08x?} -> view {:?} image {} {:?} aspect {} source {:?}",
                        op.tag,
                        sb.slot,
                        sd.descs[ir.desc].binding,
                        sd.descs[ir.desc].element,
                        ir.resource.binding_kind,
                        ir.resource.numeric_class,
                        ir.resource.flags,
                        ir.storage,
                        ir.tsharp,
                        tv.format,
                        tv.image,
                        ti.format,
                        ti.aspect,
                        ti.source
                    );
                }
                sd.descs[ir.desc].kind = if ir.storage {
                    DescKind::StorageImage { view: v as u32 }
                } else {
                    DescKind::SampledImage {
                        view: v as u32,
                        layout: if depth {
                            ImageUseLayout::DepthReadOnly
                        } else {
                            ImageUseLayout::ShaderReadOnly
                        },
                    }
                };
                views.push((v, smask));
            }
            for sr in &sd.samplers {
                let i = self.textures.sampler(sr, 15.99);
                sd.descs[sr.desc].kind = DescKind::Sampler { sampler: i as u32 };
            }
            if let Some((off, words)) = &sd.push {
                let off = *off as usize;
                if off + words.len() > 32 {
                    return Err(Refusal::Bind(format!(
                        "slot {}: push data {}+{} > 32 dwords",
                        sb.slot,
                        off,
                        words.len()
                    )));
                }
                push[off..off + words.len()].copy_from_slice(words);
                any_push = true;
            }
            page_table |= sd.page_table;
            addr_writes |= sd.page_table && m.has_address_writes;
            if let Some(i) = sd.thread_extent.filter(|_| compute) {
                extent_desc = Some(descs.len() + i);
            }
            extent_in_shader_data |= compute && m.reads_thread_extent_from_shader_data();
            descs.extend(sd.descs);
            buffers.extend(sd.buffers);
        }
        for t in &self.textures.target_storage {
            if let Some(s) = self.targets.get_mut(*t as usize) {
                s.storage = true;
            }
        }
        let (db_clear, planes, db_values, htile) = match op.scan {
            Op::Draw(_) => (
                op.regs.db.clear(),
                op.regs.db.planes(),
                op.regs.db.values(),
                op.regs.db.htile(),
            ),
            _ => (None, (0, 0), op.regs.db.values(), None),
        };
        let mut cdyn = match (op.scan, w.state.as_ref()) {
            (Op::Draw(_), Some(ds)) => Some(dynamic(seg, &ds.dynamic)),
            (Op::Draw(_), None) => return Err(Refusal::NoDrawState),
            _ => None,
        };
        if let Some(d) = &cdyn {
            if let Some(v) = d.object_id {
                push[PUSH_OBJECT_ID] = v;
                any_push = true;
            }
            let n = d.clip_planes.len().min(32 - PUSH_CLIP_PLANES);
            if n > 0 {
                push[PUSH_CLIP_PLANES..PUSH_CLIP_PLANES + n].copy_from_slice(&d.clip_planes[..n]);
                any_push = true;
            }
        }
        let mesh_launch = w.state.and_then(|s| s.mesh_launch);
        if mesh_launch.is_some() {
            any_push = true;
        }
        if !any_push {
            push.clear();
        }
        // An image bound as storage and sampled by the same op stays in GENERAL.
        let storage_images: Vec<usize> = views
            .iter()
            .filter(|(v, _)| self.textures.views[*v].storage)
            .map(|(v, _)| self.textures.views[*v].image)
            .collect();
        for d in descs.iter_mut() {
            if let DescKind::SampledImage { view, layout } = &mut d.kind
                && let Some(tv) = self.textures.views.get(*view as usize)
                && storage_images.contains(&tv.image)
            {
                *layout = ImageUseLayout::General;
            }
        }
        let mut p = Prep {
            cost: 0,
            tag: op.tag,
            pipeline: 0,
            descs,
            push,
            draw_args: None,
            dispatch: None,
            state: None,
            buffers,
            vertex: Vec::new(),
            index: None,
            views,
            compute,
            program,
            page_table,
            loop_report: self.loop_report,
            loops: loop_bound != 0,
            mesh: None,
            mesh_params: None,
            guard: None,
            task,
            writes_memory: addr_writes,
            db_clear,
            db_values,
            htile,
            xor: any_xor,
            fill: op.fill,
            planes,
            targets: tset,
            heap: uses_heap,
            modules: stage_ids,
            dcc: if compute {
                Vec::new()
            } else {
                op.regs
                    .dcc
                    .iter()
                    .enumerate()
                    .filter_map(|(s, d)| d.map(|(a, w)| (s as u8, a, w)))
                    .collect()
            },
        };
        // A thread-dimension dispatch launches the groups covering its threads (not one group
        // per thread): its cost below counts those groups.
        let mut groups_launched = false;
        match op.scan {
            Op::Draw(d) => {
                let ds = w.state.as_ref().ok_or(Refusal::NoDrawState)?;
                let key = psvi_pipeline::contract::key(seg, ds, stage_ids)
                    .map_err(|e| Refusal::Key(e.to_string()))?;
                let instances = d.instances.max(1);
                let dec = cdyn.take().unwrap_or_default();
                if let Some(ml) = mesh_launch {
                    self.mesh_draw(&mut p, d, &ml, op.regs.index_offset, instances, mem)?;
                } else {
                    if op.regs.prim_type == 19 {
                        return Err(Refusal::NotWired("legacy quad list (fan per quad)".into()));
                    }
                    let mut vertex_caps = Vec::new();
                    for vb in
                        bind::vertex_buffers(vs_vertex, &key.vertex_input, &mut self.arena, mem)
                            .map_err(|e| Refusal::Bind(e.to_string()))?
                    {
                        p.vertex.push(vb.arena_offset);
                        vertex_caps.push(vb.buffer.bytes);
                        p.buffers.push(vb.buffer);
                    }
                    let (vertex_offset, instance_offset) = rl::draw_offsets(
                        op.regs.index_offset,
                        !vs_vertex.is_empty(),
                        vs_facts.as_deref(),
                        vs_user,
                    );
                    p.draw_args = Some(self.direct_or_guarded(
                        &mut p,
                        d,
                        &key,
                        &vertex_caps,
                        instances,
                        vertex_offset,
                        instance_offset,
                        mem,
                    )?);
                }
                p.state = Some(dec);
                p.pipeline = pipelines.request(&PipelineDesc::Graphics {
                    rect: if key.is_rect_list() { rect } else { Vec::new() },
                    key: Box::new(key),
                });
                if p.guard.is_none()
                    && let Some(a) = &p.draw_args
                {
                    rl::check_draw(a)?;
                }
            }
            Op::Dispatch(d) => {
                p.dispatch = Some(match d.kind {
                    _ if thread_dims.is_some() && d.initiator & (1 << 5) != 0 => {
                        // Thread counts: the groups that cover them are launched and capped.
                        let groups = thread_groups(thread_dims.unwrap_or([0; 3]), op.regs.num_threads);
                        groups_launched = op.regs.num_threads != [0; 3];
                        if let Err(e) = rl::check_dispatch(&groups) {
                            return Err(self.dims_over_cap(op, d, e));
                        }
                        groups
                    }
                    DispatchKind::Direct { x, y, z } => {
                        rl::check_dispatch(&[x, y, z])?;
                        [x, y, z]
                    }
                    // Thread counts the GPU turns into the dispatch (no host wait): a module
                    // with the extent binding can only be fed this way.
                    DispatchKind::Indirect { .. } | DispatchKind::IndirectAddress { .. }
                        if d.initiator & (1 << 5) != 0
                            && (self.thread_dims_device || extent_desc.is_some()) =>
                    {
                        let a = match d.kind {
                            DispatchKind::Indirect { base, offset } => base.wrapping_add(u64::from(offset)),
                            DispatchKind::IndirectAddress { address } => address,
                            DispatchKind::Direct { .. } => 0,
                        };
                        p.guard = Some(self.thread_dims_on_device(
                            &mut p.descs,
                            extent_desc,
                            extent_in_shader_data,
                            a,
                            op.regs.num_threads,
                            stage_ids[0],
                            mem,
                        )?);
                        [0, 0, 0]
                    }
                    DispatchKind::Indirect { base, offset } => {
                        let a = base.wrapping_add(u64::from(offset));
                        p.guard = Some(rl::dispatch_guard(
                            &mut self.arena,
                            mem,
                            a,
                            &mut self.guard_slots,
                        )?);
                        [0, 0, 0]
                    }
                    DispatchKind::IndirectAddress { address } => {
                        p.guard = Some(rl::dispatch_guard(
                            &mut self.arena,
                            mem,
                            address,
                            &mut self.guard_slots,
                        )?);
                        [0, 0, 0]
                    }
                });
                p.pipeline = pipelines.request(&PipelineDesc::Compute {
                    module_id: stage_ids[0],
                });
            }
            _ => return Err(Refusal::NotShaderWork),
        }
        if let Some(g) = p.guard.as_mut() {
            g.tag = p.tag;
        }
        // Tighter caps of guarded indirect records (a GPU-produced record with garbage counts
        // under the global caps can still run for seconds: a ring timeout).
        if let (Some(cap), Some(g)) = (self.indirect_cap, p.guard.as_mut()) {
            use psvi_record::guard::GuardJob as J;
            match &mut g.job {
                J::Draw { max_count, max_total, .. } => {
                    *max_count = (*max_count).min(cap);
                    *max_total = (*max_total).min(cap);
                }
                J::Mesh { max_total, .. } | J::Dispatch { max_total, .. } | J::ThreadDims { max_total, .. } => {
                    *max_total = (*max_total).min(cap);
                }
            }
        }
        // The loop budget (compute): what the op's loops can cost at most. `budget_bound` is
        // one cap per invocation, not the facts' cap x loop count x call sites (see
        // `loop_budget_bound`); `loop_bound` still says whether the module has loops at all.
        if self.loop_budget != 0 && compute && budget_bound != 0 {
            let per_op = self.loop_budget / 2;
            // What one op may cost: half the budget when the host cannot split units, else
            // the ceiling (the unit ends right after an op over half the budget).
            let limit = match (self.loop_budget_hard, self.loop_ceiling) {
                (true, _) => per_op,
                (false, 0) => u64::MAX,
                (false, c) => c.max(per_op),
            };
            // Threads per group: the module's, or the largest a module may declare.
            let group = u64::from(if local_size == 0 { 1024 } else { local_size });
            let over = |what: String| {
                Refusal::Lower(format!(
                    "loop budget: {what} x {budget_bound} loop iterations per invocation is over {limit} per op ({LOOP_BUDGET_ENV}={}, {LOOP_CEILING_ENV}={}; module {:016x}, {group} threads per group)",
                    self.loop_budget, self.loop_ceiling, stage_ids[0]
                ))
            };
            if let Some(g) = p.guard.as_mut() {
                if let psvi_record::guard::GuardJob::Dispatch { max_total, .. }
                | psvi_record::guard::GuardJob::ThreadDims { max_total, .. } = &mut g.job
                {
                    let allow = limit / budget_bound.saturating_mul(group);
                    if allow == 0 {
                        self.loop_budget_refused += 1;
                        return Err(over(format!("one group of {group} threads")));
                    }
                    if u64::from(*max_total) > allow {
                        *max_total = allow as u32;
                        self.loop_budget_capped += 1;
                    }
                    p.cost = u64::from(*max_total)
                        .saturating_mul(group)
                        .saturating_mul(budget_bound);
                }
            } else if let Some(d) = p.dispatch {
                let n = d.iter().fold(1u64, |a, &x| a.saturating_mul(u64::from(x)));
                // Thread counts cover whole groups; group counts times the group's threads.
                let invocations = if thread_dims.is_some() && !groups_launched {
                    n.div_ceil(group).saturating_mul(group)
                } else {
                    n.saturating_mul(group)
                };
                p.cost = invocations.saturating_mul(budget_bound);
                if p.cost > limit {
                    self.loop_budget_refused += 1;
                    return Err(over(format!("{invocations} invocations")));
                }
            }
            if p.cost > per_op {
                // Over half the budget: rendered, and loop_budget_full ends the unit here.
                self.loop_budget_alone += 1;
            }
            if self.loop_budget_hard && self.pending_cost().saturating_add(p.cost) > self.loop_budget {
                self.loop_budget_refused += 1;
                return Err(Refusal::Lower(format!(
                    "loop budget: the open unit is full ({} + {} over {}; {LOOP_BUDGET_ENV}); the host does not split units",
                    self.pending_cost(),
                    p.cost,
                    self.loop_budget
                )));
            }
        }
        Ok(p)
    }

    #[allow(clippy::too_many_arguments)]
    fn direct_or_guarded(
        &mut self,
        p: &mut Prep,
        d: &psvi_ir::DrawRecord,
        key: &GraphicsPipelineKey,
        vertex_caps: &[u64],
        instances: u32,
        vertex_offset: i32,
        instance_offset: u32,
        mem: &dyn GuestRead,
    ) -> Result<DrawArgs, Refusal> {
        Ok(match d.kind {
            DrawKind::IndexAuto { vertex_count } => DrawArgs::Direct {
                vertex_count,
                instance_count: instances,
                first_vertex: vertex_offset as u32,
                first_instance: instance_offset,
            },
            DrawKind::Index {
                index_address,
                index_count,
                ..
            } => {
                let (off, size) = rl::indices(
                    &mut self.arena,
                    mem,
                    index_address,
                    index_count,
                    d.index_type,
                    &key.vertex_input,
                    vertex_caps,
                )?;
                p.index = Some(IndexBuffer {
                    res: ARENA,
                    offset: off,
                    index_size: size,
                });
                DrawArgs::Indexed {
                    index_count,
                    instance_count: instances,
                    first_index: 0,
                    vertex_offset,
                    first_instance: instance_offset,
                }
            }
            DrawKind::IndexOffset {
                index_offset,
                index_count,
                ..
            } => {
                let addr = d
                    .index_base
                    .wrapping_add(u64::from(index_offset) * u64::from(index_elem(d.index_type)));
                let (off, size) = rl::indices(
                    &mut self.arena,
                    mem,
                    addr,
                    index_count,
                    d.index_type,
                    &key.vertex_input,
                    vertex_caps,
                )?;
                p.index = Some(IndexBuffer {
                    res: ARENA,
                    offset: off,
                    index_size: size,
                });
                DrawArgs::Indexed {
                    index_count,
                    instance_count: instances,
                    first_index: 0,
                    vertex_offset,
                    first_instance: instance_offset,
                }
            }
            DrawKind::Indirect {
                base,
                data_offset,
                vertex_offset_reg: 0x280,
                instance_offset_reg: 0x280,
            } => {
                let a = base.wrapping_add(u64::from(data_offset));
                let (capacity, instance_capacity) =
                    rl::vertex_capacities(&key.vertex_input, vertex_caps);
                let g = rl::draw_guard(
                    &mut self.arena,
                    mem,
                    a,
                    false,
                    capacity,
                    instance_capacity,
                    &mut self.guard_slots,
                )?;
                let slot = g.slot;
                p.guard = Some(g);
                DrawArgs::Indirect {
                    res: GUARD,
                    offset: u64::from(slot) * SLOT_BYTES,
                    count: 1,
                    stride: 16,
                    indexed: false,
                }
            }
            DrawKind::IndexIndirect {
                base,
                data_offset,
                vertex_offset_reg: 0x280,
                instance_offset_reg: 0x280,
                index_offset_reg: None,
            } => {
                let a = base.wrapping_add(u64::from(data_offset));
                let count = d.index_buffer_size;
                let (ioff, isize) = rl::indices(
                    &mut self.arena,
                    mem,
                    d.index_base,
                    count,
                    d.index_type,
                    &key.vertex_input,
                    vertex_caps,
                )?;
                p.index = Some(IndexBuffer {
                    res: ARENA,
                    offset: ioff,
                    index_size: isize,
                });
                let (_, instance_capacity) = rl::vertex_capacities(&key.vertex_input, vertex_caps);
                let g = rl::draw_guard(
                    &mut self.arena,
                    mem,
                    a,
                    true,
                    count,
                    instance_capacity,
                    &mut self.guard_slots,
                )?;
                let slot = g.slot;
                p.guard = Some(g);
                DrawArgs::Indirect {
                    res: GUARD,
                    offset: u64::from(slot) * SLOT_BYTES,
                    count: 1,
                    stride: 20,
                    indexed: true,
                }
            }
            k => return Err(Refusal::NotWired(format!("draw kind {k:?}"))),
        })
    }

    fn mesh_draw(
        &mut self,
        p: &mut Prep,
        d: &psvi_ir::DrawRecord,
        ml: &psvi_ir::resolved::MeshLaunch,
        index_offset: u32,
        instances: u32,
        mem: &dyn GuestRead,
    ) -> Result<(), Refusal> {
        // Records of indirect-buffer modules (GPU parameter block) and of task-payload modules
        // (task stage) go through the guard: the GPU reads them, as in the reference.
        let task = p.task;
        let guarded = ml.indirect_buffer || task;
        if task
            && !matches!(
                d.kind,
                DrawKind::Indirect { .. } | DrawKind::IndexIndirect { .. }
            )
        {
            // The reference marks modules for the task stage only for indirect draws.
            return Err(Refusal::NotWired(format!(
                "task-payload mesh module with mesh draw kind {:?}",
                d.kind
            )));
        }
        let (count, index_addr, elem) = match d.kind {
            DrawKind::IndexAuto { vertex_count } => (vertex_count, None, 0u32),
            DrawKind::Index {
                index_address,
                index_count,
                ..
            } => (index_count, Some(index_address), index_elem(d.index_type)),
            DrawKind::IndexOffset {
                index_offset: io,
                index_count,
                ..
            } => {
                let e = index_elem(d.index_type);
                (
                    index_count,
                    Some(d.index_base.wrapping_add(u64::from(io) * u64::from(e))),
                    e,
                )
            }
            DrawKind::Indirect {
                base,
                data_offset,
                vertex_offset_reg: 0x280,
                instance_offset_reg: 0x280,
            } if guarded => {
                let a = base.wrapping_add(u64::from(data_offset));
                if self.mesh_dump {
                    eprintln!("{} modules {:x?}", mesh_dry_line(p.tag, mem, ml, a, false), p.modules);
                }
                let g = rl::mesh_guard(&mut self.arena, mem, ml, a, None, &mut self.guard_slots)?;
                p.draw_args = Some(guarded_mesh_args(task, g.slot));
                p.guard = Some(g);
                return Ok(());
            }
            DrawKind::IndexIndirect {
                base,
                data_offset,
                vertex_offset_reg: 0x280,
                instance_offset_reg: 0x280,
                index_offset_reg: None,
            } if guarded => {
                let a = base.wrapping_add(u64::from(data_offset));
                let e = index_elem(d.index_type);
                if self.mesh_dump {
                    eprintln!("{} modules {:x?}", mesh_dry_line(p.tag, mem, ml, a, true), p.modules);
                }
                let g = rl::mesh_guard(
                    &mut self.arena,
                    mem,
                    ml,
                    a,
                    Some((d.index_base, d.index_buffer_size, e)),
                    &mut self.guard_slots,
                )?;
                p.draw_args = Some(guarded_mesh_args(task, g.slot));
                p.guard = Some(g);
                return Ok(());
            }
            DrawKind::Indirect {
                base,
                data_offset,
                vertex_offset_reg: 0x280,
                instance_offset_reg: 0x280,
            } => {
                let a = base.wrapping_add(u64::from(data_offset));
                let written = self.preps.iter().any(|q| q.writes(a, 16));
                let rec = rl::mesh_indirect_record(mem, a, false, written)?;
                let params = MeshParams::from_record(ml, &rec, false, 0);
                self.mesh_from_params(p, ml, &params, None, 0);
                return Ok(());
            }
            DrawKind::IndexIndirect {
                base,
                data_offset,
                vertex_offset_reg: 0x280,
                instance_offset_reg: 0x280,
                index_offset_reg: None,
            } => {
                let a = base.wrapping_add(u64::from(data_offset));
                let e = index_elem(d.index_type);
                let written = self.preps.iter().any(|q| q.writes(a, 20));
                let rec = rl::mesh_indirect_record(mem, a, true, written)?;
                let limit = d.index_buffer_size;
                let params = MeshParams::from_record(ml, &rec, true, limit);
                let first = u64::from(rec[2].min(limit));
                let ia = d.index_base.wrapping_add(first * u64::from(e));
                let off = rl::mesh_indices(&mut self.arena, mem, ia, params.vertices, e)?;
                self.mesh_from_params(p, ml, &params, Some(off), e);
                return Ok(());
            }
            k => return Err(Refusal::NotWired(format!("mesh draw kind {k:?}"))),
        };
        if ml.fast_launch && index_addr.is_some() {
            return Err(Refusal::NotWired(
                "fast-launch mesh draw with indices (reference: not implemented)".into(),
            ));
        }
        if count > rl::MAX_VERTICES {
            return Err(Refusal::Lower(format!(
                "{count} mesh input vertices over the cap"
            )));
        }
        let groups = mesh::groups(ml, count);
        let mut mp = MeshPush {
            count,
            vertex_offset: index_offset,
            elem,
            index: None,
        };
        if let Some(a) = index_addr {
            mp.index = Some(rl::mesh_indices(&mut self.arena, mem, a, count, elem)?);
        }
        p.mesh = Some(mp);
        p.draw_args = Some(DrawArgs::Mesh {
            x: groups,
            y: instances,
            z: 1,
        });
        Ok(())
    }

    fn mesh_from_params(
        &mut self,
        p: &mut Prep,
        ml: &psvi_ir::resolved::MeshLaunch,
        params: &MeshParams,
        index: Option<u64>,
        elem: u32,
    ) {
        let (groups, inst) = params.launch;
        p.mesh = Some(MeshPush {
            count: params.vertices,
            vertex_offset: params.base,
            elem,
            index,
        });
        if ml.indirect_buffer {
            let (off, _) = self.arena.put_words(&params.block(elem));
            p.mesh_params = Some(off);
        }
        p.draw_args = Some(DrawArgs::Mesh {
            x: groups,
            y: inst,
            z: 1,
        });
    }

    /// Depth-block facts known ahead (a draw's HTile address and depth/stencil plane bases):
    /// lets a clear-like dispatch be recognised before the first draw that uses the HTile is
    /// lowered (the offline replay knows every op; live, the facts of earlier frames are kept).
    pub fn hint_depth_block(&mut self, regs: &DbRegs) {
        if let Some((h, _)) = regs.htile() {
            self.metas.insert(h);
        }
        let (z, s) = regs.planes();
        if z != 0 {
            self.planes.insert((z, aspect::DEPTH));
        }
        if s != 0 {
            self.planes.insert((s, aspect::STENCIL));
        }
    }

    /// Queues a readback of target `target`'s `aspect` at the end of the open unit; the device
    /// half returns the bytes after the unit completed.
    pub fn readback(&mut self, target: u32, aspect: u8) {
        self.readback_layer(target, aspect, 0);
    }

    /// [`Self::readback`] of array layer `layer` (the device report names the layer).
    pub fn readback_layer(&mut self, target: u32, aspect: u8, layer: u32) {
        self.readbacks.push((target, aspect, layer));
    }

    /// The target-table index of a guest target, if the renderer has one.
    pub fn find_target(
        &self,
        address: u64,
        width: u32,
        height: u32,
        color_format: Option<vk::Format>,
    ) -> Option<u32> {
        self.targets
            .iter()
            .position(|t| {
                t.alive
                    && t.address == address
                    && t.width == width
                    && t.height == height
                    && match color_format {
                        Some(f) => t.aspects == aspect::COLOR && t.format == f,
                        None => t.aspects != aspect::COLOR,
                    }
            })
            .map(|i| i as u32)
    }

    /// [`Self::find_target`] for array layer `layer` of the guest target at `address`: the
    /// array's target when its image holds that layer.
    pub fn find_target_layer(
        &self,
        address: u64,
        width: u32,
        height: u32,
        color_format: Option<vk::Format>,
        layer: u32,
    ) -> Option<u32> {
        self.find_target(address, width, height, color_format)
            .filter(|&i| self.targets.get(i as usize).is_some_and(|t| layer < t.layers))
    }

    /// Builds the open unit's plan input and record input (and what the device must create),
    /// and clears it.
    pub fn build_unit(&mut self, seeds: &dyn Seeds, out: &mut Unit) {
        self.build_unit_with(seeds, out, None);
    }

    /// [`Self::build_unit`] with the device arena: DCC colour clears at target binding (an
    /// earlier unit wrote the target's DCC run and it holds one key naming a clear: the target
    /// is cleared and the keys expanded, textureCache.cpp MaterializeColorClear).
    #[allow(clippy::too_many_lines)]
    pub fn build_unit_with(
        &mut self,
        seeds: &dyn Seeds,
        out: &mut Unit,
        mut arena_access: Option<&mut dyn ArenaAccess>,
    ) {
        out.pi = PlanInput::default();
        out.ri = RecordInput::default();
        out.needs = UnitNeeds::default();
        out.ops = 0;
        out.htile_clears = 0;
        out.fills_applied = 0;
        self.stats.units += 1;
        let (pi, ri, needs) = (&mut out.pi, &mut out.ri, &mut out.needs);
        let push_op =
            |pi: &mut PlanInput, ri: &mut RecordInput, k: OpKind, a: &[Access], r: RecOp| {
                pi.push(k, 0, None, a);
                ri.ops.push(r);
            };
        // Previous frame's textures.
        for id in std::mem::take(&mut self.stale_images) {
            push_op(pi, ri, OpKind::Retire { res: id }, &[], RecOp::None);
            needs.retired_images.push(id);
        }
        // Texture-cache images invalidated while the previous unit was open (that unit ran;
        // this one's ops were prepared after the invalidation, so none binds them). The ones
        // invalidated while this unit was open wait for the next unit. Cache images are bound
        // as views outside the plan (read-only layouts), so no plan op retires them.
        let ready = std::mem::replace(
            &mut self.cache_retire_ready,
            std::mem::take(&mut self.cache_retire_open),
        );
        for i in ready.images {
            if self.cache.release(i) {
                needs.cache_retired_images.push(i);
                self.cache_stats.retired += 1;
            }
        }
        needs.cache_retired_views = ready.views;
        // Heap textures evicted while the previous unit was open, the same way.
        if let Some(h) = self.heap.as_mut() {
            let ready = std::mem::replace(&mut self.heap_retire_ready, std::mem::take(&mut h.retire_open));
            for i in ready.images {
                if h.tex.release(i) {
                    needs.heap_retired_images.push(i);
                }
            }
            needs.heap_retired_views = ready.views;
        }
        // Over the budget: least recently bound images go (two units late, as above).
        self.evict_cache();
        // Targets unused for too long (slots stay; their ids are freed for later targets).
        // A target still sampled by this frame's textures or the image heap stays alive.
        let frame = self.frame.unwrap_or(0);
        for t in &self.textures.images {
            if let TexSource::Target(ti) | TexSource::TargetCopy(ti) = t.source
                && let Some(slot) = self.targets.get_mut(ti as usize)
                && slot.alive
            {
                slot.last_frame = frame;
            }
        }
        if let Some(h) = &self.heap {
            for (ti, _) in h.target_images() {
                if let Some(slot) = self.targets.get_mut(ti as usize)
                    && slot.alive
                {
                    slot.last_frame = frame;
                }
            }
        }
        let max_age = self.cfg.target_max_age;
        for t in self.targets.iter_mut() {
            if t.alive && t.defined && frame.saturating_sub(t.last_frame) > max_age {
                push_op(pi, ri, OpKind::Retire { res: t.id }, &[], RecOp::None);
                self.free_target_ids.push(t.id);
                t.alive = false;
                t.defined = false;
                self.stats.targets_retired += 1;
            }
        }

        // Arena: depth textures moved to their colour equivalent (sampled descs written before).
        for p in self.preps.iter_mut() {
            for d in p.descs.iter_mut() {
                if let DescKind::SampledImage { view, layout } = &mut d.kind
                    && *layout == ImageUseLayout::DepthReadOnly
                    && let Some(tv) = self.textures.views.get(*view as usize)
                    && self.textures.images[tv.image].aspect == aspect::COLOR
                {
                    let also_storage = p.views.iter().any(|(w, _)| {
                        self.textures.views[*w].storage && self.textures.views[*w].image == tv.image
                    });
                    *layout = if also_storage {
                        ImageUseLayout::General
                    } else {
                        ImageUseLayout::ShaderReadOnly
                    };
                }
            }
        }

        // New targets: define + start contents (seed) or a zero clear.
        let mut staging = 0u32;
        for (ti, t) in self.targets.iter_mut().enumerate() {
            if t.defined || !t.alive {
                continue;
            }
            t.defined = true;
            needs.new_targets.push(ti as u32);
            push_op(
                pi,
                ri,
                OpKind::Define {
                    res: t.id,
                    layout: Layout::Undefined,
                    init: false,
                },
                &[],
                RecOp::None,
            );
            let aspects: Vec<u8> = [aspect::COLOR, aspect::DEPTH, aspect::STENCIL]
                .into_iter()
                .filter(|a| t.aspects & a != 0)
                .collect();
            // Each layer of an array starts from its own contents.
            for (a, layer) in aspects
                .iter()
                .flat_map(|&a| (0..t.layers).map(move |l| (a, l)))
            {
                let range = ImageRange {
                    aspects: a,
                    mip_base: 0,
                    mip_count: 1,
                    layer_base: layer as u16,
                    layer_count: 1,
                };
                let start = if layer == 0 {
                    seeds.target_start(t.address, t.width, t.height, a)
                } else {
                    seeds.target_layer_start(t.address, layer, t.width, t.height, a)
                };
                match start {
                    Some(bytes) => {
                        let sid = STAGING_ID0 + staging;
                        staging += 1;
                        let size = bytes.len() as u64;
                        needs.target_starts.push((sid, ti as u32, a, bytes));
                        push_op(
                            pi,
                            ri,
                            OpKind::Copy,
                            &[
                                Access {
                                    res: sid,
                                    range: Range::Buffer {
                                        offset: 0,
                                        len: size,
                                    },
                                    kind: AccessKind::Read,
                                    usage: Usage::TransferSrc,
                                    shader: 0,
                                    flags: access_flags::CPU_ONLY,
                                },
                                Access {
                                    res: t.id,
                                    range: Range::Image(range),
                                    kind: AccessKind::Write,
                                    usage: Usage::TransferDst,
                                    shader: 0,
                                    flags: 0,
                                },
                            ],
                            RecOp::Copy(Copy {
                                src: sid,
                                dst: t.id,
                                region: CopyRegion::BufferToImage {
                                    buffer_offset: 0,
                                    row_length: 0,
                                    aspect: a,
                                    mip: 0,
                                    layer: layer as u16,
                                    layers: 1,
                                    offset: [0; 3],
                                    extent: [t.width, t.height, 1],
                                },
                            }),
                        );
                    }
                    None => {
                        let value = if a == aspect::COLOR {
                            ClearValue::ColorU32([0; 4])
                        } else {
                            ClearValue::DepthStencil {
                                depth: 0.0,
                                stencil: 0,
                            }
                        };
                        push_op(
                            pi,
                            ri,
                            OpKind::Clear { value: 0 },
                            &[Access {
                                res: t.id,
                                range: Range::Image(range),
                                kind: AccessKind::Write,
                                usage: Usage::TransferDst,
                                shader: 0,
                                flags: 0,
                            }],
                            RecOp::Clear(Clear {
                                res: t.id,
                                value,
                                aspects: a,
                                mip_base: 0,
                                mip_count: 1,
                                layer_base: layer as u16,
                                layer_count: 1,
                                offset: 0,
                                size: 0,
                            }),
                        );
                    }
                }
            }
        }
        // Seed textures of the frame table (`Textures::stage_seeds`): unit-local staging buffers
        // (as target start contents), the arena's frame region only when the unit's staging ids
        // run short (a margin stays for the target contents emitted below).
        let mut staged: HashMap<usize, Vec<(Region, u32)>> = HashMap::new();
        for i in self.images_made..self.textures.images.len() {
            let t = &mut self.textures.images[i];
            if !matches!(t.deferred, Some(Deferred::Bytes(_))) {
                continue;
            }
            let Some(Deferred::Bytes(blobs)) = t.deferred.take() else {
                continue;
            };
            let mut via = Vec::new();
            let mut regions = Vec::with_capacity(blobs.len());
            for (mut r, bytes) in blobs {
                if STAGING_ID0 + staging + 256 < READBACK_ID0 {
                    let sid = STAGING_ID0 + staging;
                    staging += 1;
                    needs.target_starts.push((sid, u32::MAX, t.aspect, bytes));
                    via.push((r, sid));
                } else {
                    r.arena_offset = self.arena.put(&bytes).0;
                    regions.push(r);
                }
            }
            t.regions = regions;
            if !via.is_empty() {
                staged.insert(i, via);
            }
        }
        let target_id = |targets: &[TargetSlot], i: u32| targets.get(i as usize).map(|t| t.id);
        let arena_size = self.arena.whole_len();
        let cpu_region = self.arena.cpu_region();

        // New textures of this unit: define, clear (null) or upload from the arena.
        needs.new_images = self.images_made..self.textures.images.len();
        needs.new_views = self.views_made..self.textures.views.len();
        needs.new_samplers = self.samplers_made..self.textures.samplers.len();
        for i in needs.new_images.clone() {
            let t = &self.textures.images[i];
            if matches!(t.source, TexSource::Target(_)) {
                continue;
            }
            if let TexSource::Heap(slot) = t.source {
                // A shared heap texture: uploaded by the heap (read-only layout, contents
                // valid), defined once and tracked across frames like a target.
                if let Some(h) = self.heap.as_mut()
                    && let Some(d) = h.shared_defined.get_mut(slot as usize)
                    && !*d
                {
                    *d = true;
                    push_op(
                        pi,
                        ri,
                        OpKind::Define {
                            res: HEAP_SHARED_ID0 + slot,
                            layout: Layout::ShaderReadOnly,
                            init: true,
                        },
                        &[],
                        RecOp::None,
                    );
                }
                continue;
            }
            let id = TEX_IMG0 + i as u32;
            push_op(
                pi,
                ri,
                OpKind::Define {
                    res: id,
                    layout: Layout::Undefined,
                    init: false,
                },
                &[],
                RecOp::None,
            );
            if t.source == TexSource::Null {
                let range = ImageRange {
                    aspects: t.aspect,
                    mip_base: 0,
                    mip_count: 1,
                    layer_base: 0,
                    layer_count: 1,
                };
                let value = if t.aspect == aspect::COLOR {
                    ClearValue::ColorU32([0; 4])
                } else {
                    ClearValue::DepthStencil {
                        depth: 0.0,
                        stencil: 0,
                    }
                };
                push_op(
                    pi,
                    ri,
                    OpKind::Clear { value: 0 },
                    &[Access {
                        res: id,
                        range: Range::Image(range),
                        kind: AccessKind::Write,
                        usage: Usage::TransferDst,
                        shader: 0,
                        flags: 0,
                    }],
                    RecOp::Clear(Clear {
                        res: id,
                        value,
                        aspects: t.aspect,
                        mip_base: 0,
                        mip_count: 1,
                        layer_base: 0,
                        layer_count: 1,
                        offset: 0,
                        size: 0,
                    }),
                );
            }
            for &(r, sid) in staged.get(&i).map_or(&[][..], |v| &v[..]) {
                let range = ImageRange {
                    aspects: t.aspect,
                    mip_base: r.mip as u8,
                    mip_count: 1,
                    layer_base: r.layer as u16,
                    layer_count: r.layers as u16,
                };
                let len = needs
                    .target_starts
                    .iter()
                    .find(|s| s.0 == sid)
                    .map_or(0, |s| s.3.len() as u64);
                push_op(
                    pi,
                    ri,
                    OpKind::Copy,
                    &[
                        Access {
                            res: sid,
                            range: Range::Buffer { offset: 0, len },
                            kind: AccessKind::Read,
                            usage: Usage::TransferSrc,
                            shader: 0,
                            flags: access_flags::CPU_ONLY,
                        },
                        Access {
                            res: id,
                            range: Range::Image(range),
                            kind: AccessKind::Write,
                            usage: Usage::TransferDst,
                            shader: 0,
                            flags: 0,
                        },
                    ],
                    RecOp::Copy(Copy {
                        src: sid,
                        dst: id,
                        region: CopyRegion::BufferToImage {
                            buffer_offset: 0,
                            row_length: 0,
                            aspect: t.aspect,
                            mip: r.mip as u8,
                            layer: r.layer as u16,
                            layers: r.layers as u16,
                            offset: [0; 3],
                            extent: r.extent,
                        },
                    }),
                );
            }
            for r in &t.regions {
                let range = ImageRange {
                    aspects: t.aspect,
                    mip_base: r.mip as u8,
                    mip_count: 1,
                    layer_base: r.layer as u16,
                    layer_count: r.layers as u16,
                };
                push_op(
                    pi,
                    ri,
                    OpKind::Copy,
                    &[
                        Access {
                            res: ARENA,
                            range: Range::Buffer {
                                offset: 0,
                                len: arena_size,
                            },
                            kind: AccessKind::Read,
                            usage: Usage::TransferSrc,
                            shader: 0,
                            flags: access_flags::CPU_ONLY,
                        },
                        Access {
                            res: id,
                            range: Range::Image(range),
                            kind: AccessKind::Write,
                            usage: Usage::TransferDst,
                            shader: 0,
                            flags: 0,
                        },
                    ],
                    RecOp::Copy(Copy {
                        src: ARENA,
                        dst: id,
                        region: CopyRegion::BufferToImage {
                            buffer_offset: r.arena_offset,
                            row_length: 0,
                            aspect: t.aspect,
                            mip: r.mip as u8,
                            layer: r.layer as u16,
                            layers: r.layers as u16,
                            offset: [0; 3],
                            extent: r.extent,
                        },
                    }),
                );
            }
        }
        self.images_made = self.textures.images.len();
        // What the device half creates now: storage usage where a view of the frame stores.
        let tx = &mut self.textures;
        let storage: Vec<bool> = (tx.frozen_storage.len()..tx.images.len())
            .map(|i| tx.views.iter().any(|v| v.image == i && v.storage))
            .collect();
        tx.frozen_storage.extend(storage);
        tx.frozen = tx.images.len();
        self.views_made = self.textures.views.len();
        self.samplers_made = self.textures.samplers.len();
        self.stats.textures += needs.new_images.len() as u64;
        let tex_res = |targets: &[TargetSlot], textures: &Textures, img: usize| match textures
            .images[img]
            .source
        {
            TexSource::Target(ti) => target_id(targets, ti).unwrap_or(0),
            TexSource::Heap(slot) => HEAP_SHARED_ID0 + slot,
            _ => TEX_IMG0 + img as u32,
        };

        // Target sets of the unit.
        let mut sets: Vec<TargetSetRef> = Vec::new();
        for p in &self.preps {
            if !p.compute && !sets.contains(&p.targets) {
                sets.push(p.targets);
            }
        }
        for s in &sets {
            let mut t = TargetSet::default();
            for (slot, c) in s.color.iter().enumerate() {
                if let Some(i) = c
                    && let Some(id) = target_id(&self.targets, *i)
                {
                    t.color[slot] = Some(Attachment {
                        res: id,
                        range: ImageRange {
                            aspects: aspect::COLOR,
                            mip_base: 0,
                            mip_count: 1,
                            layer_base: s.color_layer[slot],
                            layer_count: 1,
                        },
                        resolve: None,
                    });
                }
            }
            if let Some(i) = s.depth
                && let Some(ts) = self.targets.get(i as usize)
            {
                t.depth = Some(Attachment {
                    res: ts.id,
                    range: ImageRange {
                        aspects: ts.aspects,
                        mip_base: 0,
                        mip_count: 1,
                        layer_base: s.depth_layer,
                        layer_count: 1,
                    },
                    resolve: None,
                });
            }
            pi.targets.push(t);
        }

        // HTile / plane facts of the unit's draws (and earlier ones).
        for p in self.preps.iter().filter(|p| !p.compute) {
            if let Some((h, _)) = p.htile {
                self.metas.insert(h);
            }
            for x in [(p.planes.0, aspect::DEPTH), (p.planes.1, aspect::STENCIL)] {
                if x.0 != 0 {
                    self.planes.insert(x);
                }
            }
        }

        // Indirect guard: hoisted in front of the unit when no op of the unit writes a source.
        let guarded: Vec<u32> = self
            .preps
            .iter()
            .filter_map(|p| p.guard.map(|g| g.slot))
            .collect();
        let hoist = !guarded.is_empty()
            && !self.preps.iter().any(|w| {
                self.preps
                    .iter()
                    .filter_map(|p| p.guard.as_ref())
                    .any(|g| w.writes(g.source.0, g.source.1))
            });
        let n_slots = self.guard_slots.max(1);
        let guard_bytes = u64::from(n_slots) * SLOT_BYTES;
        let jobs_bytes = u64::from(n_slots) * psvi_record::guard::JOB_WORDS as u64 * 4;
        needs.guard = self.preps.iter().filter_map(|p| p.guard).collect();
        // Records an op of this unit writes (their guest words are not what the guard reads).
        needs.guard_written = needs
            .guard
            .iter()
            .map(|g| self.preps.iter().any(|w| w.writes(g.source.0, g.source.1)))
            .collect();
        // The source binding covers only the unit's records (a whole-arena binding of 2 GiB
        // or more breaks the guard's bounds check on NVIDIA: guard::MAX_SOURCE_BINDING).
        let jobs: Vec<psvi_record::guard::GuardJob> = needs.guard.iter().map(|g| g.job).collect();
        let (src_off, src_len) = if jobs.is_empty() {
            (0, arena_size.min(psvi_record::guard::MAX_SOURCE_BINDING))
        } else {
            // Records spanning 2 GiB or more (not seen): the window from the lowest record;
            // records past it are launched zeroed and counted out of range by the guard.
            psvi_record::guard::source_window(&jobs, self.storage_align).unwrap_or_else(|| {
                let lo = jobs.iter().map(|j| u64::from(j.source_word()) * 4).min().unwrap_or(0);
                let base = lo - lo % self.storage_align.max(4);
                (base, psvi_record::guard::MAX_SOURCE_BINDING.min(arena_size - base))
            })
        };
        needs.guard_source_word = (src_off / 4) as u32;
        let guard_op = |pi: &mut PlanInput, ri: &mut RecordInput, first: u32, count: u32| {
            let dstart = ri.descs.len() as u32;
            for (binding, res_id, offset, range) in [
                (psvi_record::guard::BINDING_SOURCE, ARENA, src_off, src_len),
                (psvi_record::guard::BINDING_JOBS, GUARD_JOBS, 0, jobs_bytes),
                (psvi_record::guard::BINDING_SLOTS, GUARD, 0, guard_bytes),
            ] {
                ri.descs.push(psvi_record::input::Desc {
                    binding,
                    element: 0,
                    kind: DescKind::Buffer {
                        res: res_id,
                        offset,
                        range,
                    },
                });
            }
            let pstart = ri.push.len() as u32;
            ri.push.extend_from_slice(&[first, count]);
            let acc = [
                Access {
                    res: ARENA,
                    range: Range::Buffer {
                        offset: 0,
                        len: arena_size,
                    },
                    kind: AccessKind::Read,
                    usage: Usage::Storage,
                    shader: shader::COMPUTE,
                    flags: 0,
                },
                Access {
                    res: GUARD_JOBS,
                    range: Range::Buffer {
                        offset: 0,
                        len: jobs_bytes,
                    },
                    kind: AccessKind::Read,
                    usage: Usage::Storage,
                    shader: shader::COMPUTE,
                    flags: access_flags::CPU_ONLY,
                },
                Access {
                    res: GUARD,
                    range: Range::Buffer {
                        offset: u64::from(first) * SLOT_BYTES,
                        len: u64::from(count) * SLOT_BYTES,
                    },
                    kind: AccessKind::ReadWrite,
                    usage: Usage::Storage,
                    shader: shader::COMPUTE,
                    flags: 0,
                },
            ];
            pi.push(OpKind::Dispatch { indirect: false }, 0, None, &acc);
            ri.ops.push(RecOp::Dispatch(Dispatch {
                pipeline: GUARD_PIPELINE_SLOT,
                descs: Span {
                    start: dstart,
                    len: 3,
                },
                push: Span {
                    start: pstart,
                    len: 2,
                },
                push_offset: 0,
                args: DispatchArgs::Direct {
                    x: psvi_record::guard::IndirectGuard::groups(count),
                    y: 1,
                    z: 1,
                },
                program: 0,
            }));
        };
        if hoist {
            let lo = guarded.iter().copied().min().unwrap_or(0);
            let hi = guarded.iter().copied().max().unwrap_or(0);
            guard_op(pi, ri, lo, hi - lo + 1);
        }

        // Pipeline slots of the unit: slot 0 is the guard; the host keys follow.
        let mut slots: Vec<u64> = vec![GUARD_KEY];
        let pt_any = self.preps.iter().any(|p| p.page_table);
        needs.page_table = pt_any;
        needs.loop_report = self.preps.iter().any(|p| p.loop_report);
        let preps = std::mem::take(&mut self.preps);
        let contents = std::mem::take(&mut self.contents);
        let mut next_content = 0usize;
        let arena_copies = std::mem::take(&mut self.arena_copies);
        let mut next_copy = 0usize;
        let emit_copy = |pi: &mut PlanInput, ri: &mut RecordInput, c: &psvi_record::upload::ArenaCopy| {
            push_op(
                pi,
                ri,
                OpKind::Copy,
                &[
                    Access {
                        res: ARENA,
                        range: Range::Buffer {
                            offset: c.src,
                            len: c.len,
                        },
                        kind: AccessKind::Read,
                        usage: Usage::TransferSrc,
                        shader: 0,
                        flags: 0,
                    },
                    Access {
                        res: ARENA,
                        range: Range::Buffer {
                            offset: c.dst,
                            len: c.len,
                        },
                        kind: AccessKind::Write,
                        usage: Usage::TransferDst,
                        shader: 0,
                        flags: 0,
                    },
                ],
                RecOp::Copy(Copy {
                    src: ARENA,
                    dst: ARENA,
                    region: CopyRegion::Buffer {
                        src_offset: c.src,
                        dst_offset: c.dst,
                        size: c.len,
                    },
                }),
            );
        };
        let emit_content = |pi: &mut PlanInput,
                            ri: &mut RecordInput,
                            needs: &mut UnitNeeds,
                            staging: &mut u32,
                            targets: &[TargetSlot],
                            (_, ti, a, layer, bytes): &(usize, u32, u8, u32, Vec<u8>)| {
            let Some(t) = targets.get(*ti as usize).filter(|t| *layer < t.layers.max(1)) else {
                return;
            };
            let sid = STAGING_ID0 + *staging;
            *staging += 1;
            let size = bytes.len() as u64;
            needs.target_starts.push((sid, *ti, *a, bytes.clone()));
            pi.push(
                OpKind::Copy,
                0,
                None,
                &[
                    Access {
                        res: sid,
                        range: Range::Buffer {
                            offset: 0,
                            len: size,
                        },
                        kind: AccessKind::Read,
                        usage: Usage::TransferSrc,
                        shader: 0,
                        flags: access_flags::CPU_ONLY,
                    },
                    Access {
                        res: t.id,
                        range: Range::Image(ImageRange {
                            aspects: *a,
                            mip_base: 0,
                            mip_count: 1,
                            layer_base: *layer as u16,
                            layer_count: 1,
                        }),
                        kind: AccessKind::Write,
                        usage: Usage::TransferDst,
                        shader: 0,
                        flags: 0,
                    },
                ],
            );
            ri.ops.push(RecOp::Copy(Copy {
                src: sid,
                dst: t.id,
                region: CopyRegion::BufferToImage {
                    buffer_offset: 0,
                    row_length: 0,
                    aspect: *a,
                    mip: 0,
                    layer: *layer as u16,
                    layers: 1,
                    offset: [0; 3],
                    extent: [t.width, t.height, 1],
                },
            }));
        };
        // Render targets the image heap shows: every heap op reads them.
        let heap_targets: Vec<(u32, u8, u32, u16)> = self
            .heap
            .as_ref()
            .map(|h| h.target_images())
            .unwrap_or_default()
            .into_iter()
            .filter_map(|(ti, a)| {
                let t = self.targets.get(ti as usize)?;
                Some((t.id, a, ti, t.layers.max(1) as u16))
            })
            .collect();
        // Shared heap textures with a plan resource: (slot, mips, layers).
        let heap_shared: Vec<(u32, u8, u16)> = self
            .heap
            .as_ref()
            .map(|h| {
                h.shared
                    .iter()
                    .enumerate()
                    .filter(|(k, _)| h.shared_defined.get(*k).copied().unwrap_or(false))
                    .map(|(k, &ii)| {
                        let t = &h.tex.images[ii];
                        (k as u32, t.levels.min(255) as u8, t.layers.min(u32::from(u16::MAX)) as u16)
                    })
                    .collect()
            })
            .unwrap_or_default();
        for (pidx, p) in preps.iter().enumerate() {
            while next_copy < arena_copies.len() && arena_copies[next_copy].0 <= pidx {
                emit_copy(pi, ri, &arena_copies[next_copy].1);
                next_copy += 1;
            }
            while next_content < contents.len() && contents[next_content].0 <= pidx {
                emit_content(pi, ri, needs, &mut staging, &self.targets, &contents[next_content]);
                next_content += 1;
            }
            // Render targets whose guest memory a buffer write changed since the image last saw
            // it: reloaded from the arena before this use (the reference's texture cache reads
            // the image from the GPU-written memory again). A write of this unit has not run
            // yet: not readable here, counted.
            {
                let unit_no = self.stats.units;
                let mut used: Vec<u32> = p.targets.color.iter().flatten().copied().chain(p.targets.depth).collect();
                for &(v, _) in &p.views {
                    if let Some(tv) = self.textures.views.get(v)
                        && let Some(&TexSource::Target(ti)) = self.textures.images.get(tv.image).map(|i| &i.source)
                    {
                        used.push(ti);
                    }
                }
                used.sort_unstable();
                used.dedup();
                if !self.target_reload {
                    used.clear();
                }
                for ti in used {
                    let Some(t) = self.targets.get(ti as usize).filter(|t| t.alive) else {
                        continue;
                    };
                    let layout = target_guest_layout(t);
                    let size = layout.as_ref().map_or(1, |(l, _)| l.total_size.max(1));
                    let layers = if t.layer_stride > 0 { t.layers.max(1) } else { 1 };
                    let n = self.target_writes.len();
                    let (trigger, kept) = refresh_write(&self.target_writes, t, size, layers);
                    self.targets[ti as usize].synced = n;
                    if trigger.is_some() {
                        self.targets[ti as usize].gpu_written = false;
                    }
                    let log = std::env::var_os("PSVI_TARGET_RELOAD_LOG").is_some();
                    let t = &self.targets[ti as usize];
                    if log && let Some(k) = kept.filter(|&k| trigger.is_none_or(|w| w < k)) {
                        let w = self.target_writes[k];
                        eprintln!(
                            "[reload] op {} target {:#x} {}x{} {:?} layers {} by op {} write {:#x}..{:#x} unit {} (now {}): kept (a write inside the GPU-written image)",
                            p.tag, t.address, t.width, t.height, t.format, t.layers,
                            self.target_write_tags.get(k).copied().unwrap_or(0), w.0, w.1, w.2, unit_no
                        );
                    }
                    let Some(wi) = trigger else {
                        continue;
                    };
                    let wtag = self.target_write_tags.get(wi).copied().unwrap_or(0);
                    let w = self.target_writes[wi];
                    // The whole image takes guest memory: every layer (the reference uploads the
                    // image's whole range, textureCache.cpp InitializeImage).
                    let mut reloaded = Vec::new();
                    if w.2 != unit_no
                        && let Some((l, a)) = layout.as_ref()
                    {
                        for layer in 0..layers {
                            let off = u64::from(layer) * t.layer_stride;
                            let Some(lin) = (|| {
                                let at = reload_offset(&self.arena, (t.address + off, t.canon + off), size, w)?;
                                let tiled = arena_access.as_deref_mut()?.read(at, size)?;
                                let mut lin = vec![0u8; usize::try_from(l.linear().size).ok()?];
                                psvi_detile::Detiler::detile(&psvi_detile::CpuDetiler::default(), l, &tiled, &mut lin)
                                    .ok()?;
                                Some(lin)
                            })() else {
                                continue;
                            };
                            reloaded.push((layer, *a, lin));
                        }
                    }
                    if log {
                        let head: Vec<u8> = reloaded.first().map(|(_, _, l)| l.iter().take(8).copied().collect()).unwrap_or_default();
                        let uniform = reloaded.first().is_some_and(|(_, _, l)| l.chunks_exact(4).all(|c| c == &l[..4]));
                        eprintln!(
                            "[reload] op {} target {:#x} {}x{} {:?} layers {} by op {} write {:#x}..{:#x} unit {} (now {}): {} head {:02x?} uniform {} db_clear {:?} fill_pending {}",
                            p.tag, t.address, t.width, t.height, t.format, t.layers, wtag, w.0, w.1, w.2, unit_no,
                            if reloaded.is_empty() {
                                "skipped".to_string()
                            } else {
                                format!("reloaded {} of {layers} layers", reloaded.len())
                            },
                            head,
                            uniform,
                            p.db_clear,
                            self.fill_pending.contains_key(&(p.planes.0, aspect::DEPTH))
                        );
                    }
                    if reloaded.is_empty() {
                        self.target_reload_skipped += 1;
                    }
                    for (layer, a, lin) in reloaded {
                        emit_content(pi, ri, needs, &mut staging, &self.targets, &(pidx, ti, a, layer, lin));
                        self.target_reloads += 1;
                    }
                }
                // The images this op writes are GPU-written from now on.
                if !p.compute {
                    for ti in p.targets.color.iter().flatten().copied().chain(p.targets.depth) {
                        if let Some(t) = self.targets.get_mut(ti as usize) {
                            t.gpu_written = true;
                        }
                    }
                }
                for &(v, _) in &p.views {
                    if let Some(tv) = self.textures.views.get(v).filter(|tv| tv.storage)
                        && let Some(&TexSource::Target(ti)) = self.textures.images.get(tv.image).map(|i| &i.source)
                        && let Some(t) = self.targets.get_mut(ti as usize)
                    {
                        t.gpu_written = true;
                    }
                }
                for b in p.buffers.iter().filter(|b| b.written) {
                    self.target_writes.push((b.guest, b.guest + b.bytes, unit_no));
                    self.target_write_tags.push(p.tag);
                }
            }
            if let Some(g) = &p.guard
                && !hoist
            {
                guard_op(pi, ri, g.slot, 1);
            }
            let unit_no = self.stats.units;
            for b in p.buffers.iter().filter(|b| b.written) {
                let e = self.written.entry(b.guest).or_insert((unit_no, 0));
                *e = (unit_no, e.1.max(b.bytes));
            }
            // DCC fast clears materialise at the first use of the target: a draw binding it
            // with DCC (the reference expands the keys at binding time), or any op sampling it
            // as a texture before it is bound again. The metadata write is consumed either way
            // (the harness's rule: written in an earlier unit, keys expanded once).
            if let Some(acc) = arena_access.as_deref_mut() {
                let mut uses: Vec<(u32, u64, u64)> = Vec::new();
                if !p.compute {
                    for &(cslot, d, words) in &p.dcc {
                        if let Some(ti) = p.targets.color[usize::from(cslot & 7)] {
                            self.target_dcc.insert(ti, (d, words));
                            uses.push((ti, d, words));
                        }
                    }
                }
                for &(v, _) in &p.views {
                    if let Some(tv) = self.textures.views.get(v)
                        && let Some(&TexSource::Target(ti)) = self.textures.images.get(tv.image).map(|i| &i.source)
                        && let Some(&(d, words)) = self.target_dcc.get(&ti)
                    {
                        uses.push((ti, d, words));
                    }
                }
                uses.sort_unstable();
                uses.dedup();
                for (ti, d, words) in uses {
                    let Some(&(wu, n)) = self.written.get(&d) else {
                        continue;
                    };
                    if wu == unit_no {
                        // Written in the same unit: not materialised (the harness's rule).
                        self.written.remove(&d);
                        continue;
                    }
                    self.written.remove(&d);
                    let Some(off) = self.arena.find_guest(d, n) else {
                        continue;
                    };
                    let Some(keys) = acc.read(off, n) else {
                        continue;
                    };
                    self.dcc_checked += 1;
                    let code = keys.first().copied().unwrap_or(0xff);
                    let Some(t) = self.targets.get(ti as usize) else {
                        continue;
                    };
                    let Some(v) = keys
                        .iter()
                        .all(|k| *k == code)
                        .then(|| super::clear::dcc_clear(t.format, code, words))
                        .flatten()
                    else {
                        continue;
                    };
                    let range = ImageRange {
                        aspects: aspect::COLOR,
                        mip_base: 0,
                        mip_count: 1,
                        layer_base: 0,
                        layer_count: 1,
                    };
                    push_op(
                        pi,
                        ri,
                        OpKind::Clear { value: 0 },
                        &[Access {
                            res: t.id,
                            range: Range::Image(range),
                            kind: AccessKind::Write,
                            usage: Usage::TransferDst,
                            shader: 0,
                            flags: 0,
                        }],
                        RecOp::Clear(Clear {
                            res: t.id,
                            value: v,
                            aspects: aspect::COLOR,
                            mip_base: 0,
                            mip_count: 1,
                            layer_base: 0,
                            layer_count: 1,
                            offset: 0,
                            size: 0,
                        }),
                    );
                    acc.fill(off, n, 0xff);
                    self.dcc_cleared += 1;
                }
            }
            if let Some((base, bytes, value)) = p.fill {
                for &(pl, a) in &self.planes {
                    if base <= pl && pl < base + bytes {
                        self.fill_pending.insert((pl, a), (value, base + bytes - pl));
                    }
                }
            }
            if p.compute
                && !p.xor
                && !p
                    .buffers
                    .iter()
                    .any(|b| (!b.written || b.read) && self.metas.contains(&b.guest))
                && let Some(b) = p
                    .buffers
                    .iter()
                    .find(|b| b.written && self.metas.contains(&b.guest))
            {
                self.meta_pending.insert(b.guest);
                out.htile_clears += 1;
                continue;
            }
            let slot = match slots.iter().position(|s| *s == p.pipeline) {
                Some(s) => s as u32,
                None => {
                    slots.push(p.pipeline);
                    slots.len() as u32 - 1
                }
            };
            let dstart = ri.descs.len() as u32;
            ri.descs.extend(p.descs.iter().map(|d| {
                let mut d = *d;
                match &mut d.kind {
                    DescKind::Buffer {
                        res: PAGE_TABLE | FAULT_BUFFER,
                        range,
                        ..
                    } if *range == WHOLE => {
                        // Patched by the device half with the real sizes.
                        *range = WHOLE;
                    }
                    DescKind::SampledImage { view, .. } | DescKind::StorageImage { view } => {
                        *view += VIEW_FRAME_BASE;
                    }
                    _ => {}
                }
                d
            }));
            let descs = Span {
                start: dstart,
                len: p.descs.len() as u32,
            };
            let pstart = ri.push.len() as u32;
            ri.push.extend_from_slice(&p.push);
            if let Some(g) = p.guard.as_ref().filter(|_| p.task) {
                needs.push_patches.push((pstart, PushPatch::TaskSlot(g.slot)));
            } else if let Some(g) = p.guard.as_ref().filter(|g| g.mesh_params) {
                needs
                    .push_patches
                    .push((pstart, PushPatch::GuardSlot(g.slot)));
            } else if let Some(po) = p.mesh_params {
                needs.push_patches.push((pstart, PushPatch::ArenaBlock(po)));
                needs.mesh_blocks.push((po, p.mesh.and_then(|m| m.index)));
            } else if let Some(m) = p.mesh {
                needs.push_patches.push((pstart, PushPatch::Mesh(m)));
            }
            let push = Span {
                start: pstart,
                len: p.push.len() as u32,
            };
            let sh = if p.compute {
                shader::COMPUTE
            } else {
                shader::PRE_RASTER | shader::FRAGMENT
            };
            let mut acc: Vec<Access> = Vec::new();
            if p.page_table {
                acc.push(Access {
                    res: PAGE_TABLE,
                    range: Range::Buffer {
                        offset: 0,
                        len: u64::MAX >> 1,
                    },
                    kind: AccessKind::Read,
                    usage: Usage::Storage,
                    shader: sh,
                    flags: access_flags::CPU_ONLY,
                });
                acc.push(Access {
                    res: FAULT_BUFFER,
                    range: Range::Buffer {
                        offset: 0,
                        len: u64::MAX >> 1,
                    },
                    kind: AccessKind::ReadWrite,
                    usage: Usage::Storage,
                    shader: sh,
                    flags: 0,
                });
                acc.push(Access {
                    res: ARENA,
                    range: Range::Buffer {
                        offset: 0,
                        len: arena_size,
                    },
                    kind: AccessKind::ReadWrite,
                    usage: Usage::Storage,
                    shader: sh,
                    flags: 0,
                });
            }
            if !self.precise_arena_reads {
                // The harness's rule: one host-only read of the whole arena, tracked once the
                // op writes a buffer or reads the page table; written buffers precisely.
                acc.push(Access {
                    res: ARENA,
                    range: Range::Buffer {
                        offset: 0,
                        len: arena_size,
                    },
                    kind: AccessKind::Read,
                    usage: Usage::Storage,
                    shader: sh,
                    flags: access_flags::CPU_ONLY,
                });
                let arena_read = acc.len() - 1;
                for b in p.buffers.iter().filter(|b| b.written) {
                    acc.push(Access {
                        res: ARENA,
                        range: Range::Buffer {
                            offset: b.arena_offset,
                            len: b.bytes,
                        },
                        kind: AccessKind::ReadWrite,
                        usage: Usage::Storage,
                        shader: sh,
                        flags: 0,
                    });
                }
                if acc.len() > 1 {
                    acc[0].flags = 0;
                    acc[arena_read].flags = 0;
                }
                if !p.compute && !p.vertex.is_empty() {
                    acc.push(Access {
                        res: ARENA,
                        range: Range::Buffer {
                            offset: 0,
                            len: arena_size,
                        },
                        kind: AccessKind::Read,
                        usage: Usage::Vertex,
                        shader: 0,
                        flags: acc[0].flags,
                    });
                }
            } else {
                // Arena reads: the op's guest buffers precisely (tracked: earlier GPU writes into
                // them order before it, its writes before later readers), its CPU data (SRTs, shader
                // data, CPU-read indices, parameter blocks: the frame region) host-only. Ops that
                // read arena bytes through device addresses or guest copies without a binding
                // (page table, indirect guard, mesh index/parameter copies) read the whole arena.
                let imprecise =
                    p.page_table || p.guard.is_some() || p.mesh.is_some() || p.mesh_params.is_some();
                if imprecise {
                    if let Some(a) = acc.first_mut() {
                        // The page table read stays tracked (the harness's rule).
                        a.flags = 0;
                    }
                    acc.push(Access {
                        res: ARENA,
                        range: Range::Buffer {
                            offset: 0,
                            len: arena_size,
                        },
                        kind: AccessKind::Read,
                        usage: Usage::Storage,
                        shader: sh,
                        flags: 0,
                    });
                } else {
                    acc.push(Access {
                        res: ARENA,
                        range: Range::Buffer {
                            offset: cpu_region.0,
                            len: cpu_region.1,
                        },
                        kind: AccessKind::Read,
                        usage: Usage::Storage,
                        shader: sh,
                        flags: access_flags::CPU_ONLY,
                    });
                }
                for (k, b) in p.buffers.iter().enumerate() {
                    if b.bytes == 0
                        || p.buffers[..k].iter().any(|x| {
                            x.arena_offset == b.arena_offset && x.bytes == b.bytes && x.written == b.written
                        })
                    {
                        continue;
                    }
                    let vertex = !b.written && p.vertex.contains(&b.arena_offset);
                    acc.push(Access {
                        res: ARENA,
                        range: Range::Buffer {
                            offset: b.arena_offset,
                            len: b.bytes,
                        },
                        kind: if b.written {
                            AccessKind::ReadWrite
                        } else {
                            AccessKind::Read
                        },
                        usage: if vertex { Usage::Vertex } else { Usage::Storage },
                        shader: if vertex { 0 } else { sh },
                        flags: 0,
                    });
                }
            }
            if p.loop_report {
                // After the arena accesses (their flags depend on their positions). Declared as an untracked read on purpose: the shaders only ever store the
                // constant 1 into it and nothing on the GPU reads it (the host does, after the
                // unit completed), so its writers need no order among themselves. A tracked
                // write would put a barrier between every two ops of a unit.
                acc.push(Access {
                    res: LOOP_REPORT,
                    range: Range::Buffer {
                        offset: 0,
                        len: psvi_pipeline::fuel::REPORT_BYTES,
                    },
                    kind: AccessKind::Read,
                    usage: Usage::Storage,
                    shader: sh,
                    flags: access_flags::CPU_ONLY,
                });
            }
            if let Some(g) = &p.guard {
                let range = Range::Buffer {
                    offset: u64::from(g.slot) * SLOT_BYTES,
                    len: SLOT_BYTES,
                };
                // A task-stage draw reads its slot only in the task stage (by device address).
                if !p.task {
                    acc.push(Access {
                        res: GUARD,
                        range,
                        kind: AccessKind::Read,
                        usage: Usage::Indirect,
                        shader: 0,
                        flags: 0,
                    });
                }
                if g.mesh_params {
                    acc.push(Access {
                        res: GUARD,
                        range,
                        kind: AccessKind::Read,
                        usage: Usage::Storage,
                        shader: shader::PRE_RASTER,
                        flags: 0,
                    });
                }
                // A thread-dimension dispatch reads its extent from the slot (extent binding).
                if matches!(g.job, psvi_record::guard::GuardJob::ThreadDims { .. }) {
                    acc.push(Access {
                        res: GUARD,
                        range,
                        kind: AccessKind::Read,
                        usage: Usage::Storage,
                        shader: shader::COMPUTE,
                        flags: 0,
                    });
                }
            }
            // Target copies for ops sampling what they render into.
            for &(v, _) in &p.views {
                let tv = self.textures.views[v];
                let t = &self.textures.images[tv.image];
                if let TexSource::TargetCopy(ti) = t.source
                    && let Some(src) = target_id(&self.targets, ti)
                {
                    let range = ImageRange {
                        aspects: t.aspect,
                        mip_base: 0,
                        mip_count: 1,
                        layer_base: 0,
                        layer_count: t.layers.max(1) as u16,
                    };
                    let dst = TEX_IMG0 + tv.image as u32;
                    push_op(
                        pi,
                        ri,
                        OpKind::Copy,
                        &[
                            Access {
                                res: src,
                                range: Range::Image(range),
                                kind: AccessKind::Read,
                                usage: Usage::TransferSrc,
                                shader: 0,
                                flags: 0,
                            },
                            Access {
                                res: dst,
                                range: Range::Image(range),
                                kind: AccessKind::Write,
                                usage: Usage::TransferDst,
                                shader: 0,
                                flags: 0,
                            },
                        ],
                        RecOp::Copy(Copy {
                            src,
                            dst,
                            region: CopyRegion::Image {
                                aspect: t.aspect,
                                src_mip: 0,
                                dst_mip: 0,
                                src_layer: 0,
                                dst_layer: 0,
                                layers: t.layers.max(1) as u16,
                                src_offset: [0; 3],
                                dst_offset: [0; 3],
                                extent: t.extent,
                            },
                        }),
                    );
                }
            }
            for &(v, smask) in &p.views {
                let tv = &self.textures.views[v];
                let t = &self.textures.images[tv.image];
                let range = ImageRange {
                    aspects: t.aspect,
                    mip_base: tv.base_level as u8,
                    mip_count: tv.level_count as u8,
                    layer_base: tv.base_layer as u16,
                    layer_count: tv.layer_count as u16,
                };
                let general = p.views.iter().any(|(w, _)| {
                    self.textures.views[*w].storage && self.textures.views[*w].image == tv.image
                });
                let (kind, usage) = if tv.storage || general {
                    (AccessKind::ReadWrite, Usage::Storage)
                } else {
                    (AccessKind::Read, Usage::Sampled)
                };
                acc.push(Access {
                    res: tex_res(&self.targets, &self.textures, tv.image),
                    range: Range::Image(range),
                    kind,
                    usage,
                    shader: smask,
                    flags: 0,
                });
            }
            if p.heap && self.heap_wildcard {
                // One class-level read: the planner's image-heap wildcard (every image written
                // since it was last made sampleable, except the op's own attachments).
                acc.push(Access {
                    res: 0,
                    range: Range::ImageHeap,
                    kind: AccessKind::Read,
                    usage: Usage::Sampled,
                    shader: sh,
                    flags: 0,
                });
            } else if p.heap {
                for &(id, a, ti, layers) in &heap_targets {
                    let written_here = p.views.iter().any(|(w, _)| {
                        let tv = &self.textures.views[*w];
                        tv.storage
                            && matches!(self.textures.images[tv.image].source, TexSource::Target(x) if x == ti)
                    }) || p.targets.color.iter().flatten().chain(p.targets.depth.iter()).any(|x| *x == ti);
                    if written_here {
                        continue;
                    }
                    acc.push(Access {
                        res: id,
                        range: Range::Image(ImageRange {
                            aspects: a,
                            mip_base: 0,
                            mip_count: 1,
                            layer_base: 0,
                            layer_count: layers,
                        }),
                        kind: AccessKind::Read,
                        usage: Usage::Sampled,
                        shader: sh,
                        flags: 0,
                    });
                }
                // Shared heap textures (defined ones), unless the op stores to them itself.
                for &(slot, mips, layers) in &heap_shared {
                    let stores_here = p.views.iter().any(|(w, _)| {
                        let tv = &self.textures.views[*w];
                        tv.storage && self.textures.images[tv.image].source == TexSource::Heap(slot)
                    });
                    if stores_here {
                        continue;
                    }
                    acc.push(Access {
                        res: HEAP_SHARED_ID0 + slot,
                        range: Range::Image(ImageRange {
                            aspects: aspect::COLOR,
                            mip_base: 0,
                            mip_count: mips,
                            layer_base: 0,
                            layer_count: layers,
                        }),
                        kind: AccessKind::Read,
                        usage: Usage::Sampled,
                        shader: sh,
                        flags: 0,
                    });
                }
            }
            let depth_att = p
                .targets
                .depth
                .and_then(|i| self.targets.get(i as usize))
                .map(|t| (t.id, t.aspects));
            // Layers the clear covers: the draw's layer (DB_RENDER_CONTROL / HTile clears), the
            // layers a uniform fill covered (an array's layers lie one slice stride apart).
            let draw_layer = u32::from(p.targets.depth_layer);
            let mut layers_cleared: Option<(u32, u32)> = None;
            let mut cover = |lo: u32, hi: u32| {
                layers_cleared = Some(layers_cleared.map_or((lo, hi), |(a, b)| (a.min(lo), b.max(hi))));
            };
            let fill_layers = |len: u64| {
                p.targets
                    .depth
                    .and_then(|i| self.targets.get(i as usize))
                    .filter(|t| t.layer_stride > 0)
                    .map_or(1, |t| u32::try_from(len / t.layer_stride).unwrap_or(u32::MAX).clamp(1, t.layers))
            };
            let mut clear = p.db_clear;
            if clear.is_some() {
                cover(draw_layer, draw_layer + 1);
            }
            if let Some((h, stencil_compressed)) = p.htile
                && self.meta_pending.remove(&h)
            {
                let a = aspect::DEPTH
                    | if stencil_compressed {
                        aspect::STENCIL
                    } else {
                        0
                    };
                let (d, st) = p.db_values;
                clear = Some((clear.map_or(0, |c| c.0) | a, d, st));
                cover(draw_layer, draw_layer + 1);
            }
            if !p.compute {
                if let Some((v, len)) = self.fill_pending.remove(&(p.planes.0, aspect::DEPTH)) {
                    let c = clear.unwrap_or((0, f32::from_bits(v), 0));
                    clear = Some((c.0 | aspect::DEPTH, f32::from_bits(v), c.2));
                    cover(0, fill_layers(len));
                    out.fills_applied += 1;
                }
                if let Some((v, len)) = self.fill_pending.remove(&(p.planes.1, aspect::STENCIL)) {
                    let c = clear.unwrap_or((0, 0.0, 0));
                    clear = Some((c.0 | aspect::STENCIL, c.1, v & 0xff));
                    cover(0, fill_layers(len));
                    out.fills_applied += 1;
                }
            }
            let (lbase, lend) = layers_cleared.unwrap_or((0, 1));
            if let (Some((a, depth, stencil)), Some((res, aspects))) = (clear, depth_att) {
                let a = a & aspects;
                if a != 0 {
                    let range = ImageRange {
                        aspects: a,
                        mip_base: 0,
                        mip_count: 1,
                        layer_base: lbase as u16,
                        layer_count: (lend - lbase) as u16,
                    };
                    push_op(
                        pi,
                        ri,
                        OpKind::Clear { value: 0 },
                        &[Access {
                            res,
                            range: Range::Image(range),
                            kind: AccessKind::Write,
                            usage: Usage::TransferDst,
                            shader: 0,
                            flags: 0,
                        }],
                        RecOp::Clear(Clear {
                            res,
                            value: ClearValue::DepthStencil { depth, stencil },
                            aspects: a,
                            mip_base: 0,
                            mip_count: 1,
                            layer_base: lbase as u16,
                            layer_count: (lend - lbase) as u16,
                            offset: 0,
                            size: 0,
                        }),
                    );
                }
            }
            if p.compute {
                let [x, y, z] = p.dispatch.unwrap_or([0; 3]);
                push_op(
                    pi,
                    ri,
                    OpKind::Dispatch {
                        indirect: p.guard.is_some(),
                    },
                    &acc,
                    RecOp::Dispatch(Dispatch {
                        pipeline: slot,
                        descs,
                        push,
                        push_offset: 0,
                        args: match &p.guard {
                            Some(g) => DispatchArgs::Indirect {
                                res: GUARD,
                                offset: u64::from(g.slot) * SLOT_BYTES,
                            },
                            None => DispatchArgs::Direct { x, y, z },
                        },
                        program: p.program,
                    }),
                );
            } else {
                let dec = p.state.clone().unwrap_or_default();
                let vstart = ri.viewports.len() as u32;
                ri.viewports.extend_from_slice(&dec.viewports);
                ri.scissors.extend_from_slice(&dec.scissors);
                let mut s = dec.state;
                s.viewports = Span {
                    start: vstart,
                    len: dec.viewports.len() as u32,
                };
                let sidx = ri.states.len() as u32;
                ri.states.push(s);
                let vstart = ri.vertex_buffers.len() as u32;
                ri.vertex_buffers.extend(
                    p.vertex
                        .iter()
                        .map(|&offset| VertexBuffer { res: ARENA, offset }),
                );
                let vertex = Span {
                    start: vstart,
                    len: p.vertex.len() as u32,
                };
                // Vertex buffers: tracked above (their guest copies, Usage::Vertex).
                let target = sets.iter().position(|s| *s == p.targets).unwrap_or(0) as u32;
                let depth = if p.targets.depth.is_some() {
                    DepthUse::ReadWrite
                } else {
                    DepthUse::None
                };
                push_op(
                    pi,
                    ri,
                    OpKind::Draw { target, depth },
                    &acc,
                    RecOp::Draw(Draw {
                        pipeline: slot,
                        state: sidx,
                        descs,
                        push,
                        push_offset: 0,
                        vertex,
                        index: p.index,
                        args: p.draw_args.unwrap_or(DrawArgs::Direct {
                            vertex_count: 0,
                            instance_count: 0,
                            first_vertex: 0,
                            first_instance: 0,
                        }),
                        program: p.program,
                    }),
                );
            }
            out.ops += 1;
            needs.op_info.push(OpInfo {
                tag: p.tag,
                op_index: pi.ops.len().saturating_sub(1) as u32,
                modules: p.modules,
                compute: p.compute,
                indirect: p.guard.is_some(),
                dims: p.dispatch.unwrap_or([0; 3]),
            });
            needs.tags.push(p.tag);
            if p.loops {
                needs.loop_tags.push(p.tag);
            }
            self.rendered_tags.push(p.tag);
        }
        for (_, c) in &arena_copies[next_copy..] {
            emit_copy(pi, ri, c);
        }
        for c in &contents[next_content..] {
            emit_content(pi, ri, needs, &mut staging, &self.targets, c);
        }
        // Readbacks.
        for (k, (ti, a, layer)) in std::mem::take(&mut self.readbacks).into_iter().enumerate() {
            let Some(t) = self.targets.get(ti as usize) else {
                continue;
            };
            let tb = super::tex::texel_bytes(match a {
                x if x == aspect::STENCIL => vk::Format::S8_UINT,
                x if x == aspect::DEPTH => match t.format {
                    vk::Format::D16_UNORM | vk::Format::D16_UNORM_S8_UINT => vk::Format::D16_UNORM,
                    _ => vk::Format::D32_SFLOAT,
                },
                _ => t.format,
            })
            .unwrap_or(4);
            let size = u64::from(t.width) * u64::from(t.height) * u64::from(tb);
            let rid = READBACK_ID0 + k as u32;
            if rid >= HEAP_SHARED_ID0 {
                self.textures.notes.push(format!(
                    "readback {k} of target {ti} dropped: a unit holds at most {} readbacks",
                    HEAP_SHARED_ID0 - READBACK_ID0
                ));
                continue;
            }
            let layer = layer.min(t.layers.max(1) - 1);
            needs.readbacks.push((rid, ti, a, layer, size));
            let range = ImageRange {
                aspects: t.aspects,
                mip_base: 0,
                mip_count: 1,
                layer_base: layer as u16,
                layer_count: 1,
            };
            push_op(
                pi,
                ri,
                OpKind::Copy,
                &[
                    Access {
                        res: t.id,
                        range: Range::Image(range),
                        kind: AccessKind::Read,
                        usage: Usage::TransferSrc,
                        shader: 0,
                        flags: 0,
                    },
                    Access {
                        res: rid,
                        range: Range::Buffer {
                            offset: 0,
                            len: size,
                        },
                        kind: AccessKind::Write,
                        usage: Usage::TransferDst,
                        shader: 0,
                        flags: 0,
                    },
                ],
                RecOp::Copy(Copy {
                    src: t.id,
                    dst: rid,
                    region: CopyRegion::ImageToBuffer {
                        buffer_offset: 0,
                        row_length: 0,
                        aspect: a,
                        mip: 0,
                        layer: layer as u16,
                        layers: 1,
                        offset: [0; 3],
                        extent: [t.width, t.height, 1],
                    },
                }),
            );
        }
        ri.pipelines = slots;
        self.guard_slots = 0;
    }
}

/// Pipeline slot 0 of every unit: the indirect guard.
pub const GUARD_PIPELINE_SLOT: u32 = 0;
/// The guard's key in the unit's pipeline list (never a host key: hosts hand out small keys).
pub const GUARD_KEY: u64 = u64::MAX;
/// Texture view ids in record descriptors: the frame's view index plus this base (sampler and
/// view tables are separate in the resource table; views of frames do not collide).
pub const VIEW_FRAME_BASE: u32 = 0;


/// A render target's level-0 guest layout and the aspect its bytes are (colour, or the depth
/// plane; stencil planes are not reloaded). `None` for an unknown tile mode or a format whose
/// host bytes are not the guest's (packed formats with a colour transform).
fn target_guest_layout(t: &TargetSlot) -> Option<(psvi_detile::SurfaceLayout, u8)> {
    use vk::Format as F;
    let mut mode = psvi_detile::Mode::from_raw(t.tile?)?;
    let (bytes, a) = if t.aspects == aspect::COLOR {
        if matches!(
            t.format,
            F::B10G11R11_UFLOAT_PACK32
                | F::A2B10G10R10_UNORM_PACK32
                | F::A2R10G10B10_UNORM_PACK32
                | F::A2B10G10R10_UINT_PACK32
                | F::A2R10G10B10_UINT_PACK32
        ) {
            return None;
        }
        (super::tex::texel_bytes(t.format)?, aspect::COLOR)
    } else if t.aspects & aspect::DEPTH != 0 {
        // Depth planes are in the depth swizzle whatever the key says (the resolved depth key
        // carries no tile mode; the reference's depth targets are TileMode::kDepth).
        mode = psvi_detile::Mode::Depth;
        match t.format {
            F::D32_SFLOAT | F::D32_SFLOAT_S8_UINT => (4, aspect::DEPTH),
            F::D16_UNORM | F::D16_UNORM_S8_UINT => (2, aspect::DEPTH),
            _ => return None,
        }
    } else {
        return None;
    };
    let d = psvi_detile::SurfaceDesc::new_2d(bytes, 1, mode, t.width, t.height, 1, 1);
    Some((psvi_detile::surface_layout(&d).ok()?, a))
}

/// Byte offset of array layer `layer` of a render target (the slice stride of the guest layout
/// times the layer). Depth planes use the 64 KiB depth swizzle whatever the key says (the
/// resolved depth key carries no tile mode; the reference sizes each depth plane in 64 KiB
/// blocks, tile.cpp TileGetDepthSize). `None`: element size or layout not known.
fn layer_offset(image: &psvi_ir::resolved::ImageKey, layer: u32, format: vk::Format, color: bool) -> Option<u64> {
    use vk::Format as F;
    let (bytes, mode) = if color {
        (super::tex::texel_bytes(format)?, psvi_detile::Mode::from_raw(image.tile_mode)?)
    } else {
        let b = match format {
            F::D32_SFLOAT | F::D32_SFLOAT_S8_UINT => 4,
            F::D16_UNORM | F::D16_UNORM_S8_UINT => 2,
            _ => return None,
        };
        (b, psvi_detile::Mode::Depth)
    };
    if image.samples > 1 {
        return None;
    }
    let d = psvi_detile::SurfaceDesc::new_2d(
        bytes,
        1,
        mode,
        image.width,
        image.height,
        u32::from(image.mips.max(1)),
        image.layers.max(layer + 1),
    );
    let l = psvi_detile::surface_layout(&d).ok()?;
    l.slice_stride.checked_mul(u64::from(layer)).filter(|&o| o != 0)
}

/// Arena offset of a stale target's guest bytes `[address, address + size)`: inside the
/// extent of the write `w` that made it stale when the write covers it (that extent is keyed
/// the way the write's binding was: an alias-split range by its guest address), else the
/// target's own range.
fn reload_offset(arena: &Arena, (address, canon): (u64, u64), size: u64, w: (u64, u64, u64)) -> Option<u64> {
    for base in [address, canon] {
        if w.0 <= base && base + size <= w.1 {
            return arena.find_guest(w.0, w.1 - w.0).map(|o| o + (base - w.0));
        }
    }
    arena.find_guest(address, size)
}

/// The buffer writes `[t.synced..)` over a target's guest bytes, by the reference's rule
/// (textureCache.cpp InvalidateMemoryFromGPU): (the last write that refreshes the image from
/// guest memory, the last write it keeps its contents through). A plain target (`layers` 1,
/// `size` bytes) is refreshed by a write covering it. An array of `layers` layers is refreshed
/// whole by a write at its address, by a write covering every layer, or by any write over it
/// while no GPU work wrote the image since it last took guest memory; a write starting inside
/// a GPU-written array (one layer's range) leaves the image as it is.
fn refresh_write(writes: &[(u64, u64, u64)], t: &TargetSlot, size: u64, layers: u32) -> (Option<usize>, Option<usize>) {
    let span = u64::from(layers.max(1) - 1) * t.layer_stride + size;
    let mut gpu = t.gpu_written;
    let (mut trigger, mut kept) = (None, None);
    for (i, &(lo, hi, _)) in writes.iter().enumerate().skip(t.synced) {
        for base in [t.address, t.canon] {
            let covers = lo <= base && base + span <= hi;
            if layers <= 1 {
                if covers {
                    trigger = Some(i);
                    break;
                }
                continue;
            }
            if hi <= base || base + span <= lo {
                continue;
            }
            if lo == base || covers || !gpu {
                trigger = Some(i);
                gpu = false;
            } else {
                kept = Some(i);
            }
            break;
        }
    }
    (trigger, kept)
}

/// The planner settings of the renderer: heap-wildcard reads use the preferred sampled layouts
/// (the heap's element descriptors name `SHADER_READ_ONLY` / `DEPTH_STENCIL_READ_ONLY`).
pub fn plan_config() -> psvi_plan::Config {
    psvi_plan::Config {
        heap_preferred_layouts: true,
        ..Default::default()
    }
}

/// Whether a draw's depth target is bound as the render pass's depth/stencil attachment. The
/// pipeline key carries a depth format only when the reference binds the depth target
/// (`ResolveRenderDepthTarget`: depth tested or written, stencil on, a clear or copy; not for an
/// HTile expand-only draw), while `RenderTargets::depth` describes every enabled DB target. The
/// attachment follows the key, so pipeline and render pass always agree on the depth and
/// stencil formats (VUID-vkCmdDraw-dynamicRenderingUnusedAttachments-08914 / -08917).
fn depth_bound(d: &psvi_ir::resolved::DepthAttachment, st: Option<&psvi_ir::resolved::DrawState>) -> bool {
    (d.has_depth || d.has_stencil)
        && st
            .and_then(|s| s.depth)
            .is_some_and(|k| k.view_format != 0 && (k.has_depth_aspect || k.has_stencil_aspect))
}

/// Whether a draw's colour target in `slot` is bound as a colour attachment of the render pass.
/// The pipeline key carries a colour state only for the slots the reference resolves
/// (`ResolveRenderColorTarget` over the pixel shader's MRT mask and `CB_TARGET_MASK`), while
/// `RenderTargets::color` describes every target the CB registers enable: a slot the shader
/// does not export (gold run-06 op 2331: targets 0, 3, 4, 5, shader mask 0xffff, key slots 0
/// and 3) is not written and not attached, so pipeline and render pass agree on the colour
/// attachment count and formats (VUID-vkCmdDrawMeshTasksEXT-colorAttachmentCount-06179).
/// Without a draw state (nothing to compare against) every target stays bound.
fn color_bound(seg: &psvi_ir::resolved::ResolvedSegment, slot: u32, st: Option<&psvi_ir::resolved::DrawState>) -> bool {
    st.is_none_or(|s| s.colors.get(&seg.color_states).iter().any(|k| k.slot == slot && k.view_format != 0))
}

#[cfg(test)]
mod tests {
    use super::*;
    use psvi_ir::resolved::{
        BufferBinding, GuestAccess, GuestRange, ModuleRef, PageTableUse, StageBinding,
    };
    use psvi_ir::{DispatchRecord, OpId, SnapshotId, Span32};
    use psvi_pipeline::bind_facts::{BufferFact, buffer_flags};
    use psvi_pipeline::layout::{self as pl, KIND_BUFFERS, KIND_SHADER_DATA, Stage};
    use std::sync::Mutex;

    /// Layer L of an array target lies L slice strides above its base: a 256x256 D16 depth
    /// layer is two 64 KiB blocks (the shadow array of gold-1b passes 49-52, layers 0x20000
    /// apart); layer 0 and unknown sizes have no offset.
    #[test]
    fn layer_offsets_follow_the_slice_stride() {
        let key = psvi_ir::resolved::ImageKey {
            address: 0x10_cac0_0000,
            format: 1,
            width: 256,
            height: 256,
            layers: 4,
            mips: 1,
            samples: 1,
            tile_mode: 0,
        };
        assert_eq!(layer_offset(&key, 1, vk::Format::D16_UNORM, false), Some(0x20000));
        assert_eq!(layer_offset(&key, 2, vk::Format::D16_UNORM, false), Some(0x40000));
        assert_eq!(layer_offset(&key, 1, vk::Format::D32_SFLOAT, false), Some(0x40000));
        assert_eq!(layer_offset(&key, 0, vk::Format::D16_UNORM, false), None);
        assert_eq!(layer_offset(&key, 1, vk::Format::UNDEFINED, false), None);
        // A layer beyond the key's layer count still gets its stride (slice_max decides).
        let one = psvi_ir::resolved::ImageKey { layers: 1, ..key };
        assert_eq!(layer_offset(&one, 1, vk::Format::D16_UNORM, false), Some(0x20000));
    }

    fn slot(address: u64, canon: u64, format: vk::Format, aspects: u8, tile: Option<u8>) -> TargetSlot {
        TargetSlot {
            address,
            width: 64,
            height: 64,
            format,
            aspects,
            id: TARGET_ID0,
            canon,
            defined: true,
            storage: false,
            last_frame: 0,
            alive: true,
            tile,
            synced: 0,
            drawn_at: address,
            layers: 1,
            layer_stride: 0,
            gpu_written: false,
        }
    }

    #[test]
    fn buffer_writes_over_target_memory_make_it_stale_until_reloaded() {
        let t = slot(0x10_0000, 0x20_0000, vk::Format::R8G8B8A8_UNORM, aspect::COLOR, Some(0x1b));
        let (l, a) = target_guest_layout(&t).unwrap();
        assert_eq!(a, aspect::COLOR);
        assert!(l.total_size >= 64 * 64 * 4);
        assert_eq!(l.linear().size, 64 * 64 * 4);
        let size = l.total_size;
        let since = |synced: usize| TargetSlot { synced, ..t.clone() };
        // Writes next to the target or over part of it do not make it stale; one over its
        // whole guest or canonical range does; the newest such write is the one to reload from.
        let mut w = vec![(0x0, 0x10_0000, 1), (0xf_0000, 0x10_0010, 1)];
        assert_eq!(refresh_write(&w, &since(0), size, 1).0, None);
        w.push((0x20_0000, 0x21_0000, 2));
        w.push((0x10_1000, 0x10_1004, 3));
        assert_eq!(refresh_write(&w, &since(0), size, 1).0, Some(2));
        // Once reloaded (synced past them) earlier writes no longer count; a later one does.
        assert_eq!(refresh_write(&w, &since(w.len()), size, 1).0, None);
        w.push((0xf_0000, 0x11_0000, 4));
        assert_eq!(refresh_write(&w, &since(4), size, 1).0, Some(4));
        // A stale index past the log (frame reset) is harmless.
        assert_eq!(refresh_write(&w, &since(99), size, 1).0, None);
    }

    /// An array surface is one target of all its layers: each layer starts on its own (a clear
    /// per layer without seeds), a layer within the image renders into it, readbacks and
    /// comparisons find the array for any layer it holds. A layer beyond an image made earlier
    /// with fewer layers renders into a single-layer target at the layer's guest address.
    #[test]
    fn array_targets_hold_every_layer() {
        let mut l = Lowering::new(LowerConfig::default());
        l.begin_frame(0);
        let f = vk::Format::D16_UNORM;
        let base = 0x10_ca60_0000u64;
        let a = l.ensure_target(base, 256, 256, f, false, 3).unwrap();
        assert_eq!((l.targets[a as usize].layers, l.targets[a as usize].layer_stride), (3, 0x2_0000));
        assert_eq!(l.find_target_layer(base, 256, 256, None, 2), Some(a));
        assert_eq!(l.find_target_layer(base, 256, 256, None, 3), None);
        assert_eq!(l.bind_layer(base, base, (256, 256), f, false, (2, 0x2_0000, 1)).unwrap(), (a, 1));
        let b = 0x10_c7a8_0000u64;
        let t = l.ensure_target(b, 256, 256, f, false, 1).unwrap();
        let mut u = Unit::default();
        l.build_unit(&super::super::NoSeeds, &mut u);
        let id = l.targets[a as usize].id;
        let mut cleared: Vec<u16> = u
            .ri
            .ops
            .iter()
            .filter_map(|o| match o {
                RecOp::Clear(c) if c.res == id => Some(c.layer_base),
                _ => None,
            })
            .collect();
        cleared.sort_unstable();
        assert_eq!(cleared, [0, 1, 2]);
        // `b` is defined with one layer now: its layer 1 gets a target of its own.
        let (t1, layer) = l.bind_layer(b, b, (256, 256), f, false, (2, 0x2_0000, 1)).unwrap();
        assert_ne!(t1, t);
        assert_eq!((layer, l.targets[t1 as usize].address, l.layers_short), (0, b + 0x2_0000, 1));
    }

    /// An array target follows the reference's rule for GPU buffer writes
    /// (textureCache.cpp InvalidateMemoryFromGPU): a write at its address refreshes every layer;
    /// a write starting inside it (one layer's range) refreshes it only while no GPU work wrote
    /// the image; gold-1b passes 51 (kept) and 54/55 (a write at the base after per-layer fills).
    #[test]
    fn array_targets_refresh_by_the_reference_rule() {
        let base = 0x10_ca60_0000u64;
        let stride = 0x2_0000u64;
        let t = TargetSlot {
            layers: 3,
            layer_stride: stride,
            ..slot(base, base, vk::Format::D16_UNORM, aspect::DEPTH, Some(0))
        };
        let size = stride;
        let layer1 = (base + stride, base + 2 * stride, 1);
        // Not GPU-written: a write over layer 1 refreshes the image.
        assert_eq!(refresh_write(&[layer1], &t, size, 3), (Some(0), None));
        // GPU-written (a draw rendered a layer): the write inside is not seen.
        let drawn = TargetSlot { gpu_written: true, ..t.clone() };
        assert_eq!(refresh_write(&[layer1], &drawn, size, 3), (None, Some(0)));
        // A later write at the base (layer 0's fill) refreshes the whole image.
        let at_base = (base, base + stride, 2);
        assert_eq!(refresh_write(&[layer1, at_base], &drawn, size, 3), (Some(1), Some(0)));
        // A write covering every layer refreshes it too; one elsewhere does nothing.
        assert_eq!(refresh_write(&[(base - 0x100, base + 3 * stride, 3)], &drawn, size, 3).0, Some(0));
        assert_eq!(refresh_write(&[(base + 3 * stride, base + 4 * stride, 3)], &drawn, size, 3), (None, None));
        // After a refresh the image is not GPU-written: a later write inside refreshes it.
        assert_eq!(refresh_write(&[at_base, layer1], &drawn, size, 3).0, Some(1));
    }

    #[test]
    fn reloadable_targets_have_a_known_guest_layout() {
        let d = slot(0x10_0000, 0x10_0000, vk::Format::D32_SFLOAT_S8_UINT, aspect::DEPTH | aspect::STENCIL, Some(0x18));
        let (l, a) = target_guest_layout(&d).unwrap();
        assert_eq!((a, l.desc.element_bytes), (aspect::DEPTH, 4));
        // Unknown tile mode, colour formats the host stores differently: not reloaded.
        assert!(target_guest_layout(&slot(0, 0, vk::Format::R8G8B8A8_UNORM, aspect::COLOR, None)).is_none());
        assert!(
            target_guest_layout(&slot(0, 0, vk::Format::B10G11R11_UFLOAT_PACK32, aspect::COLOR, Some(0x1b)))
                .is_none()
        );
    }

    struct Mem;
    impl GuestRead for Mem {
        fn read(&self, addr: u64, out: &mut [u8]) -> bool {
            out.fill(1);
            addr >= 0x1000
        }
    }
    struct Facts;
    impl ModuleSource for Facts {
        fn facts(&self, id: u64) -> Option<Arc<BindFacts>> {
            let mut counts = vec![0u32; pl::BINDING_KIND_COUNT];
            counts[KIND_BUFFERS as usize] = 1;
            counts[KIND_SHADER_DATA as usize] = 1;
            Some(Arc::new(BindFacts {
                module_id: id,
                loop_bound: Some(0),
                stage: Stage::Compute.raw(),
                descriptor_counts: counts,
                descriptor_mask: (1 << KIND_BUFFERS) | (1 << KIND_SHADER_DATA),
                push_data_start_dword: pl::PUSH_NO_START,
                shader_data_dwords: 4,
                buffers: vec![BufferFact {
                    descriptor_index: 0,
                    flags: buffer_flags::READ | buffer_flags::WRITTEN,
                    indirect_root: u32::MAX,
                    ..Default::default()
                }],
                ..Default::default()
            }))
        }
    }
    #[derive(Default)]
    struct Reqs(Mutex<Vec<PipelineDesc>>);
    impl PipelineRequests for Reqs {
        fn request(&self, d: &PipelineDesc) -> u64 {
            let mut v = self.0.lock().unwrap();
            if let Some(i) = v.iter().position(|x| x == d) {
                return i as u64;
            }
            v.push(d.clone());
            v.len() as u64 - 1
        }
    }

    fn dispatch_segment(gpu_dependent: bool, indirect: bool) -> (ResolvedSegment, Op) {
        let mut s = ResolvedSegment::default();
        s.buffers.push(BufferBinding {
            vsharp: [0x2000, 0, 256, 0],
            range: GuestRange {
                address: 0x2000,
                bytes: 256,
            },
            access: Default::default(),
        });
        s.stages.push(StageBinding {
            slot: 0,
            stage: Stage::Compute.raw(),
            code_addr: 0,
            module: ModuleRef {
                module_id: Some(9),
                ..Default::default()
            },
            user_data: Span32::EMPTY,
            push_window: (0, 0),
            buffers: Span32::new(0, 1),
            images: Span32::EMPTY,
            samplers: Span32::EMPTY,
            flat_srt: Span32::EMPTY,
            heap: Span32::EMPTY,
            vertex_resources: Span32::EMPTY,
            page_table: PageTableUse::None,
            call_link: 0,
        });
        s.accesses.push(GuestAccess {
            range: GuestRange {
                address: 0x2000,
                bytes: 256,
            },
            read: true,
            write: true,
            usage: psvi_ir::resolved::AccessUsage::StorageBuffer,
            stages: shader::COMPUTE,
            host_only: false,
            image: None,
        });
        let w = ShaderWork {
            snapshot: SnapshotId(1),
            stages: Span32::new(0, 1),
            accesses: Span32::new(0, 1),
            uploads: Span32::EMPTY,
            indirect: None,
            targets: None,
            state: None,
            gpu_dependent,
        };
        s.push_op(OpId::new(0, 0, 0, 0), 0x10, ResolvedKind::Dispatch(w), &[]);
        let kind = if indirect {
            DispatchKind::IndirectAddress { address: 0x3000 }
        } else {
            DispatchKind::Direct { x: 4, y: 1, z: 1 }
        };
        let op = Op::Dispatch(DispatchRecord {
            packet: 0x10,
            kind,
            initiator: 0,
            snapshot: SnapshotId(1),
            user_data: Default::default(),
        });
        (s, op)
    }

    fn op_in<'a>(s: &'a ResolvedSegment, op: &'a Op) -> OpIn<'a> {
        OpIn {
            tag: 1,
            seg: s,
            op: &s.ops[0],
            scan: op,
            regs: RegFacts::default(),
            fill: None,
        }
    }

    /// Regression (live intro run, 40 validation errors): a DB target that is enabled but neither
    /// tested nor stencilled was bound as the depth attachment while the pipeline was built
    /// without a depth format. The attachment must exist exactly when the key has a depth or
    /// stencil format.
    #[test]
    fn depth_attachment_follows_the_pipeline_key() {
        use psvi_ir::resolved::{DepthAttachment, DepthKeyState, DrawState};
        let att = |has_depth, has_stencil| DepthAttachment {
            image: Default::default(),
            window: Default::default(),
            stencil_address: 0,
            view_format: 130,
            has_depth,
            has_stencil,
            depth_read_only: true,
            stencil_read_only: true,
        };
        let key = |view_format, d, s| DepthKeyState {
            view_format,
            has_depth_aspect: d,
            has_stencil_aspect: s,
            samples: 1,
        };
        let states = [
            None,
            Some(DrawState::default()),
            Some(DrawState {
                depth: Some(key(130, true, true)),
                ..Default::default()
            }),
            Some(DrawState {
                depth: Some(key(126, true, false)),
                ..Default::default()
            }),
            Some(DrawState {
                depth: Some(key(0, false, false)),
                ..Default::default()
            }),
        ];
        for (hd, hs) in [(true, true), (true, false), (false, true), (false, false)] {
            for st in &states {
                let bound = depth_bound(&att(hd, hs), st.as_ref());
                let key_has = st.and_then(|s| s.depth).is_some_and(|k| {
                    let inputs = psvi_pipeline::key::GraphicsKeyInputs {
                        depth: Some(psvi_pipeline::key::DepthTargetInput {
                            view_format: k.view_format,
                            has_depth_aspect: k.has_depth_aspect,
                            has_stencil_aspect: k.has_stencil_aspect,
                            samples: 1,
                        }),
                        msaa_samples: 1,
                        ..Default::default()
                    };
                    let r = inputs.build().unwrap().rendering;
                    r.depth_format != 0 || r.stencil_format != 0
                });
                assert_eq!(bound, key_has && (hd || hs), "{hd} {hs} {st:?}");
            }
        }
        // The intro case: enabled D32S8 target, depth test and stencil off -> no key depth.
        assert!(!depth_bound(&att(true, true), Some(&DrawState::default())));
    }

    #[test]
    fn dispatch_lowers_to_a_planned_unit() {
        let mut l = Lowering::new(LowerConfig::default());
        l.begin_frame(0);
        let reqs = Reqs::default();
        let (s, op) = dispatch_segment(false, false);
        l.push(&op_in(&s, &op), &Mem, &Facts, &reqs, &super::super::NoSeeds)
            .unwrap();
        let mut u = Unit::default();
        l.build_unit(&super::super::NoSeeds, &mut u);
        assert_eq!(u.ops, 1);
        assert_eq!(u.pi.ops.len(), u.ri.ops.len());
        assert!(matches!(u.ri.ops.last(), Some(RecOp::Dispatch(_))));
        u.ri.validate(u.pi.ops.len()).unwrap();
        let mut plan = psvi_ir::plan::output::Plan::default();
        psvi_plan::Planner::new(psvi_plan::Config::default())
            .plan(&u.pi, &mut plan)
            .unwrap();
        assert!(!plan.nodes.is_empty());
        assert_eq!(reqs.0.lock().unwrap().len(), 1);
    }

    /// The up-front description (`producer::pipeline_desc`) is the one lowering requests, and the
    /// producer classification's side effects are exactly what a refusal taints.
    #[test]
    fn producer_desc_and_side_effects_match_lowering() {
        use super::super::producer::{pipeline_desc, side_effect_writes};
        let mut l = Lowering::new(LowerConfig::default());
        l.begin_frame(0);
        let reqs = Reqs::default();
        let (s, op) = dispatch_segment(false, false);
        let up = pipeline_desc(&s, &s.ops[0], &Facts).unwrap();
        l.push(&op_in(&s, &op), &Mem, &Facts, &reqs, &super::super::NoSeeds)
            .unwrap();
        assert_eq!(reqs.0.lock().unwrap().as_slice(), &[up]);
        for (write, usage, tainted) in [
            (true, psvi_ir::resolved::AccessUsage::StorageBuffer, true),
            (true, psvi_ir::resolved::AccessUsage::StorageImage, true),
            (false, psvi_ir::resolved::AccessUsage::StorageBuffer, false),
            (true, psvi_ir::resolved::AccessUsage::ImageHeap, false),
        ] {
            let mut l = Lowering::new(LowerConfig::default());
            l.begin_frame(0);
            let (mut s, op) = dispatch_segment(false, false);
            s.accesses[0].write = write;
            s.accesses[0].usage = usage;
            assert_eq!(side_effect_writes(&s, &s.ops[0]), tainted, "{usage:?} {write}");
            let _ = l.refuse_host(&op_in(&s, &op), "test".into());
            assert_eq!(l.tainted(0x2000, 0x2100).is_some(), tainted, "{usage:?} {write}");
        }
    }

    #[test]
    fn gpu_dependent_ops_are_refused_and_taint_their_readers() {
        let mut l = Lowering::new(LowerConfig::default());
        l.begin_frame(0);
        let reqs = Reqs::default();
        let (s, op) = dispatch_segment(true, false);
        assert_eq!(
            l.push(&op_in(&s, &op), &Mem, &Facts, &reqs, &super::super::NoSeeds),
            Err(Refusal::GpuDependent)
        );
        // Its write is tainted for a host reading GPU bytes back; memory beside it is not.
        assert_eq!(l.tainted(0x20fc, 0x2100), Some(1));
        assert_eq!(l.tainted(0x2100, 0x2104), None);
        // The same (non-dependent) op reads the range the refused one wrote: upstream-missing.
        let (s2, op2) = dispatch_segment(false, false);
        assert!(matches!(
            l.push(
                &op_in(&s2, &op2),
                &Mem,
                &Facts,
                &reqs,
                &super::super::NoSeeds
            ),
            Err(Refusal::Upstream(1))
        ));
        assert_eq!(l.pending(), 0);
        // Bytes the host supplies clear the taint of their range.
        let mut t2 = Taint::default();
        t2.ranges.insert(0x1000, (0x3000, 9));
        t2.remove_range(0x1800, 0x2000);
        assert_eq!(t2.hit_range(0x1800, 0x2000), None);
        assert_eq!(t2.hit_range(0x1000, 0x1001), Some(9));
        assert_eq!(t2.hit_range(0x2fff, 0x3000), Some(9));
        // A new frame clears the taint.
        l.begin_frame(1);
        assert!(
            l.push(
                &op_in(&s2, &op2),
                &Mem,
                &Facts,
                &reqs,
                &super::super::NoSeeds
            )
            .is_ok()
        );
    }

    /// A new alias map (the host's census arriving after rendering started) must not make a
    /// second target for a surface that already has one: the canonical address of live targets
    /// follows the map, and a draw with either the old or the new canonical address finds it.
    #[test]
    fn targets_keep_their_identity_across_a_new_alias_map() {
        use psvi_ir::alias::{AliasMap, PhysMapping};
        const G: u64 = 0x1_0000;
        let mut l = Lowering::new(LowerConfig::default());
        l.begin_frame(0);
        let a = 0xfc00_0000u64;
        let f = vk::Format::R8G8B8A8_UNORM;
        let t0 = l.target(a, a, 1920, 1080, f, true, (1, 0)).unwrap();
        // The census: `a` shows the same physical memory as `home` (lower address: its home).
        let home = 0xfb00_0000u64;
        let map = AliasMap::from_mappings([
            PhysMapping {
                va: home,
                len: G,
                phys: 0x100 * G,
            },
            PhysMapping {
                va: a,
                len: G,
                phys: 0x100 * G,
            },
        ]);
        assert_eq!(map.canonical_addr(a), home, "the test map aliases the target's pages");
        l.set_aliases(Some(std::sync::Arc::new(map)));
        assert_eq!(l.targets[t0 as usize].canon, home);
        assert_eq!(l.target(a, home, 1920, 1080, f, true, (1, 0)).unwrap(), t0, "new canonical address");
        assert_eq!(l.target(a, a, 1920, 1080, f, true, (1, 0)).unwrap(), t0, "old one (resolved earlier)");
        assert_eq!(l.targets.iter().filter(|t| t.alive).count(), 1, "no second target");
        assert_eq!(l.stats.targets_created, 1);
    }

    #[test]
    fn indirect_dispatch_goes_through_the_guard() {
        let mut l = Lowering::new(LowerConfig::default());
        l.begin_frame(0);
        let reqs = Reqs::default();
        let (s, op) = dispatch_segment(false, true);
        l.push(&op_in(&s, &op), &Mem, &Facts, &reqs, &super::super::NoSeeds)
            .unwrap();
        let mut u = Unit::default();
        l.build_unit(&super::super::NoSeeds, &mut u);
        assert_eq!(u.needs.guard.len(), 1);
        // The pre-submit log's facts: the op's tag, the guest words of lowering time, whether
        // an op of the unit writes the record, the op's plan-input index.
        let g = u.needs.guard[0];
        assert_eq!(g.tag, 1);
        // The harness memory reads as bytes of 1.
        assert_eq!(g.guest_words, [0x0101_0101, 0x0101_0101, 0x0101_0101, 0, 0]);
        assert_eq!(u.needs.guard_written, vec![false]);
        assert_eq!(u.needs.op_info.len(), 1);
        let i = u.needs.op_info[0].op_index as usize;
        assert!(
            matches!(&u.ri.ops[i], RecOp::Dispatch(d) if d.pipeline != GUARD_PIPELINE_SLOT),
            "op_index {i} names the guarded dispatch"
        );
        // Guard dispatch (slot 0 pipeline) before the guarded dispatch.
        let d: Vec<_> =
            u.ri.ops
                .iter()
                .filter_map(|o| match o {
                    RecOp::Dispatch(d) => Some(d),
                    _ => None,
                })
                .collect();
        assert_eq!(d.len(), 2);
        assert_eq!(d[0].pipeline, GUARD_PIPELINE_SLOT);
        assert!(matches!(
            d[1].args,
            DispatchArgs::Indirect { res: GUARD, .. }
        ));
        assert_eq!(u.ri.pipelines[0], GUARD_KEY);
    }

    /// Guard (b): a buffer descriptor whose base is not mapped guest memory, or whose strided
    /// extent is implausible, refuses the op before anything is recorded (and taints).
    #[test]
    fn insane_buffer_descriptors_refuse_the_op() {
        let reqs = Reqs::default();
        let mut l = Lowering::new(LowerConfig::default());
        l.begin_frame(0);
        // The V# words of the harness's op 1464 (stale descriptor table): base 0xdaa_0000_0da9.
        let (mut s, op) = dispatch_segment(false, false);
        s.buffers[0].vsharp = [0xda9, 0xdaa, 0x1c, 0];
        s.buffers[0].range = GuestRange { address: 0x0daa_0000_0da9, bytes: 0x1c };
        let m = Mem2(0x100_0000_0000);
        let r = l.push(&op_in(&s, &op), &m, &Facts, &reqs, &super::super::NoSeeds);
        assert!(matches!(r, Err(Refusal::Descriptor(_))), "{r:?}");
        assert_eq!(l.pending(), 0);
        assert_eq!(l.stats.refused.get("descriptor"), Some(&1));
        // Implausible strided extent: stride 16 x 2^29 records = 8 GiB.
        let v = [0x2000, 16 << 16, 1 << 29, 0];
        let g = GuestRange { address: 0x2000, bytes: 256 };
        assert!(descriptor_insane(&v, &g, &Mem).is_some());
        // Unbounded idiom (2^32-1 records) and null descriptors are sane.
        assert!(descriptor_insane(&[0x2000, 16 << 16, u32::MAX, 0], &g, &Mem).is_none());
        assert!(descriptor_insane(&[0, 0, 0, 0], &GuestRange { address: 0, bytes: 0 }, &Mem).is_none());
        assert!(descriptor_insane(&[0x2000, 0, 256, 0], &g, &Mem).is_none());
        // The absent-buffer V# of the world run (op 68202): base all ones, stride 0x3fff, one
        // record. Nothing is mapped there: a null binding, not a refusal.
        let v = [u32::MAX, u32::MAX, 1, 0x0001_6204];
        let g = GuestRange { address: 0xffff_ffff_ffff, bytes: 0x3fff };
        assert!(descriptor_insane(&v, &g, &Mem2(0x100_0000_0000)).is_none());
        // The same wrap from a mapped base is a corrupt descriptor.
        assert!(descriptor_insane(&v, &g, &Mem).is_some());
        // The guard off: the same op lowers.
        let mut l = Lowering::new(LowerConfig::default());
        l.descriptor_guard = false;
        l.begin_frame(0);
        let (s2, op2) = dispatch_segment(false, false);
        assert!(l.push(&op_in(&s2, &op2), &Mem, &Facts, &reqs, &super::super::NoSeeds).is_ok());
    }

    /// Guest memory readable only in `[0x1000, .0)`.
    struct Mem2(u64);
    impl GuestRead for Mem2 {
        fn read(&self, addr: u64, out: &mut [u8]) -> bool {
            out.fill(1);
            (0x1000..self.0).contains(&addr)
        }
    }

    /// The test module with one capped loop and 256 threads a group (the hung module's shape).
    struct LoopFacts;
    impl ModuleSource for LoopFacts {
        fn facts(&self, id: u64) -> Option<Arc<BindFacts>> {
            let mut f = (*Facts.facts(id)?).clone();
            f.loop_bound = Some(65_536);
            f.local_size = 256;
            Some(Arc::new(f))
        }
    }

    /// The loop budget: the unit is full at half of it; an op over half is rendered at the end
    /// of its unit when the host splits units (up to the ceiling) and refused when it cannot;
    /// an indirect dispatch gets its group cap lowered to that limit, and a module without
    /// loops costs nothing.
    #[test]
    fn loop_budget_bounds_ops_and_units() {
        let reqs = Reqs::default();
        let (s, _) = dispatch_segment(false, false);
        let direct = |x: u32| {
            Op::Dispatch(DispatchRecord {
                packet: 0x10,
                kind: DispatchKind::Direct { x, y: 1, z: 1 },
                initiator: 0,
                snapshot: SnapshotId(1),
                user_data: Default::default(),
            })
        };
        let new = |budget: u64| {
            let mut l = Lowering::new(LowerConfig::default());
            l.loop_budget = budget;
            l.loop_ceiling = budget * DEFAULT_LOOP_CEILING_UNITS;
            l.begin_frame(0);
            l
        };
        // 8 groups x 256 threads x 65,536 iterations = 134,217,728 <= 200,000,000 per op.
        let one = 8 * 256 * 65_536u64;
        let mut l = new(400_000_000);
        l.push(&op_in(&s, &direct(8)), &Mem, &LoopFacts, &reqs, &super::super::NoSeeds).unwrap();
        assert_eq!(l.pending_cost(), one);
        assert!(!l.loop_budget_full());
        l.push(&op_in(&s, &direct(8)), &Mem, &LoopFacts, &reqs, &super::super::NoSeeds).unwrap();
        assert_eq!(l.pending_cost(), 2 * one);
        assert!(l.loop_budget_full(), "the host flushes here");
        assert!(l.pending_cost() <= l.loop_budget);
        // The unit built: the next one starts empty.
        let mut u = Unit::default();
        l.build_unit(&super::super::NoSeeds, &mut u);
        assert_eq!(l.pending_cost(), 0);
        // One op over half the budget is rendered and ends its unit (a watchdog, not a gate).
        l.push(&op_in(&s, &direct(16)), &Mem, &LoopFacts, &reqs, &super::super::NoSeeds).unwrap();
        assert_eq!((l.loop_budget_alone, l.loop_budget_refused), (1, 0));
        assert!(l.loop_budget_full(), "the host flushes right after it");
        l.build_unit(&super::super::NoSeeds, &mut u);
        // Over the ceiling it is refused, with the numbers.
        l.loop_ceiling = 3 * one;
        let r = l.push(&op_in(&s, &direct(32)), &Mem, &LoopFacts, &reqs, &super::super::NoSeeds);
        let why = format!("{r:?}");
        assert!(r.is_err() && why.contains("loop budget") && why.contains("8192 invocations"), "{why}");
        assert_eq!((l.loop_budget_refused, l.pending()), (1, 0));
        // A host that cannot split refuses an op over half the budget.
        let mut l = new(400_000_000);
        l.loop_budget_hard = true;
        let r = l.push(&op_in(&s, &direct(16)), &Mem, &LoopFacts, &reqs, &super::super::NoSeeds);
        let why = format!("{r:?}");
        assert!(r.is_err() && why.contains("4096 invocations"), "{why}");
        // The same op without loops, and with the budget off (new lowerings: the refused op
        // tainted what it writes).
        let mut l = new(400_000_000);
        l.push(&op_in(&s, &direct(16)), &Mem, &Facts, &reqs, &super::super::NoSeeds).unwrap();
        assert_eq!(l.pending_cost(), 0);
        let mut l = new(0);
        l.push(&op_in(&s, &direct(16)), &Mem, &LoopFacts, &reqs, &super::super::NoSeeds).unwrap();
        // A host that cannot split: the op that would bring the unit over the budget is refused.
        let mut l = new(400_000_000);
        l.loop_budget_hard = true;
        for _ in 0..2 {
            l.push(&op_in(&s, &direct(8)), &Mem, &LoopFacts, &reqs, &super::super::NoSeeds).unwrap();
        }
        let r = l.push(&op_in(&s, &direct(8)), &Mem, &LoopFacts, &reqs, &super::super::NoSeeds);
        assert!(format!("{r:?}").contains("the open unit is full"), "{r:?}");
        assert_eq!(l.pending(), 2);
        // Indirect: the guard's total group cap is lowered to what the limit allows: half the
        // budget for a host that cannot split, the ceiling for one that does.
        let (s, op) = dispatch_segment(false, true);
        for (hard, groups) in [(true, 11u32), (false, 95)] {
            let mut l = new(400_000_000);
            l.loop_budget_hard = hard;
            l.loop_ceiling = 4 * 400_000_000;
            l.push(&op_in(&s, &op), &Mem, &LoopFacts, &reqs, &super::super::NoSeeds).unwrap();
            assert_eq!(l.loop_budget_capped, 1);
            assert_eq!(l.pending_cost(), u64::from(groups) * 256 * 65_536);
            let mut u = Unit::default();
            l.build_unit(&super::super::NoSeeds, &mut u);
            match u.needs.guard.first().map(|g| g.job).expect("guard job") {
                psvi_record::guard::GuardJob::Dispatch { max_total, .. } => assert_eq!(max_total, groups),
                j => panic!("{j:?}"),
            }
        }
    }

    /// A module whose facts carry the inflated per-loop worst case (18 x the cap), as the two
    /// dispatches of the report do; their loop reports say no cap fired.
    struct WalkLoopFacts;
    impl ModuleSource for WalkLoopFacts {
        fn facts(&self, id: u64) -> Option<Arc<BindFacts>> {
            let mut f = (*Facts.facts(id)?).clone();
            f.loop_bound = Some(18 * 65_536);
            f.local_size = 256;
            Some(Arc::new(f))
        }
    }

    /// The per-invocation loop bound is one cap, not the facts' cap x loop count: the two
    /// dispatches refused by the loop budget even at 100x must run with the budget on.
    #[test]
    fn loop_budget_counts_one_cap_per_invocation() {
        let reqs = Reqs::default();
        let (s, _) = dispatch_segment(false, false);
        let direct = |x: u32| {
            Op::Dispatch(DispatchRecord {
                packet: 0x10,
                kind: DispatchKind::Direct { x, y: 1, z: 1 },
                initiator: 0,
                snapshot: SnapshotId(1),
                user_data: Default::default(),
            })
        };
        let run = |x: u32| {
            let mut l = Lowering::new(LowerConfig::default());
            l.loop_budget = 100 * DEFAULT_LOOP_BUDGET;
            l.begin_frame(0);
            let r = l.push(&op_in(&s, &direct(x)), &Mem, &WalkLoopFacts, &reqs, &super::super::NoSeeds);
            assert!(r.is_ok(), "{x}: {r:?}");
            assert_eq!(l.pending_cost(), u64::from(x) * 256 * 65_536);
            assert!(!l.loop_budget_full());
            assert_eq!(l.loop_budget_refused, 0);
        };
        // 1024 groups x 256 threads and 512 groups x 256 threads (the reported dispatches):
        // 262,144 and 131,072 invocations, one cap of 65,536 loop iterations each.
        run(1024);
        run(512);
    }

    /// A module whose loop runs `srt[2] - 1` times ([`psvi_pipeline::trip::srt_trip`]).
    struct SrtLoopFacts;
    impl ModuleSource for SrtLoopFacts {
        fn facts(&self, id: u64) -> Option<Arc<BindFacts>> {
            let mut f = (*Facts.facts(id)?).clone();
            f.loop_bound = Some(65_536);
            f.local_size = 32;
            Some(Arc::new(f))
        }
        fn loop_trip(&self, _: u64) -> Option<psvi_pipeline::trip::SrtTrip> {
            Some(psvi_pipeline::trip::SrtTrip::Srt {
                word: 2,
                addend: -1,
                signed: true,
            })
        }
    }

    /// The world's loop-budget root (gold-1b op 5016): 57,600 groups x 32 threads x one cap of
    /// 65,536 is over the ceiling; its loop trip count is a flattened-SRT word, so the words
    /// bound here charge `N + 1` per invocation instead. Without the word the cap stays.
    #[test]
    fn loop_budget_reads_a_flattened_srt_trip_count() {
        let reqs = Reqs::default();
        let (mut s, _) = dispatch_segment(false, false);
        let op = Op::Dispatch(DispatchRecord {
            packet: 0x10,
            kind: DispatchKind::Direct { x: 57_600, y: 1, z: 1 },
            initiator: 0,
            snapshot: SnapshotId(1),
            user_data: Default::default(),
        });
        let start = s.words.len();
        s.words.extend_from_slice(&[0, 0, 33]);
        s.stages[0].flat_srt = Span32::new(start as u32, 3);
        let mut l = Lowering::new(LowerConfig::default());
        l.begin_frame(0);
        let r = l.push(&op_in(&s, &op), &Mem, &SrtLoopFacts, &reqs, &super::super::NoSeeds);
        assert!(r.is_ok(), "{r:?}");
        assert_eq!(l.pending_cost(), 57_600 * 32 * 33);
        assert_eq!((l.loop_budget_srt_bounded, l.loop_budget_refused), (1, 0));
        // No word 2 in the bound SRT: one cap per invocation, over the ceiling.
        s.stages[0].flat_srt = Span32::new(start as u32, 2);
        let mut l = Lowering::new(LowerConfig::default());
        l.begin_frame(0);
        let r = l.push(&op_in(&s, &op), &Mem, &SrtLoopFacts, &reqs, &super::super::NoSeeds);
        assert!(r.is_err());
        assert_eq!((l.loop_budget_srt_bounded, l.loop_budget_refused), (0, 1));
    }

    /// The loop report: every stage of an op binds the unit's report buffer at the stage's
    /// report binding, the unit asks the device half for it and names the ops with loops, and
    /// the op's other accesses stay as they are without it.
    #[test]
    fn loop_report_is_bound_per_stage() {
        let reqs = Reqs::default();
        let run = |report: bool| {
            let mut l = Lowering::new(LowerConfig::default());
            l.loop_report = report;
            l.begin_frame(0);
            let (s, op) = dispatch_segment(false, false);
            let mut o = op_in(&s, &op);
            o.tag = 7;
            l.push(&o, &Mem, &LoopFacts, &reqs, &super::super::NoSeeds).unwrap();
            let mut o = op_in(&s, &op);
            o.tag = 8;
            l.push(&o, &Mem, &Facts, &reqs, &super::super::NoSeeds).unwrap();
            let mut u = Unit::default();
            l.build_unit(&super::super::NoSeeds, &mut u);
            u
        };
        let is_report = |d: &&psvi_record::input::Desc| {
            matches!(d.kind, DescKind::Buffer { res: LOOP_REPORT, offset: 0, range: 16 })
        };
        let on = run(true);
        let off = run(false);
        assert!(on.needs.loop_report && !off.needs.loop_report);
        assert_eq!(on.needs.loop_tags, vec![7]);
        let r: Vec<_> = on.ri.descs.iter().filter(is_report).collect();
        assert_eq!(r.len(), 2, "one per compute op");
        assert!(r.iter().all(|d| u32::from(d.binding) == psvi_pipeline::fuel::REPORT_BINDING_BASE));
        assert_eq!(off.ri.descs.iter().filter(is_report).count(), 0);
        assert_eq!(on.ri.descs.len(), off.ri.descs.len() + 2);
        // The plan input: the same ops, each with one more (untracked) access.
        assert_eq!(on.pi.ops.len(), off.pi.ops.len());
        let reports = |u: &Unit| u.pi.accesses.iter().filter(|a| a.res == LOOP_REPORT).count();
        assert_eq!((reports(&on), reports(&off)), (2, 0));
        assert!(on.pi.accesses.iter().filter(|a| a.res == LOOP_REPORT).all(|a| {
            a.kind == AccessKind::Read && a.flags == access_flags::CPU_ONLY
        }));
        let rest = |u: &Unit| -> Vec<_> {
            u.pi.accesses.iter().filter(|a| a.res != LOOP_REPORT).map(|a| format!("{a:?}")).collect()
        };
        assert_eq!(rest(&on), rest(&off));
    }

    /// Guard (c): group counts of every dispatch are bounded: direct ones on the CPU, indirect
    /// ones by the guard job's caps (per dimension and total).
    #[test]
    fn dispatch_group_counts_are_bounded() {
        let reqs = Reqs::default();
        let mut l = Lowering::new(LowerConfig::default());
        l.begin_frame(0);
        let (s, _) = dispatch_segment(false, false);
        for (x, y, z, ok) in [
            (4, 1, 1, true),
            (psvi_record::lower::MAX_GROUPS_X + 1, 1, 1, false),
            (1, 70_000, 1, false),
            (4096, 4096, 1, false),
        ] {
            let op = Op::Dispatch(DispatchRecord {
                packet: 0x10,
                kind: DispatchKind::Direct { x, y, z },
                initiator: 0,
                snapshot: SnapshotId(1),
                user_data: Default::default(),
            });
            let r = l.push(&op_in(&s, &op), &Mem, &Facts, &reqs, &super::super::NoSeeds);
            assert_eq!(r.is_ok(), ok, "{x} {y} {z}: {r:?}");
            if r.is_ok() {
                let mut u = Unit::default();
                l.build_unit(&super::super::NoSeeds, &mut u);
            }
            l.begin_frame(l.frame.unwrap_or(0) + 1);
        }
        // Indirect: the guard job carries the caps.
        let (s, op) = dispatch_segment(false, true);
        l.push(&op_in(&s, &op), &Mem, &Facts, &reqs, &super::super::NoSeeds).unwrap();
        let mut u = Unit::default();
        l.build_unit(&super::super::NoSeeds, &mut u);
        let job = u.needs.guard.first().map(|g| g.job).expect("guard job");
        match job {
            psvi_record::guard::GuardJob::Dispatch { max, max_total, .. } => {
                assert_eq!(max, [psvi_record::lower::MAX_GROUPS_X, psvi_record::lower::MAX_GROUPS, psvi_record::lower::MAX_GROUPS]);
                assert_eq!(u64::from(max_total), psvi_record::lower::MAX_TOTAL_GROUPS);
            }
            j => panic!("{j:?}"),
        }
        // A tighter indirect cap reaches the guard job.
        let mut l = Lowering::new(LowerConfig::default());
        l.indirect_cap = Some(1000);
        l.begin_frame(0);
        let (s, op) = dispatch_segment(false, true);
        l.push(&op_in(&s, &op), &Mem, &Facts, &reqs, &super::super::NoSeeds).unwrap();
        let mut u = Unit::default();
        l.build_unit(&super::super::NoSeeds, &mut u);
        assert!(matches!(
            u.needs.guard.first().map(|g| g.job),
            Some(psvi_record::guard::GuardJob::Dispatch { max_total: 1000, .. })
        ));
    }

    /// `refused_up_front` (hosts leave such ops out of the arena reservation) names exactly the
    /// ops `push` refuses for resolve's safe-lane reasons or the GPU-dependent policy.
    #[test]
    fn refused_up_front_matches_push() {
        let reqs = Reqs::default();
        let n = &super::super::NoSeeds;
        let mut safe: Vec<Option<psvi_ir::SafeReason>> = vec![None];
        safe.extend(psvi_ir::SafeReason::ALL.iter().copied().map(Some));
        for policy in [GpuDependentPolicy::Refuse, GpuDependentPolicy::Render] {
            for &reason in &safe {
                for dependent in [false, true] {
                    let mut l = Lowering::new(LowerConfig {
                        gpu_dependent: policy,
                        ..LowerConfig::default()
                    });
                    l.begin_frame(0);
                    let (mut s, op) = dispatch_segment(dependent, false);
                    s.ops[0].safe = reason;
                    let up_front = l.refused_up_front(&s.ops[0]);
                    let got = l.push(&op_in(&s, &op), &Mem, &Facts, &reqs, n);
                    let early = matches!(got, Err(Refusal::GpuDependent | Refusal::Resolve(_)));
                    assert_eq!(
                        up_front, early,
                        "policy {policy:?} safe {reason:?} gpu_dependent {dependent}: push gave {got:?}"
                    );
                }
            }
        }
    }

    /// An indirect record a refused op should have written refuses the indirect op, even when
    /// the record is not among the op's contract accesses.
    #[test]
    fn indirect_records_of_refused_producers_refuse_the_op() {
        let reqs = Reqs::default();
        let mut l = Lowering::new(LowerConfig::default());
        l.begin_frame(0);
        // A refused (GPU-dependent) producer writing 0x3000.. (the record of the next op).
        let (mut s, op) = dispatch_segment(true, false);
        s.accesses[0].range = GuestRange { address: 0x3000, bytes: 64 };
        assert_eq!(
            l.push(&op_in(&s, &op), &Mem, &Facts, &reqs, &super::super::NoSeeds),
            Err(Refusal::GpuDependent)
        );
        // The indirect dispatch reads its record at 0x3000 (its accesses list only 0x2000).
        let (s2, op2) = dispatch_segment(false, true);
        assert_eq!(
            l.push(&op_in(&s2, &op2), &Mem, &Facts, &reqs, &super::super::NoSeeds),
            Err(Refusal::Upstream(1))
        );
        assert_eq!(l.pending(), 0);
        // Next frame (taint cleared): the indirect dispatch lowers.
        l.begin_frame(1);
        assert!(l.push(&op_in(&s2, &op2), &Mem, &Facts, &reqs, &super::super::NoSeeds).is_ok());
    }

    /// Guarded indirect mesh records: indirect-buffer modules draw the slot's launch indirectly,
    /// task-payload modules one task workgroup that reads the same slot.
    #[test]
    fn guarded_mesh_records_draw_by_module_kind() {
        assert_eq!(
            guarded_mesh_args(false, 3),
            DrawArgs::MeshIndirect { res: GUARD, offset: 3 * SLOT_BYTES }
        );
        assert_eq!(
            guarded_mesh_args(true, 3),
            DrawArgs::MeshTask { res: GUARD, offset: 3 * SLOT_BYTES }
        );
    }

    /// Tainted ranges stay disjoint: a later writer takes over the overlapped part (an entry
    /// at the same start no longer replaces a longer one), removals keep partial remainders.
    #[test]
    fn taint_ranges_stay_disjoint() {
        let mut t = Taint::default();
        t.insert(0x1000, 0x3000, 1);
        t.insert(0x1000, 0x1100, 2);
        assert_eq!(t.hit_range(0x2000, 0x2001), Some(1), "the longer entry survives");
        assert_eq!(t.hit_range(0x1000, 0x1001), Some(2));
        t.insert(0x2f00, 0x4000, 3);
        t.insert(0x500, 0x1080, 4);
        let v: Vec<(u64, u64, u64)> = t.ranges.iter().map(|(l, (h, o))| (*l, *h, *o)).collect();
        assert_eq!(
            v,
            vec![(0x500, 0x1080, 4), (0x1080, 0x1100, 2), (0x1100, 0x2f00, 1), (0x2f00, 0x4000, 3)]
        );
        assert_eq!(t.bytes(), 0x4000 - 0x500);
        // Removal across several entries: dropped bytes, remainders on both sides.
        assert_eq!(t.remove_range(0x1000, 0x3000), 0x2000);
        assert_eq!(t.hit_range(0x1000, 0x3000), None);
        assert_eq!(t.hit_range(0xfff, 0x1000), Some(4));
        assert_eq!(t.hit_range(0x3000, 0x3001), Some(3));
        assert_eq!(t.remove_range(0x8000, 0x9000), 0);
        assert_eq!(t.hit_range(0x4000, 0x5000), None);
        assert_eq!(t.hit_range(0x0, 0x501), Some(4));
    }

    /// The writer-only twin of [`dispatch_segment`]'s op: writes `[lo, lo + n)`, reads nothing.
    fn writer_segment(lo: u64, n: u64) -> (ResolvedSegment, Op) {
        let (mut s, op) = dispatch_segment(false, false);
        s.accesses[0].range = GuestRange { address: lo, bytes: n };
        s.accesses[0].read = false;
        (s, op)
    }

    /// A reader of `[lo, lo + n)` that writes nothing.
    fn reader_segment(lo: u64, n: u64) -> (ResolvedSegment, Op) {
        let (mut s, op) = dispatch_segment(false, false);
        s.accesses[0].range = GuestRange { address: lo, bytes: n };
        s.accesses[0].write = false;
        (s, op)
    }

    /// An unbounded V# (record count all ones: 4 GiB by its range) is bound clamped to 256 MiB:
    /// a refused writer through it taints, and its rendered writes heal, those 256 MiB only;
    /// a reader past them is not refused for it.
    #[test]
    fn unbounded_vsharp_taint_is_its_binding_cap() {
        let reqs = Reqs::default();
        let n = &super::super::NoSeeds;
        let base = 0x10_0000_0000u64;
        let cap = psvi_record::bind::MAX_UNBOUNDED;
        let unbounded = |gpu_dependent: bool| {
            let (mut s, op) = dispatch_segment(gpu_dependent, false);
            let range = GuestRange { address: base, bytes: u64::from(u32::MAX) };
            s.buffers[0].vsharp = [base as u32, (base >> 32) as u32, u32::MAX, 0];
            s.buffers[0].range = range;
            s.accesses[0].range = range;
            s.accesses[0].read = gpu_dependent;
            (s, op)
        };
        let mut l = Lowering::new(LowerConfig::default());
        l.taint_carry = TaintCarry::Refuse;
        l.begin_frame(0);
        let (s, op) = unbounded(true);
        assert_eq!(l.push(&op_in(&s, &op), &Mem, &Facts, &reqs, n), Err(Refusal::GpuDependent));
        assert_eq!(l.tainted(base + cap - 1, base + cap), Some(1));
        assert_eq!(l.tainted(base + cap, base + 2 * cap), None);
        let (far, fop) = reader_segment(base + cap + 0x1000, 0x10);
        let got = l.push(&op_in(&far, &fop), &Mem, &Facts, &reqs, n);
        assert!(got.is_ok(), "{got:?}");
        l.preps.clear();
        let (near, nop) = reader_segment(base + 0x1000, 0x10);
        assert_eq!(l.push(&op_in(&near, &nop), &Mem, &Facts, &reqs, n), Err(Refusal::Upstream(1)));
        // Carried into the next frame: 256 MiB, healed whole by a rendered writer through it.
        l.begin_frame(1);
        assert_eq!(l.carry_last.bytes, cap);
        let (w, wop) = unbounded(false);
        let got = l.push(&op_in(&w, &wop), &Mem, &Facts, &reqs, n);
        assert!(got.is_ok(), "{got:?}");
        assert_eq!(l.carry_stats.healed_bytes, cap);
        assert_eq!(l.tainted(base, base + cap), None);
    }

    /// Carried taint: a refused op's writes stay tainted across frame starts until a rendered op
    /// writes them; readers in later frames are refused (`upstream-carried`). Off: the
    /// harness's per-frame model.
    #[test]
    fn carried_taint_outlives_the_frame_until_written() {
        let reqs = Reqs::default();
        let n = &super::super::NoSeeds;
        for mode in [TaintCarry::Off, TaintCarry::Refuse] {
            let mut l = Lowering::new(LowerConfig::default());
            l.taint_carry = mode;
            l.begin_frame(0);
            // Frame 0: the producer of 0x2000..0x2100 is refused.
            let (s, op) = dispatch_segment(true, false);
            assert_eq!(l.push(&op_in(&s, &op), &Mem, &Facts, &reqs, n), Err(Refusal::GpuDependent));
            let (r, rop) = reader_segment(0x2000, 0x100);
            // Frames 1 and 2: frame start heals nothing.
            for f in 1..3 {
                l.begin_frame(f);
                let got = l.push(&op_in(&r, &rop), &Mem, &Facts, &reqs, n);
                if mode == TaintCarry::Off {
                    assert!(got.is_ok(), "{got:?}");
                    l.preps.clear();
                    continue;
                }
                assert_eq!(got, Err(Refusal::Carried(1)), "frame {f}");
                assert_eq!(l.carry_last, CarriedFrame { ranges: 1, bytes: 0x100, images: 0, all: false });
                assert_eq!(l.tainted(0x20ff, 0x2100), Some(1));
            }
            if mode == TaintCarry::Off {
                assert_eq!(l.carry_stats.refused, 0);
                assert_eq!(l.carry_last, CarriedFrame::default());
                continue;
            }
            assert_eq!(l.carry_stats.refused, 2);
            assert_eq!(l.stats.refused.get("upstream-carried"), Some(&2));
            // Frame 3: a rendered op writes 0x2000..0x2080; the rest stays carried.
            l.begin_frame(3);
            let (wr, wop) = writer_segment(0x2000, 0x80);
            l.push(&op_in(&wr, &wop), &Mem, &Facts, &reqs, n).unwrap();
            assert_eq!(l.carry_stats.healed_bytes, 0x80);
            let (r1, r1op) = reader_segment(0x2000, 0x40);
            assert!(l.push(&op_in(&r1, &r1op), &Mem, &Facts, &reqs, n).is_ok());
            let (r2, r2op) = reader_segment(0x2040, 0x80);
            assert_eq!(l.push(&op_in(&r2, &r2op), &Mem, &Facts, &reqs, n), Err(Refusal::Carried(1)));
            l.preps.clear();
            // Frame 4: the other half is written too: every reader renders again.
            l.begin_frame(4);
            assert_eq!(l.carry_last.bytes, 0x80);
            let (wr, wop) = writer_segment(0x2080, 0x80);
            l.push(&op_in(&wr, &wop), &Mem, &Facts, &reqs, n).unwrap();
            assert!(l.push(&op_in(&r, &rop), &Mem, &Facts, &reqs, n).is_ok());
            assert_eq!(l.tainted(0x2000, 0x2100), None);
            l.preps.clear();
            l.begin_frame(5);
            assert_eq!(l.carry_last, CarriedFrame::default());
        }
    }

    /// Within a frame the rule is unchanged: a rendered write after a refused one does not make
    /// the range valid for later readers of that frame; across the boundary it does (the
    /// rendered op wrote last).
    #[test]
    fn carried_taint_keeps_the_frame_rule() {
        let reqs = Reqs::default();
        let n = &super::super::NoSeeds;
        let mut l = Lowering::new(LowerConfig::default());
        l.taint_carry = TaintCarry::Refuse;
        l.begin_frame(0);
        let (s, op) = dispatch_segment(true, false);
        assert!(l.push(&op_in(&s, &op), &Mem, &Facts, &reqs, n).is_err());
        let (wr, wop) = writer_segment(0x2000, 0x100);
        l.push(&op_in(&wr, &wop), &Mem, &Facts, &reqs, n).unwrap();
        let (r, rop) = reader_segment(0x2000, 0x100);
        assert_eq!(l.push(&op_in(&r, &rop), &Mem, &Facts, &reqs, n), Err(Refusal::Upstream(1)));
        l.preps.clear();
        l.begin_frame(1);
        assert_eq!(l.carry_last.ranges, 0);
        assert!(l.push(&op_in(&r, &rop), &Mem, &Facts, &reqs, n).is_ok());
        // A host that drops a prepared op refuses it: its writes are carried again.
        l.preps.clear();
        l.begin_frame(2);
        l.push(&op_in(&wr, &wop), &Mem, &Facts, &reqs, n).unwrap();
        let _ = l.refuse_host(&op_in(&wr, &wop), "pipeline not compiled yet".into());
        l.preps.clear();
        l.begin_frame(3);
        assert_eq!(l.carry_last.bytes, 0x100);
        assert_eq!(l.push(&op_in(&r, &rop), &Mem, &Facts, &reqs, n), Err(Refusal::Carried(1)));
    }

    /// Indirect records a refused op of an earlier frame should have written refuse the
    /// indirect op (the fixed-function reads are exact reads).
    #[test]
    fn carried_indirect_records_refuse_the_op() {
        let reqs = Reqs::default();
        let n = &super::super::NoSeeds;
        let mut l = Lowering::new(LowerConfig::default());
        l.taint_carry = TaintCarry::Refuse;
        l.begin_frame(0);
        let (mut s, op) = dispatch_segment(true, false);
        s.accesses[0].range = GuestRange { address: 0x3000, bytes: 64 };
        assert!(l.push(&op_in(&s, &op), &Mem, &Facts, &reqs, n).is_err());
        l.begin_frame(1);
        let (s2, op2) = dispatch_segment(false, true);
        assert_eq!(l.push(&op_in(&s2, &op2), &Mem, &Facts, &reqs, n), Err(Refusal::Carried(1)));
    }

    /// Observe counts carried hits without refusing; reported CPU writes heal their range
    /// (the arena takes guest memory's bytes there), host-provided bytes heal.
    #[test]
    fn carried_taint_observe_and_host_writes() {
        let reqs = Reqs::default();
        let n = &super::super::NoSeeds;
        let (s, op) = dispatch_segment(true, false);
        let (r, rop) = reader_segment(0x2000, 0x100);
        let mut l = Lowering::new(LowerConfig::default());
        l.taint_carry = TaintCarry::Observe;
        l.begin_frame(0);
        assert!(l.push(&op_in(&s, &op), &Mem, &Facts, &reqs, n).is_err());
        l.begin_frame(1);
        assert!(l.push(&op_in(&r, &rop), &Mem, &Facts, &reqs, n).is_ok());
        assert_eq!((l.carry_stats.refused, l.carry_stats.unrefused), (0, 1));
        assert_eq!(l.carry_last.bytes, 0x100);
        assert_eq!(l.tainted(0x2000, 0x2100), None, "observe: hosts are not told");
        assert_eq!(l.carry_stats.examples.len(), 1);

        let mut l = Lowering::new(LowerConfig::default());
        l.taint_carry = TaintCarry::Refuse;
        l.begin_frame(0);
        assert!(l.push(&op_in(&s, &op), &Mem, &Facts, &reqs, n).is_err());
        l.begin_frame(1);
        l.memory_changed(0x2000, 0x2010);
        assert_eq!(l.tainted(0x2000, 0x2010), None);
        assert_eq!(l.tainted(0x2010, 0x2011), Some(1));
        assert_eq!(l.carry_stats.healed_cpu_bytes, 0x10);
        assert_eq!(l.push(&op_in(&r, &rop), &Mem, &Facts, &reqs, n), Err(Refusal::Carried(1)));
        l.host_provided(0x2010, 0x2100);
        assert_eq!(l.carry_stats.healed_host_bytes, 0xf0);
        assert!(l.push(&op_in(&r, &rop), &Mem, &Facts, &reqs, n).is_ok());
    }

    /// Wildcard reads (page table) of carried taint: counted under `refuse`, refused under
    /// `strict`; page-table writes are carried only under `strict`.
    #[test]
    fn carried_taint_wildcards() {
        let reqs = Reqs::default();
        let n = &super::super::NoSeeds;
        let (s, op) = dispatch_segment(true, false);
        let (mut pt, ptop) = reader_segment(0x9000, 0x10);
        pt.accesses[0].usage = psvi_ir::resolved::AccessUsage::PageTable;
        let (mut ptw, ptwop) = dispatch_segment(true, false);
        ptw.accesses[0].usage = psvi_ir::resolved::AccessUsage::PageTable;
        for mode in [TaintCarry::Refuse, TaintCarry::Strict] {
            let mut l = Lowering::new(LowerConfig::default());
            l.taint_carry = mode;
            l.begin_frame(0);
            assert!(l.push(&op_in(&s, &op), &Mem, &Facts, &reqs, n).is_err());
            l.begin_frame(1);
            let got = l.push(&op_in(&pt, &ptop), &Mem, &Facts, &reqs, n);
            l.preps.clear();
            if mode == TaintCarry::Strict {
                assert_eq!(got, Err(Refusal::Carried(1)));
            } else {
                assert!(got.is_ok(), "{got:?}");
                assert_eq!(l.carry_stats.unrefused_wildcard, 1);
            }
            // A refused page-table writer.
            assert!(l.push(&op_in(&ptw, &ptwop), &Mem, &Facts, &reqs, n).is_err());
            l.begin_frame(2);
            assert_eq!(l.carry_last.all, mode == TaintCarry::Strict);
            assert_eq!(l.carry_stats.page_table_dropped, u64::from(mode != TaintCarry::Strict));
        }
    }

    /// [`Facts`] with address writes.
    struct AddrFacts;
    impl ModuleSource for AddrFacts {
        fn facts(&self, id: u64) -> Option<Arc<BindFacts>> {
            let mut f = Arc::unwrap_or_clone(Facts.facts(id)?);
            f.has_address_writes = true;
            Some(Arc::new(f))
        }
    }

    /// A refused (GPU-dependent) dispatch writing 0x2000..0x2100 through its V# whose stage
    /// resolve marked as a page-table writer (`page_table`; the stage-level range-less access).
    fn pt_writer_segment(module: Option<u64>, page_table: PageTableUse) -> (ResolvedSegment, Op) {
        let (mut s, op) = dispatch_segment(true, false);
        s.stages[0].page_table = page_table;
        s.stages[0].module.module_id = module;
        s.accesses.push(GuestAccess {
            range: GuestRange::default(),
            read: true,
            write: true,
            usage: psvi_ir::resolved::AccessUsage::PageTable,
            stages: shader::COMPUTE,
            host_only: false,
            image: None,
        });
        if let ResolvedKind::Dispatch(w) = &mut s.ops[0].kind {
            w.accesses = Span32::new(0, 2);
        }
        (s, op)
    }

    /// (a) A refused page-table writer whose module is known not to write through device
    /// addresses taints only its bound range: a reader of other memory renders; (b) a reader
    /// of the tainted range is refused.
    #[test]
    fn bounded_page_table_writer_taints_its_ranges_only() {
        let reqs = Reqs::default();
        let n = &super::super::NoSeeds;
        let (other, oop) = reader_segment(0x9000, 0x10);
        let (hit, hop) = reader_segment(0x20f0, 0x20);
        for pt in [PageTableUse::Unknown, PageTableUse::ReadWrite] {
            let (s, op) = pt_writer_segment(Some(9), pt);
            let mut l = Lowering::new(LowerConfig::default());
            l.begin_frame(0);
            assert_eq!(l.push(&op_in(&s, &op), &Mem, &Facts, &reqs, n), Err(Refusal::GpuDependent));
            assert_eq!(l.ptw_stats, PtwStats { bounded: 1, ..Default::default() });
            assert_eq!(l.page_table_writes(&s, s.ops[0].kind.shader_work().unwrap()), PageTableWrites::Excluded);
            assert_eq!(l.tainted(0x9000, 0x9010), None);
            assert_eq!(l.tainted(0x2000, 0x2001), Some(1));
            let got = l.push(&op_in(&other, &oop), &Mem, &Facts, &reqs, n);
            assert!(got.is_ok(), "{got:?}");
            l.preps.clear();
            assert_eq!(l.push(&op_in(&hit, &hop), &Mem, &Facts, &reqs, n), Err(Refusal::Upstream(1)));
        }
    }

    /// (c) Unbounded page-table writes keep the old rule (all memory tainted) and are counted
    /// by cause: address writes, no module, no facts, a stray descriptor; with the bound off a
    /// bounded writer taints all memory too (and is still counted as bounded).
    #[test]
    fn unbounded_page_table_writer_taints_all_memory() {
        struct NoFacts;
        impl ModuleSource for NoFacts {
            fn facts(&self, _: u64) -> Option<Arc<BindFacts>> {
                None
            }
        }
        let reqs = Reqs::default();
        let n = &super::super::NoSeeds;
        let (other, oop) = reader_segment(0x9000, 0x10);
        let (addr, aop) = pt_writer_segment(Some(9), PageTableUse::ReadWrite);
        let (nomod, nop) = pt_writer_segment(None, PageTableUse::Unknown);
        let (nofacts, fop) = pt_writer_segment(Some(9), PageTableUse::Unknown);
        // A range-less written access beside a stage without page-table writes: a V# the walk
        // could not place.
        let (stray, sop) = pt_writer_segment(Some(9), PageTableUse::None);
        let cases: [(&ResolvedSegment, &Op, &dyn ModuleSource, PtwStats); 4] = [
            (&addr, &aop, &AddrFacts, PtwStats { address_writes: 1, ..Default::default() }),
            (&nomod, &nop, &Facts, PtwStats { no_module: 1, ..Default::default() }),
            (&nofacts, &fop, &NoFacts, PtwStats { no_facts: 1, ..Default::default() }),
            (&stray, &sop, &Facts, PtwStats { stray: 1, ..Default::default() }),
        ];
        for (s, op, facts, stats) in cases {
            let mut l = Lowering::new(LowerConfig::default());
            l.begin_frame(0);
            assert!(l.push(&op_in(s, op), &Mem, facts, &reqs, n).is_err());
            assert_eq!(l.ptw_stats, stats);
            assert_eq!(l.ptw_stats.unbounded(), 1);
            assert_eq!(l.tainted(0x9000, 0x9010), Some(1));
            assert_eq!(l.push(&op_in(&other, &oop), &Mem, &Facts, &reqs, n), Err(Refusal::Upstream(1)));
        }
        let (s, op) = pt_writer_segment(Some(9), PageTableUse::Unknown);
        let mut l = Lowering::new(LowerConfig::default());
        l.ptw_bound = false;
        l.begin_frame(0);
        assert!(l.push(&op_in(&s, &op), &Mem, &Facts, &reqs, n).is_err());
        assert_eq!(l.ptw_stats.bounded, 1);
        assert_eq!(l.push(&op_in(&other, &oop), &Mem, &Facts, &reqs, n), Err(Refusal::Upstream(1)));
    }

    /// Module facts from the host's records ([`Lowering::note_module_facts`]) bound a page-table
    /// writer refused before lowering (`refuse_host`: the lowering never saw its module):
    /// (a) a store record without address writes bounds it; (b) a live-emitted module's fact
    /// counts once the host has it (served), before that the op stays `no_facts`; (c) no
    /// record keeps `no_facts`; (d) a record with address writes stays unbounded.
    #[test]
    fn host_module_records_bound_page_table_writers_refused_before_lowering() {
        let reqs = Reqs::default();
        let n = &super::super::NoSeeds;
        let (other, oop) = reader_segment(0x9000, 0x10);
        let (s, op) = pt_writer_segment(Some(9), PageTableUse::Unknown);
        let w = *s.ops[0].kind.shader_work().unwrap();
        // Each refusal in a frame of its own (the frame's taint starts empty).
        let refuse = |l: &mut Lowering| {
            l.begin_frame(l.stats.frames as u32);
            let _ = l.refuse_host(&op_in(&s, &op), "test".into());
            l.tainted(0x9000, 0x9010)
        };
        // (a) Store record.
        let mut l = Lowering::new(LowerConfig::default());
        l.note_module_facts(&s, &w, |m| (m == 9).then_some(false));
        assert_eq!(refuse(&mut l), None);
        assert_eq!(l.ptw_stats, PtwStats { bounded: 1, ..Default::default() });
        assert_eq!(l.tainted(0x2000, 0x2001), Some(1));
        let got = l.push(&op_in(&other, &oop), &Mem, &Facts, &reqs, n);
        assert!(got.is_ok(), "{got:?}");
        l.preps.clear();
        // (b) Live-emitted module: unknown until served, then bounded.
        let served = std::cell::Cell::new(false);
        let lookup = |m: u64| (m == 9 && served.get()).then_some(false);
        let mut l = Lowering::new(LowerConfig::default());
        l.note_module_facts(&s, &w, lookup);
        assert_eq!(refuse(&mut l), Some(1));
        assert_eq!(l.ptw_stats.no_facts, 1);
        served.set(true);
        l.note_module_facts(&s, &w, lookup);
        assert_eq!(refuse(&mut l), None);
        assert_eq!(l.ptw_stats.bounded, 1);
        // (c) No record.
        let mut l = Lowering::new(LowerConfig::default());
        l.note_module_facts(&s, &w, |_| None);
        assert_eq!(refuse(&mut l), Some(1));
        assert_eq!(l.ptw_stats, PtwStats { no_facts: 1, ..Default::default() });
        // (d) Address writes.
        let mut l = Lowering::new(LowerConfig::default());
        l.note_module_facts(&s, &w, |_| Some(true));
        assert_eq!(refuse(&mut l), Some(1));
        assert_eq!(l.ptw_stats, PtwStats { address_writes: 1, ..Default::default() });
    }

    /// (d) Carried taint respects the same bound: a bounded refused page-table writer carries
    /// only its ranges (even under `strict`), an unbounded one carries all memory under
    /// `strict` as before.
    #[test]
    fn carried_taint_respects_the_page_table_bound() {
        let reqs = Reqs::default();
        let n = &super::super::NoSeeds;
        let (other, oop) = reader_segment(0x9000, 0x10);
        let (hit, hop) = reader_segment(0x2000, 0x10);
        let (s, op) = pt_writer_segment(Some(9), PageTableUse::Unknown);
        for mode in [TaintCarry::Refuse, TaintCarry::Strict] {
            let mut l = Lowering::new(LowerConfig::default());
            l.taint_carry = mode;
            l.begin_frame(0);
            assert!(l.push(&op_in(&s, &op), &Mem, &Facts, &reqs, n).is_err());
            l.begin_frame(1);
            assert_eq!(l.carry_last, CarriedFrame { ranges: 1, bytes: 0x100, images: 0, all: false });
            let got = l.push(&op_in(&other, &oop), &Mem, &Facts, &reqs, n);
            assert!(got.is_ok(), "{mode:?}: {got:?}");
            l.preps.clear();
            assert_eq!(l.push(&op_in(&hit, &hop), &Mem, &Facts, &reqs, n), Err(Refusal::Carried(1)));
        }
        let mut l = Lowering::new(LowerConfig::default());
        l.taint_carry = TaintCarry::Strict;
        l.begin_frame(0);
        assert!(l.push(&op_in(&s, &op), &Mem, &AddrFacts, &reqs, n).is_err());
        l.begin_frame(1);
        assert!(l.carry_last.all);
        assert_eq!(l.push(&op_in(&other, &oop), &Mem, &Facts, &reqs, n), Err(Refusal::Carried(1)));
    }

    #[test]
    fn taint_carry_parses() {
        assert_eq!(TaintCarry::parse(None), Ok(TaintCarry::Refuse));
        assert_eq!(TaintCarry::parse(Some("1")), Ok(TaintCarry::Refuse));
        assert_eq!(TaintCarry::parse(Some("0")), Ok(TaintCarry::Observe));
        assert_eq!(TaintCarry::parse(Some("strict")), Ok(TaintCarry::Strict));
        assert_eq!(TaintCarry::parse(Some("off")), Ok(TaintCarry::Off));
        assert!(TaintCarry::parse(Some("yes")).is_err());
    }

    /// The arena takes a quarter of the device's room, between 1 and 4 GiB, and the regions
    /// fit in it.
    #[test]
    fn arena_sized_from_the_device() {
        const M: u64 = 1 << 20;
        // 16 GiB card with the desktop (l2_texcache1: budget 14,780 MiB).
        assert_eq!(arena_max_for_device(14_780 * M), 14_780 * M / 4);
        assert_eq!(arena_max_for_device(32_768 * M), ARENA_MAX_BYTES);
        assert_eq!(arena_max_for_device(2_048 * M), ARENA_MIN_BYTES);
        assert_eq!(arena_max_for_device(0), ARENA_MAX_BYTES);
        // The live defaults (3,264 MiB persistent, 2 x 384 MiB frame) shrink the persistent
        // region to what is left of the budget.
        let mut l = Lowering::new(LowerConfig::default());
        let total = arena_max_for_device(14_780 * M);
        l.configure_arena_max(3_264 * M, 384 * M, total);
        let cap = l.arena.capacity().unwrap();
        assert!(cap <= total - 64 * M + (128 << 10), "{cap} > {total}");
        assert!(cap >= total - 64 * M - (128 << 10), "{cap} < {total}");
        assert_eq!(l.arena.frame_capacity(), Some(384 * M));
    }

    /// A nearly full frame region refuses the next op (no unit failing at upload time).
    #[test]
    fn full_frame_region_refuses_the_op() {
        let reqs = Reqs::default();
        let mut l = Lowering::new(LowerConfig::default());
        l.configure_arena(4 << 20, 1 << 20);
        l.begin_frame(0);
        let (s, op) = dispatch_segment(false, false);
        l.arena.put(&vec![0u8; 15 << 16]);
        let r = l.push(&op_in(&s, &op), &Mem, &Facts, &reqs, &super::super::NoSeeds);
        assert!(matches!(r, Err(Refusal::Lower(ref m)) if m.contains("frame region full")), "{r:?}");
    }

    /// `taint_carry_frames = Some(1)`: a refused op's carried taint reaches the next frame
    /// and expires at the one after; unset it stays until written.
    #[test]
    fn carried_taint_expires_after_its_frames() {
        let (s, op) = dispatch_segment(false, false);
        for (frames, at2) in [(Some(1), false), (None, true)] {
            let mut l = Lowering::new(LowerConfig::default());
            l.taint_carry = TaintCarry::Refuse;
            l.taint_carry_frames = frames;
            l.begin_frame(0);
            let _ = l.refuse_host(&op_in(&s, &op), "test".into());
            assert!(l.tainted(0x2000, 0x2001).is_some());
            l.begin_frame(1);
            assert!(l.tainted(0x2000, 0x2001).is_some(), "{frames:?}: carried into frame 1");
            l.begin_frame(2);
            assert_eq!(l.tainted(0x2000, 0x2001).is_some(), at2, "{frames:?}: frame 2");
            if frames.is_some() {
                assert_eq!(l.carry_stats.expired_bytes, 256);
                assert!(l.carried_born.is_empty());
            }
        }
    }

    /// `taint_carry_frames = Some(1)`: consequences are as old as their root. A reader refused
    /// for the root's carried taint in frame 1, and an op the host refuses there as a
    /// consequence of it, taint their writes for frame 1 only: at frame 2 the whole chain
    /// expired (before: born in frame 1, they were carried into frame 2 and their readers
    /// re-tainted frame 3, and so on).
    #[test]
    fn consequences_expire_with_their_root() {
        let reqs = Reqs::default();
        let n = &super::super::NoSeeds;
        let mut l = Lowering::new(LowerConfig::default());
        l.taint_carry = TaintCarry::Refuse;
        l.taint_carry_frames = Some(1);
        l.consequence_age = true;
        l.begin_frame(0);
        // Frame 0: the root (tag 1) is refused; it writes 0x2000..0x2100.
        let (s, op) = dispatch_segment(false, false);
        let _ = l.refuse_host(&op_in(&s, &op), "root".into());
        l.begin_frame(1);
        // Frame 1: a reader of the carried taint (tag 2) is refused for it.
        let (r, rop) = reader_segment(0x2000, 0x100);
        let got = l.push(&OpIn { tag: 2, ..op_in(&r, &rop) }, &Mem, &Facts, &reqs, n);
        assert_eq!(got, Err(Refusal::Carried(1)));
        assert_eq!(l.carried_born.get(&2), l.carried_born.get(&1));
        // A consequence the host found (deferred resolve: the piece the root wrote) writes
        // 0x5000..0x5100; an original root of frame 1 writes 0x7000..0x7100.
        let (w, wop) = writer_segment(0x5000, 0x100);
        let _ = l.refuse_host_consequence(&OpIn { tag: 3, ..op_in(&w, &wop) }, "consequence".into(), Some(1));
        let (w2, w2op) = writer_segment(0x7000, 0x100);
        let _ = l.refuse_host(&OpIn { tag: 4, ..op_in(&w2, &w2op) }, "new root".into());
        assert_eq!(l.carried_born.get(&3), l.carried_born.get(&1));
        assert_ne!(l.carried_born.get(&4), l.carried_born.get(&1));
        assert!(l.tainted(0x5000, 0x5001).is_some());
        // Frame 2: the root's chain expired; the new root's taint is carried one frame more.
        l.begin_frame(2);
        assert!(l.tainted(0x2000, 0x2001).is_none());
        assert!(l.tainted(0x5000, 0x5001).is_none(), "the consequence expired with its root");
        assert_eq!(l.tainted(0x7000, 0x7001), Some(4));
        let (r2, r2op) = reader_segment(0x5000, 0x100);
        assert!(l.push(&OpIn { tag: 5, ..op_in(&r2, &r2op) }, &Mem, &Facts, &reqs, n).is_ok());
        // A host refusal without a producer is an original root of its own frame.
        l.preps.clear();
        let _ = l.refuse_host_consequence(&OpIn { tag: 6, ..op_in(&w, &wop) }, "own".into(), None);
        l.begin_frame(3);
        assert_eq!(l.tainted(0x5000, 0x5001), Some(6));
        l.begin_frame(4);
        assert!(l.tainted(0x5000, 0x5001).is_none());
        // Off (the default): a consequence is born at its own refusal and outlives its root.
        let mut l = Lowering::new(LowerConfig::default());
        l.taint_carry = TaintCarry::Refuse;
        l.taint_carry_frames = Some(1);
        l.begin_frame(0);
        let _ = l.refuse_host(&op_in(&s, &op), "root".into());
        l.begin_frame(1);
        let _ = l.refuse_host_consequence(&OpIn { tag: 3, ..op_in(&w, &wop) }, "consequence".into(), Some(1));
        l.begin_frame(2);
        assert!(l.tainted(0x2000, 0x2001).is_none());
        assert_eq!(l.tainted(0x5000, 0x5001), Some(3));
    }

    /// USE_THREAD_DIMENSIONS: the groups covering the threads are launched and capped, as the
    /// reference does (gold-1b op 1875, 311x311x53 threads, was refused "over the cap" as
    /// 5.1M groups and tainted all memory as a page-table writer).
    #[test]
    fn thread_dimension_dispatches_launch_groups() {
        assert_eq!(thread_groups([311, 311, 53], [8, 8, 1]), [39, 39, 53]);
        assert_eq!(thread_groups([64, 1, 1], [64, 1, 1]), [1, 1, 1]);
        assert_eq!(thread_groups([65, 0, 1], [64, 0, 0]), [2, 0, 1], "size 0 counts as 1");
        assert_eq!(thread_groups([u32::MAX, 1, 1], [3, 1, 1]), [u32::MAX / 3, 1, 1]);
        assert_eq!(thread_groups([311, 311, 53], [0; 3]), [311, 311, 53], "sizes unknown");
        let reqs = Reqs::default();
        let n = &super::super::NoSeeds;
        let (s, _) = dispatch_segment(false, false);
        let op = Op::Dispatch(DispatchRecord {
            packet: 0x10,
            kind: DispatchKind::Direct { x: 311, y: 311, z: 53 },
            initiator: 1 << 5,
            snapshot: SnapshotId(1),
            user_data: Default::default(),
        });
        let mut l = Lowering::new(LowerConfig::default());
        l.begin_frame(0);
        let r = l.push(&op_in(&s, &op), &Mem, &Facts, &reqs, n);
        assert!(matches!(r, Err(Refusal::Lower(ref m)) if m.contains("over the cap")), "sizes unknown: {r:?}");
        let mut l = Lowering::new(LowerConfig::default());
        l.begin_frame(0);
        let regs = RegFacts { num_threads: [8, 8, 1], ..RegFacts::default() };
        l.push(&OpIn { regs, ..op_in(&s, &op) }, &Mem, &Facts, &reqs, n).unwrap();
        assert_eq!(l.preps.last().and_then(|p| p.dispatch), Some([39, 39, 53]));
    }

    /// An indirect dispatch whose thread dimensions (read from guest memory: `Mem` holds
    /// 0x01010101 words) are over the caps is a consequence of the refused producer of its
    /// arguments, also once that producer's carried taint expired and nothing rendered over the
    /// arguments since (l2_heapsafe1: 304 such roots with float-looking group counts); without
    /// such a producer it is a root that names the arguments' address.
    #[test]
    fn dims_over_the_cap_blame_the_arguments_producer() {
        let reqs = Reqs::default();
        let n = &super::super::NoSeeds;
        let reader = || {
            let (s, _) = dispatch_segment(false, true);
            let op = Op::Dispatch(DispatchRecord {
                packet: 0x10,
                kind: DispatchKind::IndirectAddress { address: 0x3000 },
                initiator: 1 << 5,
                snapshot: SnapshotId(1),
                user_data: Default::default(),
            });
            (s, op)
        };
        let (w, wop) = writer_segment(0x3000, 0x100);
        let fresh = || {
            let mut l = Lowering::new(LowerConfig::default());
            l.thread_dims_from_memory = true;
            l.taint_carry = TaintCarry::Refuse;
            l.taint_carry_frames = Some(1);
            l.begin_frame(0);
            l
        };
        // No producer: a root of its own.
        let mut l = fresh();
        let (s, op) = reader();
        let r = l.push(&OpIn { tag: 2, ..op_in(&s, &op) }, &Mem, &Facts, &reqs, n);
        assert!(
            matches!(r, Err(Refusal::Lower(ref m)) if m.contains("over the cap") && m.contains("0x3000")),
            "{r:?}"
        );
        assert_eq!((l.stats.dims_over_cap, l.stats.dims_over_cap_upstream), (1, 0));
        // The producer (tag 7) refused in frame 0: carried into frame 1, expired at frame 2.
        for heal in [false, true] {
            let mut l = fresh();
            let _ = l.refuse_host(&OpIn { tag: 7, ..op_in(&w, &wop) }, "root".into());
            l.begin_frame(1);
            let r = l.push(&OpIn { tag: 2, ..op_in(&s, &op) }, &Mem, &Facts, &reqs, n);
            assert_eq!(r, Err(Refusal::Carried(7)));
            let mut l = fresh();
            let _ = l.refuse_host(&OpIn { tag: 7, ..op_in(&w, &wop) }, "root".into());
            l.begin_frame(1);
            l.begin_frame(2);
            assert!(l.tainted(0x3000, 0x3001).is_none(), "expired");
            if heal {
                // A rendered writer of the arguments: the old refusal no longer explains them.
                l.push(&OpIn { tag: 8, ..op_in(&w, &wop) }, &Mem, &Facts, &reqs, n).unwrap();
            }
            let r = l.push(&OpIn { tag: 2, ..op_in(&s, &op) }, &Mem, &Facts, &reqs, n);
            if heal {
                assert!(matches!(r, Err(Refusal::Lower(_))), "{r:?}");
                assert_eq!(l.stats.dims_over_cap_upstream, 0);
            } else {
                assert_eq!(r, Err(Refusal::Carried(7)));
                assert_eq!(l.stats.dims_over_cap_upstream, 1);
            }
        }
    }

    /// `PSVI_RENDER_THREAD_DIMS` (live host and offline replay): arena by default; `gpu` keeps
    /// the ops indirect; the argument address only of indirect ops with initiator bit 5.
    #[test]
    fn thread_dims_source_and_address() {
        use super::{ThreadDimsSource as S, dims_words, indirect_thread_dims_address as addr};
        assert_eq!(S::from_value(None), S::Arena);
        assert_eq!(S::from_value(Some("x")), S::DEFAULT);
        assert_eq!(S::from_value(Some("guest")), S::Guest);
        assert_eq!(S::from_value(Some("gpu")), S::Gpu);
        assert!(S::Arena.direct() && S::Arena.reads_arena());
        assert!(S::Guest.direct() && !S::Guest.reads_arena());
        assert!(!S::Gpu.direct() && !S::Gpu.reads_arena());
        // `device`: kept indirect; the host reads back only for ops the GPU cannot feed.
        assert_eq!(S::from_value(Some("device")), S::Device);
        assert!(!S::Device.direct() && S::Device.reads_arena() && S::Device.device());
        assert!(!S::Arena.device() && !S::Gpu.device() && !S::Guest.device());
        for s in [S::Arena, S::Guest, S::Gpu, S::Device] {
            assert_eq!(S::from_value(Some(s.name())), s);
        }
        let d = |kind, initiator| {
            Op::Dispatch(DispatchRecord {
                packet: 0x10,
                kind,
                initiator,
                snapshot: SnapshotId(1),
                user_data: Default::default(),
            })
        };
        assert_eq!(addr(&d(DispatchKind::Indirect { base: 0x3000, offset: 0x40 }, 1 << 5)), Some(0x3040));
        assert_eq!(addr(&d(DispatchKind::IndirectAddress { address: 0x5000 }, 1 << 5 | 1)), Some(0x5000));
        assert_eq!(addr(&d(DispatchKind::IndirectAddress { address: 0x5002 }, 1 << 5)), None, "unaligned");
        assert_eq!(addr(&d(DispatchKind::Indirect { base: 0x3000, offset: 0x40 }, 1)), None, "group counts");
        assert_eq!(addr(&d(DispatchKind::Direct { x: 1, y: 1, z: 1 }, 1 << 5)), None);
        assert_eq!(dims_words(&[1, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 1]), Some([1, 2, 0x0100_0003]));
        assert_eq!(dims_words(&[0; 8]), None);
    }

    /// The GPU's argument words (`dims_from_gpu`, the host's arena readback) replace the guest
    /// read of an indirect thread-dimension dispatch: guest memory (`Mem`: 0x01010101 words)
    /// is over the caps, the GPU's [968, 1, 1] threads launch ceil(968 / 64) groups; it is
    /// taken by one op only, and words for another address are ignored.
    #[test]
    fn thread_dims_from_the_gpu_replace_the_guest_read() {
        let reqs = Reqs::default();
        let n = &super::super::NoSeeds;
        let (s, _) = dispatch_segment(false, true);
        let op = Op::Dispatch(DispatchRecord {
            packet: 0x10,
            kind: DispatchKind::Indirect { base: 0x3000, offset: 0x40 },
            initiator: 1 << 5,
            snapshot: SnapshotId(1),
            user_data: Default::default(),
        });
        let regs = RegFacts { num_threads: [64, 1, 1], ..RegFacts::default() };
        let mut l = Lowering::new(LowerConfig::default());
        l.thread_dims_from_memory = true;
        l.begin_frame(0);
        l.dims_from_gpu = Some((0x3040, [968, 1, 1]));
        l.push(&OpIn { tag: 1, regs, ..op_in(&s, &op) }, &Mem, &Facts, &reqs, n).unwrap();
        assert_eq!(l.preps.last().and_then(|p| p.dispatch), Some([16, 1, 1]));
        assert!(l.preps.last().is_some_and(|p| p.guard.is_none()), "dispatched directly");
        assert_eq!((l.stats.dims_from_gpu, l.stats.dims_from_gpu_differ), (1, 1));
        assert_eq!(l.dims_from_gpu, None, "taken by the op");
        // Not set again: the next op reads guest memory (over the cap).
        let r = l.push(&OpIn { tag: 2, regs, ..op_in(&s, &op) }, &Mem, &Facts, &reqs, n);
        assert!(matches!(r, Err(Refusal::Lower(ref m)) if m.contains("over the cap")), "{r:?}");
        // Words of another address are not this op's.
        l.dims_from_gpu = Some((0x3000, [968, 1, 1]));
        let r = l.push(&OpIn { tag: 3, regs, ..op_in(&s, &op) }, &Mem, &Facts, &reqs, n);
        // Over the cap again (a consequence of tag 2's refusal, whose writes it reads).
        assert_eq!(r, Err(Refusal::Upstream(2)));
        assert_eq!(l.stats.dims_from_gpu, 1);
        // Words equal to guest memory's are counted, not as differing.
        let mut l = Lowering::new(LowerConfig::default());
        l.thread_dims_from_memory = true;
        l.begin_frame(0);
        l.dims_from_gpu = Some((0x3040, [0x0101_0101; 3]));
        let _ = l.push(&OpIn { tag: 4, regs, ..op_in(&s, &op) }, &Mem, &Facts, &reqs, n);
        assert_eq!((l.stats.dims_from_gpu, l.stats.dims_from_gpu_differ), (1, 0));
    }

    /// [`Facts`] of a module translated with `KYTY_GPU_INDIRECT_THREAD_DIM=1`: it reads its
    /// thread extent from the extent binding.
    struct ExtentFacts;
    impl ModuleSource for ExtentFacts {
        fn facts(&self, id: u64) -> Option<Arc<BindFacts>> {
            let mut f = (*Facts.facts(id)?).clone();
            f.descriptor_mask |= 1 << pl::KIND_DISPATCH_THREAD_EXTENT;
            Some(Arc::new(f))
        }
    }

    /// [`Facts`] of a module that reads its thread extent from host-written shader data.
    struct ShaderDataFacts;
    impl ModuleSource for ShaderDataFacts {
        fn facts(&self, id: u64) -> Option<Arc<BindFacts>> {
            let mut f = (*Facts.facts(id)?).clone();
            f.dispatch_thread_dword = Some(1);
            Some(Arc::new(f))
        }
    }

    /// `device` with a module that never reads the thread extent (the title's world
    /// dispatches: no extent binding, no shader-data dword): the GPU feeds it the groups, no
    /// binding and no words needed.
    #[test]
    fn thread_dims_on_the_device_without_an_extent_reader_need_the_groups_only() {
        let reqs = Reqs::default();
        let n = &super::super::NoSeeds;
        let (s, _) = dispatch_segment(false, true);
        let op = thread_dims_op();
        let regs = RegFacts { num_threads: [64, 1, 1], ..RegFacts::default() };
        for facts in [None, Some(pl::PUSH_NO_START)] {
            struct F(Option<u32>);
            impl ModuleSource for F {
                fn facts(&self, id: u64) -> Option<Arc<BindFacts>> {
                    let mut f = (*Facts.facts(id)?).clone();
                    f.dispatch_thread_dword = self.0;
                    Some(Arc::new(f))
                }
            }
            let m = F(facts);
            let mut l = Lowering::new(LowerConfig::default());
            l.thread_dims_device = true;
            l.storage_align = 64; // no binding to place: any alignment
            l.begin_frame(0);
            let inp = OpIn { tag: 1, regs, ..op_in(&s, &op) };
            assert!(l.thread_dims_device_fed(&inp, &m));
            l.push(&inp, &Mem, &m, &reqs, n).unwrap();
            let p = l.preps.last().unwrap();
            assert!(matches!(p.guard.map(|g| g.job), Some(psvi_record::guard::GuardJob::ThreadDims { group_size: [64, 1, 1], .. })));
            assert!(p.descs.iter().all(|d| !matches!(d.kind, DescKind::Buffer { res: GUARD, .. })));
            assert_eq!((l.stats.dims_device, l.stats.dims_device_unbound, l.stats.dims_from_gpu), (1, 0, 0));
        }
    }

    fn thread_dims_op() -> Op {
        Op::Dispatch(DispatchRecord {
            packet: 0x10,
            kind: DispatchKind::Indirect { base: 0x3000, offset: 0x40 },
            initiator: 1 << 5,
            snapshot: SnapshotId(1),
            user_data: Default::default(),
        })
    }

    /// `PSVI_RENDER_THREAD_DIMS=device`: an indirect thread-dimension dispatch whose module has
    /// the extent binding is lowered with no words from the host (so no submit and wait): a
    /// `ThreadDims` guard job with the group size and the caps of `check_dispatch`, the guard
    /// dispatch recorded before the op, the op dispatched indirectly from its guard slot, its
    /// extent binding on the slot, and the slot declared as a storage read of the op (the
    /// planner's barrier: compute write -> indirect read + shader read). Guest memory's words
    /// (here over the cap) decide nothing.
    #[test]
    fn thread_dims_on_the_device_are_guarded_and_bound_to_the_slot() {
        use psvi_record::guard::GuardJob;
        let reqs = Reqs::default();
        let n = &super::super::NoSeeds;
        let (s, plain) = dispatch_segment(false, true);
        let op = thread_dims_op();
        let regs = RegFacts { num_threads: [64, 1, 1], ..RegFacts::default() };
        let mut l = Lowering::new(LowerConfig::default());
        l.thread_dims_device = true;
        l.begin_frame(0);
        // What the host asks before the op: fed by the GPU only with the extent binding.
        let inp = OpIn { tag: 5, regs, ..op_in(&s, &op) };
        assert!(l.thread_dims_device_fed(&inp, &ExtentFacts));
        assert!(!l.thread_dims_device_fed(&inp, &ShaderDataFacts), "extent in shader data: readback");
        assert!(!l.thread_dims_device_fed(&op_in(&s, &plain), &ExtentFacts), "group counts");
        // A plain guarded dispatch first, so the thread-dimension op gets slot 1.
        l.push(&op_in(&s, &plain), &Mem, &ExtentFacts, &reqs, n).unwrap();
        l.push(&inp, &Mem, &ExtentFacts, &reqs, n).unwrap();
        assert_eq!((l.stats.dims_device, l.stats.dims_device_unbound, l.stats.dims_from_gpu), (1, 0, 0));
        assert_eq!(l.stats.dims_over_cap, 0, "guest words are not judged on the CPU");
        let p = l.preps.last().unwrap();
        assert_eq!(p.dispatch, Some([0, 0, 0]));
        let g = p.guard.expect("guarded");
        assert_eq!(g.slot, 1);
        assert_eq!(g.source, (0x3040, 12));
        let GuardJob::ThreadDims { group_size, max, max_total, .. } = g.job else {
            panic!("{:?}", g.job)
        };
        assert_eq!(group_size, [64, 1, 1]);
        assert_eq!((max, u64::from(max_total)), ([rl::MAX_GROUPS_X, rl::MAX_GROUPS, rl::MAX_GROUPS], rl::MAX_TOTAL_GROUPS));
        // The job launches what the readback path would dispatch from the same words.
        for t in [[968, 1, 1], [64, 1, 1], [0, 1, 1], [1, 7, 3], [0x0101_0101; 3], [u32::MAX, 1, 1]] {
            let groups = thread_groups(t, regs.num_threads);
            let (v, e) = psvi_record::guard::predict(&g.job, [t[0], t[1], t[2], 0, 0]);
            match rl::check_dispatch(&groups) {
                Ok(()) => assert_eq!((v, &e[..3]), (psvi_record::guard::Verdict::Unchanged, &groups[..]), "{t:?}"),
                Err(_) => assert_eq!((v, e), (psvi_record::guard::Verdict::Zeroed, [0; 5]), "{t:?}"),
            }
        }
        let mut u = Unit::default();
        l.build_unit(n, &mut u);
        assert_eq!(u.needs.guard.len(), 2);
        let d: Vec<_> = u
            .ri
            .ops
            .iter()
            .filter_map(|o| match o {
                RecOp::Dispatch(d) => Some(d),
                _ => None,
            })
            .collect();
        // Fix-up (one guard dispatch over both slots: no op of the unit writes a record), then
        // the two indirect dispatches.
        assert_eq!(d.len(), 3);
        assert_eq!(d[0].pipeline, GUARD_PIPELINE_SLOT);
        assert_eq!(&u.ri.push[d[0].push.start as usize..][..2], &[0, 2], "slots 0 and 1");
        assert_eq!(d[1].args, DispatchArgs::Indirect { res: GUARD, offset: 0 });
        assert_eq!(d[2].args, DispatchArgs::Indirect { res: GUARD, offset: SLOT_BYTES });
        let descs = |d: &Dispatch| &u.ri.descs[d.descs.start as usize..][..d.descs.len as usize];
        let extent: Vec<_> = descs(d[2])
            .iter()
            .filter(|x| u32::from(x.binding) == pl::KIND_DISPATCH_THREAD_EXTENT)
            .collect();
        assert_eq!(extent.len(), 1);
        assert_eq!(
            extent[0].kind,
            DescKind::Buffer {
                res: GUARD,
                offset: SLOT_BYTES + psvi_record::guard::THREAD_EXTENT_BINDING_OFFSET,
                range: psvi_record::guard::THREAD_EXTENT_BINDING_BYTES,
            }
        );
        // The plain guarded dispatch of the same module keeps the private zero block.
        assert!(descs(d[1]).iter().all(|x| !matches!(x.kind, DescKind::Buffer { res: GUARD, .. })));
        // Plan accesses of the op: its slot as indirect arguments and as a storage read.
        let i = u.needs.op_info[1].op_index as usize;
        let slot_reads: Vec<Usage> = u
            .pi
            .op_accesses(&u.pi.ops[i])
            .iter()
            .filter(|a| a.res == GUARD)
            .map(|a| {
                assert_eq!(a.range, Range::Buffer { offset: SLOT_BYTES, len: SLOT_BYTES });
                assert_eq!(a.kind, AccessKind::Read);
                a.usage
            })
            .collect();
        assert_eq!(slot_reads, [Usage::Indirect, Usage::Storage]);
        // The unit records and plans: the fix-up's slot write is ordered before the dispatch.
        u.ri.validate(u.pi.ops.len()).unwrap();
        let mut plan = psvi_ir::plan::output::Plan::default();
        psvi_plan::Planner::new(plan_config()).plan(&u.pi, &mut plan).unwrap();
        assert!(!plan.nodes.is_empty());
    }

    /// An op of the unit writes the argument words: the guard runs right before the dispatch
    /// (after the writer), not in front of the unit.
    #[test]
    fn thread_dims_guard_runs_after_a_writer_of_the_counts_in_the_unit() {
        let reqs = Reqs::default();
        let n = &super::super::NoSeeds;
        let (s, _) = dispatch_segment(false, true);
        // A writer whose bound buffer holds the argument words (0x3040).
        let (mut w, wop) = writer_segment(0x3000, 0x100);
        w.buffers[0].vsharp[0] = 0x3000;
        w.buffers[0].range.address = 0x3000;
        let op = thread_dims_op();
        let mut l = Lowering::new(LowerConfig::default());
        l.thread_dims_device = true;
        l.begin_frame(0);
        l.push(&OpIn { tag: 1, ..op_in(&w, &wop) }, &Mem, &ExtentFacts, &reqs, n).unwrap();
        l.push(&OpIn { tag: 2, ..op_in(&s, &op) }, &Mem, &ExtentFacts, &reqs, n).unwrap();
        let mut u = Unit::default();
        l.build_unit(n, &mut u);
        assert_eq!(u.needs.guard_written, vec![true]);
        let pipes: Vec<bool> = u
            .ri
            .ops
            .iter()
            .filter_map(|o| match o {
                RecOp::Dispatch(d) => Some(d.pipeline == GUARD_PIPELINE_SLOT),
                _ => None,
            })
            .collect();
        assert_eq!(pipes, [false, true, false], "writer, fix-up, indirect dispatch");
    }

    /// `device` with a module that reads its extent from host-written shader data (no extent
    /// binding), or on a device whose storage alignment does not allow the slot binding: the
    /// op is rendered as `arena` renders it: dispatched directly with the words the host read
    /// back, else with guest memory's (here over the cap: refused).
    #[test]
    fn thread_dims_on_the_device_fall_back_to_the_readback() {
        let reqs = Reqs::default();
        let n = &super::super::NoSeeds;
        let (s, _) = dispatch_segment(false, true);
        let op = thread_dims_op();
        let regs = RegFacts { num_threads: [64, 1, 1], ..RegFacts::default() };
        let mut l = Lowering::new(LowerConfig::default());
        l.thread_dims_device = true;
        l.begin_frame(0);
        let r = l.push(&OpIn { tag: 1, regs, ..op_in(&s, &op) }, &Mem, &ShaderDataFacts, &reqs, n);
        assert!(matches!(r, Err(Refusal::Lower(ref m)) if m.contains("over the cap")), "{r:?}");
        assert_eq!((l.stats.dims_device, l.stats.dims_device_unbound, l.guard_slots), (0, 1, 0));
        assert_eq!(l.stats.dims_over_cap, 1);
        // The host's readback (it asked `thread_dims_device_fed` first): dispatched directly.
        let mut l = Lowering::new(LowerConfig::default());
        l.thread_dims_device = true;
        l.begin_frame(0);
        l.dims_from_gpu = Some((0x3040, [968, 1, 1]));
        l.push(&OpIn { tag: 1, regs, ..op_in(&s, &op) }, &Mem, &ShaderDataFacts, &reqs, n).unwrap();
        let p = l.preps.last().unwrap();
        assert_eq!((p.dispatch, p.guard.is_none()), (Some([16, 1, 1]), true));
        assert_eq!((l.stats.dims_from_gpu, l.stats.dims_device, l.stats.dims_device_unbound), (1, 0, 1));
        // A storage offset alignment over 32: no slot binding, the host reads back.
        let mut l = Lowering::new(LowerConfig::default());
        l.thread_dims_device = true;
        l.storage_align = 64;
        l.begin_frame(0);
        let inp = OpIn { tag: 1, regs, ..op_in(&s, &op) };
        assert!(!l.thread_dims_device_fed(&inp, &ExtentFacts));
        l.dims_from_gpu = Some((0x3040, [65, 1, 1]));
        l.push(&inp, &Mem, &ExtentFacts, &reqs, n).unwrap();
        let p = l.preps.last().unwrap();
        assert_eq!((p.dispatch, p.guard.is_none()), (Some([2, 1, 1]), true));
        assert_eq!((l.stats.dims_device, l.stats.dims_device_unbound), (0, 1));
        // The module's extent binding then holds the words (a private block, not a slot).
        assert!(p.descs.iter().any(|d| u32::from(d.binding) == pl::KIND_DISPATCH_THREAD_EXTENT
            && matches!(d.kind, DescKind::Buffer { res: ARENA, .. })));
        // `gpu` (kept indirect, no readback) with such a module on that device: refused, never
        // dispatched on an extent nobody wrote.
        let mut l = Lowering::new(LowerConfig::default());
        l.storage_align = 64;
        l.begin_frame(0);
        let r = l.push(&inp, &Mem, &ExtentFacts, &reqs, n);
        assert!(matches!(r, Err(Refusal::Lower(ref m)) if m.contains("alignment")), "{r:?}");
        assert_eq!(l.guard_slots, 0);
        // Switched off (`arena`, `guest`, `gpu`): the host is never told the GPU feeds the op.
        let l = Lowering::new(LowerConfig::default());
        assert!(!l.thread_dims_device_fed(&inp, &ExtentFacts));
    }

    /// An op whose own staging would overfill the frame region (here: a buffer that does not
    /// fit the extent region becomes a transient extent there) is refused as "frame region
    /// full" and gives its bytes back.
    #[test]
    fn op_overfilling_the_frame_region_is_refused_and_rolled_back() {
        let reqs = Reqs::default();
        let mut l = Lowering::new(LowerConfig::default());
        l.configure_arena(64 << 10, 1 << 20);
        l.begin_frame(0);
        let (mut s, op) = dispatch_segment(false, false);
        s.buffers[0].vsharp[2] = 512 << 10;
        s.buffers[0].range.bytes = 512 << 10;
        l.arena.put(&vec![0u8; 512 << 10]);
        let before = l.arena.bytes.len();
        let r = l.push(&op_in(&s, &op), &Mem, &Facts, &reqs, &super::super::NoSeeds);
        assert!(matches!(r, Err(Refusal::Lower(ref m)) if m.contains("frame region full")), "{r:?}");
        assert_eq!(l.arena.bytes.len(), before);
        assert!(l.arena.guest_copies().is_empty());
        assert_eq!(l.stats.frame_full_rolled_back, 1);
        assert!(l.stats.frame_full_rolled_back_bytes >= 512 << 10);
        // Its writes are tainted like any refused op's: a reader of them is upstream-missing.
        let (s2, op2) = dispatch_segment(false, false);
        let r = l.push(&op_in(&s2, &op2), &Mem, &Facts, &reqs, &super::super::NoSeeds);
        assert!(matches!(r, Err(Refusal::Upstream(_))), "{r:?}");
    }

    /// Texture-cache images invalidated while a unit is open are handed to the unit after the
    /// next built one (the open unit's ops may bind them), each once; the re-created image of
    /// the same surface is a new index retired on its own invalidation.
    #[test]
    fn invalidated_cache_images_retire_one_unit_late() {
        use super::super::tex::tests::{Zeros, req};
        let n = &super::super::NoSeeds;
        let mut l = Lowering::new(LowerConfig::default());
        l.begin_frame(0);
        let r = req(0x10_0000, 40, 10);
        let bind = |l: &mut Lowering| {
            let v = l.cache.image(&r, &mut l.arena, &Zeros, &[], &[], n).unwrap();
            (l.cache.views[v].image, v)
        };
        let mut u = Unit::default();
        // Unit 1: bind, then the CPU writes the texture.
        let (i0, v0) = bind(&mut l);
        l.memory_changed(0x10_0000, 0x10_0040);
        assert_eq!(l.cache_stats.invalidated, 1);
        let (i1, v1) = bind(&mut l);
        assert_ne!((i1, v1), (i0, v0));
        l.build_unit(n, &mut u);
        assert!(u.needs.cache_retired_images.is_empty() && u.needs.cache_retired_views.is_empty());
        assert_eq!(l.cache_images_alive(), 2);
        // Unit 2: the old image goes; the new one is invalidated while this unit is open.
        l.memory_changed(0x10_0000, 0x10_0040);
        l.build_unit(n, &mut u);
        assert_eq!(u.needs.cache_retired_images, vec![i0]);
        assert_eq!(u.needs.cache_retired_views, vec![v0]);
        assert!(l.cache.is_released(i0) && !l.cache.is_released(i1));
        assert_eq!((l.cache_stats.retired, l.cache_images_alive()), (1, 1));
        // Unit 3: the second image goes; unit 4: nothing left.
        l.build_unit(n, &mut u);
        assert_eq!(u.needs.cache_retired_images, vec![i1]);
        assert_eq!(u.needs.cache_retired_views, vec![v1]);
        assert_eq!((l.cache_stats.retired, l.cache_images_alive()), (2, 0));
        l.build_unit(n, &mut u);
        assert!(u.needs.cache_retired_images.is_empty());
        // GPU bytes read back over the texture invalidate the same way (nothing cached now).
        l.gpu_bytes_in_guest(0x10_0000, 0x10_0040);
        assert_eq!(l.cache_stats.invalidated, 2);
    }

    /// Over the cache budget, a built unit retires the least recently bound images that the
    /// current frame did not bind; they reach the device two units later like invalidated
    /// ones. Images of the current frame stay even over the budget (counted once per frame).
    #[test]
    fn cache_budget_evicts_least_recently_bound_images() {
        use super::super::tex::tests::{Zeros, req};
        let n = &super::super::NoSeeds;
        let mut l = Lowering::new(LowerConfig::default());
        let bind = |l: &mut Lowering, a: u64| {
            let v = l.cache.image(&req(a, 64, 64), &mut l.arena, &Zeros, &[], &[], n).unwrap();
            l.cache_touch(v);
            l.cache.views[v].image
        };
        let mut u = Unit::default();
        // 16 KiB each (64x64 RGBA8).
        l.begin_frame(0);
        let i0 = bind(&mut l, 0x10_0000);
        let i1 = bind(&mut l, 0x20_0000);
        l.build_unit(n, &mut u);
        l.begin_frame(1);
        let i2 = bind(&mut l, 0x30_0000);
        assert_eq!(bind(&mut l, 0x10_0000), i0, "hit: i0 bound again in frame 1");
        assert_eq!(l.cache_live_bytes, 3 * 16384);
        l.cache_budget = 2 * 16384;
        l.build_unit(n, &mut u);
        assert_eq!((l.cache_stats.evicted, l.cache_stats.evicted_bytes), (1, 16384));
        assert!(l.cache.is_retired(i1) && !l.cache.is_retired(i0) && !l.cache.is_retired(i2));
        assert_eq!(l.cache_live_bytes, 2 * 16384);
        assert!(u.needs.cache_retired_images.is_empty());
        l.build_unit(n, &mut u);
        l.build_unit(n, &mut u);
        assert_eq!(u.needs.cache_retired_images, vec![i1]);
        // Rebinding the evicted surface makes a new image; the frame's images exceed a tiny
        // budget and nothing of this frame is evicted.
        let i3 = bind(&mut l, 0x20_0000);
        assert_ne!(i3, i1);
        l.cache_budget = 1;
        l.build_unit(n, &mut u);
        assert_eq!(l.cache_stats.evicted, 1);
        assert_eq!(l.cache_stats.over_budget_frames, 1);
        l.build_unit(n, &mut u);
        assert_eq!(l.cache_stats.over_budget_frames, 1, "no rescan in the same frame");
        // Next frame: everything of frame 1 may go.
        l.begin_frame(2);
        l.build_unit(n, &mut u);
        assert_eq!(l.cache_stats.evicted, 4);
        assert_eq!(l.cache_live_bytes, 0);
    }

    /// A fast-cleared colour target sampled before it is bound as a colour target again: the
    /// clear materialises at the first texture use (textureCache.cpp MaterializeColorClear is
    /// on the binding path of textures too), once, and not when the metadata write is of the
    /// same unit.
    #[test]
    fn fast_cleared_target_clear_materialises_when_sampled() {
        use super::super::tex::tests::req;
        const META: u64 = 0x3_0000;
        const TADDR: u64 = 0x10_0000;
        struct Keys;
        impl ArenaAccess for Keys {
            fn read(&mut self, _offset: u64, bytes: u64) -> Option<Vec<u8>> {
                Some(vec![0; usize::try_from(bytes).unwrap()])
            }
            fn fill(&mut self, _offset: u64, _bytes: u64, _value: u8) {}
        }
        let n = &super::super::NoSeeds;
        let reqs = Reqs::default();
        let f = vk::Format::R8G8B8A8_UNORM;
        // A compute dispatch writing the metadata keys at META.
        let writer = |address: u64| {
            let (mut s, op) = dispatch_segment(false, false);
            s.buffers[0].vsharp[0] = address as u32;
            s.buffers[0].range.address = address;
            s.accesses[0].range.address = address;
            (s, op)
        };
        let mut l = Lowering::new(LowerConfig::default());
        l.begin_frame(0);
        let ti = l.target(TADDR, TADDR, 64, 64, f, true, (1, 0)).unwrap();
        l.target_dcc.insert(ti, (META, 0));
        let mut acc = Keys;
        let mut u = Unit::default();
        // Unit 1: the keys write.
        let (s, op) = writer(META);
        assert!(l.push(&op_in(&s, &op), &Mem, &Facts, &reqs, n).is_ok());
        l.build_unit_with(n, &mut u, Some(&mut acc));
        assert_eq!(l.dcc_cleared, 0, "nothing uses the target yet");
        // A texture sampling the target.
        let trefs = [TargetRef {
            address: TADDR,
            width: 64,
            height: 64,
            format: f,
            aspect: aspect::COLOR,
            layers: 1,
        }];
        let v = l
            .textures
            .image(&req(TADDR, 64, 64), &mut l.arena, &Mem, &trefs, &[], n)
            .expect("texture of the target");
        let ti_img = l.textures.views[v].image;
        assert_eq!(l.textures.images[ti_img].source, TexSource::Target(ti));
        // Unit 2: an op sampling it materialises the clear.
        let sample = |l: &mut Lowering, v: usize| {
            let (s, op) = writer(0x2000);
            assert!(l.push(&op_in(&s, &op), &Mem, &Facts, &reqs, n).is_ok());
            l.preps.last_mut().unwrap().views.push((v, 0));
        };
        sample(&mut l, v);
        l.build_unit_with(n, &mut u, Some(&mut acc));
        assert_eq!(l.dcc_cleared, 1, "clear materialised at the first texture use");
        let want = crate::render::clear::dcc_clear(f, 0, 0).unwrap();
        let res = l.targets[ti as usize].id;
        assert!(
            u.ri.ops.iter().any(|op| matches!(op, RecOp::Clear(c) if c.res == res && c.value == want)),
            "the clear op of the target: {:?}",
            u.ri.ops
        );
        // Unit 3: the metadata write was consumed, no second clear.
        sample(&mut l, v);
        l.build_unit_with(n, &mut u, Some(&mut acc));
        assert_eq!(l.dcc_cleared, 1, "keys expanded once");
    }
}
