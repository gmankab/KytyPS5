//! The RESOLVE stage's output contract (REVIEW-1 B1, S1, S2, S4, S6): what resolve hands to
//! plan (through the adapter in `psvi-backend`), record and compile.
//!
//! Unit: one [`ResolvedSegment`] per scan segment, holding one [`ResolvedOp`] per scan op
//! (**every** op, not only draws and dispatches: non-draw ops are first-class, see
//! [`ResolvedKind`]). Per-op variable-length data lives in flat tables of the segment and is
//! referenced by [`Span32`]s, so a worker can reuse one `ResolvedSegment` buffer (`clear`) with
//! no per-op allocation.
//!
//! # Who produces what
//! - **Non-draw ops** are a pure function of the scan op: [`ResolvedSegment::push_scan_op`]
//!   converts them (labels with address/value/width, drains, waits, events, cache actions,
//!   memory writes, flips, state resets, unsupported ranges). Resolve calls it for every op
//!   that is not a draw or dispatch.
//! - **Draws and dispatches**: resolve fills [`ShaderWork`]: stages (module id, program key,
//!   specialization reference, binding snapshot), access sets, uploads, and for draws the
//!   [`TargetSet`](RenderTargets) and the [`DrawState`].
//! - **Draw state decode** ([`DrawState`], the pipeline-key inputs): owned by the **resolve
//!   stage's serial pre-pass**, the only place that has all three inputs: scan's snapshot
//!   (clip control, topology, primitive restart, MSAA samples, alpha-to-mask, provoking vertex,
//!   polygon mode, blend registers), the resolved shaders' compiled info (export mapping ->
//!   write masks, alpha-blend source, PS sample shading, input control points, vertex input
//!   info) and the resolved render targets (view formats from render-target resolution).
//!   The register-only part is memoised per Raster / RenderTargets group version, so it costs
//!   nothing per op. `psvi-pipeline` builds its `GraphicsPipelineKey` from [`DrawState`]
//!   (`GraphicsKeyInputs` = `DrawState` + the stages' module ids).

use crate::id::{FrameIndex, OpId, Span32};
use crate::ops::{DataSource, Op, UnsupportedReason};
use crate::output::SegmentOutput;
use crate::reason::SafeReason;
use crate::state::SnapshotId;
use serde::{Deserialize, Serialize};

/// A guest byte range.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct GuestRange {
    pub address: u64,
    pub bytes: u64,
}

impl GuestRange {
    pub fn end(&self) -> u64 {
        self.address.saturating_add(self.bytes)
    }
    pub fn overlaps(&self, o: &GuestRange) -> bool {
        self.address < o.end() && o.address < self.end()
    }
}

/// Read / write / atomic use of a binding (as the translator's resource plan reports it).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct BindAccess {
    pub read: bool,
    pub written: bool,
    pub atomic: bool,
}

/// Identity of a guest image as the plan and the cache see it: base address, guest format,
/// extent and sample count. Two views of one image (different mip / layer windows) have the
/// same key; mips and layers are the access's sub-range.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize,
)]
pub struct ImageKey {
    pub address: u64,
    /// Guest data/number format (raw, as decoded by `psvi-desc`).
    pub format: u32,
    pub width: u32,
    pub height: u32,
    /// Depth or array layers.
    pub layers: u32,
    pub mips: u8,
    pub samples: u8,
    /// Guest tile mode (raw).
    pub tile_mode: u8,
}

/// Mip / layer window of an image access.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ImageWindow {
    pub mip_base: u8,
    pub mip_count: u8,
    pub layer_base: u16,
    pub layer_count: u16,
    /// Aspect bits (`plan::aspect`): colour, depth, stencil.
    pub aspects: u8,
}

/// Usage class of a guest access.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AccessUsage {
    /// Buffer through a V#, read-only (uniform-like / formatted loads).
    UniformBuffer,
    /// Buffer through a V#, written or atomically accessed.
    StorageBuffer,
    /// Image through a T#, sampled.
    Sampled,
    /// Image through a T#, storage (load/store/atomic).
    StorageImage,
    Vertex,
    Index,
    /// Indirect draw/dispatch arguments (read by the command processor, class C: GPU-written;
    /// stays on the GPU, ARCHITECTURE §7).
    IndirectArgs,
    /// Unknown guest memory reached through the address page table (wildcard).
    PageTable,
    /// Any image of the bindless image array (wildcard over images, sampled).
    ImageHeap,
}

/// Which shader stage(s) bind an access (`plan::shader` bits; 0 = fixed function / every stage).
pub type StageMask = u8;

/// One access of an op over guest memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct GuestAccess {
    pub range: GuestRange,
    pub read: bool,
    pub write: bool,
    pub usage: AccessUsage,
    pub stages: StageMask,
    /// Host-written, GPU-read data that no GPU op wrote since the CPU wrote it (an upload,
    /// `plan::access_flags::CPU_ONLY`). Decided by the plan side's GPU-written set
    /// (REVIEW-1 S12); resolve may leave it `false`.
    pub host_only: bool,
    /// For image usages: the image and the window.
    pub image: Option<(ImageKey, ImageWindow)>,
}

/// Device-address (page-table) use of a stage's module.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PageTableUse {
    #[default]
    None,
    ReadOnly,
    ReadWrite,
    /// Module not compiled yet: treat as read and write.
    Unknown,
}

/// Largest bounded guest buffer the lowering binds whole (the reference binds bounded V#s below
/// 1 GiB).
pub const MAX_BOUND_BUFFER: u64 = 1 << 30;
/// Cap of an unbounded V# (NUM_RECORDS all ones; the reference clamps those to 256 MiB).
pub const MAX_UNBOUNDED_BUFFER: u64 = 256 << 20;

/// The byte cap of a binding of V# `v` (unbounded V#s get the smaller cap): the lowering never
/// binds more of a V# than this (`psvi_record::bind`), so a shader cannot reach guest memory
/// beyond `base + buffer_cap(v)` through it. Resolve clips its GPU-written ranges to the same cap.
pub fn buffer_cap(v: &[u32; 4]) -> u64 {
    if v[2] == u32::MAX {
        MAX_UNBOUNDED_BUFFER
    } else {
        MAX_BOUND_BUFFER
    }
}

/// A bound buffer (V#).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BufferBinding {
    pub vsharp: [u32; 4],
    pub range: GuestRange,
    pub access: BindAccess,
}

/// A bound image (T#; `dword_count` 4 = 128-bit resource).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImageBinding {
    pub tsharp: [u32; 8],
    pub dword_count: u32,
    pub key: ImageKey,
    pub window: ImageWindow,
    pub access: BindAccess,
}

/// One image-heap acquisition of a walk: table, slot count, kinds (representative T#s in the
/// segment's `heap_kinds` table).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HeapUse {
    pub table: GuestRange,
    pub slot_count: u32,
    pub kinds: Span32,
}

/// Reference to a module: the store id (or `None`: the compile service must build it, and
/// `program_key_hash` + `specialization` say what to build).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ModuleRef {
    pub module_id: Option<u64>,
    pub program_key_hash: u64,
    /// Serialized ResourceSpecialization in the segment's `bytes` table.
    pub specialization: Span32,
    /// XXH3 of the specialization bytes (a cheap key for caches).
    pub specialization_hash: u64,
}

/// One resolved shader stage. Every variable-length part refers into the segment's tables
/// (the binding snapshot).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StageBinding {
    /// 0 VS/ES/mesh/CS, 1 HS/LS, 3 PS (the translator's slot numbering).
    pub slot: u8,
    pub stage: u32,
    pub code_addr: u64,
    pub module: ModuleRef,
    /// User-data words (segment `words`).
    pub user_data: Span32,
    pub push_window: (u32, u32),
    pub buffers: Span32,
    pub images: Span32,
    /// S#s (segment `samplers`).
    pub samplers: Span32,
    /// Flattened SRT words (segment `words`).
    pub flat_srt: Span32,
    pub heap: Span32,
    /// Vertex fetch V#s (segment `samplers`-shaped `vertex_resources`).
    pub vertex_resources: Span32,
    pub page_table: PageTableUse,
    /// Call programs: the linked callee code's link id (0 = no calls).
    pub call_link: u64,
}

/// A colour attachment of a draw.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ColorAttachment {
    /// CB slot (< 8).
    pub slot: u8,
    pub image: ImageKey,
    /// The rendered mip (one) and layer window.
    pub window: ImageWindow,
    /// Host view format (`VkFormat` as a number; 0 = unknown).
    pub view_format: i32,
    /// MSAA resolve destination, if the slot resolves.
    pub resolve: Option<(ImageKey, ImageWindow)>,
}

/// The depth/stencil attachment of a draw.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct DepthAttachment {
    /// Z surface (read base = write base for normal rendering).
    pub image: ImageKey,
    pub window: ImageWindow,
    /// Stencil surface address (0: no stencil).
    pub stencil_address: u64,
    pub view_format: i32,
    pub has_depth: bool,
    pub has_stencil: bool,
    /// Depth is read-only for this draw (DB_DEPTH_CONTROL write disabled or Z read-only bit).
    pub depth_read_only: bool,
    pub stencil_read_only: bool,
}

/// The render-target set of a draw: colour attachments (enabled slots only) and depth, with
/// formats, extents and the read-only-depth flag (REVIEW-1 S2).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct RenderTargets {
    pub color: [Option<ColorAttachment>; 8],
    pub depth: Option<DepthAttachment>,
    /// Render area (from the window / screen scissor).
    pub extent: [u32; 2],
}

/// One colour target as the pipeline key needs it (mirrors `psvi_pipeline::ColorTargetInput`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ColorKeyState {
    pub slot: u32,
    pub view_format: i32,
    pub samples: u32,
    /// Final write mask (export mapping applied to the target mask).
    pub write_mask: u32,
    pub blend_enable: bool,
    pub color_srcblend: u8,
    pub color_comb_fcn: u8,
    pub color_destblend: u8,
    pub separate_alpha_blend: bool,
    pub alpha_srcblend: u8,
    pub alpha_comb_fcn: u8,
    pub alpha_destblend: u8,
}

/// The depth target as the pipeline key needs it (mirrors `psvi_pipeline::DepthTargetInput`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct DepthKeyState {
    pub view_format: i32,
    pub has_depth_aspect: bool,
    pub has_stencil_aspect: bool,
    pub samples: u32,
}

/// One vertex fetch buffer (mirrors `psvi_pipeline::VertexBufferInput`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct VertexBufferState {
    pub address: u64,
    pub stride: u32,
    pub instance: bool,
}

/// One vertex fetch resource (mirrors `psvi_pipeline::VertexResourceInput`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct VertexResourceState {
    pub address: u64,
    pub buffer_index: u32,
    pub format: u8,
}

/// The draw state decode: every pipeline-key input except the module ids (which are in the
/// stages). Field meanings are those of `psvi_pipeline::GraphicsKeyInputs`; vertex input lives
/// in the segment's `vertex_buffers` / `vertex_state` tables.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct DrawState {
    pub mesh: bool,
    pub tessellation: bool,
    pub input_control_points: u32,
    /// Colour key states (segment `color_states`), in slot order.
    pub colors: Span32,
    pub depth: Option<DepthKeyState>,
    pub msaa_samples: u32,
    pub negative_one_to_one: bool,
    pub depth_clip_enable: bool,
    pub topology: i32,
    pub primitive_restart_enable: bool,
    pub ps_active: bool,
    pub ps_sample_shading: bool,
    pub alpha_to_mask: bool,
    pub provoking_vtx_last: bool,
    pub polygon_mode: i32,
    pub vertex_buffers: Span32,
    pub vertex_resources: Span32,
    /// The record stage's dynamic state of the draw.
    pub dynamic: DynamicState,
    /// Mesh draws: the launch info the mesh module was selected (and compiled) with.
    pub mesh_launch: Option<MeshLaunch>,
    /// PA_CL_CLIP_CNTL.UCP_ENA as the last vertex stage uses it (0: none, or clip disabled).
    pub user_clip_planes: u32,
}

/// Launch info of a mesh (merged / NGG) vertex stage: the values the module's static key holds
/// (`ShaderMeshInputInfo`), so the record stage launches exactly what the module expects.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct MeshLaunch {
    /// Threads per workgroup (rounded up to the wave size) and the wave size.
    pub threads: u32,
    pub wave_size: u32,
    /// Input primitive type (VGT primitive type) and the vertices per output primitive.
    pub input_primitive: u32,
    pub output_primitive_size: u32,
    /// Input primitives and vertices consumed per workgroup (the launch step).
    pub primitives_per_group: u32,
    pub vertices_per_group: u32,
    pub max_vertices: u32,
    pub max_primitives: u32,
    pub fast_launch: bool,
    pub input_primitive_id: bool,
    pub object_primitive_id: bool,
    /// The module reads its draw arguments from the indirect buffer (GPU-side mesh launch).
    pub indirect_buffer: bool,
}

/// One viewport with its scissor (`UpdateGraphicsDynamicState`: viewport and
/// `calc_final_scissor` per slot). Floats are IEEE-754 bit patterns.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ViewportState {
    /// x, y, width, height, min depth, max depth (`f32::to_bits`).
    pub viewport: [u32; 6],
    /// Scissor offset (x, y) and extent (width, height).
    pub scissor_offset: [i32; 2],
    pub scissor_extent: [u32; 2],
}

/// One stencil face (`VkStencilOpState` with raw Vulkan enum values).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct StencilFaceState {
    pub fail_op: u8,
    pub pass_op: u8,
    pub depth_fail_op: u8,
    pub compare_op: u8,
    pub compare_mask: u8,
    pub write_mask: u8,
    pub reference: u8,
}

/// The dynamic state of a draw (`UpdateGraphicsDynamicState`, renderDraw.cpp:320-435) and its
/// draw push dwords (renderDraw.cpp:1648-1655). Raw Vulkan enum values; floats as bit patterns.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct DynamicState {
    /// Viewports with scissors (segment `viewports`): one, or 16 when the last vertex stage
    /// writes a viewport index.
    pub viewports: Span32,
    /// `VkCullModeFlags` (none for rectangle lists).
    pub cull_mode: u8,
    /// `VkFrontFace`.
    pub front_face: u8,
    pub depth_test: bool,
    pub depth_write: bool,
    /// `VkCompareOp`.
    pub depth_compare: u8,
    pub depth_bounds_test: bool,
    /// min, max (`f32` bits).
    pub depth_bounds: [u32; 2],
    pub depth_bias_enable: bool,
    /// constant factor (converted for the depth view format), clamp, slope factor (`f32` bits).
    pub depth_bias: [u32; 3],
    pub stencil_test: bool,
    pub stencil_front: StencilFaceState,
    pub stencil_back: StencilFaceState,
    /// RGBA (`f32` bits).
    pub blend_constants: [u32; 4],
    /// `f32` bits (the reference clamps every width to 1.0).
    pub line_width: u32,
    /// VGT_OBJECT_ID, pushed at the object-id dword when the pixel stage reads it.
    pub object_id: Option<u32>,
    /// User clip planes pushed at the clip-plane dwords: `bit_width(planes) * 4` raw float
    /// words in the segment's `words`.
    pub clip_planes: Span32,
}

/// Indirect arguments of a draw/dispatch: read by the GPU, never on the CPU (class C).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct IndirectArgs {
    pub address: u64,
    /// Bytes of the argument struct.
    pub bytes: u32,
}

/// A draw or dispatch after resolve.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShaderWork {
    /// The scan state snapshot the op was resolved against.
    pub snapshot: SnapshotId,
    pub stages: Span32,
    pub accesses: Span32,
    /// Host-written ranges that must be resident before the op runs (segment `uploads`).
    pub uploads: Span32,
    pub indirect: Option<IndirectArgs>,
    /// Direct workgroup counts / vertex or index counts are in the scan op (by `OpId`).
    /// Draws only: attachments and the draw state decode.
    pub targets: Option<RenderTargets>,
    pub state: Option<DrawState>,
    /// The resource walk loaded bytes inside a range an earlier GPU op (or a command-processor
    /// write ahead in the stream) can write: the bindings and the selected module are what the
    /// CPU bytes give, not necessarily what the GPU will hold (`SafeReason::WalkReadsGpuMemory`).
    /// Ordering is unaffected (not a safe-lane reason); running translated shaders must refuse
    /// or defer such ops until the producers completed.
    pub gpu_dependent: bool,
}

/// Width of a label / memory write.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Width {
    U32,
    U64,
}

/// A guest label write performed at GPU completion by the complete stage (through
/// `psvi_sync::LabelTable`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct LabelTarget {
    pub address: u64,
    pub value: u64,
    pub width: Width,
    /// A CPU waits on it (chunk recycling): the plan should end a batch soon after.
    pub urgent: bool,
}

/// What a command-stream memory write stores.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MemWriteSource {
    /// Payload dwords (segment `words`): WRITE_DATA.
    Data(Span32),
    /// A copy from guest memory: DMA_DATA / COPY_DATA.
    Copy { src: u64 },
    /// The 64-bit GPU clock (timestamp query).
    GpuClock,
    /// `count` dwords of the GDS from dword `first` (RELEASE_MEM data_sel 5).
    Gds { first: u16, count: u16 },
}

/// A CPU-visible memory write performed by the command stream (WRITE_DATA, DMA_DATA,
/// COPY_DATA, timestamp RELEASE_MEM).
///
/// **Execution contract:** the submit/complete side performs it, in op order, as a host action
/// attached to the op's position: the plan treats it like a label (it is signalled when the
/// batch holding it completes, in op order with the labels of that batch), and the complete
/// stage writes guest memory then. If a later GPU op of the same frame reads `dst` (access-set
/// overlap), the plan ends the batch after the write and the reading batch waits for its
/// completion plus an upload of the written bytes. Unsupported source/destination selectors
/// go to the safe lane with [`SafeReason::MemWriteUnsupported`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct MemWrite {
    pub dst: u64,
    pub bytes: u32,
    pub source: MemWriteSource,
    /// Raw destination selector of the packet (memory, register, ...).
    pub dst_sel: u8,
    pub src_sel: u8,
    /// WRITE_DATA: the packet's control dword (bit 30 and WR_ONE_ADDR bit 16 select GDS and
    /// single-address writes); 0 for other sources.
    #[serde(default)]
    pub control: u32,
}

/// GPU wait predicate: `(*address & mask) <function> reference`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct WaitCond {
    pub address: u64,
    pub reference: u64,
    pub mask: u64,
    pub function: u8,
    pub width: Width,
    /// The address is memory (not a register).
    pub memory: bool,
}

/// A state reset the scan applied to its resolving register file (REVIEW-1 S9). Downstream it
/// is informational (the snapshots already reflect it).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum StateReset {
    /// AGC queue reset with its op bits.
    Queue { op: u32 },
    /// Context state op (0 clear, 1 push, 2 pop, 3 push+clear).
    Context { op: u32 },
}

/// A present request (the frame's flip packet).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct FlipRequest {
    pub handle: u32,
    pub buffer_index: i32,
    pub flip_mode: u32,
    pub flip_arg: u64,
    /// Label the flip block writes.
    pub label: u64,
}

/// What an op is after resolve. Every scan op maps to exactly one variant.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ResolvedKind {
    Draw(ShaderWork),
    Dispatch(ShaderWork),
    /// End-of-pipe label write (RELEASE_MEM with immediate data).
    Label(LabelTarget),
    /// The drain idiom (label + same-queue wait for it): an ordering point; the label is
    /// still written at completion.
    Drain(LabelTarget),
    /// Any other GPU wait (general path: batch boundary, submit waits).
    Wait(WaitCond),
    /// EVENT_WRITE (partial flushes, cache flushes); `address` for events that write memory.
    Event {
        event_type: u8,
        event_index: u8,
        address: Option<u64>,
    },
    /// ACQUIRE_MEM cache action on a range.
    CacheAction {
        coher_cntl: u32,
        gcr_cntl: u32,
        base: u64,
        size: u64,
    },
    PfpSync,
    /// A RELEASE_MEM / event without data (only the event).
    EventOnly {
        event_type: u8,
    },
    MemWrite(MemWrite),
    Flip(FlipRequest),
    /// Wait until the flip buffer is safe to render to (swapchain image availability).
    WaitFlipDone {
        buffer_index: i32,
        label: Option<u64>,
    },
    StateReset(StateReset),
    /// Raw packet range for the safe lane.
    Unsupported {
        dwords: u32,
        reason: SafeReason,
    },
}

impl ResolvedKind {
    pub fn is_shader_work(&self) -> bool {
        matches!(self, Self::Draw(_) | Self::Dispatch(_))
    }

    pub fn shader_work(&self) -> Option<&ShaderWork> {
        match self {
            Self::Draw(w) | Self::Dispatch(w) => Some(w),
            _ => None,
        }
    }

    pub fn name(&self) -> &'static str {
        match self {
            Self::Draw(_) => "draw",
            Self::Dispatch(_) => "dispatch",
            Self::Label(_) => "label",
            Self::Drain(_) => "drain",
            Self::Wait(_) => "wait",
            Self::Event { .. } => "event",
            Self::CacheAction { .. } => "cache-action",
            Self::PfpSync => "pfp-sync",
            Self::EventOnly { .. } => "event-only",
            Self::MemWrite(_) => "mem-write",
            Self::Flip(_) => "flip",
            Self::WaitFlipDone { .. } => "wait-flip-done",
            Self::StateReset(_) => "state-reset",
            Self::Unsupported { .. } => "unsupported",
        }
    }
}

/// Canonical memory of one access (memory aliasing, [`crate::alias`]): a piece of the access's
/// guest range expressed as canonical addresses. Only accesses whose canonical ranges differ
/// from their guest range have entries; the others are their own canonical range.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct CanonRange {
    /// Index into the segment's `accesses`.
    pub access: u32,
    pub range: GuestRange,
}

/// Canonical base address of an image or render target whose base lies in aliased memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct CanonBase {
    pub address: u64,
    pub canonical: u64,
}

/// Iterator over an access's canonical ranges ([`ResolvedSegment::canonical_ranges`]).
#[derive(Clone, Debug)]
pub enum CanonRanges<'a> {
    One(Option<GuestRange>),
    Many(std::slice::Iter<'a, CanonRange>),
}

impl Iterator for CanonRanges<'_> {
    type Item = GuestRange;
    fn next(&mut self) -> Option<GuestRange> {
        match self {
            Self::One(r) => r.take(),
            Self::Many(it) => it.next().map(|c| c.range),
        }
    }
}

/// One op after resolve.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResolvedOp {
    pub id: OpId,
    /// Guest address of the op's packet.
    pub packet: u64,
    pub kind: ResolvedKind,
    /// First reason the op cannot take the fast path (all reasons: segment `reasons`).
    pub safe: Option<SafeReason>,
    /// Every reason recorded for the op (segment `reasons`).
    pub reasons: Span32,
}

/// The resolve output of one scan segment, with flat tables.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResolvedSegment {
    pub segment: u32,
    pub queue: u32,
    /// Frame of the first op.
    pub frame: FrameIndex,
    pub ops: Vec<ResolvedOp>,
    pub stages: Vec<StageBinding>,
    pub accesses: Vec<GuestAccess>,
    pub uploads: Vec<GuestRange>,
    pub buffers: Vec<BufferBinding>,
    pub images: Vec<ImageBinding>,
    pub samplers: Vec<[u32; 4]>,
    pub vertex_resources: Vec<[u32; 4]>,
    pub heap: Vec<HeapUse>,
    pub heap_kinds: Vec<[u32; 8]>,
    pub color_states: Vec<ColorKeyState>,
    pub vertex_buffers: Vec<VertexBufferState>,
    pub vertex_state: Vec<VertexResourceState>,
    pub viewports: Vec<ViewportState>,
    pub words: Vec<u32>,
    pub bytes: Vec<u8>,
    pub reasons: Vec<SafeReason>,
    /// Memory identity (additive, [`crate::alias`]): guest addresses stay the addresses to read
    /// and to compare with the reference; identity, dependencies, GPU-written sets and caches use
    /// the canonical form. Generation of the alias map the canonical data was taken under
    /// (0: no aliasing known; every address is canonical).
    pub alias_generation: u64,
    /// Canonical pieces of accesses whose canonical ranges differ from the guest range, sorted
    /// by access index ([`Self::canonical_ranges`]).
    pub canon: Vec<CanonRange>,
    /// Canonical bases of images / targets in aliased memory, sorted by address
    /// ([`Self::canonical_base`]).
    pub canon_bases: Vec<CanonBase>,
}

impl ResolvedSegment {
    /// Canonical ranges of access `index` (its own guest range when it has no entries).
    pub fn canonical_ranges(&self, index: usize) -> CanonRanges<'_> {
        let i = index as u32;
        let lo = self.canon.partition_point(|c| c.access < i);
        let hi = lo + self.canon[lo..].partition_point(|c| c.access == i);
        if lo == hi {
            CanonRanges::One(self.accesses.get(index).map(|a| a.range))
        } else {
            CanonRanges::Many(self.canon[lo..hi].iter())
        }
    }

    /// Canonical address of an image / target base (the address itself when not aliased).
    pub fn canonical_base(&self, address: u64) -> u64 {
        match self
            .canon_bases
            .binary_search_by_key(&address, |b| b.address)
        {
            Ok(i) => self.canon_bases[i].canonical,
            Err(_) => address,
        }
    }

    /// Records canonical data for access `index` from the pieces of its guest range (no entry
    /// when the pieces are the range itself). Call in access order.
    pub fn push_canon(&mut self, index: usize, pieces: &[(u64, u64)]) {
        let Some(a) = self.accesses.get(index) else {
            return;
        };
        if pieces.len() == 1 && pieces[0] == (a.range.address, a.range.bytes) {
            return;
        }
        for &(address, bytes) in pieces {
            self.canon.push(CanonRange {
                access: index as u32,
                range: GuestRange { address, bytes },
            });
        }
    }

    /// Records the canonical base of an image / target base address (kept sorted, deduped;
    /// nothing when it is its own canonical address).
    pub fn push_canon_base(&mut self, address: u64, canonical: u64) {
        if address == canonical {
            return;
        }
        match self
            .canon_bases
            .binary_search_by_key(&address, |b| b.address)
        {
            Ok(_) => {}
            Err(i) => self.canon_bases.insert(i, CanonBase { address, canonical }),
        }
    }
    /// Empties every table, keeping capacity.
    pub fn clear(&mut self) {
        self.ops.clear();
        self.stages.clear();
        self.accesses.clear();
        self.uploads.clear();
        self.buffers.clear();
        self.images.clear();
        self.samplers.clear();
        self.vertex_resources.clear();
        self.heap.clear();
        self.heap_kinds.clear();
        self.color_states.clear();
        self.vertex_buffers.clear();
        self.vertex_state.clear();
        self.viewports.clear();
        self.words.clear();
        self.bytes.clear();
        self.reasons.clear();
        self.canon.clear();
        self.canon_bases.clear();
    }

    /// Starts the output of a scan segment.
    pub fn begin(&mut self, scan: &SegmentOutput) {
        self.clear();
        self.segment = scan.segment.seq;
        self.queue = scan.segment.queue;
        self.frame = scan.frame;
    }

    /// Appends an op with its reasons (the first becomes `safe`).
    pub fn push_op(&mut self, id: OpId, packet: u64, kind: ResolvedKind, reasons: &[SafeReason]) {
        let before = self.reasons.len();
        self.reasons.extend_from_slice(reasons);
        self.ops.push(ResolvedOp {
            id,
            packet,
            kind,
            safe: reasons.first().copied(),
            reasons: Span32::since(&self.reasons, before),
        });
    }

    /// Converts a non-draw scan op (op `index` of `scan`) and appends it. Returns `false` (and
    /// appends nothing) for draws and dispatches, which resolve fills itself.
    ///
    /// Computes the op's id with [`SegmentOutput::op_id`], which counts the flips before
    /// `index`: converting a whole segment this way is quadratic. Loops over a segment use
    /// [`Self::push_scan_op_id`] with [`SegmentOutput::op_ids`] (one pass).
    pub fn push_scan_op(&mut self, scan: &SegmentOutput, index: usize) -> bool {
        self.push_scan_op_id(scan, index, scan.op_id(index))
    }

    /// [`Self::push_scan_op`] with the op's id given (O(1) per op): `id` must be
    /// `scan.op_id(index)`, normally taken from the [`SegmentOutput::op_ids`] cursor.
    pub fn push_scan_op_id(&mut self, scan: &SegmentOutput, index: usize, id: OpId) -> bool {
        let Some(op) = scan.ops.get(index) else {
            return false;
        };
        let w = |is64: bool| if is64 { Width::U64 } else { Width::U32 };
        let (kind, reason): (ResolvedKind, Option<SafeReason>) = match *op {
            Op::Draw(_) | Op::Dispatch(_) => return false,
            Op::LabelWrite {
                address,
                data,
                event_type,
                ..
            } => match data {
                DataSource::Imm32(v) => (
                    ResolvedKind::Label(LabelTarget {
                        address,
                        value: u64::from(v),
                        width: Width::U32,
                        urgent: false,
                    }),
                    None,
                ),
                DataSource::Imm64(v) => (
                    ResolvedKind::Label(LabelTarget {
                        address,
                        value: v,
                        width: Width::U64,
                        urgent: false,
                    }),
                    None,
                ),
                DataSource::GpuClock => (
                    ResolvedKind::MemWrite(MemWrite {
                        dst: address,
                        bytes: 8,
                        source: MemWriteSource::GpuClock,
                        dst_sel: 0,
                        src_sel: 3,
                        control: 0,
                    }),
                    None,
                ),
                DataSource::None => (ResolvedKind::EventOnly { event_type }, None),
                DataSource::Gds { first, count } => (
                    ResolvedKind::MemWrite(MemWrite {
                        dst: address,
                        bytes: u32::from(count) * 4,
                        source: MemWriteSource::Gds { first, count },
                        dst_sel: 0,
                        src_sel: 5,
                        control: 0,
                    }),
                    None,
                ),
                DataSource::Other(_) => (
                    ResolvedKind::EventOnly { event_type },
                    Some(SafeReason::MemWriteUnsupported),
                ),
            },
            Op::Drain {
                address,
                value,
                is64,
                ..
            } => (
                ResolvedKind::Drain(LabelTarget {
                    address,
                    value,
                    width: w(is64),
                    urgent: false,
                }),
                None,
            ),
            Op::WaitRegMem {
                address,
                reference,
                mask,
                function,
                is64,
                memory,
                ..
            } => (
                ResolvedKind::Wait(WaitCond {
                    address,
                    reference,
                    mask,
                    function,
                    width: w(is64),
                    memory,
                }),
                (!memory).then_some(SafeReason::WaitUnsupported),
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
            Op::AcquireMem {
                coher_cntl,
                gcr_cntl,
                base,
                size,
                ..
            } => (
                ResolvedKind::CacheAction {
                    coher_cntl,
                    gcr_cntl: gcr_cntl.unwrap_or(0),
                    base,
                    size,
                },
                None,
            ),
            Op::PfpSyncMe { .. } => (ResolvedKind::PfpSync, None),
            Op::WriteData {
                dst_sel,
                control,
                address,
                payload_start,
                len,
                ..
            } => {
                let before = self.words.len();
                let s = payload_start as usize;
                self.words.extend_from_slice(
                    scan.payload
                        .get(s..s.saturating_add(len as usize))
                        .unwrap_or(&[]),
                );
                (
                    ResolvedKind::MemWrite(MemWrite {
                        dst: address,
                        bytes: len.saturating_mul(4),
                        source: MemWriteSource::Data(Span32::since(&self.words, before)),
                        dst_sel,
                        src_sel: 0,
                        control,
                    }),
                    None,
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
            Op::CopyData {
                src_sel,
                dst_sel,
                src,
                dst,
                control,
                ..
            } => copy_data(src_sel, dst_sel, src, dst, control),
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
            Op::QueueReset { op, .. } => (ResolvedKind::StateReset(StateReset::Queue { op }), None),
            Op::ContextState { op, .. } => {
                (ResolvedKind::StateReset(StateReset::Context { op }), None)
            }
            Op::Unsupported { dwords, reason, .. } => {
                let r = SafeReason::from(reason);
                (ResolvedKind::Unsupported { dwords, reason: r }, Some(r))
            }
        };
        let reasons: &[SafeReason] = match &reason {
            Some(r) => std::slice::from_ref(r),
            None => &[],
        };
        self.push_op(id, op.packet(), kind, reasons);
        true
    }

    /// The stages of a shader op.
    pub fn op_stages(&self, w: &ShaderWork) -> &[StageBinding] {
        w.stages.get(&self.stages)
    }

    pub fn op_accesses(&self, w: &ShaderWork) -> &[GuestAccess] {
        w.accesses.get(&self.accesses)
    }

    pub fn op_uploads(&self, w: &ShaderWork) -> &[GuestRange] {
        w.uploads.get(&self.uploads)
    }

    pub fn op_reasons(&self, op: &ResolvedOp) -> &[SafeReason] {
        op.reasons.get(&self.reasons)
    }

    /// Checks that every span lies inside its table.
    pub fn validate(&self) -> Result<(), crate::IrError> {
        let bad = |s: &str| Err(crate::IrError::Invalid(s.to_string()));
        for op in &self.ops {
            if !op.reasons.in_bounds(self.reasons.len()) {
                return bad("reasons span out of range");
            }
            if let Some(w) = op.kind.shader_work() {
                if !w.stages.in_bounds(self.stages.len())
                    || !w.accesses.in_bounds(self.accesses.len())
                    || !w.uploads.in_bounds(self.uploads.len())
                {
                    return bad("shader work span out of range");
                }
                if let Some(s) = &w.state
                    && (!s.colors.in_bounds(self.color_states.len())
                        || !s.vertex_buffers.in_bounds(self.vertex_buffers.len())
                        || !s.vertex_resources.in_bounds(self.vertex_state.len())
                        || !s.dynamic.viewports.in_bounds(self.viewports.len())
                        || !s.dynamic.clip_planes.in_bounds(self.words.len()))
                {
                    return bad("draw state span out of range");
                }
            }
            if let ResolvedKind::MemWrite(MemWrite {
                source: MemWriteSource::Data(s),
                ..
            }) = op.kind
                && !s.in_bounds(self.words.len())
            {
                return bad("mem-write payload out of range");
            }
        }
        for s in &self.stages {
            for (sp, n) in [
                (s.user_data, self.words.len()),
                (s.flat_srt, self.words.len()),
                (s.buffers, self.buffers.len()),
                (s.images, self.images.len()),
                (s.samplers, self.samplers.len()),
                (s.heap, self.heap.len()),
                (s.vertex_resources, self.vertex_resources.len()),
                (s.module.specialization, self.bytes.len()),
            ] {
                if !sp.in_bounds(n) {
                    return bad("stage span out of range");
                }
            }
        }
        let mut last = 0u32;
        for c in &self.canon {
            if c.access as usize >= self.accesses.len() || c.access < last {
                return bad("canonical range out of range or unsorted");
            }
            last = c.access;
        }
        if self
            .canon_bases
            .windows(2)
            .any(|w| w[0].address >= w[1].address)
        {
            return bad("canonical bases unsorted");
        }
        Ok(())
    }
}

/// Keeps the scan reason type reachable for producers that still use it.
pub fn scan_reason(r: UnsupportedReason) -> SafeReason {
    r.into()
}

/// COPY_DATA as the reference command processor executes it (`pm4Handlers.cpp:647-681`): a
/// reference-clock source writes the GPU clock (4 or 8 bytes), other sources map onto DMA_DATA
/// selectors (memory 3, GDS 1, immediate 2); anything else is unsupported.
fn copy_data(
    src_sel: u8,
    dst_sel: u8,
    src: u64,
    dst: u64,
    control: u32,
) -> (ResolvedKind, Option<SafeReason>) {
    let bytes = if (control >> 16) & 1 != 0 { 8u32 } else { 4 };
    let unsupported = (
        ResolvedKind::Unsupported {
            dwords: 6,
            reason: SafeReason::CopyData,
        },
        Some(SafeReason::CopyData),
    );
    let clock_dst = match src_sel {
        9 => Some(2),
        18 => Some(4),
        _ => None,
    };
    if let Some(want) = clock_dst {
        if dst_sel != want || dst == 0 || dst & u64::from(bytes - 1) != 0 {
            return unsupported;
        }
        return (
            ResolvedKind::MemWrite(MemWrite {
                dst,
                bytes,
                source: MemWriteSource::GpuClock,
                dst_sel,
                src_sel,
                control,
            }),
            None,
        );
    }
    let dma_src = match src_sel {
        2 | 4 | 5 => 3,
        3 | 6 | 7 => 1,
        10 | 11 => 2,
        _ => return unsupported,
    };
    let dma_dst = match dst_sel {
        2 | 4 => 3,
        6 => 1,
        _ => return unsupported,
    };
    if dma_src == 2 && bytes == 8 {
        return unsupported;
    }
    (
        ResolvedKind::MemWrite(MemWrite {
            dst,
            bytes,
            source: MemWriteSource::Copy { src },
            dst_sel: dma_dst,
            src_sel: dma_src,
            control,
        }),
        None,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::segment::Segment;

    fn scan() -> SegmentOutput {
        let mut o = SegmentOutput {
            segment: Segment {
                seq: 7,
                queue: 0,
                ..Default::default()
            },
            frame: 3,
            ..Default::default()
        };
        o.payload = vec![1, 2, 3];
        o.ops = vec![
            Op::LabelWrite {
                packet: 0x100,
                address: 0xE000,
                data: DataSource::Imm64(42),
                event_type: 5,
                gcr_cntl: 0,
                dst_sel: 0,
                int_sel: 0,
            },
            Op::WriteData {
                packet: 0x110,
                dst_sel: 5,
                control: 5 << 8,
                address: 0xF000,
                payload_start: 1,
                len: 2,
            },
            Op::Flip {
                packet: 0x120,
                handle: 1,
                buffer_index: 0,
                flip_mode: 0,
                flip_arg: 0,
                label: 0,
            },
            Op::Unsupported {
                packet: 0x130,
                dwords: 4,
                reason: UnsupportedReason::CopyData,
            },
        ];
        o
    }

    /// Converting a whole segment through the id cursor is linear: the work per op at 32k ops
    /// stays within a small factor of the work per op at 2k ops (a quadratic conversion would be
    /// ~16x slower per op). Ids equal the per-index ones.
    #[test]
    fn segment_conversion_is_linear() {
        let big = |n: usize| {
            let mut s = scan();
            let base = s.ops.clone();
            s.ops = (0..n).map(|i| base[i % base.len()]).collect();
            s
        };
        let convert = |s: &SegmentOutput, r: &mut ResolvedSegment| {
            r.begin(s);
            for (i, id) in s.op_ids().enumerate() {
                r.push_scan_op_id(s, i, id);
            }
        };
        let small = big(2_000);
        let large = big(32_000);
        let mut r = ResolvedSegment::default();
        convert(&small, &mut r);
        for (i, op) in r.ops.iter().enumerate().step_by(97) {
            assert_eq!(op.id, small.op_id(i));
        }
        let time = |s: &SegmentOutput, reps: u32| {
            let mut r = ResolvedSegment::default();
            let mut best = std::time::Duration::MAX;
            for _ in 0..reps {
                let t = std::time::Instant::now();
                convert(s, &mut r);
                best = best.min(t.elapsed());
            }
            best.as_secs_f64() / s.ops.len() as f64
        };
        let (a, b) = (time(&small, 16), time(&large, 4));
        assert!(
            b < a * 5.0,
            "per-op cost {a:e} s at 2k ops, {b:e} s at 32k ops"
        );
    }

    #[test]
    fn non_draw_ops_convert_with_identity() {
        let s = scan();
        let mut r = ResolvedSegment::default();
        r.begin(&s);
        for i in 0..s.ops.len() {
            assert!(r.push_scan_op(&s, i));
        }
        assert_eq!(r.ops.len(), 4);
        assert_eq!(r.ops[0].id, OpId::new(7, 0, 0, 3));
        assert_eq!(
            r.ops[0].kind,
            ResolvedKind::Label(LabelTarget {
                address: 0xE000,
                value: 42,
                width: Width::U64,
                urgent: false
            })
        );
        let ResolvedKind::MemWrite(m) = r.ops[1].kind else {
            panic!()
        };
        assert_eq!(m.source, MemWriteSource::Data(Span32::new(0, 2)));
        assert_eq!(r.words, vec![2, 3]);
        // The flip ends frame 3: the op after it is frame 4.
        assert_eq!(r.ops[2].id.frame, 3);
        assert_eq!(r.ops[3].id.frame, 4);
        assert_eq!(r.ops[3].safe, Some(SafeReason::CopyData));
        assert_eq!(r.op_reasons(&r.ops[3]), &[SafeReason::CopyData]);
        r.validate().unwrap();
    }

    #[test]
    fn canonical_side_tables() {
        let mut r = ResolvedSegment::default();
        let acc = |address, bytes| GuestAccess {
            range: GuestRange { address, bytes },
            read: true,
            write: false,
            usage: AccessUsage::StorageBuffer,
            stages: 0,
            host_only: false,
            image: None,
        };
        r.accesses.push(acc(0x1000, 0x100));
        r.accesses.push(acc(0xfc00_0000, 0x2_0000));
        r.push_canon(0, &[(0x1000, 0x100)]);
        r.push_canon(1, &[(0xfb00_0000, 0x1_0000), (0xfd00_0000, 0x1_0000)]);
        assert_eq!(r.canon.len(), 2);
        let one: Vec<_> = r.canonical_ranges(0).collect();
        assert_eq!(
            one,
            vec![GuestRange {
                address: 0x1000,
                bytes: 0x100
            }]
        );
        let two: Vec<_> = r.canonical_ranges(1).map(|g| g.address).collect();
        assert_eq!(two, vec![0xfb00_0000, 0xfd00_0000]);
        assert_eq!(r.canonical_ranges(5).count(), 0);
        r.push_canon_base(0xfc00_0000, 0xfb00_0000);
        r.push_canon_base(0x2000, 0x2000);
        r.push_canon_base(0xfa00_0000, 0xf900_0000);
        assert_eq!(r.canonical_base(0xfc00_0000), 0xfb00_0000);
        assert_eq!(r.canonical_base(0x2000), 0x2000);
        r.validate().unwrap();
        let b = crate::codec::to_bytes(&r).unwrap();
        let back: ResolvedSegment = crate::codec::from_bytes(&b).unwrap();
        assert_eq!(back, r);
        r.canon.swap(0, 1);
        r.canon[0].access = 1;
        r.canon[1].access = 0;
        assert!(r.validate().is_err());
    }
}
