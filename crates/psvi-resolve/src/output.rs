//! The resolve stage's output contract: one [`ResolvedOp`] per draw/dispatch, plain serde data.
//!
//! Per op: the stages (program key, module id, specialization, the binding snapshot: V#/T#/S#
//! with guest ranges and access kinds, flattened SRT words, push-data window, user data, image
//! heap uses), the op's READ/WRITE access set over guest memory, and the guest ranges the op
//! needs resident (uploads). LEGACY: the stage's contract output is
//! `psvi_ir::resolved::ResolvedSegment` ([`crate::stage::ResolveStage::resolve_items`]); these types
//! serve the per-op interface ([`crate::stage::ResolveStage::resolve_op`]) until its users move.

use psvi_shader::Access;
use serde::{Deserialize, Serialize};

/// A guest byte range.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct GuestRange {
    pub address: u64,
    pub bytes: u64,
}

/// How an op uses a range.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Usage {
    /// Buffer through a V# (storage / formatted / uniform-like reads).
    Buffer,
    /// Sampled or storage image through a T#.
    Image,
    /// Vertex fetch buffer.
    Vertex,
    /// Index buffer.
    Index,
    /// Indirect draw/dispatch arguments.
    IndirectArgs,
    /// Colour render target.
    ColorTarget,
    /// Depth/stencil target.
    DepthTarget,
}

/// One access of an op.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct GuestAccess {
    pub range: GuestRange,
    pub read: bool,
    pub write: bool,
    pub usage: Usage,
    /// Slot of the stage that binds it (0 VS/mesh/CS, 3 PS; 0xff = fixed function).
    pub slot: u8,
    /// No GPU op wrote any byte of the range since the CPU last wrote it, and this access only
    /// reads it (host-written, GPU-read data: per-frame constants, flattened SRT sources,
    /// streamed textures).
    pub host_only: bool,
    /// For images: (mip base, mip count, array base, array count) from the descriptor.
    pub image: Option<[u16; 4]>,
}

/// A bound buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BufferBinding {
    pub vsharp: [u32; 4],
    pub range: GuestRange,
    pub access: Access,
}

/// A bound image (T#, with the descriptor's dword count: 4 = 128-bit resource).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImageBinding {
    pub tsharp: [u32; 8],
    pub dword_count: u32,
    pub address: u64,
    pub access: Access,
}

/// One image-heap acquisition of a walk: the table, its slot count and the kinds (one
/// representative T# per kind) the module was specialized with. The slots it can select are
/// every non-null probe of the table's view: the GPU computes the index.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HeapUse {
    pub table: GuestRange,
    pub slot_count: u32,
    pub kinds: Vec<[u32; 8]>,
}

/// Device-address (page-table) use of a stage's module.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum PageTableUse {
    None,
    ReadOnly,
    ReadWrite,
    /// The module is not compiled yet (live translation): treat as read and write.
    Unknown,
}

/// One resolved stage.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StageBinding {
    pub slot: u8,
    pub stage: u32,
    pub code_addr: u64,
    pub program_key_hash: u64,
    /// `None`: no compiled module matches (the compile service must build one).
    pub module_id: Option<u64>,
    /// Serialized ResourceSpecialization (module selection).
    pub specialization: Vec<u8>,
    pub user_data: Vec<u32>,
    pub push_window: (u32, u32),
    pub buffers: Vec<BufferBinding>,
    pub images: Vec<ImageBinding>,
    pub samplers: Vec<[u32; 4]>,
    pub flat_srt: Vec<u32>,
    pub heap: Vec<HeapUse>,
    pub vertex_resources: Vec<[u32; 4]>,
    pub workgroup_counts: Option<[u32; 3]>,
    pub indirect_args: u64,
    pub page_table: PageTableUse,
    /// Call programs: the linked callee code's link id (0 = no calls).
    pub call_link: u64,
}

/// What kind of op.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum OpClass {
    Draw { indirect: bool },
    Dispatch { indirect: bool },
}

/// Why an op is not fully resolved (safe-lane reason).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Unresolved {
    Derive(String),
    NoProgram { stage: u32, code_hash: u64 },
    WalkFailed { slot: u8, reason: String },
}

/// One resolved draw/dispatch.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResolvedOp {
    /// Index of the op in publish order (all queues).
    pub index: u32,
    pub queue: u32,
    pub packet: u64,
    pub class: OpClass,
    pub stages: Vec<StageBinding>,
    pub accesses: Vec<GuestAccess>,
    /// Guest ranges the op reads that must be resident on the GPU before it runs (host-written
    /// data; GPU-written ranges are already there).
    pub uploads: Vec<GuestRange>,
    pub unresolved: Vec<Unresolved>,
}

/// Image extent of a T# for access sets: (address, conservative bytes, [mip base, count, layer
/// base, count]). Bytes = sum of mip sizes over all layers at the descriptor's format size (an
/// upper bound of tiled layouts is the cache's business; this is for overlap tests).
pub fn image_extent(t: &[u32; 8], dword_count: u32) -> (u64, u64, [u16; 4]) {
    let d = psvi_desc::texture::TextureDescriptor::decode(t, dword_count);
    let bpe = d
        .format
        .info()
        .map_or(4, |i| u64::from(i.element_bytes.max(1)));
    let (w, h) = (u64::from(d.width.max(1)), u64::from(d.height.max(1)));
    let layers = u64::from(d.depth) + 1;
    let mut bytes = 0u64;
    for m in 0..=u32::from(d.last_level).min(15) {
        bytes += (w >> m).max(1) * (h >> m).max(1) * bpe;
    }
    let mips = [
        u16::from(d.base_level),
        u16::from(d.last_level.saturating_sub(d.base_level)) + 1,
        d.base_array,
        (d.depth.saturating_sub(d.base_array)) + 1,
    ];
    (d.base, bytes.saturating_mul(layers).min(1 << 34), mips)
}
