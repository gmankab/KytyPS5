//! Input model of the PLAN stage and the access semantics shared by the planner, the reference
//! planner and the checker.
//!
//! The input is a self-contained description of resolved operations in publish order. Each op
//! carries its access set: (resource, sub-range, read/write, usage class). The stage, access and
//! layout vocabulary is abstract but Vulkan-shaped, so the record stage can map it 1:1 to
//! `VkPipelineStageFlags2`, `VkAccessFlags2` and `VkImageLayout`.

use serde::{Deserialize, Serialize};

/// Opaque resource identifier assigned by the resolve stage (buffer or image).
pub type ResourceId = u32;

/// Pipeline stage bits (map to `VK_PIPELINE_STAGE_2_*`).
pub mod stage {
    pub const DRAW_INDIRECT: u16 = 1 << 0;
    pub const VERTEX_INPUT: u16 = 1 << 1;
    /// Vertex, mesh and task shaders.
    pub const PRE_RASTER: u16 = 1 << 2;
    pub const FRAGMENT: u16 = 1 << 3;
    pub const EARLY_TESTS: u16 = 1 << 4;
    pub const LATE_TESTS: u16 = 1 << 5;
    pub const COLOR_OUTPUT: u16 = 1 << 6;
    pub const COMPUTE: u16 = 1 << 7;
    pub const TRANSFER: u16 = 1 << 8;
    /// Presentation engine; maps to `NONE`/`BOTTOM_OF_PIPE` plus the present semaphore.
    pub const PRESENT: u16 = 1 << 9;
    pub const COUNT: usize = 10;
    /// Every stage (`ALL_COMMANDS`).
    pub const ALL: u16 = (1 << COUNT) - 1;
    pub const SHADERS: u16 = PRE_RASTER | FRAGMENT | COMPUTE;
}

/// Access bits (map to `VK_ACCESS_2_*`).
pub mod access {
    pub const INDIRECT_READ: u16 = 1 << 0;
    pub const INDEX_READ: u16 = 1 << 1;
    pub const VERTEX_READ: u16 = 1 << 2;
    pub const UNIFORM_READ: u16 = 1 << 3;
    pub const SAMPLED_READ: u16 = 1 << 4;
    pub const STORAGE_READ: u16 = 1 << 5;
    pub const STORAGE_WRITE: u16 = 1 << 6;
    pub const COLOR_READ: u16 = 1 << 7;
    pub const COLOR_WRITE: u16 = 1 << 8;
    pub const DS_READ: u16 = 1 << 9;
    pub const DS_WRITE: u16 = 1 << 10;
    pub const TRANSFER_READ: u16 = 1 << 11;
    pub const TRANSFER_WRITE: u16 = 1 << 12;
    pub const PRESENT_READ: u16 = 1 << 13;
    pub const WRITES: u16 = STORAGE_WRITE | COLOR_WRITE | DS_WRITE | TRANSFER_WRITE;
    /// `MEMORY_READ | MEMORY_WRITE`.
    pub const ALL: u16 = (1 << 14) - 1;
    pub const READS: u16 = ALL & !WRITES;
}

/// Shader stage mask carried by shader-usage accesses (which shader binds the resource).
pub mod shader {
    pub const PRE_RASTER: u8 = 1;
    pub const FRAGMENT: u8 = 2;
    pub const COMPUTE: u8 = 4;
}

/// Image aspect bits.
pub mod aspect {
    pub const COLOR: u8 = 1;
    pub const DEPTH: u8 = 2;
    pub const STENCIL: u8 = 4;
}

/// Access flags.
pub mod access_flags {
    /// The range is written only by the host before submission (class A/B data, static
    /// textures): no GPU op writes it while it is live. The planner does not track such
    /// accesses; the checker does and reports a GPU write to such a range.
    pub const CPU_ONLY: u8 = 1;
}

/// Op flags.
pub mod op_flags {
    /// The draw may sample or load what it renders to (attachment feedback loop is intended;
    /// `VK_EXT_attachment_feedback_loop_layout`).
    pub const FEEDBACK: u8 = 1;
}

/// Image layouts (map to `VkImageLayout`; `FeedbackLoop` is
/// `ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT`).
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Layout {
    Undefined,
    General,
    ColorAttachment,
    DepthAttachment,
    DepthReadOnly,
    ShaderReadOnly,
    TransferSrc,
    TransferDst,
    Present,
    FeedbackLoop,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AccessKind {
    Read,
    Write,
    ReadWrite,
}

impl AccessKind {
    pub fn reads(self) -> bool {
        !matches!(self, AccessKind::Write)
    }
    pub fn writes(self) -> bool {
        !matches!(self, AccessKind::Read)
    }
}

/// Usage class of an access.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Usage {
    Vertex,
    Index,
    /// Indirect draw/dispatch arguments, read by the command processor on the GPU.
    Indirect,
    Uniform,
    Storage,
    Sampled,
    TransferSrc,
    TransferDst,
    Present,
}

/// An image subresource range. Layers are `[layer_base, layer_base + layer_count)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ImageRange {
    pub aspects: u8,
    pub mip_base: u8,
    pub mip_count: u8,
    pub layer_base: u16,
    pub layer_count: u16,
}

pub const MAX_MIPS: u8 = 16;
pub const MAX_LAYERS: u32 = 2048;

impl ImageRange {
    pub fn color(mip_base: u8, mip_count: u8) -> Self {
        ImageRange {
            aspects: aspect::COLOR,
            mip_base,
            mip_count,
            layer_base: 0,
            layer_count: 1,
        }
    }
    pub fn depth() -> Self {
        ImageRange {
            aspects: aspect::DEPTH,
            mip_base: 0,
            mip_count: 1,
            layer_base: 0,
            layer_count: 1,
        }
    }
    pub fn is_valid(&self) -> bool {
        self.aspects != 0
            && self.aspects & !7 == 0
            && self.mip_count >= 1
            && (self.mip_base as u32 + self.mip_count as u32) <= MAX_MIPS as u32
            && self.layer_count >= 1
            && (self.layer_base as u32 + self.layer_count as u32) <= MAX_LAYERS
    }
    pub fn layer_end(&self) -> u64 {
        self.layer_base as u64 + self.layer_count as u64
    }
}

/// The sub-range an access touches.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Range {
    Buffer {
        offset: u64,
        len: u64,
    },
    Image(ImageRange),
    /// Unknown guest memory reached through the address page table (wildcard over every
    /// buffer; images are not reachable this way). `res` is ignored.
    Memory,
    /// Any image of the bindless image array, sampled (wildcard over every image except the
    /// op's own attachments). `res` is ignored.
    ImageHeap,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Access {
    pub res: ResourceId,
    pub range: Range,
    pub kind: AccessKind,
    pub usage: Usage,
    /// `shader::*` mask for shader usages (0 = every stage of the op's pipeline).
    pub shader: u8,
    /// `access_flags::*`.
    pub flags: u8,
}

/// How a draw uses the depth attachment of its target set.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DepthUse {
    None,
    ReadOnly,
    ReadWrite,
}

/// One attachment: a single mip of an image, a layer range, optionally an MSAA resolve
/// destination (written at the end of the pass).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Attachment {
    pub res: ResourceId,
    pub range: ImageRange,
    pub resolve: Option<(ResourceId, ImageRange)>,
}

/// Colour attachments plus depth. Load/store needs are not part of the input: the planner
/// decides them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub struct TargetSet {
    pub color: [Option<Attachment>; 8],
    pub depth: Option<Attachment>,
}

impl TargetSet {
    pub fn is_valid(&self) -> bool {
        let one_mip = |r: &ImageRange| r.is_valid() && r.mip_count == 1;
        self.color.iter().flatten().all(|a| {
            one_mip(&a.range)
                && a.range.aspects == aspect::COLOR
                && a.resolve
                    .is_none_or(|(_, r)| one_mip(&r) && r.aspects == aspect::COLOR)
        }) && self.depth.is_none_or(|a| {
            one_mip(&a.range)
                && a.range.aspects & aspect::COLOR == 0
                && a.resolve
                    .is_none_or(|(_, r)| one_mip(&r) && r.aspects == a.range.aspects)
        })
    }
}

/// The title's sync packets and label writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SyncKind {
    /// End-of-pipe label write (segment label). `urgent`: a CPU waits on it (chunk recycling).
    Label { value: u64, urgent: bool },
    /// The drain idiom: label write immediately followed by a wait for that value on the same
    /// queue. An ordering point, not a real wait.
    Drain { value: u64 },
    /// Any other GPU wait (on a label written elsewhere). Forces a submit-batch boundary.
    Wait { id: u32 },
    /// Partial-flush / cache-flush events (EVENT_WRITE).
    PartialFlush { event: u8 },
    /// ACQUIRE_MEM cache action on a range.
    CacheAction { base: u64, size: u64, flags: u32 },
    /// PFP_SYNC_ME.
    PfpSync,
}

impl SyncKind {
    /// Whether the title uses this packet as a GPU ordering point (its own barrier hint).
    /// Label writes alone do not stall the GPU, so they are not.
    pub fn is_title_barrier(&self) -> bool {
        !matches!(self, SyncKind::Label { .. })
    }
    pub fn label(&self) -> Option<u64> {
        match *self {
            SyncKind::Label { value, .. } | SyncKind::Drain { value } => Some(value),
            _ => None,
        }
    }
}

/// Why an op runs in the safe lane.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum SafeReason {
    /// The upstream stage could not handle the op (code = its reason index).
    Upstream(u16),
    /// The access set is not known: treated as a wildcard read and write.
    UnknownAccess,
    /// An access was malformed (skipped; the op runs between full barriers).
    InvalidAccess,
    /// The target set was malformed: the draw is dropped (counted).
    InvalidTarget,
    /// The draw samples or writes its own attachment without the FEEDBACK flag.
    ImplicitFeedback,
}

impl SafeReason {
    pub const OWN: usize = 4;
    /// Dense index for counting: 0..4 own reasons, 4.. upstream codes (clamped to 63).
    pub fn index(self) -> usize {
        match self {
            SafeReason::UnknownAccess => 0,
            SafeReason::InvalidAccess => 1,
            SafeReason::InvalidTarget => 2,
            SafeReason::ImplicitFeedback => 3,
            SafeReason::Upstream(c) => Self::OWN + (c as usize).min(59),
        }
    }
    pub const SLOTS: usize = 64;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum OpKind {
    /// A draw into `targets[target]`.
    Draw {
        target: u32,
        depth: DepthUse,
    },
    Dispatch {
        indirect: bool,
    },
    Copy,
    /// A clear; its single write access names what is cleared. `value` is opaque.
    Clear {
        value: u32,
    },
    Present,
    Sync(SyncKind),
    /// The resource was created, uploaded or recycled outside the plan and is now in `layout`
    /// (images) with valid (`init`) or undefined contents. The producer guarantees earlier
    /// GPU use of it is complete or ordered.
    Define {
        res: ResourceId,
        layout: Layout,
        init: bool,
    },
    /// The resource is destroyed; its id may be reused after this point.
    Retire {
        res: ResourceId,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Op {
    pub kind: OpKind,
    /// Accesses are `accesses[acc_start .. acc_start + acc_len]`.
    pub acc_start: u32,
    pub acc_len: u16,
    pub flags: u8,
    pub safe: Option<SafeReason>,
}

impl Op {
    pub fn is_gpu_work(&self) -> bool {
        matches!(
            self.kind,
            OpKind::Draw { .. }
                | OpKind::Dispatch { .. }
                | OpKind::Copy
                | OpKind::Clear { .. }
                | OpKind::Present
        )
    }
}

/// The stage input: ops in publish order with flat access and target-set tables.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlanInput {
    pub ops: Vec<Op>,
    pub accesses: Vec<Access>,
    pub targets: Vec<TargetSet>,
}

impl PlanInput {
    pub fn op_accesses(&self, op: &Op) -> &[Access] {
        let s = op.acc_start as usize;
        let e = s + op.acc_len as usize;
        self.accesses.get(s..e).unwrap_or(&[])
    }

    /// Structural validation (indices into the tables). Content (ranges, target sets) is
    /// validated per op and routed to the safe lane instead.
    pub fn validate(&self) -> Result<(), crate::PlanError> {
        for (i, op) in self.ops.iter().enumerate() {
            let e = op.acc_start as u64 + op.acc_len as u64;
            if e > self.accesses.len() as u64 {
                return Err(crate::PlanError::AccessIndex { op: i as u32 });
            }
            if let OpKind::Draw { target, .. } = op.kind {
                if target as usize >= self.targets.len() {
                    return Err(crate::PlanError::TargetIndex { op: i as u32 });
                }
            }
        }
        Ok(())
    }

    /// Append an op with its accesses.
    pub fn push(&mut self, kind: OpKind, flags: u8, safe: Option<SafeReason>, acc: &[Access]) {
        let acc_start = self.accesses.len() as u32;
        let n = acc.len().min(u16::MAX as usize);
        self.accesses.extend_from_slice(&acc[..n]);
        self.ops.push(Op {
            kind,
            acc_start,
            acc_len: n as u16,
            flags,
            safe,
        });
    }
}

/// Stage and access bits of one access, given the op that performs it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sem {
    pub stage: u16,
    pub access: u16,
    pub read: bool,
    pub write: bool,
}

fn shader_stages(op: &OpKind, mask: u8) -> Option<u16> {
    match op {
        OpKind::Draw { .. } => {
            let m = if mask & (shader::PRE_RASTER | shader::FRAGMENT) == 0 {
                shader::PRE_RASTER | shader::FRAGMENT
            } else {
                mask
            };
            let mut s = 0;
            if m & shader::PRE_RASTER != 0 {
                s |= stage::PRE_RASTER;
            }
            if m & shader::FRAGMENT != 0 {
                s |= stage::FRAGMENT;
            }
            Some(s)
        }
        OpKind::Dispatch { .. } => Some(stage::COMPUTE),
        _ => None,
    }
}

/// The stage/access semantics of an access, or `None` when the access is malformed for its
/// op (such ops go to the safe lane with `InvalidAccess`). This is the specification shared by
/// planner, reference and checker.
pub fn access_sem(op: &OpKind, a: &Access) -> Option<Sem> {
    let (r, w) = (a.kind.reads(), a.kind.writes());
    let read_only = |stage: u16, acc: u16| {
        if w {
            None
        } else {
            Some(Sem {
                stage,
                access: acc,
                read: true,
                write: false,
            })
        }
    };
    // Range validity per usage.
    let range_ok = match a.range {
        Range::Buffer { len, .. } => len > 0 && !matches!(a.usage, Usage::Sampled | Usage::Present),
        Range::Image(ir) => {
            ir.is_valid()
                && !matches!(
                    a.usage,
                    Usage::Vertex | Usage::Index | Usage::Indirect | Usage::Uniform
                )
        }
        Range::Memory => matches!(
            a.usage,
            Usage::Storage | Usage::Uniform | Usage::Indirect | Usage::Vertex | Usage::Index
        ),
        Range::ImageHeap => a.usage == Usage::Sampled,
    };
    if !range_ok {
        return None;
    }
    let is_draw = matches!(op, OpKind::Draw { .. });
    let is_shader_op = matches!(op, OpKind::Draw { .. } | OpKind::Dispatch { .. });
    match a.usage {
        Usage::Vertex if is_draw => read_only(stage::VERTEX_INPUT, access::VERTEX_READ),
        Usage::Index if is_draw => read_only(stage::VERTEX_INPUT, access::INDEX_READ),
        Usage::Indirect if is_shader_op => read_only(stage::DRAW_INDIRECT, access::INDIRECT_READ),
        Usage::Uniform if is_shader_op => {
            read_only(shader_stages(op, a.shader)?, access::UNIFORM_READ)
        }
        Usage::Sampled if is_shader_op => {
            read_only(shader_stages(op, a.shader)?, access::SAMPLED_READ)
        }
        Usage::Storage if is_shader_op => {
            let mut acc = 0;
            if r {
                acc |= access::STORAGE_READ;
            }
            if w {
                acc |= access::STORAGE_WRITE;
            }
            Some(Sem {
                stage: shader_stages(op, a.shader)?,
                access: acc,
                read: r,
                write: w,
            })
        }
        Usage::TransferSrc if matches!(op, OpKind::Copy | OpKind::Present) => {
            read_only(stage::TRANSFER, access::TRANSFER_READ)
        }
        Usage::TransferDst if matches!(op, OpKind::Copy | OpKind::Clear { .. }) => {
            if a.kind != AccessKind::Write {
                None
            } else {
                Some(Sem {
                    stage: stage::TRANSFER,
                    access: access::TRANSFER_WRITE,
                    read: false,
                    write: true,
                })
            }
        }
        Usage::Present if matches!(op, OpKind::Present) => {
            read_only(stage::PRESENT, access::PRESENT_READ)
        }
        _ => None,
    }
}

/// The layout the planner chooses for an image access of this usage.
pub fn preferred_layout(usage: Usage, aspects: u8) -> Layout {
    match usage {
        Usage::Sampled => {
            if aspects & aspect::COLOR != 0 {
                Layout::ShaderReadOnly
            } else {
                Layout::DepthReadOnly
            }
        }
        Usage::Storage => Layout::General,
        Usage::TransferSrc => Layout::TransferSrc,
        Usage::TransferDst => Layout::TransferDst,
        Usage::Present => Layout::Present,
        _ => Layout::General,
    }
}

/// Whether an image access of `usage` is legal in `layout`. `feedback`: the op is allowed an
/// attachment feedback loop.
pub fn layout_ok(usage: Usage, aspects: u8, layout: Layout, feedback: bool) -> bool {
    match (usage, layout) {
        (Usage::Present, l) => l == Layout::Present,
        (_, Layout::General) => true,
        (Usage::Sampled | Usage::Storage, Layout::FeedbackLoop) => feedback,
        (Usage::Sampled, Layout::ShaderReadOnly) => aspects & aspect::COLOR != 0,
        (Usage::Sampled, Layout::DepthReadOnly) => aspects & aspect::COLOR == 0,
        (Usage::TransferSrc, Layout::TransferSrc) => true,
        (Usage::TransferDst, Layout::TransferDst) => true,
        _ => false,
    }
}

/// Attachment role inside a pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttachRole {
    Color,
    DepthRw,
    DepthRo,
    Resolve,
}

/// Stage/access of draw-time attachment use.
pub fn attach_sem(role: AttachRole) -> Sem {
    match role {
        AttachRole::Color => Sem {
            stage: stage::COLOR_OUTPUT,
            access: access::COLOR_READ | access::COLOR_WRITE,
            read: true,
            write: true,
        },
        AttachRole::DepthRw => Sem {
            stage: stage::EARLY_TESTS | stage::LATE_TESTS,
            access: access::DS_READ | access::DS_WRITE,
            read: true,
            write: true,
        },
        AttachRole::DepthRo => Sem {
            stage: stage::EARLY_TESTS | stage::LATE_TESTS,
            access: access::DS_READ,
            read: true,
            write: false,
        },
        AttachRole::Resolve => Sem {
            stage: stage::COLOR_OUTPUT,
            access: access::COLOR_WRITE,
            read: false,
            write: true,
        },
    }
}

/// Whether an attachment layout is legal for the role.
pub fn attach_layout_ok(role: AttachRole, layout: Layout) -> bool {
    match role {
        AttachRole::Color => matches!(
            layout,
            Layout::ColorAttachment | Layout::General | Layout::FeedbackLoop
        ),
        AttachRole::Resolve => matches!(
            layout,
            Layout::ColorAttachment
                | Layout::DepthAttachment
                | Layout::General
                | Layout::FeedbackLoop
        ),
        AttachRole::DepthRw => matches!(
            layout,
            Layout::DepthAttachment | Layout::General | Layout::FeedbackLoop
        ),
        AttachRole::DepthRo => matches!(
            layout,
            Layout::DepthAttachment
                | Layout::DepthReadOnly
                | Layout::General
                | Layout::FeedbackLoop
        ),
    }
}

/// Whether a layout allows sampled reads (for the image-heap wildcard).
pub fn sampleable(layout: Layout, aspect_bit: u8) -> bool {
    layout_ok(Usage::Sampled, aspect_bit, layout, false)
}

/// Tracking plane of an image subresource: one per (aspect, mip); layers are the interval
/// inside a plane. Buffers use plane 0 with byte offsets.
pub fn plane(aspect_index: u8, mip: u8) -> u8 {
    aspect_index * MAX_MIPS + mip
}

/// Aspect bit to index (COLOR 0, DEPTH 1, STENCIL 2).
pub fn aspect_index(bit: u8) -> u8 {
    match bit {
        aspect::COLOR => 0,
        aspect::DEPTH => 1,
        _ => 2,
    }
}

/// Iterate the single aspect bits of a mask.
pub fn aspect_bits(mask: u8) -> impl Iterator<Item = u8> {
    [aspect::COLOR, aspect::DEPTH, aspect::STENCIL]
        .into_iter()
        .filter(move |b| mask & b != 0)
}

/// Iterate the stage bits of a mask as indices.
pub fn stage_indices(mask: u16) -> BitIter {
    BitIter(mask & stage::ALL)
}

/// Iterator over the set bit positions of a mask.
#[derive(Clone, Copy, Debug)]
pub struct BitIter(u16);

impl Iterator for BitIter {
    type Item = usize;
    #[inline]
    fn next(&mut self) -> Option<usize> {
        if self.0 == 0 {
            return None;
        }
        let i = self.0.trailing_zeros() as usize;
        self.0 &= self.0 - 1;
        Some(i)
    }
}
