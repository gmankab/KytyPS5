//! The PLAN stage's input and output contract (REVIEW-1 B1). The planner's logic and the
//! shared access semantics (`access_sem`, layouts, the checker) stay in `psvi-plan`, which
//! re-exports these types as `psvi_plan::model` and `psvi_plan::plan`.
//!
//! - [`input`]: resolved ops in publish order with access sets and target sets, plus the
//!   per-op [`input::OpMeta`] table: op identity ([`crate::OpId`]: segment, op, queue,
//!   frame), the packet, and the host action the submit/complete side performs at the op's
//!   position (label write with address, value and width; memory write; present; raw range).
//!   Define / Retire of resources are ops ([`input::OpKind::Define`] / `Retire`).
//! - [`output`]: nodes, barriers, passes, batches.

pub mod input {
    //! Input model of the PLAN stage. Abstract but Vulkan-shaped stage/access/layout
    //! vocabulary, so the record stage maps it 1:1 to `VkPipelineStageFlags2`,
    //! `VkAccessFlags2` and `VkImageLayout`.

    use crate::id::OpId;
    pub use crate::reason::SafeReason;
    use crate::resolved::{FlipRequest, LabelTarget, MemWrite};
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

    /// What the submit/complete side does at an op's position (in op order, when the batch holding
    /// the op completes). Labels go to `psvi_sync::LabelTable`; memory writes are performed by the
    /// complete stage in op order (see [`MemWrite`]); a present goes to the presentation sink;
    /// an unsupported raw range goes to the safe-lane executor.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
    pub enum HostAction {
        #[default]
        None,
        Label(LabelTarget),
        MemWrite(MemWrite),
        Present(FlipRequest),
        /// A raw packet range for the safe lane (`[packet, packet + 4 * dwords)`).
        RawRange {
            dwords: u32,
        },
    }

    /// Per-op metadata of the plan input (same index as `PlanInput::ops`).
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
    pub struct OpMeta {
        pub id: OpId,
        /// Guest address of the op's packet (0 for ops the adapter synthesised, e.g. Define).
        pub packet: u64,
        pub host: HostAction,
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
        /// GPU use of it is complete or ordered. An image plane in `Undefined` layout holds no
        /// contents (Vulkan semantics): `init` applies to buffers and to images in any other
        /// layout.
        ///
        /// A Define of a fresh id (never defined, or retired before the node holding the
        /// Define began) takes effect at the START of its node: the node's pre-barriers may
        /// already name the id, so the record stage creates / binds the resource before it
        /// records the node's pre-barriers. A Define of a live id ends the open node.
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
        /// Empty, or one entry per op (op identity, packet, host action).
        #[serde(default)]
        pub meta: Vec<OpMeta>,
        /// Payload words of `HostAction::MemWrite` with a `Data` source.
        #[serde(default)]
        pub words: Vec<u32>,
    }

    impl PlanInput {
        pub fn op_accesses(&self, op: &Op) -> &[Access] {
            let s = op.acc_start as usize;
            let e = s + op.acc_len as usize;
            self.accesses.get(s..e).unwrap_or(&[])
        }

        /// Structural validation (indices into the tables). Content (ranges, target sets) is
        /// validated per op and routed to the safe lane instead.
        pub fn validate(&self) -> Result<(), crate::IrError> {
            for (i, op) in self.ops.iter().enumerate() {
                let e = op.acc_start as u64 + op.acc_len as u64;
                if e > self.accesses.len() as u64 {
                    return Err(crate::IrError::Invalid(format!(
                        "plan op {i}: access range outside the access table"
                    )));
                }
                if let OpKind::Draw { target, .. } = op.kind {
                    if target as usize >= self.targets.len() {
                        return Err(crate::IrError::Invalid(format!(
                            "plan op {i}: target index outside the target table"
                        )));
                    }
                }
            }
            if !self.meta.is_empty() && self.meta.len() != self.ops.len() {
                return Err(crate::IrError::Invalid(format!(
                    "plan input has {} meta entries for {} ops",
                    self.meta.len(),
                    self.ops.len()
                )));
            }
            Ok(())
        }

        /// The op's metadata, if the input carries metadata.
        pub fn meta(&self, op: usize) -> Option<&OpMeta> {
            self.meta.get(op)
        }

        /// The label a label / drain op writes (address, value, width), from the metadata.
        pub fn label_of(&self, op: usize) -> Option<LabelTarget> {
            match self.meta.get(op)?.host {
                HostAction::Label(l) => Some(l),
                _ => None,
            }
        }

        /// Append an op with its accesses and metadata. Mixing `push` and `push_meta` on one
        /// input is a contract violation (`validate` reports it).
        pub fn push_meta(
            &mut self,
            kind: OpKind,
            flags: u8,
            safe: Option<SafeReason>,
            acc: &[Access],
            meta: OpMeta,
        ) {
            self.push(kind, flags, safe, acc);
            self.meta.push(meta);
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
}

pub mod output {
    //! Output of the PLAN stage.
    //!
    //! A plan is a list of nodes in op order. Each node covers a contiguous op range and is one of:
    //! a render pass (dynamic rendering: attachments with layout and load/store ops), a group of
    //! compute/transfer work, a present, or an empty node holding only sync ops. Barriers are
    //! attached to nodes (`pre`, and `post` for safe-lane nodes) and are complete: a node can be
    //! recorded on any worker without looking at its neighbours. Batches say where the stream is
    //! cut into separate submissions and which labels are signalled when each one completes.

    use super::input::{ImageRange, Layout, ResourceId, SafeReason};
    use serde::{Deserialize, Serialize};

    pub const NONE: u32 = u32::MAX;

    /// A global memory barrier (`VkMemoryBarrier2`). Buffer barriers are always expressed this
    /// way; so are image barriers without a layout change.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
    pub struct MemBarrier {
        pub src_stage: u16,
        pub src_access: u16,
        pub dst_stage: u16,
        pub dst_access: u16,
    }

    impl MemBarrier {
        pub fn is_empty(&self) -> bool {
            self.src_stage == 0
                && self.dst_stage == 0
                && self.src_access == 0
                && self.dst_access == 0
        }
    }

    /// A layout transition (`VkImageMemoryBarrier2`) on one aspect, a mip range and a layer range.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
    pub struct ImageBarrier {
        pub res: ResourceId,
        pub aspect: u8,
        pub layer_base: u16,
        pub layer_count: u16,
        pub old: Layout,
        pub new: Layout,
        pub mip_base: u8,
        pub mip_count: u8,
        pub src_stage: u16,
        pub src_access: u16,
        pub dst_stage: u16,
        pub dst_access: u16,
    }

    /// One pipeline barrier command (`vkCmdPipelineBarrier2`): an optional global memory barrier
    /// plus `image_barriers[img_start .. img_start + img_len]`.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
    pub struct BarrierSet {
        pub global: Option<MemBarrier>,
        pub img_start: u32,
        pub img_len: u32,
    }

    impl BarrierSet {
        pub fn is_empty(&self) -> bool {
            self.global.is_none() && self.img_len == 0
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
    pub enum LoadOp {
        Load,
        /// Cleared at pass begin with the value of the (folded) clear op `op`.
        Clear {
            op: u32,
        },
        /// Contents never written before: nothing to load.
        DontCare,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
    pub enum StoreOp {
        Store,
        /// Read-only attachment: nothing written (`STORE_OP_NONE`).
        None,
        DontCare,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
    pub struct AttachmentPlan {
        pub res: ResourceId,
        pub range: ImageRange,
        pub layout: Layout,
        pub load: LoadOp,
        pub store: StoreOp,
        /// MSAA resolve destination, written at pass end in `ColorAttachment` (colour) or
        /// `DepthAttachment` (depth) layout.
        pub resolve: Option<(ResourceId, ImageRange)>,
        /// Layout of the resolve destination during the pass.
        pub resolve_layout: Layout,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
    pub struct PassInfo {
        /// Index into the input's target table.
        pub target: u32,
        pub color: [Option<AttachmentPlan>; 8],
        pub depth: Option<AttachmentPlan>,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
    pub enum NodeKind {
        /// A render pass; draws and in-pass clears.
        Pass,
        /// Compute dispatches, copies and transfer clears with no barrier between them.
        Group,
        /// A present (always the last node of its batch).
        Present,
        /// Only sync / define / retire ops; records nothing but its barriers.
        Empty,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
    pub struct Node {
        pub kind: NodeKind,
        /// Ops `[ops_start, ops_end)` of the input, in order. Sync ops inside are markers.
        /// Order of a node: the leading non-GPU ops (sync markers, define/retire) first, then
        /// `pre`, then the remaining ops, then `post`.
        pub ops_start: u32,
        pub ops_end: u32,
        /// GPU ops (draws, dispatches, copies, clears, presents) in the range.
        pub gpu_ops: u32,
        pub pre: BarrierSet,
        /// Only for safe-lane nodes: the full barrier after the op.
        pub post: BarrierSet,
        /// Index into `Plan::passes` for `Pass` nodes, else `NONE`.
        pub pass: u32,
        pub safe: Option<SafeReason>,
    }

    /// A submission batch: nodes `[node_start, node_end)`.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
    pub struct Batch {
        pub node_start: u32,
        pub node_end: u32,
        /// A general wait op at the start of the batch: the submission must wait for it.
        pub wait: Option<u32>,
        /// Label ops (indices into the input ops) signalled when the batch completes:
        /// `Plan::labels[labels_start .. labels_start + labels_len]`, in op order.
        pub labels_start: u32,
        pub labels_len: u32,
    }

    /// Counters for one plan call.
    #[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
    pub struct PlanStats {
        pub ops: u32,
        pub draws: u32,
        pub dispatches: u32,
        pub copies: u32,
        pub clears: u32,
        pub passes: u32,
        pub groups: u32,
        pub empty_nodes: u32,
        pub batches: u32,
        /// Non-empty barrier sets = `vkCmdPipelineBarrier2` calls.
        pub barrier_cmds: u32,
        pub global_barriers: u32,
        pub image_barriers: u32,
        /// Barrier sets that are full (ALL_COMMANDS/MEMORY_READ|WRITE).
        pub full_barriers: u32,
        pub folded_clears: u32,
        pub in_pass_clears: u32,
        pub load_dont_care: u32,
        /// Node splits by cause: hazard inside the node, target or kind change, batch cut, full
        /// barrier (wildcard / hint / safe lane).
        pub split_hazard: u32,
        pub split_change: u32,
        pub split_cut: u32,
        pub split_full: u32,
        /// Title barrier hints (drain, partial flush, cache action, PFP sync, wait) seen.
        pub hints: u32,
        /// Hints followed (at the next GPU op) by a node with a barrier.
        pub hints_with_barrier: u32,
        /// Barrier sets not preceded by a hint since the previous GPU op.
        pub barriers_without_hint: u32,
        /// Accesses touching the page-table wildcard.
        pub wildcard_ops: u32,
        pub heap_read_ops: u32,
        pub safe_lane: u32,
        /// Safe-lane ops by `SafeReason::index` (`SafeReason::COUNT` slots).
        pub safe_by_reason: Vec<u32>,
    }

    /// The stage output.
    #[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
    pub struct Plan {
        pub nodes: Vec<Node>,
        pub passes: Vec<PassInfo>,
        pub image_barriers: Vec<ImageBarrier>,
        pub batches: Vec<Batch>,
        pub labels: Vec<u32>,
        pub stats: PlanStats,
    }

    impl Plan {
        pub fn clear(&mut self) {
            self.nodes.clear();
            self.passes.clear();
            self.image_barriers.clear();
            self.batches.clear();
            self.labels.clear();
            let mut by = std::mem::take(&mut self.stats.safe_by_reason);
            by.clear();
            by.resize(SafeReason::COUNT, 0);
            self.stats = PlanStats {
                safe_by_reason: by,
                ..PlanStats::default()
            };
        }

        pub fn images(&self, b: &BarrierSet) -> &[ImageBarrier] {
            let s = b.img_start as usize;
            self.image_barriers
                .get(s..s + b.img_len as usize)
                .unwrap_or(&[])
        }

        /// Recompute the barrier counters from the nodes (used for every planner, so counts are
        /// comparable).
        pub fn count_barriers(&mut self) {
            let (mut cmds, mut glob, mut img, mut full) = (0, 0, 0, 0);
            for n in &self.nodes {
                for b in [&n.pre, &n.post] {
                    if b.is_empty() {
                        continue;
                    }
                    cmds += 1;
                    img += b.img_len;
                    if let Some(g) = b.global {
                        glob += 1;
                        if g.src_stage == super::input::stage::ALL
                            && g.dst_stage == super::input::stage::ALL
                        {
                            full += 1;
                        }
                    }
                }
            }
            self.stats.barrier_cmds = cmds;
            self.stats.global_barriers = glob;
            self.stats.image_barriers = img;
            self.stats.full_barriers = full;
        }
    }
}
