//! Output of the PLAN stage.
//!
//! A plan is a list of nodes in op order. Each node covers a contiguous op range and is one of:
//! a render pass (dynamic rendering: attachments with layout and load/store ops), a group of
//! compute/transfer work, a present, or an empty node holding only sync ops. Barriers are
//! attached to nodes (`pre`, and `post` for safe-lane nodes) and are complete: a node can be
//! recorded on any worker without looking at its neighbours. Batches say where the stream is
//! cut into separate submissions and which labels are signalled when each one completes.

use crate::model::{ImageRange, Layout, ResourceId, SafeReason};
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
        self.src_stage == 0 && self.dst_stage == 0 && self.src_access == 0 && self.dst_access == 0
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
    /// Safe-lane ops by `SafeReason::index`.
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
        by.resize(SafeReason::SLOTS, 0);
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
                    if g.src_stage == crate::model::stage::ALL
                        && g.dst_stage == crate::model::stage::ALL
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
