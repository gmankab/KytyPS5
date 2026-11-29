//! Optional diagnostics of one plan call (`Planner::set_explain`): why each node ended and
//! what each barrier set orders. Off by default; when off the planner pays one branch per
//! split and per barrier contribution.

use crate::model::{OpKind, ResourceId, Usage};
use crate::plan::NodeKind;

/// Kind of a hazard that kept an op out of the open node.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum HazardKind {
    /// Read after a write inside the open node.
    Raw,
    /// Write after a read inside the open node.
    War,
    /// Write after a write inside the open node.
    Waw,
    /// A layout transition of a range the open node uses.
    Layout,
    /// An image write after an image-heap read inside the open node.
    HeapWar,
}

/// Why the open node was closed before an op (or at a sync op).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Boundary {
    /// A dependency on an access inside the open node (see [`Hazard`]).
    Hazard,
    /// A draw with another target set.
    TargetChange,
    /// A depth-writing draw after the pass opened its depth attachment read-only.
    DepthRoToRw,
    /// The draw's sampled/storage accesses of its own attachments need a layout the pass
    /// cannot give (no feedback loop declared).
    AttachmentFit,
    /// A dispatch / copy / clear after a pass, or a draw after a compute group.
    KindChange,
    /// A Define / Retire of a resource while a node was open.
    Lifetime,
    /// A present.
    Present,
    /// A full barrier (wildcard / hint policy) that cannot be hoisted to the node start.
    Full,
    /// A safe-lane op.
    SafeLane,
    /// A submit-batch cut (label size heuristic, size limit).
    Cut,
    /// A general wait (forces a batch).
    Wait,
    /// A pass opened by clears folded into its load ops.
    FoldedClear,
}

/// The access pair behind a hazard split or a barrier contribution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Hazard {
    pub kind: HazardKind,
    pub res: ResourceId,
    pub image: bool,
    /// Byte range (buffers) or layer range (images) of the conflicting segment.
    pub lo: u64,
    pub hi: u64,
    /// Earlier access: its stages and (for writes) access bits.
    pub src_stage: u16,
    pub src_access: u16,
    /// The new access.
    pub dst_stage: u16,
    pub dst_access: u16,
    pub dst_usage: Usage,
}

/// One node boundary.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Split {
    /// The op index that could not join (or the sync op that cut).
    pub op: u32,
    /// The kind of the node that was closed.
    pub closed: NodeKind,
    /// The kind of the op that could not join.
    pub next: Option<OpKind>,
    pub boundary: Boundary,
    pub hazard: Option<Hazard>,
}

/// One contribution to a node's pre-barrier set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BarrierPart {
    /// Index of the node (in this plan's `nodes`).
    pub node: u32,
    /// Layout transition (image barrier) rather than a memory dependency.
    pub transition: bool,
    /// A full barrier (wildcard / safe lane); the other fields are zero.
    pub full: bool,
    pub hazard: Hazard,
}

/// Diagnostics of one plan call.
#[derive(Clone, Debug, Default)]
pub struct Explain {
    pub splits: Vec<Split>,
    pub parts: Vec<BarrierPart>,
}
