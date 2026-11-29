//! What the scan stage emits per segment.

use crate::IrError;
use crate::id::{FrameIndex, OpId};
use crate::ops::Op;
use crate::segment::Segment;
use crate::state::{GROUP_COUNT, Group, GroupId, GroupVersion, RegRef, SnapshotId, StateSnapshot};
use serde::{Deserialize, Serialize};

/// Hashes of a queue's raw register files, in the oracle dump's definition (KytyPS5
/// PSVIORACLE format v1, §1.1): XXH3-64 (seed 0) of the full context (0x400 dwords), SH
/// (0x300) and user-config (0x4000) arrays as little-endian bytes, and of the "written" flag
/// bytes (0/1 per register, context then SH then user config, 18,176 bytes).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct RegHashes {
    pub cx: u64,
    pub sh: u64,
    pub uc: u64,
    pub written: u64,
}

/// Register-file hashes at one draw or dispatch (after the register writes before it).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct OpHash {
    /// Index into the segment's `ops`.
    pub op: u32,
    pub hashes: RegHashes,
}

/// Verification data of a segment (ARCHITECTURE §12).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SegmentVerify {
    /// Hashes of the queue's register files after the segment.
    pub reg_hashes_after: RegHashes,
    /// Per draw / dispatch hashes (empty unless enabled).
    pub op_hashes: Vec<OpHash>,
    /// Self-containment: consumed registers read by an op of this segment before any packet of
    /// this segment wrote them (and written by an earlier segment), in first-read order.
    pub read_before_write: Vec<RegRef>,
}

/// Snapshot / group-version retirement (REVIEW-1 S14, B6): once a consumer has processed this
/// segment's ops, no op of any later segment references a snapshot with id below
/// `snapshots_before`, nor a version of group `g` with id below `groups_before[g.index()]`.
/// Consumers keeping an id -> content map may free those entries. The scan computes it as the
/// minimum over all queues of the queue's current snapshot / current version of each group
/// (state is inherited, so an idle queue keeps its state alive). Default (all zero) retires
/// nothing.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RetireWatermark {
    pub snapshots_before: SnapshotId,
    pub groups_before: [GroupId; GROUP_COUNT],
}

impl RetireWatermark {
    pub fn snapshot_dead(&self, id: SnapshotId) -> bool {
        id < self.snapshots_before
    }

    pub fn group_dead(&self, group: Group, id: GroupId) -> bool {
        id < self.groups_before[group.index()]
    }
}

/// The scan output of one segment. Buffers are reused by the producer between segments.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SegmentOutput {
    pub segment: Segment,
    pub ops: Vec<Op>,
    /// Group versions created in this segment (ids increase).
    pub groups: Vec<GroupVersion>,
    pub group_values: Vec<u32>,
    /// Snapshots created in this segment (ids increase).
    pub snapshots: Vec<StateSnapshot>,
    /// User-data words referenced by draw / dispatch records.
    pub user_data: Vec<u32>,
    /// WRITE_DATA payloads.
    pub payload: Vec<u32>,
    pub verify: SegmentVerify,
    /// Frame index of the segment's first op (see [`crate::id`]: a frame ends with the flip
    /// packet).
    #[serde(default)]
    pub frame: FrameIndex,
    /// What downstream may free after this segment (snapshots, group versions).
    #[serde(default)]
    pub retire: RetireWatermark,
}

impl SegmentOutput {
    /// Empties every buffer, keeping capacity.
    pub fn clear(&mut self) {
        self.segment.spans.clear();
        self.segment.end = None;
        self.segment.start = None;
        self.segment.label = None;
        self.segment.packets = 0;
        self.segment.dwords = 0;
        self.ops.clear();
        self.groups.clear();
        self.group_values.clear();
        self.snapshots.clear();
        self.user_data.clear();
        self.payload.clear();
        self.verify.op_hashes.clear();
        self.verify.read_before_write.clear();
        self.verify.reg_hashes_after = RegHashes::default();
    }

    /// Frame of op `index`: the segment's frame plus the flip ops before it in this segment
    /// (the flip op itself still belongs to the frame it ends). O(index): per-op loops use
    /// [`Self::op_ids`] / [`Self::op_frames`].
    pub fn frame_of(&self, index: usize) -> FrameIndex {
        let flips = self
            .ops
            .iter()
            .take(index.min(self.ops.len()))
            .filter(|o| matches!(o, Op::Flip { .. }))
            .count() as u32;
        self.frame.saturating_add(flips)
    }

    /// Frame index after the segment (= the next segment's `frame` on any queue).
    pub fn frame_after(&self) -> FrameIndex {
        self.frame_of(self.ops.len())
    }

    /// The stable identity of op `index` (see [`crate::id`]). O(index) (counts flips): per-op
    /// loops use [`Self::op_ids`].
    pub fn op_id(&self, index: usize) -> OpId {
        OpId::new(
            self.segment.seq,
            index as u32,
            self.segment.queue,
            self.frame_of(index),
        )
    }

    /// Ids of every op, in order (one pass, no quadratic frame counting).
    pub fn op_ids(&self) -> impl Iterator<Item = OpId> + '_ {
        let mut frame = self.frame;
        self.ops.iter().enumerate().map(move |(i, o)| {
            let id = OpId::new(self.segment.seq, i as u32, self.segment.queue, frame);
            if matches!(o, Op::Flip { .. }) {
                frame = frame.saturating_add(1);
            }
            id
        })
    }

    /// Frame of every op, in order (one pass).
    pub fn op_frames(&self) -> impl Iterator<Item = FrameIndex> + '_ {
        self.op_ids().map(|id| id.frame)
    }

    pub fn draws(&self) -> usize {
        self.ops.iter().filter(|o| matches!(o, Op::Draw(_))).count()
    }

    pub fn dispatches(&self) -> usize {
        self.ops
            .iter()
            .filter(|o| matches!(o, Op::Dispatch(_)))
            .count()
    }

    /// Values of a group version created in this segment.
    pub fn group_values(&self, v: &GroupVersion) -> &[u32] {
        let s = v.start as usize;
        self.group_values.get(s..s + v.len as usize).unwrap_or(&[])
    }

    /// Checks internal consistency: ranges inside their buffers, versions sized by their group,
    /// ids increasing, op hashes pointing at draws / dispatches.
    pub fn validate(&self) -> Result<(), IrError> {
        let bad = |s: String| Err(IrError::Invalid(s));
        self.segment.validate()?;
        let mut last = None;
        for v in &self.groups {
            if v.len as usize != v.group.len() {
                return bad(format!("group version {:?} has {} values", v.id, v.len));
            }
            if v.start as usize + v.len as usize > self.group_values.len() {
                return bad(format!("group version {:?} out of range", v.id));
            }
            if last.is_some_and(|l| l >= v.id) {
                return bad("group ids not increasing".into());
            }
            last = Some(v.id);
        }
        let mut last = None;
        for s in &self.snapshots {
            if last.is_some_and(|l| l >= s.id) {
                return bad("snapshot ids not increasing".into());
            }
            last = Some(s.id);
        }
        for op in &self.ops {
            let ud = match op {
                Op::Draw(d) => Some(d.user_data),
                Op::Dispatch(d) => Some(d.user_data),
                Op::WriteData {
                    payload_start, len, ..
                } => {
                    if *payload_start as usize + *len as usize > self.payload.len() {
                        return bad("write-data payload out of range".into());
                    }
                    None
                }
                _ => None,
            };
            if let Some(u) = ud
                && u.start as usize + u.total() as usize > self.user_data.len()
            {
                return bad("user data out of range".into());
            }
        }
        for h in &self.verify.op_hashes {
            if !self
                .ops
                .get(h.op as usize)
                .is_some_and(|o| o.is_draw_or_dispatch())
            {
                return bad(format!(
                    "op hash {} does not point at a draw or dispatch",
                    h.op
                ));
            }
        }
        Ok(())
    }
}
