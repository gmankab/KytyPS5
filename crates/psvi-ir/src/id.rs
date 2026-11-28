//! Op identity and the frame boundary: one definition for every stage after intake.
//!
//! # Op identity
//! Every op the scan emits is identified by [`OpId`]: the segment it came from (the scan's
//! global publish-order sequence number, [`crate::Segment::seq`]), its index in that segment's
//! [`crate::SegmentOutput::ops`], the queue, and the frame it belongs to. Resolve, plan, record,
//! submit and complete carry the id unchanged, so any stage can name the scan op (and through
//! its packet address the guest bytes) an output item came from. Ids are ordered by
//! (segment, op), which is publish order over all queues.
//!
//! # Frame boundary
//! **A frame ends with the flip packet in the command stream** (scan's [`crate::Op::Flip`],
//! the AGC flip block; one per frame, K4 §6, E3). Frame `n` is every op after the `n`-th flip
//! op the scan has walked (on any queue; flips appear on the graphics queue) up to and including
//! the `n+1`-th flip op. The first frame of a run is frame 0. The scan counts flips and stamps
//! [`crate::SegmentOutput::frame`] (frame of the segment's first op); a segment that contains a
//! flip spans two frames, see [`crate::SegmentOutput::frame_of`].
//!
//! Intake events of kind `Flip` and `SuspendPoint` are *intake events*, not frame boundaries:
//! the flip event is the host's notification that a flip call happened (it may precede or
//! follow the walk of the segment holding the flip packet), and the suspend point is the
//! guest's own CPU-side frame mark (`sceAgcSuspendPoint`), which says nothing about where the
//! GPU stream is. Stages that need "per frame" (cache ageing, heap ageing, statistics, the
//! replay tools' frame ranges) use the op frame defined here; a host that wants CPU-side
//! pacing uses the intake events.

use serde::{Deserialize, Serialize};

/// Frame index (see the module docs): 0 for the ops before the first flip packet.
pub type FrameIndex = u32;

/// Stable identity of a scan op, carried through every later stage.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct OpId {
    /// The scan segment ([`crate::Segment::seq`], publish order over all queues).
    pub segment: u32,
    /// Index into that segment's `ops`.
    pub op: u32,
    /// The queue the segment ran on.
    pub queue: u32,
    /// The frame the op belongs to (module docs).
    pub frame: FrameIndex,
}

impl OpId {
    pub const fn new(segment: u32, op: u32, queue: u32, frame: FrameIndex) -> Self {
        Self {
            segment,
            op,
            queue,
            frame,
        }
    }

    /// The publish-order key: (segment, op).
    pub const fn order_key(&self) -> u64 {
        ((self.segment as u64) << 32) | self.op as u64
    }
}

impl PartialOrd for OpId {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for OpId {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.order_key()
            .cmp(&other.order_key())
            .then(self.queue.cmp(&other.queue))
            .then(self.frame.cmp(&other.frame))
    }
}

/// A `[start, start + len)` range into one of a batch's flat tables (no per-op allocation).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Span32 {
    pub start: u32,
    pub len: u32,
}

impl Span32 {
    pub const EMPTY: Span32 = Span32 { start: 0, len: 0 };

    pub const fn new(start: u32, len: u32) -> Self {
        Self { start, len }
    }

    /// The span covering what `push` appended to `table` since its length was `before`.
    pub fn since<T>(table: &[T], before: usize) -> Self {
        Self {
            start: before as u32,
            len: (table.len() - before.min(table.len())) as u32,
        }
    }

    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The items of `table` in the span (empty when out of range; never panics).
    pub fn get<'a, T>(&self, table: &'a [T]) -> &'a [T] {
        let s = self.start as usize;
        table
            .get(s..s.saturating_add(self.len as usize))
            .unwrap_or(&[])
    }

    pub fn in_bounds(&self, table_len: usize) -> bool {
        (self.start as u64 + self.len as u64) <= table_len as u64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ids_order_by_publish_order() {
        let a = OpId::new(3, 9, 0, 0);
        let b = OpId::new(4, 0, 32, 0);
        let c = OpId::new(4, 1, 0, 1);
        assert!(a < b && b < c);
        assert_eq!(a.order_key(), (3 << 32) | 9);
    }

    #[test]
    fn spans_never_panic() {
        let t = [1, 2, 3];
        assert_eq!(Span32::new(1, 2).get(&t), &[2, 3]);
        assert_eq!(Span32::new(2, 5).get(&t), &[] as &[i32]);
        assert_eq!(Span32::new(u32::MAX, u32::MAX).get(&t), &[] as &[i32]);
        let mut v = vec![0u8; 2];
        let before = v.len();
        v.extend([1, 2, 3]);
        assert_eq!(Span32::since(&v, before), Span32::new(2, 3));
        assert!(Span32::new(2, 3).in_bounds(5) && !Span32::new(3, 3).in_bounds(5));
    }
}
