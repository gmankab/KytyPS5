//! A segment: one released command range as the scan walked it.

use serde::{Deserialize, Serialize};

/// A contiguous guest byte range the scan walked (dword aligned).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Span {
    pub addr: u64,
    pub dwords: u32,
}

impl Span {
    pub fn end(&self) -> u64 {
        self.addr + u64::from(self.dwords) * 4
    }
}

/// What exposed the segment.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum SegmentStart {
    /// A submit started a walk.
    Submit,
    /// A release resumed the walk parked on a REWIND.
    Release,
    /// A submit that waited behind an earlier walk of the same queue started when that one ended.
    Queued,
}

/// Why the walk of a segment stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum SegmentEnd {
    /// Parked on the unreleased REWIND at `rewind` (the next release continues there).
    Suspended { rewind: u64 },
    /// The command buffer ran to its end.
    Done,
    /// Guest memory at `addr` was unreadable (packet at `at`).
    Fault { at: u64, addr: u64 },
    /// The stream did not decode at `at`.
    DecodeError { at: u64 },
    /// A budget was exceeded at `at` (runaway chain, packet or output budget).
    Limit { at: u64 },
    /// A REWIND was reached inside a called buffer (cannot be resumed).
    SuspendedInCall { rewind: u64 },
}

impl SegmentEnd {
    pub fn is_error(&self) -> bool {
        !matches!(self, SegmentEnd::Suspended { .. } | SegmentEnd::Done)
    }
}

/// The segment's end-of-pipe label: the `RELEASE_MEM` immediately before the REWIND (or buffer
/// end) the segment stops at. Its address and value are read from the released bytes, because
/// they are patched just before release. // K2 §2C, K4 §2.1
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EopLabel {
    /// Guest address of the RELEASE_MEM packet.
    pub packet: u64,
    pub address: u64,
    pub value: u64,
    pub is64: bool,
}

/// Identity of a segment.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Segment {
    /// Sequence number in publish order (0, 1, 2, ... over all queues).
    pub seq: u32,
    /// The intake event that exposed it.
    pub event_seq: u64,
    pub queue: u32,
    pub start: Option<SegmentStart>,
    /// The byte ranges walked, in execution order.
    pub spans: Vec<Span>,
    pub end: Option<SegmentEnd>,
    pub label: Option<EopLabel>,
    /// Packets and dwords walked.
    pub packets: u32,
    pub dwords: u32,
}

impl Segment {
    pub fn new(seq: u32, event_seq: u64, queue: u32, start: SegmentStart) -> Self {
        Self {
            seq,
            event_seq,
            queue,
            start: Some(start),
            ..Default::default()
        }
    }

    /// Bytes covered by the spans.
    pub fn bytes(&self) -> u64 {
        self.spans.iter().map(|s| u64::from(s.dwords) * 4).sum()
    }

    pub fn validate(&self) -> Result<(), crate::IrError> {
        if self.start.is_none() || self.end.is_none() {
            return Err(crate::IrError::Invalid(format!(
                "segment {} has no start or end",
                self.seq
            )));
        }
        if self.spans.iter().any(|s| s.addr % 4 != 0) {
            return Err(crate::IrError::Invalid(format!(
                "segment {}: unaligned span",
                self.seq
            )));
        }
        let walked: u64 = self.spans.iter().map(|s| u64::from(s.dwords)).sum();
        if walked != u64::from(self.dwords) {
            return Err(crate::IrError::Invalid(format!(
                "segment {}: spans cover {walked} dwords, {} walked",
                self.seq, self.dwords
            )));
        }
        Ok(())
    }
}
