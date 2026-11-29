//! Contract types between PSVI stages (ARCHITECTURE §4.4 rule 2): plain data, serde-serialisable,
//! with a compact stable binary form ([`codec`], postcard 1.x wire format behind a versioned
//! header). No stage logic lives here, only constructors, the register-group layout the types
//! refer to, and validation.
//!
//! - [`intake`]: the events the intake stage queues (submit, release, compute submit, flip,
//!   suspend point, shader registration), with a global sequence number. The one definition of
//!   an intake event: `psvi-host` re-exports it, its 48-byte encoding crosses the backend's C
//!   interface, and its kind numbers are the trace format's.
//! - [`segment`]: identity of a released command range.
//! - [`state`]: the register-group layout and immutable, independently versioned state groups;
//!   a [`state::StateSnapshot`] is a set of group handles, so consecutive draws share groups.
//! - [`ops`]: draw / dispatch records and sync ops in stream order, including the
//!   `Unsupported` op that carries a raw packet range for the safe lane (ARCHITECTURE §9).
//! - [`output`]: what the scan stage emits per segment, with its verification data and the
//!   snapshot retirement watermark.
//! - [`id`]: op identity ([`OpId`]) and the one definition of the frame boundary.
//! - [`reason`]: the one safe-lane reason vocabulary ([`SafeReason`]).
//! - [`resolved`]: the resolve stage's output (every scan op, non-draw ops included).
//! - [`plan`]: the plan stage's input and output (types moved from `psvi-plan`).

#![forbid(unsafe_code)]

pub mod alias;
pub mod codec;
pub mod id;
pub mod intake;
pub mod ops;
pub mod output;
pub mod plan;
pub mod reason;
pub mod resolved;
pub mod segment;
pub mod state;

pub use id::{FrameIndex, OpId, Span32};
pub use reason::{ReasonCounts, ReasonStage, SafeReason};

pub use intake::{EventKind, INTAKE_EVENT_BYTES, IntakeEvent, IntakeKind, event_flags};
pub use ops::{
    DataSource, DispatchKind, DispatchRecord, DrawKind, DrawRecord, Op, UnsupportedReason,
    UserDataRef,
};
pub use output::{OpHash, RegHashes, RetireWatermark, SegmentOutput, SegmentVerify};
pub use segment::{EopLabel, Segment, SegmentEnd, SegmentStart, Span};
pub use state::{
    Consumed, Group, GroupId, GroupVersion, RegRange, RegRef, RegSpace, SnapshotId, StateSnapshot,
    UdStage,
};

/// The one error type of this crate.
#[derive(Debug, thiserror::Error)]
pub enum IrError {
    #[error("encode: {0}")]
    Encode(String),
    #[error("decode: {0}")]
    Decode(String),
    #[error("stream: bad header")]
    BadHeader,
    #[error("stream: unsupported version {0}")]
    Version(u16),
    #[error("stream: truncated record")]
    Truncated,
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
    #[error("invalid: {0}")]
    Invalid(String),
}
