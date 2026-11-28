//! The safe-lane boundary (ARCHITECTURE §9): ONE function, [`safe_lane`], that every op the
//! fast path cannot take goes through, counted per [`SafeReason`]. Today it is a counted
//! executor that performs nothing (the serial in-order executor with conservative barriers and
//! the raw-packet interpreter come later); the boundary and its counters are what the rest of
//! the pipeline is wired against.

use psvi_ir::plan::input::HostAction;
use psvi_ir::{OpId, ReasonCounts, SafeReason};
use serde::{Deserialize, Serialize};

/// An op handed to the safe lane.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LaneOp {
    pub id: OpId,
    pub packet: u64,
    pub reason: SafeReason,
    /// What the op asks the host side to do (raw range, memory write, ...).
    pub host: HostAction,
}

/// What the lane did with an op.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum LaneOutcome {
    /// Executed in order (with conservative barriers).
    Executed,
    /// Not executed (no executor for the reason yet): the op is skipped, counted.
    Skipped(SafeReason),
}

/// The lane's state and counters.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SafeLane {
    /// Ops per reason.
    pub by_reason: ReasonCounts,
    pub executed: u64,
    pub skipped: u64,
    /// Raw packet dwords handed over (`HostAction::RawRange`).
    pub raw_dwords: u64,
}

/// The safe-lane boundary: every op that cannot take the fast path, from any stage, comes
/// through here, in op order.
pub fn safe_lane(lane: &mut SafeLane, op: &LaneOp) -> LaneOutcome {
    lane.by_reason.add(op.reason, 1);
    if let HostAction::RawRange { dwords } = op.host {
        lane.raw_dwords += u64::from(dwords);
    }
    // No executor yet: counted no-op.
    lane.skipped += 1;
    LaneOutcome::Skipped(op.reason)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counts_per_reason() {
        let mut l = SafeLane::default();
        let op = LaneOp {
            id: OpId::default(),
            packet: 0x10,
            reason: SafeReason::CopyData,
            host: HostAction::RawRange { dwords: 6 },
        };
        assert_eq!(
            safe_lane(&mut l, &op),
            LaneOutcome::Skipped(SafeReason::CopyData)
        );
        safe_lane(
            &mut l,
            &LaneOp {
                reason: SafeReason::UnknownAccess,
                host: HostAction::None,
                ..op
            },
        );
        assert_eq!(l.by_reason.get(SafeReason::CopyData), 1);
        assert_eq!(l.by_reason.total(), 2);
        assert_eq!(l.raw_dwords, 6);
    }
}
