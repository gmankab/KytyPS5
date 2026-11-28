//! Intake events: what the game's release / submit / flip calls turn into (ARCHITECTURE §4.1).
//! A few hundred per frame; they carry addresses only, no guest memory.

use serde::{Deserialize, Serialize};

/// One intake event with its global sequence number (strictly increasing in publish order).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct IntakeEvent {
    pub seq: u64,
    /// Opaque provenance (for a capture: the call record index; for a live run: 0).
    pub origin: u64,
    pub kind: IntakeKind,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum IntakeKind {
    /// A command buffer submitted to a graphics queue (`sceAgcDriverSubmitDcb`).
    Submit { queue: u32, addr: u64, dwords: u32 },
    /// The REWIND packet at `rewind` was released (`sceAgcRewindPatchSetRewindState(prev, 1)`):
    /// the graphics chain continues after it, exposing the next command range. // K1 §1
    Release { rewind: u64 },
    /// A command buffer submitted to a compute queue (`sceAgcDriverSubmitAcb`). // K1 §1
    ComputeSubmit { queue: u32, addr: u64, dwords: u32 },
    /// A flip happened (`flip` = flip counter).
    Flip { flip: u64 },
    /// The guest's frame boundary (`sceAgcSuspendPoint`).
    SuspendPoint,
    /// A shader was registered (`sceAgcCreateShader`).
    ShaderRegistered {
        address: u64,
        shader_type: u32,
        code_bytes: u32,
    },
}

/// The queue id of the graphics queue.
pub const GRAPHICS_QUEUE: u32 = 0;

impl IntakeEvent {
    pub fn new(seq: u64, origin: u64, kind: IntakeKind) -> Self {
        Self { seq, origin, kind }
    }

    /// A submission: a compute submit for any queue other than the graphics queue.
    pub fn submit(seq: u64, origin: u64, queue: u32, addr: u64, dwords: u32) -> Self {
        let kind = if queue == GRAPHICS_QUEUE {
            IntakeKind::Submit {
                queue,
                addr,
                dwords,
            }
        } else {
            IntakeKind::ComputeSubmit {
                queue,
                addr,
                dwords,
            }
        };
        Self { seq, origin, kind }
    }

    pub fn release(seq: u64, origin: u64, rewind: u64) -> Self {
        Self {
            seq,
            origin,
            kind: IntakeKind::Release { rewind },
        }
    }

    /// Whether this event can expose commands to the scan stage.
    pub fn exposes_commands(&self) -> bool {
        matches!(
            self.kind,
            IntakeKind::Submit { .. }
                | IntakeKind::Release { .. }
                | IntakeKind::ComputeSubmit { .. }
        )
    }

    /// Validates field ranges.
    pub fn validate(&self) -> Result<(), crate::IrError> {
        match self.kind {
            IntakeKind::Submit { addr, dwords, .. }
            | IntakeKind::ComputeSubmit { addr, dwords, .. } => {
                if addr % 4 != 0 {
                    return Err(crate::IrError::Invalid(format!(
                        "submit address {addr:#x} not dword aligned"
                    )));
                }
                if dwords > 0xf_ffff {
                    return Err(crate::IrError::Invalid(format!(
                        "submit of {dwords} dwords"
                    )));
                }
            }
            IntakeKind::Release { rewind } if rewind % 4 != 0 => {
                return Err(crate::IrError::Invalid(format!(
                    "rewind {rewind:#x} not dword aligned"
                )));
            }
            _ => {}
        }
        Ok(())
    }
}
