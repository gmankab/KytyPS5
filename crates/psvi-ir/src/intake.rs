//! Intake events: what the game's release / submit / flip calls turn into (ARCHITECTURE §4.1).
//! A few hundred per frame; they carry addresses only, no guest memory.
//!
//! This is the one definition of an intake event. It is plain data in three forms:
//!
//! - the struct itself (serde, for stage inputs and `--stage` replays);
//! - a fixed 48-byte little-endian encoding ([`IntakeEvent::encode`]), which is how events cross
//!   the backend's C interface (`psvi_host::abi`);
//! - a typed view ([`IntakeEvent::intake_kind`] -> [`IntakeKind`]) for stage code that matches
//!   on what the event means.
//!
//! The kind numbers are shared with the PSVI trace format (`psvi_trace::format::kind`); a
//! trace event maps field by field onto this struct (the trace's `source` is `origin`).

use serde::{Deserialize, Serialize};

/// Kinds of intake events. Values are part of the ABI and of the trace format.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum EventKind {
    /// Graphics-queue submission: walk `addr`, `dwords`.
    Submit,
    /// Compute-queue submission (`queue` != 0): walk `addr`, `dwords`.
    ComputeSubmit,
    /// A REWIND was released: `addr` = the REWIND; for converted traces `dwords` is the exposed
    /// range (starting at the REWIND) and `aux` the patched jump target after it.
    Release,
    /// A flip happened (`aux` = flip count).
    Flip,
    /// The guest's frame boundary.
    SuspendPoint,
    /// A shader was registered (`addr` = header address, `aux` = code size, `queue` = type).
    ShaderRegistration,
    /// A video-out call (`aux` = KytyPS5 kind number).
    VideoOut,
    Start,
    End,
    Unknown(u16),
}

impl EventKind {
    pub fn raw(self) -> u16 {
        match self {
            Self::Submit => 1,
            Self::ComputeSubmit => 2,
            Self::Release => 3,
            Self::Flip => 4,
            Self::SuspendPoint => 5,
            Self::ShaderRegistration => 6,
            Self::VideoOut => 7,
            Self::Start => 8,
            Self::End => 9,
            Self::Unknown(v) => v,
        }
    }

    pub fn from_raw(v: u16) -> Self {
        match v {
            1 => Self::Submit,
            2 => Self::ComputeSubmit,
            3 => Self::Release,
            4 => Self::Flip,
            5 => Self::SuspendPoint,
            6 => Self::ShaderRegistration,
            7 => Self::VideoOut,
            8 => Self::Start,
            9 => Self::End,
            v => Self::Unknown(v),
        }
    }

    /// Events that carry a command range to walk.
    pub fn walks(self) -> bool {
        matches!(self, Self::Submit | Self::ComputeSubmit | Self::Release)
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Submit => "submit",
            Self::ComputeSubmit => "compute-submit",
            Self::Release => "release",
            Self::Flip => "flip",
            Self::SuspendPoint => "suspend-point",
            Self::ShaderRegistration => "shader",
            Self::VideoOut => "video-out",
            Self::Start => "start",
            Self::End => "end",
            Self::Unknown(_) => "unknown",
        }
    }
}

/// Flag bits of [`IntakeEvent::flags`] (set by the trace converter; a live host leaves them 0).
pub mod event_flags {
    /// The walk range of a release is known (the converter found the suspended walker).
    pub const RANGE_KNOWN: u32 = 1;
    /// A release no walker was suspended at.
    pub const ORPHAN_RELEASE: u32 = 2;
    /// The walk of this event did not end at a REWIND or the buffer end (fault, error, limit).
    pub const WALK_INCOMPLETE: u32 = 4;
    /// The walk suspended inside a called buffer (depth > 0): the exposed range is not exact.
    pub const SUSPENDED_IN_CALL: u32 = 8;
}

/// Encoded size of an [`IntakeEvent`].
pub const INTAKE_EVENT_BYTES: usize = 48;

/// The queue id of the graphics queue.
pub const GRAPHICS_QUEUE: u32 = 0;

/// One intake event with its global sequence number (strictly increasing in publish order).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct IntakeEvent {
    /// Global sequence number (publish order); memory reads for this event use it.
    pub seq: u64,
    /// Raw [`EventKind`].
    pub kind: u16,
    pub queue: u16,
    /// [`event_flags`].
    pub flags: u32,
    /// Frame index (u32::MAX: before the first frame or unknown).
    pub frame: u32,
    /// Opaque provenance (for a capture: the call record index; for a live run: 0).
    pub origin: u32,
    pub addr: u64,
    pub dwords: u64,
    pub aux: u64,
}

/// What an intake event means, for stage code (a view of [`IntakeEvent`]).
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
    /// Any other event (video out, start, end, unknown kinds): nothing for the stages.
    Other(EventKind),
}

fn sat_u16(v: u32) -> u16 {
    u16::try_from(v).unwrap_or(u16::MAX)
}

fn sat_u32(v: u64) -> u32 {
    u32::try_from(v).unwrap_or(u32::MAX)
}

impl IntakeEvent {
    /// An event from its typed form. Queue ids and shader types above 0xffff saturate (the
    /// encoding has 16 bits for them; no host uses larger ones). `frame` starts unknown.
    pub fn new(seq: u64, origin: u32, kind: IntakeKind) -> Self {
        let mut e = Self {
            seq,
            origin,
            frame: u32::MAX,
            ..Default::default()
        };
        match kind {
            IntakeKind::Submit {
                queue,
                addr,
                dwords,
            }
            | IntakeKind::ComputeSubmit {
                queue,
                addr,
                dwords,
            } => {
                e.kind = if matches!(kind, IntakeKind::Submit { .. }) {
                    EventKind::Submit.raw()
                } else {
                    EventKind::ComputeSubmit.raw()
                };
                e.queue = sat_u16(queue);
                e.addr = addr;
                e.dwords = u64::from(dwords);
            }
            IntakeKind::Release { rewind } => {
                e.kind = EventKind::Release.raw();
                e.addr = rewind;
            }
            IntakeKind::Flip { flip } => {
                e.kind = EventKind::Flip.raw();
                e.aux = flip;
            }
            IntakeKind::SuspendPoint => e.kind = EventKind::SuspendPoint.raw(),
            IntakeKind::ShaderRegistered {
                address,
                shader_type,
                code_bytes,
            } => {
                e.kind = EventKind::ShaderRegistration.raw();
                e.addr = address;
                e.queue = sat_u16(shader_type);
                e.aux = u64::from(code_bytes);
            }
            IntakeKind::Other(k) => e.kind = k.raw(),
        }
        e
    }

    /// A submission: a compute submit for any queue other than the graphics queue.
    pub fn submit(seq: u64, origin: u32, queue: u32, addr: u64, dwords: u32) -> Self {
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
        Self::new(seq, origin, kind)
    }

    pub fn release(seq: u64, origin: u32, rewind: u64) -> Self {
        Self::new(seq, origin, IntakeKind::Release { rewind })
    }

    /// The raw kind as an enum.
    pub fn event_kind(&self) -> EventKind {
        EventKind::from_raw(self.kind)
    }

    /// The typed view. A submit whose dword count does not fit 32 bits reports `u32::MAX`
    /// ([`Self::validate`] rejects it).
    pub fn intake_kind(&self) -> IntakeKind {
        match self.event_kind() {
            EventKind::Submit => IntakeKind::Submit {
                queue: u32::from(self.queue),
                addr: self.addr,
                dwords: sat_u32(self.dwords),
            },
            EventKind::ComputeSubmit => IntakeKind::ComputeSubmit {
                queue: u32::from(self.queue),
                addr: self.addr,
                dwords: sat_u32(self.dwords),
            },
            EventKind::Release => IntakeKind::Release { rewind: self.addr },
            EventKind::Flip => IntakeKind::Flip { flip: self.aux },
            EventKind::SuspendPoint => IntakeKind::SuspendPoint,
            EventKind::ShaderRegistration => IntakeKind::ShaderRegistered {
                address: self.addr,
                shader_type: u32::from(self.queue),
                code_bytes: sat_u32(self.aux),
            },
            k => IntakeKind::Other(k),
        }
    }

    /// Whether this event can expose commands to the scan stage.
    pub fn exposes_commands(&self) -> bool {
        self.event_kind().walks()
    }

    /// Validates field ranges.
    pub fn validate(&self) -> Result<(), crate::IrError> {
        match self.intake_kind() {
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

    /// The 48-byte encoding: seq u64, kind u16, queue u16, flags u32, frame u32, origin u32,
    /// addr u64, dwords u64, aux u64 (all little-endian).
    pub fn encode(&self) -> [u8; INTAKE_EVENT_BYTES] {
        let mut b = [0u8; INTAKE_EVENT_BYTES];
        b[0..8].copy_from_slice(&self.seq.to_le_bytes());
        b[8..10].copy_from_slice(&self.kind.to_le_bytes());
        b[10..12].copy_from_slice(&self.queue.to_le_bytes());
        b[12..16].copy_from_slice(&self.flags.to_le_bytes());
        b[16..20].copy_from_slice(&self.frame.to_le_bytes());
        b[20..24].copy_from_slice(&self.origin.to_le_bytes());
        b[24..32].copy_from_slice(&self.addr.to_le_bytes());
        b[32..40].copy_from_slice(&self.dwords.to_le_bytes());
        b[40..48].copy_from_slice(&self.aux.to_le_bytes());
        b
    }

    /// Decodes one event; `None` if `b` is shorter than [`INTAKE_EVENT_BYTES`].
    pub fn decode(b: &[u8]) -> Option<Self> {
        let b: &[u8; INTAKE_EVENT_BYTES] = b.get(..INTAKE_EVENT_BYTES)?.try_into().ok()?;
        let u64_at = |o: usize| {
            let mut a = [0u8; 8];
            a.copy_from_slice(&b[o..o + 8]);
            u64::from_le_bytes(a)
        };
        let u32_at = |o: usize| u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]]);
        let u16_at = |o: usize| u16::from_le_bytes([b[o], b[o + 1]]);
        Some(Self {
            seq: u64_at(0),
            kind: u16_at(8),
            queue: u16_at(10),
            flags: u32_at(12),
            frame: u32_at(16),
            origin: u32_at(20),
            addr: u64_at(24),
            dwords: u64_at(32),
            aux: u64_at(40),
        })
    }

    /// Encodes a slice of events back to back.
    pub fn encode_all(events: &[IntakeEvent]) -> Vec<u8> {
        let mut v = Vec::with_capacity(events.len() * INTAKE_EVENT_BYTES);
        for e in events {
            v.extend_from_slice(&e.encode());
        }
        v
    }

    /// Decodes back-to-back events; `None` if the length is not a multiple of the event size.
    pub fn decode_all(b: &[u8]) -> Option<Vec<IntakeEvent>> {
        if b.len() % INTAKE_EVENT_BYTES != 0 {
            return None;
        }
        b.chunks_exact(INTAKE_EVENT_BYTES)
            .map(Self::decode)
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encoding_roundtrip() {
        let e = IntakeEvent {
            seq: 7,
            kind: EventKind::Release.raw(),
            queue: 0x20,
            flags: 3,
            frame: 1,
            origin: 99,
            addr: 0x1055c03a00,
            dwords: 32,
            aux: u64::MAX,
        };
        assert_eq!(IntakeEvent::decode(&e.encode()), Some(e));
        let all = IntakeEvent::encode_all(&[e, e]);
        assert_eq!(IntakeEvent::decode_all(&all).unwrap(), vec![e, e]);
        assert!(IntakeEvent::decode_all(&all[1..]).is_none());
        assert!(IntakeEvent::decode(&all[..47]).is_none());
        for k in 0..12u16 {
            assert_eq!(EventKind::from_raw(k).raw(), k);
        }
    }

    #[test]
    fn typed_view_roundtrip() {
        let kinds = [
            IntakeKind::Submit {
                queue: 0,
                addr: 0x1000,
                dwords: 64,
            },
            IntakeKind::ComputeSubmit {
                queue: 0x21,
                addr: 0x2000,
                dwords: 8,
            },
            IntakeKind::Release { rewind: 0x3000 },
            IntakeKind::Flip { flip: 5 },
            IntakeKind::SuspendPoint,
            IntakeKind::ShaderRegistered {
                address: 0x4000,
                shader_type: 3,
                code_bytes: 256,
            },
            IntakeKind::Other(EventKind::VideoOut),
            IntakeKind::Other(EventKind::Unknown(0x105)),
        ];
        for (i, k) in kinds.into_iter().enumerate() {
            let e = IntakeEvent::new(i as u64, 10 + i as u32, k);
            assert_eq!(e.intake_kind(), k);
            assert_eq!(IntakeEvent::decode(&e.encode()), Some(e));
            assert_eq!(e.exposes_commands(), i < 3);
        }
        assert_eq!(
            IntakeEvent::submit(0, 0, 0x20, 0x10, 4).event_kind(),
            EventKind::ComputeSubmit
        );
        let mut big = IntakeEvent::submit(0, 0, 0, 0x10, 4);
        big.dwords = 1 << 40;
        assert!(big.validate().is_err());
        assert!(IntakeEvent::release(0, 0, 0x1002).validate().is_err());
    }
}
