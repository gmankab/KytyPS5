//! Intake events: what the guest's submit path hands the core (ARCHITECTURE §4.1 "Intake").

/// Kinds of intake events. Values are part of the ABI and of the trace format.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum EventKind {
    /// Graphics-queue submission: walk `addr`, `dwords`.
    Submit,
    /// Compute-queue submission (`queue` != 0): walk `addr`, `dwords`.
    ComputeSubmit,
    /// A REWIND was released: walk the exposed range `addr`, `dwords` (starts at the REWIND);
    /// `aux` = the patched jump target after it.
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

/// Flag bits of [`IntakeEvent::flags`].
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

/// One intake event. Plain data with an explicit little-endian encoding ([`Self::encode`]),
/// which is how events cross the backend's C interface.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct IntakeEvent {
    /// Global sequence number (publish order); memory reads for this event use it.
    pub seq: u64,
    pub kind: u16,
    pub queue: u16,
    pub flags: u32,
    /// Frame index (u32::MAX: before the first frame).
    pub frame: u32,
    pub addr: u64,
    pub dwords: u64,
    pub aux: u64,
}

impl IntakeEvent {
    pub fn kind(&self) -> EventKind {
        EventKind::from_raw(self.kind)
    }

    pub fn encode(&self) -> [u8; INTAKE_EVENT_BYTES] {
        let mut b = [0u8; INTAKE_EVENT_BYTES];
        b[0..8].copy_from_slice(&self.seq.to_le_bytes());
        b[8..10].copy_from_slice(&self.kind.to_le_bytes());
        b[10..12].copy_from_slice(&self.queue.to_le_bytes());
        b[12..16].copy_from_slice(&self.flags.to_le_bytes());
        b[16..20].copy_from_slice(&self.frame.to_le_bytes());
        // 20..24 reserved (zero)
        b[24..32].copy_from_slice(&self.addr.to_le_bytes());
        b[32..40].copy_from_slice(&self.dwords.to_le_bytes());
        b[40..48].copy_from_slice(&self.aux.to_le_bytes());
        b
    }

    /// Decodes one event; `None` if `b` is shorter than [`INTAKE_EVENT_BYTES`].
    pub fn decode(b: &[u8]) -> Option<Self> {
        let b = b.get(..INTAKE_EVENT_BYTES)?;
        let u64_at = |o: usize| u64::from_le_bytes(b[o..o + 8].try_into().unwrap_or([0; 8]));
        let u32_at = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap_or([0; 4]));
        let u16_at = |o: usize| u16::from_le_bytes(b[o..o + 2].try_into().unwrap_or([0; 2]));
        Some(Self {
            seq: u64_at(0),
            kind: u16_at(8),
            queue: u16_at(10),
            flags: u32_at(12),
            frame: u32_at(16),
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
    fn roundtrip() {
        let e = IntakeEvent {
            seq: 7,
            kind: EventKind::Release.raw(),
            queue: 0x20,
            flags: 3,
            frame: 1,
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
}
