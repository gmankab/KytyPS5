//! The compact stable binary form: postcard 1.x (a stable, documented wire format) per record,
//! in a stream with a versioned header.
//!
//! Stream layout: `b"PSVIIR"`, `u16 LE` format version ([`VERSION`]), then records, each
//! `u32 LE` byte length followed by that many postcard bytes.

use crate::IrError;
use serde::Serialize;
use serde::de::DeserializeOwned;
use std::io::{Read, Write};

pub const MAGIC: &[u8; 6] = b"PSVIIR";
/// 2: `IntakeEvent` became the flat event (kind number, queue, flags, frame, origin, addr,
/// dwords, aux); version-1 streams are rejected.
pub const VERSION: u16 = 3;
/// Records larger than this are rejected when reading (untrusted input).
pub const MAX_RECORD: u32 = 256 << 20;

/// Encodes one value.
pub fn to_bytes<T: Serialize>(value: &T) -> Result<Vec<u8>, IrError> {
    postcard::to_stdvec(value).map_err(|e| IrError::Encode(e.to_string()))
}

/// Appends one value's encoding to `out` (reusing its capacity).
pub fn append<T: Serialize>(value: &T, out: &mut Vec<u8>) -> Result<(), IrError> {
    let taken = std::mem::take(out);
    *out = postcard::to_extend(value, taken).map_err(|e| IrError::Encode(e.to_string()))?;
    Ok(())
}

/// Decodes one value (the whole slice must be consumed).
pub fn from_bytes<T: DeserializeOwned>(bytes: &[u8]) -> Result<T, IrError> {
    let (v, rest) = postcard::take_from_bytes(bytes).map_err(|e| IrError::Decode(e.to_string()))?;
    if !rest.is_empty() {
        return Err(IrError::Decode(format!("{} trailing bytes", rest.len())));
    }
    Ok(v)
}

/// Writes a record stream.
pub struct StreamWriter<W: Write> {
    inner: W,
    buf: Vec<u8>,
}

impl<W: Write> StreamWriter<W> {
    pub fn new(mut inner: W) -> Result<Self, IrError> {
        inner.write_all(MAGIC)?;
        inner.write_all(&VERSION.to_le_bytes())?;
        Ok(Self {
            inner,
            buf: Vec::new(),
        })
    }

    pub fn write<T: Serialize>(&mut self, value: &T) -> Result<(), IrError> {
        self.buf.clear();
        append(value, &mut self.buf)?;
        let len = u32::try_from(self.buf.len())
            .map_err(|_| IrError::Encode("record too large".into()))?;
        self.inner.write_all(&len.to_le_bytes())?;
        self.inner.write_all(&self.buf)?;
        Ok(())
    }

    pub fn into_inner(self) -> W {
        self.inner
    }
}

/// Reads a record stream.
pub struct StreamReader<R: Read> {
    inner: R,
    buf: Vec<u8>,
}

impl<R: Read> StreamReader<R> {
    pub fn new(mut inner: R) -> Result<Self, IrError> {
        let mut head = [0u8; 8];
        inner
            .read_exact(&mut head)
            .map_err(|_| IrError::BadHeader)?;
        if &head[..6] != MAGIC {
            return Err(IrError::BadHeader);
        }
        let v = u16::from_le_bytes([head[6], head[7]]);
        if v != VERSION {
            return Err(IrError::Version(v));
        }
        Ok(Self {
            inner,
            buf: Vec::new(),
        })
    }

    /// The next record, or `None` at a clean end of stream.
    pub fn read<T: DeserializeOwned>(&mut self) -> Result<Option<T>, IrError> {
        let mut len = [0u8; 4];
        let mut got = 0;
        while got < 4 {
            let n = self.inner.read(&mut len[got..])?;
            if n == 0 {
                return if got == 0 {
                    Ok(None)
                } else {
                    Err(IrError::Truncated)
                };
            }
            got += n;
        }
        let len = u32::from_le_bytes(len);
        if len > MAX_RECORD {
            return Err(IrError::Decode(format!("record of {len} bytes")));
        }
        self.buf.clear();
        self.buf.resize(len as usize, 0);
        self.inner
            .read_exact(&mut self.buf)
            .map_err(|_| IrError::Truncated)?;
        from_bytes(&self.buf).map(Some)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::*;
    use crate::output::*;
    use crate::segment::*;
    use crate::state::*;
    use crate::{IntakeEvent, IntakeKind};

    fn sample() -> SegmentOutput {
        let mut o = SegmentOutput {
            segment: Segment::new(3, 17, 0, SegmentStart::Release),
            ..Default::default()
        };
        o.segment.spans.push(Span {
            addr: 0x1000,
            dwords: 8,
        });
        o.segment.dwords = 8;
        o.segment.packets = 2;
        o.segment.end = Some(SegmentEnd::Suspended { rewind: 0x1020 });
        o.segment.label = Some(EopLabel {
            packet: 0x1010,
            address: 0x2000,
            value: 5,
            is64: true,
        });
        let g = Group::Compute;
        o.group_values.resize(g.len(), 7);
        o.groups.push(GroupVersion {
            group: g,
            id: GroupId(4),
            start: 0,
            len: g.len() as u32,
        });
        o.snapshots.push(StateSnapshot {
            id: SnapshotId(9),
            groups: [GroupId(4); crate::state::GROUP_COUNT],
        });
        o.user_data.extend([1, 2, 3]);
        o.ops.push(Op::Dispatch(DispatchRecord {
            packet: 0x1000,
            kind: DispatchKind::Direct { x: 1, y: 2, z: 3 },
            initiator: 1,
            snapshot: SnapshotId(9),
            user_data: UserDataRef {
                start: 0,
                counts: [0, 0, 0, 3],
            },
        }));
        o.ops.push(Op::Unsupported {
            packet: 0x1008,
            dwords: 2,
            reason: UnsupportedReason::CondExec,
        });
        o.verify.op_hashes.push(OpHash {
            op: 0,
            hashes: RegHashes {
                cx: 1,
                sh: 2,
                uc: 3,
                written: 4,
            },
        });
        o.verify.read_before_write.push(RegRef {
            space: RegSpace::Sh,
            offset: 0x20c,
        });
        o
    }

    #[test]
    fn round_trip_and_stream() {
        let o = sample();
        o.validate().unwrap();
        let b = to_bytes(&o).unwrap();
        let back: SegmentOutput = from_bytes(&b).unwrap();
        assert_eq!(back, o);
        let ev = IntakeEvent::new(1, 2, IntakeKind::Release { rewind: 0x40 });
        let mut w = StreamWriter::new(Vec::new()).unwrap();
        w.write(&ev).unwrap();
        w.write(&o).unwrap();
        let bytes = w.into_inner();
        let mut r = StreamReader::new(&bytes[..]).unwrap();
        assert_eq!(r.read::<IntakeEvent>().unwrap(), Some(ev));
        assert_eq!(r.read::<SegmentOutput>().unwrap(), Some(o));
        assert!(r.read::<SegmentOutput>().unwrap().is_none());
        // Truncation and garbage never panic.
        for cut in 0..bytes.len() {
            if let Ok(mut r) = StreamReader::new(&bytes[..cut]) {
                while let Ok(Some(_)) = r.read::<IntakeEvent>() {}
            }
        }
        assert!(StreamReader::new(&b"PSVIIR\x01\x00"[..]).is_err());
        assert!(StreamReader::new(&b"PSVIIR\x04\x00"[..]).is_err());
    }

    #[test]
    fn validation_catches_bad_ranges() {
        let mut o = sample();
        o.user_data.clear();
        assert!(o.validate().is_err());
        let mut o = sample();
        o.verify.op_hashes[0].op = 1;
        assert!(o.validate().is_err());
        let mut o = sample();
        o.groups[0].len -= 1;
        assert!(o.validate().is_err());
    }
}
