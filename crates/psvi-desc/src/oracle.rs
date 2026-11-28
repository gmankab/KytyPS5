//! Minimal reader of the oracle dump's resource data (format version 1): `ops.bin` records
//! (frame, kind, status, resolved colour/depth targets) and `snapshots/snapshots.bin` CORE
//! sections (the V#/T#/S# words per op and stage). Bounds-checked; malformed input is an error.

use crate::Error;
use std::path::Path;

pub const OP_RECORD: usize = 0x400;

fn u32_at(b: &[u8], at: usize) -> u32 {
    b.get(at..at + 4)
        .map_or(0, |s| u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}
fn u64_at(b: &[u8], at: usize) -> u64 {
    u64::from(u32_at(b, at)) | (u64::from(u32_at(b, at + 4)) << 32)
}

/// A resolved colour attachment of an op.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OracleColor {
    pub addr: u64,
    pub vk_format: u32,
    pub guest_format: u32,
    pub width: u32,
    pub height: u32,
    pub slot: u32,
    pub samples: u32,
}

/// A resolved depth attachment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OracleDepth {
    pub z_addr: u64,
    pub stencil_addr: u64,
    pub vk_format: u32,
    pub guest_format: u32,
    pub width: u32,
    pub height: u32,
    pub samples: u32,
}

/// The fields of one op record used here.
#[derive(Clone, Debug)]
pub struct OracleOp {
    pub ordinal: u64,
    pub frame: u32,
    pub kind: u8,
    pub status: u32,
    pub colors: Vec<OracleColor>,
    pub depth: Option<OracleDepth>,
}

/// Parses `ops.bin`.
pub fn parse_ops(b: &[u8]) -> Result<Vec<OracleOp>, Error> {
    if b.len() % OP_RECORD != 0 {
        return Err(Error::Malformed(
            "ops.bin size is not a multiple of 1024".into(),
        ));
    }
    Ok(b.chunks_exact(OP_RECORD)
        .map(|r| {
            let count = u32_at(r, 0x1E8).min(8) as usize;
            let colors = (0..8)
                .map(|i| {
                    let o = 0x1F0 + 32 * i;
                    OracleColor {
                        addr: u64_at(r, o),
                        vk_format: u32_at(r, o + 8),
                        guest_format: u32_at(r, o + 12),
                        width: u32_at(r, o + 16),
                        height: u32_at(r, o + 20),
                        slot: u32_at(r, o + 24),
                        samples: u32_at(r, o + 28),
                    }
                })
                .filter(|c| c.addr != u64::MAX)
                .take(count)
                .collect();
            let d = OracleDepth {
                z_addr: u64_at(r, 0x2F0),
                stencil_addr: u64_at(r, 0x2F8),
                vk_format: u32_at(r, 0x300),
                guest_format: u32_at(r, 0x304),
                width: u32_at(r, 0x308),
                height: u32_at(r, 0x30C),
                samples: u32_at(r, 0x310),
            };
            OracleOp {
                ordinal: u64_at(r, 0),
                frame: u32_at(r, 8),
                kind: r[0x15],
                status: u32_at(r, 0x18),
                colors,
                depth: (d.z_addr != u64::MAX || d.stencil_addr != u64::MAX).then_some(d),
            }
        })
        .collect())
}

/// One raw descriptor of a snapshot: `dword_count` and up to 8 words.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RawDesc {
    pub dword_count: u32,
    pub words: [u32; 8],
}

/// The CORE section of one (op, stage slot) snapshot.
#[derive(Clone, Debug, Default)]
pub struct SnapCore {
    pub op: u64,
    pub slot: u32,
    pub stage_type: u32,
    pub buffers: Vec<RawDesc>,
    pub images: Vec<RawDesc>,
    pub samplers: Vec<RawDesc>,
}

fn decode_core(p: &[u8], out: &mut SnapCore) -> Result<(), Error> {
    let bad = || Error::Malformed("CORE section".into());
    if p.len() < 16 {
        return Err(bad());
    }
    let n = |i: usize| u32_at(p, i * 4) as usize;
    let (nb, ni, ns) = (n(0), n(1), n(2));
    let total = nb
        .checked_add(ni)
        .and_then(|v| v.checked_add(ns))
        .ok_or_else(bad)?;
    let need = 16usize
        .checked_add(total.checked_mul(36).ok_or_else(bad)?)
        .ok_or_else(bad)?;
    if need > p.len() {
        return Err(bad());
    }
    let mut at = 16;
    let mut take = |k: usize| -> Vec<RawDesc> {
        (0..k)
            .map(|_| {
                let mut words = [0u32; 8];
                for (j, w) in words.iter_mut().enumerate() {
                    *w = u32_at(p, at + 4 + 4 * j);
                }
                let d = RawDesc {
                    dword_count: u32_at(p, at),
                    words,
                };
                at += 36;
                d
            })
            .collect()
    };
    out.buffers = take(nb);
    out.images = take(ni);
    out.samplers = take(ns);
    Ok(())
}

/// Iterates `snapshots.bin`, calling `f` for each CORE section. Stops at the first error.
pub fn for_each_snapshot(b: &[u8], mut f: impl FnMut(&SnapCore)) -> Result<usize, Error> {
    let bad = |s: &str| Error::Malformed(format!("snapshots.bin: {s}"));
    let mut at = 0usize;
    let mut n = 0;
    while at < b.len() {
        if at + 8 > b.len() || u32_at(b, at) != 0x504E_534F {
            return Err(bad("bad record header"));
        }
        let len = u32_at(b, at + 4) as usize;
        let start = at + 8;
        let end = start
            .checked_add(len)
            .filter(|&e| e <= b.len())
            .ok_or_else(|| bad("truncated"))?;
        if len < 32 {
            return Err(bad("short record"));
        }
        let mut core = SnapCore {
            op: u64_at(b, start),
            slot: u32_at(b, start + 8),
            stage_type: u32_at(b, start + 12),
            ..Default::default()
        };
        let mut p = start + 32;
        while p + 8 <= end {
            let tag = u32_at(b, p);
            let len = u32_at(b, p + 4) as usize;
            let q = p + 8;
            let qe = q
                .checked_add(len)
                .filter(|&e| e <= end)
                .ok_or_else(|| bad("section overrun"))?;
            if tag == 1 {
                decode_core(&b[q..qe], &mut core)?;
            }
            p = qe;
        }
        f(&core);
        n += 1;
        at = end;
    }
    Ok(n)
}

/// Reads a whole file.
pub fn read(path: &Path) -> Result<Vec<u8>, Error> {
    std::fs::read(path).map_err(|e| Error::Io(format!("{}: {e}", path.display())))
}
