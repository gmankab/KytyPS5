//! Reader of the oracle dump (format version 1): `ops.bin` (1024-byte records) and
//! `snapshots/snapshots.bin` (per op and stage slot: CORE, USER_DATA, SPECIALIZATION,
//! INDIRECT_TABLES, MISC sections). Every read is bounds-checked; malformed input is an error.

use crate::{Error, Result};
use std::collections::HashMap;
use std::path::Path;

pub const OP_RECORD: usize = 0x400;
pub const SLOT_BYTES: usize = 0x50;
pub const NONE64: u64 = u64::MAX;
pub const NONE32: u32 = u32::MAX;
pub const STATUS_EXECUTED: u32 = 0;
/// A compute dispatch the reference consumed (uniform fill / meta clear) instead of executing.
pub const STATUS_CONSUMED: u32 = 14;

fn u32_at(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().unwrap())
}
fn u64_at(b: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(b[at..at + 8].try_into().unwrap())
}

/// One stage slot of an op.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Slot {
    pub code_addr: u64,
    pub program_key_hash: u64,
    pub module_id: u64,
    pub snapshot_hash: u64,
    pub specialization_hash: u64,
    pub code_hash: u64,
    pub stage_type: u32,
    pub user_data_count: u32,
    pub flags: u32,
}

impl Slot {
    pub fn present(&self) -> bool {
        self.flags & 1 != 0
    }
}

/// One op record.
#[derive(Clone, Debug)]
pub struct OpRecord {
    pub ordinal: u64,
    pub frame: u32,
    pub queue: u32,
    pub opcode: u8,
    /// 1 draw, 2 dispatch.
    pub kind: u8,
    pub status: u32,
    pub flags: u32,
    pub packet_addr: u64,
    pub raw_pgm: [u64; 8],
    pub slots: [Slot; 4],
    pub pipeline_key_hash: u64,
    /// Viewport 0 (x, y, width, height, min depth, max depth) as `f32` bits, scissor 0
    /// (x, y, width, height) and the viewport count the reference set.
    pub viewport: [u32; 6],
    pub scissor: [u32; 4],
    pub viewport_count: u32,
    pub params: [u32; 4],
    pub indirect_args_addr: u64,
}

impl OpRecord {
    fn parse(b: &[u8]) -> Self {
        let mut slots = [Slot::default(); 4];
        for (i, s) in slots.iter_mut().enumerate() {
            let o = 0xA0 + i * SLOT_BYTES;
            *s = Slot {
                code_addr: u64_at(b, o),
                program_key_hash: u64_at(b, o + 8),
                module_id: u64_at(b, o + 0x10),
                snapshot_hash: u64_at(b, o + 0x18),
                specialization_hash: u64_at(b, o + 0x20),
                code_hash: u64_at(b, o + 0x28),
                stage_type: u32_at(b, o + 0x30),
                user_data_count: u32_at(b, o + 0x34),
                flags: u32_at(b, o + 0x4C),
            };
        }
        let mut raw_pgm = [0u64; 8];
        for (i, p) in raw_pgm.iter_mut().enumerate() {
            *p = u64_at(b, 0x60 + 8 * i);
        }
        Self {
            ordinal: u64_at(b, 0),
            frame: u32_at(b, 8),
            queue: u32_at(b, 0x10),
            opcode: b[0x14],
            kind: b[0x15],
            status: u32_at(b, 0x18),
            flags: u32_at(b, 0x1C),
            packet_addr: u64_at(b, 0x20),
            raw_pgm,
            slots,
            pipeline_key_hash: u64_at(b, 0x1E0),
            viewport: std::array::from_fn(|i| u32_at(b, 0x318 + 4 * i)),
            scissor: std::array::from_fn(|i| u32_at(b, 0x330 + 4 * i)),
            viewport_count: u32_at(b, 0x340),
            params: [
                u32_at(b, 0x350),
                u32_at(b, 0x354),
                u32_at(b, 0x358),
                u32_at(b, 0x35C),
            ],
            indirect_args_addr: u64_at(b, 0x360),
        }
    }

    pub fn is_dispatch(&self) -> bool {
        self.kind == 2
    }
}

/// One snapshot record (op, slot) with its raw sections.
#[derive(Clone, Debug, Default)]
pub struct SnapRecord {
    pub op_ordinal: u64,
    pub slot: u32,
    pub stage_type: u32,
    pub module_id: u64,
    pub code_addr: u64,
    pub core: Vec<u8>,
    pub user_data: Vec<u32>,
    pub specialization: Vec<u8>,
    pub indirect_tables: Vec<u8>,
    pub misc: Vec<u8>,
}

/// The oracle dump.
pub struct Oracle {
    pub ops: Vec<OpRecord>,
    /// (op ordinal, slot) -> snapshot.
    pub snaps: HashMap<(u64, u32), SnapRecord>,
}

impl Oracle {
    pub fn open(dir: &Path) -> Result<Self> {
        let rd = |p: &Path| std::fs::read(p).map_err(|e| Error::Io(p.display().to_string(), e));
        let ops_b = rd(&dir.join("ops.bin"))?;
        if ops_b.len() % OP_RECORD != 0 {
            return Err(Error::Oracle(
                "ops.bin size is not a multiple of 1024".into(),
            ));
        }
        let ops: Vec<OpRecord> = ops_b.chunks_exact(OP_RECORD).map(OpRecord::parse).collect();
        let snaps = match std::fs::read(dir.join("snapshots").join("snapshots.bin")) {
            Ok(b) => parse_snapshots(&b)?,
            Err(_) => HashMap::new(),
        };
        Ok(Self { ops, snaps })
    }
}

/// Parses snapshots.bin.
pub fn parse_snapshots(b: &[u8]) -> Result<HashMap<(u64, u32), SnapRecord>> {
    let bad = |s: &str| Error::Oracle(format!("snapshots.bin: {s}"));
    let mut out = HashMap::new();
    let mut at = 0usize;
    while at < b.len() {
        if at + 8 > b.len() {
            return Err(bad("truncated record header"));
        }
        if u32_at(b, at) != 0x504E_534F {
            return Err(bad("bad magic"));
        }
        let len = u32_at(b, at + 4) as usize;
        let start = at + 8;
        let end = start
            .checked_add(len)
            .filter(|&e| e <= b.len())
            .ok_or_else(|| bad("truncated record"))?;
        if len < 32 {
            return Err(bad("short record"));
        }
        let mut r = SnapRecord {
            op_ordinal: u64_at(b, start),
            slot: u32_at(b, start + 8),
            stage_type: u32_at(b, start + 12),
            module_id: u64_at(b, start + 16),
            code_addr: u64_at(b, start + 24),
            ..Default::default()
        };
        let mut p = start + 32;
        while p < end {
            if p + 8 > end {
                return Err(bad("truncated section"));
            }
            let tag = u32_at(b, p);
            let n = u32_at(b, p + 4) as usize;
            let q = p + 8;
            let qe = q
                .checked_add(n)
                .filter(|&e| e <= end)
                .ok_or_else(|| bad("section overruns record"))?;
            let payload = &b[q..qe];
            match tag {
                1 => r.core = payload.to_vec(),
                2 => {
                    r.user_data = payload
                        .chunks_exact(4)
                        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                        .collect()
                }
                3 => r.specialization = payload.to_vec(),
                4 => r.indirect_tables = payload.to_vec(),
                5 => r.misc = payload.to_vec(),
                _ => {}
            }
            p = qe;
        }
        out.insert((r.op_ordinal, r.slot), r);
        at = end;
    }
    Ok(out)
}

/// A decoded CORE section (or the same built from a walk) for diffing.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Core {
    pub buffers: Vec<[u32; 9]>,
    pub images: Vec<[u32; 9]>,
    pub samplers: Vec<[u32; 9]>,
    pub flat: Vec<u32>,
}

impl Core {
    pub fn decode(b: &[u8]) -> Option<Self> {
        let w: Vec<u32> = b
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        if w.len() < 4 {
            return None;
        }
        let (nb, ni, ns, nf) = (w[0] as usize, w[1] as usize, w[2] as usize, w[3] as usize);
        let need = 4usize
            .checked_add((nb + ni + ns).checked_mul(9)?)?
            .checked_add(nf)?;
        if need != w.len() {
            return None;
        }
        let mut at = 4;
        let mut take = |n: usize| -> Vec<[u32; 9]> {
            let v = (0..n)
                .map(|k| w[at + 9 * k..at + 9 * k + 9].try_into().unwrap())
                .collect();
            at += 9 * n;
            v
        };
        let buffers = take(nb);
        let images = take(ni);
        let samplers = take(ns);
        Some(Self {
            buffers,
            images,
            samplers,
            flat: w[4 + 9 * (nb + ni + ns)..].to_vec(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rec(op: u64, slot: u32, sections: &[(u32, Vec<u8>)]) -> Vec<u8> {
        let mut body = Vec::new();
        body.extend_from_slice(&op.to_le_bytes());
        body.extend_from_slice(&slot.to_le_bytes());
        body.extend_from_slice(&3u32.to_le_bytes());
        body.extend_from_slice(&0x1234u64.to_le_bytes());
        body.extend_from_slice(&0x10_0000_0000u64.to_le_bytes());
        for (tag, p) in sections {
            body.extend_from_slice(&tag.to_le_bytes());
            body.extend_from_slice(&(p.len() as u32).to_le_bytes());
            body.extend_from_slice(p);
        }
        let mut out = 0x504E_534Fu32.to_le_bytes().to_vec();
        out.extend_from_slice(&(body.len() as u32).to_le_bytes());
        out.extend(body);
        out
    }

    #[test]
    fn snapshots_and_core_roundtrip() {
        let mut core = Vec::new();
        for v in [1u32, 0, 0, 2] {
            core.extend_from_slice(&v.to_le_bytes());
        }
        for v in [4u32, 1, 2, 3, 4, 0, 0, 0, 0, 7, 8] {
            core.extend_from_slice(&v.to_le_bytes());
        }
        let mut b = rec(5, 0, &[(1, core.clone()), (2, vec![9, 0, 0, 0])]);
        b.extend(rec(6, 3, &[]));
        let m = parse_snapshots(&b).unwrap();
        assert_eq!(m.len(), 2);
        let r = &m[&(5, 0)];
        assert_eq!(r.user_data, vec![9]);
        let c = Core::decode(&r.core).unwrap();
        assert_eq!(c.buffers.len(), 1);
        assert_eq!(c.buffers[0][..5], [4, 1, 2, 3, 4]);
        assert_eq!(c.flat, vec![7, 8]);
        // Truncations never panic and are errors.
        for n in 0..b.len() {
            let _ = parse_snapshots(&b[..n]);
        }
        assert!(parse_snapshots(&b[..b.len() - 1]).is_err());
        assert!(Core::decode(&core[..core.len() - 4]).is_none());
    }
}
