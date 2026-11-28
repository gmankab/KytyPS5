//! The one reader of the reference emulator's oracle dump (format version 1): `ops.bin`
//! (1024-byte records per draw / dispatch), `segments.bin` (80-byte boundary records, each
//! optionally followed by the full register arrays), `sync.bin` (80-byte sync events) and
//! `snapshots/snapshots.bin` (per op and stage slot: resource descriptors, user data,
//! specialisation, indirect tables, misc).
//!
//! Every field of the format is decoded with its documented offset; malformed files are
//! errors, never panics (the dump is untrusted input). Plain std, no dependencies beyond
//! `thiserror`, so every layer can use it.

#![forbid(unsafe_code)]

use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

pub const OP_RECORD: usize = 0x400;
pub const SLOT_BYTES: usize = 0x50;
pub const SEGMENT_RECORD: usize = 80;
/// Register space sizes in dwords: context, SH, user config.
pub const SPACE_SIZES: [usize; 3] = [1024, 768, 16384];
/// Bytes of the full arrays after a segment record (values then written bytes).
pub const SEGMENT_FULL: usize = (1024 + 768 + 16384) * 5;
pub const SYNC_RECORD: usize = 80;
pub const SNAPSHOT_MAGIC: u32 = 0x504E_534F;
pub const NONE64: u64 = u64::MAX;
pub const NONE32: u32 = u32::MAX;

/// Errors of this crate.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("{path}: {source}")]
    Io {
        path: PathBuf,
        source: std::io::Error,
    },
    #[error("{0}")]
    Malformed(String),
}

fn io(path: &Path) -> impl FnOnce(std::io::Error) -> Error + '_ {
    move |source| Error::Io {
        path: path.to_path_buf(),
        source,
    }
}

fn u16_at(b: &[u8], o: usize) -> u16 {
    b.get(o..o + 2)
        .map_or(0, |s| u16::from_le_bytes([s[0], s[1]]))
}
fn u32_at(b: &[u8], o: usize) -> u32 {
    b.get(o..o + 4)
        .map_or(0, |s| u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}
fn u64_at(b: &[u8], o: usize) -> u64 {
    u64::from(u32_at(b, o)) | (u64::from(u32_at(b, o + 4)) << 32)
}

/// Op status values (§1.4).
pub mod status {
    pub const EXECUTED: u32 = 0;
    pub const PREDICATED: u32 = 1;
    pub const COND_EXEC: u32 = 2;
    pub const ZERO_INSTANCES: u32 = 3;
    pub const ZERO_WORK: u32 = 4;
    pub const CONSUMED_SPECIAL: u32 = 5;
    pub const NULL_SHADER: u32 = 6;
    pub const NO_TOPOLOGY: u32 = 7;
    pub const FAILED_SHADER: u32 = 8;
    pub const PREPARE_SKIP: u32 = 9;
    pub const RECT_NO_EXPORTS: u32 = 10;
    pub const NO_EMIT: u32 = 11;
    pub const SKIP_TAINT: u32 = 12;
    pub const MESH_EMPTY: u32 = 13;
    pub const COMPUTE_CONSUMED: u32 = 14;
    pub const DISPATCH_LIMIT: u32 = 15;
    pub const NULL_BACKEND: u32 = 16;
    pub const ASYNC_SKIP: u32 = 17;
    pub const UNKNOWN: u32 = 0xFFFF;

    pub fn name(s: u32) -> &'static str {
        match s {
            EXECUTED => "executed",
            PREDICATED => "predicated",
            COND_EXEC => "cond_exec",
            ZERO_INSTANCES => "zero_instances",
            ZERO_WORK => "zero_work",
            CONSUMED_SPECIAL => "consumed_special",
            NULL_SHADER => "null_shader",
            NO_TOPOLOGY => "no_topology",
            FAILED_SHADER => "failed_shader",
            PREPARE_SKIP => "prepare_skip",
            RECT_NO_EXPORTS => "rect_no_exports",
            NO_EMIT => "no_emit",
            SKIP_TAINT => "skip_taint",
            MESH_EMPTY => "mesh_empty",
            COMPUTE_CONSUMED => "compute_consumed",
            DISPATCH_LIMIT => "dispatch_limit",
            NULL_BACKEND => "null_backend",
            ASYNC_SKIP => "async_skip",
            _ => "unknown",
        }
    }
}

/// Op flag bits (§1.5).
pub mod op_flags {
    pub const INDIRECT: u32 = 1;
    pub const INDEXED: u32 = 2;
    pub const MERGED_FOLLOWER: u32 = 4;
    pub const STAGE_INFO: u32 = 8;
    pub const CPU_EXPANDED: u32 = 16;
    pub const TARGETS: u32 = 32;
    pub const VIEWPORT: u32 = 64;
    pub const GPU_COUNT: u32 = 128;
    pub const KEY_VARIANTS: u32 = 256;
}

/// Segment record kinds (§1.6).
pub mod segment_kind {
    pub const REWIND: u32 = 1;
    pub const SUBMISSION_END: u32 = 2;
    pub const FLIP: u32 = 3;
    pub const CPU_FLIP: u32 = 4;
    pub const SUSPEND_POINT: u32 = 5;
}

/// Sync event kinds (§1.7).
pub mod sync_kind {
    pub const RELEASE_MEM: u16 = 1;
    pub const WAIT_REG_MEM: u16 = 2;
    pub const EVENT_WRITE: u16 = 3;
    pub const FLIP: u16 = 4;
    pub const CPU_FLIP: u16 = 5;
    pub const SUSPEND_POINT: u16 = 6;
    pub const REWIND: u16 = 7;
    pub const WRITE_DATA: u16 = 8;
    pub const ACQUIRE_MEM: u16 = 9;
    pub const CLEAR_STATE: u16 = 10;
    pub const CONTEXT_STATE: u16 = 11;
    pub const RESET_QUEUE: u16 = 12;
    pub const DMA_DATA: u16 = 13;
    pub const MEM_SEMAPHORE: u16 = 14;
    pub const SUBMISSION_END: u16 = 15;
}

/// The four register-file hashes (XXH3 of the cx / sh / uc arrays and the written bytes).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct RegHashes {
    pub cx: u64,
    pub sh: u64,
    pub uc: u64,
    pub written: u64,
}

impl RegHashes {
    fn at(b: &[u8], o: usize) -> Self {
        Self {
            cx: u64_at(b, o),
            sh: u64_at(b, o + 8),
            uc: u64_at(b, o + 16),
            written: u64_at(b, o + 24),
        }
    }
}

/// A stage slot of an op (§1.3).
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
    pub n_buffers: u32,
    pub n_images: u32,
    pub n_samplers: u32,
    pub n_flat_srt: u32,
    pub n_user_data: u32,
    pub slot_flags: u32,
}

impl Slot {
    pub fn present(&self) -> bool {
        self.slot_flags & 1 != 0
    }
    fn at(b: &[u8], o: usize) -> Self {
        Self {
            code_addr: u64_at(b, o),
            program_key_hash: u64_at(b, o + 0x08),
            module_id: u64_at(b, o + 0x10),
            snapshot_hash: u64_at(b, o + 0x18),
            specialization_hash: u64_at(b, o + 0x20),
            code_hash: u64_at(b, o + 0x28),
            stage_type: u32_at(b, o + 0x30),
            user_data_count: u32_at(b, o + 0x34),
            n_buffers: u32_at(b, o + 0x38),
            n_images: u32_at(b, o + 0x3C),
            n_samplers: u32_at(b, o + 0x40),
            n_flat_srt: u32_at(b, o + 0x44),
            n_user_data: u32_at(b, o + 0x48),
            slot_flags: u32_at(b, o + 0x4C),
        }
    }
}

/// A resolved colour attachment (unused entries: address [`NONE64`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Color {
    pub addr: u64,
    pub vk_format: u32,
    pub guest_format: u32,
    pub width: u32,
    pub height: u32,
    pub slot: u32,
    pub samples: u32,
}

/// The resolved depth attachment (absent: addresses [`NONE64`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Depth {
    pub z_addr: u64,
    pub stencil_addr: u64,
    pub vk_format: u32,
    pub guest_format: u32,
    pub width: u32,
    pub height: u32,
    pub samples: u32,
    /// bit0 test, bit1 write, bit2 stencil test, bit3 bounds test.
    pub depth_flags: u32,
}

impl Depth {
    pub fn present(&self) -> bool {
        self.z_addr != NONE64 || self.stencil_addr != NONE64
    }
}

/// One `ops.bin` record (§1.2), every field.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct OpRecord {
    pub ordinal: u64,
    pub frame: u32,
    pub flip: u32,
    pub queue: u32,
    pub opcode: u8,
    /// 1 draw, 2 dispatch.
    pub kind: u8,
    pub sub_index: u16,
    pub status: u32,
    pub flags: u32,
    pub packet_addr: u64,
    pub range_addr: u64,
    pub submission_addr: u64,
    pub packet_dw: u32,
    pub range_offset_dw: u32,
    pub hashes: RegHashes,
    /// Shader code addresses from the raw shadow: PS, VS, GS, ES, HS, LS, CS, reserved.
    pub raw_pgm: [u64; 8],
    pub slots: [Slot; 4],
    pub pipeline_key_hash: u64,
    pub color_count: u32,
    pub mrt_mask: u32,
    pub colors: [Color; 8],
    pub depth: Depth,
    /// x, y, width, height, minDepth, maxDepth (bit pattern NONE32 if unavailable).
    pub viewport: [f32; 6],
    pub scissor: (i32, i32, u32, u32),
    pub viewport_count: u32,
    pub render_width: u32,
    pub render_height: u32,
    pub topology: u32,
    pub params: [u32; 4],
    pub indirect_args_addr: u64,
    pub index_or_count_addr: u64,
    pub host_ops: u32,
    pub key_variants: u32,
    pub sync_seq: u32,
    pub segment_seq: u32,
}

impl OpRecord {
    /// Decodes one 1024-byte record.
    pub fn parse(b: &[u8]) -> Result<Self, Error> {
        if b.len() < OP_RECORD {
            return Err(Error::Malformed(format!("op record of {} bytes", b.len())));
        }
        let mut raw_pgm = [0u64; 8];
        for (i, p) in raw_pgm.iter_mut().enumerate() {
            *p = u64_at(b, 0x60 + 8 * i);
        }
        let mut slots = [Slot::default(); 4];
        for (i, s) in slots.iter_mut().enumerate() {
            *s = Slot::at(b, 0xA0 + i * SLOT_BYTES);
        }
        let mut colors = [Color::default(); 8];
        for (i, c) in colors.iter_mut().enumerate() {
            let o = 0x1F0 + 32 * i;
            *c = Color {
                addr: u64_at(b, o),
                vk_format: u32_at(b, o + 8),
                guest_format: u32_at(b, o + 12),
                width: u32_at(b, o + 16),
                height: u32_at(b, o + 20),
                slot: u32_at(b, o + 24),
                samples: u32_at(b, o + 28),
            };
        }
        let mut viewport = [0f32; 6];
        for (i, v) in viewport.iter_mut().enumerate() {
            *v = f32::from_bits(u32_at(b, 0x318 + 4 * i));
        }
        Ok(Self {
            ordinal: u64_at(b, 0x00),
            frame: u32_at(b, 0x08),
            flip: u32_at(b, 0x0C),
            queue: u32_at(b, 0x10),
            opcode: b[0x14],
            kind: b[0x15],
            sub_index: u16_at(b, 0x16),
            status: u32_at(b, 0x18),
            flags: u32_at(b, 0x1C),
            packet_addr: u64_at(b, 0x20),
            range_addr: u64_at(b, 0x28),
            submission_addr: u64_at(b, 0x30),
            packet_dw: u32_at(b, 0x38),
            range_offset_dw: u32_at(b, 0x3C),
            hashes: RegHashes::at(b, 0x40),
            raw_pgm,
            slots,
            pipeline_key_hash: u64_at(b, 0x1E0),
            color_count: u32_at(b, 0x1E8),
            mrt_mask: u32_at(b, 0x1EC),
            colors,
            depth: Depth {
                z_addr: u64_at(b, 0x2F0),
                stencil_addr: u64_at(b, 0x2F8),
                vk_format: u32_at(b, 0x300),
                guest_format: u32_at(b, 0x304),
                width: u32_at(b, 0x308),
                height: u32_at(b, 0x30C),
                samples: u32_at(b, 0x310),
                depth_flags: u32_at(b, 0x314),
            },
            viewport,
            scissor: (
                u32_at(b, 0x330) as i32,
                u32_at(b, 0x334) as i32,
                u32_at(b, 0x338),
                u32_at(b, 0x33C),
            ),
            viewport_count: u32_at(b, 0x340),
            render_width: u32_at(b, 0x344),
            render_height: u32_at(b, 0x348),
            topology: u32_at(b, 0x34C),
            params: [
                u32_at(b, 0x350),
                u32_at(b, 0x354),
                u32_at(b, 0x358),
                u32_at(b, 0x35C),
            ],
            indirect_args_addr: u64_at(b, 0x360),
            index_or_count_addr: u64_at(b, 0x368),
            host_ops: u32_at(b, 0x370),
            key_variants: u32_at(b, 0x374),
            sync_seq: u32_at(b, 0x378),
            segment_seq: u32_at(b, 0x37C),
        })
    }

    pub fn is_draw(&self) -> bool {
        self.kind == 1
    }
    pub fn is_dispatch(&self) -> bool {
        self.kind == 2
    }
    /// DISPATCH_INDIRECT, DRAW_INDIRECT, DRAW_INDEX_INDIRECT, DRAW_INDIRECT_MULTI,
    /// DRAW_INDEX_INDIRECT_MULTI.
    pub fn is_indirect(&self) -> bool {
        matches!(self.opcode, 0x16 | 0x24 | 0x25 | 0x2C | 0x38)
    }
    pub fn executed(&self) -> bool {
        self.status == status::EXECUTED
    }
    /// Resolved colour attachments in use.
    pub fn color_targets(&self) -> impl Iterator<Item = &Color> {
        self.colors
            .iter()
            .take(self.color_count.min(8) as usize)
            .filter(|c| c.addr != NONE64)
    }
}

/// Parses a whole `ops.bin`.
pub fn parse_ops(b: &[u8]) -> Result<Vec<OpRecord>, Error> {
    if b.len() % OP_RECORD != 0 {
        return Err(Error::Malformed(
            "ops.bin size is not a multiple of 1024".into(),
        ));
    }
    b.chunks_exact(OP_RECORD).map(OpRecord::parse).collect()
}

/// One boundary record (§1.6).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SegmentRecord {
    pub seq: u64,
    pub next_op: u64,
    pub frame: u32,
    pub flip: u32,
    pub queue: u32,
    pub kind: u32,
    pub addr: u64,
    pub hashes: RegHashes,
    /// File offset of the full register arrays, when present.
    pub full_at: Option<u64>,
}

/// Full register arrays of a boundary record.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FullRegisters {
    /// Values per space (cx, sh, uc).
    pub values: [Vec<u32>; 3],
    /// Written flags per space.
    pub written: [Vec<bool>; 3],
}

impl FullRegisters {
    pub fn parse(b: &[u8]) -> Result<Self, Error> {
        if b.len() < SEGMENT_FULL {
            return Err(Error::Malformed("full register arrays truncated".into()));
        }
        let mut values: [Vec<u32>; 3] = Default::default();
        let mut written: [Vec<bool>; 3] = Default::default();
        let mut vat = 0usize;
        let mut wat = 4 * SPACE_SIZES.iter().sum::<usize>();
        for (s, &n) in SPACE_SIZES.iter().enumerate() {
            values[s] = (0..n).map(|o| u32_at(b, vat + 4 * o)).collect();
            written[s] = b[wat..wat + n].iter().map(|&x| x != 0).collect();
            vat += 4 * n;
            wat += n;
        }
        Ok(Self { values, written })
    }
}

/// One sync event (§1.7).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SyncRecord {
    pub seq: u64,
    pub next_op: u64,
    pub frame: u32,
    pub flip: u32,
    pub queue: u32,
    pub kind: u16,
    pub opcode: u8,
    pub width: u8,
    pub packet_addr: u64,
    pub address: u64,
    pub value: u64,
    pub mask: u64,
    pub a: u32,
    pub b: u32,
    pub c: u32,
    pub d: u32,
}

impl SyncRecord {
    pub fn parse(r: &[u8]) -> Self {
        Self {
            seq: u64_at(r, 0x00),
            next_op: u64_at(r, 0x08),
            frame: u32_at(r, 0x10),
            flip: u32_at(r, 0x14),
            queue: u32_at(r, 0x18),
            kind: u16_at(r, 0x1C),
            opcode: r.get(0x1E).copied().unwrap_or(0),
            width: r.get(0x1F).copied().unwrap_or(0),
            packet_addr: u64_at(r, 0x20),
            address: u64_at(r, 0x28),
            value: u64_at(r, 0x30),
            mask: u64_at(r, 0x38),
            a: u32_at(r, 0x40),
            b: u32_at(r, 0x44),
            c: u32_at(r, 0x48),
            d: u32_at(r, 0x4C),
        }
    }
}

pub fn parse_sync(b: &[u8]) -> Result<Vec<SyncRecord>, Error> {
    if b.len() % SYNC_RECORD != 0 {
        return Err(Error::Malformed(
            "sync.bin size is not a multiple of 80".into(),
        ));
    }
    Ok(b.chunks_exact(SYNC_RECORD).map(SyncRecord::parse).collect())
}

/// One raw descriptor: dword count and up to 8 words (zero-padded).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct RawDesc {
    pub dword_count: u32,
    pub words: [u32; 8],
}

impl RawDesc {
    /// `[dword_count, words...]`, the form psvi-resolve compares.
    pub fn as_nine(&self) -> [u32; 9] {
        let mut a = [0u32; 9];
        a[0] = self.dword_count;
        a[1..].copy_from_slice(&self.words);
        a
    }
}

/// The CORE section (tag 1): V#s, T#s, S#s and flattened SRT words.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Core {
    pub buffers: Vec<RawDesc>,
    pub images: Vec<RawDesc>,
    pub samplers: Vec<RawDesc>,
    pub flat: Vec<u32>,
}

impl Core {
    pub fn parse(p: &[u8]) -> Result<Self, Error> {
        let bad = || Error::Malformed("CORE section".into());
        if p.len() < 16 {
            return Err(bad());
        }
        let n = |i: usize| u32_at(p, i * 4) as usize;
        let (nb, ni, ns, nf) = (n(0), n(1), n(2), n(3));
        let descs = nb
            .checked_add(ni)
            .and_then(|v| v.checked_add(ns))
            .ok_or_else(bad)?;
        let need = descs
            .checked_mul(36)
            .and_then(|v| v.checked_add(nf.checked_mul(4)?))
            .and_then(|v| v.checked_add(16))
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
        let buffers = take(nb);
        let images = take(ni);
        let samplers = take(ns);
        let flat = (0..nf).map(|i| u32_at(p, at + 4 * i)).collect();
        Ok(Self {
            buffers,
            images,
            samplers,
            flat,
        })
    }
}

/// Snapshot section tags.
pub mod section_tag {
    pub const CORE: u32 = 1;
    pub const USER_DATA: u32 = 2;
    pub const SPECIALIZATION: u32 = 3;
    pub const INDIRECT_TABLES: u32 = 4;
    pub const MISC: u32 = 5;
}

/// One snapshot record (op, stage slot) with its sections as raw bytes (borrowed).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Snapshot<'a> {
    pub op: u64,
    pub slot: u32,
    pub stage_type: u32,
    pub module_id: u64,
    pub code_addr: u64,
    /// CORE payload (snapshot_hash = XXH3 of exactly these bytes).
    pub core: &'a [u8],
    pub user_data: &'a [u8],
    /// SPECIALIZATION payload (specialization_hash = XXH3 of exactly these bytes).
    pub specialization: &'a [u8],
    pub indirect_tables: &'a [u8],
    pub misc: &'a [u8],
}

impl Snapshot<'_> {
    pub fn decode_core(&self) -> Result<Core, Error> {
        Core::parse(self.core)
    }
    pub fn user_data_words(&self) -> Vec<u32> {
        self.user_data
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }
}

/// Iterates `snapshots.bin` bytes; stops at the first malformed record with an error.
pub fn for_each_snapshot<'a>(b: &'a [u8], mut f: impl FnMut(Snapshot<'a>)) -> Result<usize, Error> {
    let bad = |s: &str, at: usize| Error::Malformed(format!("snapshots.bin at {at:#x}: {s}"));
    let mut at = 0usize;
    let mut n = 0;
    while at < b.len() {
        if at + 8 > b.len() || u32_at(b, at) != SNAPSHOT_MAGIC {
            return Err(bad("bad record header", at));
        }
        let len = u32_at(b, at + 4) as usize;
        let start = at + 8;
        let end = start
            .checked_add(len)
            .filter(|&e| e <= b.len())
            .ok_or_else(|| bad("truncated", at))?;
        if len < 32 {
            return Err(bad("short record", at));
        }
        let mut s = Snapshot {
            op: u64_at(b, start),
            slot: u32_at(b, start + 8),
            stage_type: u32_at(b, start + 12),
            module_id: u64_at(b, start + 16),
            code_addr: u64_at(b, start + 24),
            ..Default::default()
        };
        let mut p = start + 32;
        while p + 8 <= end {
            let tag = u32_at(b, p);
            let l = u32_at(b, p + 4) as usize;
            let q = p + 8;
            let qe = q
                .checked_add(l)
                .filter(|&e| e <= end)
                .ok_or_else(|| bad("section overrun", p))?;
            let body = &b[q..qe];
            match tag {
                section_tag::CORE => s.core = body,
                section_tag::USER_DATA => s.user_data = body,
                section_tag::SPECIALIZATION => s.specialization = body,
                section_tag::INDIRECT_TABLES => s.indirect_tables = body,
                section_tag::MISC => s.misc = body,
                _ => {}
            }
            p = qe;
        }
        f(s);
        n += 1;
        at = end;
    }
    Ok(n)
}

/// An oracle dump directory: ops, boundary records and sync events loaded; full register
/// arrays and snapshots read on demand.
#[derive(Clone, Debug)]
pub struct OracleDump {
    pub dir: PathBuf,
    pub ops: Vec<OpRecord>,
    pub segments: Vec<SegmentRecord>,
    pub sync: Vec<SyncRecord>,
}

impl OracleDump {
    /// Opens `dir` (`ops.bin` required; `segments.bin`, `sync.bin` optional).
    pub fn open(dir: impl AsRef<Path>) -> Result<Self, Error> {
        let dir = dir.as_ref().to_path_buf();
        let p = dir.join("ops.bin");
        let ops = parse_ops(&std::fs::read(&p).map_err(io(&p))?)?;
        let segments = Self::read_segments(&dir.join("segments.bin"))?;
        let p = dir.join("sync.bin");
        let sync = if p.is_file() {
            parse_sync(&std::fs::read(&p).map_err(io(&p))?)?
        } else {
            Vec::new()
        };
        Ok(Self {
            dir,
            ops,
            segments,
            sync,
        })
    }

    fn read_segments(p: &Path) -> Result<Vec<SegmentRecord>, Error> {
        let Ok(mut f) = std::fs::File::open(p) else {
            return Ok(Vec::new());
        };
        let len = f.metadata().map_err(io(p))?.len();
        let mut out = Vec::new();
        let mut pos = 0u64;
        let mut rec = [0u8; SEGMENT_RECORD];
        while pos + SEGMENT_RECORD as u64 <= len {
            f.seek(SeekFrom::Start(pos)).map_err(io(p))?;
            f.read_exact(&mut rec).map_err(io(p))?;
            let full = u32_at(&rec, 0x48) == 1;
            pos += SEGMENT_RECORD as u64;
            if full && pos + SEGMENT_FULL as u64 > len {
                return Err(Error::Malformed(
                    "segments.bin: full arrays truncated".into(),
                ));
            }
            out.push(SegmentRecord {
                seq: u64_at(&rec, 0x00),
                next_op: u64_at(&rec, 0x08),
                frame: u32_at(&rec, 0x10),
                flip: u32_at(&rec, 0x14),
                queue: u32_at(&rec, 0x18),
                kind: u32_at(&rec, 0x1C),
                addr: u64_at(&rec, 0x20),
                hashes: RegHashes::at(&rec, 0x28),
                full_at: full.then_some(pos),
            });
            if full {
                pos += SEGMENT_FULL as u64;
            }
        }
        Ok(out)
    }

    /// The full register arrays of a boundary record.
    pub fn full_registers(&self, seg: &SegmentRecord) -> Result<Option<FullRegisters>, Error> {
        let Some(at) = seg.full_at else {
            return Ok(None);
        };
        let p = self.dir.join("segments.bin");
        let mut f = std::fs::File::open(&p).map_err(io(&p))?;
        f.seek(SeekFrom::Start(at)).map_err(io(&p))?;
        let mut b = vec![0u8; SEGMENT_FULL];
        f.read_exact(&mut b).map_err(io(&p))?;
        FullRegisters::parse(&b).map(Some)
    }

    /// The raw `snapshots/snapshots.bin` (empty if absent); iterate with [`for_each_snapshot`].
    pub fn snapshot_bytes(&self) -> Result<Vec<u8>, Error> {
        let p = self.dir.join("snapshots/snapshots.bin");
        if !p.is_file() {
            return Ok(Vec::new());
        }
        std::fs::read(&p).map_err(io(&p))
    }
}
