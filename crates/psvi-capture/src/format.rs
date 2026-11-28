//! On-disk layouts of a KytyPS5 frame capture (version 2), as written by KytyPS5's
//! `src/graphics/frameCapture.cpp`. All integers are little endian, all structs packed.
//!
//! - `ranges.bin`: `u32 count`, `count` x [`RangeInfo`] (40 bytes), `u32 pcount`, `pcount` x
//!   [`PhysicalBlock`] (24 bytes).
//! - `snapshot.bin`: a sequence of `ChunkHeader{u64 address, u32 raw, u32 packed}` each followed by
//!   `packed` bytes of one zstd frame that decompresses to `raw` bytes (`packed == 0`: all zero).
//!   Chunks are 1 MiB of a range (the last one of a range may be shorter).
//! - `calls.bin`: a sequence of records `CallHeader{u32 magic "KCAL", u32 kind, u64 ordinal,
//!   u64 time_ns, u32 arg_count, u32 wait_count, u64 blob_raw, u64 blob_packed}` (48 bytes),
//!   `arg_count` x i64, `wait_count` x `Wait{u32 queue, u32 kind, u64 completed}`, then
//!   `blob_packed` bytes of zstd (present only when `blob_raw != 0`).
//! - Memory record blobs are `PageHeader{u64 address, u32 bytes, u32 reserved}` + `bytes` bytes,
//!   repeated.

use crate::Error;

pub const CALL_MAGIC: u32 = 0x4c41_434b; // "KCAL"
pub const CALL_HEADER_SIZE: usize = 48;
pub const WAIT_SIZE: usize = 16;
pub const CHUNK_HEADER_SIZE: usize = 16;
pub const PAGE_HEADER_SIZE: usize = 16;
pub const RANGE_SIZE: usize = 40;
pub const PHYSICAL_SIZE: usize = 24;
/// Snapshot chunk granularity used by the writer.
pub const CHUNK_BYTES: u64 = 1 << 20;
pub const PAGE_BYTES: u64 = 4096;

#[inline]
pub(crate) fn u32_at(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().unwrap())
}

#[inline]
pub(crate) fn u64_at(b: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(b[at..at + 8].try_into().unwrap())
}

#[inline]
pub(crate) fn i32_at(b: &[u8], at: usize) -> i32 {
    i32::from_le_bytes(b[at..at + 4].try_into().unwrap())
}

/// The kind of guest memory a range is (KytyPS5 `Memory::CaptureRange::Type`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RangeType {
    Direct,
    Flexible,
    Pooled,
    Stack,
    Code,
    Runtime,
    Other(u32),
}

impl RangeType {
    pub fn from_raw(v: u32) -> Self {
        match v {
            0 => Self::Direct,
            1 => Self::Flexible,
            2 => Self::Pooled,
            3 => Self::Stack,
            4 => Self::Code,
            5 => Self::Runtime,
            o => Self::Other(o),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Direct => "Direct",
            Self::Flexible => "Flexible",
            Self::Pooled => "Pooled",
            Self::Stack => "Stack",
            Self::Code => "Code",
            Self::Runtime => "Runtime",
            Self::Other(_) => "Other",
        }
    }

    /// Ranges whose `offset` is an offset into physical (direct) memory, so two such ranges with
    /// overlapping physical spans alias each other.
    pub fn is_physical(self) -> bool {
        matches!(self, Self::Direct | Self::Pooled)
    }
}

/// One committed guest range (`ranges.bin`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RangeInfo {
    pub start: u64,
    pub size: u64,
    /// Physical offset for direct/pooled memory.
    pub offset: u64,
    /// Guest protection bits: 0x1 CPU read, 0x2 CPU write, 0x4 CPU exec, 0x10/0x20 GPU read/write.
    pub protection: i32,
    pub memory_type: i32,
    pub kind: RangeType,
}

impl RangeInfo {
    pub fn end(&self) -> u64 {
        self.start + self.size
    }

    /// The capture records CPU writes (memory deltas) only for CPU-writable ranges.
    pub fn cpu_writable(&self) -> bool {
        self.protection & 0x02 != 0
    }
}

/// One physical memory block (`ranges.bin`, second table).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PhysicalBlock {
    pub start: u64,
    pub size: u64,
    pub memory_type: i32,
    pub kind: u32,
}

/// Parses `ranges.bin`.
pub fn parse_ranges(b: &[u8]) -> Result<(Vec<RangeInfo>, Vec<PhysicalBlock>), Error> {
    let bad = |what: &str| Error::Format(format!("ranges.bin: {what}"));
    if b.len() < 4 {
        return Err(bad("truncated"));
    }
    let count = u32_at(b, 0) as usize;
    let mut at = 4;
    let need = count
        .checked_mul(RANGE_SIZE)
        .and_then(|n| n.checked_add(at + 4))
        .ok_or_else(|| bad("count overflow"))?;
    if need > b.len() {
        return Err(bad("truncated range table"));
    }
    let mut ranges = Vec::with_capacity(count);
    for _ in 0..count {
        ranges.push(RangeInfo {
            start: u64_at(b, at),
            size: u64_at(b, at + 8),
            offset: u64_at(b, at + 16),
            protection: i32_at(b, at + 24),
            memory_type: i32_at(b, at + 28),
            kind: RangeType::from_raw(u32_at(b, at + 32)),
        });
        at += RANGE_SIZE;
    }
    let pcount = u32_at(b, at) as usize;
    at += 4;
    if pcount
        .checked_mul(PHYSICAL_SIZE)
        .and_then(|n| n.checked_add(at))
        .is_none_or(|n| n > b.len())
    {
        return Err(bad("truncated physical table"));
    }
    let mut physical = Vec::with_capacity(pcount);
    for _ in 0..pcount {
        physical.push(PhysicalBlock {
            start: u64_at(b, at),
            size: u64_at(b, at + 8),
            memory_type: i32_at(b, at + 16),
            kind: u32_at(b, at + 20),
        });
        at += PHYSICAL_SIZE;
    }
    Ok((ranges, physical))
}

/// Serialises `ranges.bin` (used by the synthetic capture writer).
pub fn write_ranges(ranges: &[RangeInfo], physical: &[PhysicalBlock]) -> Vec<u8> {
    let mut out =
        Vec::with_capacity(8 + ranges.len() * RANGE_SIZE + physical.len() * PHYSICAL_SIZE);
    out.extend_from_slice(&(ranges.len() as u32).to_le_bytes());
    for r in ranges {
        out.extend_from_slice(&r.start.to_le_bytes());
        out.extend_from_slice(&r.size.to_le_bytes());
        out.extend_from_slice(&r.offset.to_le_bytes());
        out.extend_from_slice(&r.protection.to_le_bytes());
        out.extend_from_slice(&r.memory_type.to_le_bytes());
        let kind = match r.kind {
            RangeType::Direct => 0,
            RangeType::Flexible => 1,
            RangeType::Pooled => 2,
            RangeType::Stack => 3,
            RangeType::Code => 4,
            RangeType::Runtime => 5,
            RangeType::Other(o) => o,
        };
        out.extend_from_slice(&kind.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
    }
    out.extend_from_slice(&(physical.len() as u32).to_le_bytes());
    for p in physical {
        out.extend_from_slice(&p.start.to_le_bytes());
        out.extend_from_slice(&p.size.to_le_bytes());
        out.extend_from_slice(&p.memory_type.to_le_bytes());
        out.extend_from_slice(&p.kind.to_le_bytes());
    }
    out
}

/// `header.json` of a capture.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Header {
    pub magic: String,
    pub version: u64,
    pub start_flip: u64,
    pub frames: u64,
    pub calls: u64,
    pub ranges: u64,
    pub guest_bytes: u64,
    pub snapshot_bytes: u64,
    pub call_bytes: u64,
    pub reference_width: Option<u64>,
    pub reference_height: Option<u64>,
}

impl Header {
    pub fn parse(text: &str) -> Result<Self, Error> {
        let v: serde_json::Value =
            serde_json::from_str(text).map_err(|e| Error::Format(format!("header.json: {e}")))?;
        let num = |k: &str| v.get(k).and_then(|x| x.as_u64());
        let req =
            |k: &str| num(k).ok_or_else(|| Error::Format(format!("header.json: missing {k}")));
        let magic = v
            .get("magic")
            .and_then(|m| m.as_str())
            .unwrap_or_default()
            .to_string();
        if magic != "kyty-frame-capture" {
            return Err(Error::Format(format!(
                "header.json: unexpected magic {magic:?}"
            )));
        }
        Ok(Self {
            magic,
            version: req("version")?,
            start_flip: num("start_flip").unwrap_or(0),
            frames: num("frames").unwrap_or(0),
            calls: num("calls").unwrap_or(0),
            ranges: num("ranges").unwrap_or(0),
            guest_bytes: num("guest_bytes").unwrap_or(0),
            snapshot_bytes: num("snapshot_bytes").unwrap_or(0),
            call_bytes: num("call_bytes").unwrap_or(0),
            reference_width: num("reference_width"),
            reference_height: num("reference_height"),
        })
    }

    pub fn to_json(&self) -> String {
        let mut s = format!(
            "{{\"magic\":\"{}\",\"version\":{},\"start_flip\":{},\"frames\":{},\"calls\":{},\"ranges\":{},\"guest_bytes\":{},\"snapshot_bytes\":{},\"call_bytes\":{}",
            self.magic,
            self.version,
            self.start_flip,
            self.frames,
            self.calls,
            self.ranges,
            self.guest_bytes,
            self.snapshot_bytes,
            self.call_bytes
        );
        if let (Some(w), Some(h)) = (self.reference_width, self.reference_height) {
            s += &format!(",\"reference_width\":{w},\"reference_height\":{h}");
        }
        s + "}\n"
    }
}

/// Call record kinds (KytyPS5 `FrameCapture::CallKind`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum CallKind {
    Memory,
    Submit,
    ReleaseRewind,
    SuspendPoint,
    VideoOut,
    FrameEnd,
    Start,
    End,
    Shader,
    Unknown(u32),
}

impl CallKind {
    pub fn from_raw(v: u32) -> Self {
        match v {
            1 => Self::Memory,
            2 => Self::Submit,
            3 => Self::ReleaseRewind,
            4 => Self::SuspendPoint,
            5 => Self::VideoOut,
            6 => Self::FrameEnd,
            7 => Self::Start,
            8 => Self::End,
            9 => Self::Shader,
            o => Self::Unknown(o),
        }
    }

    pub fn raw(self) -> u32 {
        match self {
            Self::Memory => 1,
            Self::Submit => 2,
            Self::ReleaseRewind => 3,
            Self::SuspendPoint => 4,
            Self::VideoOut => 5,
            Self::FrameEnd => 6,
            Self::Start => 7,
            Self::End => 8,
            Self::Shader => 9,
            Self::Unknown(o) => o,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Memory => "Memory",
            Self::Submit => "Submit",
            Self::ReleaseRewind => "ReleaseRewind",
            Self::SuspendPoint => "SuspendPoint",
            Self::VideoOut => "VideoOut",
            Self::FrameEnd => "FrameEnd",
            Self::Start => "Start",
            Self::End => "End",
            Self::Shader => "Shader",
            Self::Unknown(_) => "Unknown",
        }
    }
}

/// Video out call kinds (KytyPS5 `FrameCapture::VideoOutCallKind`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VideoOutKind {
    Open,
    Close,
    RegisterBuffers2,
    SubmitChangeBufferAttribute2,
    UnregisterBuffers,
    SetFlipRate,
    SetFlipMaster,
    SubmitFlip,
    Unknown(i64),
}

impl VideoOutKind {
    pub fn from_raw(v: i64) -> Self {
        match v {
            1 => Self::Open,
            2 => Self::Close,
            3 => Self::RegisterBuffers2,
            4 => Self::SubmitChangeBufferAttribute2,
            5 => Self::UnregisterBuffers,
            6 => Self::SetFlipRate,
            7 => Self::SetFlipMaster,
            8 => Self::SubmitFlip,
            o => Self::Unknown(o),
        }
    }
}

/// What a `Wait` entry counts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WaitKind {
    /// Submissions the queue had completed since the capture started.
    Submissions,
    /// Packets the queue had executed since the capture started (version 2).
    Packets,
    Unknown(u32),
}

/// GPU progress the guest had seen when it made the call (replay pacing).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Wait {
    /// Pacing queue: 0 graphics, 1 + n compute queue 0x20 + n.
    pub queue: u32,
    pub kind: WaitKind,
    pub completed: u64,
}

impl Wait {
    pub(crate) fn parse(b: &[u8]) -> Self {
        Self {
            queue: u32_at(b, 0),
            kind: match u32_at(b, 4) {
                0 => WaitKind::Submissions,
                1 => WaitKind::Packets,
                o => WaitKind::Unknown(o),
            },
            completed: u64_at(b, 8),
        }
    }
}

/// The fixed part of a call record.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CallHeader {
    pub kind: CallKind,
    pub ordinal: u64,
    pub time_ns: u64,
    pub arg_count: u32,
    pub wait_count: u32,
    pub blob_raw: u64,
    pub blob_packed: u64,
}

impl CallHeader {
    pub(crate) fn parse(b: &[u8]) -> Result<Self, Error> {
        if b.len() < CALL_HEADER_SIZE {
            return Err(Error::Format("calls.bin: truncated record header".into()));
        }
        let magic = u32_at(b, 0);
        if magic != CALL_MAGIC {
            return Err(Error::Format(format!(
                "calls.bin: bad record magic {magic:#x}"
            )));
        }
        Ok(Self {
            kind: CallKind::from_raw(u32_at(b, 4)),
            ordinal: u64_at(b, 8),
            time_ns: u64_at(b, 16),
            arg_count: u32_at(b, 24),
            wait_count: u32_at(b, 28),
            blob_raw: u64_at(b, 32),
            blob_packed: u64_at(b, 40),
        })
    }

    /// Bytes of the whole record (header, args, waits, packed blob).
    pub fn record_size(&self) -> Option<u64> {
        let blob = if self.blob_raw != 0 {
            self.blob_packed
        } else {
            0
        };
        (CALL_HEADER_SIZE as u64)
            .checked_add(u64::from(self.arg_count).checked_mul(8)?)?
            .checked_add(u64::from(self.wait_count).checked_mul(WAIT_SIZE as u64)?)?
            .checked_add(blob)
    }

    pub(crate) fn write(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&CALL_MAGIC.to_le_bytes());
        out.extend_from_slice(&self.kind.raw().to_le_bytes());
        out.extend_from_slice(&self.ordinal.to_le_bytes());
        out.extend_from_slice(&self.time_ns.to_le_bytes());
        out.extend_from_slice(&self.arg_count.to_le_bytes());
        out.extend_from_slice(&self.wait_count.to_le_bytes());
        out.extend_from_slice(&self.blob_raw.to_le_bytes());
        out.extend_from_slice(&self.blob_packed.to_le_bytes());
    }
}

/// One page (or partial page) of a memory record blob.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PageRef<'a> {
    pub address: u64,
    pub data: &'a [u8],
}

/// Iterates the pages of a decompressed memory record blob. Stops (yielding an error) on a
/// truncated entry.
pub fn iter_pages(blob: &[u8]) -> impl Iterator<Item = Result<PageRef<'_>, Error>> + '_ {
    let mut at = 0usize;
    let mut failed = false;
    std::iter::from_fn(move || {
        if failed || at >= blob.len() {
            return None;
        }
        if at + PAGE_HEADER_SIZE > blob.len() {
            failed = true;
            return Some(Err(Error::Format(
                "memory record: truncated page header".into(),
            )));
        }
        let address = u64_at(blob, at);
        let bytes = u32_at(blob, at + 8) as usize;
        at += PAGE_HEADER_SIZE;
        if at + bytes > blob.len() {
            failed = true;
            return Some(Err(Error::Format(
                "memory record: truncated page data".into(),
            )));
        }
        let data = &blob[at..at + bytes];
        at += bytes;
        Some(Ok(PageRef { address, data }))
    })
}
