//! On-disk layouts of a PSVI trace (version 1). All integers little-endian, all offsets in
//! bytes from the start of their file.
//!
//! A trace is a directory:
//!
//! | File | Content |
//! |---|---|
//! | `trace.hdr` | [`HEADER_MAGIC`], counts, file table (size + xxh3 of each small file), frame table, notes; xxh3 of all of it at the end. Written last: a directory without it is an unfinished trace. |
//! | `segments` | 64-byte header, then [`EVENT_BYTES`]-byte event records (index = global sequence number), then the payload area events point into. |
//! | `pages.idx` | 32-byte header, then 32-byte [`PageEntry`]s sorted by guest address. |
//! | `pages` | Baseline page contents, each at a [`PAGE_BYTES`]-aligned offset, uncompressed (mappable). |
//! | `deltas.idx` | 32-byte header, then 32-byte [`DeltaEntry`]s sorted by (page, seq). |
//! | `deltas` | Page contents after CPU writes, each at a page-aligned offset. |
//! | `gpu-state`, `golden` | Optional section containers ([`SECTION_MAGIC`]): a record table, payloads page-aligned. |
//! | `gpu-state.dat`, `golden.dat` | Optional raw texel blobs the gold records point into (page-aligned, deduplicated; see [`crate::gold`]). |
//!
//! Memory as of event `seq`: for each page, the newest delta with `delta.seq <= seq`, else the
//! baseline. Pages and deltas carry an xxh3-64 of their data in the index; the small files are
//! checksummed whole in the header.

pub const PAGE_BYTES: u64 = 4096;
pub const VERSION: u32 = 1;

pub const HEADER_MAGIC: &[u8; 8] = b"PSVITRCE";
pub const SEGMENTS_MAGIC: &[u8; 8] = b"PSVISEGS";
pub const PAGES_IDX_MAGIC: &[u8; 8] = b"PSVIPIDX";
pub const DELTAS_IDX_MAGIC: &[u8; 8] = b"PSVIDIDX";
pub const SECTION_MAGIC: &[u8; 8] = b"PSVISECT";

pub const HEADER_FILE: &str = "trace.hdr";
pub const SEGMENTS_FILE: &str = "segments";
pub const PAGES_IDX_FILE: &str = "pages.idx";
pub const PAGES_FILE: &str = "pages";
pub const DELTAS_IDX_FILE: &str = "deltas.idx";
pub const DELTAS_FILE: &str = "deltas";
pub const GPU_STATE_FILE: &str = "gpu-state";
pub const GOLDEN_FILE: &str = "golden";

/// Fixed part of `trace.hdr`.
pub const HEADER_FIXED: usize = 64;
pub const FILE_ENTRY_BYTES: usize = 32;
pub const FRAME_ENTRY_BYTES: usize = 24;
pub const SEGMENTS_HEADER: usize = 64;
pub const EVENT_BYTES: usize = 64;
pub const IDX_HEADER: usize = 32;
pub const PAGE_ENTRY_BYTES: usize = 32;
pub const DELTA_ENTRY_BYTES: usize = 32;
pub const SECTION_HEADER: usize = 32;
pub const SECTION_RECORD_BYTES: usize = 48;

/// `PageEntry::data_off` of a page whose baseline is all zero (no data stored).
pub const ZERO_PAGE: u64 = u64::MAX;

/// Header flags.
pub mod header_flags {
    /// Pages = every page the command walk touched (`--pages=walked`).
    pub const PAGES_WALKED: u32 = 1;
    /// Pages = every non-zero page of the source (`--pages=all-nonzero`).
    pub const PAGES_ALL_NONZERO: u32 = 2;
    /// Pages were added after conversion (`add-pages`).
    pub const PAGES_EXTENDED: u32 = 4;
}

/// Event kind numbers (shared with `psvi-ir`'s `EventKind`, the one intake event definition).
pub mod kind {
    pub const SUBMIT: u16 = 1;
    pub const COMPUTE_SUBMIT: u16 = 2;
    pub const RELEASE: u16 = 3;
    pub const FLIP: u16 = 4;
    pub const SUSPEND_POINT: u16 = 5;
    pub const SHADER: u16 = 6;
    pub const VIDEO_OUT: u16 = 7;
    pub const START: u16 = 8;
    pub const END: u16 = 9;
}

/// Section record kinds.
pub mod section_kind {
    /// `golden`: a reference frame image. Payload: width u32, height u32, stride u32, format u32
    /// (1 = RGBA8), then rows.
    pub const IMAGE: u32 = 1;
    /// `gpu-state`: contents of a GPU-written buffer at the start boundary (`a` = guest address).
    pub const BUFFER: u32 = 2;
    /// `golden`: register shadow hash after an event (`a` = seq, payload = u64 hash).
    pub const REGISTER_HASH: u32 = 3;
    /// `gpu-state`: one GPU-produced image (cache key, backing, subresources with data
    /// references into `gpu-state.dat`); `a` = guest address. See [`crate::gold`].
    pub const GPU_IMAGE: u32 = 4;
    /// `golden`: one pass (op range, end, targets with data references into `golden.dat`);
    /// `a` = pass number.
    pub const GOLDEN_PASS: u32 = 5;
    /// `golden`: which pass target is the presented frame; `a` = pass number.
    pub const GOLDEN_FINAL: u32 = 6;
    /// `gpu-state`: guest buffer ranges the GPU had written at the start boundary (their
    /// contents are in the pages); payload: version, count, then (address, bytes) u64 pairs.
    pub const GPU_BUFFER_RANGES: u32 = 7;
    /// `golden`: GPU-written buffer ranges of one pass (address, size, writer_ops, status,
    /// data reference into `golden.dat`); `a` = pass number.
    pub const GOLDEN_PASS_BUFFERS: u32 = 8;
}

pub const IMAGE_FORMAT_RGBA8: u32 = 1;
pub const IMAGE_SUBHEADER: usize = 16;

/// One baseline page.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PageEntry {
    pub addr: u64,
    /// Offset in `pages`, or [`ZERO_PAGE`].
    pub data_off: u64,
    /// xxh3-64 of the page data (0 for a zero page).
    pub hash: u64,
    /// First of this page's entries in `deltas.idx`.
    pub delta_first: u32,
    pub delta_count: u32,
}

impl PageEntry {
    pub fn encode(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.addr.to_le_bytes());
        out.extend_from_slice(&self.data_off.to_le_bytes());
        out.extend_from_slice(&self.hash.to_le_bytes());
        out.extend_from_slice(&self.delta_first.to_le_bytes());
        out.extend_from_slice(&self.delta_count.to_le_bytes());
    }

    pub fn decode(b: &[u8]) -> Self {
        Self {
            addr: u64_at(b, 0),
            data_off: u64_at(b, 8),
            hash: u64_at(b, 16),
            delta_first: u32_at(b, 24),
            delta_count: u32_at(b, 28),
        }
    }
}

/// A page's contents from event `seq` on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeltaEntry {
    pub page: u64,
    pub seq: u64,
    /// Offset in `deltas`.
    pub data_off: u64,
    pub hash: u64,
}

impl DeltaEntry {
    pub fn encode(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.page.to_le_bytes());
        out.extend_from_slice(&self.seq.to_le_bytes());
        out.extend_from_slice(&self.data_off.to_le_bytes());
        out.extend_from_slice(&self.hash.to_le_bytes());
    }

    pub fn decode(b: &[u8]) -> Self {
        Self {
            page: u64_at(b, 0),
            seq: u64_at(b, 8),
            data_off: u64_at(b, 16),
            hash: u64_at(b, 24),
        }
    }
}

/// A frame: events `first_seq..end_seq`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrameEntry {
    pub first_seq: u64,
    pub end_seq: u64,
    /// Frame index in the source (capture frame number).
    pub source_index: u32,
    pub flags: u32,
}

/// A section record (golden / gpu-state).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SectionRecord {
    pub kind: u32,
    pub flags: u32,
    pub frame: u32,
    /// Kind-specific (guest address, seq, ...).
    pub a: u64,
    pub offset: u64,
    pub len: u64,
    pub hash: u64,
}

pub(crate) fn u64_at(b: &[u8], o: usize) -> u64 {
    b.get(o..o + 8)
        .map_or(0, |s| u64::from_le_bytes(s.try_into().unwrap_or([0; 8])))
}

pub(crate) fn u32_at(b: &[u8], o: usize) -> u32 {
    b.get(o..o + 4)
        .map_or(0, |s| u32::from_le_bytes(s.try_into().unwrap_or([0; 4])))
}

pub(crate) fn u16_at(b: &[u8], o: usize) -> u16 {
    b.get(o..o + 2)
        .map_or(0, |s| u16::from_le_bytes(s.try_into().unwrap_or([0; 2])))
}

pub(crate) fn idx_header(magic: &[u8; 8], entry_bytes: u32, count: u64) -> Vec<u8> {
    let mut h = Vec::with_capacity(IDX_HEADER);
    h.extend_from_slice(magic);
    h.extend_from_slice(&VERSION.to_le_bytes());
    h.extend_from_slice(&entry_bytes.to_le_bytes());
    h.extend_from_slice(&count.to_le_bytes());
    h.resize(IDX_HEADER, 0);
    h
}

pub fn hash(data: &[u8]) -> u64 {
    xxhash_rust::xxh3::xxh3_64(data)
}
