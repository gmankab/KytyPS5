//! Reader for KytyPS5 frame captures (`KYTY_FRAME_CAPTURE=<dir>`): `header.json`, `ranges.bin`,
//! `snapshot.bin`, `calls.bin`. See [`format`] for the layouts.
//!
//! [`Capture::open`] memory-maps the files and loads (or builds once and caches) an index of the
//! snapshot chunks, the call records and every memory delta page, so opening takes milliseconds.
//! [`Capture::memory_at`] gives a [`GuestMemory`] view of guest memory as of a call: snapshot plus
//! the deltas up to that call, decompressed lazily into bounded LRU caches. Captures are never
//! decompressed as a whole.
//!
//! The format is KytyPS5's (GPL-2.0); see NOTICE.
//!
//! `unsafe` is used only to memory-map the capture files (`map_file`).

#![deny(unsafe_code)]

mod calls;
pub mod format;
mod index;
mod lru;
mod memory;
pub mod synth;

pub use calls::{Args, Call, CallRecord, ShaderMapping};
pub use format::{
    CallKind, Header, PhysicalBlock, RangeInfo, RangeType, VideoOutKind, Wait, WaitKind,
};
pub use memory::{AliasIndex, GuestMemory, MemError, PHYS_TAG};

use index::Index;
use lru::Lru;
use memmap2::Mmap;
use memory::RangeMap;
use std::fmt;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

#[derive(Debug)]
pub enum Error {
    Io(PathBuf, std::io::Error),
    Format(String),
    Zstd(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(p, e) => write!(f, "{}: {e}", p.display()),
            Self::Format(s) => write!(f, "bad capture: {s}"),
            Self::Zstd(s) => write!(f, "zstd: {s}"),
        }
    }
}

impl std::error::Error for Error {}

/// The default index cache directory: `$PSVI_CACHE_DIR`, else `target/psvi-cache` of this
/// workspace (ignored by git; never the capture directory).
pub fn default_cache_dir() -> PathBuf {
    if let Some(dir) = std::env::var_os("PSVI_CACHE_DIR") {
        return PathBuf::from(dir);
    }
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/psvi-cache")
}

#[derive(Clone, Debug)]
pub struct OpenOptions {
    /// Where the index is cached; `None` disables caching.
    pub cache_dir: Option<PathBuf>,
    /// Ignore an existing cached index (it is rebuilt and rewritten).
    pub rebuild_index: bool,
    /// Byte budget of decompressed snapshot chunks kept (1 MiB each).
    pub chunk_cache_bytes: usize,
    /// Byte budget of decompressed memory-record blobs kept.
    pub blob_cache_bytes: usize,
    /// Threads used to build the index.
    pub threads: usize,
}

impl OpenOptions {
    /// Budget value that [`Capture::open_with`] replaces by [`lean_cache_bytes`] of the
    /// capture's snapshot file (2:3 split between snapshot chunks and memory-record blobs).
    pub const AUTO: usize = usize::MAX;

    /// Decompression caches for whole-frame tools that hold much other data (the offline
    /// replays): `PSVI_CAPTURE_CACHE_MIB` in total (2:3 snapshot chunks : memory-record blobs),
    /// else sized from the capture at open ([`Self::AUTO`], [`lean_cache_bytes`]).
    #[must_use]
    pub fn lean() -> Self {
        let (chunk_cache_bytes, blob_cache_bytes) = match std::env::var("PSVI_CAPTURE_CACHE_MIB")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
        {
            Some(mib) => split_cache(mib << 20),
            None => (Self::AUTO, Self::AUTO),
        };
        Self {
            chunk_cache_bytes,
            blob_cache_bytes,
            ..Self::default()
        }
    }
}

/// The lean caches' floor: the fixed total used before (enough for the reference captures,
/// whose snapshot files are ~2 GiB).
pub const LEAN_CACHE_MIN: usize = 320 << 20;
/// The lean caches' ceiling: never more than this, nor more than a quarter of the memory
/// available at open (the floor still applies).
pub const LEAN_CACHE_MAX: usize = 4 << 30;

/// The lean caches' total for a capture whose `snapshot.bin` has `snapshot_file_bytes`:
/// an eighth of it, at least [`LEAN_CACHE_MIN`], at most [`LEAN_CACHE_MAX`] and a quarter of
/// `mem_available` (bytes, when known). The decompressed working set of a frame grows with the
/// snapshot: a 320 MiB total re-decompressed the same chunks for 20+ minutes on an 11.6 GiB
/// snapshot that needed ~1.3 GiB (an eighth: 1.45 GiB), while ~2 GiB snapshots stay at the floor.
pub fn lean_cache_bytes(snapshot_file_bytes: u64, mem_available: Option<u64>) -> usize {
    let want = usize::try_from(snapshot_file_bytes / 8).unwrap_or(usize::MAX);
    let ceiling = mem_available
        .map_or(LEAN_CACHE_MAX, |m| {
            LEAN_CACHE_MAX.min(usize::try_from(m / 4).unwrap_or(usize::MAX))
        })
        .max(LEAN_CACHE_MIN);
    want.clamp(LEAN_CACHE_MIN, ceiling)
}

fn split_cache(total: usize) -> (usize, usize) {
    (total / 5 * 2, total / 5 * 3)
}

/// The memory-record (blob) cache sized from `calls.bin`: twice the file, at least `floor`,
/// at most a quarter of `mem_available` and [`LEAN_CACHE_MAX`]. The snapshot FILE is compressed
/// and says little about the working set (a 2.19 GB file held an 11.6 GiB snapshot); what
/// thrashed there was this cache: 192 MiB against a 369 MB `calls.bin`, fine at 768 MiB. The
/// reference captures (`calls.bin` ~110 MB) get ~220 MiB.
pub fn lean_blob_cache_bytes(
    calls_file_bytes: u64,
    floor: usize,
    mem_available: Option<u64>,
) -> usize {
    let want = usize::try_from(calls_file_bytes.saturating_mul(2)).unwrap_or(usize::MAX);
    let ceiling = mem_available
        .map_or(LEAN_CACHE_MAX, |m| {
            LEAN_CACHE_MAX.min(usize::try_from(m / 4).unwrap_or(usize::MAX))
        })
        .max(floor);
    want.clamp(floor, ceiling)
}

/// `MemAvailable` from /proc/meminfo (Linux), in bytes.
fn mem_available() -> Option<u64> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    let line = text.lines().find(|l| l.starts_with("MemAvailable:"))?;
    let kib: u64 = line.split_whitespace().nth(1)?.parse().ok()?;
    Some(kib * 1024)
}

impl Default for OpenOptions {
    fn default() -> Self {
        Self {
            cache_dir: Some(default_cache_dir()),
            rebuild_index: false,
            chunk_cache_bytes: 512 << 20,
            blob_cache_bytes: 768 << 20,
            threads: std::thread::available_parallelism()
                .map_or(4, |n| n.get())
                .min(8),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IndexSource {
    /// Loaded from the cache directory.
    Cache,
    /// Built by scanning the capture (and written to the cache if one is configured).
    Built,
}

/// How the open went (for reporting).
#[derive(Clone, Debug)]
pub struct OpenReport {
    pub source: IndexSource,
    pub index_path: Option<PathBuf>,
    /// Why the cache could not be written, if it could not.
    pub cache_error: Option<String>,
    pub total: Duration,
    pub index_time: Duration,
}

/// A frame of the capture: from one suspend point (inclusive) to the next one or the end.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Frame {
    pub index: u32,
    /// Call index of the frame's first record.
    pub first_call: u32,
    /// Call index one past its last record.
    pub end_call: u32,
}

/// How frames are delimited.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrameBoundary {
    /// By `SuspendPoint` records (the guest's frame end).
    SuspendPoint,
    /// By `FrameEnd` (flip) markers, for titles without suspend points.
    FrameEnd,
}

/// Cache counters.
#[derive(Clone, Copy, Debug, Default)]
pub struct CacheStats {
    pub chunk_hits: u64,
    pub chunk_misses: u64,
    pub chunk_resident: usize,
    pub blob_hits: u64,
    pub blob_misses: u64,
    pub blob_resident: usize,
    /// Misses on blocks that had been evicted before (re-decompressions).
    pub chunk_reloads: u64,
    pub blob_reloads: u64,
}

/// An open frame capture. `Sync`: share it by reference between threads.
pub struct Capture {
    dir: PathBuf,
    header: Header,
    pub(crate) ranges: RangeMap,
    physical: Vec<PhysicalBlock>,
    snapshot: Mmap,
    calls_map: Mmap,
    pub(crate) index: Index,
    frames: Vec<Frame>,
    boundary: FrameBoundary,
    chunk_cache: Lru,
    blob_cache: Lru,
    report: OpenReport,
    /// Snapshot bytes the recording missed, restored from `snapshot-restore.bin` in the capture
    /// directory ([`RESTORE_FILE`]): (guest address, bytes), sorted, not overlapping.
    restored: Vec<(u64, Vec<u8>)>,
}

/// Optional file in a capture directory: snapshot bytes the recorder stored wrong (for example
/// registered shader code it recorded as zero pages), restored from another source. Records:
/// guest address (u64 LE), length (u32 LE), bytes; after the 8-byte magic [`RESTORE_MAGIC`].
/// They replace the snapshot (baseline) bytes only; memory records of the capture still win.
pub const RESTORE_FILE: &str = "snapshot-restore.bin";
pub const RESTORE_MAGIC: &[u8; 8] = b"PSVIRST1";

fn read_restore(path: &Path) -> Result<Vec<(u64, Vec<u8>)>, Error> {
    let bytes = match std::fs::read(path) {
        Ok(b) => b,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(Error::Io(path.to_path_buf(), e)),
    };
    let bad = |why: &str| Error::Format(format!("{}: {why}", path.display()));
    if bytes.get(..8) != Some(&RESTORE_MAGIC[..]) {
        return Err(bad("no PSVIRST1 magic"));
    }
    let mut out: Vec<(u64, Vec<u8>)> = Vec::new();
    let mut p = 8usize;
    while p < bytes.len() {
        let head = bytes.get(p..p + 12).ok_or_else(|| bad("truncated record"))?;
        let addr = u64::from_le_bytes(head[..8].try_into().unwrap());
        let len = u32::from_le_bytes(head[8..].try_into().unwrap()) as usize;
        let data = bytes.get(p + 12..p + 12 + len).ok_or_else(|| bad("truncated bytes"))?;
        out.push((addr, data.to_vec()));
        p += 12 + len;
    }
    out.sort_by_key(|r| r.0);
    if out.windows(2).any(|w| w[0].0 + w[0].1.len() as u64 > w[1].0) {
        return Err(bad("overlapping records"));
    }
    Ok(out)
}

#[allow(unsafe_code)]
fn map_file(path: &Path) -> Result<Mmap, Error> {
    let file = File::open(path).map_err(|e| Error::Io(path.to_path_buf(), e))?;
    // SAFETY: the capture files are treated as immutable inputs; nothing in this process writes
    // them, and a capture directory is never modified after the capture finished. If another
    // process truncated or rewrote a file while mapped, reads could see changed bytes or fault;
    // all parsing is bounds-checked, so changed bytes cannot cause out-of-bounds access.
    unsafe { Mmap::map(&file) }.map_err(|e| Error::Io(path.to_path_buf(), e))
}

fn read_file(path: &Path) -> Result<Vec<u8>, Error> {
    std::fs::read(path).map_err(|e| Error::Io(path.to_path_buf(), e))
}

impl Capture {
    pub fn open(dir: impl AsRef<Path>) -> Result<Self, Error> {
        Self::open_with(dir, &OpenOptions::default())
    }

    pub fn open_with(dir: impl AsRef<Path>, options: &OpenOptions) -> Result<Self, Error> {
        let started = Instant::now();
        let dir = dir.as_ref().to_path_buf();
        let header_text = String::from_utf8(read_file(&dir.join("header.json"))?)
            .map_err(|_| Error::Format("header.json is not UTF-8".into()))?;
        let header = Header::parse(&header_text)?;
        let (range_list, physical) = format::parse_ranges(&read_file(&dir.join("ranges.bin"))?)?;
        let ranges = RangeMap::new(&range_list);
        let snapshot = map_file(&dir.join("snapshot.bin"))?;
        let calls_map = map_file(&dir.join("calls.bin"))?;

        let index_started = Instant::now();
        let fingerprint = index::fingerprint(&dir)?;
        let index_path = options
            .cache_dir
            .as_ref()
            .map(|d| index::cache_path(d, fingerprint));
        let cached = match (&index_path, options.rebuild_index) {
            (Some(p), false) => std::fs::read(p)
                .ok()
                .and_then(|b| Index::deserialize(&b, fingerprint))
                .filter(|i| {
                    // Cheap consistency checks against the mapped files.
                    i.calls
                        .last()
                        .is_none_or(|c| (c.offset as usize) < calls_map.len())
                        && i.chunks.last().is_none_or(|c| {
                            c.data_offset as usize + c.packed as usize <= snapshot.len()
                        })
                }),
            _ => None,
        };
        let (index, source, cache_error) = match cached {
            Some(i) => (i, IndexSource::Cache, None),
            None => {
                let mut idx = Index {
                    chunks: index::scan_snapshot(&snapshot)?,
                    calls: index::scan_calls(&calls_map)?,
                    ..Default::default()
                };
                let (deltas, bytes) =
                    index::build_deltas(&calls_map, &idx.calls, &ranges, options.threads)?;
                idx.aliased_delta_pages = {
                    let mut n = 0u64;
                    let mut last = None;
                    for d in &deltas {
                        if last != Some(d.key) {
                            last = Some(d.key);
                            if ranges.mappings(d.key) > 1 {
                                n += 1;
                            }
                        }
                    }
                    n
                };
                idx.deltas = deltas;
                idx.delta_bytes = bytes;
                let err = index_path
                    .as_ref()
                    .and_then(|p| index::store(p, &idx.serialize(fingerprint)).err())
                    .map(|e| e.to_string());
                (idx, IndexSource::Built, err)
            }
        };
        let index_time = index_started.elapsed();

        let kinds: Vec<CallKind> = index
            .calls
            .iter()
            .map(|c| CallKind::from_raw(c.kind))
            .collect();
        let (frames, boundary) = compute_frames(&kinds);
        let (chunk_budget, blob_budget) = {
            let auto = || {
                let avail = mem_available();
                let (chunk, blob) = split_cache(lean_cache_bytes(snapshot.len() as u64, avail));
                (
                    chunk,
                    lean_blob_cache_bytes(calls_map.len() as u64, blob, avail),
                )
            };
            match (options.chunk_cache_bytes, options.blob_cache_bytes) {
                (OpenOptions::AUTO, OpenOptions::AUTO) => auto(),
                (OpenOptions::AUTO, b) => (auto().0, b),
                (c, OpenOptions::AUTO) => (c, auto().1),
                (c, b) => (c, b),
            }
        };
        let restored = read_restore(&dir.join(RESTORE_FILE))?;
        if !restored.is_empty() {
            eprintln!(
                "capture {}: {RESTORE_FILE} restores {} snapshot bytes in {} ranges",
                dir.display(),
                restored.iter().map(|r| r.1.len()).sum::<usize>(),
                restored.len()
            );
        }
        let report = OpenReport {
            source,
            index_path,
            cache_error,
            total: started.elapsed(),
            index_time,
        };
        Ok(Self {
            dir,
            header,
            ranges,
            physical,
            snapshot,
            calls_map,
            index,
            frames,
            boundary,
            chunk_cache: Lru::named("snapshot chunk", chunk_budget),
            blob_cache: Lru::named("memory record", blob_budget),
            report,
            restored,
        })
    }

    /// Bytes restored over the snapshot by [`RESTORE_FILE`].
    pub fn restored_bytes(&self) -> u64 {
        self.restored.iter().map(|r| r.1.len() as u64).sum()
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    pub fn header(&self) -> &Header {
        &self.header
    }

    pub fn open_report(&self) -> &OpenReport {
        &self.report
    }

    /// Committed guest ranges at capture start, sorted by address.
    pub fn ranges(&self) -> &[RangeInfo] {
        &self.ranges.sorted
    }

    /// The range holding `addr`.
    pub fn range_of(&self, addr: u64) -> Option<&RangeInfo> {
        self.ranges.find(addr)
    }

    /// The key that identifies the page at `page_addr` (page-aligned) across aliases: pages of
    /// physical (direct-memory) ranges are keyed by [`PHYS_TAG`] | physical offset, so writes
    /// through one mapping are seen through every alias; other pages by their guest address.
    /// Memory deltas are indexed by this key.
    pub fn page_key(&self, page_addr: u64) -> u64 {
        self.ranges.page_key(page_addr)
    }

    /// The inverse of [`Self::page_key`]: an index from physical keys to every guest page that
    /// maps them.
    pub fn alias_index(&self) -> AliasIndex {
        AliasIndex::new(&self.ranges.sorted)
    }

    pub fn physical_blocks(&self) -> &[PhysicalBlock] {
        &self.physical
    }

    pub fn snapshot_file_bytes(&self) -> u64 {
        self.snapshot.len() as u64
    }

    pub fn calls_file_bytes(&self) -> u64 {
        self.calls_map.len() as u64
    }

    /// Number of snapshot chunks, and how many of them are all zero (not stored).
    pub fn snapshot_chunks(&self) -> (usize, usize) {
        let zero = self.index.chunks.iter().filter(|c| c.packed == 0).count();
        (self.index.chunks.len(), zero)
    }

    /// Guest bytes covered by snapshot chunks.
    pub fn snapshot_guest_bytes(&self) -> u64 {
        self.index.chunks.iter().map(|c| u64::from(c.raw)).sum()
    }

    /// Delta pieces (one per guest page per memory record), bytes they write, and distinct
    /// physical pages written that more than one guest range maps.
    pub fn delta_stats(&self) -> (usize, u64, u64) {
        (
            self.index.deltas.len(),
            self.index.delta_bytes,
            self.index.aliased_delta_pages,
        )
    }

    pub fn num_calls(&self) -> u32 {
        self.index.calls.len() as u32
    }

    /// The kind of call `index` without parsing the record.
    pub fn call_kind(&self, index: u32) -> Option<CallKind> {
        self.index
            .calls
            .get(index as usize)
            .map(|c| CallKind::from_raw(c.kind))
    }

    pub fn call(&self, index: u32) -> Result<CallRecord<'_>, Error> {
        let entry = self
            .index
            .calls
            .get(index as usize)
            .ok_or_else(|| Error::Format(format!("no call {index}")))?;
        CallRecord::parse(index, &self.calls_map[entry.offset as usize..])
    }

    /// All call records in order.
    pub fn calls(&self) -> impl Iterator<Item = Result<CallRecord<'_>, Error>> + '_ {
        (0..self.num_calls()).map(move |i| self.call(i))
    }

    pub fn frames(&self) -> &[Frame] {
        &self.frames
    }

    pub fn frame_boundary(&self) -> FrameBoundary {
        self.boundary
    }

    /// Guest memory as of call `index` (all memory records with index <= `index` applied).
    pub fn memory_at(&self, index: u32) -> GuestMemory<'_> {
        GuestMemory {
            cap: self,
            upto: Some(index),
        }
    }

    /// Guest memory at the capture start (snapshot only).
    pub fn snapshot_memory(&self) -> GuestMemory<'_> {
        GuestMemory {
            cap: self,
            upto: None,
        }
    }

    pub fn cache_stats(&self) -> CacheStats {
        CacheStats {
            chunk_hits: self.chunk_cache.hits.load(Ordering::Relaxed),
            chunk_misses: self.chunk_cache.misses.load(Ordering::Relaxed),
            chunk_resident: self.chunk_cache.resident_bytes(),
            blob_hits: self.blob_cache.hits.load(Ordering::Relaxed),
            blob_misses: self.blob_cache.misses.load(Ordering::Relaxed),
            blob_resident: self.blob_cache.resident_bytes(),
            chunk_reloads: self.chunk_cache.reloads.load(Ordering::Relaxed),
            blob_reloads: self.blob_cache.reloads.load(Ordering::Relaxed),
        }
    }

    /// The decompressed blob of memory record `call` (cached).
    pub(crate) fn memory_blob(&self, call: u32) -> Result<Arc<[u8]>, Error> {
        self.blob_cache.get_or_load(call, || {
            let entry = self.index.calls[call as usize];
            let (packed, raw) = index::record_blob(&self.calls_map, entry.offset)?;
            index::decompress(packed, raw as usize)
        })
    }

    /// Snapshot bytes at `addr` (baseline only).
    pub(crate) fn read_snapshot(&self, addr: u64, dst: &mut [u8]) -> Result<(), MemError> {
        let chunks = &self.index.chunks;
        let mut done = 0usize;
        while done < dst.len() {
            let a = addr + done as u64;
            let i = chunks.partition_point(|c| c.addr <= a);
            let c = i
                .checked_sub(1)
                .map(|i| (i, chunks[i]))
                .filter(|(_, c)| a < c.addr + u64::from(c.raw));
            let Some((ci, c)) = c else {
                return Err(MemError::Unmapped { addr: a });
            };
            let off = (a - c.addr) as usize;
            let n = (c.raw as usize - off).min(dst.len() - done);
            if c.packed == 0 {
                dst[done..done + n].fill(0);
            } else {
                let data = self.chunk_cache.get_or_load(ci as u32, || {
                    let s = c.data_offset as usize;
                    index::decompress(&self.snapshot[s..s + c.packed as usize], c.raw as usize)
                })?;
                dst[done..done + n].copy_from_slice(&data[off..off + n]);
            }
            done += n;
        }
        // Restored bytes (RESTORE_FILE) over [addr, addr + len).
        if !self.restored.is_empty() {
            let end = addr + dst.len() as u64;
            let first = self.restored.partition_point(|r| r.0 + r.1.len() as u64 <= addr);
            for (ra, rb) in &self.restored[first..] {
                if *ra >= end {
                    break;
                }
                let s = (*ra).max(addr);
                let e = (ra + rb.len() as u64).min(end);
                if s < e {
                    dst[(s - addr) as usize..(e - addr) as usize]
                        .copy_from_slice(&rb[(s - ra) as usize..(e - ra) as usize]);
                }
            }
        }
        Ok(())
    }
}

fn compute_frames(kinds: &[CallKind]) -> (Vec<Frame>, FrameBoundary) {
    let points: Vec<u32> = kinds
        .iter()
        .enumerate()
        .filter(|(_, k)| **k == CallKind::SuspendPoint)
        .map(|(i, _)| i as u32)
        .collect();
    let end = kinds
        .iter()
        .rposition(|k| *k == CallKind::End)
        .map_or(kinds.len() as u32, |i| i as u32);
    if !points.is_empty() {
        let frames = points
            .iter()
            .enumerate()
            .map(|(n, &first)| Frame {
                index: n as u32,
                first_call: first,
                end_call: points.get(n + 1).copied().unwrap_or(end),
            })
            .collect();
        return (frames, FrameBoundary::SuspendPoint);
    }
    // No suspend points: frames end at flips, starting after the Start record.
    let start = kinds
        .iter()
        .position(|k| *k == CallKind::Start)
        .map_or(0, |i| i as u32 + 1);
    let mut frames = Vec::new();
    let mut first = start;
    for (i, k) in kinds.iter().enumerate() {
        if *k == CallKind::FrameEnd && i as u32 >= start {
            frames.push(Frame {
                index: frames.len() as u32,
                first_call: first,
                end_call: i as u32 + 1,
            });
            first = i as u32 + 1;
        }
    }
    if first < end {
        frames.push(Frame {
            index: frames.len() as u32,
            first_call: first,
            end_call: end,
        });
    }
    (frames, FrameBoundary::FrameEnd)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lean_cache_sized_from_snapshot() {
        const GIB: u64 = 1 << 30;
        const MIB: usize = 1 << 20;
        // The reference captures (~2 GiB snapshot files): unchanged 320 MiB.
        assert_eq!(lean_cache_bytes(2 * GIB, Some(16 * GIB)), LEAN_CACHE_MIN);
        // The tester's 11.6 GiB snapshot: an eighth, above the 1280 MiB that ran in 26-30 s.
        let big = lean_cache_bytes(116 * GIB / 10, Some(16 * GIB));
        assert!((1280 * MIB..1500 * MIB).contains(&big), "{big}");
        // Ceilings: 4 GiB, a quarter of the available memory, never below the floor.
        assert_eq!(lean_cache_bytes(100 * GIB, Some(64 * GIB)), LEAN_CACHE_MAX);
        assert_eq!(lean_cache_bytes(100 * GIB, Some(4 * GIB)), GIB as usize);
        assert_eq!(lean_cache_bytes(100 * GIB, Some(GIB)), LEAN_CACHE_MIN);
        assert_eq!(lean_cache_bytes(100 * GIB, None), LEAN_CACHE_MAX);
        let (c, b) = split_cache(320 * MIB);
        assert_eq!((c, b), (128 * MIB, 192 * MIB));
        // The memory-record cache follows calls.bin: the tester's 369 MB file gets ~704 MiB
        // (ran in ~30 s at 768), the reference captures' ~110 MB about 210 MiB.
        let blob = lean_blob_cache_bytes(369_000_000, b, Some(16 * GIB));
        assert!((690 * MIB..780 * MIB).contains(&blob), "{blob}");
        let ours = lean_blob_cache_bytes(110_780_754, b, Some(16 * GIB));
        assert!((200 * MIB..230 * MIB).contains(&ours), "{ours}");
        assert_eq!(lean_blob_cache_bytes(1_000_000, b, Some(16 * GIB)), b);
        assert_eq!(lean_blob_cache_bytes(u64::MAX, b, Some(GIB)), 256 * MIB);
    }

    #[test]
    fn restore_file_parsing() {
        let dir = std::env::temp_dir().join(format!("psvi-restore-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join(RESTORE_FILE);
        let _ = std::fs::remove_file(&path);
        assert!(read_restore(&path).unwrap().is_empty(), "a missing file restores nothing");
        let record = |a: u64, b: &[u8]| {
            let mut v = a.to_le_bytes().to_vec();
            v.extend_from_slice(&(b.len() as u32).to_le_bytes());
            v.extend_from_slice(b);
            v
        };
        let mut f = RESTORE_MAGIC.to_vec();
        f.extend(record(0x2000, &[3, 4]));
        f.extend(record(0x1000, &[1, 2]));
        std::fs::write(&path, &f).unwrap();
        assert_eq!(
            read_restore(&path).unwrap(),
            vec![(0x1000, vec![1, 2]), (0x2000, vec![3, 4])],
            "records come back sorted"
        );
        f.extend(record(0x1001, &[9]));
        std::fs::write(&path, &f).unwrap();
        assert!(read_restore(&path).is_err(), "overlapping records are refused");
        std::fs::write(&path, b"PSVIRST1\x00\x10").unwrap();
        assert!(read_restore(&path).is_err(), "a truncated record is refused");
        std::fs::write(&path, b"NOTMAGIC").unwrap();
        assert!(read_restore(&path).is_err(), "a file without the magic is refused");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn capture_is_send_sync() {
        fn check<T: Send + Sync>() {}
        check::<Capture>();
        check::<GuestMemory<'static>>();
    }

    #[test]
    fn frames_by_suspend_points_and_flips() {
        use CallKind::*;
        let k = [
            Shader,
            Start,
            Memory,
            SuspendPoint,
            Submit,
            Memory,
            SuspendPoint,
            FrameEnd,
            End,
        ];
        let (f, b) = compute_frames(&k);
        assert_eq!(b, FrameBoundary::SuspendPoint);
        assert_eq!(
            f,
            vec![
                Frame {
                    index: 0,
                    first_call: 3,
                    end_call: 6
                },
                Frame {
                    index: 1,
                    first_call: 6,
                    end_call: 8
                },
            ]
        );
        let k = [Start, Submit, FrameEnd, Submit, End];
        let (f, b) = compute_frames(&k);
        assert_eq!(b, FrameBoundary::FrameEnd);
        assert_eq!(
            f,
            vec![
                Frame {
                    index: 0,
                    first_call: 1,
                    end_call: 3
                },
                Frame {
                    index: 1,
                    first_call: 3,
                    end_call: 4
                },
            ]
        );
    }
}
