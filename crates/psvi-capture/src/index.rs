//! The capture index: snapshot chunk offsets, call record offsets and a page-level index of every
//! memory delta. Built once by scanning the files, then cached as a small binary file so later
//! opens only read that file.

use crate::Error;
use crate::format::{
    self, CALL_HEADER_SIZE, CHUNK_HEADER_SIZE, CallHeader, CallKind, PAGE_BYTES, u32_at, u64_at,
};
use crate::memory::RangeMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::UNIX_EPOCH;

/// Bump when the layout or semantics of the cached index change.
const INDEX_VERSION: u32 = 3;
const INDEX_MAGIC: &[u8; 8] = b"PSVIIDX\0";

/// One snapshot chunk: guest address, raw size, packed size (0 = all zero) and the file offset of
/// its packed bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ChunkEntry {
    pub addr: u64,
    pub raw: u32,
    pub packed: u32,
    pub data_offset: u64,
}

/// One call record: file offset of its header and its kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CallEntry {
    pub offset: u64,
    pub kind: u32,
}

/// A piece of one guest page written by one memory record: `len` bytes from in-page offset
/// `start`, found at `blob_off` of the decompressed blob of call `call`. `key` identifies the
/// page: its guest address, or for direct/pooled memory its physical address tagged with
/// [`crate::memory::PHYS_TAG`], so writes through one mapping are seen through every alias.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DeltaPage {
    pub key: u64,
    pub call: u32,
    pub blob_off: u32,
    pub start: u16,
    pub len: u16,
}

#[derive(Debug, Default)]
pub(crate) struct Index {
    pub chunks: Vec<ChunkEntry>,
    pub calls: Vec<CallEntry>,
    /// Sorted by (key, call, blob_off).
    pub deltas: Vec<DeltaPage>,
    /// Bytes of guest memory written by all memory records.
    pub delta_bytes: u64,
    /// Delta pieces whose page key is physical and aliased by more than one guest range.
    pub aliased_delta_pages: u64,
}

/// Scans `snapshot.bin`.
pub(crate) fn scan_snapshot(snapshot: &[u8]) -> Result<Vec<ChunkEntry>, Error> {
    let mut chunks = Vec::with_capacity(snapshot.len() / (64 << 10) + 16);
    let mut at = 0usize;
    while at < snapshot.len() {
        if at + CHUNK_HEADER_SIZE > snapshot.len() {
            return Err(Error::Format(format!(
                "snapshot.bin: truncated chunk header at {at}"
            )));
        }
        let addr = u64_at(snapshot, at);
        let raw = u32_at(snapshot, at + 8);
        let packed = u32_at(snapshot, at + 12);
        let data_offset = at + CHUNK_HEADER_SIZE;
        if data_offset + packed as usize > snapshot.len() {
            return Err(Error::Format(format!(
                "snapshot.bin: truncated chunk data at {at}"
            )));
        }
        chunks.push(ChunkEntry {
            addr,
            raw,
            packed,
            data_offset: data_offset as u64,
        });
        at = data_offset + packed as usize;
    }
    chunks.sort_by_key(|c| c.addr);
    for w in chunks.windows(2) {
        if w[0].addr + u64::from(w[0].raw) > w[1].addr {
            return Err(Error::Format(format!(
                "snapshot.bin: overlapping chunks at {:#x} and {:#x}",
                w[0].addr, w[1].addr
            )));
        }
    }
    Ok(chunks)
}

/// Scans `calls.bin`.
pub(crate) fn scan_calls(calls: &[u8]) -> Result<Vec<CallEntry>, Error> {
    let mut out = Vec::with_capacity(calls.len() / 1024 + 64);
    let mut at = 0usize;
    while at < calls.len() {
        let header = CallHeader::parse(&calls[at..])?;
        let size = header
            .record_size()
            .ok_or_else(|| Error::Format(format!("calls.bin: record size overflow at {at}")))?;
        if at as u64 + size > calls.len() as u64 {
            return Err(Error::Format(format!(
                "calls.bin: truncated record at {at}"
            )));
        }
        out.push(CallEntry {
            offset: at as u64,
            kind: header.kind.raw(),
        });
        at += size as usize;
    }
    if out.len() > u32::MAX as usize {
        return Err(Error::Format("calls.bin: too many records".into()));
    }
    Ok(out)
}

/// The packed blob of the record at `offset`, with its raw size.
pub(crate) fn record_blob(calls: &[u8], offset: u64) -> Result<(&[u8], u64), Error> {
    let bad = || Error::Format(format!("call record at {offset:#x}: blob out of bounds"));
    let at = usize::try_from(offset).map_err(|_| bad())?;
    let header = CallHeader::parse(calls.get(at..).ok_or_else(bad)?)?;
    if header.blob_raw == 0 {
        return Ok((&[], 0));
    }
    let start = (header.arg_count as usize)
        .checked_mul(8)
        .and_then(|a| a.checked_add((header.wait_count as usize).checked_mul(format::WAIT_SIZE)?))
        .and_then(|a| a.checked_add(at + CALL_HEADER_SIZE))
        .ok_or_else(bad)?;
    let end = usize::try_from(header.blob_packed)
        .ok()
        .and_then(|n| start.checked_add(n))
        .ok_or_else(bad)?;
    Ok((calls.get(start..end).ok_or_else(bad)?, header.blob_raw))
}

/// Largest decompressed size accepted from a file header (an allocation bound: capture files
/// are untrusted input).
pub const MAX_BLOB_RAW: usize = 2 << 30;
/// Largest size accepted when the zstd frame does not declare its content size.
pub const MAX_UNDECLARED_RAW: usize = 256 << 20;

/// Checks a header-supplied decompressed size against the frame before allocating for it.
pub(crate) fn check_raw_size(packed: &[u8], raw: usize) -> Result<(), Error> {
    if raw > MAX_BLOB_RAW {
        return Err(Error::Zstd(format!(
            "blob claims {raw} bytes, above the {MAX_BLOB_RAW}-byte bound"
        )));
    }
    match zstd::zstd_safe::get_frame_content_size(packed) {
        Ok(Some(n)) if n as usize == raw => Ok(()),
        // Several frames, or a frame without a declared size: bounded more tightly.
        Ok(_) if raw <= MAX_UNDECLARED_RAW => Ok(()),
        Ok(Some(n)) => Err(Error::Zstd(format!(
            "blob claims {raw} bytes, its frame declares {n}"
        ))),
        Ok(None) => Err(Error::Zstd(format!(
            "blob claims {raw} bytes without a declared frame size"
        ))),
        Err(_) => Err(Error::Zstd("corrupt zstd frame header".into())),
    }
}

/// Decompresses one blob of `raw` bytes. A context per call (no thread-local cache: no state
/// outside explicit values); the context costs microseconds against chunk-sized work.
pub(crate) fn decompress(packed: &[u8], raw: usize) -> Result<Vec<u8>, Error> {
    check_raw_size(packed, raw)?;
    let out = zstd::bulk::Decompressor::new()
        .and_then(|mut d| d.decompress(packed, raw))
        .map_err(|e| Error::Zstd(e.to_string()))?;
    if out.len() != raw {
        return Err(Error::Zstd(format!(
            "decompressed {} bytes, expected {raw}",
            out.len()
        )));
    }
    Ok(out)
}

/// Builds the delta page index: decompresses every memory record (in parallel) and splits its
/// pages into per-guest-page pieces.
pub(crate) fn build_deltas(
    calls_map: &[u8],
    calls: &[CallEntry],
    ranges: &RangeMap,
    threads: usize,
) -> Result<(Vec<DeltaPage>, u64), Error> {
    let memory: Vec<u32> = calls
        .iter()
        .enumerate()
        .filter(|(_, c)| c.kind == CallKind::Memory.raw())
        .map(|(i, _)| i as u32)
        .collect();
    let next = AtomicUsize::new(0);
    let results: Mutex<Vec<(Vec<DeltaPage>, u64)>> = Mutex::new(Vec::new());
    let first_error: Mutex<Option<Error>> = Mutex::new(None);
    std::thread::scope(|scope| {
        for _ in 0..threads.max(1) {
            scope.spawn(|| {
                let mut local = Vec::new();
                let mut bytes = 0u64;
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= memory.len() {
                        break;
                    }
                    let call = memory[i];
                    let res = (|| -> Result<(), Error> {
                        let (packed, raw) = record_blob(calls_map, calls[call as usize].offset)?;
                        if raw == 0 {
                            return Ok(());
                        }
                        if raw > u64::from(u32::MAX) {
                            return Err(Error::Format("memory record blob over 4 GiB".into()));
                        }
                        let blob = decompress(packed, raw as usize)?;
                        let base = blob.as_ptr() as usize;
                        for page in format::iter_pages(&blob) {
                            let page = page?;
                            bytes += page.data.len() as u64;
                            let mut addr = page.address;
                            let mut off = page.data.as_ptr() as usize - base;
                            let mut left = page.data.len() as u64;
                            while left > 0 {
                                let page_addr = addr & !(PAGE_BYTES - 1);
                                let start = addr - page_addr;
                                let n = left.min(PAGE_BYTES - start);
                                local.push(DeltaPage {
                                    key: ranges.page_key(page_addr),
                                    call,
                                    blob_off: off as u32,
                                    start: start as u16,
                                    len: n as u16,
                                });
                                addr += n;
                                off += n as usize;
                                left -= n;
                            }
                        }
                        Ok(())
                    })();
                    if let Err(e) = res {
                        first_error.lock().unwrap().get_or_insert(e);
                        break;
                    }
                }
                results.lock().unwrap().push((local, bytes));
            });
        }
    });
    if let Some(e) = first_error.into_inner().unwrap() {
        return Err(e);
    }
    let mut all = Vec::new();
    let mut bytes = 0;
    for (v, b) in results.into_inner().unwrap() {
        all.extend(v);
        bytes += b;
    }
    all.sort_unstable_by_key(|d| (d.key, d.call, d.blob_off));
    Ok((all, bytes))
}

/// Identifies the capture files' current state: the cached index is valid only for it.
pub(crate) fn fingerprint(dir: &Path) -> Result<u64, Error> {
    let mut h = xxhash_rust::xxh3::Xxh3::new();
    h.update(&INDEX_VERSION.to_le_bytes());
    let canonical = dir
        .canonicalize()
        .map_err(|e| Error::Io(dir.to_path_buf(), e))?;
    h.update(canonical.to_string_lossy().as_bytes());
    for name in ["ranges.bin", "snapshot.bin", "calls.bin"] {
        let path = dir.join(name);
        let meta = std::fs::metadata(&path).map_err(|e| Error::Io(path.clone(), e))?;
        h.update(&meta.len().to_le_bytes());
        let mtime = meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        h.update(&mtime.to_le_bytes());
    }
    Ok(h.digest())
}

pub(crate) fn cache_path(cache_dir: &Path, fingerprint: u64) -> PathBuf {
    cache_dir.join(format!("{fingerprint:016x}.idx"))
}

struct Writer(Vec<u8>);

impl Writer {
    fn u16(&mut self, v: u16) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn u32(&mut self, v: u32) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn u64(&mut self, v: u64) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
}

struct Reader<'a> {
    b: &'a [u8],
    at: usize,
}

impl Reader<'_> {
    fn take(&mut self, n: usize) -> Option<&[u8]> {
        let s = self.b.get(self.at..self.at.checked_add(n)?)?;
        self.at += n;
        Some(s)
    }
    fn u16(&mut self) -> Option<u16> {
        Some(u16::from_le_bytes(self.take(2)?.try_into().ok()?))
    }
    fn u32(&mut self) -> Option<u32> {
        Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
    }
    fn u64(&mut self) -> Option<u64> {
        Some(u64::from_le_bytes(self.take(8)?.try_into().ok()?))
    }
}

impl Index {
    pub(crate) fn serialize(&self, fingerprint: u64) -> Vec<u8> {
        let mut w = Writer(Vec::with_capacity(
            64 + self.chunks.len() * 24 + self.calls.len() * 12 + self.deltas.len() * 20,
        ));
        w.0.extend_from_slice(INDEX_MAGIC);
        w.u32(INDEX_VERSION);
        w.u64(fingerprint);
        w.u64(self.chunks.len() as u64);
        w.u64(self.calls.len() as u64);
        w.u64(self.deltas.len() as u64);
        w.u64(self.delta_bytes);
        w.u64(self.aliased_delta_pages);
        for c in &self.chunks {
            w.u64(c.addr);
            w.u32(c.raw);
            w.u32(c.packed);
            w.u64(c.data_offset);
        }
        for c in &self.calls {
            w.u64(c.offset);
            w.u32(c.kind);
        }
        for d in &self.deltas {
            w.u64(d.key);
            w.u32(d.call);
            w.u32(d.blob_off);
            w.u16(d.start);
            w.u16(d.len);
        }
        let sum = xxhash_rust::xxh3::xxh3_64(&w.0);
        w.u64(sum);
        w.0
    }

    pub(crate) fn deserialize(b: &[u8], fingerprint: u64) -> Option<Self> {
        if b.len() < 8 + 8 {
            return None;
        }
        let (body, sum) = b.split_at(b.len() - 8);
        if xxhash_rust::xxh3::xxh3_64(body) != u64::from_le_bytes(sum.try_into().ok()?) {
            return None;
        }
        let mut r = Reader { b: body, at: 0 };
        if r.take(8)? != INDEX_MAGIC || r.u32()? != INDEX_VERSION || r.u64()? != fingerprint {
            return None;
        }
        let nchunks = r.u64()? as usize;
        let ncalls = r.u64()? as usize;
        let ndeltas = r.u64()? as usize;
        let delta_bytes = r.u64()?;
        let aliased_delta_pages = r.u64()?;
        let need = nchunks
            .checked_mul(24)?
            .checked_add(ncalls.checked_mul(12)?)?
            .checked_add(ndeltas.checked_mul(20)?)?;
        if body.len() - r.at != need {
            return None;
        }
        let mut idx = Index {
            chunks: Vec::with_capacity(nchunks),
            calls: Vec::with_capacity(ncalls),
            deltas: Vec::with_capacity(ndeltas),
            delta_bytes,
            aliased_delta_pages,
        };
        for _ in 0..nchunks {
            idx.chunks.push(ChunkEntry {
                addr: r.u64()?,
                raw: r.u32()?,
                packed: r.u32()?,
                data_offset: r.u64()?,
            });
        }
        for _ in 0..ncalls {
            idx.calls.push(CallEntry {
                offset: r.u64()?,
                kind: r.u32()?,
            });
        }
        for _ in 0..ndeltas {
            idx.deltas.push(DeltaPage {
                key: r.u64()?,
                call: r.u32()?,
                blob_off: r.u32()?,
                start: r.u16()?,
                len: r.u16()?,
            });
        }
        Some(idx)
    }
}

/// Writes the index next to others in `cache_dir` (atomically: temp file + rename).
pub(crate) fn store(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension(format!("tmp{}", std::process::id()));
    {
        let mut f = std::fs::File::create(&tmp)?;
        f.write_all(bytes)?;
        f.sync_all().ok();
    }
    std::fs::rename(&tmp, path)
}

#[cfg(test)]
mod size_bound_tests {
    use super::*;

    #[test]
    fn header_sizes_are_bounded_before_allocation() {
        let raw = vec![7u8; 10_000];
        let packed = zstd::bulk::compress(&raw, 1).unwrap();
        assert_eq!(decompress(&packed, raw.len()).unwrap(), raw);
        // A lying header: refused without allocating.
        assert!(decompress(&packed, usize::MAX / 2).is_err());
        assert!(decompress(&packed, 300 << 20).is_err());
        assert!(decompress(&packed, raw.len() + 1).is_err());
        assert!(decompress(&[1, 2, 3, 4, 5, 6, 7, 8, 9], 10).is_err());
        assert!(record_blob(&[0u8; 8], 1 << 40).is_err());
    }
}
