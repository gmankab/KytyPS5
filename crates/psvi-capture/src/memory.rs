//! Guest memory as of a call: the snapshot baseline plus the memory deltas recorded up to that
//! call, decompressed lazily (snapshot chunks and delta blobs each in a bounded LRU).

use crate::format::{PAGE_BYTES, RangeInfo};
use crate::{Capture, Error};
use std::fmt;

/// Tag of a physical page key (guest virtual addresses stay far below bit 63).
pub const PHYS_TAG: u64 = 1 << 63;

/// The committed guest ranges sorted by address, with the physical aliasing of direct memory.
#[derive(Debug, Default)]
pub(crate) struct RangeMap {
    pub sorted: Vec<RangeInfo>,
    /// Piecewise-constant count of guest ranges mapping each physical offset:
    /// (segment start, mappings) sorted by start; a segment ends where the next starts.
    phys_cover: Vec<(u64, u32)>,
}

impl RangeMap {
    pub fn new(ranges: &[RangeInfo]) -> Self {
        let mut sorted = ranges.to_vec();
        sorted.sort_by_key(|r| (r.start, r.size));
        let mut events: Vec<(u64, i32)> = Vec::new();
        for r in sorted.iter().filter(|r| r.kind.is_physical() && r.size > 0) {
            events.push((r.offset, 1));
            events.push((r.offset.saturating_add(r.size), -1));
        }
        events.sort_unstable();
        let mut phys_cover = Vec::new();
        let mut count = 0i32;
        let mut i = 0;
        while i < events.len() {
            let pos = events[i].0;
            while i < events.len() && events[i].0 == pos {
                count += events[i].1;
                i += 1;
            }
            phys_cover.push((pos, count.max(0) as u32));
        }
        Self { sorted, phys_cover }
    }

    /// The range holding `addr`.
    pub fn find(&self, addr: u64) -> Option<&RangeInfo> {
        let i = self.sorted.partition_point(|r| r.start <= addr);
        let r = self.sorted.get(i.checked_sub(1)?)?;
        (addr < r.end()).then_some(r)
    }

    /// The key that identifies the page at `page_addr` across aliases.
    pub fn page_key(&self, page_addr: u64) -> u64 {
        if let Some(r) = self.find(page_addr)
            && r.kind.is_physical()
        {
            let phys = r.offset.wrapping_add(page_addr - r.start);
            if phys % PAGE_BYTES == 0 && phys < PHYS_TAG {
                return PHYS_TAG | phys;
            }
        }
        page_addr
    }

    /// How many guest ranges map the physical page behind `key` (1 for non-physical keys).
    pub fn mappings(&self, key: u64) -> u32 {
        if key & PHYS_TAG == 0 {
            return 1;
        }
        let phys = key & !PHYS_TAG;
        let i = self.phys_cover.partition_point(|(s, _)| *s <= phys);
        i.checked_sub(1).map_or(0, |i| self.phys_cover[i].1)
    }
}

/// Physical ranges sorted by offset, with prefix-max of their ends, to find every guest page
/// that maps a physical page (the inverse of [`crate::Capture::page_key`]).
#[derive(Clone, Debug, Default)]
pub struct AliasIndex {
    /// (offset, end offset, guest start)
    ranges: Vec<(u64, u64, u64)>,
    max_end: Vec<u64>,
}

impl AliasIndex {
    pub fn new(ranges: &[RangeInfo]) -> Self {
        let mut ranges: Vec<(u64, u64, u64)> = ranges
            .iter()
            .filter(|r| r.kind.is_physical() && r.size > 0)
            .map(|r| (r.offset, r.offset.saturating_add(r.size), r.start))
            .collect();
        ranges.sort_unstable();
        let mut m = 0;
        let max_end = ranges
            .iter()
            .map(|r| {
                m = m.max(r.1);
                m
            })
            .collect();
        Self { ranges, max_end }
    }

    /// Guest pages that map the page behind `key` (just `key` for a non-physical key), sorted,
    /// without duplicates, into `out` (cleared first).
    pub fn guests(&self, key: u64, out: &mut Vec<u64>) {
        out.clear();
        if key & PHYS_TAG == 0 {
            out.push(key);
            return;
        }
        let phys = key & !PHYS_TAG;
        let mut i = self.ranges.partition_point(|r| r.0 <= phys);
        while i > 0 {
            i -= 1;
            if self.max_end[i] <= phys {
                break;
            }
            let (o, e, s) = self.ranges[i];
            if phys < e {
                out.push(s + (phys - o));
            }
        }
        out.sort_unstable();
        out.dedup();
    }
}

/// Why a guest memory read failed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MemError {
    /// No snapshot chunk covers the address (not a committed range at capture start).
    Unmapped { addr: u64 },
    /// A chunk or blob could not be decompressed.
    Corrupt(String),
}

impl fmt::Display for MemError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unmapped { addr } => write!(f, "guest address {addr:#x} is not in the capture"),
            Self::Corrupt(s) => write!(f, "corrupt capture data: {s}"),
        }
    }
}

impl std::error::Error for MemError {}

impl From<Error> for MemError {
    fn from(e: Error) -> Self {
        Self::Corrupt(e.to_string())
    }
}

/// A read-only view of guest memory as the GPU would have seen it at one call: the snapshot
/// plus every memory record up to and including that call index. Cheap to copy; usable from
/// many threads at once (`Capture` is `Sync`).
#[derive(Clone, Copy)]
pub struct GuestMemory<'a> {
    pub(crate) cap: &'a Capture,
    /// Memory records with call index <= this are applied; `None`: snapshot only.
    pub(crate) upto: Option<u32>,
}

impl fmt::Debug for GuestMemory<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GuestMemory")
            .field("upto", &self.upto)
            .finish()
    }
}

impl<'a> GuestMemory<'a> {
    /// The call index this view is at (`None` = the snapshot baseline).
    pub fn call_index(&self) -> Option<u32> {
        self.upto
    }

    pub fn capture(&self) -> &'a Capture {
        self.cap
    }

    /// Fills `out` with the guest bytes at `addr`.
    pub fn read(&self, addr: u64, out: &mut [u8]) -> Result<(), MemError> {
        let mut done = 0usize;
        while done < out.len() {
            let a = addr
                .checked_add(done as u64)
                .ok_or(MemError::Unmapped { addr: u64::MAX })?;
            let page = a & !(PAGE_BYTES - 1);
            let off = (a - page) as usize;
            let n = (PAGE_BYTES as usize - off).min(out.len() - done);
            self.read_in_page(page, off, &mut out[done..done + n])?;
            done += n;
        }
        Ok(())
    }

    pub fn read_u32(&self, addr: u64) -> Result<u32, MemError> {
        let mut b = [0u8; 4];
        self.read(addr, &mut b)?;
        Ok(u32::from_le_bytes(b))
    }

    pub fn read_u64(&self, addr: u64) -> Result<u64, MemError> {
        let mut b = [0u8; 8];
        self.read(addr, &mut b)?;
        Ok(u64::from_le_bytes(b))
    }

    /// Fills `out` with the little-endian dwords at `addr`.
    pub fn read_dwords(&self, addr: u64, out: &mut [u32]) -> Result<(), MemError> {
        let mut bytes = [0u8; 4096];
        let mut done = 0usize;
        while done < out.len() {
            let n = (out.len() - done).min(bytes.len() / 4);
            self.read(addr + done as u64 * 4, &mut bytes[..n * 4])?;
            for (i, d) in out[done..done + n].iter_mut().enumerate() {
                *d = u32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap());
            }
            done += n;
        }
        Ok(())
    }

    /// True if a memory record up to this view wrote any byte of the page holding `addr`.
    pub fn page_written(&self, addr: u64) -> bool {
        let Some(upto) = self.upto else { return false };
        let key = self.cap.ranges.page_key(addr & !(PAGE_BYTES - 1));
        let d = &self.cap.index.deltas;
        let hi = d.partition_point(|e| (e.key, e.call) <= (key, upto));
        hi > 0 && d[hi - 1].key == key
    }

    fn read_in_page(&self, page: u64, off: usize, dst: &mut [u8]) -> Result<(), MemError> {
        if let Some(upto) = self.upto {
            let key = self.cap.ranges.page_key(page);
            let d = &self.cap.index.deltas;
            let hi = d.partition_point(|e| (e.key, e.call) <= (key, upto));
            if hi > 0 && d[hi - 1].key == key {
                return self.fill(page, key, hi, off, off + dst.len(), off, dst);
            }
        }
        self.cap.read_snapshot(page + off as u64, dst)
    }

    /// Fills in-page bytes [lo, hi) of `dst` (which starts at in-page offset `base`) from the
    /// newest delta among `deltas[..idx]` for `key` that covers them, recursing into older
    /// deltas (and finally the snapshot) for the parts it does not cover.
    #[allow(clippy::too_many_arguments)]
    fn fill(
        &self,
        page: u64,
        key: u64,
        idx: usize,
        lo: usize,
        hi: usize,
        base: usize,
        dst: &mut [u8],
    ) -> Result<(), MemError> {
        let deltas = &self.cap.index.deltas;
        let mut i = idx;
        while i > 0 {
            i -= 1;
            let e = deltas[i];
            if e.key != key {
                break;
            }
            let s = e.start as usize;
            let t = s + e.len as usize;
            if t <= lo || s >= hi {
                continue;
            }
            let cs = s.max(lo);
            let ce = t.min(hi);
            let blob = self.cap.memory_blob(e.call)?;
            let from = e.blob_off as usize + (cs - s);
            dst[cs - base..ce - base].copy_from_slice(&blob[from..from + (ce - cs)]);
            if lo < cs {
                self.fill(page, key, i, lo, cs, base, dst)?;
            }
            if ce < hi {
                self.fill(page, key, i, ce, hi, base, dst)?;
            }
            return Ok(());
        }
        self.cap
            .read_snapshot(page + lo as u64, &mut dst[lo - base..hi - base])
    }
}

/// The PM4 walker reads a capture view directly (no adapter needed in the tools).
impl psvi_pm4::CommandMemory for GuestMemory<'_> {
    fn read_dwords(&self, addr: u64, out: &mut [u32]) -> Result<(), psvi_pm4::MemFault> {
        GuestMemory::read_dwords(self, addr, out).map_err(|e| psvi_pm4::MemFault {
            addr: match e {
                MemError::Unmapped { addr } => addr,
                MemError::Corrupt(_) => addr,
            },
        })
    }
}
