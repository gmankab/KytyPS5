//! Guest memory readable at its guest virtual addresses inside this process.
//!
//! The shader translator's JIT walker dereferences guest addresses as host pointers, so the guest
//! ranges must exist at those addresses here. [`GuestMap`] reserves every committed guest range of
//! a capture (coalesced) as anonymous, `MAP_NORESERVE`, read-write memory at its guest address
//! (`MAP_FIXED_NOREPLACE`: an address already used by this process fails cleanly with
//! [`Error::Collision`]), and fills pages **lazily**, on first use, from the capture as of a call
//! ordinal. Nothing is decompressed up front; untouched pages cost no RAM.
//!
//! ## How a first read is caught: the walker guard, not faults
//!
//! The mapping is readable from the start (zero pages), so a first read must be intercepted
//! before it sees zeros. Choices considered:
//! - **SIGSEGV handler / the library's fault handler over `PROT_NONE` pages**: one signal per
//!   first touch, plus `mprotect` per 4 KiB page, which splits the mapping into one VMA per page
//!   (tens of thousands; `vm.max_map_count` and `mmap_lock` contention, the 79%-kernel-time
//!   problem measured before). Handlers also run in signal context, where decompressing capture
//!   data is not async-signal-safe.
//! - **userfaultfd**: needs a handler thread (or `UFFD_FEATURE_SIGBUS`), privileges on many
//!   systems (`vm.unprivileged_userfaultfd`), and is Linux-only; every first touch is still a
//!   kernel round trip.
//! - **The library's walker guard** (chosen): the walker checks a u16 per page slot before each
//!   load and calls a callback when it is nonzero. [`GuestMap`] keeps, per slot, the number of
//!   unpopulated reserved pages hashing to it ([`GuestMap::guard_counts`]); the callback
//!   ([`GuestMap::guard_load`]) populates the page and returns the value. No signal, no
//!   `mprotect`, and once a page is populated (count 0) walker loads are plain memory loads.
//!   Table reads of the materializer go through [`GuestMap::read`] (the walk's `read_memory`).
//!   Wild pointers outside every reserved range are not covered by the guard: install the
//!   library's fault handler as a backstop (it completes them through `read_memory`, which
//!   returns "unreadable" for them).
//!
//! Thread safety: population takes one of 256 striped locks, re-checks the page state, fills
//! the page, publishes the state (release) and only then decrements the guard count, so a reader
//! that sees a zero count also sees the data. [`GuestMap::advance`] takes `&mut self`.
//!
//! Advancing ([`GuestMap::advance`]) walks the capture's memory records between the two
//! ordinals and marks every populated page they touch (and every alias of a physical page)
//! unpopulated again; it is refilled lazily at the new ordinal.
//!
//! On Windows the spans are `VirtualAlloc` reservations (rounded out to the 64 KiB allocation
//! granularity) whose pages are committed one by one as they are populated. Other targets build
//! a stub whose constructor returns [`Error::Unsupported`].

use psvi_capture::{Call, Capture, format::iter_pages};
pub use psvi_ir::alias::{AliasMap, AliasStats, PhysMapping};
use std::sync::Arc;
use std::sync::{Mutex, RwLock, RwLockReadGuard};
use std::sync::atomic::{AtomicU8, AtomicU16, AtomicU64, Ordering};

pub const PAGE: u64 = 4096;
/// Guard slots (the translator library's fixed table size).
pub const GUARD_SLOTS: usize = 1 << 20;
const LOCK_STRIPES: usize = 256;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("guest mapping is not supported on this platform")]
    Unsupported,
    #[error("guest range {start:#x}..{end:#x} collides with an existing mapping of this process")]
    Collision { start: u64, end: u64 },
    #[error("mmap of guest range {start:#x}..{end:#x} failed: {err}")]
    Map {
        start: u64,
        end: u64,
        err: std::io::Error,
    },
    #[error("too many reserved pages hash to one guard slot")]
    GuardOverflow,
    #[error("capture: {0}")]
    Capture(String),
    #[error("cannot advance backwards ({from} -> {to})")]
    Backwards { from: u32, to: u32 },
}

pub type Result<T> = std::result::Result<T, Error>;

const ST_POPULATED: u8 = 1;

/// Per page: (offset, bytes) writes in order.
type Overlay = std::collections::HashMap<u64, Vec<(u16, Vec<u8>)>>;

/// One coalesced reservation.
#[derive(Debug)]
struct Region {
    start: u64,
    len: u64,
    /// Index of the region's first page in `GuestMap::state`.
    first_page: usize,
}

/// Counters.
#[derive(Debug, Default)]
pub struct Stats {
    pub populated: AtomicU64,
    pub populate_failures: AtomicU64,
    pub guard_calls: AtomicU64,
    pub wild_guard_loads: AtomicU64,
    pub read_calls: AtomicU64,
    pub invalidated: AtomicU64,
}

/// Physical-alias lookup for direct/pooled ranges.
#[derive(Debug, Default)]
struct Aliases {
    /// (phys offset, size, guest start) sorted by offset.
    by_phys: Vec<(u64, u64, u64)>,
    max_size: u64,
}

impl Aliases {
    fn new(cap: &Capture) -> Self {
        let mut by_phys: Vec<(u64, u64, u64)> = cap
            .ranges()
            .iter()
            .filter(|r| r.kind.is_physical() && r.size > 0)
            .map(|r| (r.offset, r.size, r.start))
            .collect();
        by_phys.sort_unstable();
        let max_size = by_phys.iter().map(|r| r.1).max().unwrap_or(0);
        Self { by_phys, max_size }
    }

    /// Every guest page address showing the same memory as `page` (including itself).
    fn of(&self, cap: &Capture, page: u64, out: &mut Vec<u64>) {
        out.clear();
        out.push(page);
        let Some(r) = cap.range_of(page) else { return };
        if !r.kind.is_physical() {
            return;
        }
        let phys = r.offset.wrapping_add(page - r.start);
        let hi = self.by_phys.partition_point(|e| e.0 <= phys);
        for &(off, size, start) in self.by_phys[..hi].iter().rev() {
            if off.saturating_add(self.max_size) <= phys {
                break;
            }
            if phys < off + size {
                let a = start + (phys - off);
                if a != page {
                    out.push(a);
                }
            }
        }
    }
}

/// The memory identity of a capture ([`psvi_ir::alias`]): every direct / pooled range is a
/// physical mapping. Captures record the mappings once (`ranges.bin`, no map/unmap calls), so the
/// map is valid for the whole capture (generation 1 when anything aliases).
pub fn alias_map(cap: &Capture) -> AliasMap {
    alias_map_of(cap.ranges())
}

/// [`alias_map`] from a range list.
pub fn alias_map_of(ranges: &[psvi_capture::format::RangeInfo]) -> AliasMap {
    AliasMap::from_mappings(
        ranges
            .iter()
            .filter(|r| r.kind.is_physical() && r.size > 0)
            .map(|r| PhysMapping {
                va: r.start,
                len: r.size,
                phys: r.offset,
            }),
    )
}

/// Guest memory of a capture mapped at its guest addresses, filled on demand.
pub struct GuestMap<'c> {
    cap: &'c Capture,
    ordinal: u32,
    regions: Vec<Region>,
    /// OS reservations (start, length) made so far: the regions rounded out to [`os::GRANULE`]
    /// and coalesced (identical to the regions where mappings are page granular).
    reservations: Vec<(u64, u64)>,
    state: Vec<AtomicU8>,
    guard: Arc<[AtomicU16]>,
    locks: Vec<Mutex<()>>,
    aliases: Aliases,
    /// Writes made through [`GuestMap::write`] (the command processor's memory writes), per page:
    /// (offset, bytes) in order; re-applied when a page is refilled.
    overlay: Mutex<Overlay>,
    /// Held shared by every [`Pages`] guard and exclusively by [`GuestMap::write`]: populated
    /// pages do not change while a guard lives (the other mutators take `&mut self`).
    pages_lock: RwLock<()>,
    pub stats: Stats,
}

/// Read access to whole populated pages as dwords, without copying ([`GuestMap::pages`]).
///
/// While a guard lives, [`GuestMap::write`] blocks (do not call it on a thread that holds a
/// guard), and [`GuestMap::advance`] / [`GuestMap::invalidate_all`] cannot run (`&mut self`), so
/// the bytes behind every page handed out stay unchanged for the guard's lifetime.
pub struct Pages<'m, 'c> {
    map: &'m GuestMap<'c>,
    _shared: RwLockReadGuard<'m, ()>,
}

impl Pages<'_, '_> {
    /// The 4 KiB page holding `addr` as 1024 little-endian dwords (host byte order on
    /// little-endian hosts; `None` on other hosts), populating it first. `None` outside the map.
    #[inline]
    pub fn page(&self, addr: u64) -> Option<&[u32; 1024]> {
        if cfg!(not(target_endian = "little")) || !self.map.ensure(addr) {
            return None;
        }
        os::page_ref(addr & !(PAGE - 1))
    }

    /// The map the guard reads.
    pub fn map(&self) -> &GuestMap<'_> {
        self.map
    }
}

impl std::fmt::Debug for GuestMap<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GuestMap")
            .field("ordinal", &self.ordinal)
            .field("regions", &self.regions.len())
            .finish()
    }
}

fn slot(addr: u64) -> usize {
    ((addr >> 12) as usize) & (GUARD_SLOTS - 1)
}

/// Coalesces sorted, page-rounded ranges.
fn coalesce(cap: &Capture) -> Vec<(u64, u64)> {
    let mut v: Vec<(u64, u64)> = cap
        .ranges()
        .iter()
        .filter(|r| r.size > 0)
        .map(|r| (r.start & !(PAGE - 1), (r.end() + PAGE - 1) & !(PAGE - 1)))
        .collect();
    v.sort_unstable();
    let mut out: Vec<(u64, u64)> = Vec::new();
    for (s, e) in v {
        match out.last_mut() {
            Some(last) if s <= last.1 => last.1 = last.1.max(e),
            _ => out.push((s, e)),
        }
    }
    out
}

impl<'c> GuestMap<'c> {
    /// Reserves every committed guest range of `cap` at its guest address, with memory as of
    /// call `ordinal` (all memory records with index <= ordinal applied).
    pub fn new(cap: &'c Capture, ordinal: u32) -> Result<Self> {
        let spans = coalesce(cap);
        let mut regions = Vec::with_capacity(spans.len());
        let mut pages = 0usize;
        for &(s, e) in &spans {
            regions.push(Region {
                start: s,
                len: e - s,
                first_page: pages,
            });
            pages += ((e - s) / PAGE) as usize;
        }
        let guard: Arc<[AtomicU16]> = (0..GUARD_SLOTS).map(|_| AtomicU16::new(0)).collect();
        for r in &regions {
            let mut a = r.start;
            while a < r.start + r.len {
                let c = &guard[slot(a)];
                let v = c.load(Ordering::Relaxed);
                if v == u16::MAX {
                    return Err(Error::GuardOverflow);
                }
                c.store(v + 1, Ordering::Relaxed);
                a += PAGE;
            }
        }
        let mut spans_os: Vec<(u64, u64)> = Vec::new();
        for r in &regions {
            let s = r.start & !(os::GRANULE - 1);
            let e = (r.start + r.len).next_multiple_of(os::GRANULE);
            match spans_os.last_mut() {
                Some(last) if s <= last.1 => last.1 = last.1.max(e),
                _ => spans_os.push((s, e)),
            }
        }
        let mut map = Self {
            cap,
            ordinal,
            regions,
            reservations: Vec::with_capacity(spans_os.len()),
            state: (0..pages).map(|_| AtomicU8::new(0)).collect(),
            guard,
            locks: (0..LOCK_STRIPES).map(|_| Mutex::new(())).collect(),
            aliases: Aliases::new(cap),
            overlay: Mutex::new(std::collections::HashMap::new()),
            pages_lock: RwLock::new(()),
            stats: Stats::default(),
        };
        // Map one by one so Drop unmaps exactly what was mapped.
        for (s, e) in spans_os {
            os::reserve(s, e - s)?;
            map.reservations.push((s, e - s));
        }
        Ok(map)
    }

    pub fn capture(&self) -> &'c Capture {
        self.cap
    }

    pub fn ordinal(&self) -> u32 {
        self.ordinal
    }

    /// Reserved spans (start, length).
    pub fn regions(&self) -> impl Iterator<Item = (u64, u64)> + '_ {
        self.regions.iter().map(|r| (r.start, r.len))
    }

    /// The guard table to hand to the walker guard (`psvi_shader::WalkerGuard`).
    pub fn guard_counts(&self) -> Arc<[AtomicU16]> {
        self.guard.clone()
    }

    fn page_index(&self, addr: u64) -> Option<usize> {
        let i = self
            .regions
            .partition_point(|r| r.start <= addr)
            .checked_sub(1)?;
        let r = &self.regions[i];
        (addr < r.start + r.len).then(|| r.first_page + ((addr - r.start) / PAGE) as usize)
    }

    /// True if `addr` lies in a reserved range.
    pub fn contains(&self, addr: u64) -> bool {
        self.page_index(addr).is_some()
    }

    /// Makes the page holding `addr` hold the capture's bytes. Returns false outside the map.
    pub fn ensure(&self, addr: u64) -> bool {
        let Some(idx) = self.page_index(addr) else {
            return false;
        };
        if self.state[idx].load(Ordering::Acquire) & ST_POPULATED != 0 {
            return true;
        }
        let page = addr & !(PAGE - 1);
        let _g = self.locks[idx % LOCK_STRIPES]
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if self.state[idx].load(Ordering::Acquire) & ST_POPULATED != 0 {
            return true;
        }
        let mut buf = [0u8; PAGE as usize];
        if self
            .cap
            .memory_at(self.ordinal)
            .read(page, &mut buf)
            .is_err()
        {
            self.stats.populate_failures.fetch_add(1, Ordering::Relaxed);
            buf.fill(0);
        }
        if let Some(list) = self
            .overlay
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&page)
        {
            for (off, bytes) in list {
                let o = *off as usize;
                buf[o..o + bytes.len()].copy_from_slice(bytes);
            }
        }
        os::write_page(page, &buf);
        self.state[idx].fetch_or(ST_POPULATED, Ordering::Release);
        self.guard[slot(page)].fetch_sub(1, Ordering::Release);
        self.stats.populated.fetch_add(1, Ordering::Relaxed);
        true
    }

    /// The walker guard's load callback: populates the page and returns the dword at `addr`.
    /// Addresses outside the map read as 0 (so the walker never faults on them through the guard).
    pub fn guard_load(&self, addr: u64) -> Option<u32> {
        self.stats.guard_calls.fetch_add(1, Ordering::Relaxed);
        let a = addr & !3;
        if !self.ensure(a) {
            self.stats.wild_guard_loads.fetch_add(1, Ordering::Relaxed);
            return Some(0);
        }
        let mut b = [0u8; 4];
        os::read_mapped(a, &mut b);
        Some(u32::from_le_bytes(b))
    }

    /// Reads guest bytes through the mapping (populating pages as needed). False if any byte
    /// lies outside the map.
    pub fn read(&self, addr: u64, out: &mut [u8]) -> bool {
        self.stats.read_calls.fetch_add(1, Ordering::Relaxed);
        let mut done = 0usize;
        while done < out.len() {
            let Some(a) = addr.checked_add(done as u64) else {
                return false;
            };
            let n = ((PAGE - (a & (PAGE - 1))) as usize).min(out.len() - done);
            if !self.ensure(a) {
                return false;
            }
            os::read_mapped(a, &mut out[done..done + n]);
            done += n;
        }
        true
    }

    /// Reads little-endian dwords (see [`GuestMap::read`]).
    pub fn read_dwords(&self, addr: u64, out: &mut [u32]) -> bool {
        let mut buf = [0u8; 1024];
        let mut done = 0usize;
        while done < out.len() {
            let n = (out.len() - done).min(buf.len() / 4);
            if !self.read(addr + 4 * done as u64, &mut buf[..n * 4]) {
                return false;
            }
            for (i, d) in out[done..done + n].iter_mut().enumerate() {
                *d = u32::from_le_bytes(buf[4 * i..4 * i + 4].try_into().unwrap());
            }
            done += n;
        }
        true
    }

    /// Whole-page read access without copies, for as long as the guard lives (see [`Pages`]).
    pub fn pages(&self) -> Pages<'_, 'c> {
        Pages {
            map: self,
            _shared: self.pages_lock.read().unwrap_or_else(|e| e.into_inner()),
        }
    }

    /// Writes guest bytes (the command processor's memory writes: WRITE_DATA, DMA_DATA, labels).
    /// The bytes survive refills; a later CPU memory record of the page (see
    /// [`GuestMap::advance`]) drops them. Must not run concurrently with walks reading the same
    /// bytes; blocks while a [`Pages`] guard lives. Returns false if any byte lies outside the
    /// map (those bytes are dropped).
    pub fn write(&self, addr: u64, data: &[u8]) -> bool {
        let _excl = self.pages_lock.write().unwrap_or_else(|e| e.into_inner());
        let mut done = 0usize;
        let mut ok = true;
        while done < data.len() {
            let Some(a) = addr.checked_add(done as u64) else {
                return false;
            };
            let page = a & !(PAGE - 1);
            let off = (a - page) as usize;
            let n = (PAGE as usize - off).min(data.len() - done);
            if self.ensure(a) {
                os::write_bytes(a, &data[done..done + n]);
                self.overlay
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .entry(page)
                    .or_default()
                    .push((off as u16, data[done..done + n].to_vec()));
            } else {
                ok = false;
            }
            done += n;
        }
        ok
    }

    fn invalidate_page(&mut self, page: u64) -> bool {
        let Some(idx) = self.page_index(page) else {
            return false;
        };
        if self.state[idx].load(Ordering::Relaxed) & ST_POPULATED == 0 {
            return false;
        }
        self.state[idx].store(0, Ordering::Relaxed);
        self.guard[slot(page)].fetch_add(1, Ordering::Release);
        self.stats.invalidated.fetch_add(1, Ordering::Relaxed);
        true
    }

    /// Moves to call ordinal `to` (>= current): every populated page a memory record in
    /// (current, to] wrote, and its physical aliases, is refilled lazily. Returns the distinct
    /// guest pages those records wrote and their physical aliases, sorted.
    pub fn advance(&mut self, to: u32) -> Result<Vec<u64>> {
        if to < self.ordinal {
            return Err(Error::Backwards {
                from: self.ordinal,
                to,
            });
        }
        let cap = self.cap;
        let mut written: Vec<u64> = Vec::new();
        let end = to.min(cap.num_calls().saturating_sub(1));
        for i in self.ordinal.saturating_add(1)..=end {
            if cap.call_kind(i) != Some(psvi_capture::CallKind::Memory) {
                continue;
            }
            let rec = cap.call(i).map_err(|e| Error::Capture(e.to_string()))?;
            if !matches!(rec.call(), Call::Memory { .. }) {
                continue;
            }
            let blob = rec.blob().map_err(|e| Error::Capture(e.to_string()))?;
            for p in iter_pages(&blob) {
                let p = p.map_err(|e| Error::Capture(e.to_string()))?;
                if p.data.is_empty() {
                    continue;
                }
                let first = p.address & !(PAGE - 1);
                let last = (p.address + p.data.len() as u64 - 1) & !(PAGE - 1);
                let mut a = first;
                while a <= last {
                    written.push(a);
                    a += PAGE;
                }
            }
        }
        written.sort_unstable();
        written.dedup();
        let mut al = Vec::new();
        let overlay = self.overlay.get_mut().unwrap_or_else(|e| e.into_inner());
        if !overlay.is_empty() {
            for p in &written {
                overlay.remove(p);
            }
        }
        let mut all = written.clone();
        for &p in &written {
            self.aliases.of(cap, p, &mut al);
            for &a in &al {
                self.invalidate_page(a);
                if a != p {
                    all.push(a);
                }
            }
        }
        all.sort_unstable();
        all.dedup();
        self.ordinal = to;
        Ok(all)
    }

    /// Marks every page unpopulated and releases its memory (for a fresh read census).
    pub fn invalidate_all(&mut self) {
        for i in 0..self.regions.len() {
            let (start, len, first) = (
                self.regions[i].start,
                self.regions[i].len,
                self.regions[i].first_page,
            );
            for k in 0..(len / PAGE) as usize {
                if self.state[first + k].load(Ordering::Relaxed) & ST_POPULATED != 0 {
                    self.state[first + k].store(0, Ordering::Relaxed);
                    self.guard[slot(start + k as u64 * PAGE)].fetch_add(1, Ordering::Release);
                }
            }
            os::release(start, len);
        }
    }

    /// Guest addresses of all populated pages, sorted (= pages read since creation or the last
    /// [`GuestMap::invalidate_all`], minus pages invalidated by [`GuestMap::advance`]).
    pub fn populated_pages(&self) -> Vec<u64> {
        let mut v = Vec::new();
        for r in &self.regions {
            for k in 0..(r.len / PAGE) as usize {
                if self.state[r.first_page + k].load(Ordering::Relaxed) & ST_POPULATED != 0 {
                    v.push(r.start + k as u64 * PAGE);
                }
            }
        }
        v
    }

    /// Bytes currently populated.
    pub fn populated_bytes(&self) -> u64 {
        self.state
            .iter()
            .filter(|s| s.load(Ordering::Relaxed) & ST_POPULATED != 0)
            .count() as u64
            * PAGE
    }
}

impl Drop for GuestMap<'_> {
    fn drop(&mut self) {
        for &(start, len) in &self.reservations {
            os::unmap(start, len);
        }
    }
}

#[cfg(target_os = "linux")]
mod os {
    use super::{Error, Result};

    /// Mappings are page granular: reservations are exactly the coalesced regions.
    pub const GRANULE: u64 = super::PAGE;

    /// Maps `len` bytes of anonymous read-write memory exactly at `start`.
    pub fn reserve(start: u64, len: u64) -> Result<()> {
        // SAFETY: MAP_FIXED_NOREPLACE never replaces an existing mapping: it fails with EEXIST
        // instead, so no memory of this process is clobbered. Anonymous, private, no file.
        let p = unsafe {
            libc::mmap(
                start as *mut libc::c_void,
                len as usize,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE
                    | libc::MAP_ANONYMOUS
                    | libc::MAP_NORESERVE
                    | libc::MAP_FIXED_NOREPLACE,
                -1,
                0,
            )
        };
        if p == libc::MAP_FAILED {
            let err = std::io::Error::last_os_error();
            if err.raw_os_error() == Some(libc::EEXIST) {
                return Err(Error::Collision {
                    start,
                    end: start + len,
                });
            }
            return Err(Error::Map {
                start,
                end: start + len,
                err,
            });
        }
        if p as u64 != start {
            // Old kernels ignore the flag and treat the address as a hint.
            // SAFETY: p/len is the mapping just created.
            unsafe { libc::munmap(p, len as usize) };
            return Err(Error::Collision {
                start,
                end: start + len,
            });
        }
        Ok(())
    }

    /// Copies a full page into the mapping at `page`.
    pub fn write_page(page: u64, data: &[u8; 4096]) {
        // SAFETY: `page` is page-aligned inside a reservation this map owns (checked by the
        // caller via page_index), mapped read-write; writers of one page are serialized by the
        // stripe lock and no reader looks at the page before it is published.
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), page as *mut u8, 4096) }
    }

    /// Copies bytes into a populated page of the mapping.
    pub fn write_bytes(addr: u64, data: &[u8]) {
        // SAFETY: the caller checked that [addr, addr+len) lies in one populated page of a live
        // read-write reservation; the API contract forbids concurrent walks over these bytes.
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), addr as *mut u8, data.len()) }
    }

    /// Copies bytes out of the mapping.
    pub fn read_mapped(addr: u64, out: &mut [u8]) {
        // SAFETY: the caller checked that [addr, addr+len) lies in one populated page of a live
        // reservation; nothing writes populated pages except under &mut self.
        unsafe { std::ptr::copy_nonoverlapping(addr as *const u8, out.as_mut_ptr(), out.len()) }
    }

    /// A populated page of the mapping as dwords.
    pub fn page_ref<'a>(page: u64) -> Option<&'a [u32; 1024]> {
        // SAFETY: the caller (`Pages::page`) checked that `page` is a populated, page-aligned
        // (so 4-byte aligned) page of a live read-write reservation of the map, borrowed for 'a
        // through a `Pages` guard: the reservation is unmapped / discarded only under `&mut`
        // (Drop, `invalidate_all`, `advance`), the only `&self` writer (`write`) is excluded by
        // the guard's shared lock, and population writes only unpopulated pages. Every bit
        // pattern is a valid u32.
        Some(unsafe { &*(page as *const [u32; 1024]) })
    }

    /// Drops the pages' contents (they read as zero again; RSS freed).
    pub fn release(start: u64, len: u64) {
        // SAFETY: the range is our reservation; MADV_DONTNEED on private anonymous memory only
        // discards contents.
        unsafe {
            libc::madvise(
                start as *mut libc::c_void,
                len as usize,
                libc::MADV_DONTNEED,
            )
        };
    }

    pub fn unmap(start: u64, len: u64) {
        // SAFETY: the range is a reservation created by `reserve` and owned by the map.
        unsafe { libc::munmap(start as *mut libc::c_void, len as usize) };
    }
}

#[cfg(windows)]
mod os {
    //! Windows: one `VirtualAlloc` reservation (`MEM_RESERVE`, no commit charge, the analogue of
    //! `MAP_NORESERVE`) per span; each page is committed when it is populated (`write_page`), so
    //! untouched pages cost neither RAM nor commit. Reservations are aligned to the allocation
    //! granularity (64 KiB), which is why [`GRANULE`] can merge neighbouring regions into one
    //! reservation. Unpopulated pages are never read: the walker guard (nonzero count) and
    //! `ensure` populate first, as on Linux.
    use super::{Error, PAGE, Result};
    use windows_sys::Win32::Foundation::{ERROR_INVALID_ADDRESS, GetLastError};
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_DECOMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE,
        VirtualAlloc, VirtualFree,
    };

    /// `VirtualAlloc` reservations start at multiples of the allocation granularity.
    pub const GRANULE: u64 = 0x10000;

    /// Reserves `len` bytes of address space exactly at `start` (granule-aligned).
    pub fn reserve(start: u64, len: u64) -> Result<()> {
        // SAFETY: MEM_RESERVE at a fixed address fails (ERROR_INVALID_ADDRESS) when any part of
        // the range is already reserved: no memory of this process is clobbered.
        let p = unsafe { VirtualAlloc(start as *const _, len as usize, MEM_RESERVE, PAGE_NOACCESS) };
        if p.is_null() {
            // SAFETY: plain thread-local error query.
            let code = unsafe { GetLastError() };
            if code == ERROR_INVALID_ADDRESS {
                return Err(Error::Collision {
                    start,
                    end: start + len,
                });
            }
            return Err(Error::Map {
                start,
                end: start + len,
                err: std::io::Error::from_raw_os_error(code as i32),
            });
        }
        if p as u64 != start {
            // SAFETY: p is the reservation just created.
            unsafe { VirtualFree(p, 0, MEM_RELEASE) };
            return Err(Error::Collision {
                start,
                end: start + len,
            });
        }
        Ok(())
    }

    /// Commits the page at `page` and copies a full page into it.
    pub fn write_page(page: u64, data: &[u8; 4096]) {
        // SAFETY: `page` is page-aligned inside a reservation this map owns (checked by the
        // caller via page_index); committing an already committed page is a no-op.
        let p = unsafe { VirtualAlloc(page as *const _, PAGE as usize, MEM_COMMIT, PAGE_READWRITE) };
        if p.is_null() {
            panic!(
                "guest map: cannot commit page {page:#x}: {}",
                std::io::Error::last_os_error()
            );
        }
        // SAFETY: as on Linux; the page is now committed read-write.
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), page as *mut u8, 4096) }
    }

    /// Copies bytes into a populated (committed) page of the mapping.
    pub fn write_bytes(addr: u64, data: &[u8]) {
        // SAFETY: as on Linux (populated pages are committed).
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), addr as *mut u8, data.len()) }
    }

    /// Copies bytes out of a populated (committed) page of the mapping.
    pub fn read_mapped(addr: u64, out: &mut [u8]) {
        // SAFETY: as on Linux (populated pages are committed).
        unsafe { std::ptr::copy_nonoverlapping(addr as *const u8, out.as_mut_ptr(), out.len()) }
    }

    /// A populated page of the mapping as dwords.
    pub fn page_ref<'a>(page: u64) -> Option<&'a [u32; 1024]> {
        // SAFETY: as on Linux (populated pages are committed).
        Some(unsafe { &*(page as *const [u32; 1024]) })
    }

    /// Drops the pages' contents and commit (RAM freed; they are committed again when
    /// repopulated).
    pub fn release(start: u64, len: u64) {
        // SAFETY: the range lies inside one of our reservations; decommitting pages that were
        // never committed is allowed.
        unsafe { VirtualFree(start as *mut _, len as usize, MEM_DECOMMIT) };
    }

    /// Frees a whole reservation created by `reserve` (`start` is its base).
    pub fn unmap(start: u64, _len: u64) {
        // SAFETY: `start` is the base of a reservation created by `reserve` and owned by the map.
        unsafe { VirtualFree(start as *mut _, 0, MEM_RELEASE) };
    }
}

#[cfg(not(any(target_os = "linux", windows)))]
mod os {
    use super::{Error, Result};
    pub const GRANULE: u64 = super::PAGE;
    pub fn reserve(_start: u64, _len: u64) -> Result<()> {
        Err(Error::Unsupported)
    }
    pub fn write_page(_page: u64, _data: &[u8; 4096]) {}
    pub fn read_mapped(_addr: u64, out: &mut [u8]) {
        out.fill(0)
    }
    pub fn write_bytes(_addr: u64, _data: &[u8]) {}
    pub fn page_ref<'a>(_page: u64) -> Option<&'a [u32; 1024]> {
        None
    }
    pub fn release(_start: u64, _len: u64) {}
    pub fn unmap(_start: u64, _len: u64) {}
}

#[cfg(all(test, any(target_os = "linux", windows)))]
mod tests {
    use super::*;
    use psvi_capture::synth::{SynthCall, SynthCapture, direct_range};

    fn tmpdir(name: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!("psvi-guestmap-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn open(dir: &std::path::Path) -> Capture {
        let o = psvi_capture::OpenOptions {
            cache_dir: None,
            ..Default::default()
        };
        Capture::open_with(dir, &o).unwrap()
    }

    // Distinct per test so parallel tests do not collide on the fixed addresses.
    #[test]
    fn lazy_fill_advance_and_aliases() {
        let base = 0x31_0000_0000u64;
        let dir = tmpdir("lazy");
        let mut s = SynthCapture::new();
        let mut a = vec![0u8; 3 * 4096];
        a[0..4].copy_from_slice(&0x1111_1111u32.to_le_bytes());
        a[4096..4100].copy_from_slice(&0x2222_2222u32.to_le_bytes());
        s.add_range(direct_range(base, 3 * 4096, 0), a);
        // An alias of the same physical memory.
        s.add_range(direct_range(base + 0x100_0000, 3 * 4096, 0), vec![0u8; 0]);
        s.push(SynthCall::Memory(vec![(
            base + 4096,
            0x3333_3333u32.to_le_bytes().to_vec(),
        )]));
        s.push(SynthCall::SuspendPoint);
        s.write(&dir).unwrap();
        let cap = open(&dir);
        let mut m = GuestMap::new(&cap, 0).unwrap();
        assert_eq!(m.guard_counts()[slot(base)].load(Ordering::Relaxed), 1);
        assert_eq!(m.guard_load(base), Some(0x1111_1111));
        assert_eq!(m.guard_counts()[slot(base)].load(Ordering::Relaxed), 0);
        // Memory record 0 is applied at ordinal 0.
        let mut d = [0u32; 1];
        assert!(m.read_dwords(base + 4096, &mut d));
        assert_eq!(d[0], 0x3333_3333);
        assert!(m.read_dwords(base + 0x100_0000 + 4096, &mut d));
        assert_eq!(d[0], 0x3333_3333);
        // Memory identity: the alias's canonical address is the lower mapping.
        let am = alias_map(&cap);
        assert_eq!(am.generation(), 1);
        assert_eq!(am.canonical_addr(base + 0x100_0000 + 4100), base + 4100);
        assert_eq!(am.canonical_addr(base + 4100), base + 4100);
        assert_eq!(m.guard_load(0x10), Some(0)); // outside: 0, no fault
        assert!(!m.read(0x10, &mut [0u8; 4]));
        assert_eq!(m.populated_pages().len(), 3);
        m.invalidate_all();
        assert!(m.populated_pages().is_empty());
        assert_eq!(m.guard_load(base + 4096), Some(0x3333_3333));
        drop(m);
        // Remap works after teardown.
        let m2 = GuestMap::new(&cap, 0).unwrap();
        // Collision: a second map over the same addresses fails cleanly.
        assert!(matches!(
            GuestMap::new(&cap, 0),
            Err(Error::Collision { .. })
        ));
        drop(m2);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn advance_refills_written_pages() {
        let base = 0x32_0000_0000u64;
        let dir = tmpdir("adv");
        let mut s = SynthCapture::new();
        s.add_range(direct_range(base, 2 * 4096, 0x10_0000), vec![7u8; 2 * 4096]);
        s.push(SynthCall::SuspendPoint);
        s.push(SynthCall::Memory(vec![(
            base + 8,
            0xdead_beefu32.to_le_bytes().to_vec(),
        )]));
        s.push(SynthCall::SuspendPoint);
        s.write(&dir).unwrap();
        let cap = open(&dir);
        let mut m = GuestMap::new(&cap, 0).unwrap();
        assert_eq!(m.guard_load(base + 8), Some(0x0707_0707));
        let w = m.advance(cap.num_calls() - 1).unwrap();
        assert_eq!(w, vec![base]);
        assert_eq!(m.guard_counts()[slot(base)].load(Ordering::Relaxed), 1);
        assert_eq!(m.guard_load(base + 8), Some(0xdead_beef));
        assert!(m.advance(0).is_err());
        // Overlay writes survive refills.
        assert!(m.write(base + 4096 + 4, &0xabcd_ef01u32.to_le_bytes()));
        m.invalidate_all();
        assert_eq!(m.guard_load(base + 4096 + 4), Some(0xabcd_ef01));
        assert!(!m.write(0x20, &[1]));
        {
            let p = m.pages();
            let pg = p.page(base + 4096 + 100).unwrap();
            assert_eq!(pg[1], 0xabcd_ef01);
            assert_eq!(pg[0], 0x0707_0707);
            assert!(p.page(0x20).is_none());
        }
        // Concurrent population of the same pages from many threads.
        m.invalidate_all();
        std::thread::scope(|sc| {
            for _ in 0..8 {
                sc.spawn(|| {
                    for k in 0..2u64 {
                        let v = m.guard_load(base + k * 4096 + 64).unwrap();
                        assert_eq!(v, 0x0707_0707);
                    }
                });
            }
        });
        assert_eq!(m.stats.populated.load(Ordering::Relaxed), 1 + 1 + 1 + 1 + 2);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
