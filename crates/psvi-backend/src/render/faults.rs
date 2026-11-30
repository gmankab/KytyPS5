//! Page faults of device-address reads: which guest pages the shaders asked for and did not get,
//! and the set of pages the renderer keeps mapped because of that.
//!
//! Translated shaders read guest memory by pointer (FLAT loads; a pointer taken out of another
//! buffer, so no descriptor of the op names its target) through the page table: one device
//! address per 16 KiB guest page. A page without an entry reads as zero and the shader sets the
//! page's bit in the fault bitmap.
//!
//! The reference (KytyPS5 `FaultManager::ProcessFaultBuffer`, run once per frame by
//! `RenderContext::RunGarbageCollector` after work used the page table): a compute pass turns the
//! set bits into a list (at most 1023 pages per scan, the rest stay for the next), the host
//! creates a buffer over each faulted range (`BufferCache::FindBuffer`), registering it enters
//! the pages into the page table, and the buffer cache's CPU-write tracking keeps the copy
//! current from then on. So the faulting read returns zero once and the page is mapped for the
//! work recorded afterwards, in practice from the next frame on. Buffers leave again through the
//! cache's LRU collection (and fault back in).
//!
//! Here: [`scan_sparse`] reads the bits (the host scans the mapped bitmap in place, skipping
//! clear 4 KiB blocks; no GPU compaction, no per-scan limit; the shaders keep no summary of the
//! bitmap, so every scan looks at all of it), [`FaultPages`] remembers the pages guest memory maps, and the renderer
//! enters them into the arena (`Renderer::enter_fault_pages`), whose extents the page table
//! shows. Differences from the reference, on purpose:
//! - A page guest memory does not map is not entered (counted; it is looked at again when it
//!   faults again).
//! - No LRU: a remembered page stays (a page-table read leaves no trace of use). The set has a
//!   byte cap instead; pages beyond it are counted and not entered.
//! - The arena can drop every extent (region full, per-frame mode): the renderer enters the
//!   remembered pages again (`Renderer::ensure_fault_pages`) instead of waiting for the fault.
//!
//! Coherence after entering is the arena's rule for every guest copy: the host reports CPU
//! writes (`Lowering::memory_changed`); a live host must watch the entered pages for that.

use std::collections::BTreeSet;

use psvi_cache::buffers::PageTableLayout;

/// What one scan of the fault bitmap found.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PageFaults {
    /// Guest addresses of the faulted pages (ascending, page aligned).
    pub pages: Vec<u64>,
    /// GPU-selected heap rows (the bits after the pages).
    pub heap_rows: Vec<u64>,
}

impl PageFaults {
    pub fn is_empty(&self) -> bool {
        self.pages.is_empty() && self.heap_rows.is_empty()
    }
}

/// Decodes fault-bitmap bytes (little-endian dwords; bit `i` of the bitmap is page index `i`,
/// or heap row `i - layout.pages()` past the pages) that start at bitmap bit `first_bit`
/// (a multiple of 32) into `out`. Returns whether any bit was set (the caller clears the bytes).
pub fn scan_bitmap(bytes: &[u8], first_bit: u64, layout: &PageTableLayout, out: &mut PageFaults) -> bool {
    let pages = layout.pages();
    let mut any = false;
    for (qi, q) in bytes.chunks(8).enumerate() {
        if q.iter().all(|b| *b == 0) {
            continue;
        }
        any = true;
        for (wi, w) in q.chunks_exact(4).enumerate() {
            let mut v = u32::from_le_bytes([w[0], w[1], w[2], w[3]]);
            while v != 0 {
                let idx = first_bit + (qi as u64 * 2 + wi as u64) * 32 + u64::from(v.trailing_zeros());
                v &= v - 1;
                if idx < pages {
                    out.pages.push(layout.guest_address(idx));
                } else {
                    out.heap_rows.push(idx - pages);
                }
            }
        }
    }
    any
}

/// Scans a whole fault bitmap (`bytes` starts at bitmap bit 0; a multiple of 8 bytes) into
/// `out` and appends the byte offsets of the 8-byte words that hold a set bit to `set` (the
/// caller clears exactly those). Clear 4 KiB blocks cost one pass of ORs: the reference layout's
/// 14.7 MB with a few thousand set bits take about a millisecond.
pub fn scan_sparse(bytes: &[u8], layout: &PageTableLayout, out: &mut PageFaults, set: &mut Vec<u64>) {
    const BLOCK: usize = 4096;
    for (bi, block) in bytes.chunks(BLOCK).enumerate() {
        let mut acc = 0u64;
        let mut it = block.chunks_exact(8);
        for q in &mut it {
            acc |= u64::from_ne_bytes([q[0], q[1], q[2], q[3], q[4], q[5], q[6], q[7]]);
        }
        if acc == 0 && it.remainder().iter().all(|b| *b == 0) {
            continue;
        }
        for (qi, q) in block.chunks(8).enumerate() {
            let o = (bi * BLOCK + qi * 8) as u64;
            if scan_bitmap(q, o * 8, layout, out) {
                set.push(o);
            }
        }
    }
}

/// Runs of consecutive pages as (address, bytes). `pages` ascending.
pub fn page_runs(pages: impl IntoIterator<Item = u64>, page: u64) -> Vec<(u64, u64)> {
    let mut runs: Vec<(u64, u64)> = Vec::new();
    for p in pages {
        match runs.last_mut() {
            Some((a, n)) if *a + *n == p => *n += page,
            _ => runs.push((p, page)),
        }
    }
    runs
}

/// Counters of the fault handling (cumulative).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FaultStats {
    /// Bitmap scans that found a fault.
    pub scans_with_faults: u64,
    /// Fault bits seen (pages, every scan).
    pub faults: u64,
    /// Pages remembered (entered into the arena).
    pub entered: u64,
    /// Faults of a page that is remembered already (the arena lost it, or it was not entered
    /// yet when the shader ran).
    pub refaults: u64,
    /// Faulted pages guest memory does not map (not entered).
    pub unmapped: u64,
    /// Faulted pages refused by the cap.
    pub over_cap: u64,
    /// Heap-row bits seen.
    pub heap_rows: u64,
    /// Extents created for remembered pages (first entry and after an arena reset), and bytes.
    pub extents: u64,
    pub extent_bytes: u64,
}

/// The guest pages kept mapped because a shader read them by device address.
#[derive(Clone, Debug)]
pub struct FaultPages {
    page: u64,
    pages: BTreeSet<u64>,
    cap_pages: usize,
    pub stats: FaultStats,
}

/// Default cap of the remembered pages (bytes of guest memory).
pub const DEFAULT_CAP_BYTES: u64 = 1 << 30;

impl Default for FaultPages {
    fn default() -> Self {
        Self::new(&PageTableLayout::REFERENCE, DEFAULT_CAP_BYTES)
    }
}

impl FaultPages {
    pub fn new(layout: &PageTableLayout, cap_bytes: u64) -> Self {
        let page = 1u64 << layout.page_bits;
        Self {
            page,
            pages: BTreeSet::new(),
            cap_pages: (cap_bytes / page) as usize,
            stats: FaultStats::default(),
        }
    }

    pub fn page_bytes(&self) -> u64 {
        self.page
    }

    pub fn set_cap_bytes(&mut self, cap_bytes: u64) {
        self.cap_pages = (cap_bytes / self.page) as usize;
    }

    pub fn len(&self) -> usize {
        self.pages.len()
    }

    pub fn is_empty(&self) -> bool {
        self.pages.is_empty()
    }

    pub fn contains(&self, addr: u64) -> bool {
        self.pages.contains(&(addr & !(self.page - 1)))
    }

    /// The remembered pages (ascending).
    pub fn pages(&self) -> impl Iterator<Item = u64> + '_ {
        self.pages.iter().copied()
    }

    /// Takes faulted pages in: a page is remembered when guest memory maps some of it
    /// (`readable(address)`: is the 4 KiB guest page at `address` readable) and the cap allows.
    /// Returns the pages remembered by this call (ascending).
    pub fn admit(&mut self, faulted: &[u64], mut readable: impl FnMut(u64) -> bool) -> Vec<u64> {
        let mut new = Vec::new();
        if !faulted.is_empty() {
            self.stats.scans_with_faults += 1;
        }
        for &f in faulted {
            let p = f & !(self.page - 1);
            self.stats.faults += 1;
            if self.pages.contains(&p) {
                self.stats.refaults += 1;
            } else if !(0..self.page).step_by(4096).any(|o| readable(p + o)) {
                self.stats.unmapped += 1;
            } else if self.pages.len() >= self.cap_pages {
                self.stats.over_cap += 1;
            } else {
                self.pages.insert(p);
                self.stats.entered += 1;
                new.push(p);
            }
        }
        new.sort_unstable();
        new
    }

    /// The remembered pages `held` does not hold (`held(address, bytes)`: the arena has the whole
    /// page), as the readable guest ranges to reserve: per page from its first to its last
    /// readable 4 KiB guest page (a page of a mapping's edge is partly unmapped), neighbours
    /// merged.
    pub fn missing_ranges(
        &self,
        mut held: impl FnMut(u64, u64) -> bool,
        mut readable: impl FnMut(u64) -> bool,
    ) -> Vec<(u64, u64)> {
        let mut out: Vec<(u64, u64)> = Vec::new();
        for &p in &self.pages {
            if held(p, self.page) {
                continue;
            }
            let sub: Vec<u64> = (0..self.page).step_by(4096).filter(|o| readable(p + o)).collect();
            let (Some(&lo), Some(&hi)) = (sub.first(), sub.last()) else {
                continue;
            };
            let (a, n) = (p + lo, hi + 4096 - lo);
            // A page of a mapping's edge: the arena holds its readable part.
            if n < self.page && held(a, n) {
                continue;
            }
            match out.last_mut() {
                Some((b, m)) if *b + *m == a => *m += n,
                _ => out.push((a, n)),
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const L: PageTableLayout = PageTableLayout::REFERENCE;
    const PAGE: u64 = 1 << 14;

    fn bitmap_with(bits: &[u64], len: usize) -> Vec<u8> {
        let mut b = vec![0u8; len];
        for &i in bits {
            b[(i / 8) as usize] |= 1 << (i % 8);
        }
        b
    }

    #[test]
    fn scan_finds_pages_in_both_windows_and_heap_rows() {
        // A low-window page, a page of the extended window (0x0800_0000_0000 + ...), a heap row.
        let low = 0x10_4ae0_0000u64;
        let ext = 0x804_31d8_8000u64;
        let (pl, pe) = (L.page_index(low).unwrap(), L.page_index(ext).unwrap());
        let row = L.pages() + 5;
        let bytes = bitmap_with(&[pl, pe, row], L.fault_bitmap_bytes() as usize);
        let mut f = PageFaults::default();
        assert!(scan_bitmap(&bytes, 0, &L, &mut f));
        assert_eq!(f.pages, vec![low, ext]);
        assert_eq!(f.heap_rows, vec![5]);
    }

    #[test]
    fn scan_in_chunks_equals_scan_at_once() {
        let bits: Vec<u64> = vec![0, 31, 32, 63, 64, 1_000_003, 8 * (3 << 20) - 1, 8 * (3 << 20)];
        let bytes = bitmap_with(&bits, 4 << 20);
        let mut whole = PageFaults::default();
        scan_bitmap(&bytes, 0, &L, &mut whole);
        let mut parts = PageFaults::default();
        let chunk = 1usize << 20;
        for (i, c) in bytes.chunks(chunk).enumerate() {
            scan_bitmap(c, (i * chunk * 8) as u64, &L, &mut parts);
        }
        assert_eq!(whole, parts);
        assert_eq!(whole.pages.len(), bits.len());
        assert_eq!(whole.pages[1], 31 * PAGE);
    }

    #[test]
    fn scan_of_a_clean_bitmap_reports_nothing() {
        let mut f = PageFaults::default();
        assert!(!scan_bitmap(&[0u8; 4096], 0, &L, &mut f));
        assert!(f.is_empty());
    }

    #[test]
    fn runs_merge_consecutive_pages_only() {
        let r = page_runs([0x4000, 0x8000, 0xc000, 0x1_4000, 0x2_0000], PAGE);
        assert_eq!(r, vec![(0x4000, 0xc000), (0x1_4000, 0x4000), (0x2_0000, 0x4000)]);
    }

    #[test]
    fn admit_remembers_mapped_pages_once_and_counts_the_rest() {
        let mut fp = FaultPages::new(&L, 3 * PAGE);
        // 0x10000 is unmapped; everything else is mapped.
        let readable = |a: u64| !(0x1_0000..0x1_4000).contains(&a);
        let new = fp.admit(&[0x8000, 0x4000, 0x1_0000], readable);
        assert_eq!(new, vec![0x4000, 0x8000]);
        assert_eq!((fp.stats.entered, fp.stats.unmapped, fp.stats.refaults), (2, 1, 0));
        // Again: one known page (a refault), one new, one over the cap of three pages.
        let new = fp.admit(&[0x4000, 0x2_0000, 0x2_4000], readable);
        assert_eq!(new, vec![0x2_0000]);
        assert_eq!((fp.stats.entered, fp.stats.refaults, fp.stats.over_cap), (3, 1, 1));
        assert_eq!(fp.len(), 3);
        assert!(fp.contains(0x8123) && !fp.contains(0x1_0000) && !fp.contains(0x2_4000));
    }

    #[test]
    fn a_partly_mapped_page_is_remembered_and_reserved_over_its_readable_part() {
        let mut fp = FaultPages::new(&L, DEFAULT_CAP_BYTES);
        // The mapping starts at 0x9000 (inside page 0x8000) and ends at 0x11000 (inside 0x10000).
        let readable = |a: u64| (0x9000..0x1_1000).contains(&a);
        assert_eq!(fp.admit(&[0x8000, 0xc000, 0x1_0000], readable), vec![0x8000, 0xc000, 0x1_0000]);
        let r = fp.missing_ranges(|_, _| false, readable);
        assert_eq!(r, vec![(0x9000, 0x8000)]);
    }

    #[test]
    fn missing_ranges_skip_pages_the_arena_holds() {
        let mut fp = FaultPages::new(&L, DEFAULT_CAP_BYTES);
        fp.admit(&[0x4000, 0x8000, 0xc000, 0x2_0000], |_| true);
        // The arena holds 0x8000 only: its neighbours do not merge across it.
        let r = fp.missing_ranges(|a, n| a == 0x8000 && n == PAGE, |_| true);
        assert_eq!(r, vec![(0x4000, 0x4000), (0xc000, 0x4000), (0x2_0000, 0x4000)]);
        // Nothing held: neighbours merge.
        let r = fp.missing_ranges(|_, _| false, |_| true);
        assert_eq!(r, vec![(0x4000, 0xc000), (0x2_0000, 0x4000)]);
        // Everything held (the steady state): nothing to do.
        assert!(fp.missing_ranges(|_, _| true, |_| true).is_empty());
    }

    #[test]
    fn a_partly_mapped_page_the_arena_holds_over_its_readable_part_is_not_missing() {
        let mut fp = FaultPages::new(&L, DEFAULT_CAP_BYTES);
        let readable = |a: u64| (0x9000..0xc000).contains(&a);
        fp.admit(&[0x8000], readable);
        // The arena cannot hold the whole page (0x8000..0x9000 is unmapped), it holds 0x9000+0x3000.
        let held = |a: u64, n: u64| a == 0x9000 && n == 0x3000;
        assert!(fp.missing_ranges(held, readable).is_empty());
        assert_eq!(fp.missing_ranges(|_, _| false, readable), vec![(0x9000, 0x3000)]);
    }

    #[test]
    fn sparse_scan_equals_the_plain_scan_and_names_the_words_to_clear() {
        let n = L.fault_bitmap_bytes() as usize;
        let (low, ext) = (L.page_index(0x10_4ae0_0000).unwrap(), L.page_index(0x804_31d8_8000).unwrap());
        // Two bits in one word, a block's first and last bit, the last bit of the bitmap.
        let bits = [low, low + 1, ext, 4096 * 8 * 7, 4096 * 8 * 8 - 1, n as u64 * 8 - 1];
        let mut bytes = bitmap_with(&bits, n);
        let (mut plain, mut sparse, mut set) = (PageFaults::default(), PageFaults::default(), Vec::new());
        scan_bitmap(&bytes, 0, &L, &mut plain);
        let t = std::time::Instant::now();
        scan_sparse(&bytes, &L, &mut sparse, &mut set);
        let first = t.elapsed();
        assert_eq!(plain, sparse);
        assert_eq!(plain.pages.len() + plain.heap_rows.len(), bits.len());
        assert_eq!(set.len(), bits.len() - 1, "one entry per 8-byte word");
        assert!(set.iter().all(|o| o % 8 == 0));
        // Clearing the named words leaves a clean bitmap.
        for &o in &set {
            bytes[o as usize..o as usize + 8].fill(0);
        }
        assert!(bytes.iter().all(|b| *b == 0));
        let (mut again, mut set2) = (PageFaults::default(), Vec::new());
        let t = std::time::Instant::now();
        scan_sparse(&bytes, &L, &mut again, &mut set2);
        assert!(again.is_empty() && set2.is_empty());
        eprintln!(
            "scan_sparse of {:.1} MB: {:.2} ms with {} bits, {:.2} ms clean",
            n as f64 / 1e6,
            first.as_secs_f64() * 1e3,
            bits.len(),
            t.elapsed().as_secs_f64() * 1e3
        );
    }
}
