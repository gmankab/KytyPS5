//! Page faults on the live path: the guest pages translated shaders read by pointer through the
//! page table (`psvi_backend::render::faults`) are found at every frame change, entered into the
//! arena for the frames that follow, and kept coherent with the CPU's writes.
//!
//! **When**: [`LiveFaults::frame_start`], right after the renderer began the new frame (the
//! arena's per-frame reset is done, no op is prepared). The fault bitmap is scanned, new pages
//! are admitted, and every remembered page the arena does not hold is entered (new ones; all of
//! them after an arena reset). As in the reference, the read that faulted returned zero; the
//! page is mapped for the work recorded afterwards: the next frame. The units of the frame that
//! ended may still run during the scan: a fault they raise later is found one frame later (and
//! see `DeviceHalf::take_page_faults` for the bit a non-atomic clear can lose).
//!
//! **Coherence** (a mapped page's GPU copy must follow CPU writes): an entered page is read
//! through [`LiveMemory`] like every other arena copy, so the memory's CPU-write source reports
//! writes to it and `LiveRender::apply_cpu_writes` hands them to the arena. On Windows that is
//! the page-protection tracker, on Linux asynchronous write-protect; their windows hold both
//! ranges guest pages can be in (the user range and the extended range at 0x0800_0000_0000:
//! `win_writes`, `lin_writes`). A page the source does not cover
//! ([`LiveMemory::writes_covered`]: the coherence audit's source (modes 2-4) ends at
//! 0x40_0000_0000, a tracker that never became active, no source at all) is *watched* instead:
//! [`Watched`] keeps its last content, and `LiveMemory::cpu_writes` compares it at every segment
//! and reports the pages that differ as written (16 KiB read and compared per watched page and
//! segment: the cost is in the report line, `refresh_ms`).
//!
//! **The frame that faulted** read zeros where the reference read zeros too, so what its ops
//! wrote from them is what the reference's GPU wrote. PSVI differs only where a guard refused
//! an op because of such words (a descriptor of zeros, an indirect count out of range): the
//! refused op's writes are tainted and, with the taint carried, stay tainted in later frames
//! until an op that rendered writes them again. That is kept exactly as it is: dropping the
//! taint of a faulted frame would let later frames read bytes no op wrote. Words the deferred
//! resolve read back in the faulted frame are not cached past their producer's next write (the
//! producer runs again in the next frame, with the pages mapped, and its writes are GPU-written
//! again), so nothing of them needs dropping. What is done here: the faulted frame is counted
//! and its line shows the refusals of that frame and the carried taint at the new frame's
//! start, so a run shows whether a fault left taint behind and how fast it heals.
//!
//! Switches: `PSVI_RENDER_PAGE_FAULTS=0` (off: the bitmap is not read, nothing is entered),
//! `PSVI_RENDER_FAULT_CAP_MIB` (cap of the entered pages, default 1024).

use std::collections::BTreeMap;

/// Guest pages whose CPU writes nobody reports: the content last seen is kept,
/// [`Self::changed`] reads the pages again and names the ones that differ. Costs a read and a
/// compare of every watched page per call, and one copy of each page.
#[derive(Clone, Debug, Default)]
pub struct Watched {
    seen: BTreeMap<u64, Box<[u8]>>,
    scratch: Vec<u8>,
}

impl Watched {
    pub fn len(&self) -> usize {
        self.seen.len()
    }

    pub fn is_empty(&self) -> bool {
        self.seen.is_empty()
    }

    pub fn bytes(&self) -> u64 {
        self.seen.values().map(|b| b.len() as u64).sum()
    }

    /// Reads a page in 4 KiB pieces (`read(address, out)`: false when unmapped; such a piece
    /// keeps what `out` held).
    fn read_page(p: u64, out: &mut [u8], read: &mut impl FnMut(u64, &mut [u8]) -> bool) {
        for (i, c) in out.chunks_mut(4096).enumerate() {
            let _ = read(p + i as u64 * 4096, c);
        }
    }

    /// Starts watching the `bytes` (a multiple of 4 KiB) at `page` with their content now
    /// (unmapped pieces as zeros, as the arena reads them). Call BEFORE the page's bytes are
    /// read for the GPU copy: a write between the two reads then shows as a change, not as a
    /// missed one. A page watched already keeps the content seen.
    pub fn watch(&mut self, page: u64, bytes: u64, mut read: impl FnMut(u64, &mut [u8]) -> bool) {
        if self.seen.contains_key(&page) {
            return;
        }
        let mut b = vec![0u8; bytes as usize].into_boxed_slice();
        Self::read_page(page, &mut b, &mut read);
        self.seen.insert(page, b);
    }

    /// Reads every watched page again: the pages whose content differs from the last seen one,
    /// as merged `[lo, hi)` ranges, ascending. A piece that became unmapped counts as unchanged
    /// (its GPU copy keeps the last content).
    pub fn changed(&mut self, mut read: impl FnMut(u64, &mut [u8]) -> bool) -> Vec<(u64, u64)> {
        let mut out: Vec<(u64, u64)> = Vec::new();
        for (&p, last) in &mut self.seen {
            self.scratch.clear();
            self.scratch.extend_from_slice(last);
            Self::read_page(p, &mut self.scratch, &mut read);
            if self.scratch[..] != last[..] {
                last.copy_from_slice(&self.scratch);
                let e = p + last.len() as u64;
                match out.last_mut() {
                    Some((_, hi)) if *hi == p => *hi = e,
                    _ => out.push((p, e)),
                }
            }
        }
        out
    }
}

#[cfg(feature = "render")]
pub use live::{LiveFaultStats, LiveFaults};

#[cfg(feature = "render")]
mod live {
    use crate::host::HostLog;
    use crate::memory::LiveMemory;
    use psvi_backend::render::Renderer;
    use psvi_backend::render::faults::{FaultStats, PageFaults};
    use psvi_record::bind::GuestRead;
    use std::time::Instant;

    /// Counters of the live fault handling (cumulative; the renderer's `FaultStats` has the
    /// page counts).
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct LiveFaultStats {
        /// Frame starts that looked at the bitmap, and their time (the scan; admitting and
        /// entering).
        pub scans: u64,
        pub scan_ns: u64,
        pub scan_max_ns: u64,
        pub enter_ns: u64,
        /// Frames whose scan found a fault (the frame before read zeros).
        pub fault_frames: u64,
        /// Frame starts where pages could not be entered because ops were prepared.
        pub enter_skipped: u64,
        /// Pages handed to the content watch (no CPU-write source covers them).
        pub watched: u64,
    }

    /// The decision of one frame start: what [`plan`] makes of a scan (no device involved).
    #[derive(Clone, Debug, Default, PartialEq, Eq)]
    pub struct Admitted {
        /// Pages remembered by this scan.
        pub new: Vec<u64>,
        /// Of those: pages the CPU-write source does not cover (to be watched before entering).
        pub watch: Vec<u64>,
        /// This scan's counts: known pages that faulted again, unmapped pages, pages over the cap.
        pub refaults: u64,
        pub unmapped: u64,
        pub over_cap: u64,
    }

    /// Admits a scan's pages into the remembered set and splits the new ones by write coverage.
    pub fn plan(
        pages: &mut psvi_backend::render::faults::FaultPages,
        faulted: &PageFaults,
        readable: impl FnMut(u64) -> bool,
        covered: impl Fn(u64, u64) -> bool,
    ) -> Admitted {
        let before = pages.stats;
        let new = pages.admit(&faulted.pages, readable);
        pages.stats.heap_rows += faulted.heap_rows.len() as u64;
        let n = pages.page_bytes();
        let watch = new.iter().copied().filter(|&p| !covered(p, p + n)).collect();
        let s = pages.stats;
        Admitted {
            new,
            watch,
            refaults: s.refaults - before.refaults,
            unmapped: s.unmapped - before.unmapped,
            over_cap: s.over_cap - before.over_cap,
        }
    }

    pub struct LiveFaults {
        on: bool,
        cap_set: bool,
        pub stats: LiveFaultStats,
        /// The counters at the last report line.
        last: (LiveFaultStats, FaultStats, (u64, u64, u64)),
        lines: u32,
        last_line: Instant,
        /// `over_cap` at the last cap warning (the next one comes when it doubled).
        cap_warned: u64,
        /// The renderer's refusals at the previous frame start.
        refused_mark: u64,
    }

    impl LiveFaults {
        pub fn from_env(log: HostLog) -> Self {
            let on = !std::env::var("PSVI_RENDER_PAGE_FAULTS").is_ok_and(|v| v == "0");
            if !on {
                log.line("PSVI-FAULTS: off (PSVI_RENDER_PAGE_FAULTS=0): pages shaders read by pointer outside the arena read zeros in every frame");
            }
            Self {
                on,
                cap_set: false,
                stats: LiveFaultStats::default(),
                last: Default::default(),
                lines: 0,
                last_line: Instant::now(),
                cap_warned: 0,
                refused_mark: 0,
            }
        }

        /// Frame change, after `Renderer::begin_frame(frame)` (no op prepared): see the module
        /// docs. `rd` reads guest memory as of intake event `seq` (the reads the arena makes).
        pub fn frame_start(
            &mut self,
            renderer: &mut Renderer<'_>,
            rd: &dyn GuestRead,
            mem: &LiveMemory,
            seq: u64,
            frame: u32,
            log: HostLog,
        ) {
            if !self.on {
                return;
            }
            if !self.cap_set {
                self.cap_set = true;
                if let Some(mib) = std::env::var("PSVI_RENDER_FAULT_CAP_MIB").ok().and_then(|v| v.parse::<u64>().ok()) {
                    renderer.fault_pages.set_cap_bytes(mib << 20);
                    log.line(&format!("PSVI-FAULTS: cap of the entered pages {mib} MiB (PSVI_RENDER_FAULT_CAP_MIB)"));
                }
            }
            let refused: u64 = renderer.lower.stats.refused.values().sum();
            let refused_in_frame = refused - std::mem::replace(&mut self.refused_mark, refused);
            let t = Instant::now();
            let Some(f) = renderer.take_page_faults() else {
                // No device, or no op bound the page table yet.
                return;
            };
            let scan_ns = t.elapsed().as_nanos() as u64;
            self.stats.scans += 1;
            self.stats.scan_ns += scan_ns;
            self.stats.scan_max_ns = self.stats.scan_max_ns.max(scan_ns);
            let t = Instant::now();
            let probe = |a: u64| {
                let mut b = [0u8; 1];
                rd.read(a, &mut b)
            };
            let adm = plan(&mut renderer.fault_pages, &f, probe, |lo, hi| mem.writes_covered(lo, hi));
            // Watched before the arena reads the page (a write in between shows as a change).
            let page = renderer.fault_pages.page_bytes();
            for &p in &adm.watch {
                mem.watch_page(seq, p, page);
            }
            self.stats.watched += adm.watch.len() as u64;
            if renderer.pending() > 0 && !renderer.fault_pages.is_empty() {
                self.stats.enter_skipped += 1;
            }
            let (extents, bytes) = renderer.ensure_fault_pages(rd);
            let enter_ns = t.elapsed().as_nanos() as u64;
            self.stats.enter_ns += enter_ns;
            if f.pages.is_empty() {
                return;
            }
            self.stats.fault_frames += 1;
            let st = renderer.fault_pages.stats;
            if st.over_cap > 0 && st.over_cap >= self.cap_warned.saturating_mul(2).max(1) {
                self.cap_warned = st.over_cap;
                log.line(&format!(
                    "PSVI-FAULTS: WARNING: the cap of the entered pages is reached ({} pages = {} MiB held): {} faulted pages so far were NOT entered and keep reading zeros (missing geometry); raise PSVI_RENDER_FAULT_CAP_MIB",
                    renderer.fault_pages.len(),
                    (renderer.fault_pages.len() as u64 * page) >> 20,
                    st.over_cap
                ));
            }
            // Every faulted frame for the first 32, then at most one line a second.
            if self.lines >= 32 && self.last_line.elapsed().as_secs_f64() < 1.0 {
                return;
            }
            self.lines += 1;
            self.last_line = Instant::now();
            let c = renderer.lower.carry_last;
            log.line(&format!(
                "PSVI-FAULTS: before frame {frame}: {} pages read zeros through the page table (first {:#x}, last {:#x}; heap rows {}): new={} known={} unmapped={} over_cap={} | entered for frame {frame} on: extents={} kib={} held_pages={} watched_new={} | scan_ms={:.2} enter_ms={:.2} | the faulted frame: refusals={} ; carried taint at this frame start: ranges={} kib={} images={}",
                f.pages.len(),
                f.pages.first().copied().unwrap_or(0),
                f.pages.last().copied().unwrap_or(0),
                f.heap_rows.len(),
                adm.new.len(),
                adm.refaults,
                adm.unmapped,
                adm.over_cap,
                extents,
                bytes >> 10,
                renderer.fault_pages.len(),
                adm.watch.len(),
                scan_ns as f64 / 1e6,
                enter_ns as f64 / 1e6,
                refused_in_frame,
                c.ranges,
                c.bytes >> 10,
                c.images,
            ));
        }

        /// The report line's part: the interval's faults and times, then totals.
        pub fn report(&mut self, renderer: &Renderer<'_>, mem: &LiveMemory) -> String {
            if !self.on {
                return " | faults off".into();
            }
            let (s, f, w) = (self.stats, renderer.fault_pages.stats, mem.watch_counts());
            let (ls, lf, lw) = std::mem::replace(&mut self.last, (s, f, w));
            let scans = (s.scans - ls.scans).max(1) as f64;
            format!(
                " | faults new={} entered={} known={} unmapped={} over_cap={} fault_frames={} scan_ms={:.2} scan_ms_max={:.2} enter_ms={:.2} refresh_ms={:.2} | faults total: pages={} mib={:.1} faults={} unmapped={} over_cap={} heap_rows={} extents={} extent_mib={:.1} enter_skipped={} | watch pages={} changed_pages={}",
                f.faults - lf.faults,
                f.entered - lf.entered,
                f.refaults - lf.refaults,
                f.unmapped - lf.unmapped,
                f.over_cap - lf.over_cap,
                s.fault_frames - ls.fault_frames,
                (s.scan_ns - ls.scan_ns) as f64 / 1e6 / scans,
                s.scan_max_ns as f64 / 1e6,
                (s.enter_ns - ls.enter_ns) as f64 / 1e6 / scans,
                (w.2 - lw.2) as f64 / 1e6,
                renderer.fault_pages.len(),
                (renderer.fault_pages.len() as u64 * renderer.fault_pages.page_bytes()) as f64 / 1048576.0,
                f.faults,
                f.unmapped,
                f.over_cap,
                f.heap_rows,
                f.extents,
                f.extent_bytes as f64 / 1048576.0,
                s.enter_skipped,
                w.0,
                w.1 - lw.1,
            )
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use psvi_backend::render::faults::FaultPages;

        const PAGE: u64 = 1 << 14;

        #[test]
        fn a_scan_splits_new_pages_by_write_coverage_and_counts_the_rest() {
            let mut fp = FaultPages::default();
            fp.set_cap_bytes(3 * PAGE);
            // The extended range is covered (the Windows tracker's second window), the page below
            // 0x2_0000_0000 is not; 0x804_0001_0000 is not mapped.
            let covered = |lo: u64, hi: u64| lo >= 0x800_0000_0000 && hi <= 0x880_0000_0000;
            let readable = |a: u64| !(0x804_0001_0000..0x804_0001_4000).contains(&a);
            let f = PageFaults {
                pages: vec![0x1_0000_4000, 0x804_0000_0000, 0x804_0000_4000, 0x804_0001_0000],
                heap_rows: vec![7],
            };
            let a = plan(&mut fp, &f, readable, covered);
            assert_eq!(a.new, vec![0x1_0000_4000, 0x804_0000_0000, 0x804_0000_4000]);
            assert_eq!(a.watch, vec![0x1_0000_4000]);
            assert_eq!((a.refaults, a.unmapped, a.over_cap), (0, 1, 0));
            assert_eq!(fp.stats.heap_rows, 1);
            // The next frame: a known page again (its bit was set by a unit that ran during the
            // scan), the unmapped page mapped by now but the cap of three pages is reached.
            let f = PageFaults { pages: vec![0x804_0000_0000, 0x804_0001_0000], heap_rows: vec![] };
            let a = plan(&mut fp, &f, |_| true, covered);
            assert!(a.new.is_empty() && a.watch.is_empty());
            assert_eq!((a.refaults, a.unmapped, a.over_cap), (1, 0, 1));
            assert_eq!((fp.len(), fp.stats.over_cap, fp.stats.entered), (3, 1, 3));
        }

        #[test]
        fn without_a_write_source_every_new_page_is_watched() {
            let mut fp = FaultPages::default();
            let f = PageFaults { pages: vec![0x804_0000_0000, 0x804_0000_4000], heap_rows: vec![] };
            let a = plan(&mut fp, &f, |_| true, |_, _| false);
            assert_eq!(a.watch, a.new);
            // A page entered before is not watched again by a later fault of it.
            let a = plan(&mut fp, &f, |_| true, |_, _| false);
            assert!(a.watch.is_empty());
            assert_eq!(a.refaults, 2);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    const PAGE: u64 = 1 << 14;

    /// Guest memory of the watch tests: bytes per 4 KiB page; an absent page is unmapped.
    fn reader(mem: &HashMap<u64, u8>) -> impl FnMut(u64, &mut [u8]) -> bool + '_ {
        |a, out| match mem.get(&(a & !0xfff)) {
            Some(v) => {
                out.fill(*v);
                true
            }
            None => false,
        }
    }

    #[test]
    fn watched_pages_report_a_change_once_and_merge_neighbours() {
        let mut mem: HashMap<u64, u8> = (0..12).map(|i| (0x4000 + i * 0x1000, 1u8)).collect();
        mem.insert(0x2_0000, 1);
        let mut w = Watched::default();
        for p in [0x4000, 0x8000, 0xc000, 0x2_0000] {
            w.watch(p, PAGE, reader(&mem));
        }
        assert_eq!((w.len(), w.bytes()), (4, 4 * PAGE));
        assert!(w.changed(reader(&mem)).is_empty());
        // One 4 KiB piece of page 0x4000 and one of 0x8000 change, and the far page.
        mem.insert(0x7000, 2);
        mem.insert(0x8000, 2);
        mem.insert(0x2_0000, 3);
        assert_eq!(w.changed(reader(&mem)), vec![(0x4000, 0xc000), (0x2_0000, 0x2_4000)]);
        assert!(w.changed(reader(&mem)).is_empty());
    }

    #[test]
    fn a_write_between_watch_and_the_copy_shows_as_a_change() {
        let mut mem: HashMap<u64, u8> = (0..4).map(|i| (0x4000 + i * 0x1000, 1u8)).collect();
        let mut w = Watched::default();
        w.watch(0x4000, PAGE, reader(&mem));
        // The CPU writes, then the arena reads the page (the newer bytes): the next compare
        // still reports it (one spurious refresh, never a missed write).
        mem.insert(0x5000, 9);
        assert_eq!(w.changed(reader(&mem)), vec![(0x4000, 0x8000)]);
    }

    #[test]
    fn an_unmapped_piece_reads_as_zero_first_and_as_unchanged_later() {
        let mut mem: HashMap<u64, u8> = [(0x4000u64, 5u8), (0x5000, 5)].into_iter().collect();
        let mut w = Watched::default();
        w.watch(0x4000, PAGE, reader(&mem));
        assert!(w.changed(reader(&mem)).is_empty());
        // The whole page goes away: nothing to refresh from.
        mem.clear();
        assert!(w.changed(reader(&mem)).is_empty());
        // It comes back with other content: a change.
        mem.insert(0x4000, 6);
        assert_eq!(w.changed(reader(&mem)), vec![(0x4000, 0x8000)]);
        // A second watch of a watched page keeps the content seen.
        w.watch(0x4000, PAGE, reader(&mem));
        assert_eq!(w.len(), 1);
    }
}
