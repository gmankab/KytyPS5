//! userfaultfd write-protection in asynchronous mode + the `PAGEMAP_SCAN` ioctl (Linux >= 6.7).
//!
//! Registered ranges are write-protected per PTE (`UFFDIO_WRITEPROTECT`; unpopulated pages get
//! PTE markers). A write to a protected page is resolved **inside the kernel** (no message, no
//! signal, no handler thread): the PTE is made writable and loses its protection bit, which
//! `PAGEMAP_SCAN` reports as `PAGE_IS_WRITTEN`. One `PAGEMAP_SCAN` per registered range with
//! `PM_SCAN_WP_MATCHING` returns the written pages and write-protects them again atomically
//! (under the page-table lock), so no write is missed.
//!
//! Privileges: with `vm.unprivileged_userfaultfd = 0` (the default) an unprivileged process can
//! still create a userfaultfd with `UFFD_USER_MODE_ONLY`; asynchronous write-protect does not
//! deliver faults to user space at all, so the restriction (no handling of faults raised in
//! kernel mode) does not matter: kernel-mode writes (e.g. `read(2)` into guest memory) are
//! resolved by the kernel like user writes and reported. Without that flag the process needs
//! `CAP_SYS_PTRACE`, `vm.unprivileged_userfaultfd = 1`, or access to `/dev/userfaultfd`.
//!
//! Granularity: pages mapped by a transparent huge page are protected and reported per 2 MiB
//! (a scan over a whole huge PMD re-protects it as one), so one write reports 512 pages. Guest
//! memory backed by shmem/memfd is 4 KiB unless shmem THP is enabled; anonymous memory should
//! be `madvise(MADV_NOHUGEPAGE)` where precise reports matter.

// OS interface module: unsafe allowed for userfaultfd and PAGEMAP_SCAN ioctls; each block states its contract.
#![allow(unsafe_code)]

use crate::tracker::{CollectStats, TrackerKind, WriteTracker};
use crate::{Error, PAGE, Result, ranges::RangeSet};
use std::fs::File;
use std::ops::Range;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};

#[allow(dead_code)]
const SCAN_CHECK_WPASYNC: u64 = PM_SCAN_CHECK_WPASYNC;

const UFFD_API: u64 = 0xAA;
const UFFD_USER_MODE_ONLY: libc::c_int = 1;
const UFFDIO_API: libc::c_ulong = 0xc018aa3f;
const UFFDIO_REGISTER: libc::c_ulong = 0xc020aa00;
const UFFDIO_UNREGISTER: libc::c_ulong = 0x8010aa01;
const UFFDIO_WRITEPROTECT: libc::c_ulong = 0xc018aa06;
const UFFDIO_REGISTER_MODE_WP: u64 = 2;
const UFFDIO_WRITEPROTECT_MODE_WP: u64 = 1;
const UFFD_FEATURE_WP_HUGETLBFS_SHMEM: u64 = 1 << 12;
const UFFD_FEATURE_WP_UNPOPULATED: u64 = 1 << 13;
const UFFD_FEATURE_WP_ASYNC: u64 = 1 << 15;

const PAGEMAP_SCAN: libc::c_ulong = 0xc0606610;
const PAGE_IS_WPALLOWED: u64 = 1 << 0;
const PAGE_IS_WRITTEN: u64 = 1 << 1;
pub(crate) const PAGE_IS_SOFT_DIRTY: u64 = 1 << 7;
const PM_SCAN_WP_MATCHING: u64 = 1 << 0;
const PM_SCAN_CHECK_WPASYNC: u64 = 1 << 1;

#[repr(C)]
struct UffdioApi {
    api: u64,
    features: u64,
    ioctls: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct UffdioRange {
    start: u64,
    len: u64,
}

#[repr(C)]
struct UffdioRegister {
    range: UffdioRange,
    mode: u64,
    ioctls: u64,
}

#[repr(C)]
struct UffdioWriteprotect {
    range: UffdioRange,
    mode: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct PageRegion {
    pub start: u64,
    pub end: u64,
    pub categories: u64,
}

#[repr(C)]
#[derive(Default)]
pub(crate) struct PmScanArg {
    pub size: u64,
    pub flags: u64,
    pub start: u64,
    pub end: u64,
    pub walk_end: u64,
    pub vec: u64,
    pub vec_len: u64,
    pub max_pages: u64,
    pub category_inverted: u64,
    pub category_mask: u64,
    pub category_anyof_mask: u64,
    pub return_mask: u64,
}

/// One `PAGEMAP_SCAN` loop over `range` on the pagemap file; appends matching regions to `out`.
/// Returns the number of ioctls issued.
pub(crate) fn pagemap_scan(
    pagemap: &File,
    range: Range<u64>,
    flags: u64,
    category_mask: u64,
    return_mask: u64,
    buf: &mut [PageRegion],
    out: &mut Vec<Range<u64>>,
) -> Result<u64> {
    let mut cur = range.start;
    let mut calls = 0;
    while cur < range.end {
        let mut a = PmScanArg {
            size: std::mem::size_of::<PmScanArg>() as u64,
            flags,
            start: cur,
            end: range.end,
            vec: buf.as_mut_ptr() as u64,
            vec_len: buf.len() as u64,
            category_mask,
            return_mask,
            ..Default::default()
        };
        // SAFETY: `a` is a valid pm_scan_arg; `vec` points to `vec_len` writable page_regions.
        let n = unsafe { libc::ioctl(pagemap.as_raw_fd(), PAGEMAP_SCAN, &mut a) };
        calls += 1;
        if n < 0 {
            return Err(Error::Os("PAGEMAP_SCAN", std::io::Error::last_os_error()));
        }
        for r in &buf[..n as usize] {
            crate::ranges::push_page_run(out, r.start..r.end);
        }
        if a.walk_end <= cur {
            break;
        }
        cur = a.walk_end;
    }
    Ok(calls)
}

/// What the kernel granted.
#[derive(Clone, Copy, Debug)]
pub struct UffdInfo {
    /// Created with `UFFD_USER_MODE_ONLY` (the unprivileged path).
    pub user_mode_only: bool,
    /// Features returned by `UFFDIO_API`.
    pub features: u64,
    /// Write-protect of shmem/hugetlbfs pages available.
    pub shmem_wp: bool,
}

/// Asynchronous write-protect tracker.
pub struct UffdTracker {
    uffd: OwnedFd,
    pagemap: File,
    set: RangeSet,
    buf: Vec<PageRegion>,
    info: UffdInfo,
}

fn uffd_create(flags: libc::c_int) -> std::io::Result<OwnedFd> {
    // SAFETY: raw syscall with integer flags; a nonnegative result is a new fd we own.
    let fd = unsafe { libc::syscall(libc::SYS_userfaultfd, flags) };
    if fd < 0 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(unsafe { OwnedFd::from_raw_fd(fd as i32) })
}

impl UffdTracker {
    /// Opens a userfaultfd (unprivileged `UFFD_USER_MODE_ONLY` first) with asynchronous
    /// write-protect, and `/proc/self/pagemap`.
    pub fn new() -> Result<Self> {
        let base = libc::O_CLOEXEC | libc::O_NONBLOCK;
        let (uffd, umo) = match uffd_create(base | UFFD_USER_MODE_ONLY) {
            Ok(f) => (f, true),
            Err(e1) => match uffd_create(base) {
                Ok(f) => (f, false),
                Err(_) => return Err(Error::Os("userfaultfd", e1)),
            },
        };
        let try_api = |fd: &OwnedFd, features: u64| -> Option<u64> {
            let mut api = UffdioApi {
                api: UFFD_API,
                features,
                ioctls: 0,
            };
            // SAFETY: valid uffdio_api; UFFDIO_API is accepted once per fd, so a failed attempt
            // is retried on a fresh fd.
            let r = unsafe { libc::ioctl(fd.as_raw_fd(), UFFDIO_API, &mut api) };
            (r == 0).then_some(api.features)
        };
        let basic = UFFD_FEATURE_WP_ASYNC | UFFD_FEATURE_WP_UNPOPULATED;
        let (uffd, granted) = match try_api(&uffd, basic | UFFD_FEATURE_WP_HUGETLBFS_SHMEM) {
            Some(g) => (uffd, g),
            None => {
                let f = uffd_create(base | if umo { UFFD_USER_MODE_ONLY } else { 0 })
                    .map_err(|e| Error::Os("userfaultfd", e))?;
                let g = try_api(&f, basic).ok_or_else(|| {
                    Error::Os("UFFDIO_API (WP_ASYNC)", std::io::Error::last_os_error())
                })?;
                (f, g)
            }
        };
        if granted & UFFD_FEATURE_WP_ASYNC == 0 {
            return Err(Error::Unsupported(
                "UFFD_FEATURE_WP_ASYNC not granted".into(),
            ));
        }
        let pagemap = File::open("/proc/self/pagemap").map_err(|e| Error::Os("open pagemap", e))?;
        Ok(Self {
            uffd,
            pagemap,
            set: RangeSet::new(),
            buf: vec![PageRegion::default(); 4096],
            info: UffdInfo {
                user_mode_only: umo,
                features: granted,
                shmem_wp: granted & UFFD_FEATURE_WP_HUGETLBFS_SHMEM != 0,
            },
        })
    }

    pub fn info(&self) -> UffdInfo {
        self.info
    }

    /// Experiment hook: registers `range` for write-protect without arming it and without
    /// recording it in the tracked set.
    ///
    /// # Safety
    /// As [`WriteTracker::register`].
    pub unsafe fn register_vma_only(&mut self, range: Range<u64>) -> Result<()> {
        let mut reg = UffdioRegister {
            range: UffdioRange {
                start: range.start,
                len: range.end - range.start,
            },
            mode: UFFDIO_REGISTER_MODE_WP,
            ioctls: 0,
        };
        // SAFETY: valid argument; caller owns the range.
        if unsafe { libc::ioctl(self.uffd.as_raw_fd(), UFFDIO_REGISTER, &mut reg) } != 0 {
            return Err(Error::Os(
                "UFFDIO_REGISTER",
                std::io::Error::last_os_error(),
            ));
        }
        Ok(())
    }

    /// Experiment hook: (un)write-protects `range` (must be registered).
    pub fn set_writeprotect(&self, range: Range<u64>, on: bool) -> Result<()> {
        self.writeprotect(&range, on)
    }

    /// Experiment hook: one scan of `range` for written pages (optionally re-protecting them).
    /// Returns the number of ioctls.
    pub fn scan_written(
        &mut self,
        range: Range<u64>,
        wp_matching: bool,
        out: &mut Vec<Range<u64>>,
    ) -> Result<u64> {
        pagemap_scan(
            &self.pagemap,
            range,
            if wp_matching { PM_SCAN_WP_MATCHING } else { 0 },
            PAGE_IS_WRITTEN | PAGE_IS_WPALLOWED,
            PAGE_IS_WRITTEN,
            &mut self.buf,
            out,
        )
    }

    /// The written pages of `range`, write-protected again (as [`Self::scan_written`] with
    /// re-protection), through the kernel's fast path: with `PM_SCAN_WP_MATCHING` the kernel
    /// skips every VMA not registered for asynchronous write-protect by itself, so the category
    /// mask can be exactly `PAGE_IS_WRITTEN`, which selects the per-PTE loop that only tests the
    /// protection bit (measured ~4x faster than with `PAGE_IS_WPALLOWED` in the mask). Returns
    /// the ioctls issued.
    pub fn collect_written(&mut self, range: Range<u64>, out: &mut Vec<Range<u64>>) -> Result<u64> {
        pagemap_scan(
            &self.pagemap,
            range,
            PM_SCAN_WP_MATCHING,
            PAGE_IS_WRITTEN,
            PAGE_IS_WRITTEN,
            &mut self.buf,
            out,
        )
    }

    /// The mapped pages of `range` whose VMA is NOT registered for asynchronous write-protect
    /// (with any userfaultfd): appended to `out` as merged runs. Registered VMAs are skipped at
    /// VMA level (no page-table walk), holes between mappings report nothing, so on a range
    /// that is fully registered the call costs one ioctl. Used to find mappings that replaced a
    /// registered one (a new VMA does not inherit the registration). Returns the ioctls issued.
    pub fn scan_unregistered(&mut self, range: Range<u64>, out: &mut Vec<Range<u64>>) -> Result<u64> {
        let mut cur = range.start;
        let mut calls = 0;
        while cur < range.end {
            let mut a = PmScanArg {
                size: std::mem::size_of::<PmScanArg>() as u64,
                flags: 0,
                start: cur,
                end: range.end,
                vec: self.buf.as_mut_ptr() as u64,
                vec_len: self.buf.len() as u64,
                category_inverted: PAGE_IS_WPALLOWED,
                category_mask: PAGE_IS_WPALLOWED,
                return_mask: PAGE_IS_WPALLOWED,
                ..Default::default()
            };
            // SAFETY: `a` is a valid pm_scan_arg; `vec` points to `vec_len` writable page_regions.
            let n = unsafe { libc::ioctl(self.pagemap.as_raw_fd(), PAGEMAP_SCAN, &mut a) };
            calls += 1;
            if n < 0 {
                return Err(Error::Os("PAGEMAP_SCAN", std::io::Error::last_os_error()));
            }
            for r in &self.buf[..n as usize] {
                crate::ranges::push_page_run(out, r.start..r.end);
            }
            if a.walk_end <= cur {
                break;
            }
            cur = a.walk_end;
        }
        Ok(calls)
    }

    fn writeprotect(&self, r: &Range<u64>, on: bool) -> Result<()> {
        let mut wp = UffdioWriteprotect {
            range: UffdioRange {
                start: r.start,
                len: r.end - r.start,
            },
            mode: if on { UFFDIO_WRITEPROTECT_MODE_WP } else { 0 },
        };
        // SAFETY: valid argument; the range is registered with this uffd.
        if unsafe { libc::ioctl(self.uffd.as_raw_fd(), UFFDIO_WRITEPROTECT, &mut wp) } != 0 {
            return Err(Error::Os(
                "UFFDIO_WRITEPROTECT",
                std::io::Error::last_os_error(),
            ));
        }
        Ok(())
    }
}

impl WriteTracker for UffdTracker {
    fn kind(&self) -> TrackerKind {
        TrackerKind::UffdAsync
    }

    unsafe fn register(&mut self, range: Range<u64>) -> Result<()> {
        for part in self.set.missing(range.clone()) {
            let mut reg = UffdioRegister {
                range: UffdioRange {
                    start: part.start,
                    len: part.end - part.start,
                },
                mode: UFFDIO_REGISTER_MODE_WP,
                ioctls: 0,
            };
            // SAFETY: valid argument; the caller owns the range (trait contract).
            if unsafe { libc::ioctl(self.uffd.as_raw_fd(), UFFDIO_REGISTER, &mut reg) } != 0 {
                return Err(Error::Os(
                    "UFFDIO_REGISTER",
                    std::io::Error::last_os_error(),
                ));
            }
            self.writeprotect(&part, true)?;
            self.set.insert(part);
        }
        Ok(())
    }

    fn unregister(&mut self, range: Range<u64>) -> Result<()> {
        for part in self.set.remove(range) {
            let _ = self.writeprotect(&part, false);
            let mut r = UffdioRange {
                start: part.start,
                len: part.end - part.start,
            };
            // SAFETY: valid argument.
            if unsafe { libc::ioctl(self.uffd.as_raw_fd(), UFFDIO_UNREGISTER, &mut r) } != 0 {
                return Err(Error::Os(
                    "UFFDIO_UNREGISTER",
                    std::io::Error::last_os_error(),
                ));
            }
        }
        Ok(())
    }

    fn collect(&mut self, out: &mut Vec<Range<u64>>) -> Result<CollectStats> {
        let mut st = CollectStats::default();
        let first = out.len();
        let (Some(lo), Some(hi)) = (self.set.ranges().first(), self.set.ranges().last()) else {
            return Ok(st);
        };
        st.pages_scanned = self.set.len_bytes() / PAGE;
        // One scan over the whole span: requiring PAGE_IS_WPALLOWED (a per-VMA category) makes
        // the kernel skip every VMA not registered for asynchronous write-protect at VMA
        // granularity, so gaps cost nothing and there is one ioctl per 4096 dirty runs instead
        // of one per registered range (~1.7 us of fixed cost each, measured).
        let span = lo.start..hi.end;
        let mut tmp = Vec::new();
        st.syscalls += pagemap_scan(
            &self.pagemap,
            span,
            PM_SCAN_WP_MATCHING,
            PAGE_IS_WRITTEN | PAGE_IS_WPALLOWED,
            PAGE_IS_WRITTEN,
            &mut self.buf,
            &mut tmp,
        )?;
        // Only registered pages count (another userfaultfd user in the process would also
        // match; clip defensively).
        for r in tmp {
            for part in self.set.clip(r) {
                crate::ranges::push_page_run(out, part);
            }
        }
        st.dirty_pages = out[first..].iter().map(|r| (r.end - r.start) / PAGE).sum();
        Ok(st)
    }

    fn registered_bytes(&self) -> u64 {
        self.set.len_bytes()
    }
}
