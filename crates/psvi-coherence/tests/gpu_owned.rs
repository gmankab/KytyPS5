//! Class E (GPU-owned, fetch on first CPU read) through the process fault router, on the
//! portable class B mechanism (hashing), so it runs wherever class E exists: Linux (a memfd
//! mapped twice) and Windows (a pagefile-backed section mapped as two adjacent placeholder
//! views, like the emulator's guest memory, plus a fault-free alias view).
#![cfg(any(target_os = "linux", windows))]
#![allow(unsafe_code)]

use psvi_coherence::gpu_owned::GpuOwned;
use psvi_coherence::registry::{BMechanism, Class, Config, FrameDriver};
use psvi_coherence::signal;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

/// The router is process-wide: one test at a time.
static SERIAL: Mutex<()> = Mutex::new(());

fn read(addr: u64) -> u64 {
    unsafe { (*(addr as *const AtomicU64)).load(Ordering::Relaxed) }
}

fn write(addr: u64, v: u64) {
    unsafe { (*(addr as *const AtomicU64)).store(v, Ordering::Relaxed) };
}

/// The same `len` bytes twice: the guest view (on Windows two separately mapped views of
/// `len / 2` each, back to back) and a fault-free alias.
struct Double {
    guest: u64,
    alias: u64,
    len: usize,
    #[cfg(windows)]
    section: windows_sys::Win32::Foundation::HANDLE,
}

#[cfg(target_os = "linux")]
impl Double {
    fn new(len: usize) -> Self {
        unsafe {
            let fd = libc::memfd_create(c"psvi-e".as_ptr(), libc::MFD_CLOEXEC);
            assert!(fd >= 0);
            assert_eq!(libc::ftruncate(fd, len as i64), 0);
            let rw = libc::PROT_READ | libc::PROT_WRITE;
            let g = libc::mmap(std::ptr::null_mut(), len, rw, libc::MAP_SHARED, fd, 0);
            let a = libc::mmap(std::ptr::null_mut(), len, rw, libc::MAP_SHARED, fd, 0);
            libc::close(fd);
            assert!(g != libc::MAP_FAILED && a != libc::MAP_FAILED);
            Self {
                guest: g as u64,
                alias: a as u64,
                len,
            }
        }
    }
}

#[cfg(target_os = "linux")]
impl Drop for Double {
    fn drop(&mut self) {
        unsafe {
            libc::munmap(self.guest as *mut _, self.len);
            libc::munmap(self.alias as *mut _, self.len);
        }
    }
}

#[cfg(windows)]
impl Double {
    fn new(len: usize) -> Self {
        Self::with_guest_access(len, true)
    }

    /// `guest_rw == false` maps the guest views read-only (the constraint test).
    fn with_guest_access(len: usize, guest_rw: bool) -> Self {
        use windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MEM_PRESERVE_PLACEHOLDER, MEM_RELEASE,
            MEM_REPLACE_PLACEHOLDER, MEM_RESERVE, MEM_RESERVE_PLACEHOLDER, MapViewOfFile,
            MapViewOfFile3, PAGE_NOACCESS, PAGE_READONLY, PAGE_READWRITE, SEC_COMMIT,
            VirtualAlloc2, VirtualFree,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        let half = len / 2;
        assert_eq!(half % 65536, 0, "views are allocation-granularity aligned");
        unsafe {
            // A pagefile-backed section, as the emulator's guest memory.
            let section = CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                PAGE_READWRITE | SEC_COMMIT,
                (len as u64 >> 32) as u32,
                len as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null(), "CreateFileMappingW");
            // Guest: one placeholder split in two, each half replaced by its own view.
            let p = VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                len,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            );
            assert!(!p.is_null(), "VirtualAlloc2");
            assert_ne!(
                VirtualFree(p, half, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER),
                0,
                "split placeholder"
            );
            let prot = if guest_rw { PAGE_READWRITE } else { PAGE_READONLY };
            for i in 0..2 {
                let at = (p as usize + i * half) as *const _;
                let v = MapViewOfFile3(
                    section,
                    GetCurrentProcess(),
                    at,
                    (i * half) as u64,
                    half,
                    MEM_REPLACE_PLACEHOLDER,
                    prot,
                    std::ptr::null_mut(),
                    0,
                );
                assert_eq!(v.Value as usize, at as usize, "MapViewOfFile3 view {i}");
            }
            // The fault-free alias: a plain view of the whole section.
            let a = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, len);
            assert!(!a.Value.is_null(), "MapViewOfFile alias");
            Self {
                guest: p as u64,
                alias: a.Value as u64,
                len,
                section,
            }
        }
    }
}

#[cfg(windows)]
impl Drop for Double {
    fn drop(&mut self) {
        use windows_sys::Win32::Foundation::CloseHandle;
        use windows_sys::Win32::System::Memory::{MEMORY_MAPPED_VIEW_ADDRESS, UnmapViewOfFile};
        let half = self.len / 2;
        unsafe {
            for v in [self.guest, self.guest + half as u64, self.alias] {
                UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS {
                    Value: v as *mut _,
                });
            }
            CloseHandle(self.section);
        }
    }
}

/// "GPU data": word i of a fetched range = 0xE000 + i.
fn gpu_fill(r: std::ops::Range<u64>, dst: u64) {
    for i in 0..(r.end - r.start) / 8 {
        write(dst + i * 8, 0xE000 + i);
    }
}

/// Several readers fault on the same GPU-owned range at once: exactly one fetch, all see the
/// GPU's bytes; the fetched range becomes class B (stamped). On Windows the range spans the two
/// guest views (the protection change is split at the view boundary).
#[test]
fn fetch_on_read_routed() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let len = 256 << 10;
    let m = Double::new(len);
    let guest = m.guest;
    let mut d = FrameDriver::new(Config {
        window: guest..guest + len as u64,
        b_mechanism: BMechanism::Hash,
        coalesce_gap: 256 << 10,
    })
    .unwrap();
    let fetch_calls = Arc::new(AtomicU64::new(0));
    let fc = Arc::clone(&fetch_calls);
    d.enable_gpu_owned(
        m.alias as i64 - guest as i64,
        Box::new(move |r, dst| {
            fc.fetch_add(1, Ordering::Relaxed);
            gpu_fill(r, dst);
        }),
    );
    let router = signal::install().unwrap();
    let ids: Vec<_> = d
        .fault_hooks()
        .into_iter()
        .map(|h| router.add(h).unwrap())
        .collect();
    let c = d.coherence();
    // Four pages on each side of the middle (the view boundary on Windows).
    let mid = guest + (len / 2) as u64;
    let r = mid - 4 * 4096..mid + 4 * 4096;
    unsafe { d.declare(r.clone(), Class::E).unwrap() };
    let f0 = d.begin_frame().unwrap();
    assert!(!c.changed(r.clone(), f0.epoch));
    assert_eq!(c.class_of(r.start), Some(Class::E));
    let t0 = std::time::Instant::now();
    std::thread::scope(|s| {
        for k in 0..8u64 {
            let r = r.clone();
            s.spawn(move || {
                // Readers on both views.
                let i = k * 500;
                assert_eq!(read(r.start + i * 8), 0xE000 + i);
            });
        }
    });
    let dt = t0.elapsed();
    assert_eq!(fetch_calls.load(Ordering::Relaxed), 1, "exactly one fetch");
    // The whole range is accessible again and holds the GPU bytes.
    let words = (r.end - r.start) / 8;
    for i in [0, words / 2 - 1, words / 2, words - 1] {
        assert_eq!(read(r.start + i * 8), 0xE000 + i);
    }
    // A write fault fetches too (then the write lands).
    let w = guest + 4096..guest + 2 * 4096;
    unsafe { d.declare(w.clone(), Class::E).unwrap() };
    let t1 = std::time::Instant::now();
    write(w.start + 8, 7);
    let one = t1.elapsed();
    assert_eq!(fetch_calls.load(Ordering::Relaxed), 2);
    assert_eq!(read(w.start), 0xE000);
    assert_eq!(read(w.start + 8), 7);
    eprintln!("class E: 8 concurrent readers {dt:?}, one write fault+fetch(4 KiB) {one:?}");
    let f1 = d.begin_frame().unwrap();
    assert_eq!(f1.fetched.len(), 2, "{:?}", f1.fetched);
    assert_eq!(f1.arm_failures, 0);
    assert_eq!(c.class_of(r.start), Some(Class::B));
    assert_eq!(c.class_of(w.start), Some(Class::B));
    // Fetched ranges are stamped: caches re-read them.
    assert!(c.changed(r.clone(), f0.epoch));
    // And class B now tracks CPU writes (hashing).
    let f2 = d.begin_frame().unwrap();
    assert!(!c.changed(r.clone(), f2.epoch));
    write(r.start, 1);
    let f3 = d.begin_frame().unwrap();
    assert!(c.changed(r.clone(), f2.epoch));
    assert!(!c.changed(r.clone(), f3.epoch));
    for i in ids {
        router.remove(i);
    }
    drop(d);
}

/// Release gives a range back without fetching; marking twice the same slot fails cleanly.
#[test]
fn release_without_fetch() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let len = 128 << 10;
    let m = Double::new(len);
    let fetch_calls = Arc::new(AtomicU64::new(0));
    let fc = Arc::clone(&fetch_calls);
    let g = GpuOwned::new(
        m.alias as i64 - m.guest as i64,
        Box::new(move |r, dst| {
            fc.fetch_add(1, Ordering::Relaxed);
            gpu_fill(r, dst);
        }),
    );
    let router = signal::install().unwrap();
    let id = router.add(g.hook()).unwrap();
    write(m.alias, 5);
    let r = m.guest..m.guest + 8192;
    unsafe { g.mark(r.clone()).unwrap() };
    assert!(unsafe { g.mark(m.guest + 1..m.guest + 4096) }.is_err(), "unaligned");
    g.release(r.clone()).unwrap();
    assert!(g.release(r.clone()).is_err(), "not GPU-owned any more");
    // Accessible, the CPU's bytes untouched, no fetch.
    assert_eq!(read(m.guest), 5);
    write(m.guest + 8, 9);
    assert_eq!(read(m.alias + 8), 9);
    assert_eq!(fetch_calls.load(Ordering::Relaxed), 0);
    let mut fetched = Vec::new();
    g.take_fetched(&mut fetched);
    assert!(fetched.is_empty());
    // Marked again, then read: fetched; take_fetched hands it over once.
    unsafe { g.mark(r.clone()).unwrap() };
    assert_eq!(read(m.guest + 8), 0xE001);
    assert_eq!(g.counters(), (1, 1));
    g.take_fetched(&mut fetched);
    assert_eq!(fetched, vec![r.clone()]);
    fetched.clear();
    g.take_fetched(&mut fetched);
    assert!(fetched.is_empty());
    router.remove(id);
}

/// A guest view mapped without write access is refused (it could never be given back
/// read/write), and stays readable.
#[cfg(windows)]
#[test]
fn read_only_view_is_refused() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let m = Double::with_guest_access(128 << 10, false);
    let g = GpuOwned::new(m.alias as i64 - m.guest as i64, Box::new(gpu_fill));
    write(m.alias, 3);
    let e = unsafe { g.mark(m.guest..m.guest + 4096) };
    assert!(e.is_err(), "{e:?}");
    assert_eq!(read(m.guest), 3);
    // The slot was freed: a release finds nothing.
    assert!(g.release(m.guest..m.guest + 4096).is_err());
}
