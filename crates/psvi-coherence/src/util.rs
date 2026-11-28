//! Small shared helpers: zero-initialised atomic tables, racy-safe page reads, per-thread CPU time.

// OS interface module: unsafe allowed for zero-initialised atomic tables, atomic reads of guest pages, clock/rusage/perf system calls; each block states its contract.
#![allow(unsafe_code)]

use std::sync::atomic::{AtomicU64, Ordering};

/// A table of `n` atomics, zero-initialised through `alloc_zeroed` (the OS hands out zero pages
/// lazily, so a large, mostly untouched table costs only the pages actually written).
pub fn zeroed_u64(n: usize) -> Box<[AtomicU64]> {
    if n == 0 {
        return Box::new([]);
    }
    let layout = std::alloc::Layout::array::<AtomicU64>(n).expect("table size overflows");
    // SAFETY: the layout has nonzero size; an all-zero bit pattern is a valid AtomicU64; the
    // pointer comes from the global allocator with this exact layout, which is what
    // Box<[AtomicU64]> deallocates with.
    unsafe {
        let p = std::alloc::alloc_zeroed(layout) as *mut AtomicU64;
        if p.is_null() {
            std::alloc::handle_alloc_error(layout);
        }
        Box::from_raw(std::ptr::slice_from_raw_parts_mut(p, n))
    }
}

/// Copies `out.len()` u64 words from `addr` with relaxed atomic loads (the memory may be written
/// concurrently by other threads; atomic loads keep that a defined data race).
///
/// # Safety
/// `addr .. addr + 8 * out.len()` must be mapped readable for the duration of the call and
/// 8-byte aligned.
pub unsafe fn read_words(addr: u64, out: &mut [u64]) {
    let p = addr as *const AtomicU64;
    for (i, w) in out.iter_mut().enumerate() {
        // SAFETY: caller guarantees the range is mapped, readable and aligned.
        *w = unsafe { (*p.add(i)).load(Ordering::Relaxed) };
    }
}

/// Hash of one 4 KiB page read with [`read_words`].
///
/// # Safety
/// As [`read_words`] for one page at `addr`.
pub unsafe fn hash_page(addr: u64) -> u64 {
    let mut buf = [0u64; 512];
    // SAFETY: forwarded contract.
    unsafe { read_words(addr, &mut buf) };
    let bytes: &[u8] =
        // SAFETY: a [u64; 512] is 4096 initialised bytes.
        unsafe { std::slice::from_raw_parts(buf.as_ptr() as *const u8, 4096) };
    xxhash_rust::xxh3::xxh3_64(bytes)
}

/// CPU time consumed by the calling thread, in nanoseconds (0 where unsupported).
pub fn thread_cpu_ns() -> u64 {
    #[cfg(unix)]
    {
        let mut ts = libc::timespec {
            tv_sec: 0,
            tv_nsec: 0,
        };
        // SAFETY: valid out pointer; CLOCK_THREAD_CPUTIME_ID is always available on Linux.
        let r = unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut ts) };
        if r == 0 {
            return ts.tv_sec as u64 * 1_000_000_000 + ts.tv_nsec as u64;
        }
        0
    }
    #[cfg(not(unix))]
    {
        0
    }
}

/// Minor page faults taken by the calling thread (0 where unsupported). On Linux this counts
/// the in-kernel write-protect faults of the asynchronous userfaultfd and soft-dirty modes.
pub fn thread_minor_faults() -> u64 {
    #[cfg(target_os = "linux")]
    {
        // SAFETY: zeroed rusage is valid; RUSAGE_THREAD is Linux-specific and valid here.
        let mut ru: libc::rusage = unsafe { std::mem::zeroed() };
        let r = unsafe { libc::getrusage(libc::RUSAGE_THREAD, &mut ru) };
        if r == 0 {
            return ru.ru_minflt as u64;
        }
        0
    }
    #[cfg(not(target_os = "linux"))]
    {
        0
    }
}

/// Hardware instruction and cycle counter of the calling thread (user + kernel), through
/// `perf_event_open`. Instructions are the load-independent cost measure: on a shared machine
/// (and next to game threads on SMT siblings) CPU time per instruction varies 1.5-1.7x.
pub struct PerfCounter {
    #[cfg(target_os = "linux")]
    fds: [i32; 2],
}

impl PerfCounter {
    /// Opens counters for the calling thread; `None` if perf events are not permitted.
    pub fn for_this_thread() -> Option<Self> {
        #[cfg(target_os = "linux")]
        {
            let open = |config: u64| -> i32 {
                // perf_event_attr: type u32 @0 (0 = hardware), size u32 @4, config u64 @8,
                // flags u64 @40 (bit 6 = exclude_hv). Zero elsewhere: counting, enabled.
                let mut attr = [0u64; 16];
                attr[0] = 128u64 << 32;
                attr[1] = config;
                attr[5] = 1 << 6;
                // SAFETY: perf_event_open with a valid 128-byte attr; pid 0 = this thread,
                // cpu -1 = any; the returned fd is owned and closed in Drop.
                unsafe {
                    libc::syscall(
                        libc::SYS_perf_event_open,
                        attr.as_ptr(),
                        0,
                        -1,
                        -1,
                        8u64, /* PERF_FLAG_FD_CLOEXEC */
                    ) as i32
                }
            };
            let i = open(1);
            if i < 0 {
                return None;
            }
            let c = open(0);
            Some(Self { fds: [i, c] })
        }
        #[cfg(not(target_os = "linux"))]
        {
            None
        }
    }

    /// (instructions, cycles) so far.
    pub fn read(&self) -> (u64, u64) {
        #[cfg(target_os = "linux")]
        {
            let rd = |fd: i32| -> u64 {
                if fd < 0 {
                    return 0;
                }
                let mut v = 0u64;
                // SAFETY: reading 8 bytes into a u64 from an owned perf fd.
                let n = unsafe { libc::read(fd, &mut v as *mut u64 as *mut libc::c_void, 8) };
                if n == 8 { v } else { 0 }
            };
            (rd(self.fds[0]), rd(self.fds[1]))
        }
        #[cfg(not(target_os = "linux"))]
        {
            (0, 0)
        }
    }
}

impl Drop for PerfCounter {
    fn drop(&mut self) {
        #[cfg(target_os = "linux")]
        for fd in self.fds {
            if fd >= 0 {
                // SAFETY: closing fds we own.
                unsafe { libc::close(fd) };
            }
        }
    }
}
