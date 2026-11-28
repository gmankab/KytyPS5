//! Small shared helpers: zero-initialised atomic tables, racy-safe page reads, per-thread CPU time.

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
