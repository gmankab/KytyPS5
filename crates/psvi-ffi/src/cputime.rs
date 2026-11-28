//! CPU time of the calling thread. FFI edge (one libc call); `None` where unsupported.

#[cfg(unix)]
#[allow(unsafe_code)]
pub fn thread_cpu_ns() -> Option<u64> {
    let mut ts = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: `ts` is a valid, writable timespec; CLOCK_THREAD_CPUTIME_ID needs nothing else.
    let r = unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut ts) };
    (r == 0).then(|| ts.tv_sec as u64 * 1_000_000_000 + ts.tv_nsec as u64)
}

/// Windows fallback: no per-thread CPU clock wired up yet (GetThreadTimes would do); callers
/// report wall time inside the stage instead.
#[cfg(not(unix))]
pub fn thread_cpu_ns() -> Option<u64> {
    None
}
