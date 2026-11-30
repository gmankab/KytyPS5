//! CPU time of the calling thread. FFI edge (one libc / Win32 call); `None` where unsupported.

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

/// Windows: user + kernel time from GetThreadTimes (as CLOCK_THREAD_CPUTIME_ID counts both).
/// The kernel charges it per scheduler tick, so it is coarse (~15.6 ms steps); per-call costs
/// should read [`thread_cycles`] instead.
#[cfg(windows)]
#[allow(unsafe_code)]
pub fn thread_cpu_ns() -> Option<u64> {
    use windows_sys::Win32::Foundation::FILETIME;
    use windows_sys::Win32::System::Threading::{GetCurrentThread, GetThreadTimes};
    let z = || FILETIME {
        dwLowDateTime: 0,
        dwHighDateTime: 0,
    };
    let (mut c, mut e, mut k, mut u) = (z(), z(), z(), z());
    // SAFETY: the pseudo-handle of the calling thread; four valid, writable FILETIMEs.
    let ok = unsafe { GetThreadTimes(GetCurrentThread(), &mut c, &mut e, &mut k, &mut u) };
    let t = |f: FILETIME| (u64::from(f.dwHighDateTime) << 32) | u64::from(f.dwLowDateTime);
    (ok != 0).then(|| (t(k) + t(u)) * 100)
}

#[cfg(not(any(unix, windows)))]
pub fn thread_cpu_ns() -> Option<u64> {
    None
}

/// Windows: CPU cycles charged to the calling thread (QueryThreadCycleTime; user + kernel, in
/// TSC ticks, exact rather than tick-sampled). `None` elsewhere (Linux reads perf_event).
#[cfg(windows)]
#[allow(unsafe_code)]
pub fn thread_cycles() -> Option<u64> {
    let mut v = 0u64;
    // SAFETY: the pseudo-handle of the calling thread; a valid, writable u64.
    let ok = unsafe {
        windows_sys::Win32::System::WindowsProgramming::QueryThreadCycleTime(
            windows_sys::Win32::System::Threading::GetCurrentThread(),
            &mut v,
        )
    };
    (ok != 0).then_some(v)
}

#[cfg(not(windows))]
pub fn thread_cycles() -> Option<u64> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spin(ms: u64) {
        let t = std::time::Instant::now();
        let mut x = 0u64;
        while t.elapsed() < std::time::Duration::from_millis(ms) {
            x = std::hint::black_box(x.wrapping_add(1));
        }
    }

    #[cfg(any(unix, windows))]
    #[test]
    fn cpu_time_advances_with_work_not_sleep() {
        let a = thread_cpu_ns().unwrap();
        spin(100);
        let b = thread_cpu_ns().unwrap();
        // At least half the spin is ours on a loaded machine; tick granularity is ~16 ms.
        assert!(b - a >= 50_000_000, "spin charged {} ns", b - a);
        std::thread::sleep(std::time::Duration::from_millis(100));
        let c = thread_cpu_ns().unwrap();
        assert!(c - b < 40_000_000, "sleep charged {} ns", c - b);
    }

    #[cfg(windows)]
    #[test]
    fn cycles_are_monotonic_and_per_thread() {
        let a = thread_cycles().unwrap();
        spin(20);
        let b = thread_cycles().unwrap();
        assert!(b > a);
        // A thread that only sleeps is charged far fewer cycles than our spin.
        let other = std::thread::spawn(|| {
            let a = thread_cycles().unwrap();
            std::thread::sleep(std::time::Duration::from_millis(20));
            thread_cycles().unwrap() - a
        })
        .join()
        .unwrap();
        assert!(other * 10 < b - a, "sleeper {other} vs spinner {}", b - a);
    }
}
