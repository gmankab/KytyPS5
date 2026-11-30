//! Per-thread CPU time, (Linux) user-space instruction counts and (Windows) cycle counts of
//! the calling thread.

#![allow(unsafe_code)]

use std::time::{Duration, Instant};

/// CPU time of the calling thread, if the platform offers it.
pub fn thread_cpu_time() -> Option<Duration> {
    #[cfg(unix)]
    {
        let mut ts = libc::timespec {
            tv_sec: 0,
            tv_nsec: 0,
        };
        // SAFETY: `ts` is a valid timespec to write; CLOCK_THREAD_CPUTIME_ID takes no other input.
        let r = unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut ts) };
        if r == 0 {
            return Some(Duration::new(ts.tv_sec as u64, ts.tv_nsec as u32));
        }
        None
    }
    #[cfg(windows)]
    {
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
        // User + kernel in 100 ns units, charged per scheduler tick (coarse: ~15.6 ms steps).
        (ok != 0).then(|| Duration::from_nanos((t(k) + t(u)) * 100))
    }
    #[cfg(not(any(unix, windows)))]
    {
        None
    }
}

/// Cycles charged to the calling thread where the OS counts them without a PMU (Windows
/// QueryThreadCycleTime: user + kernel, TSC ticks, exact rather than tick-sampled).
pub fn thread_cycles() -> Option<u64> {
    #[cfg(windows)]
    {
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
    {
        None
    }
}

/// Counts retired user-space instructions and (when available) user-space core cycles of the
/// calling thread (perf_event, Linux only).
pub struct InstructionCounter {
    #[cfg(target_os = "linux")]
    fd: i32,
    /// Cycle counter fd, -1 if unavailable.
    #[cfg(target_os = "linux")]
    cycles_fd: i32,
}

#[cfg(target_os = "linux")]
mod sys {
    /// `struct perf_event_attr` up to PERF_ATTR_SIZE_VER5 (112 bytes), padded to 128.
    #[repr(C)]
    pub struct PerfEventAttr {
        pub type_: u32,
        pub size: u32,
        pub config: u64,
        pub sample_period: u64,
        pub sample_type: u64,
        pub read_format: u64,
        /// Bitfield: disabled (0), inherit (1), pinned (2), exclusive (3), exclude_user (4),
        /// exclude_kernel (5), exclude_hv (6), ...
        pub flags: u64,
        pub wakeup_events: u32,
        pub bp_type: u32,
        pub config1: u64,
        pub config2: u64,
        pub rest: [u64; 6],
    }
    pub const PERF_TYPE_HARDWARE: u32 = 0;
    pub const PERF_COUNT_HW_CPU_CYCLES: u64 = 0;
    pub const PERF_COUNT_HW_INSTRUCTIONS: u64 = 1;
    pub const PERF_ATTR_SIZE_VER5: u32 = 112;
    pub const IOC_ENABLE: u64 = 0x2400;
    pub const IOC_DISABLE: u64 = 0x2401;
    pub const IOC_RESET: u64 = 0x2403;
}

impl InstructionCounter {
    /// `None` when counting is unavailable (other OS, perf_event_paranoid, no PMU access).
    pub fn new() -> Option<Self> {
        #[cfg(target_os = "linux")]
        {
            let fd = Self::open(sys::PERF_COUNT_HW_INSTRUCTIONS)?;
            let cycles_fd = Self::open(sys::PERF_COUNT_HW_CPU_CYCLES).unwrap_or(-1);
            Some(Self { fd, cycles_fd })
        }
        #[cfg(not(target_os = "linux"))]
        {
            None
        }
    }

    #[cfg(target_os = "linux")]
    fn open(config: u64) -> Option<i32> {
        {
            let mut attr: sys::PerfEventAttr = sys::PerfEventAttr {
                type_: sys::PERF_TYPE_HARDWARE,
                size: sys::PERF_ATTR_SIZE_VER5,
                config,
                sample_period: 0,
                sample_type: 0,
                read_format: 0,
                flags: (1 << 0) | (1 << 5) | (1 << 6), // disabled, exclude_kernel, exclude_hv
                wakeup_events: 0,
                bp_type: 0,
                config1: 0,
                config2: 0,
                rest: [0; 6],
            };
            // SAFETY: perf_event_open reads `attr` (valid, zero-padded beyond `size`); pid 0 =
            // this thread, cpu -1 = any, no group, no flags. It returns an fd or -1.
            let fd = unsafe {
                libc::syscall(
                    libc::SYS_perf_event_open,
                    &mut attr as *mut sys::PerfEventAttr,
                    0i32,
                    -1i32,
                    -1i32,
                    0u64,
                )
            };
            if fd < 0 {
                return None;
            }
            Some(fd as i32)
        }
    }

    /// Starts free-running counting (for [`Self::read`]).
    pub fn start(&mut self) {
        #[cfg(target_os = "linux")]
        // SAFETY: `fd` is our perf event fd; these ioctls take no argument.
        unsafe {
            libc::ioctl(self.fd, sys::IOC_RESET as _, 0);
            libc::ioctl(self.fd, sys::IOC_ENABLE as _, 0);
        }
    }

    /// The running instruction count since [`Self::start`] (counting continues).
    pub fn read(&self) -> Option<u64> {
        #[cfg(target_os = "linux")]
        {
            let mut count = 0u64;
            // SAFETY: `fd` is our perf event fd; `read` writes 8 bytes into `count`.
            let n = unsafe { libc::read(self.fd, (&mut count as *mut u64).cast(), 8) };
            (n == 8).then_some(count)
        }
        #[cfg(not(target_os = "linux"))]
        {
            None
        }
    }

    /// Instructions and cycles retired while `f` ran on this thread.
    pub fn measure<T>(&mut self, f: impl FnOnce() -> T) -> (T, Option<u64>, Option<u64>) {
        #[cfg(target_os = "linux")]
        {
            let fds = [self.fd, self.cycles_fd];
            for fd in fds.iter().filter(|&&fd| fd >= 0) {
                // SAFETY: `fd` is our perf event fd; these ioctls take no argument.
                unsafe {
                    libc::ioctl(*fd, sys::IOC_RESET as _, 0);
                    libc::ioctl(*fd, sys::IOC_ENABLE as _, 0);
                }
            }
            let v = f();
            let read = |fd: i32| -> Option<u64> {
                if fd < 0 {
                    return None;
                }
                let mut count = 0u64;
                // SAFETY: as above; `read` writes 8 bytes into `count`.
                let n = unsafe {
                    libc::ioctl(fd, sys::IOC_DISABLE as _, 0);
                    libc::read(fd, (&mut count as *mut u64).cast(), 8)
                };
                (n == 8).then_some(count)
            };
            let i = read(self.fd);
            let c = read(self.cycles_fd);
            (v, i, c)
        }
        #[cfg(not(target_os = "linux"))]
        {
            (f(), None, None)
        }
    }
}

impl Drop for InstructionCounter {
    fn drop(&mut self) {
        #[cfg(target_os = "linux")]
        // SAFETY: closing our own fd once.
        unsafe {
            libc::close(self.fd);
            if self.cycles_fd >= 0 {
                libc::close(self.cycles_fd);
            }
        }
    }
}

/// Wall, CPU and instructions of one measured call.
#[derive(Clone, Copy, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Sample {
    pub wall_ns: u64,
    pub cpu_ns: Option<u64>,
    pub instructions: Option<u64>,
    #[serde(default)]
    pub cycles: Option<u64>,
}

/// Measures `f` on the calling thread.
pub fn measure<T>(counter: Option<&mut InstructionCounter>, f: impl FnOnce() -> T) -> (T, Sample) {
    let c0 = thread_cpu_time();
    let y0 = thread_cycles();
    let t0 = Instant::now();
    let (v, instructions, cycles) = match counter {
        Some(c) => c.measure(f),
        None => (f(), None, None),
    };
    let wall_ns = t0.elapsed().as_nanos() as u64;
    let cycles = cycles.or_else(|| Some(thread_cycles()?.saturating_sub(y0?)));
    let cpu_ns = match (c0, thread_cpu_time()) {
        (Some(a), Some(b)) => Some(b.saturating_sub(a).as_nanos() as u64),
        _ => None,
    };
    (
        v,
        Sample {
            wall_ns,
            cpu_ns,
            instructions,
            cycles,
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(any(unix, windows))]
    #[test]
    fn measure_reports_cpu_time_of_work() {
        let (_, s) = measure(None, || {
            let t = Instant::now();
            let mut x = 0u64;
            while t.elapsed() < Duration::from_millis(100) {
                x = std::hint::black_box(x.wrapping_add(1));
            }
        });
        let cpu = s.cpu_ns.expect("thread CPU time");
        assert!(cpu >= 50_000_000 && cpu <= s.wall_ns + 20_000_000, "{s:?}");
        #[cfg(windows)]
        assert!(s.cycles.expect("thread cycles") > 10_000_000, "{s:?}");
    }
}
