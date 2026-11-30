//! Hardware counters of the calling thread (Linux perf_event, user space only): retired
//! instructions, cycles, L1 data-cache read misses, last-level cache misses. FFI edge (system
//! calls). Each counter is opened on its own, so a PMU that lacks one still gives the others;
//! `None` when perf_event_paranoid forbids it. Windows has no user-mode PMU access: only
//! `cycles` is filled there (QueryThreadCycleTime, user + kernel), the rest read 0; `None` on
//! other systems.
//!
//! These are what makes live and replay comparable without trusting wall time: the replay
//! server counts user-space instructions the same way (`psvi-replayd`'s `perf.rs`).

#![allow(unsafe_code)]

/// One reading (cumulative since open; a missing counter reads 0).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize)]
pub struct PerfSample {
    pub instructions: u64,
    pub cycles: u64,
    pub l1d_misses: u64,
    pub llc_misses: u64,
}

impl PerfSample {
    pub fn since(&self, b: &PerfSample) -> PerfSample {
        PerfSample {
            instructions: self.instructions.saturating_sub(b.instructions),
            cycles: self.cycles.saturating_sub(b.cycles),
            l1d_misses: self.l1d_misses.saturating_sub(b.l1d_misses),
            llc_misses: self.llc_misses.saturating_sub(b.llc_misses),
        }
    }
}

/// The counters of the thread that created it (read them on that thread only).
pub struct Perf {
    #[cfg(target_os = "linux")]
    fds: [i32; 4],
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
    pub const PERF_TYPE_HW_CACHE: u32 = 3;
    pub const HW_INSTRUCTIONS: u64 = 1;
    pub const HW_CPU_CYCLES: u64 = 0;
    pub const HW_CACHE_MISSES: u64 = 3;
    /// L1D (0) | READ (0 << 8) | MISS (1 << 16).
    pub const CACHE_L1D_READ_MISS: u64 = 1 << 16;
    pub const PERF_ATTR_SIZE_VER5: u32 = 112;
}

#[cfg(target_os = "linux")]
fn open(type_: u32, config: u64) -> i32 {
    let attr = sys::PerfEventAttr {
        type_,
        size: sys::PERF_ATTR_SIZE_VER5,
        config,
        sample_period: 0,
        sample_type: 0,
        read_format: 0,
        flags: (1 << 5) | (1 << 6), // enabled, exclude_kernel, exclude_hv
        wakeup_events: 0,
        bp_type: 0,
        config1: 0,
        config2: 0,
        rest: [0; 6],
    };
    // SAFETY: `attr` is a valid perf_event_attr of the declared size; pid 0 / cpu -1 = the
    // calling thread on any CPU; no group, no flags.
    let fd = unsafe {
        libc::syscall(
            libc::SYS_perf_event_open,
            &attr as *const sys::PerfEventAttr,
            0i32,
            -1i32,
            -1i32,
            0u64,
        )
    };
    i32::try_from(fd).unwrap_or(-1)
}

impl Perf {
    /// Opens the counters on the calling thread; `None` if not even the instruction counter
    /// opens.
    pub fn new() -> Option<Self> {
        #[cfg(target_os = "linux")]
        {
            let fds = [
                open(sys::PERF_TYPE_HARDWARE, sys::HW_INSTRUCTIONS),
                open(sys::PERF_TYPE_HARDWARE, sys::HW_CPU_CYCLES),
                open(sys::PERF_TYPE_HW_CACHE, sys::CACHE_L1D_READ_MISS),
                open(sys::PERF_TYPE_HARDWARE, sys::HW_CACHE_MISSES),
            ];
            if fds[0] < 0 {
                for fd in fds.into_iter().filter(|&f| f >= 0) {
                    // SAFETY: an fd this function opened.
                    unsafe { libc::close(fd) };
                }
                return None;
            }
            Some(Self { fds })
        }
        #[cfg(windows)]
        {
            crate::cputime::thread_cycles().map(|_| Self {})
        }
        #[cfg(not(any(target_os = "linux", windows)))]
        {
            None
        }
    }

    /// Reads all counters (one system call each).
    pub fn read(&self) -> PerfSample {
        #[cfg(target_os = "linux")]
        {
            let r = |fd: i32| -> u64 {
                if fd < 0 {
                    return 0;
                }
                let mut v = 0u64;
                // SAFETY: reading 8 bytes into a valid u64 from a perf fd we own.
                let n = unsafe { libc::read(fd, (&mut v as *mut u64).cast(), 8) };
                if n == 8 { v } else { 0 }
            };
            PerfSample {
                instructions: r(self.fds[0]),
                cycles: r(self.fds[1]),
                l1d_misses: r(self.fds[2]),
                llc_misses: r(self.fds[3]),
            }
        }
        #[cfg(not(target_os = "linux"))]
        {
            PerfSample {
                cycles: crate::cputime::thread_cycles().unwrap_or(0),
                ..PerfSample::default()
            }
        }
    }
}

impl Drop for Perf {
    fn drop(&mut self) {
        #[cfg(target_os = "linux")]
        for fd in self.fds.into_iter().filter(|&f| f >= 0) {
            // SAFETY: an fd this value owns, closed once.
            unsafe { libc::close(fd) };
        }
    }
}
