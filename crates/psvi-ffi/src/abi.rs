//! The C layouts of the interface (mirrored by hand in `include/psvi_ffi.h`; the layout tests in
//! this module and the header's static asserts keep both in step).
//!
//! The emulator hands PSVI a [`PsviFfiHost`]: one fault-free guest read callback and an optional
//! log sink. Everything else crosses as plain integers.

use std::ffi::c_void;

/// Bumped on any change of this module's layouts or of the exported functions.
pub const FFI_ABI_VERSION: u32 = 1;

/// Status codes of the `i32` results.
pub mod status {
    pub const OK: i32 = 0;
    pub const BAD_ARG: i32 = -1;
    /// The output buffer is too small; `needed` holds the size.
    pub const TOO_SMALL: i32 = -2;
    /// A Rust panic was caught at the boundary.
    pub const PANIC: i32 = -3;
}

/// Event kinds as they appear in the queue (the values of `psvi_host::EventKind::raw`).
pub mod kind {
    pub const SUBMIT: u16 = 1;
    pub const COMPUTE_SUBMIT: u16 = 2;
    pub const RELEASE: u16 = 3;
    pub const FLIP: u16 = 4;
    pub const SUSPEND_POINT: u16 = 5;
    pub const SHADER: u16 = 6;
}

/// Reads `len` bytes of guest memory at `addr` into `out`. Returns 0 on success, non-zero when
/// the range is not readable. MUST NOT fault and MUST NOT block on the emulator's GPU thread:
/// in KytyPS5 this is `LibKernel::Memory::TryReadBacking`, a lock-free copy through the backing
/// alias that the GPU page tracker never protects (E1 §5.3, §6.1). Called only on PSVI's own
/// thread, never on a game thread.
pub type ReadFn =
    unsafe extern "C" fn(ctx: *const c_void, addr: u64, out: *mut u8, len: usize) -> i32;

/// Writes one UTF-8 line (no trailing newline) to the emulator's log.
pub type LogFn = unsafe extern "C" fn(ctx: *const c_void, msg: *const u8, len: usize);

/// What the emulator offers.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct PsviFfiHost {
    /// `sizeof(PsviFfiHost)` as the host saw it.
    pub size: u32,
    /// [`FFI_ABI_VERSION`] as the host saw it.
    pub abi_version: u32,
    pub ctx: *const c_void,
    pub read: Option<ReadFn>,
    pub log: Option<LogFn>,
}

/// A snapshot of the counters (cumulative since create).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PsviFfiCounters {
    /// Events accepted by the hooks into the queue.
    pub events_enqueued: u64,
    /// Events the hooks dropped because the queue was full or closed.
    pub events_dropped: u64,
    /// Events the scan thread finished.
    pub events_processed: u64,
    /// Events waiting in the queue right now.
    pub queue_depth: u64,
    /// Largest queue depth seen by the scan thread.
    pub queue_depth_max: u64,
    pub frames: u64,
    pub releases: u64,
    pub segments: u64,
    pub draws: u64,
    pub dispatches: u64,
    pub unsupported_ops: u64,
    pub unknown_opcodes: u64,
    pub releases_unmatched: u64,
    pub segment_errors: u64,
    pub resyncs: u64,
    /// Sampled hook cost on the game thread.
    pub hook_samples: u64,
    pub hook_ns_total: u64,
    pub hook_ns_max: u64,
    /// CPU time of the scan thread (0 where the platform cannot tell).
    pub scan_thread_cpu_ns: u64,
    /// Wall time inside the scan stage.
    pub scan_busy_ns: u64,
    /// Release-to-scan-done lag, maximum.
    pub lag_us_max: u64,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layouts_match_the_header() {
        // Keep in step with include/psvi_ffi.h.
        assert_eq!(std::mem::size_of::<PsviFfiHost>(), 32);
        assert_eq!(std::mem::align_of::<PsviFfiHost>(), 8);
        assert_eq!(std::mem::size_of::<PsviFfiCounters>(), 21 * 8);
        assert_eq!(kind::RELEASE, psvi_host::EventKind::Release.raw());
        assert_eq!(kind::SHADER, psvi_host::EventKind::ShaderRegistration.raw());
        assert_eq!(
            kind::SUSPEND_POINT,
            psvi_host::EventKind::SuspendPoint.raw()
        );
    }
}
