//! The C layouts of the interface (mirrored by hand in `include/psvi_ffi.h`; the layout tests in
//! this module and the header's static asserts keep both in step).
//!
//! The emulator hands PSVI the backend's own host description, `psvi_host::abi::HostVTable`:
//! a guest read callback, an optional zero-copy view callback and an optional log sink. The
//! same table is what the replay server gives the backend, so the live path and the replay
//! path drive the pipeline through the same memory adapter (`psvi_backend::ffi::VtTimeline`).
//! Everything else crosses as plain integers.

pub use psvi_host::abi::HostVTable;

/// Bumped on any change of this module's layouts or of the exported functions.
/// 2: `psvi_ffi_create` takes `psvi_host::abi::HostVTable` (read with event seq and fault
/// address, optional view); `psvi_ffi_set_option`; counters grew (wakes, parks, perf).
/// 3: drive mode: `psvi_ffi_create(host, drive, config, len)` takes the emulator's
/// `PsviDriveVTable` (label / memory writes, clock, interrupts, flips, safe-for-rendering);
/// `psvi_ffi_attach_window` (presentation into the emulator's window).
/// 4: coherence: `psvi_ffi_lock_ring` (dynamic-resource lock ring), `psvi_ffi_mem_region`
/// (guest range census), `psvi_ffi_fault` (the emulator's fault handler asks PSVI first).
/// 5 (additive): `psvi_ffi_shader_record` (the full registration record: user-data header, input
/// semantics, scratch size) and drive table version 2 (`flip_buffer`: the display buffer behind a
/// flip). Version-1 drive tables are still accepted (a v5 host passes one to a v4 library).
pub const FFI_ABI_VERSION: u32 = 5;

/// `PsviPhysRange` (interface v5): one guest mapping of direct (physical) memory, for the memory
/// identity of aliased guest memory (`psvi_ir::alias::AliasMap`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PsviPhysRange {
    pub va: u64,
    pub len: u64,
    /// Offset in direct memory.
    pub phys: u64,
    pub prot: u32,
    pub memory_type: u32,
}

/// `PsviShaderRecord` (interface v5): a shader registration as `sceAgcCreateShader` saw it.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PsviShaderRecord {
    pub size: u32,
    pub shader_type: u32,
    pub code_address: u64,
    /// Guest pointer to the `ShaderUserData` header (0: none).
    pub user_data: u64,
    pub input_semantics: u64,
    pub num_input_semantics: u32,
    pub code_size_bytes: u32,
    pub scratch_size_dwords: u32,
    pub reserved: u32,
}

/// Status codes of the `i32` results.
pub mod status {
    pub const OK: i32 = 0;
    pub const BAD_ARG: i32 = -1;
    /// The output buffer is too small; `needed` holds the size.
    pub const TOO_SMALL: i32 = -2;
    /// A Rust panic was caught at the boundary.
    pub const PANIC: i32 = -3;
    /// `psvi_ffi_set_option`: the name is not an option.
    pub const UNKNOWN_OPTION: i32 = -5;
}

/// Event kinds as they appear in the queue (the values of `psvi_host::EventKind::raw`).
pub mod kind {
    pub const SUBMIT: u16 = 1;
    pub const COMPUTE_SUBMIT: u16 = 2;
    pub const RELEASE: u16 = 3;
    pub const FLIP: u16 = 4;
    pub const SUSPEND_POINT: u16 = 5;
    pub const SHADER: u16 = 6;
    /// Interface v4: a guest memory event (`psvi_ffi_mem_event`) in the ordered stream; `queue`
    /// holds the event kind (1 unmap, 2 streamed data landed, 3 AMPR commit / unmap), `addr` and
    /// `dwords` the range. Consumed by the scan thread before the backend sees the batch.
    pub const MEM_EVENT: u16 = 0x40;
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
    /// Wall time inside the pipeline.
    pub scan_busy_ns: u64,
    /// Release-to-scan-done lag, maximum.
    pub lag_us_max: u64,
    /// Hooks that woke the parked scan thread (each one system call on a game thread).
    pub wakes: u64,
    /// Times the scan thread parked on an empty queue.
    pub parks: u64,
    /// User-space instructions retired by the scan thread (0 without a PMU counter).
    pub scan_instructions: u64,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layouts_match_the_header() {
        // Keep in step with include/psvi_ffi.h.
        assert_eq!(std::mem::size_of::<HostVTable>(), 40);
        assert_eq!(std::mem::align_of::<HostVTable>(), 8);
        assert_eq!(std::mem::size_of::<PsviFfiCounters>(), 24 * 8);
        assert_eq!(std::mem::size_of::<PsviShaderRecord>(), 48);
        assert_eq!(std::mem::size_of::<PsviPhysRange>(), 32);
        assert_eq!(kind::RELEASE, psvi_host::EventKind::Release.raw());
        assert_eq!(kind::SHADER, psvi_host::EventKind::ShaderRegistration.raw());
        assert_eq!(
            kind::SUSPEND_POINT,
            psvi_host::EventKind::SuspendPoint.raw()
        );
    }
}
