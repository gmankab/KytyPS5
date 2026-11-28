//! The C interface between a host (the replay server, later KytyPS5) and a reloadable backend
//! library. Only plain `#[repr(C)]` data, function pointers and byte buffers cross it, so a
//! backend built separately (or reloaded at runtime) needs nothing but this module's layout and
//! [`ABI_VERSION`] to agree.
//!
//! Exported by the backend (all `extern "C"`, names fixed, see [`symbols`]):
//!
//! ```text
//! u32   psvi_backend_abi_version(void)
//! void* psvi_backend_create(const HostVTable* host, const u8* config, usize config_len)
//! void  psvi_backend_destroy(void* ctx)
//! i32   psvi_backend_feed(void* ctx, const u8* events, usize len)     // n * INTAKE_EVENT_BYTES
//! i32   psvi_backend_run(void* ctx)                                   // process all fed events
//! i64   psvi_backend_step(void* ctx, u64 max_events)                  // events processed, < 0 error
//! i32   psvi_backend_results(void* ctx, u8* out, usize cap, usize* needed)  // JSON bytes
//! i32   psvi_backend_reset(void* ctx)                                 // drop results and state
//! ```
//!
//! Rules both sides keep: the backend holds no state outside the context (no statics, no
//! thread-locals, no threads outliving `destroy`); the host keeps `HostVTable::ctx` and every
//! pointer it returns from `view` valid until `destroy` returns; strings and results are bytes
//! the receiver copies.

use std::ffi::c_void;

/// Bumped on any change of this module's layouts or of the exported functions.
/// 2: intake events carry `origin` in bytes 20..24 (reserved in 1); results JSON of the scan
/// pipeline.
pub const ABI_VERSION: u32 = 2;

/// Status codes (`i32` results).
pub mod status {
    pub const OK: i32 = 0;
    /// Bad argument (null pointer, malformed event bytes, config not understood).
    pub const BAD_ARG: i32 = -1;
    /// The output buffer is too small; `needed` holds the size.
    pub const TOO_SMALL: i32 = -2;
    /// The backend panicked; the context is poisoned and must be destroyed.
    pub const PANIC: i32 = -3;
    /// A stage failed; details in the results.
    pub const STAGE_ERROR: i32 = -4;
}

/// Host memory status codes returned by [`HostVTable`] callbacks.
pub mod mem_status {
    pub const OK: i32 = 0;
    pub const UNMAPPED: i32 = 1;
    pub const NOT_RECORDED: i32 = 2;
    pub const NOT_CONTIGUOUS: i32 = 3;
    pub const CORRUPT: i32 = 4;
}

/// Reads `len` bytes at guest `addr` as of event `seq` into `out`. Returns a [`mem_status`]
/// code; on failure `*fault_addr` (if non-null) receives the failing address.
pub type ReadFn = unsafe extern "C" fn(
    ctx: *const c_void,
    seq: u64,
    addr: u64,
    out: *mut u8,
    len: usize,
    fault_addr: *mut u64,
) -> i32;

/// Points `*out` at `len` contiguous bytes of guest `addr` as of `seq`, valid until the backend
/// context is destroyed, or returns `NOT_CONTIGUOUS` (the backend then uses `read`).
pub type ViewFn = unsafe extern "C" fn(
    ctx: *const c_void,
    seq: u64,
    addr: u64,
    len: usize,
    out: *mut *const u8,
    fault_addr: *mut u64,
) -> i32;

/// Logs a UTF-8 message.
pub type LogFn = unsafe extern "C" fn(ctx: *const c_void, msg: *const u8, len: usize);

/// What the host offers the backend.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct HostVTable {
    /// `size_of::<HostVTable>()` as the host saw it.
    pub size: u32,
    pub abi_version: u32,
    pub ctx: *const c_void,
    pub read: ReadFn,
    pub view: Option<ViewFn>,
    pub log: Option<LogFn>,
}

/// The exported symbol names (NUL-terminated for dynamic lookup).
pub mod symbols {
    pub const ABI_VERSION: &[u8] = b"psvi_backend_abi_version\0";
    pub const CREATE: &[u8] = b"psvi_backend_create\0";
    pub const DESTROY: &[u8] = b"psvi_backend_destroy\0";
    pub const FEED: &[u8] = b"psvi_backend_feed\0";
    pub const RUN: &[u8] = b"psvi_backend_run\0";
    pub const STEP: &[u8] = b"psvi_backend_step\0";
    pub const RESULTS: &[u8] = b"psvi_backend_results\0";
    pub const RESET: &[u8] = b"psvi_backend_reset\0";
}

pub type AbiVersionFn = unsafe extern "C" fn() -> u32;
pub type CreateFn = unsafe extern "C" fn(
    host: *const HostVTable,
    config: *const u8,
    config_len: usize,
) -> *mut c_void;
pub type DestroyFn = unsafe extern "C" fn(ctx: *mut c_void);
pub type FeedFn = unsafe extern "C" fn(ctx: *mut c_void, events: *const u8, len: usize) -> i32;
pub type RunFn = unsafe extern "C" fn(ctx: *mut c_void) -> i32;
pub type StepFn = unsafe extern "C" fn(ctx: *mut c_void, max_events: u64) -> i64;
pub type ResultsFn =
    unsafe extern "C" fn(ctx: *mut c_void, out: *mut u8, cap: usize, needed: *mut usize) -> i32;
pub type ResetFn = unsafe extern "C" fn(ctx: *mut c_void) -> i32;

/// Maps a host memory error to its [`mem_status`] code and fault address.
pub fn mem_error_code(e: &crate::MemError) -> (i32, u64) {
    use crate::MemError::*;
    match *e {
        Unmapped { addr } => (mem_status::UNMAPPED, addr),
        NotRecorded { addr } => (mem_status::NOT_RECORDED, addr),
        NotContiguous { addr } => (mem_status::NOT_CONTIGUOUS, addr),
        Corrupt(_) => (mem_status::CORRUPT, 0),
    }
}

/// The inverse of [`mem_error_code`].
pub fn mem_error_from_code(code: i32, addr: u64) -> crate::MemError {
    use crate::MemError::*;
    match code {
        mem_status::UNMAPPED => Unmapped { addr },
        mem_status::NOT_RECORDED => NotRecorded { addr },
        mem_status::NOT_CONTIGUOUS => NotContiguous { addr },
        c => Corrupt(format!("host memory status {c} at {addr:#x}")),
    }
}
