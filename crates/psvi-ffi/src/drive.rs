//! "PSVI drives" (interface version 3): the emulator's command processor does not run for the
//! title's submissions; PSVI walks the released stream (scan), resolves the non-draw ops and
//! executes what the guest observes through the complete stage
//! (`psvi_backend::complete::CompleteStage`). With null rendering a batch completes as soon as
//! it is scanned, so this exercises the whole guest-facing sync contract (labels, memory
//! writes, timer queries, flips, waits) with PSVI alone providing it.
//!
//! The emulator side is [`DriveVTable`]: guest-visible effects go back through it (label writes,
//! memory writes, interrupts, flips, "safe for rendering"); guest memory is read through the
//! same host table the scan uses. FFI edge: the callbacks are foreign code.

#![allow(unsafe_code)]

use crate::memory::LiveMemory;
use psvi_backend::complete::CompleteHost;
use psvi_host::{GuestSync, MemError, MemoryTimeline};
use psvi_ir::resolved::FlipRequest;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Version of [`DriveVTable`].
pub const DRIVE_TABLE_VERSION: u32 = 1;

/// Writes a label of `bytes` (4 or 8) at `addr`. Returns 0 on success.
pub type WriteLabelFn = unsafe extern "C" fn(ctx: *const c_void, addr: u64, value: u64, bytes: u32) -> i32;
/// Wakes guest threads parked on `addr` (optional).
pub type WakeFn = unsafe extern "C" fn(ctx: *const c_void, addr: u64);
/// Writes `len` bytes at guest `addr`. Returns 0 on success.
pub type WriteFn = unsafe extern "C" fn(ctx: *const c_void, addr: u64, data: *const u8, len: usize) -> i32;
/// The GPU reference clock.
pub type ClockFn = unsafe extern "C" fn(ctx: *const c_void) -> u64;
/// An end-of-pipe interrupt (optional).
pub type InterruptFn = unsafe extern "C" fn(ctx: *const c_void, queue: u32, context_id: u32);
/// A flip reached completion.
pub type FlipFn = unsafe extern "C" fn(
    ctx: *const c_void,
    queue: u32,
    handle: u32,
    buffer_index: i32,
    flip_mode: u32,
    flip_arg: u64,
);
/// "Safe for rendering" for the buffer whose label is at `label` (0 = none): returns 1 when safe.
/// May block (the reference command processor blocks there too).
pub type WaitFlipFn = unsafe extern "C" fn(ctx: *const c_void, buffer_index: i32, label: u64) -> i32;

/// The emulator's side of "PSVI drives" (mirrored in `include/psvi_ffi.h` as `PsviDriveVTable`).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct DriveVTable {
    pub size: u32,
    pub version: u32,
    pub ctx: *const c_void,
    pub write_label: WriteLabelFn,
    pub wake: Option<WakeFn>,
    pub write: WriteFn,
    pub gpu_clock: ClockFn,
    pub interrupt: Option<InterruptFn>,
    pub flip: FlipFn,
    pub wait_flip_done: WaitFlipFn,
}

/// Flip bookkeeping PSVI keeps for itself (what the window presenter needs).
#[derive(Default)]
pub struct FlipMirror {
    pub count: AtomicU64,
    pub last_index: AtomicU64,
    pub last_arg: AtomicU64,
}

/// Host-side counters the emulator reports (`psvi_ffi_host_counter`).
pub mod host_counter {
    /// Cumulative guest usleep(1000) calls (command-chunk pool ran dry).
    pub const POOL_STALLS: usize = 0;
    pub const COUNT: usize = 8;
}

/// The drive host: the emulator's callbacks plus the live guest memory for reads.
pub struct DriveHost {
    vt: DriveVTable,
    mem: std::sync::Arc<LiveMemory>,
    pub flips: std::sync::Arc<FlipMirror>,
    /// The presenter into the emulator's window (`psvi_ffi_attach_window`), fed at each flip.
    pub window: std::sync::OnceLock<psvi_window::WindowPresenter>,
    /// The latest per-frame figures for the diagnostic frame (written by the scan thread).
    pub diag: std::sync::Mutex<psvi_window::DiagFrame>,
    flip_clock: std::sync::Mutex<(Option<std::time::Instant>, f32, u64, u64)>,
    pub host_counters: [AtomicU64; host_counter::COUNT],
    /// Guest address of the latest timer-query result written (the coherence thread's
    /// synthetic class-E range); 0 = none yet.
    pub last_timestamp_dst: AtomicU64,
    clock_pending: std::sync::atomic::AtomicBool,
    last_label_addr: AtomicU64,
    last_label_value: AtomicU64,
}

// SAFETY: the interface contract requires every callback and `ctx` to be callable from any
// thread until `psvi_ffi_destroy` returns.
unsafe impl Send for DriveHost {}
// SAFETY: as above.
unsafe impl Sync for DriveHost {}

impl DriveHost {
    /// # Safety
    /// `vt`'s callbacks and `ctx` must stay valid and callable from any thread for the
    /// lifetime of the returned value.
    pub unsafe fn new(vt: DriveVTable, mem: std::sync::Arc<LiveMemory>) -> Self {
        Self {
            vt,
            mem,
            flips: Default::default(),
            window: std::sync::OnceLock::new(),
            diag: Default::default(),
            flip_clock: std::sync::Mutex::new((None, 0.0, 0, 0)),
            host_counters: Default::default(),
            last_timestamp_dst: AtomicU64::new(0),
            clock_pending: std::sync::atomic::AtomicBool::new(false),
            last_label_addr: AtomicU64::new(0),
            last_label_value: AtomicU64::new(0),
        }
    }

    /// The last label PSVI wrote (address, value): watchdog reports.
    pub fn last_label(&self) -> (u64, u64) {
        (
            self.last_label_addr.load(Relaxed),
            self.last_label_value.load(Relaxed),
        )
    }

    fn note_label(&self, addr: u64, value: u64) {
        self.last_label_addr.store(addr, Relaxed);
        self.last_label_value.store(value, Relaxed);
    }

    /// The host address of a zero-copy view of `[addr, addr + len)` (the backing alias), if
    /// the host offers one.
    pub fn view_ptr(&self, addr: u64, len: usize) -> Option<u64> {
        match self.mem.view_at(0, addr, len) {
            Ok(std::borrow::Cow::Borrowed(b)) => Some(b.as_ptr() as u64),
            _ => None,
        }
    }

    fn status(r: i32, addr: u64) -> Result<(), MemError> {
        if r == 0 {
            Ok(())
        } else {
            Err(MemError::Unmapped { addr })
        }
    }
}

impl GuestSync for DriveHost {
    fn write_label(&self, addr: u64, value: u64) -> Result<(), MemError> {
        self.note_label(addr, value);
        // SAFETY: interface contract (callable from any thread; plain integers).
        Self::status(unsafe { (self.vt.write_label)(self.vt.ctx, addr, value, 8) }, addr)
    }
    fn write_label32(&self, addr: u64, value: u32) -> Result<(), MemError> {
        self.note_label(addr, u64::from(value));
        // SAFETY: as above.
        Self::status(
            unsafe { (self.vt.write_label)(self.vt.ctx, addr, u64::from(value), 4) },
            addr,
        )
    }
    fn wake(&self, addr: u64) {
        if let Some(f) = self.vt.wake {
            // SAFETY: as above.
            unsafe { f(self.vt.ctx, addr) }
        }
    }
}

impl CompleteHost for DriveHost {
    fn read(&self, addr: u64, out: &mut [u8]) -> Result<(), MemError> {
        self.mem.read_at(0, addr, out)
    }
    fn write(&self, addr: u64, data: &[u8]) -> Result<(), MemError> {
        // A clock value followed by its 8-byte store is a timer-query result.
        if data.len() == 8 && self.clock_pending.swap(false, Relaxed) {
            self.last_timestamp_dst.store(addr, Relaxed);
        }
        // SAFETY: `data` is valid for `data.len()` bytes for the call; the host copies it.
        Self::status(
            unsafe { (self.vt.write)(self.vt.ctx, addr, data.as_ptr(), data.len()) },
            addr,
        )
    }
    fn gpu_clock(&self) -> u64 {
        self.clock_pending.store(true, Relaxed);
        // SAFETY: as above.
        unsafe { (self.vt.gpu_clock)(self.vt.ctx) }
    }
    fn interrupt(&self, queue: u32, context_id: u32) {
        if let Some(f) = self.vt.interrupt {
            // SAFETY: as above.
            unsafe { f(self.vt.ctx, queue, context_id) }
        }
    }
    fn flip(&self, queue: u32, f: &FlipRequest) {
        // SAFETY: as above.
        unsafe {
            (self.vt.flip)(
                self.vt.ctx,
                queue,
                f.handle,
                f.buffer_index,
                f.flip_mode,
                f.flip_arg,
            )
        }
        self.flips.count.fetch_add(1, Relaxed);
        self.flips.last_index.store(f.buffer_index as u64, Relaxed);
        self.flips.last_arg.store(f.flip_arg, Relaxed);
        if let Some(w) = self.window.get() {
            let n = self.flips.count.load(Relaxed);
            let stalls = self.host_counters[host_counter::POOL_STALLS].load(Relaxed);
            let mut d = self.diag.lock().map(|d| *d).unwrap_or_default();
            if let Ok(mut c) = self.flip_clock.lock() {
                let now = std::time::Instant::now();
                if let Some(t) = c.0 {
                    let dt = now.duration_since(t).as_secs_f32().max(1e-4);
                    c.1 = if c.1 == 0.0 { 1.0 / dt } else { c.1 * 0.9 + 0.1 / dt };
                }
                c.0 = Some(now);
                d.pool_stalls_per_frame = stalls.saturating_sub(c.2) as f32;
                // A short moving figure: stalls since the last flip, smoothed by the bar.
                c.2 = stalls;
                c.3 = n;
                d.fps = c.1;
            }
            d.flip = n;
            d.buffer_index = f.buffer_index;
            w.frame(d);
        }
    }
    fn wait_flip_done(&self, buffer_index: i32, label: Option<u64>) -> bool {
        // SAFETY: as above.
        unsafe { (self.vt.wait_flip_done)(self.vt.ctx, buffer_index, label.unwrap_or(0)) != 0 }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layout() {
        // Keep in step with include/psvi_ffi.h (PsviDriveVTable).
        assert_eq!(size_of::<DriveVTable>(), 8 + 8 * 8);
    }
}
