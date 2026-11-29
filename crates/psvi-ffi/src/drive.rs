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

/// Version of [`DriveVTable`] (2: `flip_buffer`, interface v5; version 1 is still accepted).
pub const DRIVE_TABLE_VERSION: u32 = 2;
/// Size of a version-1 table (everything before `flip_buffer`).
pub const DRIVE_TABLE_V1_SIZE: usize = 72;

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

/// `PsviFlipBuffer` (drive table version 2): the display buffer behind a flip.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FlipBuffer {
    pub size: u32,
    /// `VkFormat` of the pixels as the presenter reads them.
    pub vk_format: u32,
    pub address: u64,
    /// DCC metadata (0: uncompressed).
    pub metadata_address: u64,
    pub width: u32,
    pub height: u32,
    pub guest_format: u32,
    pub bytes_per_element: u32,
    /// Bit 0: DCC-compressed.
    pub flags: u32,
    pub reserved: u32,
}

/// The display buffer of (handle, index); returns 1 when `out` was filled.
pub type FlipBufferFn =
    unsafe extern "C" fn(ctx: *const c_void, handle: u32, buffer_index: i32, out: *mut FlipBuffer) -> i32;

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
    /// Version 2 (optional): the display buffer behind a flip.
    pub flip_buffer: Option<FlipBufferFn>,
}

impl DriveVTable {
    /// Reads a table of version 1 or 2 (`size` says how much is there; a version-1 table ends
    /// before `flip_buffer`). `None` for other versions or sizes.
    ///
    /// # Safety
    /// `p` is null or points to at least `(*p).size` readable bytes laid out as `PsviDriveVTable`.
    pub unsafe fn read(p: *const DriveVTable) -> Option<DriveVTable> {
        if p.is_null() {
            return None;
        }
        // SAFETY: the first two fields exist in every version (caller contract).
        let (size, version) = unsafe {
            (
                std::ptr::addr_of!((*p).size).read_unaligned(),
                std::ptr::addr_of!((*p).version).read_unaligned(),
            )
        };
        let full = size_of::<DriveVTable>();
        let ok = (version == 1 && size as usize == DRIVE_TABLE_V1_SIZE)
            || (version == DRIVE_TABLE_VERSION && size as usize == full);
        if !ok {
            return None;
        }
        let mut out = std::mem::MaybeUninit::<DriveVTable>::zeroed();
        // SAFETY: `size` bytes are readable (contract) and `size <= full`; the zeroed tail of a
        // version-1 table is `flip_buffer: None` (a null `Option<fn>`). Required callbacks are
        // non-null by the host contract.
        unsafe {
            std::ptr::copy_nonoverlapping(p.cast::<u8>(), out.as_mut_ptr().cast::<u8>(), size as usize);
            Some(out.assume_init())
        }
    }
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
    /// Live rendering: the rendering device (the window presenter then runs on it).
    #[cfg(feature = "render")]
    pub render_ctx: std::sync::OnceLock<std::sync::Arc<psvi_vk::Context>>,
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
            #[cfg(feature = "render")]
            render_ctx: std::sync::OnceLock::new(),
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
    /// The display buffer of (handle, index), when the host's table has `flip_buffer` and knows it.
    pub fn flip_buffer(&self, handle: u32, buffer_index: i32) -> Option<FlipBuffer> {
        let f = self.vt.flip_buffer?;
        let mut out = FlipBuffer::default();
        // SAFETY: interface contract (callable from any thread); `out` is a valid slot.
        let r = unsafe { f(self.vt.ctx, handle, buffer_index, &mut out) };
        (r == 1 && out.address != 0 && out.width != 0 && out.height != 0).then_some(out)
    }

    /// The host's table has `flip_buffer` (version 2).
    pub fn has_flip_buffer(&self) -> bool {
        self.vt.flip_buffer.is_some()
    }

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
        // With live rendering the window shows PSVI's own images only: a diagnostic frame
        // handed over at every flip raced with the rendered image (newest wins), so the window
        // showed the black diagnostic frame between images (flicker) and only it once flips
        // were no longer presented (black screen).
        #[cfg(feature = "render")]
        let rendering = self.render_ctx.get().is_some();
        #[cfg(not(feature = "render"))]
        let rendering = false;
        if let Some(w) = self.window.get().filter(|_| !rendering) {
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
        assert_eq!(size_of::<DriveVTable>(), 8 + 9 * 8);
        assert_eq!(size_of::<FlipBuffer>(), 48);
    }

    unsafe extern "C" fn wl(_: *const c_void, _: u64, _: u64, _: u32) -> i32 {
        0
    }
    unsafe extern "C" fn wr(_: *const c_void, _: u64, _: *const u8, _: usize) -> i32 {
        0
    }
    unsafe extern "C" fn clk(_: *const c_void) -> u64 {
        0
    }
    unsafe extern "C" fn fl(_: *const c_void, _: u32, _: u32, _: i32, _: u32, _: u64) {}
    unsafe extern "C" fn wf(_: *const c_void, _: i32, _: u64) -> i32 {
        1
    }
    unsafe extern "C" fn fb(_: *const c_void, h: u32, i: i32, out: *mut FlipBuffer) -> i32 {
        // SAFETY: test caller passes a valid slot.
        unsafe {
            *out = FlipBuffer {
                size: 48,
                vk_format: 44,
                address: 0x1000_0000 + u64::from(h) * 0x100 + i as u64,
                width: 1920,
                height: 1080,
                ..Default::default()
            };
        }
        1
    }

    fn table(fb_fn: Option<FlipBufferFn>) -> DriveVTable {
        DriveVTable {
            size: size_of::<DriveVTable>() as u32,
            version: DRIVE_TABLE_VERSION,
            ctx: std::ptr::null(),
            write_label: wl,
            wake: None,
            write: wr,
            gpu_clock: clk,
            interrupt: None,
            flip: fl,
            wait_flip_done: wf,
            flip_buffer: fb_fn,
        }
    }

    /// A version-1 table (72 bytes, the v4 interface) still reads, without `flip_buffer`; a
    /// version-2 table reads with it; anything else is refused.
    #[test]
    fn table_versions() {
        let v2 = table(Some(fb));
        let r = unsafe { DriveVTable::read(&v2) }.unwrap();
        assert!(r.flip_buffer.is_some());
        // A v1 table: only the first 72 bytes exist (copy them into a short buffer).
        let mut v1 = table(Some(fb));
        v1.size = DRIVE_TABLE_V1_SIZE as u32;
        v1.version = 1;
        let mut bytes = vec![0u8; DRIVE_TABLE_V1_SIZE];
        unsafe {
            std::ptr::copy_nonoverlapping(
                (&v1 as *const DriveVTable).cast::<u8>(),
                bytes.as_mut_ptr(),
                DRIVE_TABLE_V1_SIZE,
            );
        }
        // Read through an over-allocated, 8-aligned buffer holding just the 72 bytes.
        let mut aligned = vec![0u64; 10];
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), aligned.as_mut_ptr().cast::<u8>(), bytes.len());
            // Poison the tail: a v1 read must not look at it.
            std::ptr::write_bytes(aligned.as_mut_ptr().cast::<u8>().add(DRIVE_TABLE_V1_SIZE), 0xAB, 8);
        }
        let r = unsafe { DriveVTable::read(aligned.as_ptr().cast()) }.unwrap();
        assert!(r.flip_buffer.is_none(), "v1 has no flip_buffer");
        let mut bad = table(None);
        bad.version = 3;
        assert!(unsafe { DriveVTable::read(&bad) }.is_none());
        bad.version = 1; // version 1 with the v2 size
        assert!(unsafe { DriveVTable::read(&bad) }.is_none());
        assert!(unsafe { DriveVTable::read(std::ptr::null()) }.is_none());
    }

    #[test]
    fn flip_buffer_callback() {
        let mem = std::sync::Arc::new(crate::memory::LiveMemory::new(
            unsafe { psvi_backend::ffi::VtTimeline::new(null_host()) },
            false,
        ));
        let h = unsafe { DriveHost::new(table(Some(fb)), mem.clone()) };
        assert!(h.has_flip_buffer());
        let b = h.flip_buffer(1, 2).unwrap();
        assert_eq!((b.address, b.width, b.height), (0x1000_0102, 1920, 1080));
        let h1 = unsafe { DriveHost::new(table(None), mem) };
        assert!(h1.flip_buffer(1, 2).is_none());
    }

    unsafe extern "C" fn nread(
        _: *const c_void,
        _: u64,
        _: u64,
        _: *mut u8,
        _: usize,
        _: *mut u64,
    ) -> i32 {
        1
    }
    fn null_host() -> psvi_host::abi::HostVTable {
        psvi_host::abi::HostVTable {
            size: size_of::<psvi_host::abi::HostVTable>() as u32,
            abi_version: psvi_host::abi::ABI_VERSION,
            ctx: std::ptr::null(),
            read: nread,
            view: None,
            log: None,
        }
    }
}
