//! The exported C functions (declared in `include/psvi_ffi.h`). FFI edge: raw pointers from the
//! host are checked for null and turned into references here; nothing else in the crate sees
//! them. Every entry point catches panics, so no unwind crosses into the emulator.
//!
//! Threading contract: `psvi_ffi_create` and `psvi_ffi_destroy` are called once each, with no
//! other call in flight on that context during destroy; all other functions may be called from
//! any thread concurrently.

#![allow(unsafe_code)]

use crate::abi::{FFI_ABI_VERSION, HostVTable, PsviFfiCounters, status};
use crate::host::HostLog;
use crate::memory::LiveMemory;
use crate::{Config, Runtime};
use std::panic::{AssertUnwindSafe, catch_unwind};

/// The opaque context the C side holds.
pub struct PsviFfi {
    rt: Runtime,
}

/// # Safety
/// `ctx` must be null or a live pointer from `psvi_ffi_create` not yet passed to destroy.
unsafe fn ctx_ref<'a>(ctx: *const PsviFfi) -> Option<&'a PsviFfi> {
    // SAFETY: caller contract; `PsviFfi` is only shared immutably (all mutation is atomics or
    // behind mutexes inside `Runtime`).
    unsafe { ctx.as_ref() }
}

fn guarded(f: impl FnOnce()) {
    let _ = catch_unwind(AssertUnwindSafe(f));
}

/// # Safety
/// No preconditions.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn psvi_ffi_abi_version() -> u32 {
    FFI_ABI_VERSION
}

/// Creates the observer and starts its scan thread. Returns null on a version or size
/// mismatch, a config that does not parse, or a failed thread start.
///
/// `drive` is required in drive mode (`"mode": "drive"` in `config`) and ignored otherwise
/// (may be null).
///
/// # Safety
/// `drive`, when used, must point at a valid [`crate::drive::DriveVTable`] whose callbacks and
/// `ctx` stay valid and callable from any thread until `psvi_ffi_destroy` returns.
/// `host` must point at a valid [`HostVTable`] (the backend's host table, `psvi_host::abi`)
/// whose callbacks and `ctx` stay valid (and are callable from any thread) until
/// `psvi_ffi_destroy` returns, and whose `view` keeps every pointer it returns valid that long;
/// `config` must point at `config_len` readable bytes or be null with length 0.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn psvi_ffi_create(
    host: *const HostVTable,
    drive: *const crate::drive::DriveVTable,
    config: *const u8,
    config_len: usize,
) -> *mut PsviFfi {
    let r = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: caller contract (null checked).
        let h = *unsafe { host.as_ref() }?;
        if h.abi_version != psvi_host::abi::ABI_VERSION
            || h.size as usize != size_of::<HostVTable>()
        {
            return None;
        }
        let cfg_bytes: &[u8] = if config.is_null() || config_len == 0 {
            &[]
        } else {
            // SAFETY: caller contract.
            unsafe { std::slice::from_raw_parts(config, config_len) }
        };
        let log = HostLog::new(h.log, h.ctx);
        let cfg = match Config::from_json(cfg_bytes) {
            Ok(c) => c,
            Err(e) => {
                log.line(&format!("PSVI: {e}"));
                return None;
            }
        };
        log.line(&format!(
            "PSVI: starting ({:?}), config {}",
            cfg.mode,
            serde_json::to_string(&cfg).unwrap_or_default()
        ));
        // SAFETY: the caller's contract above is exactly VtTimeline's.
        let timeline = unsafe { psvi_backend::ffi::VtTimeline::new(h) };
        let mem = std::sync::Arc::new(LiveMemory::new(timeline, cfg.view));
        let drive_host = if cfg.mode == crate::Mode::Drive {
            if drive.is_null() {
                log.line("PSVI: drive mode without a drive table");
                return None;
            }
            // SAFETY: caller contract: `drive` points to a table of the size it declares.
            let Some(d) = (unsafe { crate::drive::DriveVTable::read(drive) }) else {
                log.line("PSVI: drive table version or size mismatch (versions 1 and 2 are accepted)");
                return None;
            };
            // SAFETY: caller contract: callbacks valid and callable from any thread until destroy.
            Some(unsafe { crate::drive::DriveHost::new(d, mem.clone()) })
        } else {
            None
        };
        let rt = match Runtime::start_with(cfg, mem, log, drive_host) {
            Ok(rt) => rt,
            Err(e) => {
                log.line(&format!("PSVI: {e}"));
                return None;
            }
        };
        Some(Box::into_raw(Box::new(PsviFfi { rt })))
    }));
    r.ok().flatten().unwrap_or(std::ptr::null_mut())
}

/// A command buffer was submitted: queue 0 = graphics, anything else = compute.
///
/// # Safety
/// `ctx` null or live.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn psvi_ffi_submit(ctx: *const PsviFfi, queue: u32, addr: u64, dwords: u32) {
    // SAFETY: caller contract.
    if let Some(c) = unsafe { ctx_ref(ctx) } {
        guarded(|| c.rt.intake().submit(queue, addr, dwords));
    }
}

/// The REWIND packet at `rewind` was released; `exposed_dwords` dwords from it (the REWIND and
/// the chaining INDIRECT_BUFFER after it, normally 6) are now final.
///
/// # Safety
/// `ctx` null or live. `rewind` is only recorded, never dereferenced on this thread.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn psvi_ffi_release(ctx: *const PsviFfi, rewind: u64, exposed_dwords: u32) {
    // SAFETY: caller contract.
    if let Some(c) = unsafe { ctx_ref(ctx) } {
        guarded(|| c.rt.intake().release(rewind, exposed_dwords));
    }
}

/// A flip was executed (`flip` = running count or flip argument).
///
/// # Safety
/// `ctx` null or live.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn psvi_ffi_flip(ctx: *const PsviFfi, flip: u64) {
    // SAFETY: caller contract.
    if let Some(c) = unsafe { ctx_ref(ctx) } {
        guarded(|| c.rt.intake().flip(flip));
    }
}

/// The guest's frame boundary (`sceAgcSuspendPoint`).
///
/// # Safety
/// `ctx` null or live.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn psvi_ffi_suspend_point(ctx: *const PsviFfi) {
    // SAFETY: caller contract.
    if let Some(c) = unsafe { ctx_ref(ctx) } {
        guarded(|| c.rt.intake().suspend_point());
    }
}

/// A shader was registered (`sceAgcCreateShader`): code address, type, code size.
///
/// # Safety
/// `ctx` null or live.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn psvi_ffi_shader(
    ctx: *const PsviFfi,
    addr: u64,
    shader_type: u32,
    code_bytes: u32,
) {
    // SAFETY: caller contract.
    if let Some(c) = unsafe { ctx_ref(ctx) } {
        guarded(|| c.rt.intake().shader(addr, shader_type, code_bytes));
    }
}

/// Interface v5: a shader registration with its full record (user-data header, input
/// semantics, scratch size). Takes the place of `psvi_ffi_shader` for that registration.
///
/// # Safety
/// `ctx` null or live; `record` null or valid for `(*record).size` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn psvi_ffi_shader_record(
    ctx: *const PsviFfi,
    record: *const crate::abi::PsviShaderRecord,
) {
    // SAFETY: caller contract.
    let (Some(c), Some(r)) = (unsafe { ctx_ref(ctx) }, unsafe { record.as_ref() }) else {
        return;
    };
    if r.size as usize != size_of::<crate::abi::PsviShaderRecord>() {
        return;
    }
    let r = *r;
    guarded(|| c.rt.intake().shader_record(r));
}

/// Interface v5: the census of the guest's direct-memory mappings (guest address, length,
/// direct-memory offset): the memory identity of aliased memory. Replaces the previous census.
///
/// # Safety
/// `ctx` null or live; `ranges` valid for `count` entries (or null with `count` 0).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn psvi_ffi_phys_census(
    ctx: *const PsviFfi,
    ranges: *const crate::abi::PsviPhysRange,
    count: usize,
) -> i32 {
    // SAFETY: caller contract.
    let Some(c) = (unsafe { ctx_ref(ctx) }) else {
        return status::BAD_ARG;
    };
    if ranges.is_null() && count != 0 || count > 1 << 22 {
        return status::BAD_ARG;
    }
    let v = if count == 0 {
        Vec::new()
    } else {
        // SAFETY: caller contract.
        unsafe { std::slice::from_raw_parts(ranges, count) }.to_vec()
    };
    // The CPU-write source's memory classes first: the renderer's memory identity comes from
    // the same census and must not be newer than the classes (`mem_class` module docs).
    #[cfg(windows)]
    if let Some(w) = c.rt.win_writes.as_ref() {
        guarded(|| w.census(&v));
    }
    guarded(|| c.rt.intake().phys_census(v));
    status::OK
}

/// Switches the observer on (non-zero) or off. Off: hooks return at once. On again: the scan
/// state starts over (events were missed) and resynchronises at the next release.
///
/// # Safety
/// `ctx` null or live.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn psvi_ffi_set_enabled(ctx: *const PsviFfi, on: i32) {
    // SAFETY: caller contract.
    if let Some(c) = unsafe { ctx_ref(ctx) } {
        guarded(|| c.rt.intake().set_enabled(on != 0));
    }
}

/// Changes an option at run time (applied by the scan thread between events): `view` (0/1),
/// `engine` (0 backend, 1 legacy), `verify` (0/1), `record` (>0: record the configured number
/// of frames from the next frame), `wake_min` (n), `batch` (n), `reset`. Returns
/// `PSVI_FFI_UNKNOWN_OPTION` for other names, `PSVI_FFI_BAD_ARG` if the message was lost.
///
/// # Safety
/// `ctx` null or live; `name` valid for `len` bytes of UTF-8.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn psvi_ffi_set_option(
    ctx: *const PsviFfi,
    name: *const u8,
    len: usize,
    value: i64,
) -> i32 {
    // SAFETY: caller contract.
    let (Some(c), false) = (unsafe { ctx_ref(ctx) }, name.is_null()) else {
        return status::BAD_ARG;
    };
    // SAFETY: caller contract.
    let bytes = unsafe { std::slice::from_raw_parts(name, len) };
    let Ok(n) = std::str::from_utf8(bytes) else {
        return status::BAD_ARG;
    };
    match catch_unwind(AssertUnwindSafe(|| c.rt.set_option(n, value))) {
        Ok(true) => status::OK,
        Ok(false)
            if !matches!(
                n,
                "view" | "engine" | "verify" | "record" | "wake_min" | "batch" | "reset"
            ) =>
        {
            status::UNKNOWN_OPTION
        }
        Ok(false) => status::BAD_ARG,
        Err(_) => status::PANIC,
    }
}

/// Copies the counters into `*out`.
///
/// # Safety
/// `ctx` null or live; `out` null or valid for one write.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn psvi_ffi_counters(ctx: *const PsviFfi, out: *mut PsviFfiCounters) -> i32 {
    // SAFETY: caller contract.
    let (Some(c), false) = (unsafe { ctx_ref(ctx) }, out.is_null()) else {
        return status::BAD_ARG;
    };
    match catch_unwind(AssertUnwindSafe(|| c.rt.counters())) {
        Ok(v) => {
            // SAFETY: `out` is non-null and valid for one write (caller contract).
            unsafe { out.write(v) };
            status::OK
        }
        Err(_) => status::PANIC,
    }
}

/// Copies the last JSON snapshot (UTF-8, no NUL) into `out`; `*needed` gets its size.
///
/// # Safety
/// `ctx` null or live; `out` valid for `cap` bytes (or null with cap 0); `needed` null or valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn psvi_ffi_report(
    ctx: *const PsviFfi,
    out: *mut u8,
    cap: usize,
    needed: *mut usize,
) -> i32 {
    // SAFETY: caller contract.
    let Some(c) = (unsafe { ctx_ref(ctx) }) else {
        return status::BAD_ARG;
    };
    let Ok(s) = catch_unwind(AssertUnwindSafe(|| c.rt.report_json())) else {
        return status::PANIC;
    };
    if !needed.is_null() {
        // SAFETY: caller contract.
        unsafe { needed.write(s.len()) };
    }
    if s.len() > cap || (out.is_null() && !s.is_empty()) {
        return status::TOO_SMALL;
    }
    // SAFETY: `out` has `cap >= s.len()` writable bytes; the regions cannot overlap.
    unsafe { std::ptr::copy_nonoverlapping(s.as_ptr(), out, s.len()) };
    status::OK
}

/// Stops accepting events, finishes the queue, logs the final report, joins the scan thread.
/// Idempotent; the context stays valid (hooks become no-ops) until destroy.
///
/// # Safety
/// `ctx` null or live.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn psvi_ffi_shutdown(ctx: *const PsviFfi) {
    // SAFETY: caller contract.
    if let Some(c) = unsafe { ctx_ref(ctx) } {
        guarded(|| c.rt.shutdown());
    }
}

/// Shuts down (if not done) and frees the context.
///
/// # Safety
/// `ctx` null or from create; no other call on it may be in flight or follow.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn psvi_ffi_destroy(ctx: *mut PsviFfi) {
    if ctx.is_null() {
        return;
    }
    // SAFETY: caller contract: a live Box from create, used by nobody else from now on.
    let b = unsafe { Box::from_raw(ctx) };
    guarded(move || drop(b));
}

/// The emulator's window for drive-mode presentation (mirrored in `include/psvi_ffi.h`).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct PsviWindow {
    pub size: u32,
    /// 1 = Xlib (display = `Display*`, window = `Window`), 2 = Wayland (`wl_display*`,
    /// `wl_surface*`), 3 = Win32 (`HINSTANCE`, `HWND`), 4 = headless (tests).
    pub kind: u32,
    pub display: *mut std::ffi::c_void,
    pub window: u64,
    /// Bit 0: validation layer on PSVI's instance; bit 1: lavapipe instead of the real GPU.
    pub flags: u32,
    pub reserved: u32,
}

/// Drive mode: creates PSVI's own Vulkan device, a surface on the emulator's window and a
/// swapchain, and presents a diagnostic frame at every title flip from then on. The emulator
/// must have released its own swapchain on that window first. Returns 0, `BAD_ARG` (not in
/// drive mode, bad struct, already attached) or -4 (setup failed; logged).
///
/// # Safety
/// `ctx` null or live; `w` valid; the native handles stay valid until `psvi_ffi_destroy`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn psvi_ffi_attach_window(ctx: *const PsviFfi, w: *const PsviWindow) -> i32 {
    // SAFETY: caller contract.
    let (Some(c), Some(w)) = (unsafe { ctx_ref(ctx) }, unsafe { w.as_ref() }) else {
        return status::BAD_ARG;
    };
    let w = *w;
    catch_unwind(AssertUnwindSafe(|| {
        let Some(d) = c.rt.drive.as_ref() else {
            return status::BAD_ARG;
        };
        if w.size as usize != size_of::<PsviWindow>() || d.window.get().is_some() {
            return status::BAD_ARG;
        }
        let native = match w.kind {
            1 => psvi_window::NativeWindow::Xlib {
                display: w.display as usize,
                window: w.window,
            },
            2 => psvi_window::NativeWindow::Wayland {
                display: w.display as usize,
                surface: w.window as usize,
            },
            3 => psvi_window::NativeWindow::Win32 {
                hinstance: w.display as isize,
                hwnd: w.window as isize,
            },
            4 => psvi_window::NativeWindow::Headless,
            _ => return status::BAD_ARG,
        };
        let cfg = psvi_window::PresenterConfig {
            validation: w.flags & 1 != 0,
            real_gpu: w.flags & 2 == 0,
            low_latency: true,
        };
        #[cfg(feature = "render")]
        let started = match d.render_ctx.get() {
            // Live rendering: present from the device that renders (one device, one queue).
            Some(ctx) => psvi_window::WindowPresenter::start_shared(native, ctx.clone(), cfg),
            None => psvi_window::WindowPresenter::start(native, cfg),
        };
        #[cfg(not(feature = "render"))]
        let started = psvi_window::WindowPresenter::start(native, cfg);
        match started {
            Ok(p) => {
                c.rt.log(&format!("PSVI: window attached: {:?}", p.info));
                if crate::present_trace::enabled() {
                    // PSVI_PRESENT_TRACE=1: one line per rendered-image present attempt.
                    let log = c.rt.log;
                    p.set_trace(Some(std::sync::Arc::new(move |s: &str| log.line(s))));
                    c.rt.log("PSVI: PSVI_PRESENT_TRACE=1: per-flip present trace on (PSVI-PRESENT / PSVI-PRESENT-WIN lines)");
                }
                let _ = d.window.set(p);
                status::OK
            }
            Err(e) => {
                c.rt.log(&format!("PSVI: window attach failed: {e}"));
                -4
            }
        }
    }))
    .unwrap_or(status::PANIC)
}

/// Drive mode: a cumulative host-side counter (0 = guest usleep(1000) calls, the title's
/// command-chunk pool running dry). Cheap: one relaxed store.
///
/// # Safety
/// `ctx` null or live.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn psvi_ffi_host_counter(ctx: *const PsviFfi, id: u32, value: u64) {
    // SAFETY: caller contract.
    if let Some(c) = unsafe { ctx_ref(ctx) }
        && let Some(d) = c.rt.drive.as_ref()
        && let Some(slot) = d.host_counters.get(id as usize)
    {
        slot.store(value, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Drive mode: a guest memory event from the emulator, for the coherence registry:
/// kind 1 = unmapped / released (the registry forgets the range), 2 = streamed data landed
/// (an AMPR read, or on Windows a file read, completed into the range), 3 = streamed pages
/// committed or unmapped. Windows only, handled synchronously on the calling thread: 4 / 5 =
/// begin / end of a mapping or protection change of the range, 6 = the emulator sends 4 / 5
/// (once, before the guest runs; the CPU-write source arms nothing before it).
///
/// # Safety
/// `ctx` null or live.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn psvi_ffi_mem_event(ctx: *const PsviFfi, kind: u32, addr: u64, len: u64) {
    // SAFETY: caller contract.
    if let Some(c) = unsafe { ctx_ref(ctx) } {
        #[cfg(windows)]
        if let Some(w) = c.rt.win_writes.as_ref() {
            let mut consumed = false;
            guarded(|| consumed = w.mem_event(kind, addr, len));
            if consumed {
                return;
            }
        }
        #[cfg(target_os = "linux")]
        if let Some(w) = c.rt.lin_writes.as_ref() {
            guarded(|| w.mem_event(kind, addr, len));
        }
        // Ordered with the other hooks (one global sequence, REVIEW-2 D8); the scan thread hands
        // it to the coherence thread between the batches around it.
        guarded(|| c.rt.intake().mem_event(kind, addr, len));
    }
}

/// Drive mode: a fatal error of PSVI (scan-thread panic, scan error, lost release). Returns 1
/// and copies the message (UTF-8, no NUL; `*needed` = its size, truncated to `cap`) when one
/// happened, else 0. The emulator polls it (cheap: one atomic load) and stops the run with the
/// message instead of hanging in a label wait.
///
/// # Safety
/// `ctx` null or live; `out` valid for `cap` bytes (or null with 0); `needed` null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn psvi_ffi_fatal(
    ctx: *const PsviFfi,
    out: *mut u8,
    cap: usize,
    needed: *mut usize,
) -> i32 {
    // SAFETY: caller contract.
    let Some(c) = (unsafe { ctx_ref(ctx) }) else {
        return 0;
    };
    let Some(msg) = c.rt.intake().fatal.get() else {
        return 0;
    };
    let n = msg.len().min(cap);
    if !out.is_null() && n > 0 {
        // SAFETY: caller contract (`out` valid for `cap` >= `n` bytes).
        unsafe { std::ptr::copy_nonoverlapping(msg.as_ptr(), out, n) };
    }
    if !needed.is_null() {
        // SAFETY: caller contract.
        unsafe { *needed = msg.len() };
    }
    1
}

/// Interface v4: the emulator's dynamic-resource lock ring (`PsviLockRing` in the header): the
/// title's lock function appends `{address, size | type << 32, base, caller, tag}` per call; the
/// coherence thread drains it once per frame and declares the locked ranges rewritten. Once per
/// context. Returns 0, or BAD_ARG (null, capacity not a power of two >= 16, already set, no
/// coherence thread).
///
/// # Safety
/// `ctx` null or live; `ring` valid for `64 + 64 * capacity` bytes for the process lifetime.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn psvi_ffi_lock_ring(ctx: *const PsviFfi, ring: *const u8, capacity: u32) -> i32 {
    #[cfg(any(target_os = "linux", windows))]
    {
        // SAFETY: caller contract.
        if let Some(c) = unsafe { ctx_ref(ctx) }
            && let Some(coh) = c.rt.coh.as_ref()
            // SAFETY: forwarded caller contract.
            && unsafe { coh.shared.set_ring(ring, capacity) }
        {
            c.rt.log(&format!("PSVI: dynamic-resource lock ring at {ring:p}, {capacity} entries"));
            return status::OK;
        }
    }
    #[cfg(not(any(target_os = "linux", windows)))]
    let _ = (ctx, ring, capacity);
    status::BAD_ARG
}

/// Interface v4: one guest virtual range (protection, memory type | kind bits << 16, name) for
/// the coherence audit's classification. The emulator sends its whole range list before it
/// switches the audit on.
///
/// # Safety
/// `ctx` null or live; `name` valid for `name_len` bytes (or null with 0).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn psvi_ffi_mem_region(
    ctx: *const PsviFfi,
    addr: u64,
    len: u64,
    prot: u32,
    type_kind: u32,
    name: *const u8,
    name_len: usize,
) {
    #[cfg(any(target_os = "linux", windows))]
    // SAFETY: caller contract.
    if let Some(c) = unsafe { ctx_ref(ctx) }
        && let Some(coh) = c.rt.coh.as_ref()
    {
        let name = if name.is_null() || name_len == 0 {
            String::new()
        } else {
            // SAFETY: caller contract.
            String::from_utf8_lossy(unsafe { std::slice::from_raw_parts(name, name_len.min(64)) })
                .into_owned()
        };
        guarded(|| {
            coh.send(crate::coh_audit::CohMsg::Region(crate::coh_audit::Region {
                start: addr,
                len,
                prot,
                type_kind,
                name,
            }))
        });
    }
    #[cfg(not(any(target_os = "linux", windows)))]
    let _ = (ctx, addr, len, prot, type_kind, name, name_len);
}

/// Interface v4: called first by the emulator's fault handler (SIGSEGV handler on Linux,
/// vectored exception handler on Windows; faulting thread). Returns 1 when PSVI resolved the
/// fault (retry the access, i.e. `EXCEPTION_CONTINUE_EXECUTION` on Windows), 0 when the address
/// is not PSVI's. Resolved faults: a class-E range fetched and made accessible again (Linux and
/// Windows), and on Windows a write to a page the CPU-write source protected. Async-signal-safe:
/// atomics, the monotonic clock, `mprotect` / `VirtualProtect` and the fetch; no allocation, no
/// lock.
///
/// # Safety
/// `ctx` null or live.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn psvi_ffi_fault(ctx: *const PsviFfi, addr: u64, write: i32) -> i32 {
    #[cfg(target_os = "linux")]
    // SAFETY: caller contract.
    if let Some(c) = unsafe { ctx_ref(ctx) }
        && let Some(coh) = c.rt.coh.as_ref()
    {
        return i32::from(coh.shared.fault(addr, write != 0));
    }
    // Windows: class E first, then the CPU-write source. Each claims only its own pages (class E
    // ranges are inaccessible, the write source's read-only); a range must not be in both.
    #[cfg(windows)]
    // SAFETY: caller contract.
    if let Some(c) = unsafe { ctx_ref(ctx) }
        && let Some(coh) = c.rt.coh.as_ref()
        && coh.shared.fault(addr, write != 0)
    {
        return 1;
    }
    #[cfg(windows)]
    // SAFETY: caller contract.
    if let Some(c) = unsafe { ctx_ref(ctx) }
        && let Some(w) = c.rt.win_writes.as_ref()
    {
        return i32::from(w.fault(addr, write != 0));
    }
    #[cfg(not(any(target_os = "linux", windows)))]
    let _ = (ctx, addr, write);
    0
}
