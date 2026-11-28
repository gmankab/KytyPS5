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
/// # Safety
/// `host` must point at a valid [`HostVTable`] (the backend's host table, `psvi_host::abi`)
/// whose callbacks and `ctx` stay valid (and are callable from any thread) until
/// `psvi_ffi_destroy` returns, and whose `view` keeps every pointer it returns valid that long;
/// `config` must point at `config_len` readable bytes or be null with length 0.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn psvi_ffi_create(
    host: *const HostVTable,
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
            "PSVI: observer starting, config {}",
            serde_json::to_string(&cfg).unwrap_or_default()
        ));
        // SAFETY: the caller's contract above is exactly VtTimeline's.
        let timeline = unsafe { psvi_backend::ffi::VtTimeline::new(h) };
        let rt = Runtime::start(cfg.clone(), LiveMemory::new(timeline, cfg.view), log).ok()?;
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
