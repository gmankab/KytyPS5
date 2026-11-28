//! The C interface (layouts and rules in `psvi_host::abi`). The only `unsafe` code of the
//! backend: pointer arguments from the host and calls into the host's memory callbacks.
//!
//! Every entry point catches panics (a panic must not unwind into the host); a context that
//! panicked is poisoned and only accepts `destroy`.

#![allow(unsafe_code)]

use crate::{Backend, Config};
use psvi_host::abi::{self, HostVTable, mem_status, status};
use psvi_host::{MemError, MemoryTimeline};
use std::borrow::Cow;
use std::ffi::c_void;
use std::panic::{AssertUnwindSafe, catch_unwind};

/// The host's memory callbacks as a [`MemoryTimeline`]. Public so an in-process host (the
/// emulator interface in `psvi-ffi`) drives the pipeline through the very adapter the C
/// interface uses.
pub struct VtTimeline {
    vt: HostVTable,
}

impl VtTimeline {
    /// # Safety
    /// The callbacks and `ctx` in `vt` must stay valid, and be callable from any thread, for as
    /// long as the returned value lives; `view` must keep every pointer it returns valid for
    /// that time too (the rules of `psvi_host::abi`).
    pub unsafe fn new(vt: HostVTable) -> Self {
        Self { vt }
    }
}

// SAFETY: the ABI requires the host's memory callbacks and `ctx` to be callable from any
// thread for the lifetime of the backend context (the replay server's trace memory is
// immutable and `Sync`).
unsafe impl Send for VtTimeline {}
// SAFETY: as above.
unsafe impl Sync for VtTimeline {}

impl MemoryTimeline for VtTimeline {
    fn read_at(&self, seq: u64, addr: u64, out: &mut [u8]) -> Result<(), MemError> {
        let mut fault = 0u64;
        // SAFETY: `out` is a valid writable buffer of `out.len()` bytes; the host promises
        // `read` writes at most `len` bytes to it and `fault` is a valid u64 slot.
        let r = unsafe {
            (self.vt.read)(
                self.vt.ctx,
                seq,
                addr,
                out.as_mut_ptr(),
                out.len(),
                &mut fault,
            )
        };
        if r == mem_status::OK {
            Ok(())
        } else {
            Err(abi::mem_error_from_code(r, fault))
        }
    }

    fn view_at(&self, seq: u64, addr: u64, len: usize) -> Result<Cow<'_, [u8]>, MemError> {
        if let Some(view) = self.vt.view {
            let mut p: *const u8 = std::ptr::null();
            let mut fault = 0u64;
            // SAFETY: `p` and `fault` are valid out-slots.
            let r = unsafe { view(self.vt.ctx, seq, addr, len, &mut p, &mut fault) };
            if r == mem_status::OK && (!p.is_null() || len == 0) {
                if len == 0 {
                    return Ok(Cow::Borrowed(&[]));
                }
                // SAFETY: the host guarantees `p` points at `len` immutable bytes that stay valid
                // until the backend context is destroyed, which outlives this borrow of `self`.
                return Ok(Cow::Borrowed(unsafe { std::slice::from_raw_parts(p, len) }));
            }
            if r != mem_status::NOT_CONTIGUOUS && r != mem_status::OK {
                return Err(abi::mem_error_from_code(r, fault));
            }
        }
        let mut v = vec![0u8; len];
        self.read_at(seq, addr, &mut v)?;
        Ok(Cow::Owned(v))
    }
}

struct Ctx {
    backend: Backend<'static>,
    /// Serialised results, cached between a TOO_SMALL answer and the retry.
    results: Option<Vec<u8>>,
    poisoned: bool,
}

fn guard<T>(f: impl FnOnce() -> T, on_panic: T) -> T {
    catch_unwind(AssertUnwindSafe(f)).unwrap_or(on_panic)
}

/// # Safety
/// No preconditions.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn psvi_backend_abi_version() -> u32 {
    abi::ABI_VERSION
}

/// # Safety
/// `host` must point at a valid [`HostVTable`] whose callbacks stay valid until
/// `psvi_backend_destroy`; `config` must point at `config_len` readable bytes (or be null with
/// length 0).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn psvi_backend_create(
    host: *const HostVTable,
    config: *const u8,
    config_len: usize,
) -> *mut c_void {
    guard(
        || {
            if host.is_null() {
                return std::ptr::null_mut();
            }
            // SAFETY: caller contract.
            let vt = unsafe { *host };
            if vt.abi_version != abi::ABI_VERSION
                || vt.size as usize != std::mem::size_of::<HostVTable>()
            {
                return std::ptr::null_mut();
            }
            let cfg_bytes: &[u8] = if config.is_null() || config_len == 0 {
                &[]
            } else {
                // SAFETY: caller contract.
                unsafe { std::slice::from_raw_parts(config, config_len) }
            };
            let Ok(cfg) = Config::from_json(cfg_bytes) else {
                return std::ptr::null_mut();
            };
            let Ok(backend) = Backend::try_new(Box::new(VtTimeline { vt }), cfg) else {
                return std::ptr::null_mut();
            };
            let ctx = Ctx {
                backend,
                results: None,
                poisoned: false,
            };
            Box::into_raw(Box::new(ctx)).cast()
        },
        std::ptr::null_mut(),
    )
}

/// # Safety
/// `ctx` must come from `psvi_backend_create` and not be used afterwards.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn psvi_backend_destroy(ctx: *mut c_void) {
    if ctx.is_null() {
        return;
    }
    // SAFETY: caller contract: `ctx` is a live Box<Ctx> from create.
    let b = unsafe { Box::from_raw(ctx.cast::<Ctx>()) };
    guard(move || drop(b), ());
}

/// Runs `f` on a live, unpoisoned context.
///
/// # Safety
/// `ctx` must be null or a live context from `psvi_backend_create`.
unsafe fn with_ctx<T: Copy>(
    ctx: *mut c_void,
    bad: T,
    panic: T,
    f: impl FnOnce(&mut Ctx) -> T,
) -> T {
    if ctx.is_null() {
        return bad;
    }
    // SAFETY: caller contract; the host does not call into one context from two threads at once.
    let c = unsafe { &mut *ctx.cast::<Ctx>() };
    if c.poisoned {
        return panic;
    }
    match catch_unwind(AssertUnwindSafe(|| f(&mut *c))) {
        Ok(v) => v,
        Err(_) => {
            c.poisoned = true;
            panic
        }
    }
}

/// # Safety
/// `ctx` from create; `events` points at `len` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn psvi_backend_feed(ctx: *mut c_void, events: *const u8, len: usize) -> i32 {
    if events.is_null() && len != 0 {
        return status::BAD_ARG;
    }
    let bytes: &[u8] = if len == 0 {
        &[]
    } else {
        // SAFETY: caller contract.
        unsafe { std::slice::from_raw_parts(events, len) }
    };
    // SAFETY: caller contract.
    unsafe {
        with_ctx(ctx, status::BAD_ARG, status::PANIC, |c| {
            c.results = None;
            match c.backend.feed_bytes(bytes) {
                Ok(()) => status::OK,
                Err(_) => status::BAD_ARG,
            }
        })
    }
}

/// # Safety
/// `ctx` from create.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn psvi_backend_run(ctx: *mut c_void) -> i32 {
    // SAFETY: caller contract.
    unsafe {
        with_ctx(ctx, status::BAD_ARG, status::PANIC, |c| {
            c.results = None;
            match c.backend.run() {
                Ok(_) => status::OK,
                Err(_) => status::STAGE_ERROR,
            }
        })
    }
}

/// # Safety
/// `ctx` from create.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn psvi_backend_step(ctx: *mut c_void, max_events: u64) -> i64 {
    // SAFETY: caller contract.
    unsafe {
        with_ctx(
            ctx,
            i64::from(status::BAD_ARG),
            i64::from(status::PANIC),
            |c| {
                c.results = None;
                match c
                    .backend
                    .step(usize::try_from(max_events).unwrap_or(usize::MAX))
                {
                    Ok(n) => n as i64,
                    Err(_) => i64::from(status::STAGE_ERROR),
                }
            },
        )
    }
}

/// # Safety
/// `ctx` from create; `out` points at `cap` writable bytes (or is null with cap 0); `needed`
/// is null or a valid slot.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn psvi_backend_results(
    ctx: *mut c_void,
    out: *mut u8,
    cap: usize,
    needed: *mut usize,
) -> i32 {
    // SAFETY: caller contract.
    unsafe {
        with_ctx(ctx, status::BAD_ARG, status::PANIC, |c| {
            let bytes = c.results.get_or_insert_with(|| {
                serde_json::to_vec(&c.backend.results()).unwrap_or_default()
            });
            if !needed.is_null() {
                // SAFETY: caller contract.
                *needed = bytes.len();
            }
            if bytes.len() > cap || (out.is_null() && !bytes.is_empty()) {
                return status::TOO_SMALL;
            }
            // SAFETY: `out` has `cap >= bytes.len()` writable bytes.
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), out, bytes.len());
            status::OK
        })
    }
}

/// # Safety
/// `ctx` from create.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn psvi_backend_reset(ctx: *mut c_void) -> i32 {
    // SAFETY: caller contract.
    unsafe {
        with_ctx(ctx, status::BAD_ARG, status::PANIC, |c| {
            c.results = None;
            match c.backend.reset() {
                Ok(()) => status::OK,
                Err(_) => status::STAGE_ERROR,
            }
        })
    }
}
