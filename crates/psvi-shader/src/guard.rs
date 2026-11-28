//! The walker guard and fault handler: process-global by the library's design.
//!
//! The library's guard callback (`kyty_shader_guard_load_fn`) carries no user pointer, so the
//! trampoline finds its Rust state through [`ACTIVE`]. That pointer is the one Rust-side global of
//! the workspace's translator use, part of the sanctioned exception for the library's own global
//! walker state: at most one [`WalkerGuard`] exists per process; installing a second fails.

use crate::{Error, Result, check, need_lib};
use psvi_shader_sys as sys;
use std::ffi::c_int;
use std::sync::Arc;
use std::sync::atomic::{AtomicPtr, AtomicU16, Ordering};

/// Number of guard slots the library requires (one per 4 KiB page, `(addr >> 12) & (N - 1)`).
pub const GUARD_SLOTS: usize = 1 << 20;

type LoadFn<'a> = dyn Fn(u64) -> Option<u32> + Send + Sync + 'a;

struct GuardState {
    counts: Arc<[AtomicU16]>,
    load: Box<LoadFn<'static>>,
}

/// SANCTIONED GLOBAL (see module docs): the installed guard's state, or null.
static ACTIVE: AtomicPtr<GuardState> = AtomicPtr::new(std::ptr::null_mut());

unsafe extern "C" fn guard_tramp(address: u64, value: *mut u32) -> c_int {
    let p = ACTIVE.load(Ordering::Acquire);
    if p.is_null() || value.is_null() {
        return 0;
    }
    // SAFETY: `p` stays valid while the guard is installed: WalkerGuard::drop disables the guard
    // in the library before freeing the state, and its contract forbids running walks then.
    let st = unsafe { &*p };
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| (st.load)(address))) {
        Ok(Some(v)) => {
            // SAFETY: `value` is writable per the header.
            unsafe { *value = v };
            1
        }
        _ => 0,
    }
}

/// An installed walker guard. While it lives, every walker load first checks
/// `counts[(addr >> 12) & (GUARD_SLOTS - 1)]`; when nonzero, `load(addr)` is called instead and its
/// value is used when it returns `Some` (else the walker does the plain load, which may fault).
/// The counts may be changed atomically at any time; install and drop must not overlap with
/// running walks (library contract).
pub struct WalkerGuard<'a> {
    state: *mut GuardState,
    _load: std::marker::PhantomData<Box<LoadFn<'a>>>,
}
// SAFETY: the state is Send + Sync (Arc of atomics, Send + Sync closure); the handle only frees it.
unsafe impl Send for WalkerGuard<'_> {}
unsafe impl Sync for WalkerGuard<'_> {}

impl<'a> WalkerGuard<'a> {
    /// Installs the guard. `load` may borrow data for `'a`: the guard is disabled and the closure
    /// freed when the returned handle drops, so it never outlives that data.
    pub fn install(counts: Arc<[AtomicU16]>, load: Box<LoadFn<'a>>) -> Result<WalkerGuard<'a>> {
        need_lib()?;
        if counts.len() != GUARD_SLOTS {
            return Err(Error::Argument(format!(
                "guard table needs {GUARD_SLOTS} slots, got {}",
                counts.len()
            )));
        }
        // SAFETY (lifetime erasure): the closure is only called through ACTIVE while this handle
        // lives; Drop disables the guard and clears ACTIVE before freeing it, so 'a outlives every
        // call. The transmute changes only the trait object's lifetime bound.
        let load: Box<LoadFn<'static>> =
            unsafe { std::mem::transmute::<Box<LoadFn<'a>>, Box<LoadFn<'static>>>(load) };
        let state = Box::into_raw(Box::new(GuardState { counts, load }));
        if ACTIVE
            .compare_exchange(
                std::ptr::null_mut(),
                state,
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .is_err()
        {
            // SAFETY: we just created `state` and nobody else saw it.
            drop(unsafe { Box::from_raw(state) });
            return Err(Error::GuardBusy);
        }
        // SAFETY: `state` is live; AtomicU16 has the layout of u16; the table stays alive (Arc held
        // in the state) until drop disables the guard first.
        let counts_ptr = unsafe { (*state).counts.as_ptr() } as *const u16;
        let st = unsafe {
            sys::kyty_shader_set_walker_guard(counts_ptr, GUARD_SLOTS as u64, Some(guard_tramp), 1)
        };
        if let Err(e) = check(st, None) {
            ACTIVE.store(std::ptr::null_mut(), Ordering::Release);
            // SAFETY: the library rejected the table, so nothing references `state`.
            drop(unsafe { Box::from_raw(state) });
            return Err(e);
        }
        Ok(WalkerGuard {
            state,
            _load: std::marker::PhantomData,
        })
    }
}

impl Drop for WalkerGuard<'_> {
    fn drop(&mut self) {
        // SAFETY: disable first (no new trampoline calls), then free; no walks run (contract).
        unsafe { sys::kyty_shader_set_walker_guard(std::ptr::null(), 0, None, 0) };
        ACTIVE.store(std::ptr::null_mut(), Ordering::Release);
        drop(unsafe { Box::from_raw(self.state) });
    }
}

/// Installs the library's chaining fault handler (once per process): walker loads that fault are
/// completed from the running walk's `read_memory` callback (0 when that fails or is absent);
/// other faults go to the previous handler. Call at startup, before threads walk.
pub fn install_walker_fault_handler() -> Result<()> {
    need_lib()?;
    // SAFETY: no arguments; the caller upholds "at startup" (documented).
    check(
        unsafe { sys::kyty_shader_install_walker_fault_handler() },
        None,
    )
}
