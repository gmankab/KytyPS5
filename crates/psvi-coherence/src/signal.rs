//! SIGSEGV routing for the protection-based mechanisms (write tracking by `mprotect`, class E
//! GPU-owned ranges).
//!
//! **Integration note.** Inside the emulator process the old emulator already owns the SIGSEGV
//! handler (`sigaction` on Linux, a vectored exception handler on Windows). There this module
//! is not installed: the host's handler calls [`FaultHook::on_fault`] of PSVI's hooks before
//! its own page tracker. This router exists for the benchmark, the tests and stand-alone hosts.
//!
//! Signal dispositions are process-global, so the router needs exactly one process-global
//! pointer ([`install`]); it is the only static of the crate, documented as the unavoidable
//! exception to the no-global-state rule. The router itself is leaked (one small allocation per
//! process); hooks are added and removed at run time.
//!
//! Handler work: one atomic increment, a scan of at most [`SLOTS`] hook pointers, the hooks'
//! own async-signal-safe work (an atomic bit and one `mprotect`), one atomic decrement. Faults
//! no hook claims are passed to the previously installed handler (the Rust runtime's stack
//! overflow handler in tests), or re-raised with the default action.

// OS interface module: unsafe allowed for sigaction and the signal handler itself; each block states its contract.
#![allow(unsafe_code)]

use crate::{Error, Result};
use std::sync::Arc;
use std::sync::atomic::{AtomicPtr, AtomicUsize, Ordering};

/// What a hook did with a fault.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FaultAction {
    /// The fault was resolved; the faulting instruction is retried.
    Handled,
    /// Not an address this hook manages.
    NotMine,
}

/// Called from signal context on the faulting thread: must be async-signal-safe (atomics and
/// raw system calls only; no allocation, no locks, no panics).
pub trait FaultHook: Send + Sync {
    fn on_fault(&self, addr: u64, write: bool) -> FaultAction;
}

/// Maximum number of hooks installed at once.
pub const SLOTS: usize = 32;

type HookBox = Arc<dyn FaultHook>;

struct Router {
    hooks: [AtomicPtr<HookBox>; SLOTS],
    active: AtomicUsize,
    #[cfg(unix)]
    old: libc::sigaction,
}

/// Handle to the installed process router.
#[derive(Clone, Copy)]
pub struct FaultRouter {
    r: &'static Router,
}

/// Identifies an added hook.
#[derive(Debug)]
pub struct HookId(usize);

/// The one process-global pointer (see the module documentation).
#[cfg_attr(not(unix), allow(dead_code))]
static ROUTER: AtomicPtr<Router> = AtomicPtr::new(std::ptr::null_mut());

/// Installs the process SIGSEGV router once and returns it (idempotent).
#[cfg(unix)]
pub fn install() -> Result<FaultRouter> {
    let cur = ROUTER.load(Ordering::Acquire);
    if !cur.is_null() {
        // SAFETY: published routers are leaked and never freed.
        return Ok(FaultRouter {
            r: unsafe { &*cur },
        });
    }
    // SAFETY: querying the current disposition into a zeroed sigaction.
    let mut old: libc::sigaction = unsafe { std::mem::zeroed() };
    if unsafe { libc::sigaction(libc::SIGSEGV, std::ptr::null(), &mut old) } != 0 {
        return Err(Error::Os(
            "sigaction query",
            std::io::Error::last_os_error(),
        ));
    }
    let r = Box::into_raw(Box::new(Router {
        hooks: std::array::from_fn(|_| AtomicPtr::new(std::ptr::null_mut())),
        active: AtomicUsize::new(0),
        old,
    }));
    match ROUTER.compare_exchange(std::ptr::null_mut(), r, Ordering::AcqRel, Ordering::Acquire) {
        Ok(_) => {
            // SAFETY: zeroed sigaction, then fields set; handler has the SA_SIGINFO signature.
            let mut sa: libc::sigaction = unsafe { std::mem::zeroed() };
            sa.sa_sigaction = handler as *const () as usize;
            sa.sa_flags = libc::SA_SIGINFO | libc::SA_NODEFER | libc::SA_ONSTACK;
            unsafe { libc::sigemptyset(&mut sa.sa_mask) };
            if unsafe { libc::sigaction(libc::SIGSEGV, &sa, std::ptr::null_mut()) } != 0 {
                return Err(Error::Os(
                    "sigaction install",
                    std::io::Error::last_os_error(),
                ));
            }
            // SAFETY: just published, leaked for the process lifetime.
            Ok(FaultRouter { r: unsafe { &*r } })
        }
        Err(existing) => {
            // SAFETY: `r` was never published; reclaim it.
            drop(unsafe { Box::from_raw(r) });
            Ok(FaultRouter {
                r: unsafe { &*existing },
            })
        }
    }
}

#[cfg(not(unix))]
pub fn install() -> Result<FaultRouter> {
    Err(Error::Unsupported(
        "signal router (use the host's exception handler)".into(),
    ))
}

impl FaultRouter {
    /// Adds a hook; it sees every fault until removed.
    pub fn add(&self, hook: Arc<dyn FaultHook>) -> Result<HookId> {
        let p = Box::into_raw(Box::new(hook));
        for (i, s) in self.r.hooks.iter().enumerate() {
            if s.compare_exchange(std::ptr::null_mut(), p, Ordering::SeqCst, Ordering::SeqCst)
                .is_ok()
            {
                return Ok(HookId(i));
            }
        }
        // SAFETY: not published.
        drop(unsafe { Box::from_raw(p) });
        Err(Error::Capacity("fault hook slots"))
    }

    /// Removes a hook and waits until no handler can still be running it.
    pub fn remove(&self, id: HookId) {
        let p = self.r.hooks[id.0].swap(std::ptr::null_mut(), Ordering::SeqCst);
        while self.r.active.load(Ordering::SeqCst) != 0 {
            std::thread::yield_now();
        }
        if !p.is_null() {
            // SAFETY: unpublished above and no handler is inside the hook scan any more; a handler
            // entering later loads the null slot.
            drop(unsafe { Box::from_raw(p) });
        }
    }
}

/// Fault address and write flag from the signal context.
#[cfg(unix)]
fn fault_info(info: *mut libc::siginfo_t, _ctx: *mut libc::c_void) -> (u64, bool) {
    // SAFETY: the kernel passes a valid siginfo for SA_SIGINFO handlers.
    let addr = unsafe { (*info).si_addr() } as u64;
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    let write = {
        // SAFETY: on x86_64 Linux the third argument is a ucontext_t; REG_ERR holds the page
        // fault error code whose bit 1 means "write access".
        let uc = _ctx as *const libc::ucontext_t;
        unsafe { ((*uc).uc_mcontext.gregs[libc::REG_ERR as usize] & 2) != 0 }
    };
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    let write = true;
    (addr, write)
}

#[cfg(unix)]
extern "C" fn handler(sig: libc::c_int, info: *mut libc::siginfo_t, ctx: *mut libc::c_void) {
    let r = ROUTER.load(Ordering::Acquire);
    if r.is_null() {
        default_and_return(sig);
        return;
    }
    // SAFETY: published routers are never freed.
    let r = unsafe { &*r };
    let (addr, write) = fault_info(info, ctx);
    r.active.fetch_add(1, Ordering::SeqCst);
    for s in &r.hooks {
        let p = s.load(Ordering::SeqCst);
        if p.is_null() {
            continue;
        }
        // SAFETY: a published hook stays alive while `active` is nonzero (see `remove`).
        if unsafe { (*p).on_fault(addr, write) } == FaultAction::Handled {
            r.active.fetch_sub(1, Ordering::SeqCst);
            return;
        }
    }
    r.active.fetch_sub(1, Ordering::SeqCst);
    // Chain to the previous handler.
    let old = &r.old;
    let h = old.sa_sigaction;
    if h == libc::SIG_DFL || h == libc::SIG_IGN {
        default_and_return(sig);
    } else if old.sa_flags & libc::SA_SIGINFO != 0 {
        // SAFETY: the previous handler was installed with the SA_SIGINFO signature.
        let f: extern "C" fn(libc::c_int, *mut libc::siginfo_t, *mut libc::c_void) =
            unsafe { std::mem::transmute(h) };
        f(sig, info, ctx);
    } else {
        // SAFETY: the previous handler was installed with the plain signature.
        let f: extern "C" fn(libc::c_int) = unsafe { std::mem::transmute(h) };
        f(sig);
    }
}

/// Restores the default action; returning re-executes the faulting access, which then
/// terminates the process the normal way.
#[cfg(unix)]
fn default_and_return(sig: libc::c_int) {
    // SAFETY: plain disposition change, async-signal-safe.
    unsafe {
        let mut sa: libc::sigaction = std::mem::zeroed();
        sa.sa_sigaction = libc::SIG_DFL;
        libc::sigemptyset(&mut sa.sa_mask);
        libc::sigaction(sig, &sa, std::ptr::null_mut());
    }
}
