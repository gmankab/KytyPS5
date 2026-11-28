//! The host's log sink. FFI edge: calls foreign code.

#![allow(unsafe_code)]

use psvi_host::abi::LogFn;
use std::ffi::c_void;

/// The host's log sink (stderr when the host gave none).
#[derive(Clone, Copy)]
pub struct HostLog {
    log: Option<LogFn>,
    ctx: *const c_void,
}

// SAFETY: the interface contract requires `log` to be callable from any thread until destroy.
unsafe impl Send for HostLog {}
// SAFETY: as above.
unsafe impl Sync for HostLog {}

impl HostLog {
    pub fn new(log: Option<LogFn>, ctx: *const c_void) -> Self {
        Self { log, ctx }
    }

    pub fn line(&self, s: &str) {
        match self.log {
            // SAFETY: `s` is valid UTF-8 for `s.len()` bytes; the host copies it.
            Some(f) => unsafe { f(self.ctx, s.as_ptr(), s.len()) },
            None => eprintln!("{s}"),
        }
    }
}
