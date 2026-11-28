//! Memory coherence (ARCHITECTURE §7): which guest bytes the CPU changed, per ownership class.
//!
//! - [`tracker`]: the [`tracker::WriteTracker`] interface and the candidate mechanisms
//!   ([`mprotect`], [`uffd`], [`softdirty`], [`hash`], Windows [`writewatch`]).
//! - [`signal`]: SIGSEGV routing for the protection-based paths (stand-alone hosts and tests;
//!   inside the emulator the host's handler calls the hooks).
//!
//! `unsafe` is allowed in this crate for the OS interfaces (page protection, userfaultfd,
//! pagemap, signal handlers, reading guest memory that other threads write); each block states
//! its contract. Every Linux-only mechanism is behind `cfg(target_os = "linux")`; other targets
//! get the portable hashing tracker and, on Windows, the write-watch sketch.

pub mod descriptor;
pub mod hash;
pub mod ranges;
pub mod registry;
pub mod signal;
pub mod tracker;
pub mod util;
#[cfg(target_os = "linux")]
pub mod workload;

#[cfg(feature = "cache")]
pub mod cache_adapter;
#[cfg(unix)]
pub mod gpu_owned;
#[cfg(target_os = "linux")]
pub mod mprotect;
#[cfg(target_os = "linux")]
pub mod softdirty;
#[cfg(target_os = "linux")]
pub mod uffd;
#[cfg(windows)]
pub mod writewatch;

/// Tracking granularity (bytes).
pub const PAGE: u64 = 4096;

/// Errors of this crate.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("unsupported: {0}")]
    Unsupported(String),
    #[error("{0}: {1}")]
    Os(&'static str, std::io::Error),
    #[error("range {0:#x?} outside the tracked window")]
    OutOfWindow(std::ops::Range<u64>),
    #[error("out of {0}")]
    Capacity(&'static str),
    #[error("invalid argument: {0}")]
    Invalid(String),
}

pub type Result<T> = std::result::Result<T, Error>;
