//! Memory coherence (ARCHITECTURE §7): which guest bytes the CPU changed, per ownership class.
//!
//! - [`registry`]: ownership classes A-E, the per-frame epoch, the lock-free
//!   [`registry::ChangeTable::changed`] query the caches use, and the [`registry::FrameDriver`]
//!   that runs the trackers once per frame.
//! - [`descriptor`]: slot-granular change reports for a descriptor table edited in place.
//! - [`gpu_owned`]: class E, GPU-written ranges fetched on the first CPU access.
//! - [`tracker`]: the [`tracker::WriteTracker`] interface and the candidate mechanisms
//!   ([`uffd`] chosen for class B on Linux, [`mprotect`] as fallback for mappings userfaultfd
//!   refuses, [`hash`] for small hot ranges, [`softdirty`] measured and rejected; on Windows
//!   `vprotect`, the page-protection tracker the live path uses, and `writewatch`, sketched).
//! - [`signal`]: fault routing for the protection-based paths (SIGSEGV on unix, a vectored
//!   exception handler on Windows; stand-alone hosts and tests: inside the emulator the host's
//!   handler calls [`signal::FaultHook::on_fault`]).
//! - [`os`]: the page-protection and yield helpers class E uses.
//! - `workload` + the `psvi-coherence-bench` binary: the measurement that chose the mechanism
//!   (Linux and Windows).
//!
//! ## Mechanism per data class (from the benchmark, see the crate report)
//!
//! | Data | Class | Mechanism |
//! |---|---|---|
//! | Command-chunk pool | A | none; copied per released segment |
//! | Small per-frame ranges read by walks | (not cached) | none: walks read guest memory directly; derived caches key by content hash |
//! | Streamed textures, vertex/index data | B | asynchronous write-protect + `PAGEMAP_SCAN` (no signal on game threads) |
//! | Texture-descriptor pool (4.5 MiB) | B + [`descriptor`] | write-protect scan, then slot compare against a shadow on dirty pages |
//! | Small ranges written every frame and cached | B hot | content hash at the frame boundary |
//! | dma-buf (VM_PFNMAP) backed guest ranges | B | protection faults (userfaultfd refuses them) |
//! | GPU-written, CPU-read (timer queries, debug ring, fog readback) | E | inaccessible + fetch on fault |
//!
//! ## Integration into the emulator process
//!
//! The old emulator owns SIGSEGV (its handler dispatches to its page tracker). Asynchronous
//! write-protect needs no handler, and it coexists with that tracker: a page protected by both
//! faults to the old handler first (VMA permission), which unprotects it; the retried write is
//! then resolved by the kernel's write-protect path, so both see it. The old handler must call
//! PSVI's hooks ([`registry::FrameDriver::fault_hooks`]: class E and the fallback tracker)
//! before its own. Writes the emulator makes through the fault-free backing alias bypass every
//! mechanism (different page tables) and must be declared explicitly. Unmapping or re-mapping
//! guest memory must be reported ([`registry::ChangeTable::forget`]).
//!
//! The crate denies `unsafe_code`; the OS-interface modules allow it, each with a stated
//! reason at the top. `unsafe` is used (page protection, userfaultfd,
//! pagemap, signal handlers, reading guest memory that other threads write); each block states
//! its contract. Every Linux-only mechanism is behind `cfg(target_os = "linux")`; other targets
//! get the portable hashing tracker and, on Windows, the page-protection tracker (`vprotect`)
//! and the write-watch sketch. Class E ([`gpu_owned`]) works on unix and Windows
//! (`VirtualProtect` + a vectored exception handler).

#![deny(unsafe_code)]

pub mod descriptor;
pub mod hash;
pub mod oracle;
pub mod os;
pub mod ranges;
pub mod registry;
pub mod signal;
pub mod tracker;
pub mod util;
#[cfg(any(target_os = "linux", windows))]
pub mod workload;

#[cfg(feature = "cache")]
pub mod cache_adapter;
#[cfg(any(unix, windows))]
pub mod gpu_owned;
#[cfg(target_os = "linux")]
pub mod mprotect;
#[cfg(target_os = "linux")]
pub mod softdirty;
#[cfg(target_os = "linux")]
pub mod uffd;
#[cfg(windows)]
pub mod vprotect;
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

pub use oracle::Coherence;

pub type Result<T> = std::result::Result<T, Error>;
