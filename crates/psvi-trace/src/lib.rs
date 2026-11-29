//! The PSVI trace format (ARCHITECTURE §3.1): a directory of memory-mappable files holding the
//! ordered intake events of N frames, only the guest pages they reference (uncompressed,
//! page-aligned, indexed by guest address), the pages the CPU changed between events, and
//! optional `gpu-state` / `golden` sections. See [`format`] for the layouts.
//!
//! [`Trace::open`] maps the files and validates every index (a trace is untrusted input), so
//! opening costs milliseconds regardless of size. [`TraceMemory`] is guest memory as of any
//! event: baseline plus deltas, looked up per page (binary search), with borrowed views into
//! the mapping. With the `convert` feature, [`convert`] turns a KytyPS5 capture into a trace.
//!
//! `unsafe` is used only to memory-map files (see `reader::map_file`).

#![deny(unsafe_code)]

#[cfg(feature = "convert")]
pub mod convert;
pub mod format;
pub mod gold;
#[cfg(feature = "convert")]
pub mod gold_convert;
mod reader;
#[cfg(feature = "convert")]
pub mod testing;
mod writer;

pub use format::{DeltaEntry, FrameEntry, PAGE_BYTES, PageEntry, SectionRecord};
pub use gold::{
    Aspect, DataRef, DataStatus, GoldIndex, GoldenBufferRange, GoldenPass, GoldenPassBuffers,
    GoldenTarget, GpuImage, GpuSubresource, ImageKey, ImageMatch, ImageQuery, PassEnd, PassKind,
    Role, TexelLayout,
};
pub use reader::{
    Event, EventRecord, FileInfo, Header, Image, NotRecorded, OpenOptions, Sections, Trace,
    TraceMemory,
};
pub use writer::{BlobStats, SectionInput, TraceWriter, WriteStats};

use std::path::{Path, PathBuf};

/// Errors of this crate.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("{path}: {source}")]
    Io {
        path: PathBuf,
        source: std::io::Error,
    },
    #[error("bad trace: {0}")]
    Format(String),
    #[error("checksum mismatch: {0}")]
    Checksum(String),
    #[error("{0}: exists and is not empty (refusing to overwrite)")]
    Exists(PathBuf),
    #[error("capture: {0}")]
    Capture(String),
    #[error("{0}")]
    Usage(String),
}

impl Error {
    pub(crate) fn io(path: &Path, source: std::io::Error) -> Self {
        Self::Io {
            path: path.to_path_buf(),
            source,
        }
    }
}

pub type Result<T> = std::result::Result<T, Error>;
