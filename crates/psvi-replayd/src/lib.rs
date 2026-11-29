//! The replay server (ARCHITECTURE §3.2): a long-lived process that maps traces once, loads
//! the backend library and reloads it when its file changes, and answers requests from the
//! thin client `psvi-replay` over a local socket.
//!
//! Transport: one JSON object per line each way, over a Unix domain socket (`unix:<path>`), or
//! TCP on loopback (`tcp:127.0.0.1:<port>`), which is the portable fallback and the default
//! on non-Unix systems (a named-pipe transport for Windows can replace it later).
//!
//! `unsafe` is confined to [`backend_lib`] (dynamic loading, the C boundary), [`perf`]
//! (thread CPU clock, perf_event) and [`load`] (CPU affinity for `--load`).

#![deny(unsafe_code)]

pub mod backend_lib;
pub mod gpu_resolve;
pub mod load;
pub mod perf;
pub mod render_heap;
pub mod server;
pub mod stats;
pub mod transport;

pub use server::{Request, Server};
pub use transport::Endpoint;

use std::path::PathBuf;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("{0}: {1}")]
    Io(PathBuf, std::io::Error),
    #[error("transport: {0}")]
    Transport(String),
    #[error("backend: {0}")]
    Backend(String),
    #[error("trace: {0}")]
    Trace(String),
    #[error("{0}")]
    Usage(String),
}

pub type Result<T> = std::result::Result<T, Error>;
