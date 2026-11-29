//! Compiler-independent walk programs (see README): format ([`program`]), executor ([`exec`]),
//! fixed materialization rules ([`materialize`]), front end A for the C++ translator's plans
//! ([`old`]), and the material/per-draw partition ([`partition`]).
#![forbid(unsafe_code)]

pub mod exec;
pub mod fast;
pub mod format;
mod indirect;
pub mod materialize;
pub mod old;
pub mod partition;
pub mod program;

pub use exec::{Config, Inputs, WalkContext, WalkError, WalkMemory, WalkOutput};
pub use materialize::{Descriptor, HeapRequest, HeapRows, ImageHeap};
pub use program::Program;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("invalid program: {0}")]
    Invalid(String),
    #[error("plan decode: {0}")]
    Decode(String),
}
