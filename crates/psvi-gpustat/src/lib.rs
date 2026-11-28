//! Static (compile-only) study of the translated shaders.
//!
//! Counts constructs in the translator's SPIR-V output ([`analyze`]), counts guest instructions
//! ([`guest`]), reflects module interfaces for compile-only pipelines ([`reflect`]), and builds
//! rewrite variants that strip specific emulation overheads ([`rewrite`]) so that driver-reported
//! code sizes can be compared. Nothing here executes a shader.
#![forbid(unsafe_code)]

pub mod analyze;
pub mod error;
pub mod guest;
pub mod reflect;
pub mod rewrite;
pub mod spirv;
pub mod table;

pub use error::{GpustatError, Result};
