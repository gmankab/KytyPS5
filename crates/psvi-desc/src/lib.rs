//! Pure decoding of the guest's resource descriptors into plain data, and their mapping to
//! Vulkan state.
//!
//! - [`BufferDescriptor`] (V#), [`TextureDescriptor`] (T#) with the [`ImageKey`] / [`ViewDesc`]
//!   it selects, [`SamplerDescriptor`] (S#) with [`SamplerParams`].
//! - [`ColorTarget`] / [`DepthTarget`] from the context registers.
//! - [`vkmap`]: guest format -> Vulkan format, and the formats that need a conversion
//!   ([`vkmap::conversion_table`]).
//! - [`oracle`]: reader of the resource snapshots in an oracle dump (for statistics and tests).
//!
//! Field layouts and mapping rules are ported from KytyPS5 (GPL-2.0, see NOTICE). Every input
//! bit pattern decodes; derivations that cannot be represented return [`Error`], never panic.

#![forbid(unsafe_code)]

pub mod buffer;
pub mod format;
pub mod oracle;
pub mod sampler;
pub mod swizzle;
pub mod target;
pub mod texture;
pub mod vkmap;

pub use buffer::BufferDescriptor;
pub use format::{BufferFormat, NumType, NumericClass};
pub use sampler::{SamplerDescriptor, SamplerParams, SamplerUsage};
pub use swizzle::{CompSel, ComponentMapping, Swizzle, ViewSwizzle};
pub use target::{ColorTarget, DepthKey, DepthTarget, TargetKey};
pub use texture::{
    ImageDim, ImageKey, ImageType, Metadata, TextureBinding, TextureDescriptor, TextureUsage, TileMode,
    ViewDesc, ViewType,
};

/// Errors of this crate.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum Error {
    /// Null descriptor (base address 0).
    #[error("null descriptor")]
    Null,
    /// The descriptor is valid guest data but has no host representation here.
    #[error("unsupported: {0}")]
    Unsupported(String),
    /// Malformed input (oracle files).
    #[error("malformed: {0}")]
    Malformed(String),
    #[error("io: {0}")]
    Io(String),
}
