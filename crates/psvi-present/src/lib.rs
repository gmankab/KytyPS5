//! Presentation (ARCHITECTURE §2 "presentation", §6 flip row).
//!
//! - [`format`]: display buffers as the title registers them, mapped like the reference.
//! - [`fit`], [`params`]: where and how the frame lands in the window image.
//! - [`oracle`]: CPU implementation of the reference presenter's scale/convert step.
//! - [`gpu`]: the same step recorded on the GPU (blit, or the conversion draw).
//! - [`flip`]: flip status, "safe for rendering", flip events and the pacing policy, driven by
//!   timeline completions and pacing events (no polling).
//! - [`swapchain`]: create/recreate/acquire/present policy behind `Surface`/`SwapchainBackend`.
//!
//! `unsafe` is confined to [`gpu`] (raw Vulkan calls the wrapper does not cover yet).

#![deny(unsafe_code)]

pub mod fit;
pub mod flip;
pub mod format;
pub mod gpu;
pub mod oracle;
pub mod params;
pub mod swapchain;

pub use fit::{Filter, Rect, ScaleMode};
pub use flip::{FlipSink, FlipStatus, FlipTracker, FramePacing};
pub use params::PresentParams;

/// Errors of this crate.
#[derive(Debug, thiserror::Error)]
pub enum PresentError {
    #[error("guest data: {0}")]
    Guest(&'static str),
    #[error("unsupported video-out pixel format {0:#018x}")]
    UnsupportedPixelFormat(u64),
    #[error("unsupported image format {0:?}")]
    UnsupportedFormat(ash::vk::Format),
    #[error("misuse: {0}")]
    Misuse(&'static str),
    #[error("conversion shaders were not compiled (glslc missing at build time)")]
    ShadersMissing,
    #[error("{0} failed: {1}")]
    Vulkan(&'static str, ash::vk::Result),
    #[error(transparent)]
    Vk(#[from] psvi_vk::VkError),
}
