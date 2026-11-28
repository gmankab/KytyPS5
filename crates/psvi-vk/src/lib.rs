//! Explicit-context Vulkan wrapper for PSVI (ARCHITECTURE §4.4 layer 3), built on `ash`.
//!
//! - [`Context`]: instance + device chosen by [`DevicePolicy`] (CPU devices only unless
//!   `PSVI_ALLOW_REAL_GPU=1` and the policy asks for a real GPU), runtime feature probing with a
//!   [`Capabilities`] report ([`caps::FEATURES`] lists required/optional features and why).
//! - [`SubmitQueue`]: one timeline semaphore per queue, `submit(batch) -> value`, no fences.
//! - [`CommandPool`] per thread, [`Recorder`] for primaries and dynamic-rendering secondaries,
//!   [`CommandList`]s returned to their pool by timeline value (release tokens).
//! - [`Buffer`] on `gpu-allocator`, [`MirrorBuffer`] for one-write-per-segment uploads.
//! - [`OffscreenTarget`] + readback, [`compare`] for golden images.
//! - [`TimestampPool`], [`Breadcrumbs`], debug-utils names and labels.
//! - [`indirect`]: CPU guards for indirect records and calls (§3.4).
//!
//! A platform crate (layer 3): it depends on no PSVI crate. The glue that lets the label table
//! of `psvi-sync` run on a [`Timeline`] lives in the assembly crate (`psvi-backend`, feature
//! `gpu`), so neither depends on the other.
//!
//! No globals: everything hangs off a [`Context`]. All `unsafe` is confined to this crate and each
//! block states its contract. Resource lifetime across GPU use is the caller's responsibility:
//! keep resources alive until their last use completes, or hand them to
//! [`Timeline::defer_until`].

#![deny(unsafe_op_in_unsafe_fn)]
#![warn(clippy::undocumented_unsafe_blocks)]

pub mod caps;
mod commands;
pub mod compare;
mod compile;
mod context;
mod debug;
mod descriptor;
mod error;
pub mod format;
mod image;
pub mod indirect;
mod lifetime;
mod memory;
mod pipeline;
mod query;
mod queue;
mod record;
mod sampler;
mod wsi;

pub use ash::vk;
pub use caps::{Capabilities, FeatureStatus, Features, HeapInfo, Limits};
pub use commands::{
    ColorAttachment, CommandList, CommandPool, ImageTransition, Level, LoadOp, MemoryDependency,
    PoolStats, Recorder, RenderingInheritance,
};
pub use compile::CompileContext;
pub use context::{
    ALLOW_REAL_GPU_ENV, Context, ContextConfig, DeviceContext, DeviceOptions, DevicePolicy,
    HeapBudget, MemoryBudget, SurfaceSupport, ValidationLog, device_acceptable,
};
pub use debug::{BreadcrumbState, Breadcrumbs};
pub use descriptor::{
    BindingDesc, Descriptor, DescriptorPool, DescriptorResource, DescriptorSet,
    DescriptorSetLayout, SetLayoutKind,
};
pub use error::VkError;
pub use format::{FormatSupport, ImageFormatLimits};
pub use image::{
    Image, ImageDesc, ImageKind, ImageView, OffscreenTarget, ViewDesc, full_mip_count, mip_extent,
};
pub use memory::{Buffer, BufferDesc, MemoryClass, MirrorBuffer};
pub use pipeline::{
    BlendAttachment, ComputePipeline, DepthState, ExecutableStats, GraphicsDesc, GraphicsPipeline,
    GraphicsPipelineDesc, Layout, MultisampleState, PipelineFlags, RasterState, ShaderModule,
    ShaderStage, SpecConstants, StatValue, Statistic,
};
pub use query::{RegionTime, TimestampPool};
pub use queue::{Batch, SubmitQueue, Timeline};
pub use record::{
    AttachmentLoad, BufferBarrier, ImageBarrier, MAX_BIND_SETS, MAX_PUSH_SLICE, MAX_VERTEX_BUFFERS,
    RenderingAttachment, RenderingDesc,
};
pub use sampler::{Sampler, SamplerDesc, SamplerFallbacks};
pub use wsi::{Acquired, Frame, Presented, Surface, SurfaceInfo, Swapchain, SwapchainDesc};
