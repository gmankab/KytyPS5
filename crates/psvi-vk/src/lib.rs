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
//! - [`dgc`]: raw `VK_EXT_device_generated_commands` bindings (newer than `ash`; unused so far).
//!
//! A platform crate (layer 3): it depends on no PSVI crate. The glue that lets the label table
//! of `psvi-sync` run on a [`Timeline`] lives in the assembly crate (`psvi-backend`, feature
//! `gpu`), so neither depends on the other.
//!
//! No globals: everything hangs off a [`Context`]. All `unsafe` is confined to this crate and each
//! block states its contract.
//!
//! # GPU-object lifetimes (the one model for every crate)
//!
//! psvi-vk owns the lifetime of every Vulkan object. Callers never destroy handles:
//!
//! - **Wrapper objects** (buffers, images, views, samplers, set layouts, descriptor pools,
//!   pipeline layouts, modules, pipelines, pipeline caches, query pools, swapchains) retire
//!   themselves on drop. A retired object is destroyed only after (1) every command list that
//!   was *begun* before the drop has been submitted or abandoned — recorded-but-unsubmitted
//!   lists are covered — and (2) the timeline passed the last value submitted at that point
//!   ([`lifetime`] module). Recorder helpers take borrows of wrapper objects, so an object
//!   cannot be recorded after it was dropped.
//! - **Raw objects** created elsewhere on [`Context::raw_device`] enter the same model with
//!   [`DeviceContext::adopt`] (owned handle, retired on drop) or
//!   [`DeviceContext::retire_raw`].
//! - **Pins** keep arbitrary values alive until the GPU finished a particular list or batch:
//!   [`Recorder::pin`], [`Batch::pin`] (an `Arc` per object and list, never per command).
//!   [`Timeline::defer_until`] remains for values tied to a known timeline value.
//!
//! Bookkeeping is per command buffer (one short lock at begin and at retire), never per draw.
//! Destruction runs on submit, on [`Context::collect_garbage`] and at context teardown.

#![deny(unsafe_op_in_unsafe_fn)]
#![warn(clippy::undocumented_unsafe_blocks)]

pub mod accel;
pub mod caps;
mod commands;
pub mod compare;
mod compile;
mod context;
mod debug;
mod descriptor;
pub mod dgc;
mod error;
mod extfeat;
pub mod format;
pub mod host_import;
mod image;
pub mod indirect;
pub mod lifetime;
mod memory;
mod pipeline;
mod query;
mod queue;
mod record;
mod sampler;
mod wsi;

pub use ash::vk;
pub use caps::{Capabilities, FeatureStatus, Features, HeapInfo, Limits, MeshLimits};
pub use commands::{
    ColorAttachment, CommandList, CommandPool, ImageTransition, Level, LoadOp, MemoryDependency,
    Pin, PoolStats, Recorder, RenderingInheritance,
};
pub use compile::CompileContext;
pub use context::{
    ALLOW_REAL_GPU_ENV, Context, ContextConfig, DEVICE_NAME_ENV, DeviceContext, DeviceOptions,
    DevicePolicy, HeapBudget, MemoryBudget, SurfaceSupport, ValidationLog, device_acceptable,
    device_name_selected,
};
pub use debug::{BreadcrumbState, Breadcrumbs};
pub use descriptor::{
    BindingDesc, Descriptor, DescriptorPool, DescriptorSet, DescriptorSetLayout, SetLayoutKind,
};
pub use error::VkError;
pub use format::{FormatSupport, ImageFormatLimits};
pub use host_import::HostBuffer;
pub use image::{
    Image, ImageDesc, ImageKind, ImageView, OffscreenTarget, ViewDesc, full_mip_count, mip_extent,
};
pub use lifetime::{Adopted, RawObject};
pub use memory::{
    Buffer, BufferDesc, MemoryClass, MirrorBuffer, device_local_type_index, system_ram_types,
};
pub use pipeline::{
    BlendAttachment, CacheLoad, ComputePipeline, DepthState, ExecutableStats, GraphicsDesc,
    GraphicsPipeline, GraphicsPipelineDesc, Layout, MultisampleState, PipelineCache, PipelineFlags,
    RasterState, ShaderModule, ShaderStage, SpecConstants, StatValue, Statistic,
};
pub use query::{RegionTime, TimestampPool};
pub use queue::{Batch, CollectStats, SubmitQueue, Timeline};
pub use record::{
    AttachmentLoad, BufferBarrier, ImageBarrier, MAX_BIND_SETS, MAX_PUSH_SLICE, MAX_VERTEX_BUFFERS,
    RenderingAttachment, RenderingDesc,
};
pub use sampler::{Sampler, SamplerDesc, SamplerFallbacks};
pub use wsi::{Acquired, Frame, Presented, Surface, SurfaceInfo, Swapchain, SwapchainDesc};
