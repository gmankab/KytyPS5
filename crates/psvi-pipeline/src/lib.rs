//! psvi-pipeline: turns translator output into Vulkan objects with exactly the layout the
//! translated SPIR-V expects (ARCHITECTURE §10: the fixed binding scheme is kept so the warm
//! shader store stays valid).
//!
//! - [`layout`] (pure data, `forbid(unsafe_code)`): binding kinds, `NativeBinding`, push data,
//!   [`layout::ModuleFacts`] and the per-pipeline [`layout::PipelineLayoutDesc`].
//! - [`key`] (pure data, `forbid(unsafe_code)`): the 548-byte graphics pipeline key with an
//!   exact byte encoding and the builder from resolved inputs.
//! - [`bind_facts`] (pure data): what descriptor binding needs of a compiled module.
//! - [`contract`] (pure data): key inputs from the resolve contract's `DrawState`.
//! - [`device`]: [`device::PipelineDevice`], a device that only creates layouts, modules and
//!   pipelines (no queue is ever retrieved, nothing can be submitted); a compile-only device of
//!   our own with the feature set the translated SPIR-V needs, or an adopted one.
//! - [`fuel`], [`mesh_outputs`] (pure SPIR-V passes every module meets before a driver gets
//!   it): loop iteration caps; mesh output counts clamped to the declared maxima.
//! - [`task`] (pure data): PSVI's task stage for `mesh_task` modules (built from
//!   `shaders/mesh_task.task`).
//! - [`vk`]: Vulkan creation (descriptor set layouts, pipeline layouts, shader modules, compute
//!   and graphics pipelines, driver pipeline cache).
//!
//! `unsafe` is confined to [`device`] and [`vk`] (Vulkan calls; each block states its contract).
#![deny(unsafe_code)]

pub mod bind_facts;
pub mod contract;
pub mod device;
pub mod fuel;
pub mod key;
pub mod layout;
pub mod mesh_outputs;
pub mod rect_list;
pub mod task;
pub mod trip;
pub mod vk;

pub use ash;

/// The crate's error type.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum Error {
    #[error("device: {0}")]
    Device(String),
    #[error("{what} failed: VkResult {result}")]
    Vulkan { what: &'static str, result: i32 },
    #[error("layout: {0}")]
    Layout(#[from] layout::LayoutError),
    #[error("key: {0}")]
    Key(#[from] key::KeyError),
    #[error("unsupported: {0}")]
    Unsupported(String),
    #[error("stage/key mismatch: {0}")]
    Mismatch(String),
    #[error("not SPIR-V")]
    BadSpirv,
    #[error("loop fuel: {0}")]
    Fuel(#[from] fuel::FuelError),
    #[error("mesh output clamp: {0}")]
    MeshClamp(#[from] mesh_outputs::ClampError),
    #[error("driver returned no pipeline")]
    NoPipeline,
    #[error("lock poisoned")]
    Poisoned,
    #[error("io: {0}")]
    Io(String),
}
