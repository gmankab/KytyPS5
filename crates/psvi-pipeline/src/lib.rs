//! psvi-pipeline: turns translator output into Vulkan objects with exactly the layout the
//! translated SPIR-V expects (ARCHITECTURE §10: the fixed binding scheme is kept so the warm
//! shader store stays valid).
//!
//! - [`layout`] (pure data, `forbid(unsafe_code)`): binding kinds, `NativeBinding`, push data,
//!   [`layout::ModuleFacts`] and the per-pipeline [`layout::PipelineLayoutDesc`].
//! - [`key`] (pure data, `forbid(unsafe_code)`): the 548-byte graphics pipeline key with an
//!   exact byte encoding and the builder from resolved inputs.
//! - [`vk`]: Vulkan creation (descriptor set layouts, pipeline layouts, shader modules, compute
//!   and graphics pipelines, driver pipeline cache). The only module with `unsafe`.
//! - [`device`]: a compile-only device (own instance, no queue is ever retrieved, so nothing can
//!   be submitted) with the feature set the translated SPIR-V needs.
#![deny(unsafe_code)]

pub mod key;
pub mod layout;
