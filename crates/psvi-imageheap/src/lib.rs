//! Image heap (ARCHITECTURE §10 item 1, "descriptor pool mirror"). See README.md.
//!
//! `unsafe` is confined to [`vkx`] (raw descriptor writes of views created outside `psvi-vk`, and
//! binding set 1 into layouts created elsewhere); every block states its contract.
#![deny(unsafe_code)]

pub mod check;
pub mod gpu;
/// The CPU half lives in `psvi-imageheap-core` (no Vulkan); re-exported under the old paths.
pub use psvi_imageheap_core::{arena, mirror, source};
#[allow(unsafe_code)]
pub mod vkx;

pub use gpu::{ElementView, GpuHeap, HeapConfig, Resolved, TextureSource, Unresolved};
pub use mirror::{
    Answer, Classifier, ElementKey, Mirror, NewElement, Packet, RootKey, SlotStore, TableSource,
};
pub use source::{Acquired, Frozen, FrozenSource, Publisher, SerialSource};

/// Descriptor set index of the image heap (`IR::ImageHeapSet`).
pub const SET_INDEX: u32 = 1;

/// Errors of this crate.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("vulkan: {0}")]
    Vulkan(String),
    #[error("unsupported: {0}")]
    Unsupported(&'static str),
    #[error("{0}")]
    Misuse(&'static str),
}

/// SPIR-V of the test shader `shaders/heap_sample.comp` (empty without `glslc`): samples the heap
/// through a view's slot words like translated shaders do (tests, GPU checks).
pub const HEAP_SAMPLE_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/heap_sample.spv"));
