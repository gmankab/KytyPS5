//! Concurrent resource caches (ARCHITECTURE §5.3, §7, §7.2).
//!
//! | Cache | Key | Notes |
//! |---|---|---|
//! | [`buffers::ClassAMirror`] | guest address (1:1) | command-chunk pool, one mapped write per released range |
//! | [`buffers::PageTable`] | 16 KiB guest page | device address per page + fault bitmap, reference layout |
//! | [`buffers::GuestBufferCache`] | aligned guest range | class-B buffers, uploads on creation and on [`coherence::Coherence`] change |
//! | [`textures::TextureCache`] | [`psvi_desc::ImageKey`] / view / target keys | detiled through [`psvi_detile::Detiler`] (CPU or [`gpu_detile::GpuDetiler`]) |
//! | [`samplers::SamplerCache`] | decoded sampler state | |
//!
//! Concurrency: lookups take no lock ([`map::RcuMap`]: one atomic snapshot load per lookup,
//! per-worker counters), creation inserts through per-shard writers, entries are immutable once
//! published, no lock is held while guest memory is read, there is no global state. Every cache
//! has a byte budget with least-recently-used eviction by frame stamp; evicted objects are
//! destroyed when the timeline passes the last submitted value.
//!
//! `unsafe` is used only for the raw Vulkan objects `psvi-vk` does not wrap yet (images, views,
//! samplers, copy and dispatch commands); each block states its contract. Only the modules that
//! hold such objects allow it.
#![deny(unsafe_code)]

#[allow(unsafe_code)]
pub mod buffers;
pub mod coherence;
#[allow(unsafe_code)]
pub mod gpu;
#[allow(unsafe_code)]
pub mod gpu_detile;
pub mod map;
pub mod samplers;
pub mod stats;
#[allow(unsafe_code)]
pub mod textures;

/// Errors of this crate.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum Error {
    #[error("unsupported: {0}")]
    Unsupported(String),
    #[error("vulkan: {0}")]
    Vulkan(String),
    #[error("guest memory: {0}")]
    Memory(String),
    #[error("over budget: need {need} bytes, budget {budget}")]
    Budget { need: u64, budget: u64 },
    #[error("lock poisoned")]
    Poisoned,
    #[error("{0}")]
    Detile(String),
}
