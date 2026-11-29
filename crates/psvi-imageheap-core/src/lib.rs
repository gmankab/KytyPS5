// SPDX-License-Identifier: GPL-2.0-only
//! Image heap, CPU half (no Vulkan): [`mirror`] (tables, views, elements, slot words, packets),
//! [`source`] (walk sources: frozen lock-free answers and serial acquisition), [`arena`] (slot
//! buffers as ranges of one device-address range). The device side (set 1, element descriptors,
//! slot uploads) is `psvi-imageheap`. See that crate's README.
#![forbid(unsafe_code)]

pub mod arena;
pub mod mirror;
pub mod source;

pub use mirror::{
    Answer, Classifier, ElementKey, Mirror, NewElement, Packet, RootKey, SlotStore, TableSource,
};
pub use source::{Acquired, Frozen, FrozenSource, Publisher, SerialSource};
