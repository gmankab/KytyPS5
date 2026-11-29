//! Image heap (ARCHITECTURE §10 item 1, "descriptor pool mirror").
#![forbid(unsafe_code)]

pub mod mirror;
pub mod source;

pub use mirror::{Answer, Classifier, ElementKey, Mirror, Packet, RootKey, SlotStore, TableSource};

/// Errors of this crate.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("vulkan: {0}")]
    Vulkan(String),
    #[error("{0}")]
    Misuse(&'static str),
}
