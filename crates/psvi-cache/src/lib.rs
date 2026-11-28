//! Resource caches (ARCHITECTURE §5.3, §7).

pub mod gpu_detile;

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
