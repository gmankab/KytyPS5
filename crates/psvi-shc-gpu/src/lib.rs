//! Real-GPU test driver for modules of the experimental Rust shader compiler (`psvi-shc*`).
//!
//! Not wired into any stage: it loads a stored reference module and an override module written
//! by `shc-override`, creates their pipelines on the device (validation on by default), runs both
//! on identical deterministic inputs and compares every bound buffer byte for byte, and times
//! the dispatches. The binary is `shc-gpu`; every device process must be run under the GPU lock
//! (see docs of the binary).

pub mod bvh_mirror;
pub mod data;
pub mod gfx;
pub mod real;
pub mod realgpu;
pub mod reflect;
pub mod run;
pub mod wave;

/// Errors of this crate.
#[derive(Debug)]
pub enum Error {
    Io(std::io::Error),
    Vk(psvi_vk::VkError),
    Input(String),
    /// The module is outside what this driver binds (images, samplers, ...).
    Refused(String),
    /// A submit did not finish within the timeout: stop all GPU work.
    Hang(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(e) => write!(f, "io: {e}"),
            Self::Vk(e) => write!(f, "vulkan: {e}"),
            Self::Input(s) => write!(f, "input: {s}"),
            Self::Refused(s) => write!(f, "refused: {s}"),
            Self::Hang(s) => write!(f, "HANG: {s}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

impl From<psvi_vk::VkError> for Error {
    fn from(e: psvi_vk::VkError) -> Self {
        Self::Vk(e)
    }
}

pub type Result<T> = std::result::Result<T, Error>;
