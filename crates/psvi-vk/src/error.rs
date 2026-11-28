//! The crate's error type.

use ash::vk;

use crate::indirect::IndirectViolation;

/// Errors of the Vulkan wrapper.
#[derive(Debug, thiserror::Error)]
pub enum VkError {
    /// The Vulkan loader could not be loaded.
    #[error("cannot load the Vulkan loader: {0}")]
    Loading(String),
    /// A Vulkan call failed.
    #[error("{call} failed: {result:?}")]
    Vk {
        call: &'static str,
        result: vk::Result,
    },
    /// The device was lost. Read the breadcrumbs.
    #[error("device lost (in {call})")]
    DeviceLost { call: &'static str },
    /// No device passed the selection policy.
    #[error("no suitable device: {0}")]
    NoSuitableDevice(String),
    /// Validation was requested but the Khronos validation layer is not installed.
    #[error("VK_LAYER_KHRONOS_validation requested but not available")]
    MissingValidationLayer,
    /// A required feature, extension or limit is missing.
    #[error("unsupported: {0}")]
    Unsupported(String),
    /// Memory allocation failed.
    #[error("allocation failed: {0}")]
    Allocation(String),
    /// A range is outside a buffer or mapping.
    #[error("range {offset:#x}+{len:#x} outside {what} of size {size:#x}")]
    OutOfBounds {
        what: &'static str,
        offset: u64,
        len: u64,
        size: u64,
    },
    /// An indirect argument record or indirect command failed the CPU guard.
    #[error("indirect guard: {0}")]
    Indirect(#[from] IndirectViolation),
    /// Two images to compare differ in size.
    #[error("image size mismatch: {0}")]
    SizeMismatch(String),
    /// A bounded wait timed out.
    #[error("timed out waiting for {0}")]
    Timeout(&'static str),
    /// A command buffer, pool or object was used in a way the wrapper does not allow.
    #[error("misuse: {0}")]
    Misuse(&'static str),
}

/// Maps a Vulkan result to the crate error, recognising device loss.
pub(crate) fn vk_err(call: &'static str, result: vk::Result) -> VkError {
    if result == vk::Result::ERROR_DEVICE_LOST {
        VkError::DeviceLost { call }
    } else {
        VkError::Vk { call, result }
    }
}

/// Extension for `VkResult<T>`.
pub(crate) trait VkResultExt<T> {
    fn ctx(self, call: &'static str) -> Result<T, VkError>;
}

impl<T> VkResultExt<T> for Result<T, vk::Result> {
    fn ctx(self, call: &'static str) -> Result<T, VkError> {
        self.map_err(|r| vk_err(call, r))
    }
}
