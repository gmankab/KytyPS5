//! The crate's single error type.

/// Errors of the static shader study.
#[derive(Debug, thiserror::Error)]
pub enum GpustatError {
    /// The SPIR-V word stream is malformed.
    #[error("bad SPIR-V: {0}")]
    BadSpirv(String),
    /// A file or stream could not be read or written.
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
    /// A table or argument could not be parsed.
    #[error("parse: {0}")]
    Parse(String),
    /// A Vulkan call failed or the device does not qualify.
    #[error("vulkan: {0}")]
    Vulkan(String),
    /// An external tool (spirv-opt, glslang) failed.
    #[error("tool: {0}")]
    Tool(String),
}

/// Result alias.
pub type Result<T> = std::result::Result<T, GpustatError>;
