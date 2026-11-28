//! A compile-only context flavour: creates shader modules, layouts and pipelines and reads
//! compiler statistics, and provably cannot submit work.
//!
//! The guarantee is in the types: a [`CompileContext`] has no queue (the device's queue is never
//! retrieved), exposes no raw device, and every type that records or submits
//! ([`crate::CommandPool`], [`crate::SubmitQueue`], [`crate::TimestampPool`],
//! [`crate::Breadcrumbs`], [`crate::MirrorBuffer`], swapchains) is constructed from a
//! [`crate::Context`] only. This does not compile:
//!
//! ```compile_fail
//! let c = psvi_vk::CompileContext::new(&psvi_vk::ContextConfig::default()).unwrap();
//! let pool = psvi_vk::CommandPool::new(&c, "no");
//! ```
//!
//! nor this:
//!
//! ```compile_fail
//! let c = psvi_vk::CompileContext::new(&psvi_vk::ContextConfig::default()).unwrap();
//! let q = c.queue();
//! ```

use std::sync::Arc;

use crate::caps::Capabilities;
use crate::context::{
    ContextConfig, DeviceContext, DeviceOptions, DeviceShared, ValidationLog, create_shared, sealed,
};
use crate::error::VkError;

/// Instance + device without a queue. Same device policy as [`crate::Context`] (CPU devices
/// unless `PSVI_ALLOW_REAL_GPU=1` and the policy asks for a real GPU) and the same feature
/// set, so pipelines compiled here match the ones the renderer creates.
pub struct CompileContext {
    shared: Arc<DeviceShared>,
}

impl sealed::Sealed for CompileContext {
    #[inline]
    fn shared(&self) -> &Arc<DeviceShared> {
        &self.shared
    }
}
impl DeviceContext for CompileContext {}

impl CompileContext {
    pub fn new(config: &ContextConfig) -> Result<Self, VkError> {
        Self::with_options(config, &DeviceOptions::default())
    }

    /// With device options (surfaces are ignored: no presentation without a queue).
    pub fn with_options(config: &ContextConfig, options: &DeviceOptions) -> Result<Self, VkError> {
        let opts = DeviceOptions {
            surfaces: crate::context::SurfaceSupport::None,
            ..options.clone()
        };
        let (shared, queue) = create_shared(config, &opts, false)?;
        debug_assert!(queue.is_none());
        Ok(Self { shared })
    }

    /// The device's capabilities.
    #[must_use]
    pub fn caps(&self) -> &Capabilities {
        &self.shared.caps
    }

    /// Validation messages captured so far.
    #[must_use]
    pub fn validation(&self) -> &ValidationLog {
        &self.shared.log
    }
}
