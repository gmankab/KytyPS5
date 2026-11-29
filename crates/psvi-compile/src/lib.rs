//! psvi-compile: the asynchronous compile service of ARCHITECTURE §8.
//!
//! - [`service::Service`]: own worker pool, a priority queue (needed-now > registered >
//!   predicted), de-duplication of identical requests, [`service::Handle`]s that become ready
//!   exactly once (pollable without blocking, waitable without polling), the three first-seen
//!   policies, counters ([`stats::StatsSnapshot`]), compiler errors mapped to a
//!   [`service::SafeLaneReason`] instead of failing.
//! - [`store::StoreCompiler`]: the real [`service::Compiler`]: modules from the shader store ->
//!   layouts -> Vulkan pipelines (`psvi-pipeline`), with module/layout caches and the driver
//!   pipeline cache (load/save with a size budget).
//! - [`facts`]: translator module info -> pipeline facts and the binding facts every host uses.
//!
//! No global state: everything hangs off the service value.
#![forbid(unsafe_code)]

mod sync;

#[cfg(not(loom))]
pub mod facts;
pub mod ready;
#[cfg(not(loom))]
pub mod service;
pub mod spirv_override;
#[cfg(not(loom))]
pub mod stats;
#[cfg(not(loom))]
pub mod store;
#[cfg(not(loom))]
pub mod translate;
