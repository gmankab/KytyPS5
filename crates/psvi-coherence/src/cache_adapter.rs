//! Adapter: [`crate::registry::Coherence`] as `psvi_cache::coherence::Coherence`.
//!
//! The cache's contract ("true if any byte of `range` may have been written by the CPU after
//! `epoch`, the frame at which the cache last read the range") is exactly
//! [`crate::registry::ChangeTable::changed`], provided the cache's `frame` numbers are this
//! crate's epochs: the backend passes `FrameReport::epoch` (from `FrameDriver::begin_frame`) as
//! the cache's frame number. Behind the `cache` feature because `psvi-cache` pulls in the Vulkan
//! stack and stage crates should not depend on each other (ARCHITECTURE §4.4); the backend can
//! equally write this three-line impl itself.

use crate::registry::ChangeTable;
use std::ops::Range;
use std::sync::Arc;

/// Wraps the shared query side for the caches.
#[derive(Clone)]
pub struct CacheCoherence(pub Arc<ChangeTable>);

impl psvi_cache::coherence::Coherence for CacheCoherence {
    fn changed(&self, range: Range<u64>, epoch: u64) -> bool {
        self.0.changed(range, epoch)
    }
}
