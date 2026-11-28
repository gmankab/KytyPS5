//! The change oracle the caches consume.
//!
//! Same shape as `psvi_cache::coherence::Coherence` today. It belongs in `psvi-host` (layer 1)
//! so that neither stage crate depends on the other (review B7); until it moves there it is
//! defined here and [`crate::registry::ChangeTable`] implements it. Moving it means: put this
//! trait (unchanged) into `psvi-host`, make `psvi-cache` use it instead of its own, and replace
//! this module by a re-export; the optional `cache` feature adapter then disappears.

use std::ops::Range;

/// Change oracle for guest memory.
pub trait Coherence: Send + Sync {
    /// True if any byte of `range` may have been written by the CPU after `epoch` (the frame
    /// at which the cache last read the range).
    fn changed(&self, range: Range<u64>, epoch: u64) -> bool;
}
