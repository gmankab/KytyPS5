//! How the caches learn that guest bytes changed (class B memory, ARCHITECTURE §7). The
//! detection mechanism (faults, write-watch, PAGEMAP_SCAN, host-visible backing) is not decided;
//! the caches only ask [`Coherence::changed`] once per entry per frame, outside any lock, and
//! rebuild the entry when the answer is yes.

use std::ops::Range;
use std::sync::RwLock;

/// Change oracle for guest memory.
pub trait Coherence: Send + Sync {
    /// True if any byte of `range` may have been written by the CPU after `epoch` (the frame
    /// at which the cache last read the range).
    fn changed(&self, range: Range<u64>, epoch: u64) -> bool;
}

/// Nothing ever changes (immutable data, offline replays of one frame).
#[derive(Clone, Copy, Debug, Default)]
pub struct NeverChanged;

impl Coherence for NeverChanged {
    fn changed(&self, _: Range<u64>, _: u64) -> bool {
        false
    }
}

/// Re-upload when asked: the host (or a test) marks written ranges with the epoch of the write;
/// a cache entry read before that epoch is rebuilt. Marks older than [`Self::forget_before`]
/// are dropped.
#[derive(Debug, Default)]
pub struct ExplicitCoherence {
    marks: RwLock<Vec<(Range<u64>, u64)>>,
}

impl ExplicitCoherence {
    pub fn mark(&self, range: Range<u64>, epoch: u64) {
        if let Ok(mut m) = self.marks.write() {
            m.push((range, epoch));
        }
    }

    /// Drops marks with an epoch below `epoch` (no live entry is older).
    pub fn forget_before(&self, epoch: u64) {
        if let Ok(mut m) = self.marks.write() {
            m.retain(|(_, e)| *e >= epoch);
        }
    }
}

impl Coherence for ExplicitCoherence {
    fn changed(&self, range: Range<u64>, epoch: u64) -> bool {
        let Ok(m) = self.marks.read() else {
            return true;
        };
        m.iter()
            .any(|(r, e)| *e > epoch && r.start < range.end && range.start < r.end)
    }
}

/// Everything always changed (forces a rebuild on the first use in every frame; the
/// conservative fallback).
#[derive(Clone, Copy, Debug, Default)]
pub struct AlwaysChanged;

impl Coherence for AlwaysChanged {
    fn changed(&self, _: Range<u64>, _: u64) -> bool {
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn explicit_marks() {
        let c = ExplicitCoherence::default();
        assert!(!c.changed(0..100, 0));
        c.mark(50..60, 3);
        assert!(c.changed(0..100, 2));
        assert!(!c.changed(0..100, 3));
        assert!(!c.changed(60..100, 0));
        c.forget_before(4);
        assert!(!c.changed(0..100, 0));
    }
}
