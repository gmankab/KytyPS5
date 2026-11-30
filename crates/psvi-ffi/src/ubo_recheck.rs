//! Small CPU-written uniform buffers whose CPU writes nobody reports: checked at every binding.
//!
//! The persistent upload arena reads a guest range once and afterwards takes guest memory's
//! bytes again only where the CPU-write source reports a write (`Lowering::memory_changed`).
//! Without a source covering the range (before `crate::lin_writes`, Linux with coherence below
//! 2 had no source at all; now: `PSVI_WRITE_TRACK=0` or userfaultfd unavailable), per-frame
//! constants keep the bytes of their first upload. Live run l2_a51diag (world entry): the depth-pyramid initialisation (module
//! e9f3d59e4c64d0f0) read its 16-byte dimension constants (1024, 512, 2560, 1440 in guest
//! memory) as `424b793e 1 0 0` from the arena; with 1/0 its loop bounds became infinite and the
//! dispatch ran into the loop cap for over a second on every world entry.
//!
//! [`UboRecheck::stale`] decides per binding (read-only uniform buffer, at most
//! [`DEFAULT_MAX_BYTES`], outside the write cover, not GPU-written): the guest bytes are hashed
//! and compared with the hash this check saw at the range's previous binding; a range seen for
//! the first time, or whose bytes changed, is reported (the host then marks it changed in the
//! arena, which re-reads it before the op). Ranges whose bytes did not change cost one read of
//! at most `max_bytes` and a hash.
//!
//! Switches: `PSVI_RENDER_UBO_RECHECK` (`0` off; a number sets the byte cap, default 16 KiB);
//! `PSVI_RENDER_UBO_RECHECK_COVERED=1` checks ranges the write source covers too (a test of the
//! path where a source covers everything, e.g. the offline replay).

use std::collections::HashMap;

/// Byte cap of a checked range (larger bindings are left alone: wildcard ranges of megabytes).
pub const DEFAULT_MAX_BYTES: u64 = 16 << 10;

/// Ranges remembered at most; the map is cleared when it is full (every range is then new once
/// more: re-read once, which is harmless).
pub const MAX_ENTRIES: usize = 1 << 18;

#[derive(Debug, Default)]
pub struct UboRecheck {
    /// (address, bytes) -> hash of the bytes at its last binding.
    seen: HashMap<(u64, u64), u64>,
    pub max_bytes: u64,
    /// Check ranges the CPU-write source covers as well.
    pub include_covered: bool,
    /// Bindings checked, reported stale (first sight or changed), of them changed, map resets.
    pub checked: u64,
    pub stale: u64,
    pub changed: u64,
    pub resets: u64,
}

impl UboRecheck {
    #[must_use]
    pub fn new(max_bytes: u64) -> Self {
        Self { max_bytes, ..Self::default() }
    }

    /// From `PSVI_RENDER_UBO_RECHECK` (`None`: off).
    #[must_use]
    pub fn from_env() -> Option<Self> {
        match std::env::var("PSVI_RENDER_UBO_RECHECK") {
            Ok(v) if v.trim() == "0" => None,
            Ok(v) => Some(Self::new(v.trim().parse().unwrap_or(DEFAULT_MAX_BYTES))),
            Err(_) => Some(Self::new(DEFAULT_MAX_BYTES)),
        }
        .map(|mut r| {
            r.include_covered = std::env::var("PSVI_RENDER_UBO_RECHECK_COVERED").as_deref() == Ok("1");
            r
        })
    }

    /// Whether `[address, address + bytes)` is small enough to be checked.
    #[must_use]
    pub fn eligible(&self, bytes: u64) -> bool {
        bytes > 0 && bytes <= self.max_bytes
    }

    /// The guest bytes of a binding at `address` (`data`, exactly the range): true when the
    /// arena's copy may differ from them (first binding seen, or bytes changed since the last).
    pub fn stale(&mut self, address: u64, data: &[u8]) -> bool {
        self.checked += 1;
        if self.seen.len() >= MAX_ENTRIES {
            self.seen.clear();
            self.resets += 1;
        }
        let h = xxhash_rust::xxh3::xxh3_64(data);
        match self.seen.insert((address, data.len() as u64), h) {
            Some(old) if old == h => false,
            Some(_) => {
                self.stale += 1;
                self.changed += 1;
                true
            }
            None => {
                self.stale += 1;
                true
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn first_sight_and_changes_are_stale_repeats_are_not() {
        let mut r = UboRecheck::new(DEFAULT_MAX_BYTES);
        let dims = [0x400u32, 0x200, 0xa00, 0x5a0].map(u32::to_le_bytes).concat();
        assert!(r.stale(0x0010_4bcd_ffd0, &dims), "first binding: the arena copy may be old");
        assert!(!r.stale(0x0010_4bcd_ffd0, &dims), "unchanged bytes: nothing to re-read");
        let next = [0x400u32, 0x200, 0xa00, 0x5a1].map(u32::to_le_bytes).concat();
        assert!(r.stale(0x0010_4bcd_ffd0, &next), "the CPU rewrote the constants");
        assert!(!r.stale(0x0010_4bcd_ffd0, &next));
        // Same address, other length: another binding.
        assert!(r.stale(0x0010_4bcd_ffd0, &next[..8]));
        assert_eq!((r.checked, r.stale, r.changed), (5, 3, 1));
    }

    #[test]
    fn size_cap() {
        let r = UboRecheck::new(64);
        assert!(r.eligible(16));
        assert!(r.eligible(64));
        assert!(!r.eligible(65));
        assert!(!r.eligible(0));
    }

    #[test]
    fn full_map_resets() {
        let mut r = UboRecheck::new(DEFAULT_MAX_BYTES);
        for a in 0..MAX_ENTRIES as u64 {
            r.stale(a * 16, &[1, 2, 3, 4]);
        }
        assert_eq!(r.resets, 0);
        assert!(r.stale(0, &[1, 2, 3, 4]), "after the reset every range is new once more");
        assert_eq!(r.resets, 1);
    }
}
