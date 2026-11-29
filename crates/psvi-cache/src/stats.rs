//! Cache counters. Hot-path counts are kept per worker in [`LocalCounters`] and merged in
//! batches, so concurrent hits never write a shared cache line.

use std::sync::atomic::{AtomicU64, Ordering};

/// Per-worker counts (plain integers; merge with [`Counters::merge`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LocalCounters {
    pub lookups: u64,
    pub hits: u64,
}

/// Shared counters of one cache.
#[derive(Debug, Default)]
pub struct Counters {
    lookups: AtomicU64,
    hits: AtomicU64,
    creations: AtomicU64,
    failures: AtomicU64,
    upload_bytes: AtomicU64,
    uploads: AtomicU64,
    evictions: AtomicU64,
    evicted_bytes: AtomicU64,
    rereads: AtomicU64,
}

impl Counters {
    /// An image read again because a descriptor allowed lower levels than were resident.
    pub fn reread(&self) {
        self.rereads.fetch_add(1, Ordering::Relaxed);
    }
    pub fn merge(&self, l: &mut LocalCounters) {
        if l.lookups != 0 {
            self.lookups.fetch_add(l.lookups, Ordering::Relaxed);
            self.hits.fetch_add(l.hits, Ordering::Relaxed);
        }
        *l = LocalCounters::default();
    }
    pub fn created(&self) {
        self.creations.fetch_add(1, Ordering::Relaxed);
    }
    pub fn failed(&self) {
        self.failures.fetch_add(1, Ordering::Relaxed);
    }
    pub fn uploaded(&self, bytes: u64) {
        self.uploads.fetch_add(1, Ordering::Relaxed);
        self.upload_bytes.fetch_add(bytes, Ordering::Relaxed);
    }
    pub fn evicted(&self, n: u64, bytes: u64) {
        self.evictions.fetch_add(n, Ordering::Relaxed);
        self.evicted_bytes.fetch_add(bytes, Ordering::Relaxed);
    }
    pub fn snapshot(&self, resident_bytes: u64, entries: usize, budget: u64) -> Snapshot {
        let g = |a: &AtomicU64| a.load(Ordering::Relaxed);
        Snapshot {
            lookups: g(&self.lookups),
            hits: g(&self.hits),
            creations: g(&self.creations),
            failures: g(&self.failures),
            uploads: g(&self.uploads),
            upload_bytes: g(&self.upload_bytes),
            evictions: g(&self.evictions),
            evicted_bytes: g(&self.evicted_bytes),
            rereads: g(&self.rereads),
            resident_bytes,
            entries,
            budget,
        }
    }
}

/// A point-in-time copy of a cache's counters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Snapshot {
    pub lookups: u64,
    pub hits: u64,
    pub creations: u64,
    pub failures: u64,
    pub uploads: u64,
    pub upload_bytes: u64,
    pub evictions: u64,
    pub evicted_bytes: u64,
    /// Images read again for newly allowed lower levels.
    pub rereads: u64,
    pub resident_bytes: u64,
    pub entries: usize,
    pub budget: u64,
}
