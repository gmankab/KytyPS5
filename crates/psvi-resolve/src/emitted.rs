//! Binding facts of modules the host emits itself (live-linked call programs, call programs from
//! the side file, live modules it served): the one registry both the host's lowering
//! (`ModuleSource::facts`) and resolve's page-table bound ([`crate::work::pt_reach`]) read.
//!
//! The host inserts facts when an emission finishes (or a side-file entry is loaded); resolve
//! reads them when it walks an op. A module whose facts arrive after resolve walked an op of it
//! counted as unknown for that op: its device-address writes entered the GPU-written set as the
//! wildcard, and that entry stays (the flags of the ops resolved after it were decided against
//! it; the set only loses bytes through CPU-known writes and brought-back pieces). Ops resolved
//! after the facts arrived are bounded by them.

use psvi_pipeline::bind_facts::BindFacts;
use rustc_hash::FxHashMap as HashMap;
use std::sync::{Arc, RwLock};

/// Module id -> binding facts of host-emitted modules (shared: `Arc<EmittedFacts>`).
#[derive(Debug, Default)]
pub struct EmittedFacts {
    map: RwLock<HashMap<u64, Arc<BindFacts>>>,
}

impl EmittedFacts {
    /// Records the facts of module `id` (an emission finished, a side-file entry loaded).
    pub fn insert(&self, id: u64, facts: Arc<BindFacts>) {
        self.map
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .insert(id, facts);
    }

    pub fn get(&self, id: u64) -> Option<Arc<BindFacts>> {
        self.map
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(&id)
            .cloned()
    }

    /// Whether module `id` stores through device addresses (`None`: not emitted by the host).
    pub fn address_writes(&self, id: u64) -> Option<bool> {
        self.map
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(&id)
            .map(|f| f.has_address_writes)
    }

    pub fn len(&self) -> usize {
        self.map.read().unwrap_or_else(|e| e.into_inner()).len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}
