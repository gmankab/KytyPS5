//! A sharded read-copy-update map: readers take no lock (one `ArcSwap` load per lookup), writers
//! serialise per shard, entries are immutable once published. Each entry carries its byte cost
//! and a last-use frame stamp for approximate LRU eviction.

use arc_swap::ArcSwap;
use std::collections::HashMap;
use std::hash::{BuildHasher, Hash};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

const SHARDS: usize = 64;

/// A published entry.
pub struct Entry<V> {
    pub value: V,
    /// Bytes charged against the cache budget.
    pub bytes: u64,
    last_used: AtomicU64,
}

impl<V> Entry<V> {
    /// Frame stamp of the last lookup.
    pub fn last_used(&self) -> u64 {
        self.last_used.load(Ordering::Relaxed)
    }

    /// Stamps the entry; writes only when the stamp changes, so hot entries shared by many
    /// threads are not written on every hit.
    #[inline]
    pub fn touch(&self, frame: u64) {
        if self.last_used.load(Ordering::Relaxed) < frame {
            self.last_used.store(frame, Ordering::Relaxed);
        }
    }
}

type Shard<K, V> = HashMap<K, Arc<Entry<V>>, FxBuild>;

/// FxHash-style hasher: keys are small fixed-size structs, collisions are not adversarial.
#[derive(Clone, Copy, Default)]
pub struct FxBuild;

pub struct FxHasher(u64);

impl std::hash::Hasher for FxHasher {
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for c in bytes.chunks(8) {
            let mut b = [0u8; 8];
            b[..c.len()].copy_from_slice(c);
            self.write_u64(u64::from_le_bytes(b));
        }
    }
    #[inline]
    fn write_u64(&mut self, v: u64) {
        self.0 = (self.0.rotate_left(5) ^ v).wrapping_mul(0x51_7c_c1_b7_27_22_0a_95);
    }
    #[inline]
    fn write_u32(&mut self, v: u32) {
        self.write_u64(u64::from(v));
    }
    #[inline]
    fn write_u16(&mut self, v: u16) {
        self.write_u64(u64::from(v));
    }
    #[inline]
    fn write_u8(&mut self, v: u8) {
        self.write_u64(u64::from(v));
    }
    #[inline]
    fn write_i32(&mut self, v: i32) {
        self.write_u64(v as u32 as u64);
    }
    #[inline]
    fn write_i64(&mut self, v: i64) {
        self.write_u64(v as u64);
    }
    #[inline]
    fn write_isize(&mut self, v: isize) {
        self.write_u64(v as u64);
    }
    #[inline]
    fn write_u128(&mut self, v: u128) {
        self.write_u64(v as u64);
        self.write_u64((v >> 64) as u64);
    }
    #[inline]
    fn write_usize(&mut self, v: usize) {
        self.write_u64(v as u64);
    }
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
}

impl BuildHasher for FxBuild {
    type Hasher = FxHasher;
    fn build_hasher(&self) -> FxHasher {
        FxHasher(0)
    }
}

/// The map.
pub struct RcuMap<K, V> {
    shards: Vec<ArcSwap<Shard<K, V>>>,
    writers: Vec<Mutex<()>>,
    bytes: AtomicU64,
    len: AtomicU64,
}

impl<K: Hash + Eq + Clone, V> Default for RcuMap<K, V> {
    fn default() -> Self {
        Self::new()
    }
}

impl<K: Hash + Eq + Clone, V> RcuMap<K, V> {
    pub fn new() -> Self {
        Self {
            shards: (0..SHARDS)
                .map(|_| ArcSwap::from_pointee(HashMap::with_hasher(FxBuild)))
                .collect(),
            writers: (0..SHARDS).map(|_| Mutex::new(())).collect(),
            bytes: AtomicU64::new(0),
            len: AtomicU64::new(0),
        }
    }

    #[inline]
    fn shard(&self, k: &K) -> usize {
        let h = FxBuild.hash_one(k);
        (h >> 58) as usize % SHARDS
    }

    /// Runs `f` on the entry without cloning its `Arc` (no shared-counter write on hits).
    #[inline]
    pub fn peek<R>(&self, k: &K, f: impl FnOnce(&Entry<V>) -> R) -> Option<R> {
        let g = self.shards[self.shard(k)].load();
        g.get(k).map(|e| f(e))
    }

    /// The entry, as a shared handle.
    pub fn get(&self, k: &K) -> Option<Arc<Entry<V>>> {
        self.shards[self.shard(k)].load().get(k).cloned()
    }

    /// Publishes `value` unless another writer published the key first; returns the entry in
    /// the map (the existing one in that case, and `value` is dropped).
    pub fn insert(&self, k: K, value: V, bytes: u64, frame: u64) -> (Arc<Entry<V>>, bool) {
        let s = self.shard(&k);
        let _w = match self.writers[s].lock() {
            Ok(g) => g,
            Err(e) => e.into_inner(),
        };
        let cur = self.shards[s].load_full();
        if let Some(e) = cur.get(&k) {
            return (Arc::clone(e), false);
        }
        let e = Arc::new(Entry {
            value,
            bytes,
            last_used: AtomicU64::new(frame),
        });
        let mut next: Shard<K, V> = (*cur).clone();
        next.insert(k, Arc::clone(&e));
        self.shards[s].store(Arc::new(next));
        self.bytes.fetch_add(bytes, Ordering::Relaxed);
        self.len.fetch_add(1, Ordering::Relaxed);
        (e, true)
    }

    /// Removes a key; returns the entry (still alive for holders of its `Arc`).
    pub fn remove(&self, k: &K) -> Option<Arc<Entry<V>>> {
        let s = self.shard(k);
        let _w = match self.writers[s].lock() {
            Ok(g) => g,
            Err(e) => e.into_inner(),
        };
        let cur = self.shards[s].load_full();
        let e = cur.get(k).cloned()?;
        let mut next: Shard<K, V> = (*cur).clone();
        next.remove(k);
        self.shards[s].store(Arc::new(next));
        self.bytes.fetch_sub(e.bytes, Ordering::Relaxed);
        self.len.fetch_sub(1, Ordering::Relaxed);
        Some(e)
    }

    pub fn bytes(&self) -> u64 {
        self.bytes.load(Ordering::Relaxed)
    }

    pub fn len(&self) -> usize {
        self.len.load(Ordering::Relaxed) as usize
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Snapshot of all entries.
    pub fn entries(&self) -> Vec<(K, Arc<Entry<V>>)> {
        let mut v = Vec::with_capacity(self.len());
        for s in &self.shards {
            for (k, e) in s.load().iter() {
                v.push((k.clone(), Arc::clone(e)));
            }
        }
        v
    }

    /// Removes least-recently-used entries not used at or after `keep_from_frame` until the
    /// map holds at most `budget` bytes. Returns the removed entries (oldest first); the
    /// caller defers their destruction until the GPU is done with them.
    pub fn evict_to(&self, budget: u64, keep_from_frame: u64) -> Vec<(K, Arc<Entry<V>>)> {
        if self.bytes() <= budget {
            return Vec::new();
        }
        let mut all = self.entries();
        all.retain(|(_, e)| e.last_used() < keep_from_frame);
        all.sort_by_key(|(_, e)| e.last_used());
        let mut out = Vec::new();
        for (k, _) in all {
            if self.bytes() <= budget {
                break;
            }
            if let Some(e) = self.remove(&k) {
                out.push((k, e));
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn insert_get_evict() {
        let m: RcuMap<u64, u32> = RcuMap::new();
        for i in 0..100u64 {
            let (_, fresh) = m.insert(i, i as u32, 10, i);
            assert!(fresh);
        }
        assert!(!m.insert(5, 0, 10, 0).1);
        assert_eq!(m.peek(&7, |e| e.value), Some(7));
        assert_eq!(m.bytes(), 1000);
        m.peek(&0, |e| e.touch(1000));
        let ev = m.evict_to(500, 95);
        assert_eq!(ev.len(), 50);
        assert!(m.get(&0).is_some(), "recently touched entry survives");
        assert!(m.get(&1).is_none());
        assert_eq!(m.bytes(), 500);
    }

    #[test]
    fn concurrent_readers_and_writer() {
        let m: Arc<RcuMap<u64, u64>> = Arc::new(RcuMap::new());
        std::thread::scope(|s| {
            for t in 0..4u64 {
                let m = Arc::clone(&m);
                s.spawn(move || {
                    for i in 0..2000u64 {
                        let k = (i * 7 + t) % 500;
                        if let Some(v) = m.peek(&k, |e| e.value) {
                            assert_eq!(v, k * 3);
                        } else {
                            m.insert(k, k * 3, 1, 0);
                        }
                    }
                });
            }
        });
        assert_eq!(m.len(), 500);
    }
}
