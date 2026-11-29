//! A small byte-budgeted LRU of immutable decompressed buffers, safe to share between threads.
//! The lock is held only for lookups and inserts, never while decompressing.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

struct Entry {
    data: Arc<[u8]>,
    tick: u64,
}

struct Inner {
    map: HashMap<u32, Entry>,
    bytes: usize,
    tick: u64,
    /// Keys evicted at least once: a miss on one is a re-decompression (4 bytes per block).
    evicted: HashSet<u32>,
}

/// Re-decompressions of evicted blocks after which the cache warns once (if they are also at
/// least half of all misses): with 1 MiB chunks, 4 GiB decompressed again.
const WARN_RELOADS: u64 = 4096;

pub(crate) struct Lru {
    inner: Mutex<Inner>,
    budget: usize,
    name: &'static str,
    warn_after: u64,
    pub hits: AtomicU64,
    pub misses: AtomicU64,
    /// Misses on blocks that had been evicted (thrashing when it grows like `misses`).
    pub reloads: AtomicU64,
    warned: AtomicBool,
}

impl Lru {
    #[cfg(test)]
    pub fn new(budget: usize) -> Self {
        Self::named("test", budget)
    }

    /// `name` labels the one thrashing warning.
    pub fn named(name: &'static str, budget: usize) -> Self {
        Self {
            inner: Mutex::new(Inner {
                map: HashMap::new(),
                bytes: 0,
                tick: 0,
                evicted: HashSet::new(),
            }),
            budget,
            name,
            warn_after: WARN_RELOADS,
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            reloads: AtomicU64::new(0),
            warned: AtomicBool::new(false),
        }
    }

    /// Whether the thrashing warning was printed.
    #[cfg(test)]
    pub fn warned(&self) -> bool {
        self.warned.load(Ordering::Relaxed)
    }

    fn note_reload(&self) {
        let reloads = self.reloads.fetch_add(1, Ordering::Relaxed) + 1;
        if reloads >= self.warn_after
            && reloads * 2 >= self.misses.load(Ordering::Relaxed)
            && !self.warned.swap(true, Ordering::Relaxed)
        {
            eprintln!(
                "psvi-capture: WARNING: the {} decompression cache ({} MiB) evicts and \
                 decompresses the same blocks again ({reloads} re-decompressions so far): the \
                 working set is larger than the cache and zstd will dominate the run time; \
                 raise PSVI_CAPTURE_CACHE_MIB (total MiB of both caches of OpenOptions::lean)",
                self.name,
                self.budget >> 20
            );
        }
    }

    /// The cached buffer for `key`, or the one `load` makes (inserted, evicting the least
    /// recently used buffers beyond the budget; the newest one always stays).
    pub fn get_or_load<E>(
        &self,
        key: u32,
        load: impl FnOnce() -> Result<Vec<u8>, E>,
    ) -> Result<Arc<[u8]>, E> {
        {
            let mut inner = self.inner.lock().unwrap();
            inner.tick += 1;
            let tick = inner.tick;
            if let Some(e) = inner.map.get_mut(&key) {
                e.tick = tick;
                self.hits.fetch_add(1, Ordering::Relaxed);
                return Ok(e.data.clone());
            }
        }
        self.misses.fetch_add(1, Ordering::Relaxed);
        let reload = self.inner.lock().unwrap().evicted.contains(&key);
        if reload {
            self.note_reload();
        }
        let data: Arc<[u8]> = load()?.into();
        let mut inner = self.inner.lock().unwrap();
        inner.tick += 1;
        let tick = inner.tick;
        if let Some(e) = inner.map.get_mut(&key) {
            // Another thread loaded it meanwhile.
            e.tick = tick;
            return Ok(e.data.clone());
        }
        inner.bytes += data.len();
        inner.map.insert(
            key,
            Entry {
                data: data.clone(),
                tick,
            },
        );
        while inner.bytes > self.budget && inner.map.len() > 1 {
            let oldest = inner
                .map
                .iter()
                .filter(|(k, _)| **k != key)
                .min_by_key(|(_, e)| e.tick)
                .map(|(k, _)| *k);
            match oldest {
                Some(k) => {
                    let e = inner.map.remove(&k).unwrap();
                    inner.bytes -= e.data.len();
                    inner.evicted.insert(k);
                }
                None => break,
            }
        }
        Ok(data)
    }

    pub fn resident_bytes(&self) -> usize {
        self.inner.lock().unwrap().bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn evicts_least_recently_used() {
        let lru = Lru::new(10);
        let load = |n: u8| move || Ok::<_, ()>(vec![n; 4]);
        lru.get_or_load(1, load(1)).unwrap();
        lru.get_or_load(2, load(2)).unwrap();
        lru.get_or_load(1, load(9)).unwrap(); // hit, refreshes 1
        lru.get_or_load(3, load(3)).unwrap(); // evicts 2
        assert_eq!(lru.resident_bytes(), 8);
        assert_eq!(&*lru.get_or_load(1, load(7)).unwrap(), &[1; 4]);
        assert_eq!(&*lru.get_or_load(2, load(5)).unwrap(), &[5; 4]);
        // A single entry over budget stays.
        let small = Lru::new(1);
        assert_eq!(small.get_or_load(1, load(4)).unwrap().len(), 4);
        assert_eq!(small.resident_bytes(), 4);
    }

    #[test]
    fn counts_reloads_and_warns_once_when_thrashing() {
        let mut lru = Lru::new(8);
        lru.warn_after = 4;
        let load = |n: u8| move || Ok::<_, ()>(vec![n; 4]);
        // Working set of 3 blocks in a cache of 2: every access after the first round misses.
        for _ in 0..2 {
            for k in 0..3u32 {
                lru.get_or_load(k, load(k as u8)).unwrap();
            }
        }
        assert_eq!(lru.reloads.load(Ordering::Relaxed), 3);
        assert!(!lru.warned());
        lru.get_or_load(0, load(0)).unwrap();
        assert_eq!(lru.reloads.load(Ordering::Relaxed), 4);
        assert!(lru.warned());
        // A working set that fits: hits only, no reloads.
        let fits = Lru::new(16);
        for _ in 0..3 {
            for k in 0..3u32 {
                fits.get_or_load(k, load(1)).unwrap();
            }
        }
        assert_eq!(fits.reloads.load(Ordering::Relaxed), 0);
    }
}
