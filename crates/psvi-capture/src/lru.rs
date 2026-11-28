//! A small byte-budgeted LRU of immutable decompressed buffers, safe to share between threads.
//! The lock is held only for lookups and inserts, never while decompressing.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

struct Entry {
    data: Arc<[u8]>,
    tick: u64,
}

struct Inner {
    map: HashMap<u32, Entry>,
    bytes: usize,
    tick: u64,
}

pub(crate) struct Lru {
    inner: Mutex<Inner>,
    budget: usize,
    pub hits: AtomicU64,
    pub misses: AtomicU64,
}

impl Lru {
    pub fn new(budget: usize) -> Self {
        Self {
            inner: Mutex::new(Inner {
                map: HashMap::new(),
                bytes: 0,
                tick: 0,
            }),
            budget,
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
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
}
