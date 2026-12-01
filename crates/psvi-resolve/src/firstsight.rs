//! Store first sights off the frame path: the threads that load what a lookup of a stored
//! program or module needs the first time (module facts, the C plan, its lowered walk program),
//! so a resolve worker or the render thread never decompresses a store record. Measured on the
//! reference machine against a store PSVI filled itself (3,216 modules, 2,000 programs): module
//! facts ~2 ms each, a plan load ~11 ms mean (over 60 ms for the largest), a lowering ~4 ms;
//! paid synchronously, a new area's first frame spent more than 10 s in resolve.
//!
//! With the loader on ([`crate::programs::Programs::start_first_sight_loader`]), a lookup whose
//! answer is not loaded yet queues it here (ahead of the startup preload) and answers "not
//! ready": the stage is refused this frame and resolves once the job is done, as live
//! translations in background mode do. Without it (the offline tools, the tests), lookups load
//! on the calling thread as before.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Condvar, Mutex};

type Job = Box<dyn FnOnce() + Send + 'static>;

/// Counters (cumulative).
#[derive(Default)]
pub struct LoaderStats {
    /// Jobs a lookup queued (it was answered "not ready"), and preload jobs queued at start.
    pub urgent: AtomicU64,
    pub preload: AtomicU64,
    /// Jobs finished, their time and the longest.
    pub done: AtomicU64,
    pub ns: AtomicU64,
    pub max_ns: AtomicU64,
    /// Lookups answered "not ready" (a stage may ask several times before its job is done).
    pub not_ready: AtomicU64,
    /// Module facts read from the facts file at open, loaded from the store, written to it.
    pub facts_from_file: AtomicU64,
    pub facts_loaded: AtomicU64,
    pub facts_written: AtomicU64,
    /// Plans loaded and plans lowered by the loader.
    pub plans: AtomicU64,
    pub lowered: AtomicU64,
}

impl LoaderStats {
    pub fn get(a: &AtomicU64) -> u64 {
        a.load(Relaxed)
    }
}

#[derive(Default)]
struct Shared {
    queue: Mutex<VecDeque<Job>>,
    wake: Condvar,
    stop: AtomicBool,
}

/// The loader threads (stop and join on drop; queued jobs are dropped).
pub struct Loader {
    shared: Arc<Shared>,
    threads: Vec<std::thread::JoinHandle<()>>,
    pub stats: Arc<LoaderStats>,
}

impl Loader {
    pub fn start(threads: usize, stats: Arc<LoaderStats>) -> Self {
        let shared = Arc::new(Shared::default());
        let threads = (0..threads.max(1))
            .filter_map(|i| {
                let (s, st) = (Arc::clone(&shared), Arc::clone(&stats));
                std::thread::Builder::new()
                    .name(format!("psvi-firstsight{i}"))
                    .spawn(move || {
                        loop {
                            let job = {
                                let mut q = s.queue.lock().unwrap_or_else(|e| e.into_inner());
                                loop {
                                    if s.stop.load(Relaxed) {
                                        return;
                                    }
                                    if let Some(j) = q.pop_front() {
                                        break j;
                                    }
                                    q = s.wake.wait(q).unwrap_or_else(|e| e.into_inner());
                                }
                            };
                            let t = std::time::Instant::now();
                            // A panicking job leaves its cell unset (the lookup stays not
                            // ready); the thread keeps serving.
                            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(job));
                            let ns = t.elapsed().as_nanos() as u64;
                            st.done.fetch_add(1, Relaxed);
                            st.ns.fetch_add(ns, Relaxed);
                            st.max_ns.fetch_max(ns, Relaxed);
                        }
                    })
                    .ok()
            })
            .collect();
        Self {
            shared,
            threads,
            stats,
        }
    }

    pub fn threads(&self) -> usize {
        self.threads.len()
    }

    /// Queues a job a lookup waits for: ahead of the preload.
    pub fn urgent(&self, job: Job) {
        self.stats.urgent.fetch_add(1, Relaxed);
        self.shared
            .queue
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push_front(job);
        self.shared.wake.notify_one();
    }

    /// Queues preload jobs behind everything queued.
    pub fn preload(&self, jobs: impl IntoIterator<Item = Job>) {
        let mut q = self.shared.queue.lock().unwrap_or_else(|e| e.into_inner());
        let n = q.len();
        q.extend(jobs);
        self.stats.preload.fetch_add((q.len() - n) as u64, Relaxed);
        drop(q);
        self.shared.wake.notify_all();
    }

    /// Jobs still queued.
    pub fn pending(&self) -> usize {
        self.shared.queue.lock().map_or(0, |q| q.len())
    }
}

impl Drop for Loader {
    fn drop(&mut self) {
        self.shared.stop.store(true, Relaxed);
        self.shared
            .queue
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
        self.shared.wake.notify_all();
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
    }
}

/// Threads of the loader: `PSVI_RESOLVE_FIRST_SIGHT_THREADS` (default 2; 0: off, first sights
/// load on the resolving thread).
pub fn threads_from_env() -> usize {
    std::env::var("PSVI_RESOLVE_FIRST_SIGHT_THREADS")
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(2)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn urgent_jobs_run_before_the_preload() {
        let stats = Arc::new(LoaderStats::default());
        let order = Arc::new(Mutex::new(Vec::new()));
        let gate = Arc::new((Mutex::new(false), Condvar::new()));
        let l = Loader::start(1, Arc::clone(&stats));
        // Hold the only thread until everything is queued.
        let g = Arc::clone(&gate);
        l.urgent(Box::new(move || {
            let (m, c) = &*g;
            let mut open = m.lock().unwrap();
            while !*open {
                open = c.wait(open).unwrap();
            }
        }));
        let push = |tag: u32| -> Job {
            let o = Arc::clone(&order);
            Box::new(move || o.lock().unwrap().push(tag))
        };
        l.preload([push(1), push(2)]);
        l.urgent(push(9));
        {
            let (m, c) = &*gate;
            *m.lock().unwrap() = true;
            c.notify_all();
        }
        let t = std::time::Instant::now();
        while LoaderStats::get(&stats.done) < 4 && t.elapsed().as_secs() < 10 {
            std::thread::yield_now();
        }
        assert_eq!(*order.lock().unwrap(), vec![9, 1, 2]);
        assert_eq!(LoaderStats::get(&stats.urgent), 2);
        assert_eq!(LoaderStats::get(&stats.preload), 2);
        assert_eq!(l.pending(), 0);
    }
}
