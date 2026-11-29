//! Background plan prewarm: a low-priority pool loads the plans (and, with the Rust walker, the
//! lowered walk programs) of programs whose shaders were registered but not yet used, so a new
//! scene's first draws do not pay the ~9 ms store plan load per program on the frame path.
//!
//! Queue order: most recently registered shaders first. A foreground first sight never waits
//! for the queue: it loads the plan itself (per-entry `OnceLock`); only a program the pool is
//! loading at that very moment makes the foreground wait for that one load (counted).

use crate::programs::Programs;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};

thread_local! {
    pub(crate) static IN_PREWARM: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Counters (cumulative).
#[derive(Clone, Copy, Debug, Default)]
pub struct PrewarmStats {
    /// Plans the pool loaded / lowered.
    pub prewarmed: u64,
    pub lowered: u64,
    /// Program keys queued, and skipped by the pool because they were loaded already.
    pub queued: u64,
    pub skipped: u64,
}

#[derive(Default)]
struct Shared {
    queue: Mutex<VecDeque<u64>>,
    wake: Condvar,
    stop: AtomicBool,
    prewarmed: AtomicU64,
    lowered: AtomicU64,
    queued: AtomicU64,
    skipped: AtomicU64,
}

/// The pool (stops and joins on drop).
pub struct Prewarm {
    shared: Arc<Shared>,
    threads: Vec<std::thread::JoinHandle<()>>,
}

impl Prewarm {
    /// Starts `threads` low-priority loaders over `programs`; `lower`: also build the Rust walk
    /// programs (PSVI_WALK=rust|verify).
    /// `max_plans`: the pool stops after loading that many plans (each resident plan costs
    /// ~1.7 MiB, a lowered walk program ~0.6 MiB more; psvi-gold-1b store, 200-program sample).
    pub fn start(programs: Arc<Programs>, threads: usize, lower: bool, max_plans: u64) -> Self {
        let shared = Arc::new(Shared::default());
        let threads = (0..threads.max(1))
            .filter_map(|i| {
                let (p, s) = (Arc::clone(&programs), Arc::clone(&shared));
                std::thread::Builder::new()
                    .name(format!("psvi-prewarm{i}"))
                    .spawn(move || {
                        IN_PREWARM.with(|f| f.set(true));
                        loop {
                            let key = {
                                let mut q = s.queue.lock().unwrap_or_else(|e| e.into_inner());
                                loop {
                                    if s.stop.load(Ordering::Relaxed) {
                                        return;
                                    }
                                    if let Some(k) = q.pop_front() {
                                        break k;
                                    }
                                    q = s.wake.wait(q).unwrap_or_else(|e| e.into_inner());
                                }
                            };
                            if s.prewarmed.load(Ordering::Relaxed) >= max_plans {
                                s.queue.lock().unwrap_or_else(|e| e.into_inner()).clear();
                                continue;
                            }
                            if p.plan_loaded(key) {
                                s.skipped.fetch_add(1, Ordering::Relaxed);
                            } else if p.plan(key).is_some() {
                                s.prewarmed.fetch_add(1, Ordering::Relaxed);
                            }
                            if lower && p.plan_and_fast(key, true).is_some_and(|(_, f)| f.is_some())
                            {
                                s.lowered.fetch_add(1, Ordering::Relaxed);
                            }
                        }
                    })
                    .ok()
            })
            .collect();
        Self { shared, threads }
    }

    /// Queues program keys ahead of everything queued before (most recent first).
    pub fn push_front(&self, keys: &[u64]) {
        if keys.is_empty() {
            return;
        }
        let mut q = self.shared.queue.lock().unwrap_or_else(|e| e.into_inner());
        for &k in keys.iter().rev() {
            q.push_front(k);
        }
        self.shared
            .queued
            .fetch_add(keys.len() as u64, Ordering::Relaxed);
        drop(q);
        self.shared.wake.notify_all();
    }

    /// Drops everything still queued.
    pub fn cancel(&self) {
        self.shared
            .queue
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
    }

    pub fn pending(&self) -> usize {
        self.shared.queue.lock().map_or(0, |q| q.len())
    }

    pub fn stats(&self) -> PrewarmStats {
        let l = |a: &AtomicU64| a.load(Ordering::Relaxed);
        PrewarmStats {
            prewarmed: l(&self.shared.prewarmed),
            lowered: l(&self.shared.lowered),
            queued: l(&self.shared.queued),
            skipped: l(&self.shared.skipped),
        }
    }
}

impl std::fmt::Debug for Prewarm {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "Prewarm({} threads, {:?})",
            self.threads.len(),
            self.stats()
        )
    }
}

impl Drop for Prewarm {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::Relaxed);
        self.cancel();
        self.shared.wake.notify_all();
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
    }
}

/// Plan budget of the pool: `PSVI_RESOLVE_PREWARM_MAX_PLANS` (default 600, ~1 GiB).
pub fn max_plans_from_env() -> u64 {
    std::env::var("PSVI_RESOLVE_PREWARM_MAX_PLANS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(600)
}

/// Threads for the pool: `PSVI_RESOLVE_PREWARM_THREADS` (default 4; 0 = no pool).
pub fn threads_from_env() -> usize {
    std::env::var("PSVI_RESOLVE_PREWARM_THREADS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(4)
}
