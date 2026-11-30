//! The compile service (ARCHITECTURE §8): own worker pool, priority queue, de-duplicated
//! requests, ready-once handles, first-seen policies, counters.
//!
//! The service is generic over a [`Compiler`] (what a request is and how it is built), so the
//! queueing, de-duplication and policy logic is tested without Vulkan; [`crate::store`] provides
//! the real one (store modules -> layouts -> pipelines).

use std::collections::{BinaryHeap, HashMap};
use std::hash::Hash;
use std::thread::JoinHandle;
use std::time::Instant;

use serde::{Deserialize, Serialize};

use crate::ready::ReadyCell;
use crate::stats::{Stats, StatsSnapshot};
use crate::sync::{Arc, AtomicBool, Condvar, Mutex, Ordering, lock};

/// Why a request cannot be served by the fast path: the op goes to the serial safe lane.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, thiserror::Error)]
pub enum SafeLaneReason {
    #[error("translator error: {0}")]
    Translator(String),
    #[error("module not available: {0}")]
    MissingModule(String),
    #[error("layout: {0}")]
    Layout(String),
    #[error("driver error: {0}")]
    Driver(String),
    #[error("unsupported: {0}")]
    Unsupported(String),
    #[error("compiler panicked")]
    Panicked,
    #[error("service shut down")]
    Shutdown,
}

impl SafeLaneReason {
    /// Short class name for counters.
    #[must_use]
    pub fn class(&self) -> String {
        match self {
            Self::Translator(_) => "translator".into(),
            Self::MissingModule(_) => "missing_module".into(),
            Self::Layout(_) => "layout".into(),
            Self::Driver(_) => "driver".into(),
            Self::Unsupported(s) => format!("unsupported:{}", s.split(':').next().unwrap_or("")),
            Self::Panicked => "panicked".into(),
            Self::Shutdown => "shutdown".into(),
        }
    }
}

/// Request priority, highest first: a draw is waiting > the game registered the shader >
/// predicted from stored recipes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum Priority {
    Predicted = 0,
    Registered = 1,
    NeededNow = 2,
}

/// Which build to make.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BuildMode {
    /// The final, optimised pipeline.
    Optimized,
    /// A quick first build (fast-linked library pipeline, or optimisation disabled).
    Fast,
}

/// What the service compiles.
pub trait Compiler: Send + Sync + 'static {
    type Request: Clone + Eq + Hash + Send + Sync + std::fmt::Debug + 'static;
    type Output: Send + Sync + 'static;
    fn compile(&self, req: &Self::Request, mode: BuildMode)
    -> Result<Self::Output, SafeLaneReason>;
    /// Whether [`BuildMode::Fast`] is meaningfully faster than the optimised build.
    fn has_fast_mode(&self) -> bool {
        false
    }
}

/// What to do with a draw whose pipeline is seen for the first time (a setting).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum FirstSeenPolicy {
    /// Wait for the optimised pipeline (default; output identical).
    #[default]
    Wait,
    /// Wait only for a fast build, swap in the optimised one when ready (identical output).
    /// Falls back to `Wait` when the compiler has no fast mode.
    FastLink,
    /// Skip the draw until ready (not console-identical; opt-in).
    Skip,
}

/// A finished request.
pub enum Outcome<O> {
    Ready(Arc<O>),
    SafeLane(SafeLaneReason),
}

impl<O> Clone for Outcome<O> {
    fn clone(&self) -> Self {
        match self {
            Self::Ready(o) => Self::Ready(Arc::clone(o)),
            Self::SafeLane(r) => Self::SafeLane(r.clone()),
        }
    }
}

impl<O> Outcome<O> {
    #[must_use]
    pub fn ready(&self) -> Option<&Arc<O>> {
        match self {
            Self::Ready(o) => Some(o),
            Self::SafeLane(_) => None,
        }
    }
}

struct HandleInner<O> {
    /// First result: the fast build under FastLink, else the optimised build.
    first: ReadyCell<Outcome<O>>,
    /// The optimised build after a fast first build.
    optimized: ReadyCell<Outcome<O>>,
    /// Set when the first build used the fast mode.
    fast: AtomicBool,
    /// A worker took the job (lazy deletion of duplicate heap entries).
    claimed: AtomicBool,
}

/// A request's result, shared by every requester. Becomes ready exactly once.
pub struct Handle<O>(Arc<HandleInner<O>>);

impl<O> Clone for Handle<O> {
    fn clone(&self) -> Self {
        Self(Arc::clone(&self.0))
    }
}

impl<O> Handle<O> {
    /// Ready without blocking?
    #[must_use]
    pub fn is_ready(&self) -> bool {
        self.0.first.is_ready()
    }
    /// The best result so far, without blocking (optimised over fast).
    #[must_use]
    pub fn try_get(&self) -> Option<Outcome<O>> {
        self.0
            .optimized
            .try_get()
            .or_else(|| self.0.first.try_get())
    }
    /// Blocks until the first result.
    #[must_use]
    pub fn wait(&self) -> Outcome<O> {
        let first = self.0.first.wait();
        self.0.optimized.try_get().unwrap_or(first)
    }
    /// Blocks until the final (optimised) result.
    #[must_use]
    pub fn wait_final(&self) -> Outcome<O> {
        let first = self.0.first.wait();
        if self.0.fast.load(Ordering::Acquire) {
            self.0.optimized.wait()
        } else {
            first
        }
    }
    /// Blocks until the first result or `timeout` elapsed (`None`: still pending).
    #[cfg(not(loom))]
    #[must_use]
    pub fn wait_timeout(&self, timeout: std::time::Duration) -> Option<Outcome<O>> {
        let first = self.0.first.wait_timeout(timeout)?;
        Some(self.0.optimized.try_get().unwrap_or(first))
    }
    /// Whether two handles are the same request.
    #[must_use]
    pub fn same(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

struct Job<R, O> {
    priority: Priority,
    seq: u64,
    req: R,
    handle: Handle<O>,
    mode: BuildMode,
    /// Upgrade job (optimised build after a fast one).
    upgrade: bool,
}

impl<R, O> PartialEq for Job<R, O> {
    fn eq(&self, o: &Self) -> bool {
        self.priority == o.priority && self.seq == o.seq
    }
}
impl<R, O> Eq for Job<R, O> {}
impl<R, O> PartialOrd for Job<R, O> {
    fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(o))
    }
}
impl<R, O> Ord for Job<R, O> {
    fn cmp(&self, o: &Self) -> std::cmp::Ordering {
        // Max-heap: higher priority first, then FIFO (lower seq first).
        self.priority.cmp(&o.priority).then(o.seq.cmp(&self.seq))
    }
}

struct Entry<O> {
    handle: Handle<O>,
    priority: Priority,
}

struct Queue<R, O> {
    heap: BinaryHeap<Job<R, O>>,
    seq: u64,
    stop: bool,
}

struct Shared<C: Compiler> {
    compiler: C,
    policy: FirstSeenPolicy,
    queue: Mutex<Queue<C::Request, C::Output>>,
    cv: Condvar,
    registry: Mutex<HashMap<C::Request, Entry<C::Output>>>,
    stats: Stats,
}

/// Service settings.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct ServiceConfig {
    pub workers: usize,
    pub policy: FirstSeenPolicy,
}

impl Default for ServiceConfig {
    fn default() -> Self {
        Self {
            workers: 4,
            policy: FirstSeenPolicy::Wait,
        }
    }
}

/// What a draw does with its pipeline right now.
pub enum DrawDecision<O> {
    /// Use this pipeline (possibly a fast build).
    Use(Arc<O>),
    /// Not ready; skip the draw (Skip policy only).
    Skip,
    /// The op goes to the safe lane.
    SafeLane(SafeLaneReason),
}

/// The compile service. Dropping it stops the workers (pending handles become
/// [`SafeLaneReason::Shutdown`]).
pub struct Service<C: Compiler> {
    shared: Arc<Shared<C>>,
    workers: Vec<JoinHandle<()>>,
}

impl<C: Compiler> Service<C> {
    pub fn new(compiler: C, config: ServiceConfig) -> Self {
        let shared = Arc::new(Shared {
            compiler,
            policy: config.policy,
            queue: Mutex::new(Queue {
                heap: BinaryHeap::new(),
                seq: 0,
                stop: false,
            }),
            cv: Condvar::new(),
            registry: Mutex::new(HashMap::new()),
            stats: Stats::default(),
        });
        let workers = (0..config.workers.max(1))
            .map(|i| {
                let s = Arc::clone(&shared);
                std::thread::Builder::new()
                    .name(format!("psvi-compile-{i}"))
                    .spawn(move || worker(&s))
                    .expect("spawn compile worker")
            })
            .collect();
        Self { shared, workers }
    }

    /// The compiler (for its own caches and persistence).
    pub fn compiler(&self) -> &C {
        &self.shared.compiler
    }

    /// Requests a build; identical requests share one handle (and one compile). A higher
    /// priority than the pending one moves the job forward.
    pub fn request(&self, req: C::Request, priority: Priority) -> Handle<C::Output> {
        let s = &self.shared;
        s.stats.requests[priority as usize].fetch_add(1, Ordering::Relaxed);
        let mut reg = lock(&s.registry);
        if let Some(e) = reg.get_mut(&req) {
            s.stats.dedup_hits.fetch_add(1, Ordering::Relaxed);
            let h = e.handle.clone();
            if h.is_ready() {
                s.stats.ready_hits.fetch_add(1, Ordering::Relaxed);
            } else if priority > e.priority && !h.0.claimed.load(Ordering::Acquire) {
                e.priority = priority;
                drop(reg);
                s.stats.priority_bumps.fetch_add(1, Ordering::Relaxed);
                self.push(req, h.clone(), priority, self.first_mode(priority), false);
            }
            return h;
        }
        let h = Handle(Arc::new(HandleInner {
            first: ReadyCell::new(),
            optimized: ReadyCell::new(),
            fast: AtomicBool::new(false),
            claimed: AtomicBool::new(false),
        }));
        reg.insert(
            req.clone(),
            Entry {
                handle: h.clone(),
                priority,
            },
        );
        drop(reg);
        self.push(req, h.clone(), priority, self.first_mode(priority), false);
        h
    }

    /// Forgets a request whose build ended in the safe lane, so the next [`Self::request`] of it
    /// builds again (e.g. a module that was missing exists now). Handles already handed out keep
    /// their outcome. `false`: unknown, pending, or built.
    pub fn forget_failed(&self, req: &C::Request) -> bool {
        let mut reg = lock(&self.shared.registry);
        let failed = reg
            .get(req)
            .is_some_and(|e| matches!(e.handle.try_get(), Some(Outcome::SafeLane(_))));
        if failed {
            reg.remove(req);
        }
        failed
    }

    fn first_mode(&self, priority: Priority) -> BuildMode {
        let s = &self.shared;
        if s.policy == FirstSeenPolicy::FastLink
            && priority == Priority::NeededNow
            && s.compiler.has_fast_mode()
        {
            BuildMode::Fast
        } else {
            BuildMode::Optimized
        }
    }

    fn push(
        &self,
        req: C::Request,
        handle: Handle<C::Output>,
        priority: Priority,
        mode: BuildMode,
        upgrade: bool,
    ) {
        push(&self.shared, req, handle, priority, mode, upgrade);
    }

    /// The frame path: what a draw that needs `req` does now, by the first-seen policy. Waiting
    /// for a result that is not ready counts as a hitch.
    pub fn for_draw(&self, req: C::Request) -> DrawDecision<C::Output> {
        let s = &self.shared;
        let h = self.request(req, Priority::NeededNow);
        if let Some(o) = h.try_get() {
            return decision(o);
        }
        if s.policy == FirstSeenPolicy::Skip {
            s.stats.skipped_draws.fetch_add(1, Ordering::Relaxed);
            return DrawDecision::Skip;
        }
        let t = Instant::now();
        let o = h.wait();
        s.stats.hitches.fetch_add(1, Ordering::Relaxed);
        s.stats
            .hitch_ns
            .fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
        decision(o)
    }

    /// Number of distinct requests seen.
    pub fn len(&self) -> usize {
        lock(&self.shared.registry).len()
    }

    /// True when no request was made yet.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Jobs waiting in the queue (including stale duplicates).
    pub fn queued(&self) -> usize {
        lock(&self.shared.queue).heap.len()
    }

    /// Queued jobs of at least priority `p` (a background requester yields while frames wait).
    pub fn waiting_at_least(&self, p: Priority) -> usize {
        lock(&self.shared.queue)
            .heap
            .iter()
            .filter(|j| j.priority >= p && !j.handle.0.claimed.load(Ordering::Acquire))
            .count()
    }

    /// Counter snapshot.
    pub fn stats(&self) -> StatsSnapshot {
        self.shared.stats.snapshot()
    }
}

fn decision<O>(o: Outcome<O>) -> DrawDecision<O> {
    match o {
        Outcome::Ready(p) => DrawDecision::Use(p),
        Outcome::SafeLane(r) => DrawDecision::SafeLane(r),
    }
}

fn push<C: Compiler>(
    s: &Shared<C>,
    req: C::Request,
    handle: Handle<C::Output>,
    priority: Priority,
    mode: BuildMode,
    upgrade: bool,
) {
    let mut q = lock(&s.queue);
    if q.stop {
        drop(q);
        let cell = if upgrade {
            &handle.0.optimized
        } else {
            &handle.0.first
        };
        let _ = cell.set(Outcome::SafeLane(SafeLaneReason::Shutdown));
        return;
    }
    q.seq += 1;
    let seq = q.seq;
    q.heap.push(Job {
        priority,
        seq,
        req,
        handle,
        mode,
        upgrade,
    });
    drop(q);
    s.cv.notify_one();
}

fn worker<C: Compiler>(s: &Shared<C>) {
    loop {
        let job = {
            let mut q = lock(&s.queue);
            loop {
                if q.stop {
                    return;
                }
                if let Some(j) = q.heap.pop() {
                    break j;
                }
                q = match s.cv.wait(q) {
                    Ok(g) => g,
                    Err(e) => e.into_inner(),
                };
            }
        };
        if !job.upgrade && job.handle.0.claimed.swap(true, Ordering::AcqRel) {
            continue; // a duplicate heap entry of a job another worker took
        }
        let t = Instant::now();
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            s.compiler.compile(&job.req, job.mode)
        }));
        let ns = t.elapsed().as_nanos() as u64;
        let outcome = match r {
            Ok(Ok(o)) => {
                s.stats.record_compile(ns);
                if job.mode == BuildMode::Fast {
                    s.stats.fast_compiled.fetch_add(1, Ordering::Relaxed);
                } else {
                    s.stats.compiled.fetch_add(1, Ordering::Relaxed);
                }
                Outcome::Ready(Arc::new(o))
            }
            Ok(Err(reason)) => {
                s.stats.record_safe_lane(&reason.class());
                Outcome::SafeLane(reason)
            }
            Err(_) => {
                s.stats.record_safe_lane("panicked");
                Outcome::SafeLane(SafeLaneReason::Panicked)
            }
        };
        if job.upgrade {
            if outcome.ready().is_some() {
                s.stats.upgrades.fetch_add(1, Ordering::Relaxed);
            }
            let _ = job.handle.0.optimized.set(outcome);
            continue;
        }
        let fast_ok = job.mode == BuildMode::Fast && outcome.ready().is_some();
        if fast_ok {
            job.handle.0.fast.store(true, Ordering::Release);
        }
        let _ = job.handle.0.first.set(outcome);
        if fast_ok {
            push(
                s,
                job.req,
                job.handle,
                Priority::Predicted,
                BuildMode::Optimized,
                true,
            );
        }
    }
}

impl<C: Compiler> Drop for Service<C> {
    fn drop(&mut self) {
        let pending: Vec<Job<C::Request, C::Output>> = {
            let mut q = lock(&self.shared.queue);
            q.stop = true;
            std::mem::take(&mut q.heap).into_vec()
        };
        self.shared.cv.notify_all();
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
        for j in pending {
            let cell = if j.upgrade {
                &j.handle.0.optimized
            } else {
                &j.handle.0.first
            };
            let _ = cell.set(Outcome::SafeLane(SafeLaneReason::Shutdown));
        }
        // Requests whose job was a stale duplicate are all set by now; any handle still not
        // ready (none expected) is released here so no waiter hangs.
        for e in lock(&self.shared.registry).values() {
            let _ = e
                .handle
                .0
                .first
                .set(Outcome::SafeLane(SafeLaneReason::Shutdown));
            if e.handle.0.fast.load(Ordering::Acquire) {
                let _ = e
                    .handle
                    .0
                    .optimized
                    .set(Outcome::SafeLane(SafeLaneReason::Shutdown));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;
    use std::time::Duration;

    #[derive(Default)]
    struct Fake {
        calls: Mutex<HashMap<(u32, bool), usize>>,
        order: Mutex<Vec<u32>>,
        total: AtomicUsize,
        delay_ms: u64,
        fast: bool,
        gate: Mutex<bool>,
        gate_cv: Condvar,
    }

    impl Compiler for Arc<Fake> {
        type Request = u32;
        type Output = (u32, BuildMode);
        fn compile(&self, r: &u32, mode: BuildMode) -> Result<(u32, BuildMode), SafeLaneReason> {
            {
                let mut g = lock(&self.gate);
                while !*g {
                    g = self.gate_cv.wait(g).unwrap();
                }
            }
            *lock(&self.calls)
                .entry((*r, mode == BuildMode::Fast))
                .or_default() += 1;
            lock(&self.order).push(*r);
            self.total.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            if self.delay_ms > 0 {
                std::thread::sleep(Duration::from_millis(self.delay_ms));
            }
            match *r {
                666 => Err(SafeLaneReason::Translator("bad code".into())),
                667 => panic!("compiler bug"),
                _ => Ok((*r, mode)),
            }
        }
        fn has_fast_mode(&self) -> bool {
            self.fast
        }
    }

    fn open(f: &Fake) {
        *lock(&f.gate) = true;
        f.gate_cv.notify_all();
    }

    #[test]
    fn dedup_under_contention() {
        let f = Arc::new(Fake {
            delay_ms: 1,
            ..Default::default()
        });
        let svc = Arc::new(Service::new(
            Arc::clone(&f),
            ServiceConfig {
                workers: 4,
                ..Default::default()
            },
        ));
        let threads: Vec<_> = (0..8)
            .map(|t| {
                let svc = Arc::clone(&svc);
                std::thread::spawn(move || {
                    let mut hs = Vec::new();
                    for i in 0..200u32 {
                        let p = if (i + t) % 3 == 0 {
                            Priority::NeededNow
                        } else {
                            Priority::Predicted
                        };
                        hs.push((i % 50, svc.request(i % 50, p)));
                    }
                    hs
                })
            })
            .collect();
        open(&f);
        let all: Vec<_> = threads
            .into_iter()
            .flat_map(|t| t.join().unwrap())
            .collect();
        for (r, h) in &all {
            match h.wait() {
                Outcome::Ready(o) => assert_eq!(o.0, *r),
                Outcome::SafeLane(e) => panic!("{e}"),
            }
        }
        // Same request -> same handle.
        for (r, h) in &all {
            assert!(h.same(&svc.request(*r, Priority::Predicted)));
        }
        assert_eq!(
            f.total.load(std::sync::atomic::Ordering::SeqCst),
            50,
            "each request compiled once"
        );
        let st = svc.stats();
        assert_eq!(st.compiled, 50);
        assert_eq!(svc.len(), 50);
        assert!(st.dedup_hits >= 8 * 200 - 50);
    }

    #[test]
    fn priorities_order_and_bump() {
        let f = Arc::new(Fake::default());
        let svc = Service::new(
            Arc::clone(&f),
            ServiceConfig {
                workers: 1,
                ..Default::default()
            },
        );
        // Worker blocks on the gate with the first job; queue the rest behind it.
        let first = svc.request(1, Priority::Predicted);
        // The worker took it (a fixed sleep was too short when other tests load the machine).
        while svc.queued() > 0 {
            std::thread::sleep(Duration::from_millis(1));
        }
        let a = svc.request(2, Priority::Predicted);
        let b = svc.request(3, Priority::Registered);
        let c = svc.request(4, Priority::NeededNow);
        let d = svc.request(5, Priority::Predicted);
        let _ = svc.request(5, Priority::NeededNow); // bump
        assert_eq!(svc.waiting_at_least(Priority::NeededNow), 2);
        assert_eq!(svc.waiting_at_least(Priority::Registered), 3);
        open(&f);
        for h in [&first, &a, &b, &c, &d] {
            let _ = h.wait();
        }
        assert_eq!(svc.waiting_at_least(Priority::Predicted), 0);
        let order = lock(&f.order).clone();
        assert_eq!(order, vec![1, 4, 5, 3, 2]);
        assert_eq!(svc.stats().priority_bumps, 1);
        assert_eq!(
            *lock(&f.calls).get(&(5, false)).unwrap(),
            1,
            "bumped job compiled once"
        );
    }

    #[test]
    fn a_failed_request_is_built_again_once_forgotten() {
        let f = Arc::new(Fake::default());
        let svc = Service::new(Arc::clone(&f), ServiceConfig::default());
        open(&f);
        let ok = svc.request(5, Priority::NeededNow);
        assert!(ok.wait().ready().is_some());
        assert!(!svc.forget_failed(&5), "a built request stays");
        assert!(!svc.forget_failed(&9), "an unknown request");
        let bad = svc.request(666, Priority::NeededNow);
        assert!(matches!(bad.wait(), Outcome::SafeLane(_)));
        assert!(
            svc.request(666, Priority::NeededNow).same(&bad),
            "kept until forgotten"
        );
        assert!(svc.forget_failed(&666));
        let again = svc.request(666, Priority::NeededNow);
        assert!(!again.same(&bad), "a new build");
        assert!(matches!(again.wait(), Outcome::SafeLane(_)));
        assert!(
            matches!(bad.try_get(), Some(Outcome::SafeLane(_))),
            "old handle keeps its outcome"
        );
        assert_eq!(*lock(&f.calls).get(&(666, false)).unwrap(), 2);
    }

    #[test]
    fn safe_lane_panics_and_poll() {
        let f = Arc::new(Fake {
            delay_ms: 30,
            ..Default::default()
        });
        let svc = Service::new(Arc::clone(&f), ServiceConfig::default());
        let h = svc.request(7, Priority::Registered);
        assert!(h.try_get().is_none(), "poll does not block");
        assert!(!h.is_ready());
        open(&f);
        assert!(matches!(
            svc.for_draw(666),
            DrawDecision::SafeLane(SafeLaneReason::Translator(_))
        ));
        assert!(matches!(
            svc.for_draw(667),
            DrawDecision::SafeLane(SafeLaneReason::Panicked)
        ));
        assert!(h.wait().ready().is_some());
        assert!(h.try_get().is_some());
        let st = svc.stats();
        assert_eq!(st.safe_lane_by_reason.get("translator"), Some(&1));
        assert_eq!(st.safe_lane_by_reason.get("panicked"), Some(&1));
        assert!(st.hitches >= 2);
        // A ready request is not a hitch.
        let before = svc.stats().hitches;
        assert!(matches!(svc.for_draw(7), DrawDecision::Use(_)));
        assert_eq!(svc.stats().hitches, before);
    }

    #[test]
    fn wait_timeout_returns_pending_then_the_result() {
        let f = Arc::new(Fake::default());
        let svc = Service::new(
            Arc::clone(&f),
            ServiceConfig {
                workers: 1,
                policy: FirstSeenPolicy::Skip,
            },
        );
        let h = svc.request(5, Priority::Registered);
        assert!(h.wait_timeout(Duration::from_millis(20)).is_none());
        open(&f);
        assert!(h.wait_timeout(Duration::from_secs(30)).is_some_and(|o| o.ready().is_some()));
        // Ready: returns at once whatever the timeout.
        assert!(h.wait_timeout(Duration::ZERO).is_some());
    }

    #[test]
    fn policies() {
        // Skip: not ready -> skip, later use.
        let f = Arc::new(Fake::default());
        let svc = Service::new(
            Arc::clone(&f),
            ServiceConfig {
                workers: 2,
                policy: FirstSeenPolicy::Skip,
            },
        );
        assert!(matches!(svc.for_draw(9), DrawDecision::Skip));
        open(&f);
        let _ = svc.request(9, Priority::NeededNow).wait();
        assert!(matches!(svc.for_draw(9), DrawDecision::Use(_)));
        assert_eq!(svc.stats().skipped_draws, 1);

        // FastLink: fast first, optimised swapped in.
        let f = Arc::new(Fake {
            fast: true,
            ..Default::default()
        });
        open(&f);
        let svc = Service::new(
            Arc::clone(&f),
            ServiceConfig {
                workers: 2,
                policy: FirstSeenPolicy::FastLink,
            },
        );
        // The draw gets the fast build (or the optimised one if it already finished).
        let DrawDecision::Use(_) = svc.for_draw(11) else {
            panic!()
        };
        let h = svc.request(11, Priority::Predicted);
        let fin = h.wait_final();
        assert_eq!(fin.ready().unwrap().1, BuildMode::Optimized);
        let DrawDecision::Use(p) = svc.for_draw(11) else {
            panic!()
        };
        assert_eq!(p.1, BuildMode::Optimized);
        let st = svc.stats();
        assert_eq!((st.fast_compiled, st.compiled, st.upgrades), (1, 1, 1));
        // Background requests never use the fast mode.
        let h = svc.request(12, Priority::Predicted);
        assert_eq!(h.wait().ready().unwrap().1, BuildMode::Optimized);

        // FastLink without a fast mode behaves like Wait.
        let f = Arc::new(Fake::default());
        open(&f);
        let svc = Service::new(
            Arc::clone(&f),
            ServiceConfig {
                workers: 1,
                policy: FirstSeenPolicy::FastLink,
            },
        );
        let DrawDecision::Use(p) = svc.for_draw(13) else {
            panic!()
        };
        assert_eq!(p.1, BuildMode::Optimized);
    }

    #[test]
    fn shutdown_releases_waiters() {
        let f = Arc::new(Fake::default());
        let svc = Service::new(
            Arc::clone(&f),
            ServiceConfig {
                workers: 1,
                ..Default::default()
            },
        );
        let hs: Vec<_> = (0..10)
            .map(|i| svc.request(i, Priority::Registered))
            .collect();
        let waiter = {
            let h = hs[9].clone();
            std::thread::spawn(move || h.wait())
        };
        std::thread::sleep(Duration::from_millis(10));
        // Open the gate from another thread after the drop started, so the in-flight job ends.
        let f2 = Arc::clone(&f);
        let opener = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(30));
            open(&f2);
        });
        drop(svc);
        opener.join().unwrap();
        assert!(matches!(
            waiter.join().unwrap(),
            Outcome::SafeLane(SafeLaneReason::Shutdown) | Outcome::Ready(_)
        ));
        for h in hs {
            assert!(h.is_ready());
        }
    }

    #[test]
    fn ready_cell_once() {
        let c = ReadyCell::new();
        assert!(c.try_get().is_none());
        assert!(c.set(1).is_ok());
        assert_eq!(c.set(2), Err(2));
        assert_eq!(c.try_get(), Some(1));
        assert_eq!(c.wait(), 1);
        let c: ReadyCell<u8> = ReadyCell::new();
        assert_eq!(c.wait_timeout(Duration::from_millis(5)), None);
    }
}
