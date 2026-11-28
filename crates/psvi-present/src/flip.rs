//! Flip bookkeeping the guest observes (flip status, "safe for rendering", flip events) and the
//! frame pacing policy. Event-driven: nothing here polls or sleeps on a timer of its own.
//!
//! Model (KytyPS5 `videoOut.cpp` `FlipQueue`, lines 925-1360, reduced to what the title uses):
//! - the title's flip is a GPU packet (`DcbSetFlip`, K4 §5 step 2): scan emits a present op and
//!   the flip is **reserved** when it is planned ([`FlipTracker::reserve`]: `flipPendingNum++`,
//!   `gcQueueNum++` for GPU flips; at most 16 pending per port);
//! - it is **ready** when the timeline reports the batch that carries it done
//!   ([`FlipTracker::complete`], called from the completion thread);
//! - it is **shown** at the next pacing event at which it is due ([`FlipTracker::vblank`]):
//!   `count++`, `flipArg`, `currentBuffer`, `flipPendingNum--`, `gcQueueNum--`, the flip event,
//!   then the waiters of "safe for rendering" are released.
//! - "Safe for rendering" (`DcbWaitUntilSafeForRendering`, K4 §5): the reference's
//!   `WaitFlipDone` (videoOut.cpp:1791 -> `FlipQueue::Wait`) returns when no pending flip names
//!   that buffer. [`FlipTracker::is_safe`] / [`FlipTracker::wait_safe`] /
//!   [`FlipSink::buffer_safe`] implement exactly that.
//!
//! Pacing ([`FramePacing`], against K4 §5): the title sets its flip rate with
//! `sceVideoOutSetFlipRate(min(4, 60/rate) - 1)` and paces itself through
//! `WaitUntilSafeForRendering` on 2 (or 3) display buffers; there is no other limiter in the
//! normal frame path (`0x113e0e0` is not reached per frame, K4 §4.2). So:
//! - `FollowFlipRate`: a flip is due once `flip_rate + 1` vblanks passed since the last flip
//!   (reference `IsFlipDueLocked`); vblanks are the caller's 60 Hz deadlines
//!   ([`FlipTracker::next_vblank_after`] tells it when to wake; it sleeps on its own channel).
//! - `Vsync`: the same due rule, with vblanks taken from the presentation engine (one per
//!   completed FIFO present).
//! - `Uncapped`: a flip is shown as soon as it is ready (reference null-backend behaviour,
//!   videoOut.cpp:1279); the title then runs as fast as the GPU completes frames, because its
//!   only pacing is the buffer becoming safe.

use std::collections::VecDeque;
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::Duration;

use serde::{Deserialize, Serialize};

/// `VIDEO_OUT_FLIP_QUEUE_CAPACITY` (videoOut.cpp:71).
pub const FLIP_QUEUE_CAPACITY: usize = 16;
/// `VIDEO_OUT_BUFFER_NUM_MAX` (videoOut.cpp:70).
pub const BUFFER_NUM_MAX: usize = 16;
/// `VIDEO_OUT_BUFFER_INDEX_BLANK` / `_BLACK` (videoOut.cpp:68-69).
pub const INDEX_BLANK: i32 = -1;
pub const INDEX_BLACK: i32 = -2;
/// Ports (handles 1..=PORTS); the reference has 4 buses + 1.
pub const PORTS: usize = 4;

/// Frame pacing setting.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FramePacing {
    Uncapped,
    /// Due rule against a host 60 Hz vblank clock (the reference's present thread).
    #[default]
    FollowFlipRate,
    /// Due rule against presentation-engine vblanks (FIFO presents).
    Vsync,
}

/// Where the flip came from (reference `FlipRequestSource`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum FlipSource {
    Cpu,
    GpuEop,
}

/// `VideoOutFlipStatus` fields (videoOut.cpp:127-141). Times are in the caller's clock units.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FlipStatus {
    pub count: u64,
    pub process_time: u64,
    pub flip_arg: i64,
    pub process_time_counter: u64,
    pub submit_process_time_counter: u64,
    pub gc_queue_num: i32,
    pub flip_pending_num: i32,
    pub current_buffer: i32,
}

impl Default for FlipStatus {
    /// After `Open` (videoOut.cpp:695-697).
    fn default() -> Self {
        Self {
            count: 0,
            process_time: 0,
            flip_arg: -1,
            process_time_counter: 0,
            submit_process_time_counter: 0,
            gc_queue_num: 0,
            flip_pending_num: 0,
            current_buffer: -1,
        }
    }
}

/// Errors the guest sees (VideoOut error classes).
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum FlipError {
    #[error("invalid video-out handle")]
    InvalidHandle,
    #[error("invalid buffer index")]
    InvalidIndex,
    #[error("invalid value")]
    InvalidValue,
    #[error("flip queue full")]
    QueueFull,
}

/// Receives what the guest must observe; called without the tracker's lock held.
pub trait FlipSink: Send + Sync {
    /// The flip was shown (trigger the port's flip events with `flip_arg`).
    fn flip_done(&self, port: u32, flip_arg: i64, status: &FlipStatus);
    /// No pending flip names `index` any more: GPU work waiting on "safe for rendering" for it
    /// may run.
    fn buffer_safe(&self, port: u32, index: i32);
}

/// A sink that ignores everything.
pub struct NullFlipSink;

impl FlipSink for NullFlipSink {
    fn flip_done(&self, _: u32, _: i64, _: &FlipStatus) {}
    fn buffer_safe(&self, _: u32, _: i32) {}
}

/// A flip that is to be shown now: the presenter scales/presents display buffer `index`
/// (or a black/blank frame for the special indices).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shown {
    pub request: u64,
    pub port: u32,
    pub index: i32,
    pub flip_arg: i64,
}

#[derive(Clone, Copy, Debug)]
struct Request {
    id: u64,
    port: u32,
    index: i32,
    flip_arg: i64,
    submit_time: u64,
    source: FlipSource,
    ready: bool,
}

#[derive(Clone, Debug, Default)]
struct Port {
    opened: bool,
    flip_rate: u32,
    vblanks: u64,
    flip_vblank: u64,
    status: FlipStatus,
    registered: [bool; BUFFER_NUM_MAX],
}

#[derive(Debug, Default)]
struct State {
    ports: [Port; PORTS],
    requests: VecDeque<Request>,
    next_id: u64,
}

/// Counters for observability.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FlipCounters {
    pub requested: u64,
    pub rejected: u64,
    pub shown: u64,
    pub vblanks: u64,
}

/// The flip bookkeeping of all ports. Shared by the scan/plan side (reserve), the completion
/// thread (complete) and the presenter (vblank).
pub struct FlipTracker {
    state: Mutex<State>,
    changed: Condvar,
    sink: Arc<dyn FlipSink>,
    pacing: FramePacing,
    counters: Mutex<FlipCounters>,
}

fn port_index(port: u32) -> Result<usize, FlipError> {
    let i = (port as usize).wrapping_sub(1);
    if i < PORTS {
        Ok(i)
    } else {
        Err(FlipError::InvalidHandle)
    }
}

impl FlipTracker {
    pub fn new(pacing: FramePacing, sink: Arc<dyn FlipSink>) -> Self {
        Self {
            state: Mutex::new(State {
                next_id: 1,
                ..State::default()
            }),
            changed: Condvar::new(),
            sink,
            pacing,
            counters: Mutex::new(FlipCounters::default()),
        }
    }

    pub fn pacing(&self) -> FramePacing {
        self.pacing
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn count(&self, f: impl FnOnce(&mut FlipCounters)) {
        f(&mut self.counters.lock().unwrap_or_else(|e| e.into_inner()));
    }

    pub fn counters(&self) -> FlipCounters {
        *self.counters.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// `VideoOutOpen` of `port` (1-based handle).
    pub fn open(&self, port: u32) -> Result<(), FlipError> {
        let i = port_index(port)?;
        self.lock().ports[i] = Port {
            opened: true,
            ..Port::default()
        };
        Ok(())
    }

    /// `VideoOutClose`: pending flips of the port are dropped and their buffers become safe.
    pub fn close(&self, port: u32) -> Result<(), FlipError> {
        let i = port_index(port)?;
        let freed: Vec<i32> = {
            let mut s = self.lock();
            let freed = s
                .requests
                .iter()
                .filter(|r| r.port == port)
                .map(|r| r.index)
                .collect();
            s.requests.retain(|r| r.port != port);
            s.ports[i] = Port::default();
            freed
        };
        self.changed.notify_all();
        for idx in freed {
            self.sink.buffer_safe(port, idx);
        }
        Ok(())
    }

    /// `VideoOutRegisterBuffers2`: buffers `start..start+count` exist.
    pub fn register_buffers(&self, port: u32, start: usize, count: usize) -> Result<(), FlipError> {
        let i = port_index(port)?;
        let end = start
            .checked_add(count)
            .filter(|&e| e <= BUFFER_NUM_MAX)
            .ok_or(FlipError::InvalidIndex)?;
        let mut s = self.lock();
        if !s.ports[i].opened {
            return Err(FlipError::InvalidHandle);
        }
        s.ports[i].registered[start..end]
            .iter_mut()
            .for_each(|r| *r = true);
        Ok(())
    }

    /// `VideoOutSetFlipRate` (rate 0..=2: 60, 30, 20 Hz at 60 Hz vblank).
    pub fn set_flip_rate(&self, port: u32, rate: i32) -> Result<(), FlipError> {
        let i = port_index(port)?;
        if !(0..=2).contains(&rate) {
            return Err(FlipError::InvalidValue);
        }
        let mut s = self.lock();
        if !s.ports[i].opened {
            return Err(FlipError::InvalidHandle);
        }
        s.ports[i].flip_rate = rate as u32;
        Ok(())
    }

    /// A flip was planned (`ReserveFlipRequest`, videoOut.cpp:543-572). `now`: caller clock.
    pub fn reserve(
        &self,
        port: u32,
        index: i32,
        flip_arg: i64,
        source: FlipSource,
        now: u64,
    ) -> Result<u64, FlipError> {
        let i = port_index(port)?;
        if !(INDEX_BLACK..BUFFER_NUM_MAX as i32).contains(&index) {
            return Err(FlipError::InvalidIndex);
        }
        let mut s = self.lock();
        let p = &s.ports[i];
        if !p.opened {
            return Err(FlipError::InvalidHandle);
        }
        if index >= 0 && !p.registered[index as usize] {
            return Err(FlipError::InvalidIndex);
        }
        if p.status.flip_pending_num as usize >= FLIP_QUEUE_CAPACITY {
            drop(s);
            self.count(|c| c.rejected += 1);
            return Err(FlipError::QueueFull);
        }
        let id = s.next_id;
        s.next_id += 1;
        s.requests.push_back(Request {
            id,
            port,
            index,
            flip_arg,
            submit_time: now,
            source,
            ready: false,
        });
        let st = &mut s.ports[i].status;
        st.flip_pending_num += 1;
        st.submit_process_time_counter = now;
        if source == FlipSource::GpuEop {
            st.gc_queue_num += 1;
        }
        drop(s);
        self.count(|c| c.requested += 1);
        Ok(id)
    }

    /// The batch carrying flip `id` completed on the GPU (`FlipQueue::Complete`). With
    /// `Uncapped` pacing the ready flips are shown right away and returned.
    pub fn complete(&self, id: u64, now: u64) -> Vec<Shown> {
        let found = {
            let mut s = self.lock();
            match s.requests.iter_mut().find(|r| r.id == id) {
                Some(r) => {
                    r.ready = true;
                    true
                }
                None => false,
            }
        };
        if found && self.pacing == FramePacing::Uncapped {
            self.show_due(now, false)
        } else {
            Vec::new()
        }
    }

    /// A pacing event (host vblank deadline, or a presentation-engine vblank in `Vsync`). Counts
    /// the vblank on every open port and shows the flips that are due, in request order.
    pub fn vblank(&self, now: u64) -> Vec<Shown> {
        {
            let mut s = self.lock();
            for p in s.ports.iter_mut().filter(|p| p.opened) {
                p.vblanks += 1;
            }
        }
        self.count(|c| c.vblanks += 1);
        self.show_due(now, self.pacing != FramePacing::Uncapped)
    }

    /// Shows ready requests from the head of the queue (per port in order; a request that is
    /// not ready or not due holds back the later ones of its port).
    fn show_due(&self, now: u64, check_due: bool) -> Vec<Shown> {
        let mut shown = Vec::new();
        let mut events = Vec::new();
        {
            let mut s = self.lock();
            let mut blocked = [false; PORTS];
            let mut k = 0;
            while k < s.requests.len() {
                let r = s.requests[k];
                let pi = (r.port - 1) as usize;
                if blocked[pi] || !r.ready {
                    blocked[pi] = true;
                    k += 1;
                    continue;
                }
                let p = &mut s.ports[pi];
                // IsFlipDueLocked (videoOut.cpp:520-524).
                let interval = u64::from(p.flip_rate) + 1;
                if check_due && interval > 1 && p.vblanks - p.flip_vblank < interval {
                    blocked[pi] = true;
                    k += 1;
                    continue;
                }
                p.flip_vblank = p.vblanks;
                let st = &mut p.status;
                st.count += 1;
                st.process_time = now;
                st.process_time_counter = now;
                st.submit_process_time_counter = r.submit_time;
                st.flip_arg = r.flip_arg;
                st.current_buffer = r.index;
                st.flip_pending_num -= 1;
                if r.source == FlipSource::GpuEop {
                    st.gc_queue_num -= 1;
                }
                let status = *st;
                s.requests.remove(k);
                let still_pending = s
                    .requests
                    .iter()
                    .any(|q| q.port == r.port && q.index == r.index);
                shown.push(Shown {
                    request: r.id,
                    port: r.port,
                    index: r.index,
                    flip_arg: r.flip_arg,
                });
                events.push((r, status, !still_pending));
            }
        }
        if !shown.is_empty() {
            self.changed.notify_all();
            self.count(|c| c.shown += shown.len() as u64);
        }
        for (r, status, safe) in events {
            self.sink.flip_done(r.port, r.flip_arg, &status);
            if safe {
                self.sink.buffer_safe(r.port, r.index);
            }
        }
        shown
    }

    /// `VideoOutGetFlipStatus`.
    pub fn status(&self, port: u32) -> Result<FlipStatus, FlipError> {
        let i = port_index(port)?;
        let s = self.lock();
        if !s.ports[i].opened {
            return Err(FlipError::InvalidHandle);
        }
        Ok(s.ports[i].status)
    }

    /// `VideoOutIsFlipPending`.
    pub fn is_flip_pending(&self, port: u32) -> Result<bool, FlipError> {
        Ok(self.status(port)?.flip_pending_num != 0)
    }

    /// Safe for rendering: no pending flip names `index` on `port`.
    pub fn is_safe(&self, port: u32, index: i32) -> bool {
        !self
            .lock()
            .requests
            .iter()
            .any(|r| r.port == port && r.index == index)
    }

    /// Blocks until [`Self::is_safe`] (woken by the flip that frees it; no polling). Returns
    /// false on timeout.
    pub fn wait_safe(&self, port: u32, index: i32, timeout: Duration) -> bool {
        let s = self.lock();
        let (s, r) = self
            .changed
            .wait_timeout_while(s, timeout, |s| {
                s.requests
                    .iter()
                    .any(|r| r.port == port && r.index == index)
            })
            .unwrap_or_else(|e| e.into_inner());
        drop(s);
        !r.timed_out()
    }

    /// The first host vblank deadline strictly after `now` for a clock of `period` units with
    /// vblank 0 at `origin` (for `FollowFlipRate`: the presenter sleeps until then on its own
    /// event channel, so new work can still wake it).
    pub fn next_vblank_after(origin: u64, period: u64, now: u64) -> u64 {
        let period = period.max(1);
        if now < origin {
            return origin;
        }
        origin + ((now - origin) / period + 1) * period
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Default)]
    struct Log(Mutex<Vec<String>>);
    impl FlipSink for Log {
        fn flip_done(&self, port: u32, arg: i64, st: &FlipStatus) {
            self.0
                .lock()
                .unwrap()
                .push(format!("flip {port} {arg} count {}", st.count));
        }
        fn buffer_safe(&self, port: u32, index: i32) {
            self.0.lock().unwrap().push(format!("safe {port} {index}"));
        }
    }

    fn tracker(p: FramePacing) -> (FlipTracker, Arc<Log>) {
        let log = Arc::new(Log::default());
        let t = FlipTracker::new(p, log.clone());
        t.open(1).unwrap();
        t.register_buffers(1, 0, 2).unwrap();
        (t, log)
    }

    #[test]
    fn flip_rate_30hz_double_buffered() {
        let (t, log) = tracker(FramePacing::FollowFlipRate);
        t.set_flip_rate(1, 1).unwrap();
        let a = t.reserve(1, 0, 100, FlipSource::GpuEop, 1).unwrap();
        let st = t.status(1).unwrap();
        assert_eq!(
            (
                st.flip_pending_num,
                st.gc_queue_num,
                st.current_buffer,
                st.flip_arg
            ),
            (1, 1, -1, -1)
        );
        assert!(!t.is_safe(1, 0));
        assert!(t.is_safe(1, 1));
        // Not ready yet: a vblank shows nothing.
        assert!(t.vblank(2).is_empty());
        assert!(
            t.complete(a, 3).is_empty(),
            "paced: shown at a vblank, not on completion"
        );
        // vblanks since the last flip (0 at open): 1 < 2, then 2 >= 2.
        assert!(t.vblank(4).len() == 1);
        let st = t.status(1).unwrap();
        assert_eq!(
            (
                st.count,
                st.flip_pending_num,
                st.gc_queue_num,
                st.current_buffer,
                st.flip_arg
            ),
            (1, 0, 0, 0, 100)
        );
        assert!(t.is_safe(1, 0));
        let b = t.reserve(1, 1, 101, FlipSource::GpuEop, 5).unwrap();
        t.complete(b, 6);
        assert!(
            t.vblank(7).is_empty(),
            "one vblank after the last flip: not due at 30 Hz"
        );
        assert_eq!(t.vblank(8)[0].index, 1);
        assert_eq!(
            *log.0.lock().unwrap(),
            vec![
                "flip 1 100 count 1",
                "safe 1 0",
                "flip 1 101 count 2",
                "safe 1 1"
            ]
        );
    }

    #[test]
    fn uncapped_shows_on_completion() {
        let (t, _) = tracker(FramePacing::Uncapped);
        t.set_flip_rate(1, 2).unwrap();
        let a = t.reserve(1, 0, 1, FlipSource::GpuEop, 0).unwrap();
        let b = t.reserve(1, 1, 2, FlipSource::GpuEop, 0).unwrap();
        // Out-of-order completion: b waits behind a.
        assert!(t.complete(b, 1).is_empty());
        let shown = t.complete(a, 2);
        assert_eq!(
            shown.iter().map(|s| s.flip_arg).collect::<Vec<_>>(),
            vec![1, 2]
        );
        assert_eq!(t.status(1).unwrap().count, 2);
    }

    #[test]
    fn same_buffer_twice_is_safe_after_the_last() {
        let (t, log) = tracker(FramePacing::Vsync);
        let a = t.reserve(1, 0, 1, FlipSource::Cpu, 0).unwrap();
        let b = t.reserve(1, 0, 2, FlipSource::Cpu, 0).unwrap();
        t.complete(a, 0);
        t.complete(b, 0);
        assert_eq!(
            t.vblank(1).len(),
            2,
            "flip rate 0: every ready flip at each vblank"
        );
        assert_eq!(
            log.0
                .lock()
                .unwrap()
                .iter()
                .filter(|l| l.starts_with("safe"))
                .count(),
            1
        );
    }

    #[test]
    fn queue_limit_and_validation() {
        let (t, _) = tracker(FramePacing::FollowFlipRate);
        for i in 0..FLIP_QUEUE_CAPACITY {
            t.reserve(1, (i % 2) as i32, i as i64, FlipSource::GpuEop, 0)
                .unwrap();
        }
        assert_eq!(
            t.reserve(1, 0, 99, FlipSource::GpuEop, 0),
            Err(FlipError::QueueFull)
        );
        assert_eq!(
            t.reserve(1, 5, 0, FlipSource::GpuEop, 0),
            Err(FlipError::InvalidIndex)
        );
        assert_eq!(
            t.reserve(1, -3, 0, FlipSource::GpuEop, 0),
            Err(FlipError::InvalidIndex)
        );
        assert_eq!(
            t.reserve(2, 0, 0, FlipSource::GpuEop, 0),
            Err(FlipError::InvalidHandle)
        );
        assert_eq!(
            t.reserve(0, 0, 0, FlipSource::GpuEop, 0),
            Err(FlipError::InvalidHandle)
        );
        assert!(
            t.reserve(1, INDEX_BLACK, 0, FlipSource::Cpu, 0).is_err(),
            "queue still full"
        );
        assert_eq!(t.set_flip_rate(1, 3), Err(FlipError::InvalidValue));
        assert_eq!(t.counters().rejected, 2);
        t.close(1).unwrap();
        assert!(t.is_safe(1, 0));
    }

    #[test]
    fn wait_safe_is_woken_by_the_flip() {
        let (t, _) = tracker(FramePacing::Vsync);
        let t = Arc::new(t);
        let a = t.reserve(1, 0, 1, FlipSource::GpuEop, 0).unwrap();
        let w = {
            let t = t.clone();
            std::thread::spawn(move || t.wait_safe(1, 0, Duration::from_secs(10)))
        };
        t.complete(a, 0);
        t.vblank(1);
        assert!(w.join().unwrap());
        assert!(!t.wait_safe(1, 0, Duration::from_millis(1)) || t.is_safe(1, 0));
    }

    #[test]
    fn vblank_deadlines() {
        assert_eq!(FlipTracker::next_vblank_after(100, 16, 100), 116);
        assert_eq!(FlipTracker::next_vblank_after(100, 16, 131), 132);
        assert_eq!(FlipTracker::next_vblank_after(100, 16, 50), 100);
    }
}

/// The `psvi_host::PresentationSink` side: a present op from scan reserves its flip; the
/// completion thread reports the intake sequence number of the batch's flip as done.
pub struct HostPresentation {
    tracker: Arc<FlipTracker>,
    by_seq: Mutex<std::collections::HashMap<u64, u64>>,
    rejected: Mutex<u64>,
}

impl HostPresentation {
    pub fn new(tracker: Arc<FlipTracker>) -> Self {
        Self {
            tracker,
            by_seq: Mutex::new(Default::default()),
            rejected: Mutex::new(0),
        }
    }

    pub fn tracker(&self) -> &Arc<FlipTracker> {
        &self.tracker
    }

    /// The flip carried by intake event `seq` completed on the GPU.
    pub fn complete_seq(&self, seq: u64, now: u64) -> Vec<Shown> {
        let id = self
            .by_seq
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&seq);
        id.map(|id| self.tracker.complete(id, now))
            .unwrap_or_default()
    }

    /// Present requests the tracker refused (invalid handle/index, queue full).
    pub fn rejected(&self) -> u64 {
        *self.rejected.lock().unwrap_or_else(|e| e.into_inner())
    }
}

impl psvi_host::PresentationSink for HostPresentation {
    fn present(&self, r: &psvi_host::PresentRequest) {
        // The flip packet is executed by the GPU (K4 §5): a GPU-sourced flip.
        match self.tracker.reserve(
            r.video_handle,
            r.buffer_index,
            r.flip_arg as i64,
            FlipSource::GpuEop,
            r.seq,
        ) {
            Ok(id) => {
                self.by_seq
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .insert(r.seq, id);
            }
            Err(_) => *self.rejected.lock().unwrap_or_else(|e| e.into_inner()) += 1,
        }
    }
}

#[cfg(test)]
mod host_tests {
    use super::*;
    use psvi_host::{PresentRequest, PresentationSink};

    #[test]
    fn host_requests_flow_through() {
        let t = Arc::new(FlipTracker::new(
            FramePacing::Uncapped,
            Arc::new(NullFlipSink),
        ));
        t.open(1).unwrap();
        t.register_buffers(1, 0, 2).unwrap();
        let h = HostPresentation::new(t.clone());
        h.present(&PresentRequest {
            seq: 7,
            video_handle: 1,
            buffer_index: 1,
            flip_mode: 1,
            flip_arg: 42,
        });
        h.present(&PresentRequest {
            seq: 8,
            video_handle: 9,
            buffer_index: 0,
            flip_mode: 1,
            flip_arg: 43,
        });
        assert_eq!(h.rejected(), 1);
        let shown = h.complete_seq(7, 100);
        assert_eq!(shown[0].flip_arg, 42);
        assert_eq!(t.status(1).unwrap().current_buffer, 1);
        assert!(h.complete_seq(7, 101).is_empty());
    }
}
