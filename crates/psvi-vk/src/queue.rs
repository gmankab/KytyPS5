//! Submission with one timeline semaphore per queue, and release tokens.
//!
//! `submit(batch)` returns the timeline value the batch signals. No fences, no `vkQueueWaitIdle`:
//! completion is observed by waiting on (or querying) the timeline. Objects that must outlive GPU
//! use are handed to [`Timeline::defer_until`] and dropped once their value is reached.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use ash::vk;

use crate::commands::{CommandList, Level};
use crate::context::DeviceShared;
use crate::error::{VkError, VkResultExt};

/// A timeline semaphore and the garbage waiting on it.
pub struct Timeline {
    pub(crate) shared: Arc<DeviceShared>,
    raw: vk::Semaphore,
    last_submitted: AtomicU64,
    graveyard: Mutex<VecDeque<(u64, Box<dyn Send>)>>,
}

impl Timeline {
    pub(crate) fn new(shared: Arc<DeviceShared>, name: &str) -> Result<Self, VkError> {
        let mut ty = vk::SemaphoreTypeCreateInfo::default()
            .semaphore_type(vk::SemaphoreType::TIMELINE)
            .initial_value(0);
        let ci = vk::SemaphoreCreateInfo::default().push_next(&mut ty);
        // SAFETY: valid device; create info is a local.
        let raw = unsafe { shared.device.create_semaphore(&ci, None) }
            .ctx("vkCreateSemaphore(timeline)")?;
        shared.name(raw, name);
        Ok(Self {
            shared,
            raw,
            last_submitted: AtomicU64::new(0),
            graveyard: Mutex::new(VecDeque::new()),
        })
    }

    /// The raw semaphore.
    #[must_use]
    pub fn raw(&self) -> vk::Semaphore {
        self.raw
    }

    /// The highest value handed out by a submit.
    #[must_use]
    pub fn last_submitted(&self) -> u64 {
        self.last_submitted.load(Ordering::Acquire)
    }

    pub(crate) fn note_submitted(&self, v: u64) {
        self.last_submitted.fetch_max(v, Ordering::AcqRel);
    }

    /// The value the GPU has completed (non-blocking query).
    pub fn completed(&self) -> Result<u64, VkError> {
        // SAFETY: semaphore of this device, alive while self is.
        unsafe { self.shared.device.get_semaphore_counter_value(self.raw) }
            .ctx("vkGetSemaphoreCounterValue")
    }

    /// Blocks until `value` is complete (`None` = no timeout) and returns the completed value.
    pub fn wait(&self, value: u64, timeout: Option<Duration>) -> Result<u64, VkError> {
        let ns = timeout.map_or(u64::MAX, |d| {
            u64::try_from(d.as_nanos()).unwrap_or(u64::MAX)
        });
        let sems = [self.raw];
        let vals = [value];
        let info = vk::SemaphoreWaitInfo::default()
            .semaphores(&sems)
            .values(&vals);
        // SAFETY: semaphore of this device; arrays are locals.
        match unsafe { self.shared.device.wait_semaphores(&info, ns) } {
            Ok(()) => self.completed(),
            Err(vk::Result::TIMEOUT) => Err(VkError::Timeout("timeline value")),
            Err(e) => Err(crate::error::vk_err("vkWaitSemaphores", e)),
        }
    }

    /// Drops `obj` once the timeline reaches `value` (release token for resources the GPU uses).
    pub fn defer_until(&self, value: u64, obj: impl Send + 'static) {
        let mut g = match self.graveyard.lock() {
            Ok(g) => g,
            Err(e) => e.into_inner(),
        };
        g.push_back((value, Box::new(obj)));
    }

    /// Drops deferred objects whose value is reached. Returns how many were dropped.
    pub fn collect(&self) -> Result<usize, VkError> {
        let ready: Vec<Box<dyn Send>> = {
            let mut g = match self.graveyard.lock() {
                Ok(g) => g,
                Err(e) => e.into_inner(),
            };
            if g.is_empty() {
                return Ok(0);
            }
            let done = self.completed()?;
            let mut keep = VecDeque::with_capacity(g.len());
            let mut ready = Vec::new();
            for (v, o) in g.drain(..) {
                if v <= done {
                    ready.push(o);
                } else {
                    keep.push_back((v, o));
                }
            }
            *g = keep;
            ready
        };
        // Destructors run outside the lock.
        Ok(ready.len())
    }
}

impl Drop for Timeline {
    fn drop(&mut self) {
        // Teardown only: wait (bounded) for everything submitted, then release garbage.
        let last = self.last_submitted();
        if last > 0 {
            let _ = self.wait(last, Some(Duration::from_secs(10)));
        }
        let g = match self.graveyard.get_mut() {
            Ok(g) => g,
            Err(e) => e.into_inner(),
        };
        g.clear();
        // SAFETY: no submission can still signal it (waited above); nothing else references it.
        unsafe { self.shared.device.destroy_semaphore(self.raw, None) };
    }
}

/// Primary command lists submitted together, signalling one timeline value.
#[derive(Default)]
pub struct Batch {
    pub(crate) lists: Vec<CommandList>,
}

impl Batch {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
    /// Appends a primary command list (executed in order).
    #[must_use]
    pub fn with(mut self, list: CommandList) -> Self {
        self.lists.push(list);
        self
    }
    /// Appends a primary command list.
    pub fn push(&mut self, list: CommandList) {
        self.lists.push(list);
    }
    #[must_use]
    pub fn len(&self) -> usize {
        self.lists.len()
    }
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.lists.is_empty()
    }
}

struct QueueInner {
    raw: vk::Queue,
    next: u64,
}

/// A queue and its timeline. `submit` is serialised internally (Vulkan requires external
/// synchronisation of queues).
pub struct SubmitQueue {
    shared: Arc<DeviceShared>,
    inner: Mutex<QueueInner>,
    timeline: Arc<Timeline>,
}

impl SubmitQueue {
    pub(crate) fn new(
        shared: Arc<DeviceShared>,
        raw: vk::Queue,
        name: &str,
    ) -> Result<Self, VkError> {
        let timeline = Arc::new(Timeline::new(Arc::clone(&shared), name)?);
        Ok(Self {
            shared,
            inner: Mutex::new(QueueInner { raw, next: 0 }),
            timeline,
        })
    }

    /// The queue's timeline.
    #[must_use]
    pub fn timeline(&self) -> &Arc<Timeline> {
        &self.timeline
    }

    /// Submits the batch and returns the timeline value it signals. Command lists go back to their
    /// pools tagged with that value and are reused only after the GPU reached it.
    pub fn submit(&self, batch: Batch) -> Result<u64, VkError> {
        if batch.lists.iter().any(|l| l.level() != Level::Primary) {
            return Err(VkError::Misuse(
                "only primary command lists can be submitted",
            ));
        }
        let cbs: Vec<vk::CommandBufferSubmitInfo<'_>> = batch
            .lists
            .iter()
            .map(|l| vk::CommandBufferSubmitInfo::default().command_buffer(l.raw()))
            .collect();
        let result = {
            let mut g = match self.inner.lock() {
                Ok(g) => g,
                Err(e) => e.into_inner(),
            };
            let value = g.next + 1;
            let sig = [vk::SemaphoreSubmitInfo::default()
                .semaphore(self.timeline.raw())
                .value(value)
                .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)];
            let submit = [vk::SubmitInfo2::default()
                .command_buffer_infos(&cbs)
                .signal_semaphore_infos(&sig)];
            // SAFETY: queue access is serialised by the mutex; command buffers are finished
            // primaries owned by `batch` and are kept out of reuse until `value` is reached.
            let r = unsafe {
                self.shared
                    .device
                    .queue_submit2(g.raw, &submit, vk::Fence::null())
            };
            match r {
                Ok(()) => {
                    g.next = value;
                    self.timeline.note_submitted(value);
                    Ok(value)
                }
                Err(e) => Err(crate::error::vk_err("vkQueueSubmit2", e)),
            }
        };
        let tag = *result.as_ref().unwrap_or(&0);
        for l in batch.lists {
            l.retire(tag);
        }
        self.timeline.collect()?;
        result
    }

    /// Blocks until `value` is complete.
    pub fn wait(&self, value: u64, timeout: Option<Duration>) -> Result<u64, VkError> {
        self.timeline.wait(value, timeout)
    }
}

#[cfg(feature = "sync")]
mod sync_impl {
    use super::{SubmitQueue, Timeline};
    use crate::error::VkError;
    use crate::queue::Batch;
    use psvi_sync::{CompletionSource, LabelTable, LabelWrite};

    impl CompletionSource for Timeline {
        type Error = VkError;
        fn completed(&self) -> Result<u64, VkError> {
            Timeline::completed(self)
        }
        fn wait_for(&self, value: u64) -> Result<u64, VkError> {
            self.wait(value, None)
        }
    }

    impl SubmitQueue {
        /// Submits and schedules `labels` against the returned timeline value, so the label
        /// table can only ever wait for values that were really submitted.
        pub fn submit_with_labels(
            &self,
            batch: Batch,
            labels: &[LabelWrite],
            table: &LabelTable,
        ) -> Result<u64, VkError> {
            let v = self.submit(batch)?;
            for l in labels {
                table
                    .schedule(v, *l)
                    .map_err(|e| VkError::Misuse(sync_err(&e)))?;
            }
            Ok(v)
        }
    }

    fn sync_err(e: &psvi_sync::SyncError) -> &'static str {
        match e {
            psvi_sync::SyncError::Closed => "label table closed",
            psvi_sync::SyncError::LabelNotMonotonic { .. } => "label value moves backwards",
            psvi_sync::SyncError::CompletionNotMonotonic { .. } => {
                "completion value moves backwards"
            }
            _ => "label table error",
        }
    }
}
