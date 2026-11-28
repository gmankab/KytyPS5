//! Deferred destruction keyed by the timeline (request 7).
//!
//! Every wrapper object (buffers, images, views, samplers, layouts, pipelines, descriptor pools,
//! query pools, swapchains) hands its raw handles here on drop instead of destroying them. An
//! object is destroyed only after
//! 1. every command list that was begun before the drop has been submitted or abandoned (a list
//!    begun later cannot reference the object: recorder helpers take borrows of wrapper objects,
//!    so the object was alive when it was recorded), and
//! 2. the timeline has passed the last value submitted at that point.
//!
//! The cost is per command buffer (one short lock at begin and one at retire), never per
//! recorded command. Destruction runs when a batch is submitted, on
//! [`crate::Context::collect_garbage`], and at context teardown (after waiting for the device).

use std::collections::VecDeque;

use ash::vk;
use gpu_allocator::vulkan::Allocation;

use crate::context::DeviceShared;

/// A raw object waiting for destruction.
pub(crate) enum Garbage {
    Buffer(vk::Buffer, Option<Allocation>),
    Image(vk::Image, Option<Allocation>),
    ImageView(vk::ImageView),
    Sampler(vk::Sampler),
    Pipeline(vk::Pipeline),
    PipelineLayout(vk::PipelineLayout),
    DescriptorSetLayout(vk::DescriptorSetLayout),
    DescriptorPool(vk::DescriptorPool),
    ShaderModule(vk::ShaderModule),
    QueryPool(vk::QueryPool),
    Semaphore(vk::Semaphore),
    Swapchain(vk::SwapchainKHR),
    Surface(vk::SurfaceKHR),
    Memory(vk::DeviceMemory),
    PipelineCache(vk::PipelineCache),
}

impl Garbage {
    fn is_instance_level(&self) -> bool {
        matches!(self, Garbage::Surface(_))
    }

    /// Destroys the object.
    ///
    /// # Safety
    /// The GPU must be done with the object and nothing may use the handle afterwards.
    pub(crate) unsafe fn destroy(self, s: &DeviceShared) {
        let d = &s.device;
        // SAFETY: caller contract; every handle was created on `s.device` (or its instance for
        // surfaces) and is destroyed exactly once (it is moved into this call).
        unsafe {
            match self {
                Garbage::Buffer(b, a) => {
                    d.destroy_buffer(b, None);
                    if let Some(a) = a {
                        let _ = s.lock_allocator().free(a);
                    }
                }
                Garbage::Image(i, a) => {
                    d.destroy_image(i, None);
                    if let Some(a) = a {
                        let _ = s.lock_allocator().free(a);
                    }
                }
                Garbage::ImageView(v) => d.destroy_image_view(v, None),
                Garbage::Sampler(x) => d.destroy_sampler(x, None),
                Garbage::Pipeline(x) => d.destroy_pipeline(x, None),
                Garbage::PipelineLayout(x) => d.destroy_pipeline_layout(x, None),
                Garbage::DescriptorSetLayout(x) => d.destroy_descriptor_set_layout(x, None),
                Garbage::DescriptorPool(x) => d.destroy_descriptor_pool(x, None),
                Garbage::ShaderModule(x) => d.destroy_shader_module(x, None),
                Garbage::QueryPool(x) => d.destroy_query_pool(x, None),
                Garbage::Semaphore(x) => d.destroy_semaphore(x, None),
                Garbage::Memory(x) => d.free_memory(x, None),
                Garbage::PipelineCache(x) => d.destroy_pipeline_cache(x, None),
                Garbage::Swapchain(x) => {
                    if let Some(f) = &s.swapchain_fn {
                        f.destroy_swapchain(x, None);
                    }
                }
                Garbage::Surface(x) => {
                    if let Some(f) = &s.surface_fn {
                        f.destroy_surface(x, None);
                    }
                }
            }
        }
    }
}

/// A raw Vulkan object created outside the wrapper (with [`crate::Context::raw_device`]) that
/// is handed to the wrapper's lifetime model: [`crate::DeviceContext::adopt`] /
/// [`crate::DeviceContext::retire_raw`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RawObject {
    Buffer(vk::Buffer),
    Image(vk::Image),
    ImageView(vk::ImageView),
    Sampler(vk::Sampler),
    Pipeline(vk::Pipeline),
    PipelineLayout(vk::PipelineLayout),
    DescriptorSetLayout(vk::DescriptorSetLayout),
    DescriptorPool(vk::DescriptorPool),
    ShaderModule(vk::ShaderModule),
    QueryPool(vk::QueryPool),
    Semaphore(vk::Semaphore),
    DeviceMemory(vk::DeviceMemory),
    PipelineCache(vk::PipelineCache),
}

impl From<RawObject> for Garbage {
    fn from(o: RawObject) -> Self {
        match o {
            RawObject::Buffer(x) => Garbage::Buffer(x, None),
            RawObject::Image(x) => Garbage::Image(x, None),
            RawObject::ImageView(x) => Garbage::ImageView(x),
            RawObject::Sampler(x) => Garbage::Sampler(x),
            RawObject::Pipeline(x) => Garbage::Pipeline(x),
            RawObject::PipelineLayout(x) => Garbage::PipelineLayout(x),
            RawObject::DescriptorSetLayout(x) => Garbage::DescriptorSetLayout(x),
            RawObject::DescriptorPool(x) => Garbage::DescriptorPool(x),
            RawObject::ShaderModule(x) => Garbage::ShaderModule(x),
            RawObject::QueryPool(x) => Garbage::QueryPool(x),
            RawObject::Semaphore(x) => Garbage::Semaphore(x),
            RawObject::DeviceMemory(x) => Garbage::Memory(x),
            RawObject::PipelineCache(x) => Garbage::PipelineCache(x),
        }
    }
}

/// An adopted raw object: owned by the wrapper from now on and retired (deferred destruction)
/// when this value is dropped. Hold it in an `Arc` to share it.
pub struct Adopted {
    pub(crate) shared: std::sync::Arc<DeviceShared>,
    pub(crate) obj: RawObject,
}

impl Adopted {
    /// The raw object (valid while this value lives).
    #[must_use]
    pub fn object(&self) -> RawObject {
        self.obj
    }
}

impl Drop for Adopted {
    fn drop(&mut self) {
        self.shared.retire(self.obj.into());
    }
}

struct Entry {
    /// Lists with a sequence number below this may reference the object.
    drop_seq: u64,
    /// Timeline value after which it is free; known once all those lists are resolved.
    required: Option<u64>,
    item: Garbage,
}

/// Open command lists (by begin sequence number) and the destruction queue.
#[derive(Default)]
pub(crate) struct Lifetimes {
    next_seq: u64,
    base: u64,
    /// `open[i]`: list `base + i` is still recording or waiting for submission.
    open: VecDeque<bool>,
    queue: Vec<Entry>,
}

impl Lifetimes {
    fn min_open(&self) -> u64 {
        if self.open.is_empty() {
            self.next_seq
        } else {
            self.base
        }
    }

    pub(crate) fn begin(&mut self) -> u64 {
        let s = self.next_seq;
        if self.open.is_empty() {
            self.base = s;
        }
        self.next_seq += 1;
        self.open.push_back(true);
        s
    }

    pub(crate) fn resolve(&mut self, seq: u64) {
        let Some(i) = seq.checked_sub(self.base) else {
            return;
        };
        if let Some(slot) = self.open.get_mut(i as usize) {
            *slot = false;
        }
        while self.open.front() == Some(&false) {
            self.open.pop_front();
            self.base += 1;
        }
    }

    /// Queues `item`; returns it back when it can be destroyed at once (no list could have
    /// recorded it and nothing was ever submitted).
    pub(crate) fn push(&mut self, item: Garbage, submitted: u64) -> Option<Garbage> {
        let drop_seq = self.next_seq;
        let required = (self.min_open() >= drop_seq).then_some(submitted);
        if required == Some(0) {
            return Some(item);
        }
        self.queue.push(Entry {
            drop_seq,
            required,
            item,
        });
        None
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.queue.is_empty()
    }

    /// Removes the entries that are free at `completed`.
    pub(crate) fn take_ready(&mut self, submitted: u64, completed: u64) -> Vec<Garbage> {
        let min_open = self.min_open();
        let mut ready = Vec::new();
        let mut i = 0;
        while i < self.queue.len() {
            let e = &mut self.queue[i];
            if e.required.is_none() && min_open >= e.drop_seq {
                e.required = Some(submitted);
            }
            if e.required.is_some_and(|r| r <= completed) {
                ready.push(self.queue.swap_remove(i).item);
            } else {
                i += 1;
            }
        }
        ready
    }

    /// Everything, device-level objects first (teardown after the device is idle).
    pub(crate) fn take_all(&mut self) -> Vec<Garbage> {
        let mut all: Vec<Garbage> = self.queue.drain(..).map(|e| e.item).collect();
        all.sort_by_key(Garbage::is_instance_level);
        all
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.queue.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn g() -> Garbage {
        Garbage::Sampler(vk::Sampler::null())
    }

    #[test]
    fn immediate_when_nothing_submitted_or_open() {
        let mut l = Lifetimes::default();
        assert!(l.push(g(), 0).is_some());
    }

    #[test]
    fn waits_for_lists_begun_before_drop_and_for_the_timeline() {
        let mut l = Lifetimes::default();
        let a = l.begin();
        let b = l.begin();
        assert!(l.push(g(), 5).is_none());
        let c = l.begin(); // begun after the drop: irrelevant
        assert!(l.take_ready(5, 100).is_empty(), "lists a, b still open");
        l.resolve(b);
        assert!(l.take_ready(5, 100).is_empty(), "list a still open");
        l.resolve(a);
        // a and b were submitted up to value 7 meanwhile.
        assert!(l.take_ready(7, 6).is_empty(), "timeline not yet at 7");
        assert_eq!(l.take_ready(7, 7).len(), 1);
        assert_eq!(l.len(), 0);
        l.resolve(c);
        assert!(l.open.is_empty());
    }

    #[test]
    fn already_submitted_work_is_respected() {
        let mut l = Lifetimes::default();
        assert!(l.push(g(), 3).is_none());
        assert!(l.take_ready(3, 2).is_empty());
        assert_eq!(l.take_ready(4, 3).len(), 1);
    }

    #[test]
    fn out_of_order_resolution() {
        let mut l = Lifetimes::default();
        let s: Vec<u64> = (0..5).map(|_| l.begin()).collect();
        for &x in &[3, 1, 4, 0] {
            l.resolve(s[x]);
        }
        assert_eq!(l.min_open(), s[2]);
        l.resolve(s[2]);
        assert_eq!(l.min_open(), l.next_seq);
        l.resolve(999); // unknown sequence numbers are ignored
    }
}
