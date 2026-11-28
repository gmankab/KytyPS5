//! Per-thread command pools, primary and secondary recording with dynamic-rendering inheritance,
//! and the release-token return path.
//!
//! A [`CommandPool`] belongs to one thread at a time (it is `Send`, all recording takes `&mut`).
//! [`CommandPool::begin_primary`] / [`CommandPool::begin_secondary`] give a [`Recorder`];
//! `finish` turns it into a [`CommandList`], which may move to another thread (the submit thread).
//! Secondaries are moved into the primary that executes them. When the primary is submitted, every
//! list goes back to its pool tagged with the timeline value; the pool reuses it only after the
//! timeline reached that value.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use ash::vk;

use crate::context::{Context, DeviceShared};
use crate::error::{VkError, VkResultExt};
use crate::indirect;
use crate::queue::Timeline;

/// Command buffer level.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Level {
    Primary,
    Secondary,
}

impl Level {
    fn idx(self) -> usize {
        match self {
            Level::Primary => 0,
            Level::Secondary => 1,
        }
    }
}

struct RawPool {
    shared: Arc<DeviceShared>,
    raw: vk::CommandPool,
}

impl Drop for RawPool {
    fn drop(&mut self) {
        // SAFETY: dropped only when no command buffer of the pool is pending on the GPU (either
        // checked against the timeline or deferred until its last value) and no list refers to it.
        unsafe { self.shared.device.destroy_command_pool(self.raw, None) };
    }
}

pub(crate) struct PoolShared {
    shared: Arc<DeviceShared>,
    raw: Option<RawPool>,
    timeline: Arc<Timeline>,
    returns: Mutex<Vec<(vk::CommandBuffer, Level, u64)>>,
    last_submit: AtomicU64,
}

impl Drop for PoolShared {
    fn drop(&mut self) {
        let Some(raw) = self.raw.take() else { return };
        let last = self.last_submit.load(Ordering::Acquire);
        let done = self.timeline.completed().unwrap_or(0);
        if last > done {
            self.timeline.defer_until(last, raw);
        }
    }
}

/// A finished command buffer. Dropping it unsubmitted returns it to its pool at once.
pub struct CommandList {
    pool: Arc<PoolShared>,
    raw: vk::CommandBuffer,
    level: Level,
    children: Vec<CommandList>,
    retired: bool,
    commands: u32,
    seq: u64,
    pins: Vec<Pin>,
}

/// An object kept alive until the GPU finished the command list it was pinned to.
pub type Pin = std::sync::Arc<dyn std::any::Any + Send + Sync>;

impl CommandList {
    /// The raw handle.
    #[must_use]
    pub fn raw(&self) -> vk::CommandBuffer {
        self.raw
    }
    /// Primary or secondary.
    #[must_use]
    pub fn level(&self) -> Level {
        self.level
    }
    /// Number of wrapper commands recorded (for statistics).
    #[must_use]
    pub fn command_count(&self) -> u32 {
        self.commands
    }

    /// Returns this list and its children to their pools, reusable after `value`.
    pub(crate) fn retire(mut self, value: u64) {
        for c in std::mem::take(&mut self.children) {
            c.retire(value);
        }
        let pins = std::mem::take(&mut self.pins);
        if !pins.is_empty() && value > 0 {
            self.pool.timeline.defer_until(value, pins);
        }
        self.give_back(value);
    }

    fn give_back(&mut self, value: u64) {
        if self.retired {
            return;
        }
        self.retired = true;
        self.pool.last_submit.fetch_max(value, Ordering::AcqRel);
        {
            let mut g = match self.pool.returns.lock() {
                Ok(g) => g,
                Err(e) => e.into_inner(),
            };
            g.push((self.raw, self.level, value));
        }
        self.pool.shared.end_recording(self.seq);
    }
}

impl Drop for CommandList {
    fn drop(&mut self) {
        // Unsubmitted: children are dropped (returned) first by field drop order; give back now.
        self.give_back(0);
    }
}

/// Formats a secondary command buffer inherits from the rendering it executes in.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RenderingInheritance {
    pub color_formats: Vec<vk::Format>,
    pub depth_format: vk::Format,
    pub stencil_format: vk::Format,
    pub samples: vk::SampleCountFlags,
}

impl RenderingInheritance {
    /// One colour attachment, no depth, single-sampled.
    #[must_use]
    pub fn color(format: vk::Format) -> Self {
        Self {
            color_formats: vec![format],
            depth_format: vk::Format::UNDEFINED,
            stencil_format: vk::Format::UNDEFINED,
            samples: vk::SampleCountFlags::TYPE_1,
        }
    }
}

/// Pool statistics.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PoolStats {
    pub allocated: u64,
    pub begun: u64,
    pub reclaimed: u64,
}

/// A per-thread command pool.
pub struct CommandPool {
    inner: Arc<PoolShared>,
    shared: Arc<DeviceShared>,
    free: [Vec<vk::CommandBuffer>; 2],
    pending: Vec<(vk::CommandBuffer, Level, u64)>,
    completed_cache: u64,
    name: String,
    stats: PoolStats,
}

const ALLOC_CHUNK: u32 = 16;
/// Buffers in flight per pool before `begin` waits for the GPU.
const MAX_PENDING: usize = 1024;

impl CommandPool {
    /// Creates a pool on the context's queue family; buffers are recycled against its timeline.
    pub fn new(ctx: &Context, name: &str) -> Result<Self, VkError> {
        let shared = Arc::clone(&ctx.shared);
        let ci = vk::CommandPoolCreateInfo::default()
            .queue_family_index(shared.caps.queue_family)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        // SAFETY: valid device and queue family.
        let raw =
            unsafe { shared.device.create_command_pool(&ci, None) }.ctx("vkCreateCommandPool")?;
        shared.name(raw, name);
        let inner = Arc::new(PoolShared {
            shared: Arc::clone(&shared),
            raw: Some(RawPool {
                shared: Arc::clone(&shared),
                raw,
            }),
            timeline: Arc::clone(ctx.queue().timeline()),
            returns: Mutex::new(Vec::new()),
            last_submit: AtomicU64::new(0),
        });
        Ok(Self {
            inner,
            shared,
            free: [Vec::new(), Vec::new()],
            pending: Vec::new(),
            completed_cache: 0,
            name: name.to_string(),
            stats: PoolStats::default(),
        })
    }

    /// Statistics.
    #[must_use]
    pub fn stats(&self) -> PoolStats {
        self.stats
    }

    fn raw_pool(&self) -> vk::CommandPool {
        self.inner
            .raw
            .as_ref()
            .map_or(vk::CommandPool::null(), |r| r.raw)
    }

    /// Moves returned buffers whose timeline value is reached to the free lists.
    fn reclaim(&mut self) -> Result<(), VkError> {
        {
            let mut g = match self.inner.returns.lock() {
                Ok(g) => g,
                Err(e) => e.into_inner(),
            };
            self.pending.append(&mut g);
        }
        if self.pending.is_empty() {
            return Ok(());
        }
        let min = self.pending.iter().map(|p| p.2).min().unwrap_or(0);
        if min > self.completed_cache {
            self.completed_cache = self.inner.timeline.completed()?;
        }
        let done = self.completed_cache;
        let mut i = 0;
        while i < self.pending.len() {
            if self.pending[i].2 <= done {
                let (cb, level, _) = self.pending.swap_remove(i);
                self.free[level.idx()].push(cb);
                self.stats.reclaimed += 1;
            } else {
                i += 1;
            }
        }
        Ok(())
    }

    fn acquire(&mut self, level: Level) -> Result<vk::CommandBuffer, VkError> {
        if self.free[level.idx()].is_empty() {
            self.reclaim()?;
        }
        if let Some(cb) = self.free[level.idx()].pop() {
            return Ok(cb);
        }
        if self.pending.len() >= MAX_PENDING {
            // Backpressure instead of unbounded growth when recording outruns the GPU: block on
            // the timeline (an event wait, not a poll) until the oldest pending buffer is free.
            let oldest = self.pending.iter().map(|p| p.2).min().unwrap_or(0);
            self.completed_cache = self.inner.timeline.wait(oldest, None)?;
            self.reclaim()?;
            if let Some(cb) = self.free[level.idx()].pop() {
                return Ok(cb);
            }
        }
        let ai = vk::CommandBufferAllocateInfo::default()
            .command_pool(self.raw_pool())
            .level(match level {
                Level::Primary => vk::CommandBufferLevel::PRIMARY,
                Level::Secondary => vk::CommandBufferLevel::SECONDARY,
            })
            .command_buffer_count(ALLOC_CHUNK);
        // SAFETY: pool is owned by this thread (`&mut self`).
        let mut cbs = unsafe { self.shared.device.allocate_command_buffers(&ai) }
            .ctx("vkAllocateCommandBuffers")?;
        // Names are debug-only: skipped (no formatting) when debug markers are off.
        let named = self.shared.debug_device.is_some();
        for (i, cb) in cbs.iter().enumerate().filter(|_| named) {
            let lv = if level == Level::Primary { "p" } else { "s" };
            self.shared.name(
                *cb,
                &format!("{}.{lv}{}", self.name, self.stats.allocated + i as u64),
            );
        }
        self.stats.allocated += u64::from(ALLOC_CHUNK);
        let cb = cbs.pop().ok_or(VkError::Misuse("empty allocation"))?;
        self.free[level.idx()].extend(cbs);
        Ok(cb)
    }

    /// Begins a primary command buffer (one-time submit).
    pub fn begin_primary(&mut self) -> Result<Recorder<'_>, VkError> {
        let cb = self.acquire(Level::Primary)?;
        let bi = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        // SAFETY: cb is not pending (reclaimed against the timeline); begin implicitly resets it
        // (pool created with RESET_COMMAND_BUFFER).
        if let Err(e) = unsafe { self.shared.device.begin_command_buffer(cb, &bi) } {
            self.free[0].push(cb);
            return Err(crate::error::vk_err("vkBeginCommandBuffer", e));
        }
        self.stats.begun += 1;
        let seq = self.shared.begin_recording();
        Ok(Recorder {
            pool: self,
            raw: cb,
            level: Level::Primary,
            children: Vec::new(),
            pins: Vec::new(),
            finished: false,
            commands: 0,
            in_rendering: false,
            seq,
            index_capacity: None,
            graphics_bound: false,
            compute_bound: false,
        })
    }

    /// Begins a secondary command buffer that continues a dynamic-rendering instance with the
    /// given attachment formats.
    pub fn begin_secondary(
        &mut self,
        inheritance: &RenderingInheritance,
    ) -> Result<Recorder<'_>, VkError> {
        let cb = self.acquire(Level::Secondary)?;
        let mut rend = vk::CommandBufferInheritanceRenderingInfo::default()
            .color_attachment_formats(&inheritance.color_formats)
            .depth_attachment_format(inheritance.depth_format)
            .stencil_attachment_format(inheritance.stencil_format)
            .rasterization_samples(inheritance.samples);
        let inh = vk::CommandBufferInheritanceInfo::default().push_next(&mut rend);
        let bi = vk::CommandBufferBeginInfo::default()
            .flags(
                vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT
                    | vk::CommandBufferUsageFlags::RENDER_PASS_CONTINUE,
            )
            .inheritance_info(&inh);
        // SAFETY: as in begin_primary; inheritance structs are locals alive for the call.
        if let Err(e) = unsafe { self.shared.device.begin_command_buffer(cb, &bi) } {
            self.free[1].push(cb);
            return Err(crate::error::vk_err("vkBeginCommandBuffer", e));
        }
        self.stats.begun += 1;
        let seq = self.shared.begin_recording();
        Ok(Recorder {
            pool: self,
            raw: cb,
            level: Level::Secondary,
            children: Vec::new(),
            pins: Vec::new(),
            finished: false,
            commands: 0,
            in_rendering: true,
            seq,
            index_capacity: None,
            graphics_bound: false,
            compute_bound: false,
        })
    }
}

/// How a colour attachment is loaded.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum LoadOp {
    Load,
    Clear([f32; 4]),
    DontCare,
}

/// One colour attachment of a rendering instance.
#[derive(Debug, Clone, Copy)]
pub struct ColorAttachment {
    pub view: vk::ImageView,
    pub load: LoadOp,
    pub store: bool,
}

/// A memory dependency (synchronization2 flags).
#[derive(Debug, Clone, Copy)]
pub struct MemoryDependency {
    pub src_stage: vk::PipelineStageFlags2,
    pub src_access: vk::AccessFlags2,
    pub dst_stage: vk::PipelineStageFlags2,
    pub dst_access: vk::AccessFlags2,
}

/// An image layout transition (colour aspect, all mips and layers).
#[derive(Debug, Clone, Copy)]
pub struct ImageTransition {
    pub image: vk::Image,
    pub old: vk::ImageLayout,
    pub new: vk::ImageLayout,
    pub dep: MemoryDependency,
}

/// Records into one command buffer. Finish with [`Recorder::finish`].
pub struct Recorder<'a> {
    pool: &'a mut CommandPool,
    pub(crate) raw: vk::CommandBuffer,
    pub(crate) level: Level,
    children: Vec<CommandList>,
    pins: Vec<Pin>,
    finished: bool,
    pub(crate) commands: u32,
    pub(crate) in_rendering: bool,
    seq: u64,
    /// Indices addressable from the bound index buffer offset (`None` = none bound).
    pub(crate) index_capacity: Option<u64>,
    /// A graphics / compute pipeline was bound in this command buffer (RADV dereferences the
    /// bound pipeline when a draw or dispatch is recorded: without one it crashes at record
    /// time, lavapipe does not).
    pub(crate) graphics_bound: bool,
    pub(crate) compute_bound: bool,
}

impl Recorder<'_> {
    #[inline]
    pub(crate) fn outside_rendering(&self, what: &'static str) -> Result<(), VkError> {
        if self.in_rendering {
            Err(VkError::Misuse(what))
        } else {
            Ok(())
        }
    }

    #[inline]
    pub(crate) fn inside_rendering(&self, what: &'static str) -> Result<(), VkError> {
        if self.in_rendering {
            Ok(())
        } else {
            Err(VkError::Misuse(what))
        }
    }

    /// O(1) precondition of every draw: inside rendering, graphics pipeline bound.
    #[inline]
    pub(crate) fn ready_draw(&self) -> Result<(), VkError> {
        if self.in_rendering && self.graphics_bound {
            Ok(())
        } else {
            Err(VkError::Misuse(
                "draw needs a rendering instance and a bound graphics pipeline",
            ))
        }
    }

    /// O(1) precondition of every dispatch: outside rendering, compute pipeline bound.
    #[inline]
    pub(crate) fn ready_dispatch(&self) -> Result<(), VkError> {
        if !self.in_rendering && self.compute_bound {
            Ok(())
        } else {
            Err(VkError::Misuse(
                "dispatch needs a bound compute pipeline outside rendering",
            ))
        }
    }

    #[inline]
    pub(crate) fn d(&self) -> &ash::Device {
        &self.pool.shared.device
    }
    #[inline]
    pub(crate) fn caps(&self) -> &crate::caps::Capabilities {
        &self.pool.shared.caps
    }
    #[inline]
    pub(crate) fn shared(&self) -> &DeviceShared {
        &self.pool.shared
    }

    /// Keeps `obj` alive until the GPU has finished this command list (dropped at once if the
    /// list is never submitted). Wrapper objects need no pin (their destruction is deferred
    /// automatically); pin objects with their own `Drop` that the recorded commands depend on.
    /// Per command buffer bookkeeping: pin once per object and list, not per command.
    pub fn pin(&mut self, obj: Pin) {
        self.pins.push(obj);
    }

    /// Whether the recorder is inside a dynamic-rendering instance (always for secondaries).
    #[must_use]
    pub fn in_rendering(&self) -> bool {
        self.in_rendering
    }

    /// Primary or secondary.
    #[must_use]
    pub fn level(&self) -> Level {
        self.level
    }

    /// The raw command buffer, for calls the wrapper does not cover.
    #[must_use]
    pub fn raw(&self) -> vk::CommandBuffer {
        self.raw
    }

    /// Ends recording.
    pub fn finish(mut self) -> Result<CommandList, VkError> {
        // SAFETY: cb is in the recording state, owned by this recorder.
        unsafe { self.d().end_command_buffer(self.raw) }.ctx("vkEndCommandBuffer")?;
        self.finished = true;
        Ok(CommandList {
            pool: Arc::clone(&self.pool.inner),
            raw: self.raw,
            level: self.level,
            children: std::mem::take(&mut self.children),
            retired: false,
            commands: self.commands,
            seq: self.seq,
            pins: std::mem::take(&mut self.pins),
        })
    }

    /// Begins dynamic rendering. With `secondary_contents`, the body must be
    /// [`Recorder::execute`] calls only.
    pub fn begin_rendering(
        &mut self,
        colors: &[ColorAttachment],
        extent: vk::Extent2D,
        secondary_contents: bool,
    ) {
        let atts: Vec<vk::RenderingAttachmentInfo<'_>> = colors
            .iter()
            .map(|c| {
                let (load, clear) = match c.load {
                    LoadOp::Load => (vk::AttachmentLoadOp::LOAD, [0.0; 4]),
                    LoadOp::Clear(v) => (vk::AttachmentLoadOp::CLEAR, v),
                    LoadOp::DontCare => (vk::AttachmentLoadOp::DONT_CARE, [0.0; 4]),
                };
                vk::RenderingAttachmentInfo::default()
                    .image_view(c.view)
                    .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                    .load_op(load)
                    .store_op(if c.store {
                        vk::AttachmentStoreOp::STORE
                    } else {
                        vk::AttachmentStoreOp::DONT_CARE
                    })
                    .clear_value(vk::ClearValue {
                        color: vk::ClearColorValue { float32: clear },
                    })
            })
            .collect();
        let flags = if secondary_contents {
            vk::RenderingFlags::CONTENTS_SECONDARY_COMMAND_BUFFERS
        } else {
            vk::RenderingFlags::empty()
        };
        let info = vk::RenderingInfo::default()
            .render_area(vk::Rect2D {
                offset: vk::Offset2D::default(),
                extent,
            })
            .layer_count(1)
            .color_attachments(&atts)
            .flags(flags);
        // SAFETY: recording state; attachment views are caller-provided handles of this device.
        unsafe { self.d().cmd_begin_rendering(self.raw, &info) };
        self.commands += 1;
        self.in_rendering = true;
    }

    /// Ends dynamic rendering.
    pub fn end_rendering(&mut self) {
        if !self.in_rendering || self.level == Level::Secondary {
            return;
        }
        // SAFETY: recording state, inside a rendering instance begun by this recorder.
        unsafe { self.d().cmd_end_rendering(self.raw) };
        self.commands += 1;
        self.in_rendering = false;
    }

    /// Executes secondary lists (moved into this list; returned to their pools with it).
    pub fn execute(&mut self, mut lists: Vec<CommandList>) -> Result<(), VkError> {
        self.execute_from(&mut lists)
    }

    /// Executes secondary lists drained from `lists` (the caller's vector keeps its capacity
    /// for reuse); handles are passed in stack chunks, no allocation per call.
    pub fn execute_from(&mut self, lists: &mut Vec<CommandList>) -> Result<(), VkError> {
        if self.level != Level::Primary || lists.iter().any(|l| l.level != Level::Secondary) {
            return Err(VkError::Misuse(
                "execute needs a primary recorder and secondary lists",
            ));
        }
        const CHUNK: usize = 32;
        for part in lists.chunks(CHUNK) {
            let mut raws = [vk::CommandBuffer::null(); CHUNK];
            for (r, l) in raws.iter_mut().zip(part) {
                *r = l.raw;
            }
            // SAFETY: finished secondaries recorded with RENDER_PASS_CONTINUE and matching
            // inheritance; they stay alive (moved into self.children below) until retired.
            unsafe { self.d().cmd_execute_commands(self.raw, &raws[..part.len()]) };
        }
        self.commands += 1;
        self.children.append(lists);
        Ok(())
    }

    /// Sets viewport and scissor to the full extent (dynamic state of wrapper pipelines).
    #[inline]
    pub fn set_viewport_scissor(&mut self, extent: vk::Extent2D) {
        let vp = [vk::Viewport {
            x: 0.0,
            y: 0.0,
            width: extent.width as f32,
            height: extent.height as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        }];
        let sc = [vk::Rect2D {
            offset: vk::Offset2D::default(),
            extent,
        }];
        // SAFETY: recording state; arrays are locals.
        unsafe {
            self.d().cmd_set_viewport(self.raw, 0, &vp);
            self.d().cmd_set_scissor(self.raw, 0, &sc);
        }
        self.commands += 2;
    }

    /// Binds a graphics pipeline.
    #[inline]
    pub fn bind_graphics(&mut self, p: &crate::pipeline::GraphicsPipeline) {
        // SAFETY: pipeline of this device; the caller keeps it alive until the list completes.
        unsafe {
            self.d()
                .cmd_bind_pipeline(self.raw, vk::PipelineBindPoint::GRAPHICS, p.raw())
        };
        self.graphics_bound = true;
        self.commands += 1;
    }

    /// Binds a compute pipeline.
    #[inline]
    pub fn bind_compute(&mut self, p: &crate::pipeline::ComputePipeline) {
        // SAFETY: as bind_graphics.
        unsafe {
            self.d()
                .cmd_bind_pipeline(self.raw, vk::PipelineBindPoint::COMPUTE, p.raw())
        };
        self.compute_bound = true;
        self.commands += 1;
    }

    /// Pushes constants for the layout. Checked against the layout's push range.
    #[inline]
    pub fn push_constants(
        &mut self,
        layout: &crate::pipeline::Layout,
        offset: u32,
        bytes: &[u8],
    ) -> Result<(), VkError> {
        let len =
            u32::try_from(bytes.len()).map_err(|_| VkError::Misuse("push constants too large"))?;
        if !layout.push_ok(layout.push_stages, offset, len) {
            return Err(VkError::OutOfBounds {
                what: "push constant range",
                offset: u64::from(offset),
                len: u64::from(len),
                size: u64::from(layout.push_size),
            });
        }
        // SAFETY: range and stages checked against the layout's push ranges.
        unsafe {
            self.d()
                .cmd_push_constants(self.raw, layout.raw, layout.push_stages, offset, bytes)
        };
        self.commands += 1;
        Ok(())
    }

    /// A direct draw (inside rendering, with a graphics pipeline bound).
    #[inline]
    pub fn draw(
        &mut self,
        vertex_count: u32,
        instance_count: u32,
        first_vertex: u32,
        first_instance: u32,
    ) -> Result<(), VkError> {
        self.ready_draw()?;
        // SAFETY: recording state inside rendering with a pipeline bound; plain values.
        unsafe {
            self.d().cmd_draw(
                self.raw,
                vertex_count,
                instance_count,
                first_vertex,
                first_instance,
            )
        };
        self.commands += 1;
        Ok(())
    }

    /// An indirect draw. The call itself (offset, stride, count against the buffer and the device
    /// limit) is checked on the CPU; the record contents are the producer's responsibility (check
    /// them with [`crate::indirect`] when CPU-written, clamp them in the producing shader when
    /// GPU-written).
    #[inline]
    pub fn draw_indirect(
        &mut self,
        buf: &crate::memory::Buffer,
        offset: u64,
        count: u32,
        stride: u32,
    ) -> Result<(), VkError> {
        self.ready_draw()?;
        let max = if self.caps().enabled.multi_draw_indirect {
            self.caps().limits.max_draw_indirect_count
        } else {
            1
        };
        indirect::check_indirect_call(
            buf.size(),
            offset,
            count,
            stride,
            indirect::DRAW_RECORD_SIZE,
            max,
        )?;
        // SAFETY: range validated against the buffer; buffer kept alive by the caller.
        unsafe {
            self.d()
                .cmd_draw_indirect(self.raw, buf.raw(), offset, count, stride)
        };
        self.commands += 1;
        Ok(())
    }

    /// A compute dispatch, checked against the device's work-group count limits.
    #[inline]
    pub fn dispatch(&mut self, x: u32, y: u32, z: u32) -> Result<(), VkError> {
        self.ready_dispatch()?;
        let m = self.caps().limits.max_compute_work_group_count;
        if x > m[0] || y > m[1] || z > m[2] {
            indirect::validate_dispatch(
                &indirect::DispatchIndirect { x, y, z },
                &indirect::IndirectLimits::from_caps(self.caps()),
            )?;
        }
        // SAFETY: recording state; counts within limits.
        unsafe { self.d().cmd_dispatch(self.raw, x, y, z) };
        self.commands += 1;
        Ok(())
    }

    /// A global memory barrier.
    pub fn memory_barrier(&mut self, dep: MemoryDependency) {
        let mb = [vk::MemoryBarrier2::default()
            .src_stage_mask(dep.src_stage)
            .src_access_mask(dep.src_access)
            .dst_stage_mask(dep.dst_stage)
            .dst_access_mask(dep.dst_access)];
        let di = vk::DependencyInfo::default().memory_barriers(&mb);
        // SAFETY: recording state; locals.
        unsafe { self.d().cmd_pipeline_barrier2(self.raw, &di) };
        self.commands += 1;
    }

    /// Image layout transitions, in one barrier call.
    pub fn transition_images(&mut self, ts: &[ImageTransition]) {
        let ib: Vec<vk::ImageMemoryBarrier2<'_>> = ts
            .iter()
            .map(|t| {
                vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(t.dep.src_stage)
                    .src_access_mask(t.dep.src_access)
                    .dst_stage_mask(t.dep.dst_stage)
                    .dst_access_mask(t.dep.dst_access)
                    .old_layout(t.old)
                    .new_layout(t.new)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .image(t.image)
                    .subresource_range(vk::ImageSubresourceRange {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        base_mip_level: 0,
                        level_count: vk::REMAINING_MIP_LEVELS,
                        base_array_layer: 0,
                        layer_count: vk::REMAINING_ARRAY_LAYERS,
                    })
            })
            .collect();
        let di = vk::DependencyInfo::default().image_memory_barriers(&ib);
        // SAFETY: recording state; images are caller-provided handles of this device.
        unsafe { self.d().cmd_pipeline_barrier2(self.raw, &di) };
        self.commands += 1;
    }

    /// Copies a whole colour target (in `TRANSFER_SRC_OPTIMAL`) into a buffer, tightly packed.
    pub fn copy_target_to_buffer(
        &mut self,
        target: &crate::image::OffscreenTarget,
        buf: &crate::memory::Buffer,
    ) -> Result<(), VkError> {
        self.outside_rendering("copy inside rendering")?;
        let need = target.byte_size();
        if need > buf.size() {
            return Err(VkError::OutOfBounds {
                what: "readback buffer",
                offset: 0,
                len: need,
                size: buf.size(),
            });
        }
        let region = [vk::BufferImageCopy::default()
            .image_subresource(vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            })
            .image_extent(vk::Extent3D {
                width: target.extent().width,
                height: target.extent().height,
                depth: 1,
            })];
        // SAFETY: sizes checked; image layout is the caller's contract (documented).
        unsafe {
            self.d().cmd_copy_image_to_buffer(
                self.raw,
                target.image(),
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                buf.raw(),
                &region,
            );
        }
        self.commands += 1;
        Ok(())
    }

    /// Fills a buffer range with a 32-bit value (outside rendering).
    pub fn fill_buffer(
        &mut self,
        buf: &crate::memory::Buffer,
        offset: u64,
        size: u64,
        value: u32,
    ) -> Result<(), VkError> {
        self.outside_rendering("fill inside rendering")?;
        indirect::check_buffer_range("fill", offset, size, buf.size())?;
        if offset % 4 != 0 || size % 4 != 0 {
            return Err(VkError::Misuse(
                "fill offset and size must be multiples of 4",
            ));
        }
        // SAFETY: range checked.
        unsafe {
            self.d()
                .cmd_fill_buffer(self.raw, buf.raw(), offset, size, value)
        };
        self.commands += 1;
        Ok(())
    }

    /// Writes up to 65536 bytes inline into a buffer (outside rendering).
    pub fn update_buffer(
        &mut self,
        buf: &crate::memory::Buffer,
        offset: u64,
        data: &[u8],
    ) -> Result<(), VkError> {
        self.outside_rendering("update inside rendering")?;
        indirect::check_buffer_range("update", offset, data.len() as u64, buf.size())?;
        if offset % 4 != 0 || data.len() % 4 != 0 || data.len() > 65536 || data.is_empty() {
            return Err(VkError::Misuse(
                "update_buffer: 4-byte aligned, 4..=65536 bytes",
            ));
        }
        // SAFETY: range checked.
        unsafe {
            self.d()
                .cmd_update_buffer(self.raw, buf.raw(), offset, data)
        };
        self.commands += 1;
        Ok(())
    }

    /// Copies `size` bytes between buffers (outside rendering), range-checked on both sides.
    pub fn copy_buffer(
        &mut self,
        src: &crate::memory::Buffer,
        src_offset: u64,
        dst: &crate::memory::Buffer,
        dst_offset: u64,
        size: u64,
    ) -> Result<(), VkError> {
        self.outside_rendering("copy inside rendering")?;
        indirect::check_buffer_range("copy source", src_offset, size, src.size())?;
        indirect::check_buffer_range("copy destination", dst_offset, size, dst.size())?;
        if size == 0 {
            return Ok(());
        }
        let region = [vk::BufferCopy {
            src_offset,
            dst_offset,
            size,
        }];
        // SAFETY: ranges checked against both buffers.
        unsafe {
            self.d()
                .cmd_copy_buffer(self.raw, src.raw(), dst.raw(), &region)
        };
        self.commands += 1;
        Ok(())
    }

    /// Writes a GPU timestamp into slot `index` of `pool`.
    pub fn write_timestamp(
        &mut self,
        pool: &crate::query::TimestampPool,
        index: u32,
        stage: vk::PipelineStageFlags2,
    ) -> Result<(), VkError> {
        if index >= pool.capacity() {
            return Err(VkError::OutOfBounds {
                what: "timestamp pool",
                offset: u64::from(index),
                len: 1,
                size: u64::from(pool.capacity()),
            });
        }
        // SAFETY: index checked; pool of this device.
        unsafe {
            self.d()
                .cmd_write_timestamp2(self.raw, stage, pool.raw(), index)
        };
        self.commands += 1;
        Ok(())
    }

    /// Opens a debug-utils label region (no-op without debug utils).
    pub fn begin_label(&mut self, name: &str, color: [f32; 4]) {
        let Some(du) = &self.pool.shared.debug_device else {
            return;
        };
        let Ok(c) = std::ffi::CString::new(name) else {
            return;
        };
        let l = vk::DebugUtilsLabelEXT::default()
            .label_name(&c)
            .color(color);
        // SAFETY: recording state; label string alive for the call.
        unsafe { du.cmd_begin_debug_utils_label(self.raw, &l) };
    }

    /// Closes the innermost label region.
    pub fn end_label(&mut self) {
        let Some(du) = &self.pool.shared.debug_device else {
            return;
        };
        // SAFETY: recording state.
        unsafe { du.cmd_end_debug_utils_label(self.raw) };
    }

    /// Inserts a single debug-utils label.
    pub fn insert_label(&mut self, name: &str) {
        let Some(du) = &self.pool.shared.debug_device else {
            return;
        };
        let Ok(c) = std::ffi::CString::new(name) else {
            return;
        };
        let l = vk::DebugUtilsLabelEXT::default().label_name(&c);
        // SAFETY: recording state.
        unsafe { du.cmd_insert_debug_utils_label(self.raw, &l) };
    }
}

impl Drop for Recorder<'_> {
    fn drop(&mut self) {
        if self.finished {
            return;
        }
        // Abandoned recording: end it and put the buffer back (begin resets it next time).
        // SAFETY: cb is in the recording state and owned by this recorder.
        let _ = unsafe { self.pool.shared.device.end_command_buffer(self.raw) };
        let idx = self.level.idx();
        self.pool.free[idx].push(self.raw);
        self.pool.shared.end_recording(self.seq);
    }
}
