//! Recording one plan node (or one chunk of a large pass) into a command buffer.
//!
//! Runs on a record worker with that worker's command pool. Per op the cost is: one match, a
//! few index compares for state deduplication, the Vulkan calls whose state actually changed,
//! and the range checks of [`crate::check`]. No heap allocation, no lock, no hash lookup: tables
//! are indexed, descriptor writes are built in fixed stack arrays, pipeline slots are resolved
//! once per frame ([`crate::pipelines::PipelineTable`]).
//!
//! Behavioural reference for how a resolved draw becomes Vulkan state: the reference renderer's
//! renderDraw.cpp (dynamic state 320-435, index/vertex binding 1209-1244, draw emission
//! 1268-1300 and 1740-1780, bind/push order 1624-1660) and descriptors.cpp (`CommitBindings`).

use ash::vk;
use psvi_ir::plan::input::PlanInput;
use psvi_ir::plan::input::{Layout, ResourceId, Usage, aspect};
use psvi_ir::plan::output::{
    AttachmentPlan, BarrierSet, LoadOp, NodeKind, PassInfo, Plan, StoreOp,
};
#[cfg(feature = "gputime")]
use psvi_ir::plan::{input::OpKind, output::Node};
use psvi_vk::indirect::IndirectLimits;
use psvi_vk::{
    Breadcrumbs, CommandList, CommandPool, RenderingInheritance, TimestampPool, VkError,
};

use crate::check::{self, HostBuffers, Reject};
use crate::input::{
    ClearValue, CopyRegion, DescKind, Dispatch, DispatchArgs, Draw, DrawArgs, DrawState,
    ImageUseLayout, RecOp, RecordInput, Span,
};
use crate::pipelines::{BoundPipeline, PipelineSource, PipelineTable, Slot};
use crate::resources::ResourceTable;
use crate::vkmap::{self, LayoutCaps};
use crate::vkx::Cmd;

/// Cap on mesh work groups per draw (`maxMeshWorkGroupTotalCount` of RADV, 2^22).
pub const MAX_MESH_GROUPS: u64 = 1 << 22;

/// Largest number of set-0 descriptors pushed per op (scratch array size).
pub const MAX_DESCS: usize = 256;

/// Per-op counters of one command buffer (merged per frame).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OpStats {
    pub draws: u32,
    pub dispatches: u32,
    pub copies: u32,
    pub clears: u32,
    pub rejected: [u32; Reject::COUNT],
    pub pipeline_binds: u32,
    pub heap_binds: u32,
    pub descriptor_pushes: u32,
    pub descriptor_pushes_deduped: u32,
    pub push_constants: u32,
    pub state_groups: u32,
    pub state_deduped: u32,
    pub vk_calls: u32,
    /// Indirect calls whose records were read and validated on the CPU.
    pub indirect_host_validated: u32,
    /// Indirect calls reading guard slots (GPU-written records clamped by the indirect guard).
    pub indirect_gpu_written: u32,
    pub barriers: u32,
    /// Sampled descriptors that name the current pass's attachment layout (feedback / general)
    /// instead of the lowered one (`attached_layout`).
    pub sampled_layout_from_pass: u32,
}

impl OpStats {
    pub fn add(&mut self, o: &OpStats) {
        self.draws += o.draws;
        self.dispatches += o.dispatches;
        self.copies += o.copies;
        self.clears += o.clears;
        for i in 0..Reject::COUNT {
            self.rejected[i] += o.rejected[i];
        }
        self.pipeline_binds += o.pipeline_binds;
        self.heap_binds += o.heap_binds;
        self.descriptor_pushes += o.descriptor_pushes;
        self.descriptor_pushes_deduped += o.descriptor_pushes_deduped;
        self.push_constants += o.push_constants;
        self.state_groups += o.state_groups;
        self.state_deduped += o.state_deduped;
        self.vk_calls += o.vk_calls;
        self.indirect_host_validated += o.indirect_host_validated;
        self.indirect_gpu_written += o.indirect_gpu_written;
        self.barriers += o.barriers;
        self.sampled_layout_from_pass += o.sampled_layout_from_pass;
    }
    pub fn rejected_total(&self) -> u32 {
        self.rejected.iter().sum()
    }
    #[inline]
    fn reject(&mut self, r: Reject) {
        self.rejected[r as usize] += 1;
    }
}

/// Everything a worker reads while recording a frame (shared, read-only).
pub struct FrameRefs<'a> {
    pub plan_input: &'a PlanInput,
    pub plan: &'a Plan,
    pub input: &'a RecordInput,
    pub res: &'a ResourceTable,
    pub pipelines: &'a PipelineTable,
    pub source: &'a dyn PipelineSource,
    pub host: Option<&'a dyn HostBuffers>,
    /// Buffer ranges some op of the frame writes (indirect records there are GPU-written).
    pub gpu_writes: &'a check::GpuWrites,
    pub limits: IndirectLimits,
    pub caps: LayoutCaps,
    pub storage_align: u64,
    /// Device has `VK_EXT_robustness2` `nullDescriptor` (accepts [`DescKind::NullBuffer`]).
    pub null_descriptor: bool,
    pub draw_indirect_count: bool,
    /// Render area of a pass without attachments (draws that only write storage images or
    /// buffers): the device's `maxFramebufferWidth/Height`; each draw's viewports and scissors
    /// bound what it rasterises.
    pub no_attachment_extent: vk::Extent2D,
    /// Per-node GPU timestamps: slots `2n` and `2n + 1` of this pool.
    pub timer: Option<&'a TimestampPool>,
    pub breadcrumbs: Option<&'a Breadcrumbs>,
    pub device: &'a ash::Device,
    pub push: Option<&'a ash::khr::push_descriptor::Device>,
    pub mesh: Option<&'a ash::ext::mesh_shader::Device>,
    /// Pools for set-0 descriptor sets of non-push pipelines.
    pub sets: &'a crate::sets::SetPools<'a>,
}

/// The bind state of one command buffer, for deduplication.
struct Bound {
    pipeline: vk::Pipeline,
    layout: vk::PipelineLayout,
    bind_point: vk::PipelineBindPoint,
    heap_layout: vk::PipelineLayout,
    state: u32,
    st: DrawState,
    have_st: bool,
    descs: Span,
    descs_layout: vk::PipelineLayout,
    push: [u32; 32],
    push_valid: u32,
    vb: Span,
    vb_set: bool,
    index: Option<(vk::Buffer, u64, vk::IndexType)>,
}

impl Bound {
    fn new() -> Self {
        Bound {
            pipeline: vk::Pipeline::null(),
            layout: vk::PipelineLayout::null(),
            bind_point: vk::PipelineBindPoint::GRAPHICS,
            heap_layout: vk::PipelineLayout::null(),
            state: u32::MAX,
            st: DrawState::default(),
            have_st: false,
            descs: Span {
                start: u32::MAX,
                len: 0,
            },
            descs_layout: vk::PipelineLayout::null(),
            push: [0; 32],
            push_valid: 0,
            vb: Span {
                start: u32::MAX,
                len: 0,
            },
            vb_set: false,
            index: None,
        }
    }
}

/// Records ops of one command buffer.
pub(crate) struct OpRecorder<'f, 'a> {
    f: &'f FrameRefs<'a>,
    cmd: Cmd<'a>,
    b: Bound,
    pub stats: OpStats,
    /// Pass being recorded (attachment info for in-pass clears), with its render area.
    pass: Option<(&'f PassInfo, vk::Extent2D)>,
}

impl<'f, 'a> OpRecorder<'f, 'a> {
    /// # Safety
    /// `cb` is a command buffer in the recording state owned by this thread (see vkx.rs).
    pub(crate) unsafe fn new(f: &'f FrameRefs<'a>, cb: vk::CommandBuffer) -> Self {
        // SAFETY: forwarded contract.
        let cmd = unsafe { Cmd::new(f.device, f.push, f.mesh, cb) };
        OpRecorder {
            f,
            cmd,
            b: Bound::new(),
            stats: OpStats::default(),
            pass: None,
        }
    }

    pub(crate) fn finish_stats(&mut self) -> OpStats {
        self.stats.vk_calls += self.cmd.calls;
        self.cmd.calls = 0;
        self.stats
    }

    // ------------------------------------------------------------------ barriers

    pub(crate) fn barrier(&mut self, set: &BarrierSet) {
        if set.is_empty() {
            return;
        }
        let mem = set.global.map(|g| vkmap::memory_barrier(&g));
        let mut imgs: [vk::ImageMemoryBarrier2<'static>; 32] =
            [vk::ImageMemoryBarrier2::default(); 32];
        let mut n = 0;
        let mem_slice: &[vk::MemoryBarrier2<'_>] = match &mem {
            Some(m) => std::slice::from_ref(m),
            None => &[],
        };
        for ib in self.f.plan.images(set) {
            let Some(img) = self.f.res.image(ib.res) else {
                self.stats.reject(Reject::MissingResource);
                continue;
            };
            let b = vkmap::image_barrier(ib, img.raw, img.aspects, self.f.caps);
            // Depth and stencil planes are separate in the plan but transition together here
            // (combined layouts): merge the second plane's barrier into the first.
            if let Some(prev) = imgs[..n].iter_mut().find(|p| {
                p.image == b.image
                    && p.old_layout == b.old_layout
                    && p.new_layout == b.new_layout
                    && same_range(&p.subresource_range, &b.subresource_range)
            }) {
                prev.src_stage_mask |= b.src_stage_mask;
                prev.src_access_mask |= b.src_access_mask;
                prev.dst_stage_mask |= b.dst_stage_mask;
                prev.dst_access_mask |= b.dst_access_mask;
                continue;
            }
            imgs[n] = b;
            n += 1;
            if n == imgs.len() {
                self.cmd.barrier(
                    if mem_slice.is_empty() { &[] } else { mem_slice },
                    &imgs[..n],
                );
                self.stats.barriers += 1;
                n = 0;
            }
        }
        if n > 0 || mem.is_some() {
            self.cmd.barrier(mem_slice, &imgs[..n]);
            self.stats.barriers += 1;
        }
    }

    // ------------------------------------------------------------------ passes

    /// Begins dynamic rendering for `pass`. `secondaries`: the body is executed secondaries.
    /// Returns the render area, or `None` when an attachment cannot be resolved (the pass is
    /// then not recorded).
    pub(crate) fn begin_pass(
        &mut self,
        pass: &'f PassInfo,
        secondaries: bool,
    ) -> Option<vk::Extent2D> {
        let (colors, ncol, depth, extent, layers) = attachments(self.f, pass)?;
        let mut info = vk::RenderingInfo::default()
            .render_area(vk::Rect2D {
                offset: vk::Offset2D::default(),
                extent,
            })
            .layer_count(layers)
            .color_attachments(&colors[..ncol]);
        if secondaries {
            info = info.flags(vk::RenderingFlags::CONTENTS_SECONDARY_COMMAND_BUFFERS);
        }
        if let Some((d, has_depth, has_stencil)) = depth.as_ref() {
            if *has_depth {
                info = info.depth_attachment(d);
            }
            if *has_stencil {
                info = info.stencil_attachment(d);
            }
        }
        self.cmd.begin_rendering(&info);
        self.pass = Some((pass, extent));
        self.b.descs = Bound::new().descs;
        Some(extent)
    }

    pub(crate) fn set_pass(&mut self, pass: &'f PassInfo, extent: vk::Extent2D) {
        self.pass = Some((pass, extent));
        self.b.descs = Bound::new().descs;
    }

    pub(crate) fn end_pass(&mut self) {
        self.cmd.end_rendering();
        self.pass = None;
        self.b.descs = Bound::new().descs;
    }

    /// The layout a sampled descriptor of `image` must name inside the current pass: an image
    /// attached whole (all mips and layers) in `FeedbackLoop` / `General` is in that layout for
    /// every subresource a view can reach; the planner gives such a sampled access the
    /// attachment's layout (psvi-plan planner.rs `fit_subs_to_pass`). `None`: not attached
    /// (whole) or the attachment is in a layout the lowered descriptor already names.
    fn attached_layout(&self, image: ResourceId) -> Option<Layout> {
        let (pass, _) = self.pass?;
        let img = self.f.res.image(image)?;
        pass.color
            .iter()
            .flatten()
            .chain(pass.depth.iter())
            .find(|a| {
                a.res == image
                    && matches!(a.layout, Layout::FeedbackLoop | Layout::General)
                    && a.range.mip_base == 0
                    && a.range.mip_count >= img.mips
                    && a.range.layer_base == 0
                    && a.range.layer_count >= img.layers
            })
            .map(|a| a.layout)
    }

    // ------------------------------------------------------------------ ops

    /// Records ops `[start, end)` of a pass node (draws and in-pass clears).
    pub(crate) fn pass_ops(&mut self, start: u32, end: u32, folded: &[u32]) {
        let ops = &self.f.input.ops;
        for i in start..end {
            match ops.get(i as usize) {
                Some(RecOp::Draw(d)) => self.draw(d),
                Some(RecOp::Clear(c)) => {
                    if !folded.contains(&i) {
                        self.attachment_clear(c);
                    }
                }
                Some(RecOp::Dispatch(_) | RecOp::Copy(_)) => self.stats.reject(Reject::WrongNode),
                _ => {}
            }
        }
    }

    /// Records ops `[start, end)` of a group node (dispatches, copies, transfer clears).
    pub(crate) fn group_ops(&mut self, start: u32, end: u32) {
        let ops = &self.f.input.ops;
        for i in start..end {
            match ops.get(i as usize) {
                Some(RecOp::Dispatch(d)) => self.dispatch(d),
                Some(RecOp::Copy(c)) => self.copy(i, c),
                Some(RecOp::Clear(c)) => self.transfer_clear(i, c),
                Some(RecOp::Draw(_)) => self.stats.reject(Reject::WrongNode),
                _ => {}
            }
        }
    }

    #[inline]
    fn slot(&mut self, slot: u32) -> Option<BoundPipeline> {
        match self.f.pipelines.get(slot, self.f.source) {
            Slot::Ready(p) => {
                if p.set0_push && !self.cmd.has_push_descriptors() {
                    self.stats.reject(Reject::Unsupported);
                    return None;
                }
                if p.uses_heap && self.f.res.image_heap.is_none() {
                    self.stats.reject(Reject::MissingResource);
                    return None;
                }
                Some(p)
            }
            Slot::Skip => {
                self.stats.reject(Reject::PipelineSkipped);
                None
            }
            Slot::SafeLane => {
                self.stats.reject(Reject::PipelineSafeLane);
                None
            }
        }
    }

    #[inline]
    fn bind(&mut self, p: &BoundPipeline) {
        if p.raw != self.b.pipeline {
            self.cmd.bind_pipeline(p.bind_point, p.raw);
            self.stats.pipeline_binds += 1;
            self.b.pipeline = p.raw;
            self.b.bind_point = p.bind_point;
        }
        if p.layout != self.b.layout {
            // A different layout disturbs pushed set 0 and push constants (set-0 layouts differ
            // between pipelines, so later sets are disturbed too).
            self.b.layout = p.layout;
            self.b.push_valid = 0;
            self.b.descs_layout = vk::PipelineLayout::null();
            // Pushing set 0 with another layout disturbs set 1 too (validation: "set 1 out of
            // bounds" after a heap / non-heap / heap pipeline sequence with the same heap layout).
            self.b.heap_layout = vk::PipelineLayout::null();
        }
        if p.uses_heap && self.b.heap_layout != p.layout {
            if let Some(ds) = self.f.res.image_heap {
                self.cmd.bind_set(
                    p.bind_point,
                    p.layout,
                    psvi_pipeline::layout::IMAGE_HEAP_SET,
                    ds,
                );
                self.stats.heap_binds += 1;
                self.b.heap_layout = p.layout;
            }
        }
    }

    /// Validates and pushes set 0. False if a descriptor is invalid (op rejected).
    fn descriptors(&mut self, p: &BoundPipeline, span: Span) -> bool {
        let input = self.f.input;
        let Some(descs) = span.get(&input.descs) else {
            self.stats.reject(Reject::BadRange);
            return false;
        };
        if self.b.descs_layout == p.layout
            && (self.b.descs == span || span.get(&input.descs) == self.b.descs.get(&input.descs))
        {
            self.stats.descriptor_pushes_deduped += 1;
            return true;
        }
        if descs.len() > MAX_DESCS {
            self.stats.reject(Reject::Unsupported);
            return false;
        }
        let mut bi = [vk::DescriptorBufferInfo::default(); MAX_DESCS];
        let mut ii = [vk::DescriptorImageInfo::default(); MAX_DESCS];
        let mut kinds = [vk::DescriptorType::STORAGE_BUFFER; MAX_DESCS];
        let res = self.f.res;
        for (k, d) in descs.iter().enumerate() {
            match d.kind {
                DescKind::Buffer {
                    res: r,
                    offset,
                    range,
                } => {
                    let Some(b) = res.buffer(r) else {
                        self.stats.reject(Reject::MissingResource);
                        return false;
                    };
                    if range == 0
                        || !check::range_ok(offset, range, b.size)
                        || offset % self.f.storage_align != 0
                    {
                        self.stats.reject(Reject::BadRange);
                        return false;
                    }
                    bi[k] = vk::DescriptorBufferInfo {
                        buffer: b.raw,
                        offset,
                        range,
                    };
                }
                DescKind::NullBuffer => {
                    if !self.f.null_descriptor {
                        self.stats.reject(Reject::Unsupported);
                        return false;
                    }
                    bi[k] = vk::DescriptorBufferInfo {
                        buffer: vk::Buffer::null(),
                        offset: 0,
                        range: vk::WHOLE_SIZE,
                    };
                }
                DescKind::SampledImage { view, layout } => {
                    let Some(v) = res.view(view) else {
                        self.stats.reject(Reject::MissingResource);
                        return false;
                    };
                    let l = match layout {
                        ImageUseLayout::ShaderReadOnly => Layout::ShaderReadOnly,
                        ImageUseLayout::DepthReadOnly => Layout::DepthReadOnly,
                        ImageUseLayout::General => Layout::General,
                        ImageUseLayout::FeedbackLoop => Layout::FeedbackLoop,
                    };
                    let l = match self.attached_layout(v.image) {
                        Some(a) if a != l => {
                            self.stats.sampled_layout_from_pass += 1;
                            a
                        }
                        _ => l,
                    };
                    ii[k] = vk::DescriptorImageInfo {
                        sampler: vk::Sampler::null(),
                        image_view: v.raw,
                        image_layout: vkmap::layout(l, self.f.caps),
                    };
                    kinds[k] = vk::DescriptorType::SAMPLED_IMAGE;
                }
                DescKind::StorageImage { view } => {
                    let Some(v) = res.view(view) else {
                        self.stats.reject(Reject::MissingResource);
                        return false;
                    };
                    ii[k] = vk::DescriptorImageInfo {
                        sampler: vk::Sampler::null(),
                        image_view: v.raw,
                        image_layout: vk::ImageLayout::GENERAL,
                    };
                    kinds[k] = vk::DescriptorType::STORAGE_IMAGE;
                }
                DescKind::Sampler { sampler } => {
                    let Some(s) = res.sampler(sampler) else {
                        self.stats.reject(Reject::MissingResource);
                        return false;
                    };
                    ii[k] = vk::DescriptorImageInfo {
                        sampler: s,
                        image_view: vk::ImageView::null(),
                        image_layout: vk::ImageLayout::UNDEFINED,
                    };
                    kinds[k] = vk::DescriptorType::SAMPLER;
                }
            }
        }
        let mut writes = [vk::WriteDescriptorSet::default(); MAX_DESCS];
        for (k, d) in descs.iter().enumerate() {
            let mut w = vk::WriteDescriptorSet::default()
                .dst_binding(u32::from(d.binding))
                .dst_array_element(u32::from(d.element))
                .descriptor_type(kinds[k]);
            w = if kinds[k] == vk::DescriptorType::STORAGE_BUFFER {
                w.buffer_info(std::slice::from_ref(&bi[k]))
            } else {
                w.image_info(std::slice::from_ref(&ii[k]))
            };
            writes[k] = w;
        }
        if p.set0_push {
            self.cmd
                .push_descriptors(p.bind_point, p.layout, 0, &writes[..descs.len()]);
        } else {
            let Some(set) = self.f.sets.allocate(p.set0_layout) else {
                self.stats.reject(Reject::Unsupported);
                return false;
            };
            self.f.sets.update(set, &mut writes[..descs.len()]);
            self.cmd.bind_set(p.bind_point, p.layout, 0, set);
        }
        self.stats.descriptor_pushes += 1;
        self.b.descs = span;
        self.b.descs_layout = p.layout;
        true
    }

    fn push_data(&mut self, p: &BoundPipeline, span: Span, offset: u8) {
        let Some(words) = span.get(&self.f.input.push) else {
            return;
        };
        if words.is_empty() {
            return;
        }
        let off = offset as usize;
        let end = (off + words.len()).min(32);
        let mask = (((1u64 << end) - 1) & !((1u64 << off) - 1)) as u32;
        if self.b.push_valid & mask == mask && self.b.push[off..end] == words[..end - off] {
            return;
        }
        self.cmd.push_constants(
            p.layout,
            p.push_stages,
            (off * 4) as u32,
            &words[..end - off],
        );
        self.b.push[off..end].copy_from_slice(&words[..end - off]);
        self.b.push_valid |= mask;
        self.stats.push_constants += 1;
    }

    fn dynamic_state(&mut self, idx: u32) -> bool {
        if self.b.have_st && self.b.state == idx {
            self.stats.state_deduped += 1;
            return true;
        }
        let input = self.f.input;
        let Some(s) = input.states.get(idx as usize).copied() else {
            self.stats.reject(Reject::BadRange);
            return false;
        };
        let all = !self.b.have_st;
        let o = self.b.st;
        if all || o.viewports != s.viewports {
            let (Some(vp), Some(sc)) = (
                s.viewports.get(&input.viewports),
                s.viewports.get(&input.scissors),
            ) else {
                self.stats.reject(Reject::BadRange);
                return false;
            };
            let same = !all
                && o.viewports.get(&input.viewports) == Some(vp)
                && o.viewports.get(&input.scissors) == Some(sc);
            if !same {
                if vp.is_empty() || vp.len() > 16 {
                    self.stats.reject(Reject::BadRange);
                    return false;
                }
                let mut v = [vk::Viewport::default(); 16];
                let mut r = [vk::Rect2D::default(); 16];
                for (k, x) in vp.iter().enumerate() {
                    v[k] = vk::Viewport {
                        x: x.x,
                        y: x.y,
                        width: x.width,
                        height: x.height,
                        min_depth: x.min_depth,
                        max_depth: x.max_depth,
                    };
                }
                for (k, x) in sc.iter().enumerate() {
                    r[k] = vk::Rect2D {
                        offset: vk::Offset2D { x: x.x, y: x.y },
                        extent: vk::Extent2D {
                            width: x.width,
                            height: x.height,
                        },
                    };
                }
                self.cmd.viewports_scissors(&v[..vp.len()], &r[..vp.len()]);
                self.stats.state_groups += 1;
            }
        }
        if all
            || (o.cull_mode, o.front_face, o.line_width.to_bits())
                != (s.cull_mode, s.front_face, s.line_width.to_bits())
        {
            self.cmd.raster(
                vk::CullModeFlags::from_raw(u32::from(s.cull_mode)),
                vk::FrontFace::from_raw(i32::from(s.front_face)),
                s.line_width,
            );
            self.stats.state_groups += 1;
        }
        if all
            || (o.depth_test, o.depth_write, o.depth_compare)
                != (s.depth_test, s.depth_write, s.depth_compare)
        {
            self.cmd.depth(
                s.depth_test,
                s.depth_write,
                vk::CompareOp::from_raw(i32::from(s.depth_compare)),
            );
            self.stats.state_groups += 1;
        }
        if all || o.depth_bias_enable != s.depth_bias_enable || o.depth_bias != s.depth_bias {
            self.cmd.depth_bias(s.depth_bias_enable, s.depth_bias);
            self.stats.state_groups += 1;
        }
        if all || o.depth_bounds_enable != s.depth_bounds_enable || o.depth_bounds != s.depth_bounds
        {
            self.cmd.depth_bounds(s.depth_bounds_enable, s.depth_bounds);
            self.stats.state_groups += 1;
        }
        if all || o.stencil_enable != s.stencil_enable {
            self.cmd.stencil_enable(s.stencil_enable);
            self.stats.state_groups += 1;
        }
        if all || o.stencil_front != s.stencil_front {
            self.cmd
                .stencil_face(vk::StencilFaceFlags::FRONT, &s.stencil_front);
            self.stats.state_groups += 1;
        }
        if all || o.stencil_back != s.stencil_back {
            self.cmd
                .stencil_face(vk::StencilFaceFlags::BACK, &s.stencil_back);
            self.stats.state_groups += 1;
        }
        if all || o.blend_constants != s.blend_constants {
            self.cmd.blend_constants(&s.blend_constants);
            self.stats.state_groups += 1;
        }
        self.b.st = s;
        self.b.state = idx;
        self.b.have_st = true;
        true
    }

    fn vertex_index(&mut self, d: &Draw) -> Result<Option<u64>, Reject> {
        let input = self.f.input;
        let res = self.f.res;
        if !d.vertex.is_empty()
            && !(self.b.vb_set
                && (self.b.vb == d.vertex
                    || self.b.vb.get(&input.vertex_buffers) == d.vertex.get(&input.vertex_buffers)))
        {
            let vbs = d
                .vertex
                .get(&input.vertex_buffers)
                .ok_or(Reject::BadRange)?;
            if vbs.len() > 32 {
                return Err(Reject::Unsupported);
            }
            let mut bufs = [vk::Buffer::null(); 32];
            let mut offs = [0u64; 32];
            for (k, v) in vbs.iter().enumerate() {
                let b = res.buffer(v.res).ok_or(Reject::MissingResource)?;
                if v.offset >= b.size {
                    return Err(Reject::BadRange);
                }
                bufs[k] = b.raw;
                offs[k] = v.offset;
            }
            self.cmd
                .vertex_buffers(&bufs[..vbs.len()], &offs[..vbs.len()]);
            self.b.vb = d.vertex;
            self.b.vb_set = true;
        }
        // Index buffer: the draw's own, or the shared quad index buffer for quad lists.
        let (buf, offset, ty, capacity) = match (d.args, d.index) {
            (DrawArgs::Quads { .. }, _) => {
                let (b, quads) = res.quad_indices.ok_or(Reject::MissingResource)?;
                (b, 0, vk::IndexType::UINT32, u64::from(quads) * 6)
            }
            (_, Some(ix)) => {
                let b = res.buffer(ix.res).ok_or(Reject::MissingResource)?;
                let (ty, sz) = match ix.index_size {
                    2 => (vk::IndexType::UINT16, 2u64),
                    4 => (vk::IndexType::UINT32, 4u64),
                    _ => return Err(Reject::Unsupported),
                };
                if ix.offset % sz != 0 || ix.offset > b.size {
                    return Err(Reject::BadRange);
                }
                (b.raw, ix.offset, ty, (b.size - ix.offset) / sz)
            }
            _ => return Ok(None),
        };
        if self.b.index != Some((buf, offset, ty)) {
            self.cmd.index_buffer(buf, offset, ty);
            self.b.index = Some((buf, offset, ty));
        }
        Ok(Some(capacity))
    }

    fn draw(&mut self, d: &Draw) {
        let Some(p) = self.slot(d.pipeline) else {
            return;
        };
        if p.bind_point != vk::PipelineBindPoint::GRAPHICS {
            self.stats.reject(Reject::WrongNode);
            return;
        }
        // Validate everything that can reject the draw before emitting state for it.
        let lim = &self.f.limits;
        match d.args {
            DrawArgs::Direct {
                vertex_count,
                instance_count,
                ..
            } => {
                if vertex_count > lim.max_vertices_per_draw || instance_count > lim.max_instances {
                    self.stats.reject(Reject::BadCounts);
                    return;
                }
            }
            DrawArgs::Indexed {
                index_count,
                instance_count,
                ..
            } => {
                if index_count > lim.max_vertices_per_draw
                    || instance_count > lim.max_instances
                    || d.index.is_none()
                {
                    self.stats.reject(Reject::BadCounts);
                    return;
                }
            }
            DrawArgs::Quads {
                vertex_count,
                instance_count,
                ..
            } => {
                if vertex_count > lim.max_vertices_per_draw || instance_count > lim.max_instances {
                    self.stats.reject(Reject::BadCounts);
                    return;
                }
            }
            DrawArgs::MeshIndirect { res: r, offset } | DrawArgs::MeshTask { res: r, offset } => {
                if !self.cmd.has_mesh() {
                    self.stats.reject(Reject::Unsupported);
                    return;
                }
                // Only a guard slot may feed a mesh launch (GPU-written, clamped there); the task
                // stage reads the whole slot (launch and mesh parameters).
                let need = if matches!(d.args, DrawArgs::MeshTask { .. }) {
                    crate::guard::SLOT_BYTES
                } else {
                    12
                };
                match self.f.res.buffer(r) {
                    Some(b)
                        if b.guarded
                            && offset % 4 == 0
                            && check::range_ok(offset, need, b.size) => {}
                    Some(b) if !b.guarded => {
                        self.stats.reject(Reject::UnguardedIndirect);
                        return;
                    }
                    Some(_) => {
                        self.stats.reject(Reject::BadIndirectCall);
                        return;
                    }
                    None => {
                        self.stats.reject(Reject::MissingResource);
                        return;
                    }
                }
            }
            DrawArgs::Mesh { x, y, z } => {
                if !self.cmd.has_mesh() {
                    self.stats.reject(Reject::Unsupported);
                    return;
                }
                // Guest-derived launch: per-dimension device limits and a total cap.
                let total = u64::from(x) * u64::from(y) * u64::from(z);
                if x > lim.max_workgroups[0]
                    || y > lim.max_workgroups[1]
                    || z > lim.max_workgroups[2]
                    || total > MAX_MESH_GROUPS
                {
                    self.stats.reject(Reject::BadCounts);
                    return;
                }
            }
            DrawArgs::IndirectCount { .. } if !self.f.draw_indirect_count => {
                self.stats.reject(Reject::Unsupported);
                return;
            }
            _ => {}
        }
        self.bind(&p);
        if !self.descriptors(&p, d.descs) {
            return;
        }
        self.push_data(&p, d.push, d.push_offset);
        if !self.dynamic_state(d.state) {
            return;
        }
        let index_cap = match self.vertex_index(d) {
            Ok(c) => c,
            Err(r) => {
                self.stats.reject(r);
                return;
            }
        };
        let res = self.f.res;
        match d.args {
            DrawArgs::Direct {
                vertex_count,
                instance_count,
                first_vertex,
                first_instance,
            } => {
                self.cmd
                    .draw(vertex_count, instance_count, first_vertex, first_instance);
            }
            DrawArgs::Indexed {
                index_count,
                instance_count,
                first_index,
                vertex_offset,
                first_instance,
            } => {
                if index_cap.is_none_or(|c| u64::from(first_index) + u64::from(index_count) > c) {
                    self.stats.reject(Reject::BadRange);
                    return;
                }
                self.cmd.draw_indexed(
                    index_count,
                    instance_count,
                    first_index,
                    vertex_offset,
                    first_instance,
                );
            }
            DrawArgs::Quads {
                vertex_count,
                instance_count,
                first_vertex,
                first_instance,
            } => {
                let quads = vertex_count / 4;
                let n = u64::from(quads) * 6;
                if index_cap.is_none_or(|c| n > c) || first_vertex > i32::MAX as u32 {
                    self.stats.reject(Reject::BadRange);
                    return;
                }
                self.cmd.draw_indexed(
                    quads * 6,
                    instance_count,
                    0,
                    first_vertex as i32,
                    first_instance,
                );
            }
            DrawArgs::Indirect {
                res: r,
                offset,
                count,
                stride,
                indexed,
            } => {
                let Some(b) = res.buffer(r) else {
                    self.stats.reject(Reject::MissingResource);
                    return;
                };
                if indexed && index_cap.is_none() {
                    self.stats.reject(Reject::BadRange);
                    return;
                }
                let len =
                    u64::from(count.max(1)) * u64::from(stride.max(if indexed { 20 } else { 16 }));
                let written = self.f.gpu_writes.writes(r, offset, len);
                match check::indirect_draw(
                    lim,
                    self.f.host,
                    r,
                    b.size,
                    b.host_readable && !written,
                    b.guarded,
                    offset,
                    count,
                    stride,
                    indexed,
                    index_cap,
                ) {
                    Ok(host) => {
                        if host {
                            self.stats.indirect_host_validated += 1;
                        } else {
                            self.stats.indirect_gpu_written += 1;
                        }
                    }
                    Err(e) => {
                        self.stats.reject(e);
                        return;
                    }
                }
                let rec = if indexed { 20 } else { 16 };
                self.cmd.draw_indirect(
                    b.raw,
                    offset,
                    count,
                    if count <= 1 { stride.max(rec) } else { stride },
                    indexed,
                );
            }
            DrawArgs::IndirectCount {
                res: r,
                offset,
                count_res,
                count_offset,
                max_count,
                stride,
                indexed,
            } => {
                let (Some(b), Some(cb)) = (res.buffer(r), res.buffer(count_res)) else {
                    self.stats.reject(Reject::MissingResource);
                    return;
                };
                if count_offset % 4 != 0
                    || !check::range_ok(count_offset, 4, cb.size)
                    || (indexed && index_cap.is_none())
                {
                    self.stats.reject(Reject::BadIndirectCall);
                    return;
                }
                // The count is GPU-written: records and count must come from guard buffers; the
                // call is checked for its maximum count.
                if !(b.guarded && cb.guarded) {
                    self.stats.reject(Reject::UnguardedIndirect);
                    return;
                }
                if let Err(e) = check::indirect_draw(
                    lim, None, r, b.size, false, true, offset, max_count, stride, indexed,
                    index_cap,
                ) {
                    self.stats.reject(e);
                    return;
                }
                self.stats.indirect_gpu_written += 1;
                let rec = if indexed { 20 } else { 16 };
                self.cmd.draw_indirect_count(
                    b.raw,
                    offset,
                    cb.raw,
                    count_offset,
                    max_count,
                    stride.max(rec),
                    indexed,
                );
            }
            DrawArgs::Mesh { x, y, z } => {
                if !self.cmd.draw_mesh(x, y, z) {
                    self.stats.reject(Reject::Unsupported);
                    return;
                }
            }
            DrawArgs::MeshIndirect { res: r, offset } => {
                let Some(b) = res.buffer(r) else {
                    self.stats.reject(Reject::MissingResource);
                    return;
                };
                self.stats.indirect_gpu_written += 1;
                if !self.cmd.draw_mesh_indirect(b.raw, offset) {
                    self.stats.reject(Reject::Unsupported);
                    return;
                }
            }
            DrawArgs::MeshTask { .. } => {
                // The task stage reads the slot by device address (the draw's push words).
                self.stats.indirect_gpu_written += 1;
                if !self.cmd.draw_mesh(1, 1, 1) {
                    self.stats.reject(Reject::Unsupported);
                    return;
                }
            }
        }
        self.stats.draws += 1;
    }

    fn dispatch(&mut self, d: &Dispatch) {
        let Some(p) = self.slot(d.pipeline) else {
            return;
        };
        if p.bind_point != vk::PipelineBindPoint::COMPUTE {
            self.stats.reject(Reject::WrongNode);
            return;
        }
        let lim = &self.f.limits;
        let res = self.f.res;
        let indirect = match d.args {
            DispatchArgs::Direct { x, y, z } => {
                if let Err(e) = check::dispatch_counts(lim, x, y, z) {
                    self.stats.reject(e);
                    return;
                }
                None
            }
            DispatchArgs::Indirect { res: r, offset } => {
                let Some(b) = res.buffer(r) else {
                    self.stats.reject(Reject::MissingResource);
                    return;
                };
                let written = self.f.gpu_writes.writes(r, offset, 12);
                match check::indirect_dispatch(
                    lim,
                    self.f.host,
                    r,
                    b.size,
                    b.host_readable && !written,
                    b.guarded,
                    offset,
                ) {
                    Ok(true) => self.stats.indirect_host_validated += 1,
                    Ok(false) => self.stats.indirect_gpu_written += 1,
                    Err(e) => {
                        self.stats.reject(e);
                        return;
                    }
                }
                Some((b.raw, offset))
            }
        };
        self.bind(&p);
        if !self.descriptors(&p, d.descs) {
            return;
        }
        self.push_data(&p, d.push, d.push_offset);
        match (indirect, d.args) {
            (Some((b, off)), _) => self.cmd.dispatch_indirect(b, off),
            (None, DispatchArgs::Direct { x, y, z }) => self.cmd.dispatch(x, y, z),
            _ => {}
        }
        self.stats.dispatches += 1;
    }

    /// The layout a transfer op finds an image in: the plan's preferred layout for the usage,
    /// or `GENERAL` when the op touches the image twice on overlapping subresources
    /// (psvi-plan planner.rs `resolve_op_layouts`).
    fn transfer_layout(&self, op: u32, usage: Usage, res: u32) -> vk::ImageLayout {
        let pin = self.f.plan_input;
        let Some(o) = pin.ops.get(op as usize) else {
            return vk::ImageLayout::GENERAL;
        };
        let acc = pin.op_accesses(o);
        let mine = acc
            .iter()
            .filter(|a| a.res == res && matches!(a.range, psvi_ir::plan::input::Range::Image(_)))
            .count();
        if mine > 1 {
            return vk::ImageLayout::GENERAL;
        }
        let aspects = self.f.res.image(res).map_or(aspect::COLOR, |i| i.aspects);
        vkmap::layout(crate::vkmap::preferred_layout(usage, aspects), self.f.caps)
    }

    fn copy(&mut self, op: u32, c: &crate::input::Copy) {
        let res = self.f.res;
        let fail = |s: &mut OpStats, r| s.reject(r);
        match c.region {
            CopyRegion::Buffer {
                src_offset,
                dst_offset,
                size,
            } => {
                let (Some(s), Some(d)) = (res.buffer(c.src), res.buffer(c.dst)) else {
                    return fail(&mut self.stats, Reject::MissingResource);
                };
                if size == 0
                    || !check::range_ok(src_offset, size, s.size)
                    || !check::range_ok(dst_offset, size, d.size)
                {
                    return fail(&mut self.stats, Reject::BadRange);
                }
                self.cmd.copy_buffer(
                    s.raw,
                    d.raw,
                    &[vk::BufferCopy {
                        src_offset,
                        dst_offset,
                        size,
                    }],
                );
            }
            CopyRegion::BufferToImage {
                buffer_offset,
                row_length,
                aspect: asp,
                mip,
                layer,
                layers,
                offset,
                extent,
            }
            | CopyRegion::ImageToBuffer {
                buffer_offset,
                row_length,
                aspect: asp,
                mip,
                layer,
                layers,
                offset,
                extent,
            } => {
                let to_image = matches!(c.region, CopyRegion::BufferToImage { .. });
                let (bres, ires) = if to_image {
                    (c.src, c.dst)
                } else {
                    (c.dst, c.src)
                };
                let (Some(b), Some(img)) = (res.buffer(bres), res.image(ires)) else {
                    return fail(&mut self.stats, Reject::MissingResource);
                };
                if mip >= img.mips
                    || u32::from(layer) + u32::from(layers) > u32::from(img.layers)
                    || layers == 0
                    || buffer_offset >= b.size
                {
                    return fail(&mut self.stats, Reject::BadRange);
                }
                let r = vk::BufferImageCopy {
                    buffer_offset,
                    buffer_row_length: row_length,
                    buffer_image_height: 0,
                    image_subresource: vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::from_raw(u32::from(asp)),
                        mip_level: u32::from(mip),
                        base_array_layer: u32::from(layer),
                        layer_count: u32::from(layers),
                    },
                    image_offset: vk::Offset3D {
                        x: offset[0],
                        y: offset[1],
                        z: offset[2],
                    },
                    image_extent: vk::Extent3D {
                        width: extent[0],
                        height: extent[1],
                        depth: extent[2],
                    },
                };
                if to_image {
                    let l = self.transfer_layout(op, Usage::TransferDst, ires);
                    self.cmd.copy_buffer_to_image(b.raw, img.raw, l, &[r]);
                } else {
                    let l = self.transfer_layout(op, Usage::TransferSrc, ires);
                    self.cmd.copy_image_to_buffer(img.raw, l, b.raw, &[r]);
                }
            }
            CopyRegion::Image {
                aspect: asp,
                src_mip,
                dst_mip,
                src_layer,
                dst_layer,
                layers,
                src_offset,
                dst_offset,
                extent,
            } => {
                let (Some(s), Some(d)) = (res.image(c.src), res.image(c.dst)) else {
                    return fail(&mut self.stats, Reject::MissingResource);
                };
                if src_mip >= s.mips || dst_mip >= d.mips || layers == 0 {
                    return fail(&mut self.stats, Reject::BadRange);
                }
                let sub = |m: u8, l: u16| vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::from_raw(u32::from(asp)),
                    mip_level: u32::from(m),
                    base_array_layer: u32::from(l),
                    layer_count: u32::from(layers),
                };
                let r = vk::ImageCopy {
                    src_subresource: sub(src_mip, src_layer),
                    src_offset: vk::Offset3D {
                        x: src_offset[0],
                        y: src_offset[1],
                        z: src_offset[2],
                    },
                    dst_subresource: sub(dst_mip, dst_layer),
                    dst_offset: vk::Offset3D {
                        x: dst_offset[0],
                        y: dst_offset[1],
                        z: dst_offset[2],
                    },
                    extent: vk::Extent3D {
                        width: extent[0],
                        height: extent[1],
                        depth: extent[2],
                    },
                };
                let sl = self.transfer_layout(op, Usage::TransferSrc, c.src);
                let dl = self.transfer_layout(op, Usage::TransferDst, c.dst);
                let (sl, dl) = if c.src == c.dst {
                    (vk::ImageLayout::GENERAL, vk::ImageLayout::GENERAL)
                } else {
                    (sl, dl)
                };
                self.cmd.copy_image(s.raw, sl, d.raw, dl, &[r]);
            }
        }
        self.stats.copies += 1;
    }

    fn transfer_clear(&mut self, op: u32, c: &crate::input::Clear) {
        let res = self.f.res;
        if let ClearValue::Fill(v) = c.value {
            let Some(b) = res.buffer(c.res) else {
                return self.stats.reject(Reject::MissingResource);
            };
            if c.offset % 4 != 0
                || c.size % 4 != 0
                || c.size == 0
                || !check::range_ok(c.offset, c.size, b.size)
            {
                return self.stats.reject(Reject::BadRange);
            }
            self.cmd.fill_buffer(b.raw, c.offset, c.size, v);
            self.stats.clears += 1;
            return;
        }
        let Some(img) = res.image(c.res) else {
            return self.stats.reject(Reject::MissingResource);
        };
        if c.mip_count == 0
            || c.layer_count == 0
            || u32::from(c.mip_base) + u32::from(c.mip_count) > u32::from(img.mips)
        {
            return self.stats.reject(Reject::BadRange);
        }
        let range = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::from_raw(u32::from(c.aspects)),
            base_mip_level: u32::from(c.mip_base),
            level_count: u32::from(c.mip_count),
            base_array_layer: u32::from(c.layer_base),
            layer_count: u32::from(c.layer_count),
        };
        let l = self.transfer_layout(op, Usage::TransferDst, c.res);
        match c.value {
            ClearValue::ColorF32(v) => self.cmd.clear_color_image(
                img.raw,
                l,
                &vk::ClearColorValue { float32: v },
                &[range],
            ),
            ClearValue::ColorU32(v) => {
                self.cmd
                    .clear_color_image(img.raw, l, &vk::ClearColorValue { uint32: v }, &[range])
            }
            ClearValue::DepthStencil { depth, stencil } => self.cmd.clear_depth_image(
                img.raw,
                l,
                &vk::ClearDepthStencilValue { depth, stencil },
                &[range],
            ),
            ClearValue::Fill(_) => {}
        }
        self.stats.clears += 1;
    }

    /// A clear inside a pass: `vkCmdClearAttachments` on the attachment that is `c.res`.
    fn attachment_clear(&mut self, c: &crate::input::Clear) {
        let Some((pass, extent)) = self.pass else {
            return self.stats.reject(Reject::WrongNode);
        };
        let mut att = None;
        for (k, a) in pass.color.iter().enumerate() {
            if let Some(a) = a {
                if a.res == c.res {
                    att = Some(vk::ClearAttachment {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        color_attachment: k as u32,
                        clear_value: clear_value(&c.value),
                    });
                }
            }
        }
        if att.is_none() {
            if let Some(d) = pass.depth.as_ref().filter(|d| d.res == c.res) {
                let asp = u32::from(
                    c.aspects
                        & (aspect::DEPTH | aspect::STENCIL)
                        & self.f.res.image(d.res).map_or(0, |i| i.aspects),
                );
                att = Some(vk::ClearAttachment {
                    aspect_mask: vk::ImageAspectFlags::from_raw(asp),
                    color_attachment: 0,
                    clear_value: clear_value(&c.value),
                });
            }
        }
        let Some(a) = att else {
            return self.stats.reject(Reject::WrongNode);
        };
        let rect = vk::ClearRect {
            rect: vk::Rect2D {
                offset: vk::Offset2D::default(),
                extent,
            },
            base_array_layer: 0,
            layer_count: 1,
        };
        self.cmd.clear_attachments(&[a], &[rect]);
        self.stats.clears += 1;
    }
}

fn same_range(a: &vk::ImageSubresourceRange, b: &vk::ImageSubresourceRange) -> bool {
    (
        a.aspect_mask,
        a.base_mip_level,
        a.level_count,
        a.base_array_layer,
        a.layer_count,
    ) == (
        b.aspect_mask,
        b.base_mip_level,
        b.level_count,
        b.base_array_layer,
        b.layer_count,
    )
}

fn clear_value(v: &ClearValue) -> vk::ClearValue {
    match *v {
        ClearValue::ColorF32(c) => vk::ClearValue {
            color: vk::ClearColorValue { float32: c },
        },
        ClearValue::ColorU32(c) => vk::ClearValue {
            color: vk::ClearColorValue { uint32: c },
        },
        ClearValue::DepthStencil { depth, stencil } => vk::ClearValue {
            depth_stencil: vk::ClearDepthStencilValue { depth, stencil },
        },
        ClearValue::Fill(_) => vk::ClearValue::default(),
    }
}

type Attachments = (
    [vk::RenderingAttachmentInfo<'static>; 8],
    usize,
    Option<(vk::RenderingAttachmentInfo<'static>, bool, bool)>,
    vk::Extent2D,
    u32,
);

fn attachment_info(
    f: &FrameRefs<'_>,
    a: &AttachmentPlan,
    depth: bool,
) -> Option<(vk::RenderingAttachmentInfo<'static>, vk::Extent2D, u32, u8)> {
    let img = f.res.image(a.res)?;
    let view = img.attachment_view(a.range.mip_base, a.range.layer_base, a.range.layer_count)?;
    let (load, clear) = match a.load {
        LoadOp::Load => (vk::AttachmentLoadOp::LOAD, vk::ClearValue::default()),
        LoadOp::DontCare => (vk::AttachmentLoadOp::DONT_CARE, vk::ClearValue::default()),
        LoadOp::Clear { op } => match f.input.ops.get(op as usize) {
            Some(RecOp::Clear(c)) => (vk::AttachmentLoadOp::CLEAR, clear_value(&c.value)),
            _ => (
                vk::AttachmentLoadOp::CLEAR,
                if depth {
                    vk::ClearValue {
                        depth_stencil: vk::ClearDepthStencilValue {
                            depth: 1.0,
                            stencil: 0,
                        },
                    }
                } else {
                    vk::ClearValue::default()
                },
            ),
        },
    };
    let store = match a.store {
        StoreOp::Store => vk::AttachmentStoreOp::STORE,
        StoreOp::None => vk::AttachmentStoreOp::NONE,
        StoreOp::DontCare => vk::AttachmentStoreOp::DONT_CARE,
    };
    let mut info = vk::RenderingAttachmentInfo::default()
        .image_view(view)
        .image_layout(vkmap::layout(a.layout, f.caps))
        .load_op(load)
        .store_op(store)
        .clear_value(clear);
    if let Some((rres, rr)) = a.resolve {
        let rimg = f.res.image(rres)?;
        let rview = rimg.attachment_view(rr.mip_base, rr.layer_base, rr.layer_count)?;
        let integer = is_integer_format(img.format);
        let mode = if depth || integer {
            vk::ResolveModeFlags::SAMPLE_ZERO
        } else {
            vk::ResolveModeFlags::AVERAGE
        };
        info = info
            .resolve_mode(mode)
            .resolve_image_view(rview)
            .resolve_image_layout(vkmap::layout(a.resolve_layout, f.caps));
    }
    Some((
        info,
        img.mip_extent(a.range.mip_base),
        u32::from(a.range.layer_count),
        img.aspects,
    ))
}

fn is_integer_format(f: vk::Format) -> bool {
    use vk::Format as F;
    matches!(
        f,
        F::R8_UINT
            | F::R8_SINT
            | F::R8G8_UINT
            | F::R8G8_SINT
            | F::R8G8B8A8_UINT
            | F::R8G8B8A8_SINT
            | F::R16_UINT
            | F::R16_SINT
            | F::R16G16_UINT
            | F::R16G16_SINT
            | F::R16G16B16A16_UINT
            | F::R16G16B16A16_SINT
            | F::R32_UINT
            | F::R32_SINT
            | F::R32G32_UINT
            | F::R32G32_SINT
            | F::R32G32B32A32_UINT
            | F::R32G32B32A32_SINT
            | F::A2B10G10R10_UINT_PACK32
    )
}

/// The attachments of a pass: colour infos (index = slot), count, depth/stencil, render area
/// (smallest attachment extent), layer count (smallest).
fn attachments(f: &FrameRefs<'_>, pass: &PassInfo) -> Option<Attachments> {
    let mut colors = [vk::RenderingAttachmentInfo::default(); 8];
    let mut n = 0;
    let mut extent = vk::Extent2D {
        width: u32::MAX,
        height: u32::MAX,
    };
    let mut layers = u32::MAX;
    for (k, a) in pass.color.iter().enumerate() {
        if let Some(a) = a {
            let (info, e, l, _) = attachment_info(f, a, false)?;
            colors[k] = info;
            n = k + 1;
            extent.width = extent.width.min(e.width);
            extent.height = extent.height.min(e.height);
            layers = layers.min(l);
        }
    }
    let mut depth = None;
    if let Some(a) = &pass.depth {
        let (info, e, l, asp) = attachment_info(f, a, true)?;
        extent.width = extent.width.min(e.width);
        extent.height = extent.height.min(e.height);
        layers = layers.min(l);
        depth = Some((info, asp & aspect::DEPTH != 0, asp & aspect::STENCIL != 0));
    }
    if extent.width == u32::MAX {
        // No attachments: legal dynamic rendering (CB_TARGET_MASK 0, no depth; the draws
        // write storage images or buffers). Without a device bound the pass is not recorded.
        let e = f.no_attachment_extent;
        if e.width == 0 || e.height == 0 {
            return None;
        }
        return Some((colors, 0, None, e, 1));
    }
    Some((colors, n, depth, extent, layers.max(1)))
}

/// Formats a secondary recording part of `pass` inherits.
pub(crate) fn inheritance(f: &FrameRefs<'_>, pass: &PassInfo) -> Option<RenderingInheritance> {
    let mut formats = Vec::new();
    let mut samples = vk::SampleCountFlags::TYPE_1;
    for a in &pass.color {
        match a {
            Some(a) => {
                let img = f.res.image(a.res)?;
                samples = img.samples;
                formats.push(img.format);
            }
            None => formats.push(vk::Format::UNDEFINED),
        }
    }
    while formats.last() == Some(&vk::Format::UNDEFINED) {
        formats.pop();
    }
    let (mut df, mut sf) = (vk::Format::UNDEFINED, vk::Format::UNDEFINED);
    if let Some(a) = &pass.depth {
        let img = f.res.image(a.res)?;
        samples = img.samples;
        if img.aspects & aspect::DEPTH != 0 {
            df = img.format;
        }
        if img.aspects & aspect::STENCIL != 0 {
            sf = img.format;
        }
    }
    Some(RenderingInheritance {
        color_formats: formats,
        depth_format: df,
        stencil_format: sf,
        samples,
    })
}

/// Clear ops folded into the pass's load ops (not recorded as ops).
pub(crate) fn folded_clears(pass: &PassInfo) -> ([u32; 9], usize) {
    let mut out = [u32::MAX; 9];
    let mut n = 0;
    for a in pass.color.iter().flatten().chain(pass.depth.iter()) {
        if let LoadOp::Clear { op } = a.load {
            out[n] = op;
            n += 1;
        }
    }
    (out, n)
}

/// GPU-timing category and program hash of a node.
#[cfg(feature = "gputime")]
pub(crate) fn node_category(
    input: &RecordInput,
    pin: &PlanInput,
    n: &Node,
) -> (psvi_gputime::Category, u64) {
    use psvi_gputime::Category as C;
    let ops = n.ops_start as usize..n.ops_end as usize;
    match n.kind {
        NodeKind::Pass => {
            let h = input
                .ops
                .get(ops)
                .and_then(|o| {
                    o.iter().find_map(|o| {
                        if let RecOp::Draw(d) = o {
                            Some(d.program)
                        } else {
                            None
                        }
                    })
                })
                .unwrap_or(0);
            (C::GuestDraw, h)
        }
        NodeKind::Group => {
            let mut cat = C::EmuOther;
            let mut hash = 0;
            for i in ops {
                match (input.ops.get(i), pin.ops.get(i).map(|o| o.kind)) {
                    (Some(RecOp::Dispatch(d)), _) => return (C::GuestDispatch, d.program),
                    (Some(RecOp::Copy(c)), _)
                        if matches!(
                            c.region,
                            CopyRegion::BufferToImage { .. } | CopyRegion::Buffer { .. }
                        ) =>
                    {
                        cat = C::Upload;
                    }
                    (Some(RecOp::Copy(_)), _) if cat == C::EmuOther => cat = C::ImageCopy,
                    (Some(RecOp::Clear(_)), Some(OpKind::Clear { .. })) if cat == C::EmuOther => {
                        cat = C::Clear
                    }
                    _ => {}
                }
                hash = 0;
            }
            (cat, hash)
        }
        _ => (C::EmuOther, 0),
    }
}

/// Records nodes `[first, end)` into one primary command buffer from `pool`.
pub(crate) fn record_nodes(
    f: &FrameRefs<'_>,
    pool: &mut CommandPool,
    first: u32,
    end: u32,
) -> Result<(CommandList, OpStats), VkError> {
    let mut rec = pool.begin_primary()?;
    let mut stats = OpStats::default();
    for node_idx in first..end {
        let node = &f.plan.nodes[node_idx as usize];
        let crumb = prologue(f, &mut rec, node_idx)?;
        // SAFETY: `rec` is a recording primary owned by this thread for this scope; one
        // `OpRecorder` at a time records into it (bound state is not carried between nodes).
        let mut r = unsafe { OpRecorder::new(f, rec.raw()) };
        r.barrier(&node.pre);
        match node.kind {
            NodeKind::Pass => {
                if let Some(pass) = f.plan.passes.get(node.pass as usize) {
                    if r.begin_pass(pass, false).is_some() {
                        let (folded, nf) = folded_clears(pass);
                        r.pass_ops(node.ops_start, node.ops_end, &folded[..nf]);
                        r.end_pass();
                    } else {
                        r.stats.reject(Reject::MissingResource);
                    }
                }
            }
            NodeKind::Group => r.group_ops(node.ops_start, node.ops_end),
            NodeKind::Present | NodeKind::Empty => {}
        }
        r.barrier(&node.post);
        stats.add(&r.finish_stats());
        epilogue(f, &mut rec, node_idx, crumb)?;
    }
    Ok((rec.finish()?, stats))
}

/// Records draws `[start, end)` of a pass node into a secondary inheriting the pass.
pub(crate) fn record_chunk(
    f: &FrameRefs<'_>,
    pool: &mut CommandPool,
    node_idx: u32,
    start: u32,
    end: u32,
) -> Result<(CommandList, OpStats), VkError> {
    let node = &f.plan.nodes[node_idx as usize];
    let pass = f
        .plan
        .passes
        .get(node.pass as usize)
        .ok_or(VkError::Misuse("pass node without pass"))?;
    let inh = inheritance(f, pass).ok_or(VkError::Misuse(
        "pass attachment missing from the resource table",
    ))?;
    let rec = pool.begin_secondary(&inh)?;
    // SAFETY: `rec` is a recording secondary owned by this thread for this scope.
    let mut r = unsafe { OpRecorder::new(f, rec.raw()) };
    let extent = attachments(f, pass).map_or(
        vk::Extent2D {
            width: 1,
            height: 1,
        },
        |a| a.3,
    );
    r.set_pass(pass, extent);
    let (folded, nf) = folded_clears(pass);
    r.pass_ops(start, end, &folded[..nf]);
    let stats = r.finish_stats();
    Ok((rec.finish()?, stats))
}

/// Records the primary of a split pass (barriers, rendering begin, the chunks, end).
pub(crate) fn record_split_pass(
    f: &FrameRefs<'_>,
    pool: &mut CommandPool,
    node_idx: u32,
    chunks: Vec<CommandList>,
) -> Result<(CommandList, OpStats), VkError> {
    let node = &f.plan.nodes[node_idx as usize];
    let pass = f
        .plan
        .passes
        .get(node.pass as usize)
        .ok_or(VkError::Misuse("pass node without pass"))?;
    let mut rec = pool.begin_primary()?;
    let crumb = prologue(f, &mut rec, node_idx)?;
    let stats = {
        // SAFETY: as in record_node.
        let mut r = unsafe { OpRecorder::new(f, rec.raw()) };
        r.barrier(&node.pre);
        let ok = r.begin_pass(pass, true).is_some();
        let s = r.finish_stats();
        if !ok {
            return Err(VkError::Misuse(
                "pass attachment missing from the resource table",
            ));
        }
        s
    };
    rec.execute(chunks)?;
    let mut stats = stats;
    {
        // SAFETY: as in record_node.
        let mut r = unsafe { OpRecorder::new(f, rec.raw()) };
        r.end_pass();
        r.barrier(&node.post);
        stats.add(&r.finish_stats());
    }
    epilogue(f, &mut rec, node_idx, crumb)?;
    Ok((rec.finish()?, stats))
}

fn prologue(
    f: &FrameRefs<'_>,
    rec: &mut psvi_vk::Recorder<'_>,
    node: u32,
) -> Result<Option<u32>, VkError> {
    let crumb = match f.breadcrumbs {
        Some(b) => Some(b.begin(rec, node)?),
        None => None,
    };
    if let Some(t) = f.timer {
        rec.write_timestamp(t, 2 * node, vk::PipelineStageFlags2::TOP_OF_PIPE)?;
    }
    Ok(crumb)
}

fn epilogue(
    f: &FrameRefs<'_>,
    rec: &mut psvi_vk::Recorder<'_>,
    node: u32,
    crumb: Option<u32>,
) -> Result<(), VkError> {
    if let Some(t) = f.timer {
        rec.write_timestamp(t, 2 * node + 1, vk::PipelineStageFlags2::BOTTOM_OF_PIPE)?;
    }
    if let (Some(b), Some(seq)) = (f.breadcrumbs, crumb) {
        b.end(rec, node, seq)?;
    }
    Ok(())
}
