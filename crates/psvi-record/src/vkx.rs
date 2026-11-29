//! Raw command recording through `ash`, for what the psvi-vk wrapper does not cover yet
//! (dynamic state, push descriptors, rendering with depth/resolve/layouts, indexed and indirect
//! draws, indirect dispatch, synchronization2 barriers with plan ranges, copies with regions,
//! clears). Kept in one small type so the calls can be swapped for psvi-vk's recorder helpers
//! once they land, without touching the record logic.
//!
//! # Safety contract (applies to every `unsafe` block in this module)
//! A [`Cmd`] is created by [`Cmd::new`] (an `unsafe fn`) from a command buffer that is in the
//! recording state, owned by the calling thread for the lifetime of the `Cmd`, and allocated from
//! `device`. Every handle passed to a method (pipelines, layouts, buffers, images, views,
//! samplers, descriptor sets) was created from `device` and is kept alive by its owner until
//! every submission using this command buffer has completed (the resource table's contract).
//! Ranges and counts are validated by the caller (record.rs / check.rs) before the call; the
//! methods themselves only forward. Vulkan's own valid-usage rules beyond that are checked by the
//! validation layer in tests.
#![allow(unsafe_code)]

use ash::vk;

/// Raw recorder over one command buffer.
pub struct Cmd<'d> {
    d: &'d ash::Device,
    push: Option<&'d ash::khr::push_descriptor::Device>,
    mesh: Option<&'d ash::ext::mesh_shader::Device>,
    cb: vk::CommandBuffer,
    /// Calls issued (statistics).
    pub calls: u32,
}

impl<'d> Cmd<'d> {
    /// # Safety
    /// See the module documentation: `cb` is recording, owned by this thread, from `device`.
    pub unsafe fn new(
        device: &'d ash::Device,
        push: Option<&'d ash::khr::push_descriptor::Device>,
        mesh: Option<&'d ash::ext::mesh_shader::Device>,
        cb: vk::CommandBuffer,
    ) -> Self {
        Cmd {
            d: device,
            push,
            mesh,
            cb,
            calls: 0,
        }
    }

    #[inline]
    pub fn raw(&self) -> vk::CommandBuffer {
        self.cb
    }

    #[inline]
    pub fn has_push_descriptors(&self) -> bool {
        self.push.is_some()
    }

    #[inline]
    pub fn has_mesh(&self) -> bool {
        self.mesh.is_some()
    }

    #[inline]
    pub fn bind_pipeline(&mut self, bp: vk::PipelineBindPoint, p: vk::Pipeline) {
        self.calls += 1;
        // SAFETY: module contract.
        unsafe { self.d.cmd_bind_pipeline(self.cb, bp, p) }
    }

    /// Pushes set `set` descriptors. Returns false when push descriptors are unavailable.
    #[inline]
    pub fn push_descriptors(
        &mut self,
        bp: vk::PipelineBindPoint,
        layout: vk::PipelineLayout,
        set: u32,
        writes: &[vk::WriteDescriptorSet<'_>],
    ) -> bool {
        let Some(p) = self.push else { return false };
        if writes.is_empty() {
            return true;
        }
        self.calls += 1;
        // SAFETY: module contract; `writes` point at infos alive for the call (caller's scratch).
        unsafe { p.cmd_push_descriptor_set(self.cb, bp, layout, set, writes) };
        true
    }

    #[inline]
    pub fn bind_set(
        &mut self,
        bp: vk::PipelineBindPoint,
        layout: vk::PipelineLayout,
        set: u32,
        ds: vk::DescriptorSet,
    ) {
        self.calls += 1;
        // SAFETY: module contract.
        unsafe {
            self.d
                .cmd_bind_descriptor_sets(self.cb, bp, layout, set, &[ds], &[])
        }
    }

    #[inline]
    pub fn push_constants(
        &mut self,
        layout: vk::PipelineLayout,
        stages: vk::ShaderStageFlags,
        offset_bytes: u32,
        words: &[u32],
    ) {
        if words.is_empty() {
            return;
        }
        self.calls += 1;
        let mut bytes = [0u8; 128];
        let n = words.len().min(32);
        for (i, w) in words[..n].iter().enumerate() {
            bytes[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
        // SAFETY: module contract; offset + size <= 128 checked by the caller (input validation).
        unsafe {
            self.d
                .cmd_push_constants(self.cb, layout, stages, offset_bytes, &bytes[..n * 4])
        }
    }

    #[inline]
    pub fn viewports_scissors(&mut self, vp: &[vk::Viewport], sc: &[vk::Rect2D]) {
        self.calls += 2;
        // SAFETY: module contract; counts 1..=16 validated with the input.
        unsafe {
            self.d.cmd_set_viewport_with_count(self.cb, vp);
            self.d.cmd_set_scissor_with_count(self.cb, sc);
        }
    }

    #[inline]
    pub fn raster(&mut self, cull: vk::CullModeFlags, front: vk::FrontFace, line_width: f32) {
        self.calls += 3;
        // SAFETY: module contract.
        unsafe {
            self.d.cmd_set_cull_mode(self.cb, cull);
            self.d.cmd_set_front_face(self.cb, front);
            self.d.cmd_set_line_width(self.cb, line_width);
        }
    }

    #[inline]
    pub fn depth(&mut self, test: bool, write: bool, compare: vk::CompareOp) {
        self.calls += 3;
        // SAFETY: module contract.
        unsafe {
            self.d.cmd_set_depth_test_enable(self.cb, test);
            self.d.cmd_set_depth_write_enable(self.cb, write);
            self.d.cmd_set_depth_compare_op(self.cb, compare);
        }
    }

    #[inline]
    pub fn depth_bias(&mut self, enable: bool, b: [f32; 3]) {
        self.calls += 2;
        // SAFETY: module contract.
        unsafe {
            self.d.cmd_set_depth_bias_enable(self.cb, enable);
            self.d.cmd_set_depth_bias(self.cb, b[0], b[1], b[2]);
        }
    }

    #[inline]
    pub fn depth_bounds(&mut self, enable: bool, b: [f32; 2]) {
        self.calls += 2;
        // SAFETY: module contract.
        unsafe {
            self.d.cmd_set_depth_bounds_test_enable(self.cb, enable);
            self.d.cmd_set_depth_bounds(self.cb, b[0], b[1]);
        }
    }

    #[inline]
    pub fn stencil_enable(&mut self, enable: bool) {
        self.calls += 1;
        // SAFETY: module contract.
        unsafe { self.d.cmd_set_stencil_test_enable(self.cb, enable) }
    }

    #[inline]
    pub fn stencil_face(&mut self, face: vk::StencilFaceFlags, f: &crate::input::StencilFace) {
        self.calls += 4;
        let op = |v: u8| vk::StencilOp::from_raw(i32::from(v));
        // SAFETY: module contract.
        unsafe {
            self.d.cmd_set_stencil_op(
                self.cb,
                face,
                op(f.fail_op),
                op(f.pass_op),
                op(f.depth_fail_op),
                vk::CompareOp::from_raw(i32::from(f.compare_op)),
            );
            self.d
                .cmd_set_stencil_compare_mask(self.cb, face, f.compare_mask);
            self.d
                .cmd_set_stencil_write_mask(self.cb, face, f.write_mask);
            self.d.cmd_set_stencil_reference(self.cb, face, f.reference);
        }
    }

    #[inline]
    pub fn blend_constants(&mut self, c: &[f32; 4]) {
        self.calls += 1;
        // SAFETY: module contract.
        unsafe { self.d.cmd_set_blend_constants(self.cb, c) }
    }

    #[inline]
    pub fn vertex_buffers(&mut self, bufs: &[vk::Buffer], offsets: &[vk::DeviceSize]) {
        if bufs.is_empty() {
            return;
        }
        self.calls += 1;
        // SAFETY: module contract; equal lengths built by the caller.
        unsafe { self.d.cmd_bind_vertex_buffers(self.cb, 0, bufs, offsets) }
    }

    #[inline]
    pub fn index_buffer(&mut self, b: vk::Buffer, offset: u64, ty: vk::IndexType) {
        self.calls += 1;
        // SAFETY: module contract; offset alignment checked by the caller.
        unsafe { self.d.cmd_bind_index_buffer(self.cb, b, offset, ty) }
    }

    #[inline]
    pub fn draw(&mut self, vc: u32, ic: u32, fv: u32, fi: u32) {
        self.calls += 1;
        // SAFETY: module contract.
        unsafe { self.d.cmd_draw(self.cb, vc, ic, fv, fi) }
    }

    #[inline]
    pub fn draw_indexed(&mut self, ic: u32, inst: u32, fi: u32, vo: i32, finst: u32) {
        self.calls += 1;
        // SAFETY: module contract; index range checked by the caller.
        unsafe { self.d.cmd_draw_indexed(self.cb, ic, inst, fi, vo, finst) }
    }

    #[inline]
    pub fn draw_indirect(
        &mut self,
        b: vk::Buffer,
        offset: u64,
        count: u32,
        stride: u32,
        indexed: bool,
    ) {
        self.calls += 1;
        // SAFETY: module contract; buffer range, alignment and count checked by the caller.
        unsafe {
            if indexed {
                self.d
                    .cmd_draw_indexed_indirect(self.cb, b, offset, count, stride)
            } else {
                self.d.cmd_draw_indirect(self.cb, b, offset, count, stride)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn draw_indirect_count(
        &mut self,
        b: vk::Buffer,
        offset: u64,
        cb_: vk::Buffer,
        coff: u64,
        max: u32,
        stride: u32,
        indexed: bool,
    ) {
        self.calls += 1;
        // SAFETY: module contract; both ranges checked by the caller; drawIndirectCount enabled.
        unsafe {
            if indexed {
                self.d
                    .cmd_draw_indexed_indirect_count(self.cb, b, offset, cb_, coff, max, stride)
            } else {
                self.d
                    .cmd_draw_indirect_count(self.cb, b, offset, cb_, coff, max, stride)
            }
        }
    }

    /// Returns false when the mesh-shader extension is not enabled.
    #[inline]
    pub fn draw_mesh(&mut self, x: u32, y: u32, z: u32) -> bool {
        let Some(m) = self.mesh else { return false };
        self.calls += 1;
        // SAFETY: module contract; group counts checked against the device limits by the caller.
        unsafe { m.cmd_draw_mesh_tasks(self.cb, x, y, z) };
        true
    }

    /// One `VkDrawMeshTasksIndirectCommandEXT` at `buffer + offset`; false without the extension.
    #[inline]
    pub fn draw_mesh_indirect(&mut self, buffer: vk::Buffer, offset: u64) -> bool {
        let Some(m) = self.mesh else { return false };
        self.calls += 1;
        // SAFETY: module contract; the record lies inside the buffer (checked by the caller) and
        // was written by the indirect guard (clamped launch).
        unsafe { m.cmd_draw_mesh_tasks_indirect(self.cb, buffer, offset, 1, 12) };
        true
    }

    #[inline]
    pub fn dispatch(&mut self, x: u32, y: u32, z: u32) {
        self.calls += 1;
        // SAFETY: module contract; counts checked against the device limits by the caller.
        unsafe { self.d.cmd_dispatch(self.cb, x, y, z) }
    }

    #[inline]
    pub fn dispatch_indirect(&mut self, b: vk::Buffer, offset: u64) {
        self.calls += 1;
        // SAFETY: module contract; range and 4-byte alignment checked by the caller.
        unsafe { self.d.cmd_dispatch_indirect(self.cb, b, offset) }
    }

    pub fn barrier(&mut self, mem: &[vk::MemoryBarrier2<'_>], img: &[vk::ImageMemoryBarrier2<'_>]) {
        if mem.is_empty() && img.is_empty() {
            return;
        }
        self.calls += 1;
        let di = vk::DependencyInfo::default()
            .memory_barriers(mem)
            .image_memory_barriers(img);
        // SAFETY: module contract; outside rendering (plan barriers precede the pass).
        unsafe { self.d.cmd_pipeline_barrier2(self.cb, &di) }
    }

    pub fn begin_rendering(&mut self, info: &vk::RenderingInfo<'_>) {
        self.calls += 1;
        // SAFETY: module contract; attachment views alive, layouts set by the plan's barriers.
        unsafe { self.d.cmd_begin_rendering(self.cb, info) }
    }

    pub fn end_rendering(&mut self) {
        self.calls += 1;
        // SAFETY: module contract; a rendering instance begun by this Cmd is open.
        unsafe { self.d.cmd_end_rendering(self.cb) }
    }

    pub fn copy_buffer(&mut self, src: vk::Buffer, dst: vk::Buffer, r: &[vk::BufferCopy]) {
        self.calls += 1;
        // SAFETY: module contract; regions checked against both sizes by the caller.
        unsafe { self.d.cmd_copy_buffer(self.cb, src, dst, r) }
    }

    pub fn copy_buffer_to_image(
        &mut self,
        src: vk::Buffer,
        dst: vk::Image,
        layout: vk::ImageLayout,
        r: &[vk::BufferImageCopy],
    ) {
        self.calls += 1;
        // SAFETY: module contract; regions checked by the caller.
        unsafe {
            self.d
                .cmd_copy_buffer_to_image(self.cb, src, dst, layout, r)
        }
    }

    pub fn copy_image_to_buffer(
        &mut self,
        src: vk::Image,
        layout: vk::ImageLayout,
        dst: vk::Buffer,
        r: &[vk::BufferImageCopy],
    ) {
        self.calls += 1;
        // SAFETY: module contract; regions checked by the caller.
        unsafe {
            self.d
                .cmd_copy_image_to_buffer(self.cb, src, layout, dst, r)
        }
    }

    pub fn copy_image(
        &mut self,
        src: vk::Image,
        sl: vk::ImageLayout,
        dst: vk::Image,
        dl: vk::ImageLayout,
        r: &[vk::ImageCopy],
    ) {
        self.calls += 1;
        // SAFETY: module contract; regions checked by the caller.
        unsafe { self.d.cmd_copy_image(self.cb, src, sl, dst, dl, r) }
    }

    pub fn fill_buffer(&mut self, b: vk::Buffer, offset: u64, size: u64, value: u32) {
        self.calls += 1;
        // SAFETY: module contract; range and 4-byte alignment checked by the caller.
        unsafe { self.d.cmd_fill_buffer(self.cb, b, offset, size, value) }
    }

    pub fn clear_color_image(
        &mut self,
        img: vk::Image,
        layout: vk::ImageLayout,
        v: &vk::ClearColorValue,
        r: &[vk::ImageSubresourceRange],
    ) {
        self.calls += 1;
        // SAFETY: module contract.
        unsafe { self.d.cmd_clear_color_image(self.cb, img, layout, v, r) }
    }

    pub fn clear_depth_image(
        &mut self,
        img: vk::Image,
        layout: vk::ImageLayout,
        v: &vk::ClearDepthStencilValue,
        r: &[vk::ImageSubresourceRange],
    ) {
        self.calls += 1;
        // SAFETY: module contract.
        unsafe {
            self.d
                .cmd_clear_depth_stencil_image(self.cb, img, layout, v, r)
        }
    }

    pub fn clear_attachments(&mut self, a: &[vk::ClearAttachment], r: &[vk::ClearRect]) {
        self.calls += 1;
        // SAFETY: module contract; inside the rendering instance owning the attachments.
        unsafe { self.d.cmd_clear_attachments(self.cb, a, r) }
    }
}
