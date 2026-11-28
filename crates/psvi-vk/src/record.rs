//! Recorder helpers so callers need no raw `unsafe`: barriers, copies, blits, resolves, clears,
//! descriptors, push constants, dynamic rendering, dynamic state, draws and dispatches.
//!
//! Per-draw helpers compile to the Vulkan call plus O(1) checks: no allocation, no reference
//! counting, no locks. Resources are passed as borrows of wrapper objects; deferred destruction
//! keeps them alive until the GPU is done, so nothing is tracked per call.

use ash::vk;

use crate::commands::{Level, MemoryDependency, Recorder};
use crate::descriptor::{Descriptor, DescriptorSet, InfoSlot};
use crate::error::VkError;
use crate::format;
use crate::image::{Image, ImageView};
use crate::indirect;
use crate::memory::Buffer;
use crate::pipeline::Layout;

/// An image barrier (synchronization2) on a wrapper image. `range = None`: the whole image.
#[derive(Clone, Copy)]
pub struct ImageBarrier<'a> {
    pub image: &'a Image,
    pub old: vk::ImageLayout,
    pub new: vk::ImageLayout,
    pub dep: MemoryDependency,
    pub range: Option<vk::ImageSubresourceRange>,
}

impl<'a> ImageBarrier<'a> {
    #[must_use]
    pub fn new(
        image: &'a Image,
        old: vk::ImageLayout,
        new: vk::ImageLayout,
        dep: MemoryDependency,
    ) -> Self {
        Self {
            image,
            old,
            new,
            dep,
            range: None,
        }
    }
    #[must_use]
    pub fn range(mut self, r: vk::ImageSubresourceRange) -> Self {
        self.range = Some(r);
        self
    }
    fn to_vk(self) -> vk::ImageMemoryBarrier2<'static> {
        vk::ImageMemoryBarrier2::default()
            .src_stage_mask(self.dep.src_stage)
            .src_access_mask(self.dep.src_access)
            .dst_stage_mask(self.dep.dst_stage)
            .dst_access_mask(self.dep.dst_access)
            .old_layout(self.old)
            .new_layout(self.new)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(self.image.raw())
            .subresource_range(self.range.unwrap_or_else(|| self.image.full_range()))
    }
}

/// A buffer range barrier.
#[derive(Clone, Copy)]
pub struct BufferBarrier<'a> {
    pub buffer: &'a Buffer,
    pub offset: u64,
    /// `vk::WHOLE_SIZE` for the rest of the buffer.
    pub size: u64,
    pub dep: MemoryDependency,
}

impl<'a> BufferBarrier<'a> {
    /// The whole buffer.
    #[must_use]
    pub fn whole(buffer: &'a Buffer, dep: MemoryDependency) -> Self {
        Self {
            buffer,
            offset: 0,
            size: vk::WHOLE_SIZE,
            dep,
        }
    }
    fn to_vk(self) -> vk::BufferMemoryBarrier2<'static> {
        vk::BufferMemoryBarrier2::default()
            .src_stage_mask(self.dep.src_stage)
            .src_access_mask(self.dep.src_access)
            .dst_stage_mask(self.dep.dst_stage)
            .dst_access_mask(self.dep.dst_access)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .buffer(self.buffer.raw())
            .offset(self.offset)
            .size(self.size)
    }
}

/// How an attachment starts.
#[derive(Clone, Copy)]
pub enum AttachmentLoad {
    Load,
    Clear(vk::ClearValue),
    DontCare,
}

impl AttachmentLoad {
    /// Clear a colour attachment to float values.
    #[must_use]
    pub fn clear_color(c: [f32; 4]) -> Self {
        Self::Clear(vk::ClearValue {
            color: vk::ClearColorValue { float32: c },
        })
    }
    /// Clear a depth/stencil attachment.
    #[must_use]
    pub fn clear_depth(depth: f32, stencil: u32) -> Self {
        Self::Clear(vk::ClearValue {
            depth_stencil: vk::ClearDepthStencilValue { depth, stencil },
        })
    }
}

/// One attachment of a rendering instance.
#[derive(Clone, Copy)]
pub struct RenderingAttachment<'a> {
    pub view: &'a ImageView,
    pub layout: vk::ImageLayout,
    pub load: AttachmentLoad,
    pub store: vk::AttachmentStoreOp,
    /// Multisample resolve target, its layout and mode.
    pub resolve: Option<(&'a ImageView, vk::ImageLayout, vk::ResolveModeFlags)>,
}

impl<'a> RenderingAttachment<'a> {
    /// Colour attachment in `COLOR_ATTACHMENT_OPTIMAL`, stored.
    #[must_use]
    pub fn color(view: &'a ImageView, load: AttachmentLoad) -> Self {
        Self {
            view,
            layout: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            load,
            store: vk::AttachmentStoreOp::STORE,
            resolve: None,
        }
    }
    /// Depth (or depth/stencil) attachment in `DEPTH_STENCIL_ATTACHMENT_OPTIMAL`, stored.
    #[must_use]
    pub fn depth(view: &'a ImageView, load: AttachmentLoad) -> Self {
        Self {
            view,
            layout: vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
            load,
            store: vk::AttachmentStoreOp::STORE,
            resolve: None,
        }
    }
    #[must_use]
    pub fn store(mut self, op: vk::AttachmentStoreOp) -> Self {
        self.store = op;
        self
    }
    #[must_use]
    pub fn resolve_to(
        mut self,
        view: &'a ImageView,
        layout: vk::ImageLayout,
        mode: vk::ResolveModeFlags,
    ) -> Self {
        self.resolve = Some((view, layout, mode));
        self
    }
    fn to_vk(self) -> vk::RenderingAttachmentInfo<'static> {
        let (load, clear) = match self.load {
            AttachmentLoad::Load => (vk::AttachmentLoadOp::LOAD, vk::ClearValue::default()),
            AttachmentLoad::Clear(v) => (vk::AttachmentLoadOp::CLEAR, v),
            AttachmentLoad::DontCare => {
                (vk::AttachmentLoadOp::DONT_CARE, vk::ClearValue::default())
            }
        };
        let mut a = vk::RenderingAttachmentInfo::default()
            .image_view(self.view.raw())
            .image_layout(self.layout)
            .load_op(load)
            .store_op(self.store)
            .clear_value(clear);
        if let Some((v, l, m)) = self.resolve {
            a = a
                .resolve_image_view(v.raw())
                .resolve_image_layout(l)
                .resolve_mode(m);
        }
        a
    }
}

/// A dynamic-rendering instance.
#[derive(Clone, Copy)]
pub struct RenderingDesc<'a> {
    pub area: vk::Rect2D,
    pub layers: u32,
    pub colors: &'a [RenderingAttachment<'a>],
    pub depth: Option<RenderingAttachment<'a>>,
    pub stencil: Option<RenderingAttachment<'a>>,
    /// The body is recorded in secondary command buffers ([`Recorder::execute`] only).
    pub secondary_contents: bool,
    /// The instance is suspended at its end (resumed by a later `resuming` instance).
    pub suspending: bool,
    pub resuming: bool,
}

impl<'a> RenderingDesc<'a> {
    /// Renders into `colors` over `extent` from the origin, one layer.
    #[must_use]
    pub fn new(extent: vk::Extent2D, colors: &'a [RenderingAttachment<'a>]) -> Self {
        Self {
            area: vk::Rect2D {
                offset: vk::Offset2D::default(),
                extent,
            },
            layers: 1,
            colors,
            depth: None,
            stencil: None,
            secondary_contents: false,
            suspending: false,
            resuming: false,
        }
    }
    #[must_use]
    pub fn depth(mut self, a: RenderingAttachment<'a>) -> Self {
        self.depth = Some(a);
        self
    }
    #[must_use]
    pub fn stencil(mut self, a: RenderingAttachment<'a>) -> Self {
        self.stencil = Some(a);
        self
    }
    #[must_use]
    pub fn secondaries(mut self) -> Self {
        self.secondary_contents = true;
        self
    }
}

const MAX_COLORS: usize = 8;
const STACK: usize = 16;
/// Push descriptors per [`Recorder::push_descriptor_slice`] call.
pub const MAX_PUSH_SLICE: usize = 32;
/// Sets per [`Recorder::bind_descriptor_sets`] call.
pub const MAX_BIND_SETS: usize = 8;
/// Vertex buffers per [`Recorder::bind_vertex_buffers`] call.
pub const MAX_VERTEX_BUFFERS: usize = 16;

/// Maps `src` through `f` into a stack array (heap beyond [`STACK`] entries) and hands the
/// result to `k`. Used by per-pass helpers (barriers, copies), not per draw.
fn mapped<T, U: Copy + Default, R>(src: &[T], f: impl Fn(&T) -> U, k: impl FnOnce(&[U]) -> R) -> R {
    if src.len() <= STACK {
        let mut a = [U::default(); STACK];
        for (d, s) in a.iter_mut().zip(src) {
            *d = f(s);
        }
        k(&a[..src.len()])
    } else {
        let v: Vec<U> = src.iter().map(f).collect();
        k(&v)
    }
}

fn need(img: &Image, usage: vk::ImageUsageFlags, what: &'static str) -> Result<(), VkError> {
    if img.usage().contains(usage) {
        Ok(())
    } else {
        Err(VkError::Misuse(what))
    }
}

fn need_src(img: &Image) -> Result<(), VkError> {
    need(
        img,
        vk::ImageUsageFlags::TRANSFER_SRC,
        "source image lacks TRANSFER_SRC usage",
    )
}

fn need_dst(img: &Image) -> Result<(), VkError> {
    need(
        img,
        vk::ImageUsageFlags::TRANSFER_DST,
        "destination image lacks TRANSFER_DST usage",
    )
}

fn layout_ok_dst(l: vk::ImageLayout) -> bool {
    matches!(
        l,
        vk::ImageLayout::TRANSFER_DST_OPTIMAL
            | vk::ImageLayout::GENERAL
            | vk::ImageLayout::SHARED_PRESENT_KHR
    )
}

fn layout_ok_src(l: vk::ImageLayout) -> bool {
    matches!(
        l,
        vk::ImageLayout::TRANSFER_SRC_OPTIMAL
            | vk::ImageLayout::GENERAL
            | vk::ImageLayout::SHARED_PRESENT_KHR
    )
}

/// Bytes of `buffer` a buffer<->image region touches, from its offset (checked arithmetic).
fn region_bytes(img: &Image, r: &vk::BufferImageCopy) -> Result<u64, VkError> {
    let aspect = r.image_subresource.aspect_mask;
    let b = format::block_info(img.format(), aspect).ok_or_else(|| {
        VkError::Unsupported(format!(
            "buffer/image copy of {:?} aspect {aspect:?}",
            img.format()
        ))
    })?;
    let e = r.image_extent;
    let row_texels = if r.buffer_row_length == 0 {
        e.width
    } else {
        r.buffer_row_length
    };
    let img_rows = if r.buffer_image_height == 0 {
        e.height
    } else {
        r.buffer_image_height
    };
    if row_texels < e.width || img_rows < e.height {
        return Err(VkError::Misuse(
            "buffer row length / image height below the extent",
        ));
    }
    let (bw, bh, bb) = (u64::from(b.width), u64::from(b.height), u64::from(b.bytes));
    let row_pitch = u64::from(row_texels).div_ceil(bw) * bb;
    let slice_pitch = u64::from(img_rows).div_ceil(bh) * row_pitch;
    let slices = u64::from(e.depth) * u64::from(r.image_subresource.layer_count.max(1));
    let rows = u64::from(e.height).div_ceil(bh);
    let last_row = u64::from(e.width).div_ceil(bw) * bb;
    let align = if aspect == vk::ImageAspectFlags::COLOR {
        bb
    } else {
        4
    };
    if r.buffer_offset % align != 0 {
        return Err(VkError::Misuse(
            "buffer offset not aligned to the texel block",
        ));
    }
    (slices - 1)
        .checked_mul(slice_pitch)
        .and_then(|x| x.checked_add((rows - 1) * row_pitch))
        .and_then(|x| x.checked_add(last_row))
        .ok_or(VkError::Misuse("copy region size overflows"))
}

fn check_buffer_image(
    buf: &Buffer,
    img: &Image,
    regions: &[vk::BufferImageCopy],
) -> Result<(), VkError> {
    for r in regions {
        let a = r.image_subresource.aspect_mask;
        if a.as_raw().count_ones() != 1 {
            return Err(VkError::Misuse("buffer/image copies take one aspect"));
        }
        img.check_layers(&r.image_subresource)?;
        img.check_region(
            r.image_subresource.mip_level,
            r.image_offset,
            r.image_extent,
        )?;
        let len = region_bytes(img, r)?;
        indirect::check_buffer_range("buffer/image copy", r.buffer_offset, len, buf.size())?;
    }
    Ok(())
}

impl Recorder<'_> {
    // ---------------------------------------------------------------- barriers

    /// One synchronization2 barrier call with global, buffer and image barriers. Image ranges
    /// are checked against the images.
    pub fn barrier(
        &mut self,
        memory: &[MemoryDependency],
        buffers: &[BufferBarrier<'_>],
        images: &[ImageBarrier<'_>],
    ) -> Result<(), VkError> {
        for b in images {
            if let Some(r) = &b.range {
                b.image.check_range(r)?;
            }
        }
        for b in buffers {
            if b.size != vk::WHOLE_SIZE {
                indirect::check_buffer_range("buffer barrier", b.offset, b.size, b.buffer.size())?;
            } else if b.offset >= b.buffer.size() {
                return Err(VkError::Misuse("buffer barrier offset outside the buffer"));
            }
        }
        let raw = self.raw;
        let dev = self.d();
        mapped(
            memory,
            |m| {
                vk::MemoryBarrier2::default()
                    .src_stage_mask(m.src_stage)
                    .src_access_mask(m.src_access)
                    .dst_stage_mask(m.dst_stage)
                    .dst_access_mask(m.dst_access)
            },
            |mb| {
                mapped(
                    buffers,
                    |b| b.to_vk(),
                    |bb| {
                        mapped(
                            images,
                            |i| i.to_vk(),
                            |ib| {
                                let di = vk::DependencyInfo::default()
                                    .memory_barriers(mb)
                                    .buffer_memory_barriers(bb)
                                    .image_memory_barriers(ib);
                                // SAFETY: recording state; images and buffers are borrowed
                                // wrapper objects of this device; ranges checked above.
                                unsafe { dev.cmd_pipeline_barrier2(raw, &di) };
                            },
                        );
                    },
                );
            },
        );
        self.commands += 1;
        Ok(())
    }

    /// Records a prebuilt dependency (for planners that build barrier sets themselves).
    ///
    /// # Safety
    /// Every handle in `info` must be a live object of this device that stays alive until the
    /// list completes, and ranges must be valid for their objects.
    pub unsafe fn barrier_raw(&mut self, info: &vk::DependencyInfo<'_>) {
        // SAFETY: caller contract; recording state.
        unsafe { self.d().cmd_pipeline_barrier2(self.raw, info) };
        self.commands += 1;
    }

    // ---------------------------------------------------------------- copies

    /// Buffer-to-buffer copies, every region range-checked on both sides.
    pub fn copy_buffer_regions(
        &mut self,
        src: &Buffer,
        dst: &Buffer,
        regions: &[vk::BufferCopy],
    ) -> Result<(), VkError> {
        self.outside_rendering("copy inside rendering")?;
        for r in regions {
            indirect::check_buffer_range("copy source", r.src_offset, r.size, src.size())?;
            indirect::check_buffer_range("copy destination", r.dst_offset, r.size, dst.size())?;
            if r.size == 0 {
                return Err(VkError::Misuse("zero-sized copy region"));
            }
        }
        if regions.is_empty() {
            return Ok(());
        }
        // SAFETY: recording state; ranges checked against both buffers.
        unsafe {
            self.d()
                .cmd_copy_buffer(self.raw, src.raw(), dst.raw(), regions)
        };
        self.commands += 1;
        Ok(())
    }

    /// Buffer-to-image copies (`dst_layout`: `TRANSFER_DST_OPTIMAL` or `GENERAL`). Subresources,
    /// regions and the buffer range each region reads (from the format's block size) are checked.
    pub fn copy_buffer_to_image(
        &mut self,
        src: &Buffer,
        dst: &Image,
        dst_layout: vk::ImageLayout,
        regions: &[vk::BufferImageCopy],
    ) -> Result<(), VkError> {
        self.outside_rendering("copy inside rendering")?;
        if !layout_ok_dst(dst_layout) {
            return Err(VkError::Misuse("copy destination layout"));
        }
        need_dst(dst)?;
        check_buffer_image(src, dst, regions)?;
        if regions.is_empty() {
            return Ok(());
        }
        // SAFETY: recording state; every region checked against the image and the buffer.
        unsafe {
            self.d()
                .cmd_copy_buffer_to_image(self.raw, src.raw(), dst.raw(), dst_layout, regions)
        };
        self.commands += 1;
        Ok(())
    }

    /// Image-to-buffer copies (`src_layout`: `TRANSFER_SRC_OPTIMAL` or `GENERAL`), checked.
    pub fn copy_image_to_buffer(
        &mut self,
        src: &Image,
        src_layout: vk::ImageLayout,
        dst: &Buffer,
        regions: &[vk::BufferImageCopy],
    ) -> Result<(), VkError> {
        self.outside_rendering("copy inside rendering")?;
        if !layout_ok_src(src_layout) {
            return Err(VkError::Misuse("copy source layout"));
        }
        need_src(src)?;
        check_buffer_image(dst, src, regions)?;
        if regions.is_empty() {
            return Ok(());
        }
        // SAFETY: recording state; every region checked against the image and the buffer.
        unsafe {
            self.d()
                .cmd_copy_image_to_buffer(self.raw, src.raw(), src_layout, dst.raw(), regions)
        };
        self.commands += 1;
        Ok(())
    }

    /// Image-to-image copies, subresources and regions checked on both sides.
    pub fn copy_image(
        &mut self,
        src: &Image,
        src_layout: vk::ImageLayout,
        dst: &Image,
        dst_layout: vk::ImageLayout,
        regions: &[vk::ImageCopy],
    ) -> Result<(), VkError> {
        self.outside_rendering("copy inside rendering")?;
        if !layout_ok_src(src_layout) || !layout_ok_dst(dst_layout) {
            return Err(VkError::Misuse("copy layouts"));
        }
        need_src(src)?;
        need_dst(dst)?;
        for r in regions {
            src.check_layers(&r.src_subresource)?;
            dst.check_layers(&r.dst_subresource)?;
            src.check_region(r.src_subresource.mip_level, r.src_offset, r.extent)?;
            let bs = format::block_info(src.format(), r.src_subresource.aspect_mask);
            let bd = format::block_info(dst.format(), r.dst_subresource.aspect_mask);
            // The destination extent is in its own blocks when the formats' blocks differ.
            let de = match (bs, bd) {
                (Some(s), Some(d)) if (s.width, s.height) != (d.width, d.height) => vk::Extent3D {
                    width: r.extent.width.div_ceil(s.width) * d.width,
                    height: r.extent.height.div_ceil(s.height) * d.height,
                    depth: r.extent.depth,
                },
                _ => r.extent,
            };
            dst.check_region(r.dst_subresource.mip_level, r.dst_offset, de)?;
        }
        if regions.is_empty() {
            return Ok(());
        }
        // SAFETY: recording state; regions checked against both images.
        unsafe {
            self.d().cmd_copy_image(
                self.raw,
                src.raw(),
                src_layout,
                dst.raw(),
                dst_layout,
                regions,
            )
        };
        self.commands += 1;
        Ok(())
    }

    /// Scaled/converted blits. Offsets are checked against the mip extents. Check
    /// [`crate::FormatSupport::blit_src`]/`blit_dst` first for the formats.
    pub fn blit_image(
        &mut self,
        src: &Image,
        src_layout: vk::ImageLayout,
        dst: &Image,
        dst_layout: vk::ImageLayout,
        regions: &[vk::ImageBlit],
        filter: vk::Filter,
    ) -> Result<(), VkError> {
        self.outside_rendering("blit inside rendering")?;
        if !layout_ok_src(src_layout) || !layout_ok_dst(dst_layout) {
            return Err(VkError::Misuse("blit layouts"));
        }
        need_src(src)?;
        need_dst(dst)?;
        let inside = |img: &Image, mip: u32, o: &[vk::Offset3D; 2]| {
            let m = img.mip_extent(mip);
            o.iter().all(|p| {
                p.x >= 0
                    && p.y >= 0
                    && p.z >= 0
                    && p.x as u32 <= m.width
                    && p.y as u32 <= m.height
                    && p.z as u32 <= m.depth
            })
        };
        for r in regions {
            src.check_layers(&r.src_subresource)?;
            dst.check_layers(&r.dst_subresource)?;
            if !inside(src, r.src_subresource.mip_level, &r.src_offsets)
                || !inside(dst, r.dst_subresource.mip_level, &r.dst_offsets)
            {
                return Err(VkError::Misuse("blit offsets outside the mip level"));
            }
        }
        if regions.is_empty() {
            return Ok(());
        }
        // SAFETY: recording state; regions checked against both images.
        unsafe {
            self.d().cmd_blit_image(
                self.raw,
                src.raw(),
                src_layout,
                dst.raw(),
                dst_layout,
                regions,
                filter,
            )
        };
        self.commands += 1;
        Ok(())
    }

    /// Multisample resolves (source multisampled, destination single-sampled), checked.
    pub fn resolve_image(
        &mut self,
        src: &Image,
        src_layout: vk::ImageLayout,
        dst: &Image,
        dst_layout: vk::ImageLayout,
        regions: &[vk::ImageResolve],
    ) -> Result<(), VkError> {
        self.outside_rendering("resolve inside rendering")?;
        if src.samples() == vk::SampleCountFlags::TYPE_1
            || dst.samples() != vk::SampleCountFlags::TYPE_1
        {
            return Err(VkError::Misuse(
                "resolve needs a multisampled source and a single-sampled destination",
            ));
        }
        if !layout_ok_src(src_layout) || !layout_ok_dst(dst_layout) {
            return Err(VkError::Misuse("resolve layouts"));
        }
        need_src(src)?;
        need_dst(dst)?;
        for r in regions {
            src.check_layers(&r.src_subresource)?;
            dst.check_layers(&r.dst_subresource)?;
            src.check_region(r.src_subresource.mip_level, r.src_offset, r.extent)?;
            dst.check_region(r.dst_subresource.mip_level, r.dst_offset, r.extent)?;
        }
        if regions.is_empty() {
            return Ok(());
        }
        // SAFETY: recording state; regions checked against both images.
        unsafe {
            self.d().cmd_resolve_image(
                self.raw,
                src.raw(),
                src_layout,
                dst.raw(),
                dst_layout,
                regions,
            )
        };
        self.commands += 1;
        Ok(())
    }

    // ---------------------------------------------------------------- clears

    /// Clears colour subresources (outside rendering; layout `TRANSFER_DST_OPTIMAL`/`GENERAL`).
    pub fn clear_color_image(
        &mut self,
        image: &Image,
        layout: vk::ImageLayout,
        value: vk::ClearColorValue,
        ranges: &[vk::ImageSubresourceRange],
    ) -> Result<(), VkError> {
        self.outside_rendering("clear inside rendering")?;
        if !layout_ok_dst(layout) {
            return Err(VkError::Misuse("clear layout"));
        }
        need_dst(image)?;
        for r in ranges {
            image.check_range(r)?;
            if r.aspect_mask != vk::ImageAspectFlags::COLOR {
                return Err(VkError::Misuse("colour clear of a non-colour aspect"));
            }
        }
        // SAFETY: recording state; ranges checked against the image.
        unsafe {
            self.d()
                .cmd_clear_color_image(self.raw, image.raw(), layout, &value, ranges)
        };
        self.commands += 1;
        Ok(())
    }

    /// Clears depth/stencil subresources (outside rendering).
    pub fn clear_depth_stencil_image(
        &mut self,
        image: &Image,
        layout: vk::ImageLayout,
        value: vk::ClearDepthStencilValue,
        ranges: &[vk::ImageSubresourceRange],
    ) -> Result<(), VkError> {
        self.outside_rendering("clear inside rendering")?;
        if !layout_ok_dst(layout) {
            return Err(VkError::Misuse("clear layout"));
        }
        need_dst(image)?;
        for r in ranges {
            image.check_range(r)?;
            if r.aspect_mask.contains(vk::ImageAspectFlags::COLOR) {
                return Err(VkError::Misuse("depth clear of a colour aspect"));
            }
        }
        // SAFETY: recording state; ranges checked against the image.
        unsafe {
            self.d()
                .cmd_clear_depth_stencil_image(self.raw, image.raw(), layout, &value, ranges)
        };
        self.commands += 1;
        Ok(())
    }

    /// Clears regions of the current rendering's attachments (inside rendering).
    pub fn clear_attachments(
        &mut self,
        attachments: &[vk::ClearAttachment],
        rects: &[vk::ClearRect],
    ) -> Result<(), VkError> {
        self.inside_rendering("clear_attachments outside rendering")?;
        // SAFETY: recording state inside rendering; plain values.
        unsafe { self.d().cmd_clear_attachments(self.raw, attachments, rects) };
        self.commands += 1;
        Ok(())
    }

    // ---------------------------------------------------------------- descriptors

    /// Pushes `N` descriptors into the layout's push-descriptor set `set`. Builds the write
    /// structs on the stack (exactly `N`), checks buffer ranges and alignment: O(N), no
    /// allocation.
    #[inline(always)]
    pub fn push_descriptors<const N: usize>(
        &mut self,
        bind_point: vk::PipelineBindPoint,
        layout: &Layout,
        set: u32,
        ds: &[Descriptor<'_>; N],
    ) -> Result<(), VkError> {
        if layout.push_set != Some(set) {
            return Err(VkError::Misuse(
                "set is not the layout's push-descriptor set",
            ));
        }
        let lim = &self.caps().limits;
        let (ua, sa) = (
            lim.min_uniform_buffer_offset_alignment,
            lim.min_storage_buffer_offset_alignment,
        );
        // The writes point straight at the infos inside `ds` (borrowed for the whole call)
        // and are built in place without zero-initialisation, checking as they go.
        let mut writes: [std::mem::MaybeUninit<vk::WriteDescriptorSet<'_>>; N] =
            [const { std::mem::MaybeUninit::uninit() }; N];
        let mut good = true;
        for d in ds {
            good &= d.ok_with(ua, sa);
        }
        if !good {
            for d in ds {
                d.check_with(ua, sa)?;
            }
        }
        let infos: [InfoSlot; N] = std::array::from_fn(|i| ds[i].info);
        for i in 0..N {
            writes[i].write(ds[i].write_for(&infos[i]));
        }
        // SAFETY: the loop initialised all N writes (an error returns before this point);
        // MaybeUninit<T> has T's layout. The infos they point at are in `ds`, borrowed until
        // after the call below.
        let w: &[vk::WriteDescriptorSet<'_>] =
            unsafe { std::slice::from_raw_parts(writes.as_ptr().cast(), N) };
        self.push_writes(bind_point, layout, set, w)
    }

    /// As [`Recorder::push_descriptors`] for a runtime count (at most [`MAX_PUSH_SLICE`]).
    pub fn push_descriptor_slice(
        &mut self,
        bind_point: vk::PipelineBindPoint,
        layout: &Layout,
        set: u32,
        ds: &[Descriptor<'_>],
    ) -> Result<(), VkError> {
        if layout.push_set != Some(set) {
            return Err(VkError::Misuse(
                "set is not the layout's push-descriptor set",
            ));
        }
        if ds.len() > MAX_PUSH_SLICE {
            return Err(VkError::Misuse("too many push descriptors in one call"));
        }
        let caps = self.caps();
        for d in ds {
            d.check(caps)?;
        }
        let mut infos = [InfoSlot {
            buffer: vk::DescriptorBufferInfo::default(),
        }; MAX_PUSH_SLICE];
        for (s, d) in infos.iter_mut().zip(ds) {
            *s = d.info;
        }
        let w: [vk::WriteDescriptorSet<'_>; MAX_PUSH_SLICE] = std::array::from_fn(|i| {
            ds.get(i)
                .map_or_else(vk::WriteDescriptorSet::default, |d| d.write_for(&infos[i]))
        });
        self.push_writes(bind_point, layout, set, &w[..ds.len()])
    }

    #[inline(always)]
    fn push_writes(
        &mut self,
        bind_point: vk::PipelineBindPoint,
        layout: &Layout,
        set: u32,
        w: &[vk::WriteDescriptorSet<'_>],
    ) -> Result<(), VkError> {
        let pd = self
            .shared()
            .push_descriptor
            .as_ref()
            .ok_or_else(|| VkError::Unsupported("push descriptors".into()))?;
        // SAFETY: recording state; `set` is the layout's push-descriptor set; every write
        // names a borrowed, live wrapper object (checked ranges); the info arrays outlive the call.
        unsafe { pd.cmd_push_descriptor_set(self.raw, bind_point, layout.raw, set, w) };
        self.commands += 1;
        Ok(())
    }

    /// Binds descriptor sets starting at `first_set` (at most [`MAX_BIND_SETS`]).
    #[inline]
    pub fn bind_descriptor_sets(
        &mut self,
        bind_point: vk::PipelineBindPoint,
        layout: &Layout,
        first_set: u32,
        sets: &[&DescriptorSet],
        dynamic_offsets: &[u32],
    ) -> Result<(), VkError> {
        let n = sets.len();
        if n > MAX_BIND_SETS
            || (first_set as usize)
                .checked_add(n)
                .is_none_or(|e| e > layout.sets().len())
        {
            return Err(VkError::Misuse("descriptor sets outside the layout"));
        }
        let mut raws = [vk::DescriptorSet::null(); MAX_BIND_SETS];
        for (r, s) in raws.iter_mut().zip(sets) {
            *r = s.raw();
        }
        // SAFETY: recording state; sets are borrowed live wrapper objects; index range checked.
        unsafe {
            self.d().cmd_bind_descriptor_sets(
                self.raw,
                bind_point,
                layout.raw,
                first_set,
                &raws[..n],
                dynamic_offsets,
            )
        };
        self.commands += 1;
        Ok(())
    }

    /// Push constants for explicit stages (checked against the layout's ranges).
    #[inline]
    pub fn push_constants_stages(
        &mut self,
        layout: &Layout,
        stages: vk::ShaderStageFlags,
        offset: u32,
        bytes: &[u8],
    ) -> Result<(), VkError> {
        let len = u32::try_from(bytes.len()).unwrap_or(u32::MAX);
        if !layout.push_ok(stages, offset, len) {
            return Err(VkError::OutOfBounds {
                what: "push constant range",
                offset: u64::from(offset),
                len: u64::from(len),
                size: u64::from(layout.push_size),
            });
        }
        // SAFETY: recording state; range and stages checked against the layout.
        unsafe {
            self.d()
                .cmd_push_constants(self.raw, layout.raw, stages, offset, bytes)
        };
        self.commands += 1;
        Ok(())
    }

    // ---------------------------------------------------------------- rendering

    /// Begins dynamic rendering with full load/store control (primary recorders only). The
    /// render area must lie inside every attachment.
    pub fn begin_rendering_with(&mut self, d: &RenderingDesc<'_>) -> Result<(), VkError> {
        if self.level != Level::Primary || self.in_rendering {
            return Err(VkError::Misuse(
                "begin_rendering needs a primary recorder outside rendering",
            ));
        }
        if d.colors.len() > MAX_COLORS
            || d.colors.len() > self.caps().limits.max_color_attachments as usize
        {
            return Err(VkError::Unsupported("colour attachment count".into()));
        }
        let a = d.area;
        let fits = |v: &ImageView| {
            let e = v.extent();
            a.offset.x >= 0
                && a.offset.y >= 0
                && u64::from(a.offset.x as u32) + u64::from(a.extent.width) <= u64::from(e.width)
                && u64::from(a.offset.y as u32) + u64::from(a.extent.height) <= u64::from(e.height)
        };
        let all = d
            .colors
            .iter()
            .chain(d.depth.iter())
            .chain(d.stencil.iter());
        for att in all {
            if !fits(att.view) || att.resolve.is_some_and(|(v, _, _)| !fits(v)) {
                return Err(VkError::Misuse("render area outside an attachment"));
            }
        }
        if a.extent.width == 0 || a.extent.height == 0 || d.layers == 0 {
            return Err(VkError::Misuse("empty render area"));
        }
        let mut colors = [vk::RenderingAttachmentInfo::default(); MAX_COLORS];
        for (c, s) in colors.iter_mut().zip(d.colors) {
            *c = s.to_vk();
        }
        let depth = d.depth.map(RenderingAttachment::to_vk);
        let stencil = d.stencil.map(RenderingAttachment::to_vk);
        let mut flags = vk::RenderingFlags::empty();
        if d.secondary_contents {
            flags |= vk::RenderingFlags::CONTENTS_SECONDARY_COMMAND_BUFFERS;
        }
        if d.suspending {
            flags |= vk::RenderingFlags::SUSPENDING;
        }
        if d.resuming {
            flags |= vk::RenderingFlags::RESUMING;
        }
        let mut info = vk::RenderingInfo::default()
            .render_area(a)
            .layer_count(d.layers)
            .color_attachments(&colors[..d.colors.len()])
            .flags(flags);
        if let Some(z) = &depth {
            info = info.depth_attachment(z);
        }
        if let Some(st) = &stencil {
            info = info.stencil_attachment(st);
        }
        // SAFETY: recording state outside rendering; views are borrowed live wrapper objects
        // and the area was checked against them.
        unsafe { self.d().cmd_begin_rendering(self.raw, &info) };
        self.commands += 1;
        self.in_rendering = true;
        Ok(())
    }

    // ---------------------------------------------------------------- dynamic state

    #[inline]
    pub fn set_viewports(&mut self, first: u32, v: &[vk::Viewport]) {
        // SAFETY: recording state; plain values.
        unsafe { self.d().cmd_set_viewport(self.raw, first, v) };
        self.commands += 1;
    }
    #[inline]
    pub fn set_scissors(&mut self, first: u32, r: &[vk::Rect2D]) {
        // SAFETY: recording state; plain values.
        unsafe { self.d().cmd_set_scissor(self.raw, first, r) };
        self.commands += 1;
    }
    #[inline]
    pub fn set_viewport(&mut self, v: vk::Viewport) {
        self.set_viewports(0, std::slice::from_ref(&v));
    }
    #[inline]
    pub fn set_scissor(&mut self, r: vk::Rect2D) {
        self.set_scissors(0, std::slice::from_ref(&r));
    }
    #[inline]
    pub fn set_line_width(&mut self, w: f32) {
        // SAFETY: recording state; plain value.
        unsafe { self.d().cmd_set_line_width(self.raw, w) };
        self.commands += 1;
    }
    #[inline]
    pub fn set_depth_bias(&mut self, constant: f32, clamp: f32, slope: f32) {
        // SAFETY: recording state; plain values.
        unsafe {
            self.d()
                .cmd_set_depth_bias(self.raw, constant, clamp, slope)
        };
        self.commands += 1;
    }
    #[inline]
    pub fn set_blend_constants(&mut self, c: [f32; 4]) {
        // SAFETY: recording state; plain values.
        unsafe { self.d().cmd_set_blend_constants(self.raw, &c) };
        self.commands += 1;
    }
    #[inline]
    pub fn set_depth_bounds(&mut self, min: f32, max: f32) {
        // SAFETY: recording state; plain values.
        unsafe { self.d().cmd_set_depth_bounds(self.raw, min, max) };
        self.commands += 1;
    }
    #[inline]
    pub fn set_stencil_compare_mask(&mut self, face: vk::StencilFaceFlags, mask: u32) {
        // SAFETY: recording state; plain values.
        unsafe { self.d().cmd_set_stencil_compare_mask(self.raw, face, mask) };
        self.commands += 1;
    }
    #[inline]
    pub fn set_stencil_write_mask(&mut self, face: vk::StencilFaceFlags, mask: u32) {
        // SAFETY: recording state; plain values.
        unsafe { self.d().cmd_set_stencil_write_mask(self.raw, face, mask) };
        self.commands += 1;
    }
    #[inline]
    pub fn set_stencil_reference(&mut self, face: vk::StencilFaceFlags, reference: u32) {
        // SAFETY: recording state; plain values.
        unsafe {
            self.d()
                .cmd_set_stencil_reference(self.raw, face, reference)
        };
        self.commands += 1;
    }
    #[inline]
    pub fn set_cull_mode(&mut self, m: vk::CullModeFlags) {
        // SAFETY: recording state; plain value (core 1.3 dynamic state).
        unsafe { self.d().cmd_set_cull_mode(self.raw, m) };
        self.commands += 1;
    }
    #[inline]
    pub fn set_front_face(&mut self, f: vk::FrontFace) {
        // SAFETY: as set_cull_mode.
        unsafe { self.d().cmd_set_front_face(self.raw, f) };
        self.commands += 1;
    }
    #[inline]
    pub fn set_primitive_topology(&mut self, t: vk::PrimitiveTopology) {
        // SAFETY: as set_cull_mode.
        unsafe { self.d().cmd_set_primitive_topology(self.raw, t) };
        self.commands += 1;
    }
    #[inline]
    pub fn set_depth_test_enable(&mut self, on: bool) {
        // SAFETY: as set_cull_mode.
        unsafe { self.d().cmd_set_depth_test_enable(self.raw, on) };
        self.commands += 1;
    }
    #[inline]
    pub fn set_depth_write_enable(&mut self, on: bool) {
        // SAFETY: as set_cull_mode.
        unsafe { self.d().cmd_set_depth_write_enable(self.raw, on) };
        self.commands += 1;
    }
    #[inline]
    pub fn set_depth_compare_op(&mut self, op: vk::CompareOp) {
        // SAFETY: as set_cull_mode.
        unsafe { self.d().cmd_set_depth_compare_op(self.raw, op) };
        self.commands += 1;
    }
    #[inline]
    pub fn set_depth_bounds_test_enable(&mut self, on: bool) {
        // SAFETY: as set_cull_mode.
        unsafe { self.d().cmd_set_depth_bounds_test_enable(self.raw, on) };
        self.commands += 1;
    }
    #[inline]
    pub fn set_stencil_test_enable(&mut self, on: bool) {
        // SAFETY: as set_cull_mode.
        unsafe { self.d().cmd_set_stencil_test_enable(self.raw, on) };
        self.commands += 1;
    }
    #[inline]
    pub fn set_stencil_op(
        &mut self,
        face: vk::StencilFaceFlags,
        fail: vk::StencilOp,
        pass: vk::StencilOp,
        depth_fail: vk::StencilOp,
        compare: vk::CompareOp,
    ) {
        // SAFETY: as set_cull_mode.
        unsafe {
            self.d()
                .cmd_set_stencil_op(self.raw, face, fail, pass, depth_fail, compare)
        };
        self.commands += 1;
    }
    #[inline]
    pub fn set_depth_bias_enable(&mut self, on: bool) {
        // SAFETY: as set_cull_mode.
        unsafe { self.d().cmd_set_depth_bias_enable(self.raw, on) };
        self.commands += 1;
    }
    #[inline]
    pub fn set_rasterizer_discard_enable(&mut self, on: bool) {
        // SAFETY: as set_cull_mode.
        unsafe { self.d().cmd_set_rasterizer_discard_enable(self.raw, on) };
        self.commands += 1;
    }
    #[inline]
    pub fn set_primitive_restart_enable(&mut self, on: bool) {
        // SAFETY: as set_cull_mode.
        unsafe { self.d().cmd_set_primitive_restart_enable(self.raw, on) };
        self.commands += 1;
    }

    // ---------------------------------------------------------------- vertex input, draws

    /// Binds vertex buffers from binding `first` (at most [`MAX_VERTEX_BUFFERS`]); offsets
    /// must lie inside their buffers.
    #[inline]
    pub fn bind_vertex_buffers(
        &mut self,
        first: u32,
        buffers: &[(&Buffer, u64)],
    ) -> Result<(), VkError> {
        let n = buffers.len();
        if n > MAX_VERTEX_BUFFERS {
            return Err(VkError::Misuse("too many vertex buffers in one call"));
        }
        let mut raws = [vk::Buffer::null(); MAX_VERTEX_BUFFERS];
        let mut offs = [0u64; MAX_VERTEX_BUFFERS];
        for (i, (b, o)) in buffers.iter().enumerate() {
            if *o >= b.size() {
                return Err(VkError::OutOfBounds {
                    what: "vertex buffer offset",
                    offset: *o,
                    len: 0,
                    size: b.size(),
                });
            }
            raws[i] = b.raw();
            offs[i] = *o;
        }
        // SAFETY: recording state; borrowed live buffers; offsets inside them.
        unsafe {
            self.d()
                .cmd_bind_vertex_buffers(self.raw, first, &raws[..n], &offs[..n])
        };
        self.commands += 1;
        Ok(())
    }

    /// Binds an index buffer; its capacity (indices from `offset`) is remembered for
    /// [`Recorder::draw_indexed`] range checks.
    #[inline]
    pub fn bind_index_buffer(
        &mut self,
        buffer: &Buffer,
        offset: u64,
        ty: vk::IndexType,
    ) -> Result<(), VkError> {
        let size = match ty {
            vk::IndexType::UINT16 => 2,
            vk::IndexType::UINT32 => 4,
            vk::IndexType::UINT8_EXT => 1,
            _ => return Err(VkError::Misuse("index type")),
        };
        if offset % size != 0 || offset >= buffer.size() {
            return Err(VkError::OutOfBounds {
                what: "index buffer offset",
                offset,
                len: size,
                size: buffer.size(),
            });
        }
        // SAFETY: recording state; borrowed live buffer; offset aligned and inside it.
        unsafe {
            self.d()
                .cmd_bind_index_buffer(self.raw, buffer.raw(), offset, ty)
        };
        self.index_capacity = Some((buffer.size() - offset) / size);
        self.commands += 1;
        Ok(())
    }

    /// An indexed draw; `first_index + index_count` is checked against the bound index buffer.
    #[inline]
    pub fn draw_indexed(
        &mut self,
        index_count: u32,
        instance_count: u32,
        first_index: u32,
        vertex_offset: i32,
        first_instance: u32,
    ) -> Result<(), VkError> {
        self.ready_draw()?;
        let cap = self
            .index_capacity
            .ok_or(VkError::Misuse("draw_indexed without an index buffer"))?;
        if u64::from(first_index) + u64::from(index_count) > cap {
            return Err(VkError::Indirect(
                indirect::IndirectViolation::RangeOutOfBounds {
                    what: "index".into(),
                    first: u64::from(first_index),
                    count: u64::from(index_count),
                    capacity: cap,
                },
            ));
        }
        // SAFETY: recording state; index range checked against the bound buffer.
        unsafe {
            self.d().cmd_draw_indexed(
                self.raw,
                index_count,
                instance_count,
                first_index,
                vertex_offset,
                first_instance,
            )
        };
        self.commands += 1;
        Ok(())
    }

    #[inline]
    fn max_draws(&self) -> u32 {
        if self.caps().enabled.multi_draw_indirect {
            self.caps().limits.max_draw_indirect_count
        } else {
            1
        }
    }

    /// An indexed indirect draw; the call is checked like [`Recorder::draw_indirect`].
    #[inline]
    pub fn draw_indexed_indirect(
        &mut self,
        buf: &Buffer,
        offset: u64,
        count: u32,
        stride: u32,
    ) -> Result<(), VkError> {
        if self.index_capacity.is_none() {
            return Err(VkError::Misuse(
                "draw_indexed_indirect without an index buffer",
            ));
        }
        indirect::check_indirect_call(
            buf.size(),
            offset,
            count,
            stride,
            indirect::DRAW_INDEXED_RECORD_SIZE,
            self.max_draws(),
        )?;
        // SAFETY: recording state; call range validated against the buffer.
        unsafe {
            self.d()
                .cmd_draw_indexed_indirect(self.raw, buf.raw(), offset, count, stride)
        };
        self.commands += 1;
        Ok(())
    }

    fn check_count(&self, count_buf: &Buffer, count_offset: u64) -> Result<(), VkError> {
        self.ready_draw()?;
        if !self.caps().enabled.draw_indirect_count {
            return Err(VkError::Unsupported("drawIndirectCount".into()));
        }
        if count_offset % 4 != 0 {
            return Err(VkError::Indirect(indirect::IndirectViolation::Misaligned {
                offset: count_offset,
            }));
        }
        indirect::check_buffer_range("indirect count", count_offset, 4, count_buf.size())
    }

    /// An indirect draw with a GPU-written count; every record up to `max_count` must fit.
    #[inline]
    pub fn draw_indirect_count(
        &mut self,
        buf: &Buffer,
        offset: u64,
        count_buf: &Buffer,
        count_offset: u64,
        max_count: u32,
        stride: u32,
    ) -> Result<(), VkError> {
        self.check_count(count_buf, count_offset)?;
        indirect::check_indirect_call(
            buf.size(),
            offset,
            max_count,
            stride.max(indirect::DRAW_RECORD_SIZE),
            indirect::DRAW_RECORD_SIZE,
            self.caps().limits.max_draw_indirect_count,
        )?;
        // SAFETY: recording state; record and count ranges validated against the buffers.
        unsafe {
            self.d().cmd_draw_indirect_count(
                self.raw,
                buf.raw(),
                offset,
                count_buf.raw(),
                count_offset,
                max_count,
                stride,
            )
        };
        self.commands += 1;
        Ok(())
    }

    /// An indexed indirect draw with a GPU-written count.
    #[inline]
    pub fn draw_indexed_indirect_count(
        &mut self,
        buf: &Buffer,
        offset: u64,
        count_buf: &Buffer,
        count_offset: u64,
        max_count: u32,
        stride: u32,
    ) -> Result<(), VkError> {
        if self.index_capacity.is_none() {
            return Err(VkError::Misuse("indexed draw without an index buffer"));
        }
        self.check_count(count_buf, count_offset)?;
        indirect::check_indirect_call(
            buf.size(),
            offset,
            max_count,
            stride.max(indirect::DRAW_INDEXED_RECORD_SIZE),
            indirect::DRAW_INDEXED_RECORD_SIZE,
            self.caps().limits.max_draw_indirect_count,
        )?;
        // SAFETY: recording state; record and count ranges validated against the buffers.
        unsafe {
            self.d().cmd_draw_indexed_indirect_count(
                self.raw,
                buf.raw(),
                offset,
                count_buf.raw(),
                count_offset,
                max_count,
                stride,
            )
        };
        self.commands += 1;
        Ok(())
    }

    /// A mesh-shader draw (`VK_EXT_mesh_shader`), group counts checked against nothing but
    /// the pipeline binding (limits are the pipeline's).
    #[inline]
    pub fn draw_mesh_tasks(&mut self, x: u32, y: u32, z: u32) -> Result<(), VkError> {
        self.ready_draw()?;
        let m = self
            .shared()
            .mesh_fn
            .as_ref()
            .ok_or_else(|| VkError::Unsupported("VK_EXT_mesh_shader".into()))?;
        // SAFETY: recording state inside rendering with a pipeline bound; plain values.
        unsafe { m.cmd_draw_mesh_tasks(self.raw, x, y, z) };
        self.commands += 1;
        Ok(())
    }

    /// An indirect mesh-shader draw; the call (12-byte records) is checked like
    /// [`Recorder::draw_indirect`]. Note: task+mesh indirect draws have hung RADV before; the
    /// wrapper's tests do not exercise them.
    #[inline]
    pub fn draw_mesh_tasks_indirect(
        &mut self,
        buf: &Buffer,
        offset: u64,
        count: u32,
        stride: u32,
    ) -> Result<(), VkError> {
        self.ready_draw()?;
        indirect::check_indirect_call(
            buf.size(),
            offset,
            count,
            stride,
            indirect::DISPATCH_RECORD_SIZE,
            self.max_draws(),
        )?;
        let m = self
            .shared()
            .mesh_fn
            .as_ref()
            .ok_or_else(|| VkError::Unsupported("VK_EXT_mesh_shader".into()))?;
        // SAFETY: recording state inside rendering with a pipeline bound; call range checked.
        unsafe { m.cmd_draw_mesh_tasks_indirect(self.raw, buf.raw(), offset, count, stride) };
        self.commands += 1;
        Ok(())
    }

    /// An indirect dispatch; the 12-byte record must lie inside the buffer, 4-aligned. The
    /// record contents are the producer's responsibility (validate CPU-written records with
    /// [`crate::indirect::validate_dispatch`], clamp GPU-written ones in the producer).
    #[inline]
    pub fn dispatch_indirect(&mut self, buf: &Buffer, offset: u64) -> Result<(), VkError> {
        self.ready_dispatch()?;
        indirect::check_indirect_call(
            buf.size(),
            offset,
            1,
            indirect::DISPATCH_RECORD_SIZE,
            indirect::DISPATCH_RECORD_SIZE,
            1,
        )?;
        // SAFETY: recording state; record range validated against the buffer.
        unsafe { self.d().cmd_dispatch_indirect(self.raw, buf.raw(), offset) };
        self.commands += 1;
        Ok(())
    }
}
