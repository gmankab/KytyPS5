//! The GPU side of the scale/convert step, recorded into a caller's command buffer.
//!
//! This module calls Vulkan directly through `psvi-vk`'s raw device because the wrapper does not
//! (yet) cover blits, samplers, descriptor-set layouts, blending or images of arbitrary formats
//! (requested from its owner; see the crate README section in `lib.rs`). It is the only place in
//! this crate with `unsafe`; every block states its contract. Objects borrow the [`Context`], so
//! they cannot outlive the device.

#![allow(unsafe_code)]

use std::collections::HashMap;
use std::sync::Mutex;
use std::time::Duration;

use ash::vk;
use psvi_vk::{Batch, Buffer, BufferDesc, CommandPool, Context, MemoryClass};

use crate::PresentError;
use crate::fit::{Filter, target_rect};
use crate::format::needs_draw;
use crate::oracle::{bytes_per_pixel, shader_flags};
use crate::params::PresentParams;

const VERT: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/present.vert.spv"));
const FRAG: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/present.frag.spv"));

/// Whether the conversion shaders were compiled (glslc present at build time).
pub fn shaders_available() -> bool {
    !VERT.is_empty() && !FRAG.is_empty()
}

fn vk_err(what: &'static str) -> impl Fn(vk::Result) -> PresentError {
    move |r| PresentError::Vulkan(what, r)
}

fn color_range() -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange {
        aspect_mask: vk::ImageAspectFlags::COLOR,
        base_mip_level: 0,
        level_count: 1,
        base_array_layer: 0,
        layer_count: 1,
    }
}

fn layers() -> vk::ImageSubresourceLayers {
    vk::ImageSubresourceLayers {
        aspect_mask: vk::ImageAspectFlags::COLOR,
        mip_level: 0,
        base_array_layer: 0,
        layer_count: 1,
    }
}

/// Stage and access a layout is used with here (for barriers).
fn usage_of(layout: vk::ImageLayout) -> (vk::PipelineStageFlags2, vk::AccessFlags2) {
    use vk::{AccessFlags2 as A, ImageLayout as L, PipelineStageFlags2 as S};
    match layout {
        L::UNDEFINED => (S::TOP_OF_PIPE, A::NONE),
        L::TRANSFER_SRC_OPTIMAL => (S::ALL_TRANSFER, A::TRANSFER_READ),
        L::TRANSFER_DST_OPTIMAL => (S::ALL_TRANSFER, A::TRANSFER_WRITE),
        L::SHADER_READ_ONLY_OPTIMAL => (S::FRAGMENT_SHADER, A::SHADER_SAMPLED_READ),
        L::COLOR_ATTACHMENT_OPTIMAL => (
            S::COLOR_ATTACHMENT_OUTPUT,
            A::COLOR_ATTACHMENT_WRITE | A::COLOR_ATTACHMENT_READ,
        ),
        // Presentation engine reads happen after the semaphore; no access mask needed.
        L::PRESENT_SRC_KHR => (S::NONE, A::NONE),
        _ => (S::ALL_COMMANDS, A::MEMORY_READ | A::MEMORY_WRITE),
    }
}

/// Records one layout transition (full colour subresource).
fn transition(
    d: &ash::Device,
    cmd: vk::CommandBuffer,
    image: vk::Image,
    old: vk::ImageLayout,
    new: vk::ImageLayout,
) {
    let (ss, sa) = usage_of(old);
    let (ds, da) = usage_of(new);
    // Writes before the transition must be made available even when the old layout is
    // UNDEFINED (nothing to wait for) or the same as the new one.
    let b = [vk::ImageMemoryBarrier2::default()
        .src_stage_mask(if ss == vk::PipelineStageFlags2::NONE {
            vk::PipelineStageFlags2::ALL_COMMANDS
        } else {
            ss
        })
        .src_access_mask(sa)
        .dst_stage_mask(if ds == vk::PipelineStageFlags2::NONE {
            vk::PipelineStageFlags2::ALL_COMMANDS
        } else {
            ds
        })
        .dst_access_mask(da)
        .old_layout(old)
        .new_layout(new)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(image)
        .subresource_range(color_range())];
    let di = vk::DependencyInfo::default().image_memory_barriers(&b);
    // SAFETY: `cmd` is in the recording state (caller contract), `image` belongs to `d`, the
    // barrier array is a local that outlives the call.
    unsafe { d.cmd_pipeline_barrier2(cmd, &di) };
}

/// A 2D image of any presenter format with its memory and view (display buffers in tests,
/// intermediate frames). Borrowing the context keeps the device alive.
pub struct HostImage<'a> {
    ctx: &'a Context,
    image: vk::Image,
    view: vk::ImageView,
    memory: vk::DeviceMemory,
    format: vk::Format,
    extent: vk::Extent2D,
}

impl<'a> HostImage<'a> {
    /// Usage: transfer source and destination, sampled, and colour attachment when `attachment`.
    pub fn new(
        ctx: &'a Context,
        name: &str,
        format: vk::Format,
        extent: vk::Extent2D,
        attachment: bool,
    ) -> Result<Self, PresentError> {
        if bytes_per_pixel(format).is_none() {
            return Err(PresentError::UnsupportedFormat(format));
        }
        if extent.width == 0 || extent.height == 0 || extent.width > 16384 || extent.height > 16384
        {
            return Err(PresentError::Misuse("image extent out of range"));
        }
        let d = ctx.raw_device();
        let mut usage = vk::ImageUsageFlags::TRANSFER_SRC
            | vk::ImageUsageFlags::TRANSFER_DST
            | vk::ImageUsageFlags::SAMPLED;
        if attachment {
            usage |= vk::ImageUsageFlags::COLOR_ATTACHMENT;
        }
        let ci = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(format)
            .extent(vk::Extent3D {
                width: extent.width,
                height: extent.height,
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(usage)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        // SAFETY: valid device, local create info.
        let image = unsafe { d.create_image(&ci, None) }.map_err(vk_err("vkCreateImage"))?;
        // SAFETY: image just created on this device.
        let req = unsafe { d.get_image_memory_requirements(image) };
        // The wrapper's allocator is not reachable from outside psvi-vk: the first device-local
        // memory type the image accepts. Requested: an arbitrary-format image constructor in
        // psvi-vk.
        let type_index =
            psvi_vk::device_local_type_index(req.memory_type_bits, &ctx.memory_type_flags());
        let ai = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(type_index);
        // SAFETY: valid device; size and type come from the image's requirements.
        let memory = match unsafe { d.allocate_memory(&ai, None) } {
            Ok(m) => m,
            Err(e) => {
                // SAFETY: unused image of this device.
                unsafe { d.destroy_image(image, None) };
                return Err(PresentError::Vulkan("vkAllocateMemory", e));
            }
        };
        let mut me = Self {
            ctx,
            image,
            view: vk::ImageView::null(),
            memory,
            format,
            extent,
        };
        // SAFETY: memory satisfies the requirements (size, type bit), offset 0.
        unsafe { d.bind_image_memory(image, memory, 0) }.map_err(vk_err("vkBindImageMemory"))?;
        let vci = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(format)
            .subresource_range(color_range());
        // SAFETY: image bound to memory; local create info.
        me.view =
            unsafe { d.create_image_view(&vci, None) }.map_err(vk_err("vkCreateImageView"))?;
        ctx.name_object(image, name);
        Ok(me)
    }

    pub fn image(&self) -> vk::Image {
        self.image
    }
    pub fn view(&self) -> vk::ImageView {
        self.view
    }
    pub fn format(&self) -> vk::Format {
        self.format
    }
    pub fn extent(&self) -> vk::Extent2D {
        self.extent
    }

    fn byte_size(&self) -> u64 {
        u64::from(self.extent.width)
            * u64::from(self.extent.height)
            * bytes_per_pixel(self.format).unwrap_or(4) as u64
    }

    /// Fills the image from tightly packed pixels (blocking; tools and tests) and leaves it in
    /// `final_layout`.
    pub fn upload(
        &self,
        pool: &mut CommandPool,
        pixels: &[u8],
        final_layout: vk::ImageLayout,
    ) -> Result<(), PresentError> {
        if pixels.len() as u64 != self.byte_size() {
            return Err(PresentError::Misuse("upload size does not match the image"));
        }
        let mut staging = Buffer::new(
            self.ctx,
            &BufferDesc {
                name: "psvi-present.upload",
                size: self.byte_size(),
                usage: vk::BufferUsageFlags::TRANSFER_SRC,
                class: MemoryClass::Upload,
            },
        )?;
        staging.write(0, pixels)?;
        let d = self.ctx.raw_device();
        let r = pool.begin_primary()?;
        let cmd = r.raw();
        transition(
            d,
            cmd,
            self.image,
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        );
        let region = [vk::BufferImageCopy::default()
            .image_subresource(layers())
            .image_extent(vk::Extent3D {
                width: self.extent.width,
                height: self.extent.height,
                depth: 1,
            })];
        // SAFETY: recording; staging holds exactly the image's bytes (checked); image in
        // TRANSFER_DST_OPTIMAL after the barrier above.
        unsafe {
            d.cmd_copy_buffer_to_image(
                cmd,
                staging.raw(),
                self.image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &region,
            )
        };
        transition(
            d,
            cmd,
            self.image,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            final_layout,
        );
        let list = r.finish()?;
        let v = self.ctx.queue().submit(Batch::new().with(list))?;
        self.ctx.queue().wait(v, Some(Duration::from_secs(60)))?;
        Ok(())
    }

    /// Reads the image back (blocking; tools and tests). `current` is its layout; it is left in
    /// `TRANSFER_SRC_OPTIMAL`.
    pub fn readback(
        &self,
        pool: &mut CommandPool,
        current: vk::ImageLayout,
    ) -> Result<Vec<u8>, PresentError> {
        let buf = Buffer::new(
            self.ctx,
            &BufferDesc {
                name: "psvi-present.readback",
                size: self.byte_size(),
                usage: vk::BufferUsageFlags::TRANSFER_DST,
                class: MemoryClass::Readback,
            },
        )?;
        let d = self.ctx.raw_device();
        let mut r = pool.begin_primary()?;
        let cmd = r.raw();
        if current != vk::ImageLayout::TRANSFER_SRC_OPTIMAL {
            transition(
                d,
                cmd,
                self.image,
                current,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            );
        }
        let region = [vk::BufferImageCopy::default()
            .image_subresource(layers())
            .image_extent(vk::Extent3D {
                width: self.extent.width,
                height: self.extent.height,
                depth: 1,
            })];
        // SAFETY: recording; buffer is large enough (same byte size); image in TRANSFER_SRC.
        unsafe {
            d.cmd_copy_image_to_buffer(
                cmd,
                self.image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                buf.raw(),
                &region,
            )
        };
        r.memory_barrier(psvi_vk::MemoryDependency {
            src_stage: vk::PipelineStageFlags2::ALL_TRANSFER,
            src_access: vk::AccessFlags2::TRANSFER_WRITE,
            dst_stage: vk::PipelineStageFlags2::HOST,
            dst_access: vk::AccessFlags2::HOST_READ,
        });
        let list = r.finish()?;
        let v = self.ctx.queue().submit(Batch::new().with(list))?;
        self.ctx.queue().wait(v, Some(Duration::from_secs(60)))?;
        Ok(buf.read(0, self.byte_size())?)
    }

    pub fn as_source(&self, layout: vk::ImageLayout) -> SourceImage {
        SourceImage {
            image: self.image,
            view: self.view,
            format: self.format,
            extent: self.extent,
            layout,
        }
    }

    pub fn as_target(&self) -> TargetImage {
        TargetImage {
            image: self.image,
            view: self.view,
            format: self.format,
            extent: self.extent,
        }
    }
}

impl Drop for HostImage<'_> {
    fn drop(&mut self) {
        let d = self.ctx.raw_device();
        // SAFETY: the caller guarantees the GPU no longer uses the image (same contract as the
        // psvi-vk resources); handles belong to this device.
        unsafe {
            if self.view != vk::ImageView::null() {
                d.destroy_image_view(self.view, None);
            }
            d.destroy_image(self.image, None);
            d.free_memory(self.memory, None);
        }
    }
}

/// The frame to present: an image of the display buffer's (frame) format.
#[derive(Clone, Copy, Debug)]
pub struct SourceImage {
    pub image: vk::Image,
    pub view: vk::ImageView,
    pub format: vk::Format,
    pub extent: vk::Extent2D,
    /// Layout when the recorded commands start.
    pub layout: vk::ImageLayout,
}

/// The window image (a swapchain image or an offscreen target). Its previous contents are
/// discarded.
#[derive(Clone, Copy, Debug)]
pub struct TargetImage {
    pub image: vk::Image,
    pub view: vk::ImageView,
    pub format: vk::Format,
    pub extent: vk::Extent2D,
}

/// What [`Scaler::record`] did (for counters and tests).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PresentPath {
    Blit,
    Draw,
}

/// Records the scale/convert step. One per device; pipelines are created per target format on
/// first use.
pub struct Scaler<'a> {
    ctx: &'a Context,
    sampler_linear: vk::Sampler,
    sampler_nearest: vk::Sampler,
    set_layout: vk::DescriptorSetLayout,
    pipeline_layout: vk::PipelineLayout,
    pipelines: Mutex<HashMap<vk::Format, vk::Pipeline>>,
}

impl<'a> Scaler<'a> {
    pub fn new(ctx: &'a Context) -> Result<Self, PresentError> {
        let d = ctx.raw_device();
        let sampler = |filter: vk::Filter| {
            let ci = vk::SamplerCreateInfo::default()
                .mag_filter(filter)
                .min_filter(filter)
                .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
                .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                .max_lod(0.0);
            // SAFETY: valid device; local create info.
            unsafe { d.create_sampler(&ci, None) }.map_err(vk_err("vkCreateSampler"))
        };
        let mut me = Self {
            ctx,
            sampler_linear: vk::Sampler::null(),
            sampler_nearest: vk::Sampler::null(),
            set_layout: vk::DescriptorSetLayout::null(),
            pipeline_layout: vk::PipelineLayout::null(),
            pipelines: Mutex::new(HashMap::new()),
        };
        me.sampler_linear = sampler(vk::Filter::LINEAR)?;
        me.sampler_nearest = sampler(vk::Filter::NEAREST)?;
        let binding = [vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT)];
        let sci = vk::DescriptorSetLayoutCreateInfo::default()
            .flags(vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR)
            .bindings(&binding);
        // SAFETY: valid device; push descriptors are a required psvi-vk feature.
        me.set_layout = unsafe { d.create_descriptor_set_layout(&sci, None) }
            .map_err(vk_err("vkCreateDescriptorSetLayout"))?;
        let sets = [me.set_layout];
        let push = [vk::PushConstantRange {
            stage_flags: vk::ShaderStageFlags::FRAGMENT,
            offset: 0,
            size: 4,
        }];
        let pci = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(&sets)
            .push_constant_ranges(&push);
        // SAFETY: valid device; set layout just created.
        me.pipeline_layout = unsafe { d.create_pipeline_layout(&pci, None) }
            .map_err(vk_err("vkCreatePipelineLayout"))?;
        Ok(me)
    }

    fn module(&self, spirv: &[u8]) -> Result<vk::ShaderModule, PresentError> {
        if spirv.is_empty() || spirv.len() % 4 != 0 {
            return Err(PresentError::ShadersMissing);
        }
        let words: Vec<u32> = spirv
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let ci = vk::ShaderModuleCreateInfo::default().code(&words);
        // SAFETY: valid device; SPIR-V produced by glslc at build time.
        unsafe { self.ctx.raw_device().create_shader_module(&ci, None) }
            .map_err(vk_err("vkCreateShaderModule"))
    }

    fn pipeline(&self, format: vk::Format) -> Result<vk::Pipeline, PresentError> {
        let mut map = self.pipelines.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(&p) = map.get(&format) {
            return Ok(p);
        }
        let d = self.ctx.raw_device();
        let vs = self.module(VERT)?;
        let fs = match self.module(FRAG) {
            Ok(m) => m,
            Err(e) => {
                // SAFETY: unused module of this device.
                unsafe { d.destroy_shader_module(vs, None) };
                return Err(e);
            }
        };
        let stages = [
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::VERTEX)
                .module(vs)
                .name(c"main"),
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .module(fs)
                .name(c"main"),
        ];
        let vi = vk::PipelineVertexInputStateCreateInfo::default();
        let ia = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
        let vp = vk::PipelineViewportStateCreateInfo::default()
            .viewport_count(1)
            .scissor_count(1);
        let rs = vk::PipelineRasterizationStateCreateInfo::default()
            .polygon_mode(vk::PolygonMode::FILL)
            .cull_mode(vk::CullModeFlags::NONE)
            .line_width(1.0);
        let ms = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(vk::SampleCountFlags::TYPE_1);
        // Reference blend state (swapchain.cpp DrawLayer): ONE, ONE_MINUS_SRC_ALPHA.
        let att = [vk::PipelineColorBlendAttachmentState::default()
            .blend_enable(true)
            .src_color_blend_factor(vk::BlendFactor::ONE)
            .dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
            .color_blend_op(vk::BlendOp::ADD)
            .src_alpha_blend_factor(vk::BlendFactor::ONE)
            .dst_alpha_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
            .alpha_blend_op(vk::BlendOp::ADD)
            .color_write_mask(vk::ColorComponentFlags::RGBA)];
        let cb = vk::PipelineColorBlendStateCreateInfo::default().attachments(&att);
        let dyns = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
        let ds = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyns);
        let formats = [format];
        let mut rendering =
            vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&formats);
        let ci = vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&vi)
            .input_assembly_state(&ia)
            .viewport_state(&vp)
            .rasterization_state(&rs)
            .multisample_state(&ms)
            .color_blend_state(&cb)
            .dynamic_state(&ds)
            .layout(self.pipeline_layout)
            .push_next(&mut rendering);
        // SAFETY: all state structs are locals alive for the call; modules and layout valid.
        let result = unsafe { d.create_graphics_pipelines(vk::PipelineCache::null(), &[ci], None) };
        // SAFETY: modules are no longer needed once the pipeline call returned.
        unsafe {
            d.destroy_shader_module(vs, None);
            d.destroy_shader_module(fs, None);
        }
        let p = result
            .map_err(|(_, e)| PresentError::Vulkan("vkCreateGraphicsPipelines", e))?
            .pop()
            .ok_or(PresentError::Misuse("no pipeline returned"))?;
        self.ctx.name_object(p, "psvi-present.convert");
        map.insert(format, p);
        Ok(p)
    }

    /// Records the present step into `cmd` (recording, outside rendering): `src` scaled and
    /// converted into `dst` as the reference presenter does (see [`crate::oracle`]). `src` is
    /// left in TRANSFER_SRC (blit) or SHADER_READ_ONLY (draw), `dst` in `final_layout`.
    pub fn record(
        &self,
        cmd: vk::CommandBuffer,
        src: &SourceImage,
        dst: &TargetImage,
        p: &PresentParams,
        final_layout: vk::ImageLayout,
    ) -> Result<PresentPath, PresentError> {
        let d = self.ctx.raw_device();
        let draw = needs_draw(p.source_flags, p.hdr_target);
        // Resolve the pipeline before recording anything, so an error leaves `cmd` untouched.
        let pipeline = if draw {
            Some(self.pipeline(dst.format)?)
        } else {
            None
        };
        let rect = target_rect(
            p.mode,
            src.extent.width,
            src.extent.height,
            dst.extent.width,
            dst.extent.height,
        );
        let full = rect.x == 0
            && rect.y == 0
            && rect.width == dst.extent.width
            && rect.height == dst.extent.height;
        let src_layout = if draw {
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
        } else {
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL
        };
        if src.layout != src_layout {
            transition(d, cmd, src.image, src.layout, src_layout);
        }
        transition(
            d,
            cmd,
            dst.image,
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        );
        // The reference clears only around a fitted frame; the draw path clears always so that
        // blending sees a defined destination (identical result for the opaque main bus).
        if !full || draw {
            let black = vk::ClearColorValue { float32: [0.0; 4] };
            // SAFETY: recording, outside rendering; dst in TRANSFER_DST_OPTIMAL.
            unsafe {
                d.cmd_clear_color_image(
                    cmd,
                    dst.image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &black,
                    &[color_range()],
                )
            };
            transition(
                d,
                cmd,
                dst.image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            );
        }
        let path = if let Some(pipeline) = pipeline {
            transition(
                d,
                cmd,
                dst.image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            );
            let att = [vk::RenderingAttachmentInfo::default()
                .image_view(dst.view)
                .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .load_op(vk::AttachmentLoadOp::LOAD)
                .store_op(vk::AttachmentStoreOp::STORE)];
            let info = vk::RenderingInfo::default()
                .render_area(vk::Rect2D {
                    offset: vk::Offset2D::default(),
                    extent: dst.extent,
                })
                .layer_count(1)
                .color_attachments(&att);
            let viewport = [vk::Viewport {
                x: rect.x as f32,
                y: rect.y as f32,
                width: rect.width as f32,
                height: rect.height as f32,
                min_depth: 0.0,
                max_depth: 1.0,
            }];
            let scissor = [vk::Rect2D {
                offset: vk::Offset2D {
                    x: rect.x,
                    y: rect.y,
                },
                extent: vk::Extent2D {
                    width: rect.width,
                    height: rect.height,
                },
            }];
            let image_info = [vk::DescriptorImageInfo {
                sampler: if p.filter == Filter::Nearest {
                    self.sampler_nearest
                } else {
                    self.sampler_linear
                },
                image_view: src.view,
                image_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            }];
            let write = [vk::WriteDescriptorSet::default()
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&image_info)];
            let flags = shader_flags(p);
            let pd = self
                .ctx
                .push_descriptor()
                .ok_or(PresentError::Misuse("push descriptors unavailable"))?;
            // SAFETY: recording; dst view in COLOR_ATTACHMENT_OPTIMAL, src view in
            // SHADER_READ_ONLY_OPTIMAL (barriers above); pipeline, layout and samplers belong to
            // this device and live as long as `self`; all arrays are locals.
            unsafe {
                d.cmd_begin_rendering(cmd, &info);
                d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipeline);
                d.cmd_set_viewport(cmd, 0, &viewport);
                d.cmd_set_scissor(cmd, 0, &scissor);
                pd.cmd_push_descriptor_set(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    self.pipeline_layout,
                    0,
                    &write,
                );
                d.cmd_push_constants(
                    cmd,
                    self.pipeline_layout,
                    vk::ShaderStageFlags::FRAGMENT,
                    0,
                    &flags.to_le_bytes(),
                );
                d.cmd_draw(cmd, 3, 1, 0, 0);
                d.cmd_end_rendering(cmd);
            }
            transition(
                d,
                cmd,
                dst.image,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                final_layout,
            );
            PresentPath::Draw
        } else {
            let region = [vk::ImageBlit {
                src_subresource: layers(),
                src_offsets: [
                    vk::Offset3D { x: 0, y: 0, z: 0 },
                    vk::Offset3D {
                        x: src.extent.width as i32,
                        y: src.extent.height as i32,
                        z: 1,
                    },
                ],
                dst_subresource: layers(),
                dst_offsets: [
                    vk::Offset3D {
                        x: rect.x,
                        y: rect.y,
                        z: 0,
                    },
                    vk::Offset3D {
                        x: rect.x + rect.width as i32,
                        y: rect.y + rect.height as i32,
                        z: 1,
                    },
                ],
            }];
            let filter = if p.filter == Filter::Nearest {
                vk::Filter::NEAREST
            } else {
                vk::Filter::LINEAR
            };
            // SAFETY: recording, outside rendering; layouts set by the barriers above; offsets
            // lie inside both images (rect is inside dst by construction of target_rect).
            unsafe {
                d.cmd_blit_image(
                    cmd,
                    src.image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    dst.image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &region,
                    filter,
                )
            };
            transition(
                d,
                cmd,
                dst.image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                final_layout,
            );
            PresentPath::Blit
        };
        Ok(path)
    }
}

impl Drop for Scaler<'_> {
    fn drop(&mut self) {
        let d = self.ctx.raw_device();
        let pipelines = self.pipelines.get_mut().unwrap_or_else(|e| e.into_inner());
        // SAFETY: the caller guarantees no recorded command buffer using these objects is still
        // pending (same contract as psvi-vk resources).
        unsafe {
            for (_, p) in pipelines.drain() {
                d.destroy_pipeline(p, None);
            }
            d.destroy_pipeline_layout(self.pipeline_layout, None);
            d.destroy_descriptor_set_layout(self.set_layout, None);
            d.destroy_sampler(self.sampler_linear, None);
            d.destroy_sampler(self.sampler_nearest, None);
        }
    }
}
