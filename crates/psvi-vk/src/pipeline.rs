//! Minimal pipeline creation: shader modules, a push-constant-only layout, graphics pipelines for
//! dynamic rendering, compute pipelines. Translated-shader pipelines come later (§8); this is
//! what tests and tools need now.

use std::sync::Arc;

use ash::vk;

use crate::context::{Context, DeviceShared};
use crate::error::{VkError, VkResultExt};

/// A pipeline layout with one push-constant range covering `push_size` bytes for `push_stages`.
pub struct Layout {
    shared: Arc<DeviceShared>,
    pub(crate) raw: vk::PipelineLayout,
    pub(crate) push_size: u32,
    pub(crate) push_stages: vk::ShaderStageFlags,
}

impl Layout {
    /// Creates the layout. `push_size` must be a multiple of 4 and within the device limit.
    pub fn new(
        ctx: &Context,
        name: &str,
        push_size: u32,
        push_stages: vk::ShaderStageFlags,
    ) -> Result<Self, VkError> {
        let shared = Arc::clone(&ctx.shared);
        if push_size % 4 != 0 || push_size > shared.caps.limits.max_push_constants_size {
            return Err(VkError::Unsupported(format!(
                "push constant size {push_size}"
            )));
        }
        let ranges = [vk::PushConstantRange {
            stage_flags: push_stages,
            offset: 0,
            size: push_size,
        }];
        let ci = if push_size > 0 {
            vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&ranges)
        } else {
            vk::PipelineLayoutCreateInfo::default()
        };
        // SAFETY: valid device; local create info.
        let raw = unsafe { shared.device.create_pipeline_layout(&ci, None) }
            .ctx("vkCreatePipelineLayout")?;
        shared.name(raw, name);
        Ok(Self {
            shared,
            raw,
            push_size,
            push_stages,
        })
    }

    #[must_use]
    pub fn raw(&self) -> vk::PipelineLayout {
        self.raw
    }
}

impl Drop for Layout {
    fn drop(&mut self) {
        // SAFETY: pipelines using the layout keep an Arc to it; no command buffer may be pending
        // (caller contract, as for all resources).
        unsafe { self.shared.device.destroy_pipeline_layout(self.raw, None) };
    }
}

struct Module<'a> {
    shared: &'a DeviceShared,
    raw: vk::ShaderModule,
}

impl<'a> Module<'a> {
    fn new(shared: &'a DeviceShared, spirv: &[u8]) -> Result<Self, VkError> {
        if spirv.is_empty() || spirv.len() % 4 != 0 {
            return Err(VkError::Misuse(
                "SPIR-V must be a non-empty multiple of 4 bytes",
            ));
        }
        let words: Vec<u32> = spirv
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        if words[0] != 0x0723_0203 {
            return Err(VkError::Misuse("not SPIR-V (bad magic)"));
        }
        let ci = vk::ShaderModuleCreateInfo::default().code(&words);
        // SAFETY: valid device; code is well-formed in size and magic; content is validated by
        // the driver/validation layer.
        let raw =
            unsafe { shared.device.create_shader_module(&ci, None) }.ctx("vkCreateShaderModule")?;
        Ok(Self { shared, raw })
    }
}

impl Drop for Module<'_> {
    fn drop(&mut self) {
        // SAFETY: modules may be destroyed once pipelines are created.
        unsafe { self.shared.device.destroy_shader_module(self.raw, None) };
    }
}

/// Description of a simple graphics pipeline: vertex + fragment, no vertex input (vertices are
/// fetched by device address), triangle list, no blending, dynamic viewport and scissor.
#[derive(Debug, Clone)]
pub struct GraphicsDesc<'a> {
    pub name: &'a str,
    pub vertex_spirv: &'a [u8],
    pub fragment_spirv: &'a [u8],
    pub color_formats: &'a [vk::Format],
}

/// A graphics pipeline for dynamic rendering.
pub struct GraphicsPipeline {
    shared: Arc<DeviceShared>,
    raw: vk::Pipeline,
    layout: Arc<Layout>,
}

impl GraphicsPipeline {
    pub fn new(ctx: &Context, layout: Arc<Layout>, d: &GraphicsDesc<'_>) -> Result<Self, VkError> {
        let shared = Arc::clone(&ctx.shared);
        let vs = Module::new(&ctx.shared, d.vertex_spirv)?;
        let fs = Module::new(&ctx.shared, d.fragment_spirv)?;
        let stages = [
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::VERTEX)
                .module(vs.raw)
                .name(c"main"),
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .module(fs.raw)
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
            .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
            .line_width(1.0);
        let ms = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(vk::SampleCountFlags::TYPE_1);
        let atts: Vec<_> = d
            .color_formats
            .iter()
            .map(|_| {
                vk::PipelineColorBlendAttachmentState::default()
                    .color_write_mask(vk::ColorComponentFlags::RGBA)
            })
            .collect();
        let cb = vk::PipelineColorBlendStateCreateInfo::default().attachments(&atts);
        let dyns = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
        let ds = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyns);
        let mut rendering =
            vk::PipelineRenderingCreateInfo::default().color_attachment_formats(d.color_formats);
        let ci = vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&vi)
            .input_assembly_state(&ia)
            .viewport_state(&vp)
            .rasterization_state(&rs)
            .multisample_state(&ms)
            .color_blend_state(&cb)
            .dynamic_state(&ds)
            .layout(layout.raw)
            .push_next(&mut rendering);
        // SAFETY: all referenced state structs are locals alive for the call; modules valid.
        let raw = unsafe {
            shared
                .device
                .create_graphics_pipelines(vk::PipelineCache::null(), &[ci], None)
        }
        .map_err(|(_, e)| crate::error::vk_err("vkCreateGraphicsPipelines", e))?
        .pop()
        .ok_or(VkError::Misuse("no pipeline returned"))?;
        shared.name(raw, d.name);
        Ok(Self {
            shared,
            raw,
            layout,
        })
    }

    #[must_use]
    pub fn raw(&self) -> vk::Pipeline {
        self.raw
    }
    #[must_use]
    pub fn layout(&self) -> &Layout {
        &self.layout
    }
}

impl Drop for GraphicsPipeline {
    fn drop(&mut self) {
        // SAFETY: caller contract: no pending command buffer uses the pipeline.
        unsafe { self.shared.device.destroy_pipeline(self.raw, None) };
    }
}

/// A compute pipeline.
pub struct ComputePipeline {
    shared: Arc<DeviceShared>,
    raw: vk::Pipeline,
    layout: Arc<Layout>,
}

impl ComputePipeline {
    pub fn new(
        ctx: &Context,
        layout: Arc<Layout>,
        name: &str,
        spirv: &[u8],
    ) -> Result<Self, VkError> {
        let shared = Arc::clone(&ctx.shared);
        let m = Module::new(&ctx.shared, spirv)?;
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(m.raw)
            .name(c"main");
        let ci = vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(layout.raw);
        // SAFETY: as for graphics pipelines.
        let raw = unsafe {
            shared
                .device
                .create_compute_pipelines(vk::PipelineCache::null(), &[ci], None)
        }
        .map_err(|(_, e)| crate::error::vk_err("vkCreateComputePipelines", e))?
        .pop()
        .ok_or(VkError::Misuse("no pipeline returned"))?;
        shared.name(raw, name);
        Ok(Self {
            shared,
            raw,
            layout,
        })
    }

    #[must_use]
    pub fn raw(&self) -> vk::Pipeline {
        self.raw
    }
    #[must_use]
    pub fn layout(&self) -> &Layout {
        &self.layout
    }
}

impl Drop for ComputePipeline {
    fn drop(&mut self) {
        // SAFETY: caller contract: no pending command buffer uses the pipeline.
        unsafe { self.shared.device.destroy_pipeline(self.raw, None) };
    }
}
