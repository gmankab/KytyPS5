//! Vulkan object creation from the pure-data descriptions (the renderer's `shaders.cpp`
//! `CreateLayouts` / `CreateHostPipeline`, `imageHeap.cpp`, and the driver cache handling).
//!
//! Every object holds an `Arc<PipelineDevice>` and destroys itself on drop; callers keep objects
//! alive while GPU work using them may be pending (the record stage's responsibility).
#![allow(unsafe_code)]

use std::path::Path;
use std::sync::Arc;

use ash::vk;

use crate::Error;
use crate::device::{PipelineDevice, Retired, vkerr};
use crate::key::{COLOR_ATTACHMENTS, GraphicsPipelineKey};
use crate::layout::{DescriptorClass, ModuleFacts, PipelineLayoutDesc, Stage};
use crate::rect_list::{RectListParameter, build_rect_list_shaders};

fn descriptor_type(c: DescriptorClass) -> vk::DescriptorType {
    match c {
        DescriptorClass::StorageBuffer => vk::DescriptorType::STORAGE_BUFFER,
        DescriptorClass::SampledImage => vk::DescriptorType::SAMPLED_IMAGE,
        DescriptorClass::StorageImage => vk::DescriptorType::STORAGE_IMAGE,
        DescriptorClass::Sampler => vk::DescriptorType::SAMPLER,
    }
}

impl PipelineDevice {
    /// The image heap's set layout (set 1): one sampled-image array of `capacity` elements,
    /// partially bound, update-after-bind, update-unused-while-pending, all stages. Created once
    /// per device; the first capacity wins (the store's SPIR-V declares one length).
    pub fn image_heap_layout(&self, capacity: u32) -> Result<vk::DescriptorSetLayout, Error> {
        let mut g = self.heap_layout.lock().map_err(|_| Error::Poisoned)?;
        if let Some(l) = *g {
            return Ok(l);
        }
        let flags = [vk::DescriptorBindingFlags::PARTIALLY_BOUND
            | vk::DescriptorBindingFlags::UPDATE_AFTER_BIND
            | vk::DescriptorBindingFlags::UPDATE_UNUSED_WHILE_PENDING];
        let mut fi = vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(&flags);
        let binding = [vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
            .descriptor_count(capacity)
            .stage_flags(vk::ShaderStageFlags::ALL)];
        let ci = vk::DescriptorSetLayoutCreateInfo::default()
            .flags(vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL)
            .bindings(&binding)
            .push_next(&mut fi);
        // SAFETY: valid device; locals alive for the call.
        let l = unsafe { self.raw.create_descriptor_set_layout(&ci, None) }
            .map_err(vkerr("vkCreateDescriptorSetLayout(heap)"))?;
        *g = Some(l);
        Ok(l)
    }
}

/// Set-0 layout + pipeline layout for one [`PipelineLayoutDesc`].
pub struct Layout {
    dev: Arc<PipelineDevice>,
    pub desc: PipelineLayoutDesc,
    set0: vk::DescriptorSetLayout,
    raw: vk::PipelineLayout,
}

impl Layout {
    /// `CreateLayouts`: set 0 (push-descriptor flag when the total fits), the shared heap layout
    /// as set 1 when used, one 128-byte push-constant range for `desc.push_stages`.
    pub fn new(dev: &Arc<PipelineDevice>, desc: PipelineLayoutDesc) -> Result<Self, Error> {
        let bindings: Vec<_> = desc
            .bindings
            .iter()
            .map(|b| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(b.binding)
                    .descriptor_type(descriptor_type(b.class))
                    .descriptor_count(b.count)
                    .stage_flags(vk::ShaderStageFlags::from_raw(b.stages))
            })
            .collect();
        let flags = if desc.push_descriptor && dev.push_descriptor_flag_ok {
            vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR
        } else {
            vk::DescriptorSetLayoutCreateFlags::empty()
        };
        let ci = vk::DescriptorSetLayoutCreateInfo::default()
            .flags(flags)
            .bindings(&bindings);
        // SAFETY: valid device; locals alive for the call.
        let set0 = unsafe { dev.raw.create_descriptor_set_layout(&ci, None) }
            .map_err(vkerr("vkCreateDescriptorSetLayout"))?;
        let heap = if desc.uses_image_heap {
            match dev.image_heap_layout(desc.image_heap_capacity) {
                Ok(h) => Some(h),
                Err(e) => {
                    // SAFETY: just created, unused.
                    unsafe { dev.raw.destroy_descriptor_set_layout(set0, None) };
                    return Err(e);
                }
            }
        } else {
            None
        };
        let sets: Vec<_> = std::iter::once(set0).chain(heap).collect();
        let push = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::from_raw(desc.push_stages))
            .offset(0)
            .size(crate::layout::PUSH_CONSTANT_SIZE)];
        let pci = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(&sets)
            .push_constant_ranges(&push);
        // SAFETY: valid device and set layouts.
        let raw = match unsafe { dev.raw.create_pipeline_layout(&pci, None) } {
            Ok(r) => r,
            Err(e) => {
                // SAFETY: unused.
                unsafe { dev.raw.destroy_descriptor_set_layout(set0, None) };
                return Err(vkerr("vkCreatePipelineLayout")(e));
            }
        };
        Ok(Self {
            dev: Arc::clone(dev),
            desc,
            set0,
            raw,
        })
    }

    #[must_use]
    pub fn raw(&self) -> vk::PipelineLayout {
        self.raw
    }
    #[must_use]
    pub fn set0(&self) -> vk::DescriptorSetLayout {
        self.set0
    }
}

impl Drop for Layout {
    fn drop(&mut self) {
        // Deferred until the GPU has passed every batch that may use it (review B2).
        self.dev.retire(Retired::PipelineLayout(self.raw));
        self.dev.retire(Retired::SetLayout(self.set0));
    }
}

/// A `VkShaderModule` plus the facts of the translator module it came from.
pub struct ShaderModule {
    dev: Arc<PipelineDevice>,
    raw: vk::ShaderModule,
    pub facts: ModuleFacts,
    /// What the loop-fuel pass did to the module (`fueled` loops carry the cap).
    pub fuel: crate::fuel::FuelStats,
}

impl ShaderModule {
    pub fn new(
        dev: &Arc<PipelineDevice>,
        spirv: &[u32],
        facts: ModuleFacts,
    ) -> Result<Self, Error> {
        if spirv.len() < 5 || spirv[0] != 0x0723_0203 {
            return Err(Error::BadSpirv);
        }
        // No translated module reaches a driver with a loop that can run without end: every
        // loop gets an iteration cap; a module that cannot be capped is refused here.
        let (spirv, fuel) = crate::fuel::apply_stage(spirv, facts.stage.binding_group())?;
        // Nor a mesh module that announces more vertices or primitives than it declares
        // (counts computed from inputs that are not the guest's hang the GPU without a loop).
        let (spirv, _) = crate::mesh_outputs::clamp(&spirv)?;
        let ci = vk::ShaderModuleCreateInfo::default().code(&spirv);
        // SAFETY: valid device; SPIR-V has the right magic and size; content is checked by the
        // driver / validation layer.
        let raw = unsafe { dev.raw.create_shader_module(&ci, None) }
            .map_err(vkerr("vkCreateShaderModule"))?;
        Ok(Self {
            dev: Arc::clone(dev),
            raw,
            facts,
            fuel,
        })
    }
    #[must_use]
    pub fn raw(&self) -> vk::ShaderModule {
        self.raw
    }
}

impl Drop for ShaderModule {
    fn drop(&mut self) {
        // SAFETY: a shader module may be destroyed once its pipelines exist; pipelines and
        // command buffers never reference the module (Vulkan spec, vkDestroyShaderModule).
        unsafe { self.dev.raw.destroy_shader_module(self.raw, None) };
    }
}

/// A module without translator facts (generated stages), destroyed on drop.
struct RawModule {
    dev: Arc<PipelineDevice>,
    raw: vk::ShaderModule,
}

impl RawModule {
    fn new(dev: &Arc<PipelineDevice>, spirv: &[u32]) -> Result<Self, Error> {
        let ci = vk::ShaderModuleCreateInfo::default().code(spirv);
        // SAFETY: valid device; generated SPIR-V.
        let raw = unsafe { dev.raw.create_shader_module(&ci, None) }
            .map_err(vkerr("vkCreateShaderModule(rect)"))?;
        Ok(Self {
            dev: Arc::clone(dev),
            raw,
        })
    }
}

impl Drop for RawModule {
    fn drop(&mut self) {
        // SAFETY: only used during pipeline creation.
        unsafe { self.dev.raw.destroy_shader_module(self.raw, None) };
    }
}

/// A created pipeline.
pub struct Pipeline {
    dev: Arc<PipelineDevice>,
    raw: vk::Pipeline,
    pub layout: Arc<Layout>,
    pub bind_point: vk::PipelineBindPoint,
    /// Created with `DISABLE_OPTIMIZATION` (fast first build).
    pub unoptimized: bool,
}

impl Pipeline {
    #[must_use]
    pub fn raw(&self) -> vk::Pipeline {
        self.raw
    }
}

/// Something that owns a built pipeline (the compile service's output, test doubles): what
/// the record stage binds is derived from it without knowing the owner's crate.
pub trait HasPipeline {
    fn pipeline(&self) -> &Pipeline;
}

impl HasPipeline for Pipeline {
    fn pipeline(&self) -> &Pipeline {
        self
    }
}

impl<T: HasPipeline + ?Sized> HasPipeline for Arc<T> {
    fn pipeline(&self) -> &Pipeline {
        (**self).pipeline()
    }
}

impl Drop for Pipeline {
    fn drop(&mut self) {
        // Deferred until the GPU has passed every batch that may use it (review B2).
        self.dev.retire(Retired::Pipeline(self.raw));
    }
}

/// Subgroup size the renderer requires for a stage (default path, `KYTY_SUBGROUP_STAGE_SIZE`
/// off): compute gets the guest wave (32 when wave64 is emulated on 32 lanes), fragment gets
/// the guest wave when the device allows it, other stages none.
#[must_use]
pub fn required_subgroup_size(
    info: &crate::device::DeviceInfo,
    stage: Stage,
    wave: u32,
) -> Option<u32> {
    let in_range = wave >= info.min_subgroup_size && wave <= info.max_subgroup_size;
    match stage {
        Stage::Compute if info.compute_subgroup_size_control && in_range => {
            Some(if wave == 64 && !info.supports_compute_wave64() {
                32
            } else {
                wave
            })
        }
        Stage::Pixel if info.fragment_subgroup_size_control && in_range => Some(wave),
        _ => None,
    }
}

/// Creation statistics of one call.
#[derive(Clone, Copy, Debug, Default)]
pub struct CreateTiming {
    pub driver_ns: u64,
}

/// `CreateHostPipeline(module)`: a compute pipeline.
pub fn create_compute(
    dev: &Arc<PipelineDevice>,
    layout: &Arc<Layout>,
    module: &ShaderModule,
    cache: vk::PipelineCache,
    optimize: bool,
) -> Result<(Pipeline, CreateTiming), Error> {
    let f = &module.facts;
    if f.stage != Stage::Compute {
        return Err(Error::Unsupported(format!(
            "compute pipeline from a {:?} module",
            f.stage
        )));
    }
    let mut ss = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default();
    let mut stage = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(module.raw)
        .name(c"main");
    if let Some(n) = required_subgroup_size(&dev.info, Stage::Compute, f.wave_size) {
        ss = ss.required_subgroup_size(n);
        stage = stage.push_next(&mut ss);
    }
    let mut flags = vk::PipelineCreateFlags::empty();
    if f.uses_gds() {
        flags |= vk::PipelineCreateFlags::DISPATCH_BASE;
    }
    if !optimize {
        flags |= vk::PipelineCreateFlags::DISABLE_OPTIMIZATION;
    }
    let ci = vk::ComputePipelineCreateInfo::default()
        .flags(flags)
        .stage(stage)
        .layout(layout.raw);
    let t = std::time::Instant::now();
    // SAFETY: valid device, module, layout and cache; locals alive for the call.
    let r = unsafe { dev.raw.create_compute_pipelines(cache, &[ci], None) };
    let driver_ns = t.elapsed().as_nanos() as u64;
    let raw = r
        .map_err(|(_, e)| vkerr("vkCreateComputePipelines")(e))?
        .pop()
        .ok_or(Error::NoPipeline)?;
    Ok((
        Pipeline {
            dev: Arc::clone(dev),
            raw,
            layout: Arc::clone(layout),
            bind_point: vk::PipelineBindPoint::COMPUTE,
            unoptimized: !optimize,
        },
        CreateTiming { driver_ns },
    ))
}

/// Guest buffer format -> Vulkan format for vertex attributes (the renderer's `VulkanFormat`
/// table restricted to non-block formats).
#[must_use]
pub fn guest_vertex_format(raw: u8) -> vk::Format {
    VERTEX_FORMATS
        .iter()
        .find(|(g, _)| *g == raw)
        .map_or(vk::Format::UNDEFINED, |(_, f)| *f)
}

/// `InputFormat`: special cases, then `NarrowInputFormat` by the components the shader reads.
#[must_use]
pub fn input_format(raw: u8, used: u32) -> vk::Format {
    let base = match raw {
        113 => vk::Format::R32G32B32A32_SFLOAT,
        121 => return vk::Format::R16G16_SFLOAT,
        _ => guest_vertex_format(raw),
    };
    narrow_input_format(base, used)
}

fn narrow_input_format(f: vk::Format, used: u32) -> vk::Format {
    use vk::Format as F;
    match (f, used) {
        (F::R32G32B32A32_SFLOAT, 1) | (F::R32G32B32_SFLOAT, 1) => F::R32_SFLOAT,
        (F::R32G32B32A32_SFLOAT, 2) | (F::R32G32B32_SFLOAT, 2) => F::R32G32_SFLOAT,
        (F::R32G32B32A32_SFLOAT, 3) => F::R32G32B32_SFLOAT,
        (F::R16G16B16A16_SFLOAT, 1) => F::R16_SFLOAT,
        (F::R16G16B16A16_SFLOAT, 2) => F::R16G16_SFLOAT,
        (F::R8G8B8A8_UNORM, 1) => F::R8_UNORM,
        (F::R8G8B8A8_UNORM, 2) => F::R8G8_UNORM,
        (F::R8G8B8A8_SNORM, 2) => F::R8G8_SNORM,
        (F::R8G8B8A8_UINT, 1) => F::R8_UINT,
        (F::R8G8B8A8_UINT, 2) => F::R8G8_UINT,
        _ => f,
    }
}

fn blend_factor(g: u8) -> Result<vk::BlendFactor, Error> {
    use vk::BlendFactor as B;
    Ok(match g {
        0x00 => B::ZERO,
        0x01 => B::ONE,
        0x02 => B::SRC_COLOR,
        0x03 => B::ONE_MINUS_SRC_COLOR,
        0x04 => B::SRC_ALPHA,
        0x05 => B::ONE_MINUS_SRC_ALPHA,
        0x06 => B::DST_ALPHA,
        0x07 => B::ONE_MINUS_DST_ALPHA,
        0x08 => B::DST_COLOR,
        0x09 => B::ONE_MINUS_DST_COLOR,
        0x0a => B::SRC_ALPHA_SATURATE,
        0x0d => B::CONSTANT_COLOR,
        0x0e => B::ONE_MINUS_CONSTANT_COLOR,
        0x0f => B::SRC1_COLOR,
        0x10 => B::ONE_MINUS_SRC1_COLOR,
        0x11 => B::SRC1_ALPHA,
        0x12 => B::ONE_MINUS_SRC1_ALPHA,
        0x13 => B::CONSTANT_ALPHA,
        0x14 => B::ONE_MINUS_CONSTANT_ALPHA,
        _ => return Err(Error::Unsupported(format!("blend factor {g}"))),
    })
}

fn blend_op(g: u8) -> Result<vk::BlendOp, Error> {
    Ok(match g {
        0 => vk::BlendOp::ADD,
        1 => vk::BlendOp::SUBTRACT,
        2 => vk::BlendOp::MIN,
        3 => vk::BlendOp::MAX,
        4 => vk::BlendOp::REVERSE_SUBTRACT,
        _ => return Err(Error::Unsupported(format!("blend op {g}"))),
    })
}

fn sample_count(n: u32) -> Result<vk::SampleCountFlags, Error> {
    Ok(match n {
        1 => vk::SampleCountFlags::TYPE_1,
        2 => vk::SampleCountFlags::TYPE_2,
        4 => vk::SampleCountFlags::TYPE_4,
        8 => vk::SampleCountFlags::TYPE_8,
        16 => vk::SampleCountFlags::TYPE_16,
        _ => return Err(Error::Unsupported(format!("sample count {n}"))),
    })
}

/// The renderer's dynamic state list for graphics pipelines.
#[must_use]
pub fn graphics_dynamic_states(info: &crate::device::DeviceInfo) -> Vec<vk::DynamicState> {
    use vk::DynamicState as D;
    let mut v = vec![
        D::VIEWPORT_WITH_COUNT,
        D::SCISSOR_WITH_COUNT,
        D::LINE_WIDTH,
        D::CULL_MODE,
        D::FRONT_FACE,
        D::DEPTH_TEST_ENABLE,
        D::DEPTH_WRITE_ENABLE,
        D::DEPTH_COMPARE_OP,
        D::DEPTH_BIAS_ENABLE,
        D::DEPTH_BIAS,
        D::STENCIL_TEST_ENABLE,
        D::STENCIL_OP,
        D::STENCIL_COMPARE_MASK,
        D::STENCIL_REFERENCE,
        D::STENCIL_WRITE_MASK,
        D::BLEND_CONSTANTS,
        D::DEPTH_BOUNDS_TEST_ENABLE,
        D::DEPTH_BOUNDS,
    ];
    if info.attachment_feedback_loop {
        v.push(D::ATTACHMENT_FEEDBACK_LOOP_ENABLE_EXT);
    }
    v
}

/// All state structs of a graphics pipeline, alive while the closure of [`graphics_state`] runs
/// (their internal pointers reference locals of that function).
struct GState<'a> {
    cis: &'a [vk::PipelineShaderStageCreateInfo<'a>],
    vis: vk::PipelineVertexInputStateCreateInfo<'a>,
    ia: vk::PipelineInputAssemblyStateCreateInfo<'a>,
    vp: vk::PipelineViewportStateCreateInfo<'a>,
    rs: vk::PipelineRasterizationStateCreateInfo<'a>,
    ms: vk::PipelineMultisampleStateCreateInfo<'a>,
    cb: vk::PipelineColorBlendStateCreateInfo<'a>,
    dss: Option<vk::PipelineDepthStencilStateCreateInfo<'a>>,
    dynamic: vk::PipelineDynamicStateCreateInfo<'a>,
    rendering: vk::PipelineRenderingCreateInfo<'a>,
    tess: Option<vk::PipelineTessellationStateCreateInfo<'a>>,
    mesh: bool,
    layout: vk::PipelineLayout,
}

/// Builds every state struct of `CreateHostPipeline(key, stages)` and runs `f` with them.
#[allow(clippy::too_many_lines)]
fn graphics_state<R>(
    dev: &Arc<PipelineDevice>,
    layout: &Arc<Layout>,
    key: &GraphicsPipelineKey,
    stages: [Option<&ShaderModule>; 4],
    rect_parameters: &[RectListParameter],
    f: impl FnOnce(&GState<'_>) -> Result<R, Error>,
) -> Result<R, Error> {
    let info = &dev.info;
    let vertex = stages[0].ok_or(Error::Unsupported(
        "graphics pipeline without a vertex stage".into(),
    ))?;
    for (i, s) in stages.iter().enumerate() {
        let id = s.map_or(0, |m| m.facts.module_id);
        if id != key.stage_ids[i] {
            return Err(Error::Mismatch(format!(
                "stage {i}: module {id:#x} != key {:#x}",
                key.stage_ids[i]
            )));
        }
    }
    let mesh = vertex.facts.stage == Stage::Mesh;
    if mesh && !info.mesh_shader {
        return Err(Error::Unsupported("mesh shader not enabled".into()));
    }
    // Task-payload mesh modules get PSVI's task stage (crate::task), as CreateHostPipeline adds
    // GPU_MESH_INDIRECT_SPV for them. The device enables taskShader with meshShader.
    let task = if mesh && vertex.facts.mesh_task {
        let words = crate::task::spirv_words().ok_or(Error::Unsupported(
            "mesh task stage not built (glslc missing at build time)".into(),
        ))?;
        Some(RawModule::new(dev, &words)?)
    } else if vertex.facts.mesh_task {
        return Err(Error::Unsupported(
            "mesh task flag on a module that is not a mesh stage".into(),
        ));
    } else {
        None
    };
    let rect = if key.is_rect_list() {
        let sh = build_rect_list_shaders(rect_parameters, vertex.facts.param_export_mask);
        let tc = RawModule::new(dev, &sh.control)?;
        let te = RawModule::new(dev, &sh.evaluation)?;
        Some((tc, te))
    } else {
        None
    };
    let s = &key.static_params;
    let r = &key.rendering;
    let color_count = (r.color_count as usize).min(COLOR_ATTACHMENTS);

    let mut sizes: [vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo; 4] = Default::default();
    let mut wanted = [None; 4];
    for (i, m) in stages.iter().enumerate() {
        if let Some(m) = m {
            wanted[i] = required_subgroup_size(info, m.facts.stage, m.facts.wave_size);
        }
    }
    let mut cis = Vec::new();
    for (i, (m, sz)) in stages.iter().zip(sizes.iter_mut()).enumerate() {
        let Some(m) = m else { continue };
        let mut ci = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::from_raw(m.facts.stage.vk_stage_bit()))
            .module(m.raw)
            .name(c"main");
        if let Some(n) = wanted[i] {
            *sz = sz.required_subgroup_size(n);
            ci = ci.push_next(sz);
        }
        cis.push(ci);
    }
    if let Some(t) = &task {
        cis.push(
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::TASK_EXT)
                .module(t.raw)
                .name(c"main"),
        );
    }
    if let Some((tc, te)) = &rect {
        for (bit, m) in [
            (vk::ShaderStageFlags::TESSELLATION_CONTROL, tc),
            (vk::ShaderStageFlags::TESSELLATION_EVALUATION, te),
        ] {
            cis.push(
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(bit)
                    .module(m.raw)
                    .name(c"main"),
            );
        }
    }

    let vi = &key.vertex_input;
    let nb = (vi.binding_count as usize).min(vi.bindings.len());
    let na = (vi.attribute_count as usize).min(vi.attributes.len());
    let bindings: Vec<_> = (0..nb)
        .map(|b| {
            vk::VertexInputBindingDescription::default()
                .binding(b as u32)
                .stride(vi.bindings[b].stride)
                .input_rate(if vi.bindings[b].instance {
                    vk::VertexInputRate::INSTANCE
                } else {
                    vk::VertexInputRate::VERTEX
                })
        })
        .collect();
    let mut attrs = Vec::with_capacity(na);
    for (a, at) in vi.attributes.iter().enumerate().take(na) {
        let used = u32::from(
            vertex
                .facts
                .vertex_fetch_components
                .get(a)
                .copied()
                .unwrap_or(0),
        );
        let fmt = input_format(at.format, used);
        if fmt == vk::Format::UNDEFINED {
            return Err(Error::Unsupported(format!("vertex format {}", at.format)));
        }
        attrs.push(
            vk::VertexInputAttributeDescription::default()
                .binding(u32::from(at.binding))
                .location(a as u32)
                .offset(at.offset)
                .format(fmt),
        );
    }
    let vis = vk::PipelineVertexInputStateCreateInfo::default()
        .vertex_binding_descriptions(&bindings)
        .vertex_attribute_descriptions(&attrs);
    let ia = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(vk::PrimitiveTopology::from_raw(s.topology))
        .primitive_restart_enable(s.primitive_restart_enable);
    let mut clip_ctl = vk::PipelineViewportDepthClipControlCreateInfoEXT::default()
        .negative_one_to_one(s.negative_one_to_one);
    let mut vp = vk::PipelineViewportStateCreateInfo::default();
    if info.depth_clip_control {
        vp = vp.push_next(&mut clip_ctl);
    } else if s.negative_one_to_one {
        return Err(Error::Unsupported(
            "negative_one_to_one without VK_EXT_depth_clip_control".into(),
        ));
    }
    let mut clip_en = vk::PipelineRasterizationDepthClipStateCreateInfoEXT::default()
        .depth_clip_enable(s.depth_clip_enable);
    let mut prov = vk::PipelineRasterizationProvokingVertexStateCreateInfoEXT::default()
        .provoking_vertex_mode(if s.provoking_vtx_last {
            vk::ProvokingVertexModeEXT::LAST_VERTEX
        } else {
            vk::ProvokingVertexModeEXT::FIRST_VERTEX
        });
    if s.provoking_vtx_last && !info.provoking_vertex_last {
        return Err(Error::Unsupported("provoking vertex last".into()));
    }
    let mut rs = vk::PipelineRasterizationStateCreateInfo::default()
        .polygon_mode(vk::PolygonMode::from_raw(s.polygon_mode))
        .depth_clamp_enable(info.depth_clamp)
        .line_width(1.0);
    if info.depth_clip_enable {
        rs = rs.push_next(&mut clip_en);
    }
    if info.provoking_vertex_last {
        rs = rs.push_next(&mut prov);
    }
    let ms = vk::PipelineMultisampleStateCreateInfo::default()
        .sample_shading_enable(s.sample_shading_enable)
        .rasterization_samples(sample_count(s.samples)?)
        .min_sample_shading(1.0)
        .alpha_to_coverage_enable(s.alpha_to_coverage_enable);
    let mut atts = Vec::with_capacity(color_count);
    for i in 0..color_count {
        if s.color_mask[i] & !0xf != 0 {
            return Err(Error::Unsupported(format!(
                "colour mask {:#x}",
                s.color_mask[i]
            )));
        }
        let src = blend_factor(s.color_srcblend[i])?;
        let dst = blend_factor(s.color_destblend[i])?;
        let op = blend_op(s.color_comb_fcn[i])?;
        let sep = s.separate_alpha_blend[i];
        atts.push(
            vk::PipelineColorBlendAttachmentState::default()
                .color_write_mask(vk::ColorComponentFlags::from_raw(s.color_mask[i]))
                .blend_enable(s.blend_enable[i])
                .src_color_blend_factor(src)
                .dst_color_blend_factor(dst)
                .color_blend_op(op)
                .src_alpha_blend_factor(if sep {
                    blend_factor(s.alpha_srcblend[i])?
                } else {
                    src
                })
                .dst_alpha_blend_factor(if sep {
                    blend_factor(s.alpha_destblend[i])?
                } else {
                    dst
                })
                .alpha_blend_op(if sep {
                    blend_op(s.alpha_comb_fcn[i])?
                } else {
                    op
                }),
        );
    }
    let cb = vk::PipelineColorBlendStateCreateInfo::default().attachments(&atts);
    let dss = vk::PipelineDepthStencilStateCreateInfo::default();
    let dyn_states = graphics_dynamic_states(info);
    let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);
    let formats: Vec<vk::Format> = r.color_formats[..color_count]
        .iter()
        .map(|&f| vk::Format::from_raw(f))
        .collect();
    let rendering = vk::PipelineRenderingCreateInfo::default()
        .color_attachment_formats(&formats)
        .depth_attachment_format(vk::Format::from_raw(r.depth_format))
        .stencil_attachment_format(vk::Format::from_raw(r.stencil_format));
    let tess = vk::PipelineTessellationStateCreateInfo::default()
        .patch_control_points(s.patch_control_points);
    let g = GState {
        cis: &cis,
        vis,
        ia,
        vp,
        rs,
        ms,
        cb,
        dss: key.has_depth_stencil().then_some(dss),
        dynamic,
        rendering,
        tess: (s.patch_control_points != 0).then_some(tess),
        mesh,
        layout: layout.raw,
    };
    f(&g)
}

/// `CreateHostPipeline(key, stages)`: a graphics pipeline for dynamic rendering.
///
/// `stages` follows `key.stage_ids`: VS/LS/mesh, HS, TES, PS. Rectangle lists get generated
/// tessellation stages from `rect_parameters` (the pixel module's stored rect parameters);
/// task-payload mesh modules (`mesh_task`) get the task stage of [`crate::task`].
pub fn create_graphics(
    dev: &Arc<PipelineDevice>,
    layout: &Arc<Layout>,
    key: &GraphicsPipelineKey,
    stages: [Option<&ShaderModule>; 4],
    rect_parameters: &[RectListParameter],
    cache: vk::PipelineCache,
    optimize: bool,
) -> Result<(Pipeline, CreateTiming), Error> {
    graphics_state(dev, layout, key, stages, rect_parameters, |g| {
        let mut flags = vk::PipelineCreateFlags::empty();
        if !optimize {
            flags |= vk::PipelineCreateFlags::DISABLE_OPTIMIZATION;
        }
        let mut rendering = g.rendering;
        let mut ci = vk::GraphicsPipelineCreateInfo::default()
            .flags(flags)
            .stages(g.cis)
            .viewport_state(&g.vp)
            .rasterization_state(&g.rs)
            .multisample_state(&g.ms)
            .color_blend_state(&g.cb)
            .dynamic_state(&g.dynamic)
            .layout(g.layout)
            .push_next(&mut rendering);
        if !g.mesh {
            ci = ci.vertex_input_state(&g.vis).input_assembly_state(&g.ia);
        }
        if let Some(t) = &g.tess {
            ci = ci.tessellation_state(t);
        }
        if let Some(d) = &g.dss {
            ci = ci.depth_stencil_state(d);
        }
        let (raw, driver_ns) = create_one(dev, cache, &ci, "vkCreateGraphicsPipelines")?;
        Ok((
            Pipeline {
                dev: Arc::clone(dev),
                raw,
                layout: Arc::clone(layout),
                bind_point: vk::PipelineBindPoint::GRAPHICS,
                unoptimized: !optimize,
            },
            CreateTiming { driver_ns },
        ))
    })
}

fn create_one(
    dev: &PipelineDevice,
    cache: vk::PipelineCache,
    ci: &vk::GraphicsPipelineCreateInfo<'_>,
    what: &'static str,
) -> Result<(vk::Pipeline, u64), Error> {
    let t = std::time::Instant::now();
    // SAFETY: valid device and cache; every struct `ci` references is alive for the call
    // (locals of `graphics_state` or of the caller).
    let res = unsafe {
        dev.raw
            .create_graphics_pipelines(cache, std::slice::from_ref(ci), None)
    };
    let driver_ns = t.elapsed().as_nanos() as u64;
    let raw = res
        .map_err(|(_, e)| vkerr(what)(e))?
        .pop()
        .ok_or(Error::NoPipeline)?;
    Ok((raw, driver_ns))
}

/// The four graphics pipeline library parts of one pipeline (`VK_EXT_graphics_pipeline_library`),
/// kept to re-link an optimised pipeline later without recompiling the shaders from SPIR-V.
pub struct GplLibraries {
    dev: Arc<PipelineDevice>,
    parts: Vec<vk::Pipeline>,
    layout: Arc<Layout>,
    /// Driver time to create the parts.
    pub parts_ns: u64,
}

impl Drop for GplLibraries {
    fn drop(&mut self) {
        for p in &self.parts {
            // Libraries are never bound; deferred like every pipeline anyway.
            self.dev.retire(Retired::Pipeline(*p));
        }
    }
}

impl GplLibraries {
    /// Links the parts: fast (no link-time optimisation) or optimised.
    pub fn link(
        &self,
        cache: vk::PipelineCache,
        optimize: bool,
    ) -> Result<(Pipeline, CreateTiming), Error> {
        let mut li = vk::PipelineLibraryCreateInfoKHR::default().libraries(&self.parts);
        let flags = if optimize {
            vk::PipelineCreateFlags::LINK_TIME_OPTIMIZATION_EXT
        } else {
            vk::PipelineCreateFlags::empty()
        };
        let ci = vk::GraphicsPipelineCreateInfo::default()
            .flags(flags)
            .layout(self.layout.raw)
            .push_next(&mut li);
        let (raw, driver_ns) =
            create_one(&self.dev, cache, &ci, "vkCreateGraphicsPipelines(link)")?;
        Ok((
            Pipeline {
                dev: Arc::clone(&self.dev),
                raw,
                layout: Arc::clone(&self.layout),
                bind_point: vk::PipelineBindPoint::GRAPHICS,
                unoptimized: !optimize,
            },
            CreateTiming { driver_ns },
        ))
    }
}

/// Creates the four library parts of `CreateHostPipeline(key, stages)` (vertex input interface,
/// pre-rasterisation shaders, fragment shader, fragment output interface), retaining link-time
/// optimisation info. Requires the device's graphics pipeline library feature.
pub fn create_graphics_libraries(
    dev: &Arc<PipelineDevice>,
    layout: &Arc<Layout>,
    key: &GraphicsPipelineKey,
    stages: [Option<&ShaderModule>; 4],
    rect_parameters: &[RectListParameter],
    cache: vk::PipelineCache,
) -> Result<GplLibraries, Error> {
    if !dev.info.graphics_pipeline_library {
        return Err(Error::Unsupported(
            "graphics pipeline library not enabled".into(),
        ));
    }
    graphics_state(dev, layout, key, stages, rect_parameters, |g| {
        use vk::GraphicsPipelineLibraryFlagsEXT as L;
        let mut libs = GplLibraries {
            dev: Arc::clone(dev),
            parts: Vec::new(),
            layout: Arc::clone(layout),
            parts_ns: 0,
        };
        let pre: Vec<_> = g
            .cis
            .iter()
            .copied()
            .filter(|c| c.stage != vk::ShaderStageFlags::FRAGMENT)
            .collect();
        let frag: Vec<_> = g
            .cis
            .iter()
            .copied()
            .filter(|c| c.stage == vk::ShaderStageFlags::FRAGMENT)
            .collect();
        let flags = vk::PipelineCreateFlags::LIBRARY_KHR
            | vk::PipelineCreateFlags::RETAIN_LINK_TIME_OPTIMIZATION_INFO_EXT;
        let dss_default = g.dss.unwrap_or_default();
        let parts: &[L] = if g.mesh {
            &[
                L::PRE_RASTERIZATION_SHADERS,
                L::FRAGMENT_SHADER,
                L::FRAGMENT_OUTPUT_INTERFACE,
            ]
        } else {
            &[
                L::VERTEX_INPUT_INTERFACE,
                L::PRE_RASTERIZATION_SHADERS,
                L::FRAGMENT_SHADER,
                L::FRAGMENT_OUTPUT_INTERFACE,
            ]
        };
        for &part in parts {
            let mut gl = vk::GraphicsPipelineLibraryCreateInfoEXT::default().flags(part);
            let mut rendering = g.rendering;
            let mut ci = vk::GraphicsPipelineCreateInfo::default()
                .flags(flags)
                .dynamic_state(&g.dynamic)
                .push_next(&mut gl)
                .push_next(&mut rendering);
            if part == L::VERTEX_INPUT_INTERFACE {
                ci = ci.vertex_input_state(&g.vis).input_assembly_state(&g.ia);
            } else if part == L::PRE_RASTERIZATION_SHADERS {
                ci = ci
                    .stages(&pre)
                    .viewport_state(&g.vp)
                    .rasterization_state(&g.rs)
                    .layout(g.layout);
                if let Some(t) = &g.tess {
                    ci = ci.tessellation_state(t);
                }
            } else if part == L::FRAGMENT_SHADER {
                // With dynamic rendering the fragment shader part always needs depth/stencil
                // state (the default struct when there is no depth attachment).
                ci = ci
                    .stages(&frag)
                    .multisample_state(&g.ms)
                    .layout(g.layout)
                    .depth_stencil_state(&dss_default);
            } else {
                ci = ci.color_blend_state(&g.cb).multisample_state(&g.ms);
            }
            let (raw, ns) = create_one(dev, cache, &ci, "vkCreateGraphicsPipelines(library)")?;
            libs.parts.push(raw);
            libs.parts_ns += ns;
        }
        Ok(libs)
    })
}

/// The driver's `VkPipelineCache`, persisted to a file with a size budget.
pub struct DriverCache {
    dev: Arc<PipelineDevice>,
    raw: vk::PipelineCache,
    /// Bytes loaded at creation (0 = started empty).
    pub loaded_bytes: usize,
    /// Why the file was not used, if it was not.
    pub rejected: Option<String>,
}

/// Header of a Vulkan pipeline cache blob (`VkPipelineCacheHeaderVersionOne`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CacheHeader {
    pub header_size: u32,
    pub version: u32,
    pub vendor_id: u32,
    pub device_id: u32,
    pub uuid: [u8; 16],
}

/// Parses a cache blob header; `None` when too short.
#[must_use]
pub fn parse_cache_header(b: &[u8]) -> Option<CacheHeader> {
    if b.len() < 32 {
        return None;
    }
    let u = |o: usize| u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]]);
    let mut uuid = [0u8; 16];
    uuid.copy_from_slice(&b[16..32]);
    Some(CacheHeader {
        header_size: u(0),
        version: u(4),
        vendor_id: u(8),
        device_id: u(12),
        uuid,
    })
}

impl DriverCache {
    /// Creates the cache, seeded from `path` when it exists, is within `budget` bytes and its
    /// header matches this device (otherwise starts empty and records why).
    pub fn open(
        dev: &Arc<PipelineDevice>,
        path: Option<&Path>,
        budget: u64,
    ) -> Result<Self, Error> {
        let mut data = Vec::new();
        let mut rejected = None;
        if let Some(p) = path {
            match std::fs::metadata(p) {
                Ok(m) if m.len() > budget => {
                    rejected = Some(format!("file {} bytes > budget {budget}", m.len()))
                }
                Ok(_) => match std::fs::read(p) {
                    Ok(d) => match parse_cache_header(&d) {
                        Some(h)
                            if h.vendor_id == dev.info.vendor_id
                                && h.device_id == dev.info.device_id
                                && h.uuid == dev.info.pipeline_cache_uuid =>
                        {
                            data = d;
                        }
                        Some(_) => rejected = Some("header for another device or driver".into()),
                        None => rejected = Some("truncated header".into()),
                    },
                    Err(e) => rejected = Some(e.to_string()),
                },
                Err(_) => {}
            }
        }
        let ci = vk::PipelineCacheCreateInfo::default().initial_data(&data);
        // SAFETY: valid device; data checked to belong to this device (the driver validates too).
        let raw = unsafe { dev.raw.create_pipeline_cache(&ci, None) }
            .map_err(vkerr("vkCreatePipelineCache"))?;
        Ok(Self {
            dev: Arc::clone(dev),
            raw,
            loaded_bytes: data.len(),
            rejected,
        })
    }

    #[must_use]
    pub fn raw(&self) -> vk::PipelineCache {
        self.raw
    }

    /// Current blob size.
    pub fn size(&self) -> Result<usize, Error> {
        // SAFETY: valid cache.
        Ok(unsafe { self.dev.raw.get_pipeline_cache_data(self.raw) }
            .map_err(vkerr("vkGetPipelineCacheData"))?
            .len())
    }

    /// Writes the blob to `path` (temp file + rename) if it fits `budget`; returns the bytes
    /// written, or 0 when over budget (the file is left as it was).
    pub fn save(&self, path: &Path, budget: u64) -> Result<u64, Error> {
        // SAFETY: valid cache.
        let d = unsafe { self.dev.raw.get_pipeline_cache_data(self.raw) }
            .map_err(vkerr("vkGetPipelineCacheData"))?;
        if d.len() as u64 > budget {
            return Ok(0);
        }
        let tmp = path.with_extension("tmp");
        std::fs::write(&tmp, &d).map_err(|e| Error::Io(e.to_string()))?;
        std::fs::rename(&tmp, path).map_err(|e| Error::Io(e.to_string()))?;
        Ok(d.len() as u64)
    }
}

impl Drop for DriverCache {
    fn drop(&mut self) {
        // SAFETY: no create call uses the cache any more (it is borrowed for each call).
        unsafe { self.dev.raw.destroy_pipeline_cache(self.raw, None) };
    }
}

/// Guest buffer format number -> Vulkan format (non-block entries of the renderer's table).
const VERTEX_FORMATS: &[(u8, vk::Format)] = &[
    (1, vk::Format::R8_UNORM),                    // k8UNorm
    (2, vk::Format::R8_SNORM),                    // k8SNorm
    (3, vk::Format::R8_USCALED),                  // k8UScaled
    (4, vk::Format::R8_SSCALED),                  // k8SScaled
    (5, vk::Format::R8_UINT),                     // k8UInt
    (6, vk::Format::R8_SINT),                     // k8SInt
    (7, vk::Format::R16_UNORM),                   // k16UNorm
    (8, vk::Format::R16_SNORM),                   // k16SNorm
    (9, vk::Format::R16_USCALED),                 // k16UScaled
    (10, vk::Format::R16_SSCALED),                // k16SScaled
    (11, vk::Format::R16_UINT),                   // k16UInt
    (12, vk::Format::R16_SINT),                   // k16SInt
    (13, vk::Format::R16_SFLOAT),                 // k16Float
    (14, vk::Format::R8G8_UNORM),                 // k8_8UNorm
    (15, vk::Format::R8G8_SNORM),                 // k8_8SNorm
    (16, vk::Format::R8G8_USCALED),               // k8_8UScaled
    (17, vk::Format::R8G8_SSCALED),               // k8_8SScaled
    (18, vk::Format::R8G8_UINT),                  // k8_8UInt
    (19, vk::Format::R8G8_SINT),                  // k8_8SInt
    (20, vk::Format::R32_UINT),                   // k32UInt
    (21, vk::Format::R32_SINT),                   // k32SInt
    (22, vk::Format::R32_SFLOAT),                 // k32Float
    (23, vk::Format::R16G16_UNORM),               // k16_16UNorm
    (24, vk::Format::R16G16_SNORM),               // k16_16SNorm
    (25, vk::Format::R16G16_USCALED),             // k16_16UScaled
    (26, vk::Format::R16G16_SSCALED),             // k16_16SScaled
    (27, vk::Format::R16G16_UINT),                // k16_16UInt
    (28, vk::Format::R16G16_SINT),                // k16_16SInt
    (29, vk::Format::R16G16_SFLOAT),              // k16_16Float
    (36, vk::Format::B10G11R11_UFLOAT_PACK32),    // k11_11_10Float
    (50, vk::Format::A2B10G10R10_UNORM_PACK32),   // k10_10_10_2UNorm
    (51, vk::Format::A2B10G10R10_SNORM_PACK32),   // k10_10_10_2SNorm
    (52, vk::Format::A2B10G10R10_USCALED_PACK32), // k10_10_10_2UScaled
    (54, vk::Format::A2B10G10R10_UINT_PACK32),    // k10_10_10_2UInt
    (56, vk::Format::R8G8B8A8_UNORM),             // k8_8_8_8UNorm
    (57, vk::Format::R8G8B8A8_SNORM),             // k8_8_8_8SNorm
    (58, vk::Format::R8G8B8A8_USCALED),           // k8_8_8_8UScaled
    (59, vk::Format::R8G8B8A8_SSCALED),           // k8_8_8_8SScaled
    (60, vk::Format::R8G8B8A8_UINT),              // k8_8_8_8UInt
    (61, vk::Format::R8G8B8A8_SINT),              // k8_8_8_8SInt
    (62, vk::Format::R32G32_UINT),                // k32_32UInt
    (63, vk::Format::R32G32_SINT),                // k32_32SInt
    (64, vk::Format::R32G32_SFLOAT),              // k32_32Float
    (65, vk::Format::R16G16B16A16_UNORM),         // k16_16_16_16UNorm
    (66, vk::Format::R16G16B16A16_SNORM),         // k16_16_16_16SNorm
    (67, vk::Format::R16G16B16A16_USCALED),       // k16_16_16_16UScaled
    (68, vk::Format::R16G16B16A16_SSCALED),       // k16_16_16_16SScaled
    (69, vk::Format::R16G16B16A16_UINT),          // k16_16_16_16UInt
    (70, vk::Format::R16G16B16A16_SINT),          // k16_16_16_16SInt
    (71, vk::Format::R16G16B16A16_SFLOAT),        // k16_16_16_16Float
    (72, vk::Format::R32G32B32_UINT),             // k32_32_32UInt
    (73, vk::Format::R32G32B32_SINT),             // k32_32_32SInt
    (74, vk::Format::R32G32B32_SFLOAT),           // k32_32_32Float
    (75, vk::Format::R32G32B32A32_UINT),          // k32_32_32_32UInt
    (76, vk::Format::R32G32B32A32_SINT),          // k32_32_32_32SInt
    (77, vk::Format::R32G32B32A32_SFLOAT),        // k32_32_32_32Float
    (128, vk::Format::R8_UNORM),                  // k8Srgb
    (129, vk::Format::R8G8_UNORM),                // k8_8Srgb
    (130, vk::Format::R8G8B8A8_SRGB),             // k8_8_8_8Srgb
    (132, vk::Format::E5B9G9R9_UFLOAT_PACK32),    // k9_9_9_5Float
    (133, vk::Format::B5G6R5_UNORM_PACK16),       // k5_6_5UNorm
    (134, vk::Format::A1R5G5B5_UNORM_PACK16),     // k5_5_5_1UNorm
    (135, vk::Format::R5G5B5A1_UNORM_PACK16),     // k1_5_5_5UNorm
    (136, vk::Format::R4G4B4A4_UNORM_PACK16),     // k4_4_4_4UNorm
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats_and_factors() {
        assert_eq!(input_format(121, 0), vk::Format::R16G16_SFLOAT);
        assert_eq!(input_format(113, 2), vk::Format::R32G32_SFLOAT);
        assert_eq!(input_format(200, 0), vk::Format::UNDEFINED);
        assert_eq!(
            blend_factor(0x14).unwrap(),
            vk::BlendFactor::ONE_MINUS_CONSTANT_ALPHA
        );
        assert!(blend_factor(0x0b).is_err());
        assert!(blend_op(5).is_err());
        assert!(sample_count(3).is_err());
        let h = parse_cache_header(&[0u8; 40]).unwrap();
        assert_eq!(h.vendor_id, 0);
        assert!(parse_cache_header(&[0u8; 10]).is_none());
    }
}
