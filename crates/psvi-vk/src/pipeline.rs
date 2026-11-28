//! Shader modules, pipeline layouts (set layouts + push-constant ranges), graphics pipelines
//! for dynamic rendering with plain state builders, compute pipelines with specialisation
//! constants, and the compiler statistics of `VK_KHR_pipeline_executable_properties`.
//!
//! Everything here also works on a [`crate::CompileContext`] (compile-only, cannot submit).

use std::ffi::CStr;
use std::sync::Arc;

use ash::vk;
use serde::{Deserialize, Serialize};

use crate::context::{DeviceContext, DeviceShared};
use crate::descriptor::{DescriptorSetLayout, SetLayoutKind};
use crate::error::{VkError, VkResultExt};
use crate::lifetime::Garbage;

/// A pipeline layout: descriptor-set layouts and push-constant ranges.
pub struct Layout {
    shared: Arc<DeviceShared>,
    pub(crate) raw: vk::PipelineLayout,
    /// Highest end of any push range.
    pub(crate) push_size: u32,
    /// Union of the push ranges' stages.
    pub(crate) push_stages: vk::ShaderStageFlags,
    ranges: Vec<vk::PushConstantRange>,
    sets: Vec<Arc<DescriptorSetLayout>>,
    /// Index of the push-descriptor set, if any.
    pub(crate) push_set: Option<u32>,
}

impl Layout {
    /// A layout with one push-constant range covering `push_size` bytes for `push_stages` and no
    /// sets. `push_size` must be a multiple of 4 and within the device limit.
    pub fn new(
        ctx: &impl DeviceContext,
        name: &str,
        push_size: u32,
        push_stages: vk::ShaderStageFlags,
    ) -> Result<Self, VkError> {
        let ranges = [vk::PushConstantRange {
            stage_flags: push_stages,
            offset: 0,
            size: push_size,
        }];
        Self::with_sets(ctx, name, &[], if push_size > 0 { &ranges } else { &[] })
    }

    /// A layout with descriptor-set layouts (set `i` = `sets[i]`) and push-constant ranges.
    /// At most one set may be a push-descriptor set.
    pub fn with_sets(
        ctx: &impl DeviceContext,
        name: &str,
        sets: &[Arc<DescriptorSetLayout>],
        ranges: &[vk::PushConstantRange],
    ) -> Result<Self, VkError> {
        let shared = ctx.shared();
        let lim = &shared.caps.limits;
        let mut push_size = 0u32;
        let mut push_stages = vk::ShaderStageFlags::empty();
        for r in ranges {
            let end = r.offset.checked_add(r.size);
            if r.offset % 4 != 0
                || r.size % 4 != 0
                || r.size == 0
                || end.is_none_or(|e| e > lim.max_push_constants_size)
                || r.stage_flags.is_empty()
            {
                return Err(VkError::Unsupported(format!(
                    "push constant range {}+{} (limit {})",
                    r.offset, r.size, lim.max_push_constants_size
                )));
            }
            push_size = push_size.max(end.unwrap_or(0));
            push_stages |= r.stage_flags;
        }
        if sets.len() > lim.max_bound_descriptor_sets as usize {
            return Err(VkError::Unsupported(format!(
                "{} sets > maxBoundDescriptorSets {}",
                sets.len(),
                lim.max_bound_descriptor_sets
            )));
        }
        let pushes: Vec<usize> = sets
            .iter()
            .enumerate()
            .filter(|(_, s)| s.kind() == SetLayoutKind::Push)
            .map(|(i, _)| i)
            .collect();
        if pushes.len() > 1 {
            return Err(VkError::Misuse(
                "more than one push-descriptor set in a layout",
            ));
        }
        let raws: Vec<vk::DescriptorSetLayout> = sets.iter().map(|s| s.raw()).collect();
        let ci = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(&raws)
            .push_constant_ranges(ranges);
        // SAFETY: valid device; set layouts are alive (held below); arrays are locals.
        let raw = unsafe { shared.device.create_pipeline_layout(&ci, None) }
            .ctx("vkCreatePipelineLayout")?;
        shared.name(raw, name);
        Ok(Self {
            shared: Arc::clone(shared),
            raw,
            push_size,
            push_stages,
            ranges: ranges.to_vec(),
            sets: sets.to_vec(),
            push_set: pushes.first().map(|&i| i as u32),
        })
    }

    #[inline]
    #[must_use]
    pub fn raw(&self) -> vk::PipelineLayout {
        self.raw
    }
    #[must_use]
    pub fn sets(&self) -> &[Arc<DescriptorSetLayout>] {
        &self.sets
    }
    #[must_use]
    pub fn push_ranges(&self) -> &[vk::PushConstantRange] {
        &self.ranges
    }
    /// The push-descriptor set index, if the layout has one.
    #[must_use]
    pub fn push_descriptor_set(&self) -> Option<u32> {
        self.push_set
    }

    /// Whether `vkCmdPushConstants(stages, offset, len)` is valid for this layout: every byte
    /// covered for every stage, and every overlapping range's stages included.
    #[inline]
    pub(crate) fn push_ok(&self, stages: vk::ShaderStageFlags, offset: u32, len: u32) -> bool {
        if offset % 4 != 0 || len % 4 != 0 || len == 0 || stages.is_empty() {
            return false;
        }
        let Some(end) = offset.checked_add(len) else {
            return false;
        };
        if end > self.push_size {
            return false;
        }
        // Fast path: one range (the common case).
        if let [r] = self.ranges.as_slice() {
            return r.offset <= offset && end <= r.offset + r.size && stages == r.stage_flags;
        }
        let mut covered = vk::ShaderStageFlags::empty();
        for r in &self.ranges {
            let (rs, re) = (r.offset, r.offset + r.size);
            if rs < end && offset < re {
                if !stages.contains(r.stage_flags) {
                    return false;
                }
                if rs <= offset && end <= re {
                    covered |= r.stage_flags;
                }
            }
        }
        // Each stage must have one range covering the whole span (conservative).
        covered.contains(stages)
    }
}

impl Drop for Layout {
    fn drop(&mut self) {
        self.shared.retire(Garbage::PipelineLayout(self.raw));
    }
}

/// A shader module. May be dropped once its pipelines exist.
pub struct ShaderModule {
    shared: Arc<DeviceShared>,
    raw: vk::ShaderModule,
}

impl ShaderModule {
    /// From SPIR-V bytes (little-endian words; size and magic checked).
    pub fn new(ctx: &impl DeviceContext, name: &str, spirv: &[u8]) -> Result<Self, VkError> {
        if spirv.is_empty() || spirv.len() % 4 != 0 {
            return Err(VkError::Misuse(
                "SPIR-V must be a non-empty multiple of 4 bytes",
            ));
        }
        let words: Vec<u32> = spirv
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        Self::from_words(ctx, name, &words)
    }

    /// From SPIR-V words.
    pub fn from_words(
        ctx: &impl DeviceContext,
        name: &str,
        words: &[u32],
    ) -> Result<Self, VkError> {
        Self::create(ctx.shared(), name, words)
    }

    fn create(shared: &Arc<DeviceShared>, name: &str, words: &[u32]) -> Result<Self, VkError> {
        if words.first() != Some(&0x0723_0203) {
            return Err(VkError::Misuse("not SPIR-V (bad magic)"));
        }
        let ci = vk::ShaderModuleCreateInfo::default().code(words);
        // SAFETY: valid device; code is well-formed in size and magic; content is validated by
        // the driver/validation layer.
        let raw =
            unsafe { shared.device.create_shader_module(&ci, None) }.ctx("vkCreateShaderModule")?;
        shared.name(raw, name);
        Ok(Self {
            shared: Arc::clone(shared),
            raw,
        })
    }

    #[inline]
    #[must_use]
    pub fn raw(&self) -> vk::ShaderModule {
        self.raw
    }
}

impl Drop for ShaderModule {
    fn drop(&mut self) {
        self.shared.retire(Garbage::ShaderModule(self.raw));
    }
}

/// Specialisation constants (builder).
#[derive(Debug, Clone, Default)]
pub struct SpecConstants {
    entries: Vec<vk::SpecializationMapEntry>,
    data: Vec<u8>,
}

impl SpecConstants {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
    fn push(mut self, id: u32, bytes: &[u8]) -> Self {
        self.entries.push(vk::SpecializationMapEntry {
            constant_id: id,
            offset: self.data.len() as u32,
            size: bytes.len(),
        });
        self.data.extend_from_slice(bytes);
        self
    }
    #[must_use]
    pub fn u32(self, id: u32, v: u32) -> Self {
        self.push(id, &v.to_le_bytes())
    }
    #[must_use]
    pub fn i32(self, id: u32, v: i32) -> Self {
        self.push(id, &v.to_le_bytes())
    }
    #[must_use]
    pub fn f32(self, id: u32, v: f32) -> Self {
        self.push(id, &v.to_le_bytes())
    }
    /// Booleans are 32-bit `VkBool32` in specialisation data.
    #[must_use]
    pub fn bool(self, id: u32, v: bool) -> Self {
        self.push(id, &u32::from(v).to_le_bytes())
    }
    fn info(&self) -> vk::SpecializationInfo<'_> {
        vk::SpecializationInfo::default()
            .map_entries(&self.entries)
            .data(&self.data)
    }
}

/// One shader stage of a pipeline.
#[derive(Clone, Copy)]
pub struct ShaderStage<'a> {
    pub stage: vk::ShaderStageFlags,
    pub module: &'a ShaderModule,
    pub entry: &'a CStr,
    pub spec: Option<&'a SpecConstants>,
}

impl<'a> ShaderStage<'a> {
    #[must_use]
    pub fn new(stage: vk::ShaderStageFlags, module: &'a ShaderModule) -> Self {
        Self {
            stage,
            module,
            entry: c"main",
            spec: None,
        }
    }
    #[must_use]
    pub fn vertex(module: &'a ShaderModule) -> Self {
        Self::new(vk::ShaderStageFlags::VERTEX, module)
    }
    #[must_use]
    pub fn fragment(module: &'a ShaderModule) -> Self {
        Self::new(vk::ShaderStageFlags::FRAGMENT, module)
    }
    #[must_use]
    pub fn spec(mut self, s: &'a SpecConstants) -> Self {
        self.spec = Some(s);
        self
    }
    #[must_use]
    pub fn entry(mut self, e: &'a CStr) -> Self {
        self.entry = e;
        self
    }
}

/// Rasterisation state.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RasterState {
    pub polygon_mode: vk::PolygonMode,
    pub cull_mode: vk::CullModeFlags,
    pub front_face: vk::FrontFace,
    pub depth_clamp: bool,
    pub rasterizer_discard: bool,
    /// (constant factor, clamp, slope factor).
    pub depth_bias: Option<(f32, f32, f32)>,
    pub line_width: f32,
}

impl Default for RasterState {
    fn default() -> Self {
        Self {
            polygon_mode: vk::PolygonMode::FILL,
            cull_mode: vk::CullModeFlags::NONE,
            front_face: vk::FrontFace::COUNTER_CLOCKWISE,
            depth_clamp: false,
            rasterizer_discard: false,
            depth_bias: None,
            line_width: 1.0,
        }
    }
}

impl RasterState {
    #[must_use]
    pub fn cull(mut self, mode: vk::CullModeFlags, front: vk::FrontFace) -> Self {
        self.cull_mode = mode;
        self.front_face = front;
        self
    }
}

/// Depth and stencil state.
#[derive(Debug, Clone, Copy, Default)]
pub struct DepthState {
    pub test: bool,
    pub write: bool,
    pub compare: vk::CompareOp,
    /// Depth bounds test range.
    pub bounds: Option<(f32, f32)>,
    /// Front and back stencil state.
    pub stencil: Option<(vk::StencilOpState, vk::StencilOpState)>,
}

impl DepthState {
    /// Depth test and write with `compare`.
    #[must_use]
    pub fn test_write(compare: vk::CompareOp) -> Self {
        Self {
            test: true,
            write: true,
            compare,
            ..Self::default()
        }
    }
    /// Depth test without write.
    #[must_use]
    pub fn test_only(compare: vk::CompareOp) -> Self {
        Self {
            test: true,
            write: false,
            compare,
            ..Self::default()
        }
    }
}

/// Blend state of one colour attachment.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlendAttachment {
    pub enable: bool,
    pub src_color: vk::BlendFactor,
    pub dst_color: vk::BlendFactor,
    pub color_op: vk::BlendOp,
    pub src_alpha: vk::BlendFactor,
    pub dst_alpha: vk::BlendFactor,
    pub alpha_op: vk::BlendOp,
    pub write_mask: vk::ColorComponentFlags,
}

impl Default for BlendAttachment {
    fn default() -> Self {
        Self::opaque()
    }
}

impl BlendAttachment {
    /// No blending, all channels written.
    #[must_use]
    pub const fn opaque() -> Self {
        Self {
            enable: false,
            src_color: vk::BlendFactor::ONE,
            dst_color: vk::BlendFactor::ZERO,
            color_op: vk::BlendOp::ADD,
            src_alpha: vk::BlendFactor::ONE,
            dst_alpha: vk::BlendFactor::ZERO,
            alpha_op: vk::BlendOp::ADD,
            write_mask: vk::ColorComponentFlags::RGBA,
        }
    }
    /// Straight alpha: `src * a + dst * (1 - a)`.
    #[must_use]
    pub const fn alpha() -> Self {
        Self {
            enable: true,
            src_color: vk::BlendFactor::SRC_ALPHA,
            dst_color: vk::BlendFactor::ONE_MINUS_SRC_ALPHA,
            color_op: vk::BlendOp::ADD,
            src_alpha: vk::BlendFactor::ONE,
            dst_alpha: vk::BlendFactor::ONE_MINUS_SRC_ALPHA,
            alpha_op: vk::BlendOp::ADD,
            write_mask: vk::ColorComponentFlags::RGBA,
        }
    }
    /// Additive: `src + dst`.
    #[must_use]
    pub const fn additive() -> Self {
        Self {
            enable: true,
            src_color: vk::BlendFactor::ONE,
            dst_color: vk::BlendFactor::ONE,
            color_op: vk::BlendOp::ADD,
            src_alpha: vk::BlendFactor::ONE,
            dst_alpha: vk::BlendFactor::ONE,
            alpha_op: vk::BlendOp::ADD,
            write_mask: vk::ColorComponentFlags::RGBA,
        }
    }
    fn to_vk(self) -> vk::PipelineColorBlendAttachmentState {
        vk::PipelineColorBlendAttachmentState {
            blend_enable: vk::Bool32::from(self.enable),
            src_color_blend_factor: self.src_color,
            dst_color_blend_factor: self.dst_color,
            color_blend_op: self.color_op,
            src_alpha_blend_factor: self.src_alpha,
            dst_alpha_blend_factor: self.dst_alpha,
            alpha_blend_op: self.alpha_op,
            color_write_mask: self.write_mask,
        }
    }
}

/// Multisample state.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MultisampleState {
    pub samples: vk::SampleCountFlags,
    /// Minimum sample shading fraction.
    pub sample_shading: Option<f32>,
    pub alpha_to_coverage: bool,
}

impl Default for MultisampleState {
    fn default() -> Self {
        Self {
            samples: vk::SampleCountFlags::TYPE_1,
            sample_shading: None,
            alpha_to_coverage: false,
        }
    }
}

/// Pipeline creation flags the wrapper knows.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PipelineFlags {
    /// Capture compiler statistics (`VK_KHR_pipeline_executable_properties`).
    pub capture_statistics: bool,
    /// Capture internal representations (driver IR / ISA text).
    pub capture_internal_representations: bool,
}

impl PipelineFlags {
    fn to_vk(self, shared: &DeviceShared) -> Result<vk::PipelineCreateFlags, VkError> {
        let mut f = vk::PipelineCreateFlags::empty();
        if self.capture_statistics || self.capture_internal_representations {
            if !shared.caps.enabled.pipeline_executable_properties {
                return Err(VkError::Unsupported(
                    "VK_KHR_pipeline_executable_properties".into(),
                ));
            }
            if self.capture_statistics {
                f |= vk::PipelineCreateFlags::CAPTURE_STATISTICS_KHR;
            }
            if self.capture_internal_representations {
                f |= vk::PipelineCreateFlags::CAPTURE_INTERNAL_REPRESENTATIONS_KHR;
            }
        }
        Ok(f)
    }
}

/// A driver pipeline cache with load/save under a byte budget. Data from another driver or
/// device (header vendor/device/UUID mismatch) or above the budget is ignored on load.
pub struct PipelineCache {
    shared: Arc<DeviceShared>,
    raw: vk::PipelineCache,
}

/// What [`PipelineCache::load`] found.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CacheLoad {
    Loaded(u64),
    Missing,
    TooLarge(u64),
    Incompatible,
}

impl PipelineCache {
    /// A cache, optionally seeded with data (validated against this device's header first).
    pub fn new(
        ctx: &impl DeviceContext,
        name: &str,
        initial: Option<&[u8]>,
    ) -> Result<Self, VkError> {
        let shared = ctx.shared();
        let data = initial
            .filter(|d| Self::compatible(shared, d))
            .unwrap_or(&[]);
        let ci = vk::PipelineCacheCreateInfo::default().initial_data(data);
        // SAFETY: valid device; the initial data passed the header check (the driver validates
        // the rest and ignores what it does not accept).
        let raw = unsafe { shared.device.create_pipeline_cache(&ci, None) }
            .ctx("vkCreatePipelineCache")?;
        shared.name(raw, name);
        Ok(Self {
            shared: Arc::clone(shared),
            raw,
        })
    }

    fn compatible(s: &DeviceShared, d: &[u8]) -> bool {
        if d.len() < 32 {
            return false;
        }
        let w = |i: usize| u32::from_le_bytes([d[i], d[i + 1], d[i + 2], d[i + 3]]);
        w(0) >= 32
            && w(4) == 1
            && w(8) == s.caps.vendor_id
            && w(12) == s.caps.device_id
            && d[16..32] == s.caps.pipeline_cache_uuid
    }

    /// Loads `path` (at most `max_bytes`); an unusable file gives an empty cache.
    pub fn load(
        ctx: &impl DeviceContext,
        name: &str,
        path: &std::path::Path,
        max_bytes: u64,
    ) -> Result<(Self, CacheLoad), VkError> {
        let len = std::fs::metadata(path).map(|m| m.len()).ok();
        let (data, what) = match len {
            None => (None, CacheLoad::Missing),
            Some(n) if n > max_bytes => (None, CacheLoad::TooLarge(n)),
            Some(n) => match std::fs::read(path) {
                Ok(d) if Self::compatible(ctx.shared(), &d) => (Some(d), CacheLoad::Loaded(n)),
                Ok(_) => (None, CacheLoad::Incompatible),
                Err(_) => (None, CacheLoad::Missing),
            },
        };
        Ok((Self::new(ctx, name, data.as_deref())?, what))
    }

    /// The cache's current data.
    pub fn data(&self) -> Result<Vec<u8>, VkError> {
        // SAFETY: cache of this device; the call synchronises internally per the spec only for
        // pipeline creation, and this wrapper does not mutate the cache concurrently itself.
        unsafe { self.shared.device.get_pipeline_cache_data(self.raw) }
            .ctx("vkGetPipelineCacheData")
    }

    /// Writes the data to `path` atomically (temporary file + rename) unless it exceeds
    /// `max_bytes`. Returns the bytes written (0 when skipped for the budget).
    pub fn save(&self, path: &std::path::Path, max_bytes: u64) -> Result<u64, VkError> {
        let d = self.data()?;
        if d.len() as u64 > max_bytes {
            return Ok(0);
        }
        let tmp = path.with_extension("tmp");
        std::fs::write(&tmp, &d)
            .and_then(|()| std::fs::rename(&tmp, path))
            .map_err(|e| VkError::Unsupported(format!("pipeline cache save: {e}")))?;
        Ok(d.len() as u64)
    }

    /// Merges other caches into this one.
    pub fn merge(&self, others: &[&PipelineCache]) -> Result<(), VkError> {
        let raws: Vec<vk::PipelineCache> = others.iter().map(|c| c.raw).collect();
        // SAFETY: caches of this device; the sources are not this cache (the borrow checker
        // allows it, so it is checked here).
        if raws.contains(&self.raw) {
            return Err(VkError::Misuse("a cache cannot merge into itself"));
        }
        // SAFETY: as above.
        unsafe { self.shared.device.merge_pipeline_caches(self.raw, &raws) }
            .ctx("vkMergePipelineCaches")
    }

    #[must_use]
    pub fn raw(&self) -> vk::PipelineCache {
        self.raw
    }
}

impl Drop for PipelineCache {
    fn drop(&mut self) {
        self.shared.retire(Garbage::PipelineCache(self.raw));
    }
}

/// A full graphics pipeline description for dynamic rendering.
#[derive(Clone)]
pub struct GraphicsPipelineDesc<'a> {
    pub name: &'a str,
    pub stages: &'a [ShaderStage<'a>],
    pub vertex_bindings: &'a [vk::VertexInputBindingDescription],
    pub vertex_attributes: &'a [vk::VertexInputAttributeDescription],
    pub topology: vk::PrimitiveTopology,
    pub primitive_restart: bool,
    pub raster: RasterState,
    pub depth: DepthState,
    /// One entry per colour attachment.
    pub blend: &'a [BlendAttachment],
    pub blend_constants: [f32; 4],
    pub logic_op: Option<vk::LogicOp>,
    pub multisample: MultisampleState,
    pub color_formats: &'a [vk::Format],
    pub depth_format: vk::Format,
    pub stencil_format: vk::Format,
    /// Dynamic states (viewport and scissor are always dynamic and need not be listed).
    pub dynamic_states: &'a [vk::DynamicState],
    pub viewport_count: u32,
    pub flags: PipelineFlags,
    pub cache: Option<&'a PipelineCache>,
}

impl<'a> GraphicsPipelineDesc<'a> {
    /// Triangle list, no vertex input, no depth, opaque colour attachments of `color_formats`.
    #[must_use]
    pub fn new(
        name: &'a str,
        stages: &'a [ShaderStage<'a>],
        color_formats: &'a [vk::Format],
    ) -> Self {
        Self {
            name,
            stages,
            vertex_bindings: &[],
            vertex_attributes: &[],
            topology: vk::PrimitiveTopology::TRIANGLE_LIST,
            primitive_restart: false,
            raster: RasterState::default(),
            depth: DepthState::default(),
            blend: &[],
            blend_constants: [0.0; 4],
            logic_op: None,
            multisample: MultisampleState::default(),
            color_formats,
            depth_format: vk::Format::UNDEFINED,
            stencil_format: vk::Format::UNDEFINED,
            dynamic_states: &[],
            viewport_count: 1,
            flags: PipelineFlags::default(),
            cache: None,
        }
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
    flags: PipelineFlags,
}

impl GraphicsPipeline {
    /// The simple pipeline of [`GraphicsDesc`].
    pub fn new(
        ctx: &impl DeviceContext,
        layout: Arc<Layout>,
        d: &GraphicsDesc<'_>,
    ) -> Result<Self, VkError> {
        let vs = ShaderModule::new(ctx, d.name, d.vertex_spirv)?;
        let fs = ShaderModule::new(ctx, d.name, d.fragment_spirv)?;
        let stages = [ShaderStage::vertex(&vs), ShaderStage::fragment(&fs)];
        Self::with_desc(
            ctx,
            layout,
            &GraphicsPipelineDesc::new(d.name, &stages, d.color_formats),
        )
    }

    /// A pipeline from the full description.
    pub fn with_desc(
        ctx: &impl DeviceContext,
        layout: Arc<Layout>,
        d: &GraphicsPipelineDesc<'_>,
    ) -> Result<Self, VkError> {
        let shared = ctx.shared();
        if d.stages.is_empty() {
            return Err(VkError::Misuse("graphics pipeline without stages"));
        }
        if !d.blend.is_empty() && d.blend.len() != d.color_formats.len() {
            return Err(VkError::Misuse("one blend entry per colour attachment"));
        }
        if d.blend.len() > 1
            && d.blend.windows(2).any(|w| w[0] != w[1])
            && !shared.caps.enabled.independent_blend
        {
            return Err(VkError::Unsupported("independent blend".into()));
        }
        let infos: Vec<vk::SpecializationInfo<'_>> = d
            .stages
            .iter()
            .map(|s| s.spec.map(SpecConstants::info).unwrap_or_default())
            .collect();
        let stages: Vec<vk::PipelineShaderStageCreateInfo<'_>> = d
            .stages
            .iter()
            .zip(&infos)
            .map(|(s, info)| {
                let ci = vk::PipelineShaderStageCreateInfo::default()
                    .stage(s.stage)
                    .module(s.module.raw)
                    .name(s.entry);
                if s.spec.is_some() {
                    ci.specialization_info(info)
                } else {
                    ci
                }
            })
            .collect();
        let vi = vk::PipelineVertexInputStateCreateInfo::default()
            .vertex_binding_descriptions(d.vertex_bindings)
            .vertex_attribute_descriptions(d.vertex_attributes);
        let ia = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(d.topology)
            .primitive_restart_enable(d.primitive_restart);
        let vp = vk::PipelineViewportStateCreateInfo::default()
            .viewport_count(d.viewport_count.max(1))
            .scissor_count(d.viewport_count.max(1));
        let r = &d.raster;
        let (bias_c, bias_clamp, bias_s) = r.depth_bias.unwrap_or((0.0, 0.0, 0.0));
        let rs = vk::PipelineRasterizationStateCreateInfo::default()
            .polygon_mode(r.polygon_mode)
            .cull_mode(r.cull_mode)
            .front_face(r.front_face)
            .depth_clamp_enable(r.depth_clamp)
            .rasterizer_discard_enable(r.rasterizer_discard)
            .depth_bias_enable(r.depth_bias.is_some())
            .depth_bias_constant_factor(bias_c)
            .depth_bias_clamp(bias_clamp)
            .depth_bias_slope_factor(bias_s)
            .line_width(r.line_width);
        let m = &d.multisample;
        let ms = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(m.samples)
            .sample_shading_enable(m.sample_shading.is_some())
            .min_sample_shading(m.sample_shading.unwrap_or(0.0))
            .alpha_to_coverage_enable(m.alpha_to_coverage);
        let z = &d.depth;
        let (front, back) = z.stencil.unwrap_or_default();
        let (bmin, bmax) = z.bounds.unwrap_or((0.0, 1.0));
        let ds = vk::PipelineDepthStencilStateCreateInfo::default()
            .depth_test_enable(z.test)
            .depth_write_enable(z.write)
            .depth_compare_op(z.compare)
            .depth_bounds_test_enable(z.bounds.is_some())
            .min_depth_bounds(bmin)
            .max_depth_bounds(bmax)
            .stencil_test_enable(z.stencil.is_some())
            .front(front)
            .back(back);
        let atts: Vec<vk::PipelineColorBlendAttachmentState> = if d.blend.is_empty() {
            d.color_formats
                .iter()
                .map(|_| BlendAttachment::opaque().to_vk())
                .collect()
        } else {
            d.blend.iter().map(|b| b.to_vk()).collect()
        };
        let cb = vk::PipelineColorBlendStateCreateInfo::default()
            .attachments(&atts)
            .logic_op_enable(d.logic_op.is_some())
            .logic_op(d.logic_op.unwrap_or(vk::LogicOp::COPY))
            .blend_constants(d.blend_constants);
        let mut dyns = vec![vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
        for s in d.dynamic_states {
            if !dyns.contains(s) {
                dyns.push(*s);
            }
        }
        let dy = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyns);
        let mut rendering = vk::PipelineRenderingCreateInfo::default()
            .color_attachment_formats(d.color_formats)
            .depth_attachment_format(d.depth_format)
            .stencil_attachment_format(d.stencil_format);
        let ci = vk::GraphicsPipelineCreateInfo::default()
            .flags(d.flags.to_vk(shared)?)
            .stages(&stages)
            .vertex_input_state(&vi)
            .input_assembly_state(&ia)
            .viewport_state(&vp)
            .rasterization_state(&rs)
            .multisample_state(&ms)
            .depth_stencil_state(&ds)
            .color_blend_state(&cb)
            .dynamic_state(&dy)
            .layout(layout.raw)
            .push_next(&mut rendering);
        // SAFETY: all referenced state structs are locals alive for the call; modules and the
        // layout are alive.
        let raw = unsafe {
            shared.device.create_graphics_pipelines(
                d.cache.map_or(vk::PipelineCache::null(), |c| c.raw),
                &[ci],
                None,
            )
        }
        .map_err(|(_, e)| crate::error::vk_err("vkCreateGraphicsPipelines", e))?
        .pop()
        .ok_or(VkError::Misuse("no pipeline returned"))?;
        shared.name(raw, d.name);
        Ok(Self {
            shared: Arc::clone(shared),
            raw,
            layout,
            flags: d.flags,
        })
    }

    /// A pipeline from a raw create-info (tessellation, depth clip, provoking vertex, required
    /// subgroup sizes, graphics pipeline libraries and fast/optimised linking, ...). The
    /// pipeline is owned by the wrapper and retired on drop like every other pipeline.
    ///
    /// # Safety
    /// `info` must be valid for this device (every handle it references alive, every chained
    /// struct valid); its `layout` must be `layout.raw()`.
    pub unsafe fn from_raw_info(
        ctx: &impl DeviceContext,
        layout: Arc<Layout>,
        name: &str,
        info: &vk::GraphicsPipelineCreateInfo<'_>,
        cache: Option<&PipelineCache>,
    ) -> Result<Self, VkError> {
        let shared = ctx.shared();
        if info.layout != layout.raw {
            return Err(VkError::Misuse(
                "create-info layout differs from the given layout",
            ));
        }
        // SAFETY: caller contract.
        let raw = unsafe {
            shared.device.create_graphics_pipelines(
                cache.map_or(vk::PipelineCache::null(), |c| c.raw),
                std::slice::from_ref(info),
                None,
            )
        }
        .map_err(|(_, e)| crate::error::vk_err("vkCreateGraphicsPipelines", e))?
        .pop()
        .ok_or(VkError::Misuse("no pipeline returned"))?;
        shared.name(raw, name);
        Ok(Self {
            shared: Arc::clone(shared),
            raw,
            layout,
            flags: PipelineFlags {
                capture_statistics: info
                    .flags
                    .contains(vk::PipelineCreateFlags::CAPTURE_STATISTICS_KHR),
                capture_internal_representations: info
                    .flags
                    .contains(vk::PipelineCreateFlags::CAPTURE_INTERNAL_REPRESENTATIONS_KHR),
            },
        })
    }

    #[inline]
    #[must_use]
    pub fn raw(&self) -> vk::Pipeline {
        self.raw
    }
    #[must_use]
    pub fn layout(&self) -> &Layout {
        &self.layout
    }
    /// Compiler statistics per executable (needs `capture_statistics`).
    pub fn executable_statistics(&self) -> Result<Vec<ExecutableStats>, VkError> {
        executable_statistics(&self.shared, self.raw, self.flags)
    }
}

impl Drop for GraphicsPipeline {
    fn drop(&mut self) {
        self.shared.retire(Garbage::Pipeline(self.raw));
    }
}

/// A compute pipeline.
pub struct ComputePipeline {
    shared: Arc<DeviceShared>,
    raw: vk::Pipeline,
    layout: Arc<Layout>,
    flags: PipelineFlags,
}

impl ComputePipeline {
    /// From SPIR-V bytes, entry `main`, no specialisation.
    pub fn new(
        ctx: &impl DeviceContext,
        layout: Arc<Layout>,
        name: &str,
        spirv: &[u8],
    ) -> Result<Self, VkError> {
        let m = ShaderModule::new(ctx, name, spirv)?;
        Self::with_stage(
            ctx,
            layout,
            name,
            &ShaderStage::new(vk::ShaderStageFlags::COMPUTE, &m),
            PipelineFlags::default(),
        )
    }

    /// From a module stage (entry point, specialisation constants) and flags.
    pub fn with_stage(
        ctx: &impl DeviceContext,
        layout: Arc<Layout>,
        name: &str,
        stage: &ShaderStage<'_>,
        flags: PipelineFlags,
    ) -> Result<Self, VkError> {
        Self::with_stage_in(ctx, layout, name, stage, flags, None)
    }

    /// As [`ComputePipeline::with_stage`], through a pipeline cache.
    pub fn with_stage_in(
        ctx: &impl DeviceContext,
        layout: Arc<Layout>,
        name: &str,
        stage: &ShaderStage<'_>,
        flags: PipelineFlags,
        cache: Option<&PipelineCache>,
    ) -> Result<Self, VkError> {
        let shared = ctx.shared();
        if stage.stage != vk::ShaderStageFlags::COMPUTE {
            return Err(VkError::Misuse("compute pipeline needs a compute stage"));
        }
        let info = stage.spec.map(SpecConstants::info).unwrap_or_default();
        let mut st = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(stage.module.raw)
            .name(stage.entry);
        if stage.spec.is_some() {
            st = st.specialization_info(&info);
        }
        let ci = vk::ComputePipelineCreateInfo::default()
            .flags(flags.to_vk(shared)?)
            .stage(st)
            .layout(layout.raw);
        // SAFETY: module and layout are alive; create info borrows locals.
        let raw = unsafe {
            shared.device.create_compute_pipelines(
                cache.map_or(vk::PipelineCache::null(), |c| c.raw),
                &[ci],
                None,
            )
        }
        .map_err(|(_, e)| crate::error::vk_err("vkCreateComputePipelines", e))?
        .pop()
        .ok_or(VkError::Misuse("no pipeline returned"))?;
        shared.name(raw, name);
        Ok(Self {
            shared: Arc::clone(shared),
            raw,
            layout,
            flags,
        })
    }

    #[inline]
    #[must_use]
    pub fn raw(&self) -> vk::Pipeline {
        self.raw
    }
    #[must_use]
    pub fn layout(&self) -> &Layout {
        &self.layout
    }
    /// Compiler statistics per executable (needs `capture_statistics`).
    pub fn executable_statistics(&self) -> Result<Vec<ExecutableStats>, VkError> {
        executable_statistics(&self.shared, self.raw, self.flags)
    }
}

impl Drop for ComputePipeline {
    fn drop(&mut self) {
        self.shared.retire(Garbage::Pipeline(self.raw));
    }
}

/// One statistic value.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum StatValue {
    Bool(bool),
    I64(i64),
    U64(u64),
    F64(f64),
}

/// One statistic.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Statistic {
    pub name: String,
    pub description: String,
    pub value: StatValue,
}

/// Statistics of one pipeline executable (a compiled shader stage or merged stages).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExecutableStats {
    pub name: String,
    pub description: String,
    /// `VkShaderStageFlags` bits.
    pub stages: u32,
    pub subgroup_size: u32,
    pub statistics: Vec<Statistic>,
    /// Text internal representations (name, text), with `capture_internal_representations`.
    pub internal: Vec<(String, String)>,
}

fn c_chars(c: &[std::ffi::c_char]) -> String {
    let bytes: Vec<u8> = c
        .iter()
        .take_while(|&&x| x != 0)
        .map(|&x| x as u8)
        .collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

fn executable_statistics(
    shared: &DeviceShared,
    pipeline: vk::Pipeline,
    flags: PipelineFlags,
) -> Result<Vec<ExecutableStats>, VkError> {
    let exec = shared
        .exec_fn
        .as_ref()
        .ok_or_else(|| VkError::Unsupported("VK_KHR_pipeline_executable_properties".into()))?;
    if !flags.capture_statistics {
        return Err(VkError::Misuse(
            "pipeline was not created with capture_statistics",
        ));
    }
    let pinfo = vk::PipelineInfoKHR::default().pipeline(pipeline);
    // SAFETY: pipeline of this device created with CAPTURE_STATISTICS; the extension is enabled.
    let exes = unsafe { exec.get_pipeline_executable_properties(&pinfo) }
        .ctx("vkGetPipelineExecutablePropertiesKHR")?;
    let mut out = Vec::with_capacity(exes.len());
    for (i, e) in exes.iter().enumerate() {
        let einfo = vk::PipelineExecutableInfoKHR::default()
            .pipeline(pipeline)
            .executable_index(i as u32);
        // SAFETY: as above; executable index from the enumeration.
        let stats = unsafe { exec.get_pipeline_executable_statistics(&einfo) }
            .ctx("vkGetPipelineExecutableStatisticsKHR")?;
        let statistics = stats
            .iter()
            .map(|s| {
                // SAFETY: the union member read is selected by the format the driver reports.
                let value = unsafe {
                    match s.format {
                        vk::PipelineExecutableStatisticFormatKHR::BOOL32 => {
                            StatValue::Bool(s.value.b32 != 0)
                        }
                        vk::PipelineExecutableStatisticFormatKHR::INT64 => {
                            StatValue::I64(s.value.i64)
                        }
                        vk::PipelineExecutableStatisticFormatKHR::FLOAT64 => {
                            StatValue::F64(s.value.f64)
                        }
                        _ => StatValue::U64(s.value.u64),
                    }
                };
                Statistic {
                    name: c_chars(&s.name),
                    description: c_chars(&s.description),
                    value,
                }
            })
            .collect();
        let internal = if flags.capture_internal_representations {
            internal_representations(exec, &einfo).unwrap_or_default()
        } else {
            Vec::new()
        };
        out.push(ExecutableStats {
            name: c_chars(&e.name),
            description: c_chars(&e.description),
            stages: e.stages.as_raw(),
            subgroup_size: e.subgroup_size,
            statistics,
            internal,
        });
    }
    Ok(out)
}

fn internal_representations(
    exec: &ash::khr::pipeline_executable_properties::Device,
    einfo: &vk::PipelineExecutableInfoKHR<'_>,
) -> Result<Vec<(String, String)>, VkError> {
    let f = exec
        .fp()
        .get_pipeline_executable_internal_representations_khr;
    let mut n = 0u32;
    // SAFETY: two-call idiom; first call only writes the count.
    unsafe { f(exec.device(), einfo, &mut n, std::ptr::null_mut()) }
        .result()
        .ctx("vkGetPipelineExecutableInternalRepresentationsKHR")?;
    let mut reps = vec![vk::PipelineExecutableInternalRepresentationKHR::default(); n as usize];
    // SAFETY: `reps` has `n` default-initialised elements (null data pointers): this call
    // fills in the data sizes.
    unsafe { f(exec.device(), einfo, &mut n, reps.as_mut_ptr()) }
        .result()
        .ctx("vkGetPipelineExecutableInternalRepresentationsKHR")?;
    let mut bufs: Vec<Vec<u8>> = reps.iter().map(|r| vec![0u8; r.data_size]).collect();
    for (r, b) in reps.iter_mut().zip(bufs.iter_mut()) {
        r.p_data = b.as_mut_ptr().cast();
    }
    // SAFETY: every element points at a buffer of exactly its reported size, alive until after
    // the call.
    let res = unsafe { f(exec.device(), einfo, &mut n, reps.as_mut_ptr()) };
    if res != vk::Result::SUCCESS && res != vk::Result::INCOMPLETE {
        return Err(crate::error::vk_err(
            "vkGetPipelineExecutableInternalRepresentationsKHR",
            res,
        ));
    }
    Ok(reps
        .iter()
        .zip(bufs)
        .filter(|(r, _)| r.is_text == vk::TRUE)
        .map(|(r, b)| {
            let end = b.iter().position(|&x| x == 0).unwrap_or(b.len());
            (
                c_chars(&r.name),
                String::from_utf8_lossy(&b[..end]).into_owned(),
            )
        })
        .collect())
}
