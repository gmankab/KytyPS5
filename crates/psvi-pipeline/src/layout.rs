//! The translator's fixed binding scheme and the per-pipeline layout derived from it.
//!
//! Pure data, no Vulkan calls. Mirrors the translator's `ir/ShaderIR.h` (`DescriptorBindingKind`,
//! `NativeBinding`, `PushData`, image heap constants) and the renderer's layout construction
//! (`shaders.cpp` `AddLayoutBindings` / `CreateLayouts` / `CreatePipelineLayouts`,
//! `descriptors.cpp` `NativeDescriptorType`, `imageHeap.cpp`).
//!
//! The SPIR-V names `set 0, binding NativeBinding(stage, kind)` for every kind in the module's
//! descriptor mask, with `descriptor_counts[kind]` array elements, and `set 1, binding 0` for the
//! image heap (a sampled-image array of the profile's heap capacity). Push constants are one
//! 128-byte block shared by all stages of a pipeline.
#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};

/// Binding kinds per stage group (`DescriptorBindingKind::Count`).
pub const BINDING_KIND_COUNT: usize = 58;
/// `DescriptorBindingKind::Buffers`.
pub const KIND_BUFFERS: u32 = 0;
/// First image binding kind (`FirstImageBinding`).
pub const KIND_FIRST_IMAGE: u32 = 1;
/// First comparison (depth-compare) sampled image kind.
pub const KIND_FIRST_COMPARISON_IMAGE: u32 = 22;
/// First storage image kind (`FirstStorageImageBinding`).
pub const KIND_FIRST_STORAGE_IMAGE: u32 = 29;
/// `DescriptorBindingKind::Samplers`.
pub const KIND_SAMPLERS: u32 = 51;
/// `DescriptorBindingKind::Gds`.
pub const KIND_GDS: u32 = 52;
/// `DescriptorBindingKind::BdaPagetable`: the address page table.
pub const KIND_BDA_PAGETABLE: u32 = 53;
/// `DescriptorBindingKind::FaultBuffer`.
pub const KIND_FAULT_BUFFER: u32 = 54;
/// `DescriptorBindingKind::FlattenedSrt`.
pub const KIND_FLATTENED_SRT: u32 = 55;
/// `DescriptorBindingKind::ShaderData`.
pub const KIND_SHADER_DATA: u32 = 56;
/// `DescriptorBindingKind::SharedMemory`.
pub const KIND_SHARED_MEMORY: u32 = 57;

/// Push constant block size in bytes (`NativePushConstantSize`, `sizeof(PushData)`).
pub const PUSH_CONSTANT_SIZE: u32 = 128;
/// Push data dwords (`PushData::DwordCount`).
pub const PUSH_DWORDS: u32 = 32;
/// "Not used" marker for push-data offsets (`PushData::NoStart`).
pub const PUSH_NO_START: u32 = u32::MAX;
/// Dwords the mesh draw parameters take at the start of the push block.
pub const PUSH_MESH_DRAW_DWORDS: u32 = 5;
/// The object-id register value sits in the last push dword.
pub const PUSH_OBJECT_ID_DWORD: u32 = PUSH_DWORDS - 1;
/// Set index of the image heap (`ImageHeapSet`).
pub const IMAGE_HEAP_SET: u32 = 1;
/// Largest image heap (`ImageHeapCapacity`); a device with lower limits gets the largest power
/// of two it allows, and the SPIR-V declares that length (`Spirv::Profile::image_heap_capacity`).
pub const IMAGE_HEAP_CAPACITY: u32 = 262_144;
/// Heap slot word: `kind << IMAGE_HEAP_KIND_SHIFT | element`.
pub const IMAGE_HEAP_KIND_SHIFT: u32 = 20;

/// Vulkan shader stage bits (values of `VkShaderStageFlagBits`), kept here so the data model does
/// not depend on a Vulkan binding.
pub mod stage_bits {
    pub const VERTEX: u32 = 0x1;
    pub const TESSELLATION_CONTROL: u32 = 0x2;
    pub const TESSELLATION_EVALUATION: u32 = 0x4;
    pub const FRAGMENT: u32 = 0x10;
    pub const COMPUTE: u32 = 0x20;
    pub const ALL: u32 = 0x7fff_ffff;
    pub const TASK_EXT: u32 = 0x40;
    pub const MESH_EXT: u32 = 0x80;
}

/// Translator shader stage (`ShaderType`, same values as `kyty_shader_stage`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Stage {
    Vertex,
    Pixel,
    Compute,
    Mesh,
    Local,
    TessellationControl,
    TessellationEvaluation,
}

impl Stage {
    /// From the C ABI / `ShaderType` value. `None` for Unknown and out-of-range values.
    #[must_use]
    pub fn from_raw(v: u32) -> Option<Self> {
        Some(match v {
            1 => Self::Vertex,
            2 => Self::Pixel,
            3 => Self::Compute,
            4 => Self::Mesh,
            5 => Self::Local,
            6 => Self::TessellationControl,
            7 => Self::TessellationEvaluation,
            _ => return None,
        })
    }

    #[must_use]
    pub fn raw(self) -> u32 {
        match self {
            Self::Vertex => 1,
            Self::Pixel => 2,
            Self::Compute => 3,
            Self::Mesh => 4,
            Self::Local => 5,
            Self::TessellationControl => 6,
            Self::TessellationEvaluation => 7,
        }
    }

    /// Binding group (`NativeBinding`): PS 1, HS 2, TES 3, everything else 0.
    #[must_use]
    pub fn binding_group(self) -> u32 {
        match self {
            Self::Pixel => 1,
            Self::TessellationControl => 2,
            Self::TessellationEvaluation => 3,
            _ => 0,
        }
    }

    /// Vulkan stage bit (`NativeShaderStage`).
    #[must_use]
    pub fn vk_stage_bit(self) -> u32 {
        match self {
            Self::Vertex | Self::Local => stage_bits::VERTEX,
            Self::Mesh => stage_bits::MESH_EXT,
            Self::TessellationControl => stage_bits::TESSELLATION_CONTROL,
            Self::TessellationEvaluation => stage_bits::TESSELLATION_EVALUATION,
            Self::Pixel => stage_bits::FRAGMENT,
            Self::Compute => stage_bits::COMPUTE,
        }
    }
}

/// `NativeBinding(stage, kind)`: the set-0 binding number of a kind for a stage.
#[must_use]
pub fn native_binding(stage: Stage, kind: u32) -> u32 {
    kind + stage.binding_group() * BINDING_KIND_COUNT as u32
}

/// The Vulkan descriptor type class of a binding kind (`NativeDescriptorType`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum DescriptorClass {
    StorageBuffer,
    SampledImage,
    StorageImage,
    Sampler,
}

/// The opt-in thread-extent binding of an indirect thread-dimension compute program
/// (`DescriptorBindingKind::DispatchThreadExtent`, translator switch
/// `KYTY_GPU_INDIRECT_THREAD_DIM=1`): outside the counted kinds, its bit in
/// `Bindings::descriptor_mask` is all a module states, its count is one. The program reads its
/// thread extent from words 4..6 of this storage buffer instead of the shader data.
pub const KIND_DISPATCH_THREAD_EXTENT: u32 = 63;

/// Descriptors of binding kind `kind` (`Bindings::DescriptorCount`): the module's count, one
/// for [`KIND_DISPATCH_THREAD_EXTENT`], zero for a kind the counts do not have.
#[must_use]
pub fn descriptor_count(counts: &[u32], kind: u32) -> u32 {
    if kind == KIND_DISPATCH_THREAD_EXTENT {
        return 1;
    }
    counts.get(kind as usize).copied().unwrap_or(0)
}

/// `NativeDescriptorType(kind)`; `None` for kinds >= 58 other than
/// [`KIND_DISPATCH_THREAD_EXTENT`].
#[must_use]
pub fn descriptor_class(kind: u32) -> Option<DescriptorClass> {
    match kind {
        KIND_FIRST_IMAGE..KIND_FIRST_STORAGE_IMAGE => Some(DescriptorClass::SampledImage),
        KIND_FIRST_STORAGE_IMAGE..KIND_SAMPLERS => Some(DescriptorClass::StorageImage),
        KIND_SAMPLERS => Some(DescriptorClass::Sampler),
        KIND_BUFFERS | KIND_GDS..=KIND_SHARED_MEMORY | KIND_DISPATCH_THREAD_EXTENT => {
            Some(DescriptorClass::StorageBuffer)
        }
        _ => None,
    }
}

/// A short name for a binding kind, for reports.
#[must_use]
pub fn kind_name(kind: u32) -> String {
    match kind {
        KIND_BUFFERS => "buffers".into(),
        KIND_DISPATCH_THREAD_EXTENT => "dispatch_thread_extent".into(),
        KIND_FIRST_IMAGE..KIND_FIRST_COMPARISON_IMAGE => {
            let k = kind - KIND_FIRST_IMAGE;
            let class = ["float", "uint", "sint"][(k / 7) as usize];
            format!("sampled_{class}_{}", dim_name(k % 7, true))
        }
        KIND_FIRST_COMPARISON_IMAGE..KIND_FIRST_STORAGE_IMAGE => {
            format!(
                "compare_{}",
                dim_name(kind - KIND_FIRST_COMPARISON_IMAGE, true)
            )
        }
        KIND_FIRST_STORAGE_IMAGE..41 => {
            format!("storage_float_{}", kind - KIND_FIRST_STORAGE_IMAGE)
        }
        41..KIND_SAMPLERS => format!("storage_uint_or_atomic_{}", kind - 41),
        KIND_SAMPLERS => "samplers".into(),
        KIND_GDS => "gds".into(),
        KIND_BDA_PAGETABLE => "address_page_table".into(),
        KIND_FAULT_BUFFER => "fault_buffer".into(),
        KIND_FLATTENED_SRT => "flattened_srt".into(),
        KIND_SHADER_DATA => "shader_data".into(),
        KIND_SHARED_MEMORY => "shared_memory".into(),
        _ => format!("kind{kind}"),
    }
}

fn dim_name(d: u32, sampled: bool) -> &'static str {
    match (d, sampled) {
        (0, _) => "1d",
        (1, _) => "1d_array",
        (2, _) => "2d",
        (3, _) => "2d_array",
        (4, true) => "2d_ms",
        (5, true) => "2d_ms_array",
        (6, true) => "3d",
        _ => "dim?",
    }
}

/// What layout and pipeline creation need from one compiled module (`CompiledShaderInfo`),
/// as plain data. Built from the translator's module info by the caller (`psvi-compile`).
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ModuleFacts {
    pub module_id: u64,
    pub shader_hash: u64,
    pub stage: Stage,
    pub wave_size: u32,
    /// `Bindings::descriptor_counts` (58 entries).
    pub descriptor_counts: Vec<u32>,
    /// `Bindings::descriptor_mask`.
    pub descriptor_mask: u64,
    /// `kyty_shader_module_info::info_flags` (KYTY_SHADER_INFO_* bits).
    pub info_flags: u64,
    pub mesh_task: bool,
    /// Components the vertex shader reads per fetch attribute (0 = all).
    pub vertex_fetch_components: Vec<u8>,
    pub param_export_mask: u32,
    pub rect_parameter_count: u32,
    pub push_data_start_dword: u32,
    pub shader_data_dwords: u32,
}

/// `KYTY_SHADER_INFO_*` bits used here.
pub mod info_bits {
    pub const USES_GDS: u64 = 1 << 5;
    pub const USES_IMAGE_HEAP: u64 = 1 << 7;
    pub const SUBGROUP_BALLOT: u64 = 1 << 14;
    pub const SUBGROUP_VOTE: u64 = 1 << 15;
    pub const SUBGROUP_BARRIER: u64 = 1 << 16;
    pub const SUBGROUP_SHUFFLE: u64 = 1 << 17;
    pub const SUBGROUP_ARITHMETIC: u64 = 1 << 18;
    pub const SUBGROUP_LOCAL_INVOCATION_ID: u64 = 1 << 19;
    pub const PIXEL_VALID_MASK: u64 = 1 << 25;
    /// `UsesSubgroupOps` in the renderer.
    pub const SUBGROUP_OPS: u64 = SUBGROUP_BALLOT
        | SUBGROUP_VOTE
        | SUBGROUP_BARRIER
        | SUBGROUP_SHUFFLE
        | SUBGROUP_ARITHMETIC
        | SUBGROUP_LOCAL_INVOCATION_ID
        | PIXEL_VALID_MASK;
}

impl ModuleFacts {
    #[must_use]
    pub fn uses_image_heap(&self) -> bool {
        self.info_flags & info_bits::USES_IMAGE_HEAP != 0
    }
    #[must_use]
    pub fn uses_gds(&self) -> bool {
        self.info_flags & info_bits::USES_GDS != 0
    }
    #[must_use]
    pub fn uses_subgroup_ops(&self) -> bool {
        self.info_flags & info_bits::SUBGROUP_OPS != 0
    }
}

/// `LayoutBinding::kind` of the loop report buffer (no renderer binding kind: above them).
pub const KIND_LOOP_REPORT: u32 = BINDING_KIND_COUNT as u32;

/// One set-0 binding.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct LayoutBinding {
    pub binding: u32,
    pub class: DescriptorClass,
    pub count: u32,
    /// Vulkan stage bits.
    pub stages: u32,
    /// The binding kind (0..58), for reports and descriptor writes.
    pub kind: u32,
}

/// Device limits that decide layout validity and the push-descriptor choice.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct LayoutLimits {
    pub max_push_descriptors: u32,
    pub max_per_stage_storage_buffers: u32,
    pub max_per_stage_resources: u32,
    pub max_per_stage_samplers: u32,
    pub max_set_storage_buffers: u32,
    pub max_set_samplers: u32,
    /// The image heap length the SPIR-V declares (store header profile).
    pub image_heap_capacity: u32,
}

impl LayoutLimits {
    /// Limits that accept everything (for tests and pure-data tools).
    #[must_use]
    pub fn unlimited(max_push_descriptors: u32) -> Self {
        Self {
            max_push_descriptors,
            max_per_stage_storage_buffers: u32::MAX,
            max_per_stage_resources: u32::MAX,
            max_per_stage_samplers: u32::MAX,
            max_set_storage_buffers: u32::MAX,
            max_set_samplers: u32::MAX,
            image_heap_capacity: IMAGE_HEAP_CAPACITY,
        }
    }
}

/// Why a layout cannot be built (each is a safe-lane reason upstream).
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error, Serialize, Deserialize)]
pub enum LayoutError {
    #[error("module descriptor counts have {0} entries, expected 58")]
    CountsLength(usize),
    #[error("descriptor mask names kind {0} >= 58")]
    BadKind(u32),
    #[error("binding {binding} is declared by two stages")]
    DuplicateBinding { binding: u32 },
    #[error("stage bit {stage:#x} exceeds per-stage {what}: {have} > {limit}")]
    StageLimit {
        stage: u32,
        what: &'static str,
        have: u64,
        limit: u32,
    },
    #[error("set exceeds {what}: {have} > {limit}")]
    SetLimit {
        what: &'static str,
        have: u64,
        limit: u32,
    },
    #[error("no stages")]
    NoStages,
}

/// The pipeline layout a set of stage modules needs: set 0 bindings, optional set 1 heap, one
/// push-constant range of 128 bytes. Equal descriptors give interchangeable Vulkan layouts.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PipelineLayoutDesc {
    /// Set-0 bindings in the renderer's order (stage order, then ascending kind).
    pub bindings: Vec<LayoutBinding>,
    /// Push-constant stage bits.
    pub push_stages: u32,
    /// Whether set 1 (image heap) is part of the layout.
    pub uses_image_heap: bool,
    /// Set 0 is a push-descriptor set (total descriptors <= maxPushDescriptors).
    pub push_descriptor: bool,
    /// Image heap length (binding 0 of set 1) when used.
    pub image_heap_capacity: u32,
}

impl PipelineLayoutDesc {
    /// `CreatePipelineLayouts` for `stages` (graphics: VS/LS/mesh, HS, TES, PS order; compute:
    /// one module). Checks the same device limits as the renderer.
    pub fn build(stages: &[&ModuleFacts], limits: &LayoutLimits) -> Result<Self, LayoutError> {
        Self::build_with(stages, limits, crate::fuel::report_enabled())
    }

    /// [`Self::build`] with the loop report bindings (`fuel::host_binds_report`) stated.
    pub fn build_with(
        stages: &[&ModuleFacts],
        limits: &LayoutLimits,
        loop_report: bool,
    ) -> Result<Self, LayoutError> {
        if stages.is_empty() {
            return Err(LayoutError::NoStages);
        }
        let mut bindings = Vec::new();
        let mut push_stages = 0u32;
        let mut uses_image_heap = false;
        for m in stages {
            if m.descriptor_counts.len() != BINDING_KIND_COUNT {
                return Err(LayoutError::CountsLength(m.descriptor_counts.len()));
            }
            let bit = m.stage.vk_stage_bit();
            let mut mask = m.descriptor_mask;
            while mask != 0 {
                let kind = mask.trailing_zeros();
                mask &= mask - 1;
                let class = descriptor_class(kind).ok_or(LayoutError::BadKind(kind))?;
                bindings.push(LayoutBinding {
                    binding: native_binding(m.stage, kind),
                    class,
                    count: descriptor_count(&m.descriptor_counts, kind),
                    stages: bit,
                    kind,
                });
            }
            if loop_report {
                // The loop report buffer of the stage (fuel::host_binds_report): every stage
                // has the binding, whether its module has loops or not, so layout and
                // descriptor writes cannot disagree.
                bindings.push(LayoutBinding {
                    binding: crate::fuel::REPORT_BINDING_BASE + m.stage.binding_group(),
                    class: DescriptorClass::StorageBuffer,
                    count: 1,
                    stages: bit,
                    kind: KIND_LOOP_REPORT,
                });
            }
            uses_image_heap |= m.uses_image_heap();
            push_stages |= bit;
            if m.mesh_task {
                push_stages |= stage_bits::TASK_EXT;
            }
        }
        if push_stages & stage_bits::COMPUTE == 0 {
            push_stages |= stage_bits::FRAGMENT;
        }
        let mut seen: Vec<u32> = bindings.iter().map(|b| b.binding).collect();
        seen.sort_unstable();
        if let Some(w) = seen.windows(2).find(|w| w[0] == w[1]) {
            return Err(LayoutError::DuplicateBinding { binding: w[0] });
        }
        let total = check_limits(&bindings, limits)?;
        Ok(Self {
            bindings,
            push_stages,
            uses_image_heap,
            push_descriptor: total <= u64::from(limits.max_push_descriptors),
            image_heap_capacity: limits.image_heap_capacity,
        })
    }

    /// Total set-0 descriptors.
    #[must_use]
    pub fn descriptor_count(&self) -> u64 {
        self.bindings.iter().map(|b| u64::from(b.count)).sum()
    }

    /// Pool sizes of one set-0 allocation (`DescriptorSetLayoutSizes`), by class.
    #[must_use]
    pub fn pool_sizes(&self) -> Vec<(DescriptorClass, u32)> {
        let mut out: Vec<(DescriptorClass, u32)> = Vec::new();
        for b in &self.bindings {
            if b.count == 0 {
                continue;
            }
            match out.iter_mut().find(|(c, _)| *c == b.class) {
                Some(e) => e.1 += b.count,
                None => out.push((b.class, b.count)),
            }
        }
        out
    }

    /// The set-0 binding of `kind` for `stage`, if the layout has it.
    #[must_use]
    pub fn binding_of(&self, stage: Stage, kind: u32) -> Option<&LayoutBinding> {
        let n = native_binding(stage, kind);
        self.bindings.iter().find(|b| b.binding == n)
    }
}

/// Where the descriptors of one set-0 binding come from when a draw is recorded (the renderer's
/// `CommitBindings` write loop).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DescriptorSource {
    /// The walk's buffer V#s, resolved to buffer ranges, in the module's buffer order.
    Buffers,
    /// The walk's images whose `DescriptorBindingForImage` is this kind, in module image order.
    Images,
    /// The walk's sampler S#s, in module sampler order.
    Samplers,
    /// The global address page table buffer (one per device).
    AddressPageTable,
    /// The global fault buffer.
    FaultBuffer,
    /// This draw's uploaded flattened-SRT words.
    FlattenedSrt,
    /// This draw's shader-data dwords (when not in push constants).
    ShaderData,
    /// Emulated shared memory buffer.
    SharedMemory,
    /// The GDS buffer.
    Gds,
}

/// The source of a binding kind.
#[must_use]
pub fn descriptor_source(kind: u32) -> Option<DescriptorSource> {
    Some(match kind {
        KIND_BUFFERS => DescriptorSource::Buffers,
        KIND_FIRST_IMAGE..KIND_SAMPLERS => DescriptorSource::Images,
        KIND_SAMPLERS => DescriptorSource::Samplers,
        KIND_GDS => DescriptorSource::Gds,
        KIND_BDA_PAGETABLE => DescriptorSource::AddressPageTable,
        KIND_FAULT_BUFFER => DescriptorSource::FaultBuffer,
        KIND_FLATTENED_SRT => DescriptorSource::FlattenedSrt,
        KIND_SHADER_DATA => DescriptorSource::ShaderData,
        KIND_SHARED_MEMORY => DescriptorSource::SharedMemory,
        _ => return None,
    })
}

fn check_limits(bindings: &[LayoutBinding], l: &LayoutLimits) -> Result<u64, LayoutError> {
    let mut total = 0u64;
    let mut storage = 0u64;
    let mut samplers = 0u64;
    let mut per_stage = [(0u64, 0u64, 0u64); 32];
    for b in bindings {
        let n = u64::from(b.count);
        total += n;
        let is_storage = b.class == DescriptorClass::StorageBuffer;
        let is_sampler = b.class == DescriptorClass::Sampler;
        if is_storage {
            storage += n;
        }
        if is_sampler {
            samplers += n;
        }
        let mut st = b.stages;
        while st != 0 {
            let s = st.trailing_zeros() as usize;
            st &= st - 1;
            let e = &mut per_stage[s];
            if is_storage {
                e.0 += n;
            }
            // The renderer counts every non-sampler (buffers included) as a resource.
            if is_sampler {
                e.2 += n;
            } else {
                e.1 += n;
            }
            let stage = 1u32 << s;
            if e.0 > u64::from(l.max_per_stage_storage_buffers) {
                return Err(LayoutError::StageLimit {
                    stage,
                    what: "storage buffers",
                    have: e.0,
                    limit: l.max_per_stage_storage_buffers,
                });
            }
            if e.1 > u64::from(l.max_per_stage_resources) {
                return Err(LayoutError::StageLimit {
                    stage,
                    what: "resources",
                    have: e.1,
                    limit: l.max_per_stage_resources,
                });
            }
            if e.2 > u64::from(l.max_per_stage_samplers) {
                return Err(LayoutError::StageLimit {
                    stage,
                    what: "samplers",
                    have: e.2,
                    limit: l.max_per_stage_samplers,
                });
            }
        }
    }
    if storage > u64::from(l.max_set_storage_buffers) {
        return Err(LayoutError::SetLimit {
            what: "storage buffers",
            have: storage,
            limit: l.max_set_storage_buffers,
        });
    }
    if samplers > u64::from(l.max_set_samplers) {
        return Err(LayoutError::SetLimit {
            what: "samplers",
            have: samplers,
            limit: l.max_set_samplers,
        });
    }
    Ok(total)
}

/// The push-data window (`PushData::Window`): dwords `[begin, end)` no stage has taken yet.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PushWindow {
    pub begin: u32,
    pub end: u32,
}

impl PushWindow {
    /// `PushData::GraphicsWindow(mesh, object_id, user_clip_planes)`.
    #[must_use]
    pub fn graphics(mesh: bool, object_id: bool, user_clip_planes: u32) -> Self {
        let mut w = Self {
            begin: if mesh { PUSH_MESH_DRAW_DWORDS } else { 0 },
            end: if object_id {
                PUSH_OBJECT_ID_DWORD
            } else {
                PUSH_DWORDS
            },
        };
        if user_clip_planes != 0 {
            w.begin = PUSH_MESH_DRAW_DWORDS + 4 * (32 - user_clip_planes.leading_zeros());
        }
        w
    }

    /// The whole block (compute).
    #[must_use]
    pub fn full() -> Self {
        Self {
            begin: 0,
            end: PUSH_DWORDS,
        }
    }

    /// `Window::StartFor(size, stage)`.
    #[must_use]
    pub fn start_for(&self, size: u32, stage: Stage) -> u32 {
        if size == 0 || size > self.end.saturating_sub(self.begin) {
            return PUSH_NO_START;
        }
        if stage == Stage::Pixel {
            self.end - size
        } else {
            self.begin
        }
    }

    /// `Bindings::AdvancePushData`: after a stage took `[start, start + shader_data_dwords)`.
    pub fn advance(&mut self, stage: Stage, push_data_start_dword: u32, shader_data_dwords: u32) {
        if push_data_start_dword == PUSH_NO_START {
            return;
        }
        if stage == Stage::Pixel {
            self.end = push_data_start_dword;
        } else {
            self.begin = push_data_start_dword + shader_data_dwords;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn facts(stage: Stage, kinds: &[(u32, u32)], flags: u64) -> ModuleFacts {
        let mut counts = vec![0u32; BINDING_KIND_COUNT];
        let mut mask = 0u64;
        for &(k, n) in kinds {
            counts[k as usize] = n;
            mask |= 1 << k;
        }
        ModuleFacts {
            module_id: 1,
            shader_hash: 2,
            stage,
            wave_size: 32,
            descriptor_counts: counts,
            descriptor_mask: mask,
            info_flags: flags,
            mesh_task: false,
            vertex_fetch_components: vec![],
            param_export_mask: 0,
            rect_parameter_count: 0,
            push_data_start_dword: PUSH_NO_START,
            shader_data_dwords: 0,
        }
    }

    #[test]
    fn classes_and_bindings() {
        assert_eq!(descriptor_class(0), Some(DescriptorClass::StorageBuffer));
        assert_eq!(descriptor_class(1), Some(DescriptorClass::SampledImage));
        assert_eq!(descriptor_class(28), Some(DescriptorClass::SampledImage));
        assert_eq!(descriptor_class(29), Some(DescriptorClass::StorageImage));
        assert_eq!(descriptor_class(50), Some(DescriptorClass::StorageImage));
        assert_eq!(descriptor_class(51), Some(DescriptorClass::Sampler));
        for k in 52..58 {
            assert_eq!(descriptor_class(k), Some(DescriptorClass::StorageBuffer));
        }
        assert_eq!(descriptor_class(58), None);
        assert_eq!(native_binding(Stage::Compute, 53), 53);
        assert_eq!(native_binding(Stage::Pixel, 0), 58);
        assert_eq!(native_binding(Stage::TessellationControl, 1), 117);
        assert_eq!(
            native_binding(Stage::TessellationEvaluation, 57),
            3 * 58 + 57
        );
        for v in 1..=7 {
            assert_eq!(Stage::from_raw(v).unwrap().raw(), v);
        }
        assert!(Stage::from_raw(0).is_none() && Stage::from_raw(8).is_none());
    }

    /// The opt-in thread-extent binding (bit 63 of the mask, outside the 58 counted kinds): one
    /// storage buffer at binding 63 of a compute layout.
    #[test]
    fn thread_extent_binding_is_one_storage_buffer() {
        assert_eq!(descriptor_class(KIND_DISPATCH_THREAD_EXTENT), Some(DescriptorClass::StorageBuffer));
        assert_eq!(descriptor_class(62), None);
        assert_eq!(descriptor_count(&[7; BINDING_KIND_COUNT], KIND_DISPATCH_THREAD_EXTENT), 1);
        assert_eq!(descriptor_count(&[7; BINDING_KIND_COUNT], 3), 7);
        assert_eq!(descriptor_count(&[7; BINDING_KIND_COUNT], 60), 0);
        let mut cs = facts(Stage::Compute, &[(0, 2), (KIND_SHADER_DATA, 1)], 0);
        cs.descriptor_mask |= 1 << KIND_DISPATCH_THREAD_EXTENT;
        let l = PipelineLayoutDesc::build(&[&cs], &LayoutLimits::unlimited(32)).unwrap();
        let b = l.bindings.iter().find(|b| b.kind == KIND_DISPATCH_THREAD_EXTENT).unwrap();
        assert_eq!((b.binding, b.class, b.count), (63, DescriptorClass::StorageBuffer, 1));
        assert_eq!(l.bindings.len(), 3);
    }

    #[test]
    fn graphics_layout() {
        let vs = facts(Stage::Vertex, &[(0, 4), (53, 1), (56, 1)], 0);
        let ps = facts(
            Stage::Pixel,
            &[(0, 2), (3, 5), (51, 3)],
            info_bits::USES_IMAGE_HEAP,
        );
        let d = PipelineLayoutDesc::build(&[&vs, &ps], &LayoutLimits::unlimited(32)).unwrap();
        assert_eq!(d.bindings.len(), 6);
        assert_eq!(d.bindings[3].binding, 58);
        assert_eq!(d.push_stages, stage_bits::VERTEX | stage_bits::FRAGMENT);
        assert!(d.uses_image_heap);
        assert_eq!(d.descriptor_count(), 16);
        assert!(d.push_descriptor);
        let d2 = PipelineLayoutDesc::build(&[&vs, &ps], &LayoutLimits::unlimited(8)).unwrap();
        assert!(!d2.push_descriptor);
        assert_eq!(
            d.pool_sizes(),
            vec![
                (DescriptorClass::StorageBuffer, 8),
                (DescriptorClass::SampledImage, 5),
                (DescriptorClass::Sampler, 3)
            ]
        );
        assert_eq!(d.binding_of(Stage::Pixel, 51).unwrap().count, 3);
        // Vertex-only pipelines still give the fragment stage push access.
        // The loop report: one storage buffer per stage at its group's report binding.
        let dr = PipelineLayoutDesc::build_with(&[&vs, &ps], &LayoutLimits::unlimited(32), true)
            .unwrap();
        let extra: Vec<_> = dr.bindings.iter().filter(|b| b.kind == KIND_LOOP_REPORT).collect();
        assert_eq!(dr.bindings.len(), d.bindings.len() + 2);
        assert_eq!(
            extra.iter().map(|b| (b.binding, b.stages, b.count, b.class)).collect::<Vec<_>>(),
            vec![
                (240, stage_bits::VERTEX, 1, DescriptorClass::StorageBuffer),
                (241, stage_bits::FRAGMENT, 1, DescriptorClass::StorageBuffer)
            ]
        );
        assert_eq!(dr.descriptor_count(), d.descriptor_count() + 2);
        let d3 = PipelineLayoutDesc::build(&[&vs], &LayoutLimits::unlimited(32)).unwrap();
        assert_eq!(d3.push_stages, stage_bits::VERTEX | stage_bits::FRAGMENT);
        let cs = facts(Stage::Compute, &[(0, 1)], 0);
        let d4 = PipelineLayoutDesc::build(&[&cs], &LayoutLimits::unlimited(32)).unwrap();
        assert_eq!(d4.push_stages, stage_bits::COMPUTE);
    }

    #[test]
    fn limits_and_errors() {
        let mut l = LayoutLimits::unlimited(32);
        l.max_per_stage_storage_buffers = 3;
        let cs = facts(Stage::Compute, &[(0, 4)], 0);
        assert!(matches!(
            PipelineLayoutDesc::build(&[&cs], &l),
            Err(LayoutError::StageLimit { .. })
        ));
        let mut bad = facts(Stage::Compute, &[], 0);
        bad.descriptor_mask = 1 << 60;
        assert_eq!(
            PipelineLayoutDesc::build(&[&bad], &LayoutLimits::unlimited(32)),
            Err(LayoutError::BadKind(60))
        );
        let a = facts(Stage::Vertex, &[(0, 1)], 0);
        let b = facts(Stage::Compute, &[(0, 1)], 0);
        assert_eq!(
            PipelineLayoutDesc::build(&[&a, &b], &LayoutLimits::unlimited(32)),
            Err(LayoutError::DuplicateBinding { binding: 0 })
        );
        let mut short = a.clone();
        short.descriptor_counts.pop();
        assert_eq!(
            PipelineLayoutDesc::build(&[&short], &LayoutLimits::unlimited(32)),
            Err(LayoutError::CountsLength(57))
        );
    }

    #[test]
    fn push_window() {
        let w = PushWindow::graphics(false, true, 0);
        assert_eq!((w.begin, w.end), (0, 31));
        let w = PushWindow::graphics(true, false, 0b101);
        assert_eq!(w.begin, 5 + 12);
        let mut w = PushWindow::full();
        assert_eq!(w.start_for(4, Stage::Pixel), 28);
        assert_eq!(w.start_for(4, Stage::Vertex), 0);
        assert_eq!(w.start_for(40, Stage::Vertex), PUSH_NO_START);
        w.advance(Stage::Vertex, 0, 6);
        assert_eq!(w.begin, 6);
        w.advance(Stage::Pixel, 28, 4);
        assert_eq!(w.end, 28);
    }
}
