//! Stage derivation: from one draw/dispatch's register files and user data to the stages the old
//! renderer runs, each with its code address, code hash, user data (with the per-stage register
//! mapping), the program key's static state and the walk inputs.
//!
//! This re-implements, in Rust, what KytyPS5 does before the program lookup:
//! `graphics/shader/shader.cpp` (`PrepareProgram` for VS/mesh, PS and CS, `GetShaderParams`,
//! `ShaderGetStaticInputInfoPS/CS`, `ShaderGetStaticVertexInputInfo`, `BuildStageStaticKey`),
//! `PipelineCache::PrepareGraphicsStages` (pixel activity, export mappings, parameter mode, blend
//! sources, clip space, mesh indirect records), `PipelineCache::GetProgramImpl` (user-data base,
//! wave size) and `RenderExecutor::DispatchDirect/Indirect` (thread dimensions, workgroup counts).
//! Why Rust and not a C-interface function: `shader.cpp` is stamped and entangled with the
//! renderer (HW::Context, renderContext, kernel memory), and the graphics part lives in
//! `pipelineCache.cpp` (Vulkan device properties, texture formats); none of it can be linked into
//! the translator library without changing stamped files. The derivation is checked per op
//! against the program-key hash the oracle recorded (`key_exact` in the reports). A live
//! translation's input info is not laid out here: the library builds it from the derived fields
//! (`kyty_shader_compute_input_info`, ABI 1.1; `kyty_shader_vertex_input_info` /
//! `kyty_shader_pixel_input_info`, ABI 1.7).

use crate::regs::RegFile;
use psvi_desc::target::ColorTarget;

/// KytyPS5 `ShaderType`.
pub mod stage {
    pub const VERTEX: u32 = 1;
    pub const PIXEL: u32 = 2;
    pub const COMPUTE: u32 = 3;
    pub const MESH: u32 = 4;
}

/// KytyPS5 `ShaderBinaryType` (shader registration).
pub mod binary {
    pub const CS: u32 = 0;
    pub const PS: u32 = 1;
    pub const GS: u32 = 2;
    pub const GS_FRONT: u32 = 4;
}

/// Register offsets (PM4 numbering inside each file).
pub mod reg {
    // SH
    pub const PGM_LO_PS: u32 = 0x08;
    pub const RSRC1_PS: u32 = 0x0A;
    pub const RSRC2_PS: u32 = 0x0B;
    pub const USER_DATA_ADDR_LO_GS: u32 = 0x82;
    pub const PGM_LO_GS: u32 = 0x88;
    pub const RSRC1_GS: u32 = 0x8A;
    pub const RSRC2_GS: u32 = 0x8B;
    pub const PGM_LO_ES: u32 = 0xC8;
    pub const COMPUTE_NUM_THREAD_X: u32 = 0x207;
    pub const COMPUTE_PGM_LO: u32 = 0x20C;
    pub const COMPUTE_PGM_RSRC1: u32 = 0x212;
    pub const COMPUTE_PGM_RSRC2: u32 = 0x213;
    // Context
    pub const CB_TARGET_MASK: u32 = 0x8E;
    pub const CB_SHADER_MASK: u32 = 0x8F;
    pub const PA_CL_VPORT_XSCALE: u32 = 0x10F;
    pub const SPI_PS_INPUT_CNTL_0: u32 = 0x191;
    pub const SPI_PS_INPUT_ENA: u32 = 0x1B3;
    pub const SPI_PS_INPUT_ADDR: u32 = 0x1B4;
    pub const SPI_PS_IN_CONTROL: u32 = 0x1B6;
    pub const SPI_BARYC_CNTL: u32 = 0x1B8;
    pub const SPI_SHADER_COL_FORMAT: u32 = 0x1C5;
    pub const CB_BLEND0_CONTROL: u32 = 0x1E0;
    pub const GE_MAX_OUTPUT_PER_SUBGROUP: u32 = 0x1FF;
    pub const DB_SHADER_CONTROL: u32 = 0x203;
    pub const PA_CL_CLIP_CNTL: u32 = 0x204;
    pub const PA_SU_SC_MODE_CNTL: u32 = 0x205;
    pub const PA_CL_VS_OUT_CNTL: u32 = 0x207;
    pub const VGT_GS_OUT_PRIM_TYPE: u32 = 0x29B;
    pub const VGT_PRIMITIVEID_EN: u32 = 0x2A1;
    pub const VGT_DRAW_PAYLOAD_CNTL: u32 = 0x2A6;
    pub const VGT_GS_MAX_VERT_OUT: u32 = 0x2CE;
    pub const GE_NGG_SUBGRP_CNTL: u32 = 0x2D3;
    pub const VGT_SHADER_STAGES_EN: u32 = 0x2D5;
    pub const DB_ALPHA_TO_MASK: u32 = 0x2DC;
    // User config
    pub const VGT_PRIMITIVE_TYPE: u32 = 0x242;
    pub const GE_CNTL: u32 = 0x25B;
}

/// Primitive types (Prospero::PrimitiveType).
mod prim {
    pub const POINT_LIST: u32 = 1;
    pub const LINE_LIST: u32 = 2;
    pub const TRI_LIST: u32 = 4;
    pub const TRI_FAN: u32 = 5;
    pub const TRI_STRIP: u32 = 6;
    pub const RECT_LIST: u32 = 7;
    pub const PATCH: u32 = 9;
    pub const RECT_LIST_LEGACY: u32 = 17;
}

/// What the old renderer knows about the host device (constant per run). Defaults: the values
/// the oracle's run used (RADV on the RX 7800 XT: subgroup 64, 16384 viewport dimensions, AMD,
/// so indirect mesh records go through the GPU parameter block). A capture replayed with its
/// own shader store takes the facts its stored keys record instead
/// (`Programs::capture_host`).
#[derive(Clone, Copy, Debug)]
pub struct HostConfig {
    pub compute_subgroup_size: u32,
    /// The device's `subgroupSize` (mesh keys' `host_subgroup_size`).
    pub graphics_subgroup_size: u32,
    pub max_compute_shared_memory: u32,
    pub max_viewport_dimensions: [u32; 2],
    /// Task shaders usable (non-AMD vendors).
    pub task_shader_usable: bool,
    /// `maxMeshPayloadAndSharedMemorySize` (task-shader hosts: an indirect mesh draw goes
    /// through the task shader only when its payload fits). Default: VK_EXT_mesh_shader's
    /// required minimum, which every device with task shaders offers.
    pub max_mesh_payload_and_shared_memory: u32,
    /// KYTY_MESH_INDIRECT_GPU (on unless 0).
    pub mesh_indirect_gpu: bool,
    /// Behave like the old renderer for indirect dispatches with DISPATCH_INITIATOR bit 5
    /// (USE_THREAD_DIMENSIONS, `S_00B800_USE_THREAD_DIMENSIONS` in Mesa's public
    /// `src/amd/common/sid.h`): read the arguments on the CPU and dispatch directly
    /// (`CommandProcessor::DispatchIndirect`). Only for parity with the oracle: the arguments are
    /// GPU-written (memory class C), so production keeps such dispatches indirect (default).
    pub cpu_reads_thread_dimension_args: bool,
    /// The host format of a Z16 target with S8 (`psvi_desc::vkmap::z16_s8_host_format`: the
    /// device's first supported of D16S8, D24S8, D32S8). Default D16S8 (RADV); a capture
    /// recorded on NVIDIA has D24S8 in its stored pipeline keys (`Programs::capture_host`).
    pub z16_stencil_format: ash::vk::Format,
    /// R4G4B4A4_UNORM_PACK16 is a blendable colour attachment (`r4g4b4a4_render_targets`:
    /// without it 4_4_4_4 targets render as 5_5_5_1, which changes their host format and the
    /// pixel key's export mapping, `TextureGetRenderTargetFormat`). Default true (RADV).
    pub r4g4b4a4_render_targets: bool,
    /// `maxFramebufferWidth` / `maxFramebufferHeight`: the render area of a draw without
    /// attachments (renderDraw.cpp). Default 16384 (RADV).
    pub max_framebuffer_extent: [u32; 2],
    /// The device's mesh limits: a mesh draw beyond them is dropped
    /// (`PrepareGraphicsStages`: "dropping mesh draws the host does not support"). `None`: not
    /// checked (offline replays of a capture, whose draws all ran on the recording host).
    pub mesh_limits: Option<HostMeshLimits>,
}

impl Default for HostConfig {
    fn default() -> Self {
        Self {
            compute_subgroup_size: 64,
            graphics_subgroup_size: 64,
            max_compute_shared_memory: 65536,
            max_viewport_dimensions: [16384, 16384],
            task_shader_usable: false,
            max_mesh_payload_and_shared_memory: MIN_MESH_PAYLOAD_AND_SHARED_MEMORY,
            mesh_indirect_gpu: true,
            cpu_reads_thread_dimension_args: false,
            z16_stencil_format: ash::vk::Format::D16_UNORM_S8_UINT,
            r4g4b4a4_render_targets: true,
            max_framebuffer_extent: [16384, 16384],
            mesh_limits: None,
        }
    }
}

/// The `VkPhysicalDeviceMeshShaderPropertiesEXT` limits a mesh draw is checked against.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HostMeshLimits {
    pub max_mesh_work_group_invocations: u32,
    pub max_mesh_work_group_size_x: u32,
    pub max_mesh_output_vertices: u32,
    pub max_mesh_output_primitives: u32,
    pub max_mesh_shared_memory_size: u32,
}

/// The device facts the reference's program keys and draw paths read (vulkanWindow.cpp device
/// setup, `PipelineCache`), as the device reports them; [`HostConfig::for_device`] applies the
/// reference's rules.
#[derive(Clone, Copy, Debug)]
pub struct HostDevice {
    pub vendor_id: u32,
    /// `VkPhysicalDeviceVulkan11Properties::subgroupSize`.
    pub subgroup_size: u32,
    pub min_subgroup_size: u32,
    pub max_subgroup_size: u32,
    /// `compute_subgroup_size_control_enabled`: `subgroupSizeControl`, the compute stage in
    /// `requiredSubgroupSizeStages` and 64 within [min, max].
    pub compute_subgroup_size_control: bool,
    /// KYTY_COMPUTE_WAVE64_HALVES=1 (wave64 compute as two 32-lane halves where possible).
    pub compute_wave64_halves_forced: bool,
    pub max_compute_shared_memory_size: u32,
    pub max_viewport_dimensions: [u32; 2],
    pub max_framebuffer_extent: [u32; 2],
    pub max_mesh_payload_and_shared_memory_size: u32,
    pub mesh: HostMeshLimits,
    /// KYTY_MESH_INDIRECT_GPU (on unless it starts with 0).
    pub mesh_indirect_gpu: bool,
    /// The device's first supported of D16S8, D24S8, D32S8 (`z16_s8_host_format`).
    pub z16_stencil_format: ash::vk::Format,
    /// R4G4B4A4_UNORM_PACK16 has COLOR_ATTACHMENT and COLOR_ATTACHMENT_BLEND (optimal tiling).
    pub r4g4b4a4_render_targets: bool,
}

/// PCI vendor id of AMD (`task_shader_usable` is false on it).
///
/// A vendor test on purpose: it mirrors the reference's own decision at the pinned kyty commit
/// (src/graphics/host_gpu/renderer/pipeline/pipelineCache.cpp, `task_shader_usable =
/// physical_device_properties.vendorID != 0x1002u`). The task-shader choice is part of the mesh
/// program keys, so PSVI must decide as the reference does or its keys miss the shader store.
/// Change it only together with the reference.
pub const VENDOR_AMD: u32 = 0x1002;

impl HostDevice {
    /// `GraphicContext::SupportsComputeWave64`.
    pub fn supports_compute_wave64(&self) -> bool {
        if self.compute_wave64_halves_forced
            && self.compute_subgroup_size_control
            && self.min_subgroup_size <= 32
            && self.max_subgroup_size >= 32
        {
            return false;
        }
        self.subgroup_size == 64 || self.compute_subgroup_size_control
    }
}

impl HostConfig {
    /// The host settings the reference derives on this device: compute keys' subgroup size
    /// (`SupportsComputeWave64() ? 64 : 32`, pipelineCache.cpp `PipelineCache`), mesh keys'
    /// `subgroupSize`, `maxComputeSharedMemorySize` (LDS-in-storage bit), indirect mesh draws
    /// through a task shader on every vendor but AMD (within `maxMeshPayloadAndSharedMemorySize`),
    /// the mesh limits, `maxViewportDimensions` (clip-space half extents), the Z16+S8 and 4_4_4_4
    /// format fallbacks. `cpu_reads_thread_dimension_args` is the caller's (not a device fact).
    pub fn for_device(d: &HostDevice) -> Self {
        Self {
            compute_subgroup_size: if d.supports_compute_wave64() { 64 } else { 32 },
            graphics_subgroup_size: d.subgroup_size,
            max_compute_shared_memory: d.max_compute_shared_memory_size,
            max_viewport_dimensions: d.max_viewport_dimensions,
            task_shader_usable: d.vendor_id != VENDOR_AMD,
            max_mesh_payload_and_shared_memory: d.max_mesh_payload_and_shared_memory_size,
            mesh_indirect_gpu: d.mesh_indirect_gpu,
            cpu_reads_thread_dimension_args: false,
            z16_stencil_format: d.z16_stencil_format,
            r4g4b4a4_render_targets: d.r4g4b4a4_render_targets,
            max_framebuffer_extent: d.max_framebuffer_extent,
            mesh_limits: Some(d.mesh),
        }
    }

    /// One line with the settings (start-up logs).
    pub fn summary(&self) -> String {
        format!(
            "compute subgroup {}, graphics subgroup {}, compute shared memory {}, viewport {}x{}, \
             framebuffer {}x{}, task shaders {} (payload {}), mesh indirect gpu {}, Z16+S8 {:?}, \
             4_4_4_4 targets {}, mesh limits {}",
            self.compute_subgroup_size,
            self.graphics_subgroup_size,
            self.max_compute_shared_memory,
            self.max_viewport_dimensions[0],
            self.max_viewport_dimensions[1],
            self.max_framebuffer_extent[0],
            self.max_framebuffer_extent[1],
            self.task_shader_usable,
            self.max_mesh_payload_and_shared_memory,
            self.mesh_indirect_gpu,
            self.z16_stencil_format,
            if self.r4g4b4a4_render_targets { "native" } else { "as 5_5_5_1" },
            self.mesh_limits.map_or("unchecked".to_string(), |m| format!(
                "{} invocations, {} wide, {} vertices, {} primitives, {} shared",
                m.max_mesh_work_group_invocations,
                m.max_mesh_work_group_size_x,
                m.max_mesh_output_vertices,
                m.max_mesh_output_primitives,
                m.max_mesh_shared_memory_size
            )),
        )
    }
}

/// Whether the host runs a mesh stage (`PrepareGraphicsStages`): its host invocations
/// (`ceil(threads / wave) * min(host subgroup, wave)`), output counts and LDS within the limits.
/// `mesh`: the key's mesh words ([`vertex_key_mesh`] order).
fn mesh_fits(limits: &HostMeshLimits, mesh: &[u32; 15]) -> bool {
    let (threads, wave, host_subgroup) = (mesh[0], mesh[1].max(1), mesh[2]);
    let host_threads = u64::from(threads.div_ceil(wave)) * u64::from(host_subgroup.min(wave));
    host_threads <= u64::from(limits.max_mesh_work_group_invocations)
        && host_threads <= u64::from(limits.max_mesh_work_group_size_x)
        && mesh[9] <= limits.max_mesh_output_vertices
        && mesh[10] <= limits.max_mesh_output_primitives
        && u64::from(mesh[3]) * 4 <= u64::from(limits.max_mesh_shared_memory_size)
}

/// VK_EXT_mesh_shader's required minimum `maxMeshPayloadAndSharedMemorySize` (bytes).
pub const MIN_MESH_PAYLOAD_AND_SHARED_MEMORY: u32 = 28672;
/// `IR::PushData::MeshTaskPayloadDwordCount` (ShaderIR.h: `MeshDrawDwordCount` 5, plus one).
pub const MESH_TASK_PAYLOAD_DWORDS: u32 = 6;

/// Vertex/mesh key word 9 (`BuildStageStaticKey`): the indirect-draw bit and the bit for
/// indirect mesh records read from the GPU parameter block.
pub mod vertex_key_bits {
    pub const INDIRECT_DRAW: u32 = 1 << 16;
    pub const MESH_INDIRECT_BUFFER: u32 = 1 << 17;
}

/// The mesh words of a stored vertex/mesh key (`threads_num[0]` then the 14 words
/// `BuildStageStaticKey` appends: wave, host subgroup, LDS dwords, scratch, input primitive,
/// output primitive size, primitives / vertices per group, max vertices, max primitives,
/// provoking vertex, fast launch, input / output primitive id). `None` for a non-mesh key.
pub fn vertex_key_mesh(key: &[u32]) -> Option<&[u32; 15]> {
    let at = 11 + if *key.get(10)? != 0 { 6 } else { 0 };
    let mesh: &[u32; 15] = key.get(at..at + 15)?.try_into().ok()?;
    (mesh[0] != 0).then_some(mesh)
}

/// Bytes a task shader needs for an indirect mesh draw (`PrepareGraphicsStages`: the LDS, the
/// allocation pair, the Layer array and the draw parameters).
pub fn mesh_task_payload_bytes(lds_dwords: u32, max_vertices: u32) -> u64 {
    let dwords = u64::from(lds_dwords) + 2 + u64::from(max_vertices);
    (dwords + u64::from(MESH_TASK_PAYLOAD_DWORDS)) * 4
}

/// How an indirect mesh draw runs on the host (`PrepareGraphicsStages`): `(indirect_draw,
/// indirect_buffer)`. Without task shaders (AMD) the records go through the GPU parameter block
/// (unless KYTY_MESH_INDIRECT_GPU=0: read on the CPU, drawn direct); with task shaders, through
/// the task shader when its payload fits, else read on the CPU.
fn mesh_indirect(
    host: &HostConfig,
    indirect: bool,
    lds_dwords: u32,
    max_vertices: u32,
) -> (bool, bool) {
    if !indirect {
        (false, false)
    } else if !host.task_shader_usable {
        (host.mesh_indirect_gpu, host.mesh_indirect_gpu)
    } else {
        let fits = mesh_task_payload_bytes(lds_dwords, max_vertices)
            <= u64::from(host.max_mesh_payload_and_shared_memory);
        (fits, false)
    }
}

/// A registered shader binary (`ShaderMappedData`, from the guest's shader registration).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ShaderMapping {
    pub address: u64,
    pub binary_type: u32,
    /// Guest pointer to the `ShaderUserData` header (0 = none).
    pub user_data: u64,
    pub input_semantics: u64,
    pub num_input_semantics: u32,
    pub code_size_bytes: u32,
    pub scratch_size_dwords: u32,
    /// The code hash taken when the guest registered the shader (`ShaderMapUserData`), when the
    /// host recorded it: the reference keeps using that hash even after the guest frees or
    /// reuses the code memory (issue 123). `None`: hash guest memory as before.
    pub code_hash: Option<u64>,
}

/// Guest memory for the derivation (shader code, headers, vertex tables).
pub trait GuestBytes {
    fn read(&self, address: u64, out: &mut [u8]) -> bool;
    /// Optional fast path: the 4 KiB page at `page` (page-aligned) as little-endian dwords,
    /// unchanged for as long as the borrow lives (the walkers read it in place instead of
    /// copying lines). Default: none (reads go through [`Self::read`]).
    fn page(&self, _page: u64) -> Option<&[u32; 1024]> {
        None
    }
}

/// Shader registrations and the code hashes computed from guest memory (once per shader).
pub trait ShaderLookup {
    fn mapping(&self, address: u64) -> Option<ShaderMapping>;
    /// XXH3 of the code the hash covers (`ShaderCodeHash`), `None` when unreadable.
    fn code_hash(&mut self, address: u64) -> Option<u64>;
}

/// `ShaderProgramSize`: code + literal buffer as sized by the 0x30-byte footer, else `size`.
pub fn program_size(binary_tail: &[u8; 0x30], size: u32) -> u32 {
    if size < 0x30 {
        return size;
    }
    let w = |i: usize| u32::from_le_bytes(binary_tail[i * 4..i * 4 + 4].try_into().unwrap());
    let end = u64::from(w(5)).div_ceil(16) * 16 + u64::from(w(6));
    if &binary_tail[..8] != b"barefoot"
        || w(4) != 1
        || w(5) == 0
        || end % 4 != 0
        || end > u64::from(size - 0x30)
    {
        return size;
    }
    end as u32
}

/// The code hash of a registered shader: the one taken at registration when known, else read
/// from guest memory.
pub fn compute_code_hash(m: &ShaderMapping, mem: &dyn GuestBytes) -> Option<u64> {
    if m.code_hash.is_some() {
        return m.code_hash;
    }
    hash_guest_code(m, mem)
}

/// The code hash of a registered shader read from guest memory now (`ShaderCodeHash`).
pub fn hash_guest_code(m: &ShaderMapping, mem: &dyn GuestBytes) -> Option<u64> {
    let size = m.code_size_bytes;
    if size == 0 || size % 4 != 0 || size > 64 << 20 {
        return None;
    }
    let mut tail = [0u8; 0x30];
    let n = if size >= 0x30 {
        if !mem.read(m.address + u64::from(size) - 0x30, &mut tail) {
            return None;
        }
        program_size(&tail, size)
    } else {
        size
    };
    let mut code = vec![0u8; n as usize];
    if !mem.read(m.address, &mut code) {
        return None;
    }
    Some(xxhash_rust::xxh3::xxh3_64(&code))
}

/// The code words of a registered shader as the translator gets them (`ShaderParams::code`).
pub fn code_words(m: &ShaderMapping, mem: &dyn GuestBytes) -> Option<Vec<u32>> {
    let size = m.code_size_bytes;
    if size == 0 || size % 4 != 0 || size > 64 << 20 {
        return None;
    }
    let mut tail = [0u8; 0x30];
    let n = if size >= 0x30 {
        if !mem.read(m.address + u64::from(size) - 0x30, &mut tail) {
            return None;
        }
        program_size(&tail, size)
    } else {
        size
    };
    let mut code = vec![0u8; n as usize];
    if !mem.read(m.address, &mut code) {
        return None;
    }
    Some(
        code.chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect(),
    )
}

/// Why a stage could not be derived (the old renderer would fail or skip it too, or we lack data).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DeriveError {
    NoShaderMapping(u64),
    UnreadableCode(u64),
    Unsupported(&'static str),
}

/// The op kind as the derivation needs it.
#[derive(Clone, Copy, Debug)]
pub enum OpKind {
    /// `indirect`: the draw's records are read by the GPU path (indirect draw packets whose
    /// offsets the vertex prolog can patch); `offsets` = (vertex, instance) GS user-data slots.
    Draw { indirect: bool, offsets: (u8, u8) },
    /// `initiator` = DISPATCH_INITIATOR; `groups` = direct group counts or, for an indirect
    /// dispatch the command processor resolves on the CPU (thread dimensions), the counts read
    /// from memory; `indirect_args` = args address for a GPU-indirect dispatch (0 otherwise).
    Dispatch {
        initiator: u32,
        groups: [u32; 3],
        indirect_args: u64,
    },
}

/// One stage ready for the program lookup and the walk.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StageDesc {
    /// Oracle slot numbering: 0 VS/mesh/CS, 3 PS.
    pub slot: u8,
    pub stage: u32,
    pub code_addr: u64,
    /// GS back half of a split NGG program.
    pub back_addr: u64,
    pub code_hash: u64,
    /// The walk's user data (`ShaderParams::user_data[..user_data_count]`).
    pub user_data: Vec<u32>,
    pub static_state: Vec<u32>,
    pub wave_size: u32,
    pub workgroup_counts: Option<[u32; 3]>,
    pub indirect_args: u64,
    /// Vertex fetch resources (V#s after attribute patching) of a vertex stage.
    pub vertex_resources: Vec<[u32; 4]>,
    /// The push-data window the stage's module is selected with (`PushData::Window` before the
    /// stage takes its part: graphics `GraphicsWindow(mesh, object id, clip planes)`, compute
    /// the whole block).
    pub push_window: (u32, u32),
    /// The compute input info fields (for live translations).
    pub compute: Option<ComputeFields>,
    /// The graphics input info fields (for live translations).
    pub graphics: Option<Box<GraphicsFields>>,
}

/// `ShaderComputeInputInfo` fields of a dispatch (translation input of programs that are not
/// stored, e.g. programs with GPU-selected calls).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ComputeFields {
    pub threads_num: [u32; 3],
    pub lds_size_dwords: u32,
    pub scratch_size_dwords: u32,
    pub host_subgroup_size: u32,
    pub wave_size: u32,
    pub workgroup_counts: [u32; 3],
    pub indirect_args_address: u64,
    pub thread_ids_num: u32,
    pub workgroup_register: u32,
    pub float_mode: u32,
    pub group_id: [u32; 3],
    pub dispatch_thread_dimensions: bool,
    pub lds_storage: bool,
    pub tg_size_en: bool,
}

impl ComputeFields {
    /// This build's `ShaderComputeInputInfo` bytes (the translation input of a dispatch).
    pub fn input_info(&self) -> Result<Vec<u8>, psvi_shader::Error> {
        let fields = psvi_shader::ComputeInputFields {
            threads_num: self.threads_num,
            lds_size_dwords: self.lds_size_dwords,
            scratch_size_dwords: self.scratch_size_dwords,
            host_subgroup_size: self.host_subgroup_size,
            wave_size: self.wave_size,
            workgroup_counts: self.workgroup_counts,
            indirect_args_address: self.indirect_args_address,
            thread_ids_num: self.thread_ids_num as i32,
            workgroup_register: self.workgroup_register as i32,
            float_mode: self.float_mode as u8,
            group_id: self.group_id.map(|g| g as u8),
            dispatch_thread_dimensions: u8::from(self.dispatch_thread_dimensions),
            lds_storage: u8::from(self.lds_storage),
            tg_size_en: u8::from(self.tg_size_en),
            ..Default::default()
        };
        psvi_shader::compute_input_info(&fields)
    }
}

/// The ShaderPixelInputInfo fields of a pixel stage (`ShaderGetStaticInputInfoPS` and
/// `PrepareGraphicsStages`): the static key is made of them, and a live translation's input info.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PixelFields {
    interpolator_settings: [u32; 32],
    input_num: u32,
    wave_size: u32,
    float_mode: u32,
    ps_system_input_base: u32,
    custom_interpolation_mask: u32,
    perspective_center_vgpr: u32,
    perspective_sample_vgpr: u32,
    perspective_centroid_vgpr: u32,
    target_shader_mask: u32,
    scratch_size_dwords: u32,
    lds_size_dwords: u32,
    target_output_mode: [u8; 8],
    target_export_mapping: [u8; 8],
    target_packed_unorm_mask: u8,
    target_uint_mask: u8,
    target_sint_mask: u8,
    target_round_mode: u8,
    /// SPI_PS_INPUT_ENA & SPI_PS_INPUT_ADDR.
    active_inputs: u32,
    front_face_all_bits: bool,
    no_perspective: bool,
    parameter_mode: u8,
    pixel_kill_enable: bool,
    depth_export_enable: bool,
    sample_mask_export_enable: bool,
    dual_source_blending: bool,
    object_primitive_id: bool,
    alpha_blend_source: u8,
    early_z: bool,
}

/// The input-info fields of a graphics stage as the derivation found them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GraphicsFields {
    Vertex(VertexInfo),
    Pixel(PixelFields),
}

impl GraphicsFields {
    /// This build's `ShaderVertexInputInfo` / `ShaderPixelInputInfo` bytes (the translation input
    /// of the stage), made by the translator library from the fields (ABI 1.7; an older library:
    /// `Status::Unsupported`).
    pub fn input_info(&self) -> Result<Vec<u8>, psvi_shader::Error> {
        match self {
            GraphicsFields::Vertex(v) => psvi_shader::vertex_input_info(&v.input_fields()),
            GraphicsFields::Pixel(p) => psvi_shader::pixel_input_info(&p.input_fields()),
        }
    }
}

impl VertexInfo {
    /// The library's field struct (`PrepareProgram(VertexShaderInfo)` and `PrepareGraphicsStages`
    /// values; the renderer's vertex buffer list is not translation input).
    pub fn input_fields(&self) -> psvi_shader::VertexInputFields {
        let mut f = psvi_shader::VertexInputFields {
            logical_stage: if self.logical_mesh {
                stage::MESH
            } else {
                stage::VERTEX
            },
            wave_size: self.wave_size,
            float_mode: self.float_mode,
            scratch_size_dwords: self.scratch,
            lds_size_dwords: self.lds,
            pa_cl_vs_out_cntl: self.pa_cl_vs_out_cntl,
            user_clip_planes: self.user_clip_planes,
            has_dynamic_vertex_fetch: u8::from(self.has_dynamic_vertex_fetch),
            indirect_vertex_slot: self.indirect_vertex,
            indirect_instance_slot: self.indirect_instance,
            indirect_draw: u8::from(self.indirect_draw),
            fetch_attrib_reg: self.fetch_attrib_reg as i32,
            fetch_buffer_reg: self.fetch_buffer_reg as i32,
            attribute_count: self.resources.len().min(32) as u32,
            ..Default::default()
        };
        for (a, (regs, attr, r, fetch, start)) in f.attributes.iter_mut().zip(&self.resources) {
            *a = psvi_shader::VertexAttribute {
                descriptor: *r,
                register_start: *start as i32,
                registers_num: *regs as i32,
                attr_id: *attr as i32,
                fetch_index: *fetch,
            };
        }
        if let Some(c) = self.clip {
            f.clip_space_enabled = 1;
            f.clip_scale = [f32::from_bits(c[0]), f32::from_bits(c[1])];
            f.clip_offset = [f32::from_bits(c[2]), f32::from_bits(c[3])];
            f.clip_half_extent = [f32::from_bits(c[4]), f32::from_bits(c[5])];
        }
        let m = &self.mesh;
        if m[0] != 0 {
            f.mesh_threads_num = [m[0], 1, 1];
            f.mesh_wave_size = m[1];
            f.mesh_host_subgroup_size = m[2];
            f.mesh_lds_size_dwords = m[3];
            f.mesh_scratch_size_dwords = m[4];
            f.mesh_input_primitive = m[5];
            f.mesh_output_primitive_size = m[6];
            f.mesh_primitives_per_group = m[7];
            f.mesh_vertices_per_group = m[8];
            f.mesh_max_vertices = m[9];
            f.mesh_max_primitives = m[10];
            f.mesh_provoking_vertex = m[11];
            f.mesh_fast_launch = u8::from(m[12] != 0);
            f.mesh_input_primitive_id = u8::from(m[13] != 0);
            f.mesh_output_primitive_id = u8::from(m[14] != 0);
            f.mesh_indirect_buffer = u8::from(self.mesh_indirect_buffer);
        }
        f
    }
}

impl PixelFields {
    /// The library's field struct.
    pub fn input_fields(&self) -> psvi_shader::PixelInputFields {
        let a = self.active_inputs;
        let bit = |m: u32| u8::from(a & m != 0);
        psvi_shader::PixelInputFields {
            interpolator_settings: self.interpolator_settings,
            input_num: self.input_num,
            wave_size: self.wave_size,
            float_mode: self.float_mode,
            ps_system_input_base: self.ps_system_input_base,
            custom_interpolation_mask: self.custom_interpolation_mask,
            perspective_center_vgpr: self.perspective_center_vgpr,
            perspective_sample_vgpr: self.perspective_sample_vgpr,
            perspective_centroid_vgpr: self.perspective_centroid_vgpr,
            target_shader_mask: self.target_shader_mask,
            scratch_size_dwords: self.scratch_size_dwords,
            lds_size_dwords: self.lds_size_dwords,
            target_output_mode: self.target_output_mode,
            target_export_mapping: self.target_export_mapping,
            target_packed_unorm_mask: self.target_packed_unorm_mask,
            target_uint_mask: self.target_uint_mask,
            target_sint_mask: self.target_sint_mask,
            target_round_mode: self.target_round_mode,
            pos_x: bit(0x100),
            pos_y: bit(0x200),
            pos_z: bit(0x400),
            pos_w: bit(0x800),
            front_face: bit(0x1000),
            front_face_all_bits: u8::from(self.front_face_all_bits),
            ancillary: bit(0x2000),
            no_perspective: u8::from(self.no_perspective),
            parameter_mode: self.parameter_mode,
            pixel_kill_enable: u8::from(self.pixel_kill_enable),
            depth_export_enable: u8::from(self.depth_export_enable),
            sample_mask_export_enable: u8::from(self.sample_mask_export_enable),
            sample_shading: bit(0x11),
            dual_source_blending: u8::from(self.dual_source_blending),
            object_primitive_id: u8::from(self.object_primitive_id),
            alpha_blend_source: self.alpha_blend_source,
            early_z: u8::from(self.early_z),
            ..Default::default()
        }
    }
}

/// `PushData::GraphicsWindow`.
pub fn graphics_window(mesh: bool, object_id: bool, user_clip_planes: u32) -> (u32, u32) {
    let mut w = (if mesh { 5 } else { 0 }, if object_id { 31 } else { 32 });
    if user_clip_planes != 0 {
        w.0 = 5 + 4 * (32 - user_clip_planes.leading_zeros());
    }
    w
}

fn pgm(f: &RegFile, lo: u32) -> u64 {
    (u64::from(f.sh(lo)) << 8) | (u64::from(f.sh(lo + 1) & 0xff) << 40)
}

fn flush_f16(float_mode: u32) -> u32 {
    u32::from(float_mode & 0x40 == 0)
}

/// `ShaderPixelExportTarget`.
pub fn export_target(shader_mask: u32, mut export_index: u32) -> u32 {
    for target in 0..8u32 {
        if (shader_mask >> (target * 4)) & 0xf == 0 {
            continue;
        }
        if export_index == 0 {
            return target;
        }
        export_index -= 1;
    }
    u32::MAX
}

fn mask_slot(mask: u32, slot: u32) -> u32 {
    if slot >= 8 {
        0
    } else {
        (mask >> (slot * 4)) & 0xf
    }
}

/// Derives a dispatch's compute stage.
pub fn derive_compute(
    f: &RegFile,
    user_data: &[u32],
    kind: OpKind,
    host: &HostConfig,
    shaders: &mut dyn ShaderLookup,
) -> Result<StageDesc, DeriveError> {
    let OpKind::Dispatch {
        initiator,
        groups,
        indirect_args,
    } = kind
    else {
        return Err(DeriveError::Unsupported("not a dispatch"));
    };
    let addr = pgm(f, reg::COMPUTE_PGM_LO);
    let map = shaders
        .mapping(addr)
        .ok_or(DeriveError::NoShaderMapping(addr))?;
    let hash = shaders
        .code_hash(addr)
        .ok_or(DeriveError::UnreadableCode(addr))?;
    let rsrc1 = f.sh(reg::COMPUTE_PGM_RSRC1);
    let rsrc2 = f.sh(reg::COMPUTE_PGM_RSRC2);
    let user_sgpr = (rsrc2 >> 1) & 0x1f;
    let float_mode = (rsrc1 >> 12) & 0xff;
    let wave = if (initiator >> 15) & 1 != 0 { 32 } else { 64 };
    let threads = [
        f.sh(reg::COMPUTE_NUM_THREAD_X),
        f.sh(reg::COMPUTE_NUM_THREAD_X + 1),
        f.sh(reg::COMPUTE_NUM_THREAD_X + 2),
    ];
    let tgid = [(rsrc2 >> 7) & 1, (rsrc2 >> 8) & 1, (rsrc2 >> 9) & 1];
    let tg_size_en = (rsrc2 >> 10) & 1;
    let tidig = (rsrc2 >> 11) & 3;
    let lds_dwords = ((rsrc2 >> 15) & 0x1ff) * 128;
    let gpu_indirect = indirect_args != 0;
    let dims = !gpu_indirect && initiator & (1 << 5) != 0;
    let mut counts = if gpu_indirect { [0; 3] } else { groups };
    if dims {
        for a in 0..3 {
            let size = threads[a].max(1);
            counts[a] = counts[a] / size + u32::from(counts[a] % size != 0);
        }
    }
    let lds_storage = lds_dwords * 4 > host.max_compute_shared_memory;
    let mut key = vec![
        user_sgpr,
        wave | (float_mode << 8),
        host.compute_subgroup_size,
        tidig + 1,
        lds_dwords,
        map.scratch_size_dwords,
        u32::from(dims),
    ];
    for a in 0..3 {
        key.push(threads[a]);
        key.push(tgid[a]);
    }
    key.push(tg_size_en);
    key.push(u32::from(lds_storage));
    let n = (user_sgpr as usize).min(user_data.len());
    Ok(StageDesc {
        slot: 0,
        stage: stage::COMPUTE,
        code_addr: addr,
        back_addr: 0,
        code_hash: hash,
        user_data: user_data[..n].to_vec(),
        static_state: key,
        wave_size: wave,
        workgroup_counts: Some(counts),
        indirect_args,
        vertex_resources: Vec::new(),
        push_window: (0, 32),
        compute: Some(ComputeFields {
            threads_num: threads,
            lds_size_dwords: lds_dwords,
            scratch_size_dwords: map.scratch_size_dwords,
            host_subgroup_size: host.compute_subgroup_size,
            wave_size: wave,
            workgroup_counts: counts,
            indirect_args_address: indirect_args,
            thread_ids_num: tidig + 1,
            workgroup_register: user_sgpr,
            float_mode,
            group_id: tgid,
            dispatch_thread_dimensions: dims,
            lds_storage,
            tg_size_en: tg_size_en != 0,
        }),
        graphics: None,
    })
}

/// Mesh input-primitive helpers (`ShaderMeshInputInfo`).
fn prim_size(p: u32) -> u32 {
    match p {
        prim::POINT_LIST => 1,
        prim::LINE_LIST => 2,
        _ => 3,
    }
}
fn prim_step(p: u32) -> u32 {
    match p {
        prim::TRI_FAN | prim::TRI_STRIP => 1,
        _ => prim_size(p),
    }
}
fn prim_count(p: u32, vertices: u32) -> u32 {
    let s = prim_size(p);
    if vertices < s {
        0
    } else {
        (vertices - s) / prim_step(p) + 1
    }
}
fn vertex_count(p: u32, prims: u32) -> u32 {
    if prims == 0 {
        0
    } else {
        (prims - 1) * prim_step(p) + prim_size(p)
    }
}

/// The ShaderVertexInputInfo fields of a vertex or mesh stage: the static key, the walk and a live
/// translation's input info ([`GraphicsFields::input_info`]) are made of them.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct VertexInfo {
    logical_mesh: bool,
    has_dynamic_vertex_fetch: bool,
    fetch_attrib_reg: u32,
    fetch_buffer_reg: u32,
    /// (registers_num, attr_id, resource V#, fetch_index, register_start).
    resources: Vec<(u32, u32, [u32; 4], u32, u32)>,
    wave_size: u32,
    float_mode: u32,
    scratch: u32,
    lds: u32,
    pa_cl_vs_out_cntl: u32,
    user_clip_planes: u32,
    indirect_vertex: u8,
    indirect_instance: u8,
    indirect_draw: bool,
    /// Clip space under CLIP_DISABLE (f32 bits): scale x/y, offset x/y, half extent x/y.
    clip: Option<[u32; 6]>,
    mesh: [u32; 15], // threads_num[0], then the 14 key words
    mesh_indirect_buffer: bool,
}

fn vertex_key(v: &VertexInfo) -> Vec<u32> {
    let mut k = vec![
        u32::from(v.has_dynamic_vertex_fetch),
        v.fetch_attrib_reg,
        v.fetch_buffer_reg,
        v.resources.len() as u32,
        v.wave_size | (flush_f16(v.float_mode) << 8),
        v.scratch,
        v.lds,
        v.pa_cl_vs_out_cntl,
        v.user_clip_planes,
        u32::from(v.indirect_vertex)
            | (u32::from(v.indirect_instance) << 8)
            | (u32::from(v.indirect_draw) << 16)
            | (u32::from(v.indirect_draw && v.mesh_indirect_buffer) << 17),
        u32::from(v.clip.is_some()),
    ];
    if let Some(c) = v.clip {
        k.extend_from_slice(&c);
    }
    k.push(v.mesh[0]);
    if v.mesh[0] != 0 {
        k.extend_from_slice(&v.mesh[1..]);
    }
    for (regs, attr, r, _, _) in &v.resources {
        k.push(*regs);
        k.push(*attr);
        k.push((r[3] & 0xfff) | (psvi_shader::vertex_fetch_format((r[3] >> 12) & 0x7f) << 12));
    }
    k
}

/// What the graphics derivation produced.
pub struct GraphicsStages {
    pub stages: Vec<StageDesc>,
    /// Pixel stage inactive (no colour output, no depth/coverage side effects).
    pub pixel_active: bool,
    /// The draw-state inputs the derivation computes on the way (`crate::draw_state`).
    pub facts: DrawFacts,
}

/// Facts of a draw's derivation the draw state needs (`PrepareGraphicsStages` intermediates).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DrawFacts {
    pub pixel_active: bool,
    /// Vertex stage runs as a mesh shader (merged/NGG).
    pub mesh: bool,
    /// Slots with an export (output mode, target and shader mask), bit 7 = object/primitive id.
    pub color_output_mask: u32,
    pub object_primitive_id: bool,
    /// PA_CL_CLIP_CNTL.UCP_ENA as the last vertex stage uses it (0 under CLIP_DISABLE).
    pub user_clip_planes: u32,
    /// `ShaderAlphaBlendSource` of the pixel stage (0 None, 1 SourceAlpha, 2 One, 3 Zero).
    pub alpha_blend_source: u32,
    /// `ps_input_info.ps_sample_shading`.
    pub ps_sample_shading: bool,
    /// `AlphaToMask()`: DB_ALPHA_TO_MASK enable and not disabled by DB_SHADER_CONTROL.
    pub alpha_to_mask: bool,
    /// Vertex fetch resources (V# after the attribute rewrite, fetch index) in attribute order.
    pub vertex: Vec<([u32; 4], u32)>,
    /// Mesh draws: the launch info in the vertex stage's static key.
    pub mesh_launch: Option<psvi_ir::resolved::MeshLaunch>,
}

/// Derives a draw's stages (slot 0 VS/mesh, slot 3 PS). `gs_user` / `ps_user`: the user-data
/// words of the GS and PS hardware stages (up to their USER_SGPR counts).
#[allow(clippy::too_many_arguments)]
pub fn derive_graphics(
    f: &RegFile,
    gs_user: &[u32],
    ps_user: &[u32],
    kind: OpKind,
    host: &HostConfig,
    shaders: &mut dyn ShaderLookup,
    mem: &dyn GuestBytes,
) -> Result<GraphicsStages, DeriveError> {
    let OpKind::Draw { indirect, offsets } = kind else {
        return Err(DeriveError::Unsupported("not a draw"));
    };
    let stages_en = f.cx(reg::VGT_SHADER_STAGES_EN);
    let prim_type = f.uc(reg::VGT_PRIMITIVE_TYPE) & 0x3f;
    if prim_type == prim::PATCH {
        return Err(DeriveError::Unsupported("tessellation"));
    }
    let target_mask = f.cx(reg::CB_TARGET_MASK);
    let shader_mask = f.cx(reg::CB_SHADER_MASK);
    let col_format = f.cx(reg::SPI_SHADER_COL_FORMAT);
    let output_mode = |i: u32| (col_format >> (i * 4)) & 0xf;
    let payload = f.cx(reg::VGT_DRAW_PAYLOAD_CNTL);
    let object_primitive_id = payload & 1 != 0 && target_mask & 0xf000_0000 != 0;
    let write_mask = target_mask & shader_mask;
    let mut color_output_mask = if object_primitive_id { 1u32 << 7 } else { 0 };
    for index in 0..8 {
        let slot = export_target(shader_mask, index);
        if slot >= 8 {
            break;
        }
        if output_mode(index) != 0 && mask_slot(write_mask, slot) != 0 {
            color_output_mask |= 1 << slot;
        }
    }
    let db = f.cx(reg::DB_SHADER_CONTROL);
    let db_z_export = db & 1 != 0;
    let db_z_order = (db >> 4) & 3;
    let db_kill = (db >> 6) & 1 != 0;
    let db_mask_export = (db >> 8) & 1 != 0;
    let db_dual_export = (db >> 9) & 1 != 0;
    let db_exec_noop = (db >> 10) & 1 != 0;
    let db_a2m_disable = (db >> 11) & 1 != 0;
    let db_depth_before = (db >> 12) & 1 != 0;
    let alpha_to_mask = f.cx(reg::DB_ALPHA_TO_MASK) & 1 != 0 && !db_a2m_disable;
    let ps_addr = pgm(f, reg::PGM_LO_PS);
    let pixel_active = ps_addr != 0
        && (color_output_mask != 0
            || db_kill
            || db_z_export
            || db_mask_export
            || db_dual_export
            || db_exec_noop
            || alpha_to_mask);

    // ---- vertex / mesh stage (PrepareProgram(VertexShaderInfo)) ----
    let es_addr = pgm(f, reg::PGM_LO_ES);
    let map = shaders
        .mapping(es_addr)
        .ok_or(DeriveError::NoShaderMapping(es_addr))?;
    let mut hash = shaders
        .code_hash(es_addr)
        .ok_or(DeriveError::UnreadableCode(es_addr))?;
    let gs_rsrc1 = f.sh(reg::RSRC1_GS);
    let gs_rsrc2 = f.sh(reg::RSRC2_GS);
    let gs_lds = (gs_rsrc2 >> 19) & 0xff;
    let merged = stages_en & 0x20 != 0;
    let native_ngg = !merged && map.binary_type == binary::GS && gs_lds != 0;
    let base = if merged || native_ngg { 8usize } else { 0 };
    let mut user = vec![0u32; base];
    user.extend_from_slice(gs_user);
    let mut v = VertexInfo {
        wave_size: 64,
        float_mode: (gs_rsrc1 >> 12) & 0xff,
        indirect_vertex: 0xff,
        indirect_instance: 0xff,
        ..Default::default()
    };
    let mut back_addr = 0u64;
    let vertex_wave;
    if !merged && !native_ngg {
        static_vertex_info(&mut v, &map, gs_user, mem)?;
        v.scratch = map.scratch_size_dwords;
        v.pa_cl_vs_out_cntl = f.cx(reg::PA_CL_VS_OUT_CNTL);
        v.wave_size = if stages_en & 0x0040_0000 != 0 { 32 } else { 64 };
        vertex_wave = v.wave_size;
        v.lds = gs_lds * 128;
        v.indirect_vertex = offsets.0;
        v.indirect_instance = offsets.1;
        v.indirect_draw = indirect;
    } else {
        v.logical_mesh = true;
        v.pa_cl_vs_out_cntl = f.cx(reg::PA_CL_VS_OUT_CNTL);
        let input_primitive = prim_type;
        let input_primitive_id =
            f.cx(reg::VGT_PRIMITIVEID_EN) & 1 != 0 && (gs_rsrc1 >> 29) & 3 >= 2;
        let wave = if stages_en & 0x0040_0000 != 0 { 32 } else { 64 };
        vertex_wave = wave;
        let max_vertices = f.cx(reg::GE_MAX_OUTPUT_PER_SUBGROUP);
        let lds = gs_lds * 128;
        let mut scratch = map.scratch_size_dwords;
        let out_prim = f.cx(reg::VGT_GS_OUT_PRIM_TYPE);
        let output_primitive_size = out_prim.wrapping_add(1);
        let provoking = if (f.cx(reg::PA_SU_SC_MODE_CNTL) >> 19) & 1 != 0 {
            output_primitive_size.wrapping_sub(1)
        } else {
            0
        };
        let fast = (stages_en >> 19) & 3;
        if fast > 1 {
            return Err(DeriveError::Unsupported("fast launch mode"));
        }
        let fast_launch = fast != 0;
        if map.binary_type == binary::GS_FRONT {
            back_addr = pgm(f, reg::PGM_LO_GS);
            if back_addr == 0 {
                return Err(DeriveError::Unsupported("GS front without back half"));
            }
            let back = shaders
                .mapping(back_addr)
                .ok_or(DeriveError::NoShaderMapping(back_addr))?;
            let back_hash = shaders
                .code_hash(back_addr)
                .ok_or(DeriveError::UnreadableCode(back_addr))?;
            user[0] = f.sh(reg::USER_DATA_ADDR_LO_GS);
            user[1] = f.sh(reg::USER_DATA_ADDR_LO_GS + 1);
            let mut b = [0u8; 16];
            b[..8].copy_from_slice(&hash.to_le_bytes());
            b[8..].copy_from_slice(&back_hash.to_le_bytes());
            hash = xxhash_rust::xxh3::xxh3_64(&b);
            scratch = scratch.max(back.scratch_size_dwords);
        }
        let ge = f.uc(reg::GE_CNTL);
        let prim_grp = ge & 0x1ff;
        let vert_grp = (ge >> 9) & 0x1ff;
        let gs_max_vert_out = f.cx(reg::VGT_GS_MAX_VERT_OUT);
        let supported_prim = matches!(
            input_primitive,
            prim::POINT_LIST | prim::LINE_LIST | prim::TRI_FAN | prim::TRI_STRIP | prim::TRI_LIST
        );
        if !supported_prim
            || out_prim > 2
            || (!native_ngg && gs_max_vert_out < output_primitive_size)
            || vert_grp < prim_size(input_primitive)
            || max_vertices == 0
        {
            return Err(DeriveError::Unsupported("GS assembly"));
        }
        let third = if native_ngg {
            prim_count(input_primitive, max_vertices)
        } else {
            max_vertices / gs_max_vert_out.max(1)
        };
        let ppg = prim_grp
            .min(prim_count(input_primitive, vert_grp))
            .min(third);
        if ppg == 0 {
            return Err(DeriveError::Unsupported("zero primitives per group"));
        }
        let vpg = vertex_count(input_primitive, ppg);
        let max_primitives = ppg * (f.cx(reg::GE_NGG_SUBGRP_CNTL) & 0x1ff);
        let threads = (if native_ngg && !fast_launch {
            vpg
        } else {
            max_vertices
        })
        .max(max_primitives);
        let threads_num = threads.div_ceil(wave) * wave;
        v.mesh = [
            threads_num,
            wave,
            host.graphics_subgroup_size,
            lds,
            scratch,
            input_primitive,
            output_primitive_size,
            ppg,
            vpg,
            max_vertices,
            max_primitives,
            provoking,
            u32::from(fast_launch),
            u32::from(input_primitive_id),
            u32::from(object_primitive_id),
        ];
        if host.mesh_limits.is_some_and(|l| !mesh_fits(&l, &v.mesh)) {
            return Err(DeriveError::Unsupported("mesh draw beyond the host's mesh limits"));
        }
        let (indirect_draw, indirect_buffer) = mesh_indirect(host, indirect, lds, max_vertices);
        if indirect_draw {
            v.indirect_vertex = offsets.0;
            v.indirect_instance = offsets.1;
            v.indirect_draw = true;
            v.mesh_indirect_buffer = indirect_buffer;
        }
    }
    // Clip space / user clip planes on the last pre-rasterization stage.
    let clip = f.cx(reg::PA_CL_CLIP_CNTL);
    if (clip >> 16) & 1 != 0 {
        let vp = |i: u32| f32::from_bits(f.cx(reg::PA_CL_VPORT_XSCALE + i));
        let he = |i: usize| (host.max_viewport_dimensions[i].min(16384) as f32) * 0.5;
        v.clip = Some([vp(0), vp(2), vp(1), vp(3), he(0), he(1)].map(f32::to_bits));
    } else if clip & 0x3f != 0 {
        v.user_clip_planes = clip & 0x3f;
    }
    let vertex_key = vertex_key(&v);
    let mut facts = DrawFacts {
        mesh: v.logical_mesh,
        color_output_mask,
        object_primitive_id,
        user_clip_planes: v.user_clip_planes,
        alpha_to_mask,
        vertex: v.resources.iter().map(|r| (r.2, r.3)).collect(),
        mesh_launch: v.logical_mesh.then(|| {
            let m = &v.mesh;
            psvi_ir::resolved::MeshLaunch {
                threads: m[0],
                wave_size: m[1],
                input_primitive: m[5],
                output_primitive_size: m[6],
                primitives_per_group: m[7],
                vertices_per_group: m[8],
                max_vertices: m[9],
                max_primitives: m[10],
                fast_launch: m[12] != 0,
                input_primitive_id: m[13] != 0,
                object_primitive_id: m[14] != 0,
                indirect_buffer: v.indirect_draw && v.mesh_indirect_buffer,
            }
        }),
        ..Default::default()
    };
    let mut out = vec![StageDesc {
        slot: 0,
        stage: if v.logical_mesh {
            stage::MESH
        } else {
            stage::VERTEX
        },
        code_addr: es_addr,
        back_addr,
        code_hash: hash,
        user_data: user,
        static_state: vertex_key,
        wave_size: vertex_wave,
        workgroup_counts: None,
        indirect_args: 0,
        vertex_resources: v.resources.iter().map(|r| r.2).collect(),
        push_window: graphics_window(v.logical_mesh, object_primitive_id, v.user_clip_planes),
        compute: None,
        graphics: None,
    }];
    let _ = db_z_order;

    // ---- pixel stage ----
    if pixel_active {
        let ps_map = shaders
            .mapping(ps_addr)
            .ok_or(DeriveError::NoShaderMapping(ps_addr))?;
        let ps_hash = shaders
            .code_hash(ps_addr)
            .ok_or(DeriveError::UnreadableCode(ps_addr))?;
        let rsrc1 = f.sh(reg::RSRC1_PS);
        let rsrc2 = f.sh(reg::RSRC2_PS);
        let ps_user_sgpr = ((rsrc2 >> 1) & 0x1f) | (((rsrc2 >> 27) & 1) << 5);
        let float_mode = (rsrc1 >> 12) & 0xff;
        let lds = ((rsrc2 >> 8) & 0xff) * 128;
        let in_control = f.cx(reg::SPI_PS_IN_CONTROL);
        let input_num = in_control & 0x3f;
        if input_num > 32 {
            return Err(DeriveError::Unsupported("PS input count"));
        }
        let wave = if in_control & 0x8000 != 0 { 32 } else { 64 };
        let ena = f.cx(reg::SPI_PS_INPUT_ENA);
        let addr = f.cx(reg::SPI_PS_INPUT_ADDR);
        if ena & !0xffff != 0 || addr & !0xffff != 0 || ena != addr {
            return Err(DeriveError::Unsupported("PS input bits"));
        }
        let mut sys_base = 0;
        for (bit, n) in [
            (1u32, 2u32),
            (2, 2),
            (4, 2),
            (8, 3),
            (0x10, 2),
            (0x20, 2),
            (0x40, 2),
            (0x80, 1),
        ] {
            if addr & bit != 0 {
                sys_base += n;
            }
        }
        let active = ena & addr;
        facts.ps_sample_shading = active & 0x11 != 0;
        let sample_vgpr = if active & 1 != 0 { 0 } else { u32::MAX };
        let center_vgpr = if active & 2 != 0 {
            if active & 1 != 0 { 2 } else { 0 }
        } else {
            u32::MAX
        };
        let centroid_vgpr = if active & 4 != 0 {
            2 * (active & 3).count_ones()
        } else {
            u32::MAX
        };
        let mut custom_mask = 0u32;
        if ps_map.input_semantics != 0 {
            let n = ps_map.num_input_semantics.min(input_num).min(32);
            let mut b = vec![0u8; n as usize * 4];
            if n > 0 && mem.read(ps_map.input_semantics, &mut b) {
                for i in 0..n as usize {
                    let s = u32::from_le_bytes(b[i * 4..i * 4 + 4].try_into().unwrap());
                    let is_f16 = (s >> 20) & 3;
                    let is_custom = (s >> 24) & 1;
                    if is_custom != 0 && is_f16 == 0 {
                        custom_mask |= 1 << i;
                    }
                }
            }
        }
        let front_face_all_bits = f.cx(reg::SPI_BARYC_CNTL) & 0x0100_0000 != 0;
        let early_z = db_depth_before
            || (db_z_order == 1 && !db_kill && !db_z_export && !db_mask_export && !alpha_to_mask);
        let mut out_mode = [0u32; 8];
        // ColorComponentMapping{} is the identity (0xe4).
        let mut export_map = [0xe4u8; 8];
        let mut uint_mask = 0u32;
        let mut sint_mask = 0u32;
        let mut packed_unorm = 0u32;
        let mut round_mode = 0u32;
        let targets: Vec<Option<ColorTarget>> =
            (0..8).map(|s| ColorTarget::decode(&f.cx, s)).collect();
        let slot_mapping = |slot: u32| -> u8 {
            let Some(Some(t)) = targets.get(slot as usize) else {
                return 0xe4;
            };
            if color_output_mask & (1 << slot) == 0 || t.base == 0 {
                return 0xe4;
            }
            t.format(host.r4g4b4a4_render_targets)
                .map_or(0xe4, |(h, _)| h.host_to_storage.0)
        };
        for i in 0..8u32 {
            let slot = export_target(shader_mask, i);
            out_mode[i as usize] = output_mode(i);
            export_map[i as usize] = if output_mode(i) != 0 && slot < 8 {
                slot_mapping(slot)
            } else {
                0xe4
            };
        }
        for i in 0..8u32 {
            let slot = export_target(shader_mask, i);
            if slot >= 8 || out_mode[i as usize] == 0 {
                continue;
            }
            let Some(Some(t)) = targets.get(slot as usize) else {
                continue;
            };
            if t.base == 0 || mask_slot(target_mask, slot) == 0 {
                continue;
            }
            match t.ty.0 {
                4 => uint_mask |= 1 << i,
                5 => sint_mask |= 1 << i,
                _ => {}
            }
            if t.format(true)
                .is_some_and(|(_, g)| g == psvi_desc::format::BufferFormat::F11_11_10_UNORM)
            {
                packed_unorm |= 1 << i;
                round_mode |= u32::from(t.round_mode) << i;
            }
        }
        let rect = !v.logical_mesh && matches!(prim_type, prim::RECT_LIST | prim::RECT_LIST_LEGACY);
        let parameter_mode = if rect {
            2
        } else if (f.cx(reg::PA_SU_SC_MODE_CNTL) >> 19) & 1 != 0 {
            1
        } else {
            0
        };
        let blend = f.cx(reg::CB_BLEND0_CONTROL);
        let b_src = blend & 0x1f;
        let b_fcn = (blend >> 5) & 7;
        let b_dst = (blend >> 8) & 0x1f;
        let a_src = (blend >> 16) & 0x1f;
        let a_fcn = (blend >> 21) & 7;
        let a_dst = (blend >> 24) & 0x1f;
        let separate = (blend >> 29) & 1 != 0;
        let b_enable = (blend >> 30) & 1 != 0;
        let bypass0 = targets[0].is_some_and(|t| t.blend_bypass);
        let dual = |x: u32| (0x0f..=0x12).contains(&x);
        let mut dual_source = b_enable
            && !bypass0
            && (dual(b_src) || dual(b_dst) || (separate && (dual(a_src) || dual(a_dst))));
        let mut alpha_blend_source = 0u32;
        if dual_source {
            out_mode[1] = out_mode[0];
            export_map[1] = export_map[0];
            uint_mask &= !2;
            sint_mask &= !2;
        } else if b_enable
            && !bypass0
            && out_mode[0] != 0
            && out_mode[0] != 7
            && out_mode[1..].iter().all(|&m| m == 0)
        {
            alpha_blend_source = classify_blend(
                b_src,
                b_fcn,
                b_dst,
                a_src,
                a_fcn,
                a_dst,
                separate,
                export_map[0],
            );
            if alpha_blend_source != 0 {
                facts.alpha_blend_source = alpha_blend_source;
                dual_source = true;
                out_mode[1] = out_mode[0];
                export_map[1] = 0xe4;
            }
        }
        let mut key = vec![
            ps_map.scratch_size_dwords,
            lds,
            input_num,
            wave | (flush_f16(float_mode) << 8),
            sys_base,
            custom_mask,
            center_vgpr,
            sample_vgpr,
            centroid_vgpr,
            u32::from(active & 0x100 != 0),
            u32::from(active & 0x200 != 0),
            u32::from(active & 0x400 != 0),
            u32::from(active & 0x800 != 0),
            u32::from(active & 0x1000 != 0),
            u32::from(front_face_all_bits),
            u32::from(active & 0x2000 != 0),
            u32::from(ena & addr & 0x20 != 0),
            parameter_mode,
            u32::from(db_z_export),
            u32::from(db_mask_export),
            u32::from(early_z),
            u32::from(dual_source),
            u32::from(object_primitive_id),
            alpha_blend_source,
        ];
        key.extend_from_slice(&out_mode);
        key.push(packed_unorm | (round_mode << 8) | (uint_mask << 16) | (sint_mask << 24));
        key.push(
            (shader_mask | (shader_mask >> 1) | (shader_mask >> 2) | (shader_mask >> 3))
                & 0x1111_1111,
        );
        for b in 0..2 {
            let mut p = 0u32;
            for i in 0..4 {
                p |= u32::from(export_map[b * 4 + i]) << (i * 8);
            }
            key.push(p);
        }
        for i in 0..input_num {
            key.push(f.cx(reg::SPI_PS_INPUT_CNTL_0 + i));
        }
        let pixel = PixelFields {
            interpolator_settings: std::array::from_fn(|i| {
                if (i as u32) < input_num {
                    f.cx(reg::SPI_PS_INPUT_CNTL_0 + i as u32)
                } else {
                    0
                }
            }),
            input_num,
            wave_size: wave,
            float_mode,
            ps_system_input_base: sys_base,
            custom_interpolation_mask: custom_mask,
            perspective_center_vgpr: center_vgpr,
            perspective_sample_vgpr: sample_vgpr,
            perspective_centroid_vgpr: centroid_vgpr,
            target_shader_mask: shader_mask,
            scratch_size_dwords: ps_map.scratch_size_dwords,
            lds_size_dwords: lds,
            target_output_mode: out_mode.map(|m| m as u8),
            target_export_mapping: export_map,
            target_packed_unorm_mask: packed_unorm as u8,
            target_uint_mask: uint_mask as u8,
            target_sint_mask: sint_mask as u8,
            target_round_mode: round_mode as u8,
            active_inputs: active,
            front_face_all_bits,
            no_perspective: ena & addr & 0x20 != 0,
            parameter_mode: parameter_mode as u8,
            pixel_kill_enable: db_kill,
            depth_export_enable: db_z_export,
            sample_mask_export_enable: db_mask_export,
            dual_source_blending: dual_source,
            object_primitive_id,
            alpha_blend_source: alpha_blend_source as u8,
            early_z,
        };
        let n = (ps_user_sgpr as usize).min(ps_user.len());
        out.push(StageDesc {
            slot: 3,
            stage: stage::PIXEL,
            code_addr: ps_addr,
            back_addr: 0,
            code_hash: ps_hash,
            user_data: ps_user[..n].to_vec(),
            static_state: key,
            wave_size: wave,
            workgroup_counts: None,
            indirect_args: 0,
            vertex_resources: Vec::new(),
            push_window: graphics_window(v.logical_mesh, object_primitive_id, v.user_clip_planes),
            compute: None,
            graphics: Some(Box::new(GraphicsFields::Pixel(pixel))),
        });
    }
    out[0].graphics = Some(Box::new(GraphicsFields::Vertex(v)));
    facts.pixel_active = pixel_active;
    Ok(GraphicsStages {
        stages: out,
        pixel_active,
        facts,
    })
}

/// `ClassifyBlendMapping` result as `ShaderAlphaBlendSource` (0 None, 1 SourceAlpha,
/// 2 SourceAlphaOne, 3 SourceAlphaZero).
#[allow(clippy::too_many_arguments)]
fn classify_blend(
    c_src: u32,
    c_fcn: u32,
    c_dst: u32,
    a_src: u32,
    a_fcn: u32,
    a_dst: u32,
    separate: bool,
    mapping: u8,
) -> u32 {
    let map3 = (u32::from(mapping) >> 6) & 3;
    let constant = |x: u32| x == 0x0d || x == 0x0e;
    if mapping != 0xe4 && (constant(c_src) || constant(c_dst)) {
        return 0; // Unsupported
    }
    if map3 == 3 {
        return 0; // Direct
    }
    if separate && c_src == 4 && c_dst == 5 && a_dst == c_dst && c_fcn == 0 && a_fcn == c_fcn {
        match a_src {
            0 => return 3,
            1 => return 2,
            _ => {}
        }
    }
    if separate && (a_src != c_src || a_dst != c_dst || a_fcn != c_fcn) {
        return 0;
    }
    let mut support = 0;
    for x in [c_src, c_dst] {
        if (0x0f..=0x12).contains(&x) {
            return 0;
        }
        match x {
            4 | 5 => support = 1,
            6 | 7 | 0x0a => return 0,
            _ => {}
        }
    }
    support
}

/// `ShaderGetStaticVertexInputInfo` (+ `ShaderApplyAttribSemantics`): dynamic vertex fetch.
fn static_vertex_info(
    v: &mut VertexInfo,
    map: &ShaderMapping,
    user: &[u32],
    mem: &dyn GuestBytes,
) -> Result<(), DeriveError> {
    // ShaderReadVertexMetadata over the ShaderUserData header.
    if map.user_data == 0 {
        return Err(DeriveError::Unsupported(
            "vertex shader without user-data header",
        ));
    }
    let mut hdr = [0u8; 56];
    if !mem.read(map.user_data, &mut hdr) {
        return Err(DeriveError::Unsupported("unreadable user-data header"));
    }
    let direct_ptr = u64::from_le_bytes(hdr[0..8].try_into().unwrap());
    let direct_count = u16::from_le_bytes(hdr[44..46].try_into().unwrap()) as usize;
    if direct_count > 11 {
        return Err(DeriveError::Unsupported("direct-resource count"));
    }
    let mut offs = [0xffffu16; 11];
    if direct_count != 0 {
        if direct_ptr == 0 {
            return Err(DeriveError::Unsupported("missing direct-resource offsets"));
        }
        let mut b = vec![0u8; direct_count * 2];
        if !mem.read(direct_ptr, &mut b) {
            return Err(DeriveError::Unsupported(
                "unreadable direct-resource offsets",
            ));
        }
        for i in 0..direct_count {
            offs[i] = u16::from_le_bytes([b[2 * i], b[2 * i + 1]]);
        }
    }
    let buffer_reg = if direct_count > 8 && offs[8] != 0xffff {
        i32::from(offs[8])
    } else {
        -1
    };
    let attrib_reg = if direct_count > 10 && offs[10] != 0xffff {
        i32::from(offs[10])
    } else {
        -1
    };
    if attrib_reg >= 0 && buffer_reg < 0 {
        return Err(DeriveError::Unsupported(
            "attribute table without buffer table",
        ));
    }
    if buffer_reg < 0 || attrib_reg < 0 {
        return Ok(());
    }
    if buffer_reg as u32 + 1 >= 32 || attrib_reg as u32 + 1 >= 32 {
        return Err(DeriveError::Unsupported("vertex table register"));
    }
    let n = map.num_input_semantics;
    if n == 0 || n > 32 || map.input_semantics == 0 {
        return Err(DeriveError::Unsupported("vertex semantics"));
    }
    v.has_dynamic_vertex_fetch = true;
    v.fetch_attrib_reg = attrib_reg as u32;
    v.fetch_buffer_reg = buffer_reg as u32;
    let u = |r: i32| -> u64 {
        let r = r as usize;
        u64::from(user.get(r).copied().unwrap_or(0))
            | (u64::from(user.get(r + 1).copied().unwrap_or(0)) << 32)
    };
    let attrib = u(attrib_reg);
    let buffer = u(buffer_reg);
    if attrib == 0 || buffer == 0 {
        return Err(DeriveError::Unsupported("null vertex table pointer"));
    }
    let mut sem = vec![0u8; n as usize * 4];
    if !mem.read(map.input_semantics, &mut sem) {
        return Err(DeriveError::Unsupported("unreadable vertex semantics"));
    }
    for i in 0..n as usize {
        let s = u32::from_le_bytes(sem[i * 4..i * 4 + 4].try_into().unwrap());
        let semantic = s & 0xff;
        let size = (s >> 16) & 0xf;
        let mut a = [0u8; 4];
        if !mem.read(attrib + u64::from(semantic) * 4, &mut a) {
            return Err(DeriveError::Unsupported("unreadable attribute"));
        }
        let a = u32::from_le_bytes(a);
        let index = a & 0x1f;
        let format = (a >> 5) & 0x1ff;
        let offset = (a >> 14) & 0xfff;
        let fetch_index = (a >> 26) & 1;
        let mut rb = [0u8; 16];
        if !mem.read(buffer + u64::from(index) * 16, &mut rb) {
            return Err(DeriveError::Unsupported(
                "unreadable vertex buffer descriptor",
            ));
        }
        let mut r = [0u32; 4];
        for k in 0..4 {
            r[k] = u32::from_le_bytes(rb[k * 4..k * 4 + 4].try_into().unwrap());
        }
        if format != 0 {
            let bf = format >> 2;
            let ch = (format & 3) + 1;
            let dst = 4
                | (if ch > 1 { 5 } else { 0 } << 3)
                | (if ch > 2 { 6 } else { 0 } << 6)
                | (if ch > 3 { 7 } else { 1 } << 9);
            r[3] = (r[3] & !((0x7f << 12) | 0xfff)) | (bf << 12) | dst;
        }
        if offset != 0 {
            let b = ((u64::from(r[0]) | (u64::from(r[1]) << 32)) & 0xffff_ffff_ffff)
                + u64::from(offset);
            r[0] = b as u32;
            r[1] = (r[1] & 0xffff_0000) | ((b >> 32) as u32 & 0xffff);
        }
        v.resources.push((size, semantic, r, fetch_index, (s >> 8) & 0xff));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn program_size_reads_the_footer() {
        let mut t = [0u8; 0x30];
        t[..8].copy_from_slice(b"barefoot");
        t[16..20].copy_from_slice(&1u32.to_le_bytes());
        t[20..24].copy_from_slice(&100u32.to_le_bytes());
        t[24..28].copy_from_slice(&8u32.to_le_bytes());
        assert_eq!(program_size(&t, 0x1000), 112 + 8);
        assert_eq!(program_size(&t, 0x40), 0x40); // footer claims more than fits
        t[0] = b'x';
        assert_eq!(program_size(&t, 0x1000), 0x1000);
    }

    /// Issue 123: the registration-time hash wins over memory that the guest freed (zeros at
    /// frame time); without one, memory is hashed as before.
    #[test]
    fn code_hash_prefers_the_registration_hash() {
        struct Zeros;
        impl GuestBytes for Zeros {
            fn read(&self, _: u64, out: &mut [u8]) -> bool {
                out.fill(0);
                true
            }
        }
        let mut m = ShaderMapping {
            address: 0x9_0a41_ff00,
            code_size_bytes: 400,
            ..Default::default()
        };
        let zeros = xxhash_rust::xxh3::xxh3_64(&[0u8; 400]);
        assert_eq!(compute_code_hash(&m, &Zeros), Some(zeros));
        m.code_hash = Some(0x9ccc_0a7a_e820_9510);
        assert_eq!(compute_code_hash(&m, &Zeros), Some(0x9ccc_0a7a_e820_9510));
        assert_eq!(hash_guest_code(&m, &Zeros), Some(zeros), "memory as it is now");
    }

    #[test]
    fn export_targets_skip_masked_slots() {
        assert_eq!(export_target(0xf0f, 0), 0);
        assert_eq!(export_target(0xf0f, 1), 2);
        assert_eq!(export_target(0xf0f, 2), u32::MAX);
    }

    #[test]
    fn mesh_group_math() {
        assert_eq!(prim_count(prim::TRI_LIST, 128), 42);
        assert_eq!(prim_count(prim::TRI_STRIP, 10), 8);
        assert_eq!(vertex_count(prim::TRI_LIST, 2), 6);
        assert_eq!(vertex_count(prim::POINT_LIST, 0), 0);
    }

    #[test]
    fn mesh_words_are_found_with_and_without_clip_space() {
        let mut v = VertexInfo {
            mesh: [64, 32, 32, 512, 0, 4, 3, 21, 63, 64, 21, 0, 0, 0, 0],
            ..Default::default()
        };
        assert_eq!(vertex_key_mesh(&vertex_key(&v)), Some(&v.mesh));
        v.clip = Some([1.0f32, 2.0, 3.0, 4.0, 8192.0, 8192.0].map(f32::to_bits));
        assert_eq!(vertex_key_mesh(&vertex_key(&v)), Some(&v.mesh));
        v.mesh = [0; 15];
        assert_eq!(vertex_key_mesh(&vertex_key(&v)), None);
        assert_eq!(vertex_key_mesh(&[0; 5]), None);
    }

    #[test]
    fn indirect_mesh_draws_follow_the_host() {
        let amd = HostConfig::default();
        assert_eq!(mesh_indirect(&amd, false, 512, 64), (false, false));
        assert_eq!(mesh_indirect(&amd, true, 512, 64), (true, true));
        let cpu = HostConfig {
            mesh_indirect_gpu: false,
            ..amd
        };
        assert_eq!(mesh_indirect(&cpu, true, 512, 64), (false, false));
        let task = HostConfig {
            task_shader_usable: true,
            ..amd
        };
        assert_eq!(mesh_indirect(&task, false, 512, 64), (false, false));
        assert_eq!(mesh_indirect(&task, true, 512, 64), (true, false));
        // (lds + 2 + max_vertices + 6) dwords against the payload limit
        let limit = MIN_MESH_PAYLOAD_AND_SHARED_MEMORY / 4;
        assert_eq!(mesh_indirect(&task, true, limit - 8 - 64, 64), (true, false));
        assert_eq!(mesh_indirect(&task, true, limit - 7 - 64, 64), (false, false));
        // MESH_INDIRECT_GPU only matters without task shaders
        let task_cpu = HostConfig {
            mesh_indirect_gpu: false,
            ..task
        };
        assert_eq!(mesh_indirect(&task_cpu, true, 512, 64), (true, false));
    }

    /// RADV on the RX 7800 XT (the oracle's host).
    fn radv() -> HostDevice {
        HostDevice {
            vendor_id: VENDOR_AMD,
            subgroup_size: 64,
            min_subgroup_size: 32,
            max_subgroup_size: 64,
            compute_subgroup_size_control: true,
            compute_wave64_halves_forced: false,
            max_compute_shared_memory_size: 65536,
            max_viewport_dimensions: [16384, 16384],
            max_framebuffer_extent: [16384, 16384],
            max_mesh_payload_and_shared_memory_size: 28672,
            mesh: HostMeshLimits {
                max_mesh_work_group_invocations: 256,
                max_mesh_work_group_size_x: 256,
                max_mesh_output_vertices: 256,
                max_mesh_output_primitives: 256,
                max_mesh_shared_memory_size: 28672,
            },
            mesh_indirect_gpu: true,
            z16_stencil_format: ash::vk::Format::D16_UNORM_S8_UINT,
            r4g4b4a4_render_targets: true,
        }
    }

    /// NVIDIA's driver on the RTX 4070 Ti (run-06's "Vulkan subgroup: default=32 min=32 max=32
    /// size_control=false wave64=false" and "rendering 4_4_4_4 targets as 5_5_5_1").
    fn nvidia() -> HostDevice {
        HostDevice {
            vendor_id: 0x10de,
            subgroup_size: 32,
            min_subgroup_size: 32,
            max_subgroup_size: 32,
            compute_subgroup_size_control: false,
            max_compute_shared_memory_size: 49152,
            max_viewport_dimensions: [32768, 32768],
            max_framebuffer_extent: [32768, 32768],
            mesh: HostMeshLimits {
                max_mesh_work_group_invocations: 128,
                max_mesh_work_group_size_x: 128,
                ..radv().mesh
            },
            z16_stencil_format: ash::vk::Format::D24_UNORM_S8_UINT,
            r4g4b4a4_render_targets: false,
            ..radv()
        }
    }

    #[test]
    fn radv_facts_give_the_defaults() {
        let d = HostConfig::default();
        let h = HostConfig::for_device(&radv());
        assert_eq!(h.compute_subgroup_size, d.compute_subgroup_size);
        assert_eq!(h.graphics_subgroup_size, d.graphics_subgroup_size);
        assert_eq!(h.max_compute_shared_memory, d.max_compute_shared_memory);
        assert_eq!(h.max_viewport_dimensions, d.max_viewport_dimensions);
        assert_eq!(h.max_framebuffer_extent, d.max_framebuffer_extent);
        assert_eq!(h.task_shader_usable, d.task_shader_usable);
        assert_eq!(h.mesh_indirect_gpu, d.mesh_indirect_gpu);
        assert_eq!(h.z16_stencil_format, d.z16_stencil_format);
        assert_eq!(h.r4g4b4a4_render_targets, d.r4g4b4a4_render_targets);
        assert_eq!(h.cpu_reads_thread_dimension_args, d.cpu_reads_thread_dimension_args);
        // The same indirect mesh path (the payload limit only counts with task shaders).
        for (lds, max_v) in [(0, 0), (512, 64), (7000, 256)] {
            assert_eq!(mesh_indirect(&h, true, lds, max_v), mesh_indirect(&d, true, lds, max_v));
        }
        assert_eq!(h.mesh_limits, Some(radv().mesh));
    }

    #[test]
    fn nvidia_facts_give_its_keys() {
        let h = HostConfig::for_device(&nvidia());
        assert_eq!(h.compute_subgroup_size, 32);
        assert_eq!(h.graphics_subgroup_size, 32);
        assert_eq!(h.max_compute_shared_memory, 49152);
        assert!(h.task_shader_usable);
        assert_eq!(h.max_mesh_payload_and_shared_memory, 28672);
        assert_eq!(h.z16_stencil_format, ash::vk::Format::D24_UNORM_S8_UINT);
        assert!(!h.r4g4b4a4_render_targets);
        assert_eq!(h.max_framebuffer_extent, [32768, 32768]);
        // Task shaders: an indirect mesh draw goes through them when its payload fits, its
        // records stay off the parameter block.
        assert_eq!(mesh_indirect(&h, true, 512, 64), (true, false));
        assert_eq!(mesh_indirect(&h, true, 7168, 64), (false, false));
    }

    #[test]
    fn compute_wave64_follows_subgroup_control() {
        let size = |d: HostDevice| HostConfig::for_device(&d).compute_subgroup_size;
        // wave64 native (subgroupSize 64) or by required subgroup size; else 32-lane halves.
        assert_eq!(size(radv()), 64);
        assert_eq!(size(HostDevice { compute_subgroup_size_control: false, ..radv() }), 64);
        assert_eq!(size(HostDevice { subgroup_size: 32, ..radv() }), 64);
        assert_eq!(
            size(HostDevice { subgroup_size: 32, compute_subgroup_size_control: false, ..radv() }),
            32
        );
        // KYTY_COMPUTE_WAVE64_HALVES=1 needs size control and 32 in range.
        let halves = HostDevice { compute_wave64_halves_forced: true, ..radv() };
        assert_eq!(size(halves), 32);
        assert_eq!(size(HostDevice { min_subgroup_size: 64, ..halves }), 64);
        assert_eq!(size(HostDevice { compute_subgroup_size_control: false, ..halves }), 64);
        assert_eq!(size(HostDevice { compute_wave64_halves_forced: true, ..nvidia() }), 32);
        // Task shaders on every vendor but AMD.
        assert!(HostConfig::for_device(&HostDevice { vendor_id: 0x8086, ..radv() }).task_shader_usable);
    }

    #[test]
    fn mesh_limits_bound_host_invocations() {
        let nv = nvidia().mesh;
        // threads, wave, host subgroup, lds dwords, ..., max vertices [9], max primitives [10]
        let mesh = |threads, wave, host, lds, verts, prims| {
            [threads, wave, host, lds, 0, 4, 3, 21, 63, verts, prims, 0, 0, 0, 0]
        };
        // wave64 on a 32-lane host: half the invocations (256 -> 128).
        assert!(mesh_fits(&nv, &mesh(256, 64, 32, 0, 128, 128)));
        assert!(!mesh_fits(&nv, &mesh(256, 32, 32, 0, 128, 128)));
        assert!(mesh_fits(&radv().mesh, &mesh(256, 32, 64, 0, 128, 128)));
        assert!(!mesh_fits(&nv, &mesh(128, 64, 32, 0, 257, 128)));
        assert!(!mesh_fits(&nv, &mesh(128, 64, 32, 0, 128, 257)));
        assert!(mesh_fits(&nv, &mesh(128, 64, 32, 7168, 128, 128)));
        assert!(!mesh_fits(&nv, &mesh(128, 64, 32, 7169, 128, 128)));
    }
}
