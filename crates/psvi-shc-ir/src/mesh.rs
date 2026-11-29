// GPL-2.0-only. Mesh/primitive stage facts: the reference's `ShaderMeshInputInfo` (shader.h:76-120)
// as the recipes carry it inside the vertex input info, and the launch arithmetic the reference
// translator emits at the entry of a mesh program (Translate.cpp:1214-1340).

use serde::{Deserialize, Serialize};

/// `ShaderMeshInputInfo` plus the vertex-input-info fields a mesh module depends on.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct MeshInputInfo {
    /// `threads_num[0..3]` (threads per workgroup, shader.cpp:654-656)
    pub threads: [u32; 3],
    pub lds_size_dwords: u32,
    pub scratch_size_dwords: u32,
    pub host_subgroup_size: u32,
    pub wave_size: u32,
    /// VGT primitive type (`Prospero::PrimitiveType`)
    pub input_primitive: u32,
    /// vertices per output primitive: 1 points, 2 lines, 3 triangles
    pub output_primitive_size: u32,
    pub primitives_per_group: u32,
    pub vertices_per_group: u32,
    pub max_vertices: u32,
    pub max_primitives: u32,
    pub provoking_vertex: u32,
    pub fast_launch: bool,
    pub input_primitive_id: bool,
    pub output_primitive_id: bool,
    pub indirect_buffer: bool,
    /// `PA_CL_VS_OUT_CNTL` (decodes the auxiliary position exports)
    pub pa_cl_vs_out_cntl: u32,
    /// `PA_CL_CLIP_CNTL.UCP_ENA`
    pub user_clip_planes: u32,
    /// the draw reads its records from the GPU (`indirect_draw`)
    pub indirect_draw: bool,
    /// GS user-data slots an indirect packet patches (`ShaderIndirectOffsets`; 0xff = none)
    pub indirect_vertex_slot: u8,
    pub indirect_instance_slot: u8,
    /// clip-space transform enabled (the module then converts window to clip coordinates)
    pub clip_space: bool,
}

/// Byte offsets inside this build's 2112-byte `ShaderVertexInputInfo` (resources[32] 512,
/// resources_dst[32] 640, buffers[32] 768, stage 16, then the scalar fields; the mesh info is 14
/// words and 4 flag bytes, then the tessellation info (9 words); shader.h:76-175).
mod off {
    pub const SIZE: usize = 2112;
    pub const LOGICAL_STAGE: usize = 1936;
    pub const PA_CL_VS_OUT_CNTL: usize = 1972;
    pub const USER_CLIP_PLANES: usize = 1976;
    pub const CLIP_SPACE_ENABLED: usize = 2004;
    pub const MESH: usize = 2008;
    pub const INDIRECT_OFFSETS: usize = 2104;
    pub const INDIRECT_DRAW: usize = 2106;
}

/// `ShaderType::Mesh` (shader.h:25-34).
const SHADER_TYPE_MESH: u32 = 4;

fn u32_at(b: &[u8], o: usize) -> Option<u32> {
    b.get(o..o + 4).map(|s| u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

impl MeshInputInfo {
    /// Reads the mesh facts from a vertex input-info blob. `None` when the blob is not this
    /// build's layout or does not describe a mesh stage with a workgroup.
    pub fn parse(b: &[u8]) -> Option<Self> {
        if b.len() != off::SIZE || u32_at(b, off::LOGICAL_STAGE)? != SHADER_TYPE_MESH {
            return None;
        }
        let m = |k: usize| u32_at(b, off::MESH + 4 * k);
        let flag = |k: usize| b.get(off::MESH + 56 + k).is_some_and(|&x| x != 0);
        let info = Self {
            threads: [m(0)?, m(1)?, m(2)?],
            lds_size_dwords: m(3)?,
            scratch_size_dwords: m(4)?,
            host_subgroup_size: m(5)?,
            wave_size: m(6)?,
            input_primitive: m(7)?,
            output_primitive_size: m(8)?,
            primitives_per_group: m(9)?,
            vertices_per_group: m(10)?,
            max_vertices: m(11)?,
            max_primitives: m(12)?,
            provoking_vertex: m(13)?,
            fast_launch: flag(0),
            input_primitive_id: flag(1),
            output_primitive_id: flag(2),
            indirect_buffer: flag(3),
            pa_cl_vs_out_cntl: u32_at(b, off::PA_CL_VS_OUT_CNTL)?,
            user_clip_planes: u32_at(b, off::USER_CLIP_PLANES)?,
            indirect_draw: b.get(off::INDIRECT_DRAW).is_some_and(|&x| x != 0),
            indirect_vertex_slot: *b.get(off::INDIRECT_OFFSETS)?,
            indirect_instance_slot: *b.get(off::INDIRECT_OFFSETS + 1)?,
            clip_space: b.get(off::CLIP_SPACE_ENABLED).is_some_and(|&x| x != 0),
        };
        info.valid().then_some(info)
    }

    /// The reference's own limits for a mesh program (shader.cpp:637-656, Translate.cpp:1216-1218,
    /// spirvEmitterMesh.cpp:105-109): untrusted bytes are refused rather than clamped.
    pub fn valid(&self) -> bool {
        let wave = self.wave_size;
        (wave == 32 || wave == 64)
            && (1..=3).contains(&self.output_primitive_size)
            && self.threads[0] != 0
            && self.threads[0] % wave == 0
            && self.threads[0] <= 15 * wave
            && self.threads[1] <= 1
            && self.threads[2] <= 1
            && self.max_vertices != 0
            && self.max_vertices <= 256
            && self.max_primitives <= 256
            && self.primitives_per_group != 0
            && self.primitives_per_group <= 0x1ff
            && self.vertices_per_group <= 0x1ff
            && self.provoking_vertex < self.output_primitive_size
    }

    /// Vertices per input primitive (`InputPrimitiveSize`, shader.h:102-108).
    pub const fn input_primitive_size(&self) -> u32 {
        match self.input_primitive {
            1 => 1,
            2 => 2,
            _ => 3,
        }
    }

    /// Vertex step between input primitives (`InputPrimitiveStep`, shader.h:109-115).
    pub const fn input_primitive_step(&self) -> u32 {
        match self.input_primitive {
            5 | 6 => 1,
            _ => self.input_primitive_size(),
        }
    }

    /// Host lanes per guest wave half: 2 when a 64-lane guest wave runs as two 32-lane host
    /// halves (SpirvEmitter.cpp:45-48).
    pub const fn lane_count(&self) -> u32 {
        if self.wave_size == 64 && self.host_subgroup_size == 32 { 2 } else { 1 }
    }

    pub fn summary(&self) -> String {
        format!(
            "thr{} wave{} host{} in{} out{} ppg{} vpg{} mv{} mp{} pv{} fl{} ipid{} opid{} ind{}/{} ucp{} cs{} lds{}",
            self.threads[0],
            self.wave_size,
            self.host_subgroup_size,
            self.input_primitive,
            self.output_primitive_size,
            self.primitives_per_group,
            self.vertices_per_group,
            self.max_vertices,
            self.max_primitives,
            self.provoking_vertex,
            u8::from(self.fast_launch),
            u8::from(self.input_primitive_id),
            u8::from(self.output_primitive_id),
            u8::from(self.indirect_draw),
            u8::from(self.indirect_buffer),
            self.user_clip_planes,
            u8::from(self.clip_space),
            self.lds_size_dwords,
        )
    }
}

/// Slots of [`crate::IrOp::MeshExport`]: which mesh output a per-invocation copy feeds.
pub mod slot {
    /// parameter `n` (`exp param n`, Location n): `PARAM + n` for n < 32
    pub const PARAM: u32 = 0;
    /// `pos0` (reference `StageOutputKind::Position`)
    pub const POSITION: u32 = 0x100;
    /// clip distance `i` (component 0): `CLIP + i` for i < 8
    pub const CLIP: u32 = 0x200;
    /// cull distance `i` (component 0): `CULL + i` for i < 8
    pub const CULL: u32 = 0x300;
    /// `exp prim`: component 0 = packed vertex indices (3 x 9 bits at a 10-bit stride, bit 31 =
    /// null primitive), component 1 = primitive id
    pub const PRIMITIVE: u32 = 0x400;
    /// `s_sendmsg MSG_GS_ALLOC_REQ`: component 0 = M0 (vertices in bits 0..9, primitives in bits
    /// 12..22; Control.cpp:197-204, spirvEmitterMesh.cpp:132-150)
    pub const ALLOC: u32 = 0x500;

    /// Whether `s` names a slot this compiler emits.
    pub const fn valid(s: u32) -> bool {
        s < 32
            || s == POSITION
            || (s >= CLIP && s < CLIP + 8)
            || (s >= CULL && s < CULL + 8)
            || s == PRIMITIVE
            || s == ALLOC
    }
}
