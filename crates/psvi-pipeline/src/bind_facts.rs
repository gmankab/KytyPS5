//! What descriptor binding needs of one compiled module, as plain data (no translator types):
//! the module info fields the reference's descriptors.cpp reads, its walk-ordered buffer, image
//! and sampler resources, the user-data registers it reads and its rect-list parameters.
//!
//! The host (which links the translator) fills it from the store (`psvi-shader` module views);
//! the stages consume it. The flag values are the translator's binding ABI
//! (`KYTY_SHADER_*` in `psvi-shader-sys`), mirrored here like the binding kinds in
//! [`crate::layout`].
#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};

/// `KYTY_SHADER_BUFFER_*` resource flags.
pub mod buffer_flags {
    pub const READ: u32 = 1 << 0;
    pub const WRITTEN: u32 = 1 << 1;
    pub const SCALAR: u32 = 1 << 4;
}

/// `KYTY_SHADER_IMAGE_*` resource flags.
pub mod image_flags {
    /// The module samples the image with a depth comparison (`KYTY_SHADER_IMAGE_DEPTH_COMPARE`).
    pub const DEPTH_COMPARE: u32 = 1 << 6;
    pub const SKIP_DEGAMMA: u32 = 1 << 7;
    pub const HEAP: u32 = 1 << 10;
}

/// `KYTY_SHADER_SAMPLER_*` resource flags.
pub mod sampler_flags {
    pub const FORCE_POINT_FILTERING: u32 = 1 << 0;
    pub const DEPTH_COMPARE: u32 = 1 << 1;
    pub const INTEGER_BORDER: u32 = 1 << 2;
}

/// `KYTY_SHADER_INFO_*` bits binding looks at.
pub mod info_flags {
    pub const HAS_BITWISE_XOR: u64 = 1 << 0;
    pub const USES_IMAGE_HEAP: u64 = 1 << 7;
}

/// One buffer resource (walk-resource order).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct BufferFact {
    pub descriptor_index: u32,
    pub flags: u32,
    pub max_byte_extent: u32,
    pub packed_stride: u32,
    pub indirect_root: u32,
}

/// One image resource (walk-resource order).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ImageFact {
    pub descriptor_index: u32,
    pub binding_kind: u32,
    pub resource_class: u32,
    pub numeric_class: u32,
    pub dimension: u32,
    pub mip_mode: u32,
    pub mip_count: u32,
    pub flags: u32,
}

/// One sampler resource.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SamplerFact {
    pub snapshot_index: u32,
    pub flags: u32,
}

/// One rect-list parameter: (input location, output location, flat).
pub type RectParam = (u32, u32, bool);

/// Binding facts of one compiled module.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct BindFacts {
    pub module_id: u64,
    pub shader_hash: u64,
    /// Raw translator stage value ([`crate::layout::Stage::from_raw`]).
    pub stage: u32,
    pub user_data_base: u32,
    pub info_flags: u64,
    pub has_address_writes: bool,
    pub mesh_task: bool,
    pub vertex_offset_sgpr: i32,
    pub instance_offset_sgpr: i32,
    /// 58 entries.
    pub descriptor_counts: Vec<u32>,
    pub descriptor_mask: u64,
    pub push_data_start_dword: u32,
    pub memory_offset_dword: u32,
    pub shader_data_dwords: u32,
    /// Shader-data dword of the dispatch thread extent (`dispatch_thread_dword`; `None`: the
    /// module has none).
    #[serde(default)]
    pub dispatch_thread_dword: Option<u32>,
    pub buffers: Vec<BufferFact>,
    pub images: Vec<ImageFact>,
    pub samplers: Vec<SamplerFact>,
    pub user_data_registers: Vec<u32>,
    pub rect: Vec<RectParam>,
    /// Loop iterations one invocation can make at most (`fuel::invocation_bound`: 0 without
    /// loops, `u64::MAX` uncapped); `None`: not known (hosts that build facts by hand).
    #[serde(default)]
    pub loop_bound: Option<u64>,
    /// Threads per work group of a compute module (0: not known).
    #[serde(default)]
    pub local_size: u32,
}

impl BindFacts {
    #[must_use]
    pub fn uses_image_heap(&self) -> bool {
        self.info_flags & info_flags::USES_IMAGE_HEAP != 0
    }
    #[must_use]
    pub fn has_xor(&self) -> bool {
        self.info_flags & info_flags::HAS_BITWISE_XOR != 0
    }
    /// The module reads its dispatch thread extent from the extent binding
    /// ([`crate::layout::KIND_DISPATCH_THREAD_EXTENT`]) instead of the shader data: an indirect
    /// thread-dimension program translated with `KYTY_GPU_INDIRECT_THREAD_DIM=1`.
    #[must_use]
    pub fn has_thread_extent_binding(&self) -> bool {
        self.descriptor_mask & (1 << crate::layout::KIND_DISPATCH_THREAD_EXTENT) != 0
    }
    /// The module reads its dispatch thread extent from host-written shader data
    /// (`dispatch_thread_dword`): only a host that knows the counts can feed it.
    #[must_use]
    pub fn reads_thread_extent_from_shader_data(&self) -> bool {
        self.dispatch_thread_dword.is_some_and(|t| t != crate::layout::PUSH_NO_START)
    }
    #[must_use]
    pub fn is_mesh(&self) -> bool {
        self.stage == crate::layout::Stage::Mesh.raw()
    }
}
