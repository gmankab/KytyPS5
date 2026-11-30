// GPL-2.0-only. Core types for psvi-shc-ir.
// Mirrors binding layout constants in `crates/psvi-pipeline/src/layout.rs`
// and `kyty_shader.h`.

use serde::{Deserialize, Serialize};

/// Shader stage (`kyty_shader_stage` / `psvi_pipeline::layout::Stage`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Stage {
    #[default]
    Compute,
    Vertex,
    Pixel,
    Mesh,
    Local,
    TessellationControl,
    TessellationEvaluation,
}

impl Stage {
    pub const fn from_raw(v: u32) -> Option<Self> {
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

    pub const fn raw(self) -> u32 {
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

    /// Binding group (`NativeBinding`): PS=1, HS=2, TES=3, others=0.
    pub const fn binding_group(self) -> u32 {
        match self {
            Self::Pixel => 1,
            Self::TessellationControl => 2,
            Self::TessellationEvaluation => 3,
            _ => 0,
        }
    }
}

/// SSA value type.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum IrType {
    Void,
    Bool,
    U16,
    U32,
    U64,
    I32,
    F16,
    F32,
    F64,
    Vec2U32,
    Vec4U32,
    Vec4F32,
    /// Result of `IrOp::Bvh8IntersectRay`: 17 dwords, read with `IrOp::Bvh8Extract`.
    Bvh8Result,
}

/// Wave uniformity classification (ARCHITECTURE §10).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Uniformity {
    #[default]
    Uniform,
    Varying,
}

impl Uniformity {
    pub const fn join(self, other: Self) -> Self {
        match (self, other) {
            (Self::Uniform, Self::Uniform) => Self::Uniform,
            _ => Self::Varying,
        }
    }
}

/// Opaque SSA value identifier.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct ValueId(pub u32);

/// Opaque basic-block identifier.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct BlockId(pub u32);

/// Buffer resource index in `ResourceTable`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct BufferId(pub u32);

/// Image resource index in `ResourceTable`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct ImageId(pub u32);

/// Sampler resource index in `ResourceTable`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct SamplerId(pub u32);

/// Resource access flags (matches `psvi_shader::Access`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct AccessFlags {
    pub read: bool,
    pub written: bool,
    pub atomic: bool,
}

impl AccessFlags {
    pub const READ: Self = Self {
        read: true,
        written: false,
        atomic: false,
    };
    pub const WRITE: Self = Self {
        read: false,
        written: true,
        atomic: false,
    };
    pub const READ_WRITE: Self = Self {
        read: true,
        written: true,
        atomic: false,
    };
    pub const ATOMIC: Self = Self {
        read: true,
        written: true,
        atomic: true,
    };

    pub const fn merge(self, other: Self) -> Self {
        Self {
            read: self.read || other.read,
            written: self.written || other.written,
            atomic: self.atomic || other.atomic,
        }
    }
}

/// Whether the shader accesses guest memory through raw device addresses (ARCHITECTURE §10).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DeviceAddressAccess {
    #[default]
    None,
    ReadOnly,
    ReadWrite,
}

impl DeviceAddressAccess {
    pub const fn merge(self, other: Self) -> Self {
        match (self, other) {
            (Self::ReadWrite, _) | (_, Self::ReadWrite) => Self::ReadWrite,
            (Self::ReadOnly, _) | (_, Self::ReadOnly) => Self::ReadOnly,
            (Self::None, Self::None) => Self::None,
        }
    }
}

/// Reason why a shader could not be compiled by the Rust path and must fall back (ARCHITECTURE §10).
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, thiserror::Error)]
pub enum SafeReason {
    #[error("decode failed: {0}")]
    DecodeError(String),
    #[error("unsupported opcode {opcode} at pc {pc:#x}")]
    UnsupportedOpcode { pc: u32, opcode: String },
    #[error("irreducible control flow at block {block}")]
    IrreducibleCfg { block: u32 },
    #[error("unsupported indirect branch at pc {pc:#x}")]
    IndirectBranch { pc: u32 },
    #[error("unsupported stage {0:?}")]
    UnsupportedStage(Stage),
    #[error("resource discovery failed: {0}")]
    ResourceDiscovery(String),
    #[error("SPIR-V emission failed: {0}")]
    SpirvEmit(String),
    #[error("control flow cannot be structured: {0}")]
    Unstructured(String),
}

/// How float modifiers that depend on the shader MODE register are compiled. The reference
/// translator ignores MODE (it always applies the output modifier and DX10 clamping); the hardware
/// ignores the output modifier when IEEE mode is set (the recipes do not carry the program's MODE
/// bits; `Hardware` assumes IEEE_MODE = 1 and DX10_CLAMP = 1, the usual compute setting). The
/// default stays the reference's (the pictures compared against come from it).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ModeSemantics {
    #[default]
    Reference,
    Hardware,
}

/// Binding layout version (ARCHITECTURE §10).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum LayoutVersion {
    /// Legacy KytyPS5 layout: set 0 fixed 58-kind bindings, set 1 image heap,
    /// 128-byte push constants, BDA page table.
    #[default]
    V0,
    /// Next-gen PSVI layout: direct `PhysicalStorageBuffer` device addresses,
    /// separate read-only vs read-write buffer bindings, wide constant loads.
    V1,
}

/// Target host device capabilities (mirrors `kyty_shader_host_profile`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct HostProfile {
    pub maintenance8: bool,
    /// `VK_EXT_robustness2`: `robustBufferAccess` + `robustBufferAccess2` + `nullDescriptor` with
    /// `robustStorageBufferAccessSizeAlignment <= 4` (1, 2, or 4) and unformatted buffer ranges
    /// truncated to multiples of 4 bytes (`(size + adj) & !3`, null when `< 4`; see
    /// `psvi-record::bind::BindOptions::hw_buffer_bounds`). When `true`, raw 32-bit loads and
    /// stores on unformatted buffer slots omit explicit bounds branches and rely on hardware
    /// robustness (with 32-bit byte-offset wrap clamping where needed; reference
    /// `EmitStorageElementInBounds` `spirvEmitterMemoryHelpers.cpp:498-506`,
    /// `SpirvEmitter.h:44`). Default `false`: emit explicit bounds checks.
    pub robust_buffer_access: bool,
    pub relaxed_float: bool,
    pub ray_query: bool,
    pub compute_derivative_quads: bool,
    pub compute_derivative_linear: bool,
    pub lds_lane_sync: bool,
    pub image_heap_capacity: u32,
    pub layout: LayoutVersion,
    /// the device exposes R8 sRGB image views ( SpirvEmitter.h:46 )
    pub r8_srgb_views: bool,
    /// the device exposes R8G8 sRGB image views ( SpirvEmitter.h:47 )
    pub r8g8_srgb_views: bool,
    /// `VkPhysicalDeviceFloatControlsProperties::shaderDenormFlushToZeroFloat32`: the device can
    /// flush 32-bit denormals to zero natively, so the emitter declares the SPIR-V
    /// `DenormFlushToZero` execution mode instead of emitting the flush-to-zero emulation
    /// (the reference's `EmitterState::profile.relaxed_float` also skips the emulation,
    /// spirvEmitterAluHelpers.cpp:163-175). Default `false`: keep the emulation.
    pub denorm_flush_to_zero: bool,
    /// Reference `KYTY_RO_BUFFERS` (`ShaderIR.h:294-305`, `spirvEmitterModule.cpp:362-393`):
    /// storage-buffer descriptor slots that no access of the program writes or performs atomics on
    /// are read through a `NonWritable` variable on the same binding, exposing read-only semantics
    /// to the driver compiler without changing the pipeline layout. Default `false`.
    #[serde(default)]
    pub read_only_buffers: bool,
}

impl Default for HostProfile {
    fn default() -> Self {
        Self {
            maintenance8: true,
            robust_buffer_access: false,
            relaxed_float: false,
            ray_query: false,
            compute_derivative_quads: false,
            compute_derivative_linear: false,
            lds_lane_sync: true,
            image_heap_capacity: 262_144,
            layout: LayoutVersion::V0,
            r8_srgb_views: false,
            r8g8_srgb_views: false,
            denorm_flush_to_zero: false,
            read_only_buffers: false,
        }
    }
}
