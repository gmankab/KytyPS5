// GPL-2.0-only. Typed SSA intermediate representation and resource discovery model.
// Designed for psvi-shc to preserve uniform/varying split and enable wide constant loads.

use crate::types::{
    AccessFlags, BlockId, BufferId, DeviceAddressAccess, ImageId, IrType, SamplerId, Stage,
    Uniformity, ValueId,
};
use psvi_shc_decode::ImageDimension;
use serde::{Deserialize, Serialize};

/// A double-precision vector ALU operation (V_*_F64, V_CVT_*_F64). Operands are the u32 words of
/// the guest registers (low word first for every double operand), so no 64-bit value crosses
/// the IR: the emitter packs each pair into an `f64`, computes, and unpacks.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum F64Op {
    Add,
    Mul,
    Min,
    Max,
    Fma,
    Rcp,
    Fract,
    Trunc,
    Ceil,
    Floor,
    /// One signed 32-bit word to a double.
    FromI32,
    /// One unsigned 32-bit word to a double.
    FromU32,
    /// One f32 bit pattern to a double (flushing a denormal input, ConvertF64F32).
    FromF32,
    /// A double to its f32 bit pattern (saturating overflow, flushing a denormal result,
    /// ConvertF32F64); the only operation with a one-word result.
    ToF32,
}

/// A double-precision comparison (the FPOrd*/FPUnord*/FPIsNan 64 opcodes of the reference).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum F64Cmp {
    OrdEq,
    OrdNe,
    OrdLt,
    OrdLe,
    OrdGt,
    OrdGe,
    UnordEq,
    UnordNe,
    UnordLt,
    UnordLe,
    UnordGt,
    UnordGe,
    /// Neither operand is NaN.
    Ordered,
    /// Either operand is NaN.
    Unordered,
}

/// Atomic operation kind for buffer, image, and shared memory atomics.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AtomicOp {
    Swap,
    CmpSwap,
    Add,
    Sub,
    SMin,
    UMin,
    SMax,
    UMax,
    And,
    Or,
    Xor,
    FMin,
    FMax,
    /// (old & ~compare) | value as a compare-exchange loop (SharedAtomicMaskedOr32,
    /// spirvEmitterMemory.cpp:2382-2389): the mask rides the compare slot.
    MaskedOr,
    /// OpAtomicIIncrement (SharedAtomicInc32, spirvEmitterMemory.cpp:2376-2380): takes no value.
    Inc,
    /// OpAtomicIDecrement.
    Dec,
}

/// How a shader resource descriptor is obtained from guest user data / SRT.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ResourceSource {
    /// Inline descriptor in SGPR user-data registers `[reg .. reg + dwords]`.
    UserData { start_sgpr: u32, dwords: u32 },
    /// Descriptor loaded via a pointer chain rooted at a 64-bit SGPR user-data pair
    /// followed by byte offsets (SRT walk).
    SrtChain {
        base_user_sgpr: u32,
        offsets: Vec<u32>,
        dwords: u32,
    },
    /// Synthetic / fixed binding (e.g. GDS, flattened SRT, shader data).
    Fixed(u32),
    /// A literal descriptor of four constant dwords: a finite-descriptor leaf candidate or
    /// an inline sampler (ResourceTracking.cpp:4963-4974 interns leaf sources).
    Literal { dwords: [u32; 4] },
}

/// A descriptor as the translator found it: where the walker reads it from, and its identity
/// (the canonical values of its dwords). The reference identifies a resource by its descriptor
/// dwords' values under structural equivalence (ResourceTracking.cpp AddBuffer/AddImage compare
/// `source`, a descriptor source deduplicated with EquivalentValue, Program.cpp:97-136).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResourceRef {
    pub source: ResourceSource,
    /// canonical value ids of the descriptor dwords (empty: identify by `source`)
    pub identity: Vec<u32>,
}

impl From<ResourceSource> for ResourceRef {
    fn from(source: ResourceSource) -> Self {
        Self { source, identity: Vec::new() }
    }
}

/// Discovered buffer resource binding.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BufferResource {
    /// descriptor identity (see [`ResourceRef`])
    #[serde(default)]
    pub identity: Vec<u32>,
    pub id: BufferId,
    pub source: ResourceSource,
    pub access: AccessFlags,
    pub scalar_only: bool,
    pub formatted: bool,
    pub stride_bytes: u32,
}

/// Discovered image resource binding.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImageResource {
    /// descriptor identity (see [`ResourceRef`])
    #[serde(default)]
    pub identity: Vec<u32>,
    pub id: ImageId,
    pub source: ResourceSource,
    pub access: AccessFlags,
    pub dimension: ImageDimension,
    pub is_depth_compare: bool,
    pub is_cube: bool,
    pub binding_kind: u32,
    /// reference `ImageResourceClass::Storage` (else `Sampled`)
    pub storage: bool,
    /// reference `ImageMipMode::Dynamic`
    pub mip_dynamic: bool,
    pub r128: bool,
    /// Heap / descriptor-table selection (SHC7; README "Image heap: IR contract for the
    /// emitter"): set when this image is the ROOT of an indirect selection, else `None`.
    #[serde(default)]
    pub indirect: Option<IndirectImage>,
}

/// The reference `ImageResource`'s indirect-selection fields of a root image (ShaderIR.h:243-250,
/// filled per draw by ApplyResourceSpecialization, ResourceMaterialization.cpp:2361-2392). The
/// emitter lowers every operation on the root through the operation's key
/// ([`IrProgram::image_keys`]); see EmitImageAccess, spirvEmitterImage.cpp:671-760.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct IndirectImage {
    /// reference `heap`: a resident image heap (slot words, set 1) rather than a descriptor table
    pub heap: bool,
    /// reference `indirect_mapping_offset`: flattened-SRT word index of the mapping. Heap: word
    /// +0 = slot count (key clamp), +1 / +2 = low / high word of the slot table's device address
    /// (ResourceMaterialization.cpp:898-904, EmitImageHeapEntry spirvEmitterMemoryHelpers.cpp:63-81).
    /// Table: +0 = key count, then one word per key (or key/resource pairs with a search).
    pub indirect_mapping_offset: u32,
    /// reference `indirect_search_iterations` (tables only; 0 = direct key index)
    pub indirect_search_iterations: u32,
    /// reference `indirect_resources`: every image of the specialized list whose
    /// `indirect_root` is this root, in index order; `[0]` is the root itself. Heap: `[k + 1]`
    /// is the image of slot kind `k` (slot word = kind << 20 | element; one kind: the word is
    /// the element).
    pub indirect_resources: Vec<IndirectCandidate>,
}

/// One image of [`IndirectImage::indirect_resources`]: its index in the specialized image list
/// and the facts that pick its descriptor type (DescriptorBindingForImage, ShaderIR.h:652-700;
/// heap kinds: ImageHeapResource, ResourceMaterialization.cpp:2309-2323).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct IndirectCandidate {
    /// index in the specialized image list (`>=` the translated list for appended candidates)
    pub resource: u32,
    /// `Prospero::TextureNumericClass` as the specialization encodes it
    pub numeric_class: u32,
    /// `Decoder::ImageDimension` numbering
    pub dimension: u32,
    pub cube: bool,
    pub depth_compare: bool,
    /// reference `ImageResourceClass::Storage` (heap kinds are always sampled)
    pub storage: bool,
    pub mip_count: u32,
}

/// The reference `SamplerResource`'s indirect-selection fields of a root sampler
/// (ShaderIR.h:418-422; EmitIndirectResourceIndex, spirvEmitterMemoryHelpers.cpp:83-140).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct IndirectSampler {
    pub indirect_mapping_offset: u32,
    pub indirect_search_iterations: u32,
    /// sampler indices whose `indirect_root` is this root, in index order (`[0]` = the root)
    pub indirect_resources: Vec<u32>,
}

/// Image-heap constants of the reference (ShaderIR.h:564-572).
pub mod image_heap {
    /// descriptor set of the heap arrays (`ImageHeapSet`)
    pub const SET: u32 = 1;
    /// every per-kind heap array aliases this binding (spirvEmitterModule.cpp:255-262)
    pub const BINDING: u32 = 0;
    /// array length (`ImageHeapCapacity`; a device with lower limits gets the largest power of
    /// two it allows, `Spirv::Profile::image_heap_capacity`)
    pub const CAPACITY: u32 = 262_144;
    /// slot word = kind << KIND_SHIFT | element (`ImageHeapKindShift`)
    pub const KIND_SHIFT: u32 = 20;
}

/// Where an indirect operation's key comes from before it is materialized (SHC7): the dynamic
/// offset operand of the scalar read that loaded the descriptor's first dword (reference
/// `read.Arg(1)`) and that read's immediate byte offset (`MemoryInfo::offset`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct KeySource {
    pub dynamic: ValueId,
    pub immediate: u32,
    /// the read is a scalar BUFFER read (s_buffer_load through a V# table), else a scalar
    /// address read (s_load through an address table)
    pub buffer_table: bool,
}

/// Discovered sampler resource binding.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SamplerResource {
    /// descriptor identity (see [`ResourceRef`])
    #[serde(default)]
    pub identity: Vec<u32>,
    pub id: SamplerId,
    pub source: ResourceSource,
    pub is_depth_compare: bool,
    /// Descriptor-table selection (SHC7): set when this sampler is the root of one.
    #[serde(default)]
    pub indirect: Option<IndirectSampler>,
    /// Finite-descriptor leaves of a root sampler (TryMakeFiniteDescriptor,
    /// ResourceTracking.cpp:4869-5008): the ordered literal leaf descriptors, in discovery
    /// order. Set by `merge_equivalent_resources`; `compact_resources` expands every leaf
    /// into a sibling literal sampler entry (AddSampler :5879-5904).
    #[serde(default)]
    pub finite_leaves: Vec<[u32; 4]>,
    /// Literal descriptor of a sampler whose four dwords are constants after the
    /// border-clamp normalization (ResourceTracking.cpp:1457-1462): direct literal samplers
    /// and finite leaf candidates share it, as the reference dedups descriptor sources.
    #[serde(default)]
    pub literal: Option<[u32; 4]>,
}

/// All resources discovered during translation and analysis.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResourceTable {
    pub buffers: Vec<BufferResource>,
    pub images: Vec<ImageResource>,
    pub samplers: Vec<SamplerResource>,
    pub sampled_pairs: Vec<(ImageId, SamplerId)>,
    pub user_data_used: Vec<u32>,
    pub device_address_access: DeviceAddressAccess,
    pub uses_shared_memory: bool,
    pub shared_memory_bytes: u32,
    pub uses_gds: bool,
    pub uses_subgroup_ops: bool,
    pub uses_float64: bool,
    pub uses_int64_atomics: bool,
}

impl ResourceTable {
    pub fn get_or_insert_buffer(
        &mut self,
        r: impl Into<ResourceRef>,
        access: AccessFlags,
        scalar_only: bool,
        formatted: bool,
    ) -> BufferId {
        let ResourceRef { source, identity } = r.into();
        let same = |s: &ResourceSource, i: &Vec<u32>| if identity.is_empty() || i.is_empty() { *s == source } else { *i == identity };
        if let Some(existing) = self.buffers.iter_mut().find(|b| same(&b.source, &b.identity)) {
            existing.access = existing.access.merge(access);
            existing.scalar_only &= scalar_only;
            existing.formatted |= formatted;
            return existing.id;
        }
        let id = BufferId(self.buffers.len() as u32);
        self.buffers.push(BufferResource {
            identity,
            id,
            source,
            access,
            scalar_only,
            formatted,
            stride_bytes: 0,
        });
        id
    }

    /// Image resource by the reference's identity: one resource per (descriptor source,
    /// resource class, dimension, mip mode, depth compare, r128, atomic64)
    /// (ResourceTracking.cpp:5638-5676 AddImage). The class follows the access: stores and
    /// atomics are storage images, loads/samples/gathers/queries sampled ones
    /// (ValueOpcodes.cpp:231-262).
    #[allow(clippy::too_many_arguments)]
    pub fn get_or_insert_image(
        &mut self,
        r: impl Into<ResourceRef>,
        access: AccessFlags,
        dimension: ImageDimension,
        is_depth_compare: bool,
        is_cube: bool,
        mip_dynamic: bool,
        r128: bool,
    ) -> ImageId {
        let ResourceRef { source, identity } = r.into();
        let same = |s: &ResourceSource, i: &Vec<u32>| if identity.is_empty() || i.is_empty() { *s == source } else { *i == identity };
        let storage = access.written || access.atomic;
        if let Some(existing) = self.images.iter_mut().find(|img| {
            same(&img.source, &img.identity)
                && img.storage == storage
                && img.dimension == dimension
                && img.mip_dynamic == mip_dynamic
                && img.is_depth_compare == is_depth_compare
                && img.r128 == r128
        }) {
            existing.access = existing.access.merge(access);
            existing.is_cube |= is_cube;
            return existing.id;
        }
        let id = ImageId(self.images.len() as u32);
        let dim_offset = match dimension {
            ImageDimension::Dim1D => 0,
            ImageDimension::Dim1DArray => 1,
            ImageDimension::Dim2D => 2,
            ImageDimension::Dim2DArray => 3,
            ImageDimension::Dim2DMsaa => 4,
            ImageDimension::Dim2DMsaaArray => 5,
            ImageDimension::Dim3D => 6,
            ImageDimension::Unknown => 2,
        };
        let binding_kind = if storage {
            29 + dim_offset.min(6)
        } else if is_depth_compare {
            22 + dim_offset
        } else {
            1 + dim_offset
        };
        self.images.push(ImageResource {
            identity,
            id,
            source,
            access,
            dimension,
            is_depth_compare,
            is_cube,
            binding_kind,
            storage,
            mip_dynamic,
            r128,
            indirect: None,
        });
        id
    }

    pub fn get_or_insert_sampler(
        &mut self,
        r: impl Into<ResourceRef>,
        is_depth_compare: bool,
    ) -> SamplerId {
        let ResourceRef { source, identity } = r.into();
        let same = |s: &ResourceSource, i: &Vec<u32>| if identity.is_empty() || i.is_empty() { *s == source } else { *i == identity };
        if let Some(existing) = self.samplers.iter_mut().find(|s| same(&s.source, &s.identity)) {
            existing.is_depth_compare |= is_depth_compare;
            return existing.id;
        }
        let id = SamplerId(self.samplers.len() as u32);
        self.samplers.push(SamplerResource {
            identity,
            id,
            source,
            is_depth_compare,
            indirect: None,
            finite_leaves: Vec::new(),
            literal: None,
        });
        id
    }

    pub fn record_user_data(&mut self, sgpr: u32) {
        if !self.user_data_used.contains(&sgpr) {
            self.user_data_used.push(sgpr);
            self.user_data_used.sort_unstable();
        }
    }
}

/// SSA IR operation.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum IrOp {
    // Constants
    ConstU32(u32),
    ConstU64(u64),
    ConstF32(u32), // IEEE-754 bits
    ConstBool(bool),

    // Stage inputs & built-ins
    GetUserData(u32),
    GetLocalInvocationId(u8),    // 0=x, 1=y, 2=z
    GetWorkgroupId(u8),          // 0=x, 1=y, 2=z
    GetGlobalInvocationId(u8),   // 0=x, 1=y, 2=z
    GetSubgroupLocalInvocationId,
    GetVertexId,
    GetInstanceId,
    GetFragCoord(u8),
    LoadInputAttr { location: u32, component: u8 },

    // Integer & bitwise ALU
    IAdd(ValueId, ValueId),
    ISub(ValueId, ValueId),
    IMul(ValueId, ValueId),
    IMulHiU32(ValueId, ValueId),
    IMulHiI32(ValueId, ValueId),
    UMin(ValueId, ValueId),
    UMax(ValueId, ValueId),
    SMin(ValueId, ValueId),
    SMax(ValueId, ValueId),
    BitAnd(ValueId, ValueId),
    BitOr(ValueId, ValueId),
    BitXor(ValueId, ValueId),
    BitNot(ValueId),
    Shl(ValueId, ValueId),
    LShr(ValueId, ValueId),
    AShr(ValueId, ValueId),
    BitFieldExtractU { base: ValueId, offset: ValueId, count: ValueId },
    BitFieldExtractS { base: ValueId, offset: ValueId, count: ValueId },
    BitFieldInsert { base: ValueId, insert: ValueId, offset: ValueId, count: ValueId },
    BitReverse(ValueId),
    BitCount(ValueId),
    FindILsb(ValueId),
    FindUMsb(ValueId),

    // Floating-point ALU
    FAdd(ValueId, ValueId),
    FSub(ValueId, ValueId),
    FMul(ValueId, ValueId),
    FFma(ValueId, ValueId, ValueId),
    /// `a * b + c` with two roundings (no fusion), the reference's `FPMad32`
    /// (spirvEmitterAlu.cpp:207-220: OpFMul and OpFAdd, both NoContraction).
    FMad(ValueId, ValueId, ValueId),
    FMin(ValueId, ValueId),
    FMax(ValueId, ValueId),
    FAbs(ValueId),
    FNeg(ValueId),
    FClamp(ValueId),
    FRcp(ValueId),
    FSqrt(ValueId),
    FRsq(ValueId),
    FExp2(ValueId),
    FLog2(ValueId),
    FSin(ValueId),
    FCos(ValueId),
    FFloor(ValueId),
    FCeil(ValueId),
    FTrunc(ValueId),
    FRoundEven(ValueId),
    FFract(ValueId),

    // Conversions & bitcasts
    F32ToI32(ValueId),
    F32ToU32(ValueId),
    I32ToF32(ValueId),
    U32ToF32(ValueId),
    F32ToF16(ValueId),
    F16ToF32(ValueId),
    PackHalf2x16(ValueId, ValueId),
    UnpackHalf2x16Lo(ValueId),
    UnpackHalf2x16Hi(ValueId),
    BitcastU32ToF32(ValueId),
    BitcastF32ToU32(ValueId),

    // Comparisons & logic
    Select { cond: ValueId, if_true: ValueId, if_false: ValueId },
    CmpEq(ValueId, ValueId),
    CmpNe(ValueId, ValueId),
    CmpLtS(ValueId, ValueId),
    CmpLeS(ValueId, ValueId),
    CmpGtS(ValueId, ValueId),
    CmpGeS(ValueId, ValueId),
    CmpLtU(ValueId, ValueId),
    CmpLeU(ValueId, ValueId),
    CmpGtU(ValueId, ValueId),
    CmpGeU(ValueId, ValueId),
    FCmpEq(ValueId, ValueId),
    FCmpNe(ValueId, ValueId),
    FCmpLt(ValueId, ValueId),
    FCmpLe(ValueId, ValueId),
    FCmpGt(ValueId, ValueId),
    FCmpGe(ValueId, ValueId),
    FCmpOrd(ValueId, ValueId),
    FCmpUno(ValueId, ValueId),
    BoolNot(ValueId),
    BoolAnd(ValueId, ValueId),
    BoolOr(ValueId, ValueId),
    BoolXor(ValueId, ValueId),

    // Subgroup / wave operations
    SubgroupBallot(ValueId),
    SubgroupReadFirstLane(ValueId),
    SubgroupShuffle(ValueId, ValueId),

    // Composite extract (used after wide/coalesced loads & image ops)
    ExtractElement { composite: ValueId, index: u8 },

    // Buffer memory (supports wide coalesced loads of 1, 2, or 4 dwords!)
    BufferLoad {
        buffer: BufferId,
        dword_offset: ValueId,
        count: u8,
        /// True when bounds checks can be elided or handled by hardware robustness.
        unchecked_bounds: bool,
    },
    BufferStore {
        buffer: BufferId,
        dword_offset: ValueId,
        values: Vec<ValueId>,
    },
    /// A double-precision operation over word pairs ([`F64Op`]); `args` holds the u32 words
    /// (low, high per double operand; one word for FromI32/FromU32/FromF32). The result is a
    /// `Vec2U32` (low, high) except [`F64Op::ToF32`], a `U32` bit pattern.
    F64Alu { op: F64Op, args: Vec<ValueId> },
    /// A double-precision comparison of two (low, high) pairs; result `Bool`.
    F64Compare { pred: F64Cmp, a: [ValueId; 2], b: [ValueId; 2] },
    /// The device realtime clock as `Vec2U32` (low, high) — one op reads both words
    /// (ReadRealtimeClock, spirvEmitterFlow.cpp:1059-1075); S_MEMREALTIME (Memory.cpp:972-973).
    RealtimeClock,
    // a raw byte/short buffer store (BUFFER_STORE_BYTE/SHORT and their D16_HI forms): the
    // value is already narrowed to `bits`; neighboring lanes share the host dword, so the
    // emitter merges with a compare-exchange loop (StoreSubwordInBounds,
    // spirvEmitterMemory.cpp:658-692)
    BufferStoreSubword {
        buffer: BufferId,
        byte_address: ValueId,
        value: ValueId,
        bits: u8,
    },
    BufferAtomic {
        buffer: BufferId,
        dword_offset: ValueId,
        op: AtomicOp,
        value: ValueId,
        compare: Option<ValueId>,
    },
    // a 64-bit buffer atomic (BUFFER_ATOMIC_*_X2): byte-granular address, the value is a VGPR
    // pair, the old qword comes back as a Vec2U32 (low dword first)
    // (BufferAtomicIAdd64/UMin64/And64, Memory.cpp:484-509)
    BufferAtomic64 {
        buffer: BufferId,
        byte_offset: ValueId,
        op: AtomicOp,
        value_lo: ValueId,
        value_hi: ValueId,
    },

    // Raw 64-bit device-address access (v0: page-table helper; v1: direct PhysicalStorageBuffer)
    DeviceAddrLoad {
        addr_lo: ValueId,
        addr_hi: ValueId,
        byte_offset: i32,
        count: u8,
    },
    DeviceAddrStore {
        addr_lo: ValueId,
        addr_hi: ValueId,
        byte_offset: i32,
        values: Vec<ValueId>,
    },
    // a sub-dword flat/device-address load (FLAT_LOAD_UBYTE/SBYTE/USHORT/SSHORT and the SHORT_D16
    // forms): one byte or short at byte granularity, zero- or sign-widened to 32 bits
    // (LoadAddressU8/U16 + WidenSubdword, Memory.cpp:1153-1181)
    DeviceAddrLoadSubword {
        addr_lo: ValueId,
        addr_hi: ValueId,
        byte_offset: i32,
        bits: u8,
        sign_extend: bool,
    },
    // a sub-dword flat/device-address store (FLAT_STORE_BYTE/SHORT): the value is already
    // narrowed to `bits` (StoreAddressU8/U16 + NarrowSubdword, Memory.cpp:1183-1216)
    DeviceAddrStoreSubword {
        addr_lo: ValueId,
        addr_hi: ValueId,
        byte_offset: i32,
        bits: u8,
        value: ValueId,
    },

    // Shared memory (LDS)
    SharedLoad { byte_offset: ValueId },
    SharedStore { byte_offset: ValueId, value: ValueId },
    SharedAtomic { byte_offset: ValueId, op: AtomicOp, value: ValueId, compare: Option<ValueId> },
    /// 64-bit LDS compare-and-swap (ds_cmpst_rtn_b64, SharedAtomicCmpSwap64,
    /// Memory.cpp:1102): the qword at byte_offset is compared against
    /// (compare_lo, compare_hi); on a match (value_lo, value_hi) is stored. The
    /// result is the old pair as a Vec2U32 (index 0 = low dword).
    SharedAtomic64 {
        byte_offset: ValueId,
        op: AtomicOp,
        value_lo: ValueId,
        value_hi: ValueId,
        compare_lo: ValueId,
        compare_hi: ValueId,
    },
    /// `workgroup: true`: S_BARRIER. SHCWAVE: `{ workgroup: false, memory: true }` = store
    /// completion (S_WAITCNT_VSCNT null, 0), `{ workgroup: false, memory: false }` = vector data
    /// cache invalidate (BUFFER_GL0_INV / BUFFER_GL1_INV).
    Barrier { workgroup: bool, memory: bool },

    // Image operations
    ImageLoad { image: ImageId, coords: Vec<ValueId>, lod: Option<ValueId> },
    ImageStore { image: ImageId, coords: Vec<ValueId>, lod: Option<ValueId>, values: Vec<ValueId> },
    ImageAtomic {
        image: ImageId,
        coords: Vec<ValueId>,
        op: AtomicOp,
        value: ValueId,
        compare: Option<ValueId>,
    },
    ImageSample {
        image: ImageId,
        sampler: SamplerId,
        coords: Vec<ValueId>,
        lod: Option<ValueId>,
        bias: Option<ValueId>,
        dref: Option<ValueId>,
        /// SHCBIND: packed texel offsets (six bits per axis) and derivatives (d/dx then d/dy)
        #[serde(default)]
        offset: Option<ValueId>,
        #[serde(default)]
        grad: Vec<ValueId>,
        /// the `_cl` clamp operand: a lower bound for the computed LOD
        /// (spirvEmitterImage.cpp:1264-1269)
        #[serde(default)]
        clamp: Option<ValueId>,
    },
    ImageQuerySize { image: ImageId, lod: ValueId },
    ImageGather4 {
        image: ImageId,
        sampler: SamplerId,
        coords: Vec<ValueId>,
        component: u8,
        dref: Option<ValueId>,
        /// SHCBIND: packed texel offsets and the explicit LOD (gather4_l / _lz)
        #[serde(default)]
        offset: Option<ValueId>,
        #[serde(default)]
        lod: Option<ValueId>,
        /// horizontal gather: four constant x offsets (-1..2, 0) replace the texel offset,
        /// and a 1D image's rows are not remapped (spirvEmitterImage.cpp:1209-1240)
        #[serde(default)]
        horizontal: bool,
    },
    ImageQueryLod {
        image: ImageId,
        sampler: SamplerId,
        coords: Vec<ValueId>,
    },
    /// Packs a D16 image load/sample/gather result (wide lanes) into the dense 16-bit lane
    /// layout the destination VGPRs carry: two lanes per dword, integer textures mask/or,
    /// the rest PackHalf2x16 of the f32 values, missing lanes zero (ResultVector,
    /// spirvEmitterImage.cpp:228-282). `dmask` selects the texture channels in dense order.
    PackImageD16 {
        source: ValueId,
        image: ImageId,
        dmask: u8,
        component_count: u8,
    },
    /// Widens one 16-bit lane (`lane` 0 = low, 1 = high) of a packed D16 image-store texel
    /// dword: integer textures keep the raw bits, the rest convert f16 to f32
    /// (StoreTexel, spirvEmitterImage.cpp:606-679).
    UnpackImageD16 {
        source: ValueId,
        image: ImageId,
        lane: u8,
    },
    // Ray-tracing BVH traversal (runs as ordinary shader code, ARCHITECTURE §10
    /// IMAGE_BVH_INTERSECT_RAY / IMAGE_BVH64_INTERSECT_RAY (ops 0xe6 / 0xe7, `BvhIntersect`,
    /// Memory.cpp:948-955): the T# dwords (ConstructU32x4(src1, 4)), the node pointer (one or
    /// two address dwords; `node_ptr_hi` is the constant 0 for op 0xe6, as UConvert zero-extends,
    /// spirvEmitterBvh.cpp:369-370), the ray, and the EXEC of the instruction. The node pointer is
    /// a node index relative to the T# base (spirvEmitterBvh.cpp:276-292), not an address. Lanes
    /// outside `exec` return zero (EmitBvhIntersect :374-380).
    BvhIntersectRay {
        descriptor: [ValueId; 4],
        node_ptr_lo: ValueId,
        node_ptr_hi: ValueId,
        ray_extent: ValueId,
        ray_origin: [ValueId; 3],
        ray_dir: [ValueId; 3],
        ray_inv_dir: [ValueId; 3],
        exec: ValueId,
    },
    /// IMAGE_BVH8_INTERSECT_RAY (op 0xe5, `Bvh8Intersect`, Memory.cpp:918-938): the T# dwords,
    /// and the 11 ray address dwords (MakeImageAddress, Memory.cpp:277-299; 10 NSA addresses,
    /// :285-286): 64-bit BVH base, extent, instance mask, origin, direction, node. Its result
    /// (`IrType::Bvh8Result`, read with `Bvh8Extract`) has 17 dwords: 0-9 the destination
    /// dwords, 10-15 the (instance-transformed) origin and direction, 16 nonzero for an
    /// instance node (TypeBvh8Result, spirvEmitterTrinityBvh.cpp:5-11). Lanes outside `exec`
    /// return the null result (EmitBvh8Intersect :488-505).
    Bvh8IntersectRay {
        descriptor: [ValueId; 4],
        base: [ValueId; 2],
        extent: ValueId,
        mask: ValueId,
        origin: [ValueId; 3],
        dir: [ValueId; 3],
        node: ValueId,
        exec: ValueId,
    },
    /// Dword `index` (0..=16) of a `Bvh8IntersectRay` result (EmitBvh8Extract,
    /// spirvEmitterTrinityBvh.cpp:475-486).
    Bvh8Extract {
        result: ValueId,
        index: u8,
    },
    DsBvhStackPushPop {
        addr: ValueId,
        data0: ValueId,
        data1: ValueId,
        offset: u32,
    },

    // SSA control-flow merge
    Phi {
        incoming: Vec<(BlockId, ValueId)>,
    },

    // Graphics exports
    ExportPosition([ValueId; 4]),
    ExportParam { location: u32, values: [ValueId; 4] },
    ExportColor {
        target: u32,
        values: [ValueId; 4],
        /// Guest EXP enable mask and compression flag (EXP encoding, decode/export.rs:27-28);
        /// used by the packed-UNorm render-target gate (spirvEmitterFlow.cpp:627-630).
        #[serde(default)]
        en: u32,
        #[serde(default)]
        compr: bool,
    },
    ExportDepth(ValueId),
    Discard,

    /// The next instruction (a memory store or atomic) runs only in lanes where the condition
    /// holds (reference: memory ops take EXEC as an operand, Memory.cpp:409-954); the emitter
    /// wraps it in a structured selection. Always followed by exactly one instruction and
    /// [`IrOp::PredEnd`].
    PredBegin(ValueId),
    /// The dwords of a descriptor a memory operation uses (the reference passes them to the
    /// operation's resource handle, so their computation, e.g. a scalar read of a descriptor
    /// table, stays live and its buffer is a resource; ResourceTracking.cpp Collect :5760).
    /// Emits nothing.
    DescriptorUse(Vec<ValueId>),
    /// Closes a [`IrOp::PredBegin`]; the predicated instruction's result (if any) is zero in
    /// lanes where the condition was false.
    PredEnd,
    /// Word `slot` of the flattened SRT: a scalar read the walker performs per draw and the module
    /// reads from the flattened-SRT binding (reference `ReadConst`, ResourceTracking.cpp:1660-1662,
    /// emitted by EmitReadConst, spirvEmitterMemory.cpp:2190-2200). The slot's address is
    /// `IrProgram::srt_slots[slot]`.
    SrtRead { slot: u32 },
    /// The byte stride of a buffer for index addressing (`idxen`): the specialization's static
    /// stride, or the run-time stride from shader data (spirvEmitterMemory.cpp:118-133).
    BufferStride { buffer: BufferId },
    /// The byte address of a buffer access within its buffer, from the address decomposition
    /// (`index` the `idxen` VGPR, `offset` the `offen` VGPR plus the instruction immediate,
    /// `soffset` the SGPR): `index * stride + offset` with the swizzled and ADD_TID addressing
    /// of the buffer's packed stride, the soffset added outside the swizzle (reference
    /// CalculateBufferAddress / BufferByteAddress, spirvEmitterMemory.cpp:72-133).
    BufferAddress {
        buffer: BufferId,
        index: Option<ValueId>,
        offset: ValueId,
        soffset: Option<ValueId>,
    },
    /// The dispatch's thread extent on one axis, from shader data (reference
    /// GetDispatchThreadExtent, Translate.cpp:1158-1166, spirvEmitterFlow.cpp:782-788).
    GetDispatchThreadExtent(u8),
    /// A formatted buffer load (BUFFER_LOAD_FORMAT_*, TBUFFER_LOAD_FORMAT_*) at a guest byte
    /// address: the format's components decoded and swizzled into `components` dwords (one U32,
    /// else a Vec4U32). `typed_format` is the instruction's `(nfmt << 4) | dfmt` for TBUFFER
    /// (DecodeTBufferFormat), 0 for the descriptor's format (reference LoadBuffer /
    /// LoadFormattedPrepared, spirvEmitterMemory.cpp:974-1033, 1496-1520). `data_bits` is the
    /// guest data width (32, or 16 for the *_FORMAT_D16_* forms whose VGPRs pack two 16-bit
    /// components per dword) and `component_count` the instruction's 16-bit component count
    /// (MemoryInfo.component_count, Memory.cpp:72-73).
    BufferLoadFormat { buffer: BufferId, byte_address: ValueId, components: u8, typed_format: u32, data_bits: u8, component_count: u8 },
    /// A formatted buffer store (StoreFormattedPrepared, spirvEmitterMemory.cpp:1034-1117);
    /// `data_bits`/`component_count` as on [`IrOp::BufferLoadFormat`].
    BufferStoreFormat { buffer: BufferId, byte_address: ValueId, values: Vec<ValueId>, typed_format: u32, data_bits: u8, component_count: u8 },
    // ---- mesh/primitive stage (SHCMESH; see `crate::mesh`) ----
    /// Draw parameter dword `n` of a mesh draw: push dwords 0..4 = vertices, base vertex, index
    /// size, index address lo/hi (reference `MeshDrawParameter`, spirvEmitterFlow.cpp:748-766).
    MeshDrawParameter(u32),
    /// One per-invocation mesh output slot written with four raw dwords (`crate::mesh::slot`:
    /// position, parameter, clip/cull distance, primitive, allocation). The emitter keeps one
    /// private copy per invocation; the module epilogue writes invocation i's copy to vertex /
    /// primitive i (reference mesh_data_variable, spirvEmitterMesh.cpp:80-88, :152-252).
    MeshExport { slot: u32, values: [ValueId; 4] },
    // ---- inline ray query (SPV_KHR_ray_query; spirvEmitterRayQuery.cpp:39-159) ----
    /// Whether ray-query context `query_index` in shader data is non-null and valid
    /// (EmitRayQueryValid, spirvEmitterRayQuery.cpp:39-47). Result: `IrType::Bool`.
    RayQueryValid { query_index: u32 },
    /// Initializes the per-lane-half `OpTypeRayQueryKHR` variable for `query_index`
    /// (EmitRayQueryInitialize, spirvEmitterRayQuery.cpp:59-91). Result: `IrType::Void`.
    RayQueryInitialize {
        query_index: u32,
        ray_origin: [ValueId; 3],
        ray_dir: [ValueId; 3],
        ray_t_max: ValueId,
        cull_mask: ValueId,
        active: ValueId,
    },
    /// Advances the ray query and masks the result with `active`
    /// (EmitRayQueryProceed, spirvEmitterRayQuery.cpp:95-101). Result: `IrType::Bool`.
    RayQueryProceed { query_index: u32, active: ValueId },
    /// Reads candidate intersection `(t_bits, bary_u_bits, bary_v_bits, sbt_offset + prim_idx)`
    /// (EmitRayQueryCandidate, spirvEmitterRayQuery.cpp:104-130). Result: `IrType::Vec4U32`.
    RayQueryCandidate { active: ValueId },
    /// Reads candidate guest instance record address `instances_base + (custom_index << 7)`
    /// (EmitRayQueryCandidateInstance, spirvEmitterRayQuery.cpp:133-143). Result: `IrType::U64`.
    RayQueryCandidateInstance { query_index: u32, active: ValueId },
    /// Reads candidate intersection front-face flag
    /// (EmitRayQueryCandidateFrontFace, spirvEmitterRayQuery.cpp:145-152). Result: `IrType::Bool`.
    RayQueryCandidateFrontFace { active: ValueId },
    /// Confirms the candidate intersection when `active` is true
    /// (EmitRayQueryConfirm, spirvEmitterRayQuery.cpp:154-159). Result: `IrType::Void`.
    RayQueryConfirm { active: ValueId },
}

/// A walker-computable 32-bit value: how a flattened-SRT slot's address is formed from user data,
/// constants and earlier slots (reference: values `ValidateRuntimeValue` accepts, SrtWalker.cpp:290-460).
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SrtExpr {
    Const(u32),
    /// user-data register (absolute SGPR index)
    UserData(u32),
    /// an earlier flattened-SRT slot
    Slot(u32),
    Add(Box<SrtExpr>, Box<SrtExpr>),
    Sub(Box<SrtExpr>, Box<SrtExpr>),
    Mul(Box<SrtExpr>, Box<SrtExpr>),
    And(Box<SrtExpr>, Box<SrtExpr>),
    Or(Box<SrtExpr>, Box<SrtExpr>),
    Xor(Box<SrtExpr>, Box<SrtExpr>),
    Shl(Box<SrtExpr>, Box<SrtExpr>),
    LShr(Box<SrtExpr>, Box<SrtExpr>),
}

impl SrtExpr {
    /// Evaluates with user data (absolute register -> value) and earlier slot values.
    pub fn eval(&self, user: &dyn Fn(u32) -> u32, slots: &[u32]) -> Option<u32> {
        let b = |x: &SrtExpr| x.eval(user, slots);
        Some(match self {
            Self::Const(c) => *c,
            Self::UserData(r) => user(*r),
            Self::Slot(s) => *slots.get(*s as usize)?,
            Self::Add(x, y) => b(x)?.wrapping_add(b(y)?),
            Self::Sub(x, y) => b(x)?.wrapping_sub(b(y)?),
            Self::Mul(x, y) => b(x)?.wrapping_mul(b(y)?),
            Self::And(x, y) => b(x)? & b(y)?,
            Self::Or(x, y) => b(x)? | b(y)?,
            Self::Xor(x, y) => b(x)? ^ b(y)?,
            Self::Shl(x, y) => b(x)?.wrapping_shl(b(y)? & 31),
            Self::LShr(x, y) => b(x)?.wrapping_shr(b(y)? & 31),
        })
    }
}

/// One flattened-SRT word: the dword at `(hi << 32 | lo) + byte_offset` (a scalar address
/// read), or, with `buffer`, a scalar buffer read through the V# whose dwords 0/1 are `lo`/`hi`.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SrtSlot {
    pub lo: SrtExpr,
    pub hi: SrtExpr,
    pub byte_offset: u32,
    /// A planned scalar buffer read (reference `ReadConstBuffer`, SHC6).
    #[serde(default)]
    pub buffer: Option<SrtBufferRead>,
}

/// The rest of a planned scalar buffer read: the V#'s dwords 2 (record count) and 3. Only reads
/// with a constant offset are planned (CollectScalarRead, ResourceTracking.cpp:1506-1508), so the
/// SGPR offset is folded into `SrtSlot::byte_offset`.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SrtBufferRead {
    pub num_records: SrtExpr,
    pub dword3: SrtExpr,
}

impl SrtSlot {
    /// The guest address the walker reads for this slot: `None` when not evaluable,
    /// `Some(None)` when the walker reads zero (a buffer read past the V#'s range). Address reads
    /// use 48-bit addresses. Buffer reads follow the walker (SrtWalker.cpp EmitRead :1238-1307):
    /// base = dword0 | dword1[15:0] << 32, offset = (soffset & ~3) + (immediate & ~3), size =
    /// records * stride (stride = dword1[29:16], records alone when 0), zero when offset + 4 >
    /// size.
    pub fn address(&self, user: &dyn Fn(u32) -> u32, slots: &[u32]) -> Option<Option<u64>> {
        let lo = self.lo.eval(user, slots)?;
        let hi = self.hi.eval(user, slots)?;
        let base = (u64::from(hi & 0xffff) << 32) | u64::from(lo);
        let Some(b) = &self.buffer else {
            return Some(Some(base.wrapping_add(u64::from(self.byte_offset))));
        };
        let records = u64::from(b.num_records.eval(user, slots)?);
        let offset = i64::from(self.byte_offset as i32) & !3;
        let stride = u64::from((hi >> 16) & 0x3fff);
        let size = if stride != 0 { records * stride } else { records };
        if offset.wrapping_add(4) as u64 > size || offset < 0 {
            return Some(None);
        }
        Some(Some(base.wrapping_add(offset as u64)))
    }
}

impl IrOp {
    /// True if the op has observable side effects and must not be eliminated by DCE.
    pub const fn has_side_effects(&self) -> bool {
        matches!(
            self,
            Self::BufferStore { .. }
                | Self::BufferStoreSubword { .. }
                | Self::BufferStoreFormat { .. }
                | Self::BufferAtomic { .. }
                | Self::DeviceAddrStore { .. }
                | Self::DeviceAddrStoreSubword { .. }
                | Self::SharedStore { .. }
                | Self::SharedAtomic { .. }
                | Self::SharedAtomic64 { .. }
                | Self::DsBvhStackPushPop { .. }
                | Self::Barrier { .. }
                | Self::ImageStore { .. }
                | Self::ImageAtomic { .. }
                | Self::ExportPosition(_)
                | Self::ExportParam { .. }
                | Self::ExportColor { .. }
                | Self::ExportDepth(_)
                | Self::Discard
                | Self::PredBegin(_)
                | Self::PredEnd
                | Self::DescriptorUse(_)
                | Self::MeshExport { .. } // mesh stage (SHCMESH)
                | Self::RayQueryInitialize { .. }
                | Self::RayQueryProceed { .. }
                | Self::RayQueryConfirm { .. }
        )
    }

    /// Visits every [`ValueId`] operand referenced by this op.
    pub fn for_each_operand(&self, mut f: impl FnMut(ValueId)) {
        match self {
            Self::ConstU32(_)
            | Self::ConstU64(_)
            | Self::RealtimeClock
            | Self::ConstF32(_)
            | Self::ConstBool(_)
            | Self::GetUserData(_)
            | Self::GetLocalInvocationId(_)
            | Self::GetWorkgroupId(_)
            | Self::GetGlobalInvocationId(_)
            | Self::GetSubgroupLocalInvocationId
            | Self::GetVertexId
            | Self::GetInstanceId
            | Self::GetFragCoord(_)
            | Self::LoadInputAttr { .. }
            | Self::Barrier { .. }
            | Self::PredEnd
            | Self::SrtRead { .. }
            | Self::BufferStride { .. }
            | Self::GetDispatchThreadExtent(_)
            | Self::MeshDrawParameter(_) // mesh stage (SHCMESH)
            | Self::Discard => {}
            Self::BufferAddress { index, offset, soffset, .. } => {
                index.iter().chain(soffset.iter()).copied().for_each(&mut f);
                f(*offset);
            }
            Self::PredBegin(a) => f(*a),
            Self::DescriptorUse(v) => v.iter().copied().for_each(&mut f),
            Self::BitNot(a)
            | Self::BitReverse(a)
            | Self::BitCount(a)
            | Self::FindILsb(a)
            | Self::FindUMsb(a)
            | Self::FAbs(a)
            | Self::FNeg(a)
            | Self::FClamp(a)
            | Self::FRcp(a)
            | Self::FSqrt(a)
            | Self::FRsq(a)
            | Self::FExp2(a)
            | Self::FLog2(a)
            | Self::FSin(a)
            | Self::FCos(a)
            | Self::FFloor(a)
            | Self::FCeil(a)
            | Self::FTrunc(a)
            | Self::FRoundEven(a)
            | Self::FFract(a)
            | Self::F32ToI32(a)
            | Self::F32ToU32(a)
            | Self::I32ToF32(a)
            | Self::U32ToF32(a)
            | Self::F32ToF16(a)
            | Self::F16ToF32(a)
            | Self::UnpackHalf2x16Lo(a)
            | Self::UnpackHalf2x16Hi(a)
            | Self::BitcastU32ToF32(a)
            | Self::BitcastF32ToU32(a)
            | Self::BoolNot(a)
            | Self::SubgroupBallot(a)
            | Self::SubgroupReadFirstLane(a)
            | Self::ExtractElement { composite: a, .. }
            | Self::BufferLoad { dword_offset: a, .. }
            | Self::BufferLoadFormat { byte_address: a, .. }
            | Self::SharedLoad { byte_offset: a }
            | Self::ImageQuerySize { lod: a, .. }
            | Self::ExportDepth(a) => f(*a),
            Self::IAdd(a, b)
            | Self::ISub(a, b)
            | Self::IMul(a, b)
            | Self::IMulHiU32(a, b)
            | Self::IMulHiI32(a, b)
            | Self::UMin(a, b)
            | Self::UMax(a, b)
            | Self::SMin(a, b)
            | Self::SMax(a, b)
            | Self::BitAnd(a, b)
            | Self::BitOr(a, b)
            | Self::BitXor(a, b)
            | Self::Shl(a, b)
            | Self::LShr(a, b)
            | Self::AShr(a, b)
            | Self::FAdd(a, b)
            | Self::FSub(a, b)
            | Self::FMul(a, b)
            | Self::FMin(a, b)
            | Self::FMax(a, b)
            | Self::PackHalf2x16(a, b)
            | Self::CmpEq(a, b)
            | Self::CmpNe(a, b)
            | Self::CmpLtS(a, b)
            | Self::CmpLeS(a, b)
            | Self::CmpGtS(a, b)
            | Self::CmpGeS(a, b)
            | Self::CmpLtU(a, b)
            | Self::CmpLeU(a, b)
            | Self::CmpGtU(a, b)
            | Self::CmpGeU(a, b)
            | Self::FCmpEq(a, b)
            | Self::FCmpNe(a, b)
            | Self::FCmpLt(a, b)
            | Self::FCmpLe(a, b)
            | Self::FCmpGt(a, b)
            | Self::FCmpGe(a, b)
            | Self::FCmpOrd(a, b)
            | Self::FCmpUno(a, b)
            | Self::BoolAnd(a, b)
            | Self::BoolOr(a, b)
            | Self::BoolXor(a, b)
            | Self::SubgroupShuffle(a, b)
            | Self::DeviceAddrLoad { addr_lo: a, addr_hi: b, .. }
            | Self::SharedStore { byte_offset: a, value: b } => {
                f(*a);
                f(*b);
            }
            Self::FFma(a, b, c)
            | Self::FMad(a, b, c)
            | Self::Select { cond: a, if_true: b, if_false: c }
            | Self::BitFieldExtractU { base: a, offset: b, count: c }
            | Self::BitFieldExtractS { base: a, offset: b, count: c } => {
                f(*a);
                f(*b);
                f(*c);
            }
            Self::BitFieldInsert { base, insert, offset, count } => {
                f(*base);
                f(*insert);
                f(*offset);
                f(*count);
            }
            Self::BufferStore { dword_offset, values, .. } => {
                f(*dword_offset);
                for &v in values {
                    f(v);
                }
            }
            Self::F64Alu { args, .. } => {
                for &v in args {
                    f(v);
                }
            }
            Self::F64Compare { a, b, .. } => {
                f(a[0]);
                f(a[1]);
                f(b[0]);
                f(b[1]);
            }
            Self::BufferStoreSubword { byte_address, value, .. } => {
                f(*byte_address);
                f(*value);
            }
            Self::BufferStoreFormat { byte_address, values, .. } => {
                f(*byte_address);
                for &v in values {
                    f(v);
                }
            }
            Self::BufferAtomic { dword_offset, value, compare, .. } => {
                f(*dword_offset);
                f(*value);
                if let Some(c) = *compare {
                    f(c);
                }
            }
            Self::BufferAtomic64 { byte_offset, value_lo, value_hi, .. } => {
                f(*byte_offset);
                f(*value_lo);
                f(*value_hi);
            }
            Self::DeviceAddrLoadSubword { addr_lo, addr_hi, .. } => {
                f(*addr_lo);
                f(*addr_hi);
            }
            Self::DeviceAddrStoreSubword { addr_lo, addr_hi, value, .. } => {
                f(*addr_lo);
                f(*addr_hi);
                f(*value);
            }
            Self::DeviceAddrStore { addr_lo, addr_hi, values, .. } => {
                f(*addr_lo);
                f(*addr_hi);
                for &v in values {
                    f(v);
                }
            }
            Self::SharedAtomic { byte_offset, value, compare, .. } => {
                f(*byte_offset);
                f(*value);
                if let Some(c) = *compare {
                    f(c);
                }
            }
            Self::SharedAtomic64 {
                byte_offset,
                op: _,
                value_lo,
                value_hi,
                compare_lo,
                compare_hi,
            } => {
                f(*byte_offset);
                f(*value_lo);
                f(*value_hi);
                f(*compare_lo);
                f(*compare_hi);
            }
            Self::ImageLoad { coords, lod, .. } => {
                for &c in coords {
                    f(c);
                }
                if let Some(l) = *lod {
                    f(l);
                }
            }
            Self::ImageStore { coords, lod, values, .. } => {
                for &c in coords {
                    f(c);
                }
                if let Some(l) = *lod {
                    f(l);
                }
                for &v in values {
                    f(v);
                }
            }
            Self::ImageAtomic {
                coords,
                value,
                compare,
                ..
            } => {
                for &c in coords {
                    f(c);
                }
                f(*value);
                if let Some(cmp) = *compare {
                    f(cmp);
                }
            }
            Self::ImageSample { coords, lod, bias, dref, offset, grad, .. } => {
                for &c in coords {
                    f(c);
                }
                for &g in grad {
                    f(g);
                }
                if let Some(o) = *offset {
                    f(o);
                }
                if let Some(l) = *lod {
                    f(l);
                }
                if let Some(b) = *bias {
                    f(b);
                }
                if let Some(d) = *dref {
                    f(d);
                }
            }
            Self::ImageGather4 { coords, dref, offset, lod, .. } => {
                for &c in coords {
                    f(c);
                }
                if let Some(o) = *offset {
                    f(o);
                }
                if let Some(l) = *lod {
                    f(l);
                }
                if let Some(d) = *dref {
                    f(d);
                }
            }
            Self::ImageQueryLod { coords, .. } => {
                for &c in coords {
                    f(c);
                }
            }
            Self::PackImageD16 { source, .. } | Self::UnpackImageD16 { source, .. } => {
                f(*source);
            }
            Self::BvhIntersectRay {
                descriptor,
                node_ptr_lo,
                node_ptr_hi,
                ray_extent,
                ray_origin,
                ray_dir,
                ray_inv_dir,
                exec,
            } => {
                for &v in descriptor {
                    f(v);
                }
                f(*exec);
                f(*node_ptr_lo);
                f(*node_ptr_hi);
                f(*ray_extent);
                for &v in ray_origin {
                    f(v);
                }
                for &v in ray_dir {
                    f(v);
                }
                for &v in ray_inv_dir {
                    f(v);
                }
            }
            Self::Bvh8IntersectRay { descriptor, base, extent, mask, origin, dir, node, exec } => {
                for &v in descriptor.iter().chain(base) {
                    f(v);
                }
                f(*extent);
                f(*mask);
                for &v in origin.iter().chain(dir) {
                    f(v);
                }
                f(*node);
                f(*exec);
            }
            Self::Bvh8Extract { result, .. } => f(*result),
            Self::RayQueryValid { .. } => {}
            Self::RayQueryInitialize {
                ray_origin,
                ray_dir,
                ray_t_max,
                cull_mask,
                active,
                ..
            } => {
                for &v in ray_origin.iter().chain(ray_dir) {
                    f(v);
                }
                f(*ray_t_max);
                f(*cull_mask);
                f(*active);
            }
            Self::RayQueryProceed { active, .. }
            | Self::RayQueryCandidate { active }
            | Self::RayQueryCandidateInstance { active, .. }
            | Self::RayQueryCandidateFrontFace { active }
            | Self::RayQueryConfirm { active } => f(*active),
            Self::DsBvhStackPushPop {
                addr, data0, data1, ..
            } => {
                f(*addr);
                f(*data0);
                f(*data1);
            }
            Self::Phi { incoming } => {
                for &(_, v) in incoming {
                    f(v);
                }
            }
            Self::ExportPosition(vals)
            | Self::ExportParam { values: vals, .. }
            | Self::MeshExport { values: vals, .. } // mesh stage (SHCMESH)
            | Self::ExportColor { values: vals, .. } => {
                for &v in vals {
                    f(v);
                }
            }
        }
    }
}

/// One SSA instruction in an [`IrBlock`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct IrInst {
    pub id: ValueId,
    pub ty: IrType,
    pub uniformity: Uniformity,
    pub op: IrOp,
}

/// Block terminator in the SSA IR.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum IrTerminator {
    Branch(BlockId),
    CondBranch {
        cond: ValueId,
        true_bb: BlockId,
        false_bb: BlockId,
        merge_bb: Option<BlockId>,
    },
    #[default]
    Return,
}

/// One basic block in an [`IrProgram`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct IrBlock {
    pub id: BlockId,
    pub insts: Vec<IrInst>,
    pub terminator: IrTerminator,
    pub is_loop_header: bool,
    pub continue_bb: Option<BlockId>,
    pub merge_bb: Option<BlockId>,
}

/// Compute-stage metadata.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ComputeMeta {
    pub workgroup_size: [u32; 3],
    pub lds_size_dwords: u32,
    /// The dispatch's register inputs from the reference's compute input info, when given
    /// (else: three thread ids, all three group ids from the SGPR after user data).
    #[serde(default)]
    pub inputs: Option<ComputeInputs>,
}

impl Default for ComputeMeta {
    fn default() -> Self {
        Self {
            workgroup_size: [64, 1, 1],
            lds_size_dwords: 0,
            inputs: None,
        }
    }
}

/// Register inputs of a compute dispatch (reference `ShaderComputeInputInfo`, shader.h:77-83 and
/// :177-190; consumed by the translator's entry setup, Translate.cpp:1146-1216).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ComputeInputs {
    pub host_subgroup_size: u32,
    pub wave_size: u32,
    /// thread id VGPRs (0..=3)
    pub thread_ids_num: u32,
    /// which workgroup ids are in SGPRs, consecutively from `workgroup_register`
    pub group_id: [bool; 3],
    pub workgroup_register: u32,
    /// the thread-group size word follows the group ids
    pub tg_size_en: bool,
    /// lanes past the dispatch's thread extent start inactive (extent from shader data)
    pub dispatch_thread_dimensions: bool,
}

impl ComputeInputs {
    /// Decodes the reference's `ShaderComputeInputInfo` bytes (x86-64 layout: threads_num 0,
    /// lds 12, scratch 16, host_subgroup_size 20, wave_size 24, async 28, float_mode 29,
    /// dispatch_threads_num 32, workgroup_counts 44, indirect_args_address 56, group_id 64,
    /// dispatch_thread_dimensions 67, lds_storage 68, thread_ids_num 72, workgroup_register 76,
    /// tg_size_en 80). Untrusted: `None` when too short.
    pub fn decode(b: &[u8]) -> Option<Self> {
        let u = |o: usize| b.get(o..o + 4).map(|s| u32::from_le_bytes([s[0], s[1], s[2], s[3]]));
        let flag = |o: usize| b.get(o).map(|&x| x != 0);
        Some(Self {
            host_subgroup_size: u(20)?,
            wave_size: u(24)?,
            thread_ids_num: u(72)?.min(3),
            group_id: [flag(64)?, flag(65)?, flag(66)?],
            workgroup_register: u(76)?,
            tg_size_en: flag(80)?,
            dispatch_thread_dimensions: flag(67)?,
        })
    }
}

/// Complete translated + analyzed shader IR program.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct IrProgram {
    pub stage: Stage,
    pub shader_hash: u64,
    pub wave_size: u32,
    pub user_data_base: u32,
    pub user_data_count: u32,
    pub guest_instruction_count: u32,
    pub compute: ComputeMeta,
    pub resources: ResourceTable,
    pub blocks: Vec<IrBlock>,
    pub next_value_id: u32,
    /// Push-constant window `[begin, end)` in dwords no earlier stage has taken (reference
    /// `PushData::Window`, ShaderIR.h:540-551); `[0, 0]` = not given (the whole block).
    #[serde(default)]
    pub push_window: [u32; 2],
    /// Type of every value by id (maintained by [`IrProgram::emit`]; not serialized).
    #[serde(skip)]
    pub value_types: Vec<IrType>,
    /// Value ids of the `DeviceAddrLoad`s that are scalar (SMEM) reads (reference
    /// `LoadAddressU32` of a `GetAddressResource`, Memory.cpp S_LOAD), as opposed to flat/global
    /// loads.
    /// The value is (component index within the guest load, GLC, constant soffset): the reference
    /// shares a flattened-SRT slot only between reads whose memory info matches
    /// (ResourceTracking.cpp:1634-1648; MemoryInfo, ShaderIR.h:75-101).
    #[serde(default)]
    pub scalar_reads: std::collections::BTreeMap<u32, (u32, bool, u32)>,
    /// Value ids of the `BufferLoad`s that are scalar buffer reads (S_BUFFER_LOAD; reference
    /// `ReadConstBuffer`, Memory.cpp S_LOAD :356-379): (component index, V# base SGPR, immediate
    /// byte offset of the component, SGPR offset value). The flattened-SRT plan may turn them into
    /// slot reads (SHC6).
    #[serde(default)]
    pub scalar_buffer_reads: std::collections::BTreeMap<u32, (u32, u32, u32, Option<ValueId>)>,
    /// Flattened-SRT words in the reference's slot order (see [`IrOp::SrtRead`]).
    #[serde(default)]
    pub srt_slots: Vec<SrtSlot>,
    /// The reference's specialization of this module (buffer strides/formats, image kinds), when
    /// given; indexed by the reference's resource order.
    #[serde(default)]
    pub specialization: Option<crate::spec::Specialization>,
    /// Places where this module does NOT compute what the reference computes (an approximation,
    /// a feature not implemented, a known-wrong lowering), as short classes. A module with gaps
    /// may be valid and bindable but must not replace the reference's.
    #[serde(default)]
    pub gaps: std::collections::BTreeSet<String>,
    /// The host subgroup size when it differs from the wave size (0: equal or unknown).
    #[serde(default)]
    pub host_subgroup_size: u32,
    /// Mesh/primitive stage launch facts (SHCMESH; `Stage::Mesh` only).
    #[serde(default)]
    pub mesh: Option<crate::mesh::MeshInputInfo>,
    /// Pixel stage input info (SHCBIND; `Stage::Pixel` only): interpolator mapping, render
    /// target classes, early fragment tests.
    #[serde(default)]
    pub pixel: Option<crate::pixel::PixelInputInfo>,
    /// Vertex stage LDS size from the vertex input info (`Stage::Vertex` only): the reference's
    /// per-invocation array length (LdsDwordCount, spirvEmitterMemoryHelpers.cpp:313-314).
    #[serde(default)]
    pub vertex: Option<crate::vertex::VertexInputInfo>,
    /// Guest pc of every resource-bearing memory operation (value id -> pc; SHC6): the key that
    /// pairs an operation with the reference plan's memory entry (`crate::refplan`).
    #[serde(default)]
    pub mem_pc: std::collections::BTreeMap<u32, u32>,
    /// The key of every operation on an indirect root image (operation value id -> key value;
    /// SHC7): the reference resource handle's `Arg(0)` (ResourceTracking.cpp:620-688), consumed
    /// by EmitImageAccess (spirvEmitterImage.cpp:676-684). A byte key: the slot / key index is
    /// `key >> 2`; `u32::MAX` selects nothing (clamped to the trailing null slot).
    #[serde(default)]
    pub image_keys: std::collections::BTreeMap<u32, ValueId>,
    /// [`IrProgram::image_keys`] for the sampler of a sampled operation on an indirect root sampler.
    #[serde(default)]
    pub sampler_keys: std::collections::BTreeMap<u32, ValueId>,
    /// Translator facts the keys are materialized from (operation value id -> (image source,
    /// sampler source)); their dynamic values stay live until `crate::indirect` resolves them.
    #[serde(default)]
    pub key_sources: std::collections::BTreeMap<u32, (Option<KeySource>, Option<KeySource>)>,
    /// Number of ray-query contexts lowered by `crate::ray_query::lower_bvh_walks` (each uses
    /// two shader-data dwords for its 64-bit context address, spirvEmitterModule.cpp:296-300).
    #[serde(default)]
    pub ray_query_count: u32,
    /// Flattened-SRT slot pairs (low, high) holding the guest TLAS header address of each
    /// ray-query context, in context order: the host mirrors that TLAS and writes the context's
    /// address at `ray_query_dword + 2 * context` (the reference's `program.info.ray_query_tlases`,
    /// RayQueryTraversal.cpp:1486-1493, ShaderIR.h:795-796). Walks over the same TLAS share a
    /// context. Empty until a lowering that knows its TLAS records one.
    #[serde(default)]
    pub ray_query_tlases: Vec<[u32; 2]>,
}

impl IrProgram {
    pub fn new(stage: Stage, shader_hash: u64, wave_size: u32) -> Self {
        Self {
            stage,
            shader_hash,
            wave_size,
            ..Self::default()
        }
    }

    pub fn add_block(&mut self) -> BlockId {
        let id = BlockId(self.blocks.len() as u32);
        self.blocks.push(IrBlock {
            id,
            ..IrBlock::default()
        });
        id
    }

    pub fn emit(
        &mut self,
        block: BlockId,
        ty: IrType,
        uniformity: Uniformity,
        op: IrOp,
    ) -> ValueId {
        let id = ValueId(self.next_value_id);
        self.next_value_id += 1;
        if self.value_types.len() <= id.0 as usize {
            self.value_types.resize(id.0 as usize + 1, IrType::U32);
        }
        self.value_types[id.0 as usize] = ty;
        self.blocks[block.0 as usize].insts.push(IrInst {
            id,
            ty,
            uniformity,
            op,
        });
        id
    }

    /// Type of a value emitted through [`IrProgram::emit`].
    pub fn value_type(&self, v: ValueId) -> Option<IrType> {
        self.value_types.get(v.0 as usize).copied()
    }

    pub fn inst_count(&self) -> usize {
        self.blocks.iter().map(|b| b.insts.len()).sum()
    }
}
