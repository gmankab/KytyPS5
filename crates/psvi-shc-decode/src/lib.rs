//! RDNA2 / GCN shader machine-code decoder for PSVI (`psvi-shc-decode`).
//!
//! GPL-2.0-only. Ported from KytyPS5:
//! `src/graphics/shader/recompiler/frontend/decode/ShaderDecoder.{h,cpp}`.
//!
//! All guest input is treated as untrusted: every slice read is bounds-checked and malformed or
//! truncated encodings return [`DecodeError`] without panicking.

#![forbid(unsafe_code)]

mod export;
mod image;
mod memory;
mod scalar;
mod vector;

pub use image::{ImageAddressComponent, image_address_component_layout, image_address_dword_count, mimg_sampled_opcode_name};
pub use memory::is_ds_write_opcode;

/// PS5 flat stack addresses use these `SH_MEM_BASES` aperture tags in `VA[63:32]`.
/// Ref: `ShaderDecoder.h:L14-L15`.
pub const PRIVATE_APERTURE_HIGH: u32 = 0x7000_0000;
pub const SHARED_APERTURE_HIGH: u32 = 0x8000_0000;

/// Maximum raw 32-bit instruction words stored on an [`Instruction`].
/// Ref: `ShaderDecoder.h:L856`.
pub const MAX_INSTRUCTION_RAW_WORDS: usize = 5;

/// Maximum NSA VGPR address components stored on an [`Instruction`].
/// Ref: `ShaderDecoder.h:L857`.
pub const MAX_IMAGE_NSA_ADDRESS_COMPONENTS: usize = 12;

/// Instruction encoding family.
/// Ref: `ShaderDecoder.h:L17-L37`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Family {
    #[default]
    Unknown,
    Sop1,
    Sop2,
    Sopk,
    Sopc,
    Sopp,
    Vop1,
    Vop2,
    Vop3,
    Vop3p,
    Vopc,
    Vintrp,
    Smem,
    Mubuf,
    Mtbuf,
    Flat,
    Ds,
    Mimg,
    Exp,
}

/// Decoded instruction opcode.
/// Ref: `ShaderDecoder.h:L39-L805`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Opcode {
    #[default]
    Unknown,
    Unsupported,

    SMovB32,
    SMovB64,
    SCmovB32,
    SCmovB64,
    SMovkI32,
    SCmovkI32,
    SAbsI32,
    SSextI32I8,
    SSextI32I16,
    SAbsdiffI32,
    SBrevB32,
    SBrevB64,
    SBcnt0I32B32,
    SBcnt0I32B64,
    SBcnt1I32B32,
    SBcnt1I32B64,
    SFf0I32B32,
    SFf0I32B64,
    SFf1I32B32,
    SFf1I32B64,
    SFlbitI32B32,
    SFlbitI32B64,
    SFlbitI32,
    SFlbitI32I64,
    SBitreplicateB64B32,
    SQuadmaskB32,
    SQuadmaskB64,
    SGetpcB64,
    SSetpcB64,
    SSwappcB64,
    SSubvectorLoopBegin,
    SSubvectorLoopEnd,
    SAndSaveexecB32,
    SOrSaveexecB32,
    SXorSaveexecB32,
    SAndn2SaveexecB32,
    SOrn2SaveexecB32,
    SNandSaveexecB32,
    SNorSaveexecB32,
    SXnorSaveexecB32,
    SAndn1SaveexecB32,
    SOrn1SaveexecB32,
    SAndSaveexecB64,
    SOrSaveexecB64,
    SXorSaveexecB64,
    SAndn2SaveexecB64,
    SOrn2SaveexecB64,
    SNandSaveexecB64,
    SNorSaveexecB64,
    SXnorSaveexecB64,
    SAndn1SaveexecB64,
    SOrn1SaveexecB64,
    SNotB32,
    SNotB64,
    SWqmB32,
    SWqmB64,
    SAddU32,
    SAddcU32,
    SSubbU32,
    SSubU32,
    SAddI32,
    SSubI32,
    SBitcmp0B32,
    SBitcmp1B32,
    SBitcmp0B64,
    SBitcmp1B64,
    SBitset0B32,
    SBitset1B32,
    SBitset0B64,
    SBitset1B64,
    SMinI32,
    SMaxI32,
    SMinU32,
    SMaxU32,
    SAndB32,
    SAndB64,
    SAndn2B32,
    SAndn2B64,
    SOrB32,
    SOrB64,
    SOrn2B32,
    SOrn2B64,
    SXorB32,
    SXorB64,
    SNandB32,
    SNandB64,
    SNorB32,
    SNorB64,
    SXnorB32,
    SXnorB64,
    SLshlB32,
    SLshlB64,
    SLshl1AddU32,
    SLshl2AddU32,
    SLshl3AddU32,
    SLshl4AddU32,
    SLshrB32,
    SLshrB64,
    SAshrI32,
    SAshrI64,
    SMulI32,
    SMulHiU32,
    SMulHiI32,
    SMulkI32,
    SBfeU32,
    SBfeI32,
    SBfeU64,
    SBfeI64,
    SBfmB32,
    SBfmB64,
    SCselectB32,
    SCselectB64,
    SSetprio,
    SPackLlB32B16,
    SPackLhB32B16,
    SPackHhB32B16,
    SCmpEqI32,
    SCmpLgI32,
    SCmpGtI32,
    SCmpGeI32,
    SCmpLtI32,
    SCmpLeI32,
    SCmpEqU32,
    SCmpLgU32,
    SCmpGtU32,
    SCmpGeU32,
    SCmpLtU32,
    SCmpLeU32,
    SCmpEqU64,
    SCmpLgU64,

    VNop,
    VMovB32,
    VMovreldB32,
    VMovrelsB32,
    VReadfirstlaneB32,
    VReadlaneB32,
    VWritelaneB32,
    VPermlane16B32,
    VPermlanex16B32,
    VCubeidF32,
    VCubescF32,
    VCubetcF32,
    VCubemaF32,
    VCndmaskB32,
    VDot2cF32F16,
    VCvtF64I32,
    VCvtF32F64,
    VCvtF64F32,
    VCvtF64U32,
    VCvtF32I32,
    VCvtF32U32,
    VCvtU32F32,
    VCvtI32F32,
    VCvtF16F32,
    VCvtF32F16,
    VCvtF16U16,
    VCvtU16F16,
    VCvtF16I16,
    VCvtI16F16,
    VCvtRpiI32F32,
    VCvtFlrI32F32,
    VFrexpExpI32F32,
    VFrexpMantF32,
    VCvtOffF32I4,
    VCvtF32Ubyte0,
    VCvtF32Ubyte1,
    VCvtF32Ubyte2,
    VCvtF32Ubyte3,
    VRcpF64,
    VRcpF32,
    VRcpIflagF32,
    VFractF32,
    VFractF64,
    VTruncF32,
    VTruncF64,
    VCeilF32,
    VCeilF64,
    VRndneF32,
    VFloorF32,
    VFloorF64,
    VExpF32,
    VLogF32,
    VRsqF32,
    VSqrtF32,
    VRcpF16,
    VSqrtF16,
    VRsqF16,
    VLogF16,
    VExpF16,
    VFloorF16,
    VCeilF16,
    VTruncF16,
    VRndneF16,
    VFractF16,
    VSinF16,
    VCosF16,
    VSinF32,
    VCosF32,
    VNotB32,
    VBfrevB32,
    VFfbhU32,
    VFfblB32,
    VFfbhI32,
    VAddF32,
    VSubF32,
    VSubrevF32,
    VMulF32,
    VMacF32,
    VMadmkF32,
    VMadakF32,
    VFmacF32,
    VFmamkF32,
    VFmaakF32,
    VMinF32,
    VMaxF32,
    VAddF16,
    VSubF16,
    VSubrevF16,
    VMulF16,
    VFmacF16,
    VFmamkF16,
    VFmaakF16,
    VMinI32,
    VMaxI32,
    VMulI32I24,
    VMulHiI32I24,
    VMulU32U24,
    VMulHiU32U24,
    VMulLoU32,
    VMulHiU32,
    VMulLoI32,
    VMulHiI32,
    VCvtPkrtzF16F32,
    VCvtPkU8F32,
    VMadF32,
    VMadI16,
    VMadU16,
    VMadI32I24,
    VMadU32U24,
    VMadU64U32,
    VFmaF64,
    VAddF64,
    VMulF64,
    VMinF64,
    VMaxF64,
    VFmaF32,
    VFmaF16,
    VPackB32F16,
    VBfeU32,
    VBfeI32,
    VBfiB32,
    VAlignbitB32,
    VAlignbyteB32,
    VPermB32,
    VMin3F32,
    VMin3I32,
    VMin3U32,
    VMin3F16,
    VMin3I16,
    VMin3U16,
    VMax3F32,
    VMax3I32,
    VMax3U32,
    VMax3F16,
    VMax3I16,
    VMax3U16,
    VMed3F32,
    VMed3I32,
    VMed3U32,
    VMed3F16,
    VMed3I16,
    VMed3U16,
    VSadU32,
    VMsadU8,
    VAdd3U32,
    VLshlAddU32,
    VAddLshlU32,
    VXadU32,
    VLshlOrB32,
    VAndOrB32,
    VOr3B32,
    VXor3B32,
    VAddI32,
    VSubI32,
    VSubrevI32,
    VBfmB32,
    VLdexpF32,
    VCvtPknormI16F32,
    VCvtPknormU16F32,
    VCvtPkU16U32,
    VCvtPkI16I32,
    VPkMadI16,
    VPkMulLoU16,
    VPkAddI16,
    VPkSubI16,
    VPkLshlrevB16,
    VPkLshrrevB16,
    VPkAshrrevI16,
    VPkMaxI16,
    VPkMinI16,
    VPkMadU16,
    VPkAddF16,
    VPkMulF16,
    VPkMinF16,
    VPkMaxF16,
    VPkFmaF16,
    VPkFmacF16,
    VPkAddU16,
    VPkSubU16,
    VPkMaxU16,
    VPkMinU16,
    VMadMixloF16,
    VMadMixhiF16,
    VAddNcU32,
    VAddcU32,
    VSubCoCiU32,
    VSubrevCoCiU32,
    VSubNcU32,
    VSubrevNcU32,
    VAddNcU16,
    VSubNcU16,
    VMulLoU16,
    VMaxU16,
    VMaxI16,
    VMinU16,
    VMinI16,
    VAddNcI16,
    VSubNcI16,
    VAndB32,
    VOrB32,
    VXorB32,
    VXnorB32,
    VLshlB32,
    VLshlrevB32,
    VLshrB32,
    VLshrrevB32,
    VAshrI32,
    VAshrrevI32,
    VLshlrevB64,
    VLshrrevB64,
    VAshrrevI64,
    VLshlrevB16,
    VLshrrevB16,
    VAshrrevI16,
    VBcntU32B32,
    VMbcntLoU32B32,
    VMbcntHiU32B32,
    VMinU32,
    VMaxU32,
    VMaxF16,
    VMinF16,

    VCmpFF32,
    VCmpLtF32,
    VCmpEqF32,
    VCmpLeF32,
    VCmpGtF32,
    VCmpLgF32,
    VCmpGeF32,
    VCmpOF32,
    VCmpUF32,
    VCmpNgeF32,
    VCmpNlgF32,
    VCmpNgtF32,
    VCmpNleF32,
    VCmpNeqF32,
    VCmpNltF32,
    VCmpTruF32,
    VCmpFF64,
    VCmpLtF64,
    VCmpEqF64,
    VCmpLeF64,
    VCmpGtF64,
    VCmpLgF64,
    VCmpGeF64,
    VCmpOF64,
    VCmpUF64,
    VCmpNgeF64,
    VCmpNlgF64,
    VCmpNgtF64,
    VCmpNleF64,
    VCmpNeqF64,
    VCmpNltF64,
    VCmpTruF64,
    VCmpxFF64,
    VCmpxLtF64,
    VCmpxEqF64,
    VCmpxLeF64,
    VCmpxGtF64,
    VCmpxLgF64,
    VCmpxGeF64,
    VCmpxOF64,
    VCmpxUF64,
    VCmpxNgeF64,
    VCmpxNlgF64,
    VCmpxNgtF64,
    VCmpxNleF64,
    VCmpxNeqF64,
    VCmpxNltF64,
    VCmpxTruF64,
    VCmpxFF32,
    VCmpxLtF32,
    VCmpxEqF32,
    VCmpxLeF32,
    VCmpxGtF32,
    VCmpxLgF32,
    VCmpxGeF32,
    VCmpxOF32,
    VCmpxUF32,
    VCmpxNgeF32,
    VCmpxNlgF32,
    VCmpxNgtF32,
    VCmpxNleF32,
    VCmpxNeqF32,
    VCmpxNltF32,
    VCmpxTruF32,
    VCmpFI32,
    VCmpLtI32,
    VCmpEqI32,
    VCmpLeI32,
    VCmpGtI32,
    VCmpNeI32,
    VCmpGeI32,
    VCmpTI32,
    VCmpClassF32,
    VCmpxClassF32,
    VCmpClassF16,
    VCmpxClassF16,
    VCmpLtI16,
    VCmpEqI16,
    VCmpLeI16,
    VCmpGtI16,
    VCmpNeI16,
    VCmpGeI16,
    VCmpxLtI16,
    VCmpxEqI16,
    VCmpxLeI16,
    VCmpxGtI16,
    VCmpxNeI16,
    VCmpxGeI16,
    VCmpLtF16,
    VCmpEqF16,
    VCmpLeF16,
    VCmpGtF16,
    VCmpLgF16,
    VCmpGeF16,
    VCmpUF16,
    VCmpNgeF16,
    VCmpNgtF16,
    VCmpNleF16,
    VCmpNeqF16,
    VCmpNltF16,
    VCmpFF16,
    VCmpOF16,
    VCmpNlgF16,
    VCmpTruF16,
    VCmpxLtF16,
    VCmpxEqF16,
    VCmpxLeF16,
    VCmpxGtF16,
    VCmpxGeF16,
    VCmpxNgeF16,
    VCmpxNgtF16,
    VCmpxNleF16,
    VCmpxNeqF16,
    VCmpxNltF16,
    VCmpxFF16,
    VCmpxUF16,
    VCmpxLgF16,
    VCmpxOF16,
    VCmpxNlgF16,
    VCmpxTruF16,
    VCmpxFI32,
    VCmpxLtI32,
    VCmpxEqI32,
    VCmpxLeI32,
    VCmpxGtI32,
    VCmpxNeI32,
    VCmpxGeI32,
    VCmpxTI32,
    VCmpLtU16,
    VCmpEqU16,
    VCmpLeU16,
    VCmpGtU16,
    VCmpxLtU16,
    VCmpxEqU16,
    VCmpxLeU16,
    VCmpxGtU16,
    VCmpxNeU16,
    VCmpxGeU16,
    VCmpNeU16,
    VCmpGeU16,
    VCmpFU32,
    VCmpLtU32,
    VCmpEqU32,
    VCmpLeU32,
    VCmpGtU32,
    VCmpNeU32,
    VCmpGeU32,
    VCmpTU32,
    VCmpFI64,
    VCmpLtI64,
    VCmpEqI64,
    VCmpLeI64,
    VCmpGtI64,
    VCmpNeI64,
    VCmpGeI64,
    VCmpTI64,
    VCmpFU64,
    VCmpLtU64,
    VCmpEqU64,
    VCmpLeU64,
    VCmpGtU64,
    VCmpNeU64,
    VCmpGeU64,
    VCmpTU64,
    VCmpxFI64,
    VCmpxLtI64,
    VCmpxEqI64,
    VCmpxLeI64,
    VCmpxGtI64,
    VCmpxNeI64,
    VCmpxGeI64,
    VCmpxTI64,
    VCmpxFU64,
    VCmpxLtU64,
    VCmpxEqU64,
    VCmpxLeU64,
    VCmpxGtU64,
    VCmpxNeU64,
    VCmpxGeU64,
    VCmpxTU64,
    VCmpxFU32,
    VCmpxLtU32,
    VCmpxEqU32,
    VCmpxLeU32,
    VCmpxGtU32,
    VCmpxNeU32,
    VCmpxGeU32,
    VCmpxTU32,

    SLoadDword,
    SLoadDwordx2,
    SLoadDwordx4,
    SLoadDwordx8,
    SLoadDwordx16,
    SBufferLoadDword,
    SBufferLoadDwordx2,
    SBufferLoadDwordx4,
    SBufferLoadDwordx8,
    SBufferLoadDwordx16,
    SMemrealtime,
    SDcacheInv,
    BufferLoadFormatX,
    BufferLoadFormatXy,
    BufferLoadFormatXyz,
    BufferLoadFormatXyzw,
    BufferLoadFormatD16X,
    BufferLoadFormatD16HiX,
    BufferLoadFormatD16Xy,
    BufferLoadFormatD16Xyz,
    BufferLoadFormatD16Xyzw,
    BufferStoreFormatX,
    BufferStoreFormatXy,
    BufferStoreFormatXyz,
    BufferStoreFormatXyzw,
    BufferStoreFormatD16X,
    BufferStoreFormatD16HiX,
    BufferStoreFormatD16Xy,
    BufferStoreFormatD16Xyz,
    BufferStoreFormatD16Xyzw,
    BufferLoadUbyte,
    BufferLoadUbyteD16,
    BufferLoadUbyteD16Hi,
    BufferLoadSbyte,
    BufferLoadSbyteD16,
    BufferLoadSbyteD16Hi,
    BufferLoadUshort,
    BufferLoadSshort,
    BufferLoadShortD16,
    BufferLoadShortD16Hi,
    BufferLoadDword,
    BufferLoadDwordx2,
    BufferLoadDwordx3,
    BufferLoadDwordx4,
    BufferStoreByte,
    BufferStoreByteD16Hi,
    BufferStoreShort,
    BufferStoreShortD16Hi,
    BufferStoreDword,
    BufferStoreDwordx2,
    BufferStoreDwordx3,
    BufferStoreDwordx4,
    TbufferLoadFormatX,
    TbufferLoadFormatXy,
    TbufferLoadFormatXyz,
    TbufferLoadFormatXyzw,
    TbufferStoreFormatX,
    TbufferStoreFormatXy,
    TbufferStoreFormatXyz,
    TbufferStoreFormatXyzw,
    BufferAtomicSwap,
    BufferAtomicCmpswap,
    BufferAtomicSwapX2,
    BufferAtomicAdd,
    BufferAtomicAddX2,
    BufferAtomicSub,
    BufferAtomicSmin,
    BufferAtomicUmin,
    BufferAtomicUminX2,
    BufferAtomicSmax,
    BufferAtomicUmax,
    BufferAtomicAnd,
    BufferAtomicAndX2,
    BufferAtomicOr,
    BufferAtomicOrX2,
    BufferAtomicXor,
    BufferAtomicFmin,
    BufferAtomicFmax,
    BufferGl0Inv,
    BufferGl1Inv,
    FlatLoadUbyte,
    FlatLoadSbyte,
    FlatLoadUshort,
    FlatLoadSshort,
    FlatLoadShortD16,
    FlatLoadShortD16Hi,
    FlatLoadDword,
    FlatLoadDwordx2,
    FlatLoadDwordx3,
    FlatLoadDwordx4,
    FlatStoreByte,
    FlatStoreShort,
    FlatStoreDword,
    FlatStoreDwordx2,
    FlatStoreDwordx3,
    FlatStoreDwordx4,
    DsAddU32,
    DsAddU64,
    DsAddRtnU32,
    DsSubU32,
    DsSubRtnU32,
    DsIncU32,
    DsIncRtnU32,
    DsDecU32,
    DsDecRtnU32,
    DsMinI32,
    DsMinRtnI32,
    DsMaxI32,
    DsMaxRtnI32,
    DsMinU32,
    DsMinRtnU32,
    DsMaxU32,
    DsMaxRtnU32,
    DsMaxRtnU64,
    DsCmpstRtnB32,
    DsCmpstRtnB64,
    DsAndB32,
    DsAndRtnB32,
    DsOrB32,
    DsOrB64,
    DsOrRtnB32,
    DsXorB32,
    DsXorRtnB32,
    DsMskorB32,
    DsWrxchgRtnB32,
    DsMinF32,
    DsMaxF32,
    DsSwizzleB32,
    DsPermuteB32,
    DsBpermuteB32,
    DsConsume,
    DsAppend,
    DsOrderedCount,
    DsReadI8,
    DsReadU8,
    DsReadI16,
    DsReadU16,
    DsReadU16D16,
    DsReadU16D16Hi,
    DsRead2B32,
    DsRead2St64B32,
    DsReadB32,
    DsReadB64,
    DsRead2B64,
    DsRead2St64B64,
    DsReadB96,
    DsReadB128,
    DsBvhStackPush8Pop1RtnB32,
    DsWriteB8,
    DsWriteB16,
    DsWriteB8D16Hi,
    DsWriteB16D16Hi,
    DsWrite2B32,
    DsWrite2St64B32,
    DsWrite2B64,
    DsWrite2St64B64,
    DsWriteB32,
    DsWriteB64,
    DsWriteB96,
    DsWriteB128,
    DsWriteAddtidB32,
    DsReadAddtidB32,
    ImageBvhIntersectRay,
    ImageBvh8IntersectRay,
    ImageGetResinfo,
    ImageGetLod,
    ImageLoad,
    ImageLoadMip,
    ImageStore,
    ImageStoreMip,
    ImageAtomicSwap,
    ImageAtomicCmpswap,
    ImageAtomicAdd,
    ImageAtomicSmin,
    ImageAtomicUmin,
    ImageAtomicSmax,
    ImageAtomicUmax,
    ImageAtomicAnd,
    ImageAtomicOr,
    ImageAtomicXor,
    ImageAtomicFmin,
    ImageAtomicFmax,
    ImageSample,
    ImageGather4,
    VInterpP1F32,
    VInterpP2F32,
    VInterpMovF32,
    VInterpP1llF16,
    VInterpP2F16,

    SNop,
    SWaitcnt,
    SWaitcntVscnt,
    SWaitcntDepctr,
    SBarrier,
    SBranch,
    SCbranchScc0,
    SCbranchScc1,
    SCbranchVccz,
    SCbranchVccnz,
    SCbranchExecz,
    SCbranchExecnz,
    SCbranchCdbgsys,
    SCbranchCdbguser,
    SCbranchCdbgsysOrUser,
    SCbranchCdbgsysAndUser,
    SSendmsg,
    SGetregB32,
    SSetregB32,
    SSleep,
    STrap,
    STtracedata,
    SInstPrefetch,
    SClause,
    SEndpgm,
    Exp,
}

/// Operand register/constant kind.
/// Ref: `ShaderDecoder.h:L807-L828`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum OperandKind {
    #[default]
    Unknown,
    LiteralConstant,
    IntegerInlineConstant,
    FloatInlineConstant,
    Sgpr,
    VccLo,
    VccHi,
    VccZ,
    ExecLo,
    ExecHi,
    ExecZ,
    Scc,
    M0,
    PopsExitingWaveId,
    SharedBase,
    SharedLimit,
    PrivateBase,
    PrivateLimit,
    Null,
    Vgpr,
}

/// Image sampling modifier bitflags.
/// Ref: `ShaderDecoder.h:L830-L843`.
pub mod image_sample_flag {
    pub const LOD: u32 = 1 << 0;
    pub const BIAS: u32 = 1 << 1;
    pub const DERIVATIVE: u32 = 1 << 2;
    pub const COMPARE: u32 = 1 << 3;
    pub const OFFSET: u32 = 1 << 4;
    pub const LEVEL_ZERO: u32 = 1 << 5;
    pub const LOD_CLAMP: u32 = 1 << 6;
    pub const A16: u32 = 1 << 7;
    pub const CD: u32 = 1 << 8;
    pub const GATHER_HORIZONTAL: u32 = 1 << 9;
    pub const ADJUST: u32 = 1 << 10;
    pub const UNNORMALIZED: u32 = 1 << 11;
}

/// MIMG image dimension.
/// Ref: `ShaderDecoder.h:L845-L854`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum ImageDimension {
    #[default]
    Unknown,
    Dim1D,
    Dim1DArray,
    Dim2D,
    Dim3D,
    Dim2DArray,
    Dim2DMsaa,
    Dim2DMsaaArray,
}

impl ImageDimension {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Dim1D => "1d",
            Self::Dim1DArray => "1d_array",
            Self::Dim2D => "2d",
            Self::Dim3D => "3d",
            Self::Dim2DArray => "2d_array",
            Self::Dim2DMsaa => "2d_msaa",
            Self::Dim2DMsaaArray => "2d_msaa_array",
            Self::Unknown => "unknown",
        }
    }
}

/// Decoded instruction operand with SDWA/DPP/VOP3 modifiers.
/// Ref: `ShaderDecoder.h:L859-L884`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Operand {
    pub kind: OperandKind,
    pub value: u32,
    pub signed_val: i32,
    pub reg: u32,
    pub sdwa_sel: u32,
    pub sdwa_dst_unused: u32,
    pub omod: u32,
    pub dpp_ctrl: u32,
    pub dpp_row_mask: u32,
    pub dpp_bank_mask: u32,
    pub explicit_sdwa_dst: bool,
    pub sdwa_sext: bool,
    pub dpp_fetch_inactive: bool,
    pub dpp_bound_ctrl: bool,
    pub op_sel: bool,
    pub op_sel_hi: bool,
    pub negate: bool,
    pub negate_hi: bool,
    pub absolute: bool,
    pub clamp: bool,
    pub dpp: bool,
    pub dpp8: bool,
}

impl Default for Operand {
    fn default() -> Self {
        Self {
            kind: OperandKind::Unknown,
            value: 0,
            signed_val: 0,
            reg: 0,
            sdwa_sel: 6,
            sdwa_dst_unused: 2,
            omod: 0,
            dpp_ctrl: 0,
            dpp_row_mask: 0xf,
            dpp_bank_mask: 0xf,
            explicit_sdwa_dst: false,
            sdwa_sext: false,
            dpp_fetch_inactive: false,
            dpp_bound_ctrl: false,
            op_sel: false,
            op_sel_hi: false,
            negate: false,
            negate_hi: false,
            absolute: false,
            clamp: false,
            dpp: false,
            dpp8: false,
        }
    }
}

/// Export instruction fields.
/// Ref: `ShaderDecoder.h:L926-L932`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ExpInfo {
    pub target: u32,
    pub en: u32,
    pub done: bool,
    pub compr: bool,
    pub vm: bool,
}

/// Decoded RDNA2 instruction.
/// Ref: `ShaderDecoder.h:L886-L934`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Instruction {
    pub pc: u32,
    pub word_count: u32,
    pub raw: [u32; MAX_INSTRUCTION_RAW_WORDS],
    pub family: Family,
    pub opcode_id: u32,
    pub opcode: Opcode,
    pub dst: Operand,
    pub dst2: Operand,
    pub src0: Operand,
    pub src1: Operand,
    pub src2: Operand,
    pub src3: Operand,
    pub src_count: u32,
    pub offset: u32,
    pub secondary_offset: u32,
    pub dmask: u32,
    pub data_components: u32,
    pub data_dwords: u32,
    pub data_bits: u32,
    pub data_format: u32,
    pub number_format: u32,
    pub image_sample_flags: u32,
    pub image_dimension: ImageDimension,
    pub image_address_components: u32,
    pub image_nsa_dwords: u32,
    pub image_nsa_addr: [u32; MAX_IMAGE_NSA_ADDRESS_COMPONENTS],
    pub memory_segment: u32,
    pub data_signed: bool,
    pub typed: bool,
    pub formatted: bool,
    pub gds: bool,
    pub glc: bool,
    pub dlc: bool,
    pub slc: bool,
    pub idxen: bool,
    pub offen: bool,
    pub image_r128: bool,
    pub image_cube: bool,
    pub branch_target: u32,
    pub exp: ExpInfo,
    pub unsupported_reason: &'static str,
}

impl Default for Instruction {
    fn default() -> Self {
        Self {
            pc: 0,
            word_count: 1,
            raw: [0; MAX_INSTRUCTION_RAW_WORDS],
            family: Family::Unknown,
            opcode_id: 0,
            opcode: Opcode::Unknown,
            dst: Operand::default(),
            dst2: Operand::default(),
            src0: Operand::default(),
            src1: Operand::default(),
            src2: Operand::default(),
            src3: Operand::default(),
            src_count: 0,
            offset: 0,
            secondary_offset: 0,
            dmask: 0,
            data_components: 0,
            data_dwords: 1,
            data_bits: 32,
            data_format: 0,
            number_format: 0,
            image_sample_flags: 0,
            image_dimension: ImageDimension::Unknown,
            image_address_components: 0,
            image_nsa_dwords: 0,
            image_nsa_addr: [0; MAX_IMAGE_NSA_ADDRESS_COMPONENTS],
            memory_segment: 0,
            data_signed: false,
            typed: false,
            formatted: false,
            gds: false,
            glc: false,
            dlc: false,
            slc: false,
            idxen: false,
            offen: false,
            image_r128: false,
            image_cube: false,
            branch_target: 0,
            exp: ExpInfo::default(),
            unsupported_reason: "",
        }
    }
}

/// Decoded shader program.
/// Ref: `ShaderDecoder.h:L936-L940`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Program {
    pub instructions: Vec<Instruction>,
    pub decoded_words: usize,
    pub has_swap_pc: bool,
}

/// Decoder error for untrusted/malformed guest shader bytes.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum DecodeError {
    #[error("shader byte stream length {len} is not a multiple of 4")]
    UnalignedBytes { len: usize },
    #[error("instruction at pc {pc:#x} needs {needed} dwords, only {available} available")]
    Truncated {
        pc: u32,
        needed: u32,
        available: usize,
    },
    #[error("unknown RDNA2 instruction family at pc {pc:#x}, raw={raw:#010x}")]
    UnknownFamily { pc: u32, raw: u32 },
    #[error("unsupported scalar source operand {code:#x} at pc {pc:#x}")]
    UnsupportedScalarSource { pc: u32, code: u32 },
    #[error("unsupported scalar destination operand {code:#x} at pc {pc:#x}")]
    UnsupportedScalarDestination { pc: u32, code: u32 },
    #[error("code size exceeds 32-bit PC space ({words} dwords)")]
    CodeTooLarge { words: usize },
    #[error("shader decode reached the code boundary before S_ENDPGM")]
    MissingEndpgm,
    #[error("front program invalid: {reason}")]
    InvalidFrontProgram { reason: &'static str },
}

/// Ref: `ShaderDecoder.cpp:L164-L181`.
pub const fn is_conditional_branch(opcode: Opcode) -> bool {
    matches!(
        opcode,
        Opcode::SCbranchScc0
            | Opcode::SCbranchScc1
            | Opcode::SCbranchVccz
            | Opcode::SCbranchVccnz
            | Opcode::SCbranchExecz
            | Opcode::SCbranchExecnz
            | Opcode::SSubvectorLoopBegin
            | Opcode::SSubvectorLoopEnd
    )
}

/// Ref: `ShaderDecoder.cpp:L183-L185`.
pub const fn is_direct_branch(opcode: Opcode) -> bool {
    matches!(opcode, Opcode::SBranch) || is_conditional_branch(opcode)
}

/// Ref: `ShaderDecoder.cpp:L310-L341`.
pub const fn get_instruction_family(word: u32) -> Family {
    if (word & 0x8000_0000) == 0 {
        return match (word >> 25) & 0x3f {
            0x3e => Family::Vopc,
            0x3f => Family::Vop1,
            _ => Family::Vop2,
        };
    }
    if (word & 0xc000_0000) == 0x8000_0000 {
        let opcode = (word >> 23) & 0x7f;
        return match opcode {
            0x7d => Family::Sop1,
            0x7e => Family::Sopc,
            0x7f => Family::Sopp,
            _ if opcode >= 0x60 => Family::Sopk,
            _ => Family::Sop2,
        };
    }
    match word >> 26 {
        0x32 => Family::Vintrp,
        0x33 => Family::Vop3p,
        0x35 => Family::Vop3,
        0x36 => Family::Ds,
        0x37 => Family::Flat,
        0x38 => Family::Mubuf,
        0x3a => Family::Mtbuf,
        0x3c => Family::Mimg,
        0x3d => Family::Smem,
        0x3e => Family::Exp,
        _ => Family::Unknown,
    }
}

/// Ref: `ShaderDecoder.cpp:L200-L253`.
pub(crate) fn decode_scalar_source(code: u32, pc: u32) -> Result<Operand, DecodeError> {
    let mut op = Operand::default();
    if code <= 105 {
        op.kind = OperandKind::Sgpr;
        op.reg = code;
        return Ok(op);
    }
    if (128..=192).contains(&code) {
        op.kind = OperandKind::IntegerInlineConstant;
        op.signed_val = (code - 128) as i32;
        op.value = op.signed_val as u32;
        return Ok(op);
    }
    if (193..=208).contains(&code) {
        op.kind = OperandKind::IntegerInlineConstant;
        op.signed_val = 192 - code as i32;
        op.value = op.signed_val as u32;
        return Ok(op);
    }
    if (240..=247).contains(&code) {
        const VALUES: [f32; 8] = [0.5, -0.5, 1.0, -1.0, 2.0, -2.0, 4.0, -4.0];
        op.kind = OperandKind::FloatInlineConstant;
        op.value = VALUES[(code - 240) as usize].to_bits();
        return Ok(op);
    }
    if (256..=511).contains(&code) {
        return Ok(decode_vector_gpr(code - 256));
    }

    op.kind = match code {
        106 => OperandKind::VccLo,
        107 => OperandKind::VccHi,
        124 => OperandKind::M0,
        125 => OperandKind::Null,
        126 => OperandKind::ExecLo,
        127 => OperandKind::ExecHi,
        235 => OperandKind::SharedBase,
        236 => OperandKind::SharedLimit,
        237 => OperandKind::PrivateBase,
        238 => OperandKind::PrivateLimit,
        239 => OperandKind::PopsExitingWaveId,
        248 => {
            op.value = 0.159_154_94_f32.to_bits();
            OperandKind::FloatInlineConstant
        }
        251 => OperandKind::VccZ,
        252 => OperandKind::ExecZ,
        253 => OperandKind::Scc,
        255 => OperandKind::LiteralConstant,
        _ => return Err(DecodeError::UnsupportedScalarSource { pc, code }),
    };
    Ok(op)
}

/// Ref: `ShaderDecoder.cpp:L255-L273`.
pub(crate) fn decode_scalar_destination(code: u32, pc: u32) -> Result<Operand, DecodeError> {
    let mut op = Operand::default();
    if code <= 105 {
        op.kind = OperandKind::Sgpr;
        op.reg = code;
        return Ok(op);
    }
    op.kind = match code {
        106 => OperandKind::VccLo,
        107 => OperandKind::VccHi,
        124 => OperandKind::M0,
        125 => OperandKind::Null,
        126 => OperandKind::ExecLo,
        127 => OperandKind::ExecHi,
        _ => return Err(DecodeError::UnsupportedScalarDestination { pc, code }),
    };
    Ok(op)
}

/// Ref: `ShaderDecoder.cpp:L275-L279`.
pub(crate) fn decode_vector_gpr(reg: u32) -> Operand {
    Operand {
        kind: OperandKind::Vgpr,
        reg,
        ..Operand::default()
    }
}

pub(crate) fn set_raw_words(
    inst: &mut Instruction,
    code: &[u32],
    word_index: usize,
    word_count: u32,
) -> Result<(), DecodeError> {
    let count = word_count as usize;
    let avail = code.len().saturating_sub(word_index);
    if count > MAX_INSTRUCTION_RAW_WORDS || avail < count {
        return Err(DecodeError::Truncated {
            pc: inst.pc,
            needed: word_count,
            available: avail,
        });
    }
    inst.word_count = word_count;
    inst.raw[..count].copy_from_slice(&code[word_index..word_index + count]);
    Ok(())
}

pub(crate) fn set_unsupported(
    inst: &mut Instruction,
    family: Family,
    opcode_id: u32,
    reason: &'static str,
) {
    inst.opcode = Opcode::Unsupported;
    inst.family = family;
    inst.opcode_id = opcode_id;
    inst.unsupported_reason = reason;
}

fn has_literal(inst: &Instruction) -> bool {
    inst.src0.kind == OperandKind::LiteralConstant
        || inst.src1.kind == OperandKind::LiteralConstant
        || inst.src2.kind == OperandKind::LiteralConstant
        || inst.src3.kind == OperandKind::LiteralConstant
}

fn apply_literal(op: &mut Operand, literal: u32) {
    if op.kind == OperandKind::LiteralConstant {
        op.value = literal;
        op.signed_val = literal as i32;
    }
}

/// Ref: `ShaderDecoder.cpp:L281-L293`.
pub(crate) fn read_literal_operands(
    code: &[u32],
    word_index: usize,
    inst: &mut Instruction,
) -> Result<(), DecodeError> {
    if !has_literal(inst) {
        return Ok(());
    }
    let lit_idx = word_index
        .checked_add(inst.word_count as usize)
        .ok_or(DecodeError::Truncated {
            pc: inst.pc,
            needed: inst.word_count.saturating_add(1),
            available: code.len().saturating_sub(word_index),
        })?;
    let literal = *code.get(lit_idx).ok_or(DecodeError::Truncated {
        pc: inst.pc,
        needed: inst.word_count + 1,
        available: code.len().saturating_sub(word_index),
    })?;
    apply_literal(&mut inst.src0, literal);
    apply_literal(&mut inst.src1, literal);
    apply_literal(&mut inst.src2, literal);
    apply_literal(&mut inst.src3, literal);
    let next_count = inst.word_count + 1;
    set_raw_words(inst, code, word_index, next_count)
}

/// Decodes a single instruction at `word_index` in `code`.
/// Ref: `ShaderDecoder.cpp:L343-L367`.
pub fn decode_instruction(code: &[u32], word_index: usize) -> Result<Instruction, DecodeError> {
    let pc = u32::try_from(word_index)
        .ok()
        .and_then(|i| i.checked_mul(4))
        .ok_or(DecodeError::CodeTooLarge { words: code.len() })?;
    let word = *code.get(word_index).ok_or(DecodeError::Truncated {
        pc,
        needed: 1,
        available: 0,
    })?;
    match get_instruction_family(word) {
        Family::Sop1 => scalar::decode_sop1(pc, code, word_index),
        Family::Sop2 => scalar::decode_sop2(pc, code, word_index),
        Family::Sopk => scalar::decode_sopk(pc, code, word_index),
        Family::Sopc => scalar::decode_sopc(pc, code, word_index),
        Family::Sopp => scalar::decode_sopp(pc, code, word_index),
        Family::Vop1 => vector::decode_vop1(pc, code, word_index),
        Family::Vop2 => vector::decode_vop2(pc, code, word_index),
        Family::Vop3 => vector::decode_vop3(pc, code, word_index),
        Family::Vop3p => vector::decode_vop3p(pc, code, word_index),
        Family::Vopc => vector::decode_vopc(pc, code, word_index),
        Family::Vintrp => vector::decode_vintrp(pc, code, word_index),
        Family::Smem => memory::decode_smem(pc, code, word_index),
        Family::Mubuf => memory::decode_mubuf(pc, code, word_index),
        Family::Mtbuf => memory::decode_mtbuf(pc, code, word_index),
        Family::Flat => memory::decode_flat(pc, code, word_index),
        Family::Ds => memory::decode_ds(pc, code, word_index),
        Family::Mimg => image::decode_mimg(pc, code, word_index),
        Family::Exp => export::decode_exp(pc, code, word_index),
        Family::Unknown => Err(DecodeError::UnknownFamily { pc, raw: word }),
    }
}

/// Decodes a complete shader program up to the terminating `S_ENDPGM`.
/// Ref: `ShaderDecoder.cpp:L389-L418`.
pub fn decode_program(code: &[u32]) -> Result<Program, DecodeError> {
    if code.len() > (u32::MAX as usize) / 4 {
        return Err(DecodeError::CodeTooLarge { words: code.len() });
    }
    let mut instructions = Vec::with_capacity(code.len() / 2);
    let mut has_swap_pc = false;
    let mut branch_targets: Vec<bool> = Vec::new();
    let mut word_index = 0usize;

    while word_index < code.len() {
        let inst = decode_instruction(code, word_index)?;
        has_swap_pc |= inst.opcode == Opcode::SSwappcB64;
        word_index += inst.word_count as usize;

        if is_direct_branch(inst.opcode) {
            let target_index = (inst.branch_target / 4) as usize;
            if target_index < code.len() {
                if branch_targets.is_empty() {
                    branch_targets.resize(code.len(), false);
                }
                branch_targets[target_index] = true;
            }
        }
        let is_end = inst.opcode == Opcode::SEndpgm;
        instructions.push(inst);

        if is_end
            && (word_index >= code.len()
                || branch_targets.is_empty()
                || !branch_targets[word_index])
        {
            return Ok(Program {
                instructions,
                decoded_words: word_index,
                has_swap_pc,
            });
        }
    }

    Err(DecodeError::MissingEndpgm)
}

/// Decodes a split front shader program (ending in `S_SETPC_B64 s6`).
/// Ref: `ShaderDecoder.cpp:L369-L387`.
pub fn decode_front_program(front: &[u32]) -> Result<Program, DecodeError> {
    let mut instructions = Vec::new();
    let mut has_swap_pc = false;
    let mut front_words = 0usize;

    while front_words < front.len() {
        let inst = decode_instruction(front, front_words)?;
        has_swap_pc |= inst.opcode == Opcode::SSwappcB64;
        front_words += inst.word_count as usize;
        if inst.opcode == Opcode::SSetpcB64 {
            if inst.src0.kind != OperandKind::Sgpr || inst.src0.reg != 6 {
                return Err(DecodeError::InvalidFrontProgram {
                    reason: "S_SETPC_B64 target is not s6",
                });
            }
            instructions.push(inst);
            return Ok(Program {
                instructions,
                decoded_words: front_words,
                has_swap_pc,
            });
        }
        if inst.opcode == Opcode::SEndpgm {
            return Err(DecodeError::InvalidFrontProgram {
                reason: "front program ended with S_ENDPGM before S_SETPC_B64",
            });
        }
        instructions.push(inst);
    }

    Err(DecodeError::InvalidFrontProgram {
        reason: "front program did not end with S_SETPC_B64",
    })
}

/// Decodes little-endian guest code bytes into a [`Program`].
pub fn decode_program_bytes(bytes: &[u8]) -> Result<Program, DecodeError> {
    if bytes.len() % 4 != 0 {
        return Err(DecodeError::UnalignedBytes { len: bytes.len() });
    }
    let words: Vec<u32> = bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    decode_program(&words)
}
