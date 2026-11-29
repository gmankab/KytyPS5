// GPL-2.0-only. Ported from KytyPS5:
// src/graphics/shader/recompiler/frontend/decode/VectorAluOps.cpp

use crate::{
    DecodeError, Family, Instruction, Opcode, Operand, OperandKind, decode_scalar_destination,
    decode_scalar_source, decode_vector_gpr, read_literal_operands, set_raw_words, set_unsupported,
};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Vop2SdwaProfile {
    None,
    Float32,
    Float16,
    PackedFloat16,
    IntegerPartialDestination,
    ReverseRightShift,
}

#[derive(Clone, Copy)]
struct Vop2Info {
    decoded: Opcode,
    sdwa_profile: Vop2SdwaProfile,
}

/// Ref: `VectorAluOps.cpp:L28-L81`.
const fn lookup_vop2(enc: u32) -> Option<Vop2Info> {
    use Vop2SdwaProfile as P;
    let (decoded, sdwa_profile) = match enc {
        0x01 => (Opcode::VCndmaskB32, P::IntegerPartialDestination),
        0x02 => (Opcode::VDot2cF32F16, P::None),
        0x03 => (Opcode::VAddF32, P::Float32),
        0x04 => (Opcode::VSubF32, P::Float32),
        0x05 => (Opcode::VSubrevF32, P::Float32),
        0x08 => (Opcode::VMulF32, P::Float32),
        0x09 => (Opcode::VMulI32I24, P::IntegerPartialDestination),
        0x0a => (Opcode::VMulHiI32I24, P::IntegerPartialDestination),
        0x0b => (Opcode::VMulU32U24, P::IntegerPartialDestination),
        0x0c => (Opcode::VMulHiU32U24, P::IntegerPartialDestination),
        0x0f => (Opcode::VMinF32, P::Float32),
        0x10 => (Opcode::VMaxF32, P::Float32),
        0x11 => (Opcode::VMinI32, P::IntegerPartialDestination),
        0x12 => (Opcode::VMaxI32, P::IntegerPartialDestination),
        0x13 => (Opcode::VMinU32, P::IntegerPartialDestination),
        0x14 => (Opcode::VMaxU32, P::IntegerPartialDestination),
        0x15 => (Opcode::VLshrB32, P::None),
        0x16 => (Opcode::VLshrrevB32, P::ReverseRightShift),
        0x17 => (Opcode::VAshrI32, P::None),
        0x18 => (Opcode::VAshrrevI32, P::ReverseRightShift),
        0x19 => (Opcode::VLshlB32, P::None),
        0x1a => (Opcode::VLshlrevB32, P::IntegerPartialDestination),
        0x1b => (Opcode::VAndB32, P::IntegerPartialDestination),
        0x1c => (Opcode::VOrB32, P::IntegerPartialDestination),
        0x1d => (Opcode::VXorB32, P::IntegerPartialDestination),
        0x1e => (Opcode::VXnorB32, P::IntegerPartialDestination),
        0x1f => (Opcode::VMacF32, P::None),
        0x20 => (Opcode::VMadmkF32, P::None),
        0x21 => (Opcode::VMadakF32, P::None),
        0x22 => (Opcode::VBcntU32B32, P::None),
        0x23 => (Opcode::VMbcntLoU32B32, P::None),
        0x24 => (Opcode::VMbcntHiU32B32, P::None),
        0x25 => (Opcode::VAddNcU32, P::IntegerPartialDestination),
        0x26 => (Opcode::VSubNcU32, P::IntegerPartialDestination),
        0x27 => (Opcode::VSubrevNcU32, P::IntegerPartialDestination),
        0x28 => (Opcode::VAddcU32, P::IntegerPartialDestination),
        0x29 => (Opcode::VSubCoCiU32, P::IntegerPartialDestination),
        0x2a => (Opcode::VSubrevCoCiU32, P::IntegerPartialDestination),
        0x2b => (Opcode::VFmacF32, P::None),
        0x2c => (Opcode::VFmamkF32, P::None),
        0x2d => (Opcode::VFmaakF32, P::None),
        0x2f => (Opcode::VCvtPkrtzF16F32, P::PackedFloat16),
        0x32 => (Opcode::VAddF16, P::Float16),
        0x33 => (Opcode::VSubF16, P::Float16),
        0x34 => (Opcode::VSubrevF16, P::Float16),
        0x35 => (Opcode::VMulF16, P::Float16),
        0x36 => (Opcode::VFmacF16, P::None),
        0x37 => (Opcode::VFmamkF16, P::None),
        0x38 => (Opcode::VFmaakF16, P::None),
        0x39 => (Opcode::VMaxF16, P::Float16),
        0x3a => (Opcode::VMinF16, P::Float16),
        0x3c => (Opcode::VPkFmacF16, P::None),
        _ => return None,
    };
    Some(Vop2Info {
        decoded,
        sdwa_profile,
    })
}

/// Ref: `VectorAluOps.cpp:L85-L149`.
const fn lookup_vop1(enc: u32) -> Opcode {
    match enc {
        0x00 => Opcode::VNop,
        0x01 => Opcode::VMovB32,
        0x02 => Opcode::VReadfirstlaneB32,
        0x04 => Opcode::VCvtF64I32,
        0x05 => Opcode::VCvtF32I32,
        0x06 => Opcode::VCvtF32U32,
        0x07 => Opcode::VCvtU32F32,
        0x08 => Opcode::VCvtI32F32,
        0x0a => Opcode::VCvtF16F32,
        0x0b => Opcode::VCvtF32F16,
        0x0c => Opcode::VCvtRpiI32F32,
        0x0d => Opcode::VCvtFlrI32F32,
        0x0e => Opcode::VCvtOffF32I4,
        0x0f => Opcode::VCvtF32F64,
        0x10 => Opcode::VCvtF64F32,
        0x11 => Opcode::VCvtF32Ubyte0,
        0x12 => Opcode::VCvtF32Ubyte1,
        0x13 => Opcode::VCvtF32Ubyte2,
        0x14 => Opcode::VCvtF32Ubyte3,
        0x16 => Opcode::VCvtF64U32,
        0x17 => Opcode::VTruncF64,
        0x18 => Opcode::VCeilF64,
        0x1a => Opcode::VFloorF64,
        0x20 => Opcode::VFractF32,
        0x21 => Opcode::VTruncF32,
        0x22 => Opcode::VCeilF32,
        0x23 => Opcode::VRndneF32,
        0x24 => Opcode::VFloorF32,
        0x25 => Opcode::VExpF32,
        0x27 => Opcode::VLogF32,
        0x2a => Opcode::VRcpF32,
        0x2b => Opcode::VRcpIflagF32,
        0x2e => Opcode::VRsqF32,
        0x2f => Opcode::VRcpF64,
        0x33 => Opcode::VSqrtF32,
        0x35 => Opcode::VSinF32,
        0x36 => Opcode::VCosF32,
        0x37 => Opcode::VNotB32,
        0x38 => Opcode::VBfrevB32,
        0x39 => Opcode::VFfbhU32,
        0x3a => Opcode::VFfblB32,
        0x3b => Opcode::VFfbhI32,
        0x3e => Opcode::VFractF64,
        0x3f => Opcode::VFrexpExpI32F32,
        0x40 => Opcode::VFrexpMantF32,
        0x42 => Opcode::VMovreldB32,
        0x43 => Opcode::VMovrelsB32,
        0x50 => Opcode::VCvtF16U16,
        0x51 => Opcode::VCvtF16I16,
        0x52 => Opcode::VCvtU16F16,
        0x53 => Opcode::VCvtI16F16,
        0x54 => Opcode::VRcpF16,
        0x55 => Opcode::VSqrtF16,
        0x56 => Opcode::VRsqF16,
        0x57 => Opcode::VLogF16,
        0x58 => Opcode::VExpF16,
        0x5b => Opcode::VFloorF16,
        0x5c => Opcode::VCeilF16,
        0x5d => Opcode::VTruncF16,
        0x5e => Opcode::VRndneF16,
        0x5f => Opcode::VFractF16,
        0x60 => Opcode::VSinF16,
        0x61 => Opcode::VCosF16,
        _ => Opcode::Unsupported,
    }
}

#[derive(Clone, Copy)]
struct VopcInfo {
    decoded: Opcode,
    supports_dpp: bool,
}

/// Ref: `VectorAluOps.cpp:L159-L260`.
const fn lookup_vopc(enc: u32) -> Option<VopcInfo> {
    let (decoded, supports_dpp) = match enc {
        0x00 => (Opcode::VCmpFF32, true),
        0x01 => (Opcode::VCmpLtF32, true),
        0x02 => (Opcode::VCmpEqF32, true),
        0x03 => (Opcode::VCmpLeF32, true),
        0x04 => (Opcode::VCmpGtF32, true),
        0x05 => (Opcode::VCmpLgF32, true),
        0x06 => (Opcode::VCmpGeF32, true),
        0x07 => (Opcode::VCmpOF32, true),
        0x08 => (Opcode::VCmpUF32, true),
        0x09 => (Opcode::VCmpNgeF32, true),
        0x0a => (Opcode::VCmpNlgF32, true),
        0x0b => (Opcode::VCmpNgtF32, true),
        0x0c => (Opcode::VCmpNleF32, true),
        0x0d => (Opcode::VCmpNeqF32, true),
        0x0e => (Opcode::VCmpNltF32, true),
        0x0f => (Opcode::VCmpTruF32, true),
        0x10 => (Opcode::VCmpxFF32, true),
        0x11 => (Opcode::VCmpxLtF32, true),
        0x12 => (Opcode::VCmpxEqF32, true),
        0x13 => (Opcode::VCmpxLeF32, true),
        0x14 => (Opcode::VCmpxGtF32, true),
        0x15 => (Opcode::VCmpxLgF32, true),
        0x16 => (Opcode::VCmpxGeF32, true),
        0x17 => (Opcode::VCmpxOF32, true),
        0x18 => (Opcode::VCmpxUF32, true),
        0x19 => (Opcode::VCmpxNgeF32, true),
        0x1a => (Opcode::VCmpxNlgF32, true),
        0x1b => (Opcode::VCmpxNgtF32, true),
        0x1c => (Opcode::VCmpxNleF32, true),
        0x1d => (Opcode::VCmpxNeqF32, true),
        0x1e => (Opcode::VCmpxNltF32, true),
        0x1f => (Opcode::VCmpxTruF32, true),
        0x20 => (Opcode::VCmpFF64, false),
        0x21 => (Opcode::VCmpLtF64, false),
        0x22 => (Opcode::VCmpEqF64, false),
        0x23 => (Opcode::VCmpLeF64, false),
        0x24 => (Opcode::VCmpGtF64, false),
        0x25 => (Opcode::VCmpLgF64, false),
        0x26 => (Opcode::VCmpGeF64, false),
        0x27 => (Opcode::VCmpOF64, false),
        0x28 => (Opcode::VCmpUF64, false),
        0x29 => (Opcode::VCmpNgeF64, false),
        0x2a => (Opcode::VCmpNlgF64, false),
        0x2b => (Opcode::VCmpNgtF64, false),
        0x2c => (Opcode::VCmpNleF64, false),
        0x2d => (Opcode::VCmpNeqF64, false),
        0x2e => (Opcode::VCmpNltF64, false),
        0x2f => (Opcode::VCmpTruF64, false),
        0x30 => (Opcode::VCmpxFF64, false),
        0x31 => (Opcode::VCmpxLtF64, false),
        0x32 => (Opcode::VCmpxEqF64, false),
        0x33 => (Opcode::VCmpxLeF64, false),
        0x34 => (Opcode::VCmpxGtF64, false),
        0x35 => (Opcode::VCmpxLgF64, false),
        0x36 => (Opcode::VCmpxGeF64, false),
        0x37 => (Opcode::VCmpxOF64, false),
        0x38 => (Opcode::VCmpxUF64, false),
        0x39 => (Opcode::VCmpxNgeF64, false),
        0x3a => (Opcode::VCmpxNlgF64, false),
        0x3b => (Opcode::VCmpxNgtF64, false),
        0x3c => (Opcode::VCmpxNleF64, false),
        0x3d => (Opcode::VCmpxNeqF64, false),
        0x3e => (Opcode::VCmpxNltF64, false),
        0x3f => (Opcode::VCmpxTruF64, false),
        0x80 => (Opcode::VCmpFI32, true),
        0x81 => (Opcode::VCmpLtI32, true),
        0x82 => (Opcode::VCmpEqI32, true),
        0x83 => (Opcode::VCmpLeI32, true),
        0x84 => (Opcode::VCmpGtI32, true),
        0x85 => (Opcode::VCmpNeI32, true),
        0x86 => (Opcode::VCmpGeI32, true),
        0x87 => (Opcode::VCmpTI32, true),
        0x88 => (Opcode::VCmpClassF32, true),
        0x89 => (Opcode::VCmpLtI16, true),
        0x8a => (Opcode::VCmpEqI16, true),
        0x8b => (Opcode::VCmpLeI16, true),
        0x8c => (Opcode::VCmpGtI16, true),
        0x8d => (Opcode::VCmpNeI16, true),
        0x8e => (Opcode::VCmpGeI16, true),
        0x8f => (Opcode::VCmpClassF16, false),
        0x90 => (Opcode::VCmpxFI32, true),
        0x91 => (Opcode::VCmpxLtI32, true),
        0x92 => (Opcode::VCmpxEqI32, true),
        0x93 => (Opcode::VCmpxLeI32, true),
        0x94 => (Opcode::VCmpxGtI32, true),
        0x95 => (Opcode::VCmpxNeI32, true),
        0x96 => (Opcode::VCmpxGeI32, true),
        0x97 => (Opcode::VCmpxTI32, true),
        0x98 => (Opcode::VCmpxClassF32, true),
        0x99 => (Opcode::VCmpxLtI16, false),
        0x9a => (Opcode::VCmpxEqI16, false),
        0x9b => (Opcode::VCmpxLeI16, false),
        0x9c => (Opcode::VCmpxGtI16, false),
        0x9d => (Opcode::VCmpxNeI16, false),
        0x9e => (Opcode::VCmpxGeI16, false),
        0x9f => (Opcode::VCmpxClassF16, false),
        0xa0 => (Opcode::VCmpFI64, false),
        0xa1 => (Opcode::VCmpLtI64, false),
        0xa2 => (Opcode::VCmpEqI64, false),
        0xa3 => (Opcode::VCmpLeI64, false),
        0xa4 => (Opcode::VCmpGtI64, false),
        0xa5 => (Opcode::VCmpNeI64, false),
        0xa6 => (Opcode::VCmpGeI64, false),
        0xa7 => (Opcode::VCmpTI64, false),
        0xa9 => (Opcode::VCmpLtU16, true),
        0xaa => (Opcode::VCmpEqU16, true),
        0xab => (Opcode::VCmpLeU16, true),
        0xac => (Opcode::VCmpGtU16, true),
        0xad => (Opcode::VCmpNeU16, true),
        0xae => (Opcode::VCmpGeU16, true),
        0xb0 => (Opcode::VCmpxFI64, false),
        0xb1 => (Opcode::VCmpxLtI64, false),
        0xb2 => (Opcode::VCmpxEqI64, false),
        0xb3 => (Opcode::VCmpxLeI64, false),
        0xb4 => (Opcode::VCmpxGtI64, false),
        0xb5 => (Opcode::VCmpxNeI64, false),
        0xb6 => (Opcode::VCmpxGeI64, false),
        0xb7 => (Opcode::VCmpxTI64, false),
        0xb9 => (Opcode::VCmpxLtU16, false),
        0xba => (Opcode::VCmpxEqU16, false),
        0xbb => (Opcode::VCmpxLeU16, false),
        0xbc => (Opcode::VCmpxGtU16, true),
        0xbd => (Opcode::VCmpxNeU16, false),
        0xbe => (Opcode::VCmpxGeU16, false),
        0xc0 => (Opcode::VCmpFU32, true),
        0xc1 => (Opcode::VCmpLtU32, true),
        0xc2 => (Opcode::VCmpEqU32, true),
        0xc3 => (Opcode::VCmpLeU32, true),
        0xc4 => (Opcode::VCmpGtU32, true),
        0xc5 => (Opcode::VCmpNeU32, true),
        0xc6 => (Opcode::VCmpGeU32, true),
        0xc7 => (Opcode::VCmpTU32, true),
        0xc8 => (Opcode::VCmpFF16, true),
        0xc9 => (Opcode::VCmpLtF16, true),
        0xca => (Opcode::VCmpEqF16, true),
        0xcb => (Opcode::VCmpLeF16, true),
        0xcc => (Opcode::VCmpGtF16, true),
        0xcd => (Opcode::VCmpLgF16, true),
        0xce => (Opcode::VCmpGeF16, true),
        0xcf => (Opcode::VCmpOF16, true),
        0xd0 => (Opcode::VCmpxFU32, true),
        0xd1 => (Opcode::VCmpxLtU32, true),
        0xd2 => (Opcode::VCmpxEqU32, true),
        0xd3 => (Opcode::VCmpxLeU32, true),
        0xd4 => (Opcode::VCmpxGtU32, true),
        0xd5 => (Opcode::VCmpxNeU32, true),
        0xd6 => (Opcode::VCmpxGeU32, true),
        0xd7 => (Opcode::VCmpxTU32, true),
        0xd8 => (Opcode::VCmpxFF16, true),
        0xd9 => (Opcode::VCmpxLtF16, true),
        0xda => (Opcode::VCmpxEqF16, true),
        0xdb => (Opcode::VCmpxLeF16, true),
        0xdc => (Opcode::VCmpxGtF16, true),
        0xdd => (Opcode::VCmpxLgF16, true),
        0xde => (Opcode::VCmpxGeF16, true),
        0xdf => (Opcode::VCmpxOF16, true),
        0xe0 => (Opcode::VCmpFU64, false),
        0xe1 => (Opcode::VCmpLtU64, false),
        0xe2 => (Opcode::VCmpEqU64, false),
        0xe3 => (Opcode::VCmpLeU64, false),
        0xe4 => (Opcode::VCmpGtU64, false),
        0xe5 => (Opcode::VCmpNeU64, false),
        0xe6 => (Opcode::VCmpGeU64, false),
        0xe7 => (Opcode::VCmpTU64, false),
        0xe8 => (Opcode::VCmpUF16, true),
        0xe9 => (Opcode::VCmpNgeF16, true),
        0xea => (Opcode::VCmpNlgF16, true),
        0xeb => (Opcode::VCmpNgtF16, true),
        0xec => (Opcode::VCmpNleF16, true),
        0xed => (Opcode::VCmpNeqF16, true),
        0xee => (Opcode::VCmpNltF16, true),
        0xef => (Opcode::VCmpTruF16, true),
        0xf0 => (Opcode::VCmpxFU64, false),
        0xf1 => (Opcode::VCmpxLtU64, false),
        0xf2 => (Opcode::VCmpxEqU64, false),
        0xf3 => (Opcode::VCmpxLeU64, false),
        0xf4 => (Opcode::VCmpxGtU64, false),
        0xf5 => (Opcode::VCmpxNeU64, false),
        0xf6 => (Opcode::VCmpxGeU64, false),
        0xf7 => (Opcode::VCmpxTU64, false),
        0xf8 => (Opcode::VCmpxUF16, true),
        0xf9 => (Opcode::VCmpxNgeF16, true),
        0xfa => (Opcode::VCmpxNlgF16, true),
        0xfb => (Opcode::VCmpxNgtF16, true),
        0xfc => (Opcode::VCmpxNleF16, true),
        0xfd => (Opcode::VCmpxNeqF16, true),
        0xfe => (Opcode::VCmpxNltF16, true),
        0xff => (Opcode::VCmpxTruF16, true),
        _ => return None,
    };
    Some(VopcInfo {
        decoded,
        supports_dpp,
    })
}

/// Ref: `VectorAluOps.cpp:L264-L356`.
const fn lookup_vop3_direct(enc: u32) -> Opcode {
    match enc {
        0x12f => Opcode::VCvtPkrtzF16F32,
        0x141 => Opcode::VMadF32,
        0x142 => Opcode::VMadI32I24,
        0x143 => Opcode::VMadU32U24,
        0x144 => Opcode::VCubeidF32,
        0x145 => Opcode::VCubescF32,
        0x146 => Opcode::VCubetcF32,
        0x147 => Opcode::VCubemaF32,
        0x148 => Opcode::VBfeU32,
        0x149 => Opcode::VBfeI32,
        0x14a => Opcode::VBfiB32,
        0x14b => Opcode::VFmaF32,
        0x14c => Opcode::VFmaF64,
        0x14e => Opcode::VAlignbitB32,
        0x14f => Opcode::VAlignbyteB32,
        0x151 => Opcode::VMin3F32,
        0x152 => Opcode::VMin3I32,
        0x153 => Opcode::VMin3U32,
        0x154 => Opcode::VMax3F32,
        0x155 => Opcode::VMax3I32,
        0x156 => Opcode::VMax3U32,
        0x157 => Opcode::VMed3F32,
        0x158 => Opcode::VMed3I32,
        0x159 => Opcode::VMed3U32,
        0x15d => Opcode::VSadU32,
        0x15e => Opcode::VCvtPkU8F32,
        0x164 => Opcode::VAddF64,
        0x165 => Opcode::VMulF64,
        0x166 => Opcode::VMinF64,
        0x167 => Opcode::VMaxF64,
        0x169 => Opcode::VMulLoU32,
        0x16a => Opcode::VMulHiU32,
        0x16b => Opcode::VMulLoI32,
        0x16c => Opcode::VMulHiI32,
        0x171 => Opcode::VMsadU8,
        0x176 => Opcode::VMadU64U32,
        0x178 => Opcode::VXor3B32,
        0x2ff => Opcode::VLshlrevB64,
        0x300 => Opcode::VLshrrevB64,
        0x301 => Opcode::VAshrrevI64,
        0x303 => Opcode::VAddNcU16,
        0x304 => Opcode::VSubNcU16,
        0x305 => Opcode::VMulLoU16,
        0x307 => Opcode::VLshrrevB16,
        0x308 => Opcode::VAshrrevI16,
        0x309 => Opcode::VMaxU16,
        0x30a => Opcode::VMaxI16,
        0x30b => Opcode::VMinU16,
        0x30c => Opcode::VMinI16,
        0x30d => Opcode::VAddNcI16,
        0x30e => Opcode::VSubNcI16,
        0x30f => Opcode::VAddI32,
        0x310 => Opcode::VSubI32,
        0x311 => Opcode::VPackB32F16,
        0x314 => Opcode::VLshlrevB16,
        0x319 => Opcode::VSubrevI32,
        0x340 => Opcode::VMadU16,
        0x342 => Opcode::VInterpP1llF16,
        0x344 => Opcode::VPermB32,
        0x345 => Opcode::VXadU32,
        0x346 => Opcode::VLshlAddU32,
        0x347 => Opcode::VAddLshlU32,
        0x34b => Opcode::VFmaF16,
        0x351 => Opcode::VMin3F16,
        0x352 => Opcode::VMin3I16,
        0x353 => Opcode::VMin3U16,
        0x354 => Opcode::VMax3F16,
        0x355 => Opcode::VMax3I16,
        0x356 => Opcode::VMax3U16,
        0x357 => Opcode::VMed3F16,
        0x358 => Opcode::VMed3I16,
        0x359 => Opcode::VMed3U16,
        0x35a => Opcode::VInterpP2F16,
        0x35e => Opcode::VMadI16,
        0x360 => Opcode::VReadlaneB32,
        0x361 => Opcode::VWritelaneB32,
        0x362 => Opcode::VLdexpF32,
        0x363 => Opcode::VBfmB32,
        0x364 => Opcode::VBcntU32B32,
        0x365 => Opcode::VMbcntLoU32B32,
        0x366 => Opcode::VMbcntHiU32B32,
        0x368 => Opcode::VCvtPknormI16F32,
        0x369 => Opcode::VCvtPknormU16F32,
        0x36a => Opcode::VCvtPkU16U32,
        0x36b => Opcode::VCvtPkI16I32,
        0x36d => Opcode::VAdd3U32,
        0x36f => Opcode::VLshlOrB32,
        0x371 => Opcode::VAndOrB32,
        0x372 => Opcode::VOr3B32,
        0x377 => Opcode::VPermlane16B32,
        0x378 => Opcode::VPermlanex16B32,
        _ => Opcode::Unsupported,
    }
}

/// Ref: `VectorAluOps.cpp:L360-L372`.
const fn lookup_vop3p(enc: u32) -> Opcode {
    match enc {
        0x00 => Opcode::VPkMadI16,
        0x01 => Opcode::VPkMulLoU16,
        0x02 => Opcode::VPkAddI16,
        0x03 => Opcode::VPkSubI16,
        0x04 => Opcode::VPkLshlrevB16,
        0x05 => Opcode::VPkLshrrevB16,
        0x06 => Opcode::VPkAshrrevI16,
        0x07 => Opcode::VPkMaxI16,
        0x08 => Opcode::VPkMinI16,
        0x09 => Opcode::VPkMadU16,
        0x0a => Opcode::VPkAddU16,
        0x0b => Opcode::VPkSubU16,
        0x0c => Opcode::VPkMaxU16,
        0x0d => Opcode::VPkMinU16,
        0x0e => Opcode::VPkFmaF16,
        0x0f => Opcode::VPkAddF16,
        0x10 => Opcode::VPkMulF16,
        0x11 => Opcode::VPkMinF16,
        0x12 => Opcode::VPkMaxF16,
        0x20 => Opcode::VFmaF32,
        0x21 => Opcode::VMadMixloF16,
        0x22 => Opcode::VMadMixhiF16,
        _ => Opcode::Unsupported,
    }
}

const fn is_vop2_literal_mad(opcode: u32) -> bool {
    matches!(opcode, 0x20 | 0x21 | 0x2c | 0x2d)
}

const fn is_unsupported_vop3_encoded_vop2_alias(opcode: u32) -> bool {
    is_vop2_literal_mad(opcode) || matches!(opcode, 0x02 | 0x39 | 0x3a)
}

const fn is_vop3_encoded_vopc(opcode: u32) -> bool {
    opcode <= 0xff
}

const fn is_vop3_encoded_vop2(opcode: u32) -> bool {
    opcode >= 0x100 && opcode <= 0x13f
}

const fn is_vop3_encoded_vop1(opcode: u32) -> bool {
    opcode >= 0x180 && opcode <= 0x1ff
}

const fn lookup_vop3_opcode(opcode: u32) -> Opcode {
    let direct = lookup_vop3_direct(opcode);
    if !matches!(direct, Opcode::Unsupported) {
        return direct;
    }
    if is_vop3_encoded_vopc(opcode) {
        return match lookup_vopc(opcode) {
            Some(i) => i.decoded,
            None => Opcode::Unsupported,
        };
    }
    if is_vop3_encoded_vop2(opcode) {
        let sub = opcode - 0x100;
        if is_unsupported_vop3_encoded_vop2_alias(sub) {
            return Opcode::Unsupported;
        }
        return match lookup_vop2(sub) {
            Some(i) => i.decoded,
            None => Opcode::Unsupported,
        };
    }
    if is_vop3_encoded_vop1(opcode) {
        return lookup_vop1(opcode - 0x180);
    }
    Opcode::Unsupported
}

const fn lookup_vintrp(opcode: u32) -> Opcode {
    match opcode {
        0x00 => Opcode::VInterpP1F32,
        0x01 => Opcode::VInterpP2F32,
        0x02 => Opcode::VInterpMovF32,
        _ => Opcode::Unsupported,
    }
}

const fn uses_scalar_destination(opcode: Opcode) -> bool {
    matches!(opcode, Opcode::VReadfirstlaneB32 | Opcode::VReadlaneB32)
}

const fn is_vop3b_carry_out(opcode: Opcode) -> bool {
    matches!(opcode, Opcode::VAddI32 | Opcode::VSubI32 | Opcode::VSubrevI32)
}

const fn is_vop3b_mad_u64(opcode: Opcode) -> bool {
    matches!(opcode, Opcode::VMadU64U32)
}

const fn is_permlane(opcode: Opcode) -> bool {
    matches!(opcode, Opcode::VPermlane16B32 | Opcode::VPermlanex16B32)
}

const fn is_native_vop3_f16_ternary(opcode: Opcode) -> bool {
    matches!(
        opcode,
        Opcode::VMin3F16 | Opcode::VMax3F16 | Opcode::VMed3F16 | Opcode::VFmaF16
    )
}

const fn is_native_vop3_b16_ternary(opcode: Opcode) -> bool {
    matches!(
        opcode,
        Opcode::VMin3I16
            | Opcode::VMin3U16
            | Opcode::VMax3I16
            | Opcode::VMax3U16
            | Opcode::VMed3I16
            | Opcode::VMed3U16
            | Opcode::VMadI16
            | Opcode::VMadU16
    )
}

const fn is_native_vop3_b16_binary(opcode: Opcode) -> bool {
    matches!(
        opcode,
        Opcode::VAddNcU16
            | Opcode::VSubNcU16
            | Opcode::VMulLoU16
            | Opcode::VMaxU16
            | Opcode::VMaxI16
            | Opcode::VMinU16
            | Opcode::VMinI16
            | Opcode::VAddNcI16
            | Opcode::VSubNcI16
            | Opcode::VLshlrevB16
            | Opcode::VLshrrevB16
            | Opcode::VAshrrevI16
    )
}

const fn is_vop1_float64(opcode: Opcode) -> bool {
    matches!(
        opcode,
        Opcode::VCvtF64I32
            | Opcode::VCvtF32F64
            | Opcode::VCvtF64F32
            | Opcode::VCvtF64U32
            | Opcode::VRcpF64
            | Opcode::VFractF64
            | Opcode::VTruncF64
            | Opcode::VCeilF64
            | Opcode::VFloorF64
    )
}

const fn is_vop1_float_source(opcode: Opcode) -> bool {
    matches!(
        opcode,
        Opcode::VCvtF32F64
            | Opcode::VCvtF64F32
            | Opcode::VRcpF64
            | Opcode::VFractF64
            | Opcode::VTruncF64
            | Opcode::VCeilF64
            | Opcode::VFloorF64
            | Opcode::VMovB32
            | Opcode::VCvtF32F16
            | Opcode::VCvtU32F32
            | Opcode::VCvtI32F32
            | Opcode::VCvtRpiI32F32
            | Opcode::VCvtFlrI32F32
            | Opcode::VFrexpExpI32F32
            | Opcode::VFrexpMantF32
            | Opcode::VCvtF16F32
            | Opcode::VCvtU16F16
            | Opcode::VCvtI16F16
            | Opcode::VRcpF32
            | Opcode::VRcpIflagF32
            | Opcode::VFractF32
            | Opcode::VTruncF32
            | Opcode::VCeilF32
            | Opcode::VRndneF32
            | Opcode::VFloorF32
            | Opcode::VExpF32
            | Opcode::VLogF32
            | Opcode::VRsqF32
            | Opcode::VSqrtF32
            | Opcode::VRcpF16
            | Opcode::VSqrtF16
            | Opcode::VRsqF16
            | Opcode::VLogF16
            | Opcode::VExpF16
            | Opcode::VFloorF16
            | Opcode::VCeilF16
            | Opcode::VTruncF16
            | Opcode::VRndneF16
            | Opcode::VFractF16
            | Opcode::VSinF16
            | Opcode::VCosF16
            | Opcode::VSinF32
            | Opcode::VCosF32
    )
}

const fn is_vop1_float_result(opcode: Opcode) -> bool {
    matches!(
        opcode,
        Opcode::VCvtF32F64
            | Opcode::VCvtF32I32
            | Opcode::VCvtF32U32
            | Opcode::VCvtF32F16
            | Opcode::VCvtF16F32
            | Opcode::VCvtF16U16
            | Opcode::VCvtF16I16
            | Opcode::VCvtOffF32I4
            | Opcode::VCvtF32Ubyte0
            | Opcode::VCvtF32Ubyte1
            | Opcode::VCvtF32Ubyte2
            | Opcode::VCvtF32Ubyte3
            | Opcode::VRcpF32
            | Opcode::VRcpIflagF32
            | Opcode::VFractF32
            | Opcode::VTruncF32
            | Opcode::VCeilF32
            | Opcode::VRndneF32
            | Opcode::VFloorF32
            | Opcode::VFrexpMantF32
            | Opcode::VExpF32
            | Opcode::VLogF32
            | Opcode::VRsqF32
            | Opcode::VSqrtF32
            | Opcode::VRcpF16
            | Opcode::VSqrtF16
            | Opcode::VRsqF16
            | Opcode::VLogF16
            | Opcode::VExpF16
            | Opcode::VFloorF16
            | Opcode::VCeilF16
            | Opcode::VTruncF16
            | Opcode::VRndneF16
            | Opcode::VFractF16
            | Opcode::VSinF16
            | Opcode::VCosF16
            | Opcode::VSinF32
            | Opcode::VCosF32
    )
}

const fn is_vop2_float(opcode: Opcode) -> bool {
    matches!(
        opcode,
        Opcode::VAddF32
            | Opcode::VSubF32
            | Opcode::VSubrevF32
            | Opcode::VMulF32
            | Opcode::VMinF32
            | Opcode::VMaxF32
            | Opcode::VMacF32
            | Opcode::VMadmkF32
            | Opcode::VMadakF32
            | Opcode::VFmacF32
            | Opcode::VFmamkF32
            | Opcode::VFmaakF32
            | Opcode::VCvtPkrtzF16F32
            | Opcode::VAddF16
            | Opcode::VSubF16
            | Opcode::VSubrevF16
            | Opcode::VMulF16
            | Opcode::VFmacF16
            | Opcode::VFmamkF16
            | Opcode::VFmaakF16
            | Opcode::VMaxF16
            | Opcode::VMinF16
    )
}

const fn is_vopc_float_compare(opcode: Opcode) -> bool {
    matches!(
        opcode,
        Opcode::VCmpFF32
            | Opcode::VCmpLtF32
            | Opcode::VCmpEqF32
            | Opcode::VCmpLeF32
            | Opcode::VCmpGtF32
            | Opcode::VCmpLgF32
            | Opcode::VCmpGeF32
            | Opcode::VCmpOF32
            | Opcode::VCmpUF32
            | Opcode::VCmpNgeF32
            | Opcode::VCmpNlgF32
            | Opcode::VCmpNgtF32
            | Opcode::VCmpNleF32
            | Opcode::VCmpNeqF32
            | Opcode::VCmpNltF32
            | Opcode::VCmpTruF32
            | Opcode::VCmpxFF32
            | Opcode::VCmpxLtF32
            | Opcode::VCmpxEqF32
            | Opcode::VCmpxLeF32
            | Opcode::VCmpxGtF32
            | Opcode::VCmpxLgF32
            | Opcode::VCmpxGeF32
            | Opcode::VCmpxOF32
            | Opcode::VCmpxUF32
            | Opcode::VCmpxNgeF32
            | Opcode::VCmpxNlgF32
            | Opcode::VCmpxNgtF32
            | Opcode::VCmpxNleF32
            | Opcode::VCmpxNeqF32
            | Opcode::VCmpxNltF32
            | Opcode::VCmpxTruF32
            | Opcode::VCmpFF64
            | Opcode::VCmpLtF64
            | Opcode::VCmpEqF64
            | Opcode::VCmpLeF64
            | Opcode::VCmpGtF64
            | Opcode::VCmpLgF64
            | Opcode::VCmpGeF64
            | Opcode::VCmpOF64
            | Opcode::VCmpUF64
            | Opcode::VCmpNgeF64
            | Opcode::VCmpNlgF64
            | Opcode::VCmpNgtF64
            | Opcode::VCmpNleF64
            | Opcode::VCmpNeqF64
            | Opcode::VCmpNltF64
            | Opcode::VCmpTruF64
            | Opcode::VCmpxFF64
            | Opcode::VCmpxLtF64
            | Opcode::VCmpxEqF64
            | Opcode::VCmpxLeF64
            | Opcode::VCmpxGtF64
            | Opcode::VCmpxLgF64
            | Opcode::VCmpxGeF64
            | Opcode::VCmpxOF64
            | Opcode::VCmpxUF64
            | Opcode::VCmpxNgeF64
            | Opcode::VCmpxNlgF64
            | Opcode::VCmpxNgtF64
            | Opcode::VCmpxNleF64
            | Opcode::VCmpxNeqF64
            | Opcode::VCmpxNltF64
            | Opcode::VCmpxTruF64
            | Opcode::VCmpLtF16
            | Opcode::VCmpEqF16
            | Opcode::VCmpLeF16
            | Opcode::VCmpGtF16
            | Opcode::VCmpLgF16
            | Opcode::VCmpGeF16
            | Opcode::VCmpUF16
            | Opcode::VCmpNgeF16
            | Opcode::VCmpNgtF16
            | Opcode::VCmpNleF16
            | Opcode::VCmpNeqF16
            | Opcode::VCmpNltF16
            | Opcode::VCmpFF16
            | Opcode::VCmpOF16
            | Opcode::VCmpNlgF16
            | Opcode::VCmpTruF16
            | Opcode::VCmpxLtF16
            | Opcode::VCmpxEqF16
            | Opcode::VCmpxLeF16
            | Opcode::VCmpxGtF16
            | Opcode::VCmpxGeF16
            | Opcode::VCmpxNgeF16
            | Opcode::VCmpxNgtF16
            | Opcode::VCmpxNleF16
            | Opcode::VCmpxNeqF16
            | Opcode::VCmpxNltF16
            | Opcode::VCmpxFF16
            | Opcode::VCmpxUF16
            | Opcode::VCmpxLgF16
            | Opcode::VCmpxOF16
            | Opcode::VCmpxNlgF16
            | Opcode::VCmpxTruF16
            | Opcode::VCmpClassF32
            | Opcode::VCmpClassF16
            | Opcode::VCmpxClassF16
            | Opcode::VCmpxClassF32
    )
}

const fn is_vopc_compare_exec(opcode: Opcode) -> bool {
    matches!(
        opcode,
        Opcode::VCmpxFF64
            | Opcode::VCmpxLtF64
            | Opcode::VCmpxEqF64
            | Opcode::VCmpxLeF64
            | Opcode::VCmpxGtF64
            | Opcode::VCmpxLgF64
            | Opcode::VCmpxGeF64
            | Opcode::VCmpxOF64
            | Opcode::VCmpxUF64
            | Opcode::VCmpxNgeF64
            | Opcode::VCmpxNlgF64
            | Opcode::VCmpxNgtF64
            | Opcode::VCmpxNleF64
            | Opcode::VCmpxNeqF64
            | Opcode::VCmpxNltF64
            | Opcode::VCmpxTruF64
            | Opcode::VCmpxFF32
            | Opcode::VCmpxLtF32
            | Opcode::VCmpxEqF32
            | Opcode::VCmpxLeF32
            | Opcode::VCmpxGtF32
            | Opcode::VCmpxLgF32
            | Opcode::VCmpxGeF32
            | Opcode::VCmpxOF32
            | Opcode::VCmpxUF32
            | Opcode::VCmpxNgeF32
            | Opcode::VCmpxNlgF32
            | Opcode::VCmpxNgtF32
            | Opcode::VCmpxNleF32
            | Opcode::VCmpxNeqF32
            | Opcode::VCmpxNltF32
            | Opcode::VCmpxTruF32
            | Opcode::VCmpxFI32
            | Opcode::VCmpxLtI32
            | Opcode::VCmpxEqI32
            | Opcode::VCmpxLeI32
            | Opcode::VCmpxGtI32
            | Opcode::VCmpxNeI32
            | Opcode::VCmpxGeI32
            | Opcode::VCmpxTI32
            | Opcode::VCmpxClassF32
            | Opcode::VCmpxClassF16
            | Opcode::VCmpxFU32
            | Opcode::VCmpxLtU32
            | Opcode::VCmpxEqU32
            | Opcode::VCmpxLeU32
            | Opcode::VCmpxGtU32
            | Opcode::VCmpxNeU32
            | Opcode::VCmpxGeU32
            | Opcode::VCmpxTU32
            | Opcode::VCmpxFI64
            | Opcode::VCmpxLtI64
            | Opcode::VCmpxEqI64
            | Opcode::VCmpxLeI64
            | Opcode::VCmpxGtI64
            | Opcode::VCmpxNeI64
            | Opcode::VCmpxGeI64
            | Opcode::VCmpxTI64
            | Opcode::VCmpxFU64
            | Opcode::VCmpxLtU64
            | Opcode::VCmpxEqU64
            | Opcode::VCmpxLeU64
            | Opcode::VCmpxGtU64
            | Opcode::VCmpxNeU64
            | Opcode::VCmpxGeU64
            | Opcode::VCmpxTU64
            | Opcode::VCmpxLtI16
            | Opcode::VCmpxEqI16
            | Opcode::VCmpxLeI16
            | Opcode::VCmpxGtI16
            | Opcode::VCmpxNeI16
            | Opcode::VCmpxGeI16
            | Opcode::VCmpxLtU16
            | Opcode::VCmpxEqU16
            | Opcode::VCmpxLeU16
            | Opcode::VCmpxGtU16
            | Opcode::VCmpxNeU16
            | Opcode::VCmpxGeU16
            | Opcode::VCmpxLtF16
            | Opcode::VCmpxEqF16
            | Opcode::VCmpxLeF16
            | Opcode::VCmpxGtF16
            | Opcode::VCmpxGeF16
            | Opcode::VCmpxNgeF16
            | Opcode::VCmpxNgtF16
            | Opcode::VCmpxNleF16
            | Opcode::VCmpxNeqF16
            | Opcode::VCmpxNltF16
            | Opcode::VCmpxFF16
            | Opcode::VCmpxUF16
            | Opcode::VCmpxLgF16
            | Opcode::VCmpxOF16
            | Opcode::VCmpxNlgF16
            | Opcode::VCmpxTruF16
    )
}

const fn is_vopc_64bit(opcode: Opcode) -> bool {
    matches!(
        opcode,
        Opcode::VCmpFF64
            | Opcode::VCmpLtF64
            | Opcode::VCmpEqF64
            | Opcode::VCmpLeF64
            | Opcode::VCmpGtF64
            | Opcode::VCmpLgF64
            | Opcode::VCmpGeF64
            | Opcode::VCmpOF64
            | Opcode::VCmpUF64
            | Opcode::VCmpNgeF64
            | Opcode::VCmpNlgF64
            | Opcode::VCmpNgtF64
            | Opcode::VCmpNleF64
            | Opcode::VCmpNeqF64
            | Opcode::VCmpNltF64
            | Opcode::VCmpTruF64
            | Opcode::VCmpxFF64
            | Opcode::VCmpxLtF64
            | Opcode::VCmpxEqF64
            | Opcode::VCmpxLeF64
            | Opcode::VCmpxGtF64
            | Opcode::VCmpxLgF64
            | Opcode::VCmpxGeF64
            | Opcode::VCmpxOF64
            | Opcode::VCmpxUF64
            | Opcode::VCmpxNgeF64
            | Opcode::VCmpxNlgF64
            | Opcode::VCmpxNgtF64
            | Opcode::VCmpxNleF64
            | Opcode::VCmpxNeqF64
            | Opcode::VCmpxNltF64
            | Opcode::VCmpxTruF64
            | Opcode::VCmpFI64
            | Opcode::VCmpLtI64
            | Opcode::VCmpEqI64
            | Opcode::VCmpLeI64
            | Opcode::VCmpGtI64
            | Opcode::VCmpNeI64
            | Opcode::VCmpGeI64
            | Opcode::VCmpTI64
            | Opcode::VCmpFU64
            | Opcode::VCmpLtU64
            | Opcode::VCmpEqU64
            | Opcode::VCmpLeU64
            | Opcode::VCmpGtU64
            | Opcode::VCmpNeU64
            | Opcode::VCmpGeU64
            | Opcode::VCmpTU64
            | Opcode::VCmpxFI64
            | Opcode::VCmpxLtI64
            | Opcode::VCmpxEqI64
            | Opcode::VCmpxLeI64
            | Opcode::VCmpxGtI64
            | Opcode::VCmpxNeI64
            | Opcode::VCmpxGeI64
            | Opcode::VCmpxTI64
            | Opcode::VCmpxFU64
            | Opcode::VCmpxLtU64
            | Opcode::VCmpxEqU64
            | Opcode::VCmpxLeU64
            | Opcode::VCmpxGtU64
            | Opcode::VCmpxNeU64
            | Opcode::VCmpxGeU64
            | Opcode::VCmpxTU64
    )
}

const SDWA_BYTES: u32 = (1 << 0) | (1 << 1) | (1 << 2) | (1 << 3);
const SDWA_WORDS: u32 = (1 << 4) | (1 << 5);
const SDWA_FULL: u32 = 1 << 6;
const SDWA_ALL: u32 = SDWA_BYTES | SDWA_WORDS | SDWA_FULL;

const fn has_sdwa_sel(mask: u32, sel: u32) -> bool {
    sel <= 6 && (mask & (1u32 << sel)) != 0
}

#[derive(Clone, Copy)]
struct Vop1SdwaRule {
    source_selectors: u32,
    partial_dst_selectors: u32,
    partial_dst_source_selectors: u32,
    source_modifiers: bool,
}

const fn find_vop1_sdwa_rule(opcode: Opcode) -> Option<Vop1SdwaRule> {
    Some(match opcode {
        Opcode::VMovB32 | Opcode::VNotB32 => Vop1SdwaRule {
            source_selectors: SDWA_ALL,
            partial_dst_selectors: SDWA_BYTES | SDWA_WORDS,
            partial_dst_source_selectors: SDWA_ALL,
            source_modifiers: false,
        },
        Opcode::VCvtF32U32
        | Opcode::VCvtF32I32
        | Opcode::VCvtF32Ubyte0
        | Opcode::VCvtF32Ubyte1
        | Opcode::VCvtF32Ubyte2
        | Opcode::VCvtF32Ubyte3
        | Opcode::VBfrevB32
        | Opcode::VFfblB32
        | Opcode::VFfbhU32
        | Opcode::VFfbhI32 => Vop1SdwaRule {
            source_selectors: SDWA_ALL,
            partial_dst_selectors: 0,
            partial_dst_source_selectors: 0,
            source_modifiers: false,
        },
        Opcode::VCvtF32F16 => Vop1SdwaRule {
            source_selectors: SDWA_WORDS | SDWA_FULL,
            partial_dst_selectors: 0,
            partial_dst_source_selectors: 0,
            source_modifiers: true,
        },
        Opcode::VCvtF16F32 => Vop1SdwaRule {
            source_selectors: SDWA_ALL,
            partial_dst_selectors: SDWA_WORDS,
            partial_dst_source_selectors: SDWA_ALL,
            source_modifiers: true,
        },
        Opcode::VCvtF16U16 | Opcode::VCvtF16I16 => Vop1SdwaRule {
            source_selectors: SDWA_ALL,
            partial_dst_selectors: SDWA_WORDS,
            partial_dst_source_selectors: SDWA_ALL,
            source_modifiers: false,
        },
        Opcode::VCvtU16F16
        | Opcode::VCvtI16F16
        | Opcode::VRcpF16
        | Opcode::VSqrtF16
        | Opcode::VRsqF16
        | Opcode::VLogF16
        | Opcode::VExpF16
        | Opcode::VFloorF16
        | Opcode::VCeilF16
        | Opcode::VTruncF16
        | Opcode::VRndneF16
        | Opcode::VFractF16
        | Opcode::VSinF16
        | Opcode::VCosF16 => Vop1SdwaRule {
            source_selectors: SDWA_WORDS | SDWA_FULL,
            partial_dst_selectors: SDWA_WORDS,
            partial_dst_source_selectors: SDWA_WORDS | SDWA_FULL,
            source_modifiers: true,
        },
        Opcode::VCvtU32F32
        | Opcode::VCvtI32F32
        | Opcode::VCvtRpiI32F32
        | Opcode::VCvtFlrI32F32 => Vop1SdwaRule {
            source_selectors: SDWA_FULL,
            partial_dst_selectors: SDWA_BYTES | SDWA_WORDS,
            partial_dst_source_selectors: SDWA_FULL,
            source_modifiers: false,
        },
        _ => return None,
    })
}

const fn uses_inexact_clamp_control(opcode: Opcode) -> bool {
    matches!(
        opcode,
        Opcode::VCvtU32F32 | Opcode::VCvtI32F32 | Opcode::VCvtU16F16 | Opcode::VCvtI16F16
    )
}

const fn supports_vop1_clamp(opcode: Opcode) -> bool {
    is_vop1_float_result(opcode) || uses_inexact_clamp_control(opcode)
}

fn validate_vop1_sdwa(inst: &mut Instruction, opcode: u32, modifier: u32) -> bool {
    if is_vop1_float64(inst.opcode) {
        set_unsupported(inst, Family::Vop1, opcode, "FP64 instructions do not support SDWA");
        return false;
    }
    let dst_sel = (modifier >> 8) & 0x7;
    let dst_u = (modifier >> 11) & 0x3;
    let clamp = (modifier >> 13) & 0x1;
    let omod = (modifier >> 14) & 0x3;
    let src0_sel = (modifier >> 16) & 0x7;
    let src0_sext = (modifier >> 19) & 0x1;
    let src0_neg = (modifier >> 20) & 0x1;
    let src0_abs = (modifier >> 21) & 0x1;

    if src0_sel > 6 || dst_sel > 6 {
        set_unsupported(inst, Family::Vop1, opcode, "VOP1 SDWA selector is invalid");
        return false;
    }
    if (clamp != 0 && !supports_vop1_clamp(inst.opcode))
        || (omod != 0 && !is_vop1_float_result(inst.opcode))
    {
        set_unsupported(
            inst,
            Family::Vop1,
            opcode,
            "VOP1 SDWA output modifiers are not supported",
        );
        return false;
    }
    let dst_ok = if dst_sel == 6 {
        dst_u != 3
    } else if let Some(rule) = find_vop1_sdwa_rule(inst.opcode) {
        dst_u != 3
            && has_sdwa_sel(rule.partial_dst_selectors, dst_sel)
            && has_sdwa_sel(rule.partial_dst_source_selectors, src0_sel)
    } else {
        false
    };
    if !dst_ok {
        set_unsupported(
            inst,
            Family::Vop1,
            opcode,
            "VOP1 SDWA destination selector is not supported",
        );
        return false;
    }
    let src_ok = if src0_sel == 6 {
        is_vop1_float_source(inst.opcode) || (src0_neg == 0 && src0_abs == 0)
    } else if let Some(rule) = find_vop1_sdwa_rule(inst.opcode) {
        has_sdwa_sel(rule.source_selectors, src0_sel)
            && (rule.source_modifiers || (src0_neg == 0 && src0_abs == 0))
    } else {
        false
    };
    if !src_ok || (inst.opcode == Opcode::VCvtF16U16 && src0_sel <= 3 && src0_sext != 0) {
        set_unsupported(
            inst,
            Family::Vop1,
            opcode,
            "VOP1 SDWA source selector is not supported",
        );
        return false;
    }
    true
}

fn decode_sdwa_source(code: u32, fields: u32, pc: u32) -> Result<Operand, DecodeError> {
    let mut op = decode_scalar_source(code + if (fields & 0x80) == 0 { 256 } else { 0 }, pc)?;
    op.sdwa_sel = fields & 0x7;
    op.sdwa_sext = (fields & 0x8) != 0;
    op.negate = (fields & 0x10) != 0;
    op.absolute = (fields & 0x20) != 0;
    Ok(op)
}

fn apply_dpp_modifier(op: &mut Operand, modifier: u32, encoding: u32) {
    op.dpp = true;
    if encoding == 233 || encoding == 234 {
        op.dpp8 = true;
        op.dpp_ctrl = modifier >> 8;
        op.dpp_fetch_inactive = encoding == 234;
        return;
    }
    op.negate = ((modifier >> 20) & 1) != 0;
    op.absolute = ((modifier >> 21) & 1) != 0;
    op.dpp_ctrl = (modifier >> 8) & 0x1ff;
    op.dpp_fetch_inactive = ((modifier >> 18) & 1) != 0;
    op.dpp_bound_ctrl = ((modifier >> 19) & 1) != 0;
    op.dpp_bank_mask = (modifier >> 24) & 0xf;
    op.dpp_row_mask = (modifier >> 28) & 0xf;
}

fn read_second_word(code: &[u32], word_index: usize, pc: u32) -> Result<u32, DecodeError> {
    code.get(word_index + 1).copied().ok_or(DecodeError::Truncated {
        pc,
        needed: 2,
        available: code.len().saturating_sub(word_index),
    })
}

fn finalize_vop2(
    code: &[u32],
    word_index: usize,
    inst: &mut Instruction,
) -> Result<(), DecodeError> {
    match inst.opcode {
        Opcode::VMadmkF32 | Opcode::VFmamkF32 | Opcode::VFmamkF16 => {
            inst.src2 = inst.src1;
            inst.src1 = Operand {
                kind: OperandKind::LiteralConstant,
                ..Operand::default()
            };
            inst.src_count = 3;
        }
        Opcode::VMadakF32 | Opcode::VFmaakF32 | Opcode::VFmaakF16 => {
            inst.src2 = Operand {
                kind: OperandKind::LiteralConstant,
                ..Operand::default()
            };
            inst.src_count = 3;
        }
        Opcode::VAddcU32 | Opcode::VSubCoCiU32 | Opcode::VSubrevCoCiU32 => {
            inst.dst2.kind = OperandKind::VccLo;
            inst.src2.kind = OperandKind::VccLo;
            inst.src_count = 3;
        }
        Opcode::VPkFmacF16 => {
            inst.src0.op_sel_hi = true;
            inst.src1.op_sel_hi = true;
            inst.dst.op_sel_hi = true;
            inst.src_count = 2;
        }
        _ => inst.src_count = 2,
    }
    read_literal_operands(code, word_index, inst)
}

#[derive(Clone, Copy)]
struct Vop2SdwaRule {
    dst_selectors: u32,
    src0_selectors: u32,
    src1_selectors: u32,
    partial_dst: bool,
    source_modifiers: bool,
}

const fn vop2_sdwa_rule(profile: Vop2SdwaProfile) -> Option<Vop2SdwaRule> {
    Some(match profile {
        Vop2SdwaProfile::None => return None,
        Vop2SdwaProfile::Float32 => Vop2SdwaRule {
            dst_selectors: SDWA_FULL,
            src0_selectors: SDWA_FULL,
            src1_selectors: SDWA_FULL,
            partial_dst: false,
            source_modifiers: true,
        },
        Vop2SdwaProfile::Float16 => Vop2SdwaRule {
            dst_selectors: SDWA_WORDS | SDWA_FULL,
            src0_selectors: SDWA_WORDS | SDWA_FULL,
            src1_selectors: SDWA_WORDS | SDWA_FULL,
            partial_dst: true,
            source_modifiers: true,
        },
        Vop2SdwaProfile::PackedFloat16 => Vop2SdwaRule {
            dst_selectors: SDWA_ALL,
            src0_selectors: SDWA_ALL,
            src1_selectors: SDWA_ALL,
            partial_dst: true,
            source_modifiers: true,
        },
        Vop2SdwaProfile::IntegerPartialDestination => Vop2SdwaRule {
            dst_selectors: SDWA_ALL,
            src0_selectors: SDWA_ALL,
            src1_selectors: SDWA_ALL,
            partial_dst: true,
            source_modifiers: false,
        },
        Vop2SdwaProfile::ReverseRightShift => Vop2SdwaRule {
            dst_selectors: SDWA_FULL,
            src0_selectors: SDWA_ALL,
            src1_selectors: SDWA_ALL,
            partial_dst: false,
            source_modifiers: false,
        },
    })
}

fn validate_vop2_sdwa(inst: &mut Instruction, opcode: u32, modifier: u32) -> bool {
    let dst_sel = (modifier >> 8) & 0x7;
    let dst_u = (modifier >> 11) & 0x3;
    let clamp = (modifier >> 13) & 0x1;
    let omod = (modifier >> 14) & 0x3;
    let src0_sel = (modifier >> 16) & 0x7;
    let src0_neg = (modifier >> 20) & 0x1;
    let src0_abs = (modifier >> 21) & 0x1;
    let src1_sel = (modifier >> 24) & 0x7;
    let src1_neg = (modifier >> 28) & 0x1;
    let src1_abs = (modifier >> 29) & 0x1;

    if src0_sel > 6 || src1_sel > 6 || dst_sel > 6 {
        set_unsupported(inst, Family::Vop2, opcode, "VOP2 SDWA selector is invalid");
        return false;
    }
    if (clamp != 0 || omod != 0) && !is_vop2_float(inst.opcode) {
        set_unsupported(
            inst,
            Family::Vop2,
            opcode,
            "VOP2 SDWA output modifiers are not supported",
        );
        return false;
    }
    if dst_sel == 6 && dst_u == 0 && src0_sel == 6 && src1_sel == 6 {
        if !is_vop2_float(inst.opcode)
            && inst.opcode != Opcode::VCndmaskB32
            && (src0_neg != 0 || src0_abs != 0 || src1_neg != 0 || src1_abs != 0)
        {
            set_unsupported(
                inst,
                Family::Vop2,
                opcode,
                "VOP2 SDWA source modifiers are not supported",
            );
            return false;
        }
        return true;
    }

    let Some(rule) = lookup_vop2(opcode).and_then(|i| vop2_sdwa_rule(i.sdwa_profile)) else {
        set_unsupported(
            inst,
            Family::Vop2,
            opcode,
            "VOP2 SDWA modifier is not supported for opcode",
        );
        return false;
    };
    let dst_ok = has_sdwa_sel(rule.dst_selectors, dst_sel)
        && if dst_sel == 6 {
            dst_u != 3
        } else {
            dst_u != 3 && rule.partial_dst
        };
    if !dst_ok {
        set_unsupported(
            inst,
            Family::Vop2,
            opcode,
            "VOP2 SDWA destination selector is not supported",
        );
        return false;
    }
    if !has_sdwa_sel(rule.src0_selectors, src0_sel) || !has_sdwa_sel(rule.src1_selectors, src1_sel) {
        set_unsupported(
            inst,
            Family::Vop2,
            opcode,
            "VOP2 SDWA source selector is not supported",
        );
        return false;
    }
    let has_src_mods = src0_neg != 0 || src0_abs != 0 || src1_neg != 0 || src1_abs != 0;
    let cndmask_float_mods =
        inst.opcode == Opcode::VCndmaskB32 && src0_sel == 6 && src1_sel == 6;
    if !rule.source_modifiers && has_src_mods && !cndmask_float_mods {
        set_unsupported(
            inst,
            Family::Vop2,
            opcode,
            "VOP2 SDWA source modifiers are not supported",
        );
        return false;
    }
    true
}

/// Ref: `VectorAluOps.cpp:L1631-L1661`.
pub(crate) fn decode_vop2(
    pc: u32,
    code: &[u32],
    word_index: usize,
) -> Result<Instruction, DecodeError> {
    let word = code[word_index];
    let opcode = (word >> 25) & 0x3f;
    let vdst = (word >> 17) & 0xff;
    let src0 = word & 0x1ff;
    let vsrc1 = (word >> 9) & 0xff;

    let mut inst = Instruction {
        pc,
        family: Family::Vop2,
        opcode_id: opcode,
        opcode: lookup_vop2(opcode).map_or(Opcode::Unsupported, |i| i.decoded),
        ..Instruction::default()
    };
    set_raw_words(&mut inst, code, word_index, 1)?;

    if inst.opcode == Opcode::Unsupported {
        set_unsupported(&mut inst, Family::Vop2, opcode, "VOP2 opcode is not implemented");
        return Ok(inst);
    }

    match src0 {
        233 | 234 | 250 => {
            let modifier = read_second_word(code, word_index, pc)?;
            set_raw_words(&mut inst, code, word_index, 2)?;
            inst.dst = decode_vector_gpr(vdst);
            inst.src1 = decode_vector_gpr(vsrc1);
            inst.src0 = decode_scalar_source((modifier & 0xff) + 256, pc)?;
            apply_dpp_modifier(&mut inst.src0, modifier, src0);
            if !inst.src0.dpp8 {
                inst.src1.negate = ((modifier >> 22) & 1) != 0;
                inst.src1.absolute = ((modifier >> 23) & 1) != 0;
            }
            let packed_fmac = inst.opcode == Opcode::VPkFmacF16;
            if packed_fmac {
                inst.src0.negate_hi = inst.src0.negate;
                inst.src1.negate_hi = inst.src1.negate;
            }
            if !is_vop2_float(inst.opcode)
                && !packed_fmac
                && (inst.src0.negate || inst.src0.absolute || inst.src1.negate || inst.src1.absolute)
            {
                set_unsupported(
                    &mut inst,
                    Family::Vop2,
                    opcode,
                    "VOP2 DPP integer source modifiers are not supported",
                );
                return Ok(inst);
            }
            finalize_vop2(code, word_index, &mut inst)?;
            return Ok(inst);
        }
        249 => {
            let modifier = read_second_word(code, word_index, pc)?;
            set_raw_words(&mut inst, code, word_index, 2)?;
            if !validate_vop2_sdwa(&mut inst, opcode, modifier) {
                return Ok(inst);
            }
            inst.dst = decode_vector_gpr(vdst);
            inst.src0 = decode_sdwa_source(modifier & 0xff, modifier >> 16, pc)?;
            inst.src1 = decode_sdwa_source(vsrc1, modifier >> 24, pc)?;
            inst.dst.sdwa_sel = (modifier >> 8) & 0x7;
            inst.dst.sdwa_dst_unused = (modifier >> 11) & 0x3;
            inst.dst.explicit_sdwa_dst = true;
            inst.dst.clamp = ((modifier >> 13) & 1) != 0;
            inst.dst.omod = (modifier >> 14) & 0x3;
            finalize_vop2(code, word_index, &mut inst)?;
            return Ok(inst);
        }
        _ => {}
    }

    inst.dst = decode_vector_gpr(vdst);
    inst.src1 = decode_vector_gpr(vsrc1);
    inst.src0 = decode_scalar_source(src0, pc)?;
    finalize_vop2(code, word_index, &mut inst)?;
    Ok(inst)
}

/// Ref: `VectorAluOps.cpp:L1663-L1701`.
pub(crate) fn decode_vop1(
    pc: u32,
    code: &[u32],
    word_index: usize,
) -> Result<Instruction, DecodeError> {
    let word = code[word_index];
    let opcode = (word >> 9) & 0xff;
    let src0 = word & 0x1ff;
    let vdst = (word >> 17) & 0xff;

    let mut inst = Instruction {
        pc,
        family: Family::Vop1,
        opcode_id: opcode,
        opcode: lookup_vop1(opcode),
        ..Instruction::default()
    };
    set_raw_words(&mut inst, code, word_index, 1)?;

    if inst.opcode == Opcode::Unsupported {
        set_unsupported(&mut inst, Family::Vop1, opcode, "VOP1 opcode is not implemented");
        return Ok(inst);
    }
    if inst.opcode == Opcode::VNop {
        inst.dst.kind = OperandKind::Null;
        inst.src_count = 0;
        return Ok(inst);
    }

    match src0 {
        233 | 234 | 250 => {
            if is_vop1_float64(inst.opcode) {
                set_unsupported(&mut inst, Family::Vop1, opcode, "FP64 instructions do not support DPP");
                return Ok(inst);
            }
            let modifier = read_second_word(code, word_index, pc)?;
            set_raw_words(&mut inst, code, word_index, 2)?;
            inst.dst = if uses_scalar_destination(inst.opcode) {
                decode_scalar_destination(vdst, pc)?
            } else {
                decode_vector_gpr(vdst)
            };
            inst.src0 = decode_scalar_source((modifier & 0xff) + 256, pc)?;
            apply_dpp_modifier(&mut inst.src0, modifier, src0);
            inst.src_count = 1;
            if !is_vop1_float_source(inst.opcode) && (inst.src0.negate || inst.src0.absolute) {
                set_unsupported(
                    &mut inst,
                    Family::Vop1,
                    opcode,
                    "VOP1 DPP integer source modifiers are not supported",
                );
                return Ok(inst);
            }
            read_literal_operands(code, word_index, &mut inst)?;
            return Ok(inst);
        }
        249 => {
            let modifier = read_second_word(code, word_index, pc)?;
            set_raw_words(&mut inst, code, word_index, 2)?;
            if !validate_vop1_sdwa(&mut inst, opcode, modifier) {
                return Ok(inst);
            }
            inst.dst = if uses_scalar_destination(inst.opcode) {
                decode_scalar_destination(vdst, pc)?
            } else {
                decode_vector_gpr(vdst)
            };
            inst.src0 = decode_sdwa_source(modifier & 0xff, modifier >> 16, pc)?;
            inst.dst.sdwa_sel = (modifier >> 8) & 0x7;
            inst.dst.sdwa_dst_unused = (modifier >> 11) & 0x3;
            inst.dst.explicit_sdwa_dst = true;
            inst.dst.clamp = ((modifier >> 13) & 1) != 0;
            inst.dst.omod = (modifier >> 14) & 0x3;
            inst.src_count = 1;
            read_literal_operands(code, word_index, &mut inst)?;
            return Ok(inst);
        }
        _ => {}
    }

    inst.dst = if uses_scalar_destination(inst.opcode) {
        decode_scalar_destination(vdst, pc)?
    } else {
        decode_vector_gpr(vdst)
    };
    inst.src0 = decode_scalar_source(src0, pc)?;
    inst.src_count = 1;
    read_literal_operands(code, word_index, &mut inst)?;
    Ok(inst)
}

/// Ref: `VectorAluOps.cpp:L1703-L1730`.
pub(crate) fn decode_vopc(
    pc: u32,
    code: &[u32],
    word_index: usize,
) -> Result<Instruction, DecodeError> {
    let word = code[word_index];
    let opcode = (word >> 17) & 0xff;
    let src0 = word & 0x1ff;
    let vsrc1 = (word >> 9) & 0xff;
    let info = lookup_vopc(opcode);
    let decoded = info.map_or(Opcode::Unsupported, |i| i.decoded);

    let mut inst = Instruction {
        pc,
        family: Family::Vopc,
        opcode_id: opcode,
        opcode: decoded,
        ..Instruction::default()
    };
    inst.dst.kind = if is_vopc_compare_exec(decoded) {
        OperandKind::ExecLo
    } else {
        OperandKind::VccLo
    };
    set_raw_words(&mut inst, code, word_index, 1)?;

    match src0 {
        249 => {
            let modifier = read_second_word(code, word_index, pc)?;
            set_raw_words(&mut inst, code, word_index, 2)?;
            if ((modifier >> 16) & 0x7) > 6 || ((modifier >> 24) & 0x7) > 6 {
                set_unsupported(&mut inst, Family::Vopc, opcode, "VOPC SDWA selector is invalid");
                return Ok(inst);
            }
            if inst.opcode == Opcode::Unsupported || is_vopc_64bit(inst.opcode) {
                let reason = if inst.opcode == Opcode::Unsupported {
                    "VOPC opcode is not implemented"
                } else {
                    "VOPC SDWA modifier is not supported for opcode"
                };
                set_unsupported(&mut inst, Family::Vopc, opcode, reason);
                return Ok(inst);
            }
            inst.src0 = decode_sdwa_source(modifier & 0xff, modifier >> 16, pc)?;
            inst.src1 = decode_sdwa_source(vsrc1, modifier >> 24, pc)?;
            if is_vopc_compare_exec(inst.opcode) {
                inst.dst.kind = OperandKind::ExecLo;
            } else if (modifier & 0x8000) == 0 {
                inst.dst.kind = OperandKind::VccLo;
            } else {
                inst.dst = decode_scalar_destination((modifier >> 8) & 0x7f, pc)?;
            }
            inst.src_count = 2;
            read_literal_operands(code, word_index, &mut inst)?;
            return Ok(inst);
        }
        250 => {
            let modifier = read_second_word(code, word_index, pc)?;
            set_raw_words(&mut inst, code, word_index, 2)?;
            if inst.opcode == Opcode::Unsupported {
                set_unsupported(&mut inst, Family::Vopc, opcode, "VOPC opcode is not implemented");
                return Ok(inst);
            }
            if !info.is_some_and(|i| i.supports_dpp) {
                set_unsupported(
                    &mut inst,
                    Family::Vopc,
                    opcode,
                    "VOPC DPP modifier is not supported for opcode",
                );
                return Ok(inst);
            }
            inst.src1 = decode_vector_gpr(vsrc1);
            inst.src0 = decode_scalar_source((modifier & 0xff) + 256, pc)?;
            inst.dst.kind = if is_vopc_compare_exec(inst.opcode) {
                OperandKind::ExecLo
            } else {
                OperandKind::VccLo
            };
            apply_dpp_modifier(&mut inst.src0, modifier, src0);
            inst.src1.negate = ((modifier >> 22) & 1) != 0;
            inst.src1.absolute = ((modifier >> 23) & 1) != 0;
            inst.src_count = 2;
            read_literal_operands(code, word_index, &mut inst)?;
            return Ok(inst);
        }
        _ => {}
    }

    if inst.opcode == Opcode::Unsupported {
        set_unsupported(&mut inst, Family::Vopc, opcode, "VOPC opcode is not implemented");
        return Ok(inst);
    }
    inst.src1 = decode_vector_gpr(vsrc1);
    inst.src0 = decode_scalar_source(src0, pc)?;
    inst.src_count = 2;
    read_literal_operands(code, word_index, &mut inst)?;
    Ok(inst)
}

const fn native_vop3_source_count(opcode: Opcode) -> u32 {
    match opcode {
        Opcode::VAddF64
        | Opcode::VMulF64
        | Opcode::VMinF64
        | Opcode::VMaxF64
        | Opcode::VMulLoU32
        | Opcode::VMulHiU32
        | Opcode::VMulLoI32
        | Opcode::VMulHiI32
        | Opcode::VMulI32I24
        | Opcode::VAddNcU16
        | Opcode::VSubNcU16
        | Opcode::VMulLoU16
        | Opcode::VMaxU16
        | Opcode::VMaxI16
        | Opcode::VMinU16
        | Opcode::VMinI16
        | Opcode::VAddNcI16
        | Opcode::VSubNcI16
        | Opcode::VLshlrevB64
        | Opcode::VLshrrevB64
        | Opcode::VAshrrevI64
        | Opcode::VLshlrevB16
        | Opcode::VLshrrevB16
        | Opcode::VAshrrevI16
        | Opcode::VAddI32
        | Opcode::VSubI32
        | Opcode::VSubrevI32
        | Opcode::VPackB32F16
        | Opcode::VReadlaneB32
        | Opcode::VWritelaneB32
        | Opcode::VCvtPkrtzF16F32
        | Opcode::VLdexpF32
        | Opcode::VBfmB32
        | Opcode::VBcntU32B32
        | Opcode::VCvtPknormI16F32
        | Opcode::VCvtPknormU16F32
        | Opcode::VCvtPkU16U32
        | Opcode::VCvtPkI16I32 => 2,
        _ => 3,
    }
}

const fn supports_native_vop3_source_modifiers(opcode: Opcode) -> bool {
    if is_vop1_float_source(opcode)
        || is_vopc_float_compare(opcode)
        || is_native_vop3_f16_ternary(opcode)
    {
        return true;
    }
    matches!(
        opcode,
        Opcode::VCndmaskB32
            | Opcode::VAddF32
            | Opcode::VSubF32
            | Opcode::VSubrevF32
            | Opcode::VMulF32
            | Opcode::VMinF32
            | Opcode::VMaxF32
            | Opcode::VMacF32
            | Opcode::VFmacF32
            | Opcode::VMadF32
            | Opcode::VAddF64
            | Opcode::VMulF64
            | Opcode::VMinF64
            | Opcode::VMaxF64
            | Opcode::VFmaF64
            | Opcode::VFmaF32
            | Opcode::VPackB32F16
            | Opcode::VCubeidF32
            | Opcode::VCubescF32
            | Opcode::VCubetcF32
            | Opcode::VCubemaF32
            | Opcode::VCvtPkrtzF16F32
            | Opcode::VCvtPknormI16F32
            | Opcode::VCvtPknormU16F32
            | Opcode::VMin3F32
            | Opcode::VMax3F32
            | Opcode::VMed3F32
            | Opcode::VLdexpF32
    )
}

const fn supports_native_vop3_result_modifiers(opcode: Opcode) -> bool {
    if is_vop1_float_result(opcode) {
        return true;
    }
    matches!(
        opcode,
        Opcode::VAddF32
            | Opcode::VSubF32
            | Opcode::VSubrevF32
            | Opcode::VMulF32
            | Opcode::VMinF32
            | Opcode::VMaxF32
            | Opcode::VMacF32
            | Opcode::VFmacF32
            | Opcode::VMadF32
            | Opcode::VFmaF32
            | Opcode::VFmaF16
            | Opcode::VMin3F16
            | Opcode::VMax3F16
            | Opcode::VMed3F16
            | Opcode::VCubeidF32
            | Opcode::VCvtPkrtzF16F32
            | Opcode::VLdexpF32
            | Opcode::VMin3F32
            | Opcode::VMax3F32
            | Opcode::VMed3F32
    )
}

const fn supports_native_vop3_clamp(opcode: Opcode) -> bool {
    supports_native_vop3_result_modifiers(opcode)
        || uses_inexact_clamp_control(opcode)
        || matches!(
            opcode,
            Opcode::VMadI16
                | Opcode::VMadU16
                | Opcode::VMin3I16
                | Opcode::VMax3I16
                | Opcode::VMax3U16
                | Opcode::VMed3U16
                | Opcode::VMulHiI32I24
                | Opcode::VMulHiU32U24
        )
}

#[allow(clippy::too_many_arguments)]
const fn has_unsupported_native_vop3_modifiers(
    opcode: Opcode,
    permlane: bool,
    carry_in_out: bool,
    scalar_dst: bool,
    abs: u32,
    op_sel: u32,
    clamp: u32,
    omod: u32,
    neg: u32,
) -> bool {
    let source_modifiers = supports_native_vop3_source_modifiers(opcode);
    let result_modifiers = supports_native_vop3_result_modifiers(opcode);
    let clamp_modifier = supports_native_vop3_clamp(opcode);

    if permlane {
        return abs != 0 || (op_sel & !0x3) != 0 || clamp != 0 || omod != 0 || neg != 0;
    }
    if is_native_vop3_f16_ternary(opcode) {
        return !matches!(opcode, Opcode::VFmaF16) && omod != 0;
    }
    if is_native_vop3_b16_ternary(opcode) {
        return abs != 0 || (clamp != 0 && !clamp_modifier) || omod != 0 || neg != 0;
    }
    if is_native_vop3_b16_binary(opcode) {
        return abs != 0 || clamp != 0 || omod != 0 || neg != 0;
    }
    if carry_in_out || scalar_dst {
        return clamp != 0 || omod != 0 || neg != 0;
    }
    match opcode {
        Opcode::VMulHiI32I24 | Opcode::VMulHiU32U24 => {
            return abs != 0 || op_sel != 0 || omod != 0 || neg != 0;
        }
        Opcode::VLdexpF32 => return (abs & !1) != 0 || op_sel != 0 || (neg & !1) != 0,
        Opcode::VCvtF32Ubyte0
        | Opcode::VCvtF32Ubyte1
        | Opcode::VCvtF32Ubyte2
        | Opcode::VCvtF32Ubyte3 => return op_sel != 0,
        Opcode::VInterpP1llF16 | Opcode::VInterpP2F16 => {
            return abs != 0 || (op_sel & 0x7) != 0 || clamp != 0 || omod != 0 || neg != 0;
        }
        Opcode::VCndmaskB32 => {
            return (abs & !0x3) != 0 || op_sel != 0 || clamp != 0 || omod != 0 || (neg & !0x3) != 0;
        }
        Opcode::VPackB32F16 => {
            return (abs & !0x3) != 0
                || (op_sel & !0x3) != 0
                || clamp != 0
                || omod != 0
                || (neg & !0x3) != 0;
        }
        _ => {}
    }
    if source_modifiers {
        return op_sel != 0 || (omod != 0 && !result_modifiers) || (clamp != 0 && !clamp_modifier);
    }
    if result_modifiers {
        return abs != 0 || op_sel != 0 || neg != 0;
    }
    abs != 0 || op_sel != 0 || clamp != 0 || omod != 0 || neg != 0
}

fn apply_native_vop3_source_modifiers(inst: &mut Instruction, abs: u32, neg: u32) {
    let n = inst.src_count.min(3);
    if n > 0 {
        inst.src0.absolute = (abs & 1) != 0;
        inst.src0.negate = (neg & 1) != 0;
    }
    if n > 1 {
        inst.src1.absolute = ((abs >> 1) & 1) != 0;
        inst.src1.negate = ((neg >> 1) & 1) != 0;
    }
    if n > 2 {
        inst.src2.absolute = ((abs >> 2) & 1) != 0;
        inst.src2.negate = ((neg >> 2) & 1) != 0;
    }
}

fn set_interpolation_attribute(inst: &mut Instruction, attr: u32, chan: u32) {
    inst.src1.kind = OperandKind::IntegerInlineConstant;
    inst.src1.value = attr;
    inst.src1.signed_val = attr as i32;
    inst.src2.kind = OperandKind::IntegerInlineConstant;
    inst.src2.value = chan;
    inst.src2.signed_val = chan as i32;
    inst.src_count = 3;
}

/// Ref: `VectorAluOps.cpp:L1732-L1892`.
pub(crate) fn decode_vop3(
    pc: u32,
    code: &[u32],
    word_index: usize,
) -> Result<Instruction, DecodeError> {
    let word0 = code[word_index];
    let word1 = read_second_word(code, word_index, pc)?;
    let opcode = (word0 >> 16) & 0x3ff;
    let vdst = word0 & 0xff;
    let sdst = (word0 >> 8) & 0x7f;
    let src0 = word1 & 0x1ff;
    let src1 = (word1 >> 9) & 0x1ff;
    let src2 = (word1 >> 18) & 0x1ff;
    let abs = (word0 >> 8) & 0x7;
    let op_sel = (word0 >> 11) & 0xf;
    let clamp = (word0 >> 15) & 0x1;
    let omod = (word1 >> 27) & 0x3;
    let neg = (word1 >> 29) & 0x7;

    let decoded = lookup_vop3_opcode(opcode);
    let mut inst = Instruction {
        pc,
        family: Family::Vop3,
        opcode_id: opcode,
        opcode: decoded,
        ..Instruction::default()
    };
    set_raw_words(&mut inst, code, word_index, 2)?;

    let carry_in_out = (decoded == Opcode::VAddcU32 && opcode == 0x128)
        || (decoded == Opcode::VSubCoCiU32 && opcode == 0x129)
        || (decoded == Opcode::VSubrevCoCiU32 && opcode == 0x12a);
    let vop3b_carry_out = is_vop3b_carry_out(decoded);
    let vop3b_mad_u64 = is_vop3b_mad_u64(decoded);
    let vop3b_uses_sdst = carry_in_out || vop3b_carry_out || vop3b_mad_u64;
    let permlane = is_permlane(decoded);
    let vop3_vopc = is_vop3_encoded_vopc(opcode);
    let compare_exec = vop3_vopc && is_vopc_compare_exec(decoded);
    let scalar_dst = vop3_vopc || uses_scalar_destination(decoded);
    let scalar_modifier_limits = uses_scalar_destination(decoded);

    if has_unsupported_native_vop3_modifiers(
        decoded,
        permlane,
        vop3b_uses_sdst,
        scalar_modifier_limits,
        abs,
        op_sel,
        clamp,
        omod,
        neg,
    ) {
        let reason = if permlane && (op_sel & !0x3) != 0 {
            "VOP3 perm-lane op_sel bits are not implemented"
        } else {
            "VOP3 source modifiers are not implemented"
        };
        set_unsupported(&mut inst, Family::Vop3, opcode, reason);
        return Ok(inst);
    }
    if decoded == Opcode::Unsupported {
        set_unsupported(&mut inst, Family::Vop3, opcode, "VOP3 opcode is not implemented");
        return Ok(inst);
    }
    if decoded == Opcode::VNop {
        inst.dst.kind = OperandKind::Null;
        inst.src_count = 0;
        return Ok(inst);
    }
    if matches!(decoded, Opcode::VInterpP1llF16 | Opcode::VInterpP2F16) {
        inst.dst = decode_vector_gpr(vdst);
        inst.src0 = decode_scalar_source(src1, pc)?;
        set_interpolation_attribute(&mut inst, src0 & 0x3f, (src0 >> 6) & 0x3);
        inst.src1.op_sel = (src0 & 0x100) != 0;
        inst.dst.sdwa_sel = if (op_sel & 0x8) != 0 { 5 } else { 4 };
        return Ok(inst);
    }

    if compare_exec {
        inst.dst.kind = OperandKind::ExecLo;
    } else if scalar_dst {
        inst.dst = decode_scalar_destination(vdst, pc)?;
    } else {
        inst.dst = decode_vector_gpr(vdst);
    }
    inst.src0 = decode_scalar_source(src0, pc)?;
    inst.dst.clamp = supports_native_vop3_clamp(decoded) && clamp != 0;
    inst.dst.omod = if supports_native_vop3_result_modifiers(decoded) {
        omod
    } else {
        0
    };
    if permlane {
        inst.dst.op_sel = (op_sel & 1) != 0;
        inst.dst.op_sel_hi = (op_sel & 2) != 0;
    }

    let native_src_mods = supports_native_vop3_source_modifiers(decoded);
    if vop3_vopc {
        inst.src1 = decode_scalar_source(src1, pc)?;
        inst.src_count = 2;
        if native_src_mods {
            apply_native_vop3_source_modifiers(&mut inst, abs, neg);
        }
        read_literal_operands(code, word_index, &mut inst)?;
        return Ok(inst);
    }
    if is_vop3_encoded_vop1(opcode) {
        inst.src_count = 1;
        if native_src_mods {
            apply_native_vop3_source_modifiers(&mut inst, abs, neg);
        }
        read_literal_operands(code, word_index, &mut inst)?;
        return Ok(inst);
    }
    if carry_in_out || vop3b_mad_u64 {
        inst.dst2 = decode_scalar_destination(sdst, pc)?;
        inst.src1 = decode_scalar_source(src1, pc)?;
        inst.src2 = decode_scalar_source(src2, pc)?;
        inst.src_count = 3;
        read_literal_operands(code, word_index, &mut inst)?;
        return Ok(inst);
    }
    if vop3b_carry_out {
        inst.dst2 = decode_scalar_destination(sdst, pc)?;
        inst.src1 = decode_scalar_source(src1, pc)?;
        inst.src_count = 2;
        read_literal_operands(code, word_index, &mut inst)?;
        return Ok(inst);
    }
    if is_vop3_encoded_vop2(opcode) {
        inst.src1 = decode_scalar_source(src1, pc)?;
        if decoded == Opcode::VCndmaskB32 {
            inst.src2 = decode_scalar_source(src2, pc)?;
            inst.src_count = 3;
        } else {
            inst.src_count = 2;
        }
        if native_src_mods {
            apply_native_vop3_source_modifiers(&mut inst, abs, neg);
        }
        read_literal_operands(code, word_index, &mut inst)?;
        return Ok(inst);
    }

    inst.src1 = decode_scalar_source(src1, pc)?;
    inst.src_count = native_vop3_source_count(decoded);
    if inst.src_count > 2 {
        inst.src2 = decode_scalar_source(src2, pc)?;
    }

    if is_native_vop3_f16_ternary(decoded) {
        for (i, src) in [&mut inst.src0, &mut inst.src1, &mut inst.src2]
            .into_iter()
            .enumerate()
        {
            src.op_sel = ((op_sel >> i) & 1) != 0;
            src.op_sel_hi = true;
            src.negate = ((neg >> i) & 1) != 0;
            src.absolute = ((abs >> i) & 1) != 0;
        }
        inst.dst.sdwa_sel = if (op_sel & 0x8) != 0 { 5 } else { 4 };
    } else if is_native_vop3_b16_ternary(decoded) {
        for (i, src) in [&mut inst.src0, &mut inst.src1, &mut inst.src2]
            .into_iter()
            .enumerate()
        {
            src.op_sel = ((op_sel >> i) & 1) != 0;
        }
        inst.dst.sdwa_sel = if (op_sel & 0x8) != 0 { 5 } else { 4 };
    } else if is_native_vop3_b16_binary(decoded) {
        inst.src0.op_sel = (op_sel & 1) != 0;
        inst.src1.op_sel = (op_sel & 2) != 0;
        inst.dst.sdwa_sel = if (op_sel & 0x8) != 0 { 5 } else { 4 };
    } else if decoded == Opcode::VPackB32F16 {
        inst.src0.op_sel = (op_sel & 1) != 0;
        inst.src1.op_sel = (op_sel & 2) != 0;
        inst.src0.negate = (neg & 1) != 0;
        inst.src1.negate = (neg & 2) != 0;
        inst.src0.absolute = (abs & 1) != 0;
        inst.src1.absolute = (abs & 2) != 0;
    } else if native_src_mods {
        apply_native_vop3_source_modifiers(&mut inst, abs, neg);
    }
    read_literal_operands(code, word_index, &mut inst)?;
    Ok(inst)
}

const fn vop3p_source_count(opcode: Opcode) -> u32 {
    match opcode {
        Opcode::VPkMulLoU16
        | Opcode::VPkAddI16
        | Opcode::VPkSubI16
        | Opcode::VPkLshlrevB16
        | Opcode::VPkLshrrevB16
        | Opcode::VPkAshrrevI16
        | Opcode::VPkMaxI16
        | Opcode::VPkMinI16
        | Opcode::VPkAddU16
        | Opcode::VPkSubU16
        | Opcode::VPkMaxU16
        | Opcode::VPkMinU16
        | Opcode::VPkAddF16
        | Opcode::VPkMulF16
        | Opcode::VPkMinF16
        | Opcode::VPkMaxF16 => 2,
        _ => 3,
    }
}

const fn is_packed_vop3p_f16(opcode: Opcode) -> bool {
    matches!(
        opcode,
        Opcode::VPkAddF16
            | Opcode::VPkMulF16
            | Opcode::VPkMinF16
            | Opcode::VPkMaxF16
            | Opcode::VPkFmaF16
    )
}

const fn is_mad_mix_f16(opcode: Opcode) -> bool {
    matches!(opcode, Opcode::VMadMixloF16 | Opcode::VMadMixhiF16)
}

/// Ref: `VectorAluOps.cpp:L1894-L1948`.
pub(crate) fn decode_vop3p(
    pc: u32,
    code: &[u32],
    word_index: usize,
) -> Result<Instruction, DecodeError> {
    let word0 = code[word_index];
    let word1 = read_second_word(code, word_index, pc)?;
    let opcode = (word0 >> 16) & 0x7f;
    let vdst = word0 & 0xff;
    let neg_hi = (word0 >> 8) & 0x7;
    let op_sel = (word0 >> 11) & 0x7;
    let op_sel_hi_2 = (word0 >> 14) & 0x1;
    let clamp = (word0 >> 15) & 0x1;
    let src0 = word1 & 0x1ff;
    let src1 = (word1 >> 9) & 0x1ff;
    let src2 = (word1 >> 18) & 0x1ff;
    let op_sel_hi = ((word1 >> 27) & 0x3) | (op_sel_hi_2 << 2);
    let neg = (word1 >> 29) & 0x7;

    let decoded = lookup_vop3p(opcode);
    let mut inst = Instruction {
        pc,
        family: Family::Vop3p,
        opcode_id: opcode,
        opcode: decoded,
        ..Instruction::default()
    };
    set_raw_words(&mut inst, code, word_index, 2)?;

    if decoded == Opcode::Unsupported {
        set_unsupported(&mut inst, Family::Vop3p, opcode, "VOP3P opcode is not implemented");
        return Ok(inst);
    }

    inst.src_count = vop3p_source_count(decoded);
    inst.dst = decode_vector_gpr(vdst);
    inst.src0 = decode_scalar_source(src0, pc)?;
    inst.src1 = decode_scalar_source(src1, pc)?;
    if inst.src_count > 2 {
        inst.src2 = decode_scalar_source(src2, pc)?;
    }

    if decoded == Opcode::VFmaF32 || is_mad_mix_f16(decoded) || is_packed_vop3p_f16(decoded) {
        inst.dst.clamp = clamp != 0;
    } else if clamp != 0 {
        set_unsupported(
            &mut inst,
            Family::Vop3p,
            opcode,
            "VOP3P integer clamp is not implemented",
        );
        return Ok(inst);
    }

    for (i, src) in [&mut inst.src0, &mut inst.src1, &mut inst.src2]
        .into_iter()
        .enumerate()
    {
        src.op_sel = ((op_sel >> i) & 1) != 0;
        src.op_sel_hi = ((op_sel_hi >> i) & 1) != 0;
        src.negate = ((neg >> i) & 1) != 0;
        src.negate_hi = ((neg_hi >> i) & 1) != 0;
    }

    if matches!(
        decoded,
        Opcode::VMadMixloF16 | Opcode::VMadMixhiF16 | Opcode::VFmaF32
    ) {
        for src in [&mut inst.src0, &mut inst.src1, &mut inst.src2] {
            src.absolute = src.negate_hi;
            src.negate_hi = false;
        }
        if decoded == Opcode::VMadMixloF16 {
            inst.dst.sdwa_sel = 4;
        } else if decoded == Opcode::VMadMixhiF16 {
            inst.dst.sdwa_sel = 5;
        }
    }
    read_literal_operands(code, word_index, &mut inst)?;
    Ok(inst)
}

/// Ref: `VectorAluOps.cpp:L1950-L1979`.
pub(crate) fn decode_vintrp(
    pc: u32,
    code: &[u32],
    word_index: usize,
) -> Result<Instruction, DecodeError> {
    let word = code[word_index];
    let opcode = (word >> 16) & 0x3;
    let vdst = (word >> 18) & 0xff;
    let attr = (word >> 10) & 0x3f;
    let chan = (word >> 8) & 0x3;
    let vsrc = word & 0xff;

    let decoded = lookup_vintrp(opcode);
    let mut inst = Instruction {
        pc,
        word_count: 1,
        family: Family::Vintrp,
        opcode_id: opcode,
        opcode: decoded,
        ..Instruction::default()
    };
    set_raw_words(&mut inst, code, word_index, 1)?;
    if decoded == Opcode::Unsupported {
        set_unsupported(&mut inst, Family::Vintrp, opcode, "VINTRP opcode is not implemented");
        return Ok(inst);
    }

    inst.dst = decode_vector_gpr(vdst);
    if decoded == Opcode::VInterpMovF32 {
        inst.src0.kind = OperandKind::IntegerInlineConstant;
        inst.src0.value = vsrc & 0x3;
        inst.src0.signed_val = inst.src0.value as i32;
    } else {
        inst.src0 = decode_vector_gpr(vsrc);
    }
    set_interpolation_attribute(&mut inst, attr, chan);
    Ok(inst)
}
