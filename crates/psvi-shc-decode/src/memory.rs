// GPL-2.0-only. Ported from KytyPS5:
// src/graphics/shader/recompiler/frontend/decode/MemoryOps.cpp

use crate::{
    DecodeError, Family, Instruction, Opcode, decode_scalar_destination, decode_scalar_source,
    decode_vector_gpr, set_raw_words, set_unsupported,
};

#[derive(Clone, Copy)]
struct MemoryOpcodeInfo {
    decoded: Opcode,
    data_dwords: u32,
    data_bits: u32,
    data_signed: bool,
    typed: bool,
    formatted: bool,
    data_components: u32,
}

const fn mem(decoded: Opcode, data_dwords: u32, data_bits: u32) -> MemoryOpcodeInfo {
    MemoryOpcodeInfo {
        decoded,
        data_dwords,
        data_bits,
        data_signed: false,
        typed: false,
        formatted: false,
        data_components: 0,
    }
}

const fn mem_signed(decoded: Opcode, data_dwords: u32, data_bits: u32) -> MemoryOpcodeInfo {
    MemoryOpcodeInfo {
        data_signed: true,
        ..mem(decoded, data_dwords, data_bits)
    }
}

const fn mem_fmt(
    decoded: Opcode,
    data_dwords: u32,
    data_bits: u32,
    typed: bool,
    data_components: u32,
) -> MemoryOpcodeInfo {
    MemoryOpcodeInfo {
        decoded,
        data_dwords,
        data_bits,
        data_signed: false,
        typed,
        formatted: true,
        data_components,
    }
}

/// Ref: `MemoryOps.cpp:L19-L26`.
const fn lookup_smem(enc: u32) -> Option<MemoryOpcodeInfo> {
    Some(match enc {
        0x00 => mem(Opcode::SLoadDword, 1, 32),
        0x01 => mem(Opcode::SLoadDwordx2, 2, 32),
        0x02 => mem(Opcode::SLoadDwordx4, 4, 32),
        0x03 => mem(Opcode::SLoadDwordx8, 8, 32),
        0x04 => mem(Opcode::SLoadDwordx16, 16, 32),
        0x08 => mem(Opcode::SBufferLoadDword, 1, 32),
        0x09 => mem(Opcode::SBufferLoadDwordx2, 2, 32),
        0x0a => mem(Opcode::SBufferLoadDwordx4, 4, 32),
        0x0b => mem(Opcode::SBufferLoadDwordx8, 8, 32),
        0x0c => mem(Opcode::SBufferLoadDwordx16, 16, 32),
        0x20 => mem(Opcode::SDcacheInv, 0, 0),
        0x25 => mem(Opcode::SMemrealtime, 2, 32),
        _ => return None,
    })
}

/// Ref: `MemoryOps.cpp:L28-L89`.
const fn lookup_mubuf(enc: u32) -> Option<MemoryOpcodeInfo> {
    Some(match enc {
        0x00 => mem_fmt(Opcode::BufferLoadFormatX, 1, 32, false, 0),
        0x01 => mem_fmt(Opcode::BufferLoadFormatXy, 2, 32, false, 0),
        0x02 => mem_fmt(Opcode::BufferLoadFormatXyz, 3, 32, false, 0),
        0x03 => mem_fmt(Opcode::BufferLoadFormatXyzw, 4, 32, false, 0),
        0x04 => mem_fmt(Opcode::BufferStoreFormatX, 1, 32, false, 0),
        0x05 => mem_fmt(Opcode::BufferStoreFormatXy, 2, 32, false, 0),
        0x06 => mem_fmt(Opcode::BufferStoreFormatXyz, 3, 32, false, 0),
        0x07 => mem_fmt(Opcode::BufferStoreFormatXyzw, 4, 32, false, 0),
        0x08 => mem(Opcode::BufferLoadUbyte, 1, 8),
        0x09 => mem_signed(Opcode::BufferLoadSbyte, 1, 8),
        0x0a => mem(Opcode::BufferLoadUshort, 1, 16),
        0x0b => mem_signed(Opcode::BufferLoadSshort, 1, 16),
        0x0c => mem(Opcode::BufferLoadDword, 1, 32),
        0x0d => mem(Opcode::BufferLoadDwordx2, 2, 32),
        0x0e => mem(Opcode::BufferLoadDwordx4, 4, 32),
        0x0f => mem(Opcode::BufferLoadDwordx3, 3, 32),
        0x18 => mem(Opcode::BufferStoreByte, 1, 8),
        0x19 => mem(Opcode::BufferStoreByteD16Hi, 1, 8),
        0x1a => mem(Opcode::BufferStoreShort, 1, 16),
        0x1b => mem(Opcode::BufferStoreShortD16Hi, 1, 16),
        0x1c => mem(Opcode::BufferStoreDword, 1, 32),
        0x1d => mem(Opcode::BufferStoreDwordx2, 2, 32),
        0x1e => mem(Opcode::BufferStoreDwordx4, 4, 32),
        0x1f => mem(Opcode::BufferStoreDwordx3, 3, 32),
        0x20 => mem(Opcode::BufferLoadUbyteD16, 1, 8),
        0x21 => mem(Opcode::BufferLoadUbyteD16Hi, 1, 8),
        0x22 => mem_signed(Opcode::BufferLoadSbyteD16, 1, 8),
        0x23 => mem_signed(Opcode::BufferLoadSbyteD16Hi, 1, 8),
        0x24 => mem(Opcode::BufferLoadShortD16, 1, 16),
        0x25 => mem(Opcode::BufferLoadShortD16Hi, 1, 16),
        0x26 => mem_fmt(Opcode::BufferLoadFormatD16HiX, 1, 16, false, 0),
        0x27 => mem_fmt(Opcode::BufferStoreFormatD16HiX, 1, 16, false, 0),
        0x30 => mem(Opcode::BufferAtomicSwap, 1, 32),
        0x31 => mem(Opcode::BufferAtomicCmpswap, 1, 32),
        0x32 => mem(Opcode::BufferAtomicAdd, 1, 32),
        0x33 => mem(Opcode::BufferAtomicSub, 1, 32),
        0x35 => mem(Opcode::BufferAtomicSmin, 1, 32),
        0x36 => mem(Opcode::BufferAtomicUmin, 1, 32),
        0x37 => mem(Opcode::BufferAtomicSmax, 1, 32),
        0x38 => mem(Opcode::BufferAtomicUmax, 1, 32),
        0x39 => mem(Opcode::BufferAtomicAnd, 1, 32),
        0x3a => mem(Opcode::BufferAtomicOr, 1, 32),
        0x3b => mem(Opcode::BufferAtomicXor, 1, 32),
        0x3f => mem(Opcode::BufferAtomicFmin, 1, 32),
        0x40 => mem(Opcode::BufferAtomicFmax, 1, 32),
        0x50 => mem(Opcode::BufferAtomicSwapX2, 2, 32),
        0x52 => mem(Opcode::BufferAtomicAddX2, 2, 32),
        0x56 => mem(Opcode::BufferAtomicUminX2, 2, 32),
        0x59 => mem(Opcode::BufferAtomicAndX2, 2, 32),
        0x5a => mem(Opcode::BufferAtomicOrX2, 2, 32),
        0x71 => mem(Opcode::BufferGl0Inv, 0, 0),
        0x72 => mem(Opcode::BufferGl1Inv, 0, 0),
        0x80 => mem_fmt(Opcode::BufferLoadFormatD16X, 1, 16, false, 0),
        0x81 => mem_fmt(Opcode::BufferLoadFormatD16Xy, 1, 16, false, 2),
        0x82 => mem_fmt(Opcode::BufferLoadFormatD16Xyz, 2, 16, false, 3),
        0x83 => mem_fmt(Opcode::BufferLoadFormatD16Xyzw, 2, 16, false, 4),
        0x84 => mem_fmt(Opcode::BufferStoreFormatD16X, 1, 16, false, 0),
        0x85 => mem_fmt(Opcode::BufferStoreFormatD16Xy, 1, 16, false, 2),
        0x86 => mem_fmt(Opcode::BufferStoreFormatD16Xyz, 2, 16, false, 3),
        0x87 => mem_fmt(Opcode::BufferStoreFormatD16Xyzw, 2, 16, false, 4),
        _ => return None,
    })
}

/// Ref: `MemoryOps.cpp:L91-L100`.
const fn lookup_mtbuf(enc: u32) -> Option<MemoryOpcodeInfo> {
    Some(match enc {
        0x00 => mem_fmt(Opcode::TbufferLoadFormatX, 1, 32, true, 0),
        0x01 => mem_fmt(Opcode::TbufferLoadFormatXy, 2, 32, true, 0),
        0x02 => mem_fmt(Opcode::TbufferLoadFormatXyz, 3, 32, true, 0),
        0x03 => mem_fmt(Opcode::TbufferLoadFormatXyzw, 4, 32, true, 0),
        0x04 => mem_fmt(Opcode::TbufferStoreFormatX, 1, 32, true, 0),
        0x05 => mem_fmt(Opcode::TbufferStoreFormatXy, 2, 32, true, 0),
        0x06 => mem_fmt(Opcode::TbufferStoreFormatXyz, 3, 32, true, 0),
        0x07 => mem_fmt(Opcode::TbufferStoreFormatXyzw, 4, 32, true, 0),
        _ => return None,
    })
}

/// Ref: `MemoryOps.cpp:L102-L111`.
const fn lookup_flat(enc: u32) -> Option<MemoryOpcodeInfo> {
    Some(match enc {
        0x08 => mem(Opcode::FlatLoadUbyte, 1, 8),
        0x09 => mem_signed(Opcode::FlatLoadSbyte, 1, 8),
        0x0a => mem(Opcode::FlatLoadUshort, 1, 16),
        0x0b => mem_signed(Opcode::FlatLoadSshort, 1, 16),
        0x0c => mem(Opcode::FlatLoadDword, 1, 32),
        0x0d => mem(Opcode::FlatLoadDwordx2, 2, 32),
        0x0e => mem(Opcode::FlatLoadDwordx4, 4, 32),
        0x0f => mem(Opcode::FlatLoadDwordx3, 3, 32),
        0x18 => mem(Opcode::FlatStoreByte, 1, 8),
        0x1a => mem(Opcode::FlatStoreShort, 1, 16),
        0x1c => mem(Opcode::FlatStoreDword, 1, 32),
        0x1d => mem(Opcode::FlatStoreDwordx2, 2, 32),
        0x1e => mem(Opcode::FlatStoreDwordx4, 4, 32),
        0x1f => mem(Opcode::FlatStoreDwordx3, 3, 32),
        0x24 => mem(Opcode::FlatLoadShortD16, 1, 16),
        0x25 => mem(Opcode::FlatLoadShortD16Hi, 1, 16),
        _ => return None,
    })
}

/// Ref: `MemoryOps.cpp:L113-L151`.
const fn lookup_ds(enc: u32) -> Option<MemoryOpcodeInfo> {
    Some(match enc {
        0x00 => mem(Opcode::DsAddU32, 1, 32),
        0x01 => mem(Opcode::DsSubU32, 1, 32),
        0x03 => mem(Opcode::DsIncU32, 1, 32),
        0x04 => mem(Opcode::DsDecU32, 1, 32),
        0x05 => mem(Opcode::DsMinI32, 1, 32),
        0x06 => mem(Opcode::DsMaxI32, 1, 32),
        0x07 => mem(Opcode::DsMinU32, 1, 32),
        0x08 => mem(Opcode::DsMaxU32, 1, 32),
        0x09 => mem(Opcode::DsAndB32, 1, 32),
        0x0a => mem(Opcode::DsOrB32, 1, 32),
        0x0b => mem(Opcode::DsXorB32, 1, 32),
        0x0c => mem(Opcode::DsMskorB32, 1, 32),
        0x0d => mem(Opcode::DsWriteB32, 1, 32),
        0x0e => mem(Opcode::DsWrite2B32, 2, 32),
        0x0f => mem(Opcode::DsWrite2St64B32, 2, 32),
        0x12 => mem(Opcode::DsMinF32, 1, 32),
        0x13 => mem(Opcode::DsMaxF32, 1, 32),
        0x1e => mem(Opcode::DsWriteB8, 1, 8),
        0x1f => mem(Opcode::DsWriteB16, 1, 16),
        0x20 => mem(Opcode::DsAddRtnU32, 1, 32),
        0x21 => mem(Opcode::DsSubRtnU32, 1, 32),
        0x23 => mem(Opcode::DsIncRtnU32, 1, 32),
        0x24 => mem(Opcode::DsDecRtnU32, 1, 32),
        0x25 => mem(Opcode::DsMinRtnI32, 1, 32),
        0x26 => mem(Opcode::DsMaxRtnI32, 1, 32),
        0x27 => mem(Opcode::DsMinRtnU32, 1, 32),
        0x28 => mem(Opcode::DsMaxRtnU32, 1, 32),
        0x29 => mem(Opcode::DsAndRtnB32, 1, 32),
        0x2a => mem(Opcode::DsOrRtnB32, 1, 32),
        0x2b => mem(Opcode::DsXorRtnB32, 1, 32),
        0x2d => mem(Opcode::DsWrxchgRtnB32, 1, 32),
        0x30 => mem(Opcode::DsCmpstRtnB32, 1, 32),
        0x35 => mem(Opcode::DsSwizzleB32, 1, 32),
        0x36 => mem(Opcode::DsReadB32, 1, 32),
        0x37 => mem(Opcode::DsRead2B32, 2, 32),
        0x38 => mem(Opcode::DsRead2St64B32, 2, 32),
        0x39 => mem_signed(Opcode::DsReadI8, 1, 8),
        0x3a => mem(Opcode::DsReadU8, 1, 8),
        0x3b => mem_signed(Opcode::DsReadI16, 1, 16),
        0x3c => mem(Opcode::DsReadU16, 1, 16),
        0x3d => mem(Opcode::DsConsume, 1, 32),
        0x3e => mem(Opcode::DsAppend, 1, 32),
        0x3f => mem(Opcode::DsOrderedCount, 1, 32),
        0x40 => mem(Opcode::DsAddU64, 2, 32),
        0x4a => mem(Opcode::DsOrB64, 2, 32),
        0x4d => mem(Opcode::DsWriteB64, 2, 32),
        0x4e => mem(Opcode::DsWrite2B64, 4, 32),
        0x4f => mem(Opcode::DsWrite2St64B64, 4, 32),
        0x68 => mem(Opcode::DsMaxRtnU64, 2, 32),
        0x70 => mem(Opcode::DsCmpstRtnB64, 2, 32),
        0x76 => mem(Opcode::DsReadB64, 2, 32),
        0x77 => mem(Opcode::DsRead2B64, 4, 32),
        0x78 => mem(Opcode::DsRead2St64B64, 4, 32),
        0xa0 => mem(Opcode::DsWriteB8D16Hi, 1, 8),
        0xa1 => mem(Opcode::DsWriteB16D16Hi, 1, 16),
        0xa6 => mem(Opcode::DsReadU16D16, 1, 16),
        0xa7 => mem(Opcode::DsReadU16D16Hi, 1, 16),
        0xb0 => mem(Opcode::DsWriteAddtidB32, 1, 32),
        0xb1 => mem(Opcode::DsReadAddtidB32, 1, 32),
        0xb2 => mem(Opcode::DsPermuteB32, 1, 32),
        0xb3 => mem(Opcode::DsBpermuteB32, 1, 32),
        0xde => mem(Opcode::DsWriteB96, 3, 32),
        0xdf => mem(Opcode::DsWriteB128, 4, 32),
        0xe1 => mem(Opcode::DsBvhStackPush8Pop1RtnB32, 1, 32),
        0xfe => mem(Opcode::DsReadB96, 3, 32),
        0xff => mem(Opcode::DsReadB128, 4, 32),
        _ => return None,
    })
}

const fn sign_extend_u32(value: u32, bits: u32) -> u32 {
    if bits == 0 || bits >= 32 {
        return value;
    }
    let sign = 1u32 << (bits - 1);
    (value ^ sign).wrapping_sub(sign)
}

fn apply_memory_info(inst: &mut Instruction, info: Option<MemoryOpcodeInfo>) {
    match info {
        None => inst.opcode = Opcode::Unsupported,
        Some(info) => {
            inst.opcode = info.decoded;
            inst.data_dwords = info.data_dwords;
            inst.data_bits = info.data_bits;
            inst.data_signed = info.data_signed;
            inst.typed = info.typed;
            inst.formatted = info.formatted;
            inst.data_components = info.data_components;
        }
    }
}

/// Ref: `MemoryOps.cpp:L183-L199`.
pub const fn is_ds_write_opcode(opcode: Opcode) -> bool {
    matches!(
        opcode,
        Opcode::DsWriteB8
            | Opcode::DsWriteB16
            | Opcode::DsWriteB8D16Hi
            | Opcode::DsWriteB16D16Hi
            | Opcode::DsWrite2B32
            | Opcode::DsWrite2St64B32
            | Opcode::DsWrite2B64
            | Opcode::DsWrite2St64B64
            | Opcode::DsWriteB32
            | Opcode::DsWriteB64
            | Opcode::DsWriteB96
            | Opcode::DsWriteB128
    )
}

const fn is_ds_atomic_opcode(opcode: Opcode) -> bool {
    matches!(
        opcode,
        Opcode::DsAddU32
            | Opcode::DsAddU64
            | Opcode::DsAddRtnU32
            | Opcode::DsSubU32
            | Opcode::DsSubRtnU32
            | Opcode::DsIncU32
            | Opcode::DsIncRtnU32
            | Opcode::DsDecU32
            | Opcode::DsDecRtnU32
            | Opcode::DsMinI32
            | Opcode::DsMinRtnI32
            | Opcode::DsMaxI32
            | Opcode::DsMaxRtnI32
            | Opcode::DsMinU32
            | Opcode::DsMinRtnU32
            | Opcode::DsMaxU32
            | Opcode::DsMaxRtnU32
            | Opcode::DsMaxRtnU64
            | Opcode::DsCmpstRtnB32
            | Opcode::DsCmpstRtnB64
            | Opcode::DsAndB32
            | Opcode::DsAndRtnB32
            | Opcode::DsOrB32
            | Opcode::DsOrB64
            | Opcode::DsOrRtnB32
            | Opcode::DsXorB32
            | Opcode::DsXorRtnB32
            | Opcode::DsMskorB32
            | Opcode::DsWrxchgRtnB32
    )
}

const fn ds_source_count(opcode: Opcode) -> u32 {
    match opcode {
        Opcode::DsBvhStackPush8Pop1RtnB32
        | Opcode::DsWrite2B32
        | Opcode::DsWrite2St64B32
        | Opcode::DsWrite2B64
        | Opcode::DsWrite2St64B64
        | Opcode::DsCmpstRtnB32
        | Opcode::DsCmpstRtnB64
        | Opcode::DsMskorB32 => 3,
        Opcode::DsMinF32 | Opcode::DsMaxF32 | Opcode::DsPermuteB32 | Opcode::DsBpermuteB32 => 2,
        Opcode::DsReadAddtidB32 | Opcode::DsConsume | Opcode::DsAppend => 0,
        Opcode::DsOrderedCount => 1,
        _ => {
            if is_ds_write_opcode(opcode) || is_ds_atomic_opcode(opcode) {
                2
            } else {
                1
            }
        }
    }
}

const fn is_flat_store_opcode(opcode: Opcode) -> bool {
    matches!(
        opcode,
        Opcode::FlatStoreByte
            | Opcode::FlatStoreShort
            | Opcode::FlatStoreDword
            | Opcode::FlatStoreDwordx2
            | Opcode::FlatStoreDwordx3
            | Opcode::FlatStoreDwordx4
    )
}

fn read_two_words(code: &[u32], word_index: usize, pc: u32) -> Result<(u32, u32), DecodeError> {
    let avail = code.len().saturating_sub(word_index);
    if avail < 2 {
        return Err(DecodeError::Truncated {
            pc,
            needed: 2,
            available: avail,
        });
    }
    Ok((code[word_index], code[word_index + 1]))
}

/// Ref: `MemoryOps.cpp:L274-L309`.
pub(crate) fn decode_smem(
    pc: u32,
    code: &[u32],
    word_index: usize,
) -> Result<Instruction, DecodeError> {
    let (word0, word1) = read_two_words(code, word_index, pc)?;
    let opcode = (word0 >> 18) & 0xff;
    let sdst = (word0 >> 6) & 0x7f;
    let sbase = word0 & 0x3f;
    let soffset = (word1 >> 25) & 0x7f;

    let mut inst = Instruction {
        pc,
        word_count: 2,
        offset: sign_extend_u32(word1 & 0x1f_ffff, 21),
        glc: ((word0 >> 16) & 1) != 0,
        family: Family::Smem,
        opcode_id: opcode,
        ..Instruction::default()
    };
    apply_memory_info(&mut inst, lookup_smem(opcode));
    set_raw_words(&mut inst, code, word_index, 2)?;
    if inst.opcode == Opcode::Unsupported {
        set_unsupported(&mut inst, Family::Smem, opcode, "SMEM opcode is not implemented");
    }
    if inst.opcode == Opcode::SDcacheInv {
        return Ok(inst);
    }

    inst.dst = decode_scalar_destination(sdst, pc)?;
    if inst.opcode == Opcode::SMemrealtime {
        inst.src_count = 0;
        return Ok(inst);
    }
    // SMEM encodes SBASE in SGPR pairs. Scalar-buffer loads still use the same
    // pair index; their descriptor operand consumes four SGPRs from that base.
    inst.src0 = decode_scalar_source(sbase * 2, pc)?;
    inst.src1 = decode_scalar_source(soffset, pc)?;
    inst.src_count = 2;
    Ok(inst)
}

/// Ref: `MemoryOps.cpp:L311-L359`.
pub(crate) fn decode_mubuf(
    pc: u32,
    code: &[u32],
    word_index: usize,
) -> Result<Instruction, DecodeError> {
    let (word0, word1) = read_two_words(code, word_index, pc)?;
    let opcode = ((word0 >> 18) & 0x7f) | (((word0 >> 25) & 1) << 7);
    let vdata = (word1 >> 8) & 0xff;
    let vaddr = word1 & 0xff;
    let srsrc = (word1 >> 16) & 0x1f;
    let soffset = (word1 >> 24) & 0xff;

    let mut inst = Instruction {
        pc,
        word_count: 2,
        offset: word0 & 0xfff,
        idxen: ((word0 >> 13) & 1) != 0,
        offen: ((word0 >> 12) & 1) != 0,
        glc: ((word0 >> 14) & 1) != 0,
        dlc: ((word0 >> 15) & 1) != 0,
        slc: ((word1 >> 22) & 1) != 0,
        family: Family::Mubuf,
        opcode_id: opcode,
        ..Instruction::default()
    };
    apply_memory_info(&mut inst, lookup_mubuf(opcode));
    set_raw_words(&mut inst, code, word_index, 2)?;
    if inst.opcode == Opcode::Unsupported {
        set_unsupported(&mut inst, Family::Mubuf, opcode, "MUBUF opcode is not implemented");
    }
    if matches!(inst.opcode, Opcode::BufferGl0Inv | Opcode::BufferGl1Inv) {
        return Ok(inst);
    }

    inst.dst = decode_vector_gpr(vdata);
    match inst.opcode {
        Opcode::BufferLoadUbyteD16 | Opcode::BufferLoadSbyteD16 | Opcode::BufferLoadShortD16 => {
            inst.dst.sdwa_sel = 4;
        }
        Opcode::BufferLoadUbyteD16Hi
        | Opcode::BufferLoadSbyteD16Hi
        | Opcode::BufferLoadShortD16Hi
        | Opcode::BufferLoadFormatD16HiX
        | Opcode::BufferStoreShortD16Hi
        | Opcode::BufferStoreFormatD16HiX => {
            inst.dst.sdwa_sel = 5;
        }
        Opcode::BufferStoreByteD16Hi => {
            inst.dst.sdwa_sel = 2;
        }
        _ => {}
    }
    inst.src0 = decode_vector_gpr(vaddr);
    inst.src1 = decode_scalar_source(srsrc * 4, pc)?;
    inst.src2 = decode_scalar_source(soffset, pc)?;
    inst.src_count = 3;
    Ok(inst)
}

/// Ref: `MemoryOps.cpp:L361-L397`.
pub(crate) fn decode_mtbuf(
    pc: u32,
    code: &[u32],
    word_index: usize,
) -> Result<Instruction, DecodeError> {
    let (word0, word1) = read_two_words(code, word_index, pc)?;
    let opcode = ((word0 >> 16) & 0x7) | (((word1 >> 21) & 1) << 3);
    let dfmt = (word0 >> 19) & 0xf;
    let nfmt = (word0 >> 23) & 0x7;
    let vdata = (word1 >> 8) & 0xff;
    let vaddr = word1 & 0xff;
    let srsrc = (word1 >> 16) & 0x1f;
    let soffset = (word1 >> 24) & 0xff;

    let mut inst = Instruction {
        pc,
        word_count: 2,
        offset: word0 & 0xfff,
        idxen: ((word0 >> 13) & 1) != 0,
        offen: ((word0 >> 12) & 1) != 0,
        glc: ((word0 >> 14) & 1) != 0,
        dlc: ((word0 >> 15) & 1) != 0,
        slc: ((word1 >> 22) & 1) != 0,
        family: Family::Mtbuf,
        opcode_id: opcode,
        data_format: dfmt,
        number_format: nfmt,
        ..Instruction::default()
    };
    apply_memory_info(&mut inst, lookup_mtbuf(opcode));
    set_raw_words(&mut inst, code, word_index, 2)?;
    if inst.opcode == Opcode::Unsupported {
        set_unsupported(&mut inst, Family::Mtbuf, opcode, "MTBUF opcode is not implemented");
    }

    inst.dst = decode_vector_gpr(vdata);
    inst.src0 = decode_vector_gpr(vaddr);
    inst.src1 = decode_scalar_source(srsrc * 4, pc)?;
    inst.src2 = decode_scalar_source(soffset, pc)?;
    inst.src_count = 3;
    Ok(inst)
}

/// Ref: `MemoryOps.cpp:L399-L449`.
pub(crate) fn decode_flat(
    pc: u32,
    code: &[u32],
    word_index: usize,
) -> Result<Instruction, DecodeError> {
    let (word0, word1) = read_two_words(code, word_index, pc)?;
    let offset = word0 & 0xfff;
    let lds = (word0 >> 13) & 1;
    let seg = (word0 >> 14) & 0x3;
    let opcode = (word0 >> 18) & 0x7f;
    let vdst = (word1 >> 24) & 0xff;
    let saddr = (word1 >> 16) & 0x7f;
    let data = (word1 >> 8) & 0xff;
    let addr = word1 & 0xff;

    let mut inst = Instruction {
        pc,
        word_count: 2,
        offset: if seg == 0 {
            offset & 0x7ff
        } else {
            sign_extend_u32(offset, 12)
        },
        dlc: ((word0 >> 12) & 1) != 0,
        glc: ((word0 >> 16) & 1) != 0,
        slc: ((word0 >> 17) & 1) != 0,
        family: Family::Flat,
        opcode_id: opcode,
        memory_segment: seg,
        ..Instruction::default()
    };
    apply_memory_info(&mut inst, lookup_flat(opcode));
    set_raw_words(&mut inst, code, word_index, 2)?;

    if lds != 0 || inst.glc || (inst.slc && !is_flat_store_opcode(inst.opcode)) || seg == 3 {
        set_unsupported(
            &mut inst,
            Family::Flat,
            opcode,
            "FLAT modifiers or segment are not implemented",
        );
        return Ok(inst);
    }
    if inst.opcode == Opcode::Unsupported {
        set_unsupported(&mut inst, Family::Flat, opcode, "FLAT opcode is not implemented");
        return Ok(inst);
    }

    inst.dst = decode_vector_gpr(if is_flat_store_opcode(inst.opcode) {
        data
    } else {
        vdst
    });
    if matches!(
        inst.opcode,
        Opcode::FlatLoadShortD16 | Opcode::FlatLoadShortD16Hi
    ) {
        inst.dst.sdwa_sel = if inst.opcode == Opcode::FlatLoadShortD16Hi {
            5
        } else {
            4
        };
    }
    inst.src0 = decode_vector_gpr(addr);
    if seg == 0 || saddr == 0x7d || saddr == 0x7f {
        inst.src1 = decode_vector_gpr(addr.wrapping_add(1));
    } else {
        inst.src1 = decode_scalar_source(saddr, pc)?;
    }
    inst.src_count = 2;
    Ok(inst)
}

/// Ref: `MemoryOps.cpp:L451-L542`.
pub(crate) fn decode_ds(
    pc: u32,
    code: &[u32],
    word_index: usize,
) -> Result<Instruction, DecodeError> {
    let (word0, word1) = read_two_words(code, word_index, pc)?;
    let opcode = (word0 >> 18) & 0xff;
    let offset0 = word0 & 0xff;
    let offset1 = (word0 >> 8) & 0xff;
    let vdst = (word1 >> 24) & 0xff;
    let data1 = (word1 >> 16) & 0xff;
    let data0 = (word1 >> 8) & 0xff;
    let addr = word1 & 0xff;

    let mut inst = Instruction {
        pc,
        word_count: 2,
        offset: offset0 | (offset1 << 8),
        gds: ((word0 >> 17) & 1) != 0,
        family: Family::Ds,
        opcode_id: opcode,
        ..Instruction::default()
    };
    apply_memory_info(&mut inst, lookup_ds(opcode));
    set_raw_words(&mut inst, code, word_index, 2)?;
    if inst.opcode == Opcode::Unsupported {
        set_unsupported(&mut inst, Family::Ds, opcode, "DS opcode is not implemented");
    }
    if inst.opcode == Opcode::DsOrderedCount {
        inst.offset = offset0 & 0xfc;
        inst.secondary_offset = offset1;
        if !inst.gds || ((offset1 >> 4) & 3) > 1 || ((offset1 >> 6) & 3) != 0 {
            set_unsupported(
                &mut inst,
                Family::Ds,
                opcode,
                "DS ordered count variant is not implemented",
            );
        }
    }
    if inst.opcode == Opcode::DsSwizzleB32 && inst.offset >= 0xe000 {
        set_unsupported(
            &mut inst,
            Family::Ds,
            opcode,
            "DS swizzle FFT mode is not implemented",
        );
    }
    if inst.opcode == Opcode::DsBvhStackPush8Pop1RtnB32
        && (inst.gds || inst.offset < 8 || inst.offset > 31 || data1 > 248)
    {
        set_unsupported(
            &mut inst,
            Family::Ds,
            opcode,
            "invalid BVH stack operands or capacity",
        );
    }
    if inst.opcode == Opcode::DsBvhStackPush8Pop1RtnB32 && vdst == addr {
        set_unsupported(
            &mut inst,
            Family::Ds,
            opcode,
            "overlapping BVH stack outputs are not implemented",
        );
    }
    if inst.gds && inst.opcode == Opcode::DsCmpstRtnB32 {
        set_unsupported(
            &mut inst,
            Family::Ds,
            opcode,
            "DS compare-store return B32 GDS variant is not implemented",
        );
    }
    if inst.gds
        && matches!(
            inst.opcode,
            Opcode::DsSwizzleB32
                | Opcode::DsPermuteB32
                | Opcode::DsBpermuteB32
                | Opcode::DsWriteAddtidB32
                | Opcode::DsReadAddtidB32
        )
    {
        set_unsupported(
            &mut inst,
            Family::Ds,
            opcode,
            "DS lane operation is available only for LDS",
        );
    }
    if inst.opcode == Opcode::DsWriteAddtidB32 && data1 != 0 {
        set_unsupported(
            &mut inst,
            Family::Ds,
            opcode,
            "DS write addtid data1 operand is not implemented",
        );
    }
    if inst.opcode == Opcode::DsReadAddtidB32 && (data0 != 0 || data1 != 0) {
        set_unsupported(
            &mut inst,
            Family::Ds,
            opcode,
            "DS read addtid data operands are not implemented",
        );
    }
    match inst.opcode {
        Opcode::DsWrite2B32 | Opcode::DsRead2B32 => {
            inst.offset = offset0 * 4;
            inst.secondary_offset = offset1 * 4;
        }
        Opcode::DsWrite2St64B32 | Opcode::DsRead2St64B32 => {
            inst.offset = offset0 * 256;
            inst.secondary_offset = offset1 * 256;
        }
        Opcode::DsWrite2B64 | Opcode::DsRead2B64 => {
            inst.offset = offset0 * 8;
            inst.secondary_offset = offset1 * 8;
        }
        Opcode::DsWrite2St64B64 | Opcode::DsRead2St64B64 => {
            inst.offset = offset0 * 512;
            inst.secondary_offset = offset1 * 512;
        }
        _ => {}
    }

    inst.dst = decode_vector_gpr(vdst);
    if matches!(inst.opcode, Opcode::DsReadU16D16 | Opcode::DsReadU16D16Hi) {
        inst.dst.sdwa_sel = if inst.opcode == Opcode::DsReadU16D16 {
            4
        } else {
            5
        };
    }
    inst.src0 = decode_vector_gpr(addr);
    inst.src1 = decode_vector_gpr(data0);
    if inst.opcode == Opcode::DsWriteB8D16Hi {
        inst.src1.sdwa_sel = 2;
    } else if inst.opcode == Opcode::DsWriteB16D16Hi {
        inst.src1.sdwa_sel = 5;
    }
    inst.src2 = decode_vector_gpr(data1);
    inst.src_count = ds_source_count(inst.opcode);
    Ok(inst)
}
