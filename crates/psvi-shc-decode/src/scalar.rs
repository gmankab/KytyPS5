// GPL-2.0-only. Ported from KytyPS5:
// src/graphics/shader/recompiler/frontend/decode/ScalarAluOps.cpp

use crate::{
    DecodeError, Family, Instruction, Opcode, OperandKind, decode_scalar_destination,
    decode_scalar_source, read_literal_operands, set_raw_words, set_unsupported,
};

/// Ref: `ScalarAluOps.cpp:L10-L39`.
const fn lookup_sop2(enc: u32) -> Opcode {
    match enc {
        0x00 => Opcode::SAddU32,
        0x01 => Opcode::SSubU32,
        0x02 => Opcode::SAddI32,
        0x03 => Opcode::SSubI32,
        0x04 => Opcode::SAddcU32,
        0x05 => Opcode::SSubbU32,
        0x06 => Opcode::SMinI32,
        0x07 => Opcode::SMinU32,
        0x08 => Opcode::SMaxI32,
        0x09 => Opcode::SMaxU32,
        0x0a => Opcode::SCselectB32,
        0x0b => Opcode::SCselectB64,
        0x0e => Opcode::SAndB32,
        0x0f => Opcode::SAndB64,
        0x10 => Opcode::SOrB32,
        0x11 => Opcode::SOrB64,
        0x12 => Opcode::SXorB32,
        0x13 => Opcode::SXorB64,
        0x14 => Opcode::SAndn2B32,
        0x15 => Opcode::SAndn2B64,
        0x16 => Opcode::SOrn2B32,
        0x17 => Opcode::SOrn2B64,
        0x18 => Opcode::SNandB32,
        0x19 => Opcode::SNandB64,
        0x1a => Opcode::SNorB32,
        0x1b => Opcode::SNorB64,
        0x1c => Opcode::SXnorB32,
        0x1d => Opcode::SXnorB64,
        0x1e => Opcode::SLshlB32,
        0x1f => Opcode::SLshlB64,
        0x20 => Opcode::SLshrB32,
        0x21 => Opcode::SLshrB64,
        0x22 => Opcode::SAshrI32,
        0x23 => Opcode::SAshrI64,
        0x24 => Opcode::SBfmB32,
        0x25 => Opcode::SBfmB64,
        0x26 => Opcode::SMulI32,
        0x27 => Opcode::SBfeU32,
        0x28 => Opcode::SBfeI32,
        0x29 => Opcode::SBfeU64,
        0x2a => Opcode::SBfeI64,
        0x2c => Opcode::SAbsdiffI32,
        0x2e => Opcode::SLshl1AddU32,
        0x2f => Opcode::SLshl2AddU32,
        0x30 => Opcode::SLshl3AddU32,
        0x31 => Opcode::SLshl4AddU32,
        0x32 => Opcode::SPackLlB32B16,
        0x33 => Opcode::SPackLhB32B16,
        0x34 => Opcode::SPackHhB32B16,
        0x35 => Opcode::SMulHiU32,
        0x36 => Opcode::SMulHiI32,
        _ => Opcode::Unsupported,
    }
}

/// Ref: `ScalarAluOps.cpp:L41-L97`.
const fn lookup_sop1(enc: u32) -> Opcode {
    match enc {
        0x03 => Opcode::SMovB32,
        0x04 => Opcode::SMovB64,
        0x05 => Opcode::SCmovB32,
        0x06 => Opcode::SCmovB64,
        0x07 => Opcode::SNotB32,
        0x08 => Opcode::SNotB64,
        0x09 => Opcode::SWqmB32,
        0x0a => Opcode::SWqmB64,
        0x0b => Opcode::SBrevB32,
        0x0c => Opcode::SBrevB64,
        0x0d => Opcode::SBcnt0I32B32,
        0x0e => Opcode::SBcnt0I32B64,
        0x0f => Opcode::SBcnt1I32B32,
        0x10 => Opcode::SBcnt1I32B64,
        0x11 => Opcode::SFf0I32B32,
        0x12 => Opcode::SFf0I32B64,
        0x13 => Opcode::SFf1I32B32,
        0x14 => Opcode::SFf1I32B64,
        0x15 => Opcode::SFlbitI32B32,
        0x16 => Opcode::SFlbitI32B64,
        0x17 => Opcode::SFlbitI32,
        0x18 => Opcode::SFlbitI32I64,
        0x19 => Opcode::SSextI32I8,
        0x1a => Opcode::SSextI32I16,
        0x1b => Opcode::SBitset0B32,
        0x1c => Opcode::SBitset0B64,
        0x1d => Opcode::SBitset1B32,
        0x1e => Opcode::SBitset1B64,
        0x1f => Opcode::SGetpcB64,
        0x20 => Opcode::SSetpcB64,
        0x21 => Opcode::SSwappcB64,
        0x24 => Opcode::SAndSaveexecB64,
        0x25 => Opcode::SOrSaveexecB64,
        0x26 => Opcode::SXorSaveexecB64,
        0x27 => Opcode::SAndn2SaveexecB64,
        0x28 => Opcode::SOrn2SaveexecB64,
        0x29 => Opcode::SNandSaveexecB64,
        0x2a => Opcode::SNorSaveexecB64,
        0x2b => Opcode::SXnorSaveexecB64,
        0x2c => Opcode::SQuadmaskB32,
        0x2d => Opcode::SQuadmaskB64,
        0x34 => Opcode::SAbsI32,
        0x37 => Opcode::SAndn1SaveexecB64,
        0x38 => Opcode::SOrn1SaveexecB64,
        0x3b => Opcode::SBitreplicateB64B32,
        0x3c => Opcode::SAndSaveexecB32,
        0x3d => Opcode::SOrSaveexecB32,
        0x3e => Opcode::SXorSaveexecB32,
        0x3f => Opcode::SAndn2SaveexecB32,
        0x40 => Opcode::SOrn2SaveexecB32,
        0x41 => Opcode::SNandSaveexecB32,
        0x42 => Opcode::SNorSaveexecB32,
        0x43 => Opcode::SXnorSaveexecB32,
        0x44 => Opcode::SAndn1SaveexecB32,
        0x45 => Opcode::SOrn1SaveexecB32,
        _ => Opcode::Unsupported,
    }
}

/// Ref: `ScalarAluOps.cpp:L99-L107`.
const fn lookup_sopc(enc: u32) -> Opcode {
    match enc {
        0x00 => Opcode::SCmpEqI32,
        0x01 => Opcode::SCmpLgI32,
        0x02 => Opcode::SCmpGtI32,
        0x03 => Opcode::SCmpGeI32,
        0x04 => Opcode::SCmpLtI32,
        0x05 => Opcode::SCmpLeI32,
        0x06 => Opcode::SCmpEqU32,
        0x07 => Opcode::SCmpLgU32,
        0x08 => Opcode::SCmpGtU32,
        0x09 => Opcode::SCmpGeU32,
        0x0a => Opcode::SCmpLtU32,
        0x0b => Opcode::SCmpLeU32,
        0x0c => Opcode::SBitcmp0B32,
        0x0d => Opcode::SBitcmp1B32,
        0x0e => Opcode::SBitcmp0B64,
        0x0f => Opcode::SBitcmp1B64,
        0x12 => Opcode::SCmpEqU64,
        0x13 => Opcode::SCmpLgU64,
        _ => Opcode::Unsupported,
    }
}

/// Ref: `ScalarAluOps.cpp:L109-L119`.
const fn lookup_sopk(enc: u32) -> Opcode {
    match enc {
        0x00 => Opcode::SMovkI32,
        0x02 => Opcode::SCmovkI32,
        0x03 => Opcode::SCmpEqI32,
        0x04 => Opcode::SCmpLgI32,
        0x05 => Opcode::SCmpGtI32,
        0x06 => Opcode::SCmpGeI32,
        0x07 => Opcode::SCmpLtI32,
        0x08 => Opcode::SCmpLeI32,
        0x09 => Opcode::SCmpEqU32,
        0x0a => Opcode::SCmpLgU32,
        0x0b => Opcode::SCmpGtU32,
        0x0c => Opcode::SCmpGeU32,
        0x0d => Opcode::SCmpLtU32,
        0x0e => Opcode::SCmpLeU32,
        0x0f => Opcode::SAddI32,
        0x10 => Opcode::SMulkI32,
        0x12 => Opcode::SGetregB32,
        0x13 => Opcode::SSetregB32,
        0x17 => Opcode::SWaitcntVscnt,
        0x18..=0x1a => Opcode::SWaitcnt,
        0x1b => Opcode::SSubvectorLoopBegin,
        0x1c => Opcode::SSubvectorLoopEnd,
        _ => Opcode::Unsupported,
    }
}

/// Ref: `ScalarAluOps.cpp:L121-L146`.
const fn lookup_sopp(enc: u32) -> Opcode {
    match enc {
        0x00 => Opcode::SNop,
        0x01 | 0x1e => Opcode::SEndpgm, // 0x1e: s_endpgm_ordered_ps_done
        0x02 => Opcode::SBranch,
        0x04 => Opcode::SCbranchScc0,
        0x05 => Opcode::SCbranchScc1,
        0x06 => Opcode::SCbranchVccz,
        0x07 => Opcode::SCbranchVccnz,
        0x08 => Opcode::SCbranchExecz,
        0x09 => Opcode::SCbranchExecnz,
        0x0a => Opcode::SBarrier,
        0x0c => Opcode::SWaitcnt,
        0x0e => Opcode::SSleep,
        0x0f => Opcode::SSetprio,
        0x10 => Opcode::SSendmsg,
        0x12 => Opcode::STrap,
        0x16 => Opcode::STtracedata,
        0x17 => Opcode::SCbranchCdbgsys,
        0x18 => Opcode::SCbranchCdbguser,
        0x19 => Opcode::SCbranchCdbgsysOrUser,
        0x1a => Opcode::SCbranchCdbgsysAndUser,
        0x20 => Opcode::SInstPrefetch,
        0x21 => Opcode::SClause,
        0x23 => Opcode::SWaitcntDepctr,
        _ => Opcode::Unsupported,
    }
}

fn decode_binary_sources(
    pc: u32,
    code: &[u32],
    word_index: usize,
    inst: &mut Instruction,
    ssrc0: u32,
    ssrc1: u32,
) -> Result<(), DecodeError> {
    inst.src0 = decode_scalar_source(ssrc0, pc)?;
    inst.src1 = decode_scalar_source(ssrc1, pc)?;
    inst.src_count = 2;
    read_literal_operands(code, word_index, inst)
}

/// Ref: `ScalarAluOps.cpp:L164-L229`.
pub(crate) fn decode_sop1(
    pc: u32,
    code: &[u32],
    word_index: usize,
) -> Result<Instruction, DecodeError> {
    let word = code[word_index];
    let opcode = (word >> 8) & 0xff;
    let ssrc0 = word & 0xff;
    let sdst = (word >> 16) & 0x7f;

    let mut decoded = lookup_sop1(opcode);
    if opcode == 0x21 && sdst == 125 {
        // S_SWAPPC_B64 with NULL discards the return PC, so it is a plain jump.
        decoded = Opcode::SSetpcB64;
    }

    let mut inst = Instruction {
        pc,
        family: Family::Sop1,
        opcode_id: opcode,
        opcode: decoded,
        ..Instruction::default()
    };
    set_raw_words(&mut inst, code, word_index, 1)?;

    if inst.opcode == Opcode::Unsupported {
        set_unsupported(&mut inst, Family::Sop1, opcode, "SOP1 opcode is not implemented");
        return Ok(inst);
    }

    match inst.opcode {
        Opcode::SSwappcB64 => {
            inst.branch_target = u32::MAX;
            inst.data_dwords = 2;
        }
        Opcode::SMovB64
        | Opcode::SCmovB64
        | Opcode::SNotB64
        | Opcode::SWqmB64
        | Opcode::SBrevB64
        | Opcode::SBitset0B64
        | Opcode::SBitset1B64
        | Opcode::SAndSaveexecB64
        | Opcode::SOrSaveexecB64
        | Opcode::SXorSaveexecB64
        | Opcode::SAndn2SaveexecB64
        | Opcode::SOrn2SaveexecB64
        | Opcode::SNandSaveexecB64
        | Opcode::SNorSaveexecB64
        | Opcode::SXnorSaveexecB64
        | Opcode::SQuadmaskB64
        | Opcode::SAndn1SaveexecB64
        | Opcode::SOrn1SaveexecB64
        | Opcode::SBitreplicateB64B32 => {
            inst.data_dwords = 2;
        }
        Opcode::SGetpcB64 => {
            inst.data_dwords = 2;
            inst.src_count = 0;
            inst.dst = decode_scalar_destination(sdst, pc)?;
            return Ok(inst);
        }
        Opcode::SSetpcB64 => {
            inst.src_count = 1;
            inst.dst.kind = OperandKind::Null;
            inst.src0 = decode_scalar_source(ssrc0, pc)?;
            read_literal_operands(code, word_index, &mut inst)?;
            return Ok(inst);
        }
        _ => {}
    }

    inst.src0 = decode_scalar_source(ssrc0, pc)?;
    inst.dst = decode_scalar_destination(sdst, pc)?;
    inst.src_count = 1;
    read_literal_operands(code, word_index, &mut inst)?;
    Ok(inst)
}

/// Ref: `ScalarAluOps.cpp:L231-L255`.
pub(crate) fn decode_sop2(
    pc: u32,
    code: &[u32],
    word_index: usize,
) -> Result<Instruction, DecodeError> {
    let word = code[word_index];
    let opcode = (word >> 23) & 0x7f;
    let ssrc1 = (word >> 8) & 0xff;
    let ssrc0 = word & 0xff;
    let sdst = (word >> 16) & 0x7f;

    let mut inst = Instruction {
        pc,
        family: Family::Sop2,
        opcode_id: opcode,
        opcode: lookup_sop2(opcode),
        ..Instruction::default()
    };
    set_raw_words(&mut inst, code, word_index, 1)?;

    if inst.opcode == Opcode::Unsupported {
        set_unsupported(&mut inst, Family::Sop2, opcode, "SOP2 opcode is not implemented");
        return Ok(inst);
    }

    inst.dst = decode_scalar_destination(sdst, pc)?;
    decode_binary_sources(pc, code, word_index, &mut inst, ssrc0, ssrc1)?;
    if opcode == 0x0b
        || ((0x0f..=0x25).contains(&opcode) && (opcode & 1) != 0)
        || opcode == 0x29
        || opcode == 0x2a
    {
        inst.data_dwords = 2;
    }
    Ok(inst)
}

/// Ref: `ScalarAluOps.cpp:L257-L327`.
pub(crate) fn decode_sopk(
    pc: u32,
    code: &[u32],
    word_index: usize,
) -> Result<Instruction, DecodeError> {
    let word = code[word_index];
    let opcode = (word >> 23) & 0x1f;
    let sdst = (word >> 16) & 0x7f;
    let imm_u16 = (word & 0xffff) as u16;
    let imm: i32 = if (0x09..=0x0e).contains(&opcode) || opcode == 0x12 {
        i32::from(imm_u16)
    } else {
        i32::from(imm_u16 as i16)
    };

    let mut inst = Instruction {
        pc,
        family: Family::Sopk,
        opcode_id: opcode,
        opcode: lookup_sopk(opcode),
        src_count: 1,
        ..Instruction::default()
    };
    inst.src0.kind = OperandKind::IntegerInlineConstant;
    inst.src0.signed_val = imm;
    inst.src0.value = imm as u32;
    set_raw_words(&mut inst, code, word_index, 1)?;

    if inst.opcode == Opcode::Unsupported {
        set_unsupported(&mut inst, Family::Sopk, opcode, "SOPK opcode is not implemented");
        return Ok(inst);
    }

    match inst.opcode {
        Opcode::SGetregB32 | Opcode::SMovkI32 | Opcode::SCmovkI32 => {
            inst.dst = decode_scalar_destination(sdst, pc)?;
            return Ok(inst);
        }
        Opcode::SSubvectorLoopBegin | Opcode::SSubvectorLoopEnd => {
            inst.dst = decode_scalar_destination(sdst, pc)?;
            inst.branch_target = pc.wrapping_add(4).wrapping_add(imm.wrapping_mul(4) as u32);
            return Ok(inst);
        }
        Opcode::SWaitcnt => {
            let waitcnt = word & 0xffff;
            inst.dst.kind = OperandKind::Null;
            inst.src0.signed_val = waitcnt as i32;
            inst.src0.value = waitcnt;
            inst.src_count = 1;
            return Ok(inst);
        }
        Opcode::SWaitcntVscnt => {
            inst.dst.kind = OperandKind::Null;
            inst.src1 = inst.src0;
            inst.src1.value = word & 0xffff;
            inst.src1.signed_val = inst.src1.value as i32;
            inst.src0 = decode_scalar_source(sdst, pc)?;
            inst.src_count = 2;
            return Ok(inst);
        }
        Opcode::SSetregB32 => {
            inst.dst.kind = OperandKind::Null;
            inst.src1.kind = OperandKind::LiteralConstant;
            inst.src1.value = word & 0xffff;
            inst.src1.signed_val = imm;
            inst.src_count = 2;
            inst.src0 = decode_scalar_source(sdst, pc)?;
            return Ok(inst);
        }
        _ => {}
    }

    inst.src1 = inst.src0;
    inst.src0 = decode_scalar_source(sdst, pc)?;
    if inst.opcode == Opcode::SAddI32 || inst.opcode == Opcode::SMulkI32 {
        inst.src_count = 2;
        inst.dst = decode_scalar_destination(sdst, pc)?;
        return Ok(inst);
    }

    inst.dst.kind = OperandKind::Scc;
    inst.src_count = 2;
    Ok(inst)
}

/// Ref: `ScalarAluOps.cpp:L329-L349`.
pub(crate) fn decode_sopc(
    pc: u32,
    code: &[u32],
    word_index: usize,
) -> Result<Instruction, DecodeError> {
    let word = code[word_index];
    let ssrc1 = (word >> 8) & 0xff;
    let ssrc0 = word & 0xff;
    let opcode = (word >> 16) & 0x7f;

    let mut inst = Instruction {
        pc,
        family: Family::Sopc,
        opcode_id: opcode,
        opcode: lookup_sopc(opcode),
        ..Instruction::default()
    };
    inst.dst.kind = OperandKind::Scc;
    set_raw_words(&mut inst, code, word_index, 1)?;

    if inst.opcode == Opcode::Unsupported {
        set_unsupported(&mut inst, Family::Sopc, opcode, "SOPC opcode is not implemented");
        return Ok(inst);
    }

    decode_binary_sources(pc, code, word_index, &mut inst, ssrc0, ssrc1)?;
    Ok(inst)
}

/// Ref: `ScalarAluOps.cpp:L351-L380`.
pub(crate) fn decode_sopp(
    pc: u32,
    code: &[u32],
    word_index: usize,
) -> Result<Instruction, DecodeError> {
    let word = code[word_index];
    let opcode = (word >> 16) & 0x7f;
    let simm = word & 0xffff;
    let decoded = lookup_sopp(opcode);

    let mut inst = Instruction {
        pc,
        family: Family::Sopp,
        opcode_id: opcode,
        opcode: decoded,
        ..Instruction::default()
    };
    inst.src0.kind = OperandKind::LiteralConstant;
    inst.src0.value = if decoded == Opcode::STrap {
        simm & 0xff
    } else {
        simm
    };
    inst.src0.signed_val = if decoded == Opcode::STrap {
        inst.src0.value as i32
    } else {
        i32::from(simm as i16)
    };
    inst.src_count = match decoded {
        Opcode::SNop
        | Opcode::SWaitcnt
        | Opcode::SWaitcntDepctr
        | Opcode::SSleep
        | Opcode::SSetprio
        | Opcode::SSendmsg
        | Opcode::STrap
        | Opcode::STtracedata
        | Opcode::SInstPrefetch => 1,
        _ => 0,
    };
    let branch_offset = i32::from(simm as i16).wrapping_mul(4);
    inst.branch_target = pc.wrapping_add(4).wrapping_add(branch_offset as u32);
    set_raw_words(&mut inst, code, word_index, 1)?;

    if inst.opcode == Opcode::Unsupported {
        set_unsupported(
            &mut inst,
            Family::Sopp,
            opcode,
            "SOPP control-flow opcode is not implemented",
        );
    }
    Ok(inst)
}
