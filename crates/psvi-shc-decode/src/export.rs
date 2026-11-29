// GPL-2.0-only. Ported from KytyPS5:
// src/graphics/shader/recompiler/frontend/decode/ExportOps.cpp

use crate::{
    DecodeError, ExpInfo, Family, Instruction, Opcode, decode_vector_gpr, set_raw_words,
};

/// Decodes an EXP instruction (2 dwords).
/// Ref: `ExportOps.cpp:L5-L37`.
pub(crate) fn decode_exp(
    pc: u32,
    code: &[u32],
    word_index: usize,
) -> Result<Instruction, DecodeError> {
    let word0 = *code.get(word_index).ok_or(DecodeError::Truncated {
        pc,
        needed: 2,
        available: code.len().saturating_sub(word_index),
    })?;
    let word1 = *code.get(word_index + 1).ok_or(DecodeError::Truncated {
        pc,
        needed: 2,
        available: code.len().saturating_sub(word_index),
    })?;

    let target = (word0 >> 4) & 0x3f;
    let en = word0 & 0xf;
    let compr = ((word0 >> 10) & 1) != 0;
    let done = ((word0 >> 11) & 1) != 0;
    let vm = ((word0 >> 12) & 1) != 0;

    let mut inst = Instruction {
        pc,
        word_count: 2,
        family: Family::Exp,
        opcode_id: target,
        opcode: Opcode::Exp,
        exp: ExpInfo {
            target,
            en,
            done,
            compr,
            vm,
        },
        ..Instruction::default()
    };
    set_raw_words(&mut inst, code, word_index, 2)?;

    inst.src0 = decode_vector_gpr(word1 & 0xff);
    inst.src1 = decode_vector_gpr((word1 >> 8) & 0xff);
    inst.src2 = decode_vector_gpr((word1 >> 16) & 0xff);
    inst.src3 = decode_vector_gpr((word1 >> 24) & 0xff);

    inst.src_count = if en == 0 {
        0
    } else if target == 0x14 && done && en == 0x1 {
        1
    } else if compr {
        2
    } else {
        4
    };

    Ok(inst)
}
