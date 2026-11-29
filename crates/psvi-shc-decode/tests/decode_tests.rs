// GPL-2.0-only. Unit and property tests for psvi-shc-decode.

use psvi_shc_decode::{
    DecodeError, Family, ImageDimension, Opcode, OperandKind, decode_front_program,
    decode_instruction, decode_program, decode_program_bytes, get_instruction_family,
    image_address_component_layout, image_address_dword_count, image_sample_flag,
    is_direct_branch, mimg_sampled_opcode_name,
};

const S_ENDPGM: u32 = 0xbf81_0000;

#[test]
fn decodes_scalar_families_and_literals() {
    // SOP1: s_mov_b32 s2, 0xdeadbeef (src0 = 255 literal, opcode = 0x03, sdst = 2)
    let w_mov = 0xbe80_0000 | (2 << 16) | (0x03 << 8) | 255;
    let code = [w_mov, 0xdead_beef, S_ENDPGM];
    let prog = decode_program(&code).unwrap();
    assert_eq!(prog.instructions.len(), 2);
    let inst = &prog.instructions[0];
    assert_eq!(inst.family, Family::Sop1);
    assert_eq!(inst.opcode, Opcode::SMovB32);
    assert_eq!(inst.word_count, 2);
    assert_eq!(inst.dst.kind, OperandKind::Sgpr);
    assert_eq!(inst.dst.reg, 2);
    assert_eq!(inst.src0.kind, OperandKind::LiteralConstant);
    assert_eq!(inst.src0.value, 0xdead_beef);

    // SOP2: s_add_u32 s4, s0, 1 (inline int 1 = 129)
    let w_add = 0x8000_0000 | (4 << 16) | (129 << 8);
    let inst = decode_instruction(&[w_add], 0).unwrap();
    assert_eq!(inst.family, Family::Sop2);
    assert_eq!(inst.opcode, Opcode::SAddU32);
    assert_eq!(inst.dst.reg, 4);
    assert_eq!(inst.src0.kind, OperandKind::Sgpr);
    assert_eq!(inst.src1.kind, OperandKind::IntegerInlineConstant);
    assert_eq!(inst.src1.signed_val, 1);

    // SOPK: s_movk_i32 s3, -5
    let w_movk = 0xb000_0000 | (3 << 16) | ((-5i16 as u16) as u32);
    let inst = decode_instruction(&[w_movk], 0).unwrap();
    assert_eq!(inst.family, Family::Sopk);
    assert_eq!(inst.opcode, Opcode::SMovkI32);
    assert_eq!(inst.dst.reg, 3);
    assert_eq!(inst.src0.signed_val, -5);

    // SOPC: s_cmp_eq_u32 s0, s1
    let w_cmp = 0xbf00_0000 | (0x06 << 16) | (1 << 8);
    let inst = decode_instruction(&[w_cmp], 0).unwrap();
    assert_eq!(inst.family, Family::Sopc);
    assert_eq!(inst.opcode, Opcode::SCmpEqU32);
    assert_eq!(inst.dst.kind, OperandKind::Scc);
    assert_eq!(inst.src_count, 2);
}

#[test]
fn decodes_branch_past_early_endpgm() {
    // s_cbranch_scc1 +2 (pc=0 -> target = 0 + 4 + 8 = 12 = word 3)
    // s_endpgm (word 1)
    // s_nop 0 (word 2)
    // s_endpgm (word 3, branch target!)
    let br = 0xbf80_0000 | (0x05 << 16) | 2;
    let nop = 0xbf80_0000;
    let code = [br, S_ENDPGM, nop, S_ENDPGM];
    let prog = decode_program(&code).unwrap();
    assert_eq!(prog.instructions.len(), 2); // word 1 is S_ENDPGM and word 2 is NOT a branch target
    assert!(is_direct_branch(prog.instructions[0].opcode));
    assert_eq!(prog.instructions[0].branch_target, 12);

    // Branch target directly after S_ENDPGM keeps decoding
    let br_next = 0xbf80_0000 | (0x05 << 16) | 1; // pc=0 -> target = 8 = word 2
    let code2 = [br_next, S_ENDPGM, S_ENDPGM];
    let prog2 = decode_program(&code2).unwrap();
    assert_eq!(prog2.instructions.len(), 3);
    assert_eq!(prog2.decoded_words, 3);
}

#[test]
fn decodes_front_program() {
    // s_mov_b32 s0, 0 ; s_setpc_b64 s6
    let mov = 0xbe80_0000 | (0x03 << 8) | 128;
    let setpc = 0xbe80_0000 | (0x20 << 8) | 6;
    let prog = decode_front_program(&[mov, setpc, S_ENDPGM]).unwrap();
    assert_eq!(prog.instructions.len(), 2);
    assert_eq!(prog.decoded_words, 2);
    assert_eq!(prog.instructions[1].opcode, Opcode::SSetpcB64);

    // Invalid target register (s8 instead of s6)
    let bad_setpc = 0xbe80_0000 | (0x20 << 8) | 8;
    assert!(matches!(
        decode_front_program(&[bad_setpc]),
        Err(DecodeError::InvalidFrontProgram { .. })
    ));
}

#[test]
fn decodes_vector_families_vop1_vop2_vopc_vop3_vop3p_vintrp() {
    // VOP1: v_mov_b32 v3, 1.0 (inline float 1.0 = 242)
    let vmov = (0x3fu32 << 25) | (3 << 17) | (0x01 << 9) | 242;
    let inst = decode_instruction(&[vmov], 0).unwrap();
    assert_eq!(inst.family, Family::Vop1);
    assert_eq!(inst.opcode, Opcode::VMovB32);
    assert_eq!(inst.dst.reg, 3);
    assert_eq!(inst.src0.kind, OperandKind::FloatInlineConstant);
    assert_eq!(inst.src0.value, 1.0_f32.to_bits());

    // VOP2: v_fmamk_f32 v1, v2, 0x3f800000, v3 (opcode 0x2c)
    let vfmamk = (0x2cu32 << 25) | (1 << 17) | (3 << 9) | (256 + 2);
    let inst = decode_instruction(&[vfmamk, 0x3f80_0000], 0).unwrap();
    assert_eq!(inst.family, Family::Vop2);
    assert_eq!(inst.opcode, Opcode::VFmamkF32);
    assert_eq!(inst.word_count, 2);
    assert_eq!(inst.src_count, 3);
    assert_eq!(inst.src0.reg, 2);
    assert_eq!(inst.src1.kind, OperandKind::LiteralConstant);
    assert_eq!(inst.src1.value, 0x3f80_0000);
    assert_eq!(inst.src2.reg, 3);

    // VOPC: v_cmp_lt_f32 vcc_lo, v0, v1
    let vcmp = (0x3eu32 << 25) | (0x01 << 17) | (1 << 9) | 256;
    let inst = decode_instruction(&[vcmp], 0).unwrap();
    assert_eq!(inst.family, Family::Vopc);
    assert_eq!(inst.opcode, Opcode::VCmpLtF32);
    assert_eq!(inst.dst.kind, OperandKind::VccLo);

    // VOP3: v_fma_f32 v5, -v0, |v1|, v2 clamp
    let vop3_w0 = (0x35u32 << 26) | (0x14b << 16) | (1 << 15) | (0b010 << 8) | 5;
    let vop3_w1 = (0b001 << 29) | ((256 + 2) << 18) | ((256 + 1) << 9) | 256;
    let inst = decode_instruction(&[vop3_w0, vop3_w1], 0).unwrap();
    assert_eq!(inst.family, Family::Vop3);
    assert_eq!(inst.opcode, Opcode::VFmaF32);
    assert!(inst.dst.clamp);
    assert!(inst.src0.negate);
    assert!(inst.src1.absolute);

    // VOP3P: v_pk_add_f16 v4, v1, v2
    let vop3p_w0 = (0x33u32 << 26) | (0x0f << 16) | 4;
    let vop3p_w1 = ((256 + 2) << 9) | (256 + 1);
    let inst = decode_instruction(&[vop3p_w0, vop3p_w1], 0).unwrap();
    assert_eq!(inst.family, Family::Vop3p);
    assert_eq!(inst.opcode, Opcode::VPkAddF16);
    assert_eq!(inst.src_count, 2);

    // VINTRP: v_interp_p1_f32 v2, v0, attr3.y
    let vintrp = (0x32u32 << 26) | (2 << 18) | (3 << 10) | (1 << 8);
    let inst = decode_instruction(&[vintrp], 0).unwrap();
    assert_eq!(inst.family, Family::Vintrp);
    assert_eq!(inst.opcode, Opcode::VInterpP1F32);
    assert_eq!(inst.src1.value, 3);
    assert_eq!(inst.src2.value, 1);
}

#[test]
fn decodes_memory_image_and_export() {
    // SMEM: s_load_dwordx4 s[4:7], s[0:1], 0x10 (soffset = 125 null)
    let smem0 = (0x3du32 << 26) | (0x02 << 18) | (4 << 6);
    let smem1 = (125 << 25) | 0x10;
    let inst = decode_instruction(&[smem0, smem1], 0).unwrap();
    assert_eq!(inst.family, Family::Smem);
    assert_eq!(inst.opcode, Opcode::SLoadDwordx4);
    assert_eq!(inst.data_dwords, 4);
    assert_eq!(inst.offset, 0x10);
    assert_eq!(inst.src1.kind, OperandKind::Null);

    // MUBUF: buffer_load_dword v2, v0, s[8:11], 0 offen
    let mubuf0 = (0x38u32 << 26) | (0x0c << 18) | (1 << 12) | 0x20;
    let mubuf1 = (128 << 24) | (2 << 16) | (2 << 8);
    let inst = decode_instruction(&[mubuf0, mubuf1], 0).unwrap();
    assert_eq!(inst.family, Family::Mubuf);
    assert_eq!(inst.opcode, Opcode::BufferLoadDword);
    assert!(inst.offen);
    assert_eq!(inst.offset, 0x20);
    assert_eq!(inst.src1.reg, 8);

    // MIMG: image_sample 2D with 1 NSA dword
    let mimg0 = (0x3cu32 << 26) | (0x20 << 18) | (0xf << 8) | (1 << 3) | (1 << 1);
    let mimg1 = (1 << 21) | (2 << 16) | (4 << 8) | 10;
    let nsa0 = 11 | (12 << 8);
    let inst = decode_instruction(&[mimg0, mimg1, nsa0], 0).unwrap();
    assert_eq!(inst.family, Family::Mimg);
    assert_eq!(inst.opcode, Opcode::ImageSample);
    assert_eq!(inst.word_count, 3);
    assert_eq!(inst.image_dimension, ImageDimension::Dim2D);
    assert_eq!(inst.image_nsa_dwords, 1);
    assert_eq!(inst.image_nsa_addr[0], 11);
    assert_eq!(inst.image_nsa_addr[1], 12);
    assert_eq!(mimg_sampled_opcode_name(0x20), Some("image_sample"));

    // A16 layout sanity check
    let layout = image_address_component_layout(
        image_sample_flag::A16 | image_sample_flag::BIAS,
        ImageDimension::Dim2D,
        1,
    );
    assert_eq!(layout.bit_offset, 32);
    assert_eq!(layout.bit_width, 16);
    assert_eq!(
        image_address_dword_count(image_sample_flag::A16, ImageDimension::Dim2D, 2),
        1
    );

    // EXP: pos0 done
    let exp0 = (0x3eu32 << 26) | (1 << 11) | (12 << 4) | 0xf;
    let exp1 = 1 | (2 << 8) | (3 << 16) | (4 << 24);
    let inst = decode_instruction(&[exp0, exp1], 0).unwrap();
    assert_eq!(inst.family, Family::Exp);
    assert_eq!(inst.opcode, Opcode::Exp);
    assert!(inst.exp.done);
    assert_eq!(inst.exp.target, 12);
    assert_eq!(inst.src_count, 4);
}

#[test]
fn untrusted_input_never_panics() {
    // Unaligned bytes
    assert!(matches!(
        decode_program_bytes(&[1, 2, 3]),
        Err(DecodeError::UnalignedBytes { len: 3 })
    ));
    // Empty input
    assert!(matches!(decode_program(&[]), Err(DecodeError::MissingEndpgm)));

    // Truncated 2-word instructions across every 2-word family
    for w in [
        0x35u32 << 26, // VOP3
        0x33u32 << 26, // VOP3P
        0x36u32 << 26, // DS
        0x37u32 << 26, // FLAT
        0x38u32 << 26, // MUBUF
        0x3au32 << 26, // MTBUF
        0x3cu32 << 26, // MIMG
        0x3du32 << 26, // SMEM
        0x3eu32 << 26, // EXP
    ] {
        assert_ne!(get_instruction_family(w), Family::Unknown);
        assert!(matches!(
            decode_instruction(&[w], 0),
            Err(DecodeError::Truncated { .. })
        ));
    }

    // Deterministic xorshift64 fuzzing over 10,000 arbitrary guest streams: zero panics allowed.
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let mut next_u32 = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state as u32
    };
    for len in 1..=16 {
        for _ in 0..625 {
            let words: Vec<u32> = (0..len).map(|_| next_u32()).collect();
            let _ = decode_instruction(&words, 0);
            let _ = decode_program(&words);
            let _ = decode_front_program(&words);
        }
    }
}
