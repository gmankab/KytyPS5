// GPL-2.0-only. Unit tests for psvi-shc-translate.

use psvi_shc_decode::decode_program;
use psvi_shc_ir::{AccessFlags, IrOp, ResourceSource, Stage};
use psvi_shc_translate::{TranslateConfig, translate_program};

const S_ENDPGM: u32 = 0xbf81_0000;

#[test]
fn translates_compute_shader_with_srt_and_coalesced_loads() {
    // s_load_dwordx4 s[4:7], s[0:1], 0x10 (load buffer descriptor from SRT at s[0:1] + 0x10)
    let smem_srt0 = (0x3du32 << 26) | (0x02 << 18) | (4 << 6);
    let smem_srt1 = (125 << 25) | 0x10;

    // s_buffer_load_dwordx4 s[8:11], s[4:7], 0x0 (4 scalar constant dwords from that buffer)
    let sbuf0 = (0x3du32 << 26) | (0x0a << 18) | (8 << 6) | (4 / 2);
    let sbuf1 = 125 << 25;

    // v_add_nc_u32 v1, s8, v0
    let vadd = (0x25u32 << 25) | (1 << 17) | 8;
    // v_add_nc_u32 v1, s9, v1
    let vadd2 = (0x25u32 << 25) | (1 << 17) | (1 << 9) | 9;
    // v_add_nc_u32 v1, s10, v1
    let vadd3 = (0x25u32 << 25) | (1 << 17) | (1 << 9) | 10;
    // v_add_nc_u32 v1, s11, v1
    let vadd4 = (0x25u32 << 25) | (1 << 17) | (1 << 9) | 11;

    // buffer_store_dword v1, v0, s[12:15], 0 offen
    let bstore0 = (0x38u32 << 26) | (0x1c << 18) | (1 << 12);
    let bstore1 = (128 << 24) | (3 << 16) | (1 << 8);

    let code = [
        smem_srt0, smem_srt1, sbuf0, sbuf1, vadd, vadd2, vadd3, vadd4, bstore0, bstore1, S_ENDPGM,
    ];
    let decoded = decode_program(&code).unwrap();
    let cfg = TranslateConfig {
        stage: Stage::Compute,
        shader_hash: 0xabcd,
        ..TranslateConfig::default()
    };
    let ir = translate_program(&decoded, &cfg).unwrap();

    // Discovered 2 buffers: one via SRT chain [0x10] (read-only), one via inline user data s[12:15] (write)
    assert_eq!(ir.resources.buffers.len(), 2);
    assert_eq!(
        ir.resources.buffers[0].source,
        ResourceSource::SrtChain {
            base_user_sgpr: 0,
            offsets: vec![0x10],
            dwords: 4,
        }
    );
    assert_eq!(ir.resources.buffers[0].access, AccessFlags::READ);
    assert_eq!(
        ir.resources.buffers[1].source,
        ResourceSource::UserData {
            start_sgpr: 12,
            dwords: 4,
        }
    );
    assert_eq!(ir.resources.buffers[1].access, AccessFlags::WRITE);

    // Coalescing pass merged the 4 scalar constant loads into ONE wide 4-dword load!
    let wide_loads = ir.blocks[0]
        .insts
        .iter()
        .filter(|i| matches!(i.op, IrOp::BufferLoad { count: 4, .. }))
        .count();
    assert_eq!(wide_loads, 1);
}

#[test]
fn translates_pixel_shader_export() {
    // v_mov_b32 v4, 1.0
    let vmov = (0x3fu32 << 25) | (4 << 17) | (0x01 << 9) | 242;
    // exp mrt0 v4, v4, v4, v4 done
    let exp0 = (0x3eu32 << 26) | (1 << 11) | 0xf;
    let exp1 = 4 | (4 << 8) | (4 << 16) | (4 << 24);
    let decoded = decode_program(&[vmov, exp0, exp1, S_ENDPGM]).unwrap();
    let ir = translate_program(
        &decoded,
        &TranslateConfig {
            stage: Stage::Pixel,
            ..TranslateConfig::default()
        },
    )
    .unwrap();
    assert!(
        ir.blocks[0]
            .insts
            .iter()
            .any(|i| matches!(i.op, IrOp::ExportColor { target: 0, .. }))
    );
}

/// shc-d16-subword-loads: BUFFER_LOAD_UBYTE/SBYTE/SHORT_D16(_HI) merge the widened sub-dword
/// value into the destination's selected 16-bit half and preserve the other half instead of
/// writing the whole dword (the decoder's sdwa_sel 4/5 with the default sdwa_dst_unused=2
/// merge, WriteRawU32 Translate.cpp:278-320).
#[test]
fn d16_subword_loads_merge_into_vgpr_half() {
    let mubuf = |opcode: u32, vdata: u32| {
        let w0 = (0x38u32 << 26) | (opcode << 18) | (1 << 12); // offen
        let w1 = (128u32 << 24) | (3 << 16) | (vdata << 8);
        [w0, w1]
    };
    let const_of = |ir: &psvi_shc_ir::IrProgram, v: psvi_shc_ir::ValueId| -> Option<u32> {
        ir.blocks
            .iter()
            .flat_map(|b| b.insts.iter())
            .find_map(|i| (i.id == v).then(|| if let IrOp::ConstU32(x) = i.op { Some(x) } else { None }).flatten())
    };
    // (opcode, expected bit offset of the half insert)
    for (opc, want_off) in [
        (0x20u32, 0),  // buffer_load_ubyte_d16
        (0x21, 16),    // buffer_load_ubyte_d16_hi
        (0x22, 0),     // buffer_load_sbyte_d16
        (0x23, 16),    // buffer_load_sbyte_d16_hi
        (0x24, 0),     // buffer_load_short_d16
        (0x25, 16),    // buffer_load_short_d16_hi
    ] {
        // v_mov_b32 v2, 1.0 first, so the half-merge has a real prior value to preserve,
        // then buffer_store_dword v2 so the load chain survives dead-code elimination
        let vmov = (0x3fu32 << 25) | (2 << 17) | (0x01 << 9) | 242;
        let [w0, w1] = mubuf(opc, 2);
        let st0 = (0x38u32 << 26) | (0x1c << 18) | (1 << 12);
        let st1 = (128u32 << 24) | (3 << 16) | (2 << 8);
        let decoded = decode_program(&[vmov, w0, w1, st0, st1, S_ENDPGM]).unwrap();
        let ir = translate_program(
            &decoded,
            &TranslateConfig { stage: Stage::Compute, shader_hash: 0xabcd, ..TranslateConfig::default() },
        )
        .unwrap();
        assert!(
            !ir.gaps.iter().any(|g| g.contains("D16 sub-dword")),
            "opcode {opc:#x} must not record the D16 sub-dword gap: {:?}",
            ir.gaps
        );
        let inserts: Vec<_> = ir.blocks
            .iter()
            .flat_map(|b| b.insts.iter())
            .filter_map(|i| {
                if let IrOp::BitFieldInsert { offset, count, .. } = i.op { Some((offset, count)) } else { None }
            })
            .collect();
        assert_eq!(inserts.len(), 1, "opcode {opc:#x}: one half-merge insert");
        let (off, cnt) = inserts[0];
        assert_eq!(const_of(&ir, cnt), Some(16), "opcode {opc:#x}: 16-bit field");
        assert_eq!(const_of(&ir, off), Some(want_off), "opcode {opc:#x}: half offset");
    }
    // the plain forms keep writing the whole dword: no half-merge insert at all
    for opc in [0x08u32, 0x09, 0x0a, 0x0b] {
        let [w0, w1] = mubuf(opc, 2);
        let st0 = (0x38u32 << 26) | (0x1c << 18) | (1 << 12);
        let st1 = (128u32 << 24) | (3 << 16) | (2 << 8);
        let decoded = decode_program(&[w0, w1, st0, st1, S_ENDPGM]).unwrap();
        let ir = translate_program(
            &decoded,
            &TranslateConfig { stage: Stage::Compute, shader_hash: 0xabcd, ..TranslateConfig::default() },
        )
        .unwrap();
        assert!(
            !ir.blocks.iter().flat_map(|b| b.insts.iter()).any(|i| matches!(i.op, IrOp::BitFieldInsert { .. })),
            "opcode {opc:#x}: plain sub-dword loads must not merge halves"
        );
    }
}

/// SHCWAVE: a wave64 compute program on a 32-lane host with a partial last wave clamps the
/// initial EXEC to the workgroup's thread count (frontend Translate.cpp:1146-1157): the IR
/// starts with `LocalInvocationIndex < total_threads` so the halves each deactivate their
/// lanes past the end.
#[test]
fn partial_wave_with_halves_clamps_initial_exec() {
    use psvi_shc_ir::{ComputeInputs, IrOp};

    let vadd = (0x25u32 << 25) | (1 << 17) | 4;
    let code = [vadd, S_ENDPGM];
    let inputs = |host: u32| ComputeInputs {
        host_subgroup_size: host,
        wave_size: 64,
        thread_ids_num: 3,
        group_id: [false; 3],
        workgroup_register: 2,
        tg_size_en: false,
        dispatch_thread_dimensions: false,
    };
    let cfg = |host: u32, threads: u32| TranslateConfig {
        stage: Stage::Compute,
        shader_hash: 0x99,
        wave_size: 64,
        compute: psvi_shc_ir::ComputeMeta {
            workgroup_size: [threads, 1, 1],
            inputs: Some(inputs(host)),
            ..psvi_shc_ir::ComputeMeta::default()
        },
        run_optimizations: false,
        ..TranslateConfig::default()
    };
    let find_clamp = |ir: &psvi_shc_ir::IrProgram, total: u32| {
        ir.blocks.iter().any(|blk| {
            blk.insts.iter().any(|i| {
                matches!(&i.op, IrOp::CmpLtU(a, b) if {
                    let resolve = |v: psvi_shc_ir::ValueId| {
                        ir.blocks.iter().flat_map(|b2| b2.insts.iter()).find(|x| x.id == v).map(|x| &x.op)
                    };
                    (matches!(resolve(*a), Some(IrOp::GetLocalInvocationId(3))) && matches!(resolve(*b), Some(IrOp::ConstU32(c)) if *c == total))
                        || (matches!(resolve(*b), Some(IrOp::GetLocalInvocationId(3))) && matches!(resolve(*a), Some(IrOp::ConstU32(c)) if *c == total))
                })
            })
        })
    };

    // 48 threads on a host32 wave64: the clamp against 48 is in the IR
    let decoded = decode_program(&code).unwrap();
    let ir = translate_program(&decoded, &cfg(32, 48)).unwrap();
    assert!(find_clamp(&ir, 48), "no initial-exec clamp in the IR");

    // a full wave (64 threads) needs no clamp; neither does a 64-lane host
    let ir = translate_program(&decoded, &cfg(32, 64)).unwrap();
    assert!(!find_clamp(&ir, 64), "clamp emitted for a full wave");
    let ir = translate_program(&decoded, &cfg(64, 48)).unwrap();
    assert!(!find_clamp(&ir, 48), "clamp emitted without halves");
}

/// shc-subword-raw-stores: BUFFER_STORE_BYTE/SHORT(+D16_HI) translate instead of erroring as
/// unsupported opcodes: the source lane is extracted per the decoder's sdwa select (D16_HI
/// forms the high half, plain forms the low bits) and the extraction is the narrowing
/// (NarrowSubdword, Memory.cpp:352-356); a byte-addressed BufferStoreSubword carries it.
#[test]
fn subword_raw_stores_extract_lanes() {
    let mubuf = |opcode: u32, vdata: u32| {
        let w0 = (0x38u32 << 26) | (opcode << 18) | (1 << 12); // offen
        let w1 = (128u32 << 24) | (3 << 16) | (vdata << 8);
        [w0, w1]
    };
    let const_of = |ir: &psvi_shc_ir::IrProgram, v: psvi_shc_ir::ValueId| -> Option<u32> {
        ir.blocks
            .iter()
            .flat_map(|b| b.insts.iter())
            .find_map(|i| (i.id == v).then(|| if let IrOp::ConstU32(x) = i.op { Some(x) } else { None }).flatten())
    };
    // (opcode, expected lane bit offset, expected width)
    for (opc, want_off, want_bits) in [
        (0x18u32, 0u32, 8u32),   // buffer_store_byte
        (0x19, 16, 8),           // buffer_store_byte_d16_hi
        (0x1a, 0, 16),           // buffer_store_short
        (0x1b, 16, 16),          // buffer_store_short_d16_hi
    ] {
        let vmov = (0x3fu32 << 25) | (2 << 17) | (0x01 << 9) | 242; // v2 = 242 so the store has a source
        let [w0, w1] = mubuf(opc, 2);
        let decoded = decode_program(&[vmov, w0, w1, S_ENDPGM]).unwrap();
        let ir = translate_program(
            &decoded,
            &TranslateConfig { stage: Stage::Compute, shader_hash: 0xabcd, ..TranslateConfig::default() },
        )
        .expect("sub-dword raw store opcodes must translate");
        let (value, bits) = ir.blocks
            .iter()
            .flat_map(|b| b.insts.iter())
            .find_map(|i| if let IrOp::BufferStoreSubword { value, bits, .. } = i.op { Some((value, bits)) } else { None })
            .unwrap_or_else(|| panic!("opcode {opc:#x}: no BufferStoreSubword emitted"));
        assert_eq!(u32::from(bits), want_bits, "opcode {opc:#x}: bit width");
        let extract = ir.blocks
            .iter()
            .flat_map(|b| b.insts.iter())
            .find_map(|i| {
                if let IrOp::BitFieldExtractU { offset, count, .. } = i.op { (i.id == value).then_some((offset, count)) } else { None }
            })
            .unwrap_or_else(|| panic!("opcode {opc:#x}: the stored value is a lane extract"));
        assert_eq!(const_of(&ir, extract.0), Some(want_off), "opcode {opc:#x}: lane bit offset");
        assert_eq!(const_of(&ir, extract.1), Some(want_bits), "opcode {opc:#x}: extraction width is the narrowing");
    }
}

/// shc-i64-compares: 64-bit vector compares compose the high and low words — the high word
/// signed for the I64 forms — rather than comparing only the low 32 bits.
#[test]
fn i64_compares_compose_both_words() {
    use psvi_shc_decode::{Instruction, Opcode, Program};

    let vgpr = |r: u32| {
        let mut o = psvi_shc_decode::Operand::default();
        o.kind = psvi_shc_decode::OperandKind::Vgpr;
        o.reg = r;
        o
    };
    let inst = |opcode: Opcode, pc: u32| {
        let mut i = Instruction::default();
        i.opcode = opcode;
        i.family = psvi_shc_decode::Family::Vopc;
        i.dst = vgpr(0);
        i.src0 = vgpr(2);
        i.src1 = vgpr(4);
        i.pc = pc;
        i
    };
    let mut end = Instruction::default();
    end.opcode = Opcode::SEndpgm;
    end.family = psvi_shc_decode::Family::Sopp;
    end.pc = 0x100;
    let program = Program {
        instructions: vec![
            inst(Opcode::VCmpLtU64, 0),
            inst(Opcode::VCmpLtI64, 4),
            inst(Opcode::VCmpEqU64, 8),
            inst(Opcode::VCmpNeI64, 12),
            inst(Opcode::VCmpGeU64, 16),
            end,
        ],
        decoded_words: 24,
        has_swap_pc: false,
    };
    let cfg = TranslateConfig { stage: Stage::Compute, shader_hash: 0x456, run_optimizations: false, ..TranslateConfig::default() };
    let ir = translate_program(&program, &cfg).unwrap();
    let ops: Vec<&IrOp> = ir.blocks.iter().flat_map(|b| b.insts.iter().map(|i| &i.op)).collect();
    // strict forms compare the high word with the right signedness and the low word unsigned
    assert!(ops.iter().any(|o| matches!(o, IrOp::CmpLtU(_, _))), "unsigned high/low compare missing");
    assert!(ops.iter().any(|o| matches!(o, IrOp::CmpLtS(_, _))), "signed high compare missing");
    assert!(ops.iter().any(|o| matches!(o, IrOp::CmpGtU(_, _))), "greater-than compare missing");
    // the compositions join the word results
    assert!(ops.iter().any(|o| matches!(o, IrOp::BoolAnd(_, _))), "no AND composition");
    assert!(ops.iter().any(|o| matches!(o, IrOp::BoolOr(_, _))), "no OR composition");
    // several compares read the second word of the pairs: the IR must not be a single low-word compare
    let cmps = ops.iter().filter(|o| matches!(o, IrOp::CmpLtU(_, _) | IrOp::CmpLtS(_, _) | IrOp::CmpEq(_, _) | IrOp::CmpNe(_, _) | IrOp::CmpGtU(_, _))).count();
    assert!(cmps >= 8, "expected both words of several compares, got {cmps}");
}

/// shc-i16-vector-alu: the 16-bit integer vector ops sign/zero-extend the selected lanes,
/// compute in 32 bits and write the destination's half preserving the other.
#[test]
fn i16_vector_alu_extends_computes_and_merges() {
    use psvi_shc_decode::{Instruction, Opcode, Program};
    use psvi_shc_ir::IrType;

    let vgpr = |r: u32| {
        let mut o = psvi_shc_decode::Operand::default();
        o.kind = psvi_shc_decode::OperandKind::Vgpr;
        o.reg = r;
        o
    };
    let inst = |opcode: Opcode, dst: u32, pc: u32| {
        let mut i = Instruction::default();
        i.opcode = opcode;
        i.family = psvi_shc_decode::Family::Vop3;
        i.dst = vgpr(dst);
        i.src0 = vgpr(1);
        i.src1 = vgpr(2);
        i.src2 = vgpr(3);
        i.pc = pc;
        i
    };
    let mut end = Instruction::default();
    end.opcode = Opcode::SEndpgm;
    end.family = psvi_shc_decode::Family::Sopp;
    end.pc = 0x100;
    let program = Program {
        instructions: vec![
            inst(Opcode::VMinI16, 10, 0),
            inst(Opcode::VMaxU16, 11, 4),
            inst(Opcode::VMadI16, 12, 8),
            inst(Opcode::VLshlrevB16, 13, 12),
            inst(Opcode::VCmpLtI16, 0, 16),
            inst(Opcode::VSubNcU16, 14, 20),
            end,
        ],
        decoded_words: 24,
        has_swap_pc: false,
    };
    let cfg = TranslateConfig { stage: Stage::Compute, shader_hash: 0x123, run_optimizations: false, ..TranslateConfig::default() };
    let ir = translate_program(&program, &cfg).unwrap();
    let ops: Vec<&IrOp> = ir.blocks.iter().flat_map(|b| b.insts.iter().map(|i| &i.op)).collect();
    // sign extension for the signed forms, zero extension for the unsigned ones
    assert!(ops.iter().any(|o| matches!(o, IrOp::BitFieldExtractS { .. })), "no sign extension");
    assert!(ops.iter().any(|o| matches!(o, IrOp::BitFieldExtractU { .. })), "no zero extension");
    // the half-preserving writes (one per result-producing op: min, max, mad, shift, sub)
    let inserts = ops.iter().filter(|o| matches!(o, IrOp::BitFieldInsert { .. })).count();
    assert!(inserts >= 5, "half-preserving writes missing: {inserts}");
    // the signed compare lowering
    assert!(ops.iter().any(|o| matches!(o, IrOp::CmpLtS(_, _))), "no signed compare");
    assert!(ops.iter().any(|o| matches!(o, IrOp::SMin(_, _))), "no signed min");
    assert!(ops.iter().any(|o| matches!(o, IrOp::UMax(_, _))), "no unsigned max");
    assert!(ops.iter().any(|o| matches!(o, IrOp::IMul(_, _))), "mad product missing");
    // the shift count is masked to 4 bits
    assert!(ops.iter().any(|o| matches!(o, IrOp::Shl(_, _))), "shift missing");
    let _ = IrType::U32;
}

/// shc-i64-compares follow-up: signed 64-bit compares sign-extend a literal operand
/// (EmitIntegerCompare, Compare.cpp:25-29 — "RDNA2 expands signed 64-bit integer literals by
/// sign extension"); unsigned forms keep the zero extension.
#[test]
fn i64_compares_sign_extend_literals() {
    use psvi_shc_decode::{Instruction, Opcode, Operand, OperandKind, Program};

    let vgpr = |r: u32| {
        let mut o = Operand::default();
        o.kind = OperandKind::Vgpr;
        o.reg = r;
        o
    };
    let lit = |v: u32| {
        let mut o = Operand::default();
        o.kind = OperandKind::LiteralConstant;
        o.value = v;
        o
    };
    let inst = |opcode: Opcode, src1: Operand, pc: u32| {
        let mut i = Instruction::default();
        i.opcode = opcode;
        i.family = psvi_shc_decode::Family::Vopc;
        i.dst = vgpr(0);
        i.src0 = vgpr(2);
        i.src1 = src1;
        i.pc = pc;
        i
    };
    let mut end = Instruction::default();
    end.opcode = Opcode::SEndpgm;
    end.family = psvi_shc_decode::Family::Sopp;
    end.pc = 0x100;
    // eq/ne/lt I64 with the literal -1 (0xffffffff): the high word is u32::MAX; the U64 form keeps 0
    for (opcode, want_hi) in [
        (Opcode::VCmpEqI64, u32::MAX),
        (Opcode::VCmpNeI64, u32::MAX),
        (Opcode::VCmpLtI64, u32::MAX),
        (Opcode::VCmpEqU64, 0),
    ] {
        let program = Program { instructions: vec![inst(opcode, lit(0xffff_ffff), 0), end.clone()], ..Program::default() };
        let ir = translate_program(
            &program,
            &TranslateConfig { stage: Stage::Compute, shader_hash: 0xabcd, run_optimizations: false, ..TranslateConfig::default() },
        )
        .unwrap();
        // the high word of the compare pair is the sign-extended constant: some compare
        // consumes a ConstU32(want_hi) directly
        let const_ids: std::collections::HashSet<_> = ir.blocks
            .iter()
            .flat_map(|b| b.insts.iter())
            .filter_map(|i| matches!(i.op, IrOp::ConstU32(x) if x == want_hi).then_some(i.id))
            .collect();
        let feeds_compare = ir.blocks.iter().flat_map(|b| b.insts.iter()).any(|i| {
            let mut hit = false;
            i.op.for_each_operand(|v| hit |= const_ids.contains(&v));
            hit && matches!(i.op, IrOp::CmpEq(..) | IrOp::CmpNe(..) | IrOp::CmpLtS(..) | IrOp::CmpLtU(..))
        });
        assert!(feeds_compare, "{opcode:?}: the {want_hi:#x} literal high word must feed a compare");
    }
}

/// shc-scalar-64bit: S_BREV_B64 reverses each word and writes them swapped, S_CMOV_B64 selects
/// per word, S_FLBIT_I32_I64 sign-masks, reverses and searches both words.
#[test]
fn scalar_64bit_ops_lower_per_reference() {
    use psvi_shc_decode::{Instruction, Opcode, Program};

    let sgpr = |r: u32| {
        let mut o = psvi_shc_decode::Operand::default();
        o.kind = psvi_shc_decode::OperandKind::Sgpr;
        o.reg = r;
        o
    };
    let inst = |opcode: Opcode, pc: u32| {
        let mut i = Instruction::default();
        i.opcode = opcode;
        i.family = psvi_shc_decode::Family::Sop1;
        i.dst = sgpr(10);
        i.src0 = sgpr(2);
        i.src1 = sgpr(4);
        i.pc = pc;
        i
    };
    let mut end = Instruction::default();
    end.opcode = Opcode::SEndpgm;
    end.family = psvi_shc_decode::Family::Sopp;
    end.pc = 0x100;
    let program = Program {
        instructions: vec![
            inst(Opcode::SBrevB64, 0),
            inst(Opcode::SFlbitI32I64, 4),
            inst(Opcode::SCmovB64, 8),
            end,
        ],
        decoded_words: 16,
        has_swap_pc: false,
    };
    let cfg = TranslateConfig { stage: Stage::Compute, shader_hash: 0x789, run_optimizations: false, ..TranslateConfig::default() };
    let ir = translate_program(&program, &cfg).unwrap();
    let ops: Vec<&IrOp> = ir.blocks.iter().flat_map(|b| b.insts.iter().map(|i| &i.op)).collect();
    // brev + flbit both reverse words: at least 4 BitReverse total (2 + 2)
    let revs = ops.iter().filter(|o| matches!(o, IrOp::BitReverse(_))).count();
    assert!(revs >= 4, "bit reverses missing: {revs}");
    // flbit searches both words and keeps the missing high bit via the OR-ed 32
    let finds = ops.iter().filter(|o| matches!(o, IrOp::FindILsb(_))).count();
    assert!(finds >= 2, "bit searches missing: {finds}");
    assert!(ops.iter().any(|o| matches!(o, IrOp::UMin(_, _))), "min join missing");
    assert!(ops.iter().any(|o| matches!(o, IrOp::BitXor(_, _))), "sign xor missing");
    // cmov selects per word
    let sels = ops.iter().filter(|o| matches!(o, IrOp::Select { .. })).count();
    assert!(sels >= 2, "per-word selects missing: {sels}");
}

/// shc-read-pair-float-inline: a float inline constant in a 64-bit operand read is its double
/// conversion split into words (ReadU32Pair, Translate.cpp:477-483); 1/(2pi) carries the
/// precise double 0x3fc45f306dc9c882 rather than the widened float.
#[test]
fn read_pair_float_inline_is_double_bits() {
    use psvi_shc_decode::{Instruction, Opcode, Operand, OperandKind, Program};

    let vgpr = |r: u32| {
        let mut o = Operand::default();
        o.kind = OperandKind::Vgpr;
        o.reg = r;
        o
    };
    let finline = |v: u32| {
        let mut o = Operand::default();
        o.kind = OperandKind::FloatInlineConstant;
        o.value = v;
        o
    };
    let mut end = Instruction::default();
    end.opcode = Opcode::SEndpgm;
    end.family = psvi_shc_decode::Family::Sopp;
    end.pc = 0x100;
    // (inline bits, want low word, want high word): 1.0f -> double 1.0 = 0x3ff0000000000000;
    // 1/(2pi) bits 0x3e22f983 -> the precise double
    for (inline, want_lo, want_hi) in [
        (1.0f32.to_bits(), 0u32, 0x3ff0_0000),
        (0x3e22_f983, 0x6dc9_c882, 0x3fc4_5f30),
    ] {
        let mut i = Instruction::default();
        i.opcode = Opcode::VCmpEqU64;
        i.family = psvi_shc_decode::Family::Vopc;
        i.dst = vgpr(0);
        i.src0 = vgpr(2);
        i.src1 = finline(inline);
        i.pc = 0;
        let program = Program { instructions: vec![i, end.clone()], ..Program::default() };
        let ir = translate_program(
            &program,
            &TranslateConfig { stage: Stage::Compute, shader_hash: 0xabcd, run_optimizations: false, ..TranslateConfig::default() },
        )
        .unwrap();
        for (want, what) in [(want_lo, "low"), (want_hi, "high")] {
            let const_ids: std::collections::HashSet<_> = ir.blocks
                .iter()
                .flat_map(|b| b.insts.iter())
                .filter_map(|x| matches!(x.op, IrOp::ConstU32(v) if v == want).then_some(x.id))
                .collect();
            let feeds = ir.blocks.iter().flat_map(|b| b.insts.iter()).any(|x| {
                let mut hit = false;
                x.op.for_each_operand(|v| hit |= const_ids.contains(&v));
                hit && matches!(x.op, IrOp::CmpEq(..))
            });
            assert!(feeds, "inline {inline:#x}: the double's {what} word {want:#x} must feed the compare");
        }
    }
}

/// shc-read-pair-apertures: 64-bit reads of a VGPR pair take the next register as the high word,
/// and the shared/private aperture operands read base 0 / limit 0xffffffff with the aperture's
/// high word (ReadU32Pair, Translate.cpp:470-488; ShaderDecoder.h:14-15).
#[test]
fn read_pair_vgpr_and_apertures() {
    use psvi_shc_decode::{Instruction, Opcode, Operand, OperandKind, Program};
    let op = |kind: OperandKind, reg: u32| {
        let mut o = Operand::default();
        o.kind = kind;
        o.reg = reg;
        o
    };
    let mut end = Instruction::default();
    end.opcode = Opcode::SEndpgm;
    end.family = psvi_shc_decode::Family::Sopp;
    end.pc = 0x100;
    // src1 operand -> the constants that must feed the compare
    for (src1, want) in [
        (op(OperandKind::SharedLimit, 0), vec![u32::MAX, 0x8000_0000]),
        (op(OperandKind::PrivateLimit, 0), vec![u32::MAX, 0x7000_0000]),
        (op(OperandKind::PrivateBase, 0), vec![0x7000_0000]),
    ] {
        let mut i = Instruction::default();
        i.opcode = Opcode::VCmpEqU64;
        i.family = psvi_shc_decode::Family::Vopc;
        i.dst = op(OperandKind::Vgpr, 0);
        i.src0 = op(OperandKind::Vgpr, 2);
        i.src1 = src1;
        let program = Program { instructions: vec![i, end.clone()], ..Program::default() };
        let ir = translate_program(
            &program,
            &TranslateConfig { stage: Stage::Compute, shader_hash: 0xabcd, run_optimizations: false, ..TranslateConfig::default() },
        )
        .unwrap();
        for w in want {
            let ids: std::collections::HashSet<_> = ir.blocks.iter().flat_map(|b| b.insts.iter())
                .filter_map(|x| matches!(x.op, IrOp::ConstU32(v) if v == w).then_some(x.id)).collect();
            let feeds = ir.blocks.iter().flat_map(|b| b.insts.iter()).any(|x| {
                let mut hit = false;
                x.op.for_each_operand(|v| hit |= ids.contains(&v));
                hit && matches!(x.op, IrOp::CmpEq(..))
            });
            assert!(feeds, "{:?}: {w:#x} must feed the compare", i.src1.kind);
        }
    }
}

/// shc-f16-convert-fma: f16<->16-bit-int conversions, f16 FMA forms and the f16 dot2 accumulate.
#[test]
fn f16_convert_fma_and_dot2_lower_per_reference() {
    use psvi_shc_decode::{Instruction, Opcode, Program};

    let vgpr = |r: u32| {
        let mut o = psvi_shc_decode::Operand::default();
        o.kind = psvi_shc_decode::OperandKind::Vgpr;
        o.reg = r;
        o
    };
    let inst = |opcode: Opcode, pc: u32| {
        let mut i = Instruction::default();
        i.opcode = opcode;
        i.family = psvi_shc_decode::Family::Vop3;
        i.dst = vgpr(10);
        i.src0 = vgpr(1);
        i.src1 = vgpr(2);
        i.src2 = vgpr(3);
        i.pc = pc;
        i
    };
    let mut end = Instruction::default();
    end.opcode = Opcode::SEndpgm;
    end.family = psvi_shc_decode::Family::Sopp;
    end.pc = 0x100;
    let program = Program {
        instructions: vec![
            inst(Opcode::VCvtF16I16, 0),
            inst(Opcode::VCvtF16U16, 4),
            inst(Opcode::VCvtI16F16, 8),
            inst(Opcode::VCvtU16F16, 12),
            inst(Opcode::VFmacF16, 16),
            inst(Opcode::VFmaakF16, 20),
            inst(Opcode::VFmamkF16, 24),
            inst(Opcode::VDot2cF32F16, 28),
            end,
        ],
        decoded_words: 32,
        has_swap_pc: false,
    };
    let cfg = TranslateConfig { stage: Stage::Compute, shader_hash: 0xf16, run_optimizations: false, ..TranslateConfig::default() };
    let ir = translate_program(&program, &cfg).unwrap();
    let ops: Vec<&IrOp> = ir.blocks.iter().flat_map(|b| b.insts.iter().map(|i| &i.op)).collect();
    assert!(ops.iter().any(|o| matches!(o, IrOp::I32ToF32(_))), "signed int->f16 missing");
    assert!(ops.iter().any(|o| matches!(o, IrOp::U32ToF32(_))), "unsigned int->f16 missing");
    assert!(ops.iter().any(|o| matches!(o, IrOp::F32ToI32(_))), "f16->int missing");
    assert!(ops.iter().any(|o| matches!(o, IrOp::F32ToU32(_))), "f16->uint missing");
    // 3 fma forms + dot2's two
    let fmas = ops.iter().filter(|o| matches!(o, IrOp::FFma(_, _, _))).count();
    assert_eq!(fmas, 5, "fma count");
    // the 16-bit results merge into the destination half
    let inserts = ops.iter().filter(|o| matches!(o, IrOp::BitFieldInsert { .. })).count();
    assert_eq!(inserts, 7, "half-preserving writes: 2 cvt->f16, 2 cvt->int, 3 fma");
}

/// shc-ds-inc-dec: DS_INC/DEC_U32 (and RTN) become shared Inc/Dec atomics; only RTN writes a result.
#[test]
fn ds_inc_dec_translate_to_shared_atomics() {
    use psvi_shc_decode::{Instruction, Opcode, Program};
    use psvi_shc_ir::AtomicOp;
    let vgpr = |r: u32| {
        let mut o = psvi_shc_decode::Operand::default();
        o.kind = psvi_shc_decode::OperandKind::Vgpr;
        o.reg = r;
        o
    };
    let inst = |opcode: Opcode, pc: u32| {
        let mut i = Instruction::default();
        i.opcode = opcode;
        i.family = psvi_shc_decode::Family::Ds;
        i.dst = vgpr(10);
        i.src0 = vgpr(1);
        i.src1 = vgpr(2);
        i.pc = pc;
        i
    };
    let mut end = Instruction::default();
    end.opcode = Opcode::SEndpgm;
    end.family = psvi_shc_decode::Family::Sopp;
    end.pc = 0x100;
    let program = Program {
        instructions: vec![
            inst(Opcode::DsIncU32, 0),
            inst(Opcode::DsIncRtnU32, 8),
            inst(Opcode::DsDecU32, 16),
            inst(Opcode::DsDecRtnU32, 24),
            end,
        ],
        decoded_words: 8,
        has_swap_pc: false,
    };
    let cfg = TranslateConfig { stage: Stage::Compute, shader_hash: 0xd5, run_optimizations: false, ..TranslateConfig::default() };
    let ir = translate_program(&program, &cfg).unwrap();
    let ops: Vec<&IrOp> = ir.blocks.iter().flat_map(|b| b.insts.iter().map(|i| &i.op)).collect();
    let n = |want: AtomicOp| ops.iter().filter(|o| matches!(o, IrOp::SharedAtomic { op, .. } if *op == want)).count();
    assert_eq!(n(AtomicOp::Inc), 2);
    assert_eq!(n(AtomicOp::Dec), 2);
    assert!(ir.resources.uses_shared_memory);
}

/// shc-float64-vector: the double-precision vector ops translate (they were UnsupportedOpcode):
/// operands are register pairs with a literal in the high word and abs/neg on it, results are
/// written as pairs, conversions and compares map to the reference predicates (Vector.cpp:191-246,
/// :362-365, :469-505; Translate.cpp:238-253).
#[test]
fn float64_vector_ops_translate() {
    use psvi_shc_decode::{Instruction, Opcode, Operand, OperandKind, Program};
    use psvi_shc_ir::{F64Cmp, F64Op};
    let op = |kind: OperandKind, reg: u32| {
        let mut o = Operand::default();
        o.kind = kind;
        o.reg = reg;
        o
    };
    let vgpr = |r: u32| op(OperandKind::Vgpr, r);
    let mut end = Instruction::default();
    end.opcode = Opcode::SEndpgm;
    end.family = psvi_shc_decode::Family::Sopp;
    end.pc = 0x100;
    let run = |mut i: Instruction| {
        i.pc = 0;
        let program = Program { instructions: vec![i, end.clone()], ..Program::default() };
        translate_program(
            &program,
            &TranslateConfig { stage: Stage::Compute, shader_hash: 0xabcd, run_optimizations: false, ..TranslateConfig::default() },
        )
        .expect("f64 opcodes must translate")
    };
    let insts = |ir: &psvi_shc_ir::IrProgram| ir.blocks.iter().flat_map(|b| b.insts.clone()).collect::<Vec<_>>();
    let const_of = |ir: &psvi_shc_ir::IrProgram, v: psvi_shc_ir::ValueId| {
        ir.blocks.iter().flat_map(|b| b.insts.iter()).find_map(|i| (i.id == v).then(|| if let IrOp::ConstU32(x) = i.op { Some(x) } else { None }).flatten())
    };
    let alu = |opcode: Opcode| {
        let mut i = Instruction::default();
        i.opcode = opcode;
        i.family = psvi_shc_decode::Family::Vop3;
        i.dst = vgpr(0);
        i.src0 = vgpr(2);
        i.src1 = vgpr(4);
        i.src2 = vgpr(6);
        i
    };
    // (opcode, op, words per call): operand count drives the argument list length
    for (opcode, want, words) in [
        (Opcode::VAddF64, F64Op::Add, 4),
        (Opcode::VMulF64, F64Op::Mul, 4),
        (Opcode::VMinF64, F64Op::Min, 4),
        (Opcode::VMaxF64, F64Op::Max, 4),
        (Opcode::VFmaF64, F64Op::Fma, 6),
        (Opcode::VRcpF64, F64Op::Rcp, 2),
        (Opcode::VFractF64, F64Op::Fract, 2),
        (Opcode::VTruncF64, F64Op::Trunc, 2),
        (Opcode::VCeilF64, F64Op::Ceil, 2),
        (Opcode::VFloorF64, F64Op::Floor, 2),
    ] {
        let ir = run(alu(opcode));
        let all = insts(&ir);
        let (id, args) = all
            .iter()
            .find_map(|i| if let IrOp::F64Alu { op, args } = &i.op { (*op == want).then(|| (i.id, args.clone())) } else { None })
            .unwrap_or_else(|| panic!("{opcode:?}: no F64Alu {want:?}"));
        assert_eq!(args.len(), words, "{opcode:?}: argument words");
        assert!(ir.resources.uses_float64, "{opcode:?}: uses_float64");
        let extracts: Vec<u8> = all
            .iter()
            .filter_map(|i| if let IrOp::ExtractElement { composite, index } = i.op { (composite == id).then_some(index) } else { None })
            .collect();
        assert_eq!(extracts, vec![0, 1], "{opcode:?}: the pair result is written as two words");
    }
    // a literal source fills the high word only; abs and negate act on the high word
    let mut i = alu(Opcode::VMulF64);
    i.src1 = op(OperandKind::LiteralConstant, 0);
    i.src1.value = 0x4000_0000;
    i.src0.absolute = true;
    let ir = run(i);
    let all = insts(&ir);
    let args = all.iter().find_map(|i| if let IrOp::F64Alu { args, .. } = &i.op { Some(args.clone()) } else { None }).unwrap();
    assert_eq!(const_of(&ir, args[2]), Some(0), "literal low word is zero");
    assert_eq!(const_of(&ir, args[3]), Some(0x4000_0000), "literal fills the high word");
    assert!(
        all.iter().any(|i| i.id == args[1] && matches!(i.op, IrOp::BitAnd(..))),
        "abs masks the high word"
    );
    // conversions
    for (opcode, want) in [(Opcode::VCvtF64I32, F64Op::FromI32), (Opcode::VCvtF64U32, F64Op::FromU32), (Opcode::VCvtF64F32, F64Op::FromF32)] {
        let ir = run(alu(opcode));
        assert!(insts(&ir).iter().any(|i| matches!(&i.op, IrOp::F64Alu { op, args } if *op == want && args.len() == 1)), "{opcode:?}");
    }
    let ir = run(alu(Opcode::VCvtF32F64));
    assert!(
        insts(&ir).iter().any(|i| matches!(&i.op, IrOp::F64Alu { op: F64Op::ToF32, args } if args.len() == 2) && i.ty == psvi_shc_ir::IrType::U32),
        "F32 from F64 is a one-word result"
    );
    // compares: reference predicates, constants read no source
    for (opcode, want) in [
        (Opcode::VCmpEqF64, Some(F64Cmp::OrdEq)),
        (Opcode::VCmpLgF64, Some(F64Cmp::OrdNe)),
        (Opcode::VCmpNlgF64, Some(F64Cmp::UnordEq)),
        (Opcode::VCmpNeqF64, Some(F64Cmp::UnordNe)),
        (Opcode::VCmpNleF64, Some(F64Cmp::UnordGt)),
        (Opcode::VCmpNltF64, Some(F64Cmp::UnordGe)),
        (Opcode::VCmpNgeF64, Some(F64Cmp::UnordLt)),
        (Opcode::VCmpNgtF64, Some(F64Cmp::UnordLe)),
        (Opcode::VCmpxLtF64, Some(F64Cmp::OrdLt)),
        (Opcode::VCmpxOF64, Some(F64Cmp::Ordered)),
        (Opcode::VCmpUF64, Some(F64Cmp::Unordered)),
        (Opcode::VCmpFF64, None),
        (Opcode::VCmpxTruF64, None),
    ] {
        let mut i = alu(opcode);
        i.family = psvi_shc_decode::Family::Vopc;
        let ir = run(i);
        let got = insts(&ir).iter().find_map(|i| if let IrOp::F64Compare { pred, .. } = i.op { Some(pred) } else { None });
        assert_eq!(got, want, "{opcode:?}");
    }
}

/// shc-cmp-const-compare: constant compares emit a constant mask with no operand reads.
#[test]
fn constant_compares_emit_const_masks() {
    use psvi_shc_decode::{Instruction, Opcode, Program};
    let vgpr = |r: u32| {
        let mut o = psvi_shc_decode::Operand::default();
        o.kind = psvi_shc_decode::OperandKind::Vgpr;
        o.reg = r;
        o
    };
    let inst = |opcode: Opcode, pc: u32| {
        let mut i = Instruction::default();
        i.opcode = opcode;
        i.family = psvi_shc_decode::Family::Vopc;
        i.dst = vgpr(0);
        i.src0 = vgpr(2);
        i.src1 = vgpr(4);
        i.pc = pc;
        i
    };
    let mut end = Instruction::default();
    end.opcode = Opcode::SEndpgm;
    end.family = psvi_shc_decode::Family::Sopp;
    end.pc = 0x100;
    let program = Program {
        instructions: vec![
            inst(Opcode::VCmpFI32, 0),
            inst(Opcode::VCmpTU32, 4),
            inst(Opcode::VCmpTI64, 8),
            inst(Opcode::VCmpxFI64, 12),
            end,
        ],
        decoded_words: 20,
        has_swap_pc: false,
    };
    let cfg = TranslateConfig { stage: Stage::Compute, shader_hash: 0xc31, run_optimizations: false, ..TranslateConfig::default() };
    let ir = translate_program(&program, &cfg).unwrap();
    // translates without UnsupportedOpcode and produces no arithmetic compares at all
    let ops: Vec<&IrOp> = ir.blocks.iter().flat_map(|b| b.insts.iter().map(|i| &i.op)).collect();
    assert!(!ops.iter().any(|o| matches!(o, IrOp::CmpEq(_, _) | IrOp::CmpLtU(_, _) | IrOp::CmpLtS(_, _))), "constant compares read nothing");
}

/// shc-ds-64bit-atomics: DS_ADD/OR_U64 and DS_MAX_RTN_U64 become u64-view shared atomics;
/// only the RTN form writes the old pair back.
#[test]
fn ds_64bit_atomics_translate_with_op() {
    use psvi_shc_decode::{Instruction, Opcode, Program};
    use psvi_shc_ir::AtomicOp;
    let vgpr = |r: u32| {
        let mut o = psvi_shc_decode::Operand::default();
        o.kind = psvi_shc_decode::OperandKind::Vgpr;
        o.reg = r;
        o
    };
    let inst = |opcode: Opcode, pc: u32| {
        let mut i = Instruction::default();
        i.opcode = opcode;
        i.family = psvi_shc_decode::Family::Ds;
        i.dst = vgpr(10);
        i.src0 = vgpr(1);
        i.src1 = vgpr(2);
        i.pc = pc;
        i
    };
    let mut end = Instruction::default();
    end.opcode = Opcode::SEndpgm;
    end.family = psvi_shc_decode::Family::Sopp;
    end.pc = 0x100;
    let program = Program {
        instructions: vec![
            inst(Opcode::DsAddU64, 0),
            inst(Opcode::DsOrB64, 8),
            inst(Opcode::DsMaxRtnU64, 16),
            end,
        ],
        decoded_words: 8,
        has_swap_pc: false,
    };
    let cfg = TranslateConfig { stage: Stage::Compute, shader_hash: 0xd64, run_optimizations: false, ..TranslateConfig::default() };
    let ir = translate_program(&program, &cfg).unwrap();
    let ops: Vec<&IrOp> = ir.blocks.iter().flat_map(|b| b.insts.iter().map(|i| &i.op)).collect();
    let n = |want: AtomicOp| ops.iter().filter(|o| matches!(o, IrOp::SharedAtomic64 { op, .. } if *op == want)).count();
    assert_eq!(n(AtomicOp::Add), 1, "add64");
    assert_eq!(n(AtomicOp::Or), 1, "or64");
    assert_eq!(n(AtomicOp::UMax), 1, "umax64");
    assert!(ir.resources.uses_int64_atomics, "int64 atomics capability flagged");
}

/// shc-msad-u8: four byte-lane differences, each masked by its nonzero reference byte.
#[test]
fn msad_u8_accumulates_masked_byte_diffs() {
    use psvi_shc_decode::{Instruction, Opcode, Program};
    let vgpr = |r: u32| {
        let mut o = psvi_shc_decode::Operand::default();
        o.kind = psvi_shc_decode::OperandKind::Vgpr;
        o.reg = r;
        o
    };
    let mut i = Instruction::default();
    i.opcode = Opcode::VMsadU8;
    i.family = psvi_shc_decode::Family::Vop3;
    i.dst = vgpr(10);
    i.src0 = vgpr(1);
    i.src1 = vgpr(2);
    i.src2 = vgpr(3);
    let mut end = Instruction::default();
    end.opcode = Opcode::SEndpgm;
    end.family = psvi_shc_decode::Family::Sopp;
    end.pc = 0x100;
    let program = Program { instructions: vec![i, end], decoded_words: 8, has_swap_pc: false };
    let cfg = TranslateConfig { stage: Stage::Compute, shader_hash: 0xad, run_optimizations: false, ..TranslateConfig::default() };
    let ir = translate_program(&program, &cfg).unwrap();
    let ops: Vec<&IrOp> = ir.blocks.iter().flat_map(|b| b.insts.iter().map(|i| &i.op)).collect();
    let extracts = ops.iter().filter(|o| matches!(o, IrOp::BitFieldExtractU { .. })).count();
    assert_eq!(extracts, 8, "4 lhs + 4 rhs byte extracts");
    let smaxes = ops.iter().filter(|o| matches!(o, IrOp::SMax(_, _))).count();
    assert_eq!(smaxes, 4, "one abs per byte");
    let selects = ops.iter().filter(|o| matches!(o, IrOp::Select { .. })).count();
    assert!(selects >= 4, "zero-byte masking");
    let adds = ops.iter().filter(|o| matches!(o, IrOp::IAdd(_, _))).count();
    assert!(adds >= 4, "accumulation chain");
}

/// DS_WRITE_B8_D16_HI stores the source register's high half like the B16 form.
#[test]
fn ds_write_b8_d16_hi_uses_high_half() {
    use psvi_shc_decode::{Instruction, Opcode, Program};
    let vgpr = |r: u32| {
        let mut o = psvi_shc_decode::Operand::default();
        o.kind = psvi_shc_decode::OperandKind::Vgpr;
        o.reg = r;
        o
    };
    let inst = |opcode: Opcode, pc: u32| {
        let mut i = Instruction::default();
        i.opcode = opcode;
        i.family = psvi_shc_decode::Family::Ds;
        i.dst = vgpr(10);
        i.src0 = vgpr(1);
        i.src1 = vgpr(2);
        i.pc = pc;
        i
    };
    let mut end = Instruction::default();
    end.opcode = Opcode::SEndpgm;
    end.family = psvi_shc_decode::Family::Sopp;
    end.pc = 0x100;
    let program = Program {
        instructions: vec![inst(Opcode::DsWriteB8D16Hi, 0), end],
        decoded_words: 4,
        has_swap_pc: false,
    };
    let cfg = TranslateConfig { stage: Stage::Compute, shader_hash: 0xd8, run_optimizations: false, ..TranslateConfig::default() };
    let ir = translate_program(&program, &cfg).unwrap();
    let ops: Vec<&IrOp> = ir.blocks.iter().flat_map(|b| b.insts.iter().map(|i| &i.op)).collect();
    // the high-half shift and the byte-preserving atomic pair
    assert!(ops.iter().any(|o| matches!(o, IrOp::LShr(_, _))), "no high-half shift");
    let atomics = ops.iter().filter(|o| matches!(o, IrOp::SharedAtomic { .. })).count();
    assert_eq!(atomics, 2, "clear+set atomic pair");
}

#[test]
fn flat_subword_memory_ops_translate() {
    use psvi_shc_decode::{Instruction, Opcode, Operand, OperandKind, Program};
    let op = |kind: OperandKind, reg: u32| {
        let mut o = Operand::default();
        o.kind = kind;
        o.reg = reg;
        o
    };
    let vgpr = |r: u32| op(OperandKind::Vgpr, r);
    let mut end = Instruction::default();
    end.opcode = Opcode::SEndpgm;
    end.family = psvi_shc_decode::Family::Sopp;
    end.pc = 0x100;
    let run = |mut i: Instruction| {
        i.pc = 0;
        let program = Program { instructions: vec![i, end.clone()], ..Program::default() };
        translate_program(
            &program,
            &TranslateConfig { stage: Stage::Compute, shader_hash: 0xabcd, run_optimizations: false, ..TranslateConfig::default() },
        )
    };
    let subword_loads = |ir: &psvi_shc_ir::IrProgram| {
        ir.blocks
            .iter()
            .flat_map(|b| b.insts.iter())
            .filter_map(|i| {
                if let IrOp::DeviceAddrLoadSubword { bits, sign_extend, .. } = i.op { Some((bits, sign_extend)) } else { None }
            })
            .collect::<Vec<_>>()
    };
    // each byte/short load lowers to a byte-granular subword load with the sign of the opcode
    for (opcode, bits, sign_extend) in [
        (Opcode::FlatLoadUbyte, 8u8, false),
        (Opcode::FlatLoadSbyte, 8u8, true),
        (Opcode::FlatLoadUshort, 16u8, false),
        (Opcode::FlatLoadSshort, 16u8, true),
    ] {
        let mut i = Instruction::default();
        i.opcode = opcode;
        i.dst = vgpr(2);
        i.src0 = vgpr(4);
        i.src1 = vgpr(5);
        let ir = run(i).expect("flat subword load translates");
        assert_eq!(subword_loads(&ir), vec![(bits, sign_extend)], "{opcode:?}");
    }
    // the D16 forms merge into the destination half selected by the decoder's sdwa_sel
    for (opcode, hi) in [(Opcode::FlatLoadShortD16, false), (Opcode::FlatLoadShortD16Hi, true)] {
        let mut i = Instruction::default();
        i.opcode = opcode;
        i.dst = vgpr(2);
        i.dst.sdwa_sel = if hi { 5 } else { 4 };
        i.src0 = vgpr(4);
        i.src1 = vgpr(5);
        let ir = run(i).expect("flat d16 load translates");
        assert_eq!(subword_loads(&ir), vec![(16u8, false)], "{opcode:?}");
        let inserts = ir
            .blocks
            .iter()
            .flat_map(|b| b.insts.iter())
            .filter_map(|i| {
                if let IrOp::BitFieldInsert { offset, count, .. } = i.op { Some((offset, count)) } else { None }
            })
            .collect::<Vec<_>>();
        assert_eq!(inserts.len(), 1, "{opcode:?}: one half merge");
    }
    // stores narrow the source lane to the width
    for (opcode, bits) in [(Opcode::FlatStoreByte, 8u8), (Opcode::FlatStoreShort, 16u8)] {
        let mut i = Instruction::default();
        i.opcode = opcode;
        i.dst = vgpr(3);
        i.src0 = vgpr(4);
        i.src1 = vgpr(5);
        let ir = run(i).expect("flat subword store translates");
        let stores = ir
            .blocks
            .iter()
            .flat_map(|b| b.insts.iter())
            .filter_map(|i| if let IrOp::DeviceAddrStoreSubword { bits, .. } = i.op { Some(bits) } else { None })
            .collect::<Vec<_>>();
        assert_eq!(stores, vec![bits], "{opcode:?}");
        let narrows = ir
            .blocks
            .iter()
            .flat_map(|b| b.insts.iter())
            .filter(|i| matches!(i.op, IrOp::BitFieldExtractU { .. }))
            .count();
        assert_eq!(narrows, 1, "{opcode:?}: the lane is narrowed before the store");
    }
}

/// shc-ds-mskor: DS_MSKOR_B32 is a shared MaskedOr atomic with the mask in the compare slot.
#[test]
fn ds_mskor_translates_to_masked_or() {
    use psvi_shc_decode::{Instruction, Opcode, Program};
    use psvi_shc_ir::AtomicOp;
    let vgpr = |r: u32| {
        let mut o = psvi_shc_decode::Operand::default();
        o.kind = psvi_shc_decode::OperandKind::Vgpr;
        o.reg = r;
        o
    };
    let mut i = Instruction::default();
    i.opcode = Opcode::DsMskorB32;
    i.family = psvi_shc_decode::Family::Ds;
    i.dst = vgpr(10);
    i.src0 = vgpr(1);
    i.src1 = vgpr(2);
    i.src2 = vgpr(3);
    let mut end = Instruction::default();
    end.opcode = Opcode::SEndpgm;
    end.family = psvi_shc_decode::Family::Sopp;
    end.pc = 0x100;
    let program = Program { instructions: vec![i, end], decoded_words: 8, has_swap_pc: false };
    let cfg = TranslateConfig { stage: Stage::Compute, shader_hash: 0x1c, run_optimizations: false, ..TranslateConfig::default() };
    let ir = translate_program(&program, &cfg).unwrap();
    let ops: Vec<&IrOp> = ir.blocks.iter().flat_map(|b| b.insts.iter().map(|i| &i.op)).collect();
    let n = ops.iter().filter(|o| matches!(o, IrOp::SharedAtomic { op: AtomicOp::MaskedOr, compare: Some(_), .. })).count();
    assert_eq!(n, 1, "one masked-or with the mask in the compare slot");
}

/// shc-cmp-consts: V_CMP_F/V_CMP_T integer compares are constants and do not read their
/// sources at all (Vector.cpp:27-35, :79-87; EmitCompareConstant, Compare.cpp:14-18). This
/// covers the non-X 32-bit forms and the I64 forms; the already-supported X/U64 forms are
/// regression coverage for the same rule.
#[test]
fn integer_constant_compares_lower_without_reading_sources() {
    use psvi_shc_decode::{Family, Instruction, Opcode, Operand, OperandKind, Program};

    let sgpr = |r: u32| {
        let mut o = Operand::default();
        o.kind = OperandKind::Sgpr;
        o.reg = r;
        o
    };
    let vcc = || {
        let mut o = Operand::default();
        o.kind = OperandKind::VccLo;
        o
    };
    let inst = |opcode: Opcode, pc: u32| {
        let mut i = Instruction::default();
        i.opcode = opcode;
        i.family = Family::Vopc;
        i.dst = vcc();
        i.src0 = sgpr(20);
        i.src1 = sgpr(22);
        i.pc = pc;
        i
    };
    let mut end = Instruction::default();
    end.opcode = Opcode::SEndpgm;
    end.family = Family::Sopp;
    end.pc = 0x100;

    for (opcode, want) in [
        (Opcode::VCmpFI32, false),
        (Opcode::VCmpTI32, true),
        (Opcode::VCmpFU32, false),
        (Opcode::VCmpTU32, true),
        (Opcode::VCmpFI64, false),
        (Opcode::VCmpTI64, true),
        (Opcode::VCmpxFI32, false),
        (Opcode::VCmpxTI32, true),
        (Opcode::VCmpxFU32, false),
        (Opcode::VCmpxTU32, true),
        (Opcode::VCmpFU64, false),
        (Opcode::VCmpTU64, true),
        (Opcode::VCmpxFI64, false),
        (Opcode::VCmpxTI64, true),
        (Opcode::VCmpxFU64, false),
        (Opcode::VCmpxTU64, true),
    ] {
        let program = Program { instructions: vec![inst(opcode, 0), end.clone()], ..Program::default() };
        let ir = translate_program(
            &program,
            &TranslateConfig { stage: Stage::Vertex, shader_hash: 0xc0de, run_optimizations: false, ..TranslateConfig::default() },
        )
        .unwrap_or_else(|e| panic!("{opcode:?}: constant compare must translate: {e:?}"));
        assert!(
            !ir.resources.user_data_used.iter().any(|r| (20..=23).contains(r)),
            "{opcode:?}: constant compare read its source registers: {:?}",
            ir.resources.user_data_used
        );
        let const_id = |value: bool| {
            ir.blocks
                .iter()
                .flat_map(|b| b.insts.iter())
                .find_map(|i| matches!(i.op, IrOp::ConstBool(x) if x == value).then_some(i.id))
                .expect("boolean constant")
        };
        let true_id = const_id(true);
        let false_id = const_id(false);
        let active = ir.blocks.iter().flat_map(|b| b.insts.iter()).filter_map(|i| match i.op {
            IrOp::BoolAnd(a, b) => Some((a, b)),
            _ => None,
        });
        let expected = if want {
            (true_id, true_id)
        } else {
            (true_id, false_id)
        };
        assert!(
            active.into_iter().any(|x| x == expected),
            "{opcode:?}: incoming EXEC and the constant {want} must form the result mask"
        );
    }
}

#[test]
fn buffer_atomic64_x2_translate() {
    use psvi_shc_decode::{Instruction, Opcode, Operand, OperandKind, Program};
    use psvi_shc_ir::AtomicOp;
    let op = |kind: OperandKind, reg: u32| {
        let mut o = Operand::default();
        o.kind = kind;
        o.reg = reg;
        o
    };
    let vgpr = |r: u32| op(OperandKind::Vgpr, r);
    let sgpr = |r: u32| op(OperandKind::Sgpr, r);
    let mut end = Instruction::default();
    end.opcode = Opcode::SEndpgm;
    end.family = psvi_shc_decode::Family::Sopp;
    end.pc = 0x100;
    let run = |mut i: Instruction| {
        i.pc = 0;
        let program = Program { instructions: vec![i, end.clone()], ..Program::default() };
        translate_program(
            &program,
            &TranslateConfig { stage: Stage::Compute, shader_hash: 0xabcd, run_optimizations: false, ..TranslateConfig::default() },
        )
    };
    for (opcode, want) in [
        (Opcode::BufferAtomicAddX2, AtomicOp::Add),
        (Opcode::BufferAtomicUminX2, AtomicOp::UMin),
        (Opcode::BufferAtomicAndX2, AtomicOp::And),
    ] {
        let mut i = Instruction::default();
        i.opcode = opcode;
        i.dst = vgpr(4);
        i.src1 = sgpr(8);
        i.glc = true;
        let ir = run(i).expect("x2 atomic translates");
        let atomics = ir
            .blocks
            .iter()
            .flat_map(|b| b.insts.iter())
            .filter_map(|x| if let IrOp::BufferAtomic64 { op, .. } = x.op { Some(op) } else { None })
            .collect::<Vec<_>>();
        assert_eq!(atomics, vec![want], "{opcode:?}");
        assert!(ir.resources.uses_int64_atomics, "{opcode:?}: the u64 buffer view is needed");
        // glc: the old qword is written back as a pair of extracts
        let extracts = ir
            .blocks
            .iter()
            .flat_map(|b| b.insts.iter())
            .filter(|x| matches!(x.op, IrOp::ExtractElement { .. }))
            .count();
        assert!(extracts >= 2, "{opcode:?}: the result pair is extracted, got {extracts}");
    }
}

/// BUFFER_ATOMIC_FMIN/FMAX translate to float min/max buffer atomics
/// (BufferAtomicFMin32/FMax32, Memory.cpp:1056-1059), glc writes the old dword back.
#[test]
fn buffer_atomic_fminmax_translate() {
    use psvi_shc_decode::{Instruction, Opcode, Operand, OperandKind, Program};
    use psvi_shc_ir::AtomicOp;
    let op = |kind: OperandKind, reg: u32| {
        let mut o = Operand::default();
        o.kind = kind;
        o.reg = reg;
        o
    };
    let mut end = Instruction::default();
    end.opcode = Opcode::SEndpgm;
    end.family = psvi_shc_decode::Family::Sopp;
    end.pc = 0x100;
    for (opcode, want) in [(Opcode::BufferAtomicFmin, AtomicOp::FMin), (Opcode::BufferAtomicFmax, AtomicOp::FMax)] {
        let mut i = Instruction::default();
        i.opcode = opcode;
        i.dst = op(OperandKind::Vgpr, 4);
        i.src1 = op(OperandKind::Sgpr, 8);
        i.glc = true;
        let program = Program { instructions: vec![i, end.clone()], ..Program::default() };
        let ir = translate_program(
            &program,
            &TranslateConfig { stage: Stage::Compute, shader_hash: 0xabce, run_optimizations: false, ..TranslateConfig::default() },
        )
        .unwrap_or_else(|e| panic!("{opcode:?} translates: {e:?}"));
        let atomics: Vec<AtomicOp> = ir
            .blocks
            .iter()
            .flat_map(|b| b.insts.iter())
            .filter_map(|x| if let IrOp::BufferAtomic { op, .. } = x.op { Some(op) } else { None })
            .collect();
        assert_eq!(atomics, vec![want], "{opcode:?}");
    }
}
