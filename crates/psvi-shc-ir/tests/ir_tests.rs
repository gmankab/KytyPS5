// GPL-2.0-only. Unit tests for psvi-shc-ir.

use psvi_shc_decode::{Family, Instruction, Opcode, Program, decode_program};
use psvi_shc_ir::{
    AccessFlags, FailureKind, IrOp, IrProgram, IrType, ResourceSource, Stage, TerminatorKind,
    Uniformity, build_graph, optimize,
};

const S_ENDPGM: u32 = 0xbf81_0000;

#[test]
fn bvh_intersections_do_not_consume_reference_plan_entries() {
    use psvi_shc_ir::refplan::{RefMemoryEntry, kind, pair_entries};

    let mimg = |pc, opcode| Instruction {
        pc,
        family: Family::Mimg,
        opcode,
        word_count: 2,
        ..Instruction::default()
    };
    let program = Program {
        instructions: vec![
            mimg(0, Opcode::ImageLoad),
            mimg(8, Opcode::ImageBvhIntersectRay),
            mimg(16, Opcode::ImageBvh8IntersectRay),
            mimg(24, Opcode::ImageLoad),
            Instruction { pc: 32, family: Family::Sopp, opcode: Opcode::SEndpgm, ..Instruction::default() },
        ],
        decoded_words: 9,
        ..Program::default()
    };
    let image = RefMemoryEntry { kind: kind::IMAGE, data_bits: 32, ..RefMemoryEntry::default() };

    let pairs = pair_entries(&program, &[image.clone(), image], false).unwrap();
    assert_eq!(pairs, [(0, 0), (24, 1)].into());
}

#[test]
fn cfg_builds_if_else_and_loop() {
    // 0: s_cbranch_scc0 +2 (target = word 3, pc = 12)
    // 1: s_nop 0
    // 2: s_branch +1       (target = word 4, pc = 16)
    // 3: s_nop 0
    // 4: s_endpgm
    let code = [
        0xbf80_0000 | (0x04 << 16) | 2,
        0xbf80_0000,
        0xbf80_0000 | (0x02 << 16) | 1,
        0xbf80_0000,
        S_ENDPGM,
    ];
    let prog = decode_program(&code).unwrap();
    let cfg = build_graph(&prog);
    assert_eq!(cfg.failure_kind, FailureKind::None);
    assert_eq!(cfg.blocks.len(), 4);
    assert_eq!(cfg.blocks[0].terminator.kind, TerminatorKind::ConditionalBranch);
    // Merge block of the diamond must be block 3 (pc 16, S_ENDPGM).
    assert_eq!(cfg.blocks[0].terminator.merge_block, Some(3));
    assert!(cfg.dominates(0, 3));

    // Simple loop:
    // 0: s_nop 0
    // 1: s_cbranch_scc1 -2 (pc=4 -> target = 4 + 4 - 8 = 0)
    // 2: s_endpgm
    let back_off = (-2i16 as u16) as u32;
    let loop_code = [0xbf80_0000, 0xbf80_0000 | (0x05 << 16) | back_off, S_ENDPGM];
    let loop_prog = decode_program(&loop_code).unwrap();
    let loop_cfg = build_graph(&loop_prog);
    assert_eq!(loop_cfg.failure_kind, FailureKind::None);
    assert_eq!(loop_cfg.natural_loops.len(), 1);
    assert_eq!(loop_cfg.natural_loops[0].header, 0);
    assert!(loop_cfg.blocks[0].terminator.loop_header);
}

#[test]
fn opt_coalesces_scalar_constant_loads_and_folds_and_dce() {
    let mut prog = IrProgram::new(Stage::Compute, 0x1234, 64);
    let bb = prog.add_block();
    let ro_buf = prog.resources.get_or_insert_buffer(
        ResourceSource::UserData {
            start_sgpr: 0,
            dwords: 4,
        },
        AccessFlags::READ,
        true,
        false,
    );
    let rw_buf = prog.resources.get_or_insert_buffer(
        ResourceSource::UserData {
            start_sgpr: 4,
            dwords: 4,
        },
        AccessFlags::WRITE,
        false,
        false,
    );

    // 4 consecutive scalar constant loads from read-only buffer at offsets 0, 1, 2, 3
    let c0 = prog.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(0));
    let c1 = prog.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(1));
    let c2 = prog.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(2));
    let c3 = prog.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(3));

    let l0 = prog.emit(
        bb,
        IrType::U32,
        Uniformity::Uniform,
        IrOp::BufferLoad {
            buffer: ro_buf,
            dword_offset: c0,
            count: 1,
            unchecked_bounds: true,
        },
    );
    let l1 = prog.emit(
        bb,
        IrType::U32,
        Uniformity::Uniform,
        IrOp::BufferLoad {
            buffer: ro_buf,
            dword_offset: c1,
            count: 1,
            unchecked_bounds: true,
        },
    );
    let l2 = prog.emit(
        bb,
        IrType::U32,
        Uniformity::Uniform,
        IrOp::BufferLoad {
            buffer: ro_buf,
            dword_offset: c2,
            count: 1,
            unchecked_bounds: true,
        },
    );
    let l3 = prog.emit(
        bb,
        IrType::U32,
        Uniformity::Uniform,
        IrOp::BufferLoad {
            buffer: ro_buf,
            dword_offset: c3,
            count: 1,
            unchecked_bounds: true,
        },
    );

    // Dead computation that should be folded + eliminated
    let dead = prog.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::IAdd(c1, c2));
    let _ = dead;

    // Varying store using all 4 loaded values
    let tid = prog.emit(
        bb,
        IrType::U32,
        Uniformity::Varying,
        IrOp::GetGlobalInvocationId(0),
    );
    let s01 = prog.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::IAdd(l0, l1));
    let s23 = prog.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::IAdd(l2, l3));
    let sum = prog.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::IAdd(s01, s23));
    let out = prog.emit(bb, IrType::U32, Uniformity::Varying, IrOp::IAdd(sum, tid));
    prog.emit(
        bb,
        IrType::Void,
        Uniformity::Varying,
        IrOp::BufferStore {
            buffer: rw_buf,
            dword_offset: tid,
            values: vec![out],
        },
    );

    let stats = optimize(&mut prog);
    assert_eq!(stats.folded_constants, 1);
    assert_eq!(stats.coalesced_loads, 3); // 4 scalar loads -> 1 Vec4 load (3 saved!)
    assert!(stats.removed_dead_insts >= 1);

    let wide_loads = prog.blocks[0]
        .insts
        .iter()
        .filter(|i| matches!(i.op, IrOp::BufferLoad { count: 4, .. }))
        .count();
    assert_eq!(wide_loads, 1);
}

/// The structurizer (port of the reference's goto elimination) turns a loop with two exits and a
/// forward jump into a reducible graph with loop and selection merges declared, block ids in a
/// dominator-respecting order and no unreachable blocks.
#[test]
fn structurize_multi_exit_loop() {
    let sopp = |op: u32, off: i16| 0xbf80_0000 | (op << 16) | u32::from(off as u16);
    // 0: s_cbranch_scc0 +3  -> word 4
    // 1: s_nop 0
    // 2: s_cbranch_vccz -3  -> word 0 (back edge)
    // 3: s_branch +1        -> word 5
    // 4: s_nop 0
    // 5: s_endpgm
    let code = [sopp(4, 3), 0xbf80_0000, sopp(6, -3), sopp(2, 1), 0xbf80_0000, S_ENDPGM];
    let prog = decode_program(&code).unwrap();
    let native = build_graph(&prog);
    assert_eq!(native.failure_kind, FailureKind::None);
    let g = psvi_shc_ir::structurize(&native).expect("structured");
    assert!(!g.irreducible);
    let mut loops = 0;
    for b in &g.blocks {
        if b.id != g.entry_block {
            assert!(!b.predecessors.is_empty(), "block {} unreachable", b.id);
        }
        for &d in &b.dominators {
            assert!(d <= b.id, "dominator {d} placed after block {}", b.id);
        }
        if b.terminator.loop_header {
            loops += 1;
            assert!(b.terminator.merge_block.is_some() && b.terminator.continue_block.is_some());
        }
        // every instruction range is a real guest range
        assert!(b.inst_begin <= b.inst_end && b.inst_end <= prog.instructions.len());
    }
    assert!(loops >= 1);
    // all guest instructions are still covered
    let covered: usize = g.blocks.iter().map(|b| b.inst_end - b.inst_begin).sum();
    assert_eq!(covered, prog.instructions.len());
}

#[test]
fn finite_sampler_descriptors_merge_into_root_and_literal_leaves() {
    use psvi_shc_ir::ir::SamplerResource;
    use psvi_shc_ir::types::{BlockId, SamplerId, ValueId};
    use psvi_shc_ir::{ImageDimension, compact_resources, merge_equivalent_resources};

    let mut prog = IrProgram::new(Stage::Compute, 0x1234, 64);
    let b0 = prog.add_block();
    let b1 = prog.add_block();
    let bj = prog.add_block();
    let leaf = |prog: &mut IrProgram, b: BlockId, base: u32| -> Vec<ValueId> {
        (0..4)
            .map(|i| prog.emit(b, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(base + i)))
            .collect()
    };
    // two literal leaf descriptors selected by Phis in the join block
    let a = leaf(&mut prog, b0, 0xA0);
    let c = leaf(&mut prog, b1, 0xB0);
    let phis = |prog: &mut IrProgram| -> Vec<ValueId> {
        (0..4)
            .map(|i| {
                prog.emit(
                    bj,
                    IrType::U32,
                    Uniformity::Uniform,
                    IrOp::Phi { incoming: vec![(b0, a[i]), (b1, c[i])] },
                )
            })
            .collect()
    };
    let p1 = phis(&mut prog);
    let p2 = phis(&mut prog); // structurally identical: must merge with p1's sampler
    let image = prog.resources.get_or_insert_image(
        ResourceSource::Fixed(0),
        AccessFlags { read: true, written: false, atomic: false },
        ImageDimension::Dim2D,
        false,
        false,
        false,
        false,
    );
    let half = prog.emit(bj, IrType::F32, Uniformity::Uniform, IrOp::ConstF32(0x3f00_0000));
    let add_sampler = |prog: &mut IrProgram, identity: Vec<u32>| {
        let id = SamplerId(prog.resources.samplers.len() as u32);
        prog.resources.samplers.push(SamplerResource {
            identity,
            id,
            source: ResourceSource::UserData { start_sgpr: 0, dwords: 4 },
            is_depth_compare: false,
            indirect: None,
            finite_leaves: Vec::new(),
            literal: None,
        });
        id
    };
    let s1 = add_sampler(&mut prog, p1.iter().map(|v| v.0).collect());
    let s2 = add_sampler(&mut prog, p2.iter().map(|v| v.0).collect());
    // a direct literal sampler equal to leaf A: must dedup with the expanded leaf entry
    let s3 = add_sampler(&mut prog, a.iter().map(|v| v.0).collect());
    let sample = |prog: &mut IrProgram, s: SamplerId| {
        prog.emit(
            bj,
            IrType::Vec4F32,
            Uniformity::Varying,
            IrOp::ImageSample { image, sampler: s, coords: vec![half], lod: None, bias: None, dref: None, offset: None, grad: vec![],
                clamp: None,},
        );
    };
    sample(&mut prog, s1);
    sample(&mut prog, s2);
    sample(&mut prog, s3);

    merge_equivalent_resources(&mut prog);
    compact_resources(&mut prog);

    // one finite root plus its two literal leaves; the literal sampler shares leaf A's entry
    assert_eq!(prog.resources.samplers.len(), 3);
    let samplers = &prog.resources.samplers;
    assert!(samplers.iter().any(|s| matches!(s.source, ResourceSource::Literal { dwords: [0xA0, 0xA1, 0xA2, 0xA3] })));
    assert!(samplers.iter().any(|s| matches!(s.source, ResourceSource::Literal { dwords: [0xB0, 0xB1, 0xB2, 0xB3] })));
    let leaf_a = samplers
        .iter()
        .position(|s| matches!(s.source, ResourceSource::Literal { dwords: [0xA0, 0xA1, 0xA2, 0xA3] }))
        .unwrap() as u32;
    let used: Vec<u32> = prog
        .blocks[bj.0 as usize]
        .insts
        .iter()
        .filter_map(|i| match i.op {
            IrOp::ImageSample { sampler, .. } => Some(sampler.0),
            _ => None,
        })
        .collect();
    assert_eq!(used, vec![0, 0, leaf_a]);
    assert!(prog.gaps.iter().any(|g| g.contains("finite descriptor")));
}
