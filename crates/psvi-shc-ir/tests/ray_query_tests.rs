// GPL-2.0-only. Tests for `psvi_shc_ir::ray_query::lower_bvh_walks` (shc-rt-ray-query-step2).
// CPU only; no rendering use.

use psvi_shc_ir::ray_query::lower_bvh_walks;
use psvi_shc_ir::{BlockId, IrOp, IrProgram, IrTerminator, IrType, Stage, Uniformity, ValueId};

fn c(ir: &mut IrProgram, b: BlockId, x: u32) -> ValueId {
    ir.emit(b, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(x))
}

fn v(ir: &mut IrProgram, b: BlockId, ty: IrType, op: IrOp) -> ValueId {
    ir.emit(b, ty, Uniformity::Varying, op)
}

fn phi(ir: &mut IrProgram, b: BlockId) -> ValueId {
    v(ir, b, IrType::U32, IrOp::Phi { incoming: Vec::new() })
}

fn set_phi(ir: &mut IrProgram, p: ValueId, incoming: &[(BlockId, ValueId)]) {
    for b in &mut ir.blocks {
        for i in &mut b.insts {
            if i.id == p {
                i.op = IrOp::Phi { incoming: incoming.to_vec() };
            }
        }
    }
}

fn build_direct_walk(carried_extent: bool) -> (IrProgram, ValueId, BlockId, BlockId, BlockId) {
    let mut ir = IrProgram::new(Stage::Compute, 0, 32);
    let [b0, b1, b2, b3] = [ir.add_block(), ir.add_block(), ir.add_block(), ir.add_block()];
    ir.blocks[b0.0 as usize].terminator = IrTerminator::Branch(b1);
    ir.blocks[b1.0 as usize].terminator = IrTerminator::Branch(b2);
    ir.blocks[b3.0 as usize].terminator = IrTerminator::Return;

    let init_t = c(&mut ir, b0, 0x42c8_0000); // 100.0f
    let orig = [c(&mut ir, b0, 0), c(&mut ir, b0, 0), c(&mut ir, b0, 0)];
    let dir = [c(&mut ir, b0, 0), c(&mut ir, b0, 0), c(&mut ir, b0, 0x3f80_0000)];
    let inv = [c(&mut ir, b0, 0), c(&mut ir, b0, 0), c(&mut ir, b0, 0x3f80_0000)];
    let root = c(&mut ir, b0, 0x25);
    let hi = c(&mut ir, b0, 0);
    let all_lanes = ir.emit(b0, IrType::Bool, Uniformity::Uniform, IrOp::ConstBool(true));

    let node = phi(&mut ir, b1);
    let extent = if carried_extent { phi(&mut ir, b1) } else { init_t };

    let res = v(
        &mut ir,
        b2,
        IrType::Vec4U32,
        IrOp::BvhIntersectRay {
            descriptor: [hi, hi, hi, hi],
            exec: all_lanes,
            node_ptr_lo: node,
            node_ptr_hi: hi,
            ray_extent: extent,
            ray_origin: orig,
            ray_dir: dir,
            ray_inv_dir: inv,
        },
    );
    let next = v(&mut ir, b2, IrType::U32, IrOp::ExtractElement { composite: res, index: 0 });
    let hit_t = v(&mut ir, b2, IrType::U32, IrOp::ExtractElement { composite: res, index: 1 });
    set_phi(&mut ir, node, &[(b0, root), (b2, next)]);
    if carried_extent {
        set_phi(&mut ir, extent, &[(b0, init_t), (b2, hit_t)]);
    }
    let null = c(&mut ir, b2, u32::MAX);
    let cont = v(&mut ir, b2, IrType::Bool, IrOp::CmpNe(next, null));
    ir.blocks[b2.0 as usize].terminator = IrTerminator::CondBranch {
        cond: cont,
        true_bb: b1,
        false_bb: b3,
        merge_bb: None,
    };
    (ir, res, b0, b1, b2)
}

#[test]
fn lowers_direct_flat_walk_with_carried_extent() {
    let (mut ir, bvh_val, b0, b1, b2) = build_direct_walk(true);
    let rep = lower_bvh_walks(&mut ir);
    assert_eq!(rep.lowered.len(), 1);
    assert_eq!(rep.skipped, 0);
    assert_eq!(ir.ray_query_count, 1);
    assert_eq!(rep.lowered[0].query_index, 0);
    assert_eq!(rep.lowered[0].preheader, b0);
    assert_eq!(rep.lowered[0].header, b1);
    assert_eq!(rep.lowered[0].latch, b2);
    assert_eq!(rep.lowered[0].intersect_value, bvh_val);

    // Preheader has RayQueryInitialize using the preheader's initial t_max (not the header phi).
    assert!(
        ir.blocks[b0.0 as usize]
            .insts
            .iter()
            .any(|i| matches!(i.op, IrOp::RayQueryInitialize { query_index: 0, .. }))
    );
    // Header has RayQueryProceed after Phis.
    let proceed_id = ir.blocks[b1.0 as usize]
        .insts
        .iter()
        .find_map(|i| matches!(i.op, IrOp::RayQueryProceed { query_index: 0, .. }).then_some(i.id))
        .expect("RayQueryProceed in header");
    // Intersect site replaced in-place with RayQueryCandidate (same ValueId) + RayQueryConfirm.
    assert!(ir.blocks[b2.0 as usize].insts.iter().any(|i| i.id == bvh_val
        && matches!(i.op, IrOp::RayQueryCandidate { active } if active == proceed_id)));
    assert!(ir.blocks[b2.0 as usize]
        .insts
        .iter()
        .any(|i| matches!(i.op, IrOp::RayQueryConfirm { active } if active == proceed_id)));
    assert!(!ir
        .blocks
        .iter()
        .flat_map(|b| b.insts.iter())
        .any(|i| matches!(i.op, IrOp::BvhIntersectRay { .. })));
    // Latch condition rewritten to `proceeded`.
    match ir.blocks[b2.0 as usize].terminator {
        IrTerminator::CondBranch { cond, true_bb, .. } => {
            assert_eq!(cond, proceed_id);
            assert_eq!(true_bb, b1);
        }
        _ => panic!("expected CondBranch at latch"),
    }
}

#[test]
fn skips_lds_stack_walk_and_non_walk() {
    // LDS stack walk must be skipped in step 2.
    let mut ir = IrProgram::new(Stage::Compute, 0, 32);
    let [b0, b1, b2, b3] = [ir.add_block(), ir.add_block(), ir.add_block(), ir.add_block()];
    ir.blocks[b0.0 as usize].terminator = IrTerminator::Branch(b1);
    ir.blocks[b1.0 as usize].terminator = IrTerminator::Branch(b2);
    ir.blocks[b3.0 as usize].terminator = IrTerminator::Return;
    let init_t = c(&mut ir, b0, 0x42c8_0000);
    let orig = [c(&mut ir, b0, 0), c(&mut ir, b0, 0), c(&mut ir, b0, 0)];
    let dir = [c(&mut ir, b0, 0), c(&mut ir, b0, 0), c(&mut ir, b0, 0x3f80_0000)];
    let inv = [c(&mut ir, b0, 0), c(&mut ir, b0, 0), c(&mut ir, b0, 0x3f80_0000)];
    let root = c(&mut ir, b0, 0x25);
    let hi = c(&mut ir, b0, 0);
    let all_lanes = ir.emit(b0, IrType::Bool, Uniformity::Uniform, IrOp::ConstBool(true));
    let sp = c(&mut ir, b0, 0);
    let node = phi(&mut ir, b1);
    let res = v(
        &mut ir,
        b2,
        IrType::Vec4U32,
        IrOp::BvhIntersectRay {
            descriptor: [hi, hi, hi, hi],
            exec: all_lanes,
            node_ptr_lo: node,
            node_ptr_hi: hi,
            ray_extent: init_t,
            ray_origin: orig,
            ray_dir: dir,
            ray_inv_dir: inv,
        },
    );
    let c0 = v(&mut ir, b2, IrType::U32, IrOp::ExtractElement { composite: res, index: 0 });
    v(&mut ir, b2, IrType::Void, IrOp::SharedStore { byte_offset: sp, value: c0 });
    let popped = v(&mut ir, b2, IrType::U32, IrOp::SharedLoad { byte_offset: sp });
    set_phi(&mut ir, node, &[(b0, root), (b2, popped)]);
    let null = c(&mut ir, b2, u32::MAX);
    let cont = v(&mut ir, b2, IrType::Bool, IrOp::CmpNe(popped, null));
    ir.blocks[b2.0 as usize].terminator = IrTerminator::CondBranch {
        cond: cont,
        true_bb: b1,
        false_bb: b3,
        merge_bb: None,
    };

    let rep = lower_bvh_walks(&mut ir);
    assert_eq!(rep.lowered.len(), 0);
    assert_eq!(rep.skipped, 1);
    assert_eq!(ir.ray_query_count, 0);
    assert!(ir
        .blocks
        .iter()
        .flat_map(|b| b.insts.iter())
        .any(|i| matches!(i.op, IrOp::BvhIntersectRay { .. })));
}
