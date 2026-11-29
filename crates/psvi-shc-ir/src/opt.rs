// GPL-2.0-only. Optimization passes for psvi-shc-ir.
// Directly targets the bottlenecks measured in ARCHITECTURE §10:
// 1. Uniformity propagation (preserves scalar/uniform code paths)
// 2. Constant folding & algebraic identities
// 3. Coalescing adjacent uniform scalar constant buffer loads into wide Vec2/Vec4 loads
// 4. Dead code elimination (DCE)

use crate::ir::{IrInst, IrOp, IrProgram, IrTerminator};
use crate::types::{BufferId, DeviceAddressAccess, IrType, Uniformity, ValueId};
use std::collections::{HashMap, HashSet};

/// Summary of work performed by the IR optimization pipeline.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OptStats {
    pub folded_constants: usize,
    pub coalesced_loads: usize,
    pub removed_dead_insts: usize,
}

/// Runs the standard optimization pipeline on `program`.
pub fn optimize(program: &mut IrProgram) -> OptStats {
    let mut stats = OptStats::default();
    propagate_uniformity(program);
    stats.folded_constants += fold_constants(program);
    stats.coalesced_loads += coalesce_constant_loads(program);
    stats.removed_dead_insts += eliminate_dead_code(program);
    propagate_uniformity(program);
    recompute_device_address_access(program);
    stats
}

/// Recomputes `resources.device_address_access` from live IR instructions after DCE.
///
/// SRT descriptor fetches (`s_load_dwordx4` used solely to supply a buffer/image descriptor)
/// are eliminated by DCE, so shaders that only chase SRT tables report `DeviceAddressAccess::None`.
pub fn recompute_device_address_access(program: &mut IrProgram) {
    let mut access = DeviceAddressAccess::None;
    for block in &program.blocks {
        for inst in &block.insts {
            match inst.op {
                IrOp::DeviceAddrLoad { .. } | IrOp::BvhIntersectRay { .. } => {
                    access = access.merge(DeviceAddressAccess::ReadOnly);
                }
                IrOp::DeviceAddrStore { .. } => {
                    access = access.merge(DeviceAddressAccess::ReadWrite);
                }
                _ => {}
            }
        }
    }
    program.resources.device_address_access = access;
}

/// Propagates [`Uniformity`] across every SSA value in the program (fixed point for loop phis).
pub fn propagate_uniformity(program: &mut IrProgram) {
    let mut map: HashMap<ValueId, Uniformity> = HashMap::new();
    let mut changed = true;
    while changed {
        changed = false;
        for block in &mut program.blocks {
            for inst in &mut block.insts {
                let inherent = match &inst.op {
                    IrOp::ConstU32(_)
                    | IrOp::ConstU64(_)
                    | IrOp::ConstF32(_)
                    | IrOp::ConstBool(_)
                    | IrOp::GetUserData(_)
                    | IrOp::GetWorkgroupId(_)
                    | IrOp::SubgroupBallot(_)
                    | IrOp::SubgroupReadFirstLane(_) => Uniformity::Uniform,
                    IrOp::GetLocalInvocationId(_)
                    | IrOp::GetGlobalInvocationId(_)
                    | IrOp::GetSubgroupLocalInvocationId
                    | IrOp::GetVertexId
                    | IrOp::GetInstanceId
                    | IrOp::GetFragCoord(_)
                    | IrOp::LoadInputAttr { .. } => Uniformity::Varying,
                    _ => Uniformity::Uniform,
                };
                let mut u = inherent;
                if !matches!(
                    inst.op,
                    IrOp::SubgroupBallot(_) | IrOp::SubgroupReadFirstLane(_)
                ) {
                    inst.op.for_each_operand(|v| {
                        if let Some(&ou) = map.get(&v) {
                            u = u.join(ou);
                        }
                    });
                }
                if map.get(&inst.id).copied() != Some(u) {
                    inst.uniformity = u;
                    map.insert(inst.id, u);
                    changed = true;
                }
            }
        }
    }
}

/// Folds constant integer/boolean arithmetic and trivial algebraic identities.
pub fn fold_constants(program: &mut IrProgram) -> usize {
    let mut const_u32: HashMap<ValueId, u32> = HashMap::new();
    let mut const_bool: HashMap<ValueId, bool> = HashMap::new();
    let mut folded = 0usize;

    for block in &mut program.blocks {
        for inst in &mut block.insts {
            match inst.op {
                IrOp::ConstU32(v) => {
                    const_u32.insert(inst.id, v);
                }
                IrOp::ConstBool(b) => {
                    const_bool.insert(inst.id, b);
                }
                IrOp::IAdd(a, b) => {
                    if let (Some(&x), Some(&y)) = (const_u32.get(&a), const_u32.get(&b)) {
                        let res = x.wrapping_add(y);
                        inst.op = IrOp::ConstU32(res);
                        const_u32.insert(inst.id, res);
                        folded += 1;
                    }
                }
                IrOp::ISub(a, b) => {
                    if let (Some(&x), Some(&y)) = (const_u32.get(&a), const_u32.get(&b)) {
                        let res = x.wrapping_sub(y);
                        inst.op = IrOp::ConstU32(res);
                        const_u32.insert(inst.id, res);
                        folded += 1;
                    }
                }
                IrOp::IMul(a, b) => {
                    if let (Some(&x), Some(&y)) = (const_u32.get(&a), const_u32.get(&b)) {
                        let res = x.wrapping_mul(y);
                        inst.op = IrOp::ConstU32(res);
                        const_u32.insert(inst.id, res);
                        folded += 1;
                    }
                }
                IrOp::BitAnd(a, b) => {
                    if let (Some(&x), Some(&y)) = (const_u32.get(&a), const_u32.get(&b)) {
                        let res = x & y;
                        inst.op = IrOp::ConstU32(res);
                        const_u32.insert(inst.id, res);
                        folded += 1;
                    }
                }
                IrOp::BitOr(a, b) => {
                    if let (Some(&x), Some(&y)) = (const_u32.get(&a), const_u32.get(&b)) {
                        let res = x | y;
                        inst.op = IrOp::ConstU32(res);
                        const_u32.insert(inst.id, res);
                        folded += 1;
                    }
                }
                IrOp::Shl(a, b) => {
                    if let (Some(&x), Some(&y)) = (const_u32.get(&a), const_u32.get(&b)) {
                        let res = x.wrapping_shl(y & 31);
                        inst.op = IrOp::ConstU32(res);
                        const_u32.insert(inst.id, res);
                        folded += 1;
                    }
                }
                IrOp::LShr(a, b) => {
                    if let (Some(&x), Some(&y)) = (const_u32.get(&a), const_u32.get(&b)) {
                        let res = x.wrapping_shr(y & 31);
                        inst.op = IrOp::ConstU32(res);
                        const_u32.insert(inst.id, res);
                        folded += 1;
                    }
                }
                IrOp::BoolNot(a) => {
                    if let Some(&b) = const_bool.get(&a) {
                        inst.op = IrOp::ConstBool(!b);
                        const_bool.insert(inst.id, !b);
                        folded += 1;
                    }
                }
                _ => {}
            }
        }
    }
    folded
}

/// Coalesces consecutive 1-dword uniform loads from read-only buffers at consecutive constant
/// dword offsets (`k, k+1, k+2, k+3` or `k, k+1`) into a single wide `BufferLoad` +
/// `ExtractElement`, directly eliminating scalar load explosion (ARCHITECTURE §10).
pub fn coalesce_constant_loads(program: &mut IrProgram) -> usize {
    let readonly_buffers: HashSet<BufferId> = program
        .resources
        .buffers
        .iter()
        .filter(|b| !b.access.written && !b.access.atomic)
        .map(|b| b.id)
        .collect();

    let mut const_u32: HashMap<ValueId, u32> = HashMap::new();
    for block in &program.blocks {
        for inst in &block.insts {
            if let IrOp::ConstU32(v) = inst.op {
                const_u32.insert(inst.id, v);
            }
        }
    }

    let mut coalesced = 0usize;
    let mut next_id = program.next_value_id;

    for block in &mut program.blocks {
        let mut new_insts: Vec<IrInst> = Vec::with_capacity(block.insts.len());
        let mut i = 0usize;
        while i < block.insts.len() {
            // Look ahead for a run of 2 or 4 consecutive scalar loads from the same RO buffer.
            let run_info = match &block.insts[i] {
                IrInst {
                    uniformity: Uniformity::Uniform,
                    op:
                        IrOp::BufferLoad {
                            buffer,
                            dword_offset,
                            count: 1,
                            unchecked_bounds,
                        },
                    ..
                } if readonly_buffers.contains(buffer) => {
                    const_u32
                        .get(dword_offset)
                        .copied()
                        .map(|off| (*buffer, *dword_offset, off, *unchecked_bounds))
                }
                _ => None,
            };

            if let Some((buf, base_off_val, base_off, unchecked)) = run_info {
                let mut run_len = 1usize;
                while run_len < 4 && i + run_len < block.insts.len() {
                    let matches_next = match &block.insts[i + run_len] {
                        IrInst {
                            uniformity: Uniformity::Uniform,
                            op:
                                IrOp::BufferLoad {
                                    buffer: b2,
                                    dword_offset: off_val2,
                                    count: 1,
                                    ..
                                },
                            ..
                        } if *b2 == buf => {
                            const_u32.get(off_val2).copied() == Some(base_off + run_len as u32)
                        }
                        _ => false,
                    };
                    if matches_next {
                        run_len += 1;
                    } else {
                        break;
                    }
                }

                // Coalesce runs of 4 (Vec4) or 2 (Vec2).
                let wide_count = if run_len == 4 {
                    4u8
                } else if run_len >= 2 {
                    2u8
                } else {
                    1u8
                };

                if wide_count >= 2 {
                    let wide_id = ValueId(next_id);
                    next_id += 1;
                    let wide_ty = if wide_count == 4 {
                        IrType::Vec4U32
                    } else {
                        IrType::Vec2U32
                    };
                    new_insts.push(IrInst {
                        id: wide_id,
                        ty: wide_ty,
                        uniformity: Uniformity::Uniform,
                        op: IrOp::BufferLoad {
                            buffer: buf,
                            dword_offset: base_off_val,
                            count: wide_count,
                            unchecked_bounds: unchecked,
                        },
                    });
                    for lane in 0..wide_count {
                        let orig = &block.insts[i + lane as usize];
                        new_insts.push(IrInst {
                            id: orig.id,
                            ty: orig.ty,
                            uniformity: Uniformity::Uniform,
                            op: IrOp::ExtractElement {
                                composite: wide_id,
                                index: lane,
                            },
                        });
                    }
                    coalesced += (wide_count as usize) - 1;
                    i += wide_count as usize;
                    continue;
                }
            }

            new_insts.push(block.insts[i].clone());
            i += 1;
        }
        block.insts = new_insts;
    }

    program.next_value_id = next_id;
    coalesced
}

/// Removes pure SSA instructions whose results are never used.
pub fn eliminate_dead_code(program: &mut IrProgram) -> usize {
    let mut live: HashSet<ValueId> = HashSet::new();

    // Seed with terminators and side-effecting instructions.
    for block in &program.blocks {
        if let IrTerminator::CondBranch { cond, .. } = block.terminator {
            live.insert(cond);
        }
        for inst in &block.insts {
            if inst.op.has_side_effects() {
                live.insert(inst.id);
                inst.op.for_each_operand(|v| {
                    live.insert(v);
                });
            }
        }
    }

    // Backward fixed point.
    let mut changed = true;
    while changed {
        changed = false;
        for block in program.blocks.iter().rev() {
            for inst in block.insts.iter().rev() {
                if live.contains(&inst.id) {
                    inst.op.for_each_operand(|v| {
                        if live.insert(v) {
                            changed = true;
                        }
                    });
                }
            }
        }
    }

    let mut removed = 0usize;
    for block in &mut program.blocks {
        let before = block.insts.len();
        block
            .insts
            .retain(|inst| inst.op.has_side_effects() || live.contains(&inst.id));
        removed += before - block.insts.len();
    }
    removed
}
