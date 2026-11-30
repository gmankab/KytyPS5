// GPL-2.0-only. Lowering of recognised BVH walk loops to inline `RayQuery*` IR ops
// (`shc-rt-ray-query-step2`, following `bvh_walk` recognition from #216).
//
// Reference: `RayQueryTraversal.cpp` (TraceTraversalsWithRayQueries) and
// `spirvEmitterRayQuery.cpp:39-159` (EmitRayQueryInitialize / Proceed / Candidate / Confirm).
//
// Scope of step 2: lowers a single, clean walk kind — flat single-level `Recurrence::Direct`
// walks around `IrOp::BvhIntersectRay` (`stack == None`, `enclosing_steps == 0`, invariant ray
// origin and direction, single preheader, single `CondBranch` latch). Stack walks, nested loops,
// ray-carried walks, BVH8 walks, and non-walks are left untouched. Not wired into live rendering.

use std::collections::{BTreeMap, BTreeSet};

use crate::bvh_walk::{InputClass, Recurrence, WalkStatus, analyze_bvh_walks};
use crate::ir::{IrInst, IrOp, IrProgram, IrTerminator};
use crate::types::{BlockId, IrType, Uniformity, ValueId};

/// One BVH walk loop lowered to `RayQuery*` ops.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoweredWalk {
    pub query_index: u32,
    pub header: BlockId,
    pub preheader: BlockId,
    pub latch: BlockId,
    pub intersect_value: ValueId,
}

/// Summary returned by [`lower_bvh_walks`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LowerReport {
    pub lowered: Vec<LoweredWalk>,
    pub skipped: usize,
}

fn block_predecessors(ir: &IrProgram) -> BTreeMap<BlockId, Vec<BlockId>> {
    let mut preds: BTreeMap<BlockId, Vec<BlockId>> = BTreeMap::new();
    for blk in &ir.blocks {
        let mut add = |dst: BlockId| preds.entry(dst).or_default().push(blk.id);
        match blk.terminator {
            IrTerminator::Branch(dst) => add(dst),
            IrTerminator::CondBranch { true_bb, false_bb, .. } => {
                add(true_bb);
                if false_bb != true_bb {
                    add(false_bb);
                }
            }
            IrTerminator::Return => {}
        }
    }
    preds
}

fn find_latch_and_preheader(
    ir: &IrProgram,
    preds: &BTreeMap<BlockId, Vec<BlockId>>,
    header: BlockId,
) -> Option<(BlockId, BlockId, bool)> {
    // Match `Enter` (RayQueryTraversal.cpp:178-190): header must have exactly two predecessors,
    // one preheader and one latch whose `CondBranch` loops back to `header`.
    let p = preds.get(&header)?;
    if p.len() != 2 {
        return None;
    }
    let is_latch = |b: BlockId| -> Option<bool> {
        match ir.blocks.get(b.0 as usize)?.terminator {
            IrTerminator::CondBranch { true_bb, false_bb, .. } if true_bb == header && false_bb != header => {
                Some(true)
            }
            IrTerminator::CondBranch { true_bb, false_bb, .. } if false_bb == header && true_bb != header => {
                Some(false)
            }
            _ => None,
        }
    };
    match (is_latch(p[0]), is_latch(p[1])) {
        (Some(true_is_header), None) => Some((p[1], p[0], true_is_header)),
        (None, Some(true_is_header)) => Some((p[0], p[1], true_is_header)),
        _ => None,
    }
}

/// If `val` is a `Phi` in `header`, return its incoming value from `preheader` so
/// `RayQueryInitialize` in `preheader` only reads values dominating `preheader`.
fn resolve_preheader_value(ir: &IrProgram, header: BlockId, preheader: BlockId, val: ValueId) -> Option<ValueId> {
    let hblk = ir.blocks.get(header.0 as usize)?;
    for inst in &hblk.insts {
        if inst.id == val {
            return match &inst.op {
                IrOp::Phi { incoming } => incoming.iter().find(|&&(b, _)| b == preheader).map(|&(_, v)| v),
                // Defined in header by a non-phi: cannot be moved to preheader.
                _ => None,
            };
        }
    }
    Some(val)
}

fn alloc_inst(ir: &mut IrProgram, ty: IrType, uniformity: Uniformity, op: IrOp) -> IrInst {
    let id = ValueId(ir.next_value_id);
    ir.next_value_id += 1;
    if ir.value_types.len() <= id.0 as usize {
        ir.value_types.resize(id.0 as usize + 1, IrType::Void);
    }
    ir.value_types[id.0 as usize] = ty;
    IrInst { id, ty, uniformity, op }
}

/// Lowers eligible flat `Recurrence::Direct` BVH walk loops in `ir` to `RayQuery*` ops.
///
/// Leaves all other walks (stack, nested, ray-carried, BVH8, non-walks) untouched.
/// Opt-in analysis/lowering pass: not invoked by live rendering.
pub fn lower_bvh_walks(ir: &mut IrProgram) -> LowerReport {
    let analysis = analyze_bvh_walks(ir);
    if analysis.sites.is_empty() {
        return LowerReport::default();
    }
    let preds = block_predecessors(ir);
    let mut lowered_headers: BTreeSet<BlockId> = BTreeSet::new();
    let mut report = LowerReport::default();

    for site in analysis.sites {
        let WalkStatus::Recognised(ref walk) = site.status else {
            report.skipped += 1;
            continue;
        };
        if walk.recurrence != Recurrence::Direct
            || walk.stack.is_some()
            || walk.enclosing_steps != 0
            || walk.ray.origin != InputClass::Invariant
            || walk.ray.dir != InputClass::Invariant
            || lowered_headers.contains(&walk.header)
        {
            report.skipped += 1;
            continue;
        }
        let Some((preheader, latch, true_is_header)) = find_latch_and_preheader(ir, &preds, walk.header) else {
            report.skipped += 1;
            continue;
        };
        // Find the site instruction by ValueId (earlier insertions may shift indices).
        let Some((site_blk_idx, site_inst_idx, ray_extent, ray_origin, ray_dir)) =
            ir.blocks.get(site.block.0 as usize).and_then(|blk| {
                blk.insts.iter().enumerate().find_map(|(idx, inst)| {
                    if inst.id == site.value {
                        if let IrOp::BvhIntersectRay { ray_extent, ray_origin, ray_dir, .. } = inst.op {
                            Some((site.block.0 as usize, idx, ray_extent, ray_origin, ray_dir))
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                })
            })
        else {
            report.skipped += 1;
            continue;
        };

        let Some(t_max) = resolve_preheader_value(ir, walk.header, preheader, ray_extent) else {
            report.skipped += 1;
            continue;
        };

        let query_index = ir.ray_query_count;
        ir.ray_query_count += 1;

        // 1. Preheader: initialize the ray query with cull_mask = 0xFF and active = true.
        let cull_mask = alloc_inst(ir, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(0xFF));
        let active_init = alloc_inst(ir, IrType::Bool, Uniformity::Uniform, IrOp::ConstBool(true));
        let init_inst = alloc_inst(
            ir,
            IrType::Void,
            Uniformity::Varying,
            IrOp::RayQueryInitialize {
                query_index,
                ray_origin,
                ray_dir,
                ray_t_max: t_max,
                cull_mask: cull_mask.id,
                active: active_init.id,
            },
        );
        let pre_blk = &mut ir.blocks[preheader.0 as usize];
        pre_blk.insts.push(cull_mask);
        pre_blk.insts.push(active_init);
        pre_blk.insts.push(init_inst);

        // 2. Header (after leading Phis): advance the ray query.
        let active_proc = alloc_inst(ir, IrType::Bool, Uniformity::Uniform, IrOp::ConstBool(true));
        let proceed_inst = alloc_inst(
            ir,
            IrType::Bool,
            Uniformity::Varying,
            IrOp::RayQueryProceed { query_index, active: active_proc.id },
        );
        let proceeded = proceed_inst.id;
        let hdr_blk = &mut ir.blocks[walk.header.0 as usize];
        let insert_at = hdr_blk.insts.iter().take_while(|i| matches!(i.op, IrOp::Phi { .. })).count();
        hdr_blk.insts.insert(insert_at, active_proc);
        hdr_blk.insts.insert(insert_at + 1, proceed_inst);

        // 3. Intersect site: replace `BvhIntersectRay` in-place with `RayQueryCandidate`
        //    (preserving ValueId & Vec4U32) and follow with `RayQueryConfirm`.
        let shifted_idx = if site_blk_idx == walk.header.0 as usize && site_inst_idx >= insert_at {
            site_inst_idx + 2
        } else {
            site_inst_idx
        };
        let confirm_inst = alloc_inst(ir, IrType::Void, Uniformity::Varying, IrOp::RayQueryConfirm { active: proceeded });
        let site_blk = &mut ir.blocks[site_blk_idx];
        site_blk.insts[shifted_idx].op = IrOp::RayQueryCandidate { active: proceeded };
        site_blk.insts.insert(shifted_idx + 1, confirm_inst);

        // 4. Latch: branch back to header while `proceeded` is true.
        let latch_cond = if true_is_header {
            proceeded
        } else {
            let neg = alloc_inst(ir, IrType::Bool, Uniformity::Varying, IrOp::BoolNot(proceeded));
            let neg_id = neg.id;
            ir.blocks[latch.0 as usize].insts.push(neg);
            neg_id
        };
        if let IrTerminator::CondBranch { cond, .. } = &mut ir.blocks[latch.0 as usize].terminator {
            *cond = latch_cond;
        }

        lowered_headers.insert(walk.header);
        report.lowered.push(LoweredWalk {
            query_index,
            header: walk.header,
            preheader,
            latch,
            intersect_value: site.value,
        });
    }

    report
}
