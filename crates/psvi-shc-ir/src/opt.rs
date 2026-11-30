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
    optimize_with(program, true)
}

/// [`optimize`]; `coalesce`: merge adjacent scalar constant loads into wide loads.
pub fn optimize_with(program: &mut IrProgram, coalesce: bool) -> OptStats {
    let mut stats = OptStats::default();
    propagate_uniformity(program);
    stats.folded_constants += fold_constants(program);
    // The flattened-SRT plan covers the descriptor reads of live resources, which the module
    // itself never uses: plan while they are still there, then remove what is dead.
    stats.removed_dead_insts += eliminate_dead_code_keeping_descriptors(program);
    // scalar buffer reads are planned one dword each (SHC6): coalesce what stays a buffer read
    crate::srt::plan_scalar_reads(program);
    if coalesce {
        stats.coalesced_loads += coalesce_constant_loads(program);
    }
    stats.removed_dead_insts += eliminate_dead_code(program);
    compact_resources(program);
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
                IrOp::DeviceAddrLoad { .. }
                | IrOp::DeviceAddrLoadSubword { .. }
                | IrOp::BvhIntersectRay { .. }
                // the reference marks BVH8 programs as using device memory
                // (ShaderInfoCollection.cpp:526)
                | IrOp::Bvh8IntersectRay { .. } => {
                    access = access.merge(DeviceAddressAccess::ReadOnly);
                }
                IrOp::DeviceAddrStore { .. } | IrOp::DeviceAddrStoreSubword { .. } => {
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
                // integer compares of constants (the translator's 64-bit shifts by a constant
                // amount leave CmpGeU/CmpNe on constants behind, lib.rs shift64)
                IrOp::CmpEq(a, b)
                | IrOp::CmpNe(a, b)
                | IrOp::CmpLtU(a, b)
                | IrOp::CmpLeU(a, b)
                | IrOp::CmpGtU(a, b)
                | IrOp::CmpGeU(a, b)
                | IrOp::CmpLtS(a, b)
                | IrOp::CmpLeS(a, b)
                | IrOp::CmpGtS(a, b)
                | IrOp::CmpGeS(a, b) => {
                    if let (Some(&x), Some(&y)) = (const_u32.get(&a), const_u32.get(&b)) {
                        let (sx, sy) = (x as i32, y as i32);
                        let res = match inst.op {
                            IrOp::CmpEq(..) => x == y,
                            IrOp::CmpNe(..) => x != y,
                            IrOp::CmpLtU(..) => x < y,
                            IrOp::CmpLeU(..) => x <= y,
                            IrOp::CmpGtU(..) => x > y,
                            IrOp::CmpGeU(..) => x >= y,
                            IrOp::CmpLtS(..) => sx < sy,
                            IrOp::CmpLeS(..) => sx <= sy,
                            IrOp::CmpGtS(..) => sx > sy,
                            _ => sx >= sy,
                        };
                        inst.op = IrOp::ConstBool(res);
                        const_bool.insert(inst.id, res);
                        folded += 1;
                    }
                }
                IrOp::BoolAnd(a, b) | IrOp::BoolOr(a, b) => {
                    let and = matches!(inst.op, IrOp::BoolAnd(..));
                    if let (Some(&x), Some(&y)) = (const_bool.get(&a), const_bool.get(&b)) {
                        let res = if and { x && y } else { x || y };
                        inst.op = IrOp::ConstBool(res);
                        const_bool.insert(inst.id, res);
                        folded += 1;
                    }
                }
                // a select on a constant condition whose chosen arm is a constant (other arms
                // need use forwarding, which this pass does not do: matchers look through them)
                IrOp::Select { cond, if_true, if_false } => {
                    if let Some(&c) = const_bool.get(&cond) {
                        let arm = if c { if_true } else { if_false };
                        if let Some(&v) = const_u32.get(&arm) {
                            inst.op = IrOp::ConstU32(v);
                            const_u32.insert(inst.id, v);
                            folded += 1;
                        } else if let Some(&v) = const_bool.get(&arm) {
                            inst.op = IrOp::ConstBool(v);
                            const_bool.insert(inst.id, v);
                            folded += 1;
                        }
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
    let mut wide_pcs: Vec<(u32, u32)> = Vec::new();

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
                    if let Some(&pc) = program.mem_pc.get(&block.insts[i].id.0) {
                        wide_pcs.push((wide_id.0, pc));
                    }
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
    program.mem_pc.extend(wide_pcs);
    coalesced
}

/// Removes pure SSA instructions whose results are never used.
pub fn eliminate_dead_code(program: &mut IrProgram) -> usize {
    let live = live_values(program, &HashSet::new());
    remove_dead(program, &live)
}

/// Dead-code elimination that keeps the descriptor dwords (resource `identity`) of every
/// resource a live memory operation uses, transitively.
pub fn eliminate_dead_code_keeping_descriptors(program: &mut IrProgram) -> usize {
    let mut roots: HashSet<ValueId> = HashSet::new();
    loop {
        let live = live_values(program, &roots);
        let mut more = roots.clone();
        let res = &program.resources;
        let mut add = |ids: &[u32]| more.extend(ids.iter().map(|&x| ValueId(x)));
        for block in &program.blocks {
            for inst in &block.insts {
                if !(inst.op.has_side_effects() || live.contains(&inst.id)) {
                    continue;
                }
                match &inst.op {
                    IrOp::BufferLoad { buffer, .. }
                    | IrOp::BufferStore { buffer, .. }
                    | IrOp::BufferAtomic { buffer, .. }
                    | IrOp::BufferAtomic64 { buffer, .. }
                    | IrOp::BufferLoadFormat { buffer, .. }
                    | IrOp::BufferStoreFormat { buffer, .. }
                    | IrOp::BufferStoreSubword { buffer, .. } => {
                        if let Some(r) = res.buffers.get(buffer.0 as usize) {
                            add(&r.identity);
                        }
                    }
                    IrOp::ImageLoad { image, .. }
                    | IrOp::ImageStore { image, .. }
                    | IrOp::ImageAtomic { image, .. }
                    | IrOp::ImageQuerySize { image, .. } => {
                        if let Some(r) = res.images.get(image.0 as usize) {
                            add(&r.identity);
                        }
                    }
                    IrOp::ImageSample { image, sampler, .. }
                    | IrOp::ImageGather4 { image, sampler, .. }
                    | IrOp::ImageQueryLod { image, sampler, .. } => {
                        if let Some(r) = res.images.get(image.0 as usize) {
                            add(&r.identity);
                        }
                        if let Some(r) = res.samplers.get(sampler.0 as usize) {
                            add(&r.identity);
                        }
                    }
                    _ => {}
                }
            }
        }
        if more.len() == roots.len() {
            return remove_dead(program, &live);
        }
        roots = more;
    }
}

fn remove_dead(program: &mut IrProgram, live: &HashSet<ValueId>) -> usize {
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

fn live_values(program: &IrProgram, roots: &HashSet<ValueId>) -> HashSet<ValueId> {
    let mut live: HashSet<ValueId> = roots.clone();
    // SHC7: the inputs of not yet materialized indirect keys, and materialized keys
    for (img, smp) in program.key_sources.values() {
        live.extend(img.iter().chain(smp).map(|k| k.dynamic));
    }
    live.extend(program.image_keys.values().chain(program.sampler_keys.values()).copied());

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

    live
}

/// Rebuilds the resource table from the live instructions, in block and instruction order, as
/// the reference registers resources only after its dead-code elimination, walking the program's
/// blocks in order (ResourceTracking.cpp:590-603, Collect :5760). Dead loads no longer create
/// resources, ids are dense in first-use order, and access flags come from the live operations
/// only (Merge, :5622-5636 / :5678-5688). Sampled pairs follow the first use of each pair
/// (AddSampledPair :5719-5727).
pub fn compact_resources(program: &mut IrProgram) {
    use crate::types::{AccessFlags, ImageId, SamplerId};
    let res = &mut program.resources;
    let old_buffers = std::mem::take(&mut res.buffers);
    let old_images = std::mem::take(&mut res.images);
    let old_samplers = std::mem::take(&mut res.samplers);
    let mut bmap: Vec<Option<u32>> = vec![None; old_buffers.len()];
    let mut imap: Vec<Option<u32>> = vec![None; old_images.len()];
    let mut smap: Vec<Option<u32>> = vec![None; old_samplers.len()];
    let mut pairs: Vec<(ImageId, SamplerId)> = Vec::new();
    let mut buffer = |id: &mut BufferId, access: AccessFlags, res: &mut crate::ResourceTable| {
        let Some(old) = old_buffers.get(id.0 as usize) else { return };
        let n = *bmap[id.0 as usize].get_or_insert_with(|| {
            let mut b = old.clone();
            b.id = BufferId(res.buffers.len() as u32);
            b.access = AccessFlags::default();
            res.buffers.push(b);
            res.buffers.len() as u32 - 1
        });
        res.buffers[n as usize].access = res.buffers[n as usize].access.merge(access);
        *id = BufferId(n);
    };
    let mut image = |id: &mut ImageId, access: AccessFlags, res: &mut crate::ResourceTable| {
        let Some(old) = old_images.get(id.0 as usize) else { return };
        let n = *imap[id.0 as usize].get_or_insert_with(|| {
            let mut i = old.clone();
            i.id = ImageId(res.images.len() as u32);
            i.access = AccessFlags::default();
            res.images.push(i);
            res.images.len() as u32 - 1
        });
        res.images[n as usize].access = res.images[n as usize].access.merge(access);
        *id = ImageId(n);
    };
    // literal descriptor dwords -> compacted sampler id: finite leaves and literal samplers
    // share entries, as the reference interns leaf sources and dedups descriptor sources
    // (AddSampler, ResourceTracking.cpp:5879-5904)
    let mut lit_map: HashMap<[u32; 4], u32> = HashMap::new();
    let mut sampler = |id: &mut SamplerId, res: &mut crate::ResourceTable| {
        let Some(old) = old_samplers.get(id.0 as usize) else { return };
        if old.finite_leaves.is_empty() {
            if let Some(q) = old.literal {
                if let Some(&n) = lit_map.get(&q) {
                    *id = SamplerId(n);
                    return;
                }
                let n = *smap[id.0 as usize].get_or_insert_with(|| {
                    let mut s = old.clone();
                    s.id = SamplerId(res.samplers.len() as u32);
                    s.source = crate::ir::ResourceSource::Literal { dwords: q };
                    res.samplers.push(s);
                    res.samplers.len() as u32 - 1
                });
                lit_map.insert(q, n);
                *id = SamplerId(n);
                return;
            }
        }
        let n = *smap[id.0 as usize].get_or_insert_with(|| {
            let mut s = old.clone();
            s.id = SamplerId(res.samplers.len() as u32);
            let root = res.samplers.len() as u32;
            let leaves = std::mem::take(&mut s.finite_leaves);
            let depth = old.is_depth_compare;
            res.samplers.push(s);
            for q in leaves {
                if lit_map.contains_key(&q) {
                    continue;
                }
                lit_map.insert(q, res.samplers.len() as u32);
                res.samplers.push(crate::ir::SamplerResource {
                    identity: Vec::new(),
                    id: SamplerId(res.samplers.len() as u32),
                    source: crate::ir::ResourceSource::Literal { dwords: q },
                    is_depth_compare: depth,
                    indirect: None,
                    finite_leaves: Vec::new(),
                    literal: Some(q),
                });
            }
            root
        });
        *id = SamplerId(n);
    };
    for block in &mut program.blocks {
        for inst in &mut block.insts {
            match &mut inst.op {
                IrOp::BufferLoad { buffer: b, .. } => buffer(b, AccessFlags::READ, res),
                IrOp::BufferStore { buffer: b, .. } | IrOp::BufferStoreFormat { buffer: b, .. } | IrOp::BufferStoreSubword { buffer: b, .. } => buffer(b, AccessFlags::WRITE, res),
                IrOp::BufferLoadFormat { buffer: b, .. } => buffer(b, AccessFlags::READ, res),
                IrOp::BufferAtomic { buffer: b, .. } | IrOp::BufferAtomic64 { buffer: b, .. } => buffer(b, AccessFlags::ATOMIC, res),
                IrOp::ImageLoad { image: i, .. } | IrOp::ImageQuerySize { image: i, .. } => {
                    image(i, AccessFlags::READ, res);
                }
                IrOp::ImageStore { image: i, .. } => image(i, AccessFlags::WRITE, res),
                IrOp::ImageAtomic { image: i, .. } => image(i, AccessFlags::ATOMIC, res),
                IrOp::ImageSample { image: i, sampler: s, .. }
                | IrOp::ImageGather4 { image: i, sampler: s, .. }
                | IrOp::ImageQueryLod { image: i, sampler: s, .. } => {
                    image(i, AccessFlags::READ, res);
                    sampler(s, res);
                    if !pairs.contains(&(*i, *s)) {
                        pairs.push((*i, *s));
                    }
                }
                _ => {}
            }
        }
    }
    res.sampled_pairs = pairs;
    // strides follow their buffer's new index
    for block in &mut program.blocks {
        for inst in &mut block.insts {
            if let IrOp::BufferStride { buffer } = &mut inst.op {
                if let Some(Some(n)) = bmap.get(buffer.0 as usize) {
                    *buffer = BufferId(*n);
                }
            }
        }
    }
}

/// Merges resources whose descriptors are equal under structural value equivalence, before
/// dead-code elimination removes the descriptor values. The reference deduplicates descriptor
/// sources with EquivalentValue (same opcode, flags and type, equivalent arguments;
/// Program.cpp:97-136) after its SSA rewrite has removed trivial Phis; here a Phi whose incoming
/// values (other than itself) are all equivalent is that value. Each resource's `identity` holds
/// its descriptor dwords' value ids at registration. Images also keep the reference's identity
/// fields apart (class, dimension, mip mode, depth compare, r128; ResourceTracking.cpp:5648-5652).
pub fn merge_equivalent_resources(program: &mut IrProgram) {
    use crate::types::{ImageId, SamplerId};
    // SHC5: loads through GPU-selected descriptors read by device address (no buffer resource)
    if std::env::var_os("SHC_NO_GPU_SELECTED").is_none() {
        crate::descriptor::lower_gpu_selected_buffers(program);
    }
    let tables = crate::descriptor::image_table_sources(program);

    let stables = crate::descriptor::sampler_table_sources(program);
    let fss = crate::descriptor::sampler_finite_sources(program);
    if tables.iter().chain(&stables).any(Option::is_some) {
        program.gaps.insert("image or sampler selected from a descriptor table (indirect selection not lowered)".into());
    }
    if fss.iter().any(Option::is_some) {
        program.gaps.insert("sampler selected by a finite descriptor (indirect selection not lowered)".into());
    }
    let mut cn = crate::descriptor::Canon::new(program);
    let szero = crate::descriptor::sampler_zero(&mut cn, program);
    let res = &program.resources;
    let canon_ids = |ids: &[u32], cn: &mut crate::descriptor::Canon<'_>| ids.iter().map(|&x| cn.get(x)).collect::<Vec<u32>>();
    let mut bmap: Vec<u32> = Vec::with_capacity(res.buffers.len());
    let mut keys: Vec<Vec<u32>> = Vec::new();
    for b in &res.buffers {
        let k = canon_ids(&b.identity, &mut cn);
        let rep = if b.identity.is_empty() { None } else { keys.iter().position(|x| *x == k) };
        bmap.push(rep.map_or(b.id.0, |r| bmap[r]));
        keys.push(k);
    }
    let mut imap: Vec<u32> = Vec::with_capacity(res.images.len());
    let mut ikeys: Vec<(Vec<u32>, bool, psvi_shc_decode::ImageDimension, bool, bool, bool)> = Vec::new();
    for (n, i) in res.images.iter().enumerate() {
        // an image read from a descriptor table: one indirect source per table position
        let ident = match tables.get(n).cloned().flatten() {
            Some((b, c0, _)) => vec![u32::MAX - 1, bmap.get(b as usize).copied().unwrap_or(b), c0],
            None => canon_ids(&i.identity, &mut cn),
        };
        let k = (ident, i.storage, i.dimension, i.mip_dynamic, i.is_depth_compare, i.r128);
        let rep = if i.identity.is_empty() { None } else { ikeys.iter().position(|x| *x == k) };
        imap.push(rep.map_or(i.id.0, |r| imap[r]));
        ikeys.push(k);
    }
    let mut smap: Vec<u32> = Vec::with_capacity(res.samplers.len());
    let mut skeys: Vec<Vec<u32>> = Vec::new();
    // finite roots merge by their ordered leaf descriptors (TryMakeFiniteDescriptor interns one
    // source per leaf set, :4963-4974); other samplers merge by normalized descriptor dwords
    let mut fmeta: Vec<Option<Vec<[u32; 4]>>> = vec![None; res.samplers.len()];
    let mut lits: Vec<Option<[u32; 4]>> = vec![None; res.samplers.len()];
    for (n, s) in res.samplers.iter().enumerate() {
        lits[n] = crate::descriptor::sampler_literal(&mut cn, szero, &s.identity);
        let k = match fss.get(n).and_then(|f| f.as_ref()) {
            Some(leaves) => {
                fmeta[n] = Some(leaves.clone());
                let mut k = vec![u32::MAX - 3];
                for q in leaves {
                    k.extend_from_slice(q);
                }
                k
            }
            None => match stables.get(n).cloned().flatten() {
                Some((b, c0, key)) => [vec![u32::MAX - 1, bmap.get(b as usize).copied().unwrap_or(b), c0], key].concat(),
                None => crate::descriptor::normalized_sampler_ids(&mut cn, szero, &s.identity),
            },
        };
        let rep = if s.identity.is_empty() { None } else { skeys.iter().position(|x| *x == k) };
        smap.push(rep.map_or(s.id.0, |r| smap[r]));
        skeys.push(k);
    }
    drop(cn);
    // finite roots carry their leaf descriptors and literal samplers their quad; compact
    // expands them into sibling entries deduplicated by literal dwords (AddSampler :5879-5904)
    for n in 0..program.resources.samplers.len() {
        if smap[n] as usize != n {
            continue;
        }
        let s = &mut program.resources.samplers[n];
        if let Some(leaves) = fmeta[n].take() {
            s.finite_leaves = leaves;
        }
        if let Some(q) = lits[n] {
            s.literal = Some(q);
        }
    }
    for (i, &r) in imap.iter().enumerate() {
        if r as usize != i {
            let cube = program.resources.images[i].is_cube;
            program.resources.images[r as usize].is_cube |= cube;
        }
    }
    for block in &mut program.blocks {
        for inst in &mut block.insts {
            match &mut inst.op {
                IrOp::BufferLoad { buffer, .. }
                | IrOp::BufferStore { buffer, .. }
                | IrOp::BufferAtomic { buffer, .. }
                | IrOp::BufferLoadFormat { buffer, .. }
                | IrOp::BufferStoreFormat { buffer, .. }
                | IrOp::BufferStoreSubword { buffer, .. }
                | IrOp::BufferStride { buffer } => {
                    if let Some(&r) = bmap.get(buffer.0 as usize) {
                        *buffer = BufferId(r);
                    }
                }
                IrOp::ImageLoad { image, .. }
                | IrOp::ImageStore { image, .. }
                | IrOp::ImageAtomic { image, .. }
                | IrOp::ImageQuerySize { image, .. } => {
                    if let Some(&r) = imap.get(image.0 as usize) {
                        *image = ImageId(r);
                    }
                }
                IrOp::ImageSample { image, sampler, .. }
                | IrOp::ImageGather4 { image, sampler, .. }
                | IrOp::ImageQueryLod { image, sampler, .. } => {
                    if let Some(&r) = imap.get(image.0 as usize) {
                        *image = ImageId(r);
                    }
                    if let Some(&r) = smap.get(sampler.0 as usize) {
                        *sampler = SamplerId(r);
                    }
                }
                _ => {}
            }
        }
    }
}

/// User-data registers the program reads as DATA (the shader-data registers): live
/// `GetUserData` values with a use. Planned scalar reads are flattened-SRT reads by then
/// (`crate::srt`), so pointer registers they used have no uses left and are not shader data,
/// as in the reference
/// (ShaderInfoCollection.cpp:505-516 counts only `GetUserData` with uses, :604-608).
pub fn shader_data_user_registers(program: &IrProgram) -> Vec<u32> {
    // values with a data use; Phis pass a data use on to their incoming values
    let mut data: HashSet<ValueId> = HashSet::new();
    let mut phis: HashMap<ValueId, Vec<ValueId>> = HashMap::new();
    for block in &program.blocks {
        for inst in &block.insts {
            match &inst.op {
                IrOp::Phi { incoming } => {
                    phis.insert(inst.id, incoming.iter().map(|x| x.1).collect());
                }
                // descriptor dwords: the walker reads them, the module does not
                IrOp::DescriptorUse(_) => {}
                op => op.for_each_operand(|v| {
                    data.insert(v);
                }),
            }
        }
        if let IrTerminator::CondBranch { cond, .. } = &block.terminator {
            data.insert(*cond);
        }
    }
    let mut work: Vec<ValueId> = data.iter().copied().filter(|v| phis.contains_key(v)).collect();
    while let Some(p) = work.pop() {
        for &x in phis.get(&p).map(Vec::as_slice).unwrap_or(&[]) {
            if data.insert(x) && phis.contains_key(&x) {
                work.push(x);
            }
        }
    }
    let mut used: Vec<u32> = program
        .blocks
        .iter()
        .flat_map(|b| b.insts.iter())
        .filter_map(|i| match i.op {
            IrOp::GetUserData(r) if data.contains(&i.id) => Some(r),
            _ => None,
        })
        .collect();
    used.sort_unstable();
    used.dedup();
    used
}
