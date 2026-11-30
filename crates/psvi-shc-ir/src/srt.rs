// GPL-2.0-only. Flattened-SRT planning: which scalar reads the per-draw walk performs and the
// module then reads from the flattened-SRT binding, in the reference's slot order.
//
// Reference: ResourceTracking.cpp PlanScalarReads (:1516-1698) and CollectScalarRead
// (:1474-1514). Slots are assigned in the order the reads are collected: first, for every memory
// instruction in block order, the dependencies of its descriptor dwords (image, then sampler)
// and of a scalar read's address dwords; then every scalar read itself in block order. A read is
// appended after the reads its operands depend on (depth-first post-order, each value visited
// once). Equivalent reads (same address, same offset) share one slot. A read whose address is not
// walker-computable (`ValidateSource` / `ValidateRuntimeValue`, SrtWalker.cpp:290-460) gets no
// slot and stays a device-address load.

use crate::ir::{IrOp, IrProgram, SrtBufferRead, SrtExpr, SrtSlot};
use crate::types::{Uniformity, ValueId};
use std::collections::{HashMap, HashSet};

/// Plans the flattened SRT of `program` and rewrites every planned scalar read into
/// [`IrOp::SrtRead`]. Must run while the descriptor dwords of live resources are still in the
/// program (before the dead-code elimination that removes them). Returns the slot count.
pub fn plan_scalar_reads(program: &mut IrProgram) -> usize {
    let mut defs: HashMap<ValueId, (IrOp, Uniformity)> = HashMap::new();
    for b in &program.blocks {
        for i in &b.insts {
            defs.insert(i.id, (i.op.clone(), i.uniformity));
        }
    }
    let scalar: HashMap<u32, (u32, bool, u32)> = program.scalar_reads.clone().into_iter().collect();
    // SHC6: scalar buffer reads (ReadConstBuffer) with a constant SGPR offset are planned too
    // (CollectScalarRead, ResourceTracking.cpp:1481-1518; the walker's EmitRead, SrtWalker.cpp
    // :1238-1307): their dependencies are the V#'s four dwords; the constant offset folds into the
    // immediate one.
    let ids = |v: &[u32]| v.iter().map(|&x| ValueId(x)).collect::<Vec<_>>();
    // value -> (the V#'s four dwords, folded byte offset, scalar-read tag)
    type BufferRead = (Vec<ValueId>, u32, (u32, bool, u32));
    let mut buffer_reads: HashMap<ValueId, BufferRead> = HashMap::new();
    for b in &program.blocks {
        for i in &b.insts {
            let IrOp::BufferLoad { buffer, count: 1, .. } = &i.op else { continue };
            let Some(&(comp, base, imm, soff)) = program.scalar_buffer_reads.get(&i.id.0) else { continue };
            let soff = match soff {
                None => 0,
                Some(v) => match defs.get(&v) {
                    Some((IrOp::ConstU32(c), _)) => *c,
                    _ => continue,
                },
            };
            let Some(words) = program.resources.buffers.get(buffer.0 as usize).map(|r| ids(&r.identity)) else { continue };
            if words.len() != 4 {
                continue;
            }
            buffer_reads.insert(i.id, (words, imm.wrapping_add(soff & !3), (comp, true, base)));
        }
    }
    let is_read = |v: ValueId, defs: &HashMap<ValueId, (IrOp, Uniformity)>| {
        (scalar.contains_key(&v.0) && matches!(defs.get(&v), Some((IrOp::DeviceAddrLoad { .. }, _)))) || buffer_reads.contains_key(&v)
    };

    let mut order: Vec<ValueId> = Vec::new();
    let mut visited: HashSet<ValueId> = HashSet::new();
    let collect = |root: ValueId, order: &mut Vec<ValueId>, visited: &mut HashSet<ValueId>| {
        let mut stack: Vec<(ValueId, bool)> = vec![(root, false)];
        while let Some((v, done)) = stack.pop() {
            if done {
                order.push(v);
                continue;
            }
            let Some((op, _)) = defs.get(&v) else { continue };
            if matches!(op, IrOp::ConstU32(_) | IrOp::ConstU64(_) | IrOp::ConstF32(_) | IrOp::ConstBool(_)) {
                continue;
            }
            if !visited.insert(v) {
                continue;
            }
            if is_read(v, &defs) {
                if let IrOp::DeviceAddrLoad { addr_lo, addr_hi, .. } = op {
                    stack.push((v, true));
                    stack.push((*addr_hi, false));
                    stack.push((*addr_lo, false));
                } else if let Some((words, _, _)) = buffer_reads.get(&v) {
                    stack.push((v, true));
                    for w in words.iter().rev() {
                        stack.push((*w, false));
                    }
                }
                continue;
            }
            let mut args = Vec::new();
            op.for_each_operand(|a| args.push(a));
            for a in args.into_iter().rev() {
                stack.push((a, false));
            }
        }
    };

    let res = &program.resources;
    for b in &program.blocks {
        for i in &b.insts {
            let mut words: Vec<ValueId> = Vec::new();
            match &i.op {
                IrOp::BufferLoad { buffer, .. }
                | IrOp::BufferStore { buffer, .. }
                | IrOp::BufferAtomic { buffer, .. }
                | IrOp::BufferAtomic64 { buffer, .. }
                | IrOp::BufferLoadFormat { buffer, .. }
                | IrOp::BufferStoreFormat { buffer, .. }
                | IrOp::BufferStoreSubword { buffer, .. } => {
                    if let Some(r) = res.buffers.get(buffer.0 as usize) {
                        words = ids(&r.identity);
                    }
                }
                IrOp::ImageLoad { image, .. }
                | IrOp::ImageStore { image, .. }
                | IrOp::ImageAtomic { image, .. }
                | IrOp::ImageQuerySize { image, .. } => {
                    if let Some(r) = res.images.get(image.0 as usize) {
                        words = ids(&r.identity);
                    }
                }
                IrOp::ImageSample { image, sampler, .. }
                | IrOp::ImageGather4 { image, sampler, .. }
                | IrOp::ImageQueryLod { image, sampler, .. } => {
                    if let Some(r) = res.images.get(image.0 as usize) {
                        words = ids(&r.identity);
                    }
                    if let Some(s) = res.samplers.get(sampler.0 as usize) {
                        words.extend(ids(&s.identity));
                    }
                }
                IrOp::DeviceAddrLoad { addr_lo, addr_hi, .. } if scalar.contains_key(&i.id.0) => {
                    words = vec![*addr_lo, *addr_hi];
                }
                _ => {}
            }
            for w in words {
                collect(w, &mut order, &mut visited);
            }
        }
    }
    // then the address reads that only feed values (ResourceTracking.cpp:1559-1569: LoadAddressU32
    // only; a scalar buffer read is planned only when a descriptor or address depends on it)
    for b in &program.blocks {
        for i in &b.insts {
            if scalar.contains_key(&i.id.0) && is_read(i.id, &defs) {
                collect(i.id, &mut order, &mut visited);
            }
        }
    }

    // Assign slots: a read is planned when its address is walker-computable from user data,
    // constants and planned reads; equivalent reads share the first one's slot.
    let mut slot_of: HashMap<ValueId, u32> = HashMap::new();
    let mut slots: Vec<SrtSlot> = Vec::new();
    let mut by_key: HashMap<(SrtSlot, (u32, bool, u32)), u32> = HashMap::new();
    let ud = (program.user_data_base, program.user_data_count);
    for v in order {
        let (key, tag) = if let Some((words, imm, tag)) = buffer_reads.get(&v) {
            let e = |w: ValueId| expr(w, &defs, &slot_of, ud, 0);
            let (Some(lo), Some(hi), Some(num_records), Some(dword3)) = (e(words[0]), e(words[1]), e(words[2]), e(words[3])) else {
                continue;
            };
            (SrtSlot { lo, hi, byte_offset: *imm, buffer: Some(SrtBufferRead { num_records, dword3 }) }, *tag)
        } else {
            let Some((IrOp::DeviceAddrLoad { addr_lo, addr_hi, byte_offset, .. }, _)) = defs.get(&v) else { continue };
            let (Some(lo), Some(hi)) = (expr(*addr_lo, &defs, &slot_of, ud, 0), expr(*addr_hi, &defs, &slot_of, ud, 0)) else {
                continue;
            };
            (SrtSlot { lo, hi, byte_offset: *byte_offset as u32, buffer: None }, scalar.get(&v.0).copied().unwrap_or_default())
        };
        let n = *by_key.entry((key.clone(), tag)).or_insert_with(|| {
            slots.push(key);
            slots.len() as u32 - 1
        });
        slot_of.insert(v, n);
    }
    for b in &mut program.blocks {
        for i in &mut b.insts {
            if let Some(&slot) = slot_of.get(&i.id) {
                i.op = IrOp::SrtRead { slot };
                i.uniformity = Uniformity::Uniform;
            }
        }
    }
    program.srt_slots = slots;
    program.srt_slots.len()
}

/// The walker-computable expression of `v`, if it is one.
fn expr(
    v: ValueId,
    defs: &HashMap<ValueId, (IrOp, Uniformity)>,
    slot_of: &HashMap<ValueId, u32>,
    ud: (u32, u32),
    depth: u32,
) -> Option<SrtExpr> {
    if depth > 32 {
        return None;
    }
    if let Some(&s) = slot_of.get(&v) {
        return Some(SrtExpr::Slot(s));
    }
    let (op, _) = defs.get(&v)?;
    let e = |x: ValueId| expr(x, defs, slot_of, ud, depth + 1).map(Box::new);
    Some(match op {
        IrOp::ConstU32(c) => SrtExpr::Const(*c),
        IrOp::GetUserData(r) if *r >= ud.0 && *r - ud.0 < ud.1 => SrtExpr::UserData(*r),
        IrOp::IAdd(a, b) | IrOp::BitOr(a, b) if matches!(defs.get(b), Some((IrOp::ConstU32(0), _))) => *e(*a)?,
        IrOp::IAdd(a, b) => SrtExpr::Add(e(*a)?, e(*b)?),
        IrOp::ISub(a, b) => SrtExpr::Sub(e(*a)?, e(*b)?),
        IrOp::IMul(a, b) => SrtExpr::Mul(e(*a)?, e(*b)?),
        IrOp::BitAnd(a, b) => SrtExpr::And(e(*a)?, e(*b)?),
        IrOp::BitOr(a, b) => SrtExpr::Or(e(*a)?, e(*b)?),
        IrOp::BitXor(a, b) => SrtExpr::Xor(e(*a)?, e(*b)?),
        IrOp::Shl(a, b) => SrtExpr::Shl(e(*a)?, e(*b)?),
        IrOp::LShr(a, b) => SrtExpr::LShr(e(*a)?, e(*b)?),
        // a Phi all of whose incoming values are one expression (ResolveInvariantPhi)
        IrOp::Phi { .. } => {
            // the web of Phis reachable through Phi operands: its non-Phi operands must all be
            // one expression
            let mut web = vec![v];
            let mut seen: HashSet<ValueId> = HashSet::from([v]);
            let mut leaves: Vec<ValueId> = Vec::new();
            let mut i = 0;
            while i < web.len() {
                if web.len() > 1024 {
                    return None;
                }
                if let Some((IrOp::Phi { incoming }, _)) = defs.get(&web[i]) {
                    for &(_, x) in incoming {
                        if slot_of.contains_key(&x) || !matches!(defs.get(&x), Some((IrOp::Phi { .. }, _))) {
                            leaves.push(x);
                        } else if seen.insert(x) {
                            web.push(x);
                        }
                    }
                }
                i += 1;
            }
            let mut it = leaves.into_iter().map(|x| expr(x, defs, slot_of, ud, depth + 1));
            let first = it.next()??;
            for x in it {
                if x? != first {
                    return None;
                }
            }
            first
        }
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{BlockId, IrType, Stage};

    #[test]
    fn chain_reads_get_post_order_slots_and_duplicates_share() {
        let mut p = IrProgram::new(Stage::Compute, 0, 64);
        p.user_data_count = 16;
        let b = p.add_block();
        let u0 = p.emit(b, IrType::U32, Uniformity::Uniform, IrOp::GetUserData(0));
        let u1 = p.emit(b, IrType::U32, Uniformity::Uniform, IrOp::GetUserData(1));
        let rd = |p: &mut IrProgram, lo, hi, off| {
            let v = p.emit(b, IrType::U32, Uniformity::Uniform, IrOp::DeviceAddrLoad { addr_lo: lo, addr_hi: hi, byte_offset: off, count: 1 });
            p.scalar_reads.insert(v.0, (0, false, 0));
            v
        };
        // data read through a pointer read from user data: pointer words first
        let plo = rd(&mut p, u0, u1, 8);
        let phi = rd(&mut p, u0, u1, 12);
        let d = rd(&mut p, plo, phi, 4);
        let d2 = rd(&mut p, plo, phi, 4);
        let _ = (d, d2, BlockId(0));
        assert_eq!(plan_scalar_reads(&mut p), 3);
        assert_eq!(p.srt_slots[2].lo, SrtExpr::Slot(0));
        assert_eq!(p.srt_slots[2].hi, SrtExpr::Slot(1));
        let slots: Vec<u32> = p.blocks[0]
            .insts
            .iter()
            .filter_map(|i| if let IrOp::SrtRead { slot } = i.op { Some(slot) } else { None })
            .collect();
        assert_eq!(slots, vec![0, 1, 2, 2]);
    }
}
