// GPL-2.0-only. BVH walk recognition (`psvi_shc_ir::bvh_walk`) on small hand-built IR programs:
// a direct walk, stack walks (LDS, DS_BVH_STACK_PUSH8_POP1, memory), nested loops, and loops
// that are not walks (a counter loop, an invariant node, no loop, a Select condition that is not
// data), and IMAGE_BVH8_INTERSECT_RAY walks in the translator's shape. CPU only.

use psvi_shc_ir::bvh_walk::{InputClass, NotWalkReason, Recurrence, WalkStatus, analyze_bvh_walks};
use psvi_shc_ir::{BlockId, BufferId, IrOp, IrProgram, IrTerminator, IrType, Stage, Uniformity, ValueId};

fn c(ir: &mut IrProgram, b: BlockId, x: u32) -> ValueId {
    ir.emit(b, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(x))
}

fn v(ir: &mut IrProgram, b: BlockId, ty: IrType, op: IrOp) -> ValueId {
    ir.emit(b, ty, Uniformity::Varying, op)
}

/// A phi with its incoming filled in later by [`set_phi`].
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

fn term(ir: &mut IrProgram, b: BlockId, t: IrTerminator) {
    ir.blocks[b.0 as usize].terminator = t;
}

fn cond_br(cond: ValueId, t: BlockId, f: BlockId) -> IrTerminator {
    IrTerminator::CondBranch { cond, true_bb: t, false_bb: f, merge_bb: None }
}

/// Ray inputs defined in `b`: extent, origin, dir, inv dir.
struct Ray {
    extent: ValueId,
    origin: [ValueId; 3],
    dir: [ValueId; 3],
    inv: [ValueId; 3],
}

fn ray(ir: &mut IrProgram, b: BlockId) -> Ray {
    let mut k = |x| c(ir, b, x);
    Ray { extent: k(0x4000_0000), origin: [k(1), k(2), k(3)], dir: [k(4), k(5), k(6)], inv: [k(7), k(8), k(9)] }
}

fn bvh(ir: &mut IrProgram, b: BlockId, node: ValueId, r: &Ray) -> ValueId {
    let hi = c(ir, b, 0);
    let t = c(ir, b, 0x8000_0000);
    let exec = v(ir, b, IrType::Bool, IrOp::ConstBool(true));
    v(
        ir,
        b,
        IrType::Vec4U32,
        IrOp::BvhIntersectRay {
            descriptor: [t; 4],
            exec,
            node_ptr_lo: node,
            node_ptr_hi: hi,
            ray_extent: r.extent,
            ray_origin: r.origin,
            ray_dir: r.dir,
            ray_inv_dir: r.inv,
        },
    )
}

fn ext(ir: &mut IrProgram, b: BlockId, x: ValueId, index: u8) -> ValueId {
    v(ir, b, IrType::U32, IrOp::ExtractElement { composite: x, index })
}

fn ne_null(ir: &mut IrProgram, b: BlockId, x: ValueId) -> ValueId {
    let null = c(ir, b, u32::MAX);
    v(ir, b, IrType::Bool, IrOp::CmpNe(x, null))
}

fn only(ir: &IrProgram) -> WalkStatus {
    let r = analyze_bvh_walks(ir);
    assert_eq!(r.sites.len(), 1, "one intersect");
    r.sites[0].status.clone()
}

/// entry b0 -> header b1 -> body b2 -> (b1 | exit b3)
fn single_loop() -> (IrProgram, [BlockId; 4]) {
    let mut ir = IrProgram::new(Stage::Compute, 0, 32);
    let bs = [ir.add_block(), ir.add_block(), ir.add_block(), ir.add_block()];
    term(&mut ir, bs[0], IrTerminator::Branch(bs[1]));
    term(&mut ir, bs[1], IrTerminator::Branch(bs[2]));
    term(&mut ir, bs[3], IrTerminator::Return);
    (ir, bs)
}

#[test]
fn direct_walk_with_exec_select_and_hit_state() {
    let (mut ir, [b0, b1, b2, b3]) = single_loop();
    let mut r = ray(&mut ir, b0);
    let root = c(&mut ir, b0, 0x25);
    let node = phi(&mut ir, b1);
    let t = phi(&mut ir, b1);
    r.extent = t; // the closest hit so far bounds the ray
    let x = bvh(&mut ir, b2, node, &r);
    let child = ext(&mut ir, b2, x, 0);
    let hit_t = ext(&mut ir, b2, x, 1);
    let lane = v(&mut ir, b2, IrType::Bool, IrOp::ConstBool(true));
    // EXEC-masked register writes keep the old value in inactive lanes
    let next = v(&mut ir, b2, IrType::U32, IrOp::Select { cond: lane, if_true: child, if_false: node });
    let t2 = v(&mut ir, b2, IrType::U32, IrOp::Select { cond: lane, if_true: hit_t, if_false: t });
    let more = ne_null(&mut ir, b2, next);
    term(&mut ir, b2, cond_br(more, b1, b3));
    set_phi(&mut ir, node, &[(b0, root), (b2, next)]);
    let tmax = c(&mut ir, b0, 0x7f80_0000);
    set_phi(&mut ir, t, &[(b0, tmax), (b2, t2)]);
    let buf = BufferId(0);
    let zero = c(&mut ir, b3, 0);
    v(&mut ir, b3, IrType::Void, IrOp::BufferStore { buffer: buf, dword_offset: zero, values: vec![t2] });

    let WalkStatus::Recognised(w) = only(&ir) else { panic!("direct walk not recognised") };
    assert_eq!(w.header, b1);
    assert_eq!(w.node_phi, node);
    assert_eq!((w.recurrence, w.stack), (Recurrence::Direct, None));
    assert_eq!((w.depth, w.enclosing_steps, w.blocks), (1, 0, 2));
    assert_eq!(w.ray.extent, InputClass::LoopCarried);
    assert_eq!((w.ray.origin, w.ray.dir, w.ray.inv_dir), (InputClass::Invariant, InputClass::Invariant, InputClass::Invariant));
    assert_eq!(w.hit_channels, 0b11);
    assert_eq!(w.hit_state_phis, 1, "closest t");
    assert!(w.hit_escapes);
    assert_eq!(analyze_bvh_walks(&ir).walk_loops(), 1);
}

/// The node is popped from a stack the loop pushes the intersect's children to.
fn stack_walk(kind: Recurrence) -> WalkStatus {
    let (mut ir, [b0, b1, b2, b3]) = single_loop();
    let r = ray(&mut ir, b0);
    let root = c(&mut ir, b0, 0x25);
    let zero = c(&mut ir, b0, 0);
    let node = phi(&mut ir, b1);
    let sp = phi(&mut ir, b1);
    let x = bvh(&mut ir, b2, node, &r);
    let c0 = ext(&mut ir, b2, x, 0);
    let c1 = ext(&mut ir, b2, x, 1);
    let popped = match kind {
        Recurrence::LdsStack => {
            v(&mut ir, b2, IrType::Void, IrOp::SharedStore { byte_offset: sp, value: c0 });
            v(&mut ir, b2, IrType::U32, IrOp::SharedLoad { byte_offset: sp })
        }
        Recurrence::BvhStackOp => v(&mut ir, b2, IrType::U32, IrOp::DsBvhStackPushPop { addr: sp, data0: c0, data1: c1, offset: 0 }),
        _ => {
            let hi = c(&mut ir, b2, 0);
            v(&mut ir, b2, IrType::Void, IrOp::DeviceAddrStore { addr_lo: sp, addr_hi: hi, byte_offset: 0, values: vec![c0] });
            v(&mut ir, b2, IrType::U32, IrOp::DeviceAddrLoad { addr_lo: sp, addr_hi: hi, byte_offset: 0, count: 1 })
        }
    };
    let four = c(&mut ir, b2, 4);
    let sp2 = v(&mut ir, b2, IrType::U32, IrOp::IAdd(sp, four));
    let more = ne_null(&mut ir, b2, popped);
    term(&mut ir, b2, cond_br(more, b1, b3));
    set_phi(&mut ir, node, &[(b0, root), (b2, popped)]);
    set_phi(&mut ir, sp, &[(b0, zero), (b2, sp2)]);
    only(&ir)
}

#[test]
fn lds_stack_walk() {
    let WalkStatus::Recognised(w) = stack_walk(Recurrence::LdsStack) else { panic!("LDS stack walk") };
    assert_eq!((w.recurrence, w.stack), (Recurrence::LdsStack, Some(Recurrence::LdsStack)));
    assert_eq!(w.hit_channels, 0b11, "both children extracted");
}

#[test]
fn bvh_stack_op_walk() {
    let WalkStatus::Recognised(w) = stack_walk(Recurrence::BvhStackOp) else { panic!("DS_BVH_STACK walk") };
    assert_eq!((w.recurrence, w.stack), (Recurrence::BvhStackOp, Some(Recurrence::BvhStackOp)));
    assert_eq!(w.hit_channels, 0b11);
}

#[test]
fn memory_stack_walk() {
    let WalkStatus::Recognised(w) = stack_walk(Recurrence::Memory) else { panic!("memory stack walk") };
    assert_eq!((w.recurrence, w.stack), (Recurrence::Memory, Some(Recurrence::Memory)));
}

/// entry b0 -> outer header b1 -> inner header b2 -> inner body b3 -> (b2 | outer latch b4)
/// b4 -> (b1 | exit b5). `inner_carries`: the node phi sits in the inner header (a BLAS walk
/// inside an instance loop); else the inner loop only retries the same node and the node
/// recurrence is in the outer loop.
fn nested(inner_carries: bool) -> (IrProgram, WalkStatus, [BlockId; 6]) {
    let mut ir = IrProgram::new(Stage::Compute, 0, 32);
    let bs: [BlockId; 6] = std::array::from_fn(|_| ir.add_block());
    let [b0, b1, b2, b3, b4, b5] = bs;
    term(&mut ir, b0, IrTerminator::Branch(b1));
    term(&mut ir, b1, IrTerminator::Branch(b2));
    term(&mut ir, b2, IrTerminator::Branch(b3));
    term(&mut ir, b5, IrTerminator::Return);
    let r = ray(&mut ir, b0);
    let root = c(&mut ir, b0, 0x25);
    let zero = c(&mut ir, b0, 0);
    let one = c(&mut ir, b0, 1);
    let instance = phi(&mut ir, b1);
    let outer_node = phi(&mut ir, b1);
    let tries = phi(&mut ir, b2);
    if inner_carries {
        let node = phi(&mut ir, b2);
        let blas_root = v(&mut ir, b1, IrType::U32, IrOp::IAdd(root, instance));
        let x = bvh(&mut ir, b3, node, &r);
        let child = ext(&mut ir, b3, x, 0);
        let more = ne_null(&mut ir, b3, child);
        term(&mut ir, b3, cond_br(more, b2, b4));
        set_phi(&mut ir, node, &[(b1, blas_root), (b3, child)]);
        set_phi(&mut ir, outer_node, &[(b0, root), (b4, outer_node)]);
        let tries2 = v(&mut ir, b3, IrType::U32, IrOp::IAdd(tries, one));
        set_phi(&mut ir, tries, &[(b1, zero), (b3, tries2)]);
    } else {
        let x = bvh(&mut ir, b3, outer_node, &r);
        let tries2 = v(&mut ir, b3, IrType::U32, IrOp::IAdd(tries, one));
        let again = v(&mut ir, b3, IrType::Bool, IrOp::CmpLtU(tries2, one));
        term(&mut ir, b3, cond_br(again, b2, b4));
        set_phi(&mut ir, tries, &[(b1, zero), (b3, tries2)]);
        let child = ext(&mut ir, b4, x, 0);
        set_phi(&mut ir, outer_node, &[(b0, root), (b4, child)]);
    }
    let instance2 = v(&mut ir, b4, IrType::U32, IrOp::IAdd(instance, one));
    let done = v(&mut ir, b4, IrType::Bool, IrOp::CmpLtU(instance2, root));
    term(&mut ir, b4, cond_br(done, b1, b5));
    set_phi(&mut ir, instance, &[(b0, zero), (b4, instance2)]);
    let s = only(&ir);
    (ir, s, bs)
}

#[test]
fn nested_walk_in_inner_loop() {
    let (_, s, [_, _, b2, ..]) = nested(true);
    let WalkStatus::Recognised(w) = s else { panic!("inner walk not recognised: {s:?}") };
    assert_eq!((w.header, w.depth, w.enclosing_steps), (b2, 2, 0));
    assert_eq!(w.recurrence, Recurrence::Direct);
    assert!(!w.hit_escapes, "the result only feeds the inner node");
}

#[test]
fn nested_walk_in_enclosing_loop() {
    let (_, s, [_, b1, ..]) = nested(false);
    let WalkStatus::Recognised(w) = s else { panic!("outer walk not recognised: {s:?}") };
    assert_eq!((w.header, w.depth, w.enclosing_steps), (b1, 1, 1));
}

#[test]
fn counter_loop_is_not_a_walk() {
    // node = root + 64 * i; the intersect's result decides (as a Select condition, which is not
    // data) which of two counter-derived nodes comes next, and is stored to a buffer the loop never
    // reads.
    let (mut ir, [b0, b1, b2, b3]) = single_loop();
    let r = ray(&mut ir, b0);
    let root = c(&mut ir, b0, 0x25);
    let zero = c(&mut ir, b0, 0);
    let i = phi(&mut ir, b1);
    let six = c(&mut ir, b1, 6);
    let off = v(&mut ir, b1, IrType::U32, IrOp::Shl(i, six));
    let node = v(&mut ir, b1, IrType::U32, IrOp::IAdd(root, off));
    let x = bvh(&mut ir, b2, node, &r);
    let child = ext(&mut ir, b2, x, 0);
    let hit = ne_null(&mut ir, b2, child);
    let one = c(&mut ir, b2, 1);
    let two = c(&mut ir, b2, 2);
    let a = v(&mut ir, b2, IrType::U32, IrOp::IAdd(i, one));
    let b = v(&mut ir, b2, IrType::U32, IrOp::IAdd(i, two));
    let i2 = v(&mut ir, b2, IrType::U32, IrOp::Select { cond: hit, if_true: a, if_false: b });
    v(&mut ir, b2, IrType::Void, IrOp::BufferStore { buffer: BufferId(0), dword_offset: i, values: vec![child] });
    let ten = c(&mut ir, b2, 10);
    let more = v(&mut ir, b2, IrType::Bool, IrOp::CmpLtU(i2, ten));
    term(&mut ir, b2, cond_br(more, b1, b3));
    set_phi(&mut ir, i, &[(b0, zero), (b2, i2)]);
    assert_eq!(only(&ir), WalkStatus::NotRecognised(NotWalkReason::NoNodeRecurrence));
}

#[test]
fn invariant_node_in_loop_is_not_a_walk() {
    // A loop re-intersecting the same node; the register the node lives in only passes through
    // a header phi (the translator merges every register the body may write).
    let (mut ir, [b0, b1, b2, b3]) = single_loop();
    let r = ray(&mut ir, b0);
    let root = c(&mut ir, b0, 0x25);
    let zero = c(&mut ir, b0, 0);
    let node = phi(&mut ir, b1);
    let i = phi(&mut ir, b1);
    let x = bvh(&mut ir, b2, node, &r);
    let child = ext(&mut ir, b2, x, 0);
    let lane = ne_null(&mut ir, b2, child);
    let same = v(&mut ir, b2, IrType::U32, IrOp::Select { cond: lane, if_true: node, if_false: node });
    let one = c(&mut ir, b2, 1);
    let i2 = v(&mut ir, b2, IrType::U32, IrOp::IAdd(i, one));
    let more = v(&mut ir, b2, IrType::Bool, IrOp::CmpLtU(i2, one));
    term(&mut ir, b2, cond_br(more, b1, b3));
    set_phi(&mut ir, node, &[(b0, root), (b2, same)]);
    set_phi(&mut ir, i, &[(b0, zero), (b2, i2)]);
    assert_eq!(only(&ir), WalkStatus::NotRecognised(NotWalkReason::NodeNotLoopCarried));
}

#[test]
fn carried_ray_is_reported() {
    // The origin moves every iteration (as when a walk enters an instance's object space).
    let (mut ir, [b0, b1, b2, b3]) = single_loop();
    let mut r = ray(&mut ir, b0);
    let root = c(&mut ir, b0, 0x25);
    let node = phi(&mut ir, b1);
    let ox = phi(&mut ir, b1);
    let first_x = r.origin[0];
    r.origin[0] = ox;
    let x = bvh(&mut ir, b2, node, &r);
    let child = ext(&mut ir, b2, x, 0);
    let ox2 = v(&mut ir, b2, IrType::U32, IrOp::IAdd(ox, child));
    let more = ne_null(&mut ir, b2, child);
    term(&mut ir, b2, cond_br(more, b1, b3));
    set_phi(&mut ir, node, &[(b0, root), (b2, child)]);
    set_phi(&mut ir, ox, &[(b0, first_x), (b2, ox2)]);
    let WalkStatus::Recognised(w) = only(&ir) else { panic!("walk") };
    assert_eq!(w.ray.origin, InputClass::LoopCarried);
    assert_eq!(w.ray.dir, InputClass::Invariant);
    assert_eq!(w.hit_state_phis, 1, "the moved origin");
    assert!(!w.hit_escapes);
}

#[test]
fn intersect_outside_a_loop() {
    let mut ir = IrProgram::new(Stage::Compute, 0, 32);
    let b0 = ir.add_block();
    let r = ray(&mut ir, b0);
    let root = c(&mut ir, b0, 0x25);
    bvh(&mut ir, b0, root, &r);
    assert_eq!(only(&ir), WalkStatus::NotRecognised(NotWalkReason::NotInLoop));
}

/// IMAGE_BVH8_INTERSECT_RAY in the translator's shape (IMAGE_BVH8, Memory.cpp:918-938): the node
/// is a header phi; the destination dwords 0, 1, 4, 5, 8, 9 keep their previous value for an
/// instance node (`Select(extract(16) != 0, previous, extract(i))`), and the origin and
/// direction registers take dwords 10-15 for an instance node.
struct Bvh8Loop {
    ir: IrProgram,
    blocks: [BlockId; 4],
    node: ValueId,
    dst0: ValueId,
    ray: [ValueId; 6],
    base: [ValueId; 2],
    x: ValueId,
}

fn bvh8_loop(node_from_result: bool, base_from_result: bool) -> Bvh8Loop {
    let (mut ir, [b0, b1, b2, b3]) = single_loop();
    let r = ray(&mut ir, b0);
    let root = c(&mut ir, b0, 0x25);
    let desc = [c(&mut ir, b0, 0xd0), c(&mut ir, b0, 0xd1), c(&mut ir, b0, 0xd2), c(&mut ir, b0, 0xd3)];
    let base0 = [c(&mut ir, b0, 0x1000), c(&mut ir, b0, 0)];
    let mask = c(&mut ir, b0, 0xff);
    let prev0 = c(&mut ir, b0, 0);
    let node = phi(&mut ir, b1);
    let dst0 = phi(&mut ir, b1);
    let ray_phis: Vec<ValueId> = (0..6).map(|_| phi(&mut ir, b1)).collect();
    let base = [phi(&mut ir, b1), phi(&mut ir, b1)];
    let exec = v(&mut ir, b2, IrType::Bool, IrOp::ConstBool(true));
    let x = v(
        &mut ir,
        b2,
        IrType::Bvh8Result,
        IrOp::Bvh8IntersectRay {
            descriptor: desc,
            base,
            extent: r.extent,
            mask,
            origin: [ray_phis[0], ray_phis[1], ray_phis[2]],
            dir: [ray_phis[3], ray_phis[4], ray_phis[5]],
            node,
            exec,
        },
    );
    let get = |ir: &mut IrProgram, i: u8| v(ir, b2, IrType::U32, IrOp::Bvh8Extract { result: x, index: i });
    let r16 = get(&mut ir, 16);
    let zero = c(&mut ir, b2, 0);
    let instance = v(&mut ir, b2, IrType::Bool, IrOp::CmpNe(r16, zero));
    let r0 = get(&mut ir, 0);
    let d0 = v(&mut ir, b2, IrType::U32, IrOp::Select { cond: instance, if_true: dst0, if_false: r0 });
    let mut ray_next = Vec::new();
    for (i, &p) in ray_phis.iter().enumerate() {
        let ri = get(&mut ir, 10 + i as u8);
        ray_next.push(v(&mut ir, b2, IrType::U32, IrOp::Select { cond: instance, if_true: ri, if_false: p }));
    }
    let node_next = if node_from_result { d0 } else { node };
    let base_next = if base_from_result {
        [get(&mut ir, 2), get(&mut ir, 3)]
    } else {
        base
    };
    let more = ne_null(&mut ir, b2, d0);
    term(&mut ir, b2, cond_br(more, b1, b3));
    set_phi(&mut ir, node, &[(b0, root), (b2, node_next)]);
    set_phi(&mut ir, dst0, &[(b0, prev0), (b2, d0)]);
    let first = [r.origin, r.dir].concat();
    for i in 0..6 {
        set_phi(&mut ir, ray_phis[i], &[(b0, first[i]), (b2, ray_next[i])]);
    }
    for i in 0..2 {
        set_phi(&mut ir, base[i], &[(b0, base0[i]), (b2, base_next[i])]);
    }
    let ray = [ray_phis[0], ray_phis[1], ray_phis[2], ray_phis[3], ray_phis[4], ray_phis[5]];
    Bvh8Loop { ir, blocks: [b0, b1, b2, b3], node, dst0, ray, base, x }
}

#[test]
fn bvh8_direct_walk() {
    let l = bvh8_loop(true, false);
    let rep = analyze_bvh_walks(&l.ir);
    assert_eq!(rep.sites.len(), 1, "one BVH8 intersect");
    assert!(rep.sites[0].is_bvh8);
    assert_eq!(rep.sites[0].value, l.x);
    let WalkStatus::Recognised(w) = &rep.sites[0].status else { panic!("BVH8 walk not recognised: {}", rep.sites[0]) };
    assert_eq!(w.header, l.blocks[1]);
    assert_eq!(w.node_phi, l.node);
    assert_eq!((w.recurrence, w.stack), (Recurrence::Direct, None));
    assert_eq!(w.ray.extent, InputClass::Invariant);
    assert_eq!((w.ray.origin, w.ray.dir), (InputClass::LoopCarried, InputClass::LoopCarried), "instance nodes rewrite the ray");
    assert_eq!(w.ray.inv_dir, w.ray.dir, "BVH8 derives the inverse direction from the direction");
    assert_eq!(w.hit_channels, 0x1fc01, "dwords 0, 10-15 and the instance flag 16");
    assert_eq!(w.hit_state_phis, 7, "dst0 and the six ray registers");
    assert!(!w.hit_escapes);
    let _ = (l.dst0, l.ray, l.base);
}

#[test]
fn bvh8_walk_through_the_base_pointer() {
    // The node operand is fixed; the walk moves through the 64-bit base (an instance's BLAS).
    let l = bvh8_loop(false, true);
    let WalkStatus::Recognised(w) = only(&l.ir) else { panic!("BVH8 base walk not recognised") };
    assert!(l.base.contains(&w.node_phi), "the base phi carries the walk");
    assert_eq!(w.recurrence, Recurrence::Direct);
    assert_eq!(w.hit_channels & 0b1100, 0b1100, "dwords 2 and 3");
}

#[test]
fn bvh8_invariant_node_and_base_is_not_a_walk() {
    let l = bvh8_loop(false, false);
    let rep = analyze_bvh_walks(&l.ir);
    assert!(rep.sites[0].is_bvh8);
    assert_eq!(rep.sites[0].status, WalkStatus::NotRecognised(NotWalkReason::NodeNotLoopCarried));
}

#[test]
fn bvh8_outside_a_loop() {
    let mut ir = IrProgram::new(Stage::Compute, 0, 32);
    let b0 = ir.add_block();
    let r = ray(&mut ir, b0);
    let k = c(&mut ir, b0, 0);
    let exec = v(&mut ir, b0, IrType::Bool, IrOp::ConstBool(true));
    v(
        &mut ir,
        b0,
        IrType::Bvh8Result,
        IrOp::Bvh8IntersectRay { descriptor: [k; 4], base: [k; 2], extent: r.extent, mask: k, origin: r.origin, dir: r.dir, node: k, exec },
    );
    let rep = analyze_bvh_walks(&ir);
    assert_eq!(rep.sites.len(), 1);
    assert!(rep.sites[0].is_bvh8);
    assert_eq!(rep.sites[0].status, WalkStatus::NotRecognised(NotWalkReason::NotInLoop));
}
