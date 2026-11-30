// GPL-2.0-only. The interpreter executes IMAGE_BVH_INTERSECT_RAY (`IrOp::BvhIntersectRay`) as the
// reference does (spirvEmitterBvh.cpp:245-381): per lane, zero outside EXEC, the invalid result
// for an unfetchable node, else the box or triangle test on guest memory. Expected values are
// worked out by hand (see crates/psvi-shc-ir/tests/bvh_model_tests.rs for the steps). CPU only.

use psvi_shc_ir::{IrOp, IrProgram, IrType, Stage, Uniformity, ValueId};
use psvi_shc_sem::interp::{Env, Val, Wave};

const NONE: u32 = u32::MAX;

/// Guest address of the per-lane node pointers.
const NODES: u64 = 0x20_0000;

/// One intersect: T# base 0x10_0000, 0x100 nodes, sorted; node pointer of lane l at
/// `NODES + 4 l` (low 3 bits the kind), ray from z = -5 along +z (inverse (inf, inf, 1)),
/// origin x/y 0.25/0.5; EXEC = lane < 6.
fn program() -> (IrProgram, ValueId) {
    let mut ir = IrProgram::new(Stage::Compute, 0x5b4, 64);
    ir.compute.workgroup_size = [64, 1, 1];
    let bb = ir.add_block();
    let mut k = |x: u32| ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(x));
    let descriptor = [k(0x1000), k(0x8000_0000), k(0x100), k(8 << 28)];
    let zero = k(0);
    let extent = k(100f32.to_bits());
    let origin = [k(0.25f32.to_bits()), k(0.5f32.to_bits()), k((-5f32).to_bits())];
    let dir = [k(0), k(0), k(1f32.to_bits())];
    let inv = [k(f32::INFINITY.to_bits()), k(f32::INFINITY.to_bits()), k(1f32.to_bits())];
    let six = k(6);
    let two = k(2);
    let table = k(NODES as u32);
    let tid = ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::GetLocalInvocationId(0));
    let off = ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::Shl(tid, two));
    let addr = ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::IAdd(table, off));
    let node = ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::DeviceAddrLoad { addr_lo: addr, addr_hi: zero, byte_offset: 0, count: 1 });
    let exec = ir.emit(bb, IrType::Bool, Uniformity::Varying, IrOp::CmpLtU(tid, six));
    let r = ir.emit(
        bb,
        IrType::Vec4U32,
        Uniformity::Varying,
        IrOp::BvhIntersectRay {
            descriptor,
            node_ptr_lo: node,
            node_ptr_hi: zero,
            ray_extent: extent,
            ray_origin: origin,
            ray_dir: dir,
            ray_inv_dir: inv,
            exec,
        },
    );
    (ir, r)
}

fn full_box(bounds: [[f32; 6]; 4]) -> Vec<u32> {
    let mut w = vec![0u32; 32];
    for (i, b) in bounds.iter().enumerate() {
        w[i] = 0x100 + i as u32;
        for (k, x) in b.iter().enumerate() {
            w[4 + i * 6 + k] = x.to_bits();
        }
    }
    w
}

#[test]
fn interpreter_models_the_4wide_intersection() {
    let (ir, r) = program();
    // lanes 0-5: full box (index 2), half box (index 2), triangle (index 1), unmapped full box
    // (index 0x80), kind 6 (invalid), triangle kind 1 (index 1); lane 6 outside EXEC
    let nodes = [(2 << 3) | 5, (2 << 3) | 4, 1 << 3, (0x80 << 3) | 5, (2 << 3) | 6, (1 << 3) | 1, (2 << 3) | 5];
    let mut env = Env::new(vec![0; 16]);
    for l in 0..64u64 {
        env.mem.write_u32(NODES + 4 * l, nodes.get(l as usize).copied().unwrap_or(0));
    }
    let base = 0x10_0000u64;
    let boxes = full_box([
        [-1.0, -1.0, -1.0, 1.0, 1.0, 1.0],
        [-1.0, -1.0, 10.0, 1.0, 1.0, 12.0],
        [-1.0, -1.0, -10.0, 1.0, 1.0, -8.0],
        [-1.0, -1.0, 1.0, 1.0, 1.0, 2.0],
    ]);
    for (i, w) in boxes.iter().enumerate() {
        env.mem.write_u32(base + 2 * 64 + 4 * i as u64, *w);
    }
    // unit triangle (0,0,0), (1,0,0), (0,1,0) as kind 0; vertices 3, 4 unused; id base 0x40
    let tri = [0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 9.0, 9.0, 9.0, 9.0, 9.0, 9.0];
    for (i, x) in tri.iter().enumerate() {
        env.mem.write_u32(base + 64 + 4 * i as u64, x.to_bits());
    }
    env.mem.write_u32(base + 64 + 60, 0x40);
    let mut w = Wave::new(&ir, env);
    w.run().expect("run");
    let got: Vec<Val> = w.vals[&r][..7].to_vec();
    // lane 0 (:183-241): depths [4, 15, miss, 6] sorted -> children 0, 3, 1, none
    assert_eq!(got[0], Val::V(4, [0x100, 0x103, 0x101, NONE]));
    // lane 1: the f32 bit patterns read as halves are not boxes the ray hits, except where the
    // CPU model says so; compare with the model directly
    let half = psvi_shc_ir::bvh_model::boxes(
        &std::array::from_fn(|i| boxes[i]),
        true,
        0,
        true,
        100.0,
        [0.25, 0.5, -5.0],
        [f32::INFINITY, f32::INFINITY, 1.0],
    );
    assert_eq!(got[1], Val::V(4, half));
    // lane 2: the ray through (0.25, 0.5) hits the unit triangle at t = 4/1... numerator
    // -4 / denominator -1 (origin z = -5): relative z 5, edges -0.25, -0.25, -0.5
    assert_eq!(got[2], Val::V(4, [(-5.0f32).to_bits(), (-1.0f32).to_bits(), 0x40, 1]));
    // lane 3: node block on an unmapped page -> invalid (:326-330), reported as a fault
    assert_eq!(got[3], Val::V(4, [NONE; 4]));
    assert!(w.faults.iter().any(|f| f.contains("lane 3") && f.contains("BVH")), "{:?}", w.faults);
    // lane 4: kind 6 is invalid (:297, :307-313)
    assert_eq!(got[4], Val::V(4, [NONE; 4]));
    // lane 5: triangle kind 1 uses vertices 1, 3, 2 = (1,0,0), (9,9,9), (0,1,0): the ray misses
    // it or not, as the model says; id = flag + 1 when bary is off
    let r5 = match got[5] {
        Val::V(4, x) => x,
        ref v => panic!("{v:?}"),
    };
    assert_eq!(r5[2], 0x41);
    // lane 6: outside EXEC -> zero (:374-375)
    assert_eq!(got[6], Val::V(4, [0; 4]));
}
