// GPL-2.0-only. MIMG address operands (SHCBIND): which address VGPR becomes which operand of the
// IR image operation, against the reference's layout (Layout, spirvEmitterImage.cpp:68-85:
// offset, bias, compare, derivatives, coordinates, LOD, clamp; CoordU32/LodU32 :181-203). The
// address VGPRs are set with distinct literals, so each operand names the register it came from.
// CPU only.

use psvi_shc_decode::decode_program;
use psvi_shc_ir::{ComputeMeta, IrOp, IrProgram, Stage, ValueId};
use psvi_shc_translate::{TranslateConfig, translate_program};
use std::collections::HashMap;

const S_ENDPGM: u32 = 0xbf81_0000;

/// v_mov_b32 v`n`, literal
fn vmov(n: u32, lit: u32) -> [u32; 2] {
    [(0x3f << 25) | (n << 17) | (1 << 9) | 255, lit]
}

/// MIMG (no NSA): opcode, dim encoding, dmask, vaddr, vdata; T# at s[8:15], S# at s[4:7]
fn mimg(opcode: u32, dim: u32, dmask: u32, vaddr: u32, vdata: u32) -> [u32; 2] {
    [(0x3c << 26) | (opcode << 18) | (dmask << 8) | (dim << 3), (1 << 21) | (2 << 16) | (vdata << 8) | vaddr]
}

fn translate(code: &[u32]) -> IrProgram {
    let mut words = code.to_vec();
    words.push(S_ENDPGM);
    let prog = decode_program(&words).expect("decode");
    let cfg = TranslateConfig {
        stage: Stage::Compute,
        wave_size: 64,
        user_data_count: 16,
        compute: ComputeMeta { workgroup_size: [64, 1, 1], lds_size_dwords: 0, inputs: None },
        run_optimizations: false,
        ..TranslateConfig::default()
    };
    translate_program(&prog, &cfg).expect("translate")
}

/// The literal a value carries: through EXEC-masked register writes (Select(exec, new, old)).
fn literal(ir: &IrProgram, v: ValueId) -> Option<u32> {
    let defs: HashMap<ValueId, &IrOp> = ir.blocks.iter().flat_map(|b| b.insts.iter().map(|i| (i.id, &i.op))).collect();
    let mut v = v;
    for _ in 0..8 {
        match defs.get(&v)? {
            IrOp::ConstU32(x) => return Some(*x),
            IrOp::Select { if_true, .. } => v = *if_true,
            _ => return None,
        }
    }
    None
}

fn setup(base: u32, n: u32) -> Vec<u32> {
    (0..n).flat_map(|i| vmov(base + i, 0x100 * (i + 1))).collect()
}

fn find(ir: &IrProgram, f: impl Fn(&IrOp) -> bool) -> IrOp {
    ir.blocks.iter().flat_map(|b| b.insts.iter()).find(|i| f(&i.op)).map(|i| i.op.clone()).expect("image op")
}

#[test]
fn sample_c_lz_o_2d_layout() {
    // image_sample_c_lz_o: offset, compare, x, y (LOD zero)
    let mut code = setup(10, 4);
    code.extend(mimg(0x3f, 1, 1, 10, 4));
    let ir = translate(&code);
    let IrOp::ImageSample { coords, lod, bias, dref, offset, grad, .. } = find(&ir, |o| matches!(o, IrOp::ImageSample { .. })) else { unreachable!() };
    assert_eq!(offset.and_then(|v| literal(&ir, v)), Some(0x100));
    assert_eq!(dref.and_then(|v| literal(&ir, v)), Some(0x200));
    assert_eq!(coords.iter().map(|&c| literal(&ir, c)).collect::<Vec<_>>(), vec![Some(0x300), Some(0x400)]);
    assert_eq!(lod.and_then(|v| literal(&ir, v)), Some(0));
    assert!(bias.is_none() && grad.is_empty());
}

#[test]
fn sample_d_2d_array_layout() {
    // image_sample_d on a 2D array (dim encoding 5): dx.x dx.y dy.x dy.y, x y layer
    let mut code = setup(20, 7);
    code.extend(mimg(0x22, 5, 0xf, 20, 4));
    let ir = translate(&code);
    let IrOp::ImageSample { coords, lod, grad, offset, .. } = find(&ir, |o| matches!(o, IrOp::ImageSample { .. })) else { unreachable!() };
    assert_eq!(grad.iter().map(|&g| literal(&ir, g)).collect::<Vec<_>>(), (1..=4).map(|i| Some(0x100 * i)).collect::<Vec<_>>());
    assert_eq!(coords.iter().map(|&c| literal(&ir, c)).collect::<Vec<_>>(), (5..=7).map(|i| Some(0x100 * i)).collect::<Vec<_>>());
    assert!(lod.is_none() && offset.is_none());
}

#[test]
fn sample_b_l_3d_layout() {
    // image_sample_b on 3D (dim encoding 2): bias, x y z
    let mut code = setup(30, 4);
    code.extend(mimg(0x25, 2, 1, 30, 4));
    let ir = translate(&code);
    let IrOp::ImageSample { coords, bias, .. } = find(&ir, |o| matches!(o, IrOp::ImageSample { .. })) else { unreachable!() };
    assert_eq!(bias.and_then(|v| literal(&ir, v)), Some(0x100));
    assert_eq!(coords.len(), 3);
    assert_eq!(literal(&ir, coords[2]), Some(0x400));
    // image_sample_l on 2D: x y lod
    let mut code = setup(30, 3);
    code.extend(mimg(0x24, 1, 1, 30, 4));
    let ir = translate(&code);
    let IrOp::ImageSample { coords, lod, .. } = find(&ir, |o| matches!(o, IrOp::ImageSample { .. })) else { unreachable!() };
    assert_eq!(coords.len(), 2);
    assert_eq!(lod.and_then(|v| literal(&ir, v)), Some(0x300));
}

#[test]
fn load_mip_and_store_layout() {
    // image_load_mip (0x01) on a 2D array: x y layer mip
    let mut code = setup(40, 4);
    code.extend(mimg(0x01, 5, 0xf, 40, 4));
    let ir = translate(&code);
    let IrOp::ImageLoad { coords, lod, .. } = find(&ir, |o| matches!(o, IrOp::ImageLoad { .. })) else { unreachable!() };
    assert_eq!(coords.iter().map(|&c| literal(&ir, c)).collect::<Vec<_>>(), vec![Some(0x100), Some(0x200), Some(0x300)]);
    assert_eq!(lod.and_then(|v| literal(&ir, v)), Some(0x400));
    // image_store (0x08) on 3D: x y z, no mip
    let mut code = setup(40, 3);
    code.extend(mimg(0x08, 2, 0x1, 40, 4));
    let ir = translate(&code);
    let IrOp::ImageStore { coords, lod, .. } = find(&ir, |o| matches!(o, IrOp::ImageStore { .. })) else { unreachable!() };
    assert_eq!(coords.len(), 3);
    assert!(lod.is_none());
}

/// shc-image-d16: MIMG with the d16 bit packs texel data two 16-bit lanes per VGPR dword
/// (ResultVector, spirvEmitterImage.cpp:228-282; StoreTexel :606-679): reads emit PackImageD16
/// and whole-dword extracts instead of per-component writes, stores widen each lane through
/// UnpackImageD16. No "image D16 data not packed" gap.
#[test]
fn d16_image_data_packs_and_unpacks() {
    let d16mimg = |opcode: u32, dim: u32, dmask: u32, vaddr: u32, vdata: u32| {
        [(0x3c << 26) | (opcode << 18) | (dmask << 8) | (dim << 3), (1 << 31) | (1 << 21) | (2 << 16) | (vdata << 8) | vaddr]
    };
    // image_sample d16, dmask 0b0111 (3 components -> 2 packed dwords)
    let mut code = setup(10, 4);
    code.extend(d16mimg(0x20, 1, 0x7, 10, 4));
    let ir = translate(&code);
    assert!(!ir.gaps.iter().any(|g| g.contains("D16")), "no D16 gap: {:?}", ir.gaps);
    let pack = find(&ir, |op| matches!(op, IrOp::PackImageD16 { .. }));
    let IrOp::PackImageD16 { dmask, component_count, .. } = pack else { unreachable!() };
    assert_eq!(dmask, 0x7);
    assert_eq!(component_count, 3);
    // two packed dwords extracted from the pack result and written
    let pack_id = ir.blocks.iter().flat_map(|b| b.insts.iter()).find(|i| matches!(i.op, IrOp::PackImageD16 { .. })).map(|i| i.id).unwrap();
    let extracts = ir.blocks.iter().flat_map(|b| b.insts.iter()).filter(|i| matches!(i.op, IrOp::ExtractElement { composite, .. } if composite == pack_id)).count();
    assert_eq!(extracts, 2, "two packed output dwords");
    // a plain sample keeps the wide lane writes
    let mut code = setup(10, 4);
    code.extend(mimg(0x20, 1, 0x7, 10, 4));
    let ir = translate(&code);
    assert!(ir.blocks.iter().flat_map(|b| b.insts.iter()).all(|i| !matches!(i.op, IrOp::PackImageD16 { .. })));
    // image_store d16, dmask 0b1111 (4 components from 2 packed dwords): four lane widens,
    // the first two from the low and high halves of the first dword
    let mut code = setup(10, 4);
    code.extend(d16mimg(0x08, 1, 0xf, 10, 4));
    let ir = translate(&code);
    assert!(!ir.gaps.iter().any(|g| g.contains("D16")), "no D16 gap: {:?}", ir.gaps);
    let mut lanes: Vec<u8> = ir.blocks.iter().flat_map(|b| b.insts.iter()).filter_map(|i| {
        if let IrOp::UnpackImageD16 { lane, .. } = i.op { Some(lane) } else { None }
    }).collect();
    lanes.sort_unstable();
    assert_eq!(lanes, vec![0, 0, 1, 1], "two components per packed dword");
    let store = find(&ir, |op| matches!(op, IrOp::ImageStore { .. }));
    let IrOp::ImageStore { values, .. } = store else { unreachable!() };
    assert_eq!(values.len(), 4, "one widened value per texel component");
}

// IMAGE_BVH_INTERSECT_RAY (op 0xe6, 32-bit node pointer) and IMAGE_BVH64_INTERSECT_RAY (0xe7,
// 64-bit node pointer). Reference: the address has `image_address_components` dwords (11 / 12,
// ImageOps.cpp DecodeMimgAddressComponents), the node pointer takes `components - 10` of them
// (Memory.cpp:952-955), and the emitter reads extent, origin, direction and inverse direction
// after the node words (spirvEmitterBvh.cpp:358-373); a 1-word node is zero-extended (OpUConvert).
// NSA addresses: address i > 0 comes from the i-1th NSA byte (MakeImageAddress, Memory.cpp:277-299).

/// MIMG BVH intersect, R128, dmask 0xf, T# at s[8:11]: `opcode` is the 8-bit op (bit 7 -> OPM).
/// `nsa` lists the NSA address registers (address 1..), packed four per dword.
fn mimg_bvh(opcode: u32, vaddr: u32, vdata: u32, nsa: &[u32]) -> Vec<u32> {
    let nsa_dwords = nsa.len().div_ceil(4) as u32;
    let w0 = (0x3c << 26) | ((opcode & 0x7f) << 18) | (1 << 15) | (0xf << 8) | (nsa_dwords << 1) | (opcode >> 7);
    let w1 = (2 << 16) | (vdata << 8) | vaddr;
    let mut out = vec![w0, w1];
    for chunk in nsa.chunks(4) {
        out.push(chunk.iter().enumerate().fold(0u32, |w, (i, &r)| w | (r << (8 * i))));
    }
    out
}

/// (node_lo, node_hi, extent, origin, dir, inv_dir) literals of the program's BVH intersect.
#[allow(clippy::type_complexity)]
fn bvh_operands(ir: &IrProgram) -> (Option<u32>, Option<u32>, Option<u32>, Vec<Option<u32>>, Vec<Option<u32>>, Vec<Option<u32>>) {
    let IrOp::BvhIntersectRay { node_ptr_lo, node_ptr_hi, ray_extent, ray_origin, ray_dir, ray_inv_dir, .. } =
        find(ir, |op| matches!(op, IrOp::BvhIntersectRay { .. }))
    else {
        unreachable!()
    };
    let l = |v: ValueId| literal(ir, v);
    (
        l(node_ptr_lo),
        l(node_ptr_hi),
        l(ray_extent),
        ray_origin.iter().map(|&v| l(v)).collect(),
        ray_dir.iter().map(|&v| l(v)).collect(),
        ray_inv_dir.iter().map(|&v| l(v)).collect(),
    )
}

#[test]
fn bvh_intersect_32bit_node_layout() {
    // v10: node, v11: extent, v12-14 origin, v15-17 dir, v18-20 inv dir
    let mut code = setup(10, 11);
    code.extend(mimg_bvh(0xe6, 10, 40, &[]));
    let ir = translate(&code);
    let (lo, hi, extent, origin, dir, inv) = bvh_operands(&ir);
    assert_eq!(lo, Some(0x100));
    assert_eq!(hi, Some(0), "1-word node pointer is zero-extended");
    assert_eq!(extent, Some(0x200));
    assert_eq!(origin, vec![Some(0x300), Some(0x400), Some(0x500)]);
    assert_eq!(dir, vec![Some(0x600), Some(0x700), Some(0x800)]);
    assert_eq!(inv, vec![Some(0x900), Some(0xa00), Some(0xb00)]);
}

#[test]
fn bvh_intersect_64bit_node_layout() {
    // v10-11: node, v12: extent, v13-15 origin, v16-18 dir, v19-21 inv dir
    let mut code = setup(10, 12);
    code.extend(mimg_bvh(0xe7, 10, 40, &[]));
    let ir = translate(&code);
    let (lo, hi, extent, origin, dir, inv) = bvh_operands(&ir);
    assert_eq!((lo, hi), (Some(0x100), Some(0x200)));
    assert_eq!(extent, Some(0x300));
    assert_eq!(origin, vec![Some(0x400), Some(0x500), Some(0x600)]);
    assert_eq!(dir, vec![Some(0x700), Some(0x800), Some(0x900)]);
    assert_eq!(inv, vec![Some(0xa00), Some(0xb00), Some(0xc00)]);
}

#[test]
fn bvh_intersect_nsa_addresses() {
    // 32-bit node in v10, the other ten address dwords in scattered registers through NSA.
    let regs = [60u32, 50, 51, 52, 70, 71, 72, 80, 81, 82];
    let mut code = setup(10, 1);
    for (i, &r) in regs.iter().enumerate() {
        code.extend(vmov(r, 0x1000 * (i as u32 + 1)));
    }
    code.extend(mimg_bvh(0xe6, 10, 40, &regs));
    let ir = translate(&code);
    let (lo, hi, extent, origin, dir, inv) = bvh_operands(&ir);
    assert_eq!((lo, hi), (Some(0x100), Some(0)));
    assert_eq!(extent, Some(0x1000));
    assert_eq!(origin, vec![Some(0x2000), Some(0x3000), Some(0x4000)]);
    assert_eq!(dir, vec![Some(0x5000), Some(0x6000), Some(0x7000)]);
    assert_eq!(inv, vec![Some(0x8000), Some(0x9000), Some(0xa000)]);
}

// IMAGE_BVH8_INTERSECT_RAY (op 0xe5). Reference: the address has 11 dwords (64-bit base, extent,
// instance mask, origin, direction, node; MakeImageAddress Memory.cpp:277-299, with 10 NSA
// addresses for BVH8 :285-286, the decoder spreading the NSA origin/direction/node bytes over
// addresses 4-10, ImageOps.cpp:433-462) and the T# is passed whole (ConstructU32x4(src1, 4)).
// The 17-dword result is written to 10 destination dwords, dwords 0, 1, 4, 5, 8, 9 keeping
// their previous values for an instance node, and dwords 10-15 to the origin and direction
// registers when the node is an instance (IMAGE_BVH8, Memory.cpp:918-938).

/// s_mov_b32 s`n`, literal
fn smov(n: u32, lit: u32) -> [u32; 2] {
    [0xbe80_0300 | (n << 16) | 0xff, lit]
}

/// T# s[8:11] = 0xd0..0xd3.
fn bvh8_descriptor() -> Vec<u32> {
    (0..4).flat_map(|i| smov(8 + i, 0xd0 + i)).collect()
}

/// Destination v40..v49 = 0xe000 + i (the "previous" values the merge keeps).
fn bvh8_previous() -> Vec<u32> {
    (0..10).flat_map(|i| vmov(40 + i, 0xe000 + i)).collect()
}

/// NSA form: base lo v10; NSA bytes base hi v60, extent v61, mask v62, origin v70.., dir v80..,
/// node v90 (two NSA dwords, the last two bytes unused).
const BVH8_NSA: [u32; 8] = [60, 61, 62, 70, 80, 90, 0, 0];

fn bvh8_nsa_registers() -> Vec<u32> {
    let mut code = vmov(10, 0x100).to_vec();
    for (r, lit) in [
        (60, 0x1000),
        (61, 0x2000),
        (62, 0x3000),
        (70, 0x4000),
        (71, 0x5000),
        (72, 0x6000),
        (80, 0x7000),
        (81, 0x8000),
        (82, 0x9000),
        (90, 0xa000),
    ] {
        code.extend(vmov(r, lit));
    }
    code
}

fn bvh8_op(ir: &IrProgram) -> IrOp {
    find(ir, |op| matches!(op, IrOp::Bvh8IntersectRay { .. }))
}

/// A readable shape of a value: literals, BVH8 result dwords (`r<i>`) and the instance merge
/// (`inst?<a>:<b>` for `Select(extract(16) != 0, a, b)`).
fn shape(ir: &IrProgram, v: ValueId) -> String {
    let defs: HashMap<ValueId, &IrOp> = ir.blocks.iter().flat_map(|b| b.insts.iter().map(|i| (i.id, &i.op))).collect();
    let extract16 = |x: &ValueId| matches!(defs.get(x), Some(IrOp::Bvh8Extract { index: 16, .. }));
    let zero = |x: &ValueId| matches!(defs.get(x), Some(IrOp::ConstU32(0)));
    let is_instance = |c: ValueId| match defs.get(&c) {
        Some(IrOp::CmpNe(a, b)) => (extract16(a) && zero(b)) || (extract16(b) && zero(a)),
        _ => false,
    };
    match defs.get(&v) {
        Some(IrOp::ConstU32(x)) => format!("{x:#x}"),
        Some(IrOp::Bvh8Extract { index, .. }) => format!("r{index}"),
        Some(IrOp::Select { cond, if_true, if_false }) if is_instance(*cond) => {
            format!("inst?{}:{}", shape(ir, *if_true), shape(ir, *if_false))
        }
        other => format!("{other:?}"),
    }
}

/// Operand shapes of the `n`th 4-wide intersect (0xe6 observers read registers back): node,
/// extent, origin x/y/z, dir x/y/z, inverse dir x/y/z.
fn observed(ir: &IrProgram, n: usize) -> Vec<String> {
    let op = ir
        .blocks
        .iter()
        .flat_map(|b| b.insts.iter())
        .filter(|i| matches!(i.op, IrOp::BvhIntersectRay { .. }))
        .nth(n)
        .map(|i| i.op.clone())
        .expect("observer");
    let IrOp::BvhIntersectRay { node_ptr_lo, ray_extent, ray_origin, ray_dir, ray_inv_dir, .. } = op else {
        unreachable!()
    };
    let mut vs = vec![node_ptr_lo, ray_extent];
    vs.extend(ray_origin);
    vs.extend(ray_dir);
    vs.extend(ray_inv_dir);
    vs.into_iter().map(|v| shape(ir, v)).collect()
}

#[test]
fn bvh8_operand_layout() {
    // v10-11 base, v12 extent, v13 mask, v14-16 origin, v17-19 dir, v20 node
    let mut code = bvh8_descriptor();
    code.extend(setup(10, 11));
    code.extend(mimg_bvh(0xe5, 10, 40, &[]));
    let ir = translate(&code);
    assert!(
        !ir.blocks.iter().flat_map(|b| b.insts.iter()).any(|i| matches!(i.op, IrOp::BvhIntersectRay { .. })),
        "op 0xe5 is not the 4-wide intersect"
    );
    let IrOp::Bvh8IntersectRay { descriptor, base, extent, mask, origin, dir, node, .. } = bvh8_op(&ir) else {
        unreachable!()
    };
    let l = |v: ValueId| literal(&ir, v);
    assert_eq!(descriptor.map(l), [Some(0xd0), Some(0xd1), Some(0xd2), Some(0xd3)], "T# s[8:11]");
    assert_eq!(base.map(l), [Some(0x100), Some(0x200)]);
    assert_eq!(l(extent), Some(0x300));
    assert_eq!(l(mask), Some(0x400));
    assert_eq!(origin.map(l), [Some(0x500), Some(0x600), Some(0x700)]);
    assert_eq!(dir.map(l), [Some(0x800), Some(0x900), Some(0xa00)]);
    assert_eq!(l(node), Some(0xb00));
}

#[test]
fn bvh8_nsa_operand_layout() {
    let mut code = bvh8_descriptor();
    code.extend(bvh8_nsa_registers());
    code.extend(mimg_bvh(0xe5, 10, 40, &BVH8_NSA));
    let ir = translate(&code);
    let IrOp::Bvh8IntersectRay { base, extent, mask, origin, dir, node, .. } = bvh8_op(&ir) else { unreachable!() };
    let l = |v: ValueId| literal(&ir, v);
    assert_eq!(base.map(l), [Some(0x100), Some(0x1000)]);
    assert_eq!(l(extent), Some(0x2000));
    assert_eq!(l(mask), Some(0x3000));
    assert_eq!(origin.map(l), [Some(0x4000), Some(0x5000), Some(0x6000)]);
    assert_eq!(dir.map(l), [Some(0x7000), Some(0x8000), Some(0x9000)]);
    assert_eq!(l(node), Some(0xa000));
}

#[test]
fn bvh8_writes_ten_dwords_and_merges_instances() {
    let mut code = bvh8_descriptor();
    code.extend(setup(10, 11));
    code.extend(bvh8_previous());
    code.extend(mimg_bvh(0xe5, 10, 40, &[]));
    // observers: v40..v50 and v13..v23 read back through 4-wide intersects
    code.extend(mimg_bvh(0xe6, 40, 100, &[]));
    code.extend(mimg_bvh(0xe6, 13, 104, &[]));
    let ir = translate(&code);
    let mut extracts: Vec<u8> = ir
        .blocks
        .iter()
        .flat_map(|b| b.insts.iter())
        .filter_map(|i| if let IrOp::Bvh8Extract { index, .. } = i.op { Some(index) } else { None })
        .collect();
    extracts.sort_unstable();
    extracts.dedup();
    assert_eq!(extracts, (0..=16).collect::<Vec<u8>>(), "all 17 result dwords are read");
    let dst: Vec<String> = (0..10u32)
        .map(|i| if [0, 1, 4, 5, 8, 9].contains(&i) { format!("inst?{:#x}:r{i}", 0xe000 + i) } else { format!("r{i}") })
        .collect();
    let o = observed(&ir, 0);
    // node, extent, origin(3), dir(3), inv dir x, y = v40..v49; inv dir z = v50 (not written)
    assert_eq!(&o[..10], &dst[..], "v40..v49");
    assert_eq!(o[10], "0x0", "v50 is not a destination dword");
    // v13 mask; v14-16 origin, v17-19 dir take dwords 10-15 for an instance node
    let o = observed(&ir, 1);
    assert_eq!(o[0], "0x400", "mask register untouched");
    let ray: Vec<String> = (0..6u32).map(|i| format!("inst?r{}:{:#x}", 10 + i, 0x500 + 0x100 * i)).collect();
    assert_eq!(&o[1..7], &ray[..], "origin and direction registers");
    assert_eq!(o[7], "0xb00", "node register untouched");
}

#[test]
fn bvh8_nsa_writes_back_scattered_ray_registers() {
    let mut code = bvh8_descriptor();
    code.extend(bvh8_nsa_registers());
    code.extend(mimg_bvh(0xe5, 10, 40, &BVH8_NSA));
    code.extend(mimg_bvh(0xe6, 69, 100, &[]));
    code.extend(mimg_bvh(0xe6, 79, 104, &[]));
    let ir = translate(&code);
    // observer 0: v69 node, v70 extent, v71.. origin; observer 1 the same from v79
    let o = observed(&ir, 0);
    assert_eq!(o[1..4], ["inst?r10:0x4000", "inst?r11:0x5000", "inst?r12:0x6000"], "origin v70-72");
    let o = observed(&ir, 1);
    assert_eq!(o[1..4], ["inst?r13:0x7000", "inst?r14:0x8000", "inst?r15:0x9000"], "direction v80-82");
    assert_eq!(o[4], "0x0", "v83 untouched");
}

#[test]
fn bvh8_walk_loop_is_recognised() {
    use psvi_shc_ir::bvh_walk::{InputClass, Recurrence, WalkStatus, analyze_bvh_walks};
    // L: image_bvh8_intersect_ray v[40:49], v[10:20], s[8:11] ; v_mov_b32 v20, v40 ;
    //    v_cmp_ne_u32 vcc, -1, v40 ; s_cbranch_vccnz L
    let mut code = bvh8_descriptor();
    code.extend(setup(10, 11));
    code.extend(mimg_bvh(0xe5, 10, 40, &[]));
    code.push((0x3f << 25) | (20 << 17) | (1 << 9) | (256 + 40));
    code.push((0x3e << 25) | (0xc5 << 17) | (40 << 9) | 0xc1);
    code.push(0xbf87_0000 | 0xfffb);
    let ir = translate(&code);
    let rep = analyze_bvh_walks(&ir);
    assert_eq!(rep.sites.len(), 1);
    assert!(rep.sites[0].is_bvh8);
    let WalkStatus::Recognised(w) = &rep.sites[0].status else {
        panic!("not recognised: {}", rep.sites[0]);
    };
    assert_eq!(w.recurrence, Recurrence::Direct);
    assert_eq!(w.ray.origin, InputClass::LoopCarried, "instance nodes rewrite the origin");
    assert_eq!(w.hit_channels & 1, 1, "dword 0 feeds the node");
}

/// The 4-wide intersect carries the T# (ConstructU32x4(src1, 4), Memory.cpp:948-950; srsrc 2 is
/// s[8:11]) and the instruction's EXEC, the same EXEC value a BVH8 intersect next to it gets.
#[test]
fn bvh_intersect_descriptor_and_exec() {
    let mut code = bvh8_descriptor();
    code.extend(setup(10, 11));
    code.extend(mimg_bvh(0xe6, 10, 40, &[]));
    code.extend(bvh8_nsa_registers());
    code.extend(mimg_bvh(0xe5, 10, 50, &BVH8_NSA));
    let ir = translate(&code);
    let IrOp::BvhIntersectRay { descriptor, exec, .. } = find(&ir, |op| matches!(op, IrOp::BvhIntersectRay { .. })) else {
        unreachable!()
    };
    let l = |v: ValueId| literal(&ir, v);
    assert_eq!(descriptor.map(l), [Some(0xd0), Some(0xd1), Some(0xd2), Some(0xd3)], "T# s[8:11]");
    let IrOp::Bvh8IntersectRay { exec: exec8, .. } = bvh8_op(&ir) else { unreachable!() };
    assert_eq!(exec, exec8, "the instruction's EXEC (the same value, not a constant of its own)");
}
