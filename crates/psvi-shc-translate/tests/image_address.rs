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
