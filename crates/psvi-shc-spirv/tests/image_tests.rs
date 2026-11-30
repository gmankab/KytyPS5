// GPL-2.0-only. Image and sampler declarations as the backend binds them (SHCBIND): one array per
// reference binding kind with the reference's image type, elements in resource order with mip
// counts, one sampler array; image operations of every kind on them pass spirv-val (when it is on
// PATH). CPU only: what the operations return on a GPU is not checked here.

use psvi_shc_decode::ImageDimension as D;
use psvi_shc_ir::spec::{ImageSpec, Specialization};
use psvi_shc_ir::{AccessFlags, AtomicOp, HostProfile, IrOp, IrProgram, IrType, ResourceSource, Stage, Uniformity};
use psvi_shc_spirv::images::{binding_kind, dim, numeric, plan};
use psvi_shc_spirv::{emit_spirv, native_binding, verify_spirv_structure};
use std::collections::HashMap;

struct Img {
    dim: D,
    spec_dim: u32,
    numeric: u32,
    access: AccessFlags,
    depth: bool,
    cube: bool,
    mip_dynamic: bool,
    mips: u32,
}

fn imgs() -> Vec<Img> {
    let rd = AccessFlags::READ;
    let wr = AccessFlags::WRITE;
    let at = AccessFlags { read: true, written: true, atomic: true };
    let i = |dim, spec_dim, numeric, access, depth, cube, mip_dynamic, mips| Img { dim, spec_dim, numeric, access, depth, cube, mip_dynamic, mips };
    vec![
        i(D::Dim2D, dim::D2, numeric::FLOAT, rd, false, false, false, 1),           // 0 sampled float 2D
        i(D::Dim2DArray, dim::D2_ARRAY, numeric::UINT, rd, false, false, false, 1), // 1 uint 2D array
        i(D::Dim2D, dim::D2, numeric::FLOAT, rd, true, false, false, 1),            // 2 depth compare
        i(D::Dim3D, dim::D3, numeric::FLOAT, wr, false, false, false, 1),           // 3 storage float 3D
        i(D::Dim2D, dim::D2, numeric::UINT, at, false, false, false, 1),            // 4 atomic uint 2D
        i(D::Dim1D, dim::D1, numeric::SINT, rd, false, false, false, 1),            // 5 sint 1D
        i(D::Dim2DArray, dim::D2_ARRAY, numeric::FLOAT, rd, false, true, false, 1), // 6 cube (2D array)
        i(D::Dim2DMsaa, dim::D2_MSAA, numeric::FLOAT, rd, false, false, false, 1),  // 7 MSAA fetch
        i(D::Dim2D, dim::D2, numeric::FLOAT, rd, false, false, true, 3),            // 8 float 2D, 3 mips
        i(D::Dim2D, dim::D2, numeric::UINT, wr, false, false, false, 1),            // 9 storage uint 2D
    ]
}

fn program(stage: Stage) -> IrProgram {
    let mut ir = IrProgram::new(stage, 0x51, 64);
    ir.compute.workgroup_size = [64, 1, 1];
    let bb = ir.add_block();
    let mut spec = Specialization::default();
    for (k, m) in imgs().iter().enumerate() {
        let src = ResourceSource::UserData { start_sgpr: 8 * k as u32, dwords: 8 };
        ir.resources.get_or_insert_image(src, m.access, m.dim, m.depth, m.cube, m.mip_dynamic, false);
        spec.images.push(ImageSpec { numeric_class: m.numeric, dimension: m.spec_dim, mip_count: m.mips, cube: m.cube, ..ImageSpec::default() });
    }
    let s0 = ir.resources.get_or_insert_sampler(ResourceSource::UserData { start_sgpr: 100, dwords: 4 }, false);
    let s1 = ir.resources.get_or_insert_sampler(ResourceSource::UserData { start_sgpr: 104, dwords: 4 }, true);
    ir.specialization = Some(spec);
    let c = |v: u32, ir: &mut IrProgram| ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(v));
    let x = c(0x3f00_0000, &mut ir);
    let y = c(0x3e80_0000, &mut ir);
    let z = c(2, &mut ir);
    let w = c(1, &mut ir);
    let coords = vec![x, y, z, w];
    let img = |k: u32| psvi_shc_ir::ImageId(k);
    let mut v4 = Vec::new();
    let mut e = |ir: &mut IrProgram, ty: IrType, op: IrOp| {
        let id = ir.emit(bb, ty, Uniformity::Varying, op);
        v4.push(id);
        id
    };
    e(&mut ir, IrType::Vec4F32, IrOp::ImageSample { image: img(0), sampler: s0, coords: coords.clone(), lod: None, bias: None, dref: None, offset: None, grad: vec![],
                clamp: None,});
    e(&mut ir, IrType::Vec4F32, IrOp::ImageSample { image: img(0), sampler: s0, coords: coords.clone(), lod: Some(w), bias: None, dref: None, offset: None, grad: vec![],
                clamp: None,});
    e(&mut ir, IrType::Vec4F32, IrOp::ImageSample { image: img(8), sampler: s0, coords: coords.clone(), lod: None, bias: Some(w), dref: None, offset: None, grad: vec![],
                clamp: None,});
    e(&mut ir, IrType::Vec4F32, IrOp::ImageLoad { image: img(1), coords: coords.clone(), lod: Some(z) });
    e(&mut ir, IrType::Vec4F32, IrOp::ImageSample { image: img(2), sampler: s1, coords: coords.clone(), lod: None, bias: None, dref: Some(y), offset: None, grad: vec![],
                clamp: None,});
    e(&mut ir, IrType::Vec4F32, IrOp::ImageGather4 { image: img(2), sampler: s1, coords: coords.clone(), component: 0, dref: Some(y), offset: None, lod: None,
                horizontal: false,});
    e(&mut ir, IrType::Vec4F32, IrOp::ImageGather4 { image: img(1), sampler: s0, coords: coords.clone(), component: 2, dref: None, offset: None, lod: None,
                horizontal: false,});
    e(&mut ir, IrType::Void, IrOp::ImageStore { image: img(3), coords: coords.clone(), lod: None, values: vec![x, y] });
    e(&mut ir, IrType::Vec4F32, IrOp::ImageLoad { image: img(3), coords: coords.clone(), lod: None });
    e(&mut ir, IrType::U32, IrOp::ImageAtomic { image: img(4), coords: coords.clone(), op: AtomicOp::Add, value: w, compare: None });
    e(&mut ir, IrType::U32, IrOp::ImageAtomic { image: img(4), coords: coords.clone(), op: AtomicOp::CmpSwap, value: w, compare: Some(z) });
    e(&mut ir, IrType::Vec4F32, IrOp::ImageLoad { image: img(5), coords: coords.clone(), lod: None });
    e(&mut ir, IrType::Vec4F32, IrOp::ImageSample { image: img(5), sampler: s0, coords: coords.clone(), lod: Some(w), bias: None, dref: None, offset: None, grad: vec![],
                clamp: None,});
    e(&mut ir, IrType::Vec4F32, IrOp::ImageSample { image: img(6), sampler: s0, coords: coords.clone(), lod: None, bias: None, dref: None, offset: None, grad: vec![],
                clamp: None,});
    e(&mut ir, IrType::Vec4F32, IrOp::ImageLoad { image: img(7), coords: coords.clone(), lod: None });
    e(&mut ir, IrType::Void, IrOp::ImageStore { image: img(9), coords: coords.clone(), lod: None, values: vec![x, y, z, w] });
    for k in [0, 1, 3, 4, 5, 6, 7, 9] {
        e(&mut ir, IrType::Vec4U32, IrOp::ImageQuerySize { image: img(k), lod: w });
    }
    e(&mut ir, IrType::Vec2U32, IrOp::ImageQueryLod { image: img(6), sampler: s0, coords: coords.clone() });
    // keep every result live: export them (pixel) / they are side-effect free otherwise
    ir
}

fn spirv_val(words: &[u32], tag: &str) {
    let Ok(out) = std::process::Command::new("spirv-val").arg("--version").output() else { return };
    if !out.status.success() {
        return;
    }
    let dir = std::env::temp_dir().join(format!("psvi-shc-image-test-{}-{tag}", std::process::id()));
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    std::fs::write(&dir, bytes).unwrap();
    let r = std::process::Command::new("spirv-val").args(["--target-env", "vulkan1.3"]).arg(&dir).output().unwrap();
    let _ = std::fs::remove_file(&dir);
    assert!(r.status.success(), "spirv-val ({tag}): {}", String::from_utf8_lossy(&r.stderr));
}

/// (binding, array length, image type operands [sampled type kind, dim, depth, arrayed, ms, sampled, format])
fn declarations(w: &[u32]) -> HashMap<u32, (u32, Vec<u32>)> {
    let mut types: HashMap<u32, Vec<u32>> = HashMap::new();
    let mut consts: HashMap<u32, u32> = HashMap::new();
    let mut binding: HashMap<u32, u32> = HashMap::new();
    let mut vars: Vec<(u32, u32)> = Vec::new();
    let mut i = 5;
    while i < w.len() {
        let n = (w[i] >> 16) as usize;
        let (op, a) = (w[i] & 0xffff, &w[i + 1..i + n]);
        match op {
            21 | 22 | 25 | 26 | 28 | 32 => {
                types.insert(a[0], std::iter::once(op).chain(a[1..].iter().copied()).collect());
            }
            43 => {
                consts.insert(a[1], a[2]);
            }
            71 if a[1] == 33 => {
                binding.insert(a[0], a[2]);
            }
            59 if a[2] == 0 => vars.push((a[1], a[0])),
            _ => {}
        }
        i += n;
    }
    let mut out = HashMap::new();
    for (var, ptr) in vars {
        let arr = &types[&types[&ptr][2]];
        assert_eq!(arr[0], 28, "every image/sampler declaration is an array");
        let elem = &types[&arr[1]];
        let len = consts[&arr[2]];
        let sig = if elem[0] == 25 {
            let scalar = &types[&elem[1]];
            let kind = if scalar[0] == 22 { 0 } else if scalar[2] == 1 { 2 } else { 1 };
            std::iter::once(kind).chain(elem[2..].iter().copied()).collect()
        } else {
            vec![u32::MAX]
        };
        out.insert(binding[&var], (len, sig));
    }
    out
}

#[test]
fn reference_binding_kinds() {
    // DescriptorBindingForImage, ShaderIR.h:592-660
    assert_eq!(binding_kind(numeric::FLOAT, false, false, false, false, dim::D2), Some(3));
    assert_eq!(binding_kind(numeric::FLOAT, false, false, false, false, dim::D3), Some(7));
    assert_eq!(binding_kind(numeric::UINT, false, false, false, false, dim::D2_ARRAY), Some(11));
    assert_eq!(binding_kind(numeric::SINT, false, false, false, false, dim::D1), Some(15));
    assert_eq!(binding_kind(numeric::FLOAT, true, false, false, false, dim::D2), Some(24));
    assert_eq!(binding_kind(numeric::FLOAT, false, true, false, false, dim::D3), Some(33));
    assert_eq!(binding_kind(numeric::UINT, false, true, false, false, dim::D2), Some(37));
    assert_eq!(binding_kind(numeric::UINT, false, true, true, false, dim::D2), Some(43));
    assert_eq!(binding_kind(numeric::FLOAT, false, true, false, false, dim::D2_MSAA), Some(34));
    assert_eq!(binding_kind(numeric::FLOAT, false, false, false, false, dim::D2_MSAA), Some(5));
    assert_eq!(binding_kind(numeric::FLOAT, false, false, false, false, dim::D2_MSAA_ARRAY), Some(6));
    // refused
    assert_eq!(binding_kind(numeric::SINT, false, true, false, false, dim::D2), None);
    assert_eq!(binding_kind(numeric::FLOAT, false, true, true, false, dim::D2), None);
    assert_eq!(binding_kind(numeric::UINT, true, false, false, false, dim::D2), None);
    assert_eq!(binding_kind(numeric::FLOAT, false, true, false, false, dim::D2_MSAA_ARRAY), None);
}

#[test]
fn images_are_per_kind_arrays_with_reference_types() {
    for stage in [Stage::Compute, Stage::Pixel] {
        let ir = program(stage);
        let (slots, counts) = plan(&ir);
        // float 2D: image 0 at element 0, image 8 (3 mips, dynamic) at elements 1..4
        assert_eq!(counts[&3], 4);
        assert_eq!(slots[0].as_ref().unwrap().index, 0);
        assert_eq!(slots[8].as_ref().unwrap().index, 1);
        let m = emit_spirv(&ir, &HostProfile::default()).unwrap();
        verify_spirv_structure(&m.spirv).unwrap();
        spirv_val(&m.spirv, if stage == Stage::Pixel { "pixel" } else { "compute" });
        let d = declarations(&m.spirv);
        let b = |k| native_binding(stage, k);
        // [class 0 f / 1 u / 2 s, Dim, Depth, Arrayed, MS, Sampled, Format]
        assert_eq!(d[&b(3)], (4, vec![0, 1, 0, 0, 0, 1, 0]));
        assert_eq!(d[&b(11)], (1, vec![1, 1, 0, 1, 0, 1, 0]));
        assert_eq!(d[&b(24)], (1, vec![0, 1, 1, 0, 0, 1, 0]));
        assert_eq!(d[&b(33)], (1, vec![0, 2, 0, 0, 0, 2, 0]));
        assert_eq!(d[&b(43)], (1, vec![1, 1, 0, 0, 0, 2, 33]));
        assert_eq!(d[&b(15)], (1, vec![2, 1, 0, 0, 0, 1, 0]));
        assert_eq!(d[&b(4)], (1, vec![0, 1, 0, 1, 0, 1, 0]));
        assert_eq!(d[&b(5)], (1, vec![0, 1, 0, 0, 1, 1, 0]));
        assert_eq!(d[&b(37)], (1, vec![1, 1, 0, 0, 0, 2, 0]));
        assert_eq!(d[&b(51)], (2, vec![u32::MAX]));
        assert_eq!(d.len(), 10);
        assert_eq!(m.descriptor_counts[3], 4);
        assert_eq!(m.descriptor_counts[51], 2);
    }
}

/// shc-float-image-atomic: IMAGE_ATOMIC_FMIN/FMAX lower to an OpAtomicCompareExchange loop over
/// the image texel pointer with the reference's float ordering (EmitFloatAtomicReplacement,
/// spirvEmitterMemoryHelpers.cpp:866-887; AtomicUpdate spirvEmitterInternal.h:736-776), not to
/// the integer UMin/UMax ops.
#[test]
fn float_image_atomic_min_max() {
    let mut ir = IrProgram::new(Stage::Compute, 0x53, 64);
    ir.compute.workgroup_size = [64, 1, 1];
    let bb = ir.add_block();
    // atomic images bind the raw R32 UInt view whatever the numeric class
    // (ResourceMaterialization.cpp: "Atomics bind a raw R32/R64 UInt view")
    let img = ir.resources.get_or_insert_image(
        ResourceSource::UserData { start_sgpr: 0, dwords: 8 },
        AccessFlags::ATOMIC,
        D::Dim2D,
        false,
        false,
        false,
        false,
    );
    let mut spec = Specialization::default();
    spec.images.push(ImageSpec { numeric_class: numeric::UINT, dimension: dim::D2, mip_count: 1, ..ImageSpec::default() });
    ir.specialization = Some(spec);
    let c = |v: u32, ir: &mut IrProgram| ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(v));
    let coords = vec![c(0, &mut ir), c(0, &mut ir), c(0, &mut ir), c(0, &mut ir)];
    let src = c(0x3f80_0000, &mut ir); // 1.0f
    for op in [AtomicOp::FMin, AtomicOp::FMax] {
        ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::ImageAtomic { image: img, coords: coords.clone(), op, value: src, compare: None });
    }
    let m = emit_spirv(&ir, &HostProfile::default()).unwrap();
    verify_spirv_structure(&m.spirv).unwrap();
    spirv_val(&m.spirv, "float-atomic");
    // the translate gap "float image atomic min/max (integer used)" is gone; the generic
    // "image operation: atomic" note every image atomic carries remains
    assert!(!m.gaps.iter().any(|g| g.contains("float image atomic")), "{:?}", m.gaps);
    // one compare-exchange loop per atomic; no integer min/max atomic op
    let mut ops = Vec::new();
    let mut i = 5;
    while i < m.spirv.len() {
        let n = (m.spirv[i] >> 16) as usize;
        if n == 0 || i + n > m.spirv.len() {
            break;
        }
        ops.push(m.spirv[i] & 0xffff);
        i += n;
    }
    assert_eq!(ops.iter().filter(|&&op| op == 230).count(), 2, "one OpAtomicCompareExchange per float atomic");
    // OpAtomicU/SMin/Max are 236-239: float atomics must not lower to them
    assert!(!ops.iter().any(|&op| (236..=239).contains(&op)), "no integer atomic min/max: {ops:?}");
}

#[test]
fn heap_images_get_no_set0_declaration() {
    let mut ir = program(Stage::Compute);
    if let Some(s) = ir.specialization.as_mut() {
        s.images[5].heap = true;
    }
    let m = emit_spirv(&ir, &HostProfile::default()).unwrap();
    spirv_val(&m.spirv, "heap");
    assert!(!declarations(&m.spirv).contains_key(&native_binding(Stage::Compute, 15)));
    assert!(m.gaps.iter().any(|g| g.contains("heap")));
}

/// A pixel shader that reads a smooth per-vertex input (BaryCoordKHR weights, a float vec3) and
/// builds float vec3 image coordinates declares the float vec3 type once: SPIR-V forbids
/// duplicate non-aggregate type declarations (spirv-val: "Duplicate non-aggregate type
/// declarations are not allowed. Opcode: TypeVector").
#[test]
fn barycentric_input_and_vec3_coords_share_one_vector_type() {
    use psvi_shc_ir::pixel::PixelInputInfo;
    let mut ir = program(Stage::Pixel);
    // input 0 smooth and input 1 flat at location 5: both per-vertex (as in
    // per_vertex_pixel_inputs_interpolate_from_barycoords)
    let mut b = vec![0u8; 232];
    b[0..4].copy_from_slice(&5u32.to_le_bytes());
    b[4..8].copy_from_slice(&(5u32 | 0x400).to_le_bytes());
    b[128..132].copy_from_slice(&2u32.to_le_bytes());
    b[168..172].copy_from_slice(&0xfu32.to_le_bytes());
    b[172] = 0xe4;
    ir.pixel = Some(PixelInputInfo::parse(&b).unwrap());
    let bb = psvi_shc_ir::BlockId(0);
    ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::LoadInputAttr { location: 0, component: 1 });
    let m = emit_spirv(&ir, &HostProfile::default()).unwrap();
    verify_spirv_structure(&m.spirv).unwrap();
    spirv_val(&m.spirv, "pixel-bary-vec3");
    // every OpTypeVector (23) declares a distinct (component type, count)
    let w = &m.spirv;
    let mut seen: HashMap<(u32, u32), u32> = HashMap::new();
    let mut i = 5;
    while i < w.len() {
        let n = (w[i] >> 16) as usize;
        if w[i] & 0xffff == 23 {
            let prev = seen.insert((w[i + 2], w[i + 3]), w[i + 1]);
            assert!(prev.is_none(), "vector type ({}, {}) declared twice: %{} and %{}", w[i + 2], w[i + 3], prev.unwrap(), w[i + 1]);
        }
        i += n.max(1);
    }
}
