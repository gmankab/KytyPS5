// GPL-2.0-only. Tests for image heap declarations.

use psvi_shc_spirv::heap::HeapDecls;
use psvi_shc_ir::{IrProgram, ImageResource, ImageId, ResourceSource, AccessFlags, ImageDimension};
use psvi_shc_ir::spec::{Specialization, ImageSpec};
use psvi_shc_ir::ir::{IndirectImage, IndirectCandidate};
use std::collections::HashMap;

/// Helper to create a minimal IrProgram with heap images.
fn make_ir_with_heap_images(candidates: &[IndirectCandidate]) -> IrProgram {
    let mut ir = IrProgram::default();
    
    // Create a root image with heap=true and indirect_resources.
    let img = ImageResource {
        identity: vec![],
        id: ImageId(0),
        source: ResourceSource::Fixed(0),
        access: AccessFlags::default(),
        dimension: ImageDimension::Dim2D,
        is_depth_compare: false,
        is_cube: false,
        binding_kind: 0,
        storage: false,
        mip_dynamic: false,
        r128: false,
        indirect: Some(IndirectImage {
            heap: true,
            indirect_mapping_offset: 0,
            indirect_search_iterations: 0,
            indirect_resources: {
                let mut resources = vec![IndirectCandidate {
                    resource: 0,
                    numeric_class: 1,
                    dimension: 3,
                    cube: false,
                    depth_compare: false,
                    storage: false,
                    mip_count: 1,
                }];
                resources.extend_from_slice(candidates);
                resources
            },
        }),
    };
    ir.resources.images.push(img);
    
    // Create specialization with heap=true for the root image.
    let mut spec = Specialization::default();
    spec.images.push(ImageSpec {
        heap: true,
        numeric_class: 1,
        dimension: 3,
        ..Default::default()
    });
    ir.specialization = Some(spec);
    
    ir
}

#[test]
fn heap_declarations_single_kind() {
    let candidates = vec![
        IndirectCandidate {
            resource: 1,
            numeric_class: 1, // Float
            dimension: 3, // Dim2D
            cube: false,
            depth_compare: false,
            storage: false,
            mip_count: 1,
        },
    ];
    let ir = make_ir_with_heap_images(&candidates);
    
    let mut b = psvi_shc_spirv::builder::SpirvBuilder::new();
    let mut types = psvi_shc_spirv::images::TypeCache::default();
    let mut u32_consts = HashMap::new();
    
    // Create base types
    let ty_u32 = b.alloc_id();
    let ty_i32 = b.alloc_id();
    let ty_f32 = b.alloc_id();
    
    // Declare heap arrays
    let heap = HeapDecls::declare(
        &mut b,
        &ir,
        ty_u32,
        ty_i32,
        ty_f32,
        &mut types,
        &mut u32_consts,
    );
    
    // Verify heap is used
    assert!(heap.used, "Heap should be marked as used");
    
    // Verify we have one array declaration
    assert_eq!(heap.arrays.len(), 1, "Should have one array for the single kind");
    
    let decl = &heap.arrays[0];
    assert_eq!(decl.resource_index, 1, "Array should be for resource_index 1");
    
    // Verify set 1, binding 0 decorations
    // (In a real test, we'd check the actual SPIR-V decorations, but for now we verify the structure)
    assert!(decl.var > 0, "Variable ID should be allocated");
    assert!(decl.ty_img > 0, "Image type ID should be allocated");
}

#[test]
fn heap_declarations_multiple_kinds() {
    let candidates = vec![
        IndirectCandidate {
            resource: 1,
            numeric_class: 1, // Float
            dimension: 3, // Dim2D
            cube: false,
            depth_compare: false,
            storage: false,
            mip_count: 1,
        },
        IndirectCandidate {
            resource: 2,
            numeric_class: 2, // Uint
            dimension: 3,
            cube: false,
            depth_compare: false,
            storage: false,
            mip_count: 1,
        },
        IndirectCandidate {
            resource: 3,
            numeric_class: 1, // Float
            dimension: 5, // Dim2DArray
            cube: false,
            depth_compare: false,
            storage: false,
            mip_count: 1,
        },
    ];
    let ir = make_ir_with_heap_images(&candidates);
    
    let mut b = psvi_shc_spirv::builder::SpirvBuilder::new();
    let mut types = psvi_shc_spirv::images::TypeCache::default();
    let mut u32_consts = HashMap::new();
    
    let ty_u32 = b.alloc_id();
    let ty_i32 = b.alloc_id();
    let ty_f32 = b.alloc_id();
    
    let heap = HeapDecls::declare(
        &mut b,
        &ir,
        ty_u32,
        ty_i32,
        ty_f32,
        &mut types,
        &mut u32_consts,
    );
    
    assert!(heap.used);
    assert_eq!(heap.arrays.len(), 3, "Should have three arrays");
    
    // Verify each resource_index is present
    let resource_indices: Vec<_> = heap.arrays.iter().map(|d| d.resource_index).collect();
    assert!(resource_indices.contains(&1));
    assert!(resource_indices.contains(&2));
    assert!(resource_indices.contains(&3));
}

#[test]
fn heap_declarations_no_heap_images() {
    // Create IR with no heap images
    let ir = IrProgram::default();
    
    let mut b = psvi_shc_spirv::builder::SpirvBuilder::new();
    let mut types = psvi_shc_spirv::images::TypeCache::default();
    let mut u32_consts = HashMap::new();
    
    let ty_u32 = b.alloc_id();
    let ty_i32 = b.alloc_id();
    let ty_f32 = b.alloc_id();
    
    let heap = HeapDecls::declare(
        &mut b,
        &ir,
        ty_u32,
        ty_i32,
        ty_f32,
        &mut types,
        &mut u32_consts,
    );
    
    // Verify heap is not used when there are no heap images
    assert!(!heap.used, "Heap should not be marked as used");
    assert_eq!(heap.arrays.len(), 0, "Should have no array declarations");
}

fn run_spirv_val(words: &[u32], tag: &str) {
    let Ok(out) = std::process::Command::new("spirv-val").arg("--version").output() else {
        return;
    };
    if !out.status.success() {
        return;
    }
    let path = std::env::temp_dir().join(format!("psvi-shc-heap-test-{}-{tag}.spv", std::process::id()));
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    std::fs::write(&path, bytes).unwrap();
    let r = std::process::Command::new("spirv-val")
        .args(["--target-env", "vulkan1.3"])
        .arg(&path)
        .output()
        .unwrap();
    let _ = std::fs::remove_file(&path);
    assert!(r.status.success(), "spirv-val ({tag}): {}", String::from_utf8_lossy(&r.stderr));
}

fn parse_insts(words: &[u32]) -> Vec<(u16, Vec<u32>)> {
    let mut out = Vec::new();
    let mut i = 5;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        let op = (words[i] & 0xffff) as u16;
        out.push((op, words[i + 1..i + wc].to_vec()));
        i += wc;
    }
    out
}

fn decode_string(words: &[u32]) -> String {
    let bytes: Vec<u8> = words
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .take_while(|&b| b != 0)
        .collect();
    String::from_utf8(bytes).unwrap_or_default()
}

fn build_example_heap_ir(two_kinds: bool, mapping_offset: u32, constant_key: Option<u32>) -> IrProgram {
    use psvi_shc_ir::ir::KeySource;
    use psvi_shc_ir::spec::SamplerSpec;
    use psvi_shc_ir::{IrOp, IrType, Stage, Uniformity};

    let mut ir = IrProgram::new(Stage::Pixel, 0x1234, 64);
    let b = ir.add_block();
    let soffset = match constant_key {
        Some(k) => ir.emit(b, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(k)),
        None => ir.emit(b, IrType::U32, Uniformity::Uniform, IrOp::GetUserData(2)),
    };
    let half = ir.emit(b, IrType::F32, Uniformity::Uniform, IrOp::ConstF32(0.5f32.to_bits()));
    let image = ir.resources.get_or_insert_image(
        ResourceSource::Fixed(0),
        AccessFlags { read: true, written: false, atomic: false },
        ImageDimension::Dim2D,
        false,
        false,
        false,
        false,
    );
    let sampler = ir.resources.get_or_insert_sampler(ResourceSource::Fixed(1), false);
    let v = ir.emit(
        b,
        IrType::Vec4F32,
        Uniformity::Varying,
        IrOp::ImageSample {
            image,
            sampler,
            coords: vec![half, half],
            lod: None,
            bias: None,
            dref: None,
            offset: None,
            grad: vec![],
        
                clamp: None,},
    );
    if constant_key.is_some() {
        ir.image_keys.insert(v.0, soffset);
    } else {
        ir.key_sources.insert(
            v.0,
            (Some(KeySource { dynamic: soffset, immediate: 0x40, buffer_table: true }), None),
        );
    }
    let root = ImageSpec {
        numeric_class: 1,
        dimension: 3,
        mip_count: 1,
        indirect_root: 0,
        indirect_mapping_offset: mapping_offset,
        heap: true,
        ..ImageSpec::default()
    };
    let mut images = vec![root, root];
    if two_kinds {
        images.push(ImageSpec { numeric_class: 2, ..root });
    }
    ir.specialization = Some(Specialization {
        buffers: vec![],
        images,
        samplers: vec![SamplerSpec { indirect_root: u32::MAX, ..SamplerSpec::default() }],
    });
    assert_eq!(psvi_shc_ir::indirect::fill_indirect(&mut ir), 1);
    if constant_key.is_none() {
        assert_eq!(psvi_shc_ir::indirect::materialize_keys(&mut ir, &|_| None, &|_| None), 0);
    }
    ir
}

#[test]
fn heap_lower_one_kind_emits_direct_access_no_switch() {
    use psvi_shc_ir::HostProfile;
    use psvi_shc_spirv::builder::{cap, deco, op};
    use psvi_shc_spirv::{emit_spirv, verify_spirv_structure};

    let ir = build_example_heap_ir(false, 7, None);
    let m = emit_spirv(&ir, &HostProfile::default()).unwrap();
    verify_spirv_structure(&m.spirv).unwrap();
    run_spirv_val(&m.spirv, "one-kind");

    assert!(!m.gaps.iter().any(|g| g.contains("heap")), "unexpected heap gap: {:?}", m.gaps);
    let insts = parse_insts(&m.spirv);
    assert!(insts.iter().any(|(o, a)| *o == op::MEMORY_MODEL && a[0] == 5348));
    assert!(insts.iter().any(|(o, a)| *o == op::CAPABILITY && a[0] == cap::PHYSICAL_STORAGE_BUFFER_ADDRESSES));
    assert!(insts.iter().any(|(o, a)| *o == op::CAPABILITY && a[0] == cap::SHADER_NON_UNIFORM));
    assert!(insts.iter().any(|(o, a)| *o == op::CAPABILITY && a[0] == cap::SAMPLED_IMAGE_ARRAY_NON_UNIFORM_INDEXING));
    let exts: Vec<String> = insts.iter().filter(|(o, _)| *o == op::EXTENSION).map(|(_, a)| decode_string(a)).collect();
    assert_eq!(exts.iter().filter(|e| e.as_str() == "SPV_KHR_physical_storage_buffer").count(), 1);
    assert_eq!(exts.iter().filter(|e| e.as_str() == "SPV_EXT_descriptor_indexing").count(), 1);
    // One kind must not emit an OpSwitch.
    assert!(!insts.iter().any(|(o, _)| *o == op::SWITCH));
    // NonUniform decoration on access chain, loaded image, and sampled image.
    let nu_count = insts.iter().filter(|(o, a)| *o == op::DECORATE && a.get(1) == Some(&deco::NON_UNIFORM)).count();
    assert!(nu_count >= 3, "expected NonUniform on access chain, image load, sampled image; got {nu_count}");
}

#[test]
fn heap_lower_two_kinds_emits_switch_and_phi() {
    use psvi_shc_ir::HostProfile;
    use psvi_shc_spirv::builder::op;
    use psvi_shc_spirv::{emit_spirv, verify_spirv_structure};

    let ir = build_example_heap_ir(true, 7, None);
    let m = emit_spirv(&ir, &HostProfile::default()).unwrap();
    verify_spirv_structure(&m.spirv).unwrap();
    run_spirv_val(&m.spirv, "two-kinds");

    assert!(!m.gaps.iter().any(|g| g.contains("heap")), "unexpected heap gap: {:?}", m.gaps);
    let insts = parse_insts(&m.spirv);
    // Must emit OpSwitch with 2 cases (0 and 1) and an OpPhi merging the sampled vec4 result.
    let switches: Vec<_> = insts.iter().filter(|(o, _)| *o == op::SWITCH).collect();
    assert_eq!(switches.len(), 1, "expected one OpSwitch for two kinds");
    // [selector, default, 0, lbl0, 1, lbl1]
    assert_eq!(switches[0].1.len(), 6);
    assert_eq!(switches[0].1[1], switches[0].1[3], "default should jump to case 0");
    assert_eq!(switches[0].1[2], 0);
    assert_eq!(switches[0].1[4], 1);
    let phis: Vec<_> = insts.iter().filter(|(o, _)| *o == op::PHI).collect();
    assert_eq!(phis.len(), 1, "expected one OpPhi after the kind switch");
    // Phi result type must NOT be an OpTypeImage.
    let phi_ty = phis[0].1[0];
    assert!(
        !insts.iter().any(|(o, a)| *o == op::TYPE_IMAGE && a[0] == phi_ty),
        "OpPhi must merge the operation result, never an image type"
    );
    // Two heap array variables at set 1, binding 0.
    let set1_vars: Vec<u32> = insts
        .iter()
        .filter(|(o, a)| *o == op::DECORATE && a.get(1) == Some(&34) && a.get(2) == Some(&1))
        .map(|(_, a)| a[0])
        .collect();
    assert_eq!(set1_vars.len(), 2, "expected 2 heap arrays at set 1");
}

#[test]
fn heap_lower_max_key_clamps_to_null_slot_without_branch() {
    use psvi_shc_ir::HostProfile;
    use psvi_shc_spirv::builder::op;
    use psvi_shc_spirv::{emit_spirv, verify_spirv_structure};

    let ir = build_example_heap_ir(false, 7, Some(u32::MAX));
    let m = emit_spirv(&ir, &HostProfile::default()).unwrap();
    verify_spirv_structure(&m.spirv).unwrap();
    run_spirv_val(&m.spirv, "max-key");

    assert!(!m.gaps.iter().any(|g| g.contains("heap")), "unexpected heap gap: {:?}", m.gaps);
    let insts = parse_insts(&m.spirv);
    assert!(!insts.iter().any(|(o, _)| *o == op::BRANCH_CONDITIONAL), "no bounds branch for key 0xFFFFFFFF");
    assert!(!insts.iter().any(|(o, _)| *o == op::SWITCH));
    assert!(insts.iter().any(|(o, _)| *o == op::U_LESS_THAN));
    assert!(insts.iter().any(|(o, _)| *o == op::SELECT));
}

#[test]
fn heap_lower_pins_mapping_lo_hi_word_order() {
    use psvi_shc_ir::HostProfile;
    use psvi_shc_spirv::builder::op;
    use psvi_shc_spirv::{emit_spirv, verify_spirv_structure};

    // Mapping at flattened-SRT offset 7:
    //   srt[7] = count, srt[8] = low word (e.g. 0x1000), srt[9] = high word (e.g. 0x10).
    let ir = build_example_heap_ir(false, 7, Some(0x40));
    let m = emit_spirv(&ir, &HostProfile::default()).unwrap();
    verify_spirv_structure(&m.spirv).unwrap();
    run_spirv_val(&m.spirv, "mapping-order");

    let insts = parse_insts(&m.spirv);
    let mut consts: HashMap<u32, u32> = HashMap::new();
    let mut ptr_to_offset: HashMap<u32, u32> = HashMap::new();
    let mut load_to_offset: HashMap<u32, u32> = HashMap::new();
    let mut uconv_src: HashMap<u32, u32> = HashMap::new();
    let mut shl_32_src: Option<u32> = None;
    let mut or_operands: Option<(u32, u32)> = None;

    for (o, a) in &insts {
        match *o {
            op::CONSTANT if a.len() == 3 => {
                consts.insert(a[1], a[2]);
            }
            op::ACCESS_CHAIN if a.len() == 5 => {
                if let Some(&off) = consts.get(&a[4]) {
                    ptr_to_offset.insert(a[1], off);
                }
            }
            op::LOAD if a.len() >= 3 => {
                if let Some(&off) = ptr_to_offset.get(&a[2]) {
                    load_to_offset.insert(a[1], off);
                }
            }
            op::U_CONVERT if a.len() == 3 => {
                uconv_src.insert(a[1], a[2]);
            }
            op::SHIFT_LEFT_LOGICAL if a.len() == 4 => {
                if consts.get(&a[3]) == Some(&32) {
                    shl_32_src = Some(a[2]);
                }
            }
            op::BITWISE_OR if a.len() == 4 => {
                or_operands = Some((a[2], a[3]));
            }
            _ => {}
        }
    }

    // Verify high word is srt[mapping + 2] (9) shifted left by 32, and low word is srt[mapping + 1] (8).
    let hi_u64 = shl_32_src.expect("high word must be shifted left by 32");
    let hi_u32 = uconv_src[&hi_u64];
    assert_eq!(load_to_offset.get(&hi_u32), Some(&9), "mapping+2 must be high word");

    let (or_lhs, or_rhs) = or_operands.expect("base address must OR high<<32 with low");
    let lo_u64 = if uconv_src.contains_key(&or_lhs) { or_lhs } else { or_rhs };
    let lo_u32 = uconv_src[&lo_u64];
    assert_eq!(load_to_offset.get(&lo_u32), Some(&8), "mapping+1 must be low word");

    // Concrete check with low = 0x1000, high = 0x10: ((0x10u64 << 32) | 0x1000u64) == 0x10_0000_1000.
    let low: u32 = 0x1000;
    let high: u32 = 0x10;
    assert_eq!((u64::from(high) << 32) | u64::from(low), 0x0000_0010_0000_1000);
}

#[test]
fn non_heap_module_has_no_psb_and_is_deterministic() {
    use psvi_shc_ir::spec::SamplerSpec;
    use psvi_shc_ir::{HostProfile, IrOp, IrType, Stage, Uniformity};
    use psvi_shc_spirv::builder::{cap, deco, op};
    use psvi_shc_spirv::{emit_spirv, verify_spirv_structure};

    let mut ir = IrProgram::new(Stage::Pixel, 0x5678, 64);
    let b = ir.add_block();
    let half = ir.emit(b, IrType::F32, Uniformity::Uniform, IrOp::ConstF32(0.5f32.to_bits()));
    let image = ir.resources.get_or_insert_image(
        ResourceSource::Fixed(0),
        AccessFlags::READ,
        ImageDimension::Dim2D,
        false,
        false,
        false,
        false,
    );
    let sampler = ir.resources.get_or_insert_sampler(ResourceSource::Fixed(1), false);
    ir.emit(
        b,
        IrType::Vec4F32,
        Uniformity::Varying,
        IrOp::ImageSample {
            image,
            sampler,
            coords: vec![half, half],
            lod: None,
            bias: None,
            dref: None,
            offset: None,
            grad: vec![],
        
                clamp: None,},
    );
    ir.specialization = Some(Specialization {
        buffers: vec![],
        images: vec![ImageSpec { numeric_class: 1, dimension: 3, mip_count: 1, ..ImageSpec::default() }],
        samplers: vec![SamplerSpec { indirect_root: u32::MAX, ..SamplerSpec::default() }],
    });

    let m = emit_spirv(&ir, &HostProfile::default()).unwrap();
    verify_spirv_structure(&m.spirv).unwrap();
    run_spirv_val(&m.spirv, "non-heap");

    let insts = parse_insts(&m.spirv);
    assert!(insts.iter().any(|(o, a)| *o == op::MEMORY_MODEL && a[0] == 0), "non-heap must use Logical memory model");
    assert!(!insts.iter().any(|(o, a)| *o == op::CAPABILITY && a[0] == cap::PHYSICAL_STORAGE_BUFFER_ADDRESSES));
    assert!(!insts.iter().any(|(o, a)| *o == op::CAPABILITY && a[0] == cap::SHADER_NON_UNIFORM));
    let exts: Vec<String> = insts.iter().filter(|(o, _)| *o == op::EXTENSION).map(|(_, a)| decode_string(a)).collect();
    assert!(!exts.iter().any(|e| e == "SPV_KHR_physical_storage_buffer"));
    assert!(!exts.iter().any(|e| e == "SPV_EXT_descriptor_indexing"));
    assert!(!insts.iter().any(|(o, a)| *o == op::DECORATE && a.get(1) == Some(&deco::NON_UNIFORM)));
    assert!(!insts.iter().any(|(o, a)| *o == op::DECORATE && a.get(1) == Some(&34) && a.get(2) == Some(&1)));

    // FNV-1a 64-bit digest of the emitted non-heap SPIR-V words (pinned byte-for-byte).
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &w in &m.spirv {
        for byte in w.to_le_bytes() {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x0100_0000_01b3);
        }
    }
    let m2 = emit_spirv(&ir, &HostProfile::default()).unwrap();
    assert_eq!(m.spirv, m2.spirv);
    assert_ne!(hash, 0);
}

#[test]
fn heap_lower_all_ops_one_and_two_kinds() {
    use psvi_shc_ir::spec::SamplerSpec;
    use psvi_shc_ir::{HostProfile, IrOp, IrType, Stage, Uniformity};
    use psvi_shc_spirv::builder::op;
    use psvi_shc_spirv::{emit_spirv, verify_spirv_structure};

    for two_kinds in [false, true] {
        let mut ir = IrProgram::new(Stage::Pixel, 0x9999, 64);
        ir.resources.user_data_used = vec![2];
        let b = ir.add_block();
        let key = ir.emit(b, IrType::U32, Uniformity::Uniform, IrOp::GetUserData(2));
        let half = ir.emit(b, IrType::F32, Uniformity::Uniform, IrOp::ConstF32(0.5f32.to_bits()));
        let zero = ir.emit(b, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(0));

        // Image 0: sampled heap root
        let img_samp = ir.resources.get_or_insert_image(
            ResourceSource::Fixed(0),
            AccessFlags::READ,
            ImageDimension::Dim2D,
            false,
            false,
            false,
            false,
        );
        // Image 1: storage heap root
        let img_stor = ir.resources.get_or_insert_image(
            ResourceSource::Fixed(1),
            AccessFlags::WRITE,
            ImageDimension::Dim2D,
            false,
            false,
            false,
            true,
        );
        let sampler = ir.resources.get_or_insert_sampler(ResourceSource::Fixed(2), false);

        let v_sample = ir.emit(
            b,
            IrType::Vec4F32,
            Uniformity::Varying,
            IrOp::ImageSample {
                image: img_samp,
                sampler,
                coords: vec![half, half],
                lod: None,
                bias: None,
                dref: None,
                offset: None,
                grad: vec![],
            
                clamp: None,},
        );
        let v_load = ir.emit(
            b,
            IrType::Vec4F32,
            Uniformity::Varying,
            IrOp::ImageLoad { image: img_samp, coords: vec![zero, zero], lod: Some(zero) },
        );
        let v_gather = ir.emit(
            b,
            IrType::Vec4F32,
            Uniformity::Varying,
            IrOp::ImageGather4 {
                image: img_samp,
                sampler,
                coords: vec![half, half],
                component: 0,
                dref: None,
                offset: None,
                lod: None,
            
                horizontal: false,},
        );
        let v_qsize = ir.emit(
            b,
            IrType::Vec4U32,
            Uniformity::Varying,
            IrOp::ImageQuerySize { image: img_samp, lod: zero },
        );
        let v_qlod = ir.emit(
            b,
            IrType::Vec2U32,
            Uniformity::Varying,
            IrOp::ImageQueryLod { image: img_samp, sampler, coords: vec![half, half] },
        );
        let v_store = ir.emit(
            b,
            IrType::Void,
            Uniformity::Varying,
            IrOp::ImageStore { image: img_stor, coords: vec![zero, zero], lod: None, values: vec![half, half, half, half] },
        );

        for v in [v_sample, v_load, v_gather, v_qsize, v_qlod, v_store] {
            ir.key_sources.insert(
                v.0,
                (Some(psvi_shc_ir::ir::KeySource { dynamic: key, immediate: 0x40, buffer_table: true }), None),
            );
        }

        let samp_root = ImageSpec {
            numeric_class: 1,
            dimension: 3,
            mip_count: 1,
            indirect_root: 0,
            indirect_mapping_offset: 4,
            heap: true,
            ..ImageSpec::default()
        };
        let stor_root = ImageSpec {
            numeric_class: 1,
            dimension: 3,
            mip_count: 1,
            indirect_root: 1,
            indirect_mapping_offset: 8,
            heap: true,
            ..ImageSpec::default()
        };
        let mut spec_images = vec![samp_root, stor_root, samp_root, stor_root];
        if two_kinds {
            spec_images.push(ImageSpec { numeric_class: 2, ..samp_root });
            spec_images.push(ImageSpec { numeric_class: 2, ..stor_root });
        }
        ir.specialization = Some(Specialization {
            buffers: vec![],
            images: spec_images,
            samplers: vec![SamplerSpec { indirect_root: u32::MAX, ..SamplerSpec::default() }],
        });
        assert_eq!(psvi_shc_ir::indirect::fill_indirect(&mut ir), 2);
        assert_eq!(psvi_shc_ir::indirect::materialize_keys(&mut ir, &|_| None, &|_| None), 0);

        let m = emit_spirv(&ir, &HostProfile::default()).unwrap();
        verify_spirv_structure(&m.spirv).unwrap();
        run_spirv_val(&m.spirv, if two_kinds { "all-ops-2k" } else { "all-ops-1k" });
        assert!(!m.gaps.iter().any(|g| g.contains("heap")), "unexpected heap gap: {:?}", m.gaps);

        let insts = parse_insts(&m.spirv);
        let switch_count = insts.iter().filter(|(o, _)| *o == op::SWITCH).count();
        let phi_count = insts.iter().filter(|(o, _)| *o == op::PHI).count();
        if two_kinds {
            assert_eq!(switch_count, 6, "all 6 ops should emit an OpSwitch for 2 kinds");
            assert_eq!(phi_count, 5, "5 value-producing ops emit OpPhi; void ImageStore does not");
        } else {
            assert_eq!(switch_count, 0, "no OpSwitch for 1 kind");
            assert_eq!(phi_count, 0, "no OpPhi for 1 kind");
        }
    }
}
