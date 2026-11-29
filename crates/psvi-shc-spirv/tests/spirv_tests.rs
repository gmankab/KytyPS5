// GPL-2.0-only. Unit tests for psvi-shc-spirv (Layout v0 and v1).

use psvi_shc_decode::decode_program;
use psvi_shc_ir::{HostProfile, LayoutVersion, Stage};
use psvi_shc_spirv::{KIND_BUFFERS, emit_spirv, verify_spirv_structure};
use psvi_shc_translate::{TranslateConfig, translate_program};

const S_ENDPGM: u32 = 0xbf81_0000;

#[test]
fn emits_valid_spirv_v0_and_v1_for_compute() {
    // s_buffer_load_dwordx4 s[4:7], s[0:3], 0x0
    let sbuf0 = (0x3du32 << 26) | (0x0a << 18) | (4 << 6);
    let sbuf1 = 125 << 25;
    // v_add_nc_u32 v1, s4, v0
    let vadd = (0x25u32 << 25) | (1 << 17) | 4;
    // buffer_store_dword v1, v0, s[8:11], 0 offen
    let bstore0 = (0x38u32 << 26) | (0x1c << 18) | (1 << 12);
    let bstore1 = (128 << 24) | (2 << 16) | (1 << 8);

    let decoded = decode_program(&[sbuf0, sbuf1, vadd, bstore0, bstore1, S_ENDPGM]).unwrap();
    let ir = translate_program(
        &decoded,
        &TranslateConfig {
            stage: Stage::Compute,
            shader_hash: 0x42,
            ..TranslateConfig::default()
        },
    )
    .unwrap();

    // Layout v0 (compatible with psvi-pipeline)
    let m0 = emit_spirv(&ir, &HostProfile::default()).unwrap();
    verify_spirv_structure(&m0.spirv).unwrap();
    assert_eq!(m0.layout_version, LayoutVersion::V0);
    assert_eq!(m0.descriptor_counts[KIND_BUFFERS as usize], 2);
    assert_ne!(m0.descriptor_mask & (1 << KIND_BUFFERS), 0);

    // Layout v1 (separate read-only NonWritable bindings)
    let p1 = HostProfile {
        layout: LayoutVersion::V1,
        ..HostProfile::default()
    };
    let m1 = emit_spirv(&ir, &p1).unwrap();
    verify_spirv_structure(&m1.spirv).unwrap();
    assert_eq!(m1.layout_version, LayoutVersion::V1);
    // Verify NonWritable decoration (24) is emitted in v1 for the read-only buffer!
    assert!(m1.spirv.contains(&24));
}

#[test]
fn emits_valid_spirv_for_pixel_stage() {
    let vmov = (0x3fu32 << 25) | (4 << 17) | (0x01 << 9) | 242;
    let exp0 = (0x3eu32 << 26) | (1 << 11) | 0xf;
    let exp1 = 4 | (4 << 8) | (4 << 16) | (4 << 24);
    let decoded = decode_program(&[vmov, exp0, exp1, S_ENDPGM]).unwrap();
    let ir = translate_program(
        &decoded,
        &TranslateConfig {
            stage: Stage::Pixel,
            ..TranslateConfig::default()
        },
    )
    .unwrap();
    let m = emit_spirv(&ir, &HostProfile::default()).unwrap();
    verify_spirv_structure(&m.spirv).unwrap();
}

/// SHCBIND: only buffers a buffer operation accesses get a descriptor element, in resource order
/// (ShaderInfoCollection.cpp:296-315, DefineDescriptors spirvEmitterModule.cpp:240-247); the
/// shader data holds offsets/sizes/strides per element.
#[test]
fn buffer_elements_only_for_live_buffers() {
    use psvi_shc_ir::{AccessFlags, BufferId, IrOp, IrProgram, IrType, ResourceSource, Uniformity};
    let mut ir = IrProgram::new(Stage::Compute, 0x52, 64);
    ir.compute.workgroup_size = [64, 1, 1];
    let bb = ir.add_block();
    // buffer 0: a descriptor table read only by the walker (no buffer operation)
    ir.resources.get_or_insert_buffer(ResourceSource::UserData { start_sgpr: 0, dwords: 4 }, AccessFlags::READ, true, false);
    let b1 = ir.resources.get_or_insert_buffer(ResourceSource::UserData { start_sgpr: 4, dwords: 4 }, AccessFlags::READ, false, false);
    assert_eq!(b1, BufferId(1));
    let off = ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(0));
    let v = ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::BufferLoad { buffer: b1, dword_offset: off, count: 1, unchecked_bounds: false });
    ir.emit(bb, IrType::Void, Uniformity::Varying, IrOp::BufferStore { buffer: b1, dword_offset: off, values: vec![v] });
    let m = emit_spirv(&ir, &HostProfile::default()).unwrap();
    verify_spirv_structure(&m.spirv).unwrap();
    assert_eq!(m.descriptor_counts[KIND_BUFFERS as usize], 1);
    // one element: one offset dword, one size dword, one stride dword
    assert_eq!(m.shader_data_dwords, 3);
}
