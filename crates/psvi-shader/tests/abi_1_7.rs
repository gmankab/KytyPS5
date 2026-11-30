//! Library ABI 1.7: graphics stage input info from its fields. Skips in stub builds and with older
//! libraries (which answer `Unsupported`).

use psvi_shader::{PixelInputFields, VertexAttribute, VertexInputFields};

fn with_1_7() -> Option<psvi_shader::VersionInfo> {
    if !psvi_shader::available() {
        eprintln!("SKIP: stub build");
        return None;
    }
    let v = psvi_shader::version().unwrap();
    if v.capabilities & psvi_shader::CAP_GRAPHICS_INPUT_INFO == 0 {
        eprintln!("translator library without graphics input info (ABI < 1.7)");
        assert!(psvi_shader::vertex_input_info(&VertexInputFields::default()).is_err());
        assert!(psvi_shader::pixel_input_info(&PixelInputFields::default()).is_err());
        return None;
    }
    Some(v)
}

/// A vertex stage with two attributes; s_endpgm translates with the bytes.
#[test]
fn vertex_and_pixel_input_info() {
    let Some(v) = with_1_7() else { return };
    let mut f = VertexInputFields {
        logical_stage: 1,
        wave_size: 64,
        float_mode: 0xc0,
        indirect_vertex_slot: 0xff,
        indirect_instance_slot: 0xff,
        attribute_count: 2,
        has_dynamic_vertex_fetch: 1,
        fetch_attrib_reg: 2,
        fetch_buffer_reg: 4,
        ..Default::default()
    };
    f.attributes[0] = VertexAttribute {
        descriptor: [0x1000, 0x0010_0000, 16, 0x0007_7fac],
        register_start: 4,
        registers_num: 4,
        attr_id: 0,
        fetch_index: 0,
    };
    f.attributes[1] = VertexAttribute {
        attr_id: 1,
        registers_num: 2,
        register_start: 8,
        ..f.attributes[0]
    };
    let a = psvi_shader::vertex_input_info(&f).unwrap();
    assert_eq!(a.len(), v.vertex_input_info_size as usize);
    // The V#s are the struct's first member (ShaderBufferResource resources[32]).
    assert_eq!(
        u32::from_le_bytes(a[12..16].try_into().unwrap()),
        0x0007_7fac
    );
    assert_eq!(
        psvi_shader::vertex_input_info(&f).unwrap(),
        a,
        "same fields, same bytes"
    );
    let mut other = f;
    other.float_mode = 0x80;
    assert_ne!(psvi_shader::vertex_input_info(&other).unwrap(), a);
    let mut bad = f;
    bad.attribute_count = 33;
    assert!(psvi_shader::vertex_input_info(&bad).is_err());
    bad = f;
    bad.logical_stage = 3;
    assert!(psvi_shader::vertex_input_info(&bad).is_err());

    let p = PixelInputFields {
        input_num: 2,
        wave_size: 64,
        float_mode: 0xc0,
        perspective_center_vgpr: 0,
        perspective_sample_vgpr: u32::MAX,
        perspective_centroid_vgpr: u32::MAX,
        target_shader_mask: 0xf,
        target_output_mode: [9, 0, 0, 0, 0, 0, 0, 0],
        target_export_mapping: [0xe4; 8],
        ..Default::default()
    };
    let b = psvi_shader::pixel_input_info(&p).unwrap();
    assert_eq!(b.len(), v.pixel_input_info_size as usize);
    let mut pbad = p;
    pbad.parameter_mode = 3;
    assert!(psvi_shader::pixel_input_info(&pbad).is_err());

    // s_endpgm as a plain vertex stage (no vertex tables) and as the pixel stage.
    let plain = psvi_shader::vertex_input_info(&VertexInputFields {
        logical_stage: 1,
        wave_size: 64,
        float_mode: 0xc0,
        indirect_vertex_slot: 0xff,
        indirect_instance_slot: 0xff,
        ..Default::default()
    })
    .unwrap();
    let profile = psvi_shader::default_profile();
    for (stage, info, base) in [(1u32, &plain, 8u32), (2, &b, 0)] {
        let input = psvi_shader::TranslateInput {
            stage,
            code: &[0xbf81_0000],
            back_code: &[],
            input_info: info,
            user_data: &[],
            user_data_count: 0,
            user_data_base: base,
            wave_size: 64,
            shader_hash: 0x6a1e,
            static_state: &[],
        };
        let program = psvi_shader::translate(&input, profile).unwrap();
        program
            .emit(&[], psvi_shader::PushWindow { begin: 0, end: 32 }, profile)
            .unwrap();
    }
}
