//! Library ABI 1.1 helpers (no guest memory, no store). Skips in stub builds.

#[test]
fn heap_kind_vertex_format_and_compute_info() {
    if !psvi_shader::available() {
        eprintln!("SKIP: stub build");
        return;
    }
    let v = psvi_shader::version().unwrap();
    assert!(
        v.abi_version & 0xffff >= 1,
        "library ABI {:#x}",
        v.abi_version
    );
    // A null T# reads as null for any valid root; an invalid root key always gives 0.
    let mut d = psvi_shader::Descriptor {
        dwords: [0; 8],
        dword_count: 8,
    };
    assert_eq!(
        psvi_shader::image_heap_kind(psvi_shader::HEAP_ROOT_VALID | 3, &mut d),
        0
    );
    let mut d2 = psvi_shader::Descriptor {
        dwords: [1, 2, 3, 4, 5, 6, 7, 8],
        dword_count: 8,
    };
    assert_eq!(psvi_shader::image_heap_kind(3, &mut d2), 0);
    assert_eq!(d2.dwords[0], 1, "an invalid root leaves the value alone");
    // 32_32_32_32 float: four components.
    assert_eq!(psvi_shader::vertex_fetch_format(77) & 7, 4);
    assert_eq!(psvi_shader::vertex_fetch_format(200), 0);
    let f = psvi_shader::ComputeInputFields {
        threads_num: [64, 1, 1],
        wave_size: 64,
        host_subgroup_size: 64,
        ..Default::default()
    };
    let b = psvi_shader::compute_input_info(&f).unwrap();
    assert_eq!(b.len(), v.compute_input_info_size as usize);
    assert_eq!(u32::from_le_bytes(b[0..4].try_into().unwrap()), 64);
}
