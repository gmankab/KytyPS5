// GPL-2.0-only. Mesh/primitive stage module structure (SHCMESH): the MeshEXT interface the
// reference builds (spirvEmitterModule.cpp:773-795, spirvEmitterMesh.cpp:45-252) and the epilogue's
// fixed pieces, checked on the emitted words (CPU only; `spirv-val` runs when it is on PATH).

use psvi_shc_decode::decode_program;
use psvi_shc_ir::{ComputeMeta, HostProfile, MeshInputInfo, Stage};
use psvi_shc_spirv::{emit_spirv, verify_spirv_structure};
use psvi_shc_translate::{TranslateConfig, translate_program};

const S_ENDPGM: u32 = 0xbf81_0000;

fn exp(target: u32, en: u32, srcs: [u32; 4], done: bool) -> [u32; 2] {
    [0xf800_0000 | (u32::from(done) << 11) | (target << 4) | en, srcs[0] | (srcs[1] << 8) | (srcs[2] << 16) | (srcs[3] << 24)]
}

fn info() -> MeshInputInfo {
    MeshInputInfo {
        threads: [128, 1, 1],
        lds_size_dwords: 128,
        host_subgroup_size: 64,
        wave_size: 64,
        input_primitive: 1,
        output_primitive_size: 3,
        primitives_per_group: 1,
        vertices_per_group: 1,
        max_vertices: 128,
        max_primitives: 128,
        fast_launch: true,
        // pos1: clip distances 0 and 1 from .x / .w, cull distance 0 from .y
        pa_cl_vs_out_cntl: (1 << 22) | 0x09 | (0x02 << 8),
        indirect_vertex_slot: 0xff,
        indirect_instance_slot: 0xff,
        ..MeshInputInfo::default()
    }
}

/// Instructions as (opcode, operands).
fn insts(w: &[u32]) -> Vec<(u32, Vec<u32>)> {
    let mut out = Vec::new();
    let mut i = 5;
    while i < w.len() {
        let n = (w[i] >> 16) as usize;
        out.push((w[i] & 0xffff, w[i + 1..i + n].to_vec()));
        i += n;
    }
    out
}

#[test]
fn mesh_module_interface_and_epilogue() {
    let mut code = vec![0xbefc_03ff, 100 | (90 << 12), 0xbf90_0009]; // s_mov_b32 m0; s_sendmsg GS_ALLOC_REQ
    code.extend(exp(12, 0xf, [5, 6, 5, 6], false)); // pos0
    code.extend(exp(13, 0xb, [5, 6, 5, 6], false)); // pos1: clip 0, cull 0, clip 1
    code.extend(exp(32 + 2, 0xf, [5, 6, 5, 6], false)); // param2
    code.extend(exp(20, 0x1, [5, 0, 0, 0], true)); // prim
    code.push(S_ENDPGM);
    let m = info();
    let cfg = TranslateConfig {
        stage: Stage::Mesh,
        user_data_count: 18,
        compute: ComputeMeta { workgroup_size: m.threads, lds_size_dwords: m.lds_size_dwords, ..ComputeMeta::default() },
        mesh: Some(m),
        ..TranslateConfig::default()
    };
    let ir = translate_program(&decode_program(&code).unwrap(), &cfg).unwrap();
    let module = emit_spirv(&ir, &HostProfile::default()).unwrap();
    assert_eq!(module.stage, Stage::Mesh);
    verify_spirv_structure(&module.spirv).unwrap();
    let w = &module.spirv;
    let ins = insts(w);
    let has = |op: u32, f: &dyn Fn(&[u32]) -> bool| ins.iter().any(|(o, a)| *o == op && f(a));
    let count = |op: u32, f: &dyn Fn(&[u32]) -> bool| ins.iter().filter(|(o, a)| *o == op && f(a)).count();
    // capability, extension, execution model and modes
    assert!(has(17, &|a| a[0] == 5283), "MeshShadingEXT");
    assert!(has(17, &|a| a[0] == 32) && has(17, &|a| a[0] == 33), "ClipDistance / CullDistance capabilities");
    assert!(has(10, &|a| a.first() == Some(&u32::from_le_bytes(*b"SPV_"))), "SPV_EXT_mesh_shader");
    let entry = ins.iter().find(|(o, _)| *o == 15).unwrap();
    assert_eq!(entry.1[0], 5365, "MeshEXT");
    let main = entry.1[1];
    assert!(has(16, &|a| a == [main, 17, 128, 1, 1]), "LocalSize 128");
    assert!(has(16, &|a| a == [main, 26, 128]), "OutputVertices 128");
    assert!(has(16, &|a| a == [main, 5270, 128]), "OutputPrimitivesEXT 128");
    assert!(has(16, &|a| a == [main, 5298]), "OutputTrianglesEXT");
    assert_eq!(count(16, &|a| a[0] != main), 0, "every execution mode on the new entry");
    // outputs: one Position, one ClipDistance and one CullDistance array, Location 2, indices,
    // per-primitive cull; no temporary slot marks left (Location only on the parameter)
    for b in [0u32, 3, 4, 5296, 5299] {
        assert_eq!(count(71, &|a| a.len() == 3 && a[1] == 11 && a[2] == b), 1, "BuiltIn {b} once");
    }
    assert_eq!(count(71, &|a| a.len() == 3 && a[1] == 30), 1, "one Location decoration");
    assert!(has(71, &|a| a.len() == 3 && a[1] == 30 && a[2] == 2), "param 2 at Location 2");
    assert_eq!(count(71, &|a| a.len() == 2 && a[1] == 5271), 1, "PerPrimitiveEXT on the cull flag");
    // epilogue: one SetMeshOutputsEXT after one call of the guest body; 9-bit index fields at 10-bit
    // stride; allocation fields 10 bits at 0 and 11 bits at 12
    assert_eq!(count(5295, &|_| true), 1);
    assert_eq!(count(57, &|_| true), 1);
    let consts: std::collections::HashMap<u32, u32> =
        ins.iter().filter(|(o, a)| *o == 43 && a.len() == 3).map(|(_, a)| (a[1], a[2])).collect();
    let bfe = |off: u32, cnt: u32| has(203, &|a| consts.get(&a[3]) == Some(&off) && consts.get(&a[4]) == Some(&cnt));
    assert!(bfe(0, 9) && bfe(10, 9) && bfe(20, 9), "primitive index fields");
    assert!(bfe(0, 10) && bfe(12, 11), "allocation fields");
    // spirv-val, when available
    let path = std::env::temp_dir().join(format!("psvi-shc-mesh-{}.spv", std::process::id()));
    std::fs::write(&path, w.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
    if let Ok(o) = std::process::Command::new("spirv-val").args(["--target-env", "vulkan1.3"]).arg(&path).output() {
        assert!(o.status.success(), "spirv-val: {}", String::from_utf8_lossy(&o.stderr));
    }
    let _ = std::fs::remove_file(&path);
}

#[test]
fn mesh_refusals() {
    let code = vec![S_ENDPGM];
    let mut m = info();
    m.host_subgroup_size = 32;
    let cfg = TranslateConfig { stage: Stage::Mesh, mesh: Some(m), ..TranslateConfig::default() };
    assert!(translate_program(&decode_program(&code).unwrap(), &cfg).is_err(), "32-lane host halves");
    let cfg = TranslateConfig { stage: Stage::Mesh, mesh: None, ..TranslateConfig::default() };
    assert!(translate_program(&decode_program(&code).unwrap(), &cfg).is_err(), "no mesh input info");
    let mut m = info();
    m.max_vertices = 0;
    let cfg = TranslateConfig { stage: Stage::Mesh, mesh: Some(m), ..TranslateConfig::default() };
    assert!(translate_program(&decode_program(&code).unwrap(), &cfg).is_err(), "invalid input info");
}

/// `MeshInputInfo::parse` reads this build's vertex input-info layout and refuses other bytes.
#[test]
fn mesh_input_info_parse() {
    let mut b = vec![0u8; 2112];
    let put = |b: &mut Vec<u8>, o: usize, v: u32| b[o..o + 4].copy_from_slice(&v.to_le_bytes());
    put(&mut b, 1936, 4); // logical_stage = Mesh
    for (k, v) in [128u32, 1, 1, 128, 0, 64, 64, 1, 3, 1, 1, 128, 128, 0].into_iter().enumerate() {
        put(&mut b, 2008 + 4 * k, v);
    }
    b[2008 + 56] = 1; // fast launch
    b[2104] = 0xff;
    b[2105] = 0xff;
    let m = MeshInputInfo::parse(&b).unwrap();
    assert_eq!((m.threads[0], m.max_vertices, m.max_primitives, m.output_primitive_size), (128, 128, 128, 3));
    assert!(m.fast_launch && !m.indirect_draw && !m.input_primitive_id);
    assert_eq!(m.lane_count(), 1);
    put(&mut b, 1936, 1); // a vertex stage
    assert!(MeshInputInfo::parse(&b).is_none());
    assert!(MeshInputInfo::parse(&b[..100]).is_none());
}
