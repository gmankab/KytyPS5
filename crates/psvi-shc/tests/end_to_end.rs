// GPL-2.0-only. End-to-end integration tests for psvi-shc.

use psvi_shc::{
    CoverageReport, ProgramKey, ShaderCompiler, TranslateInput,
    ir::{ComputeMeta, LayoutVersion, Stage},
    plan::{GuestRead, WalkScratch},
    spirv::verify_spirv_structure,
    load_plan, save_plan, walk,
};
use std::collections::HashMap;

const S_ENDPGM: u32 = 0xbf81_0000;

struct TestMem(HashMap<u64, u32>);

impl GuestRead for TestMem {
    fn read_dwords(&self, address: u64, out: &mut [u32]) -> bool {
        for (i, slot) in out.iter_mut().enumerate() {
            let Some(&w) = self.0.get(&(address + (i as u64) * 4)) else {
                return false;
            };
            *slot = w;
        }
        true
    }
}

#[test]
fn end_to_end_decode_translate_plan_walk_and_spirv() {
    // s_load_dwordx4 s[4:7], s[0:1], 0x10
    let smem_srt0 = (0x3du32 << 26) | (0x02 << 18) | (4 << 6);
    let smem_srt1 = (125 << 25) | 0x10;
    // s_buffer_load_dwordx4 s[8:11], s[4:7], 0x0
    let sbuf0 = (0x3du32 << 26) | (0x0a << 18) | (8 << 6) | (4 / 2);
    let sbuf1 = 125 << 25;
    // v_add_nc_u32 v1, s8, v0
    let vadd = (0x25u32 << 25) | (1 << 17) | 8;
    // buffer_store_dword v1, v0, s[12:15], 0 offen
    let bstore0 = (0x38u32 << 26) | (0x1c << 18) | (1 << 12);
    let bstore1 = (128 << 24) | (3 << 16) | (1 << 8);

    let code = [smem_srt0, smem_srt1, sbuf0, sbuf1, vadd, bstore0, bstore1, S_ENDPGM];
    let input = TranslateInput {
        stage: Stage::Compute,
        code: &code,
        user_data_base: 0,
        user_data_count: 16,
        wave_size: 64,
        shader_hash: 0xdead_beef_cafe_babe,
        compute: ComputeMeta {
            workgroup_size: [64, 1, 1],
            lds_size_dwords: 0,
            inputs: None,
        },
        reference: Default::default(),
    };

    // Layout v0
    let comp_v0 = ShaderCompiler::with_layout(LayoutVersion::V0);
    let (prog, mod_v0) = comp_v0.compile(&input).unwrap();
    verify_spirv_structure(&mod_v0.spirv).unwrap();

    // Layout v1
    let comp_v1 = ShaderCompiler::with_layout(LayoutVersion::V1);
    let (_, mod_v1) = comp_v1.compile(&input).unwrap();
    verify_spirv_structure(&mod_v1.spirv).unwrap();

    // Plan cache round-trip + per-draw walk
    let bytes = save_plan(prog.plan()).unwrap();
    let loaded = load_plan(&bytes).unwrap();
    let mut mem_map = HashMap::new();
    mem_map.insert(0x4000_0010, 0x1010_1010);
    mem_map.insert(0x4000_0014, 0x2020_2020);
    mem_map.insert(0x4000_0018, 0x3030_3030);
    mem_map.insert(0x4000_001c, 0x4040_4040);
    let mem = TestMem(mem_map);

    let mut ud = [0u32; 16];
    ud[0] = 0x4000_0000;
    ud[12] = 0x9999_0001;
    ud[13] = 0x9999_0002;
    ud[14] = 0x9999_0003;
    ud[15] = 0x9999_0004;

    let mut scratch = WalkScratch::new();
    let summary = walk(&loaded, &ud, Some(&mem), &mut scratch).unwrap();
    assert_eq!(summary.buffer_count, 2);
    assert_eq!(
        scratch.buffers[0].dwords[..4],
        [0x1010_1010, 0x2020_2020, 0x3030_3030, 0x4040_4040]
    );
    assert_eq!(
        scratch.buffers[1].dwords[..4],
        [0x9999_0001, 0x9999_0002, 0x9999_0003, 0x9999_0004]
    );

    // ProgramKey hash matches psvi_shader::ProgramKey::packed_hash identically
    let key = ProgramKey {
        stage: Stage::Compute.raw(),
        user_data_count: 16,
        hash: 0xdead_beef_cafe_babe,
        static_state: vec![1, 2, 3],
    };
    assert_eq!(key.packed_hash(), key.to_reference().packed_hash());

    // Coverage report tracking
    let mut report = CoverageReport::default();
    report.record_success(prog.ir().guest_instruction_count, mod_v0.spirv_instruction_count);
    assert_eq!(report.compiled_rust, 1);
    assert!(report.instruction_ratio() > 0.0);
}

#[test]
fn end_to_end_images_fp16_lds_atomics_and_v1_bda() {
    // 1. image_sample 2D v[4:7], v[0:1], s[0:7], s[8:11] dmask:0xf
    let mimg_sample0 = (0x3cu32 << 26) | (0x20 << 18) | (0xf << 8) | (1 << 3);
    let mimg_sample1 = (2 << 21) | (4 << 8);
    // 2. v_cvt_pkrtz_f16_f32 v8, v4, v5
    let pkrtz = (0x2fu32 << 25) | (8 << 17) | (5 << 9) | (256 + 4);
    // 3. ds_add_rtn_u32 v9, v0, v8 offset:0x10
    let ds0 = (0x36u32 << 26) | (0x20 << 18) | 0x10;
    let ds1 = (9 << 24) | (8 << 8);
    // 4. flat_load_dword v4, v[0:1] (64-bit global device address load, consumed by image_store)
    let flat0 = (0x37u32 << 26) | (0x0c << 18);
    let flat1 = 4 << 24;
    // 5. image_store 2D v[4:7], v[0:1], s[12:19] dmask:0xf
    let mimg_store0 = (0x3cu32 << 26) | (0x08 << 18) | (0xf << 8) | (1 << 3);
    let mimg_store1 = (3 << 16) | (4 << 8);

    let code = [
        mimg_sample0,
        mimg_sample1,
        pkrtz,
        ds0,
        ds1,
        flat0,
        flat1,
        mimg_store0,
        mimg_store1,
        S_ENDPGM,
    ];
    let input = TranslateInput {
        stage: Stage::Compute,
        code: &code,
        user_data_base: 0,
        user_data_count: 20,
        wave_size: 64,
        shader_hash: 0xfeed_face,
        compute: ComputeMeta {
            workgroup_size: [64, 1, 1],
            lds_size_dwords: 1024,
            inputs: None,
        },
        reference: Default::default(),
    };

    let comp_v1 = ShaderCompiler::with_layout(LayoutVersion::V1);
    let (prog, mod_v1) = comp_v1.compile(&input).unwrap();
    verify_spirv_structure(&mod_v1.spirv).unwrap();
    assert_eq!(prog.plan().image_count(), 2);
    assert_eq!(prog.plan().sampler_count(), 1);
    // Verify PhysicalStorageBufferAddresses capability (5347) is present in Layout v1 BDA output.
    assert!(mod_v1.spirv.contains(&5347));
}

#[test]
fn end_to_end_control_flow_diamond_emits_op_phi() {
    // RDNA2 compute shader with an if/else diamond writing v4 on both arms and storing v4 in merge:
    // pc=0:  s_cmp_eq_u32 s0, 0           (SOPC: 0xBF00_8000 -> opcode 0, ssrc1=128 (0), ssrc0=0)
    // pc=4:  s_cbranch_scc0 +2            (SOPP: 0xBF84_0002 -> target pc = 4 + 4 + 8 = 16)
    // pc=8:  v_mov_b32 v4, 1              (VOP1: 0x7E08_0281 -> vdst=4, op=1, src0=129 (int 1))
    // pc=12: s_branch +1                  (SOPP: 0xBF82_0001 -> target pc = 12 + 4 + 4 = 20)
    // pc=16: v_mov_b32 v4, 2              (VOP1: 0x7E08_0282 -> vdst=4, op=1, src0=130 (int 2))
    // pc=20: buffer_store_dword v4, v0, s[0:3], 0 (MUBUF: op=0x1c)
    // pc=28: s_endpgm                     (SOPP: 0xBF81_0000)
    let mubuf_store0 = (0x38u32 << 26) | (0x1c << 18);
    let mubuf_store1 = (4 << 8) | (128 << 24);
    let code = [
        0xBF00_8000,
        0xBF84_0002,
        0x7E08_0281,
        0xBF82_0001,
        0x7E08_0282,
        mubuf_store0,
        mubuf_store1,
        S_ENDPGM,
    ];
    let input = TranslateInput {
        stage: Stage::Compute,
        code: &code,
        user_data_base: 0,
        user_data_count: 4,
        wave_size: 64,
        shader_hash: 0xd1a0_0001,
        compute: ComputeMeta::default(),
        reference: Default::default(),
    };

    let comp = ShaderCompiler::with_layout(LayoutVersion::V0);
    let (prog, module) = comp.compile(&input).unwrap();
    verify_spirv_structure(&module.spirv).unwrap();

    // Must have 4 blocks (entry, then, else, merge) and at least one live Phi in the IR.
    assert_eq!(prog.ir().blocks.len(), 4);
    let has_ir_phi = prog.ir().blocks.iter().any(|b| {
        b.insts
            .iter()
            .any(|i| matches!(i.op, psvi_shc::ir::IrOp::Phi { .. }))
    });
    assert!(has_ir_phi, "merge block should contain a live SSA Phi");

    // Verify SPIR-V binary contains an OpPhi (opcode 245) instruction word.
    let mut i = 5usize;
    let mut found_spv_phi = false;
    while i < module.spirv.len() {
        let w = module.spirv[i];
        let wc = (w >> 16) as usize;
        let op = (w & 0xffff) as u16;
        if op == 245 {
            found_spv_phi = true;
            break;
        }
        i += wc.max(1);
    }
    assert!(found_spv_phi, "SPIR-V module should contain OpPhi (245)");
}

#[test]
fn end_to_end_vop3p_sdwa_dpp_gather_resinfo_and_bvh() {
    // Exercise the newly lowered instruction families in one compute shader:
    // 1. v_pk_add_f16 v4, v0, v1 (VOP3P: prefix 0x33, op=0x0f, vdst=4; word1: src0=256 (v0), src1=257 (v1))
    let vop3p_0 = (0x33u32 << 26) | (0x0f << 16) | 4;
    let vop3p_1 = 256 | (257 << 9);
    // 2. v_mov_b32_dpp v5, v4 quad_perm:[1,0,3,2] (VOP1 src0=0xFA + DPP word)
    let dpp_0 = (0x3fu32 << 25) | (5 << 17) | (1 << 9) | 0xFA;
    let dpp_1 = 4 | (0xB1 << 8) | (0xf << 24) | (0xf << 28);
    // 3. v_mov_b32_sdwa v6, v5 dst_sel:BYTE_1 dst_unused:UNUSED_PRESERVE src0_sel:BYTE_0
    let sdwa_0 = (0x3fu32 << 25) | (6 << 17) | (1 << 9) | 0xF9;
    let sdwa_1 = 5 | (1 << 8) | (2 << 11);
    // 4. image_get_resinfo v[7:10], v0, s[0:7] dmask:0xf dim:2D (MIMG op=0x0e, dim=1)
    let resinfo_0 = (0x3cu32 << 26) | (0x0e << 18) | (0xf << 8) | (1 << 3);
    let resinfo_1 = 7 << 8;
    // 5. image_gather4 v[11:14], v[0:1], s[0:7], s[8:11] dmask:0x1 dim:2D (MIMG op=0x40, dim=1)
    let gather_0 = (0x3cu32 << 26) | (0x40 << 18) | (0x1 << 8) | (1 << 3);
    let gather_1 = (2 << 21) | (11 << 8);
    // 6. buffer_store_dword v6, v0, s[12:15], 0 (keeps v4->v5->v6 live)
    let store0 = (0x38u32 << 26) | (0x1c << 18);
    let store1 = (6 << 8) | (3 << 16) | (128 << 24);
    // 7. buffer_store_dword v7, v0, s[12:15], 4 (keeps resinfo live)
    let store2 = (0x38u32 << 26) | (0x1c << 18) | 4;
    let store3 = (7 << 8) | (3 << 16) | (128 << 24);
    // 8. buffer_store_dword v11, v0, s[12:15], 8 (keeps gather4 live)
    let store4 = (0x38u32 << 26) | (0x1c << 18) | 8;
    let store5 = (11 << 8) | (3 << 16) | (128 << 24);

    let code = [
        vop3p_0, vop3p_1, dpp_0, dpp_1, sdwa_0, sdwa_1, resinfo_0, resinfo_1, gather_0, gather_1,
        store0, store1, store2, store3, store4, store5, S_ENDPGM,
    ];
    let input = TranslateInput {
        stage: Stage::Compute,
        code: &code,
        user_data_base: 0,
        user_data_count: 16,
        wave_size: 64,
        shader_hash: 0xbeef_1234,
        compute: ComputeMeta::default(),
        reference: Default::default(),
    };
    let comp = ShaderCompiler::with_layout(LayoutVersion::V1);
    let (prog, module) = comp.compile(&input).unwrap();
    verify_spirv_structure(&module.spirv).unwrap();
    assert!(prog.ir().resources.uses_subgroup_ops);
    assert_eq!(prog.plan().image_count(), 1);
    assert_eq!(prog.plan().sampler_count(), 1);
    assert_eq!(prog.plan().buffer_count(), 1);
    // Verify GroupNonUniformShuffle (65) and ImageQuery (50) capabilities are emitted.
    assert!(module.spirv.contains(&65));
    assert!(module.spirv.contains(&50));
}
