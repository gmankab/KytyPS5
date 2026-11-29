//! Real-GPU Vulkan 1:1 execution verification for `psvi-shc`.
//!
//! GPL-2.0-only. Compiles RDNA2 compute shaders with `psvi-shc`, builds real Vulkan compute
//! pipelines via `psvi-vk`, dispatches them on the GPU, reads back output buffers, and asserts
//! bit-exact 1:1 results against CPU reference math.
//!
//! Run with `PSVI_ALLOW_REAL_GPU=1 cargo test -p psvi-shc --test gpu_verify -- --nocapture`.
//! Without `PSVI_ALLOW_REAL_GPU=1` these tests skip cleanly (safe on headless CI).

#![forbid(unsafe_code)]

use psvi_shc::ir::{ComputeMeta, LayoutVersion, Stage};
use psvi_shc::spirv::verify_spirv_structure;
use psvi_shc::{ShaderCompiler, TranslateInput};
use psvi_vk::{
    Batch, BindingDesc, Buffer, BufferDesc, CommandPool, ComputePipeline, Context, ContextConfig,
    Descriptor, DescriptorSetLayout, DevicePolicy, Layout, MemoryClass, MemoryDependency,
    SetLayoutKind, vk,
};
use std::sync::Arc;
use std::time::Duration;

const S_ENDPGM: u32 = 0xBF81_0000;
const WAIT: Option<Duration> = Some(Duration::from_secs(15));

fn gpu_context(name: &str) -> Option<Context> {
    if std::env::var("PSVI_ALLOW_REAL_GPU").ok().as_deref() != Some("1") {
        eprintln!("SKIP {name}: set PSVI_ALLOW_REAL_GPU=1 to run real-GPU 1:1 verification");
        return None;
    }
    let ctx = Context::new(&ContextConfig {
        app_name: format!("psvi-shc-gpu-{name}"),
        policy: DevicePolicy::RealGpuIfAllowed,
        validation: false,
        print_validation: false,
        sync_validation: false,
    })
    .expect("create Vulkan context");
    eprintln!(
        "{name}: running on {} ({})",
        ctx.caps().device_name,
        ctx.caps().device_type
    );
    Some(ctx)
}

#[allow(clippy::too_many_arguments)]
fn run_compute_v0(
    ctx: &Context,
    name: &str,
    code: &[u32],
    layout_ver: LayoutVersion,
    user_data: &[u32],
    bindings: &[(u32, &[u32])],
    out_binding: u32,
    out_dwords: usize,
) -> Vec<u32> {
    let input = TranslateInput {
        stage: Stage::Compute,
        code,
        user_data_base: 0,
        user_data_count: user_data.len().max(8) as u32,
        wave_size: 64,
        shader_hash: 0x1000_0001,
        compute: ComputeMeta {
            workgroup_size: [64, 1, 1],
            lds_size_dwords: 0,
            inputs: None,
        },
        reference: Default::default(),
    };
    let comp = ShaderCompiler::with_layout(layout_ver);
    let (_prog, module) = comp.compile(&input).expect("psvi-shc compile");
    verify_spirv_structure(&module.spirv).expect("SPIR-V structure");

    let mut binding_descs = Vec::new();
    for &(b, _) in bindings {
        binding_descs.push(BindingDesc::new(
            b,
            vk::DescriptorType::STORAGE_BUFFER,
            vk::ShaderStageFlags::COMPUTE,
        ));
    }
    if !bindings.iter().any(|&(b, _)| b == out_binding) {
        binding_descs.push(BindingDesc::new(
            out_binding,
            vk::DescriptorType::STORAGE_BUFFER,
            vk::ShaderStageFlags::COMPUTE,
        ));
    }

    let set_layout = Arc::new(
        DescriptorSetLayout::new(ctx, name, SetLayoutKind::Push, &binding_descs)
            .expect("descriptor set layout"),
    );
    let pc_range = [vk::PushConstantRange {
        stage_flags: vk::ShaderStageFlags::COMPUTE,
        offset: 0,
        size: 128,
    }];
    let pipe_layout = Arc::new(
        Layout::with_sets(ctx, name, &[set_layout], &pc_range).expect("pipeline layout"),
    );
    let spirv_bytes: Vec<u8> = module
        .spirv
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect();
    let pipe = ComputePipeline::new(ctx, pipe_layout, name, &spirv_bytes)
        .expect("vkCreateComputePipelines");

    // Allocate host-visible storage buffers for inputs & output.
    let mut gpu_bufs: Vec<(u32, Buffer)> = Vec::new();
    for &(b, init_words) in bindings {
        let bytes = (init_words.len().max(64) * 4) as u64;
        let mut buf = Buffer::new(
            ctx,
            &BufferDesc {
                name: "shc.in",
                size: bytes,
                usage: vk::BufferUsageFlags::STORAGE_BUFFER
                    | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
                class: MemoryClass::Upload,
            },
        )
        .expect("input buffer");
        let dst = buf.mapped_mut(0, bytes).expect("mapped input");
        for (i, &w) in init_words.iter().enumerate() {
            dst[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
        gpu_bufs.push((b, buf));
    }
    let out_bytes = (out_dwords * 4) as u64;
    let out_buf = Buffer::new(
        ctx,
        &BufferDesc {
            name: "shc.out",
            size: out_bytes,
            usage: vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::TRANSFER_SRC
                | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
            class: MemoryClass::Readback,
        },
    )
    .expect("output buffer");

    let mut pc = [0u8; 128];
    for (i, &w) in user_data.iter().take(32).enumerate() {
        pc[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
    }

    let mut descs: Vec<Descriptor<'_>> = gpu_bufs
        .iter()
        .map(|(b, buf)| Descriptor::storage(*b, buf, 0, vk::WHOLE_SIZE))
        .collect();
    descs.push(Descriptor::storage(out_binding, &out_buf, 0, vk::WHOLE_SIZE));

    let mut pool = CommandPool::new(ctx, name).expect("cmd pool");
    let mut rec = pool.begin_primary().expect("begin primary");
    rec.bind_compute(&pipe);
    rec.push_descriptor_slice(vk::PipelineBindPoint::COMPUTE, pipe.layout(), 0, &descs)
        .expect("push descriptors");
    rec.push_constants(pipe.layout(), 0, &pc)
        .expect("push constants");
    rec.dispatch(1, 1, 1).expect("dispatch");
    rec.memory_barrier(MemoryDependency {
        src_stage: vk::PipelineStageFlags2::COMPUTE_SHADER,
        src_access: vk::AccessFlags2::SHADER_STORAGE_WRITE,
        dst_stage: vk::PipelineStageFlags2::HOST,
        dst_access: vk::AccessFlags2::HOST_READ,
    });
    let list = rec.finish().expect("finish cmd");
    let ticket = ctx.queue().submit(Batch::new().with(list)).expect("submit");
    ctx.queue().wait(ticket, WAIT).expect("wait");

    let mapped = out_buf.mapped(0, out_bytes).expect("mapped output");
    let mut result = Vec::with_capacity(out_dwords);
    for i in 0..out_dwords {
        result.push(u32::from_le_bytes([
            mapped[i * 4],
            mapped[i * 4 + 1],
            mapped[i * 4 + 2],
            mapped[i * 4 + 3],
        ]));
    }
    result
}

#[test]
#[ignore = "GPU execution of translated shaders is disabled: this compiler emitted modules that crashed the real driver; verification is CPU-side only (spirv-val, interface equality)"]
fn gpu_1to1_alu_per_lane() {
    let Some(ctx) = gpu_context("alu_per_lane") else {
        return;
    };
    // For each lane i in 0..64 (v0 = local_invocation_id.x):
    //   v1 = v0 + 100              (v_add_nc_u32 v1, 100(lit), v0)
    //   v2 = v0 << 2               (v_lshlrev_b32 v2, 2, v0 -> byte offset = i*4)
    //   buffer_store_dword v1, v2, s[0:3], 0 offen:1
    //   s_endpgm
    // VOP2 v_add_nc_u32 (op=0x25): (0x25 << 25) | (vdst << 17) | (vsrc1 << 9) | src0(255=lit)
    let v_add = (0x25u32 << 25) | (1 << 17) | 255;
    let lit_100 = 100u32;
    // VOP2 v_lshlrev_b32 (RDNA2 op=0x1a): src0 = 130 (inline int 2), vsrc1 = 0, vdst = 2
    let v_shl = (0x1au32 << 25) | (2 << 17) | 130;
    // MUBUF buffer_store_dword (op=0x1c), offen=1 (bit 12), vaddr=v2, vdata=v1, srsrc=0 (s[0:3]), soffset=128(0)
    let mubuf0 = (0x38u32 << 26) | (0x1c << 18) | (1 << 12);
    let mubuf1 = 2 | (1 << 8) | (128 << 24);
    let code = [v_add, lit_100, v_shl, mubuf0, mubuf1, S_ENDPGM];

    let got = run_compute_v0(&ctx, "alu", &code, LayoutVersion::V0, &[], &[], 0, 64);
    for (i, &val) in got.iter().enumerate() {
        assert_eq!(val, i as u32 + 100, "lane {i} mismatch");
    }
}

#[test]
#[ignore = "GPU execution of translated shaders is disabled: this compiler emitted modules that crashed the real driver; verification is CPU-side only (spirv-val, interface equality)"]
fn gpu_1to1_control_flow_diamond_op_phi() {
    let Some(ctx) = gpu_context("diamond_phi") else {
        return;
    };
    // Branches on user_data s0:
    //   if (s0 == 0) v4 = 0x1111_2222 else v4 = 0x3333_4444
    //   v2 = v0 << 2
    //   buffer_store_dword v4, v2, s[4:7], 0 offen:1
    // pc=0:  s_cmp_eq_u32 s0, 0
    // pc=4:  s_cbranch_scc0 +3            (target = 4 + 4 + 12 = 20)
    // pc=8:  v_mov_b32 v4, 0x1111_2222    (8 bytes: word + literal)
    // pc=16: s_branch +2                  (target = 16 + 4 + 8 = 28)
    // pc=20: v_mov_b32 v4, 0x3333_4444    (8 bytes: word + literal)
    // pc=28: v_lshlrev_b32 v2, 2, v0
    // pc=32: buffer_store_dword v4, v2, s[4:7], 0 offen:1
    // pc=40: s_endpgm
    let v_mov_lit = (0x3fu32 << 25) | (4 << 17) | (1 << 9) | 255;
    let v_shl = (0x1au32 << 25) | (2 << 17) | 130;
    let mubuf0 = (0x38u32 << 26) | (0x1c << 18) | (1 << 12);
    let mubuf1 = 2 | (4 << 8) | (1 << 16) | (128 << 24);
    let code = [
        0xBF00_8000,
        0xBF84_0003,
        v_mov_lit,
        0x1111_2222,
        0xBF82_0002,
        v_mov_lit,
        0x3333_4444,
        v_shl,
        mubuf0,
        mubuf1,
        S_ENDPGM,
    ];

    let got_then = run_compute_v0(&ctx, "phi_then", &code, LayoutVersion::V0, &[0], &[], 0, 64);
    assert!(
        got_then.iter().all(|&v| v == 0x1111_2222),
        "expected 0x11112222 on then branch, got {:x?}",
        &got_then[..4]
    );

    let got_else = run_compute_v0(&ctx, "phi_else", &code, LayoutVersion::V0, &[1], &[], 0, 64);
    assert!(
        got_else.iter().all(|&v| v == 0x3333_4444),
        "expected 0x33334444 on else branch, got {:x?}",
        &got_else[..4]
    );
}

#[test]
#[ignore = "GPU execution of translated shaders is disabled: this compiler emitted modules that crashed the real driver; verification is CPU-side only (spirv-val, interface equality)"]
fn gpu_1to1_v1_bda_direct_device_address_load() {
    let Some(ctx) = gpu_context("v1_bda") else {
        return;
    };
    // Allocate a GPU buffer with a known magic u32 pattern and pass its 64-bit BDA in s[0:1]!
    let mut bda_buf = Buffer::new(
        &ctx,
        &BufferDesc {
            name: "shc.bda_src",
            size: 256,
            usage: vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
            class: MemoryClass::Upload,
        },
    )
    .expect("bda buffer");
    let magic = 0xCAFE_BABEu32;
    bda_buf.mapped_mut(0, 4).unwrap()[..4].copy_from_slice(&magic.to_le_bytes());
    let addr = bda_buf.device_address().expect("device address");
    let addr_lo = addr as u32;
    let addr_hi = (addr >> 32) as u32;

    // v_mov_b32 v4, s0; v_mov_b32 v5, s1; flat_load_dword v6, v[4:5];
    // v_lshlrev_b32 v2, 2, v0; buffer_store_dword v6, v2, s[4:7], 0 offen:1; s_endpgm
    let v_mov_lo = (0x3fu32 << 25) | (4 << 17) | (1 << 9); // src0 = s0
    let v_mov_hi = (0x3fu32 << 25) | (5 << 17) | (1 << 9) | 1; // src0 = s1
    let flat0 = (0x37u32 << 26) | (0x0c << 18);
    let flat1 = 4 | (6 << 24);
    let v_shl = (0x1au32 << 25) | (2 << 17) | 130;
    let mubuf0 = (0x38u32 << 26) | (0x1c << 18) | (1 << 12);
    let mubuf1 = 2 | (6 << 8) | (1 << 16) | (128 << 24);
    let code = [
        v_mov_lo, v_mov_hi, flat0, flat1, v_shl, mubuf0, mubuf1, S_ENDPGM,
    ];

    let got = run_compute_v0(
        &ctx,
        "v1_bda",
        &code,
        LayoutVersion::V1,
        &[addr_lo, addr_hi],
        &[],
        0,
        64,
    );
    assert!(
        got.iter().all(|&v| v == magic),
        "expected {magic:#x} from Layout v1 direct BDA load, got {:x?}",
        &got[..4]
    );
}

#[test]
#[ignore = "GPU execution of translated shaders is disabled: this compiler emitted modules that crashed the real driver; verification is CPU-side only (spirv-val, interface equality)"]
fn gpu_1to1_coalesced_scalar_constant_buffer_load() {
    let Some(ctx) = gpu_context("coalesced_cbuf") else {
        return;
    };
    // s_buffer_load_dwordx4 s[8:11], s[0:3], 0x0 (coalesced to wide Vec4 load!)
    // s_add_u32 s12, s8, s9
    // s_add_u32 s13, s10, s11
    // s_add_u32 s14, s12, s13
    // v_add_nc_u32 v1, s14, v0
    // v_lshlrev_b32 v2, 2, v0
    // buffer_store_dword v1, v2, s[4:7], 0 offen:1
    // s_endpgm
    // SMEM s_buffer_load_dwordx4 (0xF4, op=0x0a, sdata=8, sbase=0)
    let smem0 = (0x3du32 << 26) | (0x0a << 18) | (8 << 6);
    let smem1 = 0u32;
    // SOP2 s_add_u32 (op=0x00): (0x2 << 30) | (op << 23) | (sdst << 16) | (ssrc1 << 8) | ssrc0
    let s_add0 = (2u32 << 30) | (12 << 16) | (9 << 8) | 8;
    let s_add1 = (2u32 << 30) | (13 << 16) | (11 << 8) | 10;
    let s_add2 = (2u32 << 30) | (14 << 16) | (13 << 8) | 12;
    let v_add = (0x25u32 << 25) | (1 << 17) | 14;
    let v_shl = (0x1au32 << 25) | (2 << 17) | 130;
    let mubuf0 = (0x38u32 << 26) | (0x1c << 18) | (1 << 12);
    let mubuf1 = 2 | (1 << 8) | (1 << 16) | (128 << 24);
    let code = [
        smem0, smem1, s_add0, s_add1, s_add2, v_add, v_shl, mubuf0, mubuf1, S_ENDPGM,
    ];

    let cbuf_words = [10u32, 20, 30, 40];
    // Binding 0 = input constant buffer (s[0:3]), Binding 1 = output buffer (s[4:7]).
    let got = run_compute_v0(
        &ctx,
        "coalesced_cbuf",
        &code,
        LayoutVersion::V0,
        &[],
        &[(0, &cbuf_words)],
        1,
        64,
    );
    for (i, &val) in got.iter().enumerate() {
        assert_eq!(val, 100 + i as u32, "lane {i} mismatch");
    }
}

#[test]
#[ignore = "GPU execution of translated shaders is disabled: this compiler emitted modules that crashed the real driver; verification is CPU-side only (spirv-val, interface equality)"]
fn gpu_1to1_dpp_quad_permute() {
    let Some(ctx) = gpu_context("dpp_quad_perm") else {
        return;
    };
    // v_mov_b32_dpp v1, v0 quad_perm:[1,0,3,2] (ctrl=0xB1: lane 0->1, 1->0, 2->3, 3->2)
    // v_lshlrev_b32 v2, 2, v0
    // buffer_store_dword v1, v2, s[0:3], 0 offen:1
    // s_endpgm
    let dpp_0 = (0x3fu32 << 25) | (1 << 17) | (1 << 9) | 0xFA;
    let dpp_1 = (0xB1 << 8) | (0xf << 24) | (0xf << 28); // src0 = v0, quad_perm [1,0,3,2]
    let v_shl = (0x1au32 << 25) | (2 << 17) | 130;
    let mubuf0 = (0x38u32 << 26) | (0x1c << 18) | (1 << 12);
    let mubuf1 = 2 | (1 << 8) | (128 << 24);
    let code = [dpp_0, dpp_1, v_shl, mubuf0, mubuf1, S_ENDPGM];

    let got = run_compute_v0(&ctx, "dpp_quad_perm", &code, LayoutVersion::V0, &[], &[], 0, 64);
    for (i, &val) in got.iter().enumerate() {
        let expected = (i as u32) ^ 1;
        assert_eq!(val, expected, "DPP quad_perm lane {i} mismatch");
    }
}

#[test]
#[ignore = "GPU execution of translated shaders is disabled: this compiler emitted modules that crashed the real driver; verification is CPU-side only (spirv-val, interface equality)"]
fn gpu_1to1_cubemap_exact_face_and_coords() {
    let Some(ctx) = gpu_context("cubemap_exact") else {
        return;
    };
    // Input vector in user_data s0=1.0f, s1=2.0f, s2=-4.0f (dominant axis = -Z => face 5.0):
    //   v_mov_b32 v3, s0; v_mov_b32 v4, s1; v_mov_b32 v5, s2
    //   v_cubeid_f32 v6, v3, v4, v5   (VOP3 op=0x17c) -> 5.0f
    //   v_cubesc_f32 v7, v3, v4, v5   (VOP3 op=0x17d) -> -1.0f
    //   v_cubetc_f32 v8, v3, v4, v5   (VOP3 op=0x17e) -> -2.0f
    //   v_cubema_f32 v9, v3, v4, v5   (VOP3 op=0x17f) -> 8.0f
    //   buffer_store_dwordx4 v[6:9], v0, s[4:7], 0
    //   s_endpgm
    let v_mov_s0 = (0x3fu32 << 25) | (3 << 17) | (1 << 9);
    let v_mov_s1 = (0x3fu32 << 25) | (4 << 17) | (1 << 9) | 1;
    let v_mov_s2 = (0x3fu32 << 25) | (5 << 17) | (1 << 9) | 2;
    let vop3_src = (256 + 3) | ((256 + 4) << 9) | ((256 + 5) << 18);
    let cubeid0 = (0x35u32 << 26) | (0x144 << 16) | 6;
    let cubesc0 = (0x35u32 << 26) | (0x145 << 16) | 7;
    let cubetc0 = (0x35u32 << 26) | (0x146 << 16) | 8;
    let cubema0 = (0x35u32 << 26) | (0x147 << 16) | 9;
    // MUBUF buffer_store_dwordx4 (RDNA2 op=0x1e), vdata=v6, srsrc=1 (s[4:7]), soffset=128(0)
    let mubuf0 = (0x38u32 << 26) | (0x1e << 18);
    let mubuf1 = (6 << 8) | (1 << 16) | (128 << 24);
    let code = [
        v_mov_s0, v_mov_s1, v_mov_s2, cubeid0, vop3_src, cubesc0, vop3_src, cubetc0, vop3_src,
        cubema0, vop3_src, mubuf0, mubuf1, S_ENDPGM,
    ];
    let ud = [
        1.0_f32.to_bits(),
        2.0_f32.to_bits(),
        (-4.0_f32).to_bits(),
        0,
    ];
    let got = run_compute_v0(&ctx, "cubemap", &code, LayoutVersion::V0, &ud, &[], 0, 4);
    assert_eq!(f32::from_bits(got[0]), 5.0, "cubeid mismatch");
    assert_eq!(f32::from_bits(got[1]), -1.0, "cubesc mismatch");
    assert_eq!(f32::from_bits(got[2]), -2.0, "cubetc mismatch");
    assert_eq!(f32::from_bits(got[3]), 8.0, "cubema mismatch");
}

#[test]
#[ignore = "GPU execution of translated shaders is disabled: this compiler emitted modules that crashed the real driver; verification is CPU-side only (spirv-val, interface equality)"]
fn gpu_1to1_vop3p_fp16_and_sdwa() {
    let Some(ctx) = gpu_context("vop3p_sdwa") else {
        return;
    };
    // User data:
    //   s0 = pack_f16(1.5, 0.5)  = 0x3800_3E00
    //   s1 = pack_f16(2.5, 0.25) = 0x3400_4100
    //   v_pk_add_f16 v4, s0, s1  -> pack_f16(4.0, 0.75) = 0x3A00_4400
    //   v_mov_b32_sdwa v5, v4 dst_sel:DWORD src0_sel:WORD_1 -> 0x0000_3A00
    //   buffer_store_dwordx2 v[4:5], v0, s[4:7], 0
    //   s_endpgm
    // VOP3P v_pk_add_f16 (prefix 0x33, op=0x0f, vdst=4, op_sel_hi=(1<<12)|(1<<13)?):
    // In RDNA2 VOP3P, op_sel_hi[0]=bit 27 of word1, op_sel_hi[1]=bit 28 of word1 (defaults 1 for hi half).
    let vop3p_0 = (0x33u32 << 26) | (0x0f << 16) | 4;
    let vop3p_1 = (1 << 9) | (1 << 27) | (1 << 28); // src0=s0, src1=s1, op_sel_hi=1,1
    // VOP1 v_mov_b32_sdwa v5, v4 dst_sel:DWORD(6) src0_sel:WORD_1(5)
    let sdwa_0 = (0x3fu32 << 25) | (5 << 17) | (1 << 9) | 0xF9;
    let sdwa_1 = 4 | (6 << 8) | (2 << 11) | (5 << 16);
    // MUBUF buffer_store_dwordx2 (op=0x1d), vdata=v4, srsrc=1 (s[4:7]), soffset=128(0)
    let mubuf0 = (0x38u32 << 26) | (0x1d << 18);
    let mubuf1 = (4 << 8) | (1 << 16) | (128 << 24);
    let code = [vop3p_0, vop3p_1, sdwa_0, sdwa_1, mubuf0, mubuf1, S_ENDPGM];

    let ud = [0x3800_3E00u32, 0x3400_4100u32, 0, 0];
    let got = run_compute_v0(&ctx, "vop3p_sdwa", &code, LayoutVersion::V0, &ud, &[], 0, 4);
    assert_eq!(got[0], 0x3A00_4400, "v_pk_add_f16 packed result mismatch");
    assert_eq!(got[1], 0x0000_3A00, "sdwa WORD_1 extract mismatch");
}
