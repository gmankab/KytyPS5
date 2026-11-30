// GPL-2.0-only. Unit tests for psvi-shc-translate.

use psvi_shc_decode::decode_program;
use psvi_shc_ir::{AccessFlags, IrOp, ResourceSource, Stage};
use psvi_shc_translate::{TranslateConfig, translate_program};

const S_ENDPGM: u32 = 0xbf81_0000;

#[test]
fn translates_compute_shader_with_srt_and_coalesced_loads() {
    // s_load_dwordx4 s[4:7], s[0:1], 0x10 (load buffer descriptor from SRT at s[0:1] + 0x10)
    let smem_srt0 = (0x3du32 << 26) | (0x02 << 18) | (4 << 6);
    let smem_srt1 = (125 << 25) | 0x10;

    // s_buffer_load_dwordx4 s[8:11], s[4:7], 0x0 (4 scalar constant dwords from that buffer)
    let sbuf0 = (0x3du32 << 26) | (0x0a << 18) | (8 << 6) | (4 / 2);
    let sbuf1 = 125 << 25;

    // v_add_nc_u32 v1, s8, v0
    let vadd = (0x25u32 << 25) | (1 << 17) | 8;
    // v_add_nc_u32 v1, s9, v1
    let vadd2 = (0x25u32 << 25) | (1 << 17) | (1 << 9) | 9;
    // v_add_nc_u32 v1, s10, v1
    let vadd3 = (0x25u32 << 25) | (1 << 17) | (1 << 9) | 10;
    // v_add_nc_u32 v1, s11, v1
    let vadd4 = (0x25u32 << 25) | (1 << 17) | (1 << 9) | 11;

    // buffer_store_dword v1, v0, s[12:15], 0 offen
    let bstore0 = (0x38u32 << 26) | (0x1c << 18) | (1 << 12);
    let bstore1 = (128 << 24) | (3 << 16) | (1 << 8);

    let code = [
        smem_srt0, smem_srt1, sbuf0, sbuf1, vadd, vadd2, vadd3, vadd4, bstore0, bstore1, S_ENDPGM,
    ];
    let decoded = decode_program(&code).unwrap();
    let cfg = TranslateConfig {
        stage: Stage::Compute,
        shader_hash: 0xabcd,
        ..TranslateConfig::default()
    };
    let ir = translate_program(&decoded, &cfg).unwrap();

    // Discovered 2 buffers: one via SRT chain [0x10] (read-only), one via inline user data s[12:15] (write)
    assert_eq!(ir.resources.buffers.len(), 2);
    assert_eq!(
        ir.resources.buffers[0].source,
        ResourceSource::SrtChain {
            base_user_sgpr: 0,
            offsets: vec![0x10],
            dwords: 4,
        }
    );
    assert_eq!(ir.resources.buffers[0].access, AccessFlags::READ);
    assert_eq!(
        ir.resources.buffers[1].source,
        ResourceSource::UserData {
            start_sgpr: 12,
            dwords: 4,
        }
    );
    assert_eq!(ir.resources.buffers[1].access, AccessFlags::WRITE);

    // Coalescing pass merged the 4 scalar constant loads into ONE wide 4-dword load!
    let wide_loads = ir.blocks[0]
        .insts
        .iter()
        .filter(|i| matches!(i.op, IrOp::BufferLoad { count: 4, .. }))
        .count();
    assert_eq!(wide_loads, 1);
}

#[test]
fn translates_pixel_shader_export() {
    // v_mov_b32 v4, 1.0
    let vmov = (0x3fu32 << 25) | (4 << 17) | (0x01 << 9) | 242;
    // exp mrt0 v4, v4, v4, v4 done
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
    assert!(
        ir.blocks[0]
            .insts
            .iter()
            .any(|i| matches!(i.op, IrOp::ExportColor { target: 0, .. }))
    );
}

/// SHCWAVE: a wave64 compute program on a 32-lane host with a partial last wave clamps the
/// initial EXEC to the workgroup's thread count (frontend Translate.cpp:1146-1157): the IR
/// starts with `LocalInvocationIndex < total_threads` so the halves each deactivate their
/// lanes past the end.
#[test]
fn partial_wave_with_halves_clamps_initial_exec() {
    use psvi_shc_ir::{ComputeInputs, IrOp};

    let vadd = (0x25u32 << 25) | (1 << 17) | 4;
    let code = [vadd, S_ENDPGM];
    let inputs = |host: u32| ComputeInputs {
        host_subgroup_size: host,
        wave_size: 64,
        thread_ids_num: 3,
        group_id: [false; 3],
        workgroup_register: 2,
        tg_size_en: false,
        dispatch_thread_dimensions: false,
    };
    let cfg = |host: u32, threads: u32| TranslateConfig {
        stage: Stage::Compute,
        shader_hash: 0x99,
        wave_size: 64,
        compute: psvi_shc_ir::ComputeMeta {
            workgroup_size: [threads, 1, 1],
            inputs: Some(inputs(host)),
            ..psvi_shc_ir::ComputeMeta::default()
        },
        run_optimizations: false,
        ..TranslateConfig::default()
    };
    let find_clamp = |ir: &psvi_shc_ir::IrProgram, total: u32| {
        ir.blocks.iter().any(|blk| {
            blk.insts.iter().any(|i| {
                matches!(&i.op, IrOp::CmpLtU(a, b) if {
                    let resolve = |v: psvi_shc_ir::ValueId| {
                        ir.blocks.iter().flat_map(|b2| b2.insts.iter()).find(|x| x.id == v).map(|x| &x.op)
                    };
                    (matches!(resolve(*a), Some(IrOp::GetLocalInvocationId(3))) && matches!(resolve(*b), Some(IrOp::ConstU32(c)) if *c == total))
                        || (matches!(resolve(*b), Some(IrOp::GetLocalInvocationId(3))) && matches!(resolve(*a), Some(IrOp::ConstU32(c)) if *c == total))
                })
            })
        })
    };

    // 48 threads on a host32 wave64: the clamp against 48 is in the IR
    let decoded = decode_program(&code).unwrap();
    let ir = translate_program(&decoded, &cfg(32, 48)).unwrap();
    assert!(find_clamp(&ir, 48), "no initial-exec clamp in the IR");

    // a full wave (64 threads) needs no clamp; neither does a 64-lane host
    let ir = translate_program(&decoded, &cfg(32, 64)).unwrap();
    assert!(!find_clamp(&ir, 64), "clamp emitted for a full wave");
    let ir = translate_program(&decoded, &cfg(64, 48)).unwrap();
    assert!(!find_clamp(&ir, 48), "clamp emitted without halves");
}
