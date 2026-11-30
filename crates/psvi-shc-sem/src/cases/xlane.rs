// GPL-2.0-only. Cross-lane ops (readlane, readfirstlane, writelane, DPP, SDWA, bpermute), lane
// masks / EXEC manipulation and control-flow shapes.

use crate::harness::{Case, Class, Cmp, Expect, LANES, lanes};

fn iota(k: u32) -> Vec<u32> {
    (0..LANES as u32).map(|l| 0x1000 * k + l * 3 + 1).collect()
}

/// DPP target lane and validity (reference backend/spirv/spirvEmitterHelpers.cpp:5-100).
fn dpp_target(ctrl: u32, l: usize) -> (usize, bool) {
    let row = l & !15;
    let i = l & 15;
    match ctrl {
        0..=0xff => ((l & !3) | ((ctrl >> (2 * (l & 3))) & 3) as usize, true),
        0x101..=0x10f => {
            let n = (ctrl & 15) as usize;
            (row | (i + n), i + n < 16)
        }
        0x111..=0x11f => {
            let n = (ctrl & 15) as usize;
            (row | i.wrapping_sub(n) & 15, i >= n)
        }
        0x121..=0x12f => (row | (i.wrapping_sub((ctrl & 15) as usize) & 15), true),
        0x140 => (l ^ 15, true),
        0x141 => (l ^ 7, true),
        0x150..=0x15f => (row | (ctrl & 15) as usize, true),
        0x160..=0x16f => (l ^ (ctrl & 15) as usize, true),
        _ => (l, true),
    }
}

/// v_mov_b32_dpp with full row/bank masks, FI = 0 (reference spirvEmitterFlow.cpp:858-877 value,
/// :131-170 write condition).
fn dpp_model(src: &[u32], old: &[u32], exec: u64, ctrl: u32, bound: bool) -> Vec<u32> {
    (0..LANES)
        .map(|l| {
            if exec >> l & 1 == 0 {
                return old[l];
            }
            let (t, valid) = dpp_target(ctrl, l);
            let src_active = t < LANES && exec >> t & 1 != 0;
            let can = valid && src_active;
            if bound || can { if can { src[t] } else { 0 } } else { old[l] }
        })
        .collect()
}

pub fn cases() -> Vec<Case> {
    let mut v = Vec::new();
    let src = iota(1);
    let old = iota(7);
    // readlane / readfirstlane / writelane (frontend/translate/Control.cpp:470-490,
    // backend/spirv/spirvEmitterFlow.cpp:933-977)
    for lane in [0u32, 5, 31, 32, 63, 70] {
        v.push(
            Case::new(format!("v_readlane_b32 lane {lane}"), Class::CrossLane, "VReadlaneB32", "frontend/translate/Control.cpp:475-480 (lane & 63, any EXEC)")
                .asm(&["v_readlane_b32 s30, v1, s0"])
                .vin(1, src.clone())
                .user(0, lane)
                .exec(0x0000_0000_0000_0001)
                .want(Expect::Sgpr(30, src[(lane & 63) as usize])),
        );
    }
    v.push(
        Case::new("v_readlane_b32 inline lane", Class::CrossLane, "VReadlaneB32", "frontend/translate/Control.cpp:475-480")
            .asm(&["v_readlane_b32 s30, v1, 17"])
            .vin(1, src.clone())
            .want(Expect::Sgpr(30, src[17])),
    );
    for exec in [u64::MAX, 0xffff_ffff_ffff_fff0, 0x8000_0000_0000_0000, 0x0000_0100_0000_0000] {
        let first = exec.trailing_zeros() as usize;
        v.push(
            Case::new(format!("v_readfirstlane_b32 exec {exec:#x}"), Class::CrossLane, "VReadfirstlaneB32", "frontend/translate/Control.cpp:470-473 + spirvEmitterFlow.cpp:933-937 (first lane of EXEC)")
                .asm(&["v_readfirstlane_b32 s30, v1"])
                .vin(1, src.clone())
                .exec(exec)
                .want(Expect::Sgpr(30, src[first])),
        );
    }
    for (lane, exec) in [(3u32, u64::MAX), (40, 0x0000_00ff_0000_00ff), (64 + 9, u64::MAX)] {
        let mut want = old.clone();
        want[(lane & 63) as usize] = 0xabcd;
        v.push(
            Case::new(format!("v_writelane_b32 lane {lane} exec {exec:#x}"), Class::CrossLane, "VWritelaneB32", "frontend/translate/Control.cpp:482-490 (writes the lane regardless of EXEC, lane & 63)")
                .asm(&["v_writelane_b32 v10, s0, s1"])
                .vin(10, old.clone())
                .user(0, 0xabcd)
                .user(1, lane)
                .exec(exec)
                .want(Expect::Vgpr(10, want, Cmp::Exact)),
        );
    }
    // DPP
    let dpp = "backend/spirv/spirvEmitterHelpers.cpp:5-100 (target lane) + spirvEmitterFlow.cpp:131-170,858-877 (write condition, bound_ctrl)";
    let ctrls: [(&str, u32, bool); 12] = [
        ("quad_perm:[1,0,3,2]", 0xb1, false),
        ("quad_perm:[0,0,0,0]", 0x00, false),
        ("row_shl:1", 0x101, false),
        ("row_shr:1", 0x111, false),
        ("row_shr:3", 0x113, false),
        ("row_shr:1", 0x111, true),
        ("row_ror:4", 0x124, false),
        ("row_mirror", 0x140, false),
        ("row_half_mirror", 0x141, false),
        ("row_share:3", 0x153, false),
        ("row_xmask:5", 0x165, false),
        ("quad_perm:[3,2,1,0]", 0x1b, false),
    ];
    for (txt, ctrl, bound) in ctrls {
        for exec in [u64::MAX, 0xfff0_ffff_0f0f_7fff] {
            let asm = format!("v_mov_b32_dpp v10, v1 {txt} row_mask:0xf bank_mask:0xf{}", if bound { " bound_ctrl:0" } else { "" });
            let want = dpp_model(&src, &old, exec, ctrl, bound);
            v.push(
                Case::new(format!("v_mov_b32_dpp {txt}{} exec {exec:#x}", if bound { " bound_ctrl" } else { "" }), Class::CrossLane, "VMovB32", dpp)
                    .asm_s(vec![asm])
                    .vin(1, src.clone())
                    .vin(10, old.clone())
                    .exec(exec)
                    .want(Expect::Vgpr(10, want, Cmp::Exact)),
            );
        }
    }
    // F3 (real-GPU finding): in a partially launched wave the lanes past the launch are inactive
    // invocations; the source-lane test must not read them by a shuffle (undefined) but by the
    // EXEC ballot (spirvEmitterFlow.cpp:120-129 EmitSourceLaneActive)
    for (txt, ctrl) in [("row_shr:1", 0x111u32), ("row_shl:1", 0x101), ("row_mirror", 0x140)] {
        for launched in [0x0000_0000_0000_ffffu64, 0x0000_0000_0003_ffff] {
            let asm = format!("v_mov_b32_dpp v10, v1 {txt} row_mask:0xf bank_mask:0xf");
            let want = dpp_model(&src, &old, launched, ctrl, false);
            v.push(
                Case::new(format!("v_mov_b32_dpp {txt} partial wave {launched:#x}"), Class::CrossLane, "VMovB32", dpp)
                    .asm_s(vec![asm])
                    .vin(1, src.clone())
                    .vin(10, old.clone())
                    .launched(launched)
                    .exec(launched)
                    .want(Expect::Vgpr(10, want, Cmp::Exact)),
            );
        }
    }
    // DPP on an ALU op: v_add_nc_u32_dpp
    {
        let b = iota(3);
        let want: Vec<u32> = dpp_model(&src, &vec![0; LANES], u64::MAX, 0x111, true).iter().zip(&b).map(|(x, y)| x.wrapping_add(*y)).collect();
        v.push(
            Case::new("v_add_nc_u32_dpp row_shr:1 bound_ctrl", Class::CrossLane, "VAddNcU32", dpp)
                .asm(&["v_add_nc_u32_dpp v10, v1, v2 row_shr:1 row_mask:0xf bank_mask:0xf bound_ctrl:0"])
                .vin(1, src.clone())
                .vin(2, b)
                .want(Expect::Vgpr(10, want, Cmp::Exact)),
        );
    }
    // SDWA (frontend/translate/Translate.cpp:437-454 dst_unused, source selects)
    let sd = "frontend/translate/Translate.cpp:381-454 (SDWA source select/sext, dst_sel with dst_unused pad/sext/preserve)";
    let ints: Vec<u32> = (0..LANES as u32).map(|l| 0x8765_4321u32.rotate_left(l) ^ (l * 0x0101_0101)).collect();
    type Sd = (&'static str, fn(u32, u32) -> u32);
    let sdwas: [Sd; 5] = [
        ("dst_sel:WORD_1 dst_unused:UNUSED_PRESERVE src0_sel:BYTE_2", |s, o| (o & 0x0000_ffff) | (((s >> 16) & 0xff) << 16)),
        ("dst_sel:WORD_1 dst_unused:UNUSED_PAD src0_sel:BYTE_2", |s, _| ((s >> 16) & 0xff) << 16),
        ("dst_sel:BYTE_0 dst_unused:UNUSED_SEXT src0_sel:BYTE_3", |s, _| (s >> 24) as u8 as i8 as i32 as u32),
        ("dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:WORD_1", |s, _| s >> 16),
        ("dst_sel:BYTE_1 dst_unused:UNUSED_PRESERVE src0_sel:BYTE_0", |s, o| (o & 0xffff_00ff) | ((s & 0xff) << 8)),
    ];
    for (txt, model) in sdwas {
        let want: Vec<u32> = (0..LANES).map(|l| model(ints[l], old[l])).collect();
        v.push(
            Case::new(format!("v_mov_b32_sdwa {txt}"), Class::CrossLane, "VMovB32", sd)
                .asm_s(vec![format!("v_mov_b32_sdwa v10, v1 {txt}")])
                .vin(1, ints.clone())
                .vin(10, old.clone())
                .want(Expect::Vgpr(10, want, Cmp::Exact)),
        );
    }
    {
        let want: Vec<u32> = (0..LANES).map(|l| ((ints[l] >> 16) as u16 as i16 as i32 as u32).wrapping_add(ints[l] & 0xff)).collect();
        v.push(
            Case::new("v_add_nc_u32_sdwa sext(WORD_1) + BYTE_0", Class::CrossLane, "VAddNcU32", sd)
                .asm(&["v_add_nc_u32_sdwa v10, sext(v1), v1 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:WORD_1 src1_sel:BYTE_0"])
                .vin(1, ints.clone())
                .want(Expect::Vgpr(10, want, Cmp::Exact)),
        );
    }
    // ds_bpermute_b32 (backend/spirv/spirvEmitterMemory.cpp:2393-2404 + :49-63: index (addr>>2)&31 in the lane's half, inactive source -> 0)
    {
        let addr: Vec<u32> = (0..LANES as u32).map(|l| ((l * 7 + 3) % 64) * 4).collect();
        let exec = 0xffff_fff0_ffff_ffffu64;
        let want: Vec<u32> = (0..LANES)
            .map(|l| {
                if exec >> l & 1 == 0 {
                    return 0;
                }
                let t = (l & !31) | ((addr[l] >> 2) & 31) as usize;
                if exec >> t & 1 != 0 { src[t] } else { 0 }
            })
            .collect();
        v.push(
            Case::new("ds_bpermute_b32", Class::CrossLane, "DsBpermuteB32", "backend/spirv/spirvEmitterMemory.cpp:2393-2404,49-63")
                .asm(&["ds_bpermute_b32 v10, v2, v1"])
                .vin(1, src.clone())
                .vin(2, addr)
                .exec(exec)
                .want(Expect::Vgpr(10, want, Cmp::Exact)),
        );
    }
    // ds_bpermute_b32 offset:N adds N to the byte address before the lane index
    // (frontend/translate/Memory.cpp:911-916; EmitBpermuteU32 spirvEmitterMemory.cpp:2446-2457)
    {
        let addr: Vec<u32> = (0..LANES as u32).map(|l| ((l * 7 + 3) % 64) * 4).collect();
        let exec = 0xffff_fff0_ffff_ffffu64;
        for off in [8u32, 132] {
            let want: Vec<u32> = (0..LANES)
                .map(|l| {
                    if exec >> l & 1 == 0 {
                        return 0;
                    }
                    let t = (l & !31) | (((addr[l] + off) >> 2) & 31) as usize;
                    if exec >> t & 1 != 0 { src[t] } else { 0 }
                })
                .collect();
            v.push(
                Case::new(format!("ds_bpermute_b32 offset:{off}"), Class::CrossLane, "DsBpermuteB32", "frontend/translate/Memory.cpp:911-916; backend/spirv/spirvEmitterMemory.cpp:2446-2457")
                    .asm_s(vec![format!("ds_bpermute_b32 v10, v2, v1 offset:{off}")])
                    .vin(1, src.clone())
                    .vin(2, addr.clone())
                    .exec(exec)
                    .want(Expect::Vgpr(10, want, Cmp::Exact)),
            );
        }
    }
    // ds_swizzle_b32 (frontend/translate/Memory.cpp:864-868; EmitSwizzleU32
    // backend/spirv/spirvEmitterMemory.cpp:2391-2398; target lane EmitDsSwizzleTargetLane
    // spirvEmitterMemoryHelpers.cpp:929-982; read as :49-63, inactive source -> 0)
    {
        let exec = 0xffff_fff0_ffff_ffffu64;
        let read = |t: usize| if exec >> t & 1 != 0 { src[t] } else { 0 };
        let rot = |mask: usize, delta: usize| move |l: usize| (l & !31) | ((l & 31) & mask) | (((l & 31) + delta) & 31 & !mask);
        // (control, name, source lane of l)
        type LaneMode = (u32, &'static str, Box<dyn Fn(usize) -> usize>);
        let modes: [LaneMode; 4] = [
            // quad permute 0x8000 | [3,2,1,0]: reverse each quad
            (0x801b, "quad reverse", Box::new(|l: usize| (l & !3) | (3 - (l & 3)))),
            // bit mask: and 0x1e, or 0, xor 1: swap neighbours within 32 lanes
            (0x041e, "bitmask swap pairs", Box::new(|l: usize| (l & !31) | (((l & 31) & 0x1e) ^ 1))),
            // rotate left by 4 keeping the low 2 bits
            (0xc083, "rotate left", Box::new(rot(3, 4))),
            // 0x400: rotate right by 4 = left by 28
            (0xc483, "rotate right", Box::new(rot(3, 28))),
        ];
        for (control, name, from) in modes {
            let want: Vec<u32> = (0..LANES).map(|l| if exec >> l & 1 == 0 { 0 } else { read(from(l)) }).collect();
            v.push(
                Case::new(format!("ds_swizzle_b32 {name}"), Class::CrossLane, "DsSwizzleB32", "frontend/translate/Memory.cpp:864-868; backend/spirv/spirvEmitterMemoryHelpers.cpp:929-982")
                    .asm_s(vec![format!("ds_swizzle_b32 v10, v1 offset:{control:#x}")])
                    .vin(1, src.clone())
                    .exec(exec)
                    .want(Expect::Vgpr(10, want, Cmp::Exact)),
            );
        }
    }
    // ds_permute_b32 (backend/spirv/spirvEmitterMemory.cpp:2400-2444: each lane reads src1 from the
    // unique active lane whose (address>>2)&31 equals its index in the half; 0 if none)
    {
        let addr: Vec<u32> = (0..LANES as u32).map(|l| ((((l & 31) * 3 + 1) & 31) | (l & 32)) * 4).collect();
        let exec = 0xffff_fff0_ffff_fff0u64;
        let want: Vec<u32> = (0..LANES)
            .map(|l| {
                if exec >> l & 1 == 0 {
                    return 0;
                }
                let target = (l & 31) as u32;
                let half = l & !31;
                let mut best = None;
                for (t, &a) in addr.iter().enumerate().skip(half).take(32) {
                    if exec >> t & 1 != 0 && ((a >> 2) & 31) == target {
                        best = Some(t);
                    }
                }
                match best { Some(t) => src[t], None => 0 }
            })
            .collect();
        v.push(
            Case::new("ds_permute_b32", Class::CrossLane, "DsPermuteB32", "backend/spirv/spirvEmitterMemory.cpp:2400-2444")
                .asm(&["ds_permute_b32 v10, v2, v1"])
                .vin(1, src.clone())
                .vin(2, addr)
                .exec(exec)
                .want(Expect::Vgpr(10, want, Cmp::Exact)),
        );
    }

    // ---- lane masks / EXEC ----
    let se = "frontend/translate/Control.cpp:48-89 (S_*_SAVEEXEC: saved = old EXEC words, EXEC = op(EXEC, src), SCC = EXEC != 0)";
    let start = 0xffff_0000_ffff_00ffu64;
    let srcm = 0x0f0f_f0f0_1234_5678u64;
    type Sx = (&'static str, &'static str, fn(u64, u64) -> u64);
    let sx: [Sx; 7] = [
        ("s_and_saveexec_b64", "SAndSaveexecB64", |e, s| e & s),
        ("s_or_saveexec_b64", "SOrSaveexecB64", |e, s| e | s),
        ("s_xor_saveexec_b64", "SXorSaveexecB64", |e, s| e ^ s),
        ("s_andn2_saveexec_b64", "SAndn2SaveexecB64", |e, s| s & !e),
        ("s_orn2_saveexec_b64", "SOrn2SaveexecB64", |e, s| s | !e),
        ("s_andn1_saveexec_b64", "SAndn1SaveexecB64", |e, s| !s & e),
        ("s_nand_saveexec_b64", "SNandSaveexecB64", |e, s| !(e & s)),
    ];
    for (n, op, model) in sx {
        let r = model(start, srcm);
        v.push(
            Case::new(format!("{n} from SGPR mask"), Class::LaneMask, op, se)
                .asm_s(vec![format!("{n} s[30:31], s[0:1]"), "s_cselect_b32 s40, 1, 0".into(), "v_mov_b32 v10, 1".into()])
                .user(0, srcm as u32)
                .user(1, (srcm >> 32) as u32)
                .exec(start)
                .want(Expect::Sgpr(30, start as u32))
                .want(Expect::Sgpr(31, (start >> 32) as u32))
                .want(Expect::Sgpr(40, u32::from(r != 0)))
                .want(Expect::Exec(r))
                .want(Expect::Vgpr(10, (0..LANES).map(|l| (r >> l & 1) as u32).collect(), Cmp::Exact)),
        );
    }
    // wave32-style saveexec on EXEC_LO in wave64 keeps EXEC_HI (Control.cpp:64-72)
    v.push(
        Case::new("s_and_saveexec_b32", Class::LaneMask, "SAndSaveexecB32", "frontend/translate/Control.cpp:64-72")
            .asm(&["s_and_saveexec_b32 s30, s0", "s_cselect_b32 s40, 1, 0"])
            .user(0, 0x0000_ff0f)
            .exec(start)
            .want(Expect::Sgpr(30, start as u32))
            .want(Expect::Sgpr(40, 1))
            .want(Expect::Exec((start & 0xffff_ffff_0000_0000) | (start & 0x0000_ff0f))),
    );
    let ml = "frontend/translate/Integer.cpp:74-130 (S_*_B64 mask logic: words and per-lane mask, SCC = result != 0)";
    for (n, op, model) in [
        ("s_and_b64", "SAndB64", (|a, b| a & b) as fn(u64, u64) -> u64),
        ("s_or_b64", "SOrB64", |a, b| a | b),
        ("s_andn2_b64", "SAndn2B64", |a, b| a & !b),
        ("s_nor_b64", "SNorB64", |a, b| !(a | b)),
        ("s_xor_b64", "SXorB64", |a, b| a ^ b),
    ] {
        // compare result in s[4:5] combined with EXEC, then written to EXEC
        let lanesel = 0x0000_ffff_ffff_0000u64; // v_cmp result (lanes 16..47)
        let r = model(start, lanesel & start);
        v.push(
            Case::new(format!("{n} exec, exec, cmp"), Class::LaneMask, op, ml)
                .asm_s(vec![
                    "v_cmp_gt_u32_e64 s[4:5], 48, v0".into(),
                    "v_cmp_lt_u32_e64 s[6:7], 15, v0".into(),
                    "s_and_b64 s[4:5], s[4:5], s[6:7]".into(),
                    format!("{n} exec, exec, s[4:5]"),
                    "s_cselect_b32 s40, 1, 0".into(),
                    "v_mov_b32 v10, 1".into(),
                ])
                .exec(start)
                .want(Expect::Exec(r))
                .want(Expect::Sgpr(40, u32::from(r != 0)))
                .want(Expect::Vgpr(10, (0..LANES).map(|l| (r >> l & 1) as u32).collect(), Cmp::Exact)),
        );
    }
    v.push(
        Case::new("s_bcnt1/s_ff1 of exec words", Class::LaneMask, "SFf1I32B64", "frontend/translate/Scalar.cpp:240-254 + Integer.cpp:211-235")
            .asm(&["s_bcnt1_i32_b64 s30, exec", "s_ff1_i32_b64 s31, exec", "s_flbit_i32_b64 s32, exec", "s_mov_b64 s[34:35], exec", "s_bcnt0_i32_b64 s33, s[34:35]"])
            .exec(0x0000_0f00_0000_0000)
            .want(Expect::Sgpr(30, 4))
            .want(Expect::Sgpr(31, 40))
            .want(Expect::Sgpr(32, 20))
            .want(Expect::Sgpr(33, 60)),
    );
    v.push(
        Case::new("v_cmp to SGPR then s_cselect_b64 exec", Class::LaneMask, "SCselectB64", "frontend/translate/Control.cpp:255-278 (per-lane mask selected with the words)")
            .asm(&["v_cmp_gt_u32_e64 s[4:5], 20, v0", "s_cmp_eq_u32 s0, 1", "s_cselect_b64 exec, s[4:5], s[2:3]", "v_mov_b32 v10, 7"])
            .user(0, 1)
            .user(2, 0xffff_ffff)
            .user(3, 0xffff_ffff)
            .want(Expect::Exec(0xf_ffff))
            .want(Expect::Vgpr(10, (0..LANES).map(|l| if l < 20 { 7 } else { 0 }).collect(), Cmp::Exact)),
    );
    // VCC as a mask after v_cmp_e32 under partial EXEC, consumed by v_cndmask (Translate.cpp:732-738)
    v.push(
        Case::new("v_cmp under partial EXEC: disabled lanes clear in VCC", Class::LaneMask, "VCmpNeU32", "frontend/translate/Translate.cpp:732-738")
            .asm(&["v_cmp_ne_u32 vcc, 0, v0"])
            .exec(0x00ff_00ff_00ff_00ff)
            .want(Expect::Vcc(0x00ff_00ff_00ff_00fe)),
    );

    // ---- control flow ----
    let cf = "frontend/translate/Translate.cpp:742-801 (branches are wave votes / SCC) + frontend/cfg/ShaderCFG.cpp (structurizer)";
    // if / else on a lane predicate (LLVM's lowering)
    v.push(
        Case::new("if/else via saveexec/xor/or", Class::ControlFlow, "SCbranchExecz", cf)
            .asm(&[
                "v_cmp_gt_u32 vcc, 10, v0",
                "s_and_saveexec_b64 s[4:5], vcc",
                "s_xor_b64 s[4:5], exec, s[4:5]",
                "s_cbranch_execz @ELSE",
                "v_mov_b32 v10, 1",
                "ELSE:",
                "s_or_saveexec_b64 s[4:5], s[4:5]",
                "s_xor_b64 exec, exec, s[4:5]",
                "s_cbranch_execz @END",
                "v_mov_b32 v10, 2",
                "END:",
                "s_or_b64 exec, exec, s[4:5]",
                "v_add_nc_u32 v11, 100, v10",
            ])
            .want(Expect::Vgpr(10, (0..LANES).map(|l| if l < 10 { 1 } else { 2 }).collect(), Cmp::Exact))
            .want(Expect::Vgpr(11, (0..LANES).map(|l| if l < 10 { 101 } else { 102 }).collect(), Cmp::Exact))
            .want(Expect::Exec(u64::MAX)),
    );
    // if with all lanes false: the body is skipped (execz)
    v.push(
        Case::new("if with no active lane", Class::ControlFlow, "SCbranchExecz", cf)
            .asm(&[
                "v_cmp_gt_u32 vcc, 0, v0",
                "s_and_saveexec_b64 s[4:5], vcc",
                "s_cbranch_execz @END",
                "v_mov_b32 v10, 5",
                "s_mov_b32 s30, 9",
                "END:",
                "s_or_b64 exec, exec, s[4:5]",
            ])
            .want(Expect::Vgpr(10, vec![0; LANES], Cmp::Exact))
            .want(Expect::Sgpr(30, 0)),
    );
    // per-lane trip counts: loop while any lane is active
    let trips: Vec<u32> = (0..LANES as u32).map(|l| 1 + l % 5).collect();
    v.push(
        Case::new("exec-masked loop (execnz back edge)", Class::ControlFlow, "SCbranchExecnz", cf)
            .asm(&[
                "s_mov_b64 s[4:5], exec",
                "v_mov_b32 v11, v1",
                "v_mov_b32 v10, 0",
                "LOOP:",
                "v_add_nc_u32 v10, 2, v10",
                "v_subrev_nc_u32 v11, 1, v11",
                "v_cmp_ne_u32 vcc, 0, v11",
                "s_and_b64 exec, exec, vcc",
                "s_cbranch_execnz @LOOP",
                "s_mov_b64 exec, s[4:5]",
            ])
            .vin(1, trips.clone())
            .want(Expect::Vgpr(10, trips.iter().map(|t| 2 * t).collect(), Cmp::Exact))
            .want(Expect::Vgpr(11, vec![0; LANES], Cmp::Exact))
            .want(Expect::Exec(u64::MAX)),
    );
    v.push(
        Case::new("exec-masked loop with execz break at the top", Class::ControlFlow, "SCbranchExecz", cf)
            .asm(&[
                "s_mov_b64 s[4:5], exec",
                "v_mov_b32 v11, v1",
                "v_mov_b32 v10, 0",
                "TOP:",
                "v_cmp_ne_u32 vcc, 0, v11",
                "s_and_b64 exec, exec, vcc",
                "s_cbranch_execz @DONE",
                "v_add_nc_u32 v10, v10, v0",
                "v_subrev_nc_u32 v11, 1, v11",
                "s_branch @TOP",
                "DONE:",
                "s_mov_b64 exec, s[4:5]",
            ])
            .vin(1, trips.clone())
            .want(Expect::Vgpr(10, (0..LANES).map(|l| trips[l] * l as u32).collect(), Cmp::Exact))
            .want(Expect::Exec(u64::MAX)),
    );
    // uniform counted loop with a nested lane-predicated if
    v.push(
        Case::new("uniform loop with nested masked if", Class::ControlFlow, "SCbranchScc1", cf)
            .asm(&[
                "s_mov_b32 s6, 0",
                "v_mov_b32 v10, 0",
                "L:",
                "v_cmp_gt_u32 vcc, s6, v0",
                "s_and_saveexec_b64 s[8:9], vcc",
                "s_cbranch_execz @SKIP",
                "v_add_nc_u32 v10, 1, v10",
                "SKIP:",
                "s_or_b64 exec, exec, s[8:9]",
                "s_add_u32 s6, s6, 1",
                "s_cmp_lt_u32 s6, 8",
                "s_cbranch_scc1 @L",
            ])
            .want(Expect::Vgpr(10, (0..LANES as u32).map(|l| 7u32.saturating_sub(l)).collect(), Cmp::Exact))
            .want(Expect::Sgpr(6, 8)),
    );
    // loop with a uniform early break (continue-like skip of the tail)
    v.push(
        Case::new("uniform loop with break and continue", Class::ControlFlow, "SCbranchScc0", cf)
            .asm(&[
                "s_mov_b32 s6, 0",
                "s_mov_b32 s7, 0",
                "L:",
                "s_add_u32 s6, s6, 1",
                "s_cmp_eq_u32 s6, 3",
                "s_cbranch_scc1 @L",
                "s_add_u32 s7, s7, s6",
                "s_cmp_lt_u32 s6, s0",
                "s_cbranch_scc0 @OUT",
                "s_branch @L",
                "OUT:",
                "v_mov_b32 v10, s7",
            ])
            .user(0, 6)
            .want(Expect::Sgpr(7, 1 + 2 + 4 + 5 + 6))
            .want(Expect::Vgpr(10, lanes(&[18]), Cmp::Exact)),
    );
    // vccz / vccnz on VCC computed under EXEC
    v.push(
        Case::new("s_cbranch_vccnz taken when any lane set", Class::ControlFlow, "SCbranchVccnz", cf)
            .asm(&["v_cmp_eq_u32 vcc, 63, v0", "s_cbranch_vccnz @T", "s_mov_b32 s30, 1", "s_branch @E", "T:", "s_mov_b32 s30, 2", "E:"])
            .want(Expect::Sgpr(30, 2)),
    );
    v.push(
        Case::new("s_cbranch_vccz with VCC masked to zero by EXEC", Class::ControlFlow, "SCbranchVccz", cf)
            .asm(&["v_cmp_eq_u32 vcc, 63, v0", "s_cbranch_vccz @T", "s_mov_b32 s30, 1", "s_branch @E", "T:", "s_mov_b32 s30, 2", "E:"])
            .exec(0x7fff_ffff_ffff_ffff)
            .want(Expect::Sgpr(30, 2)),
    );
    // computed-PC control flow: a constant target (s_getpc_b64 + immediate offset) is a known
    // block, so it lowers to a branch; the dynamic case stays refused (see tests/semantics.rs).
    let spc = "frontend/cfg/ShaderCFG.cpp:486-525 (ResolveSetpcTarget: getpc-relative constant target) + frontend/translate/Scalar.cpp:14 (S_SWAPPC_B64 stores the return PC)";
    v.push(
        Case::new("s_setpc_b64 to a constant target block", Class::ControlFlow, "SSetpcB64", spc)
            .asm(&[
                "s_getpc_b64 s[0:1]",
                "s_add_u32 s0, s0, 12",
                "s_setpc_b64 s0",
                "s_mov_b32 s30, 1",
                "s_mov_b32 s30, 2",
            ])
            .want(Expect::Sgpr(30, 2)),
    );
    v.push(
        Case::new("s_swappc_b64 to a constant target block", Class::ControlFlow, "SSwappcB64", spc)
            .asm(&[
                "s_getpc_b64 s[0:1]",
                "s_add_u32 s0, s0, 12",
                "s_swappc_b64 s[30:31], s[0:1]",
                "s_mov_b32 s32, 1",
                "s_mov_b32 s32, 2",
            ])
            .want(Expect::Sgpr(30, 12))
            .want(Expect::Sgpr(32, 2)),
    );
    v.extend(movrel_cases());
    v
}

/// SHCWAVE (GPU finding F6): V_MOVRELS/V_MOVRELD index every VGPR from the base up to the
/// highest register the program names; M0 past them reads v0 / writes nothing; EXEC-masked.
fn movrel_cases() -> Vec<Case> {
    let rs = "frontend/translate/Control.cpp:410-441 (V_MOVRELS: v[base+M0] up to the VGPR limit, v0 past it)";
    let rd = "frontend/translate/Control.cpp:443-468 (V_MOVRELD: v[base+M0] = S0 in EXEC lanes, up to the VGPR limit)";
    let lane: Vec<u32> = (0..LANES as u32).collect();
    let exec = 0xffff_0000_f0f0_ffffu64;
    let mut v = Vec::new();
    v.push(
        Case::new("v_movreld_b32 m0=20 under partial EXEC", Class::CrossLane, "VMovreldB32", rd)
            .asm(&["v_mov_b32 v30, 0", "s_mov_b32 m0, 20", "v_movreld_b32 v1, v0"])
            .exec(exec)
            .want(Expect::Vgpr(21, (0..LANES).map(|l| if exec >> l & 1 != 0 { l as u32 } else { 0 }).collect(), Cmp::Exact))
            .want(Expect::Vgpr(1, vec![0; LANES], Cmp::Exact)),
    );
    v.push(
        Case::new("v_movrels_b32 m0=18", Class::CrossLane, "VMovrelsB32", rs)
            .asm(&["v_add_nc_u32 v20, 7, v0", "s_mov_b32 m0, 18", "v_movrels_b32 v10, v2"])
            .want(Expect::Vgpr(10, lane.iter().map(|l| l + 7).collect(), Cmp::Exact)),
    );
    v.push(
        Case::new("v_movrels_b32 m0 past the VGPR limit reads v0", Class::CrossLane, "VMovrelsB32", rs)
            .asm(&["v_mov_b32 v5, 1", "s_mov_b32 m0, 40", "v_movrels_b32 v10, v2"])
            .want(Expect::Vgpr(10, lane.clone(), Cmp::Exact)),
    );
    v.push(
        Case::new("v_movreld_b32 in a uniform loop over 25 registers", Class::CrossLane, "VMovreldB32", rd)
            .asm(&[
                "s_mov_b32 s5, 0",
                "v_mov_b32 v30, 0",
                "L:",
                "s_mov_b32 m0, s5",
                "v_add_nc_u32 v31, s5, v0",
                "v_movreld_b32 v1, v31",
                "s_add_u32 s5, s5, 1",
                "s_cmp_lt_u32 s5, 25",
                "s_cbranch_scc1 @L",
                "s_mov_b32 m0, 19",
                "v_movrels_b32 v29, v1",
            ])
            .want(Expect::Vgpr(1, lane.clone(), Cmp::Exact))
            .want(Expect::Vgpr(17, lane.iter().map(|l| l + 16).collect(), Cmp::Exact))
            .want(Expect::Vgpr(25, lane.iter().map(|l| l + 24).collect(), Cmp::Exact))
            .want(Expect::Vgpr(29, lane.iter().map(|l| l + 19).collect(), Cmp::Exact)),
    );
    v
}
