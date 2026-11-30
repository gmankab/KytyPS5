// GPL-2.0-only. SALU tables: eight independent instructions per program (s0..s15 inputs, results
// in s30..s37), SCC after each captured with s_cselect_b32 into s40..s47.

use crate::harness::{Case, Class, Cmp, Expect, lanes};
use crate::model as m;

const P: &[u32] = &[0, 1, 2, 31, 32, 33, 0x7fff_ffff, 0x8000_0000, 0xffff_ffff, 0xffff_fffe, 0x1234_5678, 0x0010_0005];

type Model = fn(u32, u32, bool) -> (u32, Option<bool>);

/// `asm` uses {d}, {a}, {b} placeholders; model(a, b, scc_in) -> (result, scc_out or None if unchanged).
fn sop2(name: &str, op: &'static str, cite: &'static str, asm: &str, model: Model, scc_in: Option<bool>) -> Vec<Case> {
    let mut pairs = Vec::new();
    for &a in P {
        for &b in P {
            pairs.push((a, b));
        }
    }
    let mut out = Vec::new();
    for (ci, chunk) in pairs.chunks(8).enumerate() {
        let mut c = Case::new(format!("{name}#{ci}"), Class::Salu, op, cite);
        // the guest's initial SCC is undefined: always set it
        let scc0 = scc_in.unwrap_or(false);
        let mut scc = scc0;
        c = c.scc_in(scc0);
        let mut lines = Vec::new();
        let mut wants = Vec::new();
        for (i, &(a, b)) in chunk.iter().enumerate() {
            let (ra, rb, rd, rs) = (2 * i, 2 * i + 1, 30 + i, 40 + i);
            c = c.user(ra as u32, a).user(rb as u32, b);
            if i > 0 {
                // restore the SCC input before each instruction
                lines.push(format!("s_cmp_eq_u32 s{}, 1", crate::harness::S_SCC_IN));
                scc = scc0;
            }
            lines.push(asm.replace("{d}", &format!("s{rd}")).replace("{a}", &format!("s{ra}")).replace("{b}", &format!("s{rb}")));
            let (r, s) = model(a, b, scc);
            if let Some(s) = s {
                scc = s;
            }
            lines.push(format!("s_cselect_b32 s{rs}, 1, 0"));
            wants.push(Expect::Sgpr(rd as u32, r));
            wants.push(Expect::Sgpr(rs as u32, u32::from(scc)));
        }
        c = c.asm_s(lines);
        for w in wants {
            c = c.want(w);
        }
        out.push(c);
    }
    out
}

pub fn cases() -> Vec<Case> {
    let mut v = Vec::new();
    let ctl = "frontend/translate/Control.cpp:91-179";
    let si = "frontend/translate/Scalar.cpp:204-272 + Integer.cpp:132-166 (SimpleInteger: shift & 31, SCC = result != 0)";
    v.extend(sop2("s_and_b32", "SAndB32", si, "s_and_b32 {d}, {a}, {b}", |a, b, _| (a & b, Some(a & b != 0)), None));
    v.extend(sop2("s_or_b32", "SOrB32", si, "s_or_b32 {d}, {a}, {b}", |a, b, _| (a | b, Some(a | b != 0)), None));
    v.extend(sop2("s_xor_b32", "SXorB32", si, "s_xor_b32 {d}, {a}, {b}", |a, b, _| (a ^ b, Some(a ^ b != 0)), None));
    v.extend(sop2("s_andn2_b32", "SAndn2B32", "frontend/translate/Scalar.cpp:275-284", "s_andn2_b32 {d}, {a}, {b}", |a, b, _| (a & !b, Some(a & !b != 0)), None));
    v.extend(sop2("s_orn2_b32", "SOrn2B32", "frontend/translate/Scalar.cpp:275-284", "s_orn2_b32 {d}, {a}, {b}", |a, b, _| (a | !b, Some(a | !b != 0)), None));
    v.extend(sop2("s_nor_b32", "SNorB32", "frontend/translate/Scalar.cpp:275-284", "s_nor_b32 {d}, {a}, {b}", |a, b, _| (!(a | b), Some(!(a | b) != 0)), None));
    v.extend(sop2("s_nand_b32", "SNandB32", "frontend/translate/Scalar.cpp:275-284", "s_nand_b32 {d}, {a}, {b}", |a, b, _| (!(a & b), Some(!(a & b) != 0)), None));
    v.extend(sop2("s_xnor_b32", "SXnorB32", "frontend/translate/Scalar.cpp:275-284", "s_xnor_b32 {d}, {a}, {b}", |a, b, _| (!(a ^ b), Some(!(a ^ b) != 0)), None));
    v.extend(sop2("s_add_i32", "SAddI32", "frontend/translate/Control.cpp:149-160 (SCC = signed overflow)", "s_add_i32 {d}, {a}, {b}", |a, b, _| (a.wrapping_add(b), Some(m::s_add_i32_overflow(a, b, false))), None));
    v.extend(sop2("s_sub_i32", "SSubI32", "frontend/translate/Control.cpp:149-160", "s_sub_i32 {d}, {a}, {b}", |a, b, _| (a.wrapping_sub(b), Some(m::s_add_i32_overflow(a, b, true))), None));
    v.extend(sop2("s_add_u32", "SAddU32", ctl, "s_add_u32 {d}, {a}, {b}", |a, b, _| (a.wrapping_add(b), Some(a.checked_add(b).is_none())), None));
    v.extend(sop2("s_sub_u32", "SSubU32", ctl, "s_sub_u32 {d}, {a}, {b}", |a, b, _| (a.wrapping_sub(b), Some(b > a)), None));
    for scc in [false, true] {
        v.extend(sop2(&format!("s_addc_u32 scc={scc}"), "SAddcU32", ctl, "s_addc_u32 {d}, {a}, {b}", |a, b, s| {
            let r = u64::from(a) + u64::from(b) + u64::from(s);
            (r as u32, Some(r >> 32 != 0))
        }, Some(scc)));
        v.extend(sop2(&format!("s_subb_u32 scc={scc}"), "SSubbU32", ctl, "s_subb_u32 {d}, {a}, {b}", |a, b, s| {
            let r = i64::from(a) - i64::from(b) - i64::from(s);
            (r as u32, Some(r < 0))
        }, Some(scc)));
        v.extend(sop2(&format!("s_cselect_b32 scc={scc}"), "SCselectB32", "frontend/translate/Control.cpp:245-248", "s_cselect_b32 {d}, {a}, {b}", |a, b, s| (if s { a } else { b }, None), Some(scc)));
    }
    let mm = "frontend/translate/Control.cpp:173-179 (ScalarMinMax32: SCC = compare)";
    v.extend(sop2("s_min_u32", "SMinU32", mm, "s_min_u32 {d}, {a}, {b}", |a, b, _| (a.min(b), Some(a < b)), None));
    v.extend(sop2("s_max_u32", "SMaxU32", mm, "s_max_u32 {d}, {a}, {b}", |a, b, _| (a.max(b), Some(a > b)), None));
    v.extend(sop2("s_min_i32", "SMinI32", mm, "s_min_i32 {d}, {a}, {b}", |a, b, _| ((a as i32).min(b as i32) as u32, Some((a as i32) < (b as i32))), None));
    v.extend(sop2("s_max_i32", "SMaxI32", mm, "s_max_i32 {d}, {a}, {b}", |a, b, _| ((a as i32).max(b as i32) as u32, Some((a as i32) > (b as i32))), None));
    v.extend(sop2("s_lshl_b32", "SLshlB32", si, "s_lshl_b32 {d}, {a}, {b}", |a, b, _| (a << (b & 31), Some(a << (b & 31) != 0)), None));
    v.extend(sop2("s_lshr_b32", "SLshrB32", si, "s_lshr_b32 {d}, {a}, {b}", |a, b, _| (a >> (b & 31), Some(a >> (b & 31) != 0)), None));
    v.extend(sop2("s_ashr_i32", "SAshrI32", si, "s_ashr_i32 {d}, {a}, {b}", |a, b, _| {
        let r = ((a as i32) >> (b & 31)) as u32;
        (r, Some(r != 0))
    }, None));
    v.extend(sop2("s_mul_i32", "SMulI32", si, "s_mul_i32 {d}, {a}, {b}", |a, b, _| (a.wrapping_mul(b), None), None));
    v.extend(sop2("s_mul_hi_u32", "SMulHiU32", "frontend/translate/Scalar.cpp:200-203 + spirvEmitterAlu.cpp:40-55", "s_mul_hi_u32 {d}, {a}, {b}", |a, b, _| (((u64::from(a) * u64::from(b)) >> 32) as u32, None), None));
    v.extend(sop2("s_mul_hi_i32", "SMulHiI32", "frontend/translate/Scalar.cpp:200-203", "s_mul_hi_i32 {d}, {a}, {b}", |a, b, _| (((i64::from(a as i32) * i64::from(b as i32)) >> 32) as u32, None), None));
    v.extend(sop2("s_bfm_b32", "SBfmB32", "frontend/translate/Integer.cpp:404-414", "s_bfm_b32 {d}, {a}, {b}", |a, b, _| {
        let c = a & 31;
        let mask = if c == 0 { 0 } else { u32::MAX >> (32 - c) };
        (mask << (b & 31), None)
    }, None));
    v.extend(sop2("s_bfe_u32", "SBfeU32", "frontend/translate/Integer.cpp:426-440", "s_bfe_u32 {d}, {a}, {b}", |a, b, _| {
        let r = m::s_bfe(a, b, false);
        (r, Some(r != 0))
    }, None));
    v.extend(sop2("s_bfe_i32", "SBfeI32", "frontend/translate/Integer.cpp:426-440", "s_bfe_i32 {d}, {a}, {b}", |a, b, _| {
        let r = m::s_bfe(a, b, true);
        (r, Some(r != 0))
    }, None));
    for (n, op, sh) in [("s_lshl1_add_u32", "SLshl1AddU32", 1u32), ("s_lshl2_add_u32", "SLshl2AddU32", 2), ("s_lshl3_add_u32", "SLshl3AddU32", 3), ("s_lshl4_add_u32", "SLshl4AddU32", 4)] {
        let asm = format!("{n} {{d}}, {{a}}, {{b}}");
        let model: Model = match sh {
            1 => |a, b, _| ((a << 1).wrapping_add(b), Some((a << 1).checked_add(b).is_none() || a > u32::MAX >> 1)),
            2 => |a, b, _| ((a << 2).wrapping_add(b), Some((a << 2).checked_add(b).is_none() || a > u32::MAX >> 2)),
            3 => |a, b, _| ((a << 3).wrapping_add(b), Some((a << 3).checked_add(b).is_none() || a > u32::MAX >> 3)),
            _ => |a, b, _| ((a << 4).wrapping_add(b), Some((a << 4).checked_add(b).is_none() || a > u32::MAX >> 4)),
        };
        v.extend(sop2(n, op, "frontend/translate/Control.cpp:162-171", &asm, model, None));
    }
    v.extend(sop2("s_pack_ll_b32_b16", "SPackLlB32B16", "frontend/translate/Integer.cpp:590-597", "s_pack_ll_b32_b16 {d}, {a}, {b}", |a, b, _| ((a & 0xffff) | (b << 16), None), None));
    v.extend(sop2("s_pack_lh_b32_b16", "SPackLhB32B16", "frontend/translate/Integer.cpp:590-597", "s_pack_lh_b32_b16 {d}, {a}, {b}", |a, b, _| ((a & 0xffff) | (b & 0xffff_0000), None), None));
    v.extend(sop2("s_pack_hh_b32_b16", "SPackHhB32B16", "frontend/translate/Integer.cpp:590-597", "s_pack_hh_b32_b16 {d}, {a}, {b}", |a, b, _| ((a >> 16) | (b & 0xffff_0000), None), None));
    v.extend(sop2("s_absdiff_i32", "SAbsdiffI32", "frontend/translate/Control.cpp:142-147", "s_absdiff_i32 {d}, {a}, {b}", |a, b, _| {
        let r = (a.wrapping_sub(b) as i32).wrapping_abs() as u32;
        (r, Some(r != 0))
    }, None));
    // compares: SCC only (Scalar.cpp:120-157); reuse sop2 with {d} unused via s_cmp form
    type C = (&'static str, &'static str, fn(u32, u32) -> bool);
    let cmps: [C; 10] = [
        ("eq_u32", "SCmpEqU32", |a, b| a == b),
        ("lg_u32", "SCmpLgU32", |a, b| a != b),
        ("gt_u32", "SCmpGtU32", |a, b| a > b),
        ("ge_u32", "SCmpGeU32", |a, b| a >= b),
        ("lt_u32", "SCmpLtU32", |a, b| a < b),
        ("le_u32", "SCmpLeU32", |a, b| a <= b),
        ("gt_i32", "SCmpGtI32", |a, b| (a as i32) > (b as i32)),
        ("ge_i32", "SCmpGeI32", |a, b| (a as i32) >= (b as i32)),
        ("lt_i32", "SCmpLtI32", |a, b| (a as i32) < (b as i32)),
        ("le_i32", "SCmpLeI32", |a, b| (a as i32) <= (b as i32)),
    ];
    for (n, op, model) in cmps {
        let mut pairs = Vec::new();
        for &a in P {
            for &b in P {
                pairs.push((a, b));
            }
        }
        for (ci, chunk) in pairs.chunks(8).enumerate().take(6) {
            let mut c = Case::new(format!("s_cmp_{n}#{ci}"), Class::Salu, op, "frontend/translate/Scalar.cpp:120-157");
            let mut lines = Vec::new();
            for (i, &(a, b)) in chunk.iter().enumerate() {
                c = c.user(2 * i as u32, a).user(2 * i as u32 + 1, b);
                lines.push(format!("s_cmp_{n} s{}, s{}", 2 * i, 2 * i + 1));
                lines.push(format!("s_cselect_b32 s{}, 1, 0", 40 + i));
                c = c.want(Expect::Sgpr(40 + i as u32, u32::from(model(a, b))));
            }
            v.push(c.asm_s(lines));
        }
    }
    // SOP1
    type U = (&'static str, &'static str, &'static str, fn(u32) -> (u32, Option<bool>));
    let sop1: [U; 11] = [
        ("s_not_b32", "SNotB32", si, |a| (!a, Some(!a != 0))),
        ("s_brev_b32", "SBrevB32", si, |a| (a.reverse_bits(), None)),
        ("s_bcnt1_i32_b32", "SBcnt1I32B32", si, |a| (a.count_ones(), Some(a != 0))),
        ("s_bcnt0_i32_b32", "SBcnt0I32B32", "frontend/translate/Scalar.cpp:225-236", |a| (a.count_zeros(), Some(a != u32::MAX))),
        ("s_ff1_i32_b32", "SFf1I32B32", "frontend/translate/Scalar.cpp:255-257 (FindILsb, ~0 for 0)", |a| (m::ffbl(a), None)),
        ("s_ff0_i32_b32", "SFf0I32B32", "frontend/translate/Scalar.cpp:225-236", |a| (m::ffbl(!a), None)),
        ("s_flbit_i32_b32", "SFlbitI32B32", "frontend/translate/Scalar.cpp:287 (V_FFBH_32 unsigned)", |a| (m::ffbh_u(a), None)),
        ("s_flbit_i32", "SFlbitI32", "frontend/translate/Scalar.cpp:289 (V_FFBH_32 signed)", |a| (m::ffbh_i(a), None)),
        ("s_sext_i32_i8", "SSextI32I8", "frontend/translate/Scalar.cpp:189-196 (SCC unchanged)", |a| (a as u8 as i8 as i32 as u32, None)),
        ("s_sext_i32_i16", "SSextI32I16", "frontend/translate/Scalar.cpp:189-196", |a| (a as u16 as i16 as i32 as u32, None)),
        ("s_abs_i32", "SAbsI32", "frontend/translate/Scalar.cpp:187-188 (GLSL SAbs, SCC = result != 0)", |a| {
            let r = (a as i32).wrapping_abs() as u32;
            (r, Some(r != 0))
        }),
    ];
    for (n, op, cite, model) in sop1 {
        for (ci, chunk) in P.chunks(6).enumerate() {
            let mut c = Case::new(format!("{n}#{ci}"), Class::Salu, op, cite).scc_in(true);
            let mut lines = Vec::new();
            for (i, &a) in chunk.iter().enumerate() {
                c = c.user(i as u32, a);
                lines.push(format!("s_cmp_eq_u32 s{}, 1", crate::harness::S_SCC_IN));
                lines.push(format!("{n} s{}, s{i}", 30 + i));
                lines.push(format!("s_cselect_b32 s{}, 1, 0", 40 + i));
                let (r, s) = model(a);
                c = c.want(Expect::Sgpr(30 + i as u32, r)).want(Expect::Sgpr(40 + i as u32, u32::from(s.unwrap_or(true))));
            }
            v.push(c.asm_s(lines));
        }
    }
    // bit compare (Integer.cpp:512-518)
    {
        let mut c = Case::new("s_bitcmp1_b32 / s_bitcmp0_b32", Class::Salu, "SBitcmp1B32", "frontend/translate/Integer.cpp:512-518 (offset & 31)").user(0, 0x8000_0005);
        let mut lines = Vec::new();
        for (i, off) in [0u32, 1, 2, 31, 32, 33].into_iter().enumerate() {
            c = c.user(1 + i as u32, off);
            lines.push(format!("s_bitcmp1_b32 s0, s{}", 1 + i));
            lines.push(format!("s_cselect_b32 s{}, 1, 0", 40 + i));
            c = c.want(Expect::Sgpr(40 + i as u32, 0x8000_0005 >> (off & 31) & 1));
        }
        lines.push("s_bitcmp0_b32 s0, s2".into());
        lines.push("s_cselect_b32 s47, 1, 0".into());
        v.push(c.asm_s(lines).want(Expect::Sgpr(47, 1)));
    }
    // literal / inline constants and s_movk
    v.push(
        Case::new("s_movk_i32 / literals", Class::Salu, "SMovkI32", "frontend/translate/Scalar.cpp:8-9 (MOV_B32; SIMM16 sign-extended)")
            .asm(&["s_movk_i32 s30, 0x8001", "s_movk_i32 s31, 0x7fff", "s_mov_b32 s32, 0x12345678", "s_mov_b32 s33, -16", "s_mov_b32 s34, 0.5", "s_mov_b32 s35, -4.0"])
            .want(Expect::Sgpr(30, 0xffff_8001))
            .want(Expect::Sgpr(31, 0x7fff))
            .want(Expect::Sgpr(32, 0x1234_5678))
            .want(Expect::Sgpr(33, 0xffff_fff0))
            .want(Expect::Sgpr(34, 0x3f00_0000))
            .want(Expect::Sgpr(35, 0xc080_0000)),
    );
    // 64-bit scalar shifts and selects
    v.push(
        Case::new("s_lshl_b64 / s_lshr_b64", Class::Salu, "SLshlB64", "frontend/translate/Scalar.cpp:267-272 + spirvEmitterInstructions.h:76-87 (count & 63)")
            .user(0, 0x8000_0001)
            .user(1, 0x0000_0003)
            .user(2, 33)
            .user(3, 65)
            .asm(&["s_lshl_b64 s[30:31], s[0:1], s2", "s_lshr_b64 s[32:33], s[0:1], s3", "s_cselect_b32 s40, 1, 0"])
            .want(Expect::Sgpr(30, 0))
            .want(Expect::Sgpr(31, 0x0000_0002))
            .want(Expect::Sgpr(32, 0xc000_0000))
            .want(Expect::Sgpr(33, 0x0000_0001))
            .want(Expect::Sgpr(40, 1)),
    );
    v.push(
        Case::new("s_cselect_b64", Class::Salu, "SCselectB64", "frontend/translate/Control.cpp:255-278")
            .user(0, 0x1111_1111)
            .user(1, 0x2222_2222)
            .user(2, 0x3333_3333)
            .user(3, 0x4444_4444)
            .user(4, 1)
            .asm(&["s_cmp_eq_u32 s4, 1", "s_cselect_b64 s[30:31], s[0:1], s[2:3]", "s_cmp_eq_u32 s4, 0", "s_cselect_b64 s[32:33], s[0:1], s[2:3]"])
            .want(Expect::Sgpr(30, 0x1111_1111))
            .want(Expect::Sgpr(31, 0x2222_2222))
            .want(Expect::Sgpr(32, 0x3333_3333))
            .want(Expect::Sgpr(33, 0x4444_4444)),
    );
    v.push(
        Case::new("s_bfe_u64", Class::Salu, "SBfeU64", "frontend/translate/Integer.cpp:442-458")
            .user(0, 0xdead_beef)
            .user(1, 0x0123_4567)
            .user(2, (40 << 16) | 20)
            .asm(&["s_bfe_u64 s[30:31], s[0:1], s2"])
            .want(Expect::Sgpr(30, ((0x0123_4567_dead_beefu64 >> 20) & ((1u64 << 40) - 1)) as u32))
            .want(Expect::Sgpr(31, (((0x0123_4567_dead_beefu64 >> 20) & ((1u64 << 40) - 1)) >> 32) as u32)),
    );
    v.push(
        Case::new("s_bfm_b64", Class::Salu, "SBfmB64", "frontend/translate/Integer.cpp:416-424")
            .user(0, 40)
            .user(1, 8)
            .asm(&["s_bfm_b64 s[30:31], s0, s1"])
            .want(Expect::Sgpr(30, (((1u64 << 40) - 1) << 8) as u32))
            .want(Expect::Sgpr(31, ((((1u64 << 40) - 1) << 8) >> 32) as u32)),
    );
    // S_TTRACEDATA: Void trace-data op, no GPR/SCC/EXEC write -> lowers to nothing, state unchanged
    v.push(
        Case::new("s_ttracedata", Class::Salu, "STtracedata", "frontend/translate/Control.cpp:195-196 (TtraceData is Void; no GPR/SCC/EXEC write)")
            .vin(10, lanes(&[0x1234_5678]))
            .scc_in(true)
            .asm(&["s_ttracedata 0"])
            .want(Expect::Vgpr(10, lanes(&[0x1234_5678]), Cmp::Exact))
            .want(Expect::Scc(true)),
    );
    v
}
