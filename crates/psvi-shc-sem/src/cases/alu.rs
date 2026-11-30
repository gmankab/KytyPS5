// GPL-2.0-only. VALU float / integer / conversion / compare tables.

use super::valu;
use crate::harness::{Case, Class, Cmp, Expect, LANES};
use crate::model::{self as m, F32_EDGES, FCmp, INT_EDGES, b, f};

const FE: &[u32] = &F32_EDGES;
const IE: &[u32] = &INT_EDGES;
/// small shift / offset / count values incl. >= 32
const SH: &[u32] = &[0, 1, 4, 15, 16, 31, 32, 33, 63, 64, 0xffff_ffff, 0x8000_0001];
/// moderate finite floats for fused/accumulate tests (no NaN/inf so the add order shows)
const FM: &[u32] = &[
    0x3f80_0000, 0xbf80_0000, 0x3f80_1000, 0x3a80_0000, 0xc2c8_0000, 0x4049_0fdb, 0x0000_0001, 0x8000_0000,
    0x7f7f_ffff, 0x3eaa_aaab, 0x7fc0_0000, 0xff80_0000,
];

fn fv(name: &str, op: &'static str, cite: &'static str, asm: &str, srcs: &[u32], dst: u32, pools: &[&[u32]], runs: usize, cmp: Cmp, model: &dyn Fn(&[u32], usize) -> u32) -> Vec<Case> {
    valu(name, Class::ValuFloat, op, cite, asm, srcs, dst, pools, runs, cmp, model)
}

fn iv(name: &str, op: &'static str, cite: &'static str, asm: &str, srcs: &[u32], dst: u32, pools: &[&[u32]], runs: usize, model: &dyn Fn(&[u32], usize) -> u32) -> Vec<Case> {
    valu(name, Class::ValuInt, op, cite, asm, srcs, dst, pools, runs, Cmp::Exact, model)
}

fn cv(name: &str, op: &'static str, cite: &'static str, asm: &str, srcs: &[u32], dst: u32, pools: &[&[u32]], runs: usize, cmp: Cmp, model: &dyn Fn(&[u32], usize) -> u32) -> Vec<Case> {
    valu(name, Class::Convert, op, cite, asm, srcs, dst, pools, runs, cmp, model)
}

fn ldexp(x: u32, e: u32) -> u32 {
    let e = (e as i32).clamp(-400, 400);
    let v = f(x) as f64 * 2f64.powi(e);
    b(v as f32)
}

/// V_FREXP_MANT_F32 (frontend/translate/Float.cpp:171-189).
fn frexp_mant(bits: u32) -> u32 {
    let exponent = (bits >> 23) & 0xff;
    let mant = bits & 0x7f_ffff;
    let sign = bits & 0x8000_0000;
    let base = sign | 0x3f00_0000;
    if exponent == 0xff {
        return bits;
    }
    if exponent != 0 {
        return base | mant;
    }
    if mant == 0 {
        return bits;
    }
    let msb = 31 - mant.leading_zeros();
    base | ((mant << (23 - msb)) & 0x7f_ffff)
}

/// V_FREXP_EXP_I32_F32 (frontend/translate/Convert.cpp:72-88).
fn frexp_exp(bits: u32) -> u32 {
    let exponent = (bits >> 23) & 0xff;
    let mant = bits & 0x7f_ffff;
    if exponent == 0xff {
        return 0;
    }
    if exponent != 0 {
        return exponent.wrapping_sub(126);
    }
    if mant == 0 {
        return 0;
    }
    (31 - mant.leading_zeros()).wrapping_sub(148)
}

pub fn float_cases() -> Vec<Case> {
    let mut v = Vec::new();
    let vf = "frontend/translate/Vector.cpp:486-508 (FPAdd32/FPSub32/FPMul32: OpFAdd/OpFSub/OpFMul)";
    v.extend(fv("v_mul_f32", "VMulF32", vf, "v_mul_f32 v10, v1, v2", &[1, 2], 10, &[FE, FE], 16, Cmp::NanAny, &|i, _| b(f(i[0]) * f(i[1]))));
    v.extend(fv("v_add_f32", "VAddF32", vf, "v_add_f32 v10, v1, v2", &[1, 2], 10, &[FE, FE], 16, Cmp::NanAny, &|i, _| b(f(i[0]) + f(i[1]))));
    v.extend(fv("v_sub_f32", "VSubF32", vf, "v_sub_f32 v10, v1, v2", &[1, 2], 10, &[FE, FE], 4, Cmp::NanAny, &|i, _| b(f(i[0]) - f(i[1]))));
    v.extend(fv("v_subrev_f32", "VSubrevF32", vf, "v_subrev_f32 v10, v1, v2", &[1, 2], 10, &[FE, FE], 4, Cmp::NanAny, &|i, _| b(f(i[1]) - f(i[0]))));
    let mm = "backend/spirv/spirvEmitterAluHelpers.cpp:96-113 (EmitMinMaxF32: NaN source -> other source, -0 < +0, exact bits)";
    v.extend(fv("v_max_f32", "VMaxF32", mm, "v_max_f32 v10, v1, v2", &[1, 2], 10, &[FE, FE], 16, Cmp::Exact, &|i, _| m::fminmax(i[0], i[1], true)));
    v.extend(fv("v_min_f32", "VMinF32", mm, "v_min_f32 v10, v1, v2", &[1, 2], 10, &[FE, FE], 16, Cmp::Exact, &|i, _| m::fminmax(i[0], i[1], false)));
    let mad = "backend/spirv/spirvEmitterAlu.cpp:207-220 (EmitFPMad32: mul then add, two roundings)";
    v.extend(fv("v_mac_f32", "VMacF32", mad, "v_mac_f32 v3, v1, v2", &[1, 2, 3], 3, &[FM, FM, FM], 4, Cmp::NanAny, &|i, _| b(f(i[0]) * f(i[1]) + f(i[2]))));
    v.extend(fv("v_mad_f32", "VMadF32", mad, "v_mad_f32 v10, v1, v2, v3", &[1, 2, 3], 10, &[FM, FM, FM], 4, Cmp::NanAny, &|i, _| b(f(i[0]) * f(i[1]) + f(i[2]))));
    v.extend(fv("v_madmk_f32", "VMadmkF32", mad, "v_madmk_f32 v10, v1, 0x40400000, v2", &[1, 2], 10, &[FM, FM], 3, Cmp::NanAny, &|i, _| b(f(i[0]) * 3.0 + f(i[1]))));
    v.extend(fv("v_madak_f32", "VMadakF32", mad, "v_madak_f32 v10, v1, v2, 0x40400000", &[1, 2], 10, &[FM, FM], 3, Cmp::NanAny, &|i, _| b(f(i[0]) * f(i[1]) + 3.0)));
    let fma = "backend/spirv/spirvEmitterAlu.cpp:201-205 (EmitFPFma32: GLSL Fma, one rounding)";
    v.extend(fv("v_fma_f32", "VFmaF32", fma, "v_fma_f32 v10, v1, v2, v3", &[1, 2, 3], 10, &[FM, FM, FM], 4, Cmp::NanAny, &|i, _| b(f(i[0]).mul_add(f(i[1]), f(i[2])))));
    v.extend(fv("v_fmac_f32", "VFmacF32", fma, "v_fmac_f32 v3, v1, v2", &[1, 2, 3], 3, &[FM, FM, FM], 2, Cmp::NanAny, &|i, _| b(f(i[0]).mul_add(f(i[1]), f(i[2])))));
    v.extend(fv("v_fmaak_f32", "VFmaakF32", fma, "v_fmaak_f32 v10, v1, v2, 0x40400000", &[1, 2], 10, &[FM, FM], 2, Cmp::NanAny, &|i, _| b(f(i[0]).mul_add(f(i[1]), 3.0))));
    v.extend(fv("v_fmamk_f32", "VFmamkF32", fma, "v_fmamk_f32 v10, v1, 0x40400000, v2", &[1, 2], 10, &[FM, FM], 2, Cmp::NanAny, &|i, _| b(f(i[0]).mul_add(3.0, f(i[1])))));
    // source and output modifiers (frontend/translate/Translate.cpp:365-379 ApplyF32ResultModifiers;
    // clamp is NClamp: NaN -> 0, spirvEmitterAlu.cpp:291-295)
    let modc = "frontend/translate/Translate.cpp:365-379 + backend/spirv/spirvEmitterAlu.cpp:291-295 (omod, clamp = NClamp, NaN -> 0)";
    v.extend(fv("v_add_f32_e64 neg/abs", "VAddF32", vf, "v_add_f32_e64 v10, -v1, |v2|", &[1, 2], 10, &[FE, FE], 4, Cmp::NanAny, &|i, _| b(-f(i[0]) + f(i[1]).abs())));
    v.extend(fv("v_mul_f32_e64 clamp", "VMulF32", modc, "v_mul_f32_e64 v10, v1, v2 clamp", &[1, 2], 10, &[FE, FE], 4, Cmp::NanAny, &|i, _| m::saturate(b(f(i[0]) * f(i[1])))));
    v.extend(fv("v_mul_f32_e64 mul:2", "VMulF32", modc, "v_mul_f32_e64 v10, v1, v2 mul:2", &[1, 2], 10, &[FE, FE], 2, Cmp::NanAny, &|i, _| b(f(i[0]) * f(i[1]) * 2.0)));
    v.extend(fv("v_add_f32_e64 div:2", "VAddF32", modc, "v_add_f32_e64 v10, v1, v2 div:2", &[1, 2], 10, &[FE, FE], 2, Cmp::NanAny, &|i, _| b((f(i[0]) + f(i[1])) * 0.5)));
    // ModeSemantics::Hardware (IEEE mode assumed): the output modifier is not applied (LLVM AMDGPU
    // documentation; the reference ignores MODE and applies it)
    let hw = "ModeSemantics::Hardware: omod ignored under IEEE_MODE (reference: Translate.cpp:365-379 applies it)";
    for c in fv("v_mul_f32_e64 mul:2 hardware mode", "VMulF32", hw, "v_mul_f32_e64 v10, v1, v2 mul:2", &[1, 2], 10, &[FE, FE], 2, Cmp::NanAny, &|i, _| b(f(i[0]) * f(i[1]))) {
        v.push(c.mode(psvi_shc_ir::ModeSemantics::Hardware));
    }
    for c in fv("v_add_f32_e64 div:2 hardware mode", "VAddF32", hw, "v_add_f32_e64 v10, v1, v2 div:2", &[1, 2], 10, &[FE, FE], 2, Cmp::NanAny, &|i, _| b(f(i[0]) + f(i[1]))) {
        v.push(c.mode(psvi_shc_ir::ModeSemantics::Hardware));
    }
    // ModeSemantics::Hardware: V_CVT_RPI_I32_F32 rounds half up exactly (XREF D2)
    let rpi_exact = |x: u32| -> u32 {
        let v = f(x);
        if v.is_nan() {
            return 0;
        }
        let fl = v.floor();
        let r = if v - fl >= 0.5 { fl + 1.0 } else { fl };
        m::cvt_f32_to_int(b(r), true)
    };
    let rpi_pool: &[u32] = &[0x3effffff, 0x4b000001, 0x4b000003, 0x3fc00000, 0xbfc00000, 0x40200000, 0xc0200000, 0x3f000000, 0x7fc00000, 0x00000000];
    for c in cv("v_cvt_rpi_i32_f32 hardware mode", "VCvtRpiI32F32", "ModeSemantics::Hardware: exact round-half-up (reference Convert.cpp:59-64 floor(x+0.5) in f32)", "v_cvt_rpi_i32_f32 v10, v1", &[1], 10, &[rpi_pool], 1, Cmp::Exact, &|i, _| rpi_exact(i[0])) {
        v.push(c.mode(psvi_shc_ir::ModeSemantics::Hardware));
    }
    v.extend(fv("v_max_f32_e64 clamp", "VMaxF32", modc, "v_max_f32_e64 v10, v1, v2 clamp", &[1, 2], 10, &[FE, FE], 4, Cmp::NanAny, &|i, _| m::saturate(m::fminmax(i[0], i[1], true))));
    let m3 = "backend/spirv/spirvEmitterAlu.cpp:57-59 (EmitFMinMax3: cascaded EmitMinMaxF32Value)";
    v.extend(fv("v_max3_f32", "VMax3F32", m3, "v_max3_f32 v10, v1, v2, v3", &[1, 2, 3], 10, &[FE, FE, FE], 4, Cmp::Exact, &|i, _| m::fminmax3(i[0], i[1], i[2], true)));
    v.extend(fv("v_min3_f32", "VMin3F32", m3, "v_min3_f32 v10, v1, v2, v3", &[1, 2, 3], 10, &[FE, FE, FE], 4, Cmp::Exact, &|i, _| m::fminmax3(i[0], i[1], i[2], false)));
    v.extend(fv("v_med3_f32", "VMed3F32", "backend/spirv/spirvEmitterAluHelpers.cpp:136-161 (EmitFPMedTri32)", "v_med3_f32 v10, v1, v2, v3", &[1, 2, 3], 10, &[FE, FE, FE], 4, Cmp::Exact, &|i, _| m::fmed3(i[0], i[1], i[2])));
    v.extend(fv("v_rcp_f32", "VRcpF32", "backend/spirv/spirvEmitterAlu.cpp:355-358 (1/flush(x))", "v_rcp_f32 v10, v1", &[1], 10, &[FE], 1, Cmp::Ulp(1), &|i, _| m::rcp(i[0])));
    v.extend(fv("v_rsq_f32", "VRsqF32", "backend/spirv/spirvEmitterAlu.cpp:370-373 (InverseSqrt(flush(x)))", "v_rsq_f32 v10, v1", &[1], 10, &[FE], 1, Cmp::Ulp(2), &|i, _| m::rsq(i[0])));
    v.extend(fv("v_sqrt_f32", "VSqrtF32", "backend/spirv/spirvEmitterAlu.cpp:375-378 (Sqrt(flush(x)))", "v_sqrt_f32 v10, v1", &[1], 10, &[FE], 1, Cmp::Ulp(1), &|i, _| m::sqrt(i[0])));
    v.extend(fv("v_exp_f32", "VExpF32", "backend/spirv/spirvEmitterAlu.cpp:380-383 (Exp2)", "v_exp_f32 v10, v1", &[1], 10, &[FE], 1, Cmp::Ulp(2), &|i, _| m::exp2(i[0])));
    v.extend(fv("v_log_f32", "VLogF32", "backend/spirv/spirvEmitterAlu.cpp:385-388 (Log2(flush(x)))", "v_log_f32 v10, v1", &[1], 10, &[FE], 1, Cmp::Ulp(2), &|i, _| m::log2(i[0])));
    let trig = "backend/spirv/spirvEmitterAlu.cpp:395-405 + spirvEmitterAluHelpers.cpp:177-191 (input in revolutions: sin(fract(x)*2pi))";
    v.extend(fv("v_sin_f32", "VSinF32", trig, "v_sin_f32 v10, v1", &[1], 10, &[FE], 1, Cmp::Ulp(4), &|i, _| m::sin(i[0])));
    v.extend(fv("v_cos_f32", "VCosF32", trig, "v_cos_f32 v10, v1", &[1], 10, &[FE], 1, Cmp::Ulp(4), &|i, _| m::cos(i[0])));
    let rnd = "backend/spirv/spirvEmitterInstructions.h:200-208 (GLSL Floor/Ceil/Trunc/RoundEven)";
    v.extend(fv("v_trunc_f32", "VTruncF32", rnd, "v_trunc_f32 v10, v1", &[1], 10, &[FE], 1, Cmp::NanAny, &|i, _| b(f(i[0]).trunc())));
    v.extend(fv("v_floor_f32", "VFloorF32", rnd, "v_floor_f32 v10, v1", &[1], 10, &[FE], 1, Cmp::NanAny, &|i, _| b(f(i[0]).floor())));
    v.extend(fv("v_ceil_f32", "VCeilF32", rnd, "v_ceil_f32 v10, v1", &[1], 10, &[FE], 1, Cmp::NanAny, &|i, _| b(f(i[0]).ceil())));
    v.extend(fv("v_rndne_f32", "VRndneF32", rnd, "v_rndne_f32 v10, v1", &[1], 10, &[FE], 1, Cmp::NanAny, &|i, _| b(f(i[0]).round_ties_even())));
    v.extend(fv("v_fract_f32", "VFractF32", "frontend/translate/Float.cpp:122-147 (fract clamped below 1.0)", "v_fract_f32 v10, v1", &[1], 10, &[FE], 1, Cmp::NanAny, &|i, _| m::fract(i[0])));
    let tiny_neg: &[u32] = &[0xb380_0000, 0xa000_0000, 0x8000_0001, 0xbf80_0001, 0x3f7f_ffff, 0xc120_0001];
    v.extend(fv("v_fract_f32 tiny negative", "VFractF32", "frontend/translate/Float.cpp:122-147", "v_fract_f32 v10, v1", &[1], 10, &[tiny_neg], 1, Cmp::NanAny, &|i, _| m::fract(i[0])));
    let exps: &[u32] = &[0, 1, 0xffff_ffff, 127, 128, 0xffff_ff80, 200, 0xffff_ff00];
    v.extend(fv("v_ldexp_f32", "VLdexpF32", "frontend/translate/Vector.cpp:496 + spirvEmitterAlu.cpp:390-393 (GLSL Ldexp)", "v_ldexp_f32 v10, v1, v2", &[1, 2], 10, &[FE, exps], 4, Cmp::NanAny, &|i, _| ldexp(i[0], i[1])));
    v.extend(fv("v_frexp_mant_f32", "VFrexpMantF32", "frontend/translate/Float.cpp:171-189", "v_frexp_mant_f32 v10, v1", &[1], 10, &[FE], 1, Cmp::NanAny, &|i, _| frexp_mant(i[0])));
    v.extend(fv("v_frexp_exp_i32_f32", "VFrexpExpI32F32", "frontend/translate/Convert.cpp:72-88", "v_frexp_exp_i32_f32 v10, v1", &[1], 10, &[FE], 1, Cmp::Exact, &|i, _| frexp_exp(i[0])));
    v.extend(fv("v_rcp_iflag_f32", "VRcpIflagF32", "backend/spirv/spirvEmitterAlu.cpp:365-368 (1/x, no flush)", "v_rcp_iflag_f32 v10, v1", &[1], 10, &[FE], 1, Cmp::Ulp(1), &|i, _| b(1.0 / f(i[0]))));
    v
}

pub fn int_cases() -> Vec<Case> {
    let mut v = Vec::new();
    let si = "frontend/translate/Vector.cpp:515-599 (SimpleInteger)";
    v.extend(iv("v_add_nc_u32", "VAddNcU32", si, "v_add_nc_u32 v10, v1, v2", &[1, 2], 10, &[IE, IE], 9, &|i, _| i[0].wrapping_add(i[1])));
    v.extend(iv("v_sub_nc_u32", "VSubNcU32", si, "v_sub_nc_u32 v10, v1, v2", &[1, 2], 10, &[IE, IE], 3, &|i, _| i[0].wrapping_sub(i[1])));
    v.extend(iv("v_subrev_nc_u32", "VSubrevNcU32", si, "v_subrev_nc_u32 v10, v1, v2", &[1, 2], 10, &[IE, IE], 3, &|i, _| i[1].wrapping_sub(i[0])));
    v.extend(iv("v_mul_lo_u32", "VMulLoU32", si, "v_mul_lo_u32 v10, v1, v2", &[1, 2], 10, &[IE, IE], 3, &|i, _| i[0].wrapping_mul(i[1])));
    let mh = "frontend/translate/Vector.cpp:518-521 + backend/spirv/spirvEmitterAlu.cpp:40-55 (OpUMulExtended/OpSMulExtended high word)";
    v.extend(iv("v_mul_hi_u32", "VMulHiU32", mh, "v_mul_hi_u32 v10, v1, v2", &[1, 2], 10, &[IE, IE], 3, &|i, _| ((u64::from(i[0]) * u64::from(i[1])) >> 32) as u32));
    v.extend(iv("v_mul_hi_i32", "VMulHiI32", mh, "v_mul_hi_i32 v10, v1, v2", &[1, 2], 10, &[IE, IE], 3, &|i, _| ((i64::from(i[0] as i32) * i64::from(i[1] as i32)) >> 32) as u32));
    let i24 = "frontend/translate/Integer.cpp:256-271 (Integer24: 24-bit extract, then multiply)";
    let p24: &[u32] = &[0, 1, 0x00ff_ffff, 0x0080_0000, 0x0100_0001, 0xff80_0000, 0x7fff_ffff, 0xffff_ffff, 0x1234_5678, 3];
    v.extend(iv("v_mul_u32_u24", "VMulU32U24", i24, "v_mul_u32_u24 v10, v1, v2", &[1, 2], 10, &[p24, p24], 2, &|i, _| m::mul24(i[0], i[1], false, false)));
    v.extend(iv("v_mul_i32_i24", "VMulI32I24", i24, "v_mul_i32_i24 v10, v1, v2", &[1, 2], 10, &[p24, p24], 2, &|i, _| m::mul24(i[0], i[1], true, false)));
    v.extend(iv("v_mul_hi_u32_u24", "VMulHiU32U24", i24, "v_mul_hi_u32_u24 v10, v1, v2", &[1, 2], 10, &[p24, p24], 2, &|i, _| m::mul24(i[0], i[1], false, true)));
    v.extend(iv("v_mul_hi_i32_i24", "VMulHiI32I24", i24, "v_mul_hi_i32_i24 v10, v1, v2", &[1, 2], 10, &[p24, p24], 2, &|i, _| m::mul24(i[0], i[1], true, true)));
    v.extend(iv("v_mad_u32_u24", "VMadU32U24", i24, "v_mad_u32_u24 v10, v1, v2, v3", &[1, 2, 3], 10, &[p24, p24, IE], 2, &|i, _| m::mul24(i[0], i[1], false, false).wrapping_add(i[2])));
    v.extend(iv("v_mad_i32_i24", "VMadI32I24", i24, "v_mad_i32_i24 v10, v1, v2, v3", &[1, 2, 3], 10, &[p24, p24, IE], 2, &|i, _| m::mul24(i[0], i[1], true, false).wrapping_add(i[2])));
    v.extend(iv("v_and_b32", "VAndB32", si, "v_and_b32 v10, v1, v2", &[1, 2], 10, &[IE, IE], 2, &|i, _| i[0] & i[1]));
    v.extend(iv("v_or_b32", "VOrB32", si, "v_or_b32 v10, v1, v2", &[1, 2], 10, &[IE, IE], 2, &|i, _| i[0] | i[1]));
    v.extend(iv("v_xor_b32", "VXorB32", si, "v_xor_b32 v10, v1, v2", &[1, 2], 10, &[IE, IE], 2, &|i, _| i[0] ^ i[1]));
    v.extend(iv("v_xnor_b32", "VXnorB32", "frontend/translate/Vector.cpp:600-601", "v_xnor_b32 v10, v1, v2", &[1, 2], 10, &[IE, IE], 2, &|i, _| !(i[0] ^ i[1])));
    v.extend(iv("v_not_b32", "VNotB32", si, "v_not_b32 v10, v1", &[1], 10, &[IE], 1, &|i, _| !i[0]));
    let sh = "frontend/translate/Vector.cpp:572-589 + Integer.cpp:146-148 (shift count & 31)";
    v.extend(iv("v_lshrrev_b32", "VLshrrevB32", sh, "v_lshrrev_b32 v10, v1, v2", &[1, 2], 10, &[SH, IE], 5, &|i, _| i[1] >> (i[0] & 31)));
    v.extend(iv("v_lshlrev_b32", "VLshlrevB32", sh, "v_lshlrev_b32 v10, v1, v2", &[1, 2], 10, &[SH, IE], 5, &|i, _| i[1] << (i[0] & 31)));
    v.extend(iv("v_ashrrev_i32", "VAshrrevI32", sh, "v_ashrrev_i32 v10, v1, v2", &[1, 2], 10, &[SH, IE], 5, &|i, _| ((i[1] as i32) >> (i[0] & 31)) as u32));
    let i3 = "frontend/translate/Integer.cpp:199-209 (Integer3: shift counts & 31)";
    v.extend(iv("v_lshl_add_u32", "VLshlAddU32", i3, "v_lshl_add_u32 v10, v1, v2, v3", &[1, 2, 3], 10, &[IE, SH, IE], 3, &|i, _| (i[0] << (i[1] & 31)).wrapping_add(i[2])));
    v.extend(iv("v_lshl_or_b32", "VLshlOrB32", i3, "v_lshl_or_b32 v10, v1, v2, v3", &[1, 2, 3], 10, &[IE, SH, IE], 3, &|i, _| (i[0] << (i[1] & 31)) | i[2]));
    v.extend(iv("v_add_lshl_u32", "VAddLshlU32", i3, "v_add_lshl_u32 v10, v1, v2, v3", &[1, 2, 3], 10, &[IE, IE, SH], 2, &|i, _| i[0].wrapping_add(i[1]) << (i[2] & 31)));
    v.extend(iv("v_add3_u32", "VAdd3U32", i3, "v_add3_u32 v10, v1, v2, v3", &[1, 2, 3], 10, &[IE, IE, IE], 2, &|i, _| i[0].wrapping_add(i[1]).wrapping_add(i[2])));
    v.extend(iv("v_and_or_b32", "VAndOrB32", i3, "v_and_or_b32 v10, v1, v2, v3", &[1, 2, 3], 10, &[IE, IE, IE], 2, &|i, _| (i[0] & i[1]) | i[2]));
    v.extend(iv("v_or3_b32", "VOr3B32", i3, "v_or3_b32 v10, v1, v2, v3", &[1, 2, 3], 10, &[IE, IE, IE], 2, &|i, _| i[0] | i[1] | i[2]));
    v.extend(iv("v_xor3_b32", "VXor3B32", i3, "v_xor3_b32 v10, v1, v2, v3", &[1, 2, 3], 10, &[IE, IE, IE], 1, &|i, _| i[0] ^ i[1] ^ i[2]));
    v.extend(iv("v_xad_u32", "VXadU32", i3, "v_xad_u32 v10, v1, v2, v3", &[1, 2, 3], 10, &[IE, IE, IE], 1, &|i, _| (i[0] ^ i[1]).wrapping_add(i[2])));
    let bfe = "frontend/translate/Integer.cpp:492-501 (V_BFE: offset & 31, count = min(src2 & 31, 32 - offset))";
    v.extend(iv("v_bfe_u32", "VBfeU32", bfe, "v_bfe_u32 v10, v1, v2, v3", &[1, 2, 3], 10, &[IE, SH, SH], 4, &|i, _| m::bfe(i[0], i[1], i[2], false)));
    v.extend(iv("v_bfe_i32", "VBfeI32", bfe, "v_bfe_i32 v10, v1, v2, v3", &[1, 2, 3], 10, &[IE, SH, SH], 4, &|i, _| m::bfe(i[0], i[1], i[2], true)));
    v.extend(iv("v_bfi_b32", "VBfiB32", "frontend/translate/Integer.cpp:503-510", "v_bfi_b32 v10, v1, v2, v3", &[1, 2, 3], 10, &[IE, IE, IE], 2, &|i, _| (i[0] & i[1]) | (!i[0] & i[2])));
    v.extend(iv("v_bfm_b32", "VBfmB32", "frontend/translate/Integer.cpp:404-414 (count & 31, offset & 31)", "v_bfm_b32 v10, v1, v2", &[1, 2], 10, &[SH, SH], 3, &|i, _| {
        let c = i[0] & 31;
        let mask = if c == 0 { 0 } else { u32::MAX >> (32 - c) };
        mask << (i[1] & 31)
    }));
    v.extend(iv("v_bfrev_b32", "VBfrevB32", si, "v_bfrev_b32 v10, v1", &[1], 10, &[IE], 1, &|i, _| i[0].reverse_bits()));
    v.extend(iv("v_bcnt_u32_b32", "VBcntU32B32", "frontend/translate/Integer.cpp:342-345", "v_bcnt_u32_b32 v10, v1, v2", &[1, 2], 10, &[IE, IE], 2, &|i, _| i[0].count_ones().wrapping_add(i[1])));
    let mb = "frontend/translate/Integer.cpp:347-358 (V_MBCNT: popcount of the mask bits below the lane)";
    v.extend(iv("v_mbcnt_lo_u32_b32", "VMbcntLoU32B32", mb, "v_mbcnt_lo_u32_b32 v10, v1, v2", &[1, 2], 10, &[IE, IE], 2, &|i, l| m::mbcnt(i[0], i[1], l as u32, true)));
    v.extend(iv("v_mbcnt_hi_u32_b32", "VMbcntHiU32B32", mb, "v_mbcnt_hi_u32_b32 v10, v1, v2", &[1, 2], 10, &[IE, IE], 2, &|i, l| m::mbcnt(i[0], i[1], l as u32, false)));
    let ff = "frontend/translate/Integer.cpp:237-254 (V_FFBH: leading zeros, ~0 for 0) / Vector.cpp:569-571 (FindILsb)";
    v.extend(iv("v_ffbh_u32", "VFfbhU32", ff, "v_ffbh_u32 v10, v1", &[1], 10, &[IE], 1, &|i, _| m::ffbh_u(i[0])));
    v.extend(iv("v_ffbh_i32", "VFfbhI32", ff, "v_ffbh_i32 v10, v1", &[1], 10, &[IE], 1, &|i, _| m::ffbh_i(i[0])));
    v.extend(iv("v_ffbl_b32", "VFfblB32", ff, "v_ffbl_b32 v10, v1", &[1], 10, &[IE], 1, &|i, _| m::ffbl(i[0])));
    let al = "frontend/translate/Integer.cpp:531-543 (V_ALIGNBIT / V_ALIGNBYTE)";
    v.extend(iv("v_alignbit_b32", "VAlignbitB32", al, "v_alignbit_b32 v10, v1, v2, v3", &[1, 2, 3], 10, &[IE, IE, SH], 3, &|i, _| m::alignbit(i[0], i[1], i[2], false)));
    v.extend(iv("v_alignbyte_b32", "VAlignbyteB32", al, "v_alignbyte_b32 v10, v1, v2, v3", &[1, 2, 3], 10, &[IE, IE, SH], 2, &|i, _| m::alignbit(i[0], i[1], i[2], true)));
    let sels: &[u32] = &[0x0706_0504, 0x0302_0100, 0x0c0c_0c0c, 0x0d0e_0f0c, 0x0809_0a0b, 0x0001_0203, 0x0b0a_0908, 0x0c0d_0e0f];
    v.extend(iv("v_perm_b32", "VPermB32", "frontend/translate/Integer.cpp:545-574", "v_perm_b32 v10, v1, v2, v3", &[1, 2, 3], 10, &[IE, IE, sels], 2, &|i, _| m::perm(i[0], i[1], i[2])));
    let mn = "frontend/translate/Vector.cpp:528-553 (GLSL SMin/SMax/UMin/UMax, tri variants)";
    v.extend(iv("v_min_u32", "VMinU32", mn, "v_min_u32 v10, v1, v2", &[1, 2], 10, &[IE, IE], 2, &|i, _| i[0].min(i[1])));
    v.extend(iv("v_max_u32", "VMaxU32", mn, "v_max_u32 v10, v1, v2", &[1, 2], 10, &[IE, IE], 2, &|i, _| i[0].max(i[1])));
    v.extend(iv("v_min_i32", "VMinI32", mn, "v_min_i32 v10, v1, v2", &[1, 2], 10, &[IE, IE], 2, &|i, _| (i[0] as i32).min(i[1] as i32) as u32));
    v.extend(iv("v_max_i32", "VMaxI32", mn, "v_max_i32 v10, v1, v2", &[1, 2], 10, &[IE, IE], 2, &|i, _| (i[0] as i32).max(i[1] as i32) as u32));
    v.extend(iv("v_med3_u32", "VMed3U32", mn, "v_med3_u32 v10, v1, v2, v3", &[1, 2, 3], 10, &[IE, IE, IE], 2, &|i, _| {
        let mut s = [i[0], i[1], i[2]];
        s.sort_unstable();
        s[1]
    }));
    v.extend(iv("v_med3_i32", "VMed3I32", mn, "v_med3_i32 v10, v1, v2, v3", &[1, 2, 3], 10, &[IE, IE, IE], 2, &|i, _| {
        let mut s = [i[0] as i32, i[1] as i32, i[2] as i32];
        s.sort_unstable();
        s[1] as u32
    }));
    v.extend(iv("v_min3_i32", "VMin3I32", mn, "v_min3_i32 v10, v1, v2, v3", &[1, 2, 3], 10, &[IE, IE, IE], 1, &|i, _| (i[0] as i32).min(i[1] as i32).min(i[2] as i32) as u32));
    v.extend(iv("v_max3_u32", "VMax3U32", mn, "v_max3_u32 v10, v1, v2, v3", &[1, 2, 3], 10, &[IE, IE, IE], 1, &|i, _| i[0].max(i[1]).max(i[2])));
    v.extend(iv("v_sad_u32", "VSadU32", "frontend/translate/Integer.cpp:290-297", "v_sad_u32 v10, v1, v2, v3", &[1, 2, 3], 10, &[IE, IE, IE], 1, &|i, _| i[0].abs_diff(i[1]).wrapping_add(i[2])));
    v.extend(iv("v_mov_b32", "VMovB32", "frontend/translate/Control.cpp:280-286", "v_mov_b32 v10, v1", &[1], 10, &[IE], 1, &|i, _| i[0]));
    // SHCWAVE (GPU finding F5): VOP3 neg/abs turn V_MOV_B32 into a float move
    // (llvm-mc refuses the modifiers on v_mov_b32: raw VOP3 words, abs = word 0 bit 8, neg = word 1 bit 29)
    for (asm, f) in [
        (".dwords 0xd581000a 0x22010101 ; v_mov_b32_e64 v10, -v1", (|x: u32| x ^ 0x8000_0000) as fn(u32) -> u32),
        (".dwords 0xd581010a 0x02010101 ; v_mov_b32_e64 v10, |v1|", |x: u32| x & 0x7fff_ffff),
        (".dwords 0xd581010a 0x22010101 ; v_mov_b32_e64 v10, -|v1|", |x: u32| x | 0x8000_0000),
    ] {
        v.extend(iv(asm, "VMovB32", "frontend/translate/Control.cpp:280-286 (float modifiers make V_MOV_B32 an F32 move)", asm, &[1], 10, &[FE], 1, &move |i, _| f(i[0])));
    }
    // SHCWAVE (GPU finding F7): 64-bit VALU shifts, count & 63, every count 0..63 (+ bit 6 set)
    {
        let cnt: Vec<u32> = (0..LANES as u32).map(|l| l | if l % 3 == 0 { 0x40 } else { 0 }).collect();
        let lo: Vec<u32> = (0..LANES as u32).map(|l| 0x89ab_cdef ^ l.wrapping_mul(0x0101_0101)).collect();
        let hi: Vec<u32> = (0..LANES as u32).map(|l| 0xf123_4567u32.wrapping_add(l * 0x1111)).collect();
        let cite = "frontend/translate/Vector.cpp:590-598 (64-bit shifts, reversed operands, count & 63)";
        for (asm, op, f) in [
            ("v_lshrrev_b64 v[10:11], v1, v[2:3]", "VLshrrevB64", (|x: u64, s: u32| x >> s) as fn(u64, u32) -> u64),
            ("v_lshlrev_b64 v[10:11], v1, v[2:3]", "VLshlrevB64", |x: u64, s: u32| x << s),
            ("v_ashrrev_i64 v[10:11], v1, v[2:3]", "VAshrrevI64", |x: u64, s: u32| ((x as i64) >> s) as u64),
        ] {
            let r: Vec<u64> = (0..LANES).map(|l| f(u64::from(hi[l]) << 32 | u64::from(lo[l]), cnt[l] & 63)).collect();
            v.push(
                Case::new(asm, Class::ValuInt, op, cite)
                    .asm(&[asm])
                    .vin(1, cnt.clone())
                    .vin(2, lo.clone())
                    .vin(3, hi.clone())
                    .want(Expect::Vgpr(10, r.iter().map(|x| *x as u32).collect(), Cmp::Exact))
                    .want(Expect::Vgpr(11, r.iter().map(|x| (x >> 32) as u32).collect(), Cmp::Exact)),
            );
        }
    }
    // V_CNDMASK_B32 with VCC and with an SGPR mask computed by a compare (Integer.cpp:576-588)
    let cnd = "frontend/translate/Integer.cpp:576-588 (V_CNDMASK: S1 where the mask bit is set, else S0)";
    for (k, vcc) in [0x0123_4567_89ab_cdefu64, 0, u64::MAX].into_iter().enumerate() {
        let a = crate::harness::lanes(IE);
        let bb: Vec<u32> = a.iter().map(|x| !x).collect();
        let c = Case::new(format!("v_cndmask_b32 vcc#{k}"), Class::ValuInt, "VCndmaskB32", cnd)
            .asm(&["v_cndmask_b32 v10, v1, v2, vcc"])
            .vin(1, a.clone())
            .vin(2, bb.clone())
            .vcc_in(vcc);
        let want = (0..LANES).map(|l| if vcc >> l & 1 != 0 { bb[l] } else { a[l] }).collect();
        v.push(c.want(Expect::Vgpr(10, want, Cmp::Exact)));
    }
    {
        // float-modifier form uses SelectF32 of the modified sources (Integer.cpp:580-583)
        let a = crate::harness::lanes(FE);
        let c = Case::new("v_cndmask_b32_e64 neg/abs", Class::ValuInt, "VCndmaskB32", cnd)
            .asm(&["v_cndmask_b32_e64 v10, -v1, |v2|, s[4:5]"])
            .vin(1, a.clone())
            .vin(2, a.clone())
            .user(4, 0xf0f0_f0f0)
            .user(5, 0x0000_ffff);
        let mask = 0x0000_ffff_f0f0_f0f0u64;
        let want = (0..LANES).map(|l| if mask >> l & 1 != 0 { a[l] & 0x7fff_ffff } else { a[l] ^ 0x8000_0000 }).collect();
        v.push(c.want(Expect::Vgpr(10, want, Cmp::Exact)));
    }
    // V_ADD_CO_U32 / V_ADDC (VAddI32/VAddcU32) carry chain, V_SUB_CO, V_SUBREV_CO_CI (Control.cpp:91-140)
    let co = "frontend/translate/Control.cpp:91-140 (carry out = unsigned wrap, carry in from the named mask, borrow = rhs > lhs)";
    {
        let a = crate::harness::lanes(IE);
        let bb: Vec<u32> = (0..LANES).map(|l| IE[(l * 7 + 3) % IE.len()]).collect();
        let carry: u64 = (0..LANES).filter(|&l| a[l].checked_add(bb[l]).is_none()).fold(0, |m, l| m | 1 << l);
        let c = Case::new("v_add_co_u32 carry out", Class::ValuInt, "VAddI32", co)
            .asm(&["v_add_co_u32 v10, vcc, v1, v2"])
            .vin(1, a.clone())
            .vin(2, bb.clone());
        let want = (0..LANES).map(|l| a[l].wrapping_add(bb[l])).collect();
        v.push(c.want(Expect::Vgpr(10, want, Cmp::Exact)).want(Expect::Vcc(carry)));
        let cin = 0x5555_aaaa_ffff_0001u64;
        let c = Case::new("v_add_co_ci_u32 carry in/out", Class::ValuInt, "VAddcU32", co)
            .asm(&["v_add_co_ci_u32 v10, vcc, v1, v2, vcc"])
            .vin(1, a.clone())
            .vin(2, bb.clone())
            .vcc_in(cin);
        let mut cout = 0u64;
        let want = (0..LANES)
            .map(|l| {
                let s = u64::from(a[l]) + u64::from(bb[l]) + (cin >> l & 1);
                if s >> 32 != 0 {
                    cout |= 1 << l;
                }
                s as u32
            })
            .collect();
        v.push(c.want(Expect::Vgpr(10, want, Cmp::Exact)).want(Expect::Vcc(cout)));
        let c = Case::new("v_sub_co_u32 borrow", Class::ValuInt, "VSubI32", co)
            .asm(&["v_sub_co_u32 v10, vcc, v1, v2"])
            .vin(1, a.clone())
            .vin(2, bb.clone());
        let borrow: u64 = (0..LANES).filter(|&l| bb[l] > a[l]).fold(0, |m, l| m | 1 << l);
        let want = (0..LANES).map(|l| a[l].wrapping_sub(bb[l])).collect();
        v.push(c.want(Expect::Vgpr(10, want, Cmp::Exact)).want(Expect::Vcc(borrow)));
        let c = Case::new("v_subrev_co_ci_u32 borrow in/out", Class::ValuInt, "VSubrevCoCiU32", co)
            .asm(&["v_subrev_co_ci_u32 v10, vcc, v1, v2, vcc"])
            .vin(1, a.clone())
            .vin(2, bb.clone())
            .vcc_in(cin);
        let mut bout = 0u64;
        let want = (0..LANES)
            .map(|l| {
                let (lhs, rhs, bin) = (i64::from(bb[l]), i64::from(a[l]), (cin >> l & 1) as i64);
                let d = lhs - rhs - bin;
                if d < 0 {
                    bout |= 1 << l;
                }
                d as u32
            })
            .collect();
        v.push(c.want(Expect::Vgpr(10, want, Cmp::Exact)).want(Expect::Vcc(bout)));
    }
    // V_MAD_U64_U32 (Integer.cpp:273-288)
    {
        let a = crate::harness::lanes(IE);
        let bb: Vec<u32> = (0..LANES).map(|l| IE[(l * 5 + 1) % IE.len()]).collect();
        let c0: Vec<u32> = (0..LANES).map(|l| IE[(l * 3 + 2) % IE.len()]).collect();
        let c1: Vec<u32> = (0..LANES).map(|l| IE[(l * 11 + 7) % IE.len()]).collect();
        let c = Case::new("v_mad_u64_u32", Class::ValuInt, "VMadU64U32", "frontend/translate/Integer.cpp:273-288")
            .asm(&["v_mad_u64_u32 v[10:11], s[30:31], v1, v2, v[3:4]"])
            .vin(1, a.clone())
            .vin(2, bb.clone())
            .vin(3, c0.clone())
            .vin(4, c1.clone());
        let r: Vec<u64> = (0..LANES)
            .map(|l| (u64::from(a[l]) * u64::from(bb[l])).wrapping_add(u64::from(c0[l]) | u64::from(c1[l]) << 32))
            .collect();
        v.push(
            c.want(Expect::Vgpr(10, r.iter().map(|&x| x as u32).collect(), Cmp::Exact))
                .want(Expect::Vgpr(11, r.iter().map(|&x| (x >> 32) as u32).collect(), Cmp::Exact)),
        );
    }
    v
}

pub fn convert_cases() -> Vec<Case> {
    let mut v = Vec::new();
    let cvt = "backend/spirv/spirvEmitterAlu.cpp:61-79 (EmitF32ToU32: saturate, NaN -> 0)";
    v.extend(cv("v_cvt_u32_f32", "VCvtU32F32", cvt, "v_cvt_u32_f32 v10, v1", &[1], 10, &[FE], 1, Cmp::Exact, &|i, _| m::cvt_f32_to_int(i[0], false)));
    v.extend(cv("v_cvt_i32_f32", "VCvtI32F32", cvt, "v_cvt_i32_f32 v10, v1", &[1], 10, &[FE], 1, Cmp::Exact, &|i, _| m::cvt_f32_to_int(i[0], true)));
    let ci = "frontend/translate/Convert.cpp:16-24 (OpConvertUToF / OpConvertSToF, round to nearest)";
    v.extend(cv("v_cvt_f32_u32", "VCvtF32U32", ci, "v_cvt_f32_u32 v10, v1", &[1], 10, &[IE], 1, Cmp::Exact, &|i, _| b(i[0] as f32)));
    v.extend(cv("v_cvt_f32_i32", "VCvtF32I32", ci, "v_cvt_f32_i32 v10, v1", &[1], 10, &[IE], 1, Cmp::Exact, &|i, _| b(i[0] as i32 as f32)));
    let ub = "frontend/translate/Convert.cpp:9-14 (byte n, OpConvertUToF)";
    v.extend(cv("v_cvt_f32_ubyte0", "VCvtF32Ubyte0", ub, "v_cvt_f32_ubyte0 v10, v1", &[1], 10, &[IE], 1, Cmp::Exact, &|i, _| b((i[0] & 0xff) as f32)));
    v.extend(cv("v_cvt_f32_ubyte1", "VCvtF32Ubyte1", ub, "v_cvt_f32_ubyte1 v10, v1", &[1], 10, &[IE], 1, Cmp::Exact, &|i, _| b((i[0] >> 8 & 0xff) as f32)));
    v.extend(cv("v_cvt_f32_ubyte2", "VCvtF32Ubyte2", ub, "v_cvt_f32_ubyte2 v10, v1", &[1], 10, &[IE], 1, Cmp::Exact, &|i, _| b((i[0] >> 16 & 0xff) as f32)));
    v.extend(cv("v_cvt_f32_ubyte3", "VCvtF32Ubyte3", ub, "v_cvt_f32_ubyte3 v10, v1", &[1], 10, &[IE], 1, Cmp::Exact, &|i, _| b((i[0] >> 24) as f32)));
    let h = "frontend/translate/Convert.cpp:36-41 + Translate.cpp:437-462 (RTE half, high half preserved) / spirvEmitterAluHelpers.cpp:193-200";
    let old: Vec<u32> = (0..LANES as u32).map(|l| 0xabcd_0000 | l).collect();
    {
        let a = crate::harness::lanes(FE);
        let c = Case::new("v_cvt_f16_f32", Class::Convert, "VCvtF16F32", h).asm(&["v_cvt_f16_f32 v10, v1"]).vin(1, a.clone()).vin(10, old.clone());
        let want = (0..LANES).map(|l| (old[l] & 0xffff_0000) | m::cvt_f16_f32(a[l])).collect();
        v.push(c.want(Expect::Vgpr(10, want, Cmp::Exact)));
    }
    let halves: &[u32] = &[0, 0x8000, 0x3c00, 0xbc00, 0x0001, 0x03ff, 0x7bff, 0x7c00, 0xfc00, 0x7e00, 0x7d01, 0x3555, 0xffff_3c00, 0x1234_0400];
    v.extend(cv("v_cvt_f32_f16", "VCvtF32F16", h, "v_cvt_f32_f16 v10, v1", &[1], 10, &[halves], 1, Cmp::NanAny, &|i, _| m::f16_to_f32(i[0])));
    v.extend(cv("v_cvt_pkrtz_f16_f32", "VCvtPkrtzF16F32", "frontend/translate/Convert.cpp:99-105 + spirvEmitterAlu.cpp:83-118,284-289 (RTZ, finite overflow -> max half)", "v_cvt_pkrtz_f16_f32 v10, v1, v2", &[1, 2], 10, &[FE, FE], 4, Cmp::Exact, &|i, _| m::pkrtz(i[0], i[1])));
    v.extend(cv("v_cvt_rpi_i32_f32", "VCvtRpiI32F32", "frontend/translate/Convert.cpp:59-64 (floor(x + 0.5), saturating)", "v_cvt_rpi_i32_f32 v10, v1", &[1], 10, &[FE], 1, Cmp::Exact, &|i, _| m::cvt_f32_to_int(b((f(i[0]) + 0.5).floor()), true)));
    v.extend(cv("v_cvt_flr_i32_f32", "VCvtFlrI32F32", "frontend/translate/Convert.cpp:66-70 (floor, saturating)", "v_cvt_flr_i32_f32 v10, v1", &[1], 10, &[FE], 1, Cmp::Exact, &|i, _| m::cvt_f32_to_int(b(f(i[0]).floor()), true)));
    v.extend(cv("v_cvt_pk_u8_f32", "VCvtPkU8F32", "frontend/translate/Convert.cpp:114-124", "v_cvt_pk_u8_f32 v10, v1, v2, v3", &[1, 2, 3], 10, &[FE, &[0, 1, 2, 3, 5], IE], 2, Cmp::Exact, &|i, _| m::cvt_pk_u8(i[0], i[1], i[2])));
    v.extend(cv("v_cvt_pk_u16_u32", "VCvtPkU16U32", "frontend/translate/Convert.cpp:126-150 (Saturate16 unsigned)", "v_cvt_pk_u16_u32 v10, v1, v2", &[1, 2], 10, &[IE, IE], 2, Cmp::Exact, &|i, _| i[0].min(0xffff) | (i[1].min(0xffff) << 16)));
    v.extend(cv("v_cvt_pk_i16_i32", "VCvtPkI16I32", "frontend/translate/Convert.cpp:126-150 (Saturate16 signed)", "v_cvt_pk_i16_i32 v10, v1, v2", &[1, 2], 10, &[IE, IE], 2, Cmp::Exact, &|i, _| {
        let s = |x: u32| ((x as i32).clamp(-32768, 32767) as u32) & 0xffff;
        s(i[0]) | (s(i[1]) << 16)
    }));
    v.extend(cv("v_pack_b32_f16", "VPackB32F16", "frontend/translate/Convert.cpp:132-135", "v_pack_b32_f16 v10, v1, v2", &[1, 2], 10, &[IE, IE], 2, Cmp::Exact, &|i, _| (i[0] & 0xffff) | (i[1] << 16)));
    // packed f16 math (Float.cpp:9-47, PackedFloat16 with RTE PackHalf2x16)
    let hh: &[u32] = &[0x3c00_3c00, 0x4000_bc00, 0x3555_3555, 0x7bff_0001, 0x0001_7bff, 0xc000_4200, 0x3c01_3bff, 0x0400_8400];
    v.extend(cv("v_pk_add_f16", "VPkAddF16", "frontend/translate/Float.cpp:9-47 (lanes in f32, RTE pack, spirvEmitterAlu.cpp:185-199)", "v_pk_add_f16 v10, v1, v2", &[1, 2], 10, &[hh, hh], 1, Cmp::Exact, &|i, _| {
        let lane = |s: u32| m::f32_to_f16_rte(b(f(m::f16_to_f32(i[0] >> s)) + f(m::f16_to_f32(i[1] >> s))));
        lane(0) | (lane(16) << 16)
    }));
    v.extend(cv("v_pk_mul_f16", "VPkMulF16", "frontend/translate/Float.cpp:9-47", "v_pk_mul_f16 v10, v1, v2", &[1, 2], 10, &[hh, hh], 1, Cmp::Exact, &|i, _| {
        let lane = |s: u32| m::f32_to_f16_rte(b(f(m::f16_to_f32(i[0] >> s)) * f(m::f16_to_f32(i[1] >> s))));
        lane(0) | (lane(16) << 16)
    }));
    // inline float constants read as 16-bit sources are f16-encoded before OP_SEL picks a lane
    // (Read16LaneBits, Translate.cpp:546-556): 1.0 is 0x3c00 in the low word, 0 in the high word
    let ic = "frontend/translate/Translate.cpp:546-556 (inline float at 16-bit width)";
    let h = |x: u32| f(m::f16_to_f32(x & 0xffff));
    let pk = |lo: f32, hi: f32| m::f32_to_f16_rte(b(lo)) | (m::f32_to_f16_rte(b(hi)) << 16);
    // default op_sel_hi [1,1]: the high lane reads the constant's high word (0.0)
    v.extend(cv("v_pk_add_f16 inline 1.0", "VPkAddF16", ic, "v_pk_add_f16 v10, v1, 1.0", &[1], 10, &[hh], 1, Cmp::Exact, &|i, _| pk(h(i[0]) + 1.0, h(i[0] >> 16) + 0.0)));
    // op_sel_hi:[1,0]: the high lane of src1 reads the low word too (0.5 on both lanes)
    v.extend(cv("v_pk_mul_f16 inline 0.5 op_sel_hi", "VPkMulF16", ic, "v_pk_mul_f16 v10, v1, 0.5 op_sel_hi:[1,0]", &[1], 10, &[hh], 1, Cmp::Exact, &|i, _| pk(h(i[0]) * 0.5, h(i[0] >> 16) * 0.5)));
    // a non-packed f16 source: 2.0 is 0x4000 (the f32 bits' low word would be 0.0)
    v.extend(cv("v_cvt_f32_f16 inline 2.0", "VCvtF32F16", ic, "v_cvt_f32_f16 v10, 2.0", &[1], 10, &[hh], 1, Cmp::Exact, &|_, _| 2.0f32.to_bits()));
    // a 16-bit integer lane read of an inline float: v_pack_b32_f16 keeps the f16 bits 0x3c00
    v.extend(cv("v_pack_b32_f16 inline 1.0", "VPackB32F16", ic, "v_pack_b32_f16 v10, 1.0, v1", &[1], 10, &[hh], 1, Cmp::Exact, &|i, _| 0x3c00 | (i[0] << 16)));
    v.extend(cv("v_pk_add_i16", "VPkAddI16", "frontend/translate/Integer.cpp:53-62 (PackedInteger16Binary)", "v_pk_add_i16 v10, v1, v2", &[1, 2], 10, &[IE, IE], 2, Cmp::Exact, &|i, _| {
        let lane = |s: u32| (i[0] >> s).wrapping_add(i[1] >> s) & 0xffff;
        lane(0) | (lane(16) << 16)
    }));
    v
}

fn fcmp_flush() -> bool {
    // compute stage, MODE.FP_DENORM bit 0x10 clear in the harness's default float mode? The
    // translator under test has no float mode; the reference flushes compare inputs in compute
    // when (float_mode & 0x10) == 0 (Compare.cpp:59-62). Cases use non-denormal inputs where the
    // flush would matter, except the dedicated denormal case below.
    false
}

pub fn compare_cases() -> Vec<Case> {
    let mut v = Vec::new();
    let fc = "frontend/translate/Vector.cpp:183-290, Compare.cpp:52-78 (ordered unless N*; O/U by IsNan; result & EXEC, Translate.cpp:732-738)";
    // normal float pool (no denormals): pairs over it
    let pool: &[u32] = &[0x0000_0000, 0x8000_0000, 0x3f80_0000, 0xbf80_0000, 0x7f80_0000, 0xff80_0000, 0x7fc0_0000, 0x3f80_0001];
    for k in FCmp::ALL {
        let runs = super::combos(&[pool, pool], 1, 1);
        let srcs = &runs[0];
        let mask: u64 = (0..LANES).filter(|&l| k.eval(srcs[0][l], srcs[1][l], fcmp_flush())).fold(0, |a, l| a | 1 << l);
        let op: &'static str = Box::leak(format!("VCmp{}F32", k.camel()).into_boxed_str());
        let c = Case::new(format!("v_cmp_{}_f32", k.name()), Class::Compare, op, fc)
            .asm_s(vec![format!("v_cmp_{}_f32 vcc, v1, v2", k.name())])
            .vin(1, srcs[0].clone())
            .vin(2, srcs[1].clone());
        v.push(c.want(Expect::Vcc(mask)));
        // VOP3 into an SGPR pair, consumed by v_cndmask, under a partial EXEC
        let exec = 0xffff_0000_ffff_00ffu64;
        let c = Case::new(format!("v_cmp_{}_f32_e64 sgpr exec-masked", k.name()), Class::Compare, op, fc)
            .asm_s(vec![format!("v_cmp_{}_f32_e64 s[30:31], v1, v2", k.name()), "s_mov_b64 exec, -1".into(), "v_cndmask_b32_e64 v11, 0, 1, s[30:31]".into()])
            .vin(1, srcs[0].clone())
            .vin(2, srcs[1].clone())
            .exec(exec);
        let m2 = mask & exec;
        v.push(
            c.want(Expect::Sgpr(30, m2 as u32))
                .want(Expect::Sgpr(31, (m2 >> 32) as u32))
                .want(Expect::Vgpr(11, (0..LANES).map(|l| (m2 >> l & 1) as u32).collect(), Cmp::Exact)),
        );
        // V_CMPX: EXEC &= result
        let opx: &'static str = Box::leak(format!("VCmpx{}F32", k.camel()).into_boxed_str());
        let start = 0x0f0f_ffff_0000_ffffu64;
        let c = Case::new(format!("v_cmpx_{}_f32", k.name()), Class::Compare, opx, fc)
            .asm_s(vec![format!("v_cmpx_{}_f32 v1, v2", k.name())])
            .vin(1, srcs[0].clone())
            .vin(2, srcs[1].clone())
            .exec(start);
        v.push(c.want(Expect::Exec(mask & start)));
    }
    // integer compares
    let ic = "frontend/translate/Vector.cpp:27-78 (OpIEqual/OpU*/OpS*; result & EXEC)";
    let ints: &[u32] = &[0, 1, 0x7fff_ffff, 0x8000_0000, 0xffff_ffff, 5, 0x8000_0001, 0xffff_fffe];
    let runs = super::combos(&[ints, ints], 1, 1);
    let srcs = &runs[0];
    type IC = (&'static str, &'static str, &'static str, fn(u32, u32) -> bool);
    let kinds: [IC; 12] = [
        ("eq_u32", "VCmpEqU32", "VCmpxEqU32", |a, b| a == b),
        ("ne_u32", "VCmpNeU32", "VCmpxNeU32", |a, b| a != b),
        ("lt_u32", "VCmpLtU32", "VCmpxLtU32", |a, b| a < b),
        ("le_u32", "VCmpLeU32", "VCmpxLeU32", |a, b| a <= b),
        ("gt_u32", "VCmpGtU32", "VCmpxGtU32", |a, b| a > b),
        ("ge_u32", "VCmpGeU32", "VCmpxGeU32", |a, b| a >= b),
        ("lt_i32", "VCmpLtI32", "VCmpxLtI32", |a, b| (a as i32) < (b as i32)),
        ("le_i32", "VCmpLeI32", "VCmpxLeI32", |a, b| (a as i32) <= (b as i32)),
        ("gt_i32", "VCmpGtI32", "VCmpxGtI32", |a, b| (a as i32) > (b as i32)),
        ("ge_i32", "VCmpGeI32", "VCmpxGeI32", |a, b| (a as i32) >= (b as i32)),
        ("eq_i32", "VCmpEqI32", "VCmpxEqI32", |a, b| a == b),
        ("ne_i32", "VCmpNeI32", "VCmpxNeI32", |a, b| a != b),
    ];
    for (n, op, opx, model) in kinds {
        let mask: u64 = (0..LANES).filter(|&l| model(srcs[0][l], srcs[1][l])).fold(0, |a, l| a | 1 << l);
        v.push(Case::new(format!("v_cmp_{n}"), Class::Compare, op, ic).asm_s(vec![format!("v_cmp_{n} vcc, v1, v2")]).vin(1, srcs[0].clone()).vin(2, srcs[1].clone()).want(Expect::Vcc(mask)));
        let start = 0xffff_0000_f0f0_ffffu64;
        v.push(
            Case::new(format!("v_cmpx_{n}"), Class::Compare, opx, ic)
                .asm_s(vec![format!("v_cmpx_{n} v1, v2")])
                .vin(1, srcs[0].clone())
                .vin(2, srcs[1].clone())
                .exec(start)
                .want(Expect::Exec(mask & start)),
        );
    }
    // Inline float constants in f16 compares are encoded at the operand width before the
    // comparison (Read16LaneBits via ReadF16LaneAsF32, Translate.cpp:497-519): 1.0 is 0x3c00,
    // not the zero low word of its f32 encoding.
    v.push(
        Case::new("v_cmp_eq_f16 inline 1.0", Class::Compare, "VCmpEqF16", "frontend/translate/Compare.cpp:68-76 + Translate.cpp:546-556")
            .asm(&["v_cmp_eq_f16 vcc, 1.0, v1"])
            .vin(1, crate::harness::lanes(&[0x3c00]))
            .want(Expect::Vcc(u64::MAX)),
    );
    // class
    let cl = "backend/spirv/spirvEmitterAluHelpers.cpp:32-86 (EmitClassMaskBits)";
    for (k, msk) in [0x3ffu32, 0x003, 0x204, 0x090, 0x060, 0x108, 0x001].into_iter().enumerate() {
        let a = crate::harness::lanes(FE);
        let mask: u64 = (0..LANES).filter(|&l| m::class_f32(a[l], msk)).fold(0, |x, l| x | 1 << l);
        v.push(Case::new(format!("v_cmp_class_f32 mask {msk:#x}#{k}"), Class::Compare, "VCmpClassF32", cl).asm(&["v_cmp_class_f32 vcc, v1, v2"]).vin(1, a).vin(2, crate::harness::lanes(&[msk])).want(Expect::Vcc(mask)));
    }
    v
}
