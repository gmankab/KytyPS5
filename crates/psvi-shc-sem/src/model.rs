// GPL-2.0-only. Independent per-instruction reference models. Each function is written from the
// reference translator's definition of the guest instruction (file:line under the reference's
// `src/graphics/shader/recompiler/`, "the reference" below), never by calling the compiler under
// test. Floats are IEEE binary32 on the host with denormals preserved unless a model flushes.

/// f32 from bits.
pub fn f(x: u32) -> f32 {
    f32::from_bits(x)
}

/// bits of an f32.
pub fn b(x: f32) -> u32 {
    x.to_bits()
}

pub fn is_nan(x: u32) -> bool {
    x & 0x7fff_ffff > 0x7f80_0000
}

/// V_MIN_F32 / V_MAX_F32: "return the other source for a NaN source (S0 when both are NaN) and
/// order -0 below +0 ... always returns the exact bits of one source"
/// (backend/spirv/spirvEmitterAluHelpers.cpp:96-113, EmitMinMaxF32).
pub fn fminmax(lhs: u32, rhs: u32, max: bool) -> u32 {
    if is_nan(rhs) {
        return lhs;
    }
    if (lhs | rhs) & 0x7fff_ffff == 0 {
        return if max { lhs & rhs } else { lhs | rhs };
    }
    // keep_lhs = max ? lhs >= rhs : lhs < rhs (ordered: false for a NaN lhs -> rhs)
    let keep = if max { f(lhs) >= f(rhs) } else { f(lhs) < f(rhs) };
    if keep { lhs } else { rhs }
}

/// BUFFER_ATOMIC_FMIN / FMAX and IMAGE_ATOMIC_FMIN / FMAX: the value stored over `old`
/// (EmitFloatAtomicReplacement, spirvEmitterMemoryHelpers.cpp:866-888; FloatOrderKey :854-862;
/// EmitClassifyF32Bits spirvEmitterAluHelpers.cpp:19-24): a NaN on either side or two zeros keep
/// `old`, otherwise the sign-magnitude key decides.
pub fn float_atomic_fminmax(old: u32, src: u32, max: bool) -> u32 {
    let class = |bits: u32| {
        let abs = bits & 0x7fff_ffff;
        let key = if bits & 0x8000_0000 != 0 { !bits } else { bits ^ 0x8000_0000 };
        (abs > 0x7f80_0000, abs == 0, key)
    };
    let (o_nan, o_zero, o_key) = class(old);
    let (s_nan, s_zero, s_key) = class(src);
    let unordered = s_nan || o_nan || (s_zero && o_zero);
    let take = if max { s_key > o_key } else { s_key < o_key };
    if !unordered && take { src } else { old }
}

/// DS_MIN_F32 / DS_MAX_F32: the value stored over `old` (EmitDsFloatAtomicReplacement,
/// spirvEmitterMemoryHelpers.cpp:890-927; FloatOrderKey :854-862).
pub fn ds_fminmax(old: u32, src: u32, max: bool) -> u32 {
    let class = |bits: u32| {
        let abs = bits & 0x7fff_ffff;
        let nan = abs > 0x7f80_0000;
        let snan = nan && bits & 0x0040_0000 == 0;
        let sign = bits & 0x8000_0000;
        let key_bits = if abs < 0x0080_0000 { if sign == 0 && abs != 0 { 1 } else { sign } } else { bits };
        let key = if key_bits & 0x8000_0000 != 0 { !key_bits } else { key_bits ^ 0x8000_0000 };
        (nan, snan, key)
    };
    let (l_nan, l_snan, l_key) = class(old);
    let (r_nan, r_snan, r_key) = class(src);
    let choose = if max { r_key > l_key } else { r_key <= l_key };
    let mut r = if choose { src } else { old };
    if l_nan {
        r = src;
    }
    if r_nan {
        r = old;
    }
    if r_snan {
        r = src | 0x0040_0000;
    }
    if l_snan {
        r = old | 0x0040_0000;
    }
    r
}

/// V_MIN3/V_MAX3_F32: two cascaded min/max (spirvEmitterAlu.cpp:57-59).
pub fn fminmax3(a: u32, b_: u32, c: u32, max: bool) -> u32 {
    fminmax(fminmax(a, b_, max), c, max)
}

/// V_MED3_F32, non-relaxed profile (spirvEmitterAluHelpers.cpp:144-160): the median with -0
/// below +0; any NaN source gives MIN3 in source order.
pub fn fmed3(a: u32, b_: u32, c: u32) -> u32 {
    let min_ab = fminmax(a, b_, false);
    let min3 = fminmax(min_ab, c, false);
    let max_ab = fminmax(a, b_, true);
    let capped_max = fminmax(max_ab, c, false);
    let median = fminmax(min_ab, capped_max, true);
    if is_nan(a) || is_nan(b_) || is_nan(c) { min3 } else { median }
}

/// V_CVT_U32_F32 / V_CVT_I32_F32 (spirvEmitterAlu.cpp:61-79, EmitF32ToU32): saturating
/// truncation, NaN -> 0.
pub fn cvt_f32_to_int(x: u32, signed: bool) -> u32 {
    let v = f(x);
    if v.is_nan() {
        return 0;
    }
    if signed {
        if v >= 2_147_483_648.0 {
            0x7fff_ffff
        } else if v <= -2_147_483_648.0 {
            0x8000_0000
        } else {
            (v.trunc() as i32) as u32
        }
    } else if v >= 4_294_967_296.0 {
        0xffff_ffff
    } else if v <= 0.0 {
        0
    } else {
        v.trunc() as u32
    }
}

/// Clamp output modifier: NClamp(x, 0, 1), NaN -> 0 (spirvEmitterAlu.cpp:291-295).
pub fn saturate(x: u32) -> u32 {
    let v = f(x);
    if v.is_nan() {
        return 0;
    }
    // NClamp = NMin(NMax(x, 0), 1); NMax(-0, +0) may return either zero, so a zero input keeps
    // its bits (not a tested difference)
    if x & 0x7fff_ffff == 0 {
        x
    } else if v < 0.0 {
        0
    } else if v >= 1.0 {
        0x3f80_0000
    } else {
        x
    }
}

/// Denormal flush to signed zero (spirvEmitterAluHelpers.cpp:163-175): x * 0 for |x| < 2^-126.
pub fn flush(x: u32) -> u32 {
    if x & 0x7f80_0000 == 0 { x & 0x8000_0000 } else { x }
}

/// V_RCP_F32 (spirvEmitterAlu.cpp:355-358): 1 / flush(x).
pub fn rcp(x: u32) -> u32 {
    b(1.0 / f(flush(x)))
}

/// V_RSQ_F32 (spirvEmitterAlu.cpp:370-373): InverseSqrt(flush(x)); computed in f64.
pub fn rsq(x: u32) -> u32 {
    let v = f(flush(x)) as f64;
    b((1.0 / v.sqrt()) as f32)
}

/// V_SQRT_F32 (spirvEmitterAlu.cpp:375-378).
pub fn sqrt(x: u32) -> u32 {
    b(f(flush(x)).sqrt())
}

/// V_LOG_F32 (spirvEmitterAlu.cpp:385-388): Log2(flush(x)).
pub fn log2(x: u32) -> u32 {
    b((f(flush(x)) as f64).log2() as f32)
}

/// V_EXP_F32 (spirvEmitterAlu.cpp:380-383): Exp2(x), no flush.
pub fn exp2(x: u32) -> u32 {
    b((f(x) as f64).exp2() as f32)
}

/// GLSL Fract: x - floor(x) in f32.
pub fn fract_glsl(x: u32) -> u32 {
    let v = f(x);
    b(v - v.floor())
}

/// V_SIN_F32 (spirvEmitterAlu.cpp:395-399 with spirvEmitterAluHelpers.cpp:177-191): the input
/// is in revolutions: sin(fract(x) * 2pi) with +-0 preserved; f32 multiply by 0x40c90fdb.
pub fn sin(x: u32) -> u32 {
    let src = if x & 0x7fff_ffff == 0 { x } else { fract_glsl(x) };
    let s = f(src) * f(0x40c9_0fdb);
    b((s as f64).sin() as f32)
}

/// V_COS_F32 (spirvEmitterAlu.cpp:401-405): cos(fract(x) * 2pi).
pub fn cos(x: u32) -> u32 {
    let s = f(fract_glsl(x)) * f(0x40c9_0fdb);
    b((s as f64).cos() as f32)
}

/// V_FRACT_F32 (frontend/translate/Float.cpp:122-147): GLSL fract clamped to the largest value
/// below one; NaN passes through.
pub fn fract(x: u32) -> u32 {
    let r = fract_glsl(x);
    if f(r) > f(0x3f7f_ffff) { 0x3f7f_ffff } else { r }
}

/// f32 bits -> f16 bits, round to nearest even, subnormals kept, overflow to infinity, quiet
/// NaN with the top mantissa bits (spirvEmitterAlu.cpp:120-183, EmitF32BitsToF16RteBits).
pub fn f32_to_f16_rte(bits: u32) -> u32 {
    let abs = bits & 0x7fff_ffff;
    let sign = (bits >> 16) & 0x8000;
    let exp = abs >> 23;
    let mant = abs & 0x007f_ffff;
    let odd = (abs >> 13) & 1;
    let rounded = (abs.wrapping_add(0x0fff).wrapping_add(odd)) >> 13;
    let normal = rounded.wrapping_sub(0x1c000).min(0x7c00);
    let sig = mant | 0x0080_0000;
    let shift = 126u32.wrapping_sub(exp).min(31);
    let kept_odd = (sig >> shift) & 1;
    let half_minus_one = (1u32 << shift.wrapping_sub(1).min(31)).wrapping_sub(1);
    let sub = (sig.wrapping_add(half_minus_one).wrapping_add(kept_odd)) >> shift;
    let finite = if abs < 0x3880_0000 { sub } else { normal };
    let nan = ((abs >> 13) & 0x03ff) | 0x7e00;
    let special = if mant == 0 { 0x7c00 } else { nan };
    let magnitude = if abs >= 0x7f80_0000 { special } else { finite };
    sign | magnitude
}

/// f32 bits -> f16 bits, round toward zero, finite overflow saturates to the largest half
/// (spirvEmitterAlu.cpp:83-118, EmitF32BitsToF16RtzBits; V_CVT_PKRTZ_F16_F32).
pub fn f32_to_f16_rtz(bits: u32) -> u32 {
    let abs = bits & 0x7fff_ffff;
    let sign = (bits >> 16) & 0x8000;
    let exp = abs >> 23;
    let mant = abs & 0x007f_ffff;
    let shift = 126u32.wrapping_sub(exp).min(31);
    let sub = (mant | 0x0080_0000) >> shift;
    let truncated = abs >> 13;
    let normal = truncated.wrapping_sub(0x1c000).min(0x7bff);
    let finite = if abs < 0x3880_0000 { sub } else { normal };
    let nan = (truncated & 0x03ff) | 0x7e00;
    let special = if mant == 0 { 0x7c00 } else { nan };
    let magnitude = if abs >= 0x7f80_0000 { special } else { finite };
    sign | magnitude
}

/// f16 bits (low 16) -> f32 bits, exact (UnpackHalf2x16, spirvEmitterAluHelpers.cpp:193-200).
pub fn f16_to_f32(h: u32) -> u32 {
    let h = h & 0xffff;
    let sign = (h & 0x8000) << 16;
    let exp = (h >> 10) & 0x1f;
    let mant = h & 0x3ff;
    if exp == 0 {
        if mant == 0 {
            return sign;
        }
        // subnormal: mant * 2^-24
        let v = mant as f32 * f32::from_bits(0x3380_0000);
        return sign | v.to_bits();
    }
    if exp == 31 {
        return sign | 0x7f80_0000 | (mant << 13);
    }
    sign | ((exp + 112) << 23) | (mant << 13)
}

/// V_CMP_CLASS_F32 mask test (spirvEmitterAluHelpers.cpp:32-86).
pub fn class_f32(bits: u32, mask: u32) -> bool {
    let sign = bits & 0x8000_0000 != 0;
    let abs = bits & 0x7fff_ffff;
    let e = abs & 0x7f80_0000;
    let m = abs & 0x007f_ffff;
    let quiet = m & 0x0040_0000 != 0;
    let nan = e == 0x7f80_0000 && m != 0;
    let class = if nan && !quiet {
        0
    } else if nan {
        1
    } else if e == 0x7f80_0000 {
        if sign { 2 } else { 9 }
    } else if abs == 0 {
        if sign { 5 } else { 6 }
    } else if e == 0 {
        if sign { 4 } else { 7 }
    } else if sign {
        3
    } else {
        8
    };
    mask & (1 << class) != 0
}

/// Float compare kinds of V_CMP_*_F32 (frontend/translate/Vector.cpp:247-290): ordered unless
/// the name starts with N (unordered), O/U test NaN-ness (Compare.cpp:66-78). In compute with
/// MODE bit 0x10 clear the operands are flushed first (Compare.cpp:59-62,
/// spirvEmitterInstructions.h:133-147).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FCmp {
    F,
    Lt,
    Eq,
    Le,
    Gt,
    Lg,
    Ge,
    O,
    U,
    Nge,
    Nlg,
    Ngt,
    Nle,
    Neq,
    Nlt,
    Tru,
}

impl FCmp {
    pub const ALL: [FCmp; 16] = [
        FCmp::F,
        FCmp::Lt,
        FCmp::Eq,
        FCmp::Le,
        FCmp::Gt,
        FCmp::Lg,
        FCmp::Ge,
        FCmp::O,
        FCmp::U,
        FCmp::Nge,
        FCmp::Nlg,
        FCmp::Ngt,
        FCmp::Nle,
        FCmp::Neq,
        FCmp::Nlt,
        FCmp::Tru,
    ];
    pub fn name(self) -> &'static str {
        match self {
            FCmp::F => "f",
            FCmp::Lt => "lt",
            FCmp::Eq => "eq",
            FCmp::Le => "le",
            FCmp::Gt => "gt",
            FCmp::Lg => "lg",
            FCmp::Ge => "ge",
            FCmp::O => "o",
            FCmp::U => "u",
            FCmp::Nge => "nge",
            FCmp::Nlg => "nlg",
            FCmp::Ngt => "ngt",
            FCmp::Nle => "nle",
            FCmp::Neq => "neq",
            FCmp::Nlt => "nlt",
            FCmp::Tru => "tru",
        }
    }
    /// Decoder opcode name stem (VCmpLtF32 ...).
    pub fn camel(self) -> &'static str {
        match self {
            FCmp::F => "F",
            FCmp::Lt => "Lt",
            FCmp::Eq => "Eq",
            FCmp::Le => "Le",
            FCmp::Gt => "Gt",
            FCmp::Lg => "Lg",
            FCmp::Ge => "Ge",
            FCmp::O => "O",
            FCmp::U => "U",
            FCmp::Nge => "Nge",
            FCmp::Nlg => "Nlg",
            FCmp::Ngt => "Ngt",
            FCmp::Nle => "Nle",
            FCmp::Neq => "Neq",
            FCmp::Nlt => "Nlt",
            FCmp::Tru => "Tru",
        }
    }
    pub fn eval(self, a: u32, b_: u32, flush_inputs: bool) -> bool {
        let (a, b_) = if flush_inputs { (flush(a), flush(b_)) } else { (a, b_) };
        let (x, y) = (f(a), f(b_));
        let un = x.is_nan() || y.is_nan();
        match self {
            FCmp::F => false,
            FCmp::Tru => true,
            FCmp::Lt => x < y,
            FCmp::Eq => x == y,
            FCmp::Le => x <= y,
            FCmp::Gt => x > y,
            FCmp::Lg => !un && x != y,
            FCmp::Ge => x >= y,
            FCmp::O => !un,
            FCmp::U => un,
            FCmp::Nge => !(x >= y),
            FCmp::Nlg => un || x == y,
            FCmp::Ngt => !(x > y),
            FCmp::Nle => !(x <= y),
            FCmp::Neq => !(x == y),
            FCmp::Nlt => !(x < y),
        }
    }
}

/// V_BFE_U32 / V_BFE_I32 (frontend/translate/Integer.cpp:492-501): offset = src1 & 31,
/// count = min(src2 & 31, 32 - offset).
pub fn bfe(base: u32, off: u32, cnt: u32, signed: bool) -> u32 {
    let o = off & 31;
    let c = (cnt & 31).min(32 - o);
    if c == 0 {
        return 0;
    }
    let field = (base >> o) & if c == 32 { u32::MAX } else { (1u32 << c) - 1 };
    if signed && c < 32 && field & (1 << (c - 1)) != 0 { field | !((1u32 << c) - 1) } else { field }
}

/// S_BFE_U32 / S_BFE_I32 (Integer.cpp:426-440): offset = src1[4:0], count = min(src1[22:16],
/// 32 - offset); SCC = result != 0.
pub fn s_bfe(base: u32, field: u32, signed: bool) -> u32 {
    let o = field & 31;
    let raw = (field >> 16) & 0x7f;
    let c = raw.min(32 - o);
    if c == 0 {
        return 0;
    }
    let v = (base >> o) & if c == 32 { u32::MAX } else { (1u32 << c) - 1 };
    if signed && c < 32 && v & (1 << (c - 1)) != 0 { v | !((1u32 << c) - 1) } else { v }
}

/// V_FFBH_U32 / S_FLBIT_I32_B32 (Integer.cpp:237-254): leading-zero count, ~0 for zero.
pub fn ffbh_u(x: u32) -> u32 {
    if x == 0 { u32::MAX } else { x.leading_zeros() }
}

/// V_FFBH_I32 / S_FLBIT_I32 (Integer.cpp:239-246): count of bits equal to the sign, ~0 when
/// all bits equal the sign.
pub fn ffbh_i(x: u32) -> u32 {
    let bits = x ^ ((x as i32 >> 31) as u32);
    if bits == 0 { u32::MAX } else { bits.leading_zeros() }
}

/// V_FFBL_B32 / S_FF1_I32_B32: FindILsb, ~0 for zero.
pub fn ffbl(x: u32) -> u32 {
    if x == 0 { u32::MAX } else { x.trailing_zeros() }
}

/// V_ALIGNBIT_B32 / V_ALIGNBYTE_B32 (Integer.cpp:531-543).
pub fn alignbit(hi: u32, lo: u32, s: u32, bytes: bool) -> u32 {
    let shift = if bytes { (s & 3) << 3 } else { s & 31 };
    ((u64::from(hi) << 32 | u64::from(lo)) >> shift) as u32
}

/// V_PERM_B32 (Integer.cpp:545-574).
pub fn perm(high: u32, low: u32, sel: u32) -> u32 {
    let bytes = u64::from(high) << 32 | u64::from(low);
    let mut r = 0u32;
    for i in 0..4 {
        let s = (sel >> (i * 8)) & 0xff;
        let v = match s {
            0..=7 => ((bytes >> (s * 8)) & 0xff) as u32,
            8..=11 => {
                let byte = (s - 8) * 2 + 1; // byte 1, 3, 5, 7
                if (bytes >> (byte * 8 + 7)) & 1 != 0 { 0xff } else { 0 }
            }
            12 => 0,
            _ => 0xff,
        };
        r |= v << (i * 8);
    }
    r
}

/// V_MBCNT_LO/HI_U32_B32 (Integer.cpp:347-358).
pub fn mbcnt(mask: u32, acc: u32, lane: u32, lo: bool) -> u32 {
    let local = lane & 31;
    let below = if local == 0 { 0 } else { u32::MAX >> (32 - local) };
    let high_lane = lane >= 32;
    let tm = if lo {
        if high_lane { u32::MAX } else { below }
    } else if high_lane {
        below
    } else {
        0
    };
    (mask & tm).count_ones().wrapping_add(acc)
}

/// V_MUL_U32_U24 / V_MUL_I32_I24 / V_MUL_HI_* (Integer.cpp:256-271).
pub fn mul24(a: u32, b_: u32, signed: bool, high: bool) -> u32 {
    let ext = |v: u32| -> i64 {
        if signed { i64::from(((v << 8) as i32) >> 8) } else { i64::from(v & 0xff_ffff) }
    };
    let p = ext(a) * ext(b_);
    if high { (p >> 32) as u32 } else { p as u32 }
}

/// S_ADD_I32 / S_SUB_I32 SCC: signed overflow (frontend/translate/Control.cpp:149-160).
pub fn s_add_i32_overflow(a: u32, b_: u32, sub: bool) -> bool {
    if sub { (a as i32).checked_sub(b_ as i32).is_none() } else { (a as i32).checked_add(b_ as i32).is_none() }
}

/// V_CVT_PKRTZ_F16_F32 (Convert.cpp:99-105, spirvEmitterAlu.cpp:284-289).
pub fn pkrtz(a: u32, b_: u32) -> u32 {
    f32_to_f16_rtz(a) | (f32_to_f16_rtz(b_) << 16)
}

/// V_CVT_F16_F32 written as 16 bits (RTE, Convert.cpp:36-38 via WriteF16 / PackHalf2x16 RTE).
pub fn cvt_f16_f32(a: u32) -> u32 {
    f32_to_f16_rte(a)
}

/// V_CVT_PK_U8_F32 (Convert.cpp:114-124).
pub fn cvt_pk_u8(src: u32, idx: u32, acc: u32) -> u32 {
    let byte = cvt_f32_to_int(src, false).min(255);
    let shift = (idx & 3) * 8;
    (acc & !(0xff << shift)) | (byte << shift)
}

/// Integer edge values used for many integer tests.
pub const INT_EDGES: [u32; 24] = [
    0, 1, 2, 3, 7, 15, 16, 31, 32, 33, 63, 64, 0x7fff_ffff, 0x8000_0000, 0xffff_ffff, 0xffff_fffe,
    0x1234_5678, 0xdead_beef, 0x8000, 0xffff, 0x1_0000, 0xff, 0x100, 0x00ff_ff00,
];

/// Float edge values: zeros, ones, halves, denormals, extremes, infinities, NaN payloads.
pub const F32_EDGES: [u32; 32] = [
    0x0000_0000, // +0
    0x8000_0000, // -0
    0x3f80_0000, // 1
    0xbf80_0000, // -1
    0x3f00_0000, // 0.5
    0x3fc0_0000, // 1.5
    0x4020_0000, // 2.5
    0xc020_0000, // -2.5
    0x0000_0001, // min denormal
    0x007f_ffff, // max denormal
    0x8000_0001, // -min denormal
    0x0080_0000, // min normal
    0x7f7f_ffff, // max finite
    0xff7f_ffff, // -max finite
    0x7f80_0000, // +inf
    0xff80_0000, // -inf
    0x7fc0_0000, // qNaN
    0x7f80_0001, // sNaN
    0xffc1_2345, // -qNaN with payload
    0x4049_0fdb, // pi
    0x4f00_0000, // 2^31
    0x4f80_0000, // 2^32
    0xcf00_0000, // -2^31
    0x4f7f_ffff, // largest float below 2^32
    0x4eff_ffff, // largest float below 2^31
    0x3e80_0000, // 0.25
    0x3f40_0000, // 0.75
    0xbe80_0000, // -0.25
    0x4b80_0000, // 2^24
    0x477f_e000, // 65504 (max half)
    0x4780_0000, // 65536 (half overflow)
    0x3380_0000, // 2^-24 (min half denormal)
];
