// GPL-2.0-only. Instruction-level semantics tests: guest code (encodings from an RDNA2 assembler)
// is translated, the IR is evaluated per lane by a small CPU interpreter, and the final registers
// are compared with values computed from the reference translator's semantics (cited per test).
// CPU only.

use psvi_shc_decode::decode_program;
use psvi_shc_ir::{IrOp, IrProgram, Stage, ValueId};
use psvi_shc_translate::{FinalState, TranslateConfig, translate_program_with_state};
use std::collections::HashMap;

const S_ENDPGM: [u8; 4] = [0x00, 0x00, 0x81, 0xbf];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum V {
    U(u32),
    B(bool),
}

impl V {
    fn u(self) -> u32 {
        match self {
            V::U(x) => x,
            V::B(b) => {
                if b {
                    u32::MAX
                } else {
                    0
                }
            }
        }
    }
    fn b(self) -> bool {
        match self {
            V::B(b) => b,
            V::U(x) => x != 0,
        }
    }
}

/// Evaluates straight-line IR for one lane of a wave.
struct Lane<'a> {
    defs: &'a HashMap<ValueId, IrOp>,
    user: &'a [u32],
    lane: u32,
    memo: HashMap<ValueId, V>,
}

impl Lane<'_> {
    fn eval(&mut self, v: ValueId) -> V {
        if let Some(&x) = self.memo.get(&v) {
            return x;
        }
        let op = self.defs.get(&v).unwrap_or_else(|| panic!("value {v:?} not defined")).clone();
        let mut e = |x: ValueId| self.eval(x);
        let r = match op {
            IrOp::ConstU32(x) | IrOp::ConstF32(x) => V::U(x),
            IrOp::ConstBool(b) => V::B(b),
            IrOp::GetUserData(i) => V::U(self.user.get(i as usize).copied().unwrap_or(0)),
            IrOp::GetSubgroupLocalInvocationId | IrOp::GetLocalInvocationId(0) => V::U(self.lane),
            IrOp::GetLocalInvocationId(_) | IrOp::GetWorkgroupId(_) => V::U(0),
            IrOp::IAdd(a, b) => V::U(e(a).u().wrapping_add(e(b).u())),
            IrOp::ISub(a, b) => V::U(e(a).u().wrapping_sub(e(b).u())),
            IrOp::IMul(a, b) => V::U(e(a).u().wrapping_mul(e(b).u())),
            IrOp::BitAnd(a, b) => V::U(e(a).u() & e(b).u()),
            IrOp::BitOr(a, b) => V::U(e(a).u() | e(b).u()),
            IrOp::BitXor(a, b) => V::U(e(a).u() ^ e(b).u()),
            IrOp::BitNot(a) => V::U(!e(a).u()),
            IrOp::Shl(a, b) => V::U(e(a).u().wrapping_shl(e(b).u())),
            IrOp::LShr(a, b) => V::U(e(a).u().wrapping_shr(e(b).u())),
            IrOp::AShr(a, b) => V::U((e(a).u() as i32).wrapping_shr(e(b).u()) as u32),
            IrOp::BitcastF32ToU32(a) | IrOp::BitcastU32ToF32(a) => V::U(e(a).u()),
            IrOp::Select { cond, if_true, if_false } => {
                if e(cond).b() {
                    e(if_true)
                } else {
                    e(if_false)
                }
            }
            IrOp::CmpEq(a, b) => V::B(e(a).u() == e(b).u()),
            IrOp::CmpNe(a, b) => V::B(e(a).u() != e(b).u()),
            IrOp::CmpLtU(a, b) => V::B(e(a).u() < e(b).u()),
            IrOp::CmpLeU(a, b) => V::B(e(a).u() <= e(b).u()),
            IrOp::CmpGtU(a, b) => V::B(e(a).u() > e(b).u()),
            IrOp::CmpGeU(a, b) => V::B(e(a).u() >= e(b).u()),
            IrOp::CmpLtS(a, b) => V::B((e(a).u() as i32) < (e(b).u() as i32)),
            IrOp::CmpLeS(a, b) => V::B((e(a).u() as i32) <= (e(b).u() as i32)),
            IrOp::CmpGtS(a, b) => V::B((e(a).u() as i32) > (e(b).u() as i32)),
            IrOp::CmpGeS(a, b) => V::B((e(a).u() as i32) >= (e(b).u() as i32)),
            IrOp::BoolNot(a) => V::B(!e(a).b()),
            IrOp::BoolAnd(a, b) => V::B(e(a).b() & e(b).b()),
            IrOp::BoolOr(a, b) => V::B(e(a).b() | e(b).b()),
            IrOp::BoolXor(a, b) => V::B(e(a).b() ^ e(b).b()),
            other => panic!("interpreter: unsupported op {other:?}"),
        };
        self.memo.insert(v, r);
        r
    }
}

fn run(bytes: &[u8], user: &[u32]) -> (IrProgram, FinalState) {
    let mut b = bytes.to_vec();
    b.extend_from_slice(&S_ENDPGM);
    let words: Vec<u32> = b.chunks(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let prog = decode_program(&words).expect("decode");
    let cfg = TranslateConfig {
        stage: Stage::Compute,
        wave_size: 64,
        user_data_count: user.len() as u32,
        run_optimizations: false,
        ..TranslateConfig::default()
    };
    translate_program_with_state(&prog, &cfg).expect("translate")
}

/// Value of `v` in every lane of a 64-lane wave.
fn lanes(ir: &IrProgram, user: &[u32], v: ValueId) -> Vec<V> {
    let defs: HashMap<ValueId, IrOp> =
        ir.blocks.iter().flat_map(|b| b.insts.iter().map(|i| (i.id, i.op.clone()))).collect();
    (0..64)
        .map(|lane| Lane { defs: &defs, user, lane, memo: HashMap::new() }.eval(v))
        .collect()
}

/// V_CMPX combines with the current EXEC (reference Translate.cpp:732-738, WriteVectorMask:
/// "replacing EXEC with the ungated comparison would reactivate lanes").
#[test]
fn cmpx_ands_with_exec() {
    // v_cmpx_gt_u32 8, v0 ; v_cmpx_lt_u32 3, v0
    let code = [0x88, 0x00, 0xa8, 0x7d, 0x83, 0x00, 0xa2, 0x7d];
    let (ir, st) = run(&code, &[]);
    let exec = lanes(&ir, &[], st.exec.unwrap());
    for (lane, v) in exec.iter().enumerate() {
        assert_eq!(v.b(), (4..8).contains(&lane), "lane {lane}");
    }
}

/// V_CNDMASK_B32 (VOP3) selects with the mask register it names, not VCC (reference
/// Integer.cpp:576-588, ReadMask Translate.cpp:625-653): a compare result in s[4:5], and mask
/// words in user-data SGPRs s[0:1] tested at the lane's bit.
#[test]
fn cndmask_uses_named_mask() {
    // v_cmp_lt_u32_e64 s[4:5], 5, v0 ; v_cndmask_b32_e64 v1, 1, 2, s[4:5] ;
    // v_cndmask_b32_e64 v2, 1, 2, s[0:1]
    let code = [
        0x04, 0x00, 0xc1, 0xd4, 0x85, 0x00, 0x02, 0x02, 0x01, 0x00, 0x01, 0xd5, 0x81, 0x04, 0x11, 0x00, 0x02, 0x00,
        0x01, 0xd5, 0x81, 0x04, 0x01, 0x00,
    ];
    let user = [0x0000_00f0, 0x0000_0001];
    let (ir, st) = run(&code, &user);
    let v1 = lanes(&ir, &user, st.vgpr[&1]);
    let v2 = lanes(&ir, &user, st.vgpr[&2]);
    for lane in 0..64usize {
        assert_eq!(v1[lane].u(), if lane > 5 { 2 } else { 1 }, "v1 lane {lane}");
        let bit = if lane < 32 { (user[0] >> lane) & 1 } else { (user[1] >> (lane - 32)) & 1 };
        assert_eq!(v2[lane].u(), if bit != 0 { 2 } else { 1 }, "v2 lane {lane}");
    }
}

/// S_ADD_U32 / S_ADDC_U32 chain a 64-bit add through SCC; S_ADD_I32 sets SCC on signed overflow
/// (reference Control.cpp:89-106 ADD_U32, Scalar.cpp S_ADD_SUB_I32).
#[test]
fn scalar_carry_chain_and_signed_overflow() {
    // s_add_u32 s8, s0, s1 ; s_addc_u32 s9, s2, s3 ; s_add_i32 s10, s4, s5
    let code = [0x00, 0x01, 0x08, 0x80, 0x02, 0x03, 0x09, 0x82, 0x04, 0x05, 0x0a, 0x81];
    for &(lo_a, lo_b, hi_a, hi_b, ia, ib) in &[
        (0xffff_ffffu32, 1u32, 5u32, 7u32, 0x7fff_ffffu32, 1u32),
        (10, 20, 0xffff_ffff, 0, 5, 1),
        (0xffff_fffe, 1, 0xffff_ffff, 0, 0x8000_0000, 0xffff_ffff),
    ] {
        let user = [lo_a, lo_b, hi_a, hi_b, ia, ib, 0, 0];
        let (ir, st) = run(&code, &user);
        let at = |v| lanes(&ir, &user, v)[0];
        let sum = (u64::from(hi_a) << 32 | u64::from(lo_a)).wrapping_add(u64::from(hi_b) << 32 | u64::from(lo_b));
        assert_eq!(at(st.sgpr[&8]).u(), sum as u32);
        assert_eq!(at(st.sgpr[&9]).u(), (sum >> 32) as u32);
        assert_eq!(at(st.sgpr[&10]).u(), ia.wrapping_add(ib));
        let overflow = (ia as i32).checked_add(ib as i32).is_none();
        assert_eq!(at(st.scc.unwrap()).b(), overflow, "SCC of s_add_i32 {ia:#x}+{ib:#x}");
    }
}

/// V_ADD_CO_U32 writes its carry to the named mask (exec-masked), V_ADD_CO_CI_U32 adds it back
/// (reference Control.cpp:89-106 with vector = true).
#[test]
fn vector_carry_out_and_in() {
    // v_add_co_u32 v2, vcc, v0, s0 ; v_add_co_ci_u32_e64 v3, vcc, 0, v0, vcc
    let code = [0x02, 0x6a, 0x0f, 0xd7, 0x00, 0x01, 0x00, 0x02, 0x03, 0x6a, 0x28, 0xd5, 0x80, 0x00, 0xaa, 0x01];
    let user = [0xffff_fffeu32];
    let (ir, st) = run(&code, &user);
    let v2 = lanes(&ir, &user, st.vgpr[&2]);
    let v3 = lanes(&ir, &user, st.vgpr[&3]);
    for lane in 0..64u32 {
        let (r, carry) = lane.overflowing_add(user[0]);
        assert_eq!(v2[lane as usize].u(), r, "v2 lane {lane}");
        assert_eq!(v3[lane as usize].u(), lane + u32::from(carry), "v3 lane {lane}");
    }
}

/// V_CMP_CLASS_F32 tests every class bit of the mask (reference EmitClassMaskBits,
/// spirvEmitterAluHelpers.cpp:32-86).
#[test]
fn cmp_class_honours_mask() {
    // v_cmp_class_f32_e64 vcc, s0, s1
    let code = [0x6a, 0x00, 0x88, 0xd4, 0x00, 0x02, 0x00, 0x02];
    let cases: &[(u32, u32, bool)] = &[
        (0xff80_0000, 1 << 2, true),  // -inf, class -inf
        (0xff80_0000, 1 << 9, false), // -inf, class +inf
        (0x7f80_0000, 1 << 9, true),
        (0x7fc0_0000, 1 << 1, true),  // quiet NaN
        (0x7fc0_0000, 1 << 0, false), // not signalling
        (0x7f80_0001, 1 << 0, true),  // signalling NaN
        (0x3f80_0000, 1 << 8, true),  // +1.0 positive normal
        (0x3f80_0000, 1 << 3, false),
        (0x8000_0000, 1 << 5, true), // -0
        (0x0000_0000, 1 << 5, false),
        (0x0000_0001, 1 << 7, true), // +denorm
        (0x8000_0001, 0x3ff & !(1 << 4), false),
    ];
    for &(bits, mask, want) in cases {
        let user = [bits, mask];
        let (ir, st) = run(&code, &user);
        let vcc = lanes(&ir, &user, st.vcc.unwrap());
        assert_eq!(vcc[0].b(), want, "class({bits:#x}, {mask:#x})");
    }
}
