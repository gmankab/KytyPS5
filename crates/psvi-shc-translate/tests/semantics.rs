// GPL-2.0-only. Instruction-level semantics tests: guest code (encodings from an RDNA2 assembler)
// is translated, the IR is evaluated per lane by a small CPU interpreter, and the final registers
// are compared with values computed from the reference translator's semantics (cited per test).
// CPU only.

use psvi_shc_decode::decode_program;
use psvi_shc_ir::{BlockId, ComputeMeta, IrOp, IrProgram, IrTerminator, Stage, ValueId};
use psvi_shc_translate::{FinalState, TranslateConfig, translate_program_with_state};
use std::collections::HashMap;

const S_ENDPGM: [u8; 4] = [0x00, 0x00, 0x81, 0xbf];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum V {
    U(u32),
    B(bool),
    /// a ballot (four mask words)
    W([u32; 4]),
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
            V::W(w) => w[0],
        }
    }
    fn b(self) -> bool {
        match self {
            V::B(b) => b,
            V::U(x) => x != 0,
            V::W(w) => w.iter().any(|&x| x != 0),
        }
    }
}

/// Executes the IR for a whole 64-lane wave on the CPU (test-only): blocks run in control-flow
/// order, every branch condition must be wave-uniform (the translator branches on votes and
/// SCC), phis pick the incoming value of the block executed last, `PredBegin`/`PredEnd`
/// predicate the bracketed instruction per lane. LDS and buffer stores go to `mem`.
struct Wave<'a> {
    ir: &'a IrProgram,
    user: &'a [u32],
    vals: HashMap<ValueId, Vec<V>>,
    /// (space, dword index) -> value; space 0 = LDS, 1 + buffer id = buffers
    mem: HashMap<(u32, u32), u32>,
}

const LANES: usize = 64;

fn f(v: V) -> f32 {
    f32::from_bits(v.u())
}

impl<'a> Wave<'a> {
    fn new(ir: &'a IrProgram, user: &'a [u32]) -> Self {
        Self { ir, user, vals: HashMap::new(), mem: HashMap::new() }
    }

    fn get(&self, v: ValueId) -> &Vec<V> {
        self.vals.get(&v).unwrap_or_else(|| panic!("value {v:?} not computed"))
    }

    fn run(&mut self) {
        let mut cur = 0usize;
        let mut prev: Option<BlockId> = None;
        for _step in 0..10_000 {
            let blk = &self.ir.blocks[cur];
            let mut pred: Option<Vec<bool>> = None;
            for inst in &blk.insts {
                if let IrOp::PredBegin(c) = inst.op {
                    pred = Some(self.get(c).iter().map(|x| x.b()).collect());
                    continue;
                }
                if let IrOp::PredEnd = inst.op {
                    pred = None;
                    continue;
                }
                let r = self.eval(&inst.op, prev, pred.as_deref());
                if let Some(mut r) = r {
                    if let Some(p) = &pred {
                        for (l, x) in r.iter_mut().enumerate() {
                            if !p[l] {
                                *x = V::U(0);
                            }
                        }
                    }
                    self.vals.insert(inst.id, r);
                }
            }
            prev = Some(BlockId(cur as u32));
            match &blk.terminator {
                IrTerminator::Return => return,
                IrTerminator::Branch(t) => cur = t.0 as usize,
                IrTerminator::CondBranch { cond, true_bb, false_bb, .. } => {
                    let c = self.get(*cond);
                    let first = c[0].b();
                    assert!(c.iter().all(|x| x.b() == first), "divergent branch condition in block {cur}");
                    cur = if first { true_bb.0 as usize } else { false_bb.0 as usize };
                }
            }
        }
        panic!("step limit");
    }

    fn eval(&mut self, op: &IrOp, prev: Option<BlockId>, pred: Option<&[bool]>) -> Option<Vec<V>> {
        let lane_map = |w: &Self, a: ValueId, f: &dyn Fn(V) -> V| -> Vec<V> { w.get(a).iter().map(|&x| f(x)).collect() };
        let bin = |w: &Self, a: ValueId, b: ValueId, f: &dyn Fn(V, V) -> V| -> Vec<V> {
            w.get(a).iter().zip(w.get(b)).map(|(&x, &y)| f(x, y)).collect()
        };
        let all = |v: V| vec![v; LANES];
        let active = |l: usize| pred.is_none_or(|p| p[l]);
        Some(match op.clone() {
            IrOp::ConstU32(x) | IrOp::ConstF32(x) => all(V::U(x)),
            IrOp::ConstBool(b) => all(V::B(b)),
            IrOp::GetUserData(i) => all(V::U(self.user.get(i as usize).copied().unwrap_or(0))),
            IrOp::GetSubgroupLocalInvocationId | IrOp::GetLocalInvocationId(0) => (0..LANES as u32).map(V::U).collect(),
            IrOp::GetLocalInvocationId(_) | IrOp::GetWorkgroupId(_) => all(V::U(0)),
            IrOp::IAdd(a, b) => bin(self, a, b, &|x, y| V::U(x.u().wrapping_add(y.u()))),
            IrOp::ISub(a, b) => bin(self, a, b, &|x, y| V::U(x.u().wrapping_sub(y.u()))),
            IrOp::IMul(a, b) => bin(self, a, b, &|x, y| V::U(x.u().wrapping_mul(y.u()))),
            IrOp::BitAnd(a, b) => bin(self, a, b, &|x, y| V::U(x.u() & y.u())),
            IrOp::BitOr(a, b) => bin(self, a, b, &|x, y| V::U(x.u() | y.u())),
            IrOp::BitXor(a, b) => bin(self, a, b, &|x, y| V::U(x.u() ^ y.u())),
            IrOp::BitNot(a) => lane_map(self, a, &|x| V::U(!x.u())),
            IrOp::BitCount(a) => lane_map(self, a, &|x| V::U(x.u().count_ones())),
            IrOp::FindILsb(a) => lane_map(self, a, &|x| V::U(if x.u() == 0 { u32::MAX } else { x.u().trailing_zeros() })),
            IrOp::Shl(a, b) => bin(self, a, b, &|x, y| V::U(x.u().wrapping_shl(y.u()))),
            IrOp::LShr(a, b) => bin(self, a, b, &|x, y| V::U(x.u().wrapping_shr(y.u()))),
            IrOp::AShr(a, b) => bin(self, a, b, &|x, y| V::U((x.u() as i32).wrapping_shr(y.u()) as u32)),
            IrOp::BitcastF32ToU32(a) | IrOp::BitcastU32ToF32(a) => self.get(a).clone(),
            IrOp::Select { cond, if_true, if_false } => {
                let (c, t, f) = (self.get(cond), self.get(if_true), self.get(if_false));
                (0..LANES).map(|l| if c[l].b() { t[l] } else { f[l] }).collect()
            }
            IrOp::CmpEq(a, b) => bin(self, a, b, &|x, y| V::B(x.u() == y.u())),
            IrOp::CmpNe(a, b) => bin(self, a, b, &|x, y| V::B(x.u() != y.u())),
            IrOp::CmpLtU(a, b) => bin(self, a, b, &|x, y| V::B(x.u() < y.u())),
            IrOp::CmpLeU(a, b) => bin(self, a, b, &|x, y| V::B(x.u() <= y.u())),
            IrOp::CmpGtU(a, b) => bin(self, a, b, &|x, y| V::B(x.u() > y.u())),
            IrOp::CmpGeU(a, b) => bin(self, a, b, &|x, y| V::B(x.u() >= y.u())),
            IrOp::CmpLtS(a, b) => bin(self, a, b, &|x, y| V::B((x.u() as i32) < (y.u() as i32))),
            IrOp::CmpLeS(a, b) => bin(self, a, b, &|x, y| V::B((x.u() as i32) <= (y.u() as i32))),
            IrOp::CmpGtS(a, b) => bin(self, a, b, &|x, y| V::B((x.u() as i32) > (y.u() as i32))),
            IrOp::CmpGeS(a, b) => bin(self, a, b, &|x, y| V::B((x.u() as i32) >= (y.u() as i32))),
            IrOp::BoolNot(a) => lane_map(self, a, &|x| V::B(!x.b())),
            IrOp::BoolAnd(a, b) => bin(self, a, b, &|x, y| V::B(x.b() & y.b())),
            IrOp::BoolOr(a, b) => bin(self, a, b, &|x, y| V::B(x.b() | y.b())),
            IrOp::BoolXor(a, b) => bin(self, a, b, &|x, y| V::B(x.b() ^ y.b())),
            IrOp::FAdd(a, b) => bin(self, a, b, &|x, y| V::U((f(x) + f(y)).to_bits())),
            IrOp::FSub(a, b) => bin(self, a, b, &|x, y| V::U((f(x) - f(y)).to_bits())),
            IrOp::FMul(a, b) => bin(self, a, b, &|x, y| V::U((f(x) * f(y)).to_bits())),
            IrOp::FMax(a, b) => bin(self, a, b, &|x, y| V::U(f(x).max(f(y)).to_bits())),
            IrOp::FMin(a, b) => bin(self, a, b, &|x, y| V::U(f(x).min(f(y)).to_bits())),
            IrOp::FNeg(a) => lane_map(self, a, &|x| V::U((-f(x)).to_bits())),
            IrOp::FAbs(a) => lane_map(self, a, &|x| V::U(f(x).abs().to_bits())),
            IrOp::U32ToF32(a) => lane_map(self, a, &|x| V::U((x.u() as f32).to_bits())),
            IrOp::F32ToU32(a) => lane_map(self, a, &|x| V::U(f(x) as u32)),
            IrOp::FFma(a, b, c) | IrOp::FMad(a, b, c) => {
                let fused = matches!(op, IrOp::FFma(..));
                let (x, y, z) = (self.get(a).clone(), self.get(b).clone(), self.get(c).clone());
                (0..LANES)
                    .map(|l| {
                        let r = if fused { f(x[l]).mul_add(f(y[l]), f(z[l])) } else { f(x[l]) * f(y[l]) + f(z[l]) };
                        V::U(r.to_bits())
                    })
                    .collect()
            }
            IrOp::SubgroupBallot(a) => {
                let v = self.get(a);
                let mut w = [0u32; 4];
                for (l, x) in v.iter().enumerate() {
                    if x.b() {
                        w[l / 32] |= 1 << (l % 32);
                    }
                }
                all(V::W(w))
            }
            IrOp::ExtractElement { composite, index } => lane_map(self, composite, &|x| match x {
                V::W(w) => V::U(w[index as usize]),
                other => panic!("extract from {other:?}"),
            }),
            IrOp::Phi { incoming } => {
                let p = prev.expect("phi in entry block");
                let (_, v) = incoming.iter().find(|(b, _)| *b == p).expect("phi has no incoming for predecessor");
                self.get(*v).clone()
            }
            IrOp::SharedStore { byte_offset, value } => {
                let (o, v) = (self.get(byte_offset).clone(), self.get(value).clone());
                for l in (0..LANES).filter(|&l| active(l)) {
                    self.mem.insert((0, o[l].u() / 4), v[l].u());
                }
                return None;
            }
            IrOp::SharedLoad { byte_offset } => {
                let o = self.get(byte_offset).clone();
                o.iter().map(|x| V::U(self.mem.get(&(0, x.u() / 4)).copied().unwrap_or(0))).collect()
            }
            IrOp::Barrier { .. } => return None,
            other => panic!("interpreter: unsupported op {other:?}"),
        })
    }
}

fn assemble(bytes: &[u8]) -> Vec<u32> {
    let mut b = bytes.to_vec();
    b.extend_from_slice(&S_ENDPGM);
    b.chunks(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

fn run(bytes: &[u8], user: &[u32]) -> (IrProgram, FinalState) {
    let prog = decode_program(&assemble(bytes)).expect("decode");
    let cfg = TranslateConfig {
        stage: Stage::Compute,
        wave_size: 64,
        user_data_count: user.len() as u32,
        compute: ComputeMeta { workgroup_size: [64, 1, 1], lds_size_dwords: 1024, inputs: None },
        run_optimizations: false,
        ..TranslateConfig::default()
    };
    translate_program_with_state(&prog, &cfg).expect("translate")
}

/// Runs the program on one wave; returns the executed wave (values and memory).
fn exec<'a>(ir: &'a IrProgram, user: &'a [u32]) -> Wave<'a> {
    let mut w = Wave::new(ir, user);
    w.run();
    w
}

/// Value of `v` in every lane after running the program.
fn lanes(ir: &IrProgram, user: &[u32], v: ValueId) -> Vec<V> {
    exec(ir, user).get(v).clone()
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

// ---- execution model: EXEC-masked writes, mask words, wave votes, loop-carried registers ----

/// VALU writes keep the old value in lanes EXEC disables (reference WriteRawU32,
/// Translate.cpp:325-338, `Select(exec, value, old)`).
#[test]
fn valu_write_is_exec_masked() {
    // v_cmpx_gt_u32 8, v0 ; v_mov_b32 v1, 7      (v1 starts 0)
    let code = [0x88, 0x00, 0xa8, 0x7d, 0x87, 0x02, 0x02, 0x7e];
    let (ir, st) = run(&code, &[]);
    let v1 = lanes(&ir, &[], st.vgpr[&1]);
    for (lane, v) in v1.iter().enumerate() {
        assert_eq!(v.u(), if lane < 8 { 7 } else { 0 }, "lane {lane}");
    }
}

/// S_AND_SAVEEXEC_B64 saves both EXEC words and narrows EXEC; restoring EXEC from the saved
/// pair re-enables every lane (reference S_SAVEEXEC, Control.cpp:72-88; S_MOV_B64 :286-312).
#[test]
fn saveexec_saves_words_and_restores() {
    // v_mov_b32 v1, 5 ; v_cmp_gt_u32 vcc, 10, v0 ; s_and_saveexec_b64 s[4:5], vcc ;
    // v_mov_b32 v1, 9 ; s_mov_b64 exec, s[4:5] ; v_mov_b32 v2, v1
    let code = [
        0x85, 0x02, 0x02, 0x7e, 0x8a, 0x00, 0x88, 0x7d, 0x6a, 0x24, 0x84, 0xbe, 0x89, 0x02, 0x02, 0x7e, 0x04, 0x04, 0xfe,
        0xbe, 0x01, 0x03, 0x04, 0x7e,
    ];
    let (ir, st) = run(&code, &[]);
    let w = exec(&ir, &[]);
    for lane in 0..64usize {
        assert_eq!(w.get(st.vgpr[&2])[lane].u(), if lane < 10 { 9 } else { 5 }, "v2 lane {lane}");
        assert!(w.get(st.exec.unwrap())[lane].b(), "exec restored in lane {lane}");
    }
    // the saved pair holds the full-wave EXEC words
    assert_eq!(w.get(st.sgpr[&4])[0].u(), u32::MAX);
    assert_eq!(w.get(st.sgpr[&5])[0].u(), u32::MAX);
}

/// EXEC words follow per-lane EXEC: S_BCNT1_I32_B64 and S_FF1_I32_B64 on EXEC and on an SGPR
/// copy of it count/find the enabled lanes (reference Scalar.cpp:240-252, ReadU32Pair
/// Translate.cpp:477, VectorMask/BallotMask :117-134).
#[test]
fn exec_words_count_and_find() {
    // s_mov_b64 s[6:7], exec ; v_cmp_lt_u32 vcc, v0, s0 ; s_and_saveexec_b64 s[4:5], vcc ;
    // s_bcnt1_i32_b64 s8, exec ; s_mov_b64 s[10:11], exec ; s_ff1_i32_b64 s9, s[10:11]
    let code = [
        0x7e, 0x04, 0x86, 0xbe, 0x6a, 0x00, 0xc1, 0xd4, 0x00, 0x01, 0x00, 0x02, 0x6a, 0x24, 0x84, 0xbe, 0x7e, 0x10, 0x88,
        0xbe, 0x7e, 0x04, 0x8a, 0xbe, 0x0a, 0x14, 0x89, 0xbe,
    ];
    for n in [0u32, 1, 31, 33, 64] {
        let user = [n];
        let (ir, st) = run(&code, &user);
        let w = exec(&ir, &user);
        assert_eq!(w.get(st.sgpr[&8])[0].u(), n, "bcnt of exec with {n} lanes");
        assert_eq!(w.get(st.sgpr[&9])[0].u(), if n == 0 { u32::MAX } else { 0 }, "ff1 with {n} lanes");
        let lo = if n >= 32 { u32::MAX } else { (1u32 << n) - 1 };
        let hi = if n >= 64 { u32::MAX } else if n > 32 { (1u32 << (n - 32)) - 1 } else { 0 };
        assert_eq!(w.get(st.sgpr[&10])[0].u(), lo);
        assert_eq!(w.get(st.sgpr[&11])[0].u(), hi);
        assert_eq!(w.get(st.sgpr[&6])[0].u(), u32::MAX);
    }
}

/// S_CBRANCH_EXECZ is a wave vote: the body runs when any lane is enabled (reference
/// AddBranchCondition / ConditionRef, Translate.cpp:742-763, spirvEmitterFlow.cpp:886).
/// The interpreter rejects any branch whose condition differs between lanes.
#[test]
fn execz_branch_is_a_wave_vote() {
    // v_cmp_gt_u32 vcc, 3, v0 ; s_and_saveexec_b64 s[4:5], vcc ; s_cbranch_execz +2 ;
    // v_mov_b32 v1, 11 ; s_or_b64 exec, exec, s[4:5] ; v_mov_b32 v2, v1
    let code = [
        0x83, 0x00, 0x88, 0x7d, 0x6a, 0x24, 0x84, 0xbe, 0x02, 0x00, 0x88, 0xbf, 0x8b, 0x02, 0x02, 0x7e, 0x7e, 0x04, 0xfe,
        0x88, 0x01, 0x03, 0x04, 0x7e,
    ];
    let (ir, st) = run(&code, &[]);
    let v2 = lanes(&ir, &[], st.vgpr[&2]);
    for (lane, v) in v2.iter().enumerate() {
        assert_eq!(v.u(), if lane < 3 { 11 } else { 0 }, "lane {lane}");
    }
}

/// S_CBRANCH_VCCZ votes on VCC: lanes 0..39 set VCC, so the wave does not branch and the move
/// runs in every lane (the write is not masked by VCC, only EXEC).
#[test]
fn vccz_branch_is_a_wave_vote() {
    // v_cmp_gt_u32 vcc, 40, v0 ; s_cbranch_vccz +1 ; v_mov_b32 v1, 3 ; v_mov_b32 v2, v1
    let code = [0xa8, 0x00, 0x88, 0x7d, 0x01, 0x00, 0x86, 0xbf, 0x83, 0x02, 0x02, 0x7e, 0x01, 0x03, 0x04, 0x7e];
    let (ir, st) = run(&code, &[]);
    assert!(lanes(&ir, &[], st.vgpr[&2]).iter().all(|v| v.u() == 3));
}

/// Memory stores run only in EXEC lanes (reference: memory ops take EXEC, Memory.cpp:730).
#[test]
fn lds_store_is_exec_masked() {
    // v_lshlrev_b32 v3, 2, v0 ; v_cmp_gt_u32 vcc, 4, v0 ; s_and_saveexec_b64 s[4:5], vcc ;
    // ds_write_b32 v3, v0 ; s_mov_b64 exec, s[4:5]
    let code = [
        0x82, 0x00, 0x06, 0x34, 0x84, 0x00, 0x88, 0x7d, 0x6a, 0x24, 0x84, 0xbe, 0x00, 0x00, 0x34, 0xd8, 0x03, 0x00, 0x00,
        0x00, 0x04, 0x04, 0xfe, 0xbe,
    ];
    let (ir, _) = run(&code, &[]);
    let w = exec(&ir, &[]);
    let mut stored: Vec<(u32, u32)> = w.mem.iter().filter(|(k, _)| k.0 == 0).map(|(k, v)| (k.1, *v)).collect();
    stored.sort_unstable();
    assert_eq!(stored, vec![(0, 0), (1, 1), (2, 2), (3, 3)]);
}

/// SGPR lane masks: a compare into s[8:9], S_ANDN2_B64 with EXEC, S_MOV_B64 and S_NOT_B64 keep
/// the per-lane mask and the words consistent (reference S_U64_MASK Integer.cpp:73-129,
/// S_MOV_B64 Control.cpp:286-312).
#[test]
fn sgpr_mask_logic_keeps_lanes_and_words() {
    // v_cmp_gt_u32_e64 s[8:9], 10, v0 ; s_andn2_b64 s[10:11], exec, s[8:9] ;
    // v_cndmask_b32_e64 v1, 0, 1, s[10:11] ; s_mov_b64 s[12:13], s[10:11] ;
    // s_not_b64 s[14:15], s[12:13] ; v_cndmask_b32_e64 v2, 0, 1, s[14:15]
    let code = [
        0x08, 0x00, 0xc4, 0xd4, 0x8a, 0x00, 0x02, 0x02, 0x7e, 0x08, 0x8a, 0x8a, 0x01, 0x00, 0x01, 0xd5, 0x80, 0x02, 0x29,
        0x00, 0x0a, 0x04, 0x8c, 0xbe, 0x0c, 0x08, 0x8e, 0xbe, 0x02, 0x00, 0x01, 0xd5, 0x80, 0x02, 0x39, 0x00,
    ];
    let (ir, st) = run(&code, &[]);
    let w = exec(&ir, &[]);
    for lane in 0..64usize {
        assert_eq!(w.get(st.vgpr[&1])[lane].u(), u32::from(lane >= 10), "v1 lane {lane}");
        assert_eq!(w.get(st.vgpr[&2])[lane].u(), u32::from(lane < 10), "v2 lane {lane}");
    }
    assert_eq!(w.get(st.sgpr[&10])[0].u(), !0x3ff);
    assert_eq!(w.get(st.sgpr[&11])[0].u(), u32::MAX);
    assert_eq!(w.get(st.sgpr[&14])[0].u(), 0x3ff);
    assert_eq!(w.get(st.sgpr[&15])[0].u(), 0);
}

/// A register first written in a loop body and read at the loop header on the next iteration
/// carries its value (reference: SSA over the CFG, SsaRewrite.cpp).
#[test]
fn loop_carried_registers() {
    // s_mov_b32 s2, 0 ; L: s_add_u32 s3, s3, 2 ; v_add_nc_u32 v4, v4, v0 ; s_add_u32 s2, s2, 1 ;
    // s_cmp_lt_u32 s2, 5 ; s_cbranch_scc1 L ; v_mov_b32 v1, s3
    let code = [
        0x80, 0x03, 0x82, 0xbe, 0x03, 0x82, 0x03, 0x80, 0x04, 0x01, 0x08, 0x4a, 0x02, 0x81, 0x02, 0x80, 0x02, 0x85, 0x0a,
        0xbf, 0xfb, 0xff, 0x85, 0xbf, 0x03, 0x02, 0x02, 0x7e,
    ];
    let (ir, st) = run(&code, &[]);
    let w = exec(&ir, &[]);
    for lane in 0..64usize {
        assert_eq!(w.get(st.vgpr[&1])[lane].u(), 10, "s3 after 5 iterations");
        assert_eq!(w.get(st.vgpr[&4])[lane].u(), 5 * lane as u32, "v4 lane {lane}");
    }
}

/// VALU float classes the top programs use most (V_MUL/V_MAC/V_MAX/V_FMA/V_ADD, conversions;
/// reference Vector.cpp:489-504, Convert.cpp).
#[test]
fn float_alu_and_conversions() {
    // v_cvt_f32_u32 v1, v0 ; v_mul_f32 v2, 0.5, v1 ; v_mov_b32 v3, 1.0 ; v_mac_f32 v3, v1, v2 ;
    // v_max_f32_e64 v4, v3, s0 ; v_cvt_u32_f32 v5, v4 ; v_fma_f32 v6, v1, 2.0, -v1 ;
    // v_add_f32_e64 v7, v1, -4.0
    let code = [
        0x00, 0x0d, 0x02, 0x7e, 0xf0, 0x02, 0x04, 0x10, 0xf2, 0x02, 0x06, 0x7e, 0x01, 0x05, 0x06, 0x3e, 0x04, 0x00, 0x10,
        0xd5, 0x03, 0x01, 0x00, 0x02, 0x04, 0x0f, 0x0a, 0x7e, 0x06, 0x00, 0x4b, 0xd5, 0x01, 0xe9, 0x05, 0x84, 0x07, 0x00,
        0x03, 0xd5, 0x01, 0xef, 0x01, 0x02,
    ];
    let user = [100.0f32.to_bits()];
    let (ir, st) = run(&code, &user);
    let w = exec(&ir, &user);
    for lane in 0..64usize {
        let l = lane as f32;
        let at = |r: u32| f32::from_bits(w.get(st.vgpr[&r])[lane].u());
        assert_eq!(at(2), l * 0.5);
        assert_eq!(at(3), 1.0 + l * (l * 0.5), "mac lane {lane}");
        assert_eq!(at(4), (1.0 + l * (l * 0.5)).max(100.0));
        assert_eq!(w.get(st.vgpr[&5])[lane].u(), (1.0 + l * (l * 0.5)).max(100.0) as u32);
        assert_eq!(at(6), l);
        assert_eq!(at(7), l - 4.0);
    }
}

/// V_MAC_F32 / V_MAD_F32 round the product before the add; V_FMA_F32 does not (reference
/// EmitFPMad32 vs EmitFPFma32, spirvEmitterAlu.cpp:201-220). a = 1 + 2^-12: a*a rounds to
/// 1 + 2^-11, so a*a - (1 + 2^-11) is 0 unfused and 2^-24 fused.
#[test]
fn mac_is_unfused_fma_is_fused() {
    // v_mov_b32 v1, s0 ; v_mov_b32 v2, s0 ; v_mov_b32 v3, s1 ; v_mac_f32 v3, v1, v2 ;
    // v_fma_f32 v4, s0, s0, s1
    let code = [
        0x00, 0x02, 0x02, 0x7e, 0x00, 0x02, 0x04, 0x7e, 0x01, 0x02, 0x06, 0x7e, 0x01, 0x05, 0x06, 0x3e, 0x04, 0x00, 0x4b,
        0xd5, 0x00, 0x00, 0x04, 0x00,
    ];
    let a = 1.0f32 + 2f32.powi(-12);
    let c = -(1.0f32 + 2f32.powi(-11));
    let user = [a.to_bits(), c.to_bits()];
    let (ir, st) = run(&code, &user);
    let w = exec(&ir, &user);
    assert_eq!(f32::from_bits(w.get(st.vgpr[&3])[0].u()), 0.0, "mac unfused");
    assert_eq!(f32::from_bits(w.get(st.vgpr[&4])[0].u()), 2f32.powi(-24), "fma fused");
}
