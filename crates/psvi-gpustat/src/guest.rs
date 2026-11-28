//! Guest (RDNA2-class) instruction counting: instruction lengths and coarse classes only.
//!
//! Follows the translator's decoder (family from the top bits, literal dword when a source
//! operand is 255, DPP/SDWA dword when VOP1/VOP2/VOPC src0 is 0xE9/0xEA/0xF9/0xFA, MIMG NSA
//! dwords, two-dword VOP3/VOP3P/SMEM/VMEM/DS/FLAT/EXP) and stops at `s_endpgm` like it does
//! (unless the next dword is a branch target).

/// Instruction class counts of one guest program.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GuestStats {
    /// Dwords decoded (up to the final s_endpgm).
    pub dwords: u64,
    /// Instructions decoded.
    pub insts: u64,
    /// Scalar ALU (SOP1/SOP2/SOPK/SOPC) and SOPP other than branches/waits.
    pub salu: u64,
    /// Vector ALU (VOP1/VOP2/VOPC/VOP3/VOP3P/VINTRP).
    pub valu: u64,
    /// Scalar memory.
    pub smem: u64,
    /// Buffer / global / flat memory.
    pub vmem: u64,
    /// Image instructions (incl. BVH intersect).
    pub mimg: u64,
    /// LDS / GDS.
    pub ds: u64,
    /// Exports.
    pub exp: u64,
    /// Branches (s_branch, s_cbranch_*).
    pub branches: u64,
    /// s_waitcnt / s_nop / s_barrier and similar.
    pub sched: u64,
    /// DPP/SDWA-modified vector ops.
    pub dpp_sdwa: u64,
    /// Dwords loaded by s_buffer_load_dword* (scalar loads through a buffer descriptor).
    pub sbuf_dwords: u64,
    /// Highest VGPR referenced + 1 (rough: operand fields, +3 for multi-dword memory data).
    pub vgprs: u64,
    /// The decode ran into an unknown family before s_endpgm.
    pub truncated: bool,
}

fn v9(st: &mut GuestStats, field: u32, extra: u64) {
    // 9-bit source operand: 256..511 are VGPRs.
    if (256..512).contains(&field) {
        st.vgprs = st.vgprs.max((field - 256) as u64 + 1 + extra);
    }
}

fn v8(st: &mut GuestStats, field: u32, extra: u64) {
    st.vgprs = st.vgprs.max(field as u64 + 1 + extra);
}

fn literal_src(code: u32) -> bool {
    code == 255
}

/// Decodes `code` (dwords) and counts instructions.
pub fn count(code: &[u32]) -> GuestStats {
    let mut st = GuestStats::default();
    let mut targets = std::collections::HashSet::new();
    let mut i = 0usize;
    while i < code.len() {
        let w = code[i];
        let w1 = code.get(i + 1).copied().unwrap_or(0);
        let mut len = 1usize;
        let mut endpgm = false;
        if w & 0x8000_0000 == 0 {
            // VOP2 / VOP1 / VOPC
            let enc = (w >> 25) & 0x3f;
            let src0 = w & 0x1ff;
            st.valu += 1;
            // SDWA (0xF9) / DPP (0xFA, 0xE9, 0xEA): src0 VGPR in the extra dword; SDWA's S0/S1
            // bits (23 / 31) turn src0 / vsrc1 into scalar or constant operands.
            let sdwa = src0 == 0xf9;
            let src1_scalar = sdwa && (w1 >> 31) & 1 == 1;
            match src0 {
                0xf9 if (w1 >> 23) & 1 == 0 => v8(&mut st, w1 & 0xff, 1),
                0xfa | 0xe9 | 0xea => v8(&mut st, w1 & 0xff, 1),
                0xf9 => {}
                _ => v9(&mut st, src0, 1),
            }
            if enc != 0x3f && !src1_scalar {
                v8(&mut st, (w >> 9) & 0xff, 1);
            }
            // v_readfirstlane_b32 (VOP1 op 2) writes an SGPR
            if enc != 0x3e && !(enc == 0x3f && (w >> 9) & 0xff == 2) {
                v8(&mut st, (w >> 17) & 0xff, 1);
            }
            if enc != 0x3e && enc != 0x3f {
                let op2 = (w >> 25) & 0x3f;
                if matches!(op2, 0x20 | 0x21 | 0x2c | 0x2d | 0x37 | 0x38) {
                    len += 1; // madmk/madak/fmamk/fmaak literal
                }
            }
            if matches!(src0, 0xe9 | 0xea | 0xf9 | 0xfa) {
                len += 1;
                st.dpp_sdwa += 1;
            } else if literal_src(src0) {
                len += 1;
            }
        } else if w & 0xc000_0000 == 0x8000_0000 {
            let opc = (w >> 23) & 0x7f;
            match opc {
                0x7d => {
                    // SOP1
                    st.salu += 1;
                    if literal_src(w & 0xff) {
                        len += 1;
                    }
                }
                0x7e => {
                    // SOPC
                    st.salu += 1;
                    if literal_src(w & 0xff) || literal_src((w >> 8) & 0xff) {
                        len += 1;
                    }
                }
                0x7f => {
                    // SOPP
                    let sop = (w >> 16) & 0x7f;
                    match sop {
                        1 => endpgm = true,
                        2 | 4..=9 | 0x17..=0x1a => {
                            st.branches += 1;
                            let simm = (w & 0xffff) as i16 as i64;
                            let t = i as i64 + 1 + simm;
                            if t >= 0 {
                                targets.insert(t as usize);
                            }
                        }
                        _ => st.sched += 1,
                    }
                }
                o if o >= 0x60 => {
                    // SOPK: s_setreg_imm32_b32 (0x15) carries a literal
                    st.salu += 1;
                    if (w >> 23) & 0x1f == 0x15 {
                        len += 1;
                    }
                }
                _ => {
                    // SOP2
                    st.salu += 1;
                    if literal_src(w & 0xff) || literal_src((w >> 8) & 0xff) {
                        len += 1;
                    }
                }
            }
        } else {
            match w >> 26 {
                0x32 => {
                    // VINTRP
                    st.valu += 1;
                    v8(&mut st, (w >> 18) & 0xff, 0);
                    v8(&mut st, w & 0xff, 0);
                }
                0x33 | 0x35 => {
                    st.valu += 1;
                    len = 2;
                    let (s0, s1, s2) = (w1 & 0x1ff, (w1 >> 9) & 0x1ff, (w1 >> 18) & 0x1ff);
                    let vop3_op = (w >> 16) & 0x3ff;
                    // promoted compares (< 0x100) and readlane-type ops write an SGPR
                    if w >> 26 == 0x33
                        || (vop3_op >= 0x100 && !matches!(vop3_op, 0x182 | 0x360 | 0x362))
                    {
                        v8(&mut st, w & 0xff, 1);
                    }
                    v9(&mut st, s0, 1);
                    v9(&mut st, s1, 1);
                    v9(&mut st, s2, 1);
                    if literal_src(s0) || literal_src(s1) || literal_src(s2) {
                        len += 1;
                    }
                }
                0x36 => {
                    st.ds += 1;
                    len = 2;
                    v8(&mut st, w1 & 0xff, 0);
                    v8(&mut st, (w1 >> 8) & 0xff, 1);
                    v8(&mut st, (w1 >> 16) & 0xff, 1);
                    v8(&mut st, (w1 >> 24) & 0xff, 3);
                }
                0x37 | 0x38 | 0x3a => {
                    st.vmem += 1;
                    len = 2;
                    v8(&mut st, w1 & 0xff, 1);
                    v8(&mut st, (w1 >> 8) & 0xff, 3);
                    if w >> 26 == 0x37 {
                        v8(&mut st, (w1 >> 24) & 0xff, 3);
                    }
                }
                0x3c => {
                    st.mimg += 1;
                    len = 2 + ((w >> 1) & 3) as usize;
                    v8(&mut st, w1 & 0xff, 3);
                    v8(&mut st, (w1 >> 8) & 0xff, 3);
                }
                0x3d => {
                    st.smem += 1;
                    len = 2;
                    st.sbuf_dwords += match (w >> 18) & 0xff {
                        8 => 1,
                        9 => 2,
                        10 => 4,
                        11 => 8,
                        12 => 16,
                        _ => 0,
                    };
                }
                0x3e => {
                    st.exp += 1;
                    len = 2;
                    for k in 0..4 {
                        v8(&mut st, (w1 >> (8 * k)) & 0xff, 0);
                    }
                }
                _ => {
                    st.truncated = true;
                    break;
                }
            }
        }
        st.insts += 1;
        i += len;
        if endpgm && (i >= code.len() || !targets.contains(&i)) {
            break;
        }
    }
    st.dwords = i.min(code.len()) as u64;
    st
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lengths() {
        // s_mov_b32 s0, literal ; v_mov_b32 v0, s0 ; v_add_f32 (vop3) ; s_endpgm ; junk
        let code = [
            0xbe80_03ff,
            0x1234_5678, // SOP1 with literal
            0x7e00_0200, // VOP1 v_mov_b32
            0xd503_0000,
            0x0000_0101, // VOP3 (2 dwords)
            0xbf81_0000, // s_endpgm
            0xffff_ffff,
        ];
        let s = count(&code);
        assert_eq!(s.insts, 4);
        assert_eq!(s.dwords, 6);
        assert_eq!(s.salu, 1);
        assert_eq!(s.valu, 2);
        assert!(!s.truncated);
        // empty / garbage input never panics
        assert_eq!(count(&[]).insts, 0);
        let g = count(&[0xffff_ffff; 8]);
        assert!(g.insts <= 8);
    }

    #[test]
    fn branch_over_endpgm() {
        // s_cbranch_scc0 +1 ; s_endpgm ; s_nop ; s_endpgm
        let code = [0xbf84_0001, 0xbf81_0000, 0xbf80_0000, 0xbf81_0000];
        let s = count(&code);
        assert_eq!(s.insts, 4);
        assert_eq!(s.branches, 1);
    }
}
