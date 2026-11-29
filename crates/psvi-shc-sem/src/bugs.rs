// GPL-2.0-only. Expected failures: (case-name prefix, bug-report number). A case whose name
// starts with a listed prefix (longest match wins) is expected to fail today. The numbers are the
// bug reports of the semantic review (proposed fixes: docs/evidence/shc-sem/<n>-*.patch, local).
// `tests/semantics.rs` fails when a marked case passes: remove its line here.

/// Bug titles by number (ordered by corpus frequency x severity).
pub static TITLES: &[(u32, &str)] = &[
    (1, "shift counts not masked to 5 bits (SPIR-V shift >= 32 undefined): V/S shifts, lshl_add/or, add_lshl, alignbit/byte"),
    (2, "V_MIN/MAX/MIN3/MAX3/MED3_F32 lowered to GLSL FMin/FMax: NaN operand undefined, -0/+0 order differs"),
    (3, "clamp output modifier lowered to GLSL FClamp: NaN undefined (guest/reference 0)"),
    (4, "MUBUF addressing: idxen ignores the stride, idxen+offen wrong, sub-dword loads (ushort/ubyte/sbyte) load dwords"),
    (5, "DS_READ/WRITE_ADDTID_B32 ignore M0 (and the write is wrong)"),
    (6, "V_READFIRSTLANE_B32 reads host lane 0, not the first EXEC lane"),
    (7, "V_BFE/S_BFE offset/count not masked and clamped (SPIR-V bit-field range > 32 undefined)"),
    (8, "SALU ops that must write SCC do not: S_MIN/MAX_I32/U32, S_BCNT1_I32_B32, S_LSHL1-4_ADD_U32"),
    (9, "float-to-int conversions via unclamped OpConvertFToU/S: NaN, negative, out-of-range undefined (guest saturates, NaN -> 0)"),
    (10, "V_CNDMASK_B32 with neg/abs source modifiers ignores the modifiers"),
    (11, "DPP: row shifts cross rows, vacated/EXEC-disabled sources not handled, bound_ctrl ignored, row_ror/row_share/row_xmask unimplemented"),
    (12, "IR ops without an emitter lowering become the constant 0 (IMulHiU32/I32, BitFieldInsert, LoadInputAttr): V/S_MUL_HI_*, SDWA dst_sel"),
    (13, "VOPC float compare kinds: LG unordered, N* (NGE/NLG/NGT/NLE/NLT) ordered, O/U test src0 only"),
    (14, "V_RCP/RSQ/SQRT/LOG_F32 do not flush denormal inputs (reference flushes)"),
    (15, "S_LOAD_DWORD* ignores the SGPR offset (soffset)"),
    (16, "64-bit SALU: S_LSHL_B64/S_LSHR_B64 shift counts 32-bit, S_BFM_B64 32-bit, S_BFE_U64 via 32-bit BFE"),
    (17, "S_ANDN2/ORN2/ANDN1_SAVEEXEC: negation applied to the wrong operand"),
    (18, "f16 results: GLSL packHalf2x16 (driver rounding, RADV RTZ) instead of RTE; V_CVT_F16_F32 loses the preserved high half"),
    (19, "V_SIN/V_COS_F32: input taken as radians (guest: revolutions, sin(fract(x) * 2pi))"),
    (20, "DS_READ2/WRITE2(ST64)_B32: offset0/offset1 not scaled by 4 / 256"),
    (21, "buffer loads past num_records are not 0: the emitter ignores BufferLoad.unchecked_bounds (raw out-of-range access), S_BUFFER_LOAD marks itself unchecked"),
    (22, "V_READLANE_B32 lane index not masked to 6 bits"),
    (23, "V_FRACT_F32 not clamped below 1.0"),
    (24, "V_CVT_PK_U8_F32 wrong"),
    (25, "DS_BPERMUTE_B32: index not taken within the lane's 32-lane half; EXEC-disabled source not 0"),
    (26, "V_LDEXP_F32 as x * exp2(e): overflows/NaN where ldexp is exact"),
    (27, "V_MUL_*_U24/I24 (and V_MUL_HI_*24) skip the 24-bit extraction"),
    (28, "V_FFBH_U32/I32, S_FLBIT_I32_B32/B64: bit index instead of leading-zero count; ~0 for no bit"),
    (29, "V_MBCNT_LO/HI_U32_B32 wrong (lane >= 32 shift, HI half)"),
    (30, "DS_WRITE_B16 writes a whole dword (neighbouring half lost)"),
    (31, "GLOBAL_LOAD with SGPR base (saddr) ignores the base"),
    (32, "buffer atomic CMPSWAP emitted as OpAtomicIAdd, comparator dropped (also FMIN/FMAX)"),
    (33, "opcodes the compiler rejects (cannot translate)"),
];

/// Bugs 1-32 are fixed (2026-11-29, worker SHC4: the proposed patches reviewed against the
/// reference and applied, patches 4, 15 and 21 replaced by the compiler's own fixes that follow
/// the reference emitter; the executor models the current emitter). Open: bug 33.
pub static EXPECTED: &[(&str, u32)] = &[
    ("v_frexp_mant_f32", 33),
    ("v_frexp_exp_i32_f32", 33),
    ("v_perm_b32", 33),
    ("v_mad_u64_u32", 33),
];

/// Bug number for a case, if it is a known failure (longest matching prefix; 0 = not a failure,
/// used to carve passing cases out of a broader prefix).
pub fn expected(case: &str) -> Option<u32> {
    EXPECTED
        .iter()
        .filter(|(p, _)| case.starts_with(p))
        .max_by_key(|(p, _)| p.len())
        .map(|&(_, n)| n)
        .filter(|&n| n != 0)
}

/// The matching EXPECTED entry (prefix, number; number 0 = carve-out of a passing case).
pub fn entry(case: &str) -> Option<(&'static str, u32)> {
    EXPECTED.iter().filter(|(p, _)| case.starts_with(p)).max_by_key(|(p, _)| p.len()).copied()
}

pub fn title(n: u32) -> &'static str {
    TITLES.iter().find(|(k, _)| *k == n).map_or("", |(_, t)| t)
}
