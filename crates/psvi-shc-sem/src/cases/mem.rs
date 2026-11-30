// GPL-2.0-only. LDS, scalar memory, buffer and global memory tables. Guest memory is a sparse
// host map; buffer descriptors (V#) live in user data or behind a user-data pointer.

use crate::harness::{Case, Class, Cmp, Expect, LANES, lanes};

/// guest VA of the test buffer
const BUF: u64 = 0x0001_2340_0000;
/// guest VA of a constant table read by s_load
const TAB: u64 = 0x0002_0000_1000;

fn pattern(n: usize, seed: u32) -> Vec<u32> {
    (0..n as u32).map(|i| seed.wrapping_add(i.wrapping_mul(0x0101_0103))).collect()
}

/// V# dwords: base, stride, num_records (raw buffer; format bits irrelevant for dword loads).
fn vsharp(base: u64, stride: u32, records: u32) -> [u32; 4] {
    [base as u32, ((base >> 32) as u32 & 0xffff) | (stride << 16), records, 0x2002_4fac]
}

fn with_vsharp(c: Case, reg: u32, d: [u32; 4]) -> Case {
    c.user(reg, d[0]).user(reg + 1, d[1]).user(reg + 2, d[2]).user(reg + 3, d[3])
}

fn lane_ids() -> Vec<u32> {
    (0..LANES as u32).collect()
}

pub fn cases() -> Vec<Case> {
    let mut v = Vec::new();
    let lds_init: Vec<u32> = pattern(2048, 0x5000_0000);
    let with_lds = |mut c: Case| {
        for (i, w) in lds_init.iter().enumerate() {
            c = c.lds(4 * i as u32, *w);
        }
        c
    };
    let addr4: Vec<u32> = (0..LANES as u32).map(|l| l * 4).collect();
    let data: Vec<u32> = pattern(LANES, 0xa000_0000);
    let dsr = "frontend/translate/Memory.cpp:760-800 (DS_READ/READ2: byte address + offset; READ2 offsets x4, ST64 x256)";
    // ---- LDS ----
    v.push(with_lds(
        Case::new("ds_write_b32 / ds_read_b32 offset", Class::Lds, "DsReadB32", dsr)
            .asm(&["ds_write_b32 v2, v1 offset:16", "ds_read_b32 v10, v2 offset:16"])
            .vin(1, data.clone())
            .vin(2, addr4.clone())
            .want(Expect::Vgpr(10, data.clone(), Cmp::Exact))
            .want(Expect::Lds(16, data[0]))
            .want(Expect::Lds(16 + 63 * 4, data[63])),
    ));
    v.push(with_lds(
        Case::new("ds_read2_b32 offset0:1 offset1:9", Class::Lds, "DsRead2B32", dsr)
            .asm(&["ds_read2_b32 v[10:11], v2 offset0:1 offset1:9"])
            .vin(2, addr4.clone())
            .want(Expect::Vgpr(10, (0..LANES).map(|l| lds_init[l + 1]).collect(), Cmp::Exact))
            .want(Expect::Vgpr(11, (0..LANES).map(|l| lds_init[l + 9]).collect(), Cmp::Exact)),
    ));
    v.push(with_lds(
        Case::new("ds_read2st64_b32 offset0:1 offset1:2", Class::Lds, "DsRead2st64B32", dsr)
            .asm(&["ds_read2st64_b32 v[10:11], v2 offset0:1 offset1:2"])
            .vin(2, addr4.clone())
            .want(Expect::Vgpr(10, (0..LANES).map(|l| lds_init[l + 64]).collect(), Cmp::Exact))
            .want(Expect::Vgpr(11, (0..LANES).map(|l| lds_init[l + 128]).collect(), Cmp::Exact)),
    ));
    v.push(with_lds(
        Case::new("ds_read_b64 offset:8", Class::Lds, "DsReadB64", dsr)
            .asm(&["ds_read_b64 v[10:11], v2 offset:8"])
            .vin(2, (0..LANES as u32).map(|l| l * 8).collect())
            .want(Expect::Vgpr(10, (0..LANES).map(|l| lds_init[2 * l + 2]).collect(), Cmp::Exact))
            .want(Expect::Vgpr(11, (0..LANES).map(|l| lds_init[2 * l + 3]).collect(), Cmp::Exact)),
    ));
    v.push(with_lds(
        Case::new("ds_read_b128", Class::Lds, "DsReadB128", dsr)
            .asm(&["ds_read_b128 v[10:13], v2"])
            .vin(2, (0..LANES as u32).map(|l| l * 16).collect())
            .want(Expect::Vgpr(10, (0..LANES).map(|l| lds_init[4 * l]).collect(), Cmp::Exact))
            .want(Expect::Vgpr(13, (0..LANES).map(|l| lds_init[4 * l + 3]).collect(), Cmp::Exact)),
    ));
    let dsw = "frontend/translate/Memory.cpp:190-215 + 800-840 (DS_WRITE / WRITE2 / B8 / B16: byte-exact stores, EXEC lanes only)";
    v.push(
        Case::new("ds_write2_b32 offset0:2 offset1:5", Class::Lds, "DsWrite2B32", dsw)
            .asm(&["ds_write2_b32 v2, v1, v3 offset0:2 offset1:5"])
            .vin(1, data.clone())
            .vin(3, data.iter().map(|x| !x).collect())
            .vin(2, (0..LANES as u32).map(|l| l * 32).collect())
            .want(Expect::Lds(8, data[0]))
            .want(Expect::Lds(20, !data[0]))
            .want(Expect::Lds(63 * 32 + 8, data[63]))
            .want(Expect::Lds(63 * 32 + 20, !data[63])),
    );
    v.push(
        Case::new("ds_write_b64", Class::Lds, "DsWriteB64", dsw)
            .asm(&["ds_write_b64 v2, v[4:5] offset:8"])
            .vin(4, data.clone())
            .vin(5, data.iter().map(|x| x ^ 0xffff).collect())
            .vin(2, (0..LANES as u32).map(|l| l * 8).collect())
            .want(Expect::Lds(8, data[0]))
            .want(Expect::Lds(12, data[0] ^ 0xffff))
            .want(Expect::Lds(8 + 8 * 40 + 4, data[40] ^ 0xffff)),
    );
    // sub-dword reads
    let bytes = |i: usize| -> u32 { (lds_init[i / 4] >> ((i % 4) * 8)) & 0xff };
    let halfw = |i: usize| -> u32 { bytes(i) | bytes(i + 1) << 8 };
    let addr3: Vec<u32> = (0..LANES as u32).map(|l| l * 3 + 1).collect();
    v.push(with_lds(
        Case::new("ds_read_u8 unaligned", Class::Lds, "DsReadU8", dsr)
            .asm(&["ds_read_u8 v10, v2"])
            .vin(2, addr3.clone())
            .want(Expect::Vgpr(10, (0..LANES).map(|l| bytes(l * 3 + 1)).collect(), Cmp::Exact)),
    ));
    v.push(with_lds(
        Case::new("ds_read_i8", Class::Lds, "DsReadI8", dsr)
            .asm(&["ds_read_i8 v10, v2"])
            .vin(2, addr3.clone())
            .want(Expect::Vgpr(10, (0..LANES).map(|l| bytes(l * 3 + 1) as u8 as i8 as i32 as u32).collect(), Cmp::Exact)),
    ));
    let addr2: Vec<u32> = (0..LANES as u32).map(|l| l * 6 + 2).collect();
    v.push(with_lds(
        Case::new("ds_read_u16", Class::Lds, "DsReadU16", dsr)
            .asm(&["ds_read_u16 v10, v2"])
            .vin(2, addr2.clone())
            .want(Expect::Vgpr(10, (0..LANES).map(|l| halfw(l * 6 + 2)).collect(), Cmp::Exact)),
    ));
    v.push(with_lds(
        Case::new("ds_read_i16", Class::Lds, "DsReadI16", dsr)
            .asm(&["ds_read_i16 v10, v2"])
            .vin(2, addr2.clone())
            .want(Expect::Vgpr(10, (0..LANES).map(|l| halfw(l * 6 + 2) as u16 as i16 as i32 as u32).collect(), Cmp::Exact)),
    ));
    // byte stores from all lanes into adjacent bytes: no neighbour may be lost
    {
        let mut c = Case::new("ds_write_b8 adjacent bytes", Class::Lds, "DsWriteB8", dsw)
            .asm(&["ds_write_b8 v2, v1"])
            .vin(1, (0..LANES as u32).map(|l| 0x100 + l).collect())
            .vin(2, lane_ids());
        for w in 0..16u32 {
            let val = (0..4).fold(0u32, |a, i| a | (((w * 4 + i) & 0xff) << (8 * i)));
            c = c.want(Expect::Lds(4 * w, val));
        }
        v.push(c);
        let mut c = Case::new("ds_write_b16 adjacent halves", Class::Lds, "DsWriteB16", dsw)
            .asm(&["ds_write_b16 v2, v1"])
            .vin(1, (0..LANES as u32).map(|l| 0xabc0_0000 | l).collect())
            .vin(2, (0..LANES as u32).map(|l| l * 2).collect());
        for w in 0..32u32 {
            c = c.want(Expect::Lds(4 * w, (2 * w) | ((2 * w + 1) << 16)));
        }
        v.push(c);
    }
    // atomics
    let dsa = "frontend/translate/Memory.cpp (DS atomics: one atomic per EXEC lane, RTN returns the old value)";
    // LDS bounds (PrepareMemoryResourceAccess / EmitMemoryElementInBounds,
    // backend/spirv/spirvEmitterMemoryHelpers.cpp:441-467): plain loads read zero outside the
    // declared array; DS atomics first truncate into the 64-KiB region, then read zero and do
    // not run when the truncated index is out of range (spirvEmitterMemory.cpp:860-870).
    {
        let zeros = vec![0; LANES];
        v.push(
            Case::new("ds_read_b32 out of range reads zero", Class::Lds, "DsReadB32", "backend/spirv/spirvEmitterMemoryHelpers.cpp:441-467")
                .asm(&["ds_read_b32 v10, v2 offset:16"])
                .vin(2, lanes(&[0x7ff0]))
                .want(Expect::Vgpr(10, zeros.clone(), Cmp::Exact)),
        );
        v.push(
            Case::new("ds atomic out of range reads zero", Class::Lds, "DsAddRtnU32", "backend/spirv/spirvEmitterMemory.cpp:860-870")
                .asm(&["ds_add_rtn_u32 v10, v2, v1"])
                .vin(1, lanes(&[7]))
                .vin(2, lanes(&[0x8000]))
                .exec(1)
                .want(Expect::Vgpr(10, zeros, Cmp::Exact)),
        );
        let mut old = vec![0; LANES];
        old[0] = 1000;
        v.push(
            Case::new("ds atomic truncates before the bounds check", Class::Lds, "DsAddRtnU32", "backend/spirv/spirvEmitterMemory.cpp:860-870")
                .asm(&["ds_add_rtn_u32 v10, v2, v1"])
                .vin(1, lanes(&[7]))
                .vin(2, lanes(&[0x10040]))
                .exec(1)
                .lds(64, 1000)
                .want(Expect::Vgpr(10, old, Cmp::Exact))
                .want(Expect::Lds(64, 1007)),
        );
    }
    v.push(
        Case::new("ds_add_u32 same address", Class::Lds, "DsAddU32", dsa)
            .asm(&["ds_add_u32 v2, v1"])
            .vin(1, lane_ids())
            .vin(2, lanes(&[64]))
            .lds(64, 1000)
            .exec(0xffff_ffff_0000_ffff)
            .want(Expect::Lds(64, 1000 + (0..16).sum::<u32>() + (32..64).sum::<u32>())),
    );
    v.push(with_lds(
        Case::new("ds_add_rtn_u32 distinct", Class::Lds, "DsAddRtnU32", dsa)
            .asm(&["ds_add_rtn_u32 v10, v2, v1"])
            .vin(1, data.clone())
            .vin(2, addr4.clone())
            .want(Expect::Vgpr(10, lds_init[..LANES].to_vec(), Cmp::Exact))
            .want(Expect::Lds(4 * 7, lds_init[7].wrapping_add(data[7]))),
    ));
    for (n, op, init, model) in [
        ("ds_max_u32", "DsMaxU32", 77u32, (|a: u32, b: u32| a.max(b)) as fn(u32, u32) -> u32),
        ("ds_min_i32", "DsMinI32", 5, |a, b| (a as i32).min(b as i32) as u32),
        ("ds_and_b32", "DsAndB32", 0xffff_ffff, |a, b| a & b),
        ("ds_or_b32", "DsOrB32", 0, |a, b| a | b),
        ("ds_xor_b32", "DsXorB32", 0, |a, b| a ^ b),
    ] {
        let vals: Vec<u32> = (0..LANES as u32).map(|l| ((l * 0x0102_0305) ^ (0x8000_0000 * (l & 1))) | (1 << (l % 32))).collect();
        let fin = vals.iter().fold(init, |a, &b| model(a, b));
        v.push(Case::new(format!("{n} same address"), Class::Lds, op, dsa).asm_s(vec![format!("{n} v2, v1")]).vin(1, vals).vin(2, lanes(&[128])).lds(128, init).want(Expect::Lds(128, fin)));
    }
    // DS_APPEND / DS_CONSUME on LDS (frontend/translate/Memory.cpp:840-846, EmitAppendConsume
    // backend/spirv/spirvEmitterMemory.cpp:2152-2230): the counter at offset & 0xfffc moves by
    // the number of EXEC lanes; every EXEC lane gets the old value, the others keep v10.
    {
        let prior: Vec<u32> = (0..LANES as u32).map(|l| 0xdead_0000 | l).collect();
        for (n, op, append) in [("ds_append", "DsAppend", true), ("ds_consume", "DsConsume", false)] {
            for (tag, exec) in [("partial", 0x0000_00f0_0000_ff00u64), ("upper half only", 0x00ff_0000_0000_0000), ("full", u64::MAX)] {
                let count = exec.count_ones();
                let old = 1000u32;
                let new = if append { old + count } else { old - count };
                let want: Vec<u32> = (0..LANES).map(|l| if exec >> l & 1 != 0 { old } else { prior[l] }).collect();
                v.push(
                    Case::new(format!("{n} {tag}"), Class::Lds, op, "frontend/translate/Memory.cpp:840-846; backend/spirv/spirvEmitterMemory.cpp:2152-2230")
                        .asm_s(vec![format!("{n} v10 offset:18")])
                        .vin(10, prior.clone())
                        .exec(exec)
                        .lds(16, old)
                        .want(Expect::Vgpr(10, want, Cmp::Exact))
                        .want(Expect::Lds(16, new)),
                );
            }
        }
    }
    // SHC7: DS_MIN_F32 / DS_MAX_F32 order floats (was an unsigned min/max: wrong for negatives)
    for (n, op, init, max) in [("ds_min_f32", "DsMinF32", 0x4000_0000u32, false), ("ds_max_f32", "DsMaxF32", 0xc000_0000, true)] {
        let vals: Vec<u32> = (0..LANES as u32).map(|l| (((l as f32) - 20.5) * 1.25).to_bits()).collect();
        let fin = vals.iter().fold(init, |a, &b| crate::model::ds_fminmax(a, b, max));
        v.push(
            Case::new(format!("{n} same address"), Class::Lds, op, "frontend/translate/Memory.cpp:1181-1184")
                .asm_s(vec![format!("{n} v2, v1")])
                .vin(1, vals)
                .vin(2, lanes(&[128]))
                .lds(128, init)
                .want(Expect::Lds(128, fin)),
        );
    }
    v.push(with_lds(
        Case::new("ds_wrxchg_rtn_b32", Class::Lds, "DsWrxchgRtnB32", dsa)
            .asm(&["ds_wrxchg_rtn_b32 v10, v2, v1"])
            .vin(1, data.clone())
            .vin(2, addr4.clone())
            .want(Expect::Vgpr(10, lds_init[..LANES].to_vec(), Cmp::Exact))
            .want(Expect::Lds(4 * 9, data[9])),
    ));
    v.push(with_lds(
        Case::new("ds_cmpst_rtn_b32", Class::Lds, "DsCmpstRtnB32", dsa)
            .asm(&["ds_cmpst_rtn_b32 v10, v2, v3, v1"])
            .vin(1, data.clone())
            .vin(3, (0..LANES).map(|l| if l % 2 == 0 { lds_init[l] } else { 0 }).collect())
            .vin(2, addr4.clone())
            .want(Expect::Vgpr(10, lds_init[..LANES].to_vec(), Cmp::Exact))
            .want(Expect::Lds(0, data[0]))
            .want(Expect::Lds(4, lds_init[1])),
    ));
    // SHC7: ds_cmpst_rtn_b64 compare/swaps a whole qword through the u64 LDS view
    // (SharedAtomicCmpSwap64, Memory.cpp:1102; EmitSharedAtomic64
    // spirvEmitterMemory.cpp:2080-2121). src1 is the compare pair, src2 the swap pair
    // (DS_ATOMIC Memory.cpp:549-556; the emitter stores Arg2, compares Arg1,
    // spirvEmitterMemory.cpp:2116-2119). Lane l addresses qword l; lanes 32+ compare a
    // value that cannot match and leave the qword alone. The instruction word is a
    // .dwords raw line (no llvm-mc on this machine): opcode 0x70, offset 0,
    // vdst=10, data1=5, data0=3, addr=2. The fifth input vector (v6) is read from the
    // unused vin slot at IN_BASE+1024 by a raw ds_read_b32 (offset 0x4400).
    {
        let addr8: Vec<u32> = (0..LANES as u32).map(|l| l * 8).collect();
        let mut cmp_lo: Vec<u32> = (0..LANES as u32).map(|l| lds_init[2 * l as usize]).collect();
        let cmp_hi: Vec<u32> = (0..LANES as u32).map(|l| lds_init[2 * l as usize + 1]).collect();
        for x in cmp_lo.iter_mut().skip(32) {
            *x ^= 1;
        }
        let val_lo: Vec<u32> = (0..LANES as u32).map(|l| 0x1111_0000 | l).collect();
        let val_hi: Vec<u32> = (0..LANES as u32).map(|l| 0x2222_0000 | l).collect();
        let old_lo: Vec<u32> = (0..LANES as u32).map(|l| lds_init[2 * l as usize]).collect();
        let old_hi: Vec<u32> = (0..LANES as u32).map(|l| lds_init[2 * l as usize + 1]).collect();
        let mut c = with_lds(
            Case::new("ds_cmpst_rtn_b64", Class::Lds, "DsCmpstRtnB64", "frontend/translate/Memory.cpp:1101-1102")
                .asm(&[
                    ".dwords 0xd8d84400 0x060000fa",
                    ".dwords 0xd9c00000 0x0a050302",
                ])
                .vin(4, cmp_hi)
                .vin(5, val_lo.clone())
                .vin(2, addr8)
                .vin(3, cmp_lo),
        );
        for (l, &v) in val_hi.iter().enumerate() {
            c = c.lds(0x4400 + 4 * l as u32, v);
        }
        let c = c
            .want(Expect::Vgpr(10, old_lo, Cmp::Exact))
            .want(Expect::Vgpr(11, old_hi, Cmp::Exact));
        let mut c = c;
        for l in 0..32usize {
            c = c.want(Expect::Lds(8 * l as u32, val_lo[l])).want(Expect::Lds(8 * l as u32 + 4, val_hi[l]));
        }
        for l in 32..LANES {
            c = c.want(Expect::Lds(8 * l as u32, lds_init[2 * l])).want(Expect::Lds(8 * l as u32 + 4, lds_init[2 * l + 1]));
        }
        v.push(c);
    }
    // ADDTID (frontend/translate/Memory.cpp:848-860: (M0 & 0xffff) + offset + lane*4)
    v.push(with_lds(
        Case::new("ds_read_addtid_b32", Class::Lds, "DsReadAddtidB32", "frontend/translate/Memory.cpp:848-860")
            .asm(&["s_mov_b32 m0, s0", "ds_read_addtid_b32 v10 offset:16"])
            .user(0, 0x0001_0100)
            .want(Expect::Vgpr(10, (0..LANES).map(|l| lds_init[(0x100 + 16) / 4 + l]).collect(), Cmp::Exact)),
    ));
    v.push(
        Case::new("ds_write_addtid_b32", Class::Lds, "DsWriteAddtidB32", "frontend/translate/Memory.cpp:848-860")
            .asm(&["s_mov_b32 m0, s0", "ds_write_addtid_b32 v1 offset:8"])
            .user(0, 0x200)
            .vin(1, data.clone())
            .exec(0xffff_ffff_ffff_fffe)
            .want(Expect::Lds(0x208, 0))
            .want(Expect::Lds(0x208 + 4, data[1]))
            .want(Expect::Lds(0x208 + 4 * 63, data[63])),
    );
    // EXEC-masked LDS store
    v.push(
        Case::new("ds_write_b32 EXEC-masked", Class::Lds, "DsWriteB32", dsw)
            .asm(&["ds_write_b32 v2, v1"])
            .vin(1, data.clone())
            .vin(2, addr4.clone())
            .exec(0x8000_0000_0000_0001)
            .want(Expect::Lds(0, data[0]))
            .want(Expect::Lds(4, 0))
            .want(Expect::Lds(252, data[63])),
    );

    // ---- scalar memory ----
    let tab = pattern(64, 0xc000_0000);
    let sm = "frontend/translate/Memory.cpp (S_LOAD_DWORD*: address = s[base:base+1] + imm offset + soffset; S_BUFFER_LOAD: V# base + offset, out of range -> 0)";
    let ptr = |c: Case| c.user(0, TAB as u32).user(1, (TAB >> 32) as u32).mem(TAB, tab.clone());
    v.push(ptr(Case::new("s_load_dword imm offset", Class::ScalarMem, "SLoadDword", sm).asm(&["s_load_dword s30, s[0:1], 0x10"]).want(Expect::Sgpr(30, tab[4]))));
    v.push(ptr(Case::new("s_load_dwordx2", Class::ScalarMem, "SLoadDwordx2", sm).asm(&["s_load_dwordx2 s[30:31], s[0:1], 0x20"]).want(Expect::Sgpr(30, tab[8])).want(Expect::Sgpr(31, tab[9]))));
    v.push(ptr(Case::new("s_load_dwordx4", Class::ScalarMem, "SLoadDwordx4", sm).asm(&["s_load_dwordx4 s[32:35], s[0:1], 0x40"]).want(Expect::Sgpr(32, tab[16])).want(Expect::Sgpr(35, tab[19]))));
    v.push(ptr(Case::new("s_load_dwordx8", Class::ScalarMem, "SLoadDwordx8", sm).asm(&["s_load_dwordx8 s[32:39], s[0:1], 0x0"]).want(Expect::Sgpr(32, tab[0])).want(Expect::Sgpr(39, tab[7]))));
    v.push(ptr(Case::new("s_load_dwordx16", Class::ScalarMem, "SLoadDwordx16", sm).asm(&["s_load_dwordx16 s[32:47], s[0:1], 0x80"]).want(Expect::Sgpr(32, tab[32])).want(Expect::Sgpr(47, tab[47]))));
    v.push(ptr(Case::new("s_load_dword soffset", Class::ScalarMem, "SLoadDword", sm).asm(&["s_load_dword s30, s[0:1], s2"]).user(2, 0x24).want(Expect::Sgpr(30, tab[9]))));
    v.push(ptr(Case::new("s_load_dword pointer chain", Class::ScalarMem, "SLoadDwordx2", sm)
        .mem(TAB + 0x100, vec![(TAB + 0x40) as u32, ((TAB + 0x40) >> 32) as u32])
        .asm(&["s_load_dwordx2 s[4:5], s[0:1], 0x100", "s_load_dword s30, s[4:5], 0x8"])
        .want(Expect::Sgpr(30, tab[16 + 2]))));
    let bufd = pattern(256, 0x7000_0000);
    let vs = vsharp(BUF, 0, 256 * 4);
    v.push(with_vsharp(Case::new("s_buffer_load_dword imm", Class::ScalarMem, "SBufferLoadDword", sm).mem(BUF, bufd.clone()).asm(&["s_buffer_load_dword s30, s[4:7], 0x10"]), 4, vs).want(Expect::Sgpr(30, bufd[4])));
    v.push(with_vsharp(Case::new("s_buffer_load_dwordx4 soffset", Class::ScalarMem, "SBufferLoadDwordx4", sm).mem(BUF, bufd.clone()).asm(&["s_buffer_load_dwordx4 s[32:35], s[4:7], s2"]).user(2, 0x40), 4, vs).want(Expect::Sgpr(32, bufd[16])).want(Expect::Sgpr(35, bufd[19])));
    v.push(with_vsharp(Case::new("s_buffer_load_dwordx2", Class::ScalarMem, "SBufferLoadDwordx2", sm).mem(BUF, bufd.clone()).asm(&["s_buffer_load_dwordx2 s[30:31], s[4:7], 0x8"]), 4, vs).want(Expect::Sgpr(30, bufd[2])).want(Expect::Sgpr(31, bufd[3])));
    v.push(with_vsharp(Case::new("s_buffer_load_dword out of range -> 0", Class::ScalarMem, "SBufferLoadDword", sm).mem(BUF, bufd.clone()).asm(&["s_buffer_load_dword s30, s[4:7], 0x40"]), 4, vsharp(BUF, 0, 0x40)).want(Expect::Sgpr(30, 0)));
    v.push(with_vsharp(Case::new("s_buffer_load_dwordx8", Class::ScalarMem, "SBufferLoadDwordx8", sm).mem(BUF, bufd.clone()).asm(&["s_buffer_load_dwordx8 s[32:39], s[4:7], 0x20"]), 4, vs).want(Expect::Sgpr(32, bufd[8])).want(Expect::Sgpr(39, bufd[15])));
    // descriptor behind a pointer (SRT chain)
    {
        let d = vsharp(BUF, 0, 1024);
        v.push(
            ptr(Case::new("buffer V# loaded through a pointer", Class::ScalarMem, "SLoadDwordx4", sm))
                .mem(TAB + 0x200, d.to_vec())
                .mem(BUF, bufd.clone())
                .asm(&["s_load_dwordx4 s[8:11], s[0:1], 0x200", "s_buffer_load_dword s30, s[8:11], 0x14"])
                .want(Expect::Sgpr(30, bufd[5])),
        );
    }

    // ---- buffer ----
    let mb = "frontend/translate/Memory.cpp (MUBUF address: base + soffset + inst offset + (offen ? vaddr : 0) + (idxen ? index * stride : 0); raw out of range (>= num_records) loads 0, stores dropped)";
    let bl = |c: Case, d: [u32; 4]| with_vsharp(c.mem(BUF, bufd.clone()), 4, d);
    v.push(bl(Case::new("buffer_load_dword offen", Class::Buffer, "BufferLoadDword", mb).asm(&["buffer_load_dword v10, v2, s[4:7], 0 offen"]).vin(2, addr4.clone()), vs).want(Expect::Vgpr(10, bufd[..LANES].to_vec(), Cmp::Exact)));
    v.push(bl(Case::new("buffer_load_dword offen + offset + soffset", Class::Buffer, "BufferLoadDword", mb).asm(&["buffer_load_dword v10, v2, s[4:7], s3 offen offset:8"]).vin(2, addr4.clone()).user(3, 16), vs).want(Expect::Vgpr(10, bufd[6..6 + LANES].to_vec(), Cmp::Exact)));
    v.push(bl(Case::new("buffer_load_dword idxen stride 16", Class::Buffer, "BufferLoadDword", mb).asm(&["buffer_load_dword v10, v3, s[4:7], 0 idxen offset:4"]).vin(3, lane_ids()), vsharp(BUF, 16, 64)).want(Expect::Vgpr(10, (0..LANES).map(|l| bufd[4 * l + 1]).collect(), Cmp::Exact)));
    v.push(bl(Case::new("buffer_load_dword idxen+offen", Class::Buffer, "BufferLoadDword", mb).asm(&["buffer_load_dword v10, v[2:3], s[4:7], 0 idxen offen"]).vin(2, lane_ids()).vin(3, (0..LANES as u32).map(|l| l % 2 * 8).collect()), vsharp(BUF, 12, 64)).want(Expect::Vgpr(10, (0..LANES).map(|l| bufd[3 * l + (l % 2) * 2]).collect(), Cmp::Exact)));
    v.push(bl(Case::new("buffer_load_dword raw out of range -> 0", Class::Buffer, "BufferLoadDword", mb).asm(&["buffer_load_dword v10, v2, s[4:7], 0 offen"]).vin(2, addr4.clone()), vsharp(BUF, 0, 32 * 4)).want(Expect::Vgpr(10, (0..LANES).map(|l| if l < 32 { bufd[l] } else { 0 }).collect(), Cmp::Exact)));
    v.push(bl(Case::new("buffer_load_dword idxen index out of range -> 0", Class::Buffer, "BufferLoadDword", mb).asm(&["buffer_load_dword v10, v3, s[4:7], 0 idxen"]).vin(3, lane_ids()), vsharp(BUF, 8, 40)).want(Expect::Vgpr(10, (0..LANES).map(|l| if l < 40 { bufd[2 * l] } else { 0 }).collect(), Cmp::Exact)));
    // shc-buffer-swizzle: ADD_TID adds the lane to the index (V# dword3 bit 23,
    // shaderBindings.h:51) before scaling; swizzled addressing (dword1 bit 31, index stride
    // dword3 [22:21]) spreads the element index over stride-sized rows of
    // `1 << (index_stride + 3)` dwords (CalculateBufferAddress, spirvEmitterMemory.cpp:72-133).
    let ca = "backend/spirv/spirvEmitterMemory.cpp:72-133 (CalculateBufferAddress: ADD_TID index += lane; swizzle msb/lsb spread)";
    let add_tid = {
        let mut d = vsharp(BUF, 8, 256);
        d[3] |= 1 << 23;
        d
    };
    v.push(bl(
        Case::new("buffer_load_dword idxen ADD_TID", Class::Buffer, "BufferLoadDword", ca)
            .asm(&["buffer_load_dword v10, v3, s[4:7], 0 idxen"])
            .vin(3, vec![0; LANES]),
        add_tid,
    )
    .want(Expect::Vgpr(10, (0..LANES).map(|l| bufd[2 * l]).collect(), Cmp::Exact)));
    let swizzled = |index_stride: u32| {
        let mut d = vsharp(BUF, 16, 256);
        d[1] |= 1 << 31;
        d[3] |= index_stride << 21;
        d
    };
    v.push(bl(
        Case::new("buffer_load_dword idxen swizzle index_stride 0", Class::Buffer, "BufferLoadDword", ca)
            .asm(&["buffer_load_dword v10, v3, s[4:7], 0 idxen"])
            .vin(3, lane_ids()),
        swizzled(0),
    )
    .want(Expect::Vgpr(10, (0..LANES).map(|l| bufd[(l >> 3) * 32 + (l & 7)]).collect(), Cmp::Exact)));
    {
        let mut d = swizzled(2);
        d[1] = (d[1] & !(0x3fff << 16)) | (8 << 16);
        v.push(bl(
            Case::new("buffer_load_dword idxen swizzle index_stride 2 stride 8", Class::Buffer, "BufferLoadDword", ca)
                .asm(&["buffer_load_dword v10, v3, s[4:7], 0 idxen"])
                .vin(3, lane_ids()),
            d,
        )
        .want(Expect::Vgpr(10, (0..LANES).map(|l| bufd[(l >> 5) * 64 + (l & 31)]).collect(), Cmp::Exact)));
    }
    v.push(bl(Case::new("buffer_load_dwordx4 offen", Class::Buffer, "BufferLoadDwordx4", mb).asm(&["buffer_load_dwordx4 v[10:13], v2, s[4:7], 0 offen"]).vin(2, (0..LANES as u32).map(|l| l * 16 % 1024).collect()), vs).want(Expect::Vgpr(10, (0..LANES).map(|l| bufd[(4 * l) % 256]).collect(), Cmp::Exact)).want(Expect::Vgpr(13, (0..LANES).map(|l| bufd[(4 * l) % 256 + 3]).collect(), Cmp::Exact)));
    v.push(bl(Case::new("buffer_load_dwordx3 offen", Class::Buffer, "BufferLoadDwordx3", mb).asm(&["buffer_load_dwordx3 v[10:12], v2, s[4:7], 0 offen"]).vin(2, addr4.clone()), vs).want(Expect::Vgpr(12, (0..LANES).map(|l| bufd[l + 2]).collect(), Cmp::Exact)));
    v.push(bl(Case::new("buffer_load_ushort / ubyte / sbyte", Class::Buffer, "BufferLoadUshort", mb).asm(&["buffer_load_ushort v10, v2, s[4:7], 0 offen", "buffer_load_ubyte v11, v2, s[4:7], 0 offen offset:1", "buffer_load_sbyte v12, v2, s[4:7], 0 offen offset:3"]).vin(2, addr4.clone()), vs)
        .want(Expect::Vgpr(10, (0..LANES).map(|l| bufd[l] & 0xffff).collect(), Cmp::Exact))
        .want(Expect::Vgpr(11, (0..LANES).map(|l| (bufd[l] >> 8) & 0xff).collect(), Cmp::Exact))
        .want(Expect::Vgpr(12, (0..LANES).map(|l| (bufd[l] >> 24) as u8 as i8 as i32 as u32).collect(), Cmp::Exact)));
    {
        let mut c = bl(Case::new("buffer_store_dword EXEC-masked", Class::Buffer, "BufferStoreDword", mb).asm(&["buffer_store_dword v1, v2, s[4:7], 0 offen offset:4"]).vin(1, data.clone()).vin(2, addr4.clone()).exec(0x0000_0000_8000_0003), vs);
        c = c.want(Expect::Mem(BUF + 4, data[0])).want(Expect::Mem(BUF + 8, data[1])).want(Expect::Mem(BUF + 12, bufd[3])).want(Expect::Mem(BUF + 4 + 31 * 4, data[31])).want(Expect::Mem(BUF + 4 + 32 * 4, bufd[33]));
        v.push(c);
    }
    v.push(bl(Case::new("buffer_store_dword out of range dropped", Class::Buffer, "BufferStoreDword", mb).asm(&["buffer_store_dword v1, v2, s[4:7], 0 offen"]).vin(1, data.clone()).vin(2, addr4.clone()), vsharp(BUF, 0, 16 * 4)).want(Expect::Mem(BUF + 15 * 4, data[15])).want(Expect::Mem(BUF + 16 * 4, bufd[16])));
    v.push(bl(Case::new("buffer_store_dwordx4", Class::Buffer, "BufferStoreDwordx4", mb).asm(&["buffer_store_dwordx4 v[4:7], v2, s[4:7], 0 offen"]).vin(4, data.clone()).vin(7, data.iter().map(|x| !x).collect()).vin(2, (0..LANES as u32).map(|l| l * 16).collect()), vs).want(Expect::Mem(BUF + 16 * 5, data[5])).want(Expect::Mem(BUF + 16 * 5 + 12, !data[5])));
    v.push(bl(Case::new("buffer_atomic_add glc returns old", Class::Buffer, "BufferAtomicAdd", mb).asm(&["buffer_atomic_add v1, v2, s[4:7], 0 offen glc"]).vin(1, data.clone()).vin(2, addr4.clone()), vs).want(Expect::Vgpr(1, bufd[..LANES].to_vec(), Cmp::Exact)).want(Expect::Mem(BUF + 8, bufd[2].wrapping_add(data[2]))));
    v.push(bl(Case::new("buffer_atomic_smax", Class::Buffer, "BufferAtomicSmax", mb).asm(&["buffer_atomic_smax v1, v2, s[4:7], 0 offen"]).vin(1, data.clone()).vin(2, addr4.clone()), vs).want(Expect::Mem(BUF + 12, (bufd[3] as i32).max(data[3] as i32) as u32)));
    v.push(bl(Case::new("buffer_atomic_cmpswap glc", Class::Buffer, "BufferAtomicCmpswap", mb).asm(&["buffer_atomic_cmpswap v[4:5], v2, s[4:7], 0 offen glc"]).vin(4, data.clone()).vin(5, (0..LANES).map(|l| if l % 2 == 0 { bufd[l] } else { 1 }).collect()).vin(2, addr4.clone()), vs)
        .want(Expect::Vgpr(4, bufd[..LANES].to_vec(), Cmp::Exact))
        .want(Expect::Mem(BUF, data[0]))
        .want(Expect::Mem(BUF + 4, bufd[1])));

    // BUFFER_ATOMIC_FMIN / FMAX (BufferAtomicFMin32/FMax32, Memory.cpp:1056-1059): a
    // compare-exchange loop storing EmitFloatAtomicReplacement (spirvEmitterMemoryHelpers.cpp:866-888):
    // a NaN on either side or +0/-0 against +-0 keep the old dword; otherwise the
    // sign-magnitude key (FloatOrderKey :854-862) orders, so a positive denormal is above +0.
    // Lane l updates dword l with pair l % 8; expected values are written out per pair.
    {
        let fa = "frontend/translate/Memory.cpp:1056-1059, backend/spirv/spirvEmitterMemory.cpp:2134-2141";
        let (nan, pz, nz, den, pinf, ninf) = (0x7fc0_0000u32, 0u32, 0x8000_0000u32, 1u32, 0x7f80_0000u32, 0xff80_0000u32);
        let f = |x: f32| x.to_bits();
        // (old, src, min result, max result)
        let pairs: [(u32, u32, u32, u32); 8] = [
            (f(2.0), f(-1.0), f(-1.0), f(2.0)),
            (f(-3.0), f(-0.5), f(-3.0), f(-0.5)),
            (f(1.0), nan, f(1.0), f(1.0)),
            (nan, f(1.0), nan, nan),
            (pz, nz, pz, pz),
            (nz, pz, nz, nz),
            (den, pz, pz, den),
            (ninf, pinf, ninf, pinf),
        ];
        for (n, op, max) in [("buffer_atomic_fmin", "BufferAtomicFmin", false), ("buffer_atomic_fmax", "BufferAtomicFmax", true)] {
            let olds: Vec<u32> = (0..256).map(|i| pairs[i % 8].0).collect();
            let srcs: Vec<u32> = (0..LANES).map(|l| pairs[l % 8].1).collect();
            let mut c = with_vsharp(
                Case::new(format!("{n} glc returns old"), Class::Buffer, op, fa)
                    .mem(BUF, olds.clone())
                    .asm_s(vec![format!("{n} v1, v2, s[4:7], 0 offen glc")])
                    .vin(1, srcs)
                    .vin(2, addr4.clone()),
                4,
                vs,
            )
            .want(Expect::Vgpr(1, olds[..LANES].to_vec(), Cmp::Exact));
            for (l, p) in pairs.iter().enumerate() {
                c = c.want(Expect::Mem(BUF + 4 * l as u64, if max { p.3 } else { p.2 }));
            }
            v.push(c);
        }
    }

    // ---- global / flat ----
    let gl = "frontend/translate/Memory.cpp (FLAT/GLOBAL: 64-bit address in v[n:n+1] (or saddr + v offset) + signed imm offset)";
    let lo: Vec<u32> = (0..LANES as u64).map(|l| (BUF + l * 4) as u32).collect();
    let hi: Vec<u32> = (0..LANES as u64).map(|l| ((BUF + l * 4) >> 32) as u32).collect();
    v.push(Case::new("global_load_dword vaddr", Class::Global, "GlobalLoadDword", gl).mem(BUF, bufd.clone()).asm(&["global_load_dword v10, v[2:3], off offset:8"]).vin(2, lo.clone()).vin(3, hi.clone()).want(Expect::Vgpr(10, bufd[2..2 + LANES].to_vec(), Cmp::Exact)));
    v.push(Case::new("flat_load_dword", Class::Global, "FlatLoadDword", gl).mem(BUF, bufd.clone()).asm(&["flat_load_dword v10, v[2:3]"]).vin(2, lo.clone()).vin(3, hi.clone()).want(Expect::Vgpr(10, bufd[..LANES].to_vec(), Cmp::Exact)));
    v.push(Case::new("flat_load_dwordx2", Class::Global, "FlatLoadDwordx2", gl).mem(BUF, bufd.clone()).asm(&["flat_load_dwordx2 v[10:11], v[2:3]"]).vin(2, lo.clone()).vin(3, hi.clone()).want(Expect::Vgpr(11, bufd[1..1 + LANES].to_vec(), Cmp::Exact)));
    v.push(Case::new("global_load_dword saddr + voffset", Class::Global, "GlobalLoadDword", gl).mem(BUF, bufd.clone()).asm(&["global_load_dword v10, v2, s[0:1] offset:-4"]).user(0, (BUF + 8) as u32).user(1, ((BUF + 8) >> 32) as u32).vin(2, addr4.clone()).want(Expect::Vgpr(10, bufd[1..1 + LANES].to_vec(), Cmp::Exact)));
    v.push(Case::new("global_load_dword offset:-4 negative", Class::Global, "GlobalLoadDword", gl).mem(BUF, bufd.clone()).asm(&["global_load_dword v10, v[2:3], off offset:-4"]).vin(2, lo.iter().map(|x| x + 4).collect()).vin(3, hi.clone()).want(Expect::Vgpr(10, bufd[..LANES].to_vec(), Cmp::Exact)));
    v.push(Case::new("flat_store_dword EXEC-masked", Class::Global, "FlatStoreDword", gl).mem(BUF, bufd.clone()).asm(&["flat_store_dword v[2:3], v1 offset:4"]).vin(1, data.clone()).vin(2, lo.clone()).vin(3, hi.clone()).exec(0x1).want(Expect::Mem(BUF + 4, data[0])).want(Expect::Mem(BUF + 8, bufd[2])));
    v.push(Case::new("global_store_dwordx2", Class::Global, "GlobalStoreDwordx2", gl).mem(BUF, bufd.clone()).asm(&["global_store_dwordx2 v[2:3], v[4:5], off"]).vin(4, data.clone()).vin(5, data.iter().map(|x| !x).collect()).vin(2, (0..LANES as u64).map(|l| (BUF + l * 8) as u32).collect()).vin(3, hi.clone()).want(Expect::Mem(BUF + 8 * 3, data[3])).want(Expect::Mem(BUF + 8 * 3 + 4, !data[3])));
    v
}
