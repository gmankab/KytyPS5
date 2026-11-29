// GPL-2.0-only. Case tables, ordered roughly by corpus frequency (top-30 programs by GPU time).
// Expected values come from `crate::model` (the reference's definitions), never from the compiler.

pub mod alu;
pub mod mem;
pub mod salu;
pub mod xlane;

use crate::harness::{Case, Class, Cmp, Expect, LANES, Rng, lanes};

/// Every case.
pub fn all() -> Vec<Case> {
    let mut v = Vec::new();
    v.extend(alu::float_cases());
    v.extend(alu::int_cases());
    v.extend(alu::convert_cases());
    v.extend(alu::compare_cases());
    v.extend(salu::cases());
    v.extend(xlane::cases());
    v.extend(mem::cases());
    v
}

/// Lane-wise input combinations for an n-source op: full cross product for one or two sources
/// (chunked into 64-lane runs, at most `max_runs`), deterministic samples for three.
pub fn combos(pools: &[&[u32]], max_runs: usize, seed: u64) -> Vec<Vec<Vec<u32>>> {
    let mut rows: Vec<Vec<u32>> = Vec::new();
    match pools.len() {
        1 => rows.extend(pools[0].iter().map(|&a| vec![a])),
        2 => {
            for &a in pools[0] {
                for &b in pools[1] {
                    rows.push(vec![a, b]);
                }
            }
        }
        _ => {
            let mut r = Rng(seed | 1);
            // diagonal edges first, then random picks
            let n = pools.iter().map(|p| p.len()).max().unwrap_or(0);
            for i in 0..n {
                rows.push(pools.iter().map(|p| p[i % p.len()]).collect());
            }
            while rows.len() < max_runs * LANES {
                rows.push(pools.iter().map(|p| r.pick(p)).collect());
            }
        }
    }
    let mut runs = Vec::new();
    for chunk in rows.chunks(LANES).take(max_runs) {
        let mut srcs = vec![Vec::with_capacity(LANES); pools.len()];
        for l in 0..LANES {
            let row = &chunk[l % chunk.len()];
            for (s, v) in srcs.iter_mut().enumerate() {
                v.push(row[s]);
            }
        }
        runs.push(srcs);
    }
    runs
}

/// A VALU op on per-lane inputs in `src_regs`, result in `dst`; `model(inputs, lane)`.
/// Adds one EXEC-masked run (alternating lanes plus lane 63 off) per op.
#[allow(clippy::too_many_arguments)]
pub fn valu(
    name: &str,
    class: Class,
    opcode: &'static str,
    cite: &'static str,
    asm: &str,
    src_regs: &[u32],
    dst: u32,
    pools: &[&[u32]],
    max_runs: usize,
    cmp: Cmp,
    model: &dyn Fn(&[u32], usize) -> u32,
) -> Vec<Case> {
    let runs = combos(pools, max_runs, name.len() as u64 * 7919);
    let mut out = Vec::new();
    for (ri, srcs) in runs.iter().enumerate() {
        for masked in [false, true] {
            if masked && ri > 0 {
                continue;
            }
            let mut c = Case::new(
                format!("{name}#{ri}{}", if masked { " exec-masked" } else { "" }),
                class,
                opcode,
                cite,
            )
            .asm(&[asm]);
            for (i, &r) in src_regs.iter().enumerate() {
                c = c.vin(r, srcs[i].clone());
            }
            if masked {
                c = c.exec(0x7fff_aaaa_5555_ffff);
            }
            let init = c.vgpr_init(dst);
            let exec = c.exec_mask();
            let want: Vec<u32> = (0..LANES)
                .map(|l| {
                    if exec >> l & 1 == 0 {
                        init[l]
                    } else {
                        let ins: Vec<u32> = srcs.iter().map(|s| s[l]).collect();
                        model(&ins, l)
                    }
                })
                .collect();
            out.push(c.want(Expect::Vgpr(dst, want, cmp)));
        }
    }
    out
}

/// Uniform inputs in user data: helper for single-run checks with `lanes` broadcast.
pub fn bcast(v: u32) -> Vec<u32> {
    lanes(&[v])
}
