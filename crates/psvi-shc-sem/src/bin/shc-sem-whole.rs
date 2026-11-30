// GPL-2.0-only. Whole-program checks on corpus compute programs, CPU only.
//
// `whole <recipes> [count] [skip]`: the `count` (default 20) smallest (after skipping `skip`) compute programs the compiler
// translates are executed by the IR interpreter on random bounded inputs (even user-data / guest-memory dwords are
// pointers into one mapped 32 MiB region, odd ones 1, so every aligned pair reads as a pointer and every V# as a large raw buffer). There is no CPU executor for the reference translator's output (it emits SPIR-V
// and no SPIR-V interpreter is available without a Vulkan device), so instead of a differential
// comparison the run checks invariants: (1) no trap; (2) no out-of-bounds / unmapped access and
// no undefined value reaching a store; (3) determinism: two runs give identical writes, and the
// writes of lanes 0..31 do not change when only 32 host lanes are launched (programs with
// subgroup ops reported separately); (4) EXEC: with EXEC preset to a partial mask (two s_mov_b32
// prepended to the guest code), every memory write in the IR is predicated (PredBegin/PredEnd).
//
// `features <recipes> <hashes file>`: counts operand features (clamp, omod, DPP, SDWA, idxen,
// offen, s_load soffset, readfirstlane) over the listed programs, for weighting bug reports.

use psvi_shc_decode::{OperandKind, decode_program};
use psvi_shc_ir::{ComputeMeta, IrOp, IrProgram, Stage};
use psvi_shc_sem::harness::Rng;
use psvi_shc_sem::interp::{Env, Wave, Write};
use psvi_shc_translate::{TranslateConfig, translate_program};
use std::collections::{BTreeMap, HashSet};
use std::path::Path;

const REGION: u64 = 0x1_0000_0000;
const REGION_BYTES: u64 = 32 << 20;

fn le_u32(b: &[u8], off: usize) -> Option<u32> {
    b.get(off..off + 4).map(|s| u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

/// Every aligned dword pair is a pointer into the region (lo in [8 MiB, 16 MiB), hi = 1); read
/// as a V# that gives base in the region, stride 0 and num_records >= 8 MiB.
fn word(i: u64, r: &mut Rng) -> u32 {
    if i % 2 == 0 { (0x0080_0000 + (r.next_u64() % (8 << 20)) as u32) & !15 } else { 1 }
}

fn env_for(user_count: u32, seed: u64) -> Env {
    let mut r = Rng(seed | 1);
    let user: Vec<u32> = (0..u64::from(user_count)).map(|i| word(i, &mut r)).collect();
    let mut env = Env::new(user);
    env.mem.map(REGION, REGION_BYTES);
    // fill the first 16 MiB + headroom with structured words; the rest stays zero
    let mut a = REGION;
    let mut i = 0u64;
    while a < REGION + (17 << 20) {
        env.mem.write_u32(a, word(i, &mut r));
        a += 4;
        i += 1;
    }
    env.step_limit = 2_000_000;
    env
}

fn uses_subgroup(ir: &IrProgram) -> bool {
    ir.blocks.iter().flat_map(|b| &b.insts).any(|i| {
        matches!(i.op, IrOp::SubgroupBallot(_) | IrOp::SubgroupReadFirstLane(_) | IrOp::SubgroupShuffle(..))
    })
}

struct RunOut {
    trap: Option<String>,
    writes: Vec<Write>,
    faults: usize,
    undefined: BTreeMap<&'static str, usize>,
    steps: usize,
}

fn run(ir: &IrProgram, env: Env) -> RunOut {
    let mut w = Wave::new(ir, env);
    let trap = w.run().err().map(|t| t.0);
    RunOut { trap, writes: w.writes, faults: w.faults.len(), undefined: w.undefined, steps: w.steps }
}

fn whole(recipes: &Path, count: usize, skip: usize) {
    psvi_shader::init(true, true).ok();
    let rec = psvi_shader::Recipes::open(recipes).expect("open recipes");
    let info = rec.info().expect("recipes info");
    let mut seen = HashSet::new();
    let mut progs = Vec::new();
    for i in 0..info.variant_count {
        let Ok(r) = rec.get(i) else { continue };
        if r.key.stage != 3 || !seen.insert(r.key.hash) {
            continue;
        }
        let Ok(p) = decode_program(r.code) else { continue };
        let mut compute = ComputeMeta::default();
        if r.input_info.len() >= 16 {
            let (x, y, z) = (le_u32(r.input_info, 0).unwrap(), le_u32(r.input_info, 4).unwrap(), le_u32(r.input_info, 8).unwrap());
            if x > 0 && y > 0 && z > 0 && x * y * z <= 1024 {
                compute.workgroup_size = [x, y, z];
            }
            compute.lds_size_dwords = le_u32(r.input_info, 12).unwrap().min(16384);
        }
        let wave = if r.wave_size == 0 { 64 } else { r.wave_size };
        progs.push((p.instructions.len(), r.key.hash, r.code.to_vec(), r.key.user_data_count, wave, compute));
    }
    progs.sort_by_key(|p| (p.0, p.1));
    println!("| program | insts | wave | translate | trap | faults | undefined->store | deterministic | lanes 0-31 same with 32 launched | memory writes not predicated under partial EXEC |");
    println!("|---|---|---|---|---|---|---|---|---|---|");
    let mut done = 0;
    let mut skipped = 0;
    for (n, hash, code, ud, wave, compute) in progs {
        if done >= count {
            break;
        }
        let cfg = TranslateConfig { stage: Stage::Compute, shader_hash: hash, wave_size: wave, user_data_count: ud, compute, run_optimizations: false, ..TranslateConfig::default() };
        let Ok(prog) = decode_program(&code) else { continue };
        let ir = match translate_program(&prog, &cfg) {
            Ok(ir) => ir,
            Err(e) => {
                println!("| {hash:016x} | {n} | {wave} | no: {e:?} | | | | | | |");
                continue;
            }
        };
        if skipped < skip {
            skipped += 1;
            continue;
        }
        done += 1;
        let lanes = wave as usize;
        let mk = |seed| {
            let mut e = env_for(ud, seed);
            e.lanes = lanes;
            e.launched = if lanes == 64 { u64::MAX } else { (1u64 << lanes) - 1 };
            e.lds = vec![0; (compute.lds_size_dwords.max(1)) as usize];
            e
        };
        let a = run(&ir, mk(hash));
        let b = run(&ir, mk(hash));
        let det = a.writes == b.writes && a.trap == b.trap;
        let undef_store = a.writes.iter().filter(|w| w.value == 0xdead_dead).count();
        // 32 launched lanes
        let half = if lanes == 64 {
            let mut e = mk(hash);
            e.launched = 0xffff_ffff;
            let h = run(&ir, e);
            let lo = |ws: &[Write]| ws.iter().filter(|w| w.lane < 32).cloned().collect::<Vec<_>>();
            if lo(&h.writes) == lo(&a.writes) {
                "yes".to_string()
            } else if uses_subgroup(&ir) {
                "differs (uses subgroup ops)".to_string()
            } else {
                "DIFFERS".to_string()
            }
        } else {
            "n/a (wave32)".to_string()
        };
        // EXEC preset: prepend s_mov_b32 exec_lo, lit ; s_mov_b32 exec_hi, lit
        let (elo, ehi) = (0x5555_5555u32, 0x0f0f_0f0fu32);
        let mut pre = vec![0xbefe_03ffu32, elo, 0xbeff_03ffu32, ehi];
        pre.extend_from_slice(&code);
        let exec_mask = u64::from(elo) | (u64::from(ehi) << 32);
        // EXEC preset to a partial mask: the translator must predicate every memory write it emits
        // (the guest program itself may legitimately widen EXEC again, e.g. s_nor_b64 exec, so a
        // dynamic per-lane check is not meaningful; this is the structural invariant)
        let exec_res = match decode_program(&pre).ok().and_then(|p| translate_program(&p, &cfg).ok()) {
            Some(ir2) => {
                let (mut total, mut bare) = (0usize, 0usize);
                for blk in &ir2.blocks {
                    let mut in_pred = false;
                    for i in &blk.insts {
                        match i.op {
                            IrOp::PredBegin(_) => in_pred = true,
                            IrOp::PredEnd => in_pred = false,
                            IrOp::BufferStore { .. }
                            | IrOp::BufferAtomic { .. }
                            | IrOp::DeviceAddrStore { .. }
                            | IrOp::SharedStore { .. }
                            | IrOp::SharedAtomic { .. }
                            | IrOp::SharedAtomic64 { .. }
                            | IrOp::ImageStore { .. }
                            | IrOp::ImageAtomic { .. } => {
                                total += 1;
                                if !in_pred {
                                    bare += 1;
                                }
                            }
                            _ => {}
                        }
                    }
                }
                let _ = exec_mask;
                format!("{bare} of {total} unpredicated")
            }
            None => "prefix not translatable".into(),
        };
        let und: Vec<String> = a.undefined.iter().take(2).map(|(k, v)| format!("{k} x{v}")).collect();
        println!(
            "| {hash:016x} | {n} | {wave} | ok ({} IR ops, {} steps) | {} | {} | {}{} | {} | {} | {} |",
            ir.inst_count(),
            a.steps,
            a.trap.clone().unwrap_or_else(|| "none".into()),
            a.faults,
            undef_store,
            if und.is_empty() { String::new() } else { format!(" [undef lanes: {}]", und.join("; ")) },
            if det { "yes" } else { "NO" },
            half,
            exec_res
        );
    }
}

fn features(recipes: &Path, hashes: &Path) {
    psvi_shader::init(true, true).ok();
    let rec = psvi_shader::Recipes::open(recipes).expect("recipes");
    let want: HashSet<u64> = std::fs::read_to_string(hashes)
        .expect("hashes")
        .lines()
        .filter_map(|l| u64::from_str_radix(l.trim(), 16).ok())
        .collect();
    let info = rec.info().expect("info");
    let mut seen = HashSet::new();
    let mut c: BTreeMap<String, usize> = BTreeMap::new();
    for i in 0..info.variant_count {
        let Ok(r) = rec.get(i) else { continue };
        if !want.contains(&r.key.hash) || !seen.insert(r.key.hash) {
            continue;
        }
        let Ok(p) = decode_program(r.code) else { continue };
        for inst in &p.instructions {
            let op = format!("{:?}", inst.opcode);
            let mut bump = |k: String| *c.entry(k).or_default() += 1;
            if inst.dst.clamp {
                bump(format!("clamp {op}"));
                bump("clamp (all)".into());
            }
            if inst.dst.omod != 0 {
                bump("omod (all)".into());
            }
            let srcs = [&inst.src0, &inst.src1, &inst.src2];
            if srcs.iter().any(|s| s.dpp || s.dpp8) {
                let s = srcs.iter().find(|s| s.dpp || s.dpp8).unwrap();
                bump(format!("dpp ctrl {:#x} bound {}", s.dpp_ctrl, s.dpp_bound_ctrl));
                bump("dpp (all)".into());
            }
            if srcs.iter().any(|s| s.sdwa_sel != 6 && s.sdwa_sel != 0 || s.sdwa_sext) || inst.dst.explicit_sdwa_dst {
                bump("sdwa (all)".into());
                if inst.dst.explicit_sdwa_dst && inst.dst.sdwa_sel != 6 {
                    bump("sdwa dst_sel != DWORD".into());
                }
            }
            if srcs.iter().any(|s| s.negate || s.absolute) && op == "VCndmaskB32" {
                bump("v_cndmask with neg/abs".into());
            }
            if op.starts_with("Buffer") || op.starts_with("Tbuffer") {
                if inst.idxen {
                    bump("mubuf idxen".into());
                }
                if inst.offen {
                    bump("mubuf offen".into());
                }
                if inst.src2.kind != OperandKind::Null && !(inst.src2.kind == OperandKind::IntegerInlineConstant && inst.src2.value == 0) {
                    bump("mubuf soffset non-zero".into());
                }
                bump("mubuf (all)".into());
            }
            if op.starts_with("SLoad") && inst.src1.kind != OperandKind::Null {
                bump(format!("s_load soffset {:?}", inst.src1.kind));
            }
            if op.starts_with("SLoad") {
                bump("s_load (all)".into());
            }
            if op.starts_with("GlobalLoad") || op.starts_with("GlobalStore") {
                bump(format!("global saddr {:?}", inst.src1.kind));
            }
        }
    }
    println!("programs {}", seen.len());
    for (k, v) in c {
        println!("{k}\t{v}");
    }
}

/// Prints the decoded instructions of one program (opcode, dst kind/reg) to inspect a finding.
fn dump(recipes: &Path, hash: u64) {
    psvi_shader::init(true, true).ok();
    let rec = psvi_shader::Recipes::open(recipes).expect("recipes");
    let info = rec.info().expect("info");
    for i in 0..info.variant_count {
        let Ok(r) = rec.get(i) else { continue };
        if r.key.hash != hash {
            continue;
        }
        println!("user_data_count {} wave {}", r.key.user_data_count, r.wave_size);
        if let Ok(p) = decode_program(r.code) {
            for inst in &p.instructions {
                println!(
                    "{:5x} {:?} dst {:?}{} src0 {:?}{} src1 {:?}{}",
                    inst.pc, inst.opcode, inst.dst.kind, inst.dst.reg, inst.src0.kind, inst.src0.reg, inst.src1.kind, inst.src1.reg
                );
            }
        }
        return;
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    match a.get(1).map(String::as_str) {
        Some("whole") => whole(Path::new(&a[2]), a.get(3).and_then(|s| s.parse().ok()).unwrap_or(20), a.get(4).and_then(|s| s.parse().ok()).unwrap_or(0)),
        Some("dump") => dump(Path::new(&a[2]), u64::from_str_radix(&a[3], 16).unwrap_or(0)),
        Some("features") => features(Path::new(&a[2]), Path::new(&a[3])),
        _ => eprintln!("usage: shc-sem-whole whole <recipes> [count] [skip translated] | features <recipes> <hashes>"),
    }
}
