//! `shc-planmap --recipes <file> --store <file> [--modules FILE] [--module ID] [--verbose]`
//!
//! Feasibility of the reference-plan resource source (SHC6): can every guest memory instruction
//! of a module be paired with the reference's `MemoryInfo` entries of its stored resource plan?
//!
//! The reference appends one `MemoryInfo` per IR memory instruction while it translates
//! (`Translator::AddMemoryInfo`, frontend/translate/Memory.cpp:218-222), in translation order: the
//! blocks of the goto-eliminated graph, instructions in order. A guest instruction split into
//! per-dword IR instructions (S_LOAD :356-379, FLAT_LOAD :561-585, FLAT_STORE :587-614) appends
//! entries with `component_index` 1.. after its first. The plan keeps `memory_info` as translated
//! (ExtractResourcePlan, ir/passes/ResourceMaterialization.cpp:1861) with `resource` / `sampler`
//! patched to the tracked resource index for every collected instruction
//! (ResourceTracking.cpp:610-616). The pc is NOT stored in the entry (it lives in the IR
//! instruction's `MemoryFlags`), so this tool pairs entries with our decoded instructions by order
//! and checks every field both sides know (kind, offsets, dmask, data size, formats, flags).
//! CPU only, read-only on recipes and store.

use psvi_shc::decode::{Family, Instruction, Opcode, decode_program};
use psvi_shc_review::OwnedRecipe;
use psvi_walk::old::decode::{MemoryInfo, Plan};
use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::path::Path;

/// The reference's `ResourceKind` of a decoded memory instruction (Memory.cpp:31-63).
fn kind_of(i: &Instruction) -> Option<i32> {
    Some(match i.family {
        Family::Smem => {
            if matches!(
                i.opcode,
                Opcode::SLoadDword | Opcode::SLoadDwordx2 | Opcode::SLoadDwordx4 | Opcode::SLoadDwordx8 | Opcode::SLoadDwordx16
            ) {
                2
            } else {
                1
            }
        }
        Family::Mubuf | Family::Mtbuf => 3,
        Family::Flat => match i.memory_segment {
            1 => 8,
            2 => 7,
            _ => 5,
        },
        Family::Ds => {
            if i.gds {
                10
            } else {
                9
            }
        }
        Family::Mimg => 11,
        _ => return None,
    })
}

/// Fields of the first entry of a guest instruction that must equal the decoded instruction.
fn mismatch(i: &Instruction, m: &MemoryInfo) -> Option<&'static str> {
    let k = kind_of(i)?;
    // a load through a GPU-selected descriptor becomes IndirectBuffer (ResourceTracking.cpp:5942-5969)
    let same = m.kind == k || (m.kind == 4 && (k == 1 || k == 3));
    if !same {
        return Some("kind");
    }
    if m.offset() != i.offset {
        return Some("offset");
    }
    if m.words[3] != i.secondary_offset {
        return Some("secondary offset");
    }
    if k == 11 && m.words[4] != i.dmask {
        return Some("dmask");
    }
    if m.words[6] != i.data_bits {
        return Some("data bits");
    }
    if m.typed() != i.typed || m.formatted() != i.formatted || m.idxen() != i.idxen || m.offen() != i.offen {
        return Some("flags");
    }
    if k == 11 && m.words[11] != i.image_sample_flags {
        return Some("sample flags");
    }
    None
}

#[derive(Default)]
struct Stat {
    modules: usize,
    no_plan: usize,
    complete: usize,
    entries: usize,
    paired: usize,
    indexed: usize,
    out_of_range: usize,
    first_fail: BTreeMap<String, usize>,
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let arg = |n: &str| a.iter().position(|x| x == n).and_then(|i| a.get(i + 1)).cloned();
    let (Some(recipes), Some(store)) = (arg("--recipes"), arg("--store")) else {
        eprintln!("usage: shc-planmap --recipes <file> --store <file> [--modules FILE] [--module ID] [--verbose]");
        std::process::exit(2);
    };
    let verbose = a.iter().any(|x| x == "--verbose");
    let only: Option<HashSet<u64>> = arg("--modules").map(|f| {
        fs::read_to_string(f)
            .expect("read --modules")
            .lines()
            .filter_map(|l| l.split_whitespace().next())
            .filter_map(|m| u64::from_str_radix(m, 16).ok())
            .collect()
    });
    let one = arg("--module").and_then(|m| u64::from_str_radix(&m, 16).ok());
    psvi_shader::init(true, true).ok();
    let rec = psvi_shader::Recipes::open(Path::new(&recipes)).expect("open recipes");
    let st = psvi_shader::Store::open(Path::new(&store)).expect("open store");
    let info = rec.info().expect("recipes info");
    let mut seen = HashSet::new();
    let mut stats: BTreeMap<String, Stat> = BTreeMap::new();
    for ix in 0..info.variant_count {
        let Ok(r) = rec.get(ix) else { continue };
        if !seen.insert(r.module_id) || st.find_module(r.module_id).is_err() {
            continue;
        }
        if only.as_ref().is_some_and(|s| !s.contains(&r.module_id)) || one.is_some_and(|m| m != r.module_id) {
            continue;
        }
        let o = OwnedRecipe::from_recipe(&r);
        let s = stats.entry(o.stage_class().to_string()).or_default();
        s.modules += 1;
        let plan: Option<Plan> = st
            .find_program(&o.key)
            .and_then(|p| st.load_plan(p))
            .and_then(|p| p.serialize())
            .ok()
            .and_then(|b| psvi_walk::old::decode::decode(b.bytes()).ok());
        let Some(plan) = plan else {
            s.no_plan += 1;
            continue;
        };
        let Ok(prog) = decode_program(&o.code) else { continue };
        let fail = pair(&prog.instructions, &plan, o.stage == 1 || o.stage == 4, verbose.then_some(o.module_id));
        s.entries += plan.memory_info.len();
        for m in &plan.memory_info {
            let n = match m.kind {
                1 | 3 => plan.buffers.len(),
                11 => plan.images.len(),
                _ => continue,
            };
            s.indexed += 1;
            s.out_of_range += usize::from(m.resource() as usize >= n);
        }
        match fail {
            Ok(n) => {
                s.complete += 1;
                s.paired += n;
            }
            Err((n, why)) => {
                s.paired += n;
                *s.first_fail.entry(why).or_default() += 1;
            }
        }
    }
    for (stage, s) in &stats {
        println!(
            "{stage:<8} modules {:>4}  no plan {:>3}  every entry paired {:>4} ({:5.1}%)  entries paired {}/{}",
            s.modules,
            s.no_plan,
            s.complete,
            100.0 * s.complete as f64 / s.modules.max(1) as f64,
            s.paired,
            s.entries
        );
        println!("    resource-indexed entries {}, index beyond the plan's list {}", s.indexed, s.out_of_range);
        let mut v: Vec<_> = s.first_fail.iter().collect();
        v.sort_by(|x, y| y.1.cmp(x.1));
        for (w, n) in v.into_iter().take(12) {
            println!("    {n:5}  {w}");
        }
    }
}

/// Pairs plan entries with guest memory instructions in translation order. The order used is
/// the one of our structurized graph (the reference translates the goto-eliminated graph,
/// ShaderRecompiler.cpp:606); returns the number of entries paired or the first failure.
fn pair(insts: &[Instruction], plan: &Plan, vertex: bool, verbose: Option<u64>) -> Result<usize, (usize, String)> {
    let order = translation_order(insts);
    let mem: Vec<&Instruction> = order.iter().filter_map(|&k| insts.get(k)).filter(|i| kind_of(i).is_some()).collect();
    let mut e = 0usize;
    let entries = &plan.memory_info;
    for (n, i) in mem.iter().enumerate() {
        let Some(m) = entries.get(e) else {
            if vertex && i.family == Family::Mubuf && i.formatted {
                continue;
            }
            return Err((e, format!("guest memory instruction without entry ({:?})", i.family)));
        };
        // vertex fetch: GetAttribute, no memory instruction (ResourceTracking.cpp Tracker ctor note)
        if vertex && i.family == Family::Mubuf && i.formatted && mismatch(i, m).is_some() {
            continue;
        }
        if let Some(w) = mismatch(i, m) {
            if let Some(id) = verbose {
                eprintln!("{id:016x}: entry {e} vs guest #{n} pc {:#x} {:?}: {w} (entry kind {} offset {} words {:?})", i.pc, i.opcode, m.kind, m.offset(), m.words);
            }
            return Err((e, format!("{w} ({:?})", i.family)));
        }
        e += 1;
        while entries.get(e).is_some_and(|x| x.words[7] > 0 && x.kind == m.kind) {
            e += 1;
        }
        // DS_READ2 / DS_WRITE2 with two offsets: a second entry at the secondary offset (Memory.cpp:776-835)
        let two = matches!(
            i.opcode,
            Opcode::DsRead2B32 | Opcode::DsRead2St64B32 | Opcode::DsRead2B64 | Opcode::DsRead2St64B64
                | Opcode::DsWrite2B32 | Opcode::DsWrite2St64B32 | Opcode::DsWrite2B64 | Opcode::DsWrite2St64B64
        );
        if two && i.offset != i.secondary_offset && entries.get(e).is_some_and(|x| x.kind == m.kind && x.offset() == i.secondary_offset) {
            e += 1;
        }
    }
    if e < entries.len() {
        return Err((e, format!("entries after the last guest memory instruction (kind {})", entries[e].kind)));
    }
    Ok(e)
}

/// Instruction indices in the order of our structurized graph's blocks.
fn translation_order(insts: &[Instruction]) -> Vec<usize> {
    let prog = psvi_shc::decode::Program { instructions: insts.to_vec(), decoded_words: 0, has_swap_pc: false };
    let g = psvi_shc::ir::build_graph(&prog);
    match psvi_shc::ir::structurize(&g) {
        Ok(s) => s.blocks.iter().flat_map(|b| b.inst_begin..b.inst_end).collect(),
        Err(_) => (0..insts.len()).collect(),
    }
}
