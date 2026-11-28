//! Exploration: for every oracle stage, how many store/recipe programs share (stage, code hash,
//! user-data count), and which programs neither knows. Paths from PSVI_ORACLE, PSVI_SHADER_STORE.
use psvi_resolve::oracle::{Oracle, STATUS_EXECUTED};
use psvi_resolve::programs::Programs;
use std::collections::{BTreeMap, HashMap, HashSet};

fn main() {
    let o = Oracle::open(std::path::Path::new(&std::env::var("PSVI_ORACLE").unwrap())).unwrap();
    let _ = psvi_shader::init(false, true);
    let p = Programs::open(std::path::Path::new(
        &std::env::var("PSVI_SHADER_STORE").unwrap(),
    ))
    .unwrap();
    let mut groups: HashMap<(u32, u64, u32), HashSet<u64>> = HashMap::new();
    for k in p.keys() {
        groups
            .entry((k.stage, k.hash, k.user_data_count))
            .or_default()
            .insert(k.packed_hash());
    }
    let mut hist: BTreeMap<(u32, usize), (usize, usize)> = BTreeMap::new();
    let mut missing: BTreeMap<(u32, u64), usize> = BTreeMap::new();
    for op in &o.ops {
        if op.status != STATUS_EXECUTED || op.flags & 8 == 0 {
            continue;
        }
        for s in op.slots.iter().filter(|s| s.present()) {
            let n = groups
                .get(&(s.stage_type, s.code_hash, s.user_data_count))
                .map_or(0, |g| g.len());
            let e = hist.entry((s.stage_type, n.min(9))).or_default();
            e.0 += 1;
            if p.get_key(s.program_key_hash).is_none() {
                e.1 += 1;
                *missing.entry((s.stage_type, s.code_hash)).or_default() += 1;
            }
        }
    }
    println!("(stage, candidates) -> (stages, of which program unknown)");
    for (k, v) in &hist {
        println!("  {k:?} -> {v:?}");
    }
    let mut shown = HashSet::new();
    for op in &o.ops {
        for s in op.slots.iter().filter(|s| s.present()) {
            if !shown.insert(s.stage_type) {
                continue;
            }
            let mut ks: Vec<_> = p
                .keys()
                .filter(|k| {
                    k.stage == s.stage_type
                        && k.hash == s.code_hash
                        && k.user_data_count == s.user_data_count
                })
                .collect();
            ks.sort_by_key(|k| k.static_state.clone());
            println!(
                "stage {} code {:016x}: oracle key {:016x}",
                s.stage_type, s.code_hash, s.program_key_hash
            );
            for k in ks {
                println!("    {:016x} {:x?}", k.packed_hash(), k.static_state);
            }
        }
    }
    println!(
        "unknown programs (stage, code hash) -> stages: {}",
        missing.len()
    );
    for (k, v) in missing.iter().take(40) {
        println!("  {} {:016x} {v}", k.0, k.1);
    }
}

#[allow(dead_code)]
fn unused() {}
