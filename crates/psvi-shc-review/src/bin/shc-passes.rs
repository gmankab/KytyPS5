//! `shc-passes --trace <dir> --oracle <dir> --modules <file>`
//!
//! Which golden passes of a trace use which of the given modules (module ids, first column of each
//! line, as `shc-override`'s `replaces.tsv` or a list of ids): every oracle op's shader slots name
//! the stored module the reference renderer ran, and every golden pass covers a range of oracle op
//! ordinals. CPU only, reads files; nothing is rendered. Prints `module_id<TAB>pass:frame:ops,...`
//! and a summary line.

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::path::PathBuf;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let arg = |n: &str| a.iter().position(|x| x == n).and_then(|i| a.get(i + 1)).cloned();
    let (Some(trace), Some(oracle), Some(modules)) = (arg("--trace"), arg("--oracle"), arg("--modules")) else {
        eprintln!("usage: shc-passes --trace <dir> --oracle <dir> --modules <file>");
        std::process::exit(2);
    };
    let want: HashSet<u64> = std::fs::read_to_string(&modules)
        .expect("modules file")
        .lines()
        .filter_map(|l| l.split_whitespace().next())
        .filter_map(|t| u64::from_str_radix(t.trim_start_matches("0x"), 16).ok())
        .collect();
    let trace = psvi_trace::Trace::open(PathBuf::from(&trace)).expect("trace");
    let oracle = psvi_oracle::OracleDump::open(PathBuf::from(&oracle)).expect("oracle");
    let passes: Vec<_> = trace.gold().passes().iter().filter(|p| p.last_op >= p.first_op).cloned().collect();
    // module -> pass -> ops using it
    let mut used: BTreeMap<u64, BTreeMap<u32, (u32, u32)>> = BTreeMap::new();
    for op in &oracle.ops {
        let ord = op.ordinal as i64;
        let Some(p) = passes.iter().find(|p| p.first_op <= ord && ord <= p.last_op) else { continue };
        for s in &op.slots {
            if s.present() && want.contains(&s.module_id) {
                let e = used.entry(s.module_id).or_default().entry(p.pass).or_insert((p.frame, 0));
                e.1 += 1;
            }
        }
    }
    let mut all_passes = BTreeSet::new();
    for (m, ps) in &used {
        let list: Vec<String> = ps.iter().map(|(p, (f, n))| format!("{p}:f{f}:{n}")).collect();
        all_passes.extend(ps.keys().copied());
        println!("{m:016x}\t{}", list.join(","));
    }
    println!(
        "# {} of {} modules used in {} golden passes {:?}",
        used.len(),
        want.len(),
        all_passes.len(),
        all_passes
    );
}
