// GPL-2.0-only. Runs every case; prints the results table per class and every failure with
// its inputs, expected and actual values, the emitter-vs-intent verdict and the reference cite.
// `--failures` prints details, `--case <prefix>` restricts, `--tsv <file>` writes one row per case.

use psvi_shc_sem::bugs;
use psvi_shc_sem::cases;
use psvi_shc_sem::harness::{self, Class, Outcome};
use std::collections::BTreeMap;
use std::fmt::Write as _;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let details = args.iter().any(|a| a == "--failures");
    let filter = args.iter().position(|a| a == "--case").and_then(|i| args.get(i + 1)).cloned();
    let tsv = args.iter().position(|a| a == "--tsv").and_then(|i| args.get(i + 1)).cloned();
    let mut per: BTreeMap<Class, [usize; 5]> = BTreeMap::new();
    let mut ops: BTreeMap<(Class, &'static str), [usize; 3]> = BTreeMap::new();
    let mut rows = String::new();
    for c in cases::all() {
        if filter.as_ref().is_some_and(|f| !c.name.starts_with(f.as_str())) {
            continue;
        }
        let r = harness::run(&c);
        let e = per.entry(c.class).or_default();
        let o = ops.entry((c.class, c.opcode)).or_default();
        e[0] += 1;
        o[0] += 1;
        match &r.emitter {
            Outcome::Pass => {
                e[1] += 1;
                o[1] += 1;
            }
            Outcome::NoTranslate(_) => e[3] += 1,
            Outcome::Harness(_) => e[4] += 1,
            _ => {
                e[2] += 1;
                o[2] += 1;
            }
        }
        let _ = writeln!(
            rows,
            "{}\t{}\t{}\t{}\t{}\t{}\t{}",
            c.class.name(),
            c.opcode,
            c.name,
            r.emitter.short().replace('\t', " "),
            r.intent.short().replace('\t', " "),
            r.optimized.as_ref().map_or("n/a".to_string(), |o| o.short().replace('\t', " ")),
            bugs::expected(&c.name).map_or(String::new(), |n| n.to_string())
        );
        if details && !r.emitter.is_pass() {
            println!("=== {} [{}] ({})", c.name, c.opcode, c.cite);
            println!("    program: {}", c.lines.join(" ; "));
            println!("    emitter lowering: {}", r.emitter.short());
            println!("    intent lowering:  {}", r.intent.short());
            println!("    optimized IR:     {}", r.optimized.as_ref().map_or("n/a (no memory-observable expectation)".to_string(), Outcome::short));
            if let Outcome::Fail(m) = &r.emitter {
                for x in m.iter().take(6) {
                    println!("      {x}");
                }
            }
        }
    }
    println!("| class | cases | pass | fail | cannot translate | harness |");
    println!("|---|---|---|---|---|---|");
    let mut tot = [0usize; 5];
    for (k, e) in &per {
        println!("| {} | {} | {} | {} | {} | {} |", k.name(), e[0], e[1], e[2], e[3], e[4]);
        for i in 0..5 {
            tot[i] += e[i];
        }
    }
    println!("| total | {} | {} | {} | {} | {} |", tot[0], tot[1], tot[2], tot[3], tot[4]);
    let opsn = ops.len();
    let op_pass = ops.values().filter(|o| o[2] == 0 && o[1] > 0).count();
    println!("opcodes covered: {opsn}, all cases passing: {op_pass}");
    if let Some(p) = tsv {
        std::fs::write(&p, rows).expect("write tsv");
    }
}
