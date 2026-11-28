//! Dump a random stream, its plan and the checker result (debug aid).
//! Usage: plan_debug <seed> [ops] [strict] [force]
use psvi_plan::synth::{RandomOpts, random_stream};
use psvi_plan::{Checker, Config, HintPolicy, Plan, Planner, WildcardOrdering};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let seed: u64 = a.get(1).and_then(|s| s.parse().ok()).unwrap_or(0);
    let ops: usize = a.get(2).and_then(|s| s.parse().ok()).unwrap_or(60);
    let strict = a.iter().any(|x| x == "strict");
    let force = a.iter().any(|x| x == "force");
    let cfg = Config {
        wildcard: if strict {
            WildcardOrdering::Strict
        } else {
            WildcardOrdering::TitleSyncPoints
        },
        hints: if force {
            HintPolicy::Force
        } else {
            HintPolicy::Derive
        },
        cut_label_min_ops: 8,
        cut_force_ops: 30,
        max_batch_ops: 50,
        ..Config::default()
    };
    let prev: Option<u64> = a
        .iter()
        .find_map(|x| x.strip_prefix("prev="))
        .and_then(|s| s.parse().ok());
    let mut planner = Planner::new(cfg);
    let mut checker = Checker::new(cfg.wildcard);
    if let Some(p) = prev {
        let pi = random_stream(
            p,
            RandomOpts {
                ops,
                ..RandomOpts::default()
            },
        );
        let mut pp = Plan::default();
        planner.plan(&pi, &mut pp).unwrap();
        println!("prev check: {:?}", checker.check(&pi, &pp).map(|_| ()));
    }
    let input = random_stream(
        seed,
        RandomOpts {
            ops,
            ..RandomOpts::default()
        },
    );
    for (i, t) in input.targets.iter().enumerate() {
        println!("target {i}: {t:?}");
    }
    for (i, op) in input.ops.iter().enumerate() {
        println!(
            "op {i}: {:?} flags {} safe {:?}",
            op.kind, op.flags, op.safe
        );
        for acc in input.op_accesses(op) {
            println!("      {acc:?}");
        }
    }
    let mut plan = Plan::default();
    planner.plan(&input, &mut plan).unwrap();
    for (i, n) in plan.nodes.iter().enumerate() {
        println!(
            "node {i}: {:?} ops {}..{} safe {:?} pre {:?}",
            n.kind, n.ops_start, n.ops_end, n.safe, n.pre.global
        );
        for b in plan.images(&n.pre) {
            println!("      {b:?}");
        }
        if n.pass != u32::MAX {
            println!("      pass {:?}", plan.passes[n.pass as usize]);
        }
        if !n.post.is_empty() {
            println!("      post {:?}", n.post.global);
        }
    }
    println!("batches {:?}", plan.batches);
    match checker.check(&input, &plan) {
        Ok(r) => println!("OK {r:?}"),
        Err(v) => println!("VIOLATIONS {v:#?}"),
    }
}
