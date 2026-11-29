//! Saved real planner input streams (`real_dump` example), env-gated:
//! `PSVI_PLAN_STREAMS=<file>[:<file>...]`. Plans every frame of each stream with the
//! production ordering and checks every plan (`plan_bench` is the benchmark over the same
//! files). Skips when unset.

use psvi_plan::model::PlanInput;
use psvi_plan::plan::Plan;
use psvi_plan::{Checker, Config, KnownOrdering, Planner, WildcardOrdering, codec};

#[test]
fn real_streams_plan_safely() {
    let Some(p) = std::env::var_os("PSVI_PLAN_STREAMS") else {
        eprintln!("skipped: set PSVI_PLAN_STREAMS=<stream file>[:...]");
        return;
    };
    for f in std::env::split_paths(&p) {
        let frames: Vec<PlanInput> =
            codec::decode_stream(&std::fs::read(&f).expect("read stream")).expect("decode");
        let known = KnownOrdering::TitleSyncPoints;
        let mut planner = Planner::new(Config {
            known,
            ..Config::default()
        });
        let mut checker = Checker::with_known(WildcardOrdering::TitleSyncPoints, known);
        let mut plan = Plan::default();
        for (i, fr) in frames.iter().enumerate() {
            let t = std::time::Instant::now();
            planner.plan(fr, &mut plan).unwrap();
            let ns = t.elapsed().as_nanos() as f64 / fr.ops.len().max(1) as f64;
            if let Err(v) = checker.check(fr, &plan) {
                panic!("{f:?} frame {i}: {:#?}", &v[..v.len().min(4)]);
            }
            eprintln!(
                "{f:?} frame {i}: {} ops, {} passes, {} barrier cmds, {ns:.0} ns/op",
                fr.ops.len(),
                plan.stats.passes,
                plan.stats.barrier_cmds
            );
        }
    }
}
