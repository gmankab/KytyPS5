//! `--stage plan` replay: read an input stream file (or generate synthetic frames), plan it,
//! check it, compare with the per-op reference, print statistics and timing.
//!
//! Usage:
//!   plan_replay <stream-file> [options]
//!   plan_replay --synth bench|rf [--frames N] [--wild-dispatch F] [--wild-draw F] [--heap F]
//!               [--write <stream-file>] [options]
//! Options: --strict (wildcards ordered at every op), --force-hints, --no-check, --bench N

use psvi_plan::codec;
use psvi_plan::model::PlanInput;
use psvi_plan::plan::{NodeKind, Plan};
use psvi_plan::reference::Reference;
use psvi_plan::synth::{FrameProfile, synth_frame};
use psvi_plan::{Checker, Config, HintPolicy, Planner, WildcardOrdering};
use std::time::Instant;

fn arg<T: std::str::FromStr>(a: &[String], name: &str) -> Option<T> {
    a.iter()
        .position(|x| x == name)
        .and_then(|i| a.get(i + 1))
        .and_then(|s| s.parse().ok())
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let cfg = Config {
        wildcard: if a.iter().any(|x| x == "--strict") {
            WildcardOrdering::Strict
        } else {
            WildcardOrdering::TitleSyncPoints
        },
        hints: if a.iter().any(|x| x == "--force-hints") {
            HintPolicy::Force
        } else {
            HintPolicy::Derive
        },
        ..Config::default()
    };
    let frames: Vec<PlanInput> = if let Some(p) = arg::<String>(&a, "--synth") {
        let mut prof = match p.as_str() {
            "rf" => FrameProfile::rf(),
            _ => FrameProfile::bench(),
        };
        prof.wild_dispatch = arg(&a, "--wild-dispatch").unwrap_or(0.0);
        prof.wild_draw = arg(&a, "--wild-draw").unwrap_or(0.0);
        prof.heap_frac = arg(&a, "--heap").unwrap_or(0.0);
        let n: u64 = arg(&a, "--frames").unwrap_or(3);
        let v: Vec<PlanInput> = (0..n).map(|f| synth_frame(&prof, 1, f, f == 0)).collect();
        if let Some(w) = arg::<String>(&a, "--write") {
            std::fs::write(&w, codec::encode_stream(&v).expect("encode")).expect("write");
            println!("wrote {} frames to {w}", v.len());
        }
        v
    } else if let Some(path) = a.get(1).filter(|s| !s.starts_with("--")) {
        let bytes = std::fs::read(path).expect("read stream file");
        codec::decode_stream(&bytes).expect("decode stream")
    } else {
        eprintln!("usage: plan_replay <stream-file> | --synth bench|rf [options]");
        std::process::exit(2);
    };

    let mut planner = Planner::new(cfg);
    let mut checker = Checker::new(cfg.wildcard);
    let mut reference = Reference::new();
    let mut ref_checker = Checker::new(cfg.wildcard);
    let check = !a.iter().any(|x| x == "--no-check");
    let mut plan = Plan::default();
    let mut rplan = Plan::default();
    for (fi, f) in frames.iter().enumerate() {
        let t0 = Instant::now();
        planner.plan(f, &mut plan).expect("plan");
        let dt = t0.elapsed();
        reference.plan(f, &mut rplan).expect("reference");
        let ok = if check {
            match checker.check(f, &plan) {
                Ok(_) => "SAFE".to_string(),
                Err(v) => format!("VIOLATIONS {:?}", &v[..v.len().min(3)]),
            }
        } else {
            "unchecked".into()
        };
        let rok = if check {
            ref_checker
                .check(f, &rplan)
                .map(|_| "SAFE")
                .unwrap_or("VIOLATIONS")
        } else {
            "unchecked"
        };
        let s = &plan.stats;
        let r = &rplan.stats;
        let gpu = s.draws + s.dispatches + s.copies + s.clears;
        let largest = plan
            .nodes
            .iter()
            .filter(|n| n.kind == NodeKind::Pass)
            .map(|n| n.gpu_ops)
            .max()
            .unwrap_or(0);
        println!(
            "frame {fi}: {} ops ({} draws, {} dispatches, {} copies, {} clears), plan {:.3} ms = {:.0} ns/op  [{ok}]",
            s.ops,
            s.draws,
            s.dispatches,
            s.copies,
            s.clears,
            dt.as_secs_f64() * 1e3,
            dt.as_nanos() as f64 / s.ops.max(1) as f64
        );
        println!(
            "  planner:   passes {:5}  groups {:5}  barrier cmds {:5}  (global {:5}, image barriers {:5}, full {:4})  batches {:3}",
            s.passes,
            s.groups,
            s.barrier_cmds,
            s.global_barriers,
            s.image_barriers,
            s.full_barriers,
            s.batches
        );
        println!(
            "  reference: passes {:5}  groups {:5}  barrier cmds {:5}  (global {:5}, image barriers {:5}, full {:4})  batches {:3}  [{rok}]",
            r.passes,
            r.groups,
            r.barrier_cmds,
            r.global_barriers,
            r.image_barriers,
            r.full_barriers,
            r.batches
        );
        println!(
            "  draws/pass {:.1} (largest pass {largest}), gpu ops/barrier cmd {:.1}, folded clears {}, in-pass clears {}, DONT_CARE loads {}",
            s.draws as f64 / s.passes.max(1) as f64,
            gpu as f64 / s.barrier_cmds.max(1) as f64,
            s.folded_clears,
            s.in_pass_clears,
            s.load_dont_care
        );
        println!(
            "  splits: hazard {} change {} cut {} full {}; hints {} (followed by a barrier {}), barrier sets without hint {}; wildcard ops {}, heap-read ops {}, safe lane {}",
            s.split_hazard,
            s.split_change,
            s.split_cut,
            s.split_full,
            s.hints,
            s.hints_with_barrier,
            s.barriers_without_hint,
            s.wildcard_ops,
            s.heap_read_ops,
            s.safe_lane
        );
        println!("  tracked segments {}", planner.tracked_segments());
    }
    if let Some(iters) = arg::<u32>(&a, "--bench") {
        // Steady state: replan the last frame repeatedly with the warmed-up planner.
        let f = frames.last().expect("a frame");
        let mut best = f64::MAX;
        let mut total = 0.0;
        for _ in 0..iters {
            let t0 = Instant::now();
            planner.plan(f, &mut plan).expect("plan");
            let ns = t0.elapsed().as_nanos() as f64 / f.ops.len() as f64;
            best = best.min(ns);
            total += ns;
        }
        println!(
            "bench: {} ops/frame, {iters} iterations: mean {:.1} ns/op, best {:.1} ns/op ({:.3} ms/frame)",
            f.ops.len(),
            total / iters as f64,
            best,
            best * f.ops.len() as f64 / 1e6
        );
    }
}
