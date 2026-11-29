//! Property tests over random op streams (deterministic seeds; no external crate).

use psvi_plan::codec;
use psvi_plan::reference::Reference;
use psvi_plan::synth::{RandomOpts, random_stream};
use psvi_plan::{Checker, Config, HintPolicy, KnownOrdering, Plan, Planner, WildcardOrdering};

fn configs() -> Vec<Config> {
    let mut v = Vec::new();
    for wildcard in [WildcardOrdering::TitleSyncPoints, WildcardOrdering::Strict] {
        for hints in [HintPolicy::Derive, HintPolicy::Force] {
            v.push(Config {
                wildcard,
                hints,
                cut_label_min_ops: 8,
                cut_force_ops: 30,
                max_batch_ops: 50,
                ..Config::default()
            });
        }
    }
    v.push(Config {
        fold_clears: false,
        ..Config::default()
    });
    for wildcard in [WildcardOrdering::TitleSyncPoints, WildcardOrdering::Strict] {
        v.push(Config {
            wildcard,
            known: KnownOrdering::TitleSyncPoints,
            cut_label_min_ops: 8,
            cut_force_ops: 30,
            max_batch_ops: 50,
            ..Config::default()
        });
    }
    v
}

fn seeds() -> u64 {
    std::env::var("PSVI_PLAN_SEEDS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(400)
}

#[test]
fn planner_output_passes_checker() {
    for cfg in configs() {
        for seed in 0..seeds() {
            let opts = RandomOpts {
                ops: 60 + (seed % 5) as usize * 30,
                ..RandomOpts::default()
            };
            // Two consecutive streams through one planner/checker: state carries over.
            let mut planner = Planner::new(cfg);
            let mut checker = Checker::with_known(cfg.wildcard, cfg.known);
            for part in 0..2 {
                let input = random_stream(seed * 2 + part, opts);
                let mut plan = Plan::default();
                planner.plan(&input, &mut plan).unwrap();
                if let Err(v) = checker.check(&input, &plan) {
                    panic!(
                        "seed {seed} part {part} cfg {cfg:?}: {:#?}\nnodes {:#?}",
                        &v[..v.len().min(4)],
                        &plan.nodes[..plan.nodes.len().min(400)]
                    );
                }
            }
        }
    }
}

/// Many image-heap reads (wildcard over every image) with the production ordering.
#[test]
fn heap_heavy_streams_pass_checker() {
    for wildcard in [WildcardOrdering::TitleSyncPoints, WildcardOrdering::Strict] {
        let cfg = Config {
            wildcard,
            known: KnownOrdering::TitleSyncPoints,
            cut_label_min_ops: 8,
            cut_force_ops: 30,
            max_batch_ops: 50,
            ..Config::default()
        };
        for seed in 0..seeds() {
            let opts = RandomOpts {
                ops: 90,
                heap: 0.35,
                ..RandomOpts::default()
            };
            let mut planner = Planner::new(cfg);
            let mut checker = Checker::with_known(cfg.wildcard, cfg.known);
            for part in 0..3 {
                let input = random_stream(seed * 3 + part + 100_000, opts);
                let mut plan = Plan::default();
                planner.plan(&input, &mut plan).unwrap();
                if let Err(v) = checker.check(&input, &plan) {
                    panic!(
                        "seed {seed} part {part} cfg {cfg:?}: {:#?}",
                        &v[..v.len().min(4)]
                    );
                }
            }
        }
    }
}

#[test]
fn reference_passes_checker() {
    for wildcard in [WildcardOrdering::TitleSyncPoints, WildcardOrdering::Strict] {
        for seed in 0..seeds() {
            let input = random_stream(seed, RandomOpts::default());
            let mut r = Reference::new();
            let mut plan = Plan::default();
            r.plan(&input, &mut plan).unwrap();
            if let Err(v) = Checker::new(wildcard).check(&input, &plan) {
                panic!("seed {seed}: {:#?}", &v[..v.len().min(4)]);
            }
        }
    }
}

#[test]
fn never_more_barriers_than_reference() {
    for cfg in configs() {
        for seed in 0..seeds() {
            let input = random_stream(seed, RandomOpts::default());
            let mut p = Plan::default();
            Planner::new(cfg).plan(&input, &mut p).unwrap();
            let mut r = Plan::default();
            Reference::new().plan(&input, &mut r).unwrap();
            assert!(
                p.stats.barrier_cmds <= r.stats.barrier_cmds,
                "seed {seed}: cmds {} > {}",
                p.stats.barrier_cmds,
                r.stats.barrier_cmds
            );
            assert!(
                p.stats.global_barriers <= r.stats.global_barriers,
                "seed {seed}: globals"
            );
        }
    }
}

#[test]
fn deterministic_plan_bytes() {
    for seed in 0..seeds() / 4 {
        let input = random_stream(seed, RandomOpts::default());
        let a = {
            let mut p = Plan::default();
            Planner::new(Config::default())
                .plan(&input, &mut p)
                .unwrap();
            codec::encode_plan(&p).unwrap()
        };
        let b = {
            let mut p = Plan::default();
            Planner::new(Config::default())
                .plan(&input, &mut p)
                .unwrap();
            codec::encode_plan(&p).unwrap()
        };
        assert_eq!(a, b, "seed {seed}");
    }
}

#[test]
fn codec_roundtrip() {
    let input = random_stream(7, RandomOpts::default());
    let bytes = codec::encode_input(&input).unwrap();
    assert_eq!(codec::decode_input(&bytes).unwrap(), input);
    let mut p = Plan::default();
    Planner::new(Config::default())
        .plan(&input, &mut p)
        .unwrap();
    assert_eq!(
        codec::decode_plan(&codec::encode_plan(&p).unwrap()).unwrap(),
        p
    );
    let s = codec::encode_stream(&[input.clone(), input.clone()]).unwrap();
    assert_eq!(codec::decode_stream(&s).unwrap().len(), 2);
    assert!(codec::decode_input(&bytes[..5]).is_err());
}
