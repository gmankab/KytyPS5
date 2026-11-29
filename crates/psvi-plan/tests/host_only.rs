//! Host-only (untracked) buffer reads across inputs (per-batch planning): a read the backend
//! marked host-only in one input may be followed, in a later input, by the first GPU write of
//! that range (the backend marks a read host-only when no GPU write up to the end of its own
//! input overlaps it). The planner orders such first writes after the earlier inputs'
//! host-only reads; the checker tracks host-only reads and insists.

use psvi_plan::model::*;
use psvi_plan::plan::Plan;
use psvi_plan::{Checker, Config, KnownOrdering, Planner, WildcardOrdering};

fn buf(kind: AccessKind, usage: Usage, flags: u8) -> Access {
    Access {
        res: 1,
        range: Range::Buffer {
            offset: 0x1000,
            len: 0x100,
        },
        kind,
        usage,
        shader: shader::COMPUTE,
        flags,
    }
}

fn one(acc: Access, drain: bool) -> PlanInput {
    let mut i = PlanInput::default();
    if drain {
        i.push(OpKind::Sync(SyncKind::Drain { value: 1 }), 0, None, &[]);
    }
    i.push(OpKind::Dispatch { indirect: false }, 0, None, &[acc]);
    i
}

/// Plans `inputs` in sequence; returns the plans (checker must pass).
fn run(known: KnownOrdering, inputs: &[PlanInput]) -> Vec<Plan> {
    let mut planner = Planner::new(Config {
        known,
        ..Config::default()
    });
    let mut checker = Checker::with_known(WildcardOrdering::TitleSyncPoints, known);
    inputs
        .iter()
        .map(|i| {
            let mut p = Plan::default();
            planner.plan(i, &mut p).unwrap();
            if let Err(v) = checker.check(i, &p) {
                panic!("{v:#?}");
            }
            p
        })
        .collect()
}

#[test]
fn first_write_after_an_earlier_inputs_host_only_read_is_ordered() {
    for known in [KnownOrdering::Always, KnownOrdering::TitleSyncPoints] {
        let inputs = [
            one(
                buf(AccessKind::Read, Usage::Uniform, access_flags::CPU_ONLY),
                false,
            ),
            one(buf(AccessKind::Write, Usage::Storage, 0), true),
        ];
        let plans = run(known, &inputs);
        let g = plans[1].nodes.last().unwrap().pre.global.unwrap();
        assert_ne!(g.src_stage & stage::COMPUTE, 0);
        assert_ne!(g.dst_stage & stage::COMPUTE, 0);
        // Without that barrier the checker objects.
        let mut planner = Planner::new(Config {
            known,
            ..Config::default()
        });
        let mut checker = Checker::with_known(WildcardOrdering::TitleSyncPoints, known);
        let mut p = Plan::default();
        planner.plan(&inputs[0], &mut p).unwrap();
        checker.check(&inputs[0], &p).unwrap();
        planner.plan(&inputs[1], &mut p).unwrap();
        for n in &mut p.nodes {
            n.pre.global = None;
        }
        assert!(checker.check(&inputs[1], &p).is_err());
    }
}

#[test]
fn same_epoch_host_only_read_needs_no_barrier_with_trust() {
    // No title barrier between the two inputs: the title ran them unordered.
    let inputs = [
        one(
            buf(AccessKind::Read, Usage::Uniform, access_flags::CPU_ONLY),
            false,
        ),
        one(buf(AccessKind::Write, Usage::Storage, 0), false),
    ];
    let plans = run(KnownOrdering::TitleSyncPoints, &inputs);
    assert_eq!(plans[1].stats.barrier_cmds, 0);
}
