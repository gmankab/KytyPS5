//! `KnownOrdering::TitleSyncPoints`: memory dependencies inside one title barrier epoch need
//! no barrier; across a title barrier they do (and the checker insists on it).

use psvi_plan::model::*;
use psvi_plan::plan::Plan;
use psvi_plan::{Checker, Config, KnownOrdering, Planner, WildcardOrdering};

fn buf(kind: AccessKind, usage: Usage) -> Access {
    Access {
        res: 1,
        range: Range::Buffer {
            offset: 0x1000,
            len: 0x100_0000,
        },
        kind,
        usage,
        shader: shader::COMPUTE,
        flags: 0,
    }
}

/// Three dispatches writing / reading one large buffer; `hint` puts a drain before the third.
fn input(hint: bool) -> PlanInput {
    let mut i = PlanInput::default();
    let d = OpKind::Dispatch { indirect: false };
    i.push(d, 0, None, &[buf(AccessKind::Write, Usage::Storage)]);
    i.push(d, 0, None, &[buf(AccessKind::Write, Usage::Storage)]);
    if hint {
        i.push(OpKind::Sync(SyncKind::Drain { value: 1 }), 0, None, &[]);
    }
    i.push(d, 0, None, &[buf(AccessKind::Read, Usage::Uniform)]);
    i
}

fn plan(known: KnownOrdering, input: &PlanInput) -> Plan {
    let mut p = Plan::default();
    Planner::new(Config {
        known,
        ..Config::default()
    })
    .plan(input, &mut p)
    .unwrap();
    Checker::with_known(WildcardOrdering::TitleSyncPoints, known)
        .check(input, &p)
        .unwrap();
    p
}

#[test]
fn same_epoch_hazards_need_no_barrier() {
    let p = plan(KnownOrdering::TitleSyncPoints, &input(false));
    assert_eq!(p.stats.groups, 1);
    assert_eq!(p.stats.barrier_cmds, 0);
    // Taken as exact, the same accesses serialise.
    let p = plan(KnownOrdering::Always, &input(false));
    assert_eq!(p.stats.groups, 3);
    assert_eq!(p.stats.barrier_cmds, 2);
}

#[test]
fn hazards_across_a_title_barrier_are_ordered() {
    let input = input(true);
    let mut p = plan(KnownOrdering::TitleSyncPoints, &input);
    assert_eq!(p.stats.groups, 2);
    assert_eq!(p.stats.barrier_cmds, 1);
    // Both writes of the first epoch are sources of the barrier (merged pending writes).
    let g = p.nodes[1].pre.global.unwrap();
    assert_ne!(g.src_access & access::STORAGE_WRITE, 0);
    // Without it the checker must object.
    for n in &mut p.nodes {
        n.pre.global = None;
    }
    assert!(
        Checker::with_known(
            WildcardOrdering::TitleSyncPoints,
            KnownOrdering::TitleSyncPoints
        )
        .check(&input, &p)
        .is_err()
    );
}

#[test]
fn layout_transitions_are_never_skipped() {
    let img = |kind, usage| Access {
        res: 7,
        range: Range::Image(ImageRange::color(0, 1)),
        kind,
        usage,
        shader: shader::COMPUTE,
        flags: 0,
    };
    let mut i = PlanInput::default();
    i.push(
        OpKind::Define {
            res: 7,
            layout: Layout::General,
            init: true,
        },
        0,
        None,
        &[],
    );
    let d = OpKind::Dispatch { indirect: false };
    i.push(d, 0, None, &[img(AccessKind::Write, Usage::Storage)]);
    i.push(d, 0, None, &[img(AccessKind::Read, Usage::Sampled)]);
    let p = plan(KnownOrdering::TitleSyncPoints, &i);
    assert_eq!(p.stats.image_barriers, 1);
}
