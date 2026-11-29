//! Image-heap wildcard reads under `KnownOrdering::TitleSyncPoints`: an image storage write
//! after a heap read (WAR) and a heap read after an image storage write (RAW) need no barrier
//! inside one title barrier epoch; across a title barrier they do, and the checker insists.
//! A heap read that skipped a same-epoch write must leave the image heap-dirty, so a heap read
//! of a later epoch still orders after that write (the case that broke a first attempt).

use psvi_plan::model::*;
use psvi_plan::plan::Plan;
use psvi_plan::{Checker, Config, KnownOrdering, Planner, WildcardOrdering};

const IMG: ResourceId = 7;

fn heap() -> Access {
    Access {
        res: 0,
        range: Range::ImageHeap,
        kind: AccessKind::Read,
        usage: Usage::Sampled,
        shader: shader::COMPUTE,
        flags: 0,
    }
}

fn storage_write() -> Access {
    Access {
        res: IMG,
        range: Range::Image(ImageRange::color(0, 1)),
        kind: AccessKind::Write,
        usage: Usage::Storage,
        shader: shader::COMPUTE,
        flags: 0,
    }
}

#[derive(Clone, Copy)]
enum Step {
    Heap,
    Write,
    Drain,
}

fn input(steps: &[Step]) -> PlanInput {
    let mut i = PlanInput::default();
    i.push(
        OpKind::Define {
            res: IMG,
            layout: Layout::General,
            init: true,
        },
        0,
        None,
        &[],
    );
    let d = OpKind::Dispatch { indirect: false };
    for s in steps {
        match s {
            Step::Heap => i.push(d, 0, None, &[heap()]),
            Step::Write => i.push(d, 0, None, &[storage_write()]),
            Step::Drain => i.push(OpKind::Sync(SyncKind::Drain { value: 1 }), 0, None, &[]),
        }
    }
    i
}

fn checker(known: KnownOrdering) -> Checker {
    Checker::with_known(WildcardOrdering::TitleSyncPoints, known)
}

fn plan(known: KnownOrdering, input: &PlanInput) -> Plan {
    let mut p = Plan::default();
    Planner::new(Config {
        known,
        ..Config::default()
    })
    .plan(input, &mut p)
    .unwrap();
    if let Err(v) = checker(known).check(input, &p) {
        panic!("{v:#?}\n{:#?}", p.nodes);
    }
    p
}

/// The plan with every barrier removed must fail the checker.
fn assert_barriers_needed(known: KnownOrdering, input: &PlanInput, mut p: Plan) {
    for n in &mut p.nodes {
        n.pre.global = None;
        n.pre.img_len = 0;
    }
    assert!(
        checker(known).check(input, &p).is_err(),
        "the checker accepts the plan without barriers"
    );
}

const TRUST: KnownOrdering = KnownOrdering::TitleSyncPoints;

#[test]
fn heap_war_inside_an_epoch_needs_no_barrier() {
    let i = input(&[Step::Heap, Step::Write]);
    let p = plan(TRUST, &i);
    assert_eq!(p.stats.groups, 1);
    assert_eq!(p.stats.barrier_cmds, 0);
    // Taken as exact, the write waits for the heap read.
    let p = plan(KnownOrdering::Always, &i);
    assert_eq!(p.stats.groups, 2);
    assert_eq!(p.stats.barrier_cmds, 1);
}

#[test]
fn heap_war_across_a_title_barrier_is_ordered() {
    let i = input(&[Step::Heap, Step::Drain, Step::Write]);
    let p = plan(TRUST, &i);
    assert_eq!(p.stats.barrier_cmds, 1);
    let g = p.nodes.last().unwrap().pre.global.unwrap();
    assert_ne!(g.src_stage & stage::COMPUTE, 0);
    assert_barriers_needed(TRUST, &i, p);
}

#[test]
fn heap_war_after_an_older_unordered_heap_read_is_ordered() {
    // The read of the first epoch is still unordered when the write comes.
    let i = input(&[Step::Heap, Step::Drain, Step::Heap, Step::Write]);
    let p = plan(TRUST, &i);
    assert_eq!(p.stats.barrier_cmds, 1);
    assert_barriers_needed(TRUST, &i, p);
}

#[test]
fn heap_raw_inside_an_epoch_needs_no_barrier() {
    let i = input(&[Step::Write, Step::Heap]);
    let p = plan(TRUST, &i);
    assert_eq!(p.stats.groups, 1);
    assert_eq!(p.stats.barrier_cmds, 0);
    let p = plan(KnownOrdering::Always, &i);
    assert_eq!(p.stats.barrier_cmds, 1);
}

#[test]
fn skipped_write_stays_heap_dirty_for_a_later_epoch() {
    // Write (epoch 1), heap read (epoch 1: not ordered after the write), drain, heap read
    // (epoch 2): the second heap read must see the write, so the image must still be in the
    // heap-dirty set after the first heap read.
    let i = input(&[Step::Write, Step::Heap, Step::Drain, Step::Heap]);
    let p = plan(TRUST, &i);
    assert_eq!(p.stats.barrier_cmds, 1);
    let g = p.nodes.last().unwrap().pre.global.unwrap();
    assert_ne!(g.src_access & access::STORAGE_WRITE, 0);
    assert_ne!(g.dst_access & access::SAMPLED_READ, 0);
    assert_barriers_needed(TRUST, &i, p);
}

#[test]
fn skipped_war_write_is_seen_by_a_later_epoch_heap_read() {
    // Heap read, write (same epoch: no barrier), drain, heap read: the write must be visible.
    let i = input(&[Step::Heap, Step::Write, Step::Drain, Step::Heap]);
    let p = plan(TRUST, &i);
    assert_eq!(p.stats.barrier_cmds, 1);
    assert_barriers_needed(TRUST, &i, p);
}

#[test]
fn attachment_write_after_a_heap_read_is_always_ordered() {
    let mut i = PlanInput::default();
    i.push(
        OpKind::Define {
            res: IMG,
            layout: Layout::ColorAttachment,
            init: true,
        },
        0,
        None,
        &[],
    );
    i.targets.push(TargetSet {
        color: [
            Some(Attachment {
                res: IMG,
                range: ImageRange::color(0, 1),
                resolve: None,
            }),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        ],
        depth: None,
    });
    // Make the image a tracked, heap-visible one first.
    let sample = Access {
        res: IMG,
        range: Range::Image(ImageRange::color(0, 1)),
        kind: AccessKind::Read,
        usage: Usage::Sampled,
        shader: shader::COMPUTE,
        flags: 0,
    };
    let d = OpKind::Dispatch { indirect: false };
    i.push(d, 0, None, &[sample]);
    i.push(d, 0, None, &[heap()]);
    i.push(
        OpKind::Draw {
            target: 0,
            depth: DepthUse::None,
        },
        0,
        None,
        &[],
    );
    let p = plan(TRUST, &i);
    // The pass start orders the colour write after the heap read.
    let pass = p.nodes.iter().find(|n| n.pass != u32::MAX).unwrap();
    let mut src = pass.pre.global.map_or(0, |g| g.src_stage);
    for b in p.images(&pass.pre) {
        src |= b.src_stage;
    }
    assert_ne!(src & stage::COMPUTE, 0);
}
