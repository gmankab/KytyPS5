//! Synthetic title-shaped frames: safety, counts, steady-state allocations.

use psvi_plan::model::{OpKind, SafeReason};
use psvi_plan::plan::Plan;
use psvi_plan::reference::Reference;
use psvi_plan::synth::{FrameProfile, synth_frame};
use psvi_plan::{Checker, Config, Planner, WildcardOrdering};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

/// Counts allocations per thread (test harness only; tests run in parallel).
struct Counting;
thread_local! { static ALLOCS: Cell<usize> = const { Cell::new(0) }; }
fn bump() {
    let _ = ALLOCS.try_with(|c| c.set(c.get() + 1));
}
fn allocs() -> usize {
    ALLOCS.with(|c| c.get())
}
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        bump();
        // SAFETY: forwards to the system allocator with the same layout.
        unsafe { System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        // SAFETY: `p` was allocated by `System` with layout `l`.
        unsafe { System.dealloc(p, l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        bump();
        // SAFETY: as above.
        unsafe { System.realloc(p, l, n) }
    }
}
#[global_allocator]
static A: Counting = Counting;

#[test]
fn bench_frame_safe_and_merged() {
    for wild in [0.0, 0.25] {
        let prof = FrameProfile {
            wild_dispatch: wild,
            heap_frac: 0.01,
            ..FrameProfile::bench()
        };
        let mut planner = Planner::new(Config::default());
        let mut checker = Checker::new(WildcardOrdering::TitleSyncPoints);
        let mut plan = Plan::default();
        for f in 0..2 {
            let input = synth_frame(&prof, 3, f, f == 0);
            planner.plan(&input, &mut plan).unwrap();
            checker.check(&input, &plan).unwrap();
            let mut r = Plan::default();
            Reference::new().plan(&input, &mut r).unwrap();
            let s = &plan.stats;
            assert!(s.passes <= 130, "passes {}", s.passes);
            assert!(
                s.barrier_cmds * 5 < r.stats.barrier_cmds,
                "{} vs {}",
                s.barrier_cmds,
                r.stats.barrier_cmds
            );
            assert!(s.barrier_cmds < 2000);
        }
    }
}

#[test]
fn steady_state_allocations_are_not_per_op() {
    let prof = FrameProfile::bench();
    let f0 = synth_frame(&prof, 5, 0, true);
    let f1 = synth_frame(&prof, 5, 1, false);
    let mut planner = Planner::new(Config::default());
    let mut plan = Plan::default();
    planner.plan(&f0, &mut plan).unwrap();
    planner.plan(&f1, &mut plan).unwrap();
    planner.plan(&f1, &mut plan).unwrap();
    let before = allocs();
    planner.plan(&f1, &mut plan).unwrap();
    let n = allocs() - before;
    assert_eq!(n, 0, "{n} allocations for {} ops", f1.ops.len());
}

#[test]
fn safe_lane_counts_by_reason() {
    let mut input = synth_frame(&FrameProfile::rf(), 9, 0, true);
    let mut marked = 0;
    for (i, op) in input.ops.iter_mut().enumerate() {
        if matches!(op.kind, OpKind::Dispatch { .. }) && i % 97 == 0 {
            op.safe = Some(if i % 2 == 0 {
                SafeReason::UnknownAccess
            } else {
                SafeReason::Upstream(3)
            });
            marked += 1;
        }
    }
    let mut plan = Plan::default();
    Planner::new(Config::default())
        .plan(&input, &mut plan)
        .unwrap();
    Checker::new(WildcardOrdering::TitleSyncPoints)
        .check(&input, &plan)
        .unwrap();
    assert_eq!(plan.stats.safe_lane, marked);
    let by = &plan.stats.safe_by_reason;
    assert_eq!(
        by[SafeReason::UnknownAccess.index()] + by[SafeReason::Upstream(3).index()],
        marked
    );
    for n in plan.nodes.iter().filter(|n| n.safe.is_some()) {
        assert!(
            n.pre.global.is_some() && n.post.global.is_some(),
            "safe node without full barriers"
        );
    }
}

#[test]
fn checker_rejects_missing_barrier() {
    let input = synth_frame(&FrameProfile::bench(), 2, 0, true);
    let mut plan = Plan::default();
    Planner::new(Config::default())
        .plan(&input, &mut plan)
        .unwrap();
    // Drop every global barrier: the checker must notice.
    for n in &mut plan.nodes {
        n.pre.global = None;
    }
    assert!(
        Checker::new(WildcardOrdering::TitleSyncPoints)
            .check(&input, &plan)
            .is_err()
    );
}
