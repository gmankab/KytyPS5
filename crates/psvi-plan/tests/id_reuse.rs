//! One planner over many inputs that reuse resource ids (the live path: one planner lives for
//! hours, ids are reused). The case that broke: an id Defined as a buffer with
//! (`Undefined`, init) and later used as an image attachment without a Define. An image plane
//! in `Undefined` layout holds no contents, in the planner and the checker alike, so the pass
//! does not load contents a transition from `Undefined` discards.

use psvi_plan::model::*;
use psvi_plan::plan::Plan;
use psvi_plan::synth::{FrameProfile, RandomOpts, random_stream, synth_frame};
use psvi_plan::{Checker, Config, KnownOrdering, Planner, WildcardOrdering};

fn run(inputs: &[PlanInput], known: KnownOrdering) {
    let mut planner = Planner::new(Config {
        known,
        ..Config::default()
    });
    let mut checker = Checker::with_known(WildcardOrdering::TitleSyncPoints, known);
    let mut plan = Plan::default();
    for (k, i) in inputs.iter().enumerate() {
        planner.plan(i, &mut plan).unwrap();
        if let Err(v) = checker.check(i, &plan) {
            panic!("input {k}: {:#?}", &v[..v.len().min(4)]);
        }
    }
}

#[test]
fn buffer_id_defined_undefined_init_then_image_attachment() {
    let mut a = PlanInput::default();
    a.push(
        OpKind::Define {
            res: 5,
            layout: Layout::Undefined,
            init: true,
        },
        0,
        None,
        &[],
    );
    a.push(
        OpKind::Dispatch { indirect: false },
        0,
        None,
        &[Access {
            res: 5,
            range: Range::Buffer {
                offset: 0,
                len: 256,
            },
            kind: AccessKind::Read,
            usage: Usage::Storage,
            shader: 0,
            flags: 0,
        }],
    );
    let mut b = PlanInput::default();
    let mut ts = TargetSet::default();
    ts.color[0] = Some(Attachment {
        res: 5,
        range: ImageRange::color(0, 1),
        resolve: None,
    });
    b.targets.push(ts);
    b.push(
        OpKind::Draw {
            target: 0,
            depth: DepthUse::None,
        },
        0,
        None,
        &[],
    );
    for known in [KnownOrdering::Always, KnownOrdering::TitleSyncPoints] {
        run(&[a.clone(), b.clone()], known);
    }
}

/// Random streams followed by synthetic frames in one planner (ids of both overlap).
#[test]
fn random_streams_then_synthetic_frames_share_one_planner() {
    let mut v: Vec<PlanInput> = (0..120u64)
        .map(|seed| {
            random_stream(
                seed,
                RandomOpts {
                    ops: 60 + (seed % 5) as usize * 30,
                    ..Default::default()
                },
            )
        })
        .collect();
    let mut prof = FrameProfile::rf();
    prof.wild_dispatch = 0.05;
    prof.wild_draw = 0.02;
    prof.heap_frac = 0.2;
    v.extend((0..2).map(|f| synth_frame(&prof, 1, f, f == 0)));
    for known in [KnownOrdering::Always, KnownOrdering::TitleSyncPoints] {
        run(&v, known);
    }
}
