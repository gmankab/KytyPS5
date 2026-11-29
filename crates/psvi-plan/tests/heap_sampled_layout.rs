//! A sampled image read by an op that also reads the image heap: the op's descriptor for it
//! declares the sampled layout (the renderer, whose planner runs with
//! `heap_preferred_layouts`, writes SHADER_READ_ONLY_OPTIMAL unless the op also binds the image
//! as storage), so the planner must put the image in that layout, also
//! when the image is in GENERAL after an earlier storage write. Keeping GENERAL there was the
//! pass-3 validation error (VUID-vkCmdDispatch-imageLayout-00344: descriptor layout
//! SHADER_READ_ONLY_OPTIMAL, image in GENERAL).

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

fn image(mip: u8, kind: AccessKind, usage: Usage) -> Access {
    let mut r = ImageRange::color(0, 1);
    r.mip_base = mip;
    Access {
        res: IMG,
        range: Range::Image(r),
        kind,
        usage,
        shader: shader::COMPUTE,
        flags: 0,
    }
}

fn plan(known: KnownOrdering, input: &PlanInput) -> Plan {
    plan_with(known, true, input)
}

fn plan_with(known: KnownOrdering, heap_preferred_layouts: bool, input: &PlanInput) -> Plan {
    let mut p = Plan::default();
    Planner::new(Config {
        known,
        heap_preferred_layouts,
        ..Config::default()
    })
    .plan(input, &mut p)
    .unwrap();
    if let Err(v) = Checker::with_known(WildcardOrdering::TitleSyncPoints, known).check(input, &p) {
        panic!("{v:#?}\n{:#?}", p.nodes);
    }
    p
}

/// The layout layer 0, mip `mip` of `IMG` is in when the last op runs.
fn layout_at_last_op(p: &Plan, mip: u8) -> Layout {
    let mut l = Layout::General;
    for n in &p.nodes {
        for b in p.images(&n.pre) {
            if b.res == IMG && b.layer_base == 0 && b.mip_base <= mip && mip < b.mip_base + b.mip_count {
                l = b.new;
            }
        }
    }
    l
}

#[test]
fn sampled_read_in_a_heap_reading_op_gets_the_descriptor_layout() {
    for known in [KnownOrdering::TitleSyncPoints, KnownOrdering::Always] {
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
        // Mip 0 written as a storage image (GENERAL), then sampled by an op that reads the heap.
        i.push(d, 0, None, &[image(0, AccessKind::Write, Usage::Storage)]);
        i.push(d, 0, None, &[image(0, AccessKind::Read, Usage::Sampled), heap()]);
        let p = plan(known, &i);
        assert_eq!(layout_at_last_op(&p, 0), Layout::ShaderReadOnly, "{known:?}: {:#?}", p.nodes);
    }
}

#[test]
fn without_preferred_heap_layouts_a_sampleable_layout_is_kept() {
    // Hosts whose descriptors do not name the layout (heap_preferred_layouts off) keep GENERAL.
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
    i.push(d, 0, None, &[image(0, AccessKind::Write, Usage::Storage)]);
    i.push(d, 0, None, &[image(0, AccessKind::Read, Usage::Sampled), heap()]);
    let p = plan_with(KnownOrdering::TitleSyncPoints, false, &i);
    assert_eq!(layout_at_last_op(&p, 0), Layout::General);
}

#[test]
fn sampled_and_storage_in_one_heap_reading_op_stay_general() {
    // The renderer declares GENERAL for a sampled view of an image the op also writes.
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
    i.push(d, 0, None, &[image(0, AccessKind::Write, Usage::Storage)]);
    i.push(
        d,
        0,
        None,
        &[image(0, AccessKind::Read, Usage::Sampled), image(0, AccessKind::ReadWrite, Usage::Storage), heap()],
    );
    let p = plan(KnownOrdering::TitleSyncPoints, &i);
    assert_eq!(layout_at_last_op(&p, 0), Layout::General);
}
