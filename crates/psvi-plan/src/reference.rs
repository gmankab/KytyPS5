//! The serial reference: every GPU op is its own node, preceded by a full barrier
//! (ALL_COMMANDS / MEMORY_READ|WRITE) that also carries the layout transitions it needs; every
//! draw is its own render pass with LOAD/STORE. Obviously safe and the baseline for counts.

use crate::PlanError;
use crate::model::*;
use crate::plan::*;
use std::collections::HashMap;

const FULL: MemBarrier = MemBarrier {
    src_stage: stage::ALL,
    src_access: access::ALL,
    dst_stage: stage::ALL,
    dst_access: access::ALL,
};

/// Reference planner state: per-layer image layouts, carried across calls.
#[derive(Default)]
pub struct Reference {
    layouts: HashMap<(ResourceId, u8), Vec<Layout>>,
    defaults: HashMap<ResourceId, Layout>,
}

struct Need {
    res: ResourceId,
    aspect: u8,
    mip: u8,
    lo: u16,
    hi: u16,
    layout: Layout,
}

impl Reference {
    pub fn new() -> Self {
        Self::default()
    }

    fn layer_layouts(&mut self, res: ResourceId, pl: u8, hi: u16) -> &mut Vec<Layout> {
        let def = self
            .defaults
            .get(&res)
            .copied()
            .unwrap_or(Layout::Undefined);
        let v = self.layouts.entry((res, pl)).or_default();
        if v.len() < hi as usize {
            v.resize(hi as usize, def);
        }
        v
    }

    fn transition(&mut self, n: &Need, out: &mut Vec<ImageBarrier>) {
        let pl = plane(aspect_index(n.aspect), n.mip);
        let v = self.layer_layouts(n.res, pl, n.hi);
        let mut l = n.lo as usize;
        while l < n.hi as usize {
            let old = v[l];
            let mut e = l;
            while e < n.hi as usize && v[e] == old {
                e += 1;
            }
            if old != n.layout {
                out.push(ImageBarrier {
                    res: n.res,
                    aspect: n.aspect,
                    layer_base: l as u16,
                    layer_count: (e - l) as u16,
                    old,
                    new: n.layout,
                    mip_base: n.mip,
                    mip_count: 1,
                    src_stage: stage::ALL,
                    src_access: access::ALL,
                    dst_stage: stage::ALL,
                    dst_access: access::ALL,
                });
                for x in &mut v[l..e] {
                    *x = n.layout;
                }
            }
            l = e;
        }
    }

    fn all_image_planes(&self) -> Vec<(ResourceId, u8, u16)> {
        let mut v: Vec<_> = self
            .layouts
            .iter()
            .map(|(&(r, p), l)| (r, p, l.len() as u16))
            .collect();
        v.sort_unstable();
        v
    }

    pub fn plan(&mut self, input: &PlanInput, out: &mut Plan) -> Result<(), PlanError> {
        input.validate()?;
        out.clear();
        let mut batch_start = 0u32;
        let mut batch_labels = 0u32;
        let mut wait: Option<u32> = None;
        let cut = |out: &mut Plan,
                   batch_start: &mut u32,
                   batch_labels: &mut u32,
                   wait: &mut Option<u32>| {
            let ne = out.nodes.len() as u32;
            if ne == *batch_start {
                return;
            }
            let ll = out.labels.len() as u32;
            out.batches.push(Batch {
                node_start: *batch_start,
                node_end: ne,
                wait: wait.take(),
                labels_start: *batch_labels,
                labels_len: ll - *batch_labels,
            });
            out.stats.batches += 1;
            *batch_start = ne;
            *batch_labels = ll;
        };
        for (i, op) in input.ops.iter().enumerate() {
            let i = i as u32;
            let img_start = out.image_barriers.len() as u32;
            let empty = BarrierSet {
                global: None,
                img_start,
                img_len: 0,
            };
            let mut node = Node {
                kind: NodeKind::Empty,
                ops_start: i,
                ops_end: i + 1,
                gpu_ops: 0,
                pre: empty,
                post: empty,
                pass: NONE,
                safe: op.safe,
            };
            match op.kind {
                OpKind::Sync(k) => {
                    if let SyncKind::Wait { .. } = k {
                        cut(out, &mut batch_start, &mut batch_labels, &mut wait);
                        wait = Some(i);
                    }
                    if k.label().is_some() {
                        out.labels.push(i);
                    }
                    node.safe = None;
                    out.nodes.push(node);
                    continue;
                }
                OpKind::Define { res, layout, .. } => {
                    self.defaults.insert(res, layout);
                    self.layouts.retain(|k, _| k.0 != res);
                    node.safe = None;
                    out.nodes.push(node);
                    continue;
                }
                OpKind::Retire { res } => {
                    self.defaults.remove(&res);
                    self.layouts.retain(|k, _| k.0 != res);
                    node.safe = None;
                    out.nodes.push(node);
                    continue;
                }
                _ => {}
            }
            node.gpu_ops = 1;
            let feedback_flag = op.flags & op_flags::FEEDBACK != 0;
            // Collect image layout needs.
            let mut needs: Vec<Need> = Vec::new();
            let mut invalid = false;
            let mut heap = false;
            for a in input.op_accesses(op) {
                let Some(_sem) = access_sem(&op.kind, a) else {
                    invalid = true;
                    continue;
                };
                match a.range {
                    Range::Image(r) => {
                        for ab in aspect_bits(r.aspects) {
                            for mip in r.mip_base..r.mip_base + r.mip_count {
                                needs.push(Need {
                                    res: a.res,
                                    aspect: ab,
                                    mip,
                                    lo: r.layer_base,
                                    hi: r.layer_base + r.layer_count,
                                    layout: preferred_layout(a.usage, ab),
                                });
                            }
                        }
                    }
                    Range::ImageHeap => heap = true,
                    _ => {}
                }
            }
            // Two needs overlapping with different layouts: General.
            let mut changed = true;
            while changed {
                changed = false;
                for x in 0..needs.len() {
                    for y in x + 1..needs.len() {
                        let (a, b) = (&needs[x], &needs[y]);
                        if (a.res, a.aspect, a.mip) == (b.res, b.aspect, b.mip)
                            && a.lo < b.hi
                            && b.lo < a.hi
                            && a.layout != b.layout
                        {
                            needs[x].layout = Layout::General;
                            needs[y].layout = Layout::General;
                            changed = true;
                        }
                    }
                }
            }
            let mut safe = op.safe;
            if safe.is_none() && invalid {
                safe = Some(SafeReason::InvalidAccess);
            }
            let mut pass: Option<PassInfo> = None;
            let mut att_needs: Vec<Need> = Vec::new();
            match op.kind {
                OpKind::Draw { target, depth } => {
                    let ts = input.targets[target as usize];
                    if !ts.is_valid() {
                        safe = Some(SafeReason::InvalidTarget);
                    } else {
                        // Attachments with default layouts: (need, slot: 0..8 colour, 8 depth; resolve?).
                        let mut atts: Vec<(Need, usize, bool)> = Vec::new();
                        for (slot, a) in ts.color.iter().enumerate() {
                            if let Some(a) = a {
                                push_att_tagged(
                                    &mut atts,
                                    a.res,
                                    &a.range,
                                    Layout::ColorAttachment,
                                    slot,
                                    false,
                                );
                                if let Some((rr, rg)) = a.resolve {
                                    push_att_tagged(
                                        &mut atts,
                                        rr,
                                        &rg,
                                        Layout::ColorAttachment,
                                        slot,
                                        true,
                                    );
                                }
                            }
                        }
                        if let Some(a) = ts.depth {
                            let l = if depth == DepthUse::ReadOnly {
                                Layout::DepthReadOnly
                            } else {
                                Layout::DepthAttachment
                            };
                            push_att_tagged(&mut atts, a.res, &a.range, l, 8, false);
                            if let Some((rr, rg)) = a.resolve {
                                push_att_tagged(
                                    &mut atts,
                                    rr,
                                    &rg,
                                    Layout::DepthAttachment,
                                    8,
                                    true,
                                );
                            }
                        }
                        // Clusters of overlapping needs and attachments (union-find).
                        let na = atts.len();
                        let total = na + needs.len();
                        let mut parent: Vec<usize> = (0..total).collect();
                        fn find(p: &mut [usize], mut x: usize) -> usize {
                            while p[x] != x {
                                p[x] = p[p[x]];
                                x = p[x];
                            }
                            x
                        }
                        let get = |k: usize,
                                   atts: &[(Need, usize, bool)],
                                   needs: &[Need]|
                         -> (ResourceId, u8, u8, u16, u16) {
                            let n = if k < na { &atts[k].0 } else { &needs[k - na] };
                            (n.res, n.aspect, n.mip, n.lo, n.hi)
                        };
                        for x in 0..total {
                            for y in x + 1..total {
                                let (a, b) = (get(x, &atts, &needs), get(y, &atts, &needs));
                                if (a.0, a.1, a.2) == (b.0, b.1, b.2) && a.3 < b.4 && b.3 < a.4 {
                                    let (rx, ry) = (find(&mut parent, x), find(&mut parent, y));
                                    parent[rx] = ry;
                                }
                            }
                        }
                        let accs = input.op_accesses(op);
                        let mut need_fb = false;
                        for root in 0..total {
                            if find(&mut parent, root) != root {
                                continue;
                            }
                            let members: Vec<usize> = (0..total)
                                .filter(|&k| find(&mut parent, k) == root)
                                .collect();
                            let has_att = members.iter().any(|&k| k < na);
                            let has_need = members.iter().any(|&k| k >= na);
                            if has_att && has_need {
                                let only_depth = members
                                    .iter()
                                    .all(|&k| k >= na || (atts[k].1 == 8 && !atts[k].2));
                                let all_sampled = members
                                    .iter()
                                    .filter(|&&k| k >= na)
                                    .all(|&k| needs[k - na].layout == Layout::DepthReadOnly);
                                let _ = accs;
                                let l = if only_depth && all_sampled && depth != DepthUse::ReadWrite
                                {
                                    Layout::DepthReadOnly
                                } else {
                                    need_fb = true;
                                    Layout::FeedbackLoop
                                };
                                for &k in &members {
                                    if k < na {
                                        atts[k].0.layout = l;
                                    } else {
                                        needs[k - na].layout = l;
                                    }
                                }
                            } else if has_need {
                                let first = needs[members[0] - na].layout;
                                if members.iter().any(|&k| needs[k - na].layout != first) {
                                    for &k in &members {
                                        needs[k - na].layout = Layout::General;
                                    }
                                }
                            }
                        }
                        // One layout per attachment (all its aspects): FeedbackLoop wins, then
                        // DepthReadOnly; propagate to the clusters of that attachment.
                        for slot in 0..9 {
                            for resolve in [false, true] {
                                let ks: Vec<usize> = (0..na)
                                    .filter(|&k| atts[k].1 == slot && atts[k].2 == resolve)
                                    .collect();
                                let fl =
                                    ks.iter().any(|&k| atts[k].0.layout == Layout::FeedbackLoop);
                                let dro = ks
                                    .iter()
                                    .any(|&k| atts[k].0.layout == Layout::DepthReadOnly);
                                let target_l = if fl {
                                    Layout::FeedbackLoop
                                } else if dro && depth != DepthUse::ReadWrite {
                                    Layout::DepthReadOnly
                                } else {
                                    continue;
                                };
                                for &k in &ks {
                                    if atts[k].0.layout == target_l {
                                        continue;
                                    }
                                    let root = find(&mut parent, k);
                                    for m in 0..total {
                                        if find(&mut parent, m) == root {
                                            if m < na {
                                                atts[m].0.layout = target_l;
                                            } else {
                                                needs[m - na].layout = target_l;
                                            }
                                        }
                                    }
                                    if target_l == Layout::FeedbackLoop {
                                        need_fb = true;
                                    }
                                }
                            }
                        }
                        let mut pi = PassInfo {
                            target,
                            color: [None; 8],
                            depth: None,
                        };
                        let lay_of = |slot: usize, resolve: bool| {
                            atts.iter()
                                .find(|x| x.1 == slot && x.2 == resolve)
                                .map(|x| x.0.layout)
                        };
                        for (slot, a) in ts.color.iter().enumerate() {
                            if let Some(a) = a {
                                pi.color[slot] = Some(AttachmentPlan {
                                    res: a.res,
                                    range: a.range,
                                    layout: lay_of(slot, false).unwrap_or(Layout::ColorAttachment),
                                    load: LoadOp::Load,
                                    store: StoreOp::Store,
                                    resolve: a.resolve,
                                    resolve_layout: lay_of(slot, true).unwrap_or(Layout::Undefined),
                                });
                            }
                        }
                        if let Some(a) = ts.depth {
                            let layout = lay_of(8, false).unwrap_or(Layout::DepthAttachment);
                            pi.depth = Some(AttachmentPlan {
                                res: a.res,
                                range: a.range,
                                layout,
                                load: LoadOp::Load,
                                store: if layout == Layout::DepthReadOnly {
                                    StoreOp::None
                                } else {
                                    StoreOp::Store
                                },
                                resolve: a.resolve,
                                resolve_layout: lay_of(8, true).unwrap_or(Layout::Undefined),
                            });
                        }
                        att_needs = atts.into_iter().map(|x| x.0).collect();
                        if need_fb && !feedback_flag && safe.is_none() {
                            safe = Some(SafeReason::ImplicitFeedback);
                        }
                        pass = Some(pi);
                    }
                }
                OpKind::Present => node.kind = NodeKind::Present,
                _ => node.kind = NodeKind::Group,
            }
            if safe == Some(SafeReason::InvalidTarget) {
                needs.clear();
                heap = false;
            }
            node.safe = safe;
            let mut imgs = Vec::new();
            for n in att_needs.iter().chain(needs.iter()) {
                self.transition(n, &mut imgs);
            }
            if heap {
                let own: Vec<(ResourceId, u8)> = att_needs
                    .iter()
                    .map(|n| (n.res, plane(aspect_index(n.aspect), n.mip)))
                    .collect();
                for (res, pl, len) in self.all_image_planes() {
                    if own.contains(&(res, pl)) {
                        continue;
                    }
                    let ab = match pl / MAX_MIPS {
                        0 => aspect::COLOR,
                        1 => aspect::DEPTH,
                        _ => aspect::STENCIL,
                    };
                    let v = self.layouts[&(res, pl)].clone();
                    let mut l = 0usize;
                    while l < len as usize {
                        if !sampleable(v[l], ab) {
                            let n = Need {
                                res,
                                aspect: ab,
                                mip: pl % MAX_MIPS,
                                lo: l as u16,
                                hi: l as u16 + 1,
                                layout: preferred_layout(Usage::Sampled, ab),
                            };
                            self.transition(&n, &mut imgs);
                        }
                        l += 1;
                    }
                }
            }
            out.image_barriers.extend_from_slice(&imgs);
            node.pre = BarrierSet {
                global: Some(FULL),
                img_start,
                img_len: imgs.len() as u32,
            };
            if let Some(pi) = pass {
                if safe != Some(SafeReason::InvalidTarget) {
                    node.kind = NodeKind::Pass;
                    node.pass = out.passes.len() as u32;
                    out.passes.push(pi);
                }
            }
            if safe == Some(SafeReason::InvalidTarget) {
                node.kind = NodeKind::Empty;
            }
            if let Some(r) = safe {
                out.stats.safe_lane += 1;
                if let Some(c) = out.stats.safe_by_reason.get_mut(r.index()) {
                    *c += 1;
                }
                node.post = BarrierSet {
                    global: Some(FULL),
                    img_start: out.image_barriers.len() as u32,
                    img_len: 0,
                };
            }
            match node.kind {
                NodeKind::Pass => out.stats.passes += 1,
                NodeKind::Group => out.stats.groups += 1,
                _ => {}
            }
            let present = node.kind == NodeKind::Present;
            out.nodes.push(node);
            if present {
                cut(out, &mut batch_start, &mut batch_labels, &mut wait);
            }
        }
        cut(out, &mut batch_start, &mut batch_labels, &mut wait);
        out.stats.ops = input.ops.len() as u32;
        out.count_barriers();
        Ok(())
    }
}

fn push_att_tagged(
    v: &mut Vec<(Need, usize, bool)>,
    res: ResourceId,
    r: &ImageRange,
    layout: Layout,
    slot: usize,
    resolve: bool,
) {
    for ab in aspect_bits(r.aspects) {
        v.push((
            Need {
                res,
                aspect: ab,
                mip: r.mip_base,
                lo: r.layer_base,
                hi: r.layer_base + r.layer_count,
                layout,
            },
            slot,
            resolve,
        ));
    }
}
