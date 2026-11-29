//! The checker: an abstract executor that replays a plan against the input and proves it safe.
//!
//! It tracks, per (resource, plane, interval): the layout, whether the contents are valid, the
//! last write with the set of (stage -> access) it has been made visible to, and the reads since
//! that write with the stages they are ordered before. Barriers are applied with Vulkan's rules,
//! simplified in the safe direction:
//! - a barrier orders a write if the write's stages are inside its source stages, or if an
//!   earlier barrier already ordered the write before one of its source stages (chain);
//! - it makes the write available if it orders it directly and its source access mask covers
//!   the write; once available, every ordered barrier makes it visible to its destination
//!   (stage, access) pairs;
//! - image barriers act on their own range only (plus the global heap/wildcard read records);
//!   global memory barriers act on everything.
//!
//! Guarantees checked (each failure is a [`Violation`]):
//! - node op ranges are contiguous and cover the input in order (nothing reordered at all,
//!   so no reordering across sync points or conflicting accesses);
//! - every read sees the last write (visible to its stage and access), every write is ordered
//!   after earlier reads and writes, except attachment accesses inside one pass (rasterization
//!   order) and declared feedback loops;
//! - every image access happens in a legal layout; transitions name the current layout (or
//!   discard with `Undefined`) and are ordered after all earlier accesses; discarded contents
//!   are never read;
//! - draws sit in a pass with their target set, dispatches/copies in groups, clears either in a
//!   group or on an attachment of the open pass;
//! - wildcard (page-table) hazards are ordered across title sync points (or every op in
//!   strict mode); image-heap reads see every image in a sampleable layout;
//! - batches cover the nodes in order, general waits start a batch, presents end one, every
//!   label is signalled by the batch that contains it.

use crate::model::*;
use crate::plan::*;
use crate::planner::{KnownOrdering, WildcardOrdering};
use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ViolationKind {
    NodeOrder,
    NodeKind,
    PassTarget,
    PassLayout,
    LayoutMismatch,
    TransitionOldLayout,
    TransitionUnordered,
    ReadNotVisible,
    WriteUnordered,
    WarUnordered,
    ContentDestroyed,
    DontCareDiscards,
    ClearMismatch,
    InvalidAccessInFastLane,
    Wildcard,
    Heap,
    Batch,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Violation {
    pub kind: ViolationKind,
    pub node: u32,
    pub op: u32,
    pub res: ResourceId,
    pub detail: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Content {
    Uninit,
    Valid,
    Destroyed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CWrite {
    stage: u16,
    access: u16,
    node: u64,
    op: u64,
    epoch: u64,
    attach: bool,
    fb: bool,
    avail: bool,
    ordered: u16,
    vis: [u16; stage::COUNT],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
struct CRead {
    present: bool,
    node: u64,
    node_min: u64,
    op: u64,
    epoch_min: u64,
    attach: bool,
    fb: bool,
    /// Only host-only (CPU_ONLY) reads: wildcard writes cannot alias them.
    cpu: bool,
    ordered: u16,
}

/// Reads per stage: entry `i` aggregates the reads of the latest node that read in stage `i`,
/// entry `COUNT + i` all earlier ones (their `ordered` is the intersection).
const RN: usize = 2 * stage::COUNT;
type Reads = [CRead; RN];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CSeg {
    lo: u64,
    hi: u64,
    layout: Layout,
    content: Content,
    w: Option<CWrite>,
    r: Reads,
}

impl CSeg {
    fn new(layout: Layout, init: bool) -> Self {
        CSeg {
            lo: 0,
            hi: u64::MAX,
            layout,
            content: if init {
                Content::Valid
            } else {
                Content::Uninit
            },
            w: None,
            r: [CRead::default(); RN],
        }
    }
}

struct Bar {
    src_s: u16,
    src_a: u16,
    dst_s: u16,
    dst_a: u16,
}

fn bar_write(w: &mut CWrite, b: &Bar) {
    let direct = w.stage != 0 && w.stage & !b.src_s == 0;
    let chained = b.src_s & w.ordered != 0;
    if direct || chained {
        w.ordered |= b.dst_s;
        if direct && w.access & !b.src_a == 0 {
            w.avail = true;
        }
        if w.avail {
            for s in stage_indices(b.dst_s) {
                w.vis[s] |= b.dst_a;
            }
        }
    }
}

fn bar_reads(r: &mut Reads, b: &Bar) {
    for (i, rd) in r.iter_mut().enumerate() {
        let i = i % stage::COUNT;
        if rd.present && ((1u16 << i) & b.src_s != 0 || b.src_s & rd.ordered != 0) {
            rd.ordered |= b.dst_s;
        }
    }
}

/// Apply a barrier to the per-(read stage, later stage) heap-read epochs: the reads of stage
/// `i` are ordered before the barrier's destination stages if `i` is a source stage, or if
/// they were all already ordered before one of its source stages (dependency chain).
fn bar_heap_ep(ep: &mut [[u64; stage::COUNT]; stage::COUNT], b: &Bar) {
    for row in ep.iter_mut().enumerate().filter_map(|(i, row)| {
        let direct = (1u16 << i) & b.src_s != 0;
        let chained = stage_indices(b.src_s).any(|x| row[x] == u64::MAX);
        (direct || chained).then_some(row)
    }) {
        for d in stage_indices(b.dst_s) {
            row[d] = u64::MAX;
        }
    }
}

fn write_ordered_before(w: &CWrite, b: &Bar) -> bool {
    let direct = w.stage != 0 && w.stage & !b.src_s == 0;
    let chained = b.src_s & w.ordered != 0;
    (direct && (w.avail || w.access & !b.src_a == 0)) || (chained && w.avail)
}

fn read_ordered_before(i: usize, rd: &CRead, b: &Bar) -> bool {
    let i = i % stage::COUNT;
    !rd.present || (1u16 << i) & b.src_s != 0 || b.src_s & rd.ordered != 0
}

fn covered(vis: &[u16; stage::COUNT], st: u16, acc: u16) -> bool {
    stage_indices(st).all(|s| vis[s] & acc == acc)
}

/// One access as the checker sees it.
#[derive(Clone, Copy, Debug)]
struct CAcc {
    stage: u16,
    access: u16,
    read: bool,
    write: bool,
    attach: Option<AttachRole>,
    usage: Usage,
    aspect: u8,
    fb: bool,
    load_or_store: bool,
    cpu: bool,
}

const BUFFER_PLANE: u8 = 255;
/// Op id of a merged read record holding several ops (never equal to a real op).
const MIXED_OP: u64 = u64::MAX - 2;

/// Checker context; keeps state across calls like the planner does.
pub struct Checker {
    wildcard: WildcardOrdering,
    /// `KnownOrdering::TitleSyncPoints`: memory dependencies between known accesses of one
    /// title barrier epoch need no ordering (attachment and transition writes always do).
    trust: bool,
    tracks: BTreeMap<(ResourceId, u8), Vec<CSeg>>,
    /// Tracks that may hold writes not visible everywhere or reads not ordered everywhere;
    /// global barriers and wildcard checks only visit these.
    pending: std::collections::BTreeSet<(ResourceId, u8)>,
    defaults: BTreeMap<ResourceId, (Layout, bool)>,
    wild_w: Vec<CWrite>,
    wild_r: Reads,
    heap_r: Reads,
    /// Per (read stage, later stage): the title epoch of the earliest image-heap read not yet
    /// ordered before that stage (`u64::MAX`: none). Decides precisely whether every heap read
    /// a storage write is not ordered after is of the write's own epoch (`heap_r` merges reads
    /// of several nodes into one record and loses that).
    heap_ep: [[u64; stage::COUNT]; stage::COUNT],
    epoch: u64,
    node_base: u64,
    op_base: u64,
    violations: Vec<Violation>,
    max_violations: usize,
    cur_node: u32,
    cur_op: u32,
    /// Defines of fresh ids of the current node, applied at its start.
    predefined: Vec<ResourceId>,
}

/// What a successful check saw.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CheckReport {
    pub nodes: u32,
    pub accesses_checked: u64,
    pub barriers_applied: u64,
}

impl Checker {
    pub fn new(wildcard: WildcardOrdering) -> Self {
        Self::with_known(wildcard, KnownOrdering::Always)
    }

    /// A checker for plans made with `Config::known == known`.
    pub fn with_known(wildcard: WildcardOrdering, known: KnownOrdering) -> Self {
        Checker {
            wildcard,
            trust: known == KnownOrdering::TitleSyncPoints,
            tracks: BTreeMap::new(),
            pending: Default::default(),
            defaults: BTreeMap::new(),
            wild_w: Vec::new(),
            wild_r: [CRead::default(); RN],
            heap_r: [CRead::default(); RN],
            heap_ep: [[u64::MAX; stage::COUNT]; stage::COUNT],
            epoch: 0,
            node_base: 0,
            op_base: 0,
            violations: Vec::new(),
            max_violations: 32,
            cur_node: 0,
            cur_op: 0,
            predefined: Vec::new(),
        }
    }

    fn violate(&mut self, kind: ViolationKind, res: ResourceId, detail: impl Into<String>) {
        if self.violations.len() < self.max_violations {
            self.violations.push(Violation {
                kind,
                node: self.cur_node,
                op: self.cur_op,
                res,
                detail: detail.into(),
            });
        }
    }

    fn segs(&mut self, res: ResourceId, pl: u8, image: bool) -> &mut Vec<CSeg> {
        let (l, init) = self
            .defaults
            .get(&res)
            .copied()
            .unwrap_or((Layout::Undefined, false));
        let l = if image { l } else { Layout::Undefined };
        // An image plane in `Undefined` layout holds no contents (Vulkan semantics).
        let init = init && (!image || l != Layout::Undefined);
        self.tracks
            .entry((res, pl))
            .or_insert_with(|| vec![CSeg::new(l, init)])
    }

    fn split(v: &mut Vec<CSeg>, lo: u64, hi: u64) -> (usize, usize) {
        let mut a = v.partition_point(|s| s.hi <= lo);
        if v[a].lo < lo {
            let mut s2 = v[a];
            s2.lo = lo;
            v[a].hi = lo;
            v.insert(a + 1, s2);
            a += 1;
        }
        let mut b = a;
        while b < v.len() && v[b].lo < hi {
            b += 1;
        }
        if v[b - 1].hi > hi {
            let mut s2 = v[b - 1];
            s2.lo = hi;
            v[b - 1].hi = hi;
            v.insert(b, s2);
        }
        (a, b)
    }

    /// Check `plan` against `input`. Returns the report, or the first violations found.
    pub fn check(&mut self, input: &PlanInput, plan: &Plan) -> Result<CheckReport, Vec<Violation>> {
        self.violations.clear();
        let mut rep = CheckReport::default();
        if input.validate().is_err() {
            self.violate(ViolationKind::NodeOrder, 0, "input does not validate");
            return Err(std::mem::take(&mut self.violations));
        }
        let mut expect = 0u32;
        for (ni, node) in plan.nodes.iter().enumerate() {
            self.cur_node = ni as u32;
            if node.ops_start != expect
                || node.ops_end < node.ops_start
                || node.ops_end as usize > input.ops.len()
            {
                self.violate(
                    ViolationKind::NodeOrder,
                    0,
                    format!(
                        "node covers {}..{}, expected start {}",
                        node.ops_start, node.ops_end, expect
                    ),
                );
                break;
            }
            expect = node.ops_end;
            let nid = self.node_base + ni as u64;
            // Leading sync / define / retire markers come before the node's barriers.
            let mut first_gpu = node.ops_start;
            while first_gpu < node.ops_end && !input.ops[first_gpu as usize].is_gpu_work() {
                self.cur_op = first_gpu;
                self.op(input, node, None, first_gpu, nid, &mut rep);
                if self.wildcard == WildcardOrdering::Strict {
                    self.epoch += 1;
                }
                first_gpu += 1;
            }
            // Defines of fresh ids take effect at the start of their node.
            let mut predefined: Vec<ResourceId> = Vec::new();
            for oi in first_gpu..node.ops_end {
                match input.ops[oi as usize].kind {
                    OpKind::Define { res, layout, init }
                        if !self.defaults.contains_key(&res)
                            && self
                                .tracks
                                .range((res, 0)..=(res, u8::MAX))
                                .next()
                                .is_none()
                            && !input.ops[first_gpu as usize..oi as usize].iter().any(
                                |o| matches!(o.kind, OpKind::Retire { res: r } if r == res),
                            ) =>
                    {
                        self.defaults.insert(res, (layout, init));
                        predefined.push(res);
                    }
                    _ => {}
                }
            }
            self.predefined = predefined;
            self.apply_set(plan, &node.pre, nid, &mut rep);
            let pass = if node.kind == NodeKind::Pass {
                match plan.passes.get(node.pass as usize) {
                    Some(p) => Some(*p),
                    None => {
                        self.violate(ViolationKind::NodeKind, 0, "pass node without pass info");
                        None
                    }
                }
            } else {
                None
            };
            let pass_epoch = self.epoch;
            if let Some(p) = &pass {
                self.pass_begin(input, node, p, nid, &mut rep);
            }
            for oi in first_gpu..node.ops_end {
                self.cur_op = oi;
                self.op(input, node, pass.as_ref(), oi, nid, &mut rep);
                if self.wildcard == WildcardOrdering::Strict {
                    self.epoch += 1;
                }
            }
            if let Some(p) = &pass {
                // The attachment writes of a pass are ordered at its begin: the stores are
                // checked in the epoch the pass began in (title barriers inside a pass do not
                // move them).
                let e = std::mem::replace(&mut self.epoch, pass_epoch);
                self.pass_end(p, nid, &mut rep);
                self.epoch = e;
            }
            self.apply_set(plan, &node.post, nid, &mut rep);
            rep.nodes += 1;
        }
        if expect as usize != input.ops.len() && self.violations.is_empty() {
            self.violate(
                ViolationKind::NodeOrder,
                0,
                format!("nodes end at op {expect} of {}", input.ops.len()),
            );
        }
        self.check_batches(input, plan);
        self.node_base += plan.nodes.len() as u64;
        self.op_base += input.ops.len() as u64;
        if self.violations.is_empty() {
            Ok(rep)
        } else {
            Err(std::mem::take(&mut self.violations))
        }
    }

    fn check_batches(&mut self, input: &PlanInput, plan: &Plan) {
        let mut next = 0u32;
        let mut label_cursor = 0usize;
        let label_ops: Vec<u32> = input
            .ops
            .iter()
            .enumerate()
            .filter(|(_, o)| matches!(o.kind, OpKind::Sync(k) if k.label().is_some()))
            .map(|(i, _)| i as u32)
            .collect();
        let mut waits_seen = 0usize;
        for b in &plan.batches {
            if b.node_start != next
                || b.node_end <= b.node_start
                || b.node_end as usize > plan.nodes.len()
            {
                self.violate(
                    ViolationKind::Batch,
                    0,
                    format!(
                        "batch {}..{} not contiguous (expected {next})",
                        b.node_start, b.node_end
                    ),
                );
                return;
            }
            next = b.node_end;
            let first = plan.nodes[b.node_start as usize];
            let last = plan.nodes[b.node_end as usize - 1];
            let s = b.labels_start as usize;
            let got = plan.labels.get(s..s + b.labels_len as usize).unwrap_or(&[]);
            let want: Vec<u32> = label_ops[label_cursor..]
                .iter()
                .copied()
                .take_while(|&l| l < last.ops_end)
                .collect();
            if got != want.as_slice() || want.first().is_some_and(|&l| l < first.ops_start) {
                self.violate(
                    ViolationKind::Batch,
                    0,
                    format!("batch labels {got:?} != {want:?}"),
                );
            }
            label_cursor += want.len();
            if let Some(w) = b.wait {
                if w != first.ops_start
                    || !matches!(
                        input.ops.get(w as usize).map(|o| o.kind),
                        Some(OpKind::Sync(SyncKind::Wait { .. }))
                    )
                {
                    self.violate(
                        ViolationKind::Batch,
                        0,
                        format!("batch wait {w} is not the first op of the batch"),
                    );
                }
                waits_seen += 1;
            }
            for n in &plan.nodes[b.node_start as usize..b.node_end as usize - 1] {
                if n.kind == NodeKind::Present {
                    self.violate(
                        ViolationKind::Batch,
                        0,
                        "present is not the last node of its batch",
                    );
                }
            }
        }
        if next as usize != plan.nodes.len() {
            self.violate(ViolationKind::Batch, 0, "batches do not cover all nodes");
        }
        let waits = input
            .ops
            .iter()
            .filter(|o| matches!(o.kind, OpKind::Sync(SyncKind::Wait { .. })))
            .count();
        if waits != waits_seen {
            self.violate(
                ViolationKind::Batch,
                0,
                format!("{waits} waits, {waits_seen} batch waits"),
            );
        }
        if label_cursor != label_ops.len() {
            self.violate(ViolationKind::Batch, 0, "labels not all signalled");
        }
    }

    // ------------------------------------------------------------------ barriers

    fn apply_set(&mut self, plan: &Plan, set: &BarrierSet, nid: u64, rep: &mut CheckReport) {
        if let Some(g) = set.global {
            rep.barriers_applied += 1;
            let b = Bar {
                src_s: g.src_stage,
                src_a: g.src_access,
                dst_s: g.dst_stage,
                dst_a: g.dst_access,
            };
            let mut settled = Vec::new();
            for k in &self.pending {
                let Some(v) = self.tracks.get_mut(k) else {
                    settled.push(*k);
                    continue;
                };
                let mut clean = true;
                for s in v.iter_mut() {
                    if let Some(w) = s.w.as_mut() {
                        bar_write(w, &b);
                        clean &= w.ordered == stage::ALL && w.vis == [access::ALL; stage::COUNT];
                    }
                    bar_reads(&mut s.r, &b);
                    clean &= s.r.iter().all(|r| !r.present || r.ordered == stage::ALL);
                }
                if clean {
                    settled.push(*k);
                }
            }
            for k in settled {
                self.pending.remove(&k);
            }
            for w in &mut self.wild_w {
                bar_write(w, &b);
            }
            bar_reads(&mut self.wild_r, &b);
            bar_reads(&mut self.heap_r, &b);
            bar_heap_ep(&mut self.heap_ep, &b);
            self.wild_w.retain(|w| w.vis != [access::ALL; stage::COUNT]);
        }
        for ib in plan.images(set) {
            rep.barriers_applied += 1;
            self.image_barrier(ib, nid);
        }
    }

    fn image_barrier(&mut self, ib: &ImageBarrier, nid: u64) {
        let b = Bar {
            src_s: ib.src_stage,
            src_a: ib.src_access,
            dst_s: ib.dst_stage,
            dst_a: ib.dst_access,
        };
        let ok_range = ib.mip_count >= 1
            && ib.mip_base as u32 + ib.mip_count as u32 <= MAX_MIPS as u32
            && ib.layer_count >= 1
            && matches!(ib.aspect, aspect::COLOR | aspect::DEPTH | aspect::STENCIL);
        if !ok_range {
            self.violate(
                ViolationKind::TransitionOldLayout,
                ib.res,
                "malformed image barrier",
            );
            return;
        }
        let transition = ib.old != ib.new || ib.old == Layout::Undefined;
        // Exec dependency on the global heap-read record (image barriers order all prior work).
        let heap_ok = (0..RN).all(|i| read_ordered_before(i, &self.heap_r[i], &b));
        if transition && !heap_ok {
            let d = format!(
                "transition not ordered after image-heap reads {:?} src {:#x}",
                self.heap_r.iter().filter(|r| r.present).collect::<Vec<_>>(),
                ib.src_stage
            );
            self.violate(ViolationKind::TransitionUnordered, ib.res, d);
        }
        bar_reads(&mut self.heap_r, &b);
        bar_heap_ep(&mut self.heap_ep, &b);
        let epoch = self.epoch;
        let mut errs: Vec<(ViolationKind, String)> = Vec::new();
        for mip in ib.mip_base..ib.mip_base + ib.mip_count {
            let pl = plane(aspect_index(ib.aspect), mip);
            self.pending.insert((ib.res, pl));
            let v = self.segs(ib.res, pl, true);
            let (a, bb) = Self::split(
                v,
                ib.layer_base as u64,
                ib.layer_base as u64 + ib.layer_count as u64,
            );
            for s in &mut v[a..bb] {
                if transition {
                    if ib.old != Layout::Undefined && ib.old != s.layout {
                        errs.push((
                            ViolationKind::TransitionOldLayout,
                            format!("old {:?} but current {:?} (mip {mip})", ib.old, s.layout),
                        ));
                    }
                    if let Some(w) = &s.w {
                        if !write_ordered_before(w, &b) {
                            errs.push((ViolationKind::TransitionUnordered, format!("transition not after write (aspect {} mip {mip}, write {w:?}, barrier {ib:?})", ib.aspect)));
                        }
                    }
                    for (i, rd) in s.r.iter().enumerate() {
                        if !read_ordered_before(i, rd, &b) {
                            errs.push((
                                ViolationKind::TransitionUnordered,
                                format!("transition not after read at stage bit {i}"),
                            ));
                        }
                    }
                    s.layout = ib.new;
                    if ib.old == Layout::Undefined && s.content == Content::Valid {
                        s.content = Content::Destroyed;
                    }
                    let mut vis = [0u16; stage::COUNT];
                    for st in stage_indices(ib.dst_stage) {
                        vis[st] = ib.dst_access;
                    }
                    s.w = Some(CWrite {
                        stage: 0,
                        access: 0,
                        node: nid,
                        op: u64::MAX,
                        epoch,
                        attach: false,
                        fb: false,
                        avail: true,
                        ordered: ib.dst_stage,
                        vis,
                    });
                    s.r = [CRead::default(); RN];
                } else {
                    if let Some(w) = s.w.as_mut() {
                        bar_write(w, &b);
                    }
                    bar_reads(&mut s.r, &b);
                }
            }
        }
        for (k, d) in errs {
            self.violate(k, ib.res, d);
        }
    }

    // ------------------------------------------------------------------ passes

    fn pass_atts(
        p: &PassInfo,
    ) -> Vec<(ResourceId, ImageRange, Layout, AttachRole, LoadOp, StoreOp)> {
        let mut v = Vec::new();
        for a in p.color.iter().flatten() {
            v.push((a.res, a.range, a.layout, AttachRole::Color, a.load, a.store));
            if let Some((rr, rg)) = a.resolve {
                v.push((
                    rr,
                    rg,
                    a.resolve_layout,
                    AttachRole::Resolve,
                    LoadOp::DontCare,
                    StoreOp::Store,
                ));
            }
        }
        if let Some(a) = p.depth {
            let role = if a.layout == Layout::DepthReadOnly {
                AttachRole::DepthRo
            } else {
                AttachRole::DepthRw
            };
            v.push((a.res, a.range, a.layout, role, a.load, a.store));
            if let Some((rr, rg)) = a.resolve {
                v.push((
                    rr,
                    rg,
                    a.resolve_layout,
                    AttachRole::Resolve,
                    LoadOp::DontCare,
                    StoreOp::Store,
                ));
            }
        }
        v
    }

    fn pass_begin(
        &mut self,
        input: &PlanInput,
        node: &Node,
        p: &PassInfo,
        nid: u64,
        rep: &mut CheckReport,
    ) {
        let Some(ts) = input.targets.get(p.target as usize) else {
            self.violate(ViolationKind::PassTarget, 0, "pass target out of range");
            return;
        };
        let same = ts
            .color
            .iter()
            .zip(p.color.iter())
            .all(|(t, a)| match (t, a) {
                (None, None) => true,
                (Some(t), Some(a)) => {
                    t.res == a.res && t.range == a.range && t.resolve == a.resolve
                }
                _ => false,
            })
            && match (ts.depth, p.depth) {
                (None, None) => true,
                (Some(t), Some(a)) => {
                    t.res == a.res && t.range == a.range && t.resolve == a.resolve
                }
                _ => false,
            };
        if !same {
            self.violate(
                ViolationKind::PassTarget,
                0,
                "pass attachments differ from the target set",
            );
            return;
        }
        let fb = node.safe.is_some();
        for (res, range, layout, role, load, _store) in Self::pass_atts(p) {
            if !attach_layout_ok(role, layout) {
                self.violate(
                    ViolationKind::PassLayout,
                    res,
                    format!("{layout:?} illegal for {role:?}"),
                );
            }
            let sem = attach_sem(role);
            let acc = match (role, load) {
                (AttachRole::Resolve, _) => None,
                (_, LoadOp::Load) => Some(CAcc {
                    stage: sem.stage,
                    access: sem.access & access::READS,
                    read: true,
                    write: false,
                    attach: Some(role),
                    usage: Usage::Storage,
                    aspect: 0,
                    fb,
                    load_or_store: true,
                    cpu: false,
                }),
                (_, LoadOp::Clear { op }) => {
                    let ok = op >= node.ops_start
                        && op < node.ops_end
                        && input.ops.get(op as usize).is_some_and(|o| {
                            matches!(o.kind, OpKind::Clear { .. })
                                && input.op_accesses(o).len() == 1
                                && input.op_accesses(o)[0].res == res
                                && input.op_accesses(o)[0].range == Range::Image(range)
                        });
                    if !ok || role == AttachRole::DepthRo {
                        self.violate(
                            ViolationKind::ClearMismatch,
                            res,
                            "load-op clear does not name a clear of this attachment in the pass",
                        );
                    }
                    Some(CAcc {
                        stage: sem.stage,
                        access: sem.access & access::WRITES,
                        read: false,
                        write: true,
                        attach: Some(role),
                        usage: Usage::Storage,
                        aspect: 0,
                        fb,
                        load_or_store: true,
                        cpu: false,
                    })
                }
                (_, LoadOp::DontCare) => {
                    // Must not discard valid contents.
                    for ab in aspect_bits(range.aspects) {
                        let v = self.segs(res, plane(aspect_index(ab), range.mip_base), true);
                        let a = v.partition_point(|s| s.hi <= range.layer_base as u64);
                        let valid = v[a..]
                            .iter()
                            .take_while(|s| s.lo < range.layer_end())
                            .any(|s| s.content == Content::Valid);
                        if valid {
                            self.violate(
                                ViolationKind::DontCareDiscards,
                                res,
                                "DONT_CARE load on valid contents",
                            );
                        }
                    }
                    Some(CAcc {
                        stage: sem.stage,
                        access: sem.access & access::WRITES,
                        read: false,
                        write: true,
                        attach: Some(role),
                        usage: Usage::Storage,
                        aspect: 0,
                        fb,
                        load_or_store: true,
                        cpu: false,
                    })
                }
            };
            // Layout must be what the plan says.
            for ab in aspect_bits(range.aspects) {
                let v = self.segs(res, plane(aspect_index(ab), range.mip_base), true);
                let a = v.partition_point(|s| s.hi <= range.layer_base as u64);
                let bad = v[a..]
                    .iter()
                    .take_while(|s| s.lo < range.layer_end())
                    .any(|s| s.layout != layout);
                if bad {
                    self.violate(
                        ViolationKind::PassLayout,
                        res,
                        format!("attachment not in {layout:?} at pass begin"),
                    );
                }
            }
            if let Some(mut acc) = acc {
                if role == AttachRole::DepthRo {
                    acc.access = access::DS_READ;
                    acc.read = true;
                    acc.write = false;
                }
                self.image_access(res, &range, acc, nid, rep, &[]);
            }
        }
    }

    fn pass_end(&mut self, p: &PassInfo, nid: u64, rep: &mut CheckReport) {
        for (res, range, _layout, role, _load, store) in Self::pass_atts(p) {
            let sem = attach_sem(role);
            match store {
                StoreOp::Store if role != AttachRole::DepthRo => {
                    let acc = CAcc {
                        stage: sem.stage,
                        access: sem.access & access::WRITES,
                        read: false,
                        write: true,
                        attach: Some(role),
                        usage: Usage::Storage,
                        aspect: 0,
                        fb: false,
                        load_or_store: true,
                        cpu: false,
                    };
                    self.image_access(res, &range, acc, nid, rep, &[]);
                }
                StoreOp::DontCare => {
                    for ab in aspect_bits(range.aspects) {
                        let v = self.segs(res, plane(aspect_index(ab), range.mip_base), true);
                        let (a, b) = Self::split(v, range.layer_base as u64, range.layer_end());
                        for s in &mut v[a..b] {
                            s.content = Content::Destroyed;
                        }
                    }
                }
                _ => {}
            }
        }
    }

    // ------------------------------------------------------------------ ops

    fn op(
        &mut self,
        input: &PlanInput,
        node: &Node,
        pass: Option<&PassInfo>,
        oi: u32,
        nid: u64,
        rep: &mut CheckReport,
    ) {
        let op = input.ops[oi as usize];
        let gop = self.op_base + oi as u64;
        match op.kind {
            OpKind::Sync(k) => {
                if k.is_title_barrier() && self.wildcard == WildcardOrdering::TitleSyncPoints {
                    self.epoch += 1;
                }
                return;
            }
            OpKind::Define { res, layout, init } => {
                if let Some(k) = self.predefined.iter().position(|&r| r == res) {
                    // Already applied at the node start.
                    self.predefined.swap_remove(k);
                    return;
                }
                self.defaults.insert(res, (layout, init));
                let keys: Vec<_> = self
                    .tracks
                    .range((res, 0)..=(res, u8::MAX))
                    .map(|(k, _)| *k)
                    .collect();
                for k in keys {
                    let image = k.1 != BUFFER_PLANE;
                    let l = if image { layout } else { Layout::Undefined };
                    let init = init && (!image || l != Layout::Undefined);
                    self.tracks.insert(k, vec![CSeg::new(l, init)]);
                }
                return;
            }
            OpKind::Retire { res } => {
                self.defaults.remove(&res);
                let keys: Vec<_> = self
                    .tracks
                    .range((res, 0)..=(res, u8::MAX))
                    .map(|(k, _)| *k)
                    .collect();
                for k in keys {
                    self.tracks.remove(&k);
                }
                return;
            }
            _ => {}
        }
        // Node kind rules.
        let kind_ok = match op.kind {
            OpKind::Draw { .. } => {
                node.kind == NodeKind::Pass
                    || (node.kind == NodeKind::Empty
                        && node.safe == Some(SafeReason::InvalidTarget))
            }
            OpKind::Dispatch { .. } | OpKind::Copy => node.kind == NodeKind::Group,
            OpKind::Clear { .. } => matches!(node.kind, NodeKind::Group | NodeKind::Pass),
            OpKind::Present => node.kind == NodeKind::Present,
            _ => true,
        };
        if !kind_ok {
            self.violate(
                ViolationKind::NodeKind,
                0,
                format!("{:?} in a {:?} node", op.kind, node.kind),
            );
            return;
        }
        if node.kind == NodeKind::Empty {
            return; // dropped draw (invalid target)
        }
        let fb = op.flags & op_flags::FEEDBACK != 0 || node.safe.is_some();
        let atts = pass.map(Self::pass_atts).unwrap_or_default();
        // In-pass clear: an attachment write (or the folded load op itself).
        if let (OpKind::Clear { .. }, Some(p)) = (op.kind, pass) {
            let acc = input.op_accesses(&op);
            let hit = match (acc.len(), acc.first()) {
                (1, Some(a)) => atts
                    .iter()
                    .find(|x| {
                        Range::Image(x.1) == a.range && x.0 == a.res && x.3 != AttachRole::Resolve
                    })
                    .copied(),
                _ => None,
            };
            let Some((res, range, _l, role, load, _)) = hit else {
                self.violate(
                    ViolationKind::ClearMismatch,
                    0,
                    "clear in a pass is not an attachment of it",
                );
                return;
            };
            let _ = p;
            if load == (LoadOp::Clear { op: oi }) {
                return;
            }
            if role == AttachRole::DepthRo {
                self.violate(
                    ViolationKind::ClearMismatch,
                    res,
                    "clear of a read-only depth attachment",
                );
                return;
            }
            let sem = attach_sem(role);
            let a = CAcc {
                stage: sem.stage,
                access: sem.access & access::WRITES,
                read: false,
                write: true,
                attach: Some(role),
                usage: Usage::Storage,
                aspect: 0,
                fb,
                load_or_store: false,
                cpu: false,
            };
            self.image_access(res, &range, a, nid, rep, &[]);
            return;
        }
        if let (OpKind::Draw { target, .. }, Some(p)) = (op.kind, pass) {
            let same = target == p.target
                || input.targets.get(target as usize) == input.targets.get(p.target as usize);
            if !same {
                self.violate(
                    ViolationKind::PassTarget,
                    0,
                    "draw target differs from its pass",
                );
                return;
            }
        }
        // Build the op's accesses; check all against the pre-op state, then update.
        let mut list: Vec<(ResourceId, Range, CAcc)> = Vec::new();
        let mut wild_r = 0u16;
        let mut wild_w = 0u16;
        let mut heap = 0u16;
        for a in input.op_accesses(&op) {
            let Some(sem) = access_sem(&op.kind, a) else {
                if node.safe.is_none() {
                    self.violate(
                        ViolationKind::InvalidAccessInFastLane,
                        a.res,
                        "malformed access outside the safe lane",
                    );
                }
                continue;
            };
            match a.range {
                Range::Memory => {
                    if sem.read {
                        wild_r |= sem.stage;
                    }
                    if sem.write {
                        wild_w |= sem.stage;
                    }
                }
                Range::ImageHeap => heap |= sem.stage,
                _ => list.push((
                    a.res,
                    a.range,
                    CAcc {
                        stage: sem.stage,
                        access: sem.access,
                        read: sem.read,
                        write: sem.write,
                        attach: None,
                        usage: a.usage,
                        aspect: 0,
                        fb,
                        load_or_store: false,
                        cpu: a.flags & access_flags::CPU_ONLY != 0 && !sem.write,
                    },
                )),
            }
        }
        if node.safe == Some(SafeReason::UnknownAccess) {
            wild_r |= stage::ALL;
            wild_w |= stage::ALL;
        }
        if let OpKind::Draw { depth, .. } = op.kind {
            for &(res, range, layout, role, _, _) in &atts {
                let role = match role {
                    AttachRole::Resolve => continue,
                    AttachRole::Color => AttachRole::Color,
                    _ => match depth {
                        DepthUse::None => continue,
                        DepthUse::ReadOnly => AttachRole::DepthRo,
                        DepthUse::ReadWrite => AttachRole::DepthRw,
                    },
                };
                if !attach_layout_ok(role, layout) {
                    self.violate(
                        ViolationKind::PassLayout,
                        res,
                        format!("draw uses {role:?} in a {layout:?} attachment"),
                    );
                }
                let sem = attach_sem(role);
                list.push((
                    res,
                    Range::Image(range),
                    CAcc {
                        stage: sem.stage,
                        access: sem.access,
                        read: sem.read,
                        write: sem.write,
                        attach: Some(role),
                        usage: Usage::Storage,
                        aspect: 0,
                        fb,
                        load_or_store: false,
                        cpu: false,
                    },
                ));
            }
        }
        let own: Vec<(ResourceId, u8)> = atts
            .iter()
            .flat_map(|x| {
                aspect_bits(x.1.aspects).map(move |ab| (x.0, plane(aspect_index(ab), x.1.mip_base)))
            })
            .collect();
        // Check phase.
        for &(res, range, acc) in &list {
            rep.accesses_checked += 1;
            match range {
                Range::Buffer { offset, len } => {
                    self.buffer_check(res, offset, offset.saturating_add(len), acc, nid, gop)
                }
                Range::Image(r) => self.image_check(res, &r, acc, nid, gop),
                _ => {}
            }
        }
        if wild_r | wild_w != 0 {
            self.wild_check(wild_r, wild_w, gop);
        }
        if heap != 0 {
            self.heap_check(heap, &own, gop);
        }
        // Update phase: writes first, then reads.
        for writes in [true, false] {
            for &(res, range, acc) in &list {
                if acc.write != writes {
                    continue;
                }
                match range {
                    Range::Buffer { offset, len } => self.update(
                        res,
                        BUFFER_PLANE,
                        false,
                        offset,
                        offset.saturating_add(len),
                        acc,
                        nid,
                        gop,
                    ),
                    Range::Image(r) => {
                        for ab in aspect_bits(r.aspects) {
                            for mip in r.mip_base..r.mip_base + r.mip_count {
                                self.update(
                                    res,
                                    plane(aspect_index(ab), mip),
                                    true,
                                    r.layer_base as u64,
                                    r.layer_end(),
                                    acc,
                                    nid,
                                    gop,
                                );
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        let epoch = self.epoch;
        if wild_w != 0 {
            self.wild_w.push(CWrite {
                stage: wild_w,
                access: access::STORAGE_WRITE,
                node: nid,
                op: gop,
                epoch,
                attach: false,
                fb: false,
                avail: false,
                ordered: 0,
                vis: [0; stage::COUNT],
            });
        }
        add_reads(
            &mut self.wild_r,
            wild_r,
            nid,
            gop,
            epoch,
            false,
            false,
            false,
        );
        add_reads(&mut self.heap_r, heap, nid, gop, epoch, false, false, false);
        for i in stage_indices(heap) {
            for e in &mut self.heap_ep[i] {
                *e = (*e).min(epoch);
            }
        }
    }

    fn image_access(
        &mut self,
        res: ResourceId,
        r: &ImageRange,
        acc: CAcc,
        nid: u64,
        rep: &mut CheckReport,
        _own: &[(ResourceId, u8)],
    ) {
        rep.accesses_checked += 1;
        let gop = self.op_base + self.cur_op as u64;
        let gop = if acc.load_or_store { u64::MAX - 1 } else { gop };
        self.image_check(res, r, acc, nid, gop);
        for ab in aspect_bits(r.aspects) {
            for mip in r.mip_base..r.mip_base + r.mip_count {
                self.update(
                    res,
                    plane(aspect_index(ab), mip),
                    true,
                    r.layer_base as u64,
                    r.layer_end(),
                    acc,
                    nid,
                    gop,
                );
            }
        }
    }

    fn image_check(&mut self, res: ResourceId, r: &ImageRange, acc: CAcc, nid: u64, gop: u64) {
        for ab in aspect_bits(r.aspects) {
            for mip in r.mip_base..r.mip_base + r.mip_count {
                let mut a2 = acc;
                a2.aspect = ab;
                self.seg_check(
                    res,
                    plane(aspect_index(ab), mip),
                    true,
                    r.layer_base as u64,
                    r.layer_end(),
                    a2,
                    nid,
                    gop,
                );
            }
        }
        if acc.write {
            // WAR against image-heap reads. With trust, a storage write of the heap reads'
            // title epoch needs no ordering (the title cannot have sampled, through the heap,
            // an image it writes concurrently without a barrier); attachment writes always do.
            let mut bad = false;
            let same_epoch_ok = self.trust && acc.attach.is_none();
            for (i, rd) in self.heap_r.iter().enumerate() {
                let last = i < stage::COUNT;
                if !rd.present
                    || (last && (rd.op == gop || (acc.attach.is_some() && rd.node_min == nid)))
                    || (same_epoch_ok && rd.epoch_min == self.epoch)
                {
                    continue;
                }
                if rd.ordered & acc.stage != acc.stage {
                    bad = true;
                }
            }
            if bad && same_epoch_ok {
                // Every heap read not ordered before the write's stages is of its epoch?
                let e = self.epoch;
                bad = !(0..stage::COUNT).all(|i| {
                    stage_indices(acc.stage)
                        .all(|d| matches!(self.heap_ep[i][d], u64::MAX) || self.heap_ep[i][d] == e)
                });
            }
            if bad {
                self.violate(
                    ViolationKind::Heap,
                    res,
                    "image write not ordered after image-heap reads",
                );
            }
        }
    }

    fn buffer_check(&mut self, res: ResourceId, lo: u64, hi: u64, acc: CAcc, nid: u64, gop: u64) {
        self.seg_check(res, BUFFER_PLANE, false, lo, hi, acc, nid, gop);
        if acc.cpu {
            return;
        }
        // Against wildcard history (only across epochs).
        let e = self.epoch;
        let mut bad = None;
        for w in &self.wild_w {
            if w.op != gop && w.epoch < e && !covered(&w.vis, acc.stage, acc.access) {
                bad = Some("buffer access does not see an earlier wildcard write");
            }
        }
        if acc.write {
            for rd in &self.wild_r {
                if rd.present
                    && rd.op != gop
                    && rd.epoch_min < e
                    && rd.ordered & acc.stage != acc.stage
                {
                    bad = Some("buffer write not ordered after an earlier wildcard read");
                }
            }
        }
        if let Some(d) = bad {
            self.violate(ViolationKind::Wildcard, res, d);
        }
    }

    fn wild_check(&mut self, wr: u16, ww: u16, gop: u64) {
        let e = self.epoch;
        let st = wr | ww;
        let mut acc = 0;
        if wr != 0 {
            acc |= access::STORAGE_READ;
        }
        if ww != 0 {
            acc |= access::STORAGE_WRITE;
        }
        let mut bad: Option<(ResourceId, &'static str)> = None;
        for &(res, pl) in &self.pending {
            if pl != BUFFER_PLANE {
                continue;
            }
            let Some(v) = self.tracks.get(&(res, pl)) else {
                continue;
            };
            for s in v {
                if let Some(w) = &s.w {
                    if w.op != gop && w.epoch < e && !covered(&w.vis, st, acc) {
                        bad = Some((res, "wildcard access does not see an earlier buffer write"));
                    }
                }
                if ww != 0 {
                    for rd in &s.r {
                        if rd.present
                            && !rd.cpu
                            && rd.op != gop
                            && rd.epoch_min < e
                            && rd.ordered & ww != ww
                        {
                            bad = Some((
                                res,
                                "wildcard write not ordered after an earlier buffer read",
                            ));
                        }
                    }
                }
            }
        }
        for w in &self.wild_w {
            if w.op != gop && w.epoch < e && !covered(&w.vis, st, acc) {
                bad = Some((0, "wildcard access does not see an earlier wildcard write"));
            }
        }
        if ww != 0 {
            for rd in &self.wild_r {
                if rd.present && rd.op != gop && rd.epoch_min < e && rd.ordered & ww != ww {
                    bad = Some((
                        0,
                        "wildcard write not ordered after an earlier wildcard read",
                    ));
                }
            }
        }
        if let Some((r, d)) = bad {
            self.violate(ViolationKind::Wildcard, r, d);
        }
    }

    fn heap_check(&mut self, st: u16, own: &[(ResourceId, u8)], gop: u64) {
        let mut bad: Option<(ResourceId, String)> = None;
        for (&(res, pl), v) in &self.tracks {
            if pl == BUFFER_PLANE || own.contains(&(res, pl)) {
                continue;
            }
            let ab = match pl / MAX_MIPS {
                0 => aspect::COLOR,
                1 => aspect::DEPTH,
                _ => aspect::STENCIL,
            };
            for s in v {
                // Never-touched layers (possibly beyond the image's real extent) are not read.
                if s.lo >= MAX_LAYERS as u64
                    || (s.layout == Layout::Undefined
                        && s.content != Content::Valid
                        && s.w.is_none())
                {
                    continue;
                }
                if !sampleable(s.layout, ab) {
                    bad = Some((res, format!("image-heap read with image in {:?}", s.layout)));
                }
                if let Some(w) = &s.w {
                    // A layout transition of contents never written carries no data.
                    let empty_transition = w.op == u64::MAX && s.content != Content::Valid;
                    // With trust, a storage write of the same title epoch need not be seen
                    // (as for known accesses; attachment and transition writes always).
                    let same_epoch =
                        self.trust && w.epoch == self.epoch && !w.attach && w.op != u64::MAX;
                    if w.op != gop
                        && !empty_transition
                        && !same_epoch
                        && !covered(&w.vis, st, access::SAMPLED_READ)
                    {
                        bad = Some((res, "image-heap read does not see a write".into()));
                    }
                }
            }
        }
        if let Some((r, d)) = bad {
            self.violate(ViolationKind::Heap, r, d);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn seg_check(
        &mut self,
        res: ResourceId,
        pl: u8,
        image: bool,
        lo: u64,
        hi: u64,
        acc: CAcc,
        nid: u64,
        gop: u64,
    ) {
        let mut errs: Vec<(ViolationKind, String)> = Vec::new();
        let (trust, epoch) = (self.trust, self.epoch);
        let v = self.segs(res, pl, image);
        let a = v.partition_point(|s| s.hi <= lo);
        for s in v[a..].iter().take_while(|s| s.lo < hi) {
            if image {
                let ok = match acc.attach {
                    Some(role) => attach_layout_ok(role, s.layout),
                    None => layout_ok(acc.usage, acc.aspect, s.layout, acc.fb),
                };
                if !ok {
                    errs.push((
                        ViolationKind::LayoutMismatch,
                        format!("{:?} access in {:?} (plane {pl})", acc.usage, s.layout),
                    ));
                }
            }
            if acc.read && s.content == Content::Destroyed {
                errs.push((
                    ViolationKind::ContentDestroyed,
                    "read of discarded contents".into(),
                ));
            }
            let fb_layout = matches!(s.layout, Layout::FeedbackLoop | Layout::General);
            if let Some(w) = &s.w {
                let same_op = (w.op == gop && gop != u64::MAX - 1)
                    || (trust && w.epoch == epoch && !w.attach && w.op != u64::MAX);
                let raster = w.attach && acc.attach.is_some() && w.node == nid;
                let feedback = w.node == nid
                    && fb_layout
                    && (w.attach || w.fb)
                    && (acc.attach.is_some() || acc.fb)
                    && (w.fb || acc.fb);
                if !same_op && !raster && !feedback && !covered(&w.vis, acc.stage, acc.access) {
                    let k = if acc.write {
                        ViolationKind::WriteUnordered
                    } else {
                        ViolationKind::ReadNotVisible
                    };
                    errs.push((k, format!("stage {:#x} access {:#x} after write stage {:#x} (plane {pl}, layers {}..{})", acc.stage, acc.access, w.stage, s.lo, s.hi)));
                }
            }
            if acc.write {
                for (i, rd) in s.r.iter().enumerate() {
                    let last = i < stage::COUNT;
                    if !rd.present || (last && rd.op == gop && gop != u64::MAX - 1) {
                        continue;
                    }
                    if trust && rd.epoch_min == epoch {
                        continue;
                    }
                    let raster = last && rd.attach && acc.attach.is_some() && rd.node_min == nid;
                    let feedback = last
                        && rd.node_min == nid
                        && fb_layout
                        && (rd.attach || rd.fb)
                        && (acc.attach.is_some() || acc.fb)
                        && (rd.fb || acc.fb);
                    if !raster && !feedback && rd.ordered & acc.stage != acc.stage {
                        errs.push((
                            ViolationKind::WarUnordered,
                            format!("write stage {:#x} not after read (plane {pl})", acc.stage),
                        ));
                    }
                }
            }
        }
        for (k, d) in errs {
            self.violate(k, res, d);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn update(
        &mut self,
        res: ResourceId,
        pl: u8,
        image: bool,
        lo: u64,
        hi: u64,
        acc: CAcc,
        nid: u64,
        gop: u64,
    ) {
        let epoch = self.epoch;
        let trust = self.trust;
        self.pending.insert((res, pl));
        let v = self.segs(res, pl, image);
        let (a, b) = Self::split(v, lo, hi);
        for s in &mut v[a..b] {
            if acc.write {
                s.content = Content::Valid;
                // A same-epoch earlier write not visible to this one stays pending with it.
                let (mut stage_m, mut access_m) = (acc.stage, acc.access & access::WRITES);
                if let Some(w) = &s.w
                    && trust
                    && w.epoch == epoch
                    && !w.attach
                    && w.op != u64::MAX
                    && !covered(&w.vis, acc.stage, acc.access)
                {
                    stage_m |= w.stage;
                    access_m |= w.access;
                }
                let kept = if trust {
                    let mut r = s.r;
                    for rd in r.iter_mut() {
                        if rd.present && rd.ordered & acc.stage == acc.stage {
                            *rd = CRead::default();
                        }
                    }
                    r
                } else {
                    [CRead::default(); RN]
                };
                s.w = Some(CWrite {
                    stage: stage_m,
                    access: access_m,
                    node: nid,
                    op: gop,
                    epoch,
                    attach: acc.attach.is_some(),
                    fb: acc.fb,
                    avail: false,
                    ordered: 0,
                    vis: [0; stage::COUNT],
                });
                s.r = kept;
            } else if acc.read {
                add_reads(
                    &mut s.r,
                    acc.stage,
                    nid,
                    gop,
                    epoch,
                    acc.attach.is_some(),
                    acc.fb,
                    acc.cpu,
                );
            }
        }
    }
}

fn merge_read(into: &mut CRead, r: &CRead) {
    if !r.present {
        return;
    }
    if !into.present {
        *into = *r;
        return;
    }
    into.ordered &= r.ordered;
    into.node = into.node.max(r.node);
    into.node_min = into.node_min.min(r.node_min);
    into.epoch_min = into.epoch_min.min(r.epoch_min);
    if into.op != r.op {
        into.op = MIXED_OP;
    }
    into.attach &= r.attach;
    into.fb &= r.fb;
    into.cpu &= r.cpu;
}

#[allow(clippy::too_many_arguments)]
fn add_reads(
    r: &mut Reads,
    st: u16,
    nid: u64,
    gop: u64,
    epoch: u64,
    attach: bool,
    fb: bool,
    cpu: bool,
) {
    for i in stage_indices(st) {
        let fresh = CRead {
            present: true,
            node: nid,
            node_min: nid,
            op: gop,
            epoch_min: epoch,
            attach,
            fb,
            cpu,
            ordered: 0,
        };
        let last = r[i];
        if last.present && last.node_min == nid {
            merge_read(&mut r[i], &fresh);
        } else {
            let (lo, hi) = r.split_at_mut(stage::COUNT);
            merge_read(&mut hi[i], &last);
            lo[i] = fresh;
        }
        // Fully ordered earlier reads need no record.
        if r[stage::COUNT + i].present && r[stage::COUNT + i].ordered == stage::ALL {
            r[stage::COUNT + i] = CRead::default();
        }
    }
}
