//! The order-dependent part of the post-pass reduced to compact per-op facts, and the parallel
//! output phase.
//!
//! The parallel phase computes per op what does not depend on earlier ops ([`crate::work::PostFacts`]:
//! canonical accesses and bases, canonical clipped writes, per load the GPU-page filter and the
//! GPU-written set of the batch start). The serial sweep ([`crate::stage::ResolveStage`]) keeps
//! only what depends on the ops before it in release order (zero work, image-heap / row replay,
//! serial redos, code-hash inserts, the CPU-owned pages) and appends each emitted op's writes to a
//! list. [`WriteIndex`] then answers, for any range, the first emitted op that writes it, so the
//! GPU dependence of every op (a load overlapping a write of an EARLIER op of the batch, or the set
//! of the batch start) is decided in parallel, and the output is emitted in parallel
//! ([`emit_op`] into per-thread segments, [`rebase`], then one concatenation).

use crate::work::{StageMark, WorkOp, load_flag};
use psvi_ir::resolved::{
    CanonBase, CanonRange, GuestRange, IndirectArgs, ResolvedKind, ResolvedOp, ResolvedSegment,
    ShaderWork,
};
use psvi_ir::{OpId, SnapshotId, Span32};

/// For every byte range: the smallest writer order among the batch's writes covering it.
///
/// Built once per batch from the writes in emission order: the write endpoints cut the address
/// space into elementary segments, each painted with its first writer (union-find skip over
/// painted segments), then a minimum segment tree.
#[derive(Default)]
pub struct WriteIndex {
    coords: Vec<u64>,
    tree: Vec<u32>,
    m: usize,
    next: Vec<u32>,
}

impl WriteIndex {
    /// `writes`: canonical `(start, end, order)` with non-decreasing `order`, `start < end`.
    pub fn build(&mut self, writes: &[(u64, u64, u32)]) {
        self.coords.clear();
        for &(s, e, _) in writes {
            self.coords.push(s);
            self.coords.push(e);
        }
        self.coords.sort_unstable();
        self.coords.dedup();
        self.m = self.coords.len().saturating_sub(1);
        let m = self.m;
        self.tree.clear();
        self.tree.resize(2 * m, u32::MAX);
        if m == 0 {
            return;
        }
        self.next.clear();
        self.next.extend(0..=m as u32);
        for &(s, e, ord) in writes {
            let i = self.coords.partition_point(|&c| c < s);
            let j = self.coords.partition_point(|&c| c < e);
            let mut x = find(&mut self.next, i);
            while x < j {
                self.tree[m + x] = ord;
                self.next[x] = x as u32 + 1;
                x = find(&mut self.next, x + 1);
            }
        }
        for i in (1..m).rev() {
            self.tree[i] = self.tree[2 * i].min(self.tree[2 * i + 1]);
        }
    }

    pub fn is_empty(&self) -> bool {
        self.m == 0
    }

    /// Smallest writer order of a write overlapping `[a, a + n)` (`u32::MAX`: none).
    pub fn first_writer(&self, a: u64, n: u64) -> u32 {
        let m = self.m;
        if m == 0 || n == 0 {
            return u32::MAX;
        }
        let b = a.saturating_add(n);
        // Segments x = [coords[x], coords[x + 1]) with coords[x] < b and coords[x + 1] > a.
        let lo = self.coords.partition_point(|&c| c <= a).saturating_sub(1);
        let hi = self.coords.partition_point(|&c| c < b).min(m);
        if lo >= hi {
            return u32::MAX;
        }
        let (mut l, mut r) = (lo + m, hi + m);
        let mut best = u32::MAX;
        while l < r {
            if l & 1 == 1 {
                best = best.min(self.tree[l]);
                l += 1;
            }
            if r & 1 == 1 {
                r -= 1;
                best = best.min(self.tree[r]);
            }
            l >>= 1;
            r >>= 1;
        }
        best
    }

    /// The union of all writes as disjoint ranges `(start, end)`, touching ranges merged.
    pub fn union(&self, mut f: impl FnMut(u64, u64)) {
        let m = self.m;
        let mut cur: Option<(u64, u64)> = None;
        for x in 0..m {
            if self.tree[m + x] == u32::MAX {
                continue;
            }
            let (s, e) = (self.coords[x], self.coords[x + 1]);
            match &mut cur {
                Some(c) if c.1 == s => c.1 = e,
                Some(c) => {
                    f(c.0, c.1);
                    *c = (s, e);
                }
                None => cur = Some((s, e)),
            }
        }
        if let Some(c) = cur {
            f(c.0, c.1);
        }
    }
}

fn find(next: &mut [u32], mut x: usize) -> usize {
    let mut root = x;
    while next[root] as usize != root {
        root = next[root] as usize;
    }
    while next[x] as usize != root {
        let n = next[x] as usize;
        next[x] = root as u32;
        x = n;
    }
    root
}

/// Read-only view of one worker's batch output (shared by the output threads).
#[derive(Clone, Copy)]
pub struct View<'a> {
    pub arena: &'a ResolvedSegment,
    pub ops: &'a [WorkOp],
    pub marks: &'a [StageMark],
    pub loads: &'a [GuestRange],
    pub load_flags: &'a [u8],
    pub canon: &'a [CanonRange],
    pub bases: &'a [CanonBase],
}

/// One emitted op as the serial sweep decided it.
#[derive(Clone, Copy, Debug)]
pub struct Emit {
    /// Item index in the batch.
    pub item: u32,
    /// Worker and op index in that worker.
    pub wi: u16,
    pub oi: u32,
    /// Emission order (writer order in the [`WriteIndex`]).
    pub order: u32,
    pub id: OpId,
    pub packet: u64,
    pub snapshot: SnapshotId,
}

/// The GPU dependence of an emitted op: a load (inside the GPU-page filter) overlaps the
/// GPU-written set of the batch start or a write of an earlier emitted op. `gpu_loads`
/// receives those loads (guest ranges, walk order) when given.
pub fn gpu_dependence(
    v: &View<'_>,
    o: &WorkOp,
    order: u32,
    index: &WriteIndex,
    aliases: Option<&psvi_ir::alias::AliasMap>,
    scratch: &mut Vec<(u64, u64)>,
    mut gpu_loads: Option<&mut Vec<GuestRange>>,
) -> bool {
    let mut dep = false;
    for mk in o.marks.get(v.marks) {
        let s = mk.loads.start as usize;
        for (i, r) in mk.loads.get(v.loads).iter().enumerate() {
            let f = v.load_flags.get(s + i).copied().unwrap_or(0);
            if f & load_flag::IN_GPU_PAGES == 0 {
                continue;
            }
            let hit = f & load_flag::DIRTY_AT_START != 0
                || (!index.is_empty() && {
                    match aliases {
                        Some(m) if m.may_alias(r.address, r.bytes) => {
                            scratch.clear();
                            m.canonical(r.address, r.bytes, scratch);
                            scratch.iter().any(|&(a, n)| index.first_writer(a, n) < order)
                        }
                        _ => index.first_writer(r.address, r.bytes) < order,
                    }
                });
            if hit {
                dep = true;
                match gpu_loads.as_deref_mut() {
                    Some(g) => g.push(*r),
                    None => return true,
                }
            }
        }
    }
    dep
}

/// [`gpu_dependence`] against the known write ranges only (no wildcard): `index` is the batch's
/// write index without wildcard pieces, the batch start's ranges-only view is the
/// [`load_flag::RANGE_DIRTY_AT_START`] flag. Diagnostic split of the flag (an op flagged by
/// [`gpu_dependence`] for which this is false is flagged only by a device-address wildcard).
pub fn range_dependence(
    v: &View<'_>,
    o: &WorkOp,
    order: u32,
    index: &WriteIndex,
    aliases: Option<&psvi_ir::alias::AliasMap>,
    scratch: &mut Vec<(u64, u64)>,
) -> bool {
    for mk in o.marks.get(v.marks) {
        let s = mk.loads.start as usize;
        for (i, r) in mk.loads.get(v.loads).iter().enumerate() {
            let f = v.load_flags.get(s + i).copied().unwrap_or(0);
            if f & load_flag::IN_GPU_PAGES == 0 {
                continue;
            }
            let hit = f & load_flag::RANGE_DIRTY_AT_START != 0
                || (!index.is_empty() && {
                    match aliases {
                        Some(m) if m.may_alias(r.address, r.bytes) => {
                            scratch.clear();
                            m.canonical(r.address, r.bytes, scratch);
                            scratch.iter().any(|&(a, n)| index.first_writer(a, n) < order)
                        }
                        _ => index.first_writer(r.address, r.bytes) < order,
                    }
                });
            if hit {
                return true;
            }
        }
    }
    false
}

/// Every load of an emitted op's walk inside the GPU-page filter (guest ranges, walk order),
/// appended to `out`: the loads [`gpu_dependence`] judges, hit or not.
pub fn walk_loads(v: &View<'_>, o: &WorkOp, out: &mut Vec<GuestRange>) {
    for mk in o.marks.get(v.marks) {
        let s = mk.loads.start as usize;
        for (i, r) in mk.loads.get(v.loads).iter().enumerate() {
            if v.load_flags.get(s + i).copied().unwrap_or(0) & load_flag::IN_GPU_PAGES != 0 {
                out.push(*r);
            }
        }
    }
}

/// Appends one op to `out` exactly as the serial post-pass did (stages with their tables,
/// accesses, canonical data, draw state, reasons). `uploads_len`: the output's upload count
/// (resolve emits none; ops carry an empty span there).
#[allow(clippy::too_many_arguments)]
pub fn emit_op(
    out: &mut ResolvedSegment,
    v: &View<'_>,
    o: &WorkOp,
    e: &Emit,
    gpu_dependent: bool,
    alias_generation: Option<u64>,
    uploads_len: u32,
) {
    let a = v.arena;
    let stages_before = out.stages.len();
    for sb in o.stages.get(&a.stages) {
        crate::merge::append_stage(out, a, sb);
    }
    let acc_before = out.accesses.len();
    for m in o.marks.get(v.marks) {
        out.accesses.extend_from_slice(m.accesses.get(&a.accesses));
    }
    if let Some(ai) = o.args_access {
        out.accesses.push(a.accesses[ai as usize]);
    }
    if let Some(g) = alias_generation {
        out.alias_generation = g;
        out.canon.extend(o.canon.get(v.canon).iter().map(|c| CanonRange {
            access: acc_before as u32 + c.access,
            range: c.range,
        }));
        for b in o.bases.get(v.bases) {
            out.push_canon_base(b.address, b.canonical);
        }
    }
    let work = ShaderWork {
        snapshot: e.snapshot,
        stages: Span32::since(&out.stages, stages_before),
        accesses: Span32::since(&out.accesses, acc_before),
        uploads: Span32::new(uploads_len, 0),
        indirect: (o.indirect_args != 0).then_some(IndirectArgs {
            address: o.indirect_args,
            bytes: 12,
        }),
        targets: o.targets,
        state: o.state.map(|mut st| {
            st.colors = copy(&mut out.color_states, &a.color_states, st.colors);
            st.vertex_buffers = copy(&mut out.vertex_buffers, &a.vertex_buffers, st.vertex_buffers);
            st.vertex_resources = copy(&mut out.vertex_state, &a.vertex_state, st.vertex_resources);
            st.dynamic.viewports = copy(&mut out.viewports, &a.viewports, st.dynamic.viewports);
            st.dynamic.clip_planes = copy(&mut out.words, &a.words, st.dynamic.clip_planes);
            st
        }),
        gpu_dependent,
    };
    let kind = if o.dispatch {
        ResolvedKind::Dispatch(work)
    } else {
        ResolvedKind::Draw(work)
    };
    let before = out.reasons.len();
    out.reasons.extend_from_slice(o.reasons.get(&a.reasons));
    out.ops.push(ResolvedOp {
        id: e.id,
        packet: e.packet,
        kind,
        safe: out.reasons.get(before).copied(),
        reasons: Span32::since(&out.reasons, before),
    });
}

fn copy<T: Clone>(dst: &mut Vec<T>, src: &[T], s: Span32) -> Span32 {
    let before = dst.len();
    dst.extend_from_slice(s.get(src));
    Span32::since(dst, before)
}

/// Table lengths of a segment (the bases a per-thread segment is moved to).
#[derive(Clone, Copy, Debug, Default)]
pub struct Bases {
    pub ops: u32,
    pub stages: u32,
    pub accesses: u32,
    pub buffers: u32,
    pub images: u32,
    pub samplers: u32,
    pub vertex_resources: u32,
    pub heap: u32,
    pub heap_kinds: u32,
    pub color_states: u32,
    pub vertex_buffers: u32,
    pub vertex_state: u32,
    pub viewports: u32,
    pub words: u32,
    pub bytes: u32,
    pub reasons: u32,
    pub canon: u32,
}

impl Bases {
    pub fn of(s: &ResolvedSegment) -> Self {
        Self {
            ops: s.ops.len() as u32,
            stages: s.stages.len() as u32,
            accesses: s.accesses.len() as u32,
            buffers: s.buffers.len() as u32,
            images: s.images.len() as u32,
            samplers: s.samplers.len() as u32,
            vertex_resources: s.vertex_resources.len() as u32,
            heap: s.heap.len() as u32,
            heap_kinds: s.heap_kinds.len() as u32,
            color_states: s.color_states.len() as u32,
            vertex_buffers: s.vertex_buffers.len() as u32,
            vertex_state: s.vertex_state.len() as u32,
            viewports: s.viewports.len() as u32,
            words: s.words.len() as u32,
            bytes: s.bytes.len() as u32,
            reasons: s.reasons.len() as u32,
            canon: s.canon.len() as u32,
        }
    }

    pub fn plus(self, o: Self) -> Self {
        Self {
            ops: self.ops + o.ops,
            stages: self.stages + o.stages,
            accesses: self.accesses + o.accesses,
            buffers: self.buffers + o.buffers,
            images: self.images + o.images,
            samplers: self.samplers + o.samplers,
            vertex_resources: self.vertex_resources + o.vertex_resources,
            heap: self.heap + o.heap,
            heap_kinds: self.heap_kinds + o.heap_kinds,
            color_states: self.color_states + o.color_states,
            vertex_buffers: self.vertex_buffers + o.vertex_buffers,
            vertex_state: self.vertex_state + o.vertex_state,
            viewports: self.viewports + o.viewports,
            words: self.words + o.words,
            bytes: self.bytes + o.bytes,
            reasons: self.reasons + o.reasons,
            canon: self.canon + o.canon,
        }
    }
}

fn sh(s: &mut Span32, by: u32) {
    s.start += by;
}

/// Moves a per-thread segment's spans to the given table bases (it is then appended to the
/// output table by table). Upload spans stay (they are absolute and empty).
pub fn rebase(seg: &mut ResolvedSegment, b: &Bases) {
    for op in &mut seg.ops {
        sh(&mut op.reasons, b.reasons);
        if let ResolvedKind::Draw(w) | ResolvedKind::Dispatch(w) = &mut op.kind {
            sh(&mut w.stages, b.stages);
            sh(&mut w.accesses, b.accesses);
            if let Some(st) = &mut w.state {
                sh(&mut st.colors, b.color_states);
                sh(&mut st.vertex_buffers, b.vertex_buffers);
                sh(&mut st.vertex_resources, b.vertex_state);
                sh(&mut st.dynamic.viewports, b.viewports);
                sh(&mut st.dynamic.clip_planes, b.words);
            }
        }
    }
    for s in &mut seg.stages {
        sh(&mut s.module.specialization, b.bytes);
        sh(&mut s.user_data, b.words);
        sh(&mut s.flat_srt, b.words);
        sh(&mut s.buffers, b.buffers);
        sh(&mut s.images, b.images);
        sh(&mut s.samplers, b.samplers);
        sh(&mut s.vertex_resources, b.vertex_resources);
        sh(&mut s.heap, b.heap);
    }
    for h in &mut seg.heap {
        sh(&mut h.kinds, b.heap_kinds);
    }
    for c in &mut seg.canon {
        c.access += b.accesses;
    }
}

/// Appends a rebased per-thread segment to the output (canonical bases merged in order).
pub fn append_segment(out: &mut ResolvedSegment, s: &ResolvedSegment) {
    out.ops.extend_from_slice(&s.ops);
    out.stages.extend_from_slice(&s.stages);
    out.accesses.extend_from_slice(&s.accesses);
    out.buffers.extend_from_slice(&s.buffers);
    out.images.extend_from_slice(&s.images);
    out.samplers.extend_from_slice(&s.samplers);
    out.vertex_resources.extend_from_slice(&s.vertex_resources);
    out.heap.extend_from_slice(&s.heap);
    out.heap_kinds.extend_from_slice(&s.heap_kinds);
    out.color_states.extend_from_slice(&s.color_states);
    out.vertex_buffers.extend_from_slice(&s.vertex_buffers);
    out.vertex_state.extend_from_slice(&s.vertex_state);
    out.viewports.extend_from_slice(&s.viewports);
    out.words.extend_from_slice(&s.words);
    out.bytes.extend_from_slice(&s.bytes);
    out.reasons.extend_from_slice(&s.reasons);
    out.canon.extend_from_slice(&s.canon);
    for b in &s.canon_bases {
        out.push_canon_base(b.address, b.canonical);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn first_writer_and_union() {
        let mut ix = WriteIndex::default();
        ix.build(&[(100, 200, 0), (150, 300, 1), (50, 60, 2), (300, 310, 3), (0, 1000, 4)]);
        assert_eq!(ix.first_writer(120, 4), 0);
        assert_eq!(ix.first_writer(250, 4), 1);
        assert_eq!(ix.first_writer(55, 1), 2);
        assert_eq!(ix.first_writer(60, 40), 4);
        assert_eq!(ix.first_writer(302, 100), 3);
        assert_eq!(ix.first_writer(1000, 10), u32::MAX);
        assert_eq!(ix.first_writer(0, 0), u32::MAX);
        let mut u = Vec::new();
        ix.union(|a, b| u.push((a, b)));
        assert_eq!(u, vec![(0, 1000)]);
        ix.build(&[(10, 20, 0), (20, 30, 1), (40, 50, 2)]);
        let mut u = Vec::new();
        ix.union(|a, b| u.push((a, b)));
        assert_eq!(u, vec![(10, 30), (40, 50)]);
        assert_eq!(ix.first_writer(30, 10), u32::MAX);
        assert_eq!(ix.first_writer(29, 12), 1);
        ix.build(&[]);
        assert_eq!(ix.first_writer(0, 100), u32::MAX);
    }

    #[test]
    fn first_writer_matches_a_linear_scan() {
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut rnd = |n: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed % n
        };
        for _ in 0..50 {
            let n = rnd(60) as u32;
            let w: Vec<(u64, u64, u32)> = (0..n)
                .map(|k| {
                    let s = rnd(2000);
                    (s, s + 1 + rnd(200), k)
                })
                .collect();
            let mut ix = WriteIndex::default();
            ix.build(&w);
            for _ in 0..200 {
                let a = rnd(2400);
                let len = 1 + rnd(100);
                let want = w
                    .iter()
                    .filter(|x| x.0 < a + len && x.1 > a)
                    .map(|x| x.2)
                    .min()
                    .unwrap_or(u32::MAX);
                assert_eq!(ix.first_writer(a, len), want);
            }
        }
    }
}
