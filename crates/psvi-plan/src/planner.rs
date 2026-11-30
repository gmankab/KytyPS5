//! The planner: one serial forward pass over the ops.
//!
//! State per tracked range (resource, plane, interval): current layout, the last write (stage,
//! access, node) with the (stage -> access) pairs it is already visible to, and the reads since
//! that write with the stages each is already ordered before. An op either joins the open node
//! (pass with the same target set, or a compute/transfer group) or closes it and opens a new
//! one. It may join only if none of its hazards has its source inside the open node: then every
//! barrier it needs can be hoisted to the node's single pre-barrier set. That is what merges
//! barriers per pass and batches independent dispatches.
//!
//! Wildcard accesses (unknown addresses through the page table) are not range-tracked. With
//! `WildcardOrdering::TitleSyncPoints` the title is trusted to be race-free between its own
//! barrier packets, so a wildcard hazard needs a barrier only across a title sync point; it is
//! then resolved by one full barrier. `Strict` puts a sync point after every op.
//!
//! Cost structure (most ops need nothing for most of their accesses):
//! - Resources are found through a dense id table and a per-resource plane array.
//! - An op that may join the open node leaves out reads that need nothing in it (no layout
//!   change, no barrier, no hazard with the node, read already recorded in the node): images
//!   through a per-resource memo (node, epoch, resource version), buffer reads through a memo
//!   that overlapping writes invalidate. An op that opens a node takes every access.
//! - The image-heap wildcard is not expanded over images: only heap-dirty images (pending
//!   write or a layout that does not allow sampling) and images the op itself transitions are
//!   visited, and only their segments that need a transition or a barrier become accesses.
//!   Heap reads are recorded globally (`heap_r_*`), not per range.
//! - A read on a track no write of the op touches is recorded in the same visit as its
//!   barrier work.

use crate::PlanError;
use crate::explain::{BarrierPart, Boundary, Explain, Hazard, HazardKind, Split};
use crate::fxmap::FxMap;
use crate::model::*;
use crate::plan::*;
use serde::{Deserialize, Serialize};

const NO_NODE: u64 = u64::MAX;
const BUFFER_PLANE: u8 = 255;
const NO_IDX: u32 = u32::MAX;

/// How wildcard (page-table) accesses are ordered.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum WildcardOrdering {
    /// Hazards involving a wildcard access need a barrier only across a title barrier packet
    /// (drain, partial flush, cache action, PFP sync, wait).
    TitleSyncPoints,
    /// Every op boundary counts as a sync point.
    Strict,
}

/// How hazards between KNOWN accesses (buffer ranges, images) are ordered.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum KnownOrdering {
    /// Every hazard is ordered (an access set is taken as exact).
    Always,
    /// A memory dependency (RAW / WAW / WAR) whose earlier access lies in the same title
    /// barrier epoch as the later one needs no barrier: the title runs such ops without a
    /// barrier on the console, where consecutive draws and dispatches overlap, so they cannot
    /// conflict. Access sets of the title are over-approximations (a whole bound buffer for a
    /// shader that writes a slice of it), and this is what keeps them from serialising
    /// independent work. Layout transitions, attachment writes and transition writes are
    /// always ordered. With `WildcardOrdering::Strict` every op is its own epoch (= `Always`).
    ///
    /// The same holds between image-heap wildcard reads and image storage writes (both
    /// directions): a heap read that is not ordered after a same-epoch write leaves the image
    /// heap-dirty, so a heap read of a later epoch orders after the write. Heap reads keep a
    /// layout that allows sampling (`General` stays `General`).
    TitleSyncPoints,
}

/// How the title's barrier packets are used.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum HintPolicy {
    /// Barriers are derived from access sets; hints only delimit wildcard epochs and are
    /// counted.
    Derive,
    /// Every hint group becomes a full barrier before the next GPU op (debug / bisect switch).
    Force,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Config {
    pub wildcard: WildcardOrdering,
    pub hints: HintPolicy,
    /// Cut a batch at a label once this many GPU ops are in it and no pass is open.
    pub cut_label_min_ops: u32,
    /// ... or at a label even inside a pass once this many GPU ops are in it.
    pub cut_force_ops: u32,
    /// Cut at the next node boundary without a label once this many GPU ops are in it.
    pub max_batch_ops: u32,
    /// Fold clears directly preceding a pass into its load ops.
    pub fold_clears: bool,
    /// Ordering of hazards between known accesses.
    pub known: KnownOrdering,
    /// Image-heap wildcard reads put every image they reach in the preferred sampled layout
    /// (`ShaderReadOnly` / `DepthReadOnly`), never keep `General`: for hosts whose heap
    /// descriptors name that layout. The op's own sampled reads in a heap-reading op too (the
    /// host's sampled descriptors name the preferred layout unless the op also writes the image).
    pub heap_preferred_layouts: bool,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            wildcard: WildcardOrdering::TitleSyncPoints,
            hints: HintPolicy::Derive,
            cut_label_min_ops: 500,
            cut_force_ops: 2000,
            max_batch_ops: 4000,
            fold_clears: true,
            known: KnownOrdering::Always,
            heap_preferred_layouts: false,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Seg {
    lo: u64,
    hi: u64,
    w_node: u64,
    r_node: u64,
    trans_node: u64,
    vis: [u16; stage::COUNT],
    r_ord: [u16; stage::COUNT],
    trans: u32,
    w_stage: u16,
    w_access: u16,
    r_stage: u16,
    layout: Layout,
    written: bool,
    w_attach: bool,
    w_pre: bool,
    /// Title barrier epoch of the last write / of the earliest read not yet ordered.
    w_epoch: u64,
    r_epoch: u64,
}

impl Seg {
    fn fresh(layout: Layout, written: bool) -> Seg {
        Seg {
            lo: 0,
            hi: u64::MAX,
            w_node: NO_NODE,
            r_node: NO_NODE,
            trans_node: NO_NODE,
            vis: [0; stage::COUNT],
            r_ord: [0; stage::COUNT],
            trans: NO_IDX,
            w_stage: 0,
            w_access: 0,
            r_stage: 0,
            layout,
            written,
            w_attach: false,
            w_pre: false,
            w_epoch: 0,
            r_epoch: 0,
        }
    }
    #[inline]
    fn same_state(&self, o: &Seg) -> bool {
        self.w_node == o.w_node
            && self.r_node == o.r_node
            && self.trans_node == o.trans_node
            && self.trans == o.trans
            && self.w_stage == o.w_stage
            && self.w_access == o.w_access
            && self.r_stage == o.r_stage
            && self.layout == o.layout
            && self.written == o.written
            && self.w_attach == o.w_attach
            && self.w_pre == o.w_pre
            && self.w_epoch == o.w_epoch
            && self.r_epoch == o.r_epoch
            && self.vis == o.vis
            && self.r_ord == o.r_ord
    }
    /// Apply a full barrier that sits at the start of node `full`.
    #[inline]
    fn norm(&mut self, full: u64) {
        if self.w_node != NO_NODE && self.w_node < full && self.vis != [access::ALL; stage::COUNT] {
            self.vis = [access::ALL; stage::COUNT];
        }
        if self.r_stage != 0 && self.r_node < full {
            self.r_ord = [stage::ALL; stage::COUNT];
        }
    }
}

#[inline]
fn covered(vis: &[u16; stage::COUNT], st: u16, acc: u16) -> bool {
    stage_indices(st).all(|s| vis[s] & acc == acc)
}

struct Track {
    res: ResourceId,
    /// Index of the resource entry (`Planner::res`).
    ridx: u32,
    plane: u8,
    image: bool,
    live: bool,
    dirty: bool,
    segs: SegList,
}

struct ResEntry {
    planes: Vec<(u8, u32)>,
    /// Track per image plane (`NO_IDX`: none yet; sized on first use), and the buffer track.
    ptrack: Vec<u32>,
    buf_track: u32,
    layout: Layout,
    init: bool,
    /// Bumped whenever a track of the resource changes (never reset, also across reuse).
    version: u64,
    /// The last image read signature found to need nothing (`Memo`), valid while `version`,
    /// node and epoch are unchanged.
    memo: Memo,
    /// `op_stamp` = op generation of the image accesses of the current op naming this resource.
    op_stamp: u32,
    /// The image accesses of the current op naming this resource are not all reads of one
    /// usage (`op_usage`).
    op_mixed: bool,
    op_usage: u8,
}

/// A buffer read signature that needs nothing in node `node`, epoch `epoch` (see `Memo`).
/// Only a write overlapping the range (or a Define / Retire of the buffer) can change that;
/// writes invalidate overlapping entries (`Planner::buf_memo_invalidate`).
#[derive(Clone, Copy, Default)]
struct BufMemo {
    valid: bool,
    res: ResourceId,
    lo: u64,
    hi: u64,
    node: u64,
    epoch: u64,
    stage: u16,
    access: u16,
}

const BUF_MEMO_SLOTS: usize = 1024;

/// A read signature of one resource that needs nothing in node `node`, epoch `epoch`, while
/// the resource generation is `version`: no barrier, no transition, no hazard with the open node,
/// and the read already recorded in the node.
#[derive(Clone, Copy, Default)]
struct Memo {
    node: u64,
    epoch: u64,
    version: u64,
    stage: u16,
    access: u16,
    usage: u8,
    heap: bool,
    aspects: u8,
    mip_lo: u8,
    mip_hi: u8,
    layer_lo: u16,
    layer_hi: u32,
}

/// Resource ids below this index a dense table; larger ids go through a hash map.
const DENSE_IDS: usize = 1 << 20;
/// Planes per image (aspect x mip).
const PLANES: usize = 3 * MAX_MIPS as usize;

#[derive(Clone, Copy, Debug)]
struct Sub {
    track: u32,
    res: ResourceId,
    lo: u64,
    hi: u64,
    stage: u16,
    access: u16,
    read: bool,
    write: bool,
    layout: Layout,
    image: bool,
    attach: bool,
    feedback_ok: bool,
    discard: bool,
    heap: bool,
    /// The read was recorded together with its phase-A work (`apply_inner`).
    fused: bool,
    usage: Usage,
    aspect: u8,
    mip: u8,
}

#[derive(Default, Clone, Copy)]
struct OpInfo {
    wild_r: u16,
    wild_w: u16,
    buf_r: u16,
    buf_w: u16,
    heap: u16,
    /// Stages of host-only (untracked) buffer reads.
    host_r: u16,
    image_write: bool,
    invalid: bool,
}

#[derive(Clone, Copy)]
struct PassState {
    target: u32,
    /// (res, aspect bit, mip, layer lo, layer hi, layout) of each attachment.
    att: [(ResourceId, u8, u8, u64, u64, Layout); 18],
    n: usize,
    depth_layout: Option<Layout>,
}

struct NodeBuild {
    kind: NodeKind,
    start: u32,
    gpu_ops: u32,
    pass: u32,
    safe: Option<SafeReason>,
    g: MemBarrier,
    full: bool,
    hint: bool,
}

#[derive(Default)]
struct Wild {
    cur_bw: u16,
    cur_br: u16,
    cur_ww: u16,
    cur_wr: u16,
    set_bw: u16,
    set_br: u16,
    set_ww: u16,
    set_wr: u16,
    cur_max: u64,
    set_max: u64,
    any_set: bool,
}

impl Wild {
    fn settle(&mut self) {
        self.set_bw |= self.cur_bw;
        self.set_br |= self.cur_br;
        self.set_ww |= self.cur_ww;
        self.set_wr |= self.cur_wr;
        if self.cur_bw | self.cur_br | self.cur_ww | self.cur_wr != 0 {
            self.set_max = if self.any_set {
                self.set_max.max(self.cur_max)
            } else {
                self.cur_max
            };
            self.any_set = true;
        }
        self.cur_bw = 0;
        self.cur_br = 0;
        self.cur_ww = 0;
        self.cur_wr = 0;
    }
    fn need_full(&self, i: &OpInfo) -> bool {
        let wild = i.wild_r | i.wild_w != 0;
        let mut need = false;
        if wild {
            need |= self.set_bw | self.set_ww != 0;
            need |= i.wild_w != 0 && self.set_br | self.set_wr != 0;
        }
        if i.buf_r | i.buf_w != 0 {
            need |= self.set_ww != 0;
            need |= i.buf_w != 0 && self.set_wr != 0;
        }
        need
    }
    fn full_at(&mut self, node: u64) {
        self.set_bw = 0;
        self.set_br = 0;
        self.set_ww = 0;
        self.set_wr = 0;
        self.any_set = false;
        if self.cur_max < node {
            self.cur_bw = 0;
            self.cur_br = 0;
            self.cur_ww = 0;
            self.cur_wr = 0;
        }
    }
}

/// Sizes of a planner's carried state ([`Planner::footprint`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Footprint {
    /// Live resources and allocated resource entries (retired entries are reused).
    pub resources: usize,
    pub resource_slots: usize,
    /// Length of the dense id table (ids below `DENSE_IDS`).
    pub dense_ids: usize,
    /// Live tracks (resource planes) and allocated track entries.
    pub tracks: usize,
    pub track_slots: usize,
    /// Segments of the live tracks.
    pub segments: usize,
    /// Free segment chunks kept for reuse.
    pub pooled_chunks: usize,
    pub heap_dirty: usize,
}

/// The planner context. Keeps tracking state across `plan` calls (layouts carry over frames).
pub struct Planner {
    cfg: Config,
    /// Resource id -> `res` index: dense table for ids below `DENSE_IDS`, map above.
    res_dense: Vec<u32>,
    res_map: FxMap<ResourceId, u32>,
    res: Vec<ResEntry>,
    free_res: Vec<u32>,
    tracks: Vec<Track>,
    free_tracks: Vec<u32>,
    heap_dirty: Vec<u32>,
    heap_scratch: Vec<u32>,
    /// Per-track scratch marks (`Marks`), sized like `tracks`.
    marks: Marks,
    /// Free segment chunks (`SegList`), so steady-state splits do not allocate.
    seg_pool: Vec<Vec<Seg>>,
    /// Scratch: tracks a heap read of the current op is not ordered after (same-epoch write).
    heap_keep: Vec<u32>,
    /// Scratch: heap candidates found to keep their same-epoch write pending (`add_heap_subs`).
    heap_pre_keep: Vec<u32>,
    heap_r_stage: u16,
    heap_r_node: u64,
    /// Image-heap reads not yet ordered before later image writes: `heap_r_ep[r][d]` is the
    /// title epoch of the earliest heap read in stage `r` not ordered before stage `d` (0:
    /// none). A write of the same epoch needs no ordering (`trust`, see `heap_war_same_epoch`).
    heap_r_ep: [[u64; stage::COUNT]; stage::COUNT],
    /// Host-only (untracked) buffer reads of earlier inputs not yet ordered before later first
    /// GPU writes: stages, last node, and per (read stage, later stage) the epoch of the
    /// earliest unordered one (0: none). `host_cur_*`: those of the current input.
    host_prev_stage: u16,
    host_prev_node: u64,
    host_prev_ep: [[u64; stage::COUNT]; stage::COUNT],
    host_cur_stage: u16,
    host_cur_node: u64,
    host_cur_ep: [u64; stage::COUNT],
    wild: Wild,
    full_node: u64,
    node_base: u64,
    // per-plan state
    open: Option<NodeBuild>,
    pass: Option<PassState>,
    pending_start: u32,
    trans: Vec<ImageBarrier>,
    subs: Vec<Sub>,
    /// `subs` leaves out reads that need nothing in the open node (valid only for joining it).
    subs_partial: bool,
    op_gen: u32,
    /// Id of the open node when the op's subs were built (`build_subs` with `partial`).
    cur_hint: u64,
    /// Direct-mapped buffer read memo; `buf_memo_live` lists the slots set for node
    /// `buf_memo_node`.
    buf_memo: Vec<BufMemo>,
    buf_memo_live: Vec<u16>,
    buf_memo_node: u64,
    fused_scratch: Vec<u32>,
    target_ok: Vec<bool>,
    force_full: bool,
    hint_open: bool,
    batch_node_start: u32,
    batch_wait: Option<u32>,
    batch_labels_start: u32,
    ops_since_cut: u32,
    // diagnostics (`set_explain`)
    explain: Option<Explain>,
    node_parts: Vec<BarrierPart>,
    cur_op: u32,
    cur_kind: Option<OpKind>,
    /// Ids retired while the open node is open (a Define of one of them closes the node).
    retired_in_open: Vec<ResourceId>,
    /// Title barrier epoch (counts title barrier packets; every op under `Strict`).
    epoch: u64,
    /// `known == TitleSyncPoints`.
    trust: bool,
}

/// Whether a write in `seg` needs no ordering against the access (same epoch, `trust`).
#[inline]
fn same_epoch_write(trust: bool, epoch: u64, seg: &Seg) -> bool {
    trust && seg.w_node != NO_NODE && !seg.w_pre && !seg.w_attach && seg.w_epoch == epoch
}

/// Whether the unordered reads in `seg` need no ordering against a write (same epoch).
#[inline]
fn same_epoch_reads(trust: bool, epoch: u64, seg: &Seg) -> bool {
    trust && seg.r_epoch == epoch
}

impl Planner {
    pub fn new(cfg: Config) -> Self {
        Planner {
            cfg,
            res_dense: Vec::new(),
            res_map: FxMap::default(),
            res: Vec::new(),
            free_res: Vec::new(),
            tracks: Vec::new(),
            free_tracks: Vec::new(),
            heap_dirty: Vec::new(),
            heap_scratch: Vec::new(),
            marks: Marks::default(),
            seg_pool: Vec::new(),
            heap_keep: Vec::new(),
            heap_pre_keep: Vec::new(),
            heap_r_stage: 0,
            heap_r_node: NO_NODE,
            heap_r_ep: [[0; stage::COUNT]; stage::COUNT],
            host_prev_stage: 0,
            host_prev_node: 0,
            host_prev_ep: [[0; stage::COUNT]; stage::COUNT],
            host_cur_stage: 0,
            host_cur_node: 0,
            host_cur_ep: [0; stage::COUNT],
            wild: Wild::default(),
            full_node: 0,
            node_base: 0,
            open: None,
            pass: None,
            pending_start: 0,
            trans: Vec::new(),
            subs: Vec::new(),
            subs_partial: false,
            op_gen: 0,
            cur_hint: 0,
            buf_memo: vec![BufMemo::default(); BUF_MEMO_SLOTS],
            buf_memo_live: Vec::new(),
            buf_memo_node: NO_NODE,
            fused_scratch: Vec::new(),
            target_ok: Vec::new(),
            force_full: false,
            hint_open: false,
            batch_node_start: 0,
            batch_wait: None,
            batch_labels_start: 0,
            ops_since_cut: 0,
            explain: None,
            node_parts: Vec::new(),
            cur_op: 0,
            cur_kind: None,
            retired_in_open: Vec::new(),
            epoch: 1,
            trust: cfg.known == KnownOrdering::TitleSyncPoints,
        }
    }

    /// Turns the diagnostics on or off. When on, every plan call records why nodes end and
    /// what each barrier set orders; fetch them with [`Planner::take_explain`].
    pub fn set_explain(&mut self, on: bool) {
        self.explain = on.then(Explain::default);
        self.node_parts.clear();
    }

    /// The diagnostics recorded since the last call (`None` when off).
    pub fn take_explain(&mut self) -> Option<Explain> {
        self.explain.as_mut().map(std::mem::take)
    }

    #[inline]
    fn note_split(&mut self, b: Boundary, hazard: Option<Hazard>) {
        if let Some(e) = self.explain.as_mut() {
            e.splits.push(Split {
                op: self.cur_op,
                closed: self.open.as_ref().map_or(NodeKind::Empty, |n| n.kind),
                next: self.cur_kind,
                boundary: b,
                hazard,
            });
        }
    }

    #[inline]
    fn note_part(&mut self, transition: bool, full: bool, hazard: Hazard) {
        if self.explain.is_some() {
            self.node_parts.push(BarrierPart {
                node: 0,
                transition,
                full,
                hazard,
            });
        }
    }

    pub fn config(&self) -> &Config {
        &self.cfg
    }

    /// Number of live tracked ranges (diagnostics).
    pub fn tracked_segments(&self) -> usize {
        self.tracks
            .iter()
            .filter(|t| t.live)
            .map(|t| t.segs.len())
            .sum()
    }

    /// Sizes of the state carried across calls (diagnostics for long-lived planners).
    pub fn footprint(&self) -> Footprint {
        let live = self.tracks.iter().filter(|t| t.live);
        Footprint {
            resources: self.res.len() - self.free_res.len(),
            resource_slots: self.res.len(),
            dense_ids: self.res_dense.len(),
            tracks: live.clone().count(),
            track_slots: self.tracks.len(),
            segments: live.map(|t| t.segs.len()).sum(),
            pooled_chunks: self.seg_pool.len(),
            heap_dirty: self.heap_dirty.len(),
        }
    }

    /// Plan one input stream. `out` is cleared and reused (its capacity is kept).
    pub fn plan(&mut self, input: &PlanInput, out: &mut Plan) -> Result<(), PlanError> {
        input.validate()?;
        out.clear();
        self.target_ok.clear();
        self.target_ok
            .extend(input.targets.iter().map(|t| t.is_valid()));
        self.pending_start = 0;
        self.batch_node_start = 0;
        self.batch_wait = None;
        self.batch_labels_start = 0;
        self.ops_since_cut = 0;
        self.open = None;
        self.pass = None;
        self.trans.clear();
        for i in 0..input.ops.len() {
            self.step(input, i as u32, out);
        }
        let n = input.ops.len() as u32;
        if self.open.is_some() {
            self.close(n, out);
        } else if self.pending_start < n {
            self.push_empty(n, out);
        }
        self.cut(out);
        self.carry_host_reads();
        self.node_base += out.nodes.len() as u64;
        out.stats.ops = n;
        out.count_barriers();
        Ok(())
    }

    fn cur_id(&self, out: &Plan) -> u64 {
        self.node_base + out.nodes.len() as u64
    }

    // ------------------------------------------------------------------ resources and tracks

    #[inline]
    fn res_lookup(&self, res: ResourceId) -> Option<u32> {
        if (res as usize) < DENSE_IDS {
            match self.res_dense.get(res as usize) {
                Some(&r) if r != NO_IDX => Some(r),
                _ => None,
            }
        } else {
            self.res_map.get(&res).copied()
        }
    }

    fn res_entry(&mut self, res: ResourceId) -> u32 {
        if let Some(r) = self.res_lookup(res) {
            return r;
        }
        let idx = if let Some(i) = self.free_res.pop() {
            let e = &mut self.res[i as usize];
            e.planes.clear();
            e.ptrack.clear();
            e.buf_track = NO_IDX;
            e.layout = Layout::Undefined;
            e.init = false;
            e.version += 1;
            e.memo = Memo::default();
            i
        } else {
            self.res.push(ResEntry {
                planes: Vec::new(),
                ptrack: Vec::new(),
                buf_track: NO_IDX,
                layout: Layout::Undefined,
                init: false,
                version: 1,
                memo: Memo::default(),
                op_stamp: 0,
                op_mixed: false,
                op_usage: 0,
            });
            (self.res.len() - 1) as u32
        };
        if (res as usize) < DENSE_IDS {
            let i = res as usize;
            if self.res_dense.len() <= i {
                self.res_dense.resize((i + 1).next_power_of_two().min(DENSE_IDS), NO_IDX);
            }
            self.res_dense[i] = idx;
        } else {
            self.res_map.insert(res, idx);
        }
        idx
    }

    fn res_remove(&mut self, res: ResourceId) -> Option<u32> {
        if (res as usize) < DENSE_IDS {
            let e = self.res_dense.get_mut(res as usize)?;
            if *e == NO_IDX {
                return None;
            }
            Some(std::mem::replace(e, NO_IDX))
        } else {
            self.res_map.remove(&res)
        }
    }

    #[inline]
    fn track(&mut self, res: ResourceId, plane: u8, image: bool) -> u32 {
        let r = self.res_entry(res);
        let e = &self.res[r as usize];
        let t = if plane == BUFFER_PLANE {
            e.buf_track
        } else {
            e.ptrack.get(plane as usize).copied().unwrap_or(NO_IDX)
        };
        if t != NO_IDX {
            return t;
        }
        self.new_track(r, res, plane, image)
    }

    fn new_track(&mut self, r: u32, res: ResourceId, plane: u8, image: bool) -> u32 {
        let (layout, init) = {
            let e = &self.res[r as usize];
            let l = if image { e.layout } else { Layout::Undefined };
            // An image plane in `Undefined` layout holds no contents (Vulkan semantics).
            (l, e.init && (!image || l != Layout::Undefined))
        };
        let dirty = image && !sampleable(layout, aspect_bit_of_plane(plane));
        let idx = if let Some(i) = self.free_tracks.pop() {
            let t = &mut self.tracks[i as usize];
            t.res = res;
            t.ridx = r;
            t.plane = plane;
            t.image = image;
            t.live = true;
            t.dirty = dirty;
            t.segs.reset(Seg::fresh(layout, init), &mut self.seg_pool);
            i
        } else {
            let mut segs = SegList::default();
            segs.reset(Seg::fresh(layout, init), &mut self.seg_pool);
            self.tracks.push(Track {
                res,
                ridx: r,
                plane,
                image,
                live: true,
                dirty,
                segs,
            });
            self.marks.grow(self.tracks.len());
            (self.tracks.len() - 1) as u32
        };
        if dirty {
            self.heap_dirty.push(idx);
        }
        let e = &mut self.res[r as usize];
        e.version += 1;
        e.planes.push((plane, idx));
        if plane == BUFFER_PLANE {
            e.buf_track = idx;
        } else {
            if e.ptrack.len() < PLANES {
                e.ptrack.resize(PLANES, NO_IDX);
            }
            e.ptrack[plane as usize] = idx;
        }
        idx
    }

    /// A Define of a live id (or of one retired inside the open node) closes the open node:
    /// barriers of later accesses to the id must not be hoisted above it. A Define of a fresh
    /// id (never seen, or retired before the node opened) does not: it takes effect at the
    /// start of its node (contract: `OpKind::Define`), so its barriers may be hoisted. The same
    /// rule applies to a Retire.
    fn close_if_touched(&mut self, res: ResourceId, i: u32, out: &mut Plan) {
        if self.open.is_some()
            && (self.res_lookup(res).is_some() || self.retired_in_open.contains(&res))
        {
            out.stats.split_change += 1;
            self.note_split(Boundary::Lifetime, None);
            self.close(i, out);
        }
    }

    fn define(&mut self, res: ResourceId, layout: Layout, init: bool) {
        self.buf_memo_reset(NO_NODE);
        let r = self.res_entry(res);
        self.res[r as usize].layout = layout;
        self.res[r as usize].init = init;
        self.res[r as usize].version += 1;
        for k in 0..self.res[r as usize].planes.len() {
            let t = self.res[r as usize].planes[k].1 as usize;
            let tr = &mut self.tracks[t];
            let l = if tr.image { layout } else { Layout::Undefined };
            let init = init && (!tr.image || l != Layout::Undefined);
            tr.segs.reset(Seg::fresh(l, init), &mut self.seg_pool);
            if tr.image && !sampleable(l, aspect_bit_of_plane(tr.plane)) && !tr.dirty {
                tr.dirty = true;
                self.heap_dirty.push(t as u32);
            }
        }
    }

    fn retire(&mut self, res: ResourceId) {
        self.buf_memo_reset(NO_NODE);
        let Some(r) = self.res_remove(res) else {
            return;
        };
        let planes = std::mem::take(&mut self.res[r as usize].planes);
        for &(_, t) in &planes {
            let tr = &mut self.tracks[t as usize];
            tr.live = false;
            tr.segs.clear(&mut self.seg_pool);
            if tr.dirty {
                tr.dirty = false;
                self.heap_dirty.retain(|&x| x != t);
            }
            self.free_tracks.push(t);
        }
        self.res[r as usize].planes = planes;
        self.res[r as usize].planes.clear();
        self.res[r as usize].version += 1;
        self.free_res.push(r);
    }

    // ------------------------------------------------------------------ op dispatch

    fn step(&mut self, input: &PlanInput, i: u32, out: &mut Plan) {
        let op = input.ops[i as usize];
        self.cur_op = i;
        self.cur_kind = Some(op.kind);
        match op.kind {
            OpKind::Sync(k) => self.sync(i, k, out),
            OpKind::Define { res, layout, init } => {
                self.close_if_touched(res, i, out);
                self.define(res, layout, init)
            }
            OpKind::Retire { res } => {
                // Closes when the id is live (a later access without a Define would otherwise
                // get its first barrier hoisted above the Retire).
                self.close_if_touched(res, i, out);
                if self.open.is_some() {
                    self.retired_in_open.push(res);
                }
                self.retire(res)
            }
            _ => {
                match op.kind {
                    OpKind::Draw { .. } => out.stats.draws += 1,
                    OpKind::Dispatch { .. } => out.stats.dispatches += 1,
                    OpKind::Copy => out.stats.copies += 1,
                    OpKind::Clear { .. } => out.stats.clears += 1,
                    _ => {}
                }
                self.ops_since_cut += 1;
                self.gpu_op(input, i, op, out);
                self.hint_open = false;
            }
        }
        if self.cfg.wildcard == WildcardOrdering::Strict {
            self.wild.settle();
            self.epoch += 1;
        }
    }

    fn sync(&mut self, i: u32, k: SyncKind, out: &mut Plan) {
        if k.is_title_barrier() {
            self.epoch += 1;
            if !self.hint_open {
                out.stats.hints += 1;
            }
            self.hint_open = true;
            self.wild.settle();
            if self.cfg.hints == HintPolicy::Force {
                self.force_full = true;
            }
        }
        if let Some(_v) = k.label() {
            out.labels.push(i);
            let pass_open = self.open.as_ref().is_some_and(|n| n.kind == NodeKind::Pass);
            if self.ops_since_cut >= self.cfg.cut_label_min_ops
                && (!pass_open || self.ops_since_cut >= self.cfg.cut_force_ops)
            {
                if self.open.is_some() {
                    self.note_split(Boundary::Cut, None);
                    self.close(i + 1, out);
                } else {
                    self.push_empty(i + 1, out);
                }
                out.stats.split_cut += 1;
                self.cut(out);
            }
        }
        if let SyncKind::Wait { .. } = k {
            if self.open.is_some() {
                self.note_split(Boundary::Wait, None);
                self.close(i, out);
                out.stats.split_cut += 1;
            } else if self.pending_start < i {
                self.push_empty(i, out);
            }
            self.cut(out);
            self.batch_wait = Some(i);
        }
    }

    fn gpu_op(&mut self, input: &PlanInput, i: u32, op: Op, out: &mut Plan) {
        if !self.retired_in_open.is_empty() && self.uses_retired(input, &op) {
            // An id retired inside the open node is used again (without a Define): its first
            // barrier must not be hoisted above the Retire.
            out.stats.split_change += 1;
            self.note_split(Boundary::Lifetime, None);
            self.close(i, out);
        }
        let partial = op.safe.is_none() && self.open.is_some();
        self.cur_hint = self.cur_id(out);
        let mut info = self.rebuild_mode(input, &op, partial);
        let mut safe = op.safe;
        if safe.is_none() && info.invalid {
            safe = Some(SafeReason::InvalidAccess);
        }
        if let OpKind::Draw { target, .. } = op.kind {
            if !self.target_ok[target as usize] {
                safe = Some(SafeReason::InvalidTarget);
            }
        }
        if safe == Some(SafeReason::UnknownAccess) {
            info.wild_r |= stage::ALL;
            info.wild_w |= stage::ALL;
        }
        if let Some(reason) = safe {
            self.safe_op(input, i, op, reason, info, out);
            return;
        }
        match op.kind {
            OpKind::Draw { target, depth } => self.draw(input, i, op, target, depth, info, out),
            OpKind::Clear { .. } => self.clear(input, i, op, info, out),
            OpKind::Present => {
                if self.open.is_some() {
                    out.stats.split_change += 1;
                    self.note_split(Boundary::Present, None);
                    self.close(i, out);
                }
                self.maybe_size_cut(out);
                self.ensure_full(input, &op);
                self.open_node(NodeKind::Present, None, out);
                let need = self.need_full(&info);
                self.apply(i, &op, info, need, out);
                self.close(i + 1, out);
                self.cut(out);
            }
            _ => self.group_op(input, i, &op, info, out),
        }
    }

    fn need_full(&self, info: &OpInfo) -> bool {
        self.force_full || self.wild.need_full(info)
    }

    fn uses_retired(&self, input: &PlanInput, op: &Op) -> bool {
        let r = &self.retired_in_open;
        if input.op_accesses(op).iter().any(|a| r.contains(&a.res)) {
            return true;
        }
        if let OpKind::Draw { target, .. } = op.kind
            && let Some(t) = input.targets.get(target as usize)
        {
            return t
                .color
                .iter()
                .flatten()
                .chain(t.depth.iter())
                .any(|a| r.contains(&a.res) || a.resolve.is_some_and(|(x, _)| r.contains(&x)));
        }
        false
    }

    /// Whether a needed full barrier can be hoisted to the open node's start.
    fn full_hoistable(&self, out: &Plan) -> bool {
        let cur = self.cur_id(out);
        let gpu = self.open.as_ref().map_or(0, |n| n.gpu_ops);
        if self.force_full && gpu > 0 {
            return false;
        }
        !(self.wild.any_set && self.wild.set_max >= cur)
    }

    fn group_op(&mut self, input: &PlanInput, i: u32, op: &Op, info: OpInfo, out: &mut Plan) {
        let need = self.need_full(&info);
        if let Some(n) = &self.open {
            if n.kind == NodeKind::Group && n.safe.is_none() {
                if need && !self.full_hoistable(out) {
                    out.stats.split_full += 1;
                    self.note_split(Boundary::Full, None);
                } else if let Some(h) = self.probe(out) {
                    out.stats.split_hazard += 1;
                    self.note_split(Boundary::Hazard, Some(h));
                } else {
                    self.apply(i, op, info, need, out);
                    return;
                }
                self.close(i, out);
            } else {
                out.stats.split_change += 1;
                let b = if n.safe.is_some() {
                    Boundary::SafeLane
                } else {
                    Boundary::KindChange
                };
                self.note_split(b, None);
                self.close(i, out);
            }
        }
        self.maybe_size_cut(out);
        self.ensure_full(input, op);
        self.open_node(NodeKind::Group, None, out);
        self.apply(i, op, info, need, out);
    }

    // ------------------------------------------------------------------ draws and clears

    fn same_target(input: &PlanInput, a: u32, b: u32) -> bool {
        a == b || input.targets[a as usize] == input.targets[b as usize]
    }

    /// Adjust draw subs that overlap attachments of `ps` to the attachment's layout, then make
    /// overlapping subs agree (FeedbackLoop wins over General). False if incompatible.
    ///
    /// Only image subs on one track can conflict, so the pairwise fixpoint runs per track (the
    /// outcome and, on success, the result do not depend on the visiting order). `exact`: visit
    /// all pairs in sub order, so the partial result on failure is the original one (the safe
    /// lane records it).
    fn fit_subs_to_pass(
        subs: &mut [Sub],
        marks: &mut Marks,
        ps: &PassState,
        feedback: bool,
        exact: bool,
    ) -> bool {
        for s in subs.iter_mut() {
            if !s.image || s.attach || s.heap {
                continue;
            }
            for a in &ps.att[..ps.n] {
                if a.1 == s.aspect && a.2 == s.mip && s.lo < a.4 && a.3 < s.hi && a.0 == s_res(s) {
                    if a.5 == Layout::FeedbackLoop && feedback {
                        s.layout = Layout::FeedbackLoop;
                        s.feedback_ok = true;
                    } else if a.5 == Layout::DepthReadOnly && s.usage == Usage::Sampled {
                        s.layout = Layout::DepthReadOnly;
                    } else {
                        return false;
                    }
                }
            }
        }
        let (cand, groups) = if marks.cached && !exact {
            (
                std::mem::take(&mut marks.cand),
                std::mem::take(&mut marks.groups),
            )
        } else {
            marks.shared_image_subs(subs, !exact)
        };
        let mut ok = true;
        'groups: for w in groups.windows(2) {
            let g = &cand[w[0] as usize..w[1] as usize];
            let mut changed = true;
            while changed {
                changed = false;
                for (cx, &x) in g.iter().enumerate() {
                    let x = x as usize;
                    for &y in &g[cx + 1..] {
                        let y = y as usize;
                        let (a, b) = (subs[x], subs[y]);
                        if a.track != b.track
                            || a.layout == b.layout
                            || a.hi <= b.lo
                            || b.hi <= a.lo
                        {
                            continue;
                        }
                        if a.layout == Layout::DepthReadOnly || b.layout == Layout::DepthReadOnly {
                            ok = false;
                            break 'groups;
                        }
                        let l = if a.layout == Layout::FeedbackLoop
                            || b.layout == Layout::FeedbackLoop
                        {
                            if !feedback {
                                ok = false;
                                break 'groups;
                            }
                            Layout::FeedbackLoop
                        } else {
                            Layout::General
                        };
                        for k in [x, y] {
                            subs[k].layout = l;
                            subs[k].feedback_ok |= l == Layout::FeedbackLoop;
                        }
                        changed = true;
                    }
                }
            }
        }
        marks.cand = cand;
        marks.groups = groups;
        ok
    }

    /// Rebuild the op's sub-accesses (op accesses, heap wildcard expansion, op-level layouts).
    fn rebuild(&mut self, input: &PlanInput, op: &Op) -> OpInfo {
        self.rebuild_mode(input, op, false)
    }

    /// Before the op goes into a node other than the open one: every access as a sub.
    fn ensure_full(&mut self, input: &PlanInput, op: &Op) {
        if self.subs_partial {
            self.rebuild_mode(input, op, false);
        }
    }

    /// `partial`: leave out reads that need nothing in the open node (`read_noop`); the subs
    /// are then valid only for joining the open node (`ensure_full` before opening one).
    fn rebuild_mode(&mut self, input: &PlanInput, op: &Op, partial: bool) -> OpInfo {
        self.subs.clear();
        self.marks.cached = false;
        self.subs_partial = false;
        let info = self.build_subs(input, op, partial);
        // With `heap_preferred_layouts` the op's own sampled reads take the preferred layout
        // too: the host's descriptor for them names it (keeping GENERAL there broke
        // VUID-vkCmdDispatch-imageLayout-00344).
        if info.heap != 0 && !self.cfg.heap_preferred_layouts {
            self.heap_sampled_layouts();
        }
        self.resolve_op_layouts();
        if info.heap != 0 {
            let target = match op.kind {
                OpKind::Draw { target, .. } => input.targets.get(target as usize).copied(),
                _ => None,
            };
            if self.add_heap_subs(target.as_ref()) {
                self.resolve_op_layouts();
            }
        }
        info
    }

    /// An op that also reads the image heap samples its own images in the layout they are in
    /// when that layout allows sampling (`General` stays `General`: no transition back and forth
    /// between storage writes and sampled reads). Images with a layer range in a layout that
    /// does not allow sampling keep the preferred layout (and become heap candidates).
    fn heap_sampled_layouts(&mut self) {
        for k in 0..self.subs.len() {
            let s = self.subs[k];
            if !s.image || s.attach || s.usage != Usage::Sampled || s.write {
                continue;
            }
            let segs = &self.tracks[s.track as usize].segs;
            let mut uni: Option<Layout> = None;
            let mut mixed = false;
            let mut ok = true;
            for g in segs.range(s.lo, s.hi) {
                if !sampleable(g.layout, s.aspect) {
                    ok = false;
                    break;
                }
                match uni {
                    None => uni = Some(g.layout),
                    Some(l) if l != g.layout => mixed = true,
                    _ => {}
                }
            }
            if ok && let Some(l) = uni {
                self.subs[k].layout = if mixed { Layout::General } else { l };
            }
        }
    }

    /// Image-heap wildcard: every heap-dirty image (not an attachment of the op), plus the
    /// op's own images that it transitions (the transition must be visible to the heap read),
    /// becomes a sampled read of the plane by every shader stage, but only for the segments
    /// that need something (a transition or a barrier). Segments whose last write is of the
    /// current epoch (trust) keep the track heap-dirty; tracks that need nothing become clean
    /// when the op is applied (`heap_scratch` lists the tracks examined). True if subs were
    /// added.
    fn add_heap_subs(&mut self, ts: Option<&TargetSet>) -> bool {
        let mut cand = std::mem::take(&mut self.heap_scratch);
        cand.clear();
        self.heap_pre_keep.clear();
        let g = self.marks.next_gen();
        // Own images the op transitions: always expanded (in sub order after the own subs).
        for k in 0..self.subs.len() {
            let s = self.subs[k];
            if !s.image || s.attach || self.marks.is(s.track, g) {
                continue;
            }
            let trans = self.tracks[s.track as usize]
                .segs
                .range(s.lo, s.hi)
                .any(|x| x.layout != s.layout);
            if trans {
                self.marks.set(s.track, g);
                cand.push(s.track);
            }
        }
        let n_forced = cand.len();
        for &t in &self.heap_dirty {
            if !self.marks.is(t, g) {
                self.marks.set(t, g);
                cand.push(t);
            }
        }
        let (trust, epoch) = (self.trust, self.epoch);
        let strict = self.cfg.heap_preferred_layouts;
        let before = self.subs.len();
        let mut w = 0usize;
        for k in 0..cand.len() {
            let t = cand[k];
            let tr = &self.tracks[t as usize];
            if !tr.live {
                continue;
            }
            let ab = aspect_bit_of_plane(tr.plane);
            let mip = tr.plane % MAX_MIPS;
            let own = ts.is_some_and(|ts| {
                ts.color.iter().flatten().chain(ts.depth.iter()).any(|a| {
                    let hit = |res: ResourceId, r: &ImageRange| {
                        res == tr.res && r.aspects & ab != 0 && r.mip_base == mip
                    };
                    hit(a.res, &a.range) || a.resolve.is_some_and(|(rr, rg)| hit(rr, &rg))
                })
            });
            if own {
                continue;
            }
            let forced = k < n_forced;
            let mut keep = false;
            for g in tr.segs.iter() {
                if g.lo >= MAX_LAYERS as u64 || untouched(g) {
                    continue;
                }
                // A layout that allows sampling is kept (no transition back and forth
                // between storage writes and heap reads), unless the host's descriptors name
                // the preferred one.
                let layout = if sampleable(g.layout, ab) && !strict {
                    g.layout
                } else {
                    preferred_layout(Usage::Sampled, ab)
                };
                if !forced {
                    let unseen = g.w_node != NO_NODE
                        && !covered(&g.vis, stage::SHADERS, access::SAMPLED_READ);
                    let same = same_epoch_write(trust, epoch, g);
                    if layout == g.layout && !(unseen && !same) {
                        keep |= unseen && same;
                        continue;
                    }
                }
                self.subs.push(Sub {
                    track: t,
                    res: tr.res,
                    lo: g.lo,
                    hi: g.hi.min(MAX_LAYERS as u64),
                    stage: stage::SHADERS,
                    access: access::SAMPLED_READ,
                    read: true,
                    write: false,
                    layout,
                    image: true,
                    attach: false,
                    feedback_ok: false,
                    discard: false,
                    heap: true,
                    fused: false,
                    usage: Usage::Sampled,
                    aspect: ab,
                    mip,
                });
            }
            if keep {
                self.heap_pre_keep.push(t);
            }
            cand[w] = t;
            w += 1;
        }
        cand.truncate(w);
        self.heap_scratch = cand;
        self.subs.len() > before
    }

    #[allow(clippy::too_many_arguments)]
    fn draw(
        &mut self,
        input: &PlanInput,
        i: u32,
        op: Op,
        target: u32,
        depth: DepthUse,
        info: OpInfo,
        out: &mut Plan,
    ) {
        let feedback = op.flags & op_flags::FEEDBACK != 0;
        let need = self.need_full(&info);
        let joinable = match (&self.open, &self.pass) {
            (Some(n), Some(ps)) if n.kind == NodeKind::Pass && n.safe.is_none() => Some(*ps),
            _ => None,
        };
        if let Some(ps) = joinable {
            let depth_ok =
                !(depth == DepthUse::ReadWrite && ps.depth_layout == Some(Layout::DepthReadOnly));
            let same = Self::same_target(input, ps.target, target);
            if same
                && depth_ok
                && Self::fit_subs_to_pass(&mut self.subs, &mut self.marks, &ps, feedback, false)
            {
                if need && !self.full_hoistable(out) {
                    out.stats.split_full += 1;
                    self.note_split(Boundary::Full, None);
                } else if let Some(h) = self.probe(out) {
                    out.stats.split_hazard += 1;
                    self.note_split(Boundary::Hazard, Some(h));
                } else {
                    self.apply(i, &op, info, need, out);
                    return;
                }
            } else {
                out.stats.split_change += 1;
                let b = if !same {
                    Boundary::TargetChange
                } else if !depth_ok {
                    Boundary::DepthRoToRw
                } else {
                    Boundary::AttachmentFit
                };
                self.note_split(b, None);
            }
            self.rebuild(input, &op);
            self.close(i, out);
        } else if let Some(n) = &self.open {
            out.stats.split_change += 1;
            let b = if n.safe.is_some() {
                Boundary::SafeLane
            } else {
                Boundary::KindChange
            };
            self.note_split(b, None);
            self.close(i, out);
        }
        self.ensure_full(input, &op);
        self.maybe_size_cut(out);
        let ps = match self.pass_layouts(input, target, depth, feedback, false, &[]) {
            Ok(ps) => {
                let mut trial = std::mem::take(&mut self.subs);
                let ok = Self::fit_subs_to_pass(&mut trial, &mut self.marks, &ps, feedback, false);
                self.subs = trial;
                if ok { Some(ps) } else { None }
            }
            Err(()) => None,
        };
        let Some(ps) = ps else {
            self.rebuild(input, &op);
            self.safe_op(input, i, op, SafeReason::ImplicitFeedback, info, out);
            return;
        };
        self.open_pass(input, ps, None, out);
        let need = self.need_full(&info);
        self.apply(i, &op, info, need, out);
    }

    /// Decide attachment layouts for a pass opened by a draw. `Err` when the draw needs a
    /// feedback loop and `allow_feedback` is false.
    fn pass_layouts(
        &self,
        input: &PlanInput,
        target: u32,
        depth: DepthUse,
        allow_feedback: bool,
        force_feedback: bool,
        clears: &[(ResourceId, ImageRange)],
    ) -> Result<PassState, ()> {
        let ts = &input.targets[target as usize];
        let mut ps = PassState {
            target,
            att: [(0, 0, 0, 0, 0, Layout::Undefined); 18],
            n: 0,
            depth_layout: None,
        };
        let overlaps = |res: ResourceId, r: &ImageRange, any_write: &mut bool| -> bool {
            let mut hit = false;
            for s in &self.subs {
                if s.image
                    && !s.heap
                    && s_res(s) == res
                    && r.aspects & s.aspect != 0
                    && s.mip == r.mip_base
                    && s.lo < r.layer_end()
                    && (r.layer_base as u64) < s.hi
                {
                    hit = true;
                    if s.usage != Usage::Sampled {
                        *any_write = true;
                    }
                }
            }
            hit
        };
        let resolve_layout =
            |res: ResourceId, r: &ImageRange, normal: Layout| -> Result<Layout, ()> {
                let mut w = false;
                if overlaps(res, r, &mut w) {
                    if allow_feedback {
                        Ok(Layout::FeedbackLoop)
                    } else {
                        Err(())
                    }
                } else {
                    Ok(normal)
                }
            };
        for a in ts.color.iter().flatten() {
            let layout = resolve_layout(a.res, &a.range, Layout::ColorAttachment)?;
            push_att(&mut ps, a.res, &a.range, layout);
            if let Some((rr, rg)) = a.resolve {
                push_att(
                    &mut ps,
                    rr,
                    &rg,
                    resolve_layout(rr, &rg, Layout::ColorAttachment)?,
                );
            }
        }
        if let Some(a) = ts.depth {
            let mut w = false;
            let cleared = clears.iter().any(|c| c.0 == a.res && c.1 == a.range);
            let hit = overlaps(a.res, &a.range, &mut w);
            let layout = if hit {
                if depth != DepthUse::ReadWrite && !w && !cleared && !force_feedback {
                    Layout::DepthReadOnly
                } else if allow_feedback {
                    Layout::FeedbackLoop
                } else {
                    return Err(());
                }
            } else if depth == DepthUse::ReadOnly && !cleared {
                Layout::DepthReadOnly
            } else {
                Layout::DepthAttachment
            };
            ps.depth_layout = Some(layout);
            push_att(&mut ps, a.res, &a.range, layout);
            if let Some((rr, rg)) = a.resolve {
                push_att(
                    &mut ps,
                    rr,
                    &rg,
                    resolve_layout(rr, &rg, Layout::DepthAttachment)?,
                );
            }
        }
        Ok(ps)
    }

    /// Open a pass node and register its attachment accesses (load ops decided here).
    fn open_pass(
        &mut self,
        input: &PlanInput,
        ps: PassState,
        clears: Option<(&[(ResourceId, ImageRange)], u32)>,
        out: &mut Plan,
    ) {
        let ts = input.targets[ps.target as usize];
        self.open_node(NodeKind::Pass, None, out);
        let pass_idx = out.passes.len() as u32;
        if let Some(n) = self.open.as_mut() {
            n.pass = pass_idx;
        }
        let mut info = PassInfo {
            target: ps.target,
            color: [None; 8],
            depth: None,
        };
        let mut att_subs: [Option<Sub>; 64] = [None; 64];
        let mut na = 0usize;
        let mut mk = |this: &mut Self,
                      a: &Attachment,
                      layout: Layout,
                      role: AttachRole,
                      out: &mut Plan|
         -> AttachmentPlan {
            let clear_op = clears.and_then(|(c, first)| {
                c.iter()
                    .position(|x| x.0 == a.res && x.1 == a.range)
                    .map(|k| first + k as u32)
            });
            let written = this.range_written(a.res, &a.range);
            let load = if let Some(op) = clear_op {
                out.stats.folded_clears += 1;
                LoadOp::Clear { op }
            } else if !written && role != AttachRole::Resolve {
                out.stats.load_dont_care += 1;
                LoadOp::DontCare
            } else {
                LoadOp::Load
            };
            let store = if role == AttachRole::DepthRo {
                StoreOp::None
            } else {
                StoreOp::Store
            };
            let mut sem = attach_sem(role);
            if layout == Layout::FeedbackLoop {
                // Draws in the pass may sample or write it from shaders: the pass-start barrier
                // must already cover those stages.
                sem.stage |= stage::PRE_RASTER | stage::FRAGMENT;
                sem.access |= access::SAMPLED_READ | access::STORAGE_READ | access::STORAGE_WRITE;
            }
            let discard = !matches!(load, LoadOp::Load) && role != AttachRole::Resolve;
            for ab in aspect_bits(a.range.aspects) {
                let t = this.track(a.res, plane(aspect_index(ab), a.range.mip_base), true);
                if na < att_subs.len() {
                    att_subs[na] = Some(Sub {
                        track: t,
                        res: a.res,
                        lo: a.range.layer_base as u64,
                        hi: a.range.layer_end(),
                        stage: sem.stage,
                        access: sem.access,
                        read: sem.read,
                        write: sem.write,
                        layout,
                        image: true,
                        attach: true,
                        feedback_ok: false,
                        discard,
                        heap: false,
                        fused: false,
                        usage: Usage::Storage,
                        aspect: ab,
                        mip: a.range.mip_base,
                    });
                    na += 1;
                }
            }
            AttachmentPlan {
                res: a.res,
                range: a.range,
                layout,
                load,
                store,
                resolve: a.resolve,
                resolve_layout: Layout::Undefined,
            }
        };
        let mut k = 0usize;
        for (slot, a) in ts.color.iter().enumerate() {
            if let Some(a) = a {
                let layout = ps.att[k].5;
                k += 1;
                let mut ap = mk(self, a, layout, AttachRole::Color, out);
                if let Some((rr, rg)) = a.resolve {
                    let ra = Attachment {
                        res: rr,
                        range: rg,
                        resolve: None,
                    };
                    let rl = ps.att[k].5;
                    let _ = mk(self, &ra, rl, AttachRole::Resolve, out);
                    k += 1;
                    ap.resolve = Some((rr, rg));
                    ap.resolve_layout = rl;
                }
                info.color[slot] = Some(ap);
            }
        }
        if let Some(a) = ts.depth {
            let layout = ps.depth_layout.unwrap_or(Layout::DepthAttachment);
            let role = if layout == Layout::DepthReadOnly {
                AttachRole::DepthRo
            } else {
                AttachRole::DepthRw
            };
            let mut ap = mk(self, &a, layout, role, out);
            if let Some((rr, rg)) = a.resolve {
                let ra = Attachment {
                    res: rr,
                    range: rg,
                    resolve: None,
                };
                // The depth resolve entries follow the depth entries in `ps.att`.
                let rl = ps.att[..ps.n]
                    .iter()
                    .rev()
                    .find(|x| x.0 == rr)
                    .map_or(Layout::DepthAttachment, |x| x.5);
                let _ = mk(self, &ra, rl, AttachRole::Resolve, out);
                ap.resolve = Some((rr, rg));
                ap.resolve_layout = rl;
            }
            info.depth = Some(ap);
        }
        out.passes.push(info);
        self.pass = Some(ps);
        // Attachment subs go first so op subs see their layouts.
        let base = self.subs.len();
        self.marks.cached = false;
        for s in att_subs[..na].iter().flatten() {
            self.subs.push(*s);
        }
        self.subs.rotate_left(base);
        let _ = base;
    }

    fn range_written(&mut self, res: ResourceId, r: &ImageRange) -> bool {
        for ab in aspect_bits(r.aspects) {
            let t = self.track(res, plane(aspect_index(ab), r.mip_base), true) as usize;
            let lo = r.layer_base as u64;
            let hi = r.layer_end();
            if self.tracks[t].segs.range(lo, hi).any(|s| s.written) {
                return true;
            }
        }
        false
    }

    fn clear(&mut self, input: &PlanInput, i: u32, op: Op, info: OpInfo, out: &mut Plan) {
        let acc = input.op_accesses(&op);
        let img = match (acc.len(), acc.first()) {
            (1, Some(a)) => match a.range {
                Range::Image(r) if a.usage == Usage::TransferDst => Some((a.res, r)),
                _ => None,
            },
            _ => None,
        };
        if let Some((res, r)) = img {
            // In-pass clear of a current attachment.
            if let (Some(n), Some(ps)) = (&self.open, &self.pass) {
                if n.kind == NodeKind::Pass && n.safe.is_none() {
                    let ts = &input.targets[ps.target as usize];
                    let hit_color = ts
                        .color
                        .iter()
                        .flatten()
                        .any(|a| a.res == res && a.range == r);
                    let hit_depth = ts.depth.is_some_and(|a| a.res == res && a.range == r)
                        && ps.depth_layout != Some(Layout::DepthReadOnly);
                    if (hit_color || hit_depth) && !self.need_full(&info) {
                        if let Some(n) = self.open.as_mut() {
                            n.gpu_ops += 1;
                        }
                        out.stats.in_pass_clears += 1;
                        return;
                    }
                }
            }
            // Fold into the next pass's load op.
            if self.cfg.fold_clears {
                if let Some((j, target, depth)) = self.fold_lookahead(input, i) {
                    let mut clears: [(ResourceId, ImageRange); 8] =
                        [(0, ImageRange::color(0, 1)); 8];
                    let nc = (j - i) as usize;
                    for (k, c) in clears.iter_mut().enumerate().take(nc) {
                        let o = input.ops[(i as usize) + k];
                        let a = input.op_accesses(&o)[0];
                        if let Range::Image(r) = a.range {
                            *c = (a.res, r);
                        }
                    }
                    // Layouts come from the draw that follows; build its subs to detect overlaps.
                    let draw = input.ops[j as usize];
                    self.rebuild(input, &draw);
                    if let Ok(ps) = self.pass_layouts(
                        input,
                        target,
                        depth,
                        draw.flags & op_flags::FEEDBACK != 0,
                        false,
                        &clears[..nc],
                    ) {
                        if self.open.is_some() {
                            out.stats.split_change += 1;
                            self.note_split(Boundary::FoldedClear, None);
                            self.close(i, out);
                        }
                        self.maybe_size_cut(out);
                        self.subs.clear();
                        self.marks.cached = false;
                        self.open_pass(input, ps, Some((&clears[..nc], i)), out);
                        let need = self.need_full(&info);
                        // Only the attachment subs: the clear itself is the load op.
                        self.apply(i, &op, OpInfo::default(), need, out);
                        return;
                    }
                    self.rebuild(input, &op);
                }
            }
        }
        self.group_op(input, i, &op, info, out);
    }

    /// Clears `i..j` all target attachments of the draw at `j` (which opens a new pass).
    fn fold_lookahead(&self, input: &PlanInput, i: u32) -> Option<(u32, u32, DepthUse)> {
        let n = input.ops.len() as u32;
        let mut j = i;
        while j < n && j - i < 8 {
            let o = &input.ops[j as usize];
            if !matches!(o.kind, OpKind::Clear { .. }) || o.safe.is_some() {
                break;
            }
            j += 1;
        }
        if j >= n || j == i {
            return None;
        }
        let d = &input.ops[j as usize];
        let OpKind::Draw { target, depth } = d.kind else {
            return None;
        };
        if d.safe.is_some() || !self.target_ok[target as usize] {
            return None;
        }
        if let Some(ps) = &self.pass {
            if self.open.as_ref().is_some_and(|n| n.kind == NodeKind::Pass)
                && Self::same_target(input, ps.target, target)
            {
                return None;
            }
        }
        let ts = &input.targets[target as usize];
        for k in i..j {
            let o = &input.ops[k as usize];
            let acc = input.op_accesses(o);
            if acc.len() != 1 || acc[0].usage != Usage::TransferDst {
                return None;
            }
            let Range::Image(r) = acc[0].range else {
                return None;
            };
            let res = acc[0].res;
            let hit = ts
                .color
                .iter()
                .flatten()
                .any(|a| a.res == res && a.range == r)
                || ts.depth.is_some_and(|a| a.res == res && a.range == r);
            if !hit {
                return None;
            }
            // No two clears of the same attachment.
            for m in i..k {
                let a2 = input.op_accesses(&input.ops[m as usize])[0];
                if a2.res == res && a2.range == acc[0].range {
                    return None;
                }
            }
        }
        Some((j, target, depth))
    }

    // ------------------------------------------------------------------ safe lane

    fn safe_op(
        &mut self,
        input: &PlanInput,
        i: u32,
        op: Op,
        reason: SafeReason,
        info: OpInfo,
        out: &mut Plan,
    ) {
        self.ensure_full(input, &op);
        out.stats.safe_lane += 1;
        if let Some(c) = out.stats.safe_by_reason.get_mut(reason.index()) {
            *c += 1;
        }
        if self.open.is_some() {
            out.stats.split_full += 1;
            self.note_split(Boundary::SafeLane, None);
            self.close(i, out);
        }
        self.maybe_size_cut(out);
        match op.kind {
            OpKind::Draw { target, depth } if reason != SafeReason::InvalidTarget => {
                let ps = self
                    .pass_layouts(input, target, depth, true, true, &[])
                    .unwrap_or_else(|_| unreachable_ps(target));
                self.open_pass(input, ps, None, out);
                let _ = Self::fit_subs_to_pass(&mut self.subs, &mut self.marks, &ps, true, true);
            }
            OpKind::Draw { .. } => {
                self.subs.clear();
                // Nothing of the op is applied: no heap candidate becomes clean.
                self.heap_scratch.clear();
                self.heap_pre_keep.clear();
                self.marks.cached = false;
                self.open_node(NodeKind::Empty, None, out);
            }
            OpKind::Present => self.open_node(NodeKind::Present, None, out),
            _ => self.open_node(NodeKind::Group, None, out),
        }
        if let Some(n) = self.open.as_mut() {
            n.safe = Some(reason);
        }
        self.apply(i, &op, info, true, out);
        self.close_safe(i + 1, out);
        if op.kind == OpKind::Present {
            self.cut(out);
        }
    }

    // ------------------------------------------------------------------ sub-accesses

    #[inline]
    fn buf_memo_slot(res: ResourceId, lo: u64, hi: u64) -> usize {
        let h = (lo ^ hi.rotate_left(29) ^ ((res as u64) << 40)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        (h >> 54) as usize & (BUF_MEMO_SLOTS - 1)
    }

    fn buf_memo_reset(&mut self, node: u64) {
        for &k in &self.buf_memo_live {
            self.buf_memo[k as usize].valid = false;
        }
        self.buf_memo_live.clear();
        self.buf_memo_node = node;
    }

    #[inline]
    fn buf_memo_hit(&self, res: ResourceId, lo: u64, hi: u64, st: u16, acc: u16) -> bool {
        let m = &self.buf_memo[Self::buf_memo_slot(res, lo, hi)];
        m.valid
            && m.lo == lo
            && m.hi == hi
            && m.res == res
            && m.node == self.buf_memo_node
            && m.epoch == self.epoch
            && st & !m.stage == 0
            && acc & !m.access == 0
    }

    fn buf_memo_set(&mut self, res: ResourceId, lo: u64, hi: u64, st: u16, acc: u16) {
        let k = Self::buf_memo_slot(res, lo, hi);
        let (node, epoch) = (self.buf_memo_node, self.epoch);
        let m = &mut self.buf_memo[k];
        if m.valid && m.lo == lo && m.hi == hi && m.res == res && m.epoch == epoch {
            m.stage |= st;
            m.access |= acc;
            return;
        }
        if !m.valid {
            self.buf_memo_live.push(k as u16);
        }
        *m = BufMemo {
            valid: true,
            res,
            lo,
            hi,
            node,
            epoch,
            stage: st,
            access: acc,
        };
    }

    /// A write of `[lo, hi)` of buffer `res`: overlapping memo entries are stale.
    fn buf_memo_invalidate(&mut self, res: ResourceId, lo: u64, hi: u64) {
        for &k in &self.buf_memo_live {
            let m = &mut self.buf_memo[k as usize];
            if m.valid && m.res == res && m.lo < hi && lo < m.hi {
                m.valid = false;
            }
        }
    }

    fn find_buf_track(&self, res: ResourceId) -> Option<u32> {
        let t = self.res[self.res_lookup(res)? as usize].buf_track;
        (t != NO_IDX).then_some(t)
    }

    /// Whether a read of `[lo, hi)` of track `t` by (`st`, `acc`) needs nothing in node `cur`:
    /// no layout change (`layout`: required layout, or `Err(aspect)`: any layout that allows
    /// sampling, the same on every segment), no hazard with the open node, no barrier, and
    /// the read already recorded in the node (the planner's state would not change).
    #[allow(clippy::too_many_arguments)]
    fn range_noop(
        &self,
        t: u32,
        lo: u64,
        hi: u64,
        st: u16,
        acc: u16,
        layout: Option<Result<Layout, u8>>,
        cur: u64,
    ) -> bool {
        let (trust, epoch) = (self.trust, self.epoch);
        let mut first: Option<Layout> = None;
        for g in self.tracks[t as usize].segs.range(lo, hi) {
            match layout {
                None => {}
                Some(Ok(l)) => {
                    if g.layout != l {
                        return false;
                    }
                }
                Some(Err(ab)) => {
                    if !sampleable(g.layout, ab) || first.is_some_and(|f| f != g.layout) {
                        return false;
                    }
                    first = Some(g.layout);
                }
            }
            if g.w_node != NO_NODE
                && !same_epoch_write(trust, epoch, g)
                && ((g.w_node == cur && !g.w_pre) || !covered(&g.vis, st, acc))
            {
                return false;
            }
            if !(g.r_node == cur
                && g.r_stage & st == st
                && stage_indices(st).all(|x| g.r_ord[x] == 0))
            {
                return false;
            }
        }
        true
    }

    /// Whether an image read access needs nothing in node `cur` (every plane `range_noop`),
    /// through the resource's memo when possible.
    fn image_read_noop(
        &mut self,
        a: &Access,
        sem: &Sem,
        r: &ImageRange,
        heap_op: bool,
        cur: u64,
    ) -> bool {
        let Some(ri) = self.res_lookup(a.res) else {
            return false;
        };
        let e = &self.res[ri as usize];
        if e.op_mixed || e.op_stamp != self.op_gen {
            return false;
        }
        let usage = a.usage as u8;
        let m = &e.memo;
        let lend = r.layer_end() as u32;
        let mend = r.mip_base + r.mip_count;
        let same_sig = m.node == cur
            && m.epoch == self.epoch
            && m.version == e.version
            && m.usage == usage
            && m.heap == heap_op;
        if same_sig
            && sem.stage & !m.stage == 0
            && sem.access & !m.access == 0
            && r.aspects & !m.aspects == 0
            && r.mip_base >= m.mip_lo
            && mend <= m.mip_hi
            && r.layer_base >= m.layer_lo
            && lend <= m.layer_hi
        {
            return true;
        }
        let sampled_any =
            heap_op && a.usage == Usage::Sampled && !self.cfg.heap_preferred_layouts;
        let (lo, hi) = (r.layer_base as u64, r.layer_end());
        for ab in aspect_bits(r.aspects) {
            for mip in r.mip_base..mend {
                let pl = plane(aspect_index(ab), mip) as usize;
                let t = e.ptrack.get(pl).copied().unwrap_or(NO_IDX);
                if t == NO_IDX {
                    return false;
                }
                let req = if sampled_any {
                    Err(ab)
                } else {
                    Ok(preferred_layout(a.usage, ab))
                };
                if !self.range_noop(t, lo, hi, sem.stage, sem.access, Some(req), cur) {
                    return false;
                }
            }
        }
        let e = &mut self.res[ri as usize];
        let range_same = same_sig
            && e.memo.aspects == r.aspects
            && e.memo.mip_lo == r.mip_base
            && e.memo.mip_hi == mend
            && e.memo.layer_lo == r.layer_base
            && e.memo.layer_hi == lend;
        if range_same {
            e.memo.stage |= sem.stage;
            e.memo.access |= sem.access;
        } else {
            e.memo = Memo {
                node: cur,
                epoch: self.epoch,
                version: e.version,
                stage: sem.stage,
                access: sem.access,
                usage,
                heap: heap_op,
                aspects: r.aspects,
                mip_lo: r.mip_base,
                mip_hi: mend,
                layer_lo: r.layer_base,
                layer_hi: lend,
            };
        }
        true
    }

    fn build_subs(&mut self, input: &PlanInput, op: &Op, partial: bool) -> OpInfo {
        let mut info = OpInfo::default();
        let acc = input.op_accesses(op);
        // Reads may be left out only when no other access of the op can interact with them:
        // image resources named once (no layout conflict), not an attachment of the draw,
        // buffer reads only when the op writes no buffer.
        let mut skip_buf = partial;
        let mut skip_img = partial;
        let mut att: [ResourceId; 18] = [NO_IDX; 18];
        let mut natt = 0usize;
        let mut bw: [(ResourceId, u64, u64); 8] = [(0, 0, 0); 8];
        let mut nbw = 0usize;
        if partial {
            self.op_gen = self.op_gen.wrapping_add(1);
            let g = self.op_gen;
            for a in acc {
                match a.range {
                    Range::Buffer { offset, len } if a.kind.writes() => {
                        if nbw < bw.len() {
                            bw[nbw] = (a.res, offset, offset.saturating_add(len));
                            nbw += 1;
                        } else {
                            skip_buf = false;
                        }
                    }
                    Range::Image(_) => {
                        if let Some(r) = self.res_lookup(a.res) {
                            let e = &mut self.res[r as usize];
                            let u = a.usage as u8;
                            if e.op_stamp != g {
                                e.op_stamp = g;
                                e.op_mixed = false;
                                e.op_usage = u;
                            }
                            e.op_mixed |= a.kind.writes() || e.op_usage != u;
                        }
                    }
                    _ => {}
                }
            }
            if self.buf_memo_node != self.cur_hint {
                self.buf_memo_reset(self.cur_hint);
            }
            if let OpKind::Draw { target, .. } = op.kind {
                match input.targets.get(target as usize) {
                    Some(ts) => {
                        let mut n = 0;
                        for x in ts.color.iter().flatten().chain(ts.depth.iter()) {
                            att[n] = x.res;
                            n += 1;
                            if let Some((rr, _)) = x.resolve {
                                att[n] = rr;
                                n += 1;
                            }
                        }
                        natt = n;
                    }
                    None => skip_img = false,
                }
            }
        }
        let heap_op = acc.iter().any(|a| a.range == Range::ImageHeap);
        let cur = self.cur_hint;
        for a in acc {
            let Some(sem) = access_sem(&op.kind, a) else {
                info.invalid = true;
                continue;
            };
            match a.range {
                Range::Memory => {
                    if sem.read {
                        info.wild_r |= sem.stage;
                    }
                    if sem.write {
                        info.wild_w |= sem.stage;
                    }
                }
                Range::ImageHeap => info.heap |= sem.stage,
                _ if a.flags & access_flags::CPU_ONLY != 0 && !sem.write => {
                    if matches!(a.range, Range::Buffer { .. }) {
                        info.host_r |= sem.stage;
                    }
                }
                Range::Buffer { offset, len } if skip_buf && !sem.write => {
                    info.buf_r |= sem.stage;
                    let hi = offset.saturating_add(len);
                    let own_w = bw[..nbw]
                        .iter()
                        .any(|&(r, l, h)| r == a.res && offset < h && l < hi);
                    if !own_w {
                        if self.buf_memo_hit(a.res, offset, hi, sem.stage, sem.access) {
                            self.subs_partial = true;
                            continue;
                        }
                        if let Some(t) = self.find_buf_track(a.res)
                            && self.range_noop(t, offset, hi, sem.stage, sem.access, None, cur)
                        {
                            self.buf_memo_set(a.res, offset, hi, sem.stage, sem.access);
                            self.subs_partial = true;
                            continue;
                        }
                    }
                    let t = self.track(a.res, BUFFER_PLANE, false);
                    self.subs.push(Sub {
                        track: t,
                        res: a.res,
                        lo: offset,
                        hi,
                        stage: sem.stage,
                        access: sem.access,
                        read: sem.read,
                        write: sem.write,
                        layout: Layout::Undefined,
                        image: false,
                        attach: false,
                        feedback_ok: false,
                        discard: false,
                        heap: false,
                        fused: false,
                        usage: a.usage,
                        aspect: 0,
                        mip: 0,
                    });
                }
                Range::Image(r)
                    if skip_img
                        && !sem.write
                        && !att[..natt].contains(&a.res)
                        && self.image_read_noop(a, &sem, &r, heap_op, cur) =>
                {
                    self.subs_partial = true;
                }
                Range::Buffer { offset, len } => {
                    let t = self.track(a.res, BUFFER_PLANE, false);
                    let res = a.res;
                    if sem.read {
                        info.buf_r |= sem.stage;
                    }
                    if sem.write {
                        info.buf_w |= sem.stage;
                    }
                    self.subs.push(Sub {
                        track: t,
                        res,
                        lo: offset,
                        hi: offset.saturating_add(len),
                        stage: sem.stage,
                        access: sem.access,
                        read: sem.read,
                        write: sem.write,
                        layout: Layout::Undefined,
                        image: false,
                        attach: false,
                        feedback_ok: false,
                        discard: false,
                        heap: false,
                        fused: false,
                        usage: a.usage,
                        aspect: 0,
                        mip: 0,
                    });
                }
                Range::Image(r) => {
                    if sem.write {
                        info.image_write = true;
                    }
                    for ab in aspect_bits(r.aspects) {
                        for mip in r.mip_base..r.mip_base + r.mip_count {
                            let t = self.track(a.res, plane(aspect_index(ab), mip), true);
                            self.subs.push(Sub {
                                track: t,
                                res: a.res,
                                lo: r.layer_base as u64,
                                hi: r.layer_end(),
                                stage: sem.stage,
                                access: sem.access,
                                read: sem.read,
                                write: sem.write,
                                layout: preferred_layout(a.usage, ab),
                                image: true,
                                attach: false,
                                feedback_ok: false,
                                discard: false,
                                heap: false,
                                fused: false,
                                usage: a.usage,
                                aspect: ab,
                                mip,
                            });
                        }
                    }
                }
            }
        }
        info
    }

    /// Two accesses of one op on overlapping image ranges with different layouts: General.
    fn resolve_op_layouts(&mut self) {
        // Per track (see `fit_subs_to_pass`): the result does not depend on the order.
        let (cand, groups) = self.marks.shared_image_subs(&self.subs, true);
        self.marks.cached = true;
        for w in groups.windows(2) {
            let g = &cand[w[0] as usize..w[1] as usize];
            let mut changed = true;
            while changed {
                changed = false;
                for (cx, &x) in g.iter().enumerate() {
                    let x = x as usize;
                    for &y in &g[cx + 1..] {
                        let y = y as usize;
                        let (a, b) = (self.subs[x], self.subs[y]);
                        if a.track == b.track && a.lo < b.hi && b.lo < a.hi && a.layout != b.layout
                        {
                            self.subs[x].layout = Layout::General;
                            self.subs[y].layout = Layout::General;
                            changed = true;
                        }
                    }
                }
            }
        }
        self.marks.cand = cand;
        self.marks.groups = groups;
    }

    // ------------------------------------------------------------------ probe and apply

    /// True if some sub conflicts with an access inside the open node.
    /// The first hazard whose source lies inside the open node (the op cannot join it).
    fn probe(&self, out: &Plan) -> Option<Hazard> {
        let cur = self.cur_id(out);
        for s in &self.subs {
            let segs = &self.tracks[s.track as usize].segs;
            let hz = |kind, g: &Seg, src_stage: u16, src_access: u16| Hazard {
                kind,
                res: s.res,
                image: s.image,
                lo: g.lo.max(s.lo),
                hi: g.hi.min(s.hi),
                src_stage,
                src_access,
                dst_stage: s.stage,
                dst_access: s.access,
                dst_usage: s.usage,
            };
            for g in segs.range(s.lo, s.hi) {
                let w_exists = g.w_node != NO_NODE;
                let w_in = w_exists && g.w_node == cur && !g.w_pre;
                let r_in = g.r_stage != 0 && g.r_node == cur;
                let need_trans = s.image && g.layout != s.layout;
                if need_trans {
                    let heap_in = self.heap_r_stage != 0 && self.heap_r_node == cur;
                    if w_in || r_in || heap_in || (g.w_pre && g.trans_node == cur) {
                        return Some(hz(HazardKind::Layout, g, g.w_stage | g.r_stage, g.w_access));
                    }
                    continue;
                }
                if w_in
                    && !(s.feedback_ok && g.w_attach)
                    && !same_epoch_write(self.trust, self.epoch, g)
                {
                    let k = if s.write {
                        HazardKind::Waw
                    } else {
                        HazardKind::Raw
                    };
                    return Some(hz(k, g, g.w_stage, g.w_access));
                }
                if s.write && r_in && !same_epoch_reads(self.trust && !s.heap, self.epoch, g) {
                    return Some(hz(HazardKind::War, g, g.r_stage, 0));
                }
            }
            if s.image
                && s.write
                && self.heap_r_stage != 0
                && self.heap_r_node == cur
                && !self.heap_war_same_epoch(s)
            {
                return Some(Hazard {
                    kind: HazardKind::HeapWar,
                    res: s.res,
                    image: true,
                    lo: s.lo,
                    hi: s.hi,
                    src_stage: self.heap_r_stage,
                    src_access: access::SAMPLED_READ,
                    dst_stage: s.stage,
                    dst_access: s.access,
                    dst_usage: s.usage,
                });
            }
        }
        None
    }

    /// Whether the image write `s` needs no ordering after the unordered image-heap reads:
    /// with `trust`, a storage write in the same title epoch as every heap read it is not yet
    /// ordered after. The title placed no barrier between them, so its shaders did not sample
    /// (through the heap) an image it writes concurrently. Attachment writes are always
    /// ordered; transitions always follow heap reads (their source stages include them). The
    /// written track becomes heap-dirty as every write does, so a heap read of a later epoch
    /// still orders after the write.
    #[inline]
    fn heap_war_same_epoch(&self, s: &Sub) -> bool {
        if !self.trust || s.attach {
            return false;
        }
        let e = self.epoch;
        stage_indices(self.heap_r_stage).all(|r| {
            stage_indices(s.stage)
                .all(|d| matches!(self.heap_r_ep[r][d], 0) || self.heap_r_ep[r][d] == e)
        })
    }

    /// Order a first GPU write `s` after the host-only reads of earlier inputs it is not yet
    /// ordered after (same-epoch reads excepted under `trust`); returns the source stages.
    fn host_war(&mut self, s: &Sub, full: u64) -> u16 {
        if self.host_prev_node < full {
            self.host_prev_ep = [[0; stage::COUNT]; stage::COUNT];
        }
        let e = self.epoch;
        let ep = &mut self.host_prev_ep;
        let same = self.trust
            && stage_indices(self.host_prev_stage)
                .all(|r| stage_indices(s.stage).all(|d| ep[r][d] == 0 || ep[r][d] == e));
        if same {
            return 0;
        }
        let mut un = 0;
        for r in stage_indices(self.host_prev_stage) {
            for d in stage_indices(s.stage) {
                if ep[r][d] != 0 {
                    un |= 1 << r;
                    ep[r][d] = 0;
                }
            }
        }
        un
    }

    /// At the end of an input: its host-only reads become "earlier input" reads. Within one
    /// input they cannot alias a GPU write (the backend marks a read host-only only when no
    /// GPU write of the input or before overlaps it); a later input's first write may.
    fn carry_host_reads(&mut self) {
        if self.host_cur_stage == 0 {
            return;
        }
        for st in stage_indices(self.host_cur_stage) {
            for e in &mut self.host_prev_ep[st] {
                if *e == 0 {
                    *e = self.host_cur_ep[st];
                }
            }
        }
        self.host_prev_stage |= self.host_cur_stage;
        self.host_prev_node = self.host_cur_node;
        self.host_cur_stage = 0;
        self.host_cur_ep = [0; stage::COUNT];
    }

    fn apply(&mut self, i: u32, op: &Op, info: OpInfo, need_full: bool, out: &mut Plan) {
        if let Some(n) = self.open.as_mut() {
            n.gpu_ops += 1;
        }
        self.apply_inner(info, need_full, out);
        let _ = (i, op);
    }

    /// Phase A (barriers against the pre-op state), then phase B (state update).
    fn apply_inner(&mut self, info: OpInfo, need_full: bool, out: &mut Plan) {
        let cur = self.cur_id(out);
        if need_full {
            if let Some(n) = self.open.as_mut() {
                n.full = true;
            }
            self.full_node = cur;
            self.wild.full_at(cur);
            self.force_full = false;
        }
        if info.wild_r | info.wild_w != 0 {
            out.stats.wildcard_ops += 1;
        }
        if info.heap != 0 {
            out.stats.heap_read_ops += 1;
        }
        let full = self.full_node;
        let mut g = MemBarrier::default();
        let explain = self.explain.is_some();
        let (trust, epoch) = (self.trust, self.epoch);
        if explain && need_full {
            self.note_part(
                false,
                true,
                Hazard {
                    kind: HazardKind::Raw,
                    res: 0,
                    image: false,
                    lo: 0,
                    hi: 0,
                    src_stage: stage::ALL,
                    src_access: access::ALL,
                    dst_stage: stage::ALL,
                    dst_access: access::ALL,
                    dst_usage: Usage::Storage,
                },
            );
        }
        let mut parts = std::mem::take(&mut self.node_parts);
        let mut heap_keep = std::mem::take(&mut self.heap_keep);
        heap_keep.clear();
        if info.heap != 0 {
            heap_keep.extend_from_slice(&self.heap_pre_keep);
        }
        // Phase A. A read on a track no write of the op touches is recorded right after its
        // phase-A work (one visit instead of two; phase B skips it).
        let gw = self.marks.next_gen();
        for s in &self.subs {
            if s.write {
                self.marks.stamp[s.track as usize] = gw;
            }
        }
        let mut fused_tracks = std::mem::take(&mut self.fused_scratch);
        fused_tracks.clear();
        for si in 0..self.subs.len() {
            let s = self.subs[si];
            let part = |kind, seg: &Seg, src_stage: u16, src_access: u16, transition| BarrierPart {
                node: 0,
                transition,
                full: false,
                hazard: Hazard {
                    kind,
                    res: s.res,
                    image: s.image,
                    lo: seg.lo,
                    hi: seg.hi,
                    src_stage,
                    src_access,
                    dst_stage: s.stage,
                    dst_access: s.access,
                    dst_usage: s.usage,
                },
            };
            if s.write && !s.image {
                self.buf_memo_invalidate(s.res, s.lo, s.hi);
            }
            if s.write && !s.image && self.host_prev_stage != 0 {
                // A first GPU write of a range (never written before): an earlier input may
                // have read it host-only (untracked). Order it after those reads.
                if self.tracks[s.track as usize]
                    .segs
                    .range(s.lo, s.hi)
                    .any(|g| !g.written)
                {
                    let un = self.host_war(&s, full);
                    if un != 0 {
                        g.src_stage |= un;
                        g.dst_stage |= s.stage;
                        if explain {
                            let seg = Seg {
                                lo: s.lo,
                                hi: s.hi,
                                ..Seg::fresh(Layout::Undefined, false)
                            };
                            parts.push(part(HazardKind::War, &seg, un, 0, false));
                        }
                    }
                }
            }
            let fuse = s.read && !s.write && !s.heap && !self.marks.is(s.track, gw);
            let tr = &mut self.tracks[s.track as usize];
            let (res, pl, ridx) = (tr.res, tr.plane, tr.ridx);
            // Fast path: nothing to do for this access (common for repeated reads).
            {
                let mut need = false;
                let mut done = true;
                let p = tr.segs.seek(s.lo);
                for g in tr.segs.range_mut_at(p, s.hi) {
                    g.norm(full);
                    done &= g.r_node == cur
                        && g.r_stage & s.stage == s.stage
                        && stage_indices(s.stage).all(|st| g.r_ord[st] == 0);
                    let w_exists = g.w_node != NO_NODE;
                    let w_in = w_exists && g.w_node == cur && !g.w_pre;
                    let unseen = w_exists
                        && !(w_in && s.feedback_ok && g.w_attach)
                        && !covered(&g.vis, s.stage, s.access);
                    if s.heap && unseen && same_epoch_write(trust, epoch, g) {
                        // A same-epoch write the heap read is not ordered after: the track
                        // stays heap-dirty (a heap read of a later epoch must see it).
                        heap_keep.push(s.track);
                    }
                    if (s.image && g.layout != s.layout)
                        || (unseen && !same_epoch_write(trust, epoch, g))
                        || (s.write
                            && g.r_stage != 0
                            && !same_epoch_reads(trust && !s.heap, epoch, g)
                            && stage_indices(g.r_stage).any(|r| g.r_ord[r] & s.stage != s.stage))
                    {
                        need = true;
                        break;
                    }
                }
                let heap_war = s.image && s.write && self.heap_r_stage != 0;
                if !need && !heap_war {
                    if fuse {
                        self.subs[si].fused = true;
                        if !done {
                            self.res[ridx as usize].version += 1;
                            let tr = &mut self.tracks[s.track as usize];
                            let p = tr.segs.split_range(s.lo, s.hi, &mut self.seg_pool);
                            record_read(&mut tr.segs, p, &s, cur, epoch);
                            tr.segs.merge_around_at(p, s.hi, &mut self.seg_pool);
                            fused_tracks.push(s.track);
                        }
                    }
                    continue;
                }
            }
            self.res[ridx as usize].version += 1;
            let tr = &mut self.tracks[s.track as usize];
            let p = tr.segs.split_range(s.lo, s.hi, &mut self.seg_pool);
            for seg in tr.segs.range_mut_at(p, s.hi) {
                seg.norm(full);
                let w_exists = seg.w_node != NO_NODE;
                if s.image && seg.layout != s.layout {
                    let old = if !seg.written || s.discard {
                        Layout::Undefined
                    } else {
                        seg.layout
                    };
                    let mut src_stage = (if w_exists { seg.w_stage } else { 0 }) | seg.r_stage;
                    // A transition is a write: it must also follow image-heap reads.
                    src_stage |= self.heap_r_stage;
                    let src_access = if w_exists {
                        seg.w_access & access::WRITES
                    } else {
                        0
                    };
                    self.trans.push(ImageBarrier {
                        res,
                        aspect: aspect_bit_of_plane(pl),
                        layer_base: seg.lo as u16,
                        layer_count: (seg.hi.min(MAX_LAYERS as u64) - seg.lo) as u16,
                        old,
                        new: s.layout,
                        mip_base: pl % MAX_MIPS,
                        mip_count: 1,
                        src_stage,
                        src_access,
                        dst_stage: s.stage,
                        dst_access: s.access,
                    });
                    if explain {
                        parts.push(part(HazardKind::Layout, seg, src_stage, src_access, true));
                    }
                    seg.trans = (self.trans.len() - 1) as u32;
                    seg.trans_node = cur;
                    seg.layout = s.layout;
                    seg.w_node = cur;
                    seg.w_pre = true;
                    seg.w_attach = false;
                    seg.w_stage = s.stage;
                    seg.w_access = 0;
                    seg.vis = [0; stage::COUNT];
                    for st in stage_indices(s.stage) {
                        seg.vis[st] = s.access;
                    }
                    seg.r_stage = 0;
                    seg.r_ord = [0; stage::COUNT];
                    // Its visibility is limited to this op's stages: heap reads must re-check.
                    if !tr.dirty {
                        tr.dirty = true;
                        self.heap_dirty.push(s.track);
                    }
                    continue;
                }
                let w_in = w_exists && seg.w_node == cur && !seg.w_pre;
                let unseen = w_exists
                    && !(w_in && s.feedback_ok && seg.w_attach)
                    && !covered(&seg.vis, s.stage, s.access);
                if s.heap && unseen && same_epoch_write(trust, epoch, seg) {
                    heap_keep.push(s.track);
                }
                if unseen && !same_epoch_write(trust, epoch, seg) {
                    if seg.w_pre && seg.trans_node == cur {
                        let e = &mut self.trans[seg.trans as usize];
                        e.dst_stage |= s.stage;
                        e.dst_access |= s.access;
                    } else {
                        g.src_stage |= seg.w_stage;
                        g.src_access |= seg.w_access & access::WRITES;
                        g.dst_stage |= s.stage;
                        g.dst_access |= s.access;
                        if explain {
                            let k = if s.write {
                                HazardKind::Waw
                            } else {
                                HazardKind::Raw
                            };
                            parts.push(part(k, seg, seg.w_stage, seg.w_access, false));
                        }
                    }
                    for st in stage_indices(s.stage) {
                        seg.vis[st] |= s.access;
                    }
                }
                if s.write && seg.r_stage != 0 && !same_epoch_reads(trust && !s.heap, epoch, seg) {
                    let mut un = 0;
                    for r in stage_indices(seg.r_stage) {
                        if seg.r_ord[r] & s.stage != s.stage {
                            un |= 1 << r;
                            seg.r_ord[r] |= s.stage;
                        }
                    }
                    if un != 0 {
                        g.src_stage |= un;
                        g.dst_stage |= s.stage;
                        if explain {
                            parts.push(part(HazardKind::War, seg, un, 0, false));
                        }
                    }
                }
            }
            if fuse {
                self.subs[si].fused = true;
                let tr = &mut self.tracks[s.track as usize];
                record_read(&mut tr.segs, p, &s, cur, epoch);
                tr.segs.merge_around_at(p, s.hi, &mut self.seg_pool);
                fused_tracks.push(s.track);
            }
            if s.image && s.write && self.heap_r_stage != 0 {
                if self.heap_r_node < full {
                    self.heap_r_ep = [[0; stage::COUNT]; stage::COUNT];
                }
                let mut un = 0;
                if !self.heap_war_same_epoch(&s) {
                    for r in stage_indices(self.heap_r_stage) {
                        for d in stage_indices(s.stage) {
                            if self.heap_r_ep[r][d] != 0 {
                                un |= 1 << r;
                                self.heap_r_ep[r][d] = 0;
                            }
                        }
                    }
                }
                if un != 0 {
                    g.src_stage |= un;
                    g.dst_stage |= s.stage;
                    if explain {
                        let seg = Seg {
                            lo: s.lo,
                            hi: s.hi,
                            ..Seg::fresh(Layout::Undefined, false)
                        };
                        parts.push(part(HazardKind::HeapWar, &seg, un, 0, false));
                    }
                }
            }
        }
        self.node_parts = parts;
        if info.heap != 0 {
            // Heap subs are added only for heap reads, so `heap_keep` is empty otherwise.
            // Heap-read tracks are clean now (sampleable, visible to every shader stage).
            let g = self.marks.next_gen();
            for &t in &self.heap_scratch {
                self.marks.set(t, g);
            }
            for &t in &heap_keep {
                self.marks.set(t, 0);
            }
            let marks = &self.marks;
            let tracks = &mut self.tracks;
            self.heap_dirty.retain(|&t| {
                let cleaned = marks.is(t, g);
                if cleaned {
                    tracks[t as usize].dirty = false;
                }
                !cleaned
            });
        }
        self.heap_keep = heap_keep;
        // Phase B: writes, then reads.
        for pass_writes in [true, false] {
            for si in 0..self.subs.len() {
                let s = self.subs[si];
                if s.write != pass_writes || (!s.write && !s.read) || s.heap || s.fused {
                    // Heap reads are recorded globally (`heap_r_*`), not per range.
                    continue;
                }
                let t = s.track as usize;
                let tr = &mut self.tracks[t];
                if !s.write {
                    // Fast path: already recorded as an unordered read of this node.
                    let done = tr.segs.range(s.lo, s.hi).all(|g| {
                        g.r_node == cur
                            && g.r_stage & s.stage == s.stage
                            && stage_indices(s.stage).all(|st| g.r_ord[st] == 0)
                    });
                    if done {
                        continue;
                    }
                }
                let ridx = tr.ridx as usize;
                self.res[ridx].version += 1;
                let tr = &mut self.tracks[t];
                let p = tr.segs.split_range(s.lo, s.hi, &mut self.seg_pool);
                for seg in tr.segs.range_mut_at(p, s.hi) {
                    if s.write && s.feedback_ok && seg.w_attach && seg.w_node == cur && !seg.w_pre {
                        // Feedback write onto an attachment of this pass: the attachment write
                        // (and the store at pass end) stays the last write; widen it.
                        seg.w_stage |= s.stage;
                        seg.w_access |= s.access & access::WRITES;
                        continue;
                    }
                    if s.write {
                        // A same-epoch earlier write was not ordered before this one: both
                        // stay pending (later accesses order after both).
                        let merge = same_epoch_write(trust && !s.heap, epoch, seg)
                            && !covered(&seg.vis, s.stage, s.access);
                        if merge {
                            seg.w_stage |= s.stage;
                            seg.w_access |= s.access & access::WRITES;
                        } else {
                            seg.w_stage = s.stage;
                            seg.w_access = s.access & access::WRITES;
                        }
                        seg.w_node = cur;
                        seg.w_pre = false;
                        seg.w_attach = s.attach;
                        seg.w_epoch = epoch;
                        seg.vis = [0; stage::COUNT];
                        // Reads not ordered before this write (same epoch) stay pending.
                        let mut keep = 0;
                        if trust {
                            for r in stage_indices(seg.r_stage) {
                                if seg.r_ord[r] & s.stage != s.stage {
                                    keep |= 1 << r;
                                }
                            }
                        }
                        seg.r_stage = keep;
                        for (r, ord) in seg.r_ord.iter_mut().enumerate().take(stage::COUNT) {
                            if keep & (1 << r) == 0 {
                                *ord = 0;
                            }
                        }
                        seg.written = true;
                        seg.trans_node = NO_NODE;
                        seg.trans = NO_IDX;
                    } else {
                        if seg.r_stage == 0 {
                            seg.r_epoch = epoch;
                        }
                        seg.r_stage |= s.stage;
                        seg.r_node = cur;
                        for st in stage_indices(s.stage) {
                            seg.r_ord[st] = 0;
                        }
                    }
                }
                tr.segs.merge_around_at(p, s.hi, &mut self.seg_pool);
                if tr.image && !tr.dirty {
                    let ab = aspect_bit_of_plane(tr.plane);
                    if s.write
                        || !tr.segs.iter().all(|g| {
                            g.lo >= MAX_LAYERS as u64 || untouched(g) || sampleable(g.layout, ab)
                        })
                    {
                        tr.dirty = true;
                        self.heap_dirty.push(t as u32);
                    }
                }
            }
        }
        // Fused reads: the heap-dirty check phase B would have made.
        for &t in &fused_tracks {
            let tr = &mut self.tracks[t as usize];
            if tr.image && !tr.dirty {
                let ab = aspect_bit_of_plane(tr.plane);
                if !tr.segs.iter().all(|g| {
                    g.lo >= MAX_LAYERS as u64 || untouched(g) || sampleable(g.layout, ab)
                }) {
                    tr.dirty = true;
                    self.heap_dirty.push(t);
                }
            }
        }
        self.fused_scratch = fused_tracks;
        // Transitions without a write (layout changes for reads) can also make a track dirty.
        for si in 0..self.subs.len() {
            let s = self.subs[si];
            if s.image && !s.write && !sampleable(s.layout, s.aspect) {
                let t = s.track as usize;
                if !self.tracks[t].dirty {
                    self.tracks[t].dirty = true;
                    self.heap_dirty.push(t as u32);
                }
            }
        }
        if info.heap != 0 {
            self.heap_r_stage |= info.heap;
            self.heap_r_node = cur;
            for st in stage_indices(info.heap) {
                for e in &mut self.heap_r_ep[st] {
                    if *e == 0 {
                        *e = epoch;
                    }
                }
            }
        }
        if info.host_r != 0 {
            self.host_cur_stage |= info.host_r;
            self.host_cur_node = cur;
            for st in stage_indices(info.host_r) {
                if self.host_cur_ep[st] == 0 {
                    self.host_cur_ep[st] = epoch;
                }
            }
        }
        // Wildcard bookkeeping.
        let w = &mut self.wild;
        w.cur_bw |= info.buf_w;
        w.cur_br |= info.buf_r;
        w.cur_ww |= info.wild_w;
        w.cur_wr |= info.wild_r;
        if info.buf_w | info.buf_r | info.wild_w | info.wild_r != 0 {
            w.cur_max = cur;
        }
        if let Some(n) = self.open.as_mut() {
            n.g.src_stage |= g.src_stage;
            n.g.src_access |= g.src_access;
            n.g.dst_stage |= g.dst_stage;
            n.g.dst_access |= g.dst_access;
        }
    }

    // ------------------------------------------------------------------ nodes and batches

    fn open_node(&mut self, kind: NodeKind, safe: Option<SafeReason>, _out: &mut Plan) {
        debug_assert!(self.open.is_none());
        self.trans.clear();
        self.retired_in_open.clear();
        if kind != NodeKind::Pass {
            self.pass = None;
        }
        self.open = Some(NodeBuild {
            kind,
            start: self.pending_start,
            gpu_ops: 0,
            pass: NONE,
            safe,
            g: MemBarrier::default(),
            full: false,
            hint: self.hint_open,
        });
    }

    fn finish_barriers(&mut self, out: &mut Plan, full: bool, g: MemBarrier) -> BarrierSet {
        let img_start = out.image_barriers.len() as u32;
        // Merge transitions of adjacent mips with the same (res, aspect, layers, layouts).
        self.trans.sort_unstable_by_key(|b| {
            (
                b.res,
                b.aspect,
                b.layer_base,
                b.layer_count,
                b.old,
                b.new,
                b.mip_base,
            )
        });
        let mut k = 0;
        while k < self.trans.len() {
            let mut b = self.trans[k];
            let mut j = k + 1;
            while j < self.trans.len() {
                let c = self.trans[j];
                if (c.res, c.aspect, c.layer_base, c.layer_count, c.old, c.new)
                    == (b.res, b.aspect, b.layer_base, b.layer_count, b.old, b.new)
                    && c.mip_base == b.mip_base + b.mip_count
                {
                    b.mip_count += 1;
                    b.src_stage |= c.src_stage;
                    b.src_access |= c.src_access;
                    b.dst_stage |= c.dst_stage;
                    b.dst_access |= c.dst_access;
                    j += 1;
                } else {
                    break;
                }
            }
            out.image_barriers.push(b);
            k = j;
        }
        self.trans.clear();
        let global = if full {
            Some(MemBarrier {
                src_stage: stage::ALL,
                src_access: access::ALL,
                dst_stage: stage::ALL,
                dst_access: access::ALL,
            })
        } else if g.is_empty() {
            None
        } else {
            Some(g)
        };
        BarrierSet {
            global,
            img_start,
            img_len: out.image_barriers.len() as u32 - img_start,
        }
    }

    fn close(&mut self, end: u32, out: &mut Plan) {
        let Some(n) = self.open.take() else { return };
        let end = end.max(n.start);
        let pre = self.finish_barriers(out, n.full, n.g);
        self.count_hint(&pre, n.hint, out);
        self.push_node(
            n,
            end,
            pre,
            BarrierSet {
                img_start: out.image_barriers.len() as u32,
                ..Default::default()
            },
            out,
        );
    }

    fn close_safe(&mut self, end: u32, out: &mut Plan) {
        let Some(n) = self.open.take() else { return };
        let pre = self.finish_barriers(out, true, n.g);
        self.count_hint(&pre, n.hint, out);
        let post = BarrierSet {
            global: Some(MemBarrier {
                src_stage: stage::ALL,
                src_access: access::ALL,
                dst_stage: stage::ALL,
                dst_access: access::ALL,
            }),
            img_start: out.image_barriers.len() as u32,
            img_len: 0,
        };
        let id = self.cur_id(out);
        self.push_node(n, end, pre, post, out);
        self.full_node = id + 1;
        self.wild.full_at(id + 1);
        self.wild.cur_bw = 0;
        self.wild.cur_br = 0;
        self.wild.cur_ww = 0;
        self.wild.cur_wr = 0;
    }

    fn count_hint(&self, pre: &BarrierSet, hint: bool, out: &mut Plan) {
        if !pre.is_empty() {
            if hint {
                out.stats.hints_with_barrier += 1;
            } else {
                out.stats.barriers_without_hint += 1;
            }
        }
    }

    fn push_node(
        &mut self,
        n: NodeBuild,
        end: u32,
        pre: BarrierSet,
        post: BarrierSet,
        out: &mut Plan,
    ) {
        if let Some(e) = self.explain.as_mut() {
            let node = out.nodes.len() as u32;
            e.parts.extend(self.node_parts.drain(..).map(|mut p| {
                p.node = node;
                p
            }));
        }
        match n.kind {
            NodeKind::Pass => out.stats.passes += 1,
            NodeKind::Group => out.stats.groups += 1,
            NodeKind::Empty => out.stats.empty_nodes += 1,
            NodeKind::Present => {}
        }
        out.nodes.push(Node {
            kind: n.kind,
            ops_start: n.start,
            ops_end: end,
            gpu_ops: n.gpu_ops,
            pre,
            post,
            pass: n.pass,
            safe: n.safe,
        });
        self.pending_start = end;
        if n.kind != NodeKind::Pass {
            self.pass = None;
        }
    }

    fn push_empty(&mut self, end: u32, out: &mut Plan) {
        if self.pending_start >= end {
            return;
        }
        let img_start = out.image_barriers.len() as u32;
        out.stats.empty_nodes += 1;
        out.nodes.push(Node {
            kind: NodeKind::Empty,
            ops_start: self.pending_start,
            ops_end: end,
            gpu_ops: 0,
            pre: BarrierSet {
                img_start,
                ..Default::default()
            },
            post: BarrierSet {
                img_start,
                ..Default::default()
            },
            pass: NONE,
            safe: None,
        });
        self.pending_start = end;
    }

    fn maybe_size_cut(&mut self, out: &mut Plan) {
        if self.ops_since_cut >= self.cfg.max_batch_ops && self.open.is_none() {
            out.stats.split_cut += 1;
            self.cut(out);
        }
    }

    fn cut(&mut self, out: &mut Plan) {
        debug_assert!(self.open.is_none());
        let node_end = out.nodes.len() as u32;
        let labels_end = out.labels.len() as u32;
        // Labels after the last node's end belong to the next batch.
        let last_op = out.nodes.last().map_or(0, |n| n.ops_end);
        let mut le = self.batch_labels_start;
        while le < labels_end && out.labels[le as usize] < last_op {
            le += 1;
        }
        if node_end == self.batch_node_start {
            return;
        }
        out.batches.push(Batch {
            node_start: self.batch_node_start,
            node_end,
            wait: self.batch_wait.take(),
            labels_start: self.batch_labels_start,
            labels_len: le - self.batch_labels_start,
        });
        out.stats.batches += 1;
        self.batch_node_start = node_end;
        self.batch_labels_start = le;
        self.ops_since_cut = 0;
    }
}

/// Record the read `s` on the segments from `p` (exactly covering `[s.lo, s.hi)`).
#[inline]
fn record_read(segs: &mut SegList, p: Pos, s: &Sub, cur: u64, epoch: u64) {
    for seg in segs.range_mut_at(p, s.hi) {
        if seg.r_stage == 0 {
            seg.r_epoch = epoch;
        }
        seg.r_stage |= s.stage;
        seg.r_node = cur;
        for st in stage_indices(s.stage) {
            seg.r_ord[st] = 0;
        }
    }
}

fn s_res(s: &Sub) -> ResourceId {
    s.res
}

/// Never accessed: no layout, no contents (image layers beyond the real extent look like this).
fn untouched(g: &Seg) -> bool {
    g.layout == Layout::Undefined && !g.written && g.w_node == NO_NODE && g.r_stage == 0
}

fn aspect_bit_of_plane(plane: u8) -> u8 {
    match plane / MAX_MIPS {
        0 => aspect::COLOR,
        1 => aspect::DEPTH,
        _ => aspect::STENCIL,
    }
}

fn push_att(ps: &mut PassState, res: ResourceId, r: &ImageRange, layout: Layout) {
    for ab in aspect_bits(r.aspects) {
        if ps.n < ps.att.len() {
            ps.att[ps.n] = (
                res,
                ab,
                r.mip_base,
                r.layer_base as u64,
                r.layer_end(),
                layout,
            );
            ps.n += 1;
        }
    }
}

fn unreachable_ps(target: u32) -> PassState {
    PassState {
        target,
        att: [(0, 0, 0, 0, 0, Layout::Undefined); 18],
        n: 0,
        depth_layout: None,
    }
}

/// Per-track scratch marks with generation stamps (no clearing between uses).
#[derive(Default)]
struct Marks {
    cur_gen: u32,
    stamp: Vec<u32>,
    count: Vec<u32>,
    /// Scratch lists (returned by `shared_image_subs`, handed back after use).
    cand: Vec<u32>,
    /// `cand` / `groups` hold the grouped result for the current `Planner::subs`.
    cached: bool,
    groups: Vec<u32>,
    group_of: Vec<u32>,
    fill: Vec<u32>,
}

impl Marks {
    fn grow(&mut self, n: usize) {
        if self.stamp.len() < n {
            self.stamp.resize(n, 0);
            self.count.resize(n, 0);
            self.group_of.resize(n, 0);
        }
    }
    #[inline]
    fn next_gen(&mut self) -> u32 {
        self.cur_gen = self.cur_gen.wrapping_add(1);
        if self.cur_gen == 0 {
            self.stamp.fill(0);
            self.cur_gen = 1;
        }
        self.cur_gen
    }
    #[inline]
    fn set(&mut self, t: u32, g: u32) {
        self.stamp[t as usize] = g;
    }
    #[inline]
    fn is(&self, t: u32, g: u32) -> bool {
        self.stamp[t as usize] == g
    }
    /// The non-attachment image subs whose track is shared with another such sub (the only
    /// subs between which layout conflicts exist), as `(indices, group bounds)`: with
    /// `grouped`, one group per track (in order of first appearance, indices ascending inside),
    /// else one group holding all of them in sub order.
    fn shared_image_subs(&mut self, subs: &[Sub], grouped: bool) -> (Vec<u32>, Vec<u32>) {
        self.cached = false;
        let mut cand = std::mem::take(&mut self.cand);
        let mut groups = std::mem::take(&mut self.groups);
        cand.clear();
        groups.clear();
        let g = self.next_gen();
        let mut shared = false;
        for s in subs {
            if s.image && !s.attach {
                let t = s.track as usize;
                if self.stamp[t] != g {
                    self.stamp[t] = g;
                    self.count[t] = 1;
                } else {
                    self.count[t] += 1;
                    shared = true;
                }
            }
        }
        if !shared {
            return (cand, groups);
        }
        if !grouped {
            for (i, s) in subs.iter().enumerate() {
                if s.image && !s.attach && self.count[s.track as usize] >= 2 {
                    cand.push(i as u32);
                }
            }
            groups.extend_from_slice(&[0, cand.len() as u32]);
            return (cand, groups);
        }
        // Counting sort by group: `group_of[t]` = group index (valid while `stamp[t] == g2`).
        let g2 = self.next_gen();
        let mut fill = std::mem::take(&mut self.fill);
        fill.clear();
        let mut total = 0u32;
        for s in subs {
            if !s.image || s.attach {
                continue;
            }
            let t = s.track as usize;
            if self.count[t] < 2 || self.stamp[t] == g2 {
                continue;
            }
            self.stamp[t] = g2;
            self.group_of[t] = fill.len() as u32;
            groups.push(total);
            fill.push(total);
            total += self.count[t];
        }
        groups.push(total);
        cand.resize(total as usize, 0);
        for (i, s) in subs.iter().enumerate() {
            if s.image && !s.attach && self.stamp[s.track as usize] == g2 {
                let k = self.group_of[s.track as usize] as usize;
                cand[fill[k] as usize] = i as u32;
                fill[k] += 1;
            }
        }
        self.fill = fill;
        (cand, groups)
    }
}

/// Segments of one track: disjoint, sorted, covering `[0, u64::MAX)`. Up to `SEG_CHUNK`
/// segments live in one vector (`small`: image tracks); beyond that in chunks of at most
/// `SEG_CHUNK`, so a split or merge moves a few segments, not the whole list (the buffer track
/// of guest memory holds thousands). `keys[c]` = `hi` of the last segment of chunk `c`.
#[derive(Default)]
struct SegList {
    small: Vec<Seg>,
    chunks: Vec<Vec<Seg>>,
    keys: Vec<u64>,
    len: usize,
}

const SEG_CHUNK: usize = 32;

/// Position of a segment in a `SegList`: (chunk, index).
type Pos = (usize, usize);

/// Iterator over the segments from a position while `lo < hi`.
struct SegIter<'a> {
    chunks: &'a [Vec<Seg>],
    c: usize,
    i: usize,
    hi: u64,
}

impl<'a> Iterator for SegIter<'a> {
    type Item = &'a Seg;
    #[inline]
    fn next(&mut self) -> Option<&'a Seg> {
        loop {
            let ch = self.chunks.get(self.c)?;
            if let Some(s) = ch.get(self.i) {
                if s.lo >= self.hi {
                    self.c = usize::MAX;
                    return None;
                }
                self.i += 1;
                return Some(s);
            }
            self.c += 1;
            self.i = 0;
        }
    }
}

impl SegList {
    #[inline]
    fn view(&self) -> &[Vec<Seg>] {
        if self.chunks.is_empty() {
            std::slice::from_ref(&self.small)
        } else {
            &self.chunks
        }
    }

    #[inline]
    fn view_mut(&mut self) -> &mut [Vec<Seg>] {
        if self.chunks.is_empty() {
            std::slice::from_mut(&mut self.small)
        } else {
            &mut self.chunks
        }
    }

    fn clear(&mut self, pool: &mut Vec<Vec<Seg>>) {
        for mut c in self.chunks.drain(..) {
            c.clear();
            pool.push(c);
        }
        self.small.clear();
        self.keys.clear();
        self.len = 0;
    }

    fn reset(&mut self, seg: Seg, pool: &mut Vec<Vec<Seg>>) {
        self.clear(pool);
        self.small.push(seg);
        self.len = 1;
    }

    fn len(&self) -> usize {
        self.len
    }

    /// Position of the first segment with `hi > lo`.
    #[inline]
    fn seek(&self, lo: u64) -> Pos {
        let v = self.view();
        let c = if self.keys.len() <= 1 {
            0
        } else {
            self.keys.partition_point(|&h| h <= lo)
        };
        match v.get(c) {
            Some(ch) => {
                // Image tracks hold a handful of segments: scan; the buffer track: search.
                let i = if ch.len() <= 4 {
                    ch.iter().position(|s| s.hi > lo).unwrap_or(ch.len())
                } else {
                    ch.partition_point(|s| s.hi <= lo)
                };
                (c, i)
            }
            None => (c, 0),
        }
    }

    fn iter(&self) -> impl Iterator<Item = &Seg> {
        self.view().iter().flatten()
    }

    /// The segments overlapping `[lo, hi)`, in order.
    #[inline]
    fn range(&self, lo: u64, hi: u64) -> SegIter<'_> {
        self.range_at(self.seek(lo), hi)
    }

    #[inline]
    fn range_at(&self, p: Pos, hi: u64) -> SegIter<'_> {
        SegIter {
            chunks: self.view(),
            c: p.0,
            i: p.1,
            hi,
        }
    }

    /// The segments from `p` while `lo < hi`, mutably.
    #[inline]
    fn range_mut_at(&mut self, p: Pos, hi: u64) -> impl Iterator<Item = &mut Seg> {
        let v = self.view_mut();
        let n = v.len();
        v[p.0.min(n)..]
            .iter_mut()
            .enumerate()
            .flat_map(move |(k, ch)| ch[if k == 0 { p.1 } else { 0 }..].iter_mut())
            .take_while(move |s| s.lo < hi)
    }

    fn insert(&mut self, c: usize, i: usize, seg: Seg, pool: &mut Vec<Vec<Seg>>) -> Pos {
        if self.chunks.is_empty() {
            if self.small.len() < SEG_CHUNK {
                self.small.insert(i, seg);
                self.len += 1;
                return (0, i);
            }
            // Switch to chunks.
            let mut ch = pool.pop().unwrap_or_else(|| Vec::with_capacity(SEG_CHUNK));
            ch.append(&mut self.small);
            self.chunks.push(ch);
            self.keys.push(0);
            self.fix_key(0);
        }
        let (c, i) = if self.chunks[c].len() >= SEG_CHUNK {
            // Split the full chunk in halves.
            let half = SEG_CHUNK / 2;
            let mut nc = pool.pop().unwrap_or_else(|| Vec::with_capacity(SEG_CHUNK));
            nc.extend(self.chunks[c].drain(half..));
            self.chunks.insert(c + 1, nc);
            self.keys.insert(c + 1, 0);
            self.fix_key(c + 1);
            self.fix_key(c);
            if i > half { (c + 1, i - half) } else { (c, i) }
        } else {
            (c, i)
        };
        self.chunks[c].insert(i, seg);
        self.fix_key(c);
        self.len += 1;
        (c, i)
    }

    #[inline]
    fn fix_key(&mut self, c: usize) {
        if let Some(s) = self.chunks.get(c).and_then(|ch| ch.last()) {
            self.keys[c] = s.hi;
        }
    }

    /// Split segments so that `[lo, hi)` is covered exactly by whole segments; the position
    /// of the first of them.
    fn split_range(&mut self, lo: u64, hi: u64, pool: &mut Vec<Vec<Seg>>) -> Pos {
        // One search: walk from the segment holding `lo` to the one holding `hi`.
        let p = self.seek(lo);
        let (mut c, mut i) = p;
        {
            let v = self.view();
            while let Some(ch) = v.get(c) {
                match ch.get(i) {
                    None => {
                        c += 1;
                        i = 0;
                    }
                    Some(g) if g.hi < hi => i += 1,
                    Some(_) => break,
                }
            }
        }
        let nchunks = self.chunks.len();
        if let Some(seg) = self.view_mut().get_mut(c).and_then(|ch| ch.get_mut(i))
            && seg.lo < hi
            && hi < seg.hi
        {
            let mut s2 = *seg;
            s2.lo = hi;
            seg.hi = hi;
            self.insert(c, i + 1, s2, pool);
        }
        // An insert after `p` leaves it valid unless chunks were created or split.
        let (c, i) = if self.chunks.len() != nchunks {
            self.seek(lo)
        } else {
            p
        };
        let Some(seg) = self.view_mut().get_mut(c).and_then(|ch| ch.get_mut(i)) else {
            return (c, i);
        };
        if seg.lo >= lo {
            return (c, i);
        }
        let mut s2 = *seg;
        s2.lo = lo;
        seg.hi = lo;
        self.insert(c, i + 1, s2, pool)
    }

    /// Merge equal neighbours among the segments of `[lo, hi)` (whole segments starting at
    /// `p`, as returned by `split_range`) plus the one before and the one after.
    fn merge_around_at(&mut self, p: Pos, hi: u64, pool: &mut Vec<Vec<Seg>>) {
        let (mut c, mut i) = p;
        let small = self.chunks.is_empty();
        // Step back to the previous segment.
        if i > 0 {
            i -= 1;
        } else if c > 0 {
            c -= 1;
            i = self.chunks[c].len() - 1;
        }
        loop {
            let v = self.view_mut();
            // Next position after (c, i).
            let (nc, ni) = if i + 1 < v[c].len() {
                (c, i + 1)
            } else if c + 1 < v.len() {
                (c + 1, 0)
            } else {
                return;
            };
            // The window ends with the segment starting at `hi`.
            let next = &v[nc][ni];
            if next.lo > hi {
                return;
            }
            if v[c][i].same_state(next) {
                let nhi = next.hi;
                v[c][i].hi = nhi;
                v[nc].remove(ni);
                self.len -= 1;
                if small {
                    continue;
                }
                if self.chunks[nc].is_empty() {
                    let mut e = self.chunks.remove(nc);
                    e.clear();
                    pool.push(e);
                    self.keys.remove(nc);
                } else {
                    self.fix_key(nc);
                }
                self.fix_key(c);
            } else {
                c = nc;
                i = ni;
            }
        }
    }
}
