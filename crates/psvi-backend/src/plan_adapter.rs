//! Resolved ops -> plan input (REVIEW-1 B1, S1-S5): the one adapter between the resolve
//! contract (`psvi_ir::resolved`) and the plan contract (`psvi_ir::plan::input`). It lives in
//! the assembly layer so neither stage depends on the other.
//!
//! Every resolved op becomes a plan op with [`OpMeta`] (op identity, packet, host action),
//! except state resets (already applied to the snapshots by scan; nothing to order):
//!
//! | Resolved | Plan op | Host action |
//! |---|---|---|
//! | Draw | `Draw { target, depth }` + accesses; target set from `RenderTargets` (depth read-only honoured) | - |
//! | Dispatch | `Dispatch { indirect }` + accesses | - |
//! | Label | `Sync(Label { value, urgent })` | `Label` (address, value, width) |
//! | Drain | `Sync(Drain { value })` | `Label` |
//! | Wait | `Sync(Wait { id: plan op index })` | - |
//! | Event, EventOnly | `Sync(PartialFlush { event })` | - |
//! | CacheAction | `Sync(CacheAction { base, size, flags: coher_cntl })` | - |
//! | PfpSync, WaitFlipDone | `Sync(PfpSync)` (an ordering point; flip-buffer availability is the presentation side's) | - |
//! | MemWrite | `Sync(Label { value: 0, urgent: false })`: a batch-completion host action like a label | `MemWrite` |
//! | Flip | `Present` | `Present` |
//! | Unsupported | `Copy` in the safe lane (full barriers around it) | `RawRange` |
//!
//! # Resource identity
//! Guest memory is one buffer resource ([`GUEST_MEMORY`]) addressed by guest byte offset.
//! Images are interned by their guest storage (REVIEW-2 N7): address, extent, layers, mips and
//! samples of the [`ImageKey`]; format and tile mode are views of that storage (a render target
//! later sampled as R32 or through an sRGB/UNORM twin is the same image, with its contents).
//! Two views of one image (other formats, mip / layer windows) share the id, and the window is
//! the access range. The first sighting of an image emits `Define { layout: General, init: true }`
//! before the op; different storage at an address that already has a live image emits `Retire`
//! of the old id first (address reuse). An image not used for [`IMAGE_MAX_AGE`] frames is retired
//! at the next frame start, and retired ids are reused after [`ID_REUSE_DELAY`] frames, so live
//! images and ids stay bounded over long play (the planner's state is bounded under id reuse).
//! Guest buffer ranges from descriptors without a real size (`bytes >= UNBOUNDED_BYTES`) are
//! capped at [`UNBOUNDED_CAP`], so they do not order unrelated ops. Overlap between an image and buffer accesses
//! to the same bytes is not modelled yet (needs `psvi-cache` resource identity).
//!
//! Memory identity (`psvi_ir::alias`): guest-memory ranges and image addresses are taken in
//! their canonical form from the resolved segment (`canonical_ranges`, `canonical_base`), so
//! two guest addresses of one physical page are one resource and the planner orders them.
//! Segments without canonical data (generation 0) are their own canonical form.

use psvi_ir::plan::input::{
    self as pi, Access, AccessKind, Attachment, DepthUse, HostAction, ImageRange, Layout, OpKind,
    OpMeta, PlanInput, Range, ResourceId, SyncKind, TargetSet, Usage,
};
use psvi_ir::resolved::{
    AccessUsage, ImageKey, ImageWindow, MemWriteSource, ResolvedKind, ResolvedOp, ResolvedSegment,
    ShaderWork,
};
use psvi_ir::{OpId, SafeReason, Span32};
use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};

/// The buffer resource standing for all guest memory (ranges are guest addresses).
pub const GUEST_MEMORY: ResourceId = 0;
/// Frames an image may go unused before it is retired.
pub const IMAGE_MAX_AGE: u32 = 8;
/// Frames a retired id waits before it is reused.
pub const ID_REUSE_DELAY: u32 = 4;
/// A guest range at least this long comes from a descriptor without a real size.
pub const UNBOUNDED_BYTES: u64 = 0xffff_ff00;
/// What such a range is capped at (the binder's largest buffer copy).
pub const UNBOUNDED_CAP: u64 = 64 << 20;

/// Counters of the adapter.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AdapterStats {
    pub ops_in: u64,
    pub ops_out: u64,
    pub draws: u64,
    pub dispatches: u64,
    pub labels: u64,
    pub mem_writes: u64,
    pub presents: u64,
    pub syncs: u64,
    pub unsupported: u64,
    pub state_resets_dropped: u64,
    pub defines: u64,
    pub retires: u64,
    pub target_sets: u64,
    /// Guest-memory reads marked host-only by [`PlanAdapter::mark_host_only`] / left tracked.
    pub host_only_reads: u64,
    pub tracked_reads: u64,
    /// Images retired because they went unused for [`IMAGE_MAX_AGE`] frames.
    pub aged_out: u64,
    /// Ids handed out again after [`ID_REUSE_DELAY`] frames.
    pub ids_reused: u64,
    /// Guest ranges capped at [`UNBOUNDED_CAP`].
    pub unbounded_capped: u64,
    /// Shadow guest-memory accesses of image accesses and render targets.
    pub shadows: u64,
}

/// The adapter (keep one per stream: it carries image identities across frames).
#[derive(Default)]
pub struct PlanAdapter {
    /// Live images: id and the last frame that used them.
    images: FxHashMap<StorageKey, (ResourceId, u32)>,
    /// Retired ids with the frame they were retired in (reused after [`ID_REUSE_DELAY`]).
    free: std::collections::VecDeque<(ResourceId, u32)>,
    /// The frame of the ops being appended.
    frame: Option<u32>,
    by_addr: FxHashMap<u64, StorageKey>,
    next: ResourceId,
    acc: Vec<Access>,
    pending: Vec<(OpKind, OpId)>,
    /// Guest-memory ranges any GPU op has written (disjoint, merged; lo -> hi).
    gpu_written: std::collections::BTreeMap<u64, u64>,
    pub stats: AdapterStats,
    /// Image accesses and render targets also access their guest memory (default on): see
    /// [`PlanAdapter::new`].
    pub aliasing_shadows: bool,
}

/// The guest storage of an image: what the bytes are, independent of the view format.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct StorageKey {
    address: u64,
    width: u32,
    height: u32,
    layers: u32,
    mips: u8,
    samples: u8,
}

impl From<ImageKey> for StorageKey {
    fn from(k: ImageKey) -> Self {
        Self {
            address: k.address,
            width: k.width,
            height: k.height,
            layers: k.layers,
            mips: k.mips,
            samples: k.samples,
        }
    }
}

fn kind_of(read: bool, write: bool) -> AccessKind {
    match (read, write) {
        (true, true) => AccessKind::ReadWrite,
        (false, true) => AccessKind::Write,
        _ => AccessKind::Read,
    }
}

fn image_range(w: &ImageWindow, default_aspects: u8) -> ImageRange {
    ImageRange {
        aspects: if w.aspects == 0 {
            default_aspects
        } else {
            w.aspects
        },
        mip_base: w.mip_base.min(pi::MAX_MIPS - 1),
        mip_count: w
            .mip_count
            .clamp(1, pi::MAX_MIPS - w.mip_base.min(pi::MAX_MIPS - 1)),
        layer_base: w.layer_base,
        layer_count: w.layer_count.max(1),
    }
}

impl PlanAdapter {
    pub fn new() -> Self {
        Self {
            next: GUEST_MEMORY + 1,
            aliasing_shadows: true,
            ..Default::default()
        }
    }

    /// Marks guest-memory reads of `input` that no GPU op can have written as host-only
    /// (`access_flags::CPU_ONLY`): the planner then does not track them, so per-frame constants,
    /// chunk-pool data and other CPU-written data do not take part in planning. Call once per
    /// planned input, before planning it. The decision is the plan side's (REVIEW-1 S12): a
    /// range is GPU-written when any GPU write access of this input (look-ahead over the whole
    /// input, so a later write in the same input keeps an earlier read tracked) or of any
    /// earlier input overlaps it. The checker still tracks host-only reads and reports a GPU
    /// write to one.
    pub fn mark_host_only(&mut self, input: &mut PlanInput) {
        for a in &input.accesses {
            if a.res == GUEST_MEMORY
                && a.kind.writes()
                && let Range::Buffer { offset, len } = a.range
            {
                interval_insert(&mut self.gpu_written, offset, offset.saturating_add(len));
            }
        }
        for a in &mut input.accesses {
            if a.res != GUEST_MEMORY || a.kind.writes() {
                continue;
            }
            let Range::Buffer { offset, len } = a.range else {
                continue;
            };
            if interval_overlaps(&self.gpu_written, offset, offset.saturating_add(len)) {
                self.stats.tracked_reads += 1;
            } else {
                a.flags |= pi::access_flags::CPU_ONLY;
                self.stats.host_only_reads += 1;
            }
        }
    }

    /// Live image resources.
    pub fn live_images(&self) -> usize {
        self.images.len()
    }

    /// The id of an image, queueing Define / Retire ops (emitted before the op).
    fn image(&mut self, key: ImageKey, id: OpId) -> ResourceId {
        let key = StorageKey::from(key);
        let frame = self.frame.unwrap_or(0);
        if let Some(e) = self.images.get_mut(&key) {
            e.1 = frame;
            return e.0;
        }
        if let Some(old) = self.by_addr.insert(key.address, key)
            && let Some((old_res, _)) = self.images.remove(&old)
        {
            self.pending.push((OpKind::Retire { res: old_res }, id));
            self.free.push_back((old_res, frame));
            self.stats.retires += 1;
        }
        let r = match self.free.front() {
            Some(&(r, at)) if frame >= at.saturating_add(ID_REUSE_DELAY) => {
                self.free.pop_front();
                self.stats.ids_reused += 1;
                r
            }
            _ => {
                if self.next == GUEST_MEMORY {
                    self.next += 1;
                }
                let r = self.next;
                self.next = self.next.wrapping_add(1);
                r
            }
        };
        self.images.insert(key, (r, frame));
        self.pending.push((
            OpKind::Define {
                res: r,
                layout: Layout::General,
                init: true,
            },
            id,
        ));
        self.stats.defines += 1;
        r
    }

    /// Retires images unused for [`IMAGE_MAX_AGE`] frames (Retire ops queued before `id`).
    fn age_out(&mut self, id: OpId) {
        let frame = self.frame.unwrap_or(0);
        let mut old: Vec<(StorageKey, ResourceId)> = self
            .images
            .iter()
            .filter(|(_, (_, seen))| frame.saturating_sub(*seen) > IMAGE_MAX_AGE)
            .map(|(k, (r, _))| (*k, *r))
            .collect();
        old.sort_by_key(|x| x.1);
        for (k, r) in old {
            self.images.remove(&k);
            if self.by_addr.get(&k.address) == Some(&k) {
                self.by_addr.remove(&k.address);
            }
            self.pending.push((OpKind::Retire { res: r }, id));
            self.free.push_back((r, frame));
            self.stats.retires += 1;
            self.stats.aged_out += 1;
        }
    }

    fn flush_pending(&mut self, out: &mut PlanInput) {
        for (kind, id) in self.pending.drain(..) {
            out.push_meta(
                kind,
                0,
                None,
                &[],
                OpMeta {
                    id,
                    packet: 0,
                    host: HostAction::None,
                },
            );
            self.stats.ops_out += 1;
        }
    }

    fn accesses(&mut self, seg: &ResolvedSegment, w: &ShaderWork, id: OpId) {
        self.acc.clear();
        for (k, a) in seg.op_accesses(w).iter().enumerate() {
            let index = w.accesses.start as usize + k;
            let kind = kind_of(a.read, a.write);
            let flags = if a.host_only {
                pi::access_flags::CPU_ONLY
            } else {
                0
            };
            let len = if a.range.bytes >= UNBOUNDED_BYTES {
                self.stats.unbounded_capped += 1;
                UNBOUNDED_CAP
            } else {
                a.range.bytes.max(1)
            };
            let buffer = |usage| Access {
                res: GUEST_MEMORY,
                range: Range::Buffer {
                    offset: a.range.address,
                    len,
                },
                kind,
                usage,
                shader: a.stages,
                flags,
            };
            let acc = match a.usage {
                AccessUsage::UniformBuffer => buffer(Usage::Uniform),
                AccessUsage::StorageBuffer => buffer(Usage::Storage),
                AccessUsage::Vertex => buffer(Usage::Vertex),
                AccessUsage::Index => buffer(Usage::Index),
                AccessUsage::IndirectArgs => buffer(Usage::Indirect),
                AccessUsage::PageTable => Access {
                    res: GUEST_MEMORY,
                    range: Range::Memory,
                    kind,
                    usage: Usage::Storage,
                    shader: a.stages,
                    flags: 0,
                },
                AccessUsage::ImageHeap => Access {
                    res: GUEST_MEMORY,
                    range: Range::ImageHeap,
                    kind: AccessKind::Read,
                    usage: Usage::Sampled,
                    shader: a.stages,
                    flags: 0,
                },
                AccessUsage::Sampled | AccessUsage::StorageImage => {
                    let usage = if a.usage == AccessUsage::Sampled {
                        Usage::Sampled
                    } else {
                        Usage::Storage
                    };
                    match a.image {
                        Some((mut key, win)) => Access {
                            res: {
                                key.address = seg.canonical_base(key.address);
                                self.image(key, id)
                            },
                            range: Range::Image(image_range(&win, pi::aspect::COLOR)),
                            kind: if usage == Usage::Sampled {
                                AccessKind::Read
                            } else {
                                kind
                            },
                            usage,
                            shader: a.stages,
                            flags,
                        },
                        // An image access without identity: as guest memory.
                        None => buffer(Usage::Storage),
                    }
                }
            };
            // Image accesses also touch their guest memory (shadow, canonical pieces): an image
            // and a buffer on the same memory, or two partly overlapping images of different
            // identity, are ordered through it.
            if self.aliasing_shadows
                && acc.res != GUEST_MEMORY
                && matches!(acc.range, Range::Image(_))
                && a.range.bytes > 0
            {
                self.acc.push(acc);
                let shadow = Access {
                    res: GUEST_MEMORY,
                    range: Range::Buffer { offset: 0, len: 1 },
                    kind: acc.kind,
                    usage: Usage::Storage,
                    shader: a.stages,
                    flags: 0,
                };
                for r in seg.canonical_ranges(index) {
                    let mut s = shadow;
                    s.range = Range::Buffer {
                        offset: r.address,
                        len: r.bytes.clamp(1, UNBOUNDED_CAP),
                    };
                    self.acc.push(s);
                    self.stats.shadows += 1;
                }
                continue;
            }
            // Guest-memory ranges in canonical form: an access whose memory is aliased becomes
            // one access per canonical piece.
            if let (GUEST_MEMORY, Range::Buffer { .. }) = (acc.res, acc.range)
                && let psvi_ir::resolved::CanonRanges::Many(pieces) = seg.canonical_ranges(index)
            {
                for c in pieces {
                    let mut p = acc;
                    p.range = Range::Buffer {
                        offset: c.range.address,
                        len: c.range.bytes.clamp(1, len),
                    };
                    self.acc.push(p);
                }
                continue;
            }
            self.acc.push(acc);
        }
    }

    fn targets(
        &mut self,
        seg: &ResolvedSegment,
        w: &ShaderWork,
        id: OpId,
        out: &mut PlanInput,
    ) -> (u32, DepthUse) {
        let canon = |mut k: ImageKey| {
            k.address = seg.canonical_base(k.address);
            k
        };
        let mut t = TargetSet::default();
        let mut depth = DepthUse::None;
        if let Some(rt) = &w.targets {
            for c in rt.color.iter().flatten() {
                let slot = usize::from(c.slot.min(7));
                let res = self.image(canon(c.image), id);
                let resolve = c.resolve.map(|(k, win)| {
                    (
                        self.image(canon(k), id),
                        single_mip(&win, pi::aspect::COLOR),
                    )
                });
                t.color[slot] = Some(Attachment {
                    res,
                    range: single_mip(&c.window, pi::aspect::COLOR),
                    resolve,
                });
                let bpe = psvi_desc::format::BufferFormat(c.image.format as u16).element_bytes();
                self.shadow_target(canon(c.image), bpe, AccessKind::ReadWrite);
            }
            if let Some(d) = &rt.depth
                && (d.has_depth || d.has_stencil)
            {
                let mut aspects = 0;
                if d.has_depth {
                    aspects |= pi::aspect::DEPTH;
                }
                if d.has_stencil {
                    aspects |= pi::aspect::STENCIL;
                }
                let res = self.image(canon(d.image), id);
                let mut range = single_mip(&d.window, aspects);
                range.aspects = aspects;
                t.depth = Some(Attachment {
                    res,
                    range,
                    resolve: None,
                });
                let ro =
                    (!d.has_depth || d.depth_read_only) && (!d.has_stencil || d.stencil_read_only);
                depth = if ro {
                    DepthUse::ReadOnly
                } else {
                    DepthUse::ReadWrite
                };
                let kind = if ro {
                    AccessKind::Read
                } else {
                    AccessKind::ReadWrite
                };
                if d.has_depth {
                    let z = d.image.format & 0xff;
                    self.shadow_target(canon(d.image), if z == 1 { 2 } else { 4 }, kind);
                }
                if d.has_stencil && d.stencil_address != 0 {
                    let mut k = d.image;
                    k.address = d.stencil_address;
                    self.shadow_target(canon(k), 1, kind);
                }
            }
        }
        if out.targets.last() != Some(&t) {
            out.targets.push(t);
            self.stats.target_sets += 1;
        }
        (out.targets.len() as u32 - 1, depth)
    }

    /// Shadow guest-memory access of a render target (its estimated bytes: texels x element
    /// bytes x layers x samples, rounded up to 64 KiB tiles), in the fragment stage.
    fn shadow_target(&mut self, k: ImageKey, element_bytes: u32, kind: AccessKind) {
        if !self.aliasing_shadows || k.address == 0 {
            return;
        }
        let bytes = u64::from(k.width.max(1))
            * u64::from(k.height.max(1))
            * u64::from(element_bytes.max(1))
            * u64::from(k.layers.max(1))
            * u64::from(k.samples.max(1));
        self.acc.push(Access {
            res: GUEST_MEMORY,
            range: Range::Buffer {
                offset: k.address,
                len: bytes.next_multiple_of(64 << 10).min(UNBOUNDED_CAP),
            },
            kind,
            usage: Usage::Storage,
            shader: pi::shader::FRAGMENT,
            flags: 0,
        });
        self.stats.shadows += 1;
    }

    /// Appends `ops` (a range of `seg.ops`) to `out`.
    pub fn append_ops(&mut self, seg: &ResolvedSegment, ops: &[ResolvedOp], out: &mut PlanInput) {
        for op in ops {
            self.stats.ops_in += 1;
            if self.frame != Some(op.id.frame) {
                self.frame = Some(op.id.frame);
                self.age_out(op.id);
            }
            let mut host = HostAction::None;
            let mut safe = op.safe;
            let kind = match op.kind {
                ResolvedKind::Draw(w) => {
                    self.stats.draws += 1;
                    self.accesses(seg, &w, op.id);
                    let (target, depth) = self.targets(seg, &w, op.id, out);
                    OpKind::Draw { target, depth }
                }
                ResolvedKind::Dispatch(w) => {
                    self.stats.dispatches += 1;
                    self.accesses(seg, &w, op.id);
                    OpKind::Dispatch {
                        indirect: w.indirect.is_some(),
                    }
                }
                ResolvedKind::Label(l) => {
                    self.stats.labels += 1;
                    host = HostAction::Label(l);
                    OpKind::Sync(SyncKind::Label {
                        value: l.value,
                        urgent: l.urgent,
                    })
                }
                ResolvedKind::Drain(l) => {
                    self.stats.labels += 1;
                    host = HostAction::Label(l);
                    OpKind::Sync(SyncKind::Drain { value: l.value })
                }
                ResolvedKind::Wait(_) => {
                    self.stats.syncs += 1;
                    OpKind::Sync(SyncKind::Wait {
                        id: out.ops.len() as u32,
                    })
                }
                ResolvedKind::Event { event_type, .. } | ResolvedKind::EventOnly { event_type } => {
                    self.stats.syncs += 1;
                    OpKind::Sync(SyncKind::PartialFlush { event: event_type })
                }
                ResolvedKind::CacheAction {
                    coher_cntl,
                    base,
                    size,
                    ..
                } => {
                    self.stats.syncs += 1;
                    OpKind::Sync(SyncKind::CacheAction {
                        base,
                        size,
                        flags: coher_cntl,
                    })
                }
                ResolvedKind::PfpSync | ResolvedKind::WaitFlipDone { .. } => {
                    self.stats.syncs += 1;
                    OpKind::Sync(SyncKind::PfpSync)
                }
                ResolvedKind::MemWrite(mut m) => {
                    self.stats.mem_writes += 1;
                    // The payload moves with the action into the plan input's words.
                    if let MemWriteSource::Data(s) = m.source {
                        let before = out.words.len();
                        out.words.extend_from_slice(s.get(&seg.words));
                        m.source = MemWriteSource::Data(Span32::since(&out.words, before));
                    }
                    host = HostAction::MemWrite(m);
                    OpKind::Sync(SyncKind::Label {
                        value: 0,
                        urgent: false,
                    })
                }
                ResolvedKind::Flip(f) => {
                    self.stats.presents += 1;
                    host = HostAction::Present(f);
                    OpKind::Present
                }
                ResolvedKind::StateReset(_) => {
                    self.stats.state_resets_dropped += 1;
                    continue;
                }
                ResolvedKind::Unsupported { dwords, reason } => {
                    self.stats.unsupported += 1;
                    host = HostAction::RawRange { dwords };
                    safe = Some(safe.unwrap_or(reason));
                    OpKind::Copy
                }
            };
            if !kind_is_shader(&kind) {
                self.acc.clear();
            }
            self.flush_pending(out);
            if matches!(kind, OpKind::Copy) && safe.is_none() {
                safe = Some(SafeReason::UnsupportedRange);
            }
            let acc = std::mem::take(&mut self.acc);
            out.push_meta(
                kind,
                0,
                safe,
                &acc,
                OpMeta {
                    id: op.id,
                    packet: op.packet,
                    host,
                },
            );
            self.acc = acc;
            self.stats.ops_out += 1;
        }
    }

    /// Appends every op of a resolved segment.
    pub fn append(&mut self, seg: &ResolvedSegment, out: &mut PlanInput) {
        self.append_ops(seg, &seg.ops, out);
    }
}

/// Inserts `[lo, hi)` into a set of disjoint intervals, merging neighbours.
fn interval_insert(set: &mut std::collections::BTreeMap<u64, u64>, mut lo: u64, mut hi: u64) {
    if lo >= hi {
        return;
    }
    // An interval starting at or before `lo` that reaches it.
    if let Some((&l, &h)) = set.range(..=lo).next_back()
        && h >= lo
    {
        if h >= hi {
            return;
        }
        lo = l;
        set.remove(&l);
    }
    // Intervals starting inside `[lo, hi]`.
    while let Some((&l, &h)) = set.range(lo..=hi).next() {
        hi = hi.max(h);
        set.remove(&l);
    }
    set.insert(lo, hi);
}

/// Whether `[lo, hi)` overlaps the set.
fn interval_overlaps(set: &std::collections::BTreeMap<u64, u64>, lo: u64, hi: u64) -> bool {
    if lo >= hi {
        return false;
    }
    if let Some((_, &h)) = set.range(..=lo).next_back()
        && h > lo
    {
        return true;
    }
    set.range(lo..hi).next().is_some()
}

fn kind_is_shader(k: &OpKind) -> bool {
    matches!(k, OpKind::Draw { .. } | OpKind::Dispatch { .. })
}

fn single_mip(w: &ImageWindow, default_aspects: u8) -> ImageRange {
    let mut r = image_range(w, default_aspects);
    r.mip_count = 1;
    r
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn intervals_merge_and_overlap() {
        let mut s = std::collections::BTreeMap::new();
        interval_insert(&mut s, 10, 20);
        interval_insert(&mut s, 30, 40);
        assert!(interval_overlaps(&s, 15, 16));
        assert!(!interval_overlaps(&s, 20, 30));
        assert!(interval_overlaps(&s, 0, 11));
        interval_insert(&mut s, 18, 32);
        assert_eq!(s.len(), 1);
        assert_eq!(s.get(&10), Some(&40));
        interval_insert(&mut s, 40, 50);
        assert_eq!(s.get(&10), Some(&50));
        assert!(!interval_overlaps(&s, 50, 60));
    }
    use psvi_ir::resolved::*;
    use psvi_ir::{SnapshotId, Span32};

    fn key(addr: u64, w: u32) -> ImageKey {
        ImageKey {
            address: addr,
            format: 10,
            width: w,
            height: w,
            layers: 1,
            mips: 4,
            samples: 1,
            tile_mode: 0,
        }
    }

    fn win(mip_base: u8, mip_count: u8) -> ImageWindow {
        ImageWindow {
            mip_base,
            mip_count,
            layer_base: 0,
            layer_count: 1,
            aspects: 0,
        }
    }

    fn work(
        seg: &mut ResolvedSegment,
        acc: &[GuestAccess],
        targets: Option<RenderTargets>,
    ) -> ShaderWork {
        let before = seg.accesses.len();
        seg.accesses.extend_from_slice(acc);
        ShaderWork {
            snapshot: SnapshotId(1),
            stages: Span32::EMPTY,
            accesses: Span32::since(&seg.accesses, before),
            uploads: Span32::EMPTY,
            indirect: None,
            targets,
            state: None,
            gpu_dependent: false,
        }
    }

    fn sampled(k: ImageKey, w: ImageWindow) -> GuestAccess {
        GuestAccess {
            range: GuestRange {
                address: k.address,
                bytes: 4096,
            },
            read: true,
            write: false,
            usage: AccessUsage::Sampled,
            stages: pi::shader::FRAGMENT,
            host_only: false,
            image: Some((k, w)),
        }
    }

    fn storage_buf(addr: u64, write: bool) -> GuestAccess {
        GuestAccess {
            range: GuestRange {
                address: addr,
                bytes: 256,
            },
            read: true,
            write,
            usage: if write {
                AccessUsage::StorageBuffer
            } else {
                AccessUsage::UniformBuffer
            },
            stages: pi::shader::COMPUTE,
            host_only: false,
            image: None,
        }
    }

    /// A synthetic frame: dispatch writing a buffer, draw into a colour target + read-only
    /// depth sampling two views of one texture, a label with its address, a drain, a memory
    /// write, a raw unsupported range, a draw into a re-used address (Retire / Define), a flip.
    fn frame() -> ResolvedSegment {
        let mut s = ResolvedSegment {
            segment: 5,
            queue: 0,
            frame: 2,
            ..Default::default()
        };
        let id = |i| OpId::new(5, i, 0, 2);
        let d = work(&mut s, &[storage_buf(0x1000, true)], None);
        s.push_op(id(0), 0xa0, ResolvedKind::Dispatch(d), &[]);
        let tex = key(0x10_0000, 256);
        let rt = RenderTargets {
            color: [
                Some(ColorAttachment {
                    slot: 0,
                    image: key(0x20_0000, 1920),
                    window: win(0, 1),
                    view_format: 37,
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
            depth: Some(DepthAttachment {
                image: key(0x30_0000, 1920),
                window: win(0, 1),
                stencil_address: 0,
                view_format: 126,
                has_depth: true,
                has_stencil: false,
                depth_read_only: true,
                stencil_read_only: false,
            }),
            extent: [1920, 1080],
        };
        let w = work(
            &mut s,
            &[
                sampled(tex, win(0, 4)),
                sampled(tex, win(2, 1)),
                storage_buf(0x1000, false),
            ],
            Some(rt),
        );
        s.push_op(id(1), 0xb0, ResolvedKind::Draw(w), &[]);
        let label = LabelTarget {
            address: 0xE3B_F118,
            value: 77,
            width: Width::U64,
            urgent: true,
        };
        s.push_op(id(2), 0xc0, ResolvedKind::Label(label), &[]);
        s.push_op(
            id(3),
            0xd0,
            ResolvedKind::Drain(LabelTarget {
                value: 78,
                urgent: false,
                ..label
            }),
            &[],
        );
        s.words.extend([1, 2]);
        s.push_op(
            id(4),
            0xe0,
            ResolvedKind::MemWrite(MemWrite {
                dst: 0x5000,
                bytes: 8,
                source: MemWriteSource::Data(Span32::new(0, 2)),
                dst_sel: 5,
                src_sel: 0,
                control: 5 << 8,
            }),
            &[],
        );
        s.push_op(
            id(5),
            0xf0,
            ResolvedKind::Unsupported {
                dwords: 6,
                reason: SafeReason::CopyData,
            },
            &[SafeReason::CopyData],
        );
        s.push_op(
            id(6),
            0xf8,
            ResolvedKind::StateReset(StateReset::Context { op: 0 }),
            &[],
        );
        // The texture's address now holds a different image: Retire + Define.
        let w = work(&mut s, &[sampled(key(0x10_0000, 128), win(0, 1))], Some(rt));
        s.push_op(id(7), 0x100, ResolvedKind::Draw(w), &[]);
        s.push_op(
            id(8),
            0x110,
            ResolvedKind::Flip(FlipRequest {
                handle: 1,
                buffer_index: 0,
                flip_mode: 0,
                flip_arg: 0,
                label: 0,
            }),
            &[],
        );
        s.validate().unwrap();
        s
    }

    #[test]
    fn synthetic_frame_with_non_draw_ops_plans_and_checks() {
        let seg = frame();
        let mut ad = PlanAdapter::new();
        let mut input = PlanInput::default();
        ad.append(&seg, &mut input);
        input.validate().unwrap();
        assert_eq!(input.meta.len(), input.ops.len());
        let kinds: Vec<String> = input
            .ops
            .iter()
            .map(|o| match o.kind {
                OpKind::Define { .. } => "define".into(),
                OpKind::Retire { .. } => "retire".into(),
                OpKind::Draw { depth, .. } => format!("draw-{depth:?}"),
                OpKind::Dispatch { .. } => "dispatch".into(),
                OpKind::Sync(s) => format!("{s:?}")
                    .split([' ', '{'])
                    .next()
                    .unwrap()
                    .to_string(),
                OpKind::Present => "present".into(),
                OpKind::Copy => "copy".into(),
                OpKind::Clear { .. } => "clear".into(),
            })
            .collect();
        assert_eq!(
            kinds,
            [
                "dispatch",
                "define", // texture
                "define", // colour target
                "define", // depth
                "draw-ReadOnly",
                "Label",
                "Drain",
                "Label", // memory write as a batch-completion host action
                "copy",
                "retire",
                "define",
                "draw-ReadOnly",
                "present"
            ]
        );
        // Identity and host actions survive.
        let draw = input
            .ops
            .iter()
            .position(|o| matches!(o.kind, OpKind::Draw { .. }))
            .unwrap();
        assert_eq!(input.meta[draw].id, OpId::new(5, 1, 0, 2));
        assert_eq!(input.meta[draw].packet, 0xb0);
        let l = input.label_of(5).unwrap();
        assert_eq!((l.address, l.value, l.width), (0xE3B_F118, 77, Width::U64));
        assert!(matches!(input.meta[7].host, HostAction::MemWrite(_)));
        assert!(matches!(
            input.meta[8].host,
            HostAction::RawRange { dwords: 6 }
        ));
        assert_eq!(input.ops[8].safe, Some(SafeReason::CopyData));
        assert!(matches!(input.meta[12].host, HostAction::Present(_)));
        // Two views of one texture: one resource, two ranges (each followed by its shadow).
        let acc: Vec<&Access> = input
            .op_accesses(&input.ops[draw])
            .iter()
            .filter(|a| matches!(a.range, Range::Image(_)))
            .collect();
        assert_eq!(acc[0].res, acc[1].res);
        assert_ne!(acc[0].range, acc[1].range);
        assert_eq!(ad.stats.state_resets_dropped, 1);
        assert_eq!((ad.stats.defines, ad.stats.retires), (4, 1));
        assert_eq!(ad.stats.target_sets, 1, "identical target sets are shared");
        // The planner accepts it, and the checker proves the plan safe.
        let mut planner = psvi_plan::Planner::new(psvi_plan::Config::default());
        let mut plan = psvi_plan::Plan::default();
        planner.plan(&input, &mut plan).unwrap();
        let mut checker = psvi_plan::Checker::new(psvi_plan::WildcardOrdering::TitleSyncPoints);
        checker.check(&input, &plan).unwrap();
        assert_eq!(plan.stats.draws, 2);
        assert_eq!(plan.stats.safe_lane, 1);
        // Every label op of every batch resolves to its guest address.
        let labels = crate::labels::batch_label_writes(&input, &plan);
        let all: Vec<_> = labels.iter().flat_map(|(_, w)| w.iter().copied()).collect();
        assert_eq!(
            all.iter().map(|w| (w.address, w.value)).collect::<Vec<_>>(),
            [(0xE3B_F118, 77), (0xE3B_F118, 78)]
        );
    }

    /// A render target sampled later through another format is the same image (REVIEW-2 N7):
    /// no Retire, one Define, one resource id.
    #[test]
    fn format_views_share_the_storage_identity() {
        let mut ad = PlanAdapter::new();
        let id = OpId::new(1, 0, 0, 0);
        let a = ad.image(key(0x50_0000, 256), id);
        let mut srgb = key(0x50_0000, 256);
        srgb.format = 11;
        srgb.tile_mode = 3;
        let b = ad.image(srgb, id);
        assert_eq!(a, b);
        assert_eq!((ad.stats.defines, ad.stats.retires), (1, 0));
        // Different storage at the address: address reuse.
        let c = ad.image(key(0x50_0000, 512), id);
        assert_ne!(a, c);
        assert_eq!((ad.stats.defines, ad.stats.retires), (2, 1));
    }

    #[test]
    fn depth_read_write_and_reused_ids_across_frames() {
        let seg = frame();
        let mut ad = PlanAdapter::new();
        let mut a = PlanInput::default();
        ad.append(&seg, &mut a);
        let mut b = PlanInput::default();
        ad.append(&seg, &mut b);
        // Second frame: the images seen last are still live, the first texture key was retired
        // and comes back (retire the newer one, define again).
        assert!(
            b.ops
                .iter()
                .filter(|o| matches!(o.kind, OpKind::Define { .. }))
                .count()
                >= 1
        );
        let rt = RenderTargets {
            depth: Some(DepthAttachment {
                image: key(0x30_0000, 1920),
                window: win(0, 1),
                stencil_address: 0x40_0000,
                view_format: 130,
                has_depth: true,
                has_stencil: true,
                depth_read_only: true,
                stencil_read_only: false,
            }),
            ..Default::default()
        };
        let mut s = ResolvedSegment::default();
        let w = work(&mut s, &[], Some(rt));
        s.push_op(OpId::new(9, 0, 0, 3), 0x200, ResolvedKind::Draw(w), &[]);
        let mut c = PlanInput::default();
        ad.append(&s, &mut c);
        let draw = c.ops.last().unwrap();
        assert!(matches!(
            draw.kind,
            OpKind::Draw {
                depth: DepthUse::ReadWrite,
                ..
            }
        ));
        let t = c.targets.last().unwrap().depth.unwrap();
        assert_eq!(t.range.aspects, pi::aspect::DEPTH | pi::aspect::STENCIL);
    }

    #[test]
    fn unused_images_age_out_and_ids_are_reused_after_the_delay() {
        let mut a = PlanAdapter::new();
        let mut out = PlanInput::default();
        // Frame 0 samples image A; frames 1.. sample only image B.
        let seg_of = |frame: u32, k: ImageKey| {
            let mut s = ResolvedSegment {
                frame,
                ..Default::default()
            };
            let w = work(&mut s, &[sampled(k, win(0, 1))], None);
            s.push_op(
                OpId::new(frame, 0, 0, frame),
                0,
                ResolvedKind::Dispatch(w),
                &[],
            );
            s
        };
        let ka = key(0x10_0000, 64);
        let kb = key(0x20_0000, 64);
        a.append(&seg_of(0, ka), &mut out);
        for f in 1..=(IMAGE_MAX_AGE + ID_REUSE_DELAY + 2) {
            a.append(&seg_of(f, kb), &mut out);
        }
        assert_eq!(a.stats.aged_out, 1);
        assert_eq!(a.live_images(), 1);
        // A new image after the delay takes A's id again.
        let kc = key(0x30_0000, 64);
        a.append(&seg_of(100, kc), &mut out);
        assert_eq!(a.stats.ids_reused, 1);
        assert!(a.next <= 3, "ids stay bounded");
    }

    #[test]
    fn unbounded_ranges_are_capped() {
        let mut a = PlanAdapter::new();
        let mut out = PlanInput::default();
        let mut s = ResolvedSegment::default();
        let mut g = storage_buf(0x1000, true);
        g.range.bytes = 0xffff_ff00;
        let w = work(&mut s, &[g], None);
        s.push_op(OpId::new(0, 0, 0, 0), 0, ResolvedKind::Dispatch(w), &[]);
        a.append(&s, &mut out);
        assert_eq!(a.stats.unbounded_capped, 1);
        assert!(out.accesses.iter().all(|x| match x.range {
            Range::Buffer { len, .. } => len == UNBOUNDED_CAP,
            _ => true,
        }));
    }

    /// Memory identity: a buffer written through one guest address and an image read through
    /// another address of the same memory meet in canonical form (one guest-memory range, one
    /// image id).
    #[test]
    fn canonical_ranges_and_bases_give_one_identity() {
        let mut a = PlanAdapter::new();
        a.aliasing_shadows = false;
        let mut out = PlanInput::default();
        let mut s = ResolvedSegment::default();
        // Op 0 writes 0x2000..0x2100 seen canonically at 0x1000; op 1 reads 0x1000.
        let w0 = work(&mut s, &[storage_buf(0x2000, true)], None);
        s.push_canon(0, &[(0x1000, 0x80), (0x9000, 0x80)]);
        s.push_op(OpId::new(0, 0, 0, 0), 0, ResolvedKind::Dispatch(w0), &[]);
        let w1 = work(&mut s, &[storage_buf(0x1000, false)], None);
        s.push_op(OpId::new(0, 1, 0, 0), 0, ResolvedKind::Dispatch(w1), &[]);
        // Two image views at different guest addresses of one canonical image.
        let (k1, k2) = (key(0x50_0000, 64), key(0x60_0000, 64));
        let w2 = work(
            &mut s,
            &[sampled(k1, win(0, 1)), sampled(k2, win(0, 1))],
            None,
        );
        s.push_canon_base(0x60_0000, 0x50_0000);
        s.push_op(OpId::new(0, 2, 0, 0), 0, ResolvedKind::Draw(w2), &[]);
        s.validate().unwrap();
        a.append(&s, &mut out);
        let bufs: Vec<(u64, u64)> = out
            .accesses
            .iter()
            .filter_map(|x| match x.range {
                Range::Buffer { offset, len } => Some((offset, len)),
                _ => None,
            })
            .collect();
        assert_eq!(bufs, vec![(0x1000, 0x80), (0x9000, 0x80), (0x1000, 256)]);
        let imgs: Vec<ResourceId> = out
            .accesses
            .iter()
            .filter(|x| matches!(x.range, Range::Image(_)))
            .map(|x| x.res)
            .collect();
        assert_eq!(imgs.len(), 2);
        assert_eq!(imgs[0], imgs[1]);
        assert_eq!(a.stats.defines, 1);
    }

    /// Aliasing: a texture sampled from memory a dispatch wrote as a buffer, and a buffer read
    /// from memory a draw rendered into, are ordered through the shadow guest-memory accesses
    /// (without them the planner sees unrelated resources). The checker accepts both plans.
    #[test]
    fn images_and_buffers_on_the_same_memory_are_ordered() {
        let plan = |shadows: bool| {
            let mut a = PlanAdapter::new();
            a.aliasing_shadows = shadows;
            let mut s = ResolvedSegment::default();
            let w0 = work(&mut s, &[storage_buf(0x10000, true)], None);
            s.push_op(OpId::new(0, 0, 0, 0), 0, ResolvedKind::Dispatch(w0), &[]);
            let w1 = work(&mut s, &[sampled(key(0x10000, 32), win(0, 1))], None);
            s.push_op(OpId::new(0, 1, 0, 0), 0, ResolvedKind::Dispatch(w1), &[]);
            let mut rt = RenderTargets::default();
            rt.color[0] = Some(ColorAttachment {
                slot: 0,
                image: key(0x80000, 64),
                window: win(0, 1),
                view_format: 37,
                resolve: None,
            });
            rt.extent = [64, 64];
            let w2 = work(&mut s, &[], Some(rt));
            s.push_op(OpId::new(0, 2, 0, 0), 0, ResolvedKind::Draw(w2), &[]);
            let w3 = work(&mut s, &[storage_buf(0x80100, false)], None);
            s.push_op(OpId::new(0, 3, 0, 0), 0, ResolvedKind::Dispatch(w3), &[]);
            s.validate().unwrap();
            let mut out = PlanInput::default();
            a.append(&s, &mut out);
            a.mark_host_only(&mut out);
            let mut planner = psvi_plan::Planner::new(psvi_plan::Config::default());
            let mut p = psvi_ir::plan::output::Plan::default();
            planner.plan(&out, &mut p).unwrap();
            let mut checker = psvi_plan::Checker::new(psvi_plan::WildcardOrdering::Strict);
            checker.check(&out, &p).unwrap();
            (a.stats, p.stats.barrier_cmds)
        };
        let (on, b_on) = plan(true);
        let (off, b_off) = plan(false);
        assert_eq!(off.shadows, 0);
        // One shadow for the sampled image, one for the colour target.
        assert_eq!(on.shadows, 2);
        // The texture read and the buffer read after the draw are tracked (GPU-written memory).
        assert!(on.tracked_reads >= off.tracked_reads + 2);
        assert!(b_on > b_off, "{b_on} barriers with shadows, {b_off} without");
    }
}
