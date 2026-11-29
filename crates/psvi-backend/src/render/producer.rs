//! Producer waits: which ops a host waits for when their pipeline is still compiling, and the
//! time bounds of those waits (pure logic; the live entry applies it, `psvi-ffi` `live.rs`).
//!
//! A host that never waits (`WaitMode::Off`, the live default before) skips an op whose pipeline
//! is not ready and taints its side-effect writes ([`super::Lowering::refuse_host`]). That costs
//! one frame for work the title redoes every frame, but an op the title issues once (a clear of
//! a persistent structure, a lookup-table or atlas build, a probe, a cached layer) is lost for
//! good: with carried taint ([`super::TaintCarry`]) its readers stay refused, and its render
//! targets (never tainted: they are not side effects) are sampled as the zero clear a new target
//! starts with. [`WaitClass::persists`] names the ops whose loss outlives the frame:
//! - every dispatch (its results are memory; the reference renderer's asynchronous mode never
//!   skips a dispatch either, renderCompute.cpp);
//! - draws with side-effect writes, exactly the accesses [`super::Lowering`]'s refusal taints
//!   (any write access but the image-heap wildcard: storage buffers, storage images, sampled
//!   images written, page-table writes);
//! - full-screen passes: rect lists, or direct draws of at most 6 vertices / indices and one
//!   instance (the reference's `full_screen` of renderDraw.cpp: "skipping them left whole frames
//!   grey"), which is where clears, lookup tables and post passes live;
//! - draws whose colour targets are all at most 1024 x 1024 (the reference's mode 3 "a draw the
//!   game may make only once into a cached layer would be lost for good": glyph atlases, probes,
//!   cached layers).
//!
//! Ordinary geometry (anything else, depth writers included) may still be skipped: the title
//! draws it again next frame.

use psvi_ir::resolved::{AccessUsage, GuestAccess, ResolvedKind, ResolvedOp, ResolvedSegment};
use psvi_ir::{DrawKind, Op};
use std::time::{Duration, Instant};

use super::lower::{ModuleSource, PipelineDesc};

/// Which ops wait for their pipeline (`PSVI_RENDER_PIPELINE_WAIT`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum WaitMode {
    /// Never wait: a not-ready op is skipped and its side-effect writes tainted.
    Off,
    /// Wait for ops whose loss persists ([`WaitClass::persists`]); skip ordinary geometry.
    #[default]
    Producers,
    /// Wait for every op.
    All,
}

impl WaitMode {
    /// `0` / `off`, `producers`, `1` / `all` (`1` is the former boolean switch).
    pub fn parse(v: &str) -> Option<Self> {
        match v {
            "0" | "off" => Some(Self::Off),
            "producers" => Some(Self::Producers),
            "1" | "all" => Some(Self::All),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Producers => "producers",
            Self::All => "all",
        }
    }

    /// Whether an op of class `c` waits under this mode.
    pub fn waits(self, c: WaitClass) -> bool {
        match self {
            Self::Off => false,
            Self::Producers => c.persists(),
            Self::All => true,
        }
    }
}

/// Why an op's loss would (or would not) outlive its frame; the first that applies.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum WaitClass {
    Dispatch,
    SideEffects,
    FullScreen,
    SmallTargets,
    /// Ordinary geometry: redrawn next frame.
    Ordinary,
}

impl WaitClass {
    pub fn persists(self) -> bool {
        !matches!(self, Self::Ordinary)
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Dispatch => "dispatch",
            Self::SideEffects => "side-effect writes",
            Self::FullScreen => "full-screen pass",
            Self::SmallTargets => "small targets",
            Self::Ordinary => "ordinary",
        }
    }
}

/// Largest colour target (width and height) of a draw counted as [`WaitClass::SmallTargets`].
pub const SMALL_TARGET: u32 = 1024;

/// An access the refusal of an op taints (`Lowering::refuse`): every write but the image-heap
/// wildcard (its images are not known per access).
pub fn taints(a: &GuestAccess) -> bool {
    a.write && a.usage != AccessUsage::ImageHeap
}

/// Whether the op has side-effect writes (an access [`taints`]).
pub fn side_effect_writes(seg: &ResolvedSegment, op: &ResolvedOp) -> bool {
    op.kind
        .shader_work()
        .is_some_and(|w| seg.op_accesses(w).iter().any(taints))
}

/// VGT_PRIMITIVE_TYPE values of rectangle lists (as `psvi-resolve` `draw_state` reads them).
fn rect_list(prim_type: u32) -> bool {
    prim_type == 7 || prim_type == 17
}

/// The class of a resolved draw/dispatch (`scan`: its scan op; `prim_type`: VGT_PRIMITIVE_TYPE
/// & 0x3f of its snapshot). `None` for ops that are not shader work.
pub fn classify(seg: &ResolvedSegment, op: &ResolvedOp, scan: &Op, prim_type: u32) -> Option<WaitClass> {
    let w = op.kind.shader_work()?;
    if matches!(op.kind, ResolvedKind::Dispatch(_)) {
        return Some(WaitClass::Dispatch);
    }
    if side_effect_writes(seg, op) {
        return Some(WaitClass::SideEffects);
    }
    let small_direct = match scan {
        Op::Draw(d) => {
            let count = match d.kind {
                DrawKind::IndexAuto { vertex_count } => Some(vertex_count),
                DrawKind::Index { index_count, .. } | DrawKind::IndexOffset { index_count, .. } => {
                    Some(index_count)
                }
                DrawKind::Indirect { .. } | DrawKind::IndexIndirect { .. } => None,
            };
            d.instances <= 1 && count.is_some_and(|n| n <= 6)
        }
        _ => false,
    };
    if rect_list(prim_type) || small_direct {
        return Some(WaitClass::FullScreen);
    }
    let mut colors = w.targets.iter().flat_map(|t| t.color.iter().flatten()).peekable();
    if colors.peek().is_some()
        && colors.all(|c| c.image.width <= SMALL_TARGET && c.image.height <= SMALL_TARGET)
    {
        return Some(WaitClass::SmallTargets);
    }
    Some(WaitClass::Ordinary)
}

/// The pipeline description lowering will request for the op (`Lowering::prepare`), without
/// lowering it: compiles can start as soon as a segment is resolved. `None` when it cannot be
/// known yet (a stage without module or facts, no draw state, a key that does not build): the
/// op then requests at lowering as before.
pub fn pipeline_desc(seg: &ResolvedSegment, op: &ResolvedOp, modules: &dyn ModuleSource) -> Option<PipelineDesc> {
    let w = op.kind.shader_work()?;
    let mut stage_ids = [0u64; 4];
    let mut rect = Vec::new();
    for sb in w.stages.get(&seg.stages) {
        let mid = sb.module.module_id?;
        stage_ids[usize::from(sb.slot.min(3))] = mid;
        if sb.slot == 3 {
            rect = modules.facts(mid)?.rect.clone();
        }
    }
    match op.kind {
        ResolvedKind::Dispatch(_) => Some(PipelineDesc::Compute { module_id: stage_ids[0] }),
        ResolvedKind::Draw(_) => {
            let key = psvi_pipeline::contract::key(seg, w.state.as_ref()?, stage_ids).ok()?;
            Some(PipelineDesc::Graphics {
                rect: if key.is_rect_list() { rect } else { Vec::new() },
                key: Box::new(key),
            })
        }
        _ => None,
    }
}

/// Time bounds of the waits: at most `per_op` for one op and `per_frame` in all per frame
/// (`Duration::ZERO`: unbounded). The title's guest clock keeps running while PSVI waits (the
/// reference renderer holds it during compiles, PSVI cannot yet), and the title's own watchdog
/// ends it after about 30 s without progress, so the defaults stay well below that.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WaitBudget {
    pub per_op: Duration,
    pub per_frame: Duration,
    frame: Option<u64>,
    used: Duration,
}

impl WaitBudget {
    pub const DEFAULT_PER_OP: Duration = Duration::from_millis(5000);
    pub const DEFAULT_PER_FRAME: Duration = Duration::from_millis(10000);

    pub fn new(per_op: Duration, per_frame: Duration) -> Self {
        Self { per_op, per_frame, frame: None, used: Duration::ZERO }
    }

    /// The deadline of a wait starting `now` in frame `frame` (a new frame starts a new budget);
    /// `None` when the frame's budget is spent.
    pub fn deadline(&mut self, frame: u64, now: Instant) -> Option<Instant> {
        if self.frame != Some(frame) {
            self.frame = Some(frame);
            self.used = Duration::ZERO;
        }
        let left = if self.per_frame.is_zero() {
            None
        } else {
            Some(self.per_frame.checked_sub(self.used).filter(|d| !d.is_zero())?)
        };
        let cap = match (left, self.per_op.is_zero()) {
            (Some(l), false) => Some(l.min(self.per_op)),
            (Some(l), true) => Some(l),
            (None, false) => Some(self.per_op),
            // Unbounded: a deadline far enough away to never matter.
            (None, true) => None,
        };
        Some(now + cap.unwrap_or(Duration::from_secs(365 * 24 * 3600)))
    }

    /// Charges a finished wait to the frame's budget.
    pub fn charge(&mut self, waited: Duration) {
        self.used = self.used.saturating_add(waited);
    }

    /// Time waited in the current frame.
    pub fn used(&self) -> Duration {
        self.used
    }
}

impl Default for WaitBudget {
    fn default() -> Self {
        Self::new(Self::DEFAULT_PER_OP, Self::DEFAULT_PER_FRAME)
    }
}

/// How a wait for one op ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WaitEnd {
    /// Ready without waiting.
    Ready,
    /// Ready after waiting.
    Waited(Duration),
    /// The deadline passed first: the op is refused as without waiting.
    TimedOut(Duration),
    /// The frame's budget was spent before: not waited, refused as without waiting.
    NoBudget,
}

/// Counters of the producer waits (cumulative).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize)]
pub struct WaitStats {
    /// Ops that waited and got their pipeline (or call-program module).
    pub waited: u64,
    pub wait_ns: u64,
    pub max_wait_ns: u64,
    /// Ops refused after waiting until the deadline.
    pub timeouts: u64,
    /// Ops not waited for because the frame's budget was spent.
    pub no_budget: u64,
    /// Pipelines requested up front (when the segment was resolved, before lowering).
    pub upfront: u64,
    /// Ops that would wait (by class) but did not need to: their pipeline was ready.
    pub ready: u64,
}

impl WaitStats {
    pub fn note(&mut self, e: WaitEnd) {
        match e {
            WaitEnd::Ready => self.ready += 1,
            WaitEnd::Waited(d) => {
                self.waited += 1;
                self.add_ns(d);
            }
            WaitEnd::TimedOut(d) => {
                self.timeouts += 1;
                self.add_ns(d);
            }
            WaitEnd::NoBudget => self.no_budget += 1,
        }
    }

    fn add_ns(&mut self, d: Duration) {
        let ns = d.as_nanos() as u64;
        self.wait_ns += ns;
        self.max_wait_ns = self.max_wait_ns.max(ns);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use psvi_ir::resolved::{
        ColorAttachment, GuestRange, ImageKey, ModuleRef, PageTableUse, RenderTargets, ShaderWork,
        StageBinding,
    };
    use psvi_ir::{DispatchKind, DispatchRecord, DrawRecord, OpId, SnapshotId, Span32};
    use psvi_pipeline::bind_facts::BindFacts;
    use psvi_pipeline::layout::Stage;
    use std::sync::Arc;

    struct NoFacts;
    impl ModuleSource for NoFacts {
        fn facts(&self, _: u64) -> Option<Arc<BindFacts>> {
            None
        }
    }

    fn stage(slot: u8, module: Option<u64>) -> StageBinding {
        StageBinding {
            slot,
            stage: Stage::Compute.raw(),
            code_addr: 0,
            module: ModuleRef { module_id: module, ..Default::default() },
            user_data: Span32::EMPTY,
            push_window: (0, 0),
            buffers: Span32::EMPTY,
            images: Span32::EMPTY,
            samplers: Span32::EMPTY,
            flat_srt: Span32::EMPTY,
            heap: Span32::EMPTY,
            vertex_resources: Span32::EMPTY,
            page_table: PageTableUse::None,
            call_link: 0,
        }
    }

    fn access(write: bool, usage: AccessUsage) -> GuestAccess {
        GuestAccess {
            range: GuestRange { address: 0x2000, bytes: 256 },
            read: true,
            write,
            usage,
            stages: 0,
            host_only: false,
            image: None,
        }
    }

    /// One op segment: a dispatch, or a draw into colour targets of the given sizes.
    fn segment(dispatch: bool, accesses: &[GuestAccess], targets: &[(u32, u32)]) -> ResolvedSegment {
        let mut s = ResolvedSegment::default();
        s.stages.push(stage(0, Some(9)));
        s.accesses.extend_from_slice(accesses);
        let mut rt = RenderTargets::default();
        for (i, &(width, height)) in targets.iter().enumerate() {
            rt.color[i] = Some(ColorAttachment {
                slot: i as u8,
                image: ImageKey { address: 0x10_0000 * (i as u64 + 1), width, height, ..Default::default() },
                window: Default::default(),
                view_format: 37,
                resolve: None,
            });
        }
        let w = ShaderWork {
            snapshot: SnapshotId(1),
            stages: Span32::new(0, 1),
            accesses: Span32::new(0, accesses.len() as u32),
            uploads: Span32::EMPTY,
            indirect: None,
            targets: (!dispatch).then_some(rt),
            state: None,
            gpu_dependent: false,
        };
        let kind = if dispatch { ResolvedKind::Dispatch(w) } else { ResolvedKind::Draw(w) };
        s.push_op(OpId::new(0, 0, 0, 0), 0x10, kind, &[]);
        s
    }

    fn draw(kind: DrawKind, instances: u32) -> Op {
        Op::Draw(DrawRecord {
            packet: 0x10,
            kind,
            initiator: 0,
            snapshot: SnapshotId(1),
            user_data: Default::default(),
            instances,
            index_type: 0,
            index_base: 0,
            index_buffer_size: 0,
            color_slots: 1,
        })
    }

    const BIG: (u32, u32) = (1920, 1080);
    const MESH: DrawKind = DrawKind::Index { index_address: 0x9000, index_count: 3000, max_index_count: 3000 };

    #[test]
    fn classes_follow_what_outlives_the_frame() {
        let dispatch = Op::Dispatch(DispatchRecord {
            packet: 0x10,
            kind: DispatchKind::Direct { x: 1, y: 1, z: 1 },
            initiator: 0,
            snapshot: SnapshotId(1),
            user_data: Default::default(),
        });
        let c = |s: &ResolvedSegment, op: &Op, prim| classify(s, &s.ops[0], op, prim).unwrap();
        // Every dispatch, even without a recorded write.
        assert_eq!(c(&segment(true, &[], &[]), &dispatch, 0), WaitClass::Dispatch);
        // A draw with a storage write into a big target.
        let s = segment(false, &[access(true, AccessUsage::StorageBuffer)], &[BIG]);
        assert_eq!(c(&s, &draw(MESH, 1), 4), WaitClass::SideEffects);
        // Reads only and image-heap writes are no side effects (the refusal taints neither).
        let s = segment(
            false,
            &[access(false, AccessUsage::StorageBuffer), access(true, AccessUsage::ImageHeap)],
            &[BIG],
        );
        assert_eq!(c(&s, &draw(MESH, 1), 4), WaitClass::Ordinary);
        // Full-screen passes: rect lists, or one small direct draw.
        let s = segment(false, &[], &[BIG]);
        assert_eq!(c(&s, &draw(MESH, 1), 17), WaitClass::FullScreen);
        assert_eq!(c(&s, &draw(MESH, 1), 7), WaitClass::FullScreen);
        assert_eq!(c(&s, &draw(DrawKind::IndexAuto { vertex_count: 3 }, 1), 4), WaitClass::FullScreen);
        assert_eq!(c(&s, &draw(DrawKind::IndexAuto { vertex_count: 3 }, 2), 4), WaitClass::Ordinary);
        assert_eq!(c(&s, &draw(DrawKind::IndexAuto { vertex_count: 7 }, 1), 4), WaitClass::Ordinary);
        let indirect = DrawKind::Indirect { base: 0, data_offset: 0, vertex_offset_reg: 0, instance_offset_reg: 0 };
        assert_eq!(c(&s, &draw(indirect, 1), 4), WaitClass::Ordinary);
        // Small colour targets only (all of them), never a draw without colour targets.
        let s = segment(false, &[], &[(1024, 1024), (256, 256)]);
        assert_eq!(c(&s, &draw(MESH, 1), 4), WaitClass::SmallTargets);
        let s = segment(false, &[], &[(1024, 1024), (1025, 512)]);
        assert_eq!(c(&s, &draw(MESH, 1), 4), WaitClass::Ordinary);
        let s = segment(false, &[], &[]);
        assert_eq!(c(&s, &draw(MESH, 1), 4), WaitClass::Ordinary);
    }

    #[test]
    fn modes_wait_for_their_classes() {
        let all = [
            WaitClass::Dispatch,
            WaitClass::SideEffects,
            WaitClass::FullScreen,
            WaitClass::SmallTargets,
            WaitClass::Ordinary,
        ];
        for c in all {
            assert!(!WaitMode::Off.waits(c));
            assert!(WaitMode::All.waits(c));
            assert_eq!(WaitMode::Producers.waits(c), c != WaitClass::Ordinary, "{c:?}");
        }
        assert_eq!(WaitMode::parse("1"), Some(WaitMode::All));
        assert_eq!(WaitMode::parse("0"), Some(WaitMode::Off));
        assert_eq!(WaitMode::parse("producers"), Some(WaitMode::Producers));
        assert_eq!(WaitMode::parse("yes"), None);
        assert_eq!(WaitMode::default(), WaitMode::Producers);
    }

    #[test]
    fn budget_bounds_each_wait_and_each_frame() {
        let t0 = Instant::now();
        let ms = Duration::from_millis;
        let mut b = WaitBudget::new(ms(500), ms(1200));
        // Per-op cap first.
        assert_eq!(b.deadline(1, t0), Some(t0 + ms(500)));
        b.charge(ms(500));
        b.charge(ms(500));
        // 200 ms left in the frame: the cap shrinks to it.
        assert_eq!(b.deadline(1, t0), Some(t0 + ms(200)));
        b.charge(ms(200));
        // Spent: no wait (timeout path, refused as without waiting).
        assert_eq!(b.deadline(1, t0), None);
        assert_eq!(b.used(), ms(1200));
        // A new frame starts a new budget.
        assert_eq!(b.deadline(2, t0), Some(t0 + ms(500)));
        assert_eq!(b.used(), Duration::ZERO);
        // Zero means unbounded (per op: the frame's rest; both: far away).
        let mut b = WaitBudget::new(Duration::ZERO, ms(300));
        assert_eq!(b.deadline(1, t0), Some(t0 + ms(300)));
        let mut b = WaitBudget::new(Duration::ZERO, Duration::ZERO);
        assert!(b.deadline(1, t0).is_some_and(|d| d > t0 + Duration::from_secs(3600)));
        b.charge(Duration::from_secs(1000));
        assert!(b.deadline(1, t0).is_some());
    }

    #[test]
    fn stats_count_each_end() {
        let ms = Duration::from_millis;
        let mut s = WaitStats::default();
        s.note(WaitEnd::Ready);
        s.note(WaitEnd::Waited(ms(30)));
        s.note(WaitEnd::Waited(ms(70)));
        s.note(WaitEnd::TimedOut(ms(500)));
        s.note(WaitEnd::NoBudget);
        assert_eq!((s.ready, s.waited, s.timeouts, s.no_budget), (1, 2, 1, 1));
        assert_eq!(s.wait_ns, 600_000_000);
        assert_eq!(s.max_wait_ns, 500_000_000);
    }

    #[test]
    fn compute_desc_is_the_slot_0_module_and_unknown_without_module() {
        let s = segment(true, &[], &[]);
        assert_eq!(pipeline_desc(&s, &s.ops[0], &NoFacts), Some(PipelineDesc::Compute { module_id: 9 }));
        let mut s = segment(true, &[], &[]);
        s.stages[0].module.module_id = None;
        assert_eq!(pipeline_desc(&s, &s.ops[0], &NoFacts), None);
        // A draw without draw state has no key yet.
        let s = segment(false, &[], &[BIG]);
        assert_eq!(pipeline_desc(&s, &s.ops[0], &NoFacts), None);
    }
}
