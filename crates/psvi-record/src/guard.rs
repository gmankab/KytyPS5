//! The indirect guard (tier-1 compute, our own shader `shaders/indirect_guard.comp`): GPU-written
//! indirect argument records cannot be validated on the CPU before submission, so a small
//! compute dispatch copies each record into a PSVI-owned guard buffer, clamped against limits
//! the CPU derives (bound vertex/index ranges, device limits, a global cap), and the actual
//! indirect draw/dispatch reads the clamped copy. One dispatch covers a batch of jobs (one
//! invocation per job); the shader bounds-checks every read and write against the bound ranges.
//!
//! The reference renderer does the same per op (dispatch_args_guard.comp in renderCompute.cpp,
//! gpu_mesh_indirect_prepass.comp for task-less indirect mesh draws in renderDraw.cpp); here jobs
//! are batched per plan node or per run of ops.
//!
//! Layout of the guard buffer: [`SLOT_BYTES`] per job. Words 0..5 the record to execute, 5 the
//! [`Verdict`], 6..11 the original words, 11 the kind, 12..18 the mesh draw parameters (read by
//! device address by indirect-buffer mesh modules, [`MESH_PARAMS_OFFSET`]); for a
//! thread-dimension dispatch ([`GuardJob::ThreadDims`]) words 12..15 are the thread extent, which
//! the dispatched module reads through its extent binding ([`thread_extent_binding`]).

use std::sync::Arc;

use ash::vk;
use psvi_vk::{
    BindingDesc, ComputePipeline, DescriptorSetLayout, DeviceContext, Layout, SetLayoutKind,
    VkError,
};

use crate::pipelines::BoundPipeline;

/// Words per job in the job buffer.
pub const JOB_WORDS: usize = 16;
/// Words per slot in the guard buffer.
pub const SLOT_WORDS: usize = 24;
/// Bytes per slot (indirect calls read the record at the slot's start).
pub const SLOT_BYTES: u64 = (SLOT_WORDS * 4) as u64;
/// Byte offset of the mesh draw parameters inside a slot.
pub const MESH_PARAMS_OFFSET: u64 = 48;
/// Byte offset inside a slot at which the thread-extent binding of a thread-dimension dispatch
/// starts. The reference's translator (`KYTY_GPU_INDIRECT_THREAD_DIM=1`,
/// spirvEmitterFlow.cpp `EmitGetDispatchThreadExtent`) reads the extent from words 4..6 of the
/// binding; here those are slot words 12..14.
pub const THREAD_EXTENT_BINDING_OFFSET: u64 = 32;
/// Bytes of the thread-extent binding (words 0..8 of it: the extent is words 4..6).
pub const THREAD_EXTENT_BINDING_BYTES: u64 = 32;
/// Word of the extent inside the binding (the translator's constant).
pub const THREAD_EXTENT_BINDING_WORD: usize = 4;
/// The largest `minStorageBufferOffsetAlignment` every slot's extent binding satisfies
/// (`slot * 96 + 32` is a multiple of 32, not of 64).
pub const THREAD_EXTENT_MAX_ALIGN: u64 = 32;

/// The storage binding (byte offset into the guard buffer, bytes) through which the module of a
/// thread-dimension dispatch guarded in `slot` reads its thread extent. `None` when the
/// device's storage-buffer offset alignment `align` does not allow the offset (the caller then
/// keeps the readback path).
#[must_use]
pub fn thread_extent_binding(slot: u32, align: u64) -> Option<(u64, u64)> {
    let offset = u64::from(slot) * SLOT_BYTES + THREAD_EXTENT_BINDING_OFFSET;
    (align != 0 && align <= THREAD_EXTENT_MAX_ALIGN && offset % align == 0)
        .then_some((offset, THREAD_EXTENT_BINDING_BYTES))
}

/// Kind word (slot word 11, job word 0) of a [`GuardJob::ThreadDims`] record.
pub const KIND_THREAD_DIMS: u32 = 4;

/// Invocations per work group of the guard shader.
pub const GROUP_SIZE: u32 = 64;
/// Set-0 bindings: source words, jobs, slots.
pub const BINDING_SOURCE: u16 = 0;
pub const BINDING_JOBS: u16 = 1;
pub const BINDING_SLOTS: u16 = 2;

/// The guard shader's SPIR-V (empty when `glslc` was missing at build time).
pub const SPIRV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/indirect_guard.spv"));

/// Default global caps (the reference's SanitizeIndirectRecord: 2^24 vertices or indices per
/// draw, 2^26 over all instances; 2^22 work groups per dispatch).
pub const MAX_ELEMENTS: u32 = 1 << 24;
pub const MAX_TOTAL_ELEMENTS: u32 = 1 << 26;
pub const MAX_INSTANCES: u32 = 1 << 24;
pub const MAX_DISPATCH_TOTAL: u32 = 1 << 22;

/// One record to guard. Limits are inclusive caps; `u32::MAX` = no capacity limit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GuardJob {
    /// `VkDispatchIndirectCommand`: counts past a per-dimension or total limit dispatch nothing.
    Dispatch {
        source_word: u32,
        max: [u32; 3],
        max_total: u32,
    },
    /// Three THREAD counts (DISPATCH_INITIATOR.USE_THREAD_DIMENSIONS of an indirect dispatch):
    /// the executed record is `ceil(threads / group_size)` work groups per axis (a size of 0
    /// counts as 1: `thread_groups` of the readback path), and the slot's extent words are the
    /// raw counts. Groups past a per-dimension or total limit dispatch nothing, as the readback
    /// path refuses them (`check_dispatch`); the slot keeps the counts either way.
    ThreadDims {
        source_word: u32,
        group_size: [u32; 3],
        max: [u32; 3],
        max_total: u32,
    },
    /// `VkDrawIndirectCommand` (`indexed` false) or `VkDrawIndexedIndirectCommand`.
    /// `capacity`: vertices (non-indexed) or indices addressable by the bound buffers.
    Draw {
        source_word: u32,
        indexed: bool,
        capacity: u32,
        max_count: u32,
        max_instances: u32,
        max_total: u32,
        instance_capacity: u32,
    },
    /// An indirect mesh record (task-less prepass): the launch and the six draw parameters.
    Mesh {
        source_word: u32,
        /// Indices addressable from the index base (0 with `index_size` 0: not indexed).
        index_limit: u32,
        index_size: u32,
        primitive_size: u32,
        group_step: u32,
        max_groups: u32,
        max_instances: u32,
        max_total: u32,
        index_address: u64,
    },
}

impl GuardJob {
    /// The job words for slot `slot` (index into the guard buffer, in slots).
    #[must_use]
    pub fn encode(&self, slot: u32) -> [u32; JOB_WORDS] {
        let mut w = [0u32; JOB_WORDS];
        w[2] = slot.saturating_mul(SLOT_WORDS as u32);
        match *self {
            Self::Dispatch {
                source_word,
                max,
                max_total,
            } => {
                w[0] = 0;
                w[1] = source_word;
                w[3..6].copy_from_slice(&max);
                w[6] = max_total;
            }
            Self::ThreadDims {
                source_word,
                group_size,
                max,
                max_total,
            } => {
                w[0] = KIND_THREAD_DIMS;
                w[1] = source_word;
                w[3..6].copy_from_slice(&max);
                w[6] = max_total;
                w[7..10].copy_from_slice(&group_size);
            }
            Self::Draw {
                source_word,
                indexed,
                capacity,
                max_count,
                max_instances,
                max_total,
                instance_capacity,
            } => {
                w[0] = if indexed { 2 } else { 1 };
                w[1] = source_word;
                w[3] = capacity;
                w[4] = max_count;
                w[5] = max_instances;
                w[6] = max_total;
                w[7] = instance_capacity;
            }
            Self::Mesh {
                source_word,
                index_limit,
                index_size,
                primitive_size,
                group_step,
                max_groups,
                max_instances,
                max_total,
                index_address,
            } => {
                w[0] = 3;
                w[1] = source_word;
                w[3] = index_limit;
                w[4] = index_size;
                w[5] = primitive_size;
                w[6] = group_step;
                w[7] = max_groups;
                w[8] = max_instances;
                w[9] = max_total;
                w[10] = index_address as u32;
                w[11] = (index_address >> 32) as u32;
            }
        }
        w
    }

    /// First word of the record in the source binding.
    #[must_use]
    pub fn source_word(&self) -> u32 {
        match *self {
            Self::Dispatch { source_word, .. }
            | Self::ThreadDims { source_word, .. }
            | Self::Draw { source_word, .. }
            | Self::Mesh { source_word, .. } => source_word,
        }
    }

    /// Words of the guarded record (3 dispatch, 4 draw, 5 indexed draw or mesh record).
    #[must_use]
    pub fn record_words(&self) -> u32 {
        match self {
            Self::Dispatch { .. } | Self::ThreadDims { .. } => 3,
            Self::Draw { indexed: false, .. } => 4,
            _ => 5,
        }
    }

    /// The job with its source word relative to a source binding that starts `base_word`
    /// words into the arena ([`source_window`]).
    #[must_use]
    pub fn rebased(mut self, base_word: u32) -> Self {
        match &mut self {
            Self::Dispatch { source_word, .. }
            | Self::ThreadDims { source_word, .. }
            | Self::Draw { source_word, .. }
            | Self::Mesh { source_word, .. } => *source_word -= base_word.min(*source_word),
        }
        self
    }
}

/// Largest source binding of the guard: NVIDIA (RTX 5060 Ti, measured) answers
/// `src.length()` wrongly for a storage binding of 2^31 bytes or more, and every record then
/// fails the bounds check (out of range: launched zeroed, nothing drawn or dispatched).
pub const MAX_SOURCE_BINDING: u64 = (1 << 31) - 4;

/// The arena window the guard's source binding covers for `jobs`: (byte offset, byte length),
/// the offset a multiple of `align` (the device's storage-buffer offset alignment), covering
/// every job's record. `None` when the records span [`MAX_SOURCE_BINDING`] or more.
#[must_use]
pub fn source_window(jobs: &[GuardJob], align: u64) -> Option<(u64, u64)> {
    let lo = jobs.iter().map(|j| u64::from(j.source_word()) * 4).min()?;
    let hi = jobs
        .iter()
        .map(|j| (u64::from(j.source_word()) + u64::from(j.record_words())) * 4)
        .max()?;
    let base = lo - lo % align.max(4);
    let len = hi - base;
    (len <= MAX_SOURCE_BINDING).then_some((base, len))
}

/// Budgets of ONE unit's guarded records, shared out over the unit's records of each kind:
/// GPU-written records are bounded per unit, not only per record (the device limits alone let
/// 64 garbage mesh records launch ~2^28 mesh groups in one submit, a gfx ring timeout). Each
/// record's total cap becomes `min(its own cap, budget / records of its kind)` (at least 1);
/// a mesh record over it is zeroed, a draw's instances are clamped, a dispatch over it zeroed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UnitCaps {
    /// Mesh work groups x instances of all mesh records of the unit.
    pub mesh_groups: u32,
    /// Vertices/indices x instances of all draw records of the unit.
    pub draw_elements: u32,
    /// Work groups of all dispatch records of the unit.
    pub dispatch_groups: u32,
}

impl Default for UnitCaps {
    /// Mesh 2^22 (one draw's device total, maxMeshWorkGroupTotalCount on RADV), draws 2^31
    /// elements, dispatches 2^26 groups per unit (generous: a unit of a whole pass shares them
    /// over hundreds of records, and real records must not be cut).
    fn default() -> Self {
        Self {
            mesh_groups: 1 << 22,
            draw_elements: 1 << 31,
            dispatch_groups: 1 << 26,
        }
    }
}

/// Applies `caps` to the jobs of one unit; returns how many jobs got a lower total cap.
pub fn apply_unit_caps(jobs: &mut [GuardJob], caps: &UnitCaps) -> u32 {
    let (mut nm, mut nd, mut nx) = (0u32, 0u32, 0u32);
    for j in jobs.iter() {
        match j {
            GuardJob::Mesh { .. } => nm += 1,
            GuardJob::Draw { .. } => nd += 1,
            GuardJob::Dispatch { .. } | GuardJob::ThreadDims { .. } => nx += 1,
        }
    }
    let share = |budget: u32, n: u32| (budget / n.max(1)).max(1);
    let mut lowered = 0;
    for j in jobs.iter_mut() {
        let (t, cap) = match j {
            GuardJob::Mesh { max_total, .. } => (max_total, share(caps.mesh_groups, nm)),
            GuardJob::Draw { max_total, .. } => (max_total, share(caps.draw_elements, nd)),
            GuardJob::Dispatch { max_total, .. } | GuardJob::ThreadDims { max_total, .. } => {
                (max_total, share(caps.dispatch_groups, nx))
            }
        };
        if cap < *t {
            *t = cap;
            lowered += 1;
        }
    }
    lowered
}

/// What the guard did in one unit (its slots read back after the unit completed).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GuardSummary {
    pub slots: u32,
    pub unchanged: u32,
    pub clamped: u32,
    pub zeroed: u32,
    pub out_of_range: u32,
    pub not_run: u32,
    /// Launched mesh groups x instances / draw elements x instances / dispatch groups, summed.
    pub mesh_groups: u64,
    pub draw_elements: u64,
    pub dispatch_groups: u64,
    /// Largest single launch (any kind, groups or elements x instances).
    pub max_launch: u64,
}

/// Sums the slots `0..slots` of a guard buffer's words (kind word 11: 0 dispatch, 1/2 draw,
/// 3 mesh, 4 thread-dimension dispatch).
#[must_use]
pub fn summarize(words: &[u32], slots: u32) -> GuardSummary {
    let mut g = GuardSummary {
        slots,
        ..Default::default()
    };
    for s in 0..slots {
        let Some(r) = decode_slot(words, s) else { break };
        let kind = words[s as usize * SLOT_WORDS + 11];
        match r.verdict {
            Verdict::Unchanged => g.unchanged += 1,
            Verdict::Clamped => g.clamped += 1,
            Verdict::Zeroed => g.zeroed += 1,
            Verdict::OutOfRange | Verdict::BadJob => g.out_of_range += 1,
            Verdict::NotRun => {
                g.not_run += 1;
                continue;
            }
        }
        let e = r.executed.map(u64::from);
        let n = match kind {
            0 | KIND_THREAD_DIMS => {
                let n = e[0] * e[1] * e[2];
                g.dispatch_groups += n;
                n
            }
            1 | 2 => {
                let n = e[0] * e[1];
                g.draw_elements += n;
                n
            }
            _ => {
                let n = e[0] * e[1];
                g.mesh_groups += n;
                n
            }
        };
        g.max_launch = g.max_launch.max(n);
    }
    g
}

/// What the guard did to a record.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Verdict {
    Unchanged,
    /// Some value was clamped (the record still draws/dispatches).
    Clamped,
    /// The record was turned into an empty draw/dispatch.
    Zeroed,
    /// The job's source words were outside the bound source range (nothing read).
    OutOfRange,
    /// Unknown job kind.
    BadJob,
    /// The slot was never written (the guard did not run for it).
    NotRun,
}

/// One slot read back after the frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SlotReport {
    pub verdict: Verdict,
    pub executed: [u32; 5],
    pub original: [u32; 5],
    pub mesh_params: [u32; 6],
}

/// Decodes slot `slot` of the guard buffer contents (`None` if outside `words`).
#[must_use]
pub fn decode_slot(words: &[u32], slot: u32) -> Option<SlotReport> {
    let b = slot as usize * SLOT_WORDS;
    let s = words.get(b..b + SLOT_WORDS)?;
    let verdict = match s[5] {
        _ if s[11] == u32::MAX => Verdict::NotRun,
        0 => Verdict::Unchanged,
        1 => Verdict::Clamped,
        2 => Verdict::Zeroed,
        3 => Verdict::OutOfRange,
        _ => Verdict::BadJob,
    };
    let mut r = SlotReport {
        verdict,
        executed: [0; 5],
        original: [0; 5],
        mesh_params: [0; 6],
    };
    r.executed.copy_from_slice(&s[0..5]);
    r.original.copy_from_slice(&s[6..11]);
    r.mesh_params.copy_from_slice(&s[12..18]);
    Some(r)
}

/// Initial guard-buffer contents for `slots` slots: zero records (an unrun slot draws and
/// dispatches nothing), kind word `u32::MAX` (marks [`Verdict::NotRun`]).
#[must_use]
pub fn initial_slots(slots: u32) -> Vec<u32> {
    let mut v = vec![0u32; slots as usize * SLOT_WORDS];
    for s in v.chunks_exact_mut(SLOT_WORDS) {
        s[11] = u32::MAX;
    }
    v
}

/// The guard pipeline (set 0 push descriptors: source words, jobs, slots; push constants: first
/// job, job count). Jobs are indexed by guard slot: job `s` sits at word `s * JOB_WORDS`.
pub struct IndirectGuard {
    _set: Arc<DescriptorSetLayout>,
    layout: Arc<Layout>,
    pipeline: ComputePipeline,
}

impl IndirectGuard {
    /// `None` when the shader was not compiled (no `glslc` at build time): guarded indirect ops
    /// are then unavailable and must be refused.
    pub fn new(ctx: &impl DeviceContext) -> Result<Option<Self>, VkError> {
        if SPIRV.is_empty() {
            return Ok(None);
        }
        let ty = vk::DescriptorType::STORAGE_BUFFER;
        let st = vk::ShaderStageFlags::COMPUTE;
        let set = Arc::new(DescriptorSetLayout::new(
            ctx,
            "indirect-guard",
            SetLayoutKind::Push,
            &[
                BindingDesc::new(0, ty, st),
                BindingDesc::new(1, ty, st),
                BindingDesc::new(2, ty, st),
            ],
        )?);
        let range = vk::PushConstantRange {
            stage_flags: st,
            offset: 0,
            size: 8,
        };
        let layout = Arc::new(Layout::with_sets(
            ctx,
            "indirect-guard",
            std::slice::from_ref(&set),
            &[range],
        )?);
        let pipeline = ComputePipeline::new(ctx, Arc::clone(&layout), "indirect-guard", SPIRV)?;
        Ok(Some(Self {
            _set: set,
            layout,
            pipeline,
        }))
    }

    /// The bound form for a frame's pipeline table.
    #[must_use]
    pub fn bound(&self) -> BoundPipeline {
        BoundPipeline {
            raw: self.pipeline.raw(),
            layout: self.layout.raw(),
            bind_point: vk::PipelineBindPoint::COMPUTE,
            push_stages: vk::ShaderStageFlags::COMPUTE,
            set0_push: true,
            uses_heap: false,
            set0_layout: self._set.raw(),
        }
    }

    /// Work groups for `jobs` jobs.
    #[must_use]
    pub fn groups(jobs: u32) -> u32 {
        jobs.div_ceil(GROUP_SIZE)
    }
}

/// `a * b > limit` without overflow (the shader's `product_over`).
fn product_over(a: u32, b: u32, limit: u32) -> bool {
    a != 0 && b > limit / a
}

/// The work groups `indirect_guard.comp` makes of the thread counts of a
/// [`GuardJob::ThreadDims`] record, and whether they are over a cap (the record then launches
/// nothing). `ceil(threads / size)` as quotient plus at most one, a size of 0 counting as 1.
#[must_use]
pub fn thread_dims_groups(threads: [u32; 3], group_size: [u32; 3], max: [u32; 3], max_total: u32) -> ([u32; 3], bool) {
    let g: [u32; 3] = std::array::from_fn(|a| {
        let size = group_size[a].max(1);
        threads[a] / size + u32::from(threads[a] % size != 0)
    });
    let mut bad = g[0] > max[0] || g[1] > max[1] || g[2] > max[2];
    if !bad && !g.contains(&0) {
        bad = product_over(g[0], g[1], max_total) || product_over(g[0].wrapping_mul(g[1]), g[2], max_total);
    }
    (g, bad)
}

/// The thread extent a [`GuardJob::ThreadDims`] slot holds for its module (the raw thread
/// counts; zero when the record launches nothing).
#[must_use]
pub fn thread_extent(report: &SlotReport) -> [u32; 3] {
    [report.mesh_params[0], report.mesh_params[1], report.mesh_params[2]]
}

/// What `indirect_guard.comp` does with `job` over the record words `o` (the CPU mirror of the
/// shader, for records whose words the CPU knows before the submit, e.g. records the guest's CPU
/// wrote): the verdict and the executed record (dispatch x y z; draw count instances; mesh
/// groups instances). A pre-submit log names a record's launch before the GPU runs it.
#[must_use]
pub fn predict(job: &GuardJob, o: [u32; 5]) -> (Verdict, [u32; 5]) {
    let mut r = o;
    match *job {
        GuardJob::Dispatch { max, max_total, .. } => {
            let mut bad = o[0] > max[0] || o[1] > max[1] || o[2] > max[2];
            if !bad && o[0] != 0 && o[1] != 0 && o[2] != 0 {
                bad = product_over(o[0], o[1], max_total)
                    || product_over(o[0].wrapping_mul(o[1]), o[2], max_total);
            }
            if bad {
                r[..3].fill(0);
            }
            let zero = r[0] == 0 && o[0] != 0 && o[1] != 0 && o[2] != 0;
            let same = r[..3] == o[..3];
            let v = if same { Verdict::Unchanged } else if zero { Verdict::Zeroed } else { Verdict::Clamped };
            (v, [r[0], r[1], r[2], 0, 0])
        }
        GuardJob::ThreadDims { group_size, max, max_total, .. } => {
            let (g, bad) = thread_dims_groups([o[0], o[1], o[2]], group_size, max, max_total);
            if bad {
                (Verdict::Zeroed, [0; 5])
            } else {
                (Verdict::Unchanged, [g[0], g[1], g[2], 0, 0])
            }
        }
        GuardJob::Draw {
            indexed,
            capacity,
            max_count,
            max_instances,
            max_total,
            instance_capacity,
            ..
        } => {
            let n = if indexed { 5 } else { 4 };
            let first = o[2];
            let first_instance = if indexed { o[4] } else { o[3] };
            let mut count = o[0].min(max_count);
            count = count.min(capacity - first.min(capacity));
            let mut inst = o[1].min(max_instances);
            inst = inst.min(instance_capacity - first_instance.min(instance_capacity));
            if count != 0 && product_over(count, inst, max_total) {
                inst = max_total / count;
            }
            if first >= 1 << 28 || first_instance >= 1 << 28 {
                count = 0;
            }
            r[0] = count;
            r[1] = if count == 0 { 0 } else { inst };
            let same = r[..n] == o[..n];
            let zero = r[0] == 0 && o[0] != 0;
            let v = if same { Verdict::Unchanged } else if zero { Verdict::Zeroed } else { Verdict::Clamped };
            let mut e = [0; 5];
            e[..n].copy_from_slice(&r[..n]);
            (v, e)
        }
        GuardJob::Mesh {
            index_limit,
            index_size,
            primitive_size,
            group_step,
            max_groups,
            max_instances,
            max_total,
            ..
        } => {
            let step = group_step.max(1);
            let mut vertices = o[0];
            let mut instances = o[1];
            if index_size != 0 {
                vertices = vertices.min(index_limit - o[2].min(index_limit));
            }
            if o[2] >= 1 << 28 {
                vertices = 0;
            }
            vertices = vertices.min(1 << 24);
            if vertices != 0 && product_over(vertices, instances, 1 << 26) {
                instances = (1 << 26) / vertices;
            }
            let mut groups = if vertices < primitive_size { 0 } else { (vertices - primitive_size) / step + 1 };
            if groups > max_groups || instances > max_instances || product_over(groups, instances, max_total) {
                groups = 0;
            }
            let raw = if o[0] < primitive_size { 0 } else { (o[0] - primitive_size) / step + 1 };
            let inst = if groups == 0 { 0 } else { instances };
            let v = if groups == 0 && raw != 0 {
                Verdict::Zeroed
            } else if vertices != o[0] || (groups != 0 && inst != o[1]) {
                Verdict::Clamped
            } else {
                Verdict::Unchanged
            };
            (v, [groups, inst, 1, 0, 0])
        }
    }
}

/// Groups (dispatch, mesh) or elements x instances (draw) an executed record launches.
#[must_use]
pub fn launch(job: &GuardJob, executed: [u32; 5]) -> u64 {
    let e = executed.map(u64::from);
    match job {
        GuardJob::Dispatch { .. } | GuardJob::ThreadDims { .. } => e[0] * e[1] * e[2],
        GuardJob::Draw { .. } | GuardJob::Mesh { .. } => e[0] * e[1],
    }
}

/// The slots `0..slots` whose executed record launches the most (slot, verdict, executed,
/// launch), largest first, at most `n`: names the records a hang may come from.
#[must_use]
pub fn largest_launches(words: &[u32], slots: u32, n: usize) -> Vec<(u32, Verdict, [u32; 5], u64)> {
    let mut v: Vec<(u32, Verdict, [u32; 5], u64)> = (0..slots)
        .filter_map(|s| {
            let r = decode_slot(words, s)?;
            let kind = words[s as usize * SLOT_WORDS + 11];
            let e = r.executed.map(u64::from);
            let l = match kind {
                0 | KIND_THREAD_DIMS => e[0] * e[1] * e[2],
                u32::MAX => 0,
                _ => e[0] * e[1],
            };
            Some((s, r.verdict, r.executed, l))
        })
        .collect();
    v.sort_by(|a, b| b.3.cmp(&a.3).then(a.0.cmp(&b.0)));
    v.truncate(n);
    v
}

#[cfg(test)]
mod tests {
    #[test]
    fn source_window_covers_the_records_and_rebases_them() {
        let d = |w: u32| GuardJob::Dispatch {
            source_word: w,
            max: [1, 1, 1],
            max_total: 1,
        };
        // Records near 3.2 GiB of a 4 GiB arena: a small window there, 16-byte aligned.
        let jobs = [d(0x3200_0001), d(0x3200_0040)];
        let (base, len) = source_window(&jobs, 16).unwrap();
        assert_eq!(base % 16, 0);
        assert!(base <= 0x3200_0001 * 4 && len >= (0x40 + 3) * 4 && len < 1024);
        let r = jobs[1].rebased((base / 4) as u32);
        assert_eq!(u64::from(r.source_word()) * 4 + base, 0x3200_0040 * 4);
        // Records 2 GiB or more apart do not fit one binding.
        assert!(source_window(&[d(0), d(0x2000_0000)], 16).is_none());
        assert!(source_window(&[], 16).is_none());
    }

    use super::*;

    /// A thread-dimension job: the groups are `ceil(threads / size)` (size 0 as 1), exactly
    /// what the readback path computes on the CPU (`thread_groups`) and caps (`check_dispatch`:
    /// refused there, launched empty here); the job words carry caps and group size.
    #[test]
    fn thread_dims_jobs_match_the_readback_arithmetic() {
        use crate::lower::{MAX_GROUPS, MAX_GROUPS_X, MAX_TOTAL_GROUPS, check_dispatch};
        let job = |group_size| GuardJob::ThreadDims {
            source_word: 9,
            group_size,
            max: [MAX_GROUPS_X, MAX_GROUPS, MAX_GROUPS],
            max_total: MAX_TOTAL_GROUPS as u32,
        };
        let w = job([8, 4, 2]).encode(2);
        assert_eq!((w[0], w[1], w[2]), (KIND_THREAD_DIMS, 9, 2 * SLOT_WORDS as u32));
        assert_eq!(w[3..10], [MAX_GROUPS_X, MAX_GROUPS, MAX_GROUPS, MAX_TOTAL_GROUPS as u32, 8, 4, 2]);
        assert_eq!((job([1; 3]).record_words(), job([1; 3]).source_word()), (3, 9));
        assert_eq!(job([1; 3]).rebased(4).source_word(), 5);
        let sizes = [[8, 8, 1], [64, 1, 1], [3, 5, 7], [0, 0, 0], [64, 0, 0], [1, 1, 1], [1024, 1024, 64]];
        let counts = [
            0, 1, 2, 3, 7, 8, 9, 63, 64, 65, 311, 968, 1024, 65_535, 65_536, 1 << 22, (1 << 22) + 1,
            0x0101_0101, 0x3f80_0000, u32::MAX - 1, u32::MAX,
        ];
        let mut cases = 0;
        for size in sizes {
            for &x in &counts {
                for &y in &counts {
                    for &z in &[0, 1, 2, 53, 65_535, 65_536, u32::MAX] {
                        let t = [x, y, z];
                        // `thread_groups` of the readback path (with the size known).
                        let g: [u32; 3] = std::array::from_fn(|a| t[a].div_ceil(size[a].max(1)));
                        let (v, e) = predict(&job(size), [x, y, z, 0xdead, 0xbeef]);
                        if check_dispatch(&g).is_ok() {
                            assert_eq!((v, e), (Verdict::Unchanged, [g[0], g[1], g[2], 0, 0]), "{t:?} / {size:?}");
                        } else {
                            assert_eq!((v, e), (Verdict::Zeroed, [0; 5]), "{t:?} / {size:?}");
                        }
                        assert_eq!(launch(&job(size), e), e[..3].iter().map(|x| u64::from(*x)).product::<u64>());
                        cases += 1;
                    }
                }
            }
        }
        assert!(cases > 20_000);
        // A lower total cap (unit share, loop budget) zeroes what is over it.
        let mut jobs = [job([8, 8, 1]), job([8, 8, 1])];
        apply_unit_caps(&mut jobs, &UnitCaps { dispatch_groups: 200, ..UnitCaps::default() });
        assert!(matches!(jobs[0], GuardJob::ThreadDims { max_total: 100, .. }));
        assert_eq!(predict(&jobs[0], [80, 80, 1, 0, 0]), (Verdict::Unchanged, [10, 10, 1, 0, 0]));
        assert_eq!(predict(&jobs[0], [81, 80, 1, 0, 0]).0, Verdict::Zeroed);
    }

    /// The extent binding of a slot: 32 bytes into it, the extent at its words 4..6 (slot
    /// words 12..14); bindable for storage offset alignments up to 32.
    #[test]
    fn thread_extent_binding_and_slot_layout() {
        for align in [1, 4, 16, 32] {
            for slot in 0..9 {
                let (o, n) = thread_extent_binding(slot, align).unwrap();
                assert_eq!((o, n), (u64::from(slot) * SLOT_BYTES + 32, 32));
                assert_eq!(o % align, 0);
                assert!(o + n <= (u64::from(slot) + 1) * SLOT_BYTES);
            }
        }
        assert_eq!(thread_extent_binding(0, 64), None);
        assert_eq!(thread_extent_binding(1, 64), None, "refused for every slot alike");
        assert_eq!(thread_extent_binding(0, 0), None);
        assert_eq!((THREAD_EXTENT_BINDING_OFFSET / 4) as usize + THREAD_EXTENT_BINDING_WORD, 12);
        assert_eq!(MESH_PARAMS_OFFSET, 12 * 4);
        // A slot as the shader writes it: record, verdict, counts, kind, extent.
        let mut words = initial_slots(2);
        let s = SLOT_WORDS;
        words[s..s + 3].copy_from_slice(&[3, 2, 2]);
        words[s + 6..s + 9].copy_from_slice(&[20, 7, 3]);
        words[s + 11] = KIND_THREAD_DIMS;
        words[s + 12..s + 15].copy_from_slice(&[20, 7, 3]);
        let r = decode_slot(&words, 1).unwrap();
        assert_eq!((r.verdict, r.executed, r.original), (Verdict::Unchanged, [3, 2, 2, 0, 0], [20, 7, 3, 0, 0]));
        assert_eq!(thread_extent(&r), [20, 7, 3]);
        let g = summarize(&words, 2);
        assert_eq!((g.unchanged, g.not_run, g.dispatch_groups, g.max_launch), (1, 1, 12, 12));
        assert_eq!(largest_launches(&words, 2, 1)[0], (1, Verdict::Unchanged, [3, 2, 2, 0, 0], 12));
    }

    #[test]
    fn jobs_encode_slot_words_and_limits() {
        let j = GuardJob::Draw {
            source_word: 7,
            indexed: true,
            capacity: 100,
            max_count: 1 << 24,
            max_instances: 4,
            max_total: 1 << 26,
            instance_capacity: u32::MAX,
        };
        let w = j.encode(3);
        assert_eq!((w[0], w[1], w[2], w[3]), (2, 7, 3 * SLOT_WORDS as u32, 100));
        assert_eq!(j.record_words(), 5);
        let m = GuardJob::Mesh {
            source_word: 1,
            index_limit: 9,
            index_size: 2,
            primitive_size: 3,
            group_step: 3,
            max_groups: 10,
            max_instances: 1,
            max_total: 10,
            index_address: 0x1_2345_6789,
        };
        let w = m.encode(0);
        assert_eq!((w[10], w[11]), (0x2345_6789, 1));
    }

    #[test]
    fn unit_caps_share_the_budget_per_kind() {
        let mesh = GuardJob::Mesh {
            source_word: 0,
            index_limit: 0,
            index_size: 0,
            primitive_size: 1,
            group_step: 1,
            max_groups: 65_535,
            max_instances: 65_535,
            max_total: 1 << 22,
            index_address: 0,
        };
        let draw = GuardJob::Draw {
            source_word: 0,
            indexed: false,
            capacity: u32::MAX,
            max_count: 1 << 24,
            max_instances: 1 << 16,
            max_total: 1 << 26,
            instance_capacity: u32::MAX,
        };
        let mut jobs = vec![mesh; 64];
        jobs.push(draw);
        let n = apply_unit_caps(&mut jobs, &UnitCaps::default());
        // 64 mesh records share 2^22 groups; the single draw keeps its own (lower) cap.
        assert_eq!(n, 64);
        assert!(jobs.iter().take(64).all(|j| matches!(j, GuardJob::Mesh { max_total: 65_536, .. })));
        assert!(matches!(jobs[64], GuardJob::Draw { max_total, .. } if max_total == 1 << 26));
        // The sum over the unit stays within the budget.
        let sum: u64 = jobs.iter().take(64).map(|j| match j {
            GuardJob::Mesh { max_total, .. } => u64::from(*max_total),
            _ => 0,
        }).sum();
        assert!(sum <= 1 << 22);
    }

    #[test]
    fn predict_mirrors_the_dispatch_limits() {
        let d = GuardJob::Dispatch {
            source_word: 0,
            max: [1 << 22, 65_535, 65_535],
            max_total: 1 << 22,
        };
        // The capture's CPU-written records (run-06 pass 0): launched as they are.
        assert_eq!(predict(&d, [378, 1, 1, 0, 0]), (Verdict::Unchanged, [378, 1, 1, 0, 0]));
        assert_eq!(launch(&d, [378, 1, 1, 0, 0]), 378);
        // Past a per-dimension limit or the total: zeroed (the reference's DispatchArgsGuard).
        assert_eq!(predict(&d, [1, 65_536, 1, 0, 0]).0, Verdict::Zeroed);
        assert_eq!(predict(&d, [4096, 4096, 1, 0, 0]), (Verdict::Zeroed, [0; 5]));
        // Exactly the total: kept; a product that wraps u32 is still over.
        assert_eq!(predict(&d, [1 << 11, 1 << 11, 1, 0, 0]).0, Verdict::Unchanged);
        assert_eq!(predict(&d, [1 << 22, 1024, 1024, 0, 0]).0, Verdict::Zeroed);
        // A zero dimension dispatches nothing and is not a refusal.
        assert_eq!(predict(&d, [0, 7, 7, 0, 0]).0, Verdict::Unchanged);
        // Garbage words (e.g. uninitialized memory): zeroed.
        assert_eq!(predict(&d, [0xdead_beef, 1, 1, 0, 0]).0, Verdict::Zeroed);
    }

    #[test]
    fn predict_mirrors_the_draw_and_mesh_clamps() {
        let draw = GuardJob::Draw {
            source_word: 0,
            indexed: false,
            capacity: 100,
            max_count: 1 << 24,
            max_instances: 4,
            max_total: 1 << 26,
            instance_capacity: u32::MAX,
        };
        assert_eq!(predict(&draw, [90, 2, 0, 0, 0]), (Verdict::Unchanged, [90, 2, 0, 0, 0]));
        // Past the bound vertices and the instance cap: clamped.
        assert_eq!(predict(&draw, [500, 9, 10, 0, 0]), (Verdict::Clamped, [90, 4, 10, 0, 0]));
        // First vertex past the capacity: nothing drawn.
        assert_eq!(predict(&draw, [5, 1, 100, 0, 0]).0, Verdict::Zeroed);
        let mesh = GuardJob::Mesh {
            source_word: 0,
            index_limit: 0,
            index_size: 0,
            primitive_size: 3,
            group_step: 3,
            max_groups: 10,
            max_instances: 2,
            max_total: 20,
            index_address: 0,
        };
        assert_eq!(predict(&mesh, [9, 2, 0, 0, 0]), (Verdict::Unchanged, [3, 2, 1, 0, 0]));
        assert_eq!(launch(&mesh, [3, 2, 1, 0, 0]), 6);
        assert_eq!(predict(&mesh, [300, 1, 0, 0, 0]).0, Verdict::Zeroed);
    }

    #[test]
    fn largest_launches_name_the_biggest_slots() {
        let mut v = initial_slots(3);
        v[0] = 2; // slot 0: dispatch 2x3x1
        v[1] = 3;
        v[2] = 1;
        v[11] = 0;
        let s = SLOT_WORDS;
        v[s] = 100; // slot 1: draw 100 x 2
        v[s + 1] = 2;
        v[s + 11] = 1;
        let l = largest_launches(&v, 3, 2);
        assert_eq!(l.iter().map(|x| (x.0, x.3)).collect::<Vec<_>>(), vec![(1, 200), (0, 6)]);
        assert_eq!(largest_launches(&v, 3, 5)[2].1, Verdict::NotRun);
    }

    #[test]
    fn summary_counts_verdicts_and_launches() {
        let mut v = initial_slots(3);
        // slot 0: mesh, 3 groups x 2 instances, unchanged; slot 1: draw zeroed; slot 2: not run.
        v[11] = 3;
        v[0] = 3;
        v[1] = 2;
        v[5] = 0;
        v[SLOT_WORDS + 11] = 1;
        v[SLOT_WORDS + 5] = 2;
        let g = summarize(&v, 3);
        assert_eq!((g.unchanged, g.zeroed, g.not_run), (1, 1, 1));
        assert_eq!((g.mesh_groups, g.max_launch), (6, 6));
    }

    #[test]
    fn unrun_slots_decode_as_not_run() {
        let v = initial_slots(2);
        assert_eq!(decode_slot(&v, 1).map(|s| s.verdict), Some(Verdict::NotRun));
        assert_eq!(decode_slot(&v, 2), None);
        let mut v = v;
        v[SLOT_WORDS + 11] = 1;
        v[SLOT_WORDS + 5] = 2;
        assert_eq!(decode_slot(&v, 1).map(|s| s.verdict), Some(Verdict::Zeroed));
    }
}
