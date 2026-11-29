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
//! device address by indirect-buffer mesh modules, [`MESH_PARAMS_OFFSET`]).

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
            | Self::Draw { source_word, .. }
            | Self::Mesh { source_word, .. } => source_word,
        }
    }

    /// Words of the guarded record (3 dispatch, 4 draw, 5 indexed draw or mesh record).
    #[must_use]
    pub fn record_words(&self) -> u32 {
        match self {
            Self::Dispatch { .. } => 3,
            Self::Draw { indexed: false, .. } => 4,
            _ => 5,
        }
    }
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

#[cfg(test)]
mod tests {
    use super::*;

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
