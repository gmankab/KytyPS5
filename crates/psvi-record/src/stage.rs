//! The RECORD stage driver and the SUBMIT glue for one frame.
//!
//! 1. The plan's nodes become jobs: a whole node (recorded into a primary), or, for a pass with
//!    more than `split_draws` GPU ops, chunks of its op range (each a secondary inheriting the
//!    pass; the plan allows splitting a pass anywhere, it has no barrier inside).
//! 2. Workers (one command pool each, scoped threads) take jobs from a lock-free counter in
//!    plan order and put the finished lists into the reorder buffer (psvi-sync) by job number.
//! 3. The calling thread is the submit thread: it takes lists strictly in plan order, records
//!    the primary of each split pass (barriers, rendering begin with secondary contents, the
//!    chunks, end), collects each plan batch's primaries, submits the batch with its timeline
//!    value as soon as its last node is in, and schedules the batch's label writes on the label
//!    table against that value.
//!
//! A first-seen pipeline wait (policy Wait/FastLink) blocks only the worker recording that job;
//! the submit thread waits for that job's slot while later jobs keep recording.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use psvi_ir::plan::input::PlanInput;
use psvi_ir::plan::output::{NodeKind, Plan};
use psvi_vk::indirect::IndirectLimits;
use psvi_vk::{Batch, Breadcrumbs, CommandList, CommandPool, Context, TimestampPool, VkError};

use crate::RecordError;
use crate::check::HostBuffers;
use crate::input::{RecOp, RecordInput};
use crate::pipelines::{PipelineSource, PipelineTable};
use crate::record::{self, FrameRefs, OpStats};
use crate::reorder::ReorderBuffer;
use crate::resources::ResourceTable;
use crate::vkmap::LayoutCaps;

/// Stage settings.
#[derive(Clone, Copy, Debug)]
pub struct RecordConfig {
    /// Record workers (each owns a command pool).
    pub threads: usize,
    /// A pass with more GPU ops than this is split into chunks of about this many ops.
    pub split_draws: u32,
    /// Breadcrumbs around every node (diagnostic; `end` has a full barrier).
    pub breadcrumbs: bool,
    /// Per-node GPU timestamps.
    pub timing: bool,
    /// Submit batches (false: record only, lists are dropped; for CPU benchmarks).
    pub submit: bool,
}

impl Default for RecordConfig {
    fn default() -> Self {
        RecordConfig {
            threads: 4,
            split_draws: 256,
            breadcrumbs: false,
            timing: false,
            submit: true,
        }
    }
}

/// What one frame produced.
#[derive(Debug, Default, Clone)]
pub struct FrameReport {
    /// Timeline value of each submitted batch, in plan order.
    pub batch_values: Vec<u64>,
    pub ops: OpStats,
    pub nodes: u32,
    pub jobs: u32,
    pub split_passes: u32,
    /// Label writes scheduled.
    pub labels: u32,
    /// Batches whose plan names a general wait (not handled here: counted).
    pub batch_waits: u32,
    /// CPU time the workers spent recording (sum over workers), ns.
    pub worker_ns: u64,
    /// Wall time from start to last submit, ns.
    pub wall_ns: u64,
    /// Time spent waiting for first-seen pipelines, ns.
    pub pipeline_wait_ns: u64,
}

/// One node's GPU region: category, program hash, nanoseconds.
#[cfg(feature = "gputime")]
pub type NodeTime = (psvi_gputime::Category, u64, f64);

/// Per-node GPU times of a frame (resolved after its last batch completed).
#[cfg(feature = "gputime")]
pub struct FrameTiming {
    pub pool: TimestampPool,
    pub nodes: Vec<(psvi_gputime::Category, u64)>,
}

#[cfg(feature = "gputime")]
impl FrameTiming {
    /// (category, hash, ns) per node; `None` entries were not written (not complete).
    pub fn read(&self, period_ns: f64) -> Result<Vec<Option<NodeTime>>, VkError> {
        let n = self.nodes.len() as u32;
        let r = self.pool.results(0, 2 * n)?;
        Ok(self
            .nodes
            .iter()
            .enumerate()
            .map(|(i, (c, h))| match (r[2 * i], r[2 * i + 1]) {
                (Some(a), Some(b)) => Some((*c, *h, b.wrapping_sub(a) as f64 * period_ns)),
                _ => None,
            })
            .collect())
    }

    /// The node regions as psvi-gputime resolved buffers (one per node), for its reporter.
    pub fn resolved(&self) -> Result<Vec<psvi_gputime::ResolvedBuffer>, VkError> {
        let n = self.nodes.len() as u32;
        let r = self.pool.results(0, 2 * n)?;
        let mut out = Vec::new();
        for (i, (c, h)) in self.nodes.iter().enumerate() {
            if let (Some(a), Some(b)) = (r[2 * i], r[2 * i + 1]) {
                out.push(psvi_gputime::ResolvedBuffer {
                    kind: psvi_gputime::BufferKind::Main,
                    marks: true,
                    ops: vec![
                        psvi_gputime::Op {
                            category: *c,
                            hash: *h,
                        },
                        psvi_gputime::Op {
                            category: psvi_gputime::Category::EmuOther,
                            hash: 0,
                        },
                    ],
                    ticks: vec![a, b],
                    dropped: 0,
                });
            }
        }
        Ok(out)
    }
}

/// Where label ops of submitted batches go (`RecOp::Label`, scheduled against the batch's
/// timeline value). Implemented by the host side (e.g. over psvi-sync's label table); record
/// itself knows no label table.
pub trait LabelSink: Sync {
    fn schedule(&self, value: u64, address: u64, label: u64) -> Result<(), String>;
}

/// One frame's inputs.
pub struct FrameIn<'a> {
    pub plan_input: &'a PlanInput,
    pub plan: &'a Plan,
    pub input: &'a RecordInput,
    pub resources: &'a ResourceTable,
    pub source: &'a dyn PipelineSource,
    /// CPU access to host-written buffers (indirect record validation).
    pub host: Option<&'a dyn HostBuffers>,
    /// Label writes go here when given (deprecated path: labels belong to the backend's one
    /// completion executor, REVIEW-2 D1; the shared renderer passes `None`).
    pub labels: Option<&'a dyn LabelSink>,
}

enum JobKind {
    /// Nodes `[node, end)` of one plan batch into one primary command buffer.
    Nodes { end: u32 },
    Chunk { start: u32, end: u32, last: bool },
}

struct Job {
    node: u32,
    kind: JobKind,
}

struct JobOut {
    list: Result<CommandList, VkError>,
    stats: OpStats,
    ns: u64,
}

/// The stage. Owns the per-worker command pools and the submit thread's pool.
pub struct RecordStage<'c> {
    ctx: &'c Context,
    pub config: RecordConfig,
    pools: Vec<CommandPool>,
    submit_pool: CommandPool,
    breadcrumbs: Option<Breadcrumbs>,
    crumb_names: u32,
    limits: IndirectLimits,
    caps: LayoutCaps,
    storage_align: u64,
    null_descriptor: bool,
    draw_indirect_count: bool,
    no_attachment_extent: ash::vk::Extent2D,
}

impl<'c> RecordStage<'c> {
    pub fn new(ctx: &'c Context, config: RecordConfig) -> Result<Self, RecordError> {
        let threads = config.threads.max(1);
        let pools = (0..threads)
            .map(|i| CommandPool::new(ctx, &format!("psvi-record.w{i}")))
            .collect::<Result<Vec<_>, _>>()?;
        let submit_pool = CommandPool::new(ctx, "psvi-record.submit")?;
        let caps = ctx.caps();
        let breadcrumbs = if config.breadcrumbs {
            Some(Breadcrumbs::new(ctx, "psvi-record.crumbs")?)
        } else {
            None
        };
        Ok(RecordStage {
            ctx,
            config: RecordConfig { threads, ..config },
            pools,
            submit_pool,
            breadcrumbs,
            crumb_names: 0,
            limits: IndirectLimits::from_caps(caps),
            caps: LayoutCaps {
                feedback_loop_layout: false,
                present: caps.enabled.swapchain,
                separate_depth_stencil: caps.enabled.separate_depth_stencil_layouts,
            },
            storage_align: caps.limits.min_storage_buffer_offset_alignment.max(1),
            null_descriptor: caps.enabled.null_descriptor,
            draw_indirect_count: caps.enabled.draw_indirect_count,
            no_attachment_extent: ash::vk::Extent2D {
                width: caps.limits.max_framebuffer_width,
                height: caps.limits.max_framebuffer_height,
            },
        })
    }

    /// Breadcrumb state (after a device loss: which node began / ended last).
    pub fn breadcrumbs(&self) -> Option<&Breadcrumbs> {
        self.breadcrumbs.as_ref()
    }

    /// A timestamp pool sized for `plan` (per-node timing), host-reset.
    pub fn timing_pool(&self, plan: &Plan) -> Result<TimestampPool, RecordError> {
        let n = (2 * plan.nodes.len()).max(2) as u32;
        let pool = TimestampPool::new(self.ctx, "psvi-record.timing", n)?;
        pool.reset(0, n)?;
        Ok(pool)
    }

    /// Records (and, with `config.submit`, submits) one frame.
    pub fn run(
        &mut self,
        f: &FrameIn<'_>,
        timer: Option<&TimestampPool>,
    ) -> Result<FrameReport, RecordError> {
        let t0 = Instant::now();
        f.input.validate(f.plan_input.ops.len())?;
        if let Some(b) = &self.breadcrumbs {
            while (self.crumb_names as usize) < f.plan.nodes.len() {
                b.register(&format!("node {}", self.crumb_names));
                self.crumb_names += 1;
            }
        }
        let pipelines = PipelineTable::new(&f.input.pipelines);
        // First-use driver compiles take seconds each: resolve the unit's pipelines on the
        // hardware threads but two (so the machine stays usable) before recording instead of
        // one by one as the recorder meets them (`PSVI_COMPILE_THREADS`, 1 = off; a source that
        // is already compiled returns at once).
        let threads = std::env::var("PSVI_COMPILE_THREADS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or_else(|| std::thread::available_parallelism().map_or(4, |n| n.get().saturating_sub(2).max(1)))
            .min(f.input.pipelines.len());
        if threads > 1 {
            let next = std::sync::atomic::AtomicU32::new(0);
            let n = f.input.pipelines.len() as u32;
            let (table, src) = (&pipelines, f.source);
            std::thread::scope(|s| {
                for _ in 0..threads {
                    s.spawn(|| loop {
                        let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if i >= n {
                            break;
                        }
                        table.get(i, src);
                    });
                }
            });
        }
        let gpu_writes = crate::check::GpuWrites::from_plan_input(f.plan_input);
        let sets = crate::sets::SetPools::new(self.ctx.raw_device());
        let refs = FrameRefs {
            plan_input: f.plan_input,
            plan: f.plan,
            input: f.input,
            res: f.resources,
            pipelines: &pipelines,
            source: f.source,
            host: f.host,
            gpu_writes: &gpu_writes,
            limits: self.limits,
            caps: self.caps,
            storage_align: self.storage_align,
            null_descriptor: self.null_descriptor,
            draw_indirect_count: self.draw_indirect_count,
            no_attachment_extent: self.no_attachment_extent,
            timer: if self.config.timing { timer } else { None },
            breadcrumbs: self.breadcrumbs.as_ref(),
            device: self.ctx.raw_device(),
            push: self.ctx.push_descriptor(),
            mesh: self.ctx.mesh_shader(),
            sets: &sets,
        };
        let jobs = make_jobs(f.plan, self.config.split_draws.max(1));
        let mut report = FrameReport {
            nodes: f.plan.nodes.len() as u32,
            jobs: jobs.len() as u32,
            ..Default::default()
        };
        if jobs.is_empty() {
            return Ok(report);
        }
        let rob: ReorderBuffer<JobOut> = ReorderBuffer::new(0, jobs.len());
        let next = AtomicUsize::new(0);
        let submit = self.config.submit;
        let queue = self.ctx.queue();
        let submit_pool = &mut self.submit_pool;
        let result = std::thread::scope(|s| {
            for pool in self.pools.iter_mut() {
                let (refs, jobs, rob, next) = (&refs, &jobs, &rob, &next);
                s.spawn(move || worker(refs, pool, jobs, rob, next));
            }
            let r = submit_loop(
                &refs,
                submit_pool,
                &jobs,
                &rob,
                queue,
                submit,
                f.labels,
                &mut report,
            );
            rob.close();
            r
        });
        report.pipeline_wait_ns = pipelines.wait_ns();
        sets.retire(self.ctx);
        report.wall_ns = t0.elapsed().as_nanos() as u64;
        // Pin every pipeline the recorded buffers reference until the GPU passed the last value
        // submitted so far (also when the frame failed half-way: earlier batches may be in
        // flight). Held by the table from record time until here.
        let keep = pipelines.keepalive();
        if !keep.is_empty() {
            let last = queue.timeline().last_submitted();
            if last > 0 {
                queue.timeline().defer_until(last, keep);
            }
        }
        result?;
        Ok(report)
    }

    /// The node categories of a plan (for [`FrameTiming`]).
    #[cfg(feature = "gputime")]
    pub fn timing_nodes(
        input: &RecordInput,
        plan_input: &PlanInput,
        plan: &Plan,
    ) -> Vec<(psvi_gputime::Category, u64)> {
        plan.nodes
            .iter()
            .map(|n| record::node_category(input, plan_input, n))
            .collect()
    }
}

/// Record slots of a plan: consecutive nodes of one plan batch share a primary command buffer
/// up to about `split` GPU ops (the driver's per-buffer cost is paid per slot, not per node);
/// a pass with more ops than that is split into secondary chunks.
fn make_jobs(plan: &Plan, split: u32) -> Vec<Job> {
    let mut jobs = Vec::with_capacity(plan.nodes.len());
    let batch_end = |i: u32| {
        plan.batches
            .iter()
            .map(|b| b.node_end)
            .find(|&e| i < e)
            .unwrap_or(u32::MAX)
    };
    // The open run: (first node, batch end, GPU ops).
    let mut run: Option<(u32, u32, u32)> = None;
    let close = |run: &mut Option<(u32, u32, u32)>, end: u32, jobs: &mut Vec<Job>| {
        if let Some((first, _, _)) = run.take() {
            jobs.push(Job {
                node: first,
                kind: JobKind::Nodes { end },
            });
        }
    };
    for (i, n) in plan.nodes.iter().enumerate() {
        let i = i as u32;
        if n.kind == NodeKind::Pass && n.gpu_ops > split {
            close(&mut run, i, &mut jobs);
        } else {
            let be = batch_end(i);
            if let Some((_, rbe, ops)) = run
                && (rbe != be || ops + n.gpu_ops > split)
            {
                close(&mut run, i, &mut jobs);
            }
            match run.as_mut() {
                Some(r) => r.2 += n.gpu_ops,
                None => run = Some((i, be, n.gpu_ops)),
            }
            continue;
        }
        let i = i as usize;
        {
            let parts = n.gpu_ops.div_ceil(split);
            let len = n.ops_end - n.ops_start;
            let step = len.div_ceil(parts).max(1);
            let mut s = n.ops_start;
            while s < n.ops_end {
                let e = (s + step).min(n.ops_end);
                jobs.push(Job {
                    node: i as u32,
                    kind: JobKind::Chunk {
                        start: s,
                        end: e,
                        last: e == n.ops_end,
                    },
                });
                s = e;
            }
        }
    }
    close(&mut run, plan.nodes.len() as u32, &mut jobs);
    jobs
}

fn worker(
    refs: &FrameRefs<'_>,
    pool: &mut CommandPool,
    jobs: &[Job],
    rob: &ReorderBuffer<JobOut>,
    next: &AtomicUsize,
) {
    loop {
        let j = next.fetch_add(1, Ordering::Relaxed);
        let Some(job) = jobs.get(j) else { return };
        let t = Instant::now();
        let r = match job.kind {
            JobKind::Nodes { end } => record::record_nodes(refs, pool, job.node, end),
            JobKind::Chunk { start, end, .. } => {
                record::record_chunk(refs, pool, job.node, start, end)
            }
        };
        let ns = t.elapsed().as_nanos() as u64;
        let out = match r {
            Ok((list, stats)) => JobOut {
                list: Ok(list),
                stats,
                ns,
            },
            Err(e) => JobOut {
                list: Err(e),
                stats: OpStats::default(),
                ns,
            },
        };
        if rob.insert(j as u64, out).is_err() {
            return; // closed: the submit side gave up
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn submit_loop(
    refs: &FrameRefs<'_>,
    pool: &mut CommandPool,
    jobs: &[Job],
    rob: &ReorderBuffer<JobOut>,
    queue: &psvi_vk::SubmitQueue,
    submit: bool,
    labels: Option<&dyn LabelSink>,
    report: &mut FrameReport,
) -> Result<(), RecordError> {
    let plan = refs.plan;
    let mut batch_idx = 0usize;
    let mut batch = Batch::new();
    let mut chunks: Vec<CommandList> = Vec::new();
    for job in jobs {
        let out = rob.take().ok_or(RecordError::Aborted)?;
        report.worker_ns += out.ns;
        report.ops.add(&out.stats);
        let list = out.list?;
        let node = match job.kind {
            JobKind::Nodes { end } => end - 1,
            JobKind::Chunk { .. } => job.node,
        };
        match job.kind {
            JobKind::Nodes { .. } => batch.push(list),
            JobKind::Chunk { last, .. } => {
                chunks.push(list);
                if !last {
                    continue;
                }
                let (p, st) =
                    record::record_split_pass(refs, pool, node, std::mem::take(&mut chunks))?;
                report.ops.add(&st);
                report.split_passes += 1;
                batch.push(p);
            }
        }
        // Submit every batch whose last node is now recorded.
        while let Some(b) = plan.batches.get(batch_idx) {
            if node + 1 < b.node_end {
                break;
            }
            if b.wait.is_some() {
                report.batch_waits += 1;
            }
            let lists = std::mem::take(&mut batch);
            if submit && !lists.is_empty() {
                let v = queue.submit(lists)?;
                report.batch_values.push(v);
                let s = b.labels_start as usize;
                for &op in plan.labels.get(s..s + b.labels_len as usize).unwrap_or(&[]) {
                    if let Some(RecOp::Label { address, value }) = refs.input.ops.get(op as usize) {
                        if let Some(t) = labels {
                            t.schedule(v, *address, *value).map_err(RecordError::Sync)?;
                        }
                        report.labels += 1;
                    }
                }
            }
            batch_idx += 1;
        }
    }
    // Nodes after the last batch (a plan always covers every node; defensive).
    if submit && !batch.is_empty() {
        report.batch_values.push(queue.submit(batch)?);
    }
    Ok(())
}
