//! Recording regions into command buffers and resolving them without blocking.
//!
//! The record stage opens a [`BufferRegions`] when it begins a command buffer, marks regions as
//! it records guest draws/dispatches and emulator work, and closes it before ending the buffer.
//! After the submit the buffer is handed to [`GpuTimer::submitted`] with the timeline value of
//! its batch. [`GpuTimer::collect`] takes the timeline's completed value (from the completion
//! thread that is already blocked on the timeline, ARCHITECTURE §6): only buffers whose batch is
//! done are read, so a read never waits. Pools are host-reset and reused after their read.

use std::collections::VecDeque;

use psvi_vk::{Context, Recorder, TimestampPool, vk};

use crate::GpuTimeError;
use crate::model::{BufferKind, Category, Op, Reporter, ResolvedBuffer, Unwrapper};

/// Regions of one command buffer being recorded (holds its own timestamp pool).
pub struct BufferRegions {
    pool: TimestampPool,
    kind: BufferKind,
    marks: bool,
    used: u32,
    dropped: u32,
    ops: Vec<Op>,
}

impl BufferRegions {
    /// From here on the work recorded belongs to `category` (`hash`: guest program). A mark of
    /// the region already open records nothing (reference `MarkSlow`).
    pub fn mark(
        &mut self,
        r: &mut Recorder<'_>,
        category: Category,
        hash: u64,
    ) -> Result<(), GpuTimeError> {
        if !self.marks {
            return Ok(());
        }
        if self.used + 1 >= self.pool.capacity() {
            self.dropped += 1;
            return Ok(());
        }
        if let Some(last) = self.ops.last() {
            if last.category == category && last.hash == hash {
                return Ok(());
            }
        }
        r.write_timestamp(
            &self.pool,
            self.used,
            vk::PipelineStageFlags2::BOTTOM_OF_PIPE,
        )?;
        self.used += 1;
        self.ops.push(Op { category, hash });
        Ok(())
    }

    /// Marks `category` and returns to `EmuOther` when the closure is done (reference `Region`).
    pub fn region<T>(
        &mut self,
        r: &mut Recorder<'_>,
        category: Category,
        hash: u64,
        body: impl FnOnce(&mut Recorder<'_>) -> T,
    ) -> Result<T, GpuTimeError> {
        self.mark(r, category, hash)?;
        let out = body(r);
        self.mark(r, Category::EmuOther, 0)?;
        Ok(out)
    }

    /// Writes the closing stamp; call right before ending the buffer.
    pub fn end(mut self, r: &mut Recorder<'_>) -> Result<RecordedRegions, GpuTimeError> {
        r.write_timestamp(
            &self.pool,
            self.used,
            vk::PipelineStageFlags2::BOTTOM_OF_PIPE,
        )?;
        self.used += 1;
        self.ops.push(Op {
            category: Category::EmuOther,
            hash: 0,
        });
        Ok(RecordedRegions(self))
    }

    pub fn stamps(&self) -> u32 {
        self.used
    }
}

/// A closed buffer's regions, waiting for its submission.
pub struct RecordedRegions(BufferRegions);

struct Pending {
    value: u64,
    regions: BufferRegions,
}

/// Owns the pools, the pending buffers and the report state. One per queue timeline.
pub struct GpuTimer {
    capacity: u32,
    max_pools: usize,
    pools_created: usize,
    free: Vec<TimestampPool>,
    pending: VecDeque<Pending>,
    unwrap: Unwrapper,
    marks: bool,
    reporter: Reporter,
    period_ns: f64,
}

impl GpuTimer {
    /// `capacity`: stamps per buffer (reference: 16384 main, 256 small); `max_pools`: pools at
    /// most (buffers beyond it are counted as unmeasured).
    pub fn new(ctx: &Context, capacity: u32, max_pools: usize) -> Result<Self, GpuTimeError> {
        let caps = ctx.caps();
        if !caps.timestamps_usable() {
            return Err(GpuTimeError::Unavailable);
        }
        let period_ns = f64::from(caps.limits.timestamp_period_ns);
        Ok(Self {
            capacity: capacity.max(2),
            max_pools,
            pools_created: 0,
            free: Vec::new(),
            pending: VecDeque::new(),
            unwrap: Unwrapper::new(caps.timestamp_valid_bits),
            marks: true,
            reporter: Reporter::new(period_ns),
            period_ns,
        })
    }

    pub fn period_ns(&self) -> f64 {
        self.period_ns
    }

    /// Per-op marks on or off for buffers begun from now on (the reference's runtime toggle
    /// `gpu_timing_ops`; the caller reads it once per frame from its toggle snapshot).
    pub fn set_marks(&mut self, on: bool) {
        self.marks = on;
    }

    pub fn reporter(&mut self) -> &mut Reporter {
        &mut self.reporter
    }

    /// Opens the regions of a buffer just begun: writes the top-of-pipe start stamp. `None`
    /// when no pool is free and the cap is reached (counted as unmeasured).
    pub fn begin(
        &mut self,
        ctx: &Context,
        r: &mut Recorder<'_>,
        kind: BufferKind,
    ) -> Result<Option<BufferRegions>, GpuTimeError> {
        let pool = match self.free.pop() {
            Some(p) => p,
            None if self.pools_created < self.max_pools => {
                self.pools_created += 1;
                TimestampPool::new(ctx, "psvi-gputime", self.capacity)?
            }
            None => {
                self.reporter.unmeasured += 1;
                return Ok(None);
            }
        };
        r.write_timestamp(&pool, 0, vk::PipelineStageFlags2::TOP_OF_PIPE)?;
        let first = if kind == BufferKind::Main {
            Category::EmuOther
        } else {
            Category::Readback
        };
        Ok(Some(BufferRegions {
            pool,
            kind,
            marks: self.marks,
            used: 1,
            dropped: 0,
            ops: vec![Op {
                category: first,
                hash: 0,
            }],
        }))
    }

    /// The buffer was submitted in the batch that signals timeline `value`.
    pub fn submitted(&mut self, regions: RecordedRegions, value: u64) {
        self.pending.push_back(Pending {
            value,
            regions: regions.0,
        });
    }

    /// The buffer was never submitted: its pool goes back without a read.
    pub fn discard(&mut self, regions: BufferRegions) -> Result<(), GpuTimeError> {
        regions.pool.reset(0, regions.used)?;
        self.free.push(regions.pool);
        Ok(())
    }

    /// Buffers waiting for their batch.
    pub fn pending(&self) -> usize {
        self.pending.len()
    }

    /// Reads every pending buffer whose batch value is `<= completed` (the timeline's completed
    /// value) and adds it to the window; returns the resolved buffers. Never waits.
    pub fn collect(&mut self, completed: u64) -> Result<Vec<ResolvedBuffer>, GpuTimeError> {
        let mut out = Vec::new();
        while let Some(front) = self.pending.front() {
            if front.value > completed {
                break;
            }
            let Some(p) = self.pending.pop_front() else {
                break;
            };
            let raw = p.regions.pool.results(0, p.regions.used)?;
            if raw.iter().any(Option::is_none) {
                // The timeline says done, so every stamp must be there: a driver bug or a lost
                // device. Count it, drop the buffer, keep the pool out of use.
                self.reporter.unmeasured += 1;
                continue;
            }
            let ticks: Vec<u64> = raw
                .into_iter()
                .map(|v| self.unwrap.unwrap(v.unwrap_or(0)))
                .collect();
            let b = ResolvedBuffer {
                kind: p.regions.kind,
                marks: p.regions.marks,
                ops: p.regions.ops,
                ticks,
                dropped: p.regions.dropped,
            };
            self.reporter.add(&b);
            out.push(b);
            p.regions.pool.reset(0, p.regions.used)?;
            self.free.push(p.regions.pool);
        }
        Ok(out)
    }

    /// The report lines of the window that ends now (see [`Reporter::report`]).
    pub fn report(&mut self, seconds: f64, frames: u64, t: f64) -> String {
        self.reporter.report(seconds, frames, t)
    }
}
