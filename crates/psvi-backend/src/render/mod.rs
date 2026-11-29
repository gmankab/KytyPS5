//! The shared rendering path (feature `render`): resolved draws/dispatches (the resolve
//! contract) -> plan input + record input per planning unit -> plan -> RECORD (parallel record
//! slots, ordered submit) -> SUBMIT, returning the timeline value that completes the unit. The
//! offline replay and the live entry drive the same [`Renderer`]; see the crate README for the
//! ownership and lifetime model.
//!
//! - [`lower`]: CPU half (no device): per-op preparation and per-unit plan/record input.
//! - [`tex`]: textures and samplers (CPU half).
//! - [`device`]: device half (resources, plan, record, submit).
//! - [`chain_slot`]: the renderer as the [`crate::chain::RenderSlot`] of the pipeline.
//!
//! A [`Renderer`] without a device is a dry run: everything but Vulkan (lowering, unit build,
//! planning) runs and is measured.

pub mod chain_slot;
pub mod device;
pub mod lower;
pub mod tex;

use std::time::Instant;

use psvi_record::bind::GuestRead;
use psvi_record::pipelines::PipelineSource;

pub use device::{DeviceConfig, DeviceError, DeviceHalf, UnitReport};
pub use lower::{
    GpuDependentPolicy, LowerConfig, Lowering, ModuleSource, OpIn, PipelineDesc, PipelineRequests,
    Refusal, RegFacts, Unit,
};
pub use tex::{NoSeeds, SeedImage, Seeds};

/// Counters of the renderer (CPU ns per stage, GPU work submitted).
#[derive(Clone, Debug, Default)]
pub struct RenderStats {
    pub units: u64,
    pub submits: u64,
    pub cmd_buffers: u64,
    pub passes: u64,
    pub nodes: u64,
    pub barrier_cmds: u64,
    pub plan_ops: u64,
    pub rendered_ops: u64,
    pub draws: u64,
    pub dispatches: u64,
    pub rejected: u64,
    pub htile_clears: u64,
    pub lower_ns: u64,
    pub build_ns: u64,
    pub setup_ns: u64,
    pub plan_ns: u64,
    pub record_ns: u64,
}

/// The renderer: CPU half plus (optionally) the device half.
pub struct Renderer<'c> {
    pub lower: Lowering,
    pub device: Option<DeviceHalf<'c>>,
    dry_planner: psvi_plan::Planner,
    dry_plan: psvi_ir::plan::output::Plan,
    unit: Unit,
    frame: u32,
    pub stats: RenderStats,
}

impl<'c> Renderer<'c> {
    pub fn new(cfg: LowerConfig, device: Option<DeviceHalf<'c>>) -> Self {
        Self {
            lower: Lowering::new(cfg),
            device,
            dry_planner: psvi_plan::Planner::new(psvi_plan::Config::default()),
            dry_plan: Default::default(),
            unit: Unit::default(),
            frame: 0,
            stats: RenderStats::default(),
        }
    }

    /// Starts `frame` (call before pushing its first op; flush the previous frame's unit first).
    pub fn begin_frame(&mut self, frame: u32) {
        if self.lower.begin_frame(frame) {
            self.frame = frame;
        }
    }

    /// Prepares one op for the open unit.
    pub fn push(
        &mut self,
        op: &OpIn<'_>,
        mem: &dyn GuestRead,
        modules: &dyn ModuleSource,
        pipelines: &dyn PipelineRequests,
        seeds: &dyn Seeds,
    ) -> Result<(), Refusal> {
        let t = Instant::now();
        let r = self.lower.push(op, mem, modules, pipelines, seeds);
        self.stats.lower_ns += t.elapsed().as_nanos() as u64;
        r
    }

    /// Ops waiting in the open unit.
    pub fn pending(&self) -> usize {
        self.lower.pending()
    }

    /// Builds, plans, records and submits the open unit. Returns the device report (`None` in a
    /// dry run). `label` goes into the pre-submit log.
    pub fn flush(
        &mut self,
        seeds: &dyn Seeds,
        pipelines: &dyn PipelineSource,
        label: &str,
    ) -> Result<Option<UnitReport>, DeviceError> {
        let t = Instant::now();
        self.lower.build_unit(seeds, &mut self.unit);
        self.stats.build_ns += t.elapsed().as_nanos() as u64;
        self.stats.units += 1;
        self.stats.plan_ops += self.unit.pi.ops.len() as u64;
        self.stats.rendered_ops += u64::from(self.unit.ops);
        self.stats.htile_clears += u64::from(self.unit.htile_clears);
        match self.device.as_mut() {
            Some(d) => {
                let r = d.run_unit(
                    u64::from(self.frame),
                    &mut self.lower,
                    &mut self.unit,
                    pipelines,
                    label,
                )?;
                self.stats.submits += r.batch_values.len() as u64;
                self.stats.cmd_buffers += u64::from(r.cmd_buffers);
                self.stats.passes += u64::from(r.passes);
                self.stats.nodes += u64::from(r.nodes);
                self.stats.barrier_cmds += u64::from(r.barrier_commands);
                self.stats.draws += r.draws;
                self.stats.dispatches += r.dispatches;
                self.stats.rejected += u64::from(r.rejected);
                self.stats.setup_ns += r.setup_ns;
                self.stats.plan_ns += r.plan_ns;
                self.stats.record_ns += r.record_ns;
                Ok(Some(r))
            }
            None => {
                let tp = Instant::now();
                self.dry_planner
                    .plan(&self.unit.pi, &mut self.dry_plan)
                    .map_err(|e| DeviceError::Plan(e.to_string()))?;
                self.stats.plan_ns += tp.elapsed().as_nanos() as u64;
                self.stats.passes += u64::from(self.dry_plan.stats.passes);
                self.stats.nodes += self.dry_plan.nodes.len() as u64;
                self.stats.barrier_cmds += u64::from(self.dry_plan.stats.barrier_cmds);
                self.stats.submits += u64::from(self.dry_plan.stats.batches);
                self.lower.arena.flushed = self.lower.arena.bytes.len() as u64;
                Ok(None)
            }
        }
    }
}
