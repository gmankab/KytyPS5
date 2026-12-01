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

pub mod assist;
pub mod chain_slot;
pub mod clear;
pub mod device;
pub mod faults;
pub mod gputime;
mod hang;
pub mod heap;
pub mod lower;
pub mod producer;
pub mod tex;

use std::time::Instant;

use psvi_record::bind::GuestRead;
use psvi_record::pipelines::PipelineSource;

pub use device::{DeviceConfig, DeviceError, DeviceHalf, UnitReport, z16_stencil_format};
pub use lower::{
    CarriedFrame, CarryStats, GpuDependentPolicy, LowerConfig, Lowering, ModuleSource, OpIn,
    PageTableWrites, PipelineDesc, PipelineRequests, PtUnbounded, PtwStats, Refusal, RegFacts,
    TaintCarry, ThreadDimsSource, Unit, indirect_thread_dims_address, page_table_writes_with,
};
pub use producer::{WaitBudget, WaitClass, WaitEnd, WaitMode, WaitStats};
pub use assist::{Assist, GroupOutcome, NoAssist, TargetDecl};
pub use heap::{HeapElementView, HeapHost, HeapKey};
pub use tex::{GuestSample, NoSeeds, SeedImage, Seeds};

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
    /// Parts of `setup_ns` (`device::SETUP_PARTS`).
    pub setup_parts_ns: [u64; device::SETUP_PARTS.len()],
    pub plan_ns: u64,
    pub record_ns: u64,
    /// User-space instructions of the calling thread per stage (with a meter).
    pub lower_instr: u64,
    pub build_instr: u64,
    pub setup_instr: u64,
    pub plan_instr: u64,
    pub record_instr: u64,
    /// CPU time of the record workers (sum), ns.
    pub record_worker_ns: u64,
    /// Planner counters summed over the units: groups, node splits by cause (hazard, target or
    /// kind change, batch cut, full barrier), full barrier sets.
    pub groups: u64,
    pub split_hazard: u64,
    pub split_change: u64,
    pub split_cut: u64,
    pub split_full: u64,
    pub full_barriers: u64,
}

impl RenderStats {
    fn add_plan(&mut self, p: &psvi_ir::plan::output::PlanStats) {
        self.groups += u64::from(p.groups);
        self.split_hazard += u64::from(p.split_hazard);
        self.split_change += u64::from(p.split_change);
        self.split_cut += u64::from(p.split_cut);
        self.split_full += u64::from(p.split_full);
        self.full_barriers += u64::from(p.full_barriers);
    }
}

/// Reads the calling thread's running user-space instruction count (host-supplied meter).
pub type InstrMeter = std::sync::Arc<dyn Fn() -> u64 + Send + Sync>;

/// The renderer: CPU half plus (optionally) the device half.
pub struct Renderer<'c> {
    pub lower: Lowering,
    pub device: Option<DeviceHalf<'c>>,
    dry_planner: psvi_plan::Planner,
    dry_plan: psvi_ir::plan::output::Plan,
    unit: Unit,
    frame: u32,
    pub stats: RenderStats,
    /// Instruction meter of the calling thread (measurements only).
    pub meter: Option<InstrMeter>,
    /// Guest pages kept in the arena because shaders read them by device address
    /// ([`faults`]; [`Self::enter_fault_pages`]).
    pub fault_pages: faults::FaultPages,
}

impl<'c> Renderer<'c> {
    pub fn new(cfg: LowerConfig, device: Option<DeviceHalf<'c>>) -> Self {
        let mut lower = Lowering::new(cfg);
        // Storage-buffer bindings are aligned for the device that records them (the recorder
        // rejects an offset that is not a multiple of its minStorageBufferOffsetAlignment).
        if let Some(d) = &device {
            lower.storage_align = d.storage_offset_align();
        }
        Self {
            lower,
            device,
            dry_planner: psvi_plan::Planner::new(lower::plan_config()),
            dry_plan: Default::default(),
            unit: Unit::default(),
            frame: 0,
            stats: RenderStats::default(),
            meter: None,
            fault_pages: faults::FaultPages::default(),
        }
    }

    /// The page faults since the last call: guest pages (16 KiB) shaders read by device address
    /// that the page table did not show (they read zeros), from the device's fault bitmap, which
    /// is cleared. Call after the submitted work completed (a unit or frame end). `None` without
    /// a device or before any op used the page table.
    pub fn take_page_faults(&mut self) -> Option<faults::PageFaults> {
        self.device.as_mut()?.take_page_faults()
    }

    /// Remembers faulted pages that guest memory maps and enters them into the arena, so the
    /// page table shows them to the units built from now on (the reference's "mapped after the
    /// fault"; the faulting read itself returned zero). Returns the pages remembered by this
    /// call. Call between units (after a flush): with ops prepared the pages are remembered and
    /// entered by the next [`Self::ensure_fault_pages`]. A live host must report CPU writes to
    /// the returned pages (`Lowering::memory_changed`) like for every other guest copy.
    pub fn enter_fault_pages(&mut self, faulted: &[u64], mem: &dyn GuestRead) -> Vec<u64> {
        let probe = |a: u64| {
            let mut b = [0u8; 1];
            mem.read(a, &mut b)
        };
        let new = self.fault_pages.admit(faulted, probe);
        self.ensure_fault_pages(mem);
        new
    }

    /// Enters the remembered fault pages the arena does not hold (new ones; all of them after the
    /// arena dropped its extents: region full, per-frame mode). Cheap when nothing is missing.
    /// Returns (extents created, bytes). Nothing is entered while ops are prepared (an extent
    /// merge must not move bytes under an open unit's page-table readers).
    pub fn ensure_fault_pages(&mut self, mem: &dyn GuestRead) -> (usize, u64) {
        if self.fault_pages.is_empty() || self.lower.pending() > 0 {
            return (0, 0);
        }
        let arena = &self.lower.arena;
        let mut ranges = self.fault_pages.missing_ranges(
            |a, n| arena.locate(a, n).is_some(),
            |a| {
                let mut b = [0u8; 1];
                mem.read(a, &mut b)
            },
        );
        if ranges.is_empty() {
            return (0, 0);
        }
        let (k, bytes) = self.lower.reserve_ranges(&mut ranges, mem);
        self.fault_pages.stats.extents += k as u64;
        self.fault_pages.stats.extent_bytes += bytes;
        (k, bytes)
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
        let i0 = self.instr();
        let r = self.lower.push(op, mem, modules, pipelines, seeds);
        self.stats.lower_instr += self.instr() - i0;
        self.stats.lower_ns += t.elapsed().as_nanos() as u64;
        r
    }

    /// Prepares a group of ops (offline: one golden pass) with the host's [`Assist`]
    /// plug-in: its check runs before each op, GPU-dependent ops are rendered only when it vouches
    /// for late memory, and with atomic groups a group with a refused op is dropped as a whole
    /// (every op's side effects taint later readers) and its targets get the assist's contents.
    ///
    /// The loop budget ends a unit here too: once the open unit is full
    /// ([`Lowering::loop_budget_full`]) the rest of `ops` is left alone and
    /// [`GroupOutcome::ops`] is smaller than `ops.len()`; the host flushes and pushes the rest
    /// (at least one op is taken per call). A host that cannot split a group sets
    /// `Lowering::loop_budget_hard`: nothing is left over then, and an op over the budget is
    /// refused.
    #[allow(clippy::too_many_arguments)]
    pub fn push_group(
        &mut self,
        group: u64,
        ops: &[OpIn<'_>],
        mem: &dyn GuestRead,
        modules: &dyn ModuleSource,
        pipelines: &dyn PipelineRequests,
        seeds: &dyn Seeds,
        assist: &dyn Assist,
    ) -> GroupOutcome {
        let t = Instant::now();
        let i0 = self.instr();
        let mut out = GroupOutcome::default();
        let mark = self.lower.mark();
        let policy = self.lower.cfg.gpu_dependent;
        self.lower.cfg.gpu_dependent = if assist.late_memory() {
            policy
        } else {
            GpuDependentPolicy::Refuse
        };
        let atomic = assist.atomic_groups();
        for op in ops {
            if out.ops > 0
                && !self.lower.loop_budget_hard
                && self.lower.pending() > 0
                && self.lower.loop_budget_full()
            {
                break;
            }
            out.ops += 1;
            let r = match assist.check(op) {
                Some(why) => {
                    out.checks_failed += 1;
                    Err(self.lower.refuse_host(op, why))
                }
                None if atomic && out.refused > 0 => Ok(()),
                None => self.lower.push(op, mem, modules, pipelines, seeds),
            };
            if let Err(e) = r {
                out.refused += 1;
                if out.first.is_none() {
                    out.first = Some(format!("op {}: {e}", op.tag));
                }
            }
        }
        self.lower.cfg.gpu_dependent = policy;
        if atomic && out.refused > 0 {
            self.lower.rollback(mark);
            for op in &ops[..out.ops as usize] {
                let _ = self.lower.refuse_host(op, format!("group {group} not rendered"));
            }
            out.skipped = true;
            for (t, a, bytes) in assist.skipped_group(group) {
                if let Ok(ti) =
                    self.lower
                        .ensure_target(t.address, t.width, t.height, t.format, t.color, t.layer + 1)
                {
                    self.lower.host_contents_layer(ti, a, t.layer, bytes);
                }
            }
        }
        self.stats.lower_instr += self.instr() - i0;
        self.stats.lower_ns += t.elapsed().as_nanos() as u64;
        out
    }

    fn instr(&self) -> u64 {
        self.meter.as_ref().map_or(0, |m| m())
    }

    /// The GPU's current bytes of guest range `[address, address + bytes)` from the upload
    /// arena (a targeted readback: waits for every submitted unit, then reads the extents that
    /// hold the range). Every guest byte has one place on the GPU, so whichever binding a GPU
    /// write went through, these are its bytes. `None` when some byte is in no extent, or
    /// without a device / arena. (One entry: the caller's interface predates single copies.)
    pub fn read_back_guest(&mut self, address: u64, bytes: u64) -> Option<Vec<Vec<u8>>> {
        address.checked_add(bytes)?;
        let pieces = self.lower.arena.locate(address, bytes)?;
        let frame = u64::from(self.frame);
        let mut acc = self.device.as_mut()?.arena_access(frame)?;
        let parts = lower::ArenaAccess::read_many(&mut acc, &pieces)?;
        Some(vec![parts.concat()])
    }

    /// Whether the upload arena holds the three argument words of an indirect thread-dimension
    /// dispatch at `a`: without an extent the readback after a submit and wait would find
    /// nothing either (a submit makes no extents), so the host skips the round trip.
    pub fn thread_dims_in_arena(&self, a: u64) -> bool {
        self.lower.arena.locate(a, 12).is_some()
    }

    /// The three argument words at `a` as the GPU holds them, read back from the upload arena
    /// ([`ThreadDimsSource::Arena`]). The caller has submitted every op before the dispatch and
    /// waited for them (the GPU's writes of the words, often through the address page table,
    /// are not in guest memory yet). The result goes into [`Lowering::dims_from_gpu`] right
    /// before the op is pushed. `None`: no extent, no device, or a short read.
    pub fn read_back_thread_dims(&mut self, a: u64) -> Option<[u32; 3]> {
        let b = self.read_back_guest(a, 12)?.into_iter().next()?;
        lower::dims_words(&b)
    }

    /// [`Self::read_back_guest`] for many guest ranges in one GPU copy and one wait (the
    /// deferred resolve's batch). `None` for a range some byte of which is in no extent.
    pub fn read_back_guest_many(&mut self, ranges: &[(u64, u64)]) -> Vec<Option<Vec<u8>>> {
        let mut pieces: Vec<(u64, u64)> = Vec::new();
        let mut spans: Vec<Option<(usize, usize)>> = Vec::with_capacity(ranges.len());
        for &(a, n) in ranges {
            match self.lower.arena.locate(a, n) {
                Some(p) => {
                    spans.push(Some((pieces.len(), p.len())));
                    pieces.extend(p);
                }
                None => spans.push(None),
            }
        }
        let frame = u64::from(self.frame);
        let parts = self
            .device
            .as_mut()
            .and_then(|d| d.arena_access(frame))
            .and_then(|mut acc| lower::ArenaAccess::read_many(&mut acc, &pieces));
        spans
            .into_iter()
            .map(|s| {
                let (i, k) = s?;
                parts.as_ref().map(|p| p[i..i + k].concat())
            })
            .collect()
    }

    /// Batched [`Self::read_back_guest_many`]: reads `ranges` in batches of at most `batch_bytes`
    /// so staging memory stays bounded when comparing large passes.
    pub fn read_back_guest_batched(
        &mut self,
        ranges: &[(u64, u64)],
        batch_bytes: u64,
    ) -> Vec<Option<Vec<u8>>> {
        let cap = batch_bytes.max(1);
        let mut out = Vec::with_capacity(ranges.len());
        let mut first = 0usize;
        while first < ranges.len() {
            let mut total = 0u64;
            let mut last = first;
            while last < ranges.len() {
                let bytes = ranges[last].1;
                if last > first && total.saturating_add(bytes) > cap {
                    break;
                }
                total = total.saturating_add(bytes);
                last += 1;
            }
            out.extend(self.read_back_guest_many(&ranges[first..last]));
            first = last;
        }
        out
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
        self.flush_mem(seeds, pipelines, label, None)
    }

    /// [`Self::flush`] with guest memory for the deferred (image-heap) texture contents.
    pub fn flush_mem(
        &mut self,
        seeds: &dyn Seeds,
        pipelines: &dyn PipelineSource,
        label: &str,
        mem: Option<&dyn GuestRead>,
    ) -> Result<Option<UnitReport>, DeviceError> {
        let t = Instant::now();
        let i0 = self.instr();
        let frame = u64::from(self.frame);
        match self.device.as_mut().and_then(|d| d.arena_access(frame)) {
            Some(mut acc) => self
                .lower
                .build_unit_with(seeds, &mut self.unit, Some(&mut acc)),
            None => self.lower.build_unit(seeds, &mut self.unit),
        }
        self.stats.build_instr += self.instr() - i0;
        self.stats.build_ns += t.elapsed().as_nanos() as u64;
        self.stats.units += 1;
        self.stats.plan_ops += self.unit.pi.ops.len() as u64;
        self.stats.rendered_ops += u64::from(self.unit.ops);
        self.stats.htile_clears += u64::from(self.unit.htile_clears);
        if let (Some(d), Some(m)) = (self.device.as_mut(), self.meter.as_ref()) {
            d.meter = Some(std::sync::Arc::clone(m));
        }
        match self.device.as_mut() {
            Some(d) => {
                let r = d.run_unit_mem(
                    u64::from(self.frame),
                    &mut self.lower,
                    &mut self.unit,
                    pipelines,
                    label,
                    mem,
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
                for (a, b) in self.stats.setup_parts_ns.iter_mut().zip(r.setup_parts_ns) {
                    *a += b;
                }
                self.stats.plan_ns += r.plan_ns;
                self.stats.record_ns += r.record_ns;
                self.stats.setup_instr += r.setup_instr;
                self.stats.plan_instr += r.plan_instr;
                self.stats.record_instr += r.record_instr;
                self.stats.record_worker_ns += r.record_worker_ns;
                self.stats.add_plan(&r.plan_stats);
                Ok(Some(r))
            }
            None => {
                let tp = Instant::now();
                let ip = self.instr();
                self.dry_planner
                    .plan(&self.unit.pi, &mut self.dry_plan)
                    .map_err(|e| DeviceError::Plan(e.to_string()))?;
                self.stats.plan_ns += tp.elapsed().as_nanos() as u64;
                self.stats.plan_instr += self.instr() - ip;
                self.stats.passes += u64::from(self.dry_plan.stats.passes);
                self.stats.nodes += self.dry_plan.nodes.len() as u64;
                self.stats.barrier_cmds += u64::from(self.dry_plan.stats.barrier_cmds);
                self.stats.submits += u64::from(self.dry_plan.stats.batches);
                let ps = self.dry_plan.stats.clone();
                self.stats.add_plan(&ps);
                self.lower.arena.mark_uploaded();
                // The device would create the heap table's new images now (dry runs keep the
                // same watermark, so CPU-table rules that depend on it behave as on a device).
                if let Some(h) = self.lower.heap.as_mut() {
                    if std::env::var_os("PSVI_RENDER_HEAP_UPLOAD_CHECK").is_some() {
                        heap_upload_check(&h.tex.images[h.images_made.min(h.tex.images.len())..], label);
                    }
                    h.images_made = h.tex.images.len();
                }
                Ok(None)
            }
        }
    }
}

/// Dry-run diagnostics (`PSVI_RENDER_HEAP_UPLOAD_CHECK`): the copies the device would make for
/// the unit's new heap images, each checked against its image (mip, layers, extent at the mip)
/// and against the image's linear source bytes (region offset inside the detiled size).
fn heap_upload_check(new: &[tex::TexImage], label: &str) {
    let mut bad = 0usize;
    let mut bytes = 0u64;
    for t in new {
        let linear = match &t.deferred {
            Some(tex::Deferred::Guest { key, .. }) => psvi_cache::textures::surface_of(key)
                .ok()
                .and_then(|d| psvi_detile::surface_layout(&d).ok())
                .map(|l| l.linear().size),
            Some(tex::Deferred::Linear(l)) => Some(l.len() as u64),
            Some(tex::Deferred::Bytes(b)) => Some(b.iter().map(|(_, v)| v.len() as u64).sum()),
            None => None,
        };
        bytes += linear.unwrap_or(0);
        for g in &t.regions {
            let ext = |d: usize| (t.extent[d] >> g.mip).max(1);
            let why = if g.mip >= t.levels {
                Some("mip >= image levels")
            } else if g.layer + g.layers.max(1) > t.layers.max(1) {
                Some("layers outside the image")
            } else if g.extent[0] > ext(0) || g.extent[1] > ext(1) || g.extent[2].max(1) > ext(2).max(1) {
                Some("extent larger than the mip")
            } else if linear.is_some_and(|n| g.arena_offset >= n) {
                Some("source offset past the linear bytes")
            } else {
                None
            };
            if let Some(why) = why {
                bad += 1;
                if bad <= 20 {
                    eprintln!(
                        "[heap-upload-check] {label}: image {:#x} {:?} {}x{}x{} levels {} layers {}: region mip {} layer {}+{} extent {:?} offset {:#x} (linear {:?}): {why}",
                        t.address, t.format, t.extent[0], t.extent[1], t.extent[2], t.levels, t.layers,
                        g.mip, g.layer, g.layers, g.extent, g.arena_offset, linear
                    );
                }
            }
        }
    }
    if !new.is_empty() {
        eprintln!("[heap-upload-check] {label}: {} new heap images, {:.1} MiB linear, {bad} bad regions", new.len(), bytes as f64 / 1048576.0);
    }
}
