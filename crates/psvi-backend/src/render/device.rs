//! Device half of the shared renderer: creates what a unit needs (frame upload arena, page
//! table, indirect guard buffers, render targets, textures, views, samplers, staging and
//! readback buffers), plans the unit, records it through psvi-record's RECORD stage (parallel
//! workers, ordered submit) and returns the timeline values its batches signal.
//!
//! Lifetimes: every Vulkan object is a psvi-vk wrapper; dropping one defers its destruction until
//! the queue passed the last submitted value (psvi-vk `lifetime`), so a unit's buffers are
//! dropped right after its submission, the frame arena and page table at the next frame, render
//! targets when the CPU half retires them.

use std::sync::Arc;
use std::time::{Duration, Instant};

use ash::vk;
use psvi_ir::plan::output::Plan;
use psvi_record::aspect;
use psvi_record::bind::{ARENA, FAULT_BUFFER, PAGE_TABLE, WHOLE};
use psvi_record::guard::{IndirectGuard, MESH_PARAMS_OFFSET, SLOT_BYTES};
use psvi_record::input::DescKind;
use psvi_record::lower::{MESH_BLOCK_INDEX_ADDRESS, address_words, task_words};
use psvi_record::pipelines::{BoundPipeline, PipelineSource, Slot};
use psvi_record::resources::{BufferEntry, ImageEntry, ResourceTable, SubView, ViewEntry};
use psvi_record::{FrameIn, RecordConfig, RecordStage};
use psvi_vk::{
    Buffer, BufferDesc, Context, DeviceContext, Image, ImageDesc, ImageView, MemoryClass, ViewDesc,
};

use super::hang::{LastUnit, crumb_line, guard_record_line, running_modules};
use super::heap::{HeapDevice, HeapHost};
use super::lower::{GUARD, GUARD_JOBS, GUARD_KEY, LOOP_REPORT, Lowering, PushPatch, TEX_IMG0, TargetSlot, Unit};
use super::tex::{TexImage, TexSource, TexView, format_aspects};

/// The device's host format for a Z16 target with S8, probed as the reference does
/// (`psvi_desc::vkmap::z16_s8_host_format`: the first of D16S8, D24S8, D32S8 the device
/// supports as a single-sampled 2D optimal depth target): D16S8 on RADV, D24S8 on NVIDIA.
/// `UNDEFINED` when none is.
pub fn z16_stencil_format(ctx: &Context) -> vk::Format {
    psvi_desc::vkmap::z16_s8_host_format(|f| {
        let d = ImageDesc::new_2d("z16-s8", f, 1, 1, psvi_desc::vkmap::DEPTH_TARGET_USAGE);
        ctx.image_format_limits(&d)
            .is_some_and(|l| l.sample_counts & vk::SampleCountFlags::TYPE_1.as_raw() != 0)
    })
}

/// Errors of the device half.
#[derive(Debug, thiserror::Error)]
pub enum DeviceError {
    #[error("vulkan: {0}")]
    Vk(#[from] psvi_vk::VkError),
    #[error("record: {0}")]
    Record(#[from] psvi_record::RecordError),
    #[error("plan: {0}")]
    Plan(String),
    #[error("upload arena of the frame needs {need} bytes, capacity {cap} (PSVI_RENDER_ARENA_MIB)")]
    ArenaOverflow { need: u64, cap: u64 },
    #[error("{0}")]
    Other(String),
}

/// Settings of the device half.
#[derive(Clone, Debug)]
pub struct DeviceConfig {
    pub record: RecordConfig,
    /// Capacity of one frame's upload arena (bytes).
    pub arena_bytes: u64,
    /// Largest page table (bytes).
    pub page_table_max: u64,
    /// Pre-submit log file (GPU rule 5), synced before every submit (once per submit: lines
    /// are written as they come, [`DeviceHalf::sync_log`] puts them on disk).
    pub presubmit_log: Option<std::path::PathBuf>,
    /// The pre-submit log names every op of a unit (tag, kind, module ids, group counts).
    pub presubmit_ops: bool,
    /// One-shot upload buffers (seed and target-start staging, heap and texture-cache
    /// staging) in system RAM ([`MemoryClass::UploadSystem`]) instead of host-visible VRAM.
    pub staging_system_ram: bool,
    /// The upload arena and the page table in system RAM: no VRAM for them, the GPU reads
    /// (and writes) the guest copies over the bus.
    pub arena_system_ram: bool,
    /// Device-local use (bytes, `VK_EXT_memory_budget`) above which a unit is not submitted:
    /// checked once the unit's resources exist (0: no check).
    pub vram_stop: u64,
}

impl Default for DeviceConfig {
    fn default() -> Self {
        Self {
            record: RecordConfig::default(),
            arena_bytes: 512 << 20,
            page_table_max: 768 << 20,
            presubmit_log: None,
            presubmit_ops: false,
            staging_system_ram: false,
            arena_system_ram: false,
            vram_stop: 0,
        }
    }
}

/// The parts of a unit's setup timed on their own ([`UnitReport::setup_parts_ns`]): waits for
/// earlier frames' GPU work (arena regions), arena uploads (persistent copies, the frame
/// region, mesh blocks), the address page table, image-heap textures, frame textures (images,
/// views, samplers), the texture cache's new images, the image-heap host's slot uploads, and
/// the pre-submit log's trips to the disk inside the setup.
pub const SETUP_PARTS: [&str; 8] = ["wait", "arena", "page_table", "heap", "frame_tex", "texcache", "heap_host", "log_sync"];

/// What one unit did on the device.
#[derive(Clone, Debug, Default)]
pub struct UnitReport {
    pub batch_values: Vec<u64>,
    pub passes: u32,
    pub nodes: u32,
    pub barrier_commands: u32,
    pub draws: u64,
    pub dispatches: u64,
    pub rejected: u32,
    /// Command buffers recorded (one per plan node or pass chunk).
    pub cmd_buffers: u32,
    pub plan_ns: u64,
    pub record_ns: u64,
    pub setup_ns: u64,
    /// Parts of `setup_ns` ([`SETUP_PARTS`]), ns.
    pub setup_parts_ns: [u64; SETUP_PARTS.len()],
    pub setup_instr: u64,
    pub plan_instr: u64,
    pub record_instr: u64,
    /// CPU time of the record workers (sum), ns.
    pub record_worker_ns: u64,
    /// Readback bytes: (target index, aspect, array layer, bytes).
    pub readbacks: Vec<(u32, u8, u32, Vec<u8>)>,
    /// The target whose colour readback went into the present slot
    /// ([`DeviceHalf::set_present_slot`]): copied on the GPU, not waited for, not read.
    pub present_slot_target: Option<u32>,
    /// Time waiting for and reading the host readbacks (ns).
    pub readback_ns: u64,
    /// The planner's counters of the unit (splits by cause, barrier kinds).
    pub plan_stats: psvi_ir::plan::output::PlanStats,
}

impl UnitReport {
    pub fn last_value(&self) -> Option<u64> {
        self.batch_values.last().copied()
    }
}

struct FrameArena {
    buf: Buffer,
    address: u64,
    cap: u64,
}

const PT: psvi_cache::buffers::PageTableLayout = psvi_cache::buffers::PageTableLayout::REFERENCE;

struct PageTable {
    table: Buffer,
    faults: Buffer,
    table_bytes: u64,
    fault_bytes: u64,
    entries: std::collections::BTreeMap<u64, u64>,
    copies_seen: usize,
    /// Timeline value of the last submitted unit that bound the table.
    last_use: u64,
}

struct TargetImage {
    image: Arc<Image>,
    /// One attachment view per array layer.
    _views: Vec<ImageView>,
}

/// [`DeviceHalf::memory_by_class`].
#[derive(Clone, Copy, Debug, Default)]
pub struct MemoryByClass {
    pub targets: u64,
    pub arena: u64,
    pub page_table: u64,
    pub staging: u64,
}

/// The device half.
pub struct DeviceHalf<'c> {
    ctx: &'c Context,
    pub cfg: DeviceConfig,
    stage: RecordStage<'c>,
    planner: psvi_plan::Planner,
    plan: Plan,
    res: ResourceTable,
    guard: Option<IndirectGuard>,
    arena: Option<FrameArena>,
    arena_frame: u64,
    /// Persistent arena: last submitted value of the frame that used each frame region.
    half_value: [u64; 2],
    persist_epoch: u64,
    /// Length of the pre-submit log at its last trip to the disk ([`Self::sync_log`]).
    log_synced: std::sync::atomic::AtomicU64,
    /// The arena buffer is the persistent one (extents kept across frames).
    arena_persistent: bool,
    /// Arena generation the page table was built for.
    pt_generation: u64,
    /// The arena's generation changed since the table was built: its entries are rebuilt
    /// from every guest copy at the next unit that binds it ([`Self::update_page_table`]).
    pt_stale: bool,
    page_table: Option<PageTable>,
    /// A unit bound the page table (and the fault bitmap) since the last fault scan.
    faults_pending: bool,
    targets: Vec<Option<TargetImage>>,
    tex_images: Vec<Option<Arc<Image>>>,
    tex_views: Vec<ImageView>,
    samplers: Vec<psvi_vk::Sampler>,
    log: Option<std::sync::Mutex<std::fs::File>>,
    heap_host: Option<Box<dyn HeapHost + 'c>>,
    /// The last unit's guard buffer: (buffer, slots, timeline value, pre-submit label).
    last_guard: Option<(Buffer, u32, u64, String)>,
    /// The last submitted unit, for [`Self::hang_report`].
    last_unit: Option<LastUnit>,
    pub heap: HeapDevice,
    /// The texture cache's device images and views.
    pub cache: HeapDevice,
    /// Device-local bytes the frame table's textures (seed images, guest textures bound
    /// directly) may take (0: no limit); beyond it they are created in host memory.
    pub tex_vram_budget: u64,
    pub tex_vram_bytes: u64,
    pub tex_host_bytes: u64,
    /// Instruction meter of the calling thread (measurements only).
    pub meter: Option<super::InstrMeter>,
    /// GPU present: the next unit's colour readback of this target goes into this device
    /// buffer (taken by the next unit, used or not).
    present_slot: Option<(u32, Arc<Buffer>)>,
    /// Host readback buffers of completed units, kept for reuse (same size).
    readback_spare: Vec<Buffer>,
    /// Loop report buffers of submitted units, oldest first ([`Self::poll_loop_reports`]).
    loop_reports: std::collections::VecDeque<LoopReport>,
    loop_report_spare: Vec<Buffer>,
    /// Units whose loop report was read / of those, units in which a loop cap fired.
    pub loop_units_read: u64,
    pub loop_units_fired: u64,
    /// Per-node GPU time (`cfg.record.timing` on a device with usable timestamps).
    pub gpu_time: Option<super::gputime::UnitTimer>,
}

/// One submitted unit's loop report buffer.
struct LoopReport {
    buf: Buffer,
    /// The unit's last timeline value.
    value: u64,
    label: String,
    /// All rendered ops of the unit / those with loops in a module.
    ops: usize,
    loop_tags: Vec<u64>,
}

/// The line of one unit's loop report (`words`: 0 = a cap fired, 1 = a loop ended without).
fn loop_report_line(when: &str, r: &LoopReport, words: [u32; 2]) -> String {
    let verdict = match words {
        [0, 0] => "no loop exit ran",
        [0, _] => "loops ran, no cap fired",
        _ => "LOOP CAP FIRED",
    };
    format!(
        "loop report {when} {}: {verdict} (word0={} word1={}; {} ops, {} with loops: tags {:?})",
        r.label,
        words[0],
        words[1],
        r.ops,
        r.loop_tags.len(),
        r.loop_tags
    )
}

fn loop_report_words(b: &Buffer) -> Result<[u32; 2], psvi_vk::VkError> {
    let bytes = b.read(0, 8)?;
    let w = |i: usize| u32::from_le_bytes([bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3]]);
    Ok([w(0), w(4)])
}

/// Host readback buffers kept for reuse.
const READBACK_SPARE: usize = 4;

fn srgb_twin(f: vk::Format) -> vk::Format {
    match f {
        vk::Format::R8G8B8A8_SRGB => vk::Format::R8G8B8A8_UNORM,
        vk::Format::B8G8R8A8_SRGB => vk::Format::B8G8R8A8_UNORM,
        f => f,
    }
}

impl<'c> DeviceHalf<'c> {
    /// The device's `minStorageBufferOffsetAlignment` (at least 1): storage-buffer bindings the
    /// CPU half lowers for this device are multiples of it.
    #[must_use]
    pub fn storage_offset_align(&self) -> u64 {
        self.ctx.caps().limits.min_storage_buffer_offset_alignment.max(1)
    }

    pub fn new(ctx: &'c Context, cfg: DeviceConfig) -> Result<Self, DeviceError> {
        let stage = RecordStage::new(ctx, cfg.record)?;
        let log = match &cfg.presubmit_log {
            Some(p) => Some(std::sync::Mutex::new(
                std::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(p)
                    .map_err(|e| {
                        DeviceError::Other(format!("presubmit log {}: {e}", p.display()))
                    })?,
            )),
            None => None,
        };
        let staging_system_ram = cfg.staging_system_ram;
        let gpu_time = if cfg.record.timing {
            super::gputime::UnitTimer::new(ctx)
        } else {
            None
        };
        Ok(Self {
            ctx,
            cfg,
            stage,
            planner: psvi_plan::Planner::new(super::lower::plan_config()),
            plan: Plan::default(),
            res: ResourceTable::new(),
            guard: None,
            arena: None,
            arena_frame: u64::MAX,
            half_value: [0; 2],
            persist_epoch: 0,
            log_synced: std::sync::atomic::AtomicU64::new(u64::MAX),
            arena_persistent: false,
            pt_generation: 0,
            pt_stale: false,
            page_table: None,
            faults_pending: false,
            targets: Vec::new(),
            tex_images: Vec::new(),
            tex_views: Vec::new(),
            samplers: Vec::new(),
            log,
            heap_host: None,
            last_guard: None,
            last_unit: None,
            heap: HeapDevice {
                staging_system_ram,
                ..HeapDevice::default()
            },
            cache: HeapDevice {
                staging_system_ram,
                ..HeapDevice::default()
            },
            tex_vram_budget: 0,
            tex_vram_bytes: 0,
            tex_host_bytes: 0,
            meter: None,
            present_slot: None,
            readback_spare: Vec::new(),
            loop_reports: std::collections::VecDeque::new(),
            loop_report_spare: Vec::new(),
            loop_units_read: 0,
            loop_units_fired: 0,
            gpu_time,
        })
    }

    /// Reads the GPU times of every unit that completed (never waits); returns the units read.
    /// Called before every unit and by [`Self::gpu_time_report`].
    pub fn poll_gpu_time(&mut self) -> u32 {
        let Some(t) = self.gpu_time.as_mut() else {
            return 0;
        };
        if t.pending() == 0 {
            return 0;
        }
        let Ok(done) = self.ctx.queue().timeline().completed() else {
            return 0;
        };
        t.poll(done)
    }

    /// The `[gpu-time]` report lines of the window that ends now (`None` without timing):
    /// `seconds` window length, `frames` flips in it, `t` seconds since start.
    pub fn gpu_time_report(&mut self, seconds: f64, frames: u64, t: f64) -> Option<String> {
        self.poll_gpu_time();
        Some(self.gpu_time.as_mut()?.report(seconds, frames, t))
    }

    /// GPU present (live window): the next unit's colour readback of `target` is copied into
    /// `buf` (a device buffer the window presenter reads later on the same queue) instead of a
    /// host readback buffer, and is neither waited for nor read; the unit reports it in
    /// [`UnitReport::present_slot_target`]. The copy is the planned readback op, so the planner
    /// orders it against the target's writes and keeps the target's layout. Applies to the next
    /// unit only (a slot smaller than the readback, or no readback of `target`: not used).
    pub fn set_present_slot(&mut self, target: u32, buf: Arc<Buffer>) {
        self.present_slot = Some((target, buf));
    }

    /// Drops a present slot no unit took (the flush ran nothing): a later unit must not write
    /// into a slot its flip no longer owns.
    /// Device memory by class (bytes, for the live VRAM breakdown): render targets, the arena
    /// buffer, the page table and fault bitmap, the kept upload staging buffers.
    pub fn memory_by_class(&self) -> MemoryByClass {
        MemoryByClass {
            targets: self
                .targets
                .iter()
                .flatten()
                .map(|t| t.image.memory_bytes())
                .sum(),
            arena: self.arena.as_ref().map_or(0, |a| a.buf.size()),
            page_table: self
                .page_table
                .as_ref()
                .map_or(0, |p| p.table_bytes + p.fault_bytes),
            staging: self.heap.staging_bytes() + self.cache.staging_bytes(),
        }
    }

    pub fn clear_present_slot(&mut self) {
        self.present_slot = None;
    }

    /// A host readback buffer of `size` bytes: a spare one of a completed unit, or a new one.
    fn readback_buffer(&mut self, size: u64) -> Result<Buffer, DeviceError> {
        // `buffer` rounds tiny sizes up to 16 bytes.
        if let Some(i) = self.readback_spare.iter().position(|b| b.size() == size.max(16)) {
            return Ok(self.readback_spare.swap_remove(i));
        }
        self.buffer(
            "readback",
            size,
            vk::BufferUsageFlags::TRANSFER_DST,
            MemoryClass::Readback,
        )
    }

    /// Installs the host's image heap (set 1, element descriptors, slot words).
    pub fn set_heap_host(&mut self, host: Box<dyn HeapHost + 'c>) {
        self.res.image_heap = Some(host.descriptor_set());
        self.heap_host = Some(host);
    }

    pub fn context(&self) -> &'c Context {
        self.ctx
    }

    /// Writes a pre-submit line (stderr and the log file, synced).
    /// What the guard did in the last unit that had guarded records, once that unit
    /// completed (`None` before, or when already taken): read from its host-visible guard
    /// buffer and written to the pre-submit log.
    pub fn guard_summary(&mut self) -> Option<psvi_record::guard::GuardSummary> {
        self.poll_loop_reports();
        let (_, _, v, _) = self.last_guard.as_ref()?;
        if self.ctx.queue().timeline().completed().ok()? < *v {
            return None;
        }
        let (b, n, _, label) = self.last_guard.take()?;
        let bytes = b.read(0, u64::from(n) * psvi_record::guard::SLOT_BYTES).ok()?;
        let words: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let g = psvi_record::guard::summarize(&words, n);
        self.note(&format!("guard after {label}: {g:?}"));
        Some(g)
    }

    /// Reads the loop report of every unit that completed since the last call, one line per
    /// unit in the pre-submit log ("loop report after <label>: ..."): whether a loop cap fired
    /// in the unit (word 0), whether any capped loop ended at all (word 1; with 0 and 0 no
    /// instrumented loop ran, or the binding does not work), and the tags of its ops with
    /// loops. Returns the units in which a cap fired. Called before every unit and by
    /// [`Self::guard_summary`].
    pub fn poll_loop_reports(&mut self) -> u32 {
        let Ok(done) = self.ctx.queue().timeline().completed() else {
            return 0;
        };
        let mut fired = 0;
        while self.loop_reports.front().is_some_and(|r| r.value <= done) {
            let Some(r) = self.loop_reports.pop_front() else {
                break;
            };
            match loop_report_words(&r.buf) {
                Ok(w) => {
                    self.loop_units_read += 1;
                    if w[0] != 0 {
                        self.loop_units_fired += 1;
                        fired += 1;
                    }
                    self.note(&loop_report_line("after", &r, w));
                }
                Err(e) => self.note(&format!("loop report after {}: unreadable: {e}", r.label)),
            }
            if self.loop_report_spare.len() < READBACK_SPARE {
                self.loop_report_spare.push(r.buf);
            }
        }
        fired
    }

    /// While a unit's wait runs late or after it failed (device lost: host-visible memory stays
    /// mapped): the running plan node and its ops from the breadcrumbs, and the guard's slots as
    /// the GPU wrote them so far (verdicts, the largest launches with their op tags). Written to
    /// the pre-submit log; returns the lines.
    /// The modules of the last unit's node the breadcrumbs show running now (empty: none runs,
    /// or no breadcrumbs).
    pub fn running_modules(&self) -> Vec<u64> {
        match (&self.last_unit, self.stage.breadcrumbs().map(psvi_vk::Breadcrumbs::read)) {
            (Some(u), Some(Ok(s))) => running_modules(u, s.last_begun, s.last_ended),
            _ => Vec::new(),
        }
    }

    pub fn hang_report(&mut self, why: &str) -> Vec<String> {
        let mut out = Vec::new();
        let Some(u) = self.last_unit.clone() else {
            out.push(format!("hang report ({why}): no unit submitted"));
            return self.noted(out);
        };
        let done = self.ctx.queue().timeline().completed().ok();
        out.push(format!(
            "hang report ({why}): {} value {} completed {done:?}",
            u.label, u.value
        ));
        match self.stage.breadcrumbs().map(psvi_vk::Breadcrumbs::read) {
            Some(Ok(s)) => out.push(crumb_line(&u, s.last_begun, s.last_ended)),
            Some(Err(e)) => out.push(format!("breadcrumbs unreadable: {e}")),
            None => out.push("breadcrumbs off".into()),
        }
        if let Some((b, n, v, label)) = &self.last_guard
            && *v == u.value
        {
            match b.read(0, u64::from(*n) * psvi_record::guard::SLOT_BYTES) {
                Ok(bytes) => {
                    let words: Vec<u32> = bytes
                        .chunks_exact(4)
                        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                        .collect();
                    let g = psvi_record::guard::summarize(&words, *n);
                    out.push(format!("guard so far in {label}: {g:?}"));
                    for (slot, verdict, e, l) in psvi_record::guard::largest_launches(&words, *n, 4) {
                        let tag = u.guard_tags.iter().find(|t| t.0 == slot).map(|t| t.1);
                        out.push(format!(
                            "  guard slot {slot} tag {tag:?}: {verdict:?} launched {:?} = {l}",
                            &e[..3]
                        ));
                    }
                }
                Err(e) => out.push(format!("guard buffer unreadable: {e}")),
            }
        } else if !u.guard_tags.is_empty() {
            out.push("guard buffer of the unit not kept".into());
        }
        // The loop reports of the units not yet read, as the GPU wrote them so far.
        for r in &self.loop_reports {
            match loop_report_words(&r.buf) {
                Ok(w) => out.push(loop_report_line("so far in", r, w)),
                Err(e) => out.push(format!("loop report of {} unreadable: {e}", r.label)),
            }
        }
        self.noted(out)
    }

    fn noted(&self, lines: Vec<String>) -> Vec<String> {
        for l in &lines {
            self.note(l);
        }
        lines
    }

    /// The page faults since the last call ([`super::faults`]): guest pages the translated
    /// shaders read by device address without a page-table entry (they read zeros), and heap
    /// rows. Scans the host-visible fault bitmap in place and clears the 8-byte words that held a
    /// set bit. Nothing is scanned when no unit bound the page table since the last call (the
    /// shaders keep no summary, so a scan reads the whole bitmap: about a millisecond, see
    /// `faults::scan_sparse`). `None` without a page table (no op used one yet) or when the
    /// bitmap cannot be read.
    ///
    /// The caller need not wait for the submitted work (a live host scans at a frame change,
    /// with units still running). The clear is not atomic against a running shader: a bit set
    /// in a word between its read here and its clear is lost, and a bit set after the scan
    /// passed is found by the next one. A lost bit is not an error: the page still has no
    /// entry, so its next read faults again and it is entered one scan later.
    pub fn take_page_faults(&mut self) -> Option<super::faults::PageFaults> {
        let pt = self.page_table.as_mut()?;
        let mut out = super::faults::PageFaults::default();
        if !std::mem::take(&mut self.faults_pending) {
            return Some(out);
        }
        let mut set = Vec::new();
        super::faults::scan_sparse(pt.faults.mapped(0, pt.fault_bytes).ok()?, &PT, &mut out, &mut set);
        for o in set {
            pt.faults.write(o, &[0u8; 8]).ok()?;
        }
        Some(out)
    }

    pub fn note(&self, line: &str) {
        note_to(&self.log, line);
    }

    /// Puts the pre-submit log on disk (GPU rule 5): called before every submit of a unit's
    /// work, not per line (one `FlushFileBuffers` per line cost the live renderer about 15 % of
    /// its thread in a GTA VI scene with dozens of units and hundreds of lines per frame).
    /// Nothing written since the last trip: no trip (the setup synced up to three times per
    /// unit, each about a millisecond on the owner's disk, a few hundred units per world frame).
    fn sync_log(&self) {
        use std::sync::atomic::Ordering;
        if let Some(f) = &self.log
            && let Ok(f) = f.lock()
        {
            let len = f.metadata().map(|m| m.len()).ok();
            if len.is_some() && len == Some(self.log_synced.load(Ordering::Relaxed)) {
                return;
            }
            let _ = f.sync_data();
            self.log_synced.store(len.unwrap_or(u64::MAX), Ordering::Relaxed);
        }
    }

    /// Memory class of one-shot staging buffers ([`DeviceConfig::staging_system_ram`]).
    fn staging_class(&self) -> MemoryClass {
        if self.cfg.staging_system_ram {
            MemoryClass::UploadSystem
        } else {
            MemoryClass::Upload
        }
    }

    /// Memory class of the arena and the page table ([`DeviceConfig::arena_system_ram`]).
    fn arena_class(&self) -> MemoryClass {
        if self.cfg.arena_system_ram {
            MemoryClass::UploadSystem
        } else {
            MemoryClass::Upload
        }
    }

    fn buffer(
        &self,
        name: &str,
        size: u64,
        usage: vk::BufferUsageFlags,
        class: MemoryClass,
    ) -> Result<Buffer, DeviceError> {
        Ok(Buffer::new(
            self.ctx,
            &BufferDesc {
                name,
                size: size.max(16),
                usage,
                class,
            },
        )?)
    }

    fn make_target(&mut self, t: &TargetSlot) -> Result<TargetImage, DeviceError> {
        let color = t.aspects == aspect::COLOR;
        let img_fmt = srgb_twin(t.format);
        let sup = self.ctx.format_support(img_fmt);
        let storage = color && sup.storage();
        let usage = vk::ImageUsageFlags::TRANSFER_SRC
            | vk::ImageUsageFlags::TRANSFER_DST
            | vk::ImageUsageFlags::SAMPLED
            | if storage {
                vk::ImageUsageFlags::STORAGE
            } else {
                vk::ImageUsageFlags::empty()
            }
            | if color {
                vk::ImageUsageFlags::COLOR_ATTACHMENT
            } else {
                vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
            };
        let layers = t.layers.max(1);
        let mut d = ImageDesc::new_2d("render-target", img_fmt, t.width, t.height, usage).layers(layers);
        if color {
            d = d.flags(vk::ImageCreateFlags::MUTABLE_FORMAT);
        }
        let image = Arc::new(Image::new(self.ctx, &d)?);
        // An array target: one image of every layer; draws render one layer through its view.
        let mut views = Vec::with_capacity(layers as usize);
        let mut subs = Vec::with_capacity(layers as usize);
        for layer in 0..layers {
            let view = ImageView::new(
                self.ctx,
                &image,
                &ViewDesc {
                    format: Some(t.format),
                    range: Some(vk::ImageSubresourceRange {
                        aspect_mask: vk::ImageAspectFlags::from_raw(u32::from(t.aspects)),
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: layer,
                        layer_count: 1,
                    }),
                    usage: Some(usage & !vk::ImageUsageFlags::STORAGE),
                    ..Default::default()
                },
            )?;
            subs.push(SubView {
                mip: 0,
                layer_base: layer as u16,
                layer_count: 1,
                view: view.raw(),
            });
            views.push(view);
        }
        self.res.set_image(
            t.id,
            ImageEntry {
                raw: image.raw(),
                format: t.format,
                extent: vk::Extent3D {
                    width: t.width,
                    height: t.height,
                    depth: 1,
                },
                mips: 1,
                layers: layers as u16,
                samples: vk::SampleCountFlags::TYPE_1,
                aspects: t.aspects,
                views: subs,
            },
        );
        Ok(TargetImage { image, _views: views })
    }

    /// Runs one built unit: device objects, plan, record, submit. `frame`: the planning frame
    /// (a new frame retires the previous frame's arena, page table and textures).
    #[allow(clippy::too_many_lines)]
    pub fn run_unit(
        &mut self,
        frame: u64,
        low: &mut Lowering,
        unit: &mut Unit,
        pipelines: &dyn PipelineSource,
        label: &str,
    ) -> Result<UnitReport, DeviceError> {
        self.run_unit_mem(frame, low, unit, pipelines, label, None)
    }

    /// [`Self::run_unit`] with guest memory for deferred (image-heap) texture contents.
    #[allow(clippy::too_many_lines)]
    pub fn run_unit_mem(
        &mut self,
        frame: u64,
        low: &mut Lowering,
        unit: &mut Unit,
        pipelines: &dyn PipelineSource,
        label: &str,
        mem: Option<&dyn psvi_record::bind::GuestRead>,
    ) -> Result<UnitReport, DeviceError> {
        let t0 = Instant::now();
        let instr = |m: &Option<super::InstrMeter>| m.as_ref().map_or(0, |f| f());
        let i0 = instr(&self.meter);
        let mut rep = UnitReport::default();
        let part = |rep: &mut UnitReport, i: usize, t: Instant| rep.setup_parts_ns[i] += t.elapsed().as_nanos() as u64;
        let mut keep: Vec<Buffer> = Vec::new();
        // The present slot applies to this unit only, whatever happens below.
        let present_slot = self.present_slot.take();
        // The unit's guard buffer (read back once the unit completed: guard_summary) and the
        // pre-submit line naming its caps.
        let mut guard_buf: Option<(Buffer, u32)> = None;
        let mut guard_note: Option<String> = None;
        // ---- texture cache: images invalidated while an earlier unit was open ----
        // No op of this unit binds them (lowering hands them over one unit late); earlier units'
        // GPU work keeps them alive through the deferred destruction. Their view ids are cleared
        // so nothing binds a destroyed view.
        if !unit.needs.cache_retired_images.is_empty() || !unit.needs.cache_retired_views.is_empty() {
            self.cache.retire(
                &low.cache,
                &unit.needs.cache_retired_images,
                &unit.needs.cache_retired_views,
            );
            for &v in &unit.needs.cache_retired_views {
                self.res.remove_view(super::lower::CACHE_VIEW0 + v as u32);
            }
        }
        // ---- image heap: evicted textures (elements the mirror released), as the cache's ----
        if (!unit.needs.heap_retired_images.is_empty() || !unit.needs.heap_retired_views.is_empty())
            && let Some(h) = low.heap.as_ref()
        {
            self.heap.retire(&h.tex, &unit.needs.heap_retired_images, &unit.needs.heap_retired_views);
        }
        // ---- frame resources ----
        // Per-frame arena: one buffer per frame. Persistent arena (class B guest copies kept
        // across frames): one buffer; the frame region of this frame's parity is rewritten only
        // after the frame two back completed, an emptied persistent region only after
        // everything submitted completed.
        let persistent = low.arena.capacity();
        self.arena_persistent = persistent.is_some();
        let tp = Instant::now();
        if self.arena_frame != frame {
            match persistent {
                None => {
                    self.arena = None;
                    self.page_table = None;
                }
                Some(_) => {
                    let v = self.half_value[(low.arena.frame_half() & 1) as usize];
                    if v > 0 {
                        self.ctx.queue().wait(v, Some(Duration::from_secs(20)))?;
                    }
                }
            }
            self.arena_frame = frame;
        }
        if let Some(cap) = persistent {
            if low.arena.persist_epoch != self.persist_epoch {
                let v = self.ctx.queue().timeline().last_submitted();
                if v > 0 {
                    self.ctx.queue().wait(v, Some(Duration::from_secs(20)))?;
                }
                self.persist_epoch = low.arena.persist_epoch;
            }
            if self.arena.as_ref().is_some_and(|a| a.cap != cap) {
                self.arena = None;
            }
            if low.arena.generation != self.pt_generation {
                self.pt_stale = true;
            }
        }
        part(&mut rep, 0, tp);
        self.pt_generation = low.arena.generation;
        let need = low.arena.end();
        if let Some(fc) = low.arena.frame_capacity()
            && low.arena.bytes.len() as u64 > fc
        {
            return Err(DeviceError::ArenaOverflow {
                need: low.arena.bytes.len() as u64,
                cap: fc,
            });
        }
        if self.arena.is_none() {
            let cap = persistent
                .unwrap_or_else(|| self.cfg.arena_bytes.max(need.next_multiple_of(1 << 20)));
            let buf = self.buffer(
                "upload-arena",
                cap,
                vk::BufferUsageFlags::STORAGE_BUFFER
                    | vk::BufferUsageFlags::VERTEX_BUFFER
                    | vk::BufferUsageFlags::INDEX_BUFFER
                    | vk::BufferUsageFlags::INDIRECT_BUFFER
                    | vk::BufferUsageFlags::TRANSFER_SRC
                    // Queue-ordered copies into the arena (retired copies taken over, staged
                    // re-reads) need it.
                    | vk::BufferUsageFlags::TRANSFER_DST
                    | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
                self.arena_class(),
            )?;
            let address = buf
                .device_address()
                .ok_or_else(|| DeviceError::Other("arena has no device address".into()))?;
            self.arena = Some(FrameArena { buf, address, cap });
        }
        let arena = self.arena.as_mut().expect("arena");
        if need > arena.cap {
            return Err(DeviceError::ArenaOverflow {
                need,
                cap: arena.cap,
            });
        }
        // New persistent guest copies (never in flight: written directly), then the frame
        // region's new bytes (the CPU half marks what was flushed).
        let tp = Instant::now();
        for (off, data) in low.arena.take_pending() {
            arena.buf.write(off, &data)?;
        }
        let len = low.arena.bytes.len() as u64;
        let base = low.arena.frame_base();
        let flushed = low.arena.flushed.min(len);
        if len > flushed {
            arena
                .buf
                .write(base + flushed, &low.arena.bytes[flushed as usize..len as usize])?;
        }
        low.arena.flushed = len;
        let arena_address = arena.address;
        for &(po, idx) in &unit.needs.mesh_blocks {
            let a = idx.map_or(0, |o| arena_address + o);
            arena
                .buf
                .write(po + MESH_BLOCK_INDEX_ADDRESS as u64, &a.to_le_bytes())?;
        }
        part(&mut rep, 1, tp);
        self.res.set_buffer(
            ARENA,
            BufferEntry {
                raw: arena.buf.raw(),
                size: arena.cap,
                host_readable: false,
                guarded: false,
            },
        );
        // ---- page table over the frame's arena copies ----
        if unit.needs.page_table {
            let tp = Instant::now();
            self.update_page_table(low, arena_address)?;
            part(&mut rep, 2, tp);
            if let Some(pt) = &self.page_table {
                self.res.set_buffer(
                    PAGE_TABLE,
                    BufferEntry {
                        raw: pt.table.raw(),
                        size: pt.table_bytes,
                        host_readable: false,
                        guarded: false,
                    },
                );
                self.faults_pending = true;
                self.res.set_buffer(
                    FAULT_BUFFER,
                    BufferEntry {
                        raw: pt.faults.raw(),
                        size: pt.fault_bytes,
                        host_readable: false,
                        guarded: false,
                    },
                );
                for d in unit.ri.descs.iter_mut() {
                    if let DescKind::Buffer {
                        res: r @ (PAGE_TABLE | FAULT_BUFFER),
                        range,
                        ..
                    } = &mut d.kind
                        && *range == WHOLE
                    {
                        *range = if *r == PAGE_TABLE {
                            pt.table_bytes
                        } else {
                            pt.fault_bytes
                        };
                    }
                }
            }
        }
        // ---- indirect guard ----
        let mut guard_address = 0u64;
        let mut guard_tags: Vec<(u32, u64)> = Vec::new();
        let n_slots = unit
            .needs
            .guard
            .iter()
            .map(|g| g.slot + 1)
            .max()
            .unwrap_or(0)
            .max(1);
        if !unit.needs.guard.is_empty() {
            if self.guard.is_none() {
                self.guard = Some(IndirectGuard::new(self.ctx)?.ok_or_else(|| {
                    DeviceError::Other("indirect guard shader missing (glslc at build time)".into())
                })?);
            }
            let guard_bytes = u64::from(n_slots) * SLOT_BYTES;
            let jobs_bytes = u64::from(n_slots) * psvi_record::guard::JOB_WORDS as u64 * 4;
            let mut gbuf = self.buffer(
                "indirect-guard",
                guard_bytes,
                vk::BufferUsageFlags::STORAGE_BUFFER
                    | vk::BufferUsageFlags::INDIRECT_BUFFER
                    | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
                    | vk::BufferUsageFlags::TRANSFER_SRC,
                MemoryClass::Readback,
            )?;
            let init: Vec<u8> = psvi_record::guard::initial_slots(n_slots)
                .iter()
                .flat_map(|w| w.to_le_bytes())
                .collect();
            gbuf.write(0, &init)?;
            guard_address = gbuf
                .device_address()
                .ok_or_else(|| DeviceError::Other("guard buffer has no device address".into()))?;
            let mut jbuf = self.buffer(
                "indirect-guard-jobs",
                jobs_bytes,
                vk::BufferUsageFlags::STORAGE_BUFFER,
                MemoryClass::Upload,
            )?;
            let mut words = vec![0u32; n_slots as usize * psvi_record::guard::JOB_WORDS];
            // The unit's budgets shared out over its records (Lowering::guard_caps).
            let mut jobs: Vec<psvi_record::guard::GuardJob> =
                unit.needs
                    .guard
                    .iter()
                    .map(|g| g.job_at(arena_address).rebased(unit.needs.guard_source_word))
                    .collect();
            let lowered = psvi_record::guard::apply_unit_caps(&mut jobs, &low.guard_caps);
            for (g, job) in unit.needs.guard.iter().zip(&jobs) {
                let w = job.encode(g.slot);
                let b = g.slot as usize * psvi_record::guard::JOB_WORDS;
                words[b..b + w.len()].copy_from_slice(&w);
            }
            // Per record, BEFORE the submit: what the guard will launch if it reads the guest
            // words of lowering time (records the CPU wrote), so a hang names its record.
            let lines: Vec<String> = unit
                .needs
                .guard
                .iter()
                .zip(&jobs)
                .enumerate()
                .map(|(i, (g, job))| {
                    guard_record_line(
                        g,
                        job,
                        unit.needs.guard_source_word,
                        unit.needs.guard_written.get(i).copied().unwrap_or(false),
                    )
                })
                .collect();
            let predicted = unit
                .needs
                .guard
                .iter()
                .zip(&jobs)
                .map(|(g, job)| {
                    let (_, e) = psvi_record::guard::predict(job, g.guest_words);
                    (psvi_record::guard::launch(job, e), g.tag)
                })
                .max()
                .unwrap_or((0, 0));
            guard_note = Some(format!(
                "guard: {} records ({} mesh), unit caps {:?}, {lowered} record caps lowered, \
                 source window word {} (largest launch from guest words {} groups/elements, tag {})\n  {}",
                jobs.len(),
                jobs.iter().filter(|j| matches!(j, psvi_record::guard::GuardJob::Mesh { .. })).count(),
                low.guard_caps,
                unit.needs.guard_source_word,
                predicted.0,
                predicted.1,
                lines.join("\n  ")
            ));
            guard_tags = unit.needs.guard.iter().map(|g| (g.slot, g.tag)).collect();
            let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            jbuf.write(0, &bytes)?;
            self.res.set_buffer(
                GUARD,
                BufferEntry {
                    raw: gbuf.raw(),
                    size: guard_bytes,
                    host_readable: false,
                    guarded: true,
                },
            );
            self.res.set_buffer(
                GUARD_JOBS,
                BufferEntry {
                    raw: jbuf.raw(),
                    size: jobs_bytes,
                    host_readable: true,
                    guarded: false,
                },
            );
            guard_buf = Some((gbuf, n_slots));
            keep.push(jbuf);
        }
        // ---- loop report ----
        // One zeroed host-visible buffer per unit; read once the unit completed.
        self.poll_loop_reports();
        self.poll_gpu_time();
        let mut report_buf: Option<Buffer> = None;
        if unit.needs.loop_report {
            let bytes = psvi_pipeline::fuel::REPORT_BYTES;
            let mut b = match self.loop_report_spare.pop() {
                Some(b) => b,
                None => self.buffer(
                    "loop-report",
                    bytes,
                    vk::BufferUsageFlags::STORAGE_BUFFER,
                    MemoryClass::Readback,
                )?,
            };
            b.write(0, &vec![0u8; bytes as usize])?;
            self.res.set_buffer(
                LOOP_REPORT,
                BufferEntry {
                    raw: b.raw(),
                    size: bytes,
                    host_readable: false,
                    guarded: false,
                },
            );
            report_buf = Some(b);
        }
        // ---- push words with device addresses ----
        for &(pstart, patch) in &unit.needs.push_patches {
            let w = match patch {
                PushPatch::Mesh(m) => m.words(arena_address),
                PushPatch::ArenaBlock(o) => address_words(arena_address + o),
                PushPatch::GuardSlot(s) => {
                    address_words(guard_address + u64::from(s) * SLOT_BYTES + MESH_PARAMS_OFFSET)
                }
                PushPatch::TaskSlot(s) => task_words(guard_address + u64::from(s) * SLOT_BYTES),
            };
            let s = pstart as usize;
            if let Some(dst) = unit.ri.push.get_mut(s..s + 5) {
                dst.copy_from_slice(&w);
            }
        }
        // ---- render targets ----
        for (i, t) in low.targets.iter().enumerate() {
            if !t.alive
                && let Some(Some(_)) = self.targets.get(i)
            {
                self.targets[i] = None;
                self.res.remove(t.id);
            }
        }
        for &ti in &unit.needs.new_targets {
            let t = low.targets[ti as usize].clone();
            let img = self.make_target(&t)?;
            if self.targets.len() <= ti as usize {
                self.targets.resize_with(ti as usize + 1, || None);
            }
            self.targets[ti as usize] = Some(img);
        }
        for (sid, _, _, bytes) in &unit.needs.target_starts {
            let mut st = self.buffer(
                "target-start",
                bytes.len() as u64,
                vk::BufferUsageFlags::TRANSFER_SRC,
                self.staging_class(),
            )?;
            st.write(0, bytes)?;
            self.res.set_buffer(
                *sid,
                BufferEntry {
                    raw: st.raw(),
                    size: bytes.len() as u64,
                    host_readable: true,
                    guarded: false,
                },
            );
            keep.push(st);
        }
        // ---- image heap: heap textures (before the frame table: shared heap textures are
        // bound directly too), the host's descriptors and slot words follow below ----
        if let Some(h) = low.heap.as_mut() {
            let targets = &self.targets;
            let tgt = |ti: u32| {
                targets
                    .get(ti as usize)
                    .and_then(|x| x.as_ref())
                    .map(|x| Arc::clone(&x.image))
            };
            let none = NoMem;
            let m: &dyn psvi_record::bind::GuestRead = mem.unwrap_or(&none);
            let log = &self.log;
            let note = |l: &str| note_to(log, l);
            let tp = Instant::now();
            self.heap
                .sync(self.ctx, h, m, &tgt, &note)
                .map_err(DeviceError::Other)?;
            part(&mut rep, 3, tp);
        }
        // ---- textures ----
        let tp = Instant::now();
        for &id in &unit.needs.retired_images {
            self.res.remove(id);
        }
        if unit.needs.new_images.start == 0 {
            // A new frame's table: the previous frame's images and views go (deferred).
            self.tex_images.clear();
            self.tex_views.clear();
            self.tex_vram_bytes = 0;
            self.tex_host_bytes = 0;
        }
        // Images some view uses as a storage image: one pass over the frame's views, only
        // when the unit makes images (was a scan of every view per frame image in every unit:
        // quadratic in the frame's texture table).
        let mut storage_imgs: Vec<bool> = Vec::new();
        if !unit.needs.new_images.is_empty() {
            storage_imgs = vec![false; low.textures.images.len()];
            for v in low.textures.views.iter().filter(|v| v.storage) {
                if let Some(s) = storage_imgs.get_mut(v.image) {
                    *s = true;
                }
            }
        }
        for i in unit.needs.new_images.clone() {
            let t = &low.textures.images[i];
            if let TexSource::Target(ti) = t.source {
                let img = self
                    .targets
                    .get(ti as usize)
                    .and_then(|x| x.as_ref())
                    .map(|x| Arc::clone(&x.image));
                self.tex_images.push(img);
                continue;
            }
            if let TexSource::Heap(slot) = t.source {
                // The heap's image (created above), a persistent plan resource.
                let hi = low.heap.as_ref().and_then(|h| h.shared.get(slot as usize).copied());
                let img = hi.and_then(|hi| self.heap.images.get(hi).cloned().flatten());
                let Some(im) = img else {
                    return Err(DeviceError::Other(format!(
                        "texture {i} ({:#x}): shared heap texture {slot} has no device image",
                        t.address
                    )));
                };
                self.res.set_image(
                    super::lower::HEAP_SHARED_ID0 + slot,
                    ImageEntry {
                        raw: im.raw(),
                        format: t.format,
                        extent: vk::Extent3D {
                            width: t.extent[0],
                            height: t.extent[1],
                            depth: t.extent[2],
                        },
                        mips: t.levels as u8,
                        layers: t.layers as u16,
                        samples: vk::SampleCountFlags::TYPE_1,
                        aspects: t.aspect,
                        views: Vec::new(),
                    },
                );
                self.tex_images.push(Some(im));
                continue;
            }
            let host = self.tex_vram_budget > 0 && self.tex_vram_bytes + t.bytes() > self.tex_vram_budget;
            let im = Arc::new(texture_image_in(self.ctx, t, storage_imgs.get(i).copied().unwrap_or(false), host).map_err(|e| {
                DeviceError::Other(format!("texture {i} ({:#x} {:?}): {e}", t.address, t.format))
            })?);
            if host {
                self.tex_host_bytes += im.memory_bytes();
            } else {
                self.tex_vram_bytes += im.memory_bytes();
            }
            self.res.set_image(
                TEX_IMG0 + i as u32,
                ImageEntry {
                    raw: im.raw(),
                    format: t.format,
                    extent: vk::Extent3D {
                        width: t.extent[0],
                        height: t.extent[1],
                        depth: t.extent[2],
                    },
                    mips: t.levels as u8,
                    layers: t.layers as u16,
                    samples: vk::SampleCountFlags::TYPE_1,
                    aspects: t.aspect,
                    views: Vec::new(),
                },
            );
            self.tex_images.push(Some(im));
        }
        for vi in unit.needs.new_views.clone() {
            let v = &low.textures.views[vi];
            let t = &low.textures.images[v.image];
            let Some(Some(img)) = self.tex_images.get(v.image) else {
                return Err(DeviceError::Other(format!(
                    "view {vi}: image {} missing",
                    v.image
                )));
            };
            let view = texture_view(self.ctx, img, t, v).map_err(|e| {
                DeviceError::Other(format!(
                    "view {vi} of texture {} ({:#x} {:?} {}x{}x{} levels {} layers {} aspect {} source {:?}): {:?}: {e}",
                    v.image, t.address, t.format, t.extent[0], t.extent[1], t.extent[2], t.levels, t.layers, t.aspect, t.source, v
                ))
            })?;
            let res_id = match t.source {
                TexSource::Target(ti) => low.targets.get(ti as usize).map_or(0, |x| x.id),
                TexSource::Heap(slot) => super::lower::HEAP_SHARED_ID0 + slot,
                _ => TEX_IMG0 + v.image as u32,
            };
            self.res.set_view(
                vi as u32,
                ViewEntry {
                    raw: view.raw(),
                    image: res_id,
                },
            );
            self.tex_views.push(view);
        }
        for si in unit.needs.new_samplers.clone() {
            let ci = &low.textures.samplers[si];
            let d = psvi_vk::SamplerDesc {
                mag_filter: ci.mag_filter,
                min_filter: ci.min_filter,
                mipmap_mode: ci.mipmap_mode,
                address_u: ci.address_mode_u,
                address_v: ci.address_mode_v,
                address_w: ci.address_mode_w,
                mip_lod_bias: ci.mip_lod_bias,
                max_anisotropy: (ci.anisotropy_enable != 0).then_some(ci.max_anisotropy),
                compare: (ci.compare_enable != 0).then_some(ci.compare_op),
                min_lod: ci.min_lod,
                max_lod: ci.max_lod,
                border_color: ci.border_color,
                unnormalized_coordinates: ci.unnormalized_coordinates != 0,
                reduction: low
                    .textures
                    .sampler_reduction
                    .get(si)
                    .copied()
                    .flatten()
                    .map(|r| vk::SamplerReductionMode::from_raw(i32::from(r))),
            };
            let (d, fb) = d.adapt(&self.ctx.caps().enabled, &self.ctx.caps().limits);
            if fb.reduction_dropped {
                note_to(
                    &self.log,
                    &format!("sampler {si}: min/max reduction dropped (device lacks samplerFilterMinmax)"),
                );
            }
            let s = psvi_vk::Sampler::new(self.ctx, "sampler", &d)?;
            self.res.set_sampler(si as u32, s.raw());
            self.samplers.push(s);
        }
        part(&mut rep, 4, tp);
        // ---- texture cache: new images (uploaded outside the plan, read-only layouts) ----
        let tp = Instant::now();
        self.sync_log();
        part(&mut rep, 7, tp);
        let tp = Instant::now();
        {
            let none = NoMem;
            let m: &dyn psvi_record::bind::GuestRead = mem.unwrap_or(&none);
            let log = &self.log;
            let note = |l: &str| note_to(log, l);
            let (mut im, mut vm) = (low.cache_images_made, low.cache_views_made);
            let first = self
                .cache
                .sync_table(self.ctx, &mut low.cache, &mut im, &mut vm, m, &|_| None, &note)
                .map_err(DeviceError::Other)?;
            low.cache_images_made = im;
            low.cache_views_made = vm;
            for vi in first..vm {
                if let Some(Some(v)) = self.cache.views.get(vi) {
                    self.res.set_view(
                        super::lower::CACHE_VIEW0 + vi as u32,
                        psvi_record::resources::ViewEntry {
                            raw: v.raw(),
                            image: 0,
                        },
                    );
                }
            }
        }
        part(&mut rep, 5, tp);
        if self.heap_host.is_some() {
            let tp = Instant::now();
            self.sync_log();
            part(&mut rep, 7, tp);
        }
        if let Some(host) = self.heap_host.as_mut() {
            let tp = Instant::now();
            let heap = &self.heap;
            let cpu = low.heap.as_ref();
            let views = |k: &super::heap::HeapKey| cpu.and_then(|c| heap.element(c, k));
            let log = &self.log;
            let note = |l: &str| note_to(log, l);
            host.before_unit(self.ctx, &views, &note)
                .map_err(DeviceError::Other)?;
            part(&mut rep, 6, tp);
        }
        // ---- readbacks ----
        let mut readbacks: Vec<(u32, u8, u32, Buffer)> = Vec::new();
        for &(rid, ti, a, layer, size) in &unit.needs.readbacks {
            if let Some((_, pb)) = present_slot.as_ref().filter(|(pt, pb)| {
                *pt == ti && a == aspect::COLOR && pb.size() >= size && rep.present_slot_target.is_none()
            }) {
                // GPU present: the presenter reads the slot after this unit, on this queue.
                self.res.set_buffer(
                    rid,
                    BufferEntry {
                        raw: pb.raw(),
                        size,
                        host_readable: false,
                        guarded: false,
                    },
                );
                rep.present_slot_target = Some(ti);
                continue;
            }
            let rb = self.readback_buffer(size)?;
            self.res.set_buffer(
                rid,
                BufferEntry {
                    raw: rb.raw(),
                    size,
                    host_readable: false,
                    guarded: false,
                },
            );
            readbacks.push((ti, a, layer, rb));
        }
        if self.cfg.vram_stop > 0 {
            let used = self.ctx.memory_budget().device_local_usage();
            if used > self.cfg.vram_stop {
                return Err(DeviceError::Other(format!(
                    "VRAM {} MiB over the {} MiB limit after the setup of {label} (heap textures {} MiB device-local, texture cache {} MiB, frame textures {} MiB): not submitted",
                    used >> 20,
                    self.cfg.vram_stop >> 20,
                    self.heap.vram_bytes >> 20,
                    self.cache.vram_bytes >> 20,
                    self.tex_vram_bytes >> 20
                )));
            }
        }
        rep.setup_ns = t0.elapsed().as_nanos() as u64;
        let i1 = instr(&self.meter);
        rep.setup_instr = i1 - i0;
        // ---- plan, record, submit ----
        unit.ri
            .validate(unit.pi.ops.len())
            .map_err(DeviceError::Record)?;
        let tp = Instant::now();
        self.planner
            .plan(&unit.pi, &mut self.plan)
            .map_err(|e| DeviceError::Plan(e.to_string()))?;
        rep.plan_ns = tp.elapsed().as_nanos() as u64;
        let i2 = instr(&self.meter);
        rep.plan_instr = i2 - i1;
        rep.passes = self.plan.stats.passes;
        rep.nodes = self.plan.nodes.len() as u32;
        rep.barrier_commands = self.plan.stats.barrier_cmds;
        rep.plan_stats = self.plan.stats.clone();
        let src = UnitSource {
            host: pipelines,
            guard: self.guard.as_ref().map(IndirectGuard::bound),
        };
        self.note(&format!(
            "{label}: {} plan ops, {} rendered ops (tags {:?}..{:?})",
            unit.pi.ops.len(),
            unit.ops,
            unit.needs.tags.first(),
            unit.needs.tags.last()
        ));
        if let Some(n) = &guard_note {
            self.note(&format!("  {n}"));
        }
        if self.cfg.presubmit_ops {
            for chunk in unit.needs.op_info.chunks(12) {
                let l: Vec<String> = chunk.iter().map(ToString::to_string).collect();
                self.note(&format!("  ops {}", l.join(" ")));
            }
        }
        self.sync_log();
        let tr = Instant::now();
        let crumb0 = self.stage.breadcrumbs().map_or(0, psvi_vk::Breadcrumbs::issued);
        // Per-node GPU stamps: a pool per unit, read once the unit's last value completed.
        let timing_pool = match self.gpu_time.as_mut() {
            Some(t) => Some(t.pool(self.ctx, &self.plan)?),
            None => None,
        };
        let fr = self.stage.run(
            &FrameIn {
                plan_input: &unit.pi,
                plan: &self.plan,
                input: &unit.ri,
                resources: &self.res,
                source: &src,
                host: None,
                labels: None,
            },
            timing_pool.as_ref(),
        )?;
        if let (Some(t), Some(pool)) = (self.gpu_time.as_mut(), timing_pool) {
            match fr.batch_values.last() {
                Some(&v) => t.submitted(
                    v,
                    pool,
                    RecordStage::timing_nodes(&unit.ri, &unit.pi, &self.plan),
                ),
                None => t.discard(pool),
            }
        }
        rep.record_ns = tr.elapsed().as_nanos() as u64;
        rep.record_instr = instr(&self.meter) - i2;
        // What a hang report names of this unit (breadcrumb nodes -> ops, guard slots -> tags).
        self.last_unit = Some(LastUnit {
            label: label.to_string(),
            // The unit's own last timeline value (`rep.batch_values` is filled only below).
            value: fr.batch_values.last().copied().unwrap_or(0),
            crumbs: (crumb0, self.stage.breadcrumbs().map_or(0, psvi_vk::Breadcrumbs::issued)),
            nodes: self.plan.nodes.iter().map(|n| (n.ops_start, n.ops_end)).collect(),
            ops: unit.needs.op_info.clone(),
            guard_tags,
        });
        rep.record_worker_ns = fr.worker_ns;
        rep.batch_values = fr.batch_values.clone();
        rep.draws = u64::from(fr.ops.draws);
        rep.dispatches = u64::from(fr.ops.dispatches);
        rep.cmd_buffers = fr.jobs;
        rep.rejected = fr.ops.rejected_total();
        if rep.rejected > 0 {
            // Which recorder checks dropped ops (a dropped guard dispatch leaves its indirect
            // records zero: silent no-ops downstream).
            let by: Vec<String> = fr
                .ops
                .rejected
                .iter()
                .enumerate()
                .filter(|(_, n)| **n > 0)
                .map(|(i, n)| format!("{}={n}", psvi_record::check::Reject::NAMES.get(i).copied().unwrap_or("?")))
                .collect();
            self.note(&format!("  recorder rejected {} ops in {label}: {}", rep.rejected, by.join(" ")));
        }
        if let Some(host) = self.heap_host.as_mut() {
            host.after_unit(self.ctx, rep.last_value());
        }
        if let Some(v) = rep.last_value() {
            self.half_value[(low.arena.frame_half() & 1) as usize] = v;
            // Any unit may bind the table (the resource stays set): the newest counts.
            if let Some(pt) = self.page_table.as_mut() {
                pt.last_use = v;
            }
        }
        drop(keep);
        if let (Some((b, n)), Some(v)) = (guard_buf, rep.last_value()) {
            self.last_guard = Some((b, n, v, label.to_string()));
        }
        if let (Some(buf), Some(value)) = (report_buf, rep.last_value()) {
            self.loop_reports.push_back(LoopReport {
                buf,
                value,
                label: label.to_string(),
                ops: unit.needs.tags.len(),
                loop_tags: unit.needs.loop_tags.clone(),
            });
        }
        if !readbacks.is_empty()
            && let Some(v) = rep.last_value()
        {
            let tw = Instant::now();
            self.ctx.queue().wait(v, Some(Duration::from_secs(20)))?;
            for (ti, a, layer, rb) in readbacks {
                let n = rb.size();
                rep.readbacks.push((ti, a, layer, rb.read(0, n)?));
                // The unit completed: the buffer is free for a later unit's readback.
                self.readback_spare.push(rb);
            }
            let extra = self.readback_spare.len().saturating_sub(READBACK_SPARE);
            self.readback_spare.drain(..extra);
            rep.readback_ns = tw.elapsed().as_nanos() as u64;
        }
        drop(present_slot);
        Ok(rep)
    }

    fn update_page_table(&mut self, low: &Lowering, arena_address: u64) -> Result<(), DeviceError> {
        let page = 1u64 << PT.page_bits;
        let arena_size = self.arena.as_ref().map_or(0, |a| a.cap);
        let copies = low.arena.guest_copies();
        // A stale table (the arena's generation changed: extents retired, merged or rolled
        // back) gets its entries again from every guest copy; they replace the old ones in its
        // buffer once the GPU is done with it ([`Self::rebuild_page_table_in_place`]).
        let stale = std::mem::take(&mut self.pt_stale) && self.page_table.is_some();
        let seen = if stale { 0 } else { self.page_table.as_ref().map_or(0, |p| p.copies_seen) };
        // The table's entries are updated in place (they were cloned in every unit: a map of
        // every arena page, hundreds of thousands in a world frame); a failure below puts them
        // back.
        let old_entries = self
            .page_table
            .as_mut()
            .map(|p| std::mem::take(&mut p.entries))
            .unwrap_or_default();
        let (mut entries, old_entries) = if stale {
            (std::collections::BTreeMap::new(), Some(old_entries))
        } else {
            (old_entries, None)
        };
        let mut fresh = Vec::new();
        // Extents are granule aligned (whole page-table pages). Every guest address showing a
        // page (aliases of a canonical page) maps to its one place; a canonical page's entry
        // wins over an alias-split extent's.
        let aliases = low.arena.aliases().cloned();
        let mut al: Vec<u64> = Vec::new();
        for &(a, n, o) in &copies[seen.min(copies.len())..] {
            let mut x = a & !(page - 1);
            while x < a.saturating_add(n) {
                let Some(rel) = (o + x).checked_sub(a) else {
                    x += page;
                    continue;
                };
                if rel + page <= arena_size {
                    let canonical = match &aliases {
                        Some(m) if m.may_alias(x, page) => {
                            m.aliases(x, &mut al);
                            m.canonical_addr(x) == x
                        }
                        _ => {
                            al.clear();
                            al.push(x);
                            true
                        }
                    };
                    for &v in &al {
                        let Some(p) = PT.page_index(v) else {
                            continue;
                        };
                        if canonical || !entries.contains_key(&p) {
                            entries.insert(p, arena_address + rel);
                            fresh.push(p);
                        }
                    }
                }
                x += page;
            }
        }
        let cap_pages = self.cfg.page_table_max / 8;
        let max = entries
            .range(..cap_pages)
            .next_back()
            .map_or(0, |(p, _)| *p);
        let need_bytes = ((max + 1) * 8).next_multiple_of(64 << 10);
        if let Some(old) = old_entries {
            let fits = self.page_table.as_ref().is_some_and(|p| p.table_bytes >= need_bytes);
            if fits {
                let r = self.rebuild_page_table_in_place(&old, &entries, cap_pages);
                if let Some(pt) = self.page_table.as_mut() {
                    pt.entries = entries;
                    pt.copies_seen = copies.len();
                }
                if r.is_err() {
                    // The buffer may hold a mix: a new table is made next time.
                    self.page_table = None;
                }
                return r;
            }
            // Too small: a new table and fault bitmap, as for no table.
            self.page_table = None;
        }
        let grow = self
            .page_table
            .as_ref()
            .is_none_or(|p| p.table_bytes < need_bytes);
        // A grown table is made zeroed and filled on the CPU (hundreds of MiB in a world
        // frame, ~100 ms each): it grows by at least a quarter of its size, so that happens a
        // few times instead of at every new highest page (64 KiB steps). Pages above the
        // highest mapped one read zero (unmapped) either way.
        let want_bytes = match &self.page_table {
            Some(p) => need_bytes
                .max((p.table_bytes + p.table_bytes / 4).next_multiple_of(64 << 10))
                .min(self.cfg.page_table_max.next_multiple_of(64 << 10))
                .max(need_bytes),
            None => need_bytes,
        };
        if grow {
            let tg = Instant::now();
            let old_mib = self.page_table.as_ref().map_or(0, |p| p.table_bytes >> 20);
            let n_entries = entries.len();
            let note = move |me: &Self| {
                me.note(&format!(
                    "page table grown {old_mib} -> {} MiB ({n_entries} entries) in {:.1} ms",
                    want_bytes >> 20,
                    tg.elapsed().as_secs_f64() * 1e3
                ));
            };
            let made = self.new_page_table(&entries, want_bytes, cap_pages);
            let (table, fresh_faults) = match made {
                Ok(t) => t,
                Err(e) => {
                    if let Some(pt) = self.page_table.as_mut() {
                        pt.entries = entries;
                    }
                    return Err(e);
                }
            };
            let (faults, fault_bytes) = match (self.page_table.take(), fresh_faults) {
                (Some(old), _) => (old.faults, old.fault_bytes),
                (None, Some(f)) => f,
                (None, None) => {
                    return Err(DeviceError::Other("page table made without its fault bitmap".into()));
                }
            };
            self.page_table = Some(PageTable {
                table,
                faults,
                table_bytes: want_bytes,
                fault_bytes,
                entries,
                copies_seen: copies.len(),
                last_use: 0,
            });
            note(self);
        } else if let Some(pt) = self.page_table.as_mut() {
            for p in fresh.into_iter().filter(|p| *p < cap_pages) {
                if let Err(e) = pt.table.write(p * 8, &entries[&p].to_le_bytes()) {
                    pt.entries = entries;
                    return Err(e.into());
                }
            }
            pt.entries = entries;
            pt.copies_seen = copies.len();
        }
        Ok(())
    }

    /// Rebuilds the table in its own buffer: what a new table holding `new` (below
    /// `cap_pages`) and a new zeroed fault bitmap would hold, written as the difference to
    /// `old` (the entries the buffer holds) after the last unit that bound it completed. A
    /// generation change used to make a new table, zeroed and filled on the CPU: about 500 MiB
    /// and 100-150 ms in a world frame, after every unit that retired or merged an extent.
    fn rebuild_page_table_in_place(
        &mut self,
        old: &std::collections::BTreeMap<u64, u64>,
        new: &std::collections::BTreeMap<u64, u64>,
        cap_pages: u64,
    ) -> Result<(), DeviceError> {
        let Some(pt) = self.page_table.as_mut() else {
            return Ok(());
        };
        if pt.last_use > 0 {
            self.ctx.queue().wait(pt.last_use, Some(Duration::from_secs(20)))?;
        }
        // The fault bitmap starts empty (as a new one did); bits the GPU set in it and no scan
        // took are dropped, as they were with the old bitmap.
        let zero = vec![0u8; 1 << 20];
        let mut off = 0;
        while off < pt.fault_bytes {
            let n = (pt.fault_bytes - off).min(zero.len() as u64);
            pt.faults.write(off, &zero[..n as usize])?;
            off += n;
        }
        for &p in old.range(..cap_pages).map(|(p, _)| p) {
            if !new.contains_key(&p) {
                pt.table.write(p * 8, &0u64.to_le_bytes())?;
            }
        }
        for (&p, &v) in new.range(..cap_pages) {
            if old.get(&p) != Some(&v) {
                pt.table.write(p * 8, &v.to_le_bytes())?;
            }
        }
        Ok(())
    }

    /// A zeroed page table of `bytes` holding `entries` below `cap_pages`, and, when there is
    /// no table yet, a zeroed fault bitmap (buffer, bytes).
    #[allow(clippy::type_complexity)]
    fn new_page_table(
        &mut self,
        entries: &std::collections::BTreeMap<u64, u64>,
        bytes: u64,
        cap_pages: u64,
    ) -> Result<(Buffer, Option<(Buffer, u64)>), DeviceError> {
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST;
        let mut table = self.buffer("page-table", bytes, usage, self.arena_class())?;
        let zero = vec![0u8; 1 << 20];
        let mut off = 0;
        while off < bytes {
            let n = (bytes - off).min(zero.len() as u64);
            table.write(off, &zero[..n as usize])?;
            off += n;
        }
        for (&p, &addr) in entries.range(..cap_pages) {
            table.write(p * 8, &addr.to_le_bytes())?;
        }
        let faults = if self.page_table.is_none() {
            let fb = PT.fault_bitmap_bytes();
            let mut f = self.buffer("page-faults", fb, usage, MemoryClass::Readback)?;
            let mut off = 0;
            while off < fb {
                let n = (fb - off).min(zero.len() as u64);
                f.write(off, &zero[..n as usize])?;
                off += n;
            }
            Some((f, fb))
        } else {
            None
        };
        Ok((table, faults))
    }

    /// The open frame's device arena (`None`: no arena of `frame` yet).
    pub fn arena_access(&mut self, frame: u64) -> Option<DeviceArena<'_, 'c>> {
        // The persistent arena outlives frames (reads wait for all submitted work first).
        if self.arena_frame != frame && !self.arena_persistent {
            return None;
        }
        let ctx = self.ctx;
        self.arena.as_mut().map(|a| DeviceArena { ctx, buf: &mut a.buf })
    }

    /// Waits until the GPU reached `value`.
    pub fn wait(&self, value: u64, timeout: Duration) -> Result<u64, DeviceError> {
        Ok(self.ctx.queue().wait(value, Some(timeout))?)
    }
}

/// The unit's pipeline slots: the guard (owned here) and the host's pipelines.
struct UnitSource<'a> {
    host: &'a dyn PipelineSource,
    guard: Option<BoundPipeline>,
}

impl PipelineSource for UnitSource<'_> {
    fn resolve(&self, key: u64) -> (Slot, Option<Arc<dyn std::any::Any + Send + Sync>>) {
        if key == GUARD_KEY {
            return match self.guard {
                Some(b) => (Slot::Ready(b), None),
                None => (Slot::SafeLane, None),
            };
        }
        self.host.resolve(key)
    }
}

fn note_to(log: &Option<std::sync::Mutex<std::fs::File>>, line: &str) {
    eprintln!("[psvi-render] {line}");
    if let Some(f) = log
        && let Ok(mut f) = f.lock()
    {
        use std::io::Write;
        let _ = writeln!(f, "{line}");
        let _ = f.flush();
    }
}

/// No guest memory (deferred guest contents then read as unavailable).
struct NoMem;
impl psvi_record::bind::GuestRead for NoMem {
    fn read(&self, _: u64, _: &mut [u8]) -> bool {
        false
    }
}

/// The device image of a texture of the CPU tables.
/// In host memory when `host` (textures beyond a VRAM budget).
pub(crate) fn texture_image_in(
    ctx: &Context,
    t: &TexImage,
    storage: bool,
    host: bool,
) -> Result<Image, DeviceError> {
    let usage = vk::ImageUsageFlags::SAMPLED
        | vk::ImageUsageFlags::TRANSFER_DST
        | vk::ImageUsageFlags::TRANSFER_SRC
        | if storage {
            vk::ImageUsageFlags::STORAGE
        } else {
            vk::ImageUsageFlags::empty()
        }
        | if t.aspect != aspect::COLOR {
            vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
        } else {
            vk::ImageUsageFlags::empty()
        };
    let img_fmt = if storage { srgb_twin(t.format) } else { t.format };
    // Storage usage the image's own format may lack (E5B9G9R9 on NVIDIA) is valid with
    // EXTENDED_USAGE when a view format of its class supports it, as the reference creates
    // its images (image.cpp ImageCreateFlags); storage views name their own format.
    let mut flags = vk::ImageCreateFlags::MUTABLE_FORMAT;
    if storage {
        flags |= vk::ImageCreateFlags::EXTENDED_USAGE;
    }
    if t.cube && !t.volume {
        flags |= vk::ImageCreateFlags::CUBE_COMPATIBLE;
    }
    let mut d = ImageDesc::new_2d("texture", img_fmt, t.extent[0], t.extent[1], usage)
        .mips(t.levels)
        .layers(t.layers)
        .flags(flags);
    if t.volume {
        d = d.kind(psvi_vk::ImageKind::D3).depth(t.extent[2]);
    }
    Ok(if host { Image::new_host_memory(ctx, &d)? } else { Image::new(ctx, &d)? })
}

/// A shader view of a texture image.
pub(crate) fn texture_view(
    ctx: &Context,
    img: &Arc<Image>,
    t: &TexImage,
    v: &TexView,
) -> Result<ImageView, DeviceError> {
    let fmt = match (
        t.aspect == aspect::COLOR && format_aspects(v.format) != aspect::COLOR,
        v.format,
        v.storage,
    ) {
        (true, _, _) => t.format,
        (_, f, true) => srgb_twin(f),
        (_, f, _) => f,
    };
    Ok(ImageView::new(
        ctx,
        img,
        &ViewDesc {
            view_type: Some(v.view_type),
            format: Some(fmt),
            components: v.swizzle,
            range: Some(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::from_raw(u32::from(t.aspect)),
                base_mip_level: v.base_level,
                level_count: v.level_count,
                base_array_layer: v.base_layer,
                layer_count: v.layer_count,
            }),
            usage: Some(if v.storage {
                vk::ImageUsageFlags::STORAGE
            } else {
                vk::ImageUsageFlags::SAMPLED
            }),
        },
    )?)
}

/// [`super::lower::ArenaAccess`] over the device arena: reads wait for every submitted value.
pub struct DeviceArena<'a, 'c> {
    ctx: &'c Context,
    buf: &'a mut Buffer,
}

impl super::lower::ArenaAccess for DeviceArena<'_, '_> {
    fn read(&mut self, offset: u64, bytes: u64) -> Option<Vec<u8>> {
        let v = self.ctx.queue().timeline().last_submitted();
        self.ctx.queue().wait(v, Some(Duration::from_secs(20))).ok()?;
        self.buf.read(offset, bytes).ok()
    }
    fn fill(&mut self, offset: u64, bytes: u64, value: u8) {
        let _ = self.buf.write(offset, &vec![value; bytes as usize]);
    }

    /// One queue-ordered copy of every range into a host-cached readback buffer (after all
    /// submitted work), one wait, then CPU reads from system memory (reads from mapped VRAM run
    /// at ~0.04 GB/s on this machine).
    fn read_many(&mut self, ranges: &[(u64, u64)]) -> Option<Vec<Vec<u8>>> {
        let total: u64 = ranges.iter().map(|r| r.1.next_multiple_of(16)).sum();
        if total == 0 {
            return Some(ranges.iter().map(|_| Vec::new()).collect());
        }
        let rb = Buffer::new(
            self.ctx,
            &BufferDesc {
                name: "arena-readback",
                size: total,
                usage: vk::BufferUsageFlags::TRANSFER_DST,
                class: MemoryClass::Readback,
            },
        )
        .ok()?;
        let mut regions = Vec::with_capacity(ranges.len());
        let mut at = 0u64;
        for &(o, n) in ranges {
            if n > 0 {
                regions.push(vk::BufferCopy {
                    src_offset: o,
                    dst_offset: at,
                    size: n,
                });
            }
            at += n.next_multiple_of(16);
        }
        let mut pool = psvi_vk::CommandPool::new(self.ctx, "arena-readback").ok()?;
        let mut r = pool.begin_primary().ok()?;
        let all = psvi_vk::MemoryDependency {
            src_stage: vk::PipelineStageFlags2::ALL_COMMANDS,
            src_access: vk::AccessFlags2::MEMORY_WRITE,
            dst_stage: vk::PipelineStageFlags2::COPY,
            dst_access: vk::AccessFlags2::TRANSFER_READ,
        };
        r.barrier(&[all], &[], &[]).ok()?;
        r.copy_buffer_regions(self.buf, &rb, &regions).ok()?;
        let host = psvi_vk::MemoryDependency {
            src_stage: vk::PipelineStageFlags2::COPY,
            src_access: vk::AccessFlags2::TRANSFER_WRITE,
            dst_stage: vk::PipelineStageFlags2::HOST,
            dst_access: vk::AccessFlags2::HOST_READ,
        };
        r.barrier(&[host], &[], &[]).ok()?;
        let list = r.finish().ok()?;
        let v = self.ctx.queue().submit(psvi_vk::Batch::new().with(list)).ok()?;
        self.ctx.queue().wait(v, Some(Duration::from_secs(20))).ok()?;
        let bytes = rb.read(0, total).ok()?;
        let mut out = Vec::with_capacity(ranges.len());
        let mut at = 0usize;
        for &(_, n) in ranges {
            out.push(bytes.get(at..at + n as usize)?.to_vec());
            at += n.next_multiple_of(16) as usize;
        }
        Some(out)
    }
}
