//! Live rendering in drive mode (feature `render`, switch `PSVI_RENDER=1`): the title's released
//! command stream through the SHARED rendering path (`psvi_backend::render::Renderer`) on PSVI's
//! own device, with labels completed at the timeline value of the unit that covers them.
//!
//! Pieces (each one of the former `render::MISSING` items):
//! - shader registrations with the full record (interface v5) -> `ResolveStage::register_shader`;
//! - a live resolve slot: `ResolveStage::run` over the live guest memory (reads through the host's
//!   read callback, never a direct dereference: the walker guard serves every walker load), on
//!   `resolve_threads` worker threads, with the command-chunk pool (memory class A) as `cpu_only`
//!   and command-processor writes reported through `cp_wrote`;
//! - a pipeline source on the rendering device: psvi-compile's service over the shader store
//!   (pipelines only: the store compiler never translates; a module not in the store is refused),
//!   compiles start at lowering time, a pipeline not ready at record time skips the draw (never a
//!   stall) and the op's side-effect writes are tainted at lowering (upstream-missing);
//! - presentation from the rendering device: at a flip the display buffer (drive table v2
//!   `flip_buffer`) is looked up among the renderer's targets, read back in the same unit and
//!   presented by psvi-window on this device (and saved as PNG on schedule);
//! - completion at the unit's timeline value: [`crate::drive_run::DriveRun`] gates every
//!   segment's host ops on the value [`LiveRender`] returns from `flush`.
//!
//! Safety policy (non-negotiable): `gpu_dependent` ops are refused (`GpuDependentPolicy::Refuse`);
//! refusals taint their outputs (renderer rule); call programs are refused; indirect draws go
//! through the renderer's guard pass; any device error stops the run (fatal, pre-submit log
//! kept); VRAM above the limit stops rendering.

use crate::drive::DriveHost;
use crate::drive_run::{RenderSide, SegRender};
use crate::host::HostLog;
use crate::intake::Intake;
use crate::memory::LiveMemory;
use crate::render::RenderConfig;
use psvi_backend::render::{
    DeviceConfig, DeviceHalf, GpuDependentPolicy, LowerConfig, ModuleSource, NoSeeds, OpIn,
    PipelineDesc, PipelineRequests, RegFacts, Renderer,
};
use psvi_compile::service::{
    FirstSeenPolicy, Handle, Outcome, Priority, Service, ServiceConfig,
};
use psvi_compile::store::{BuiltPipeline, DriverCacheConfig, PipelineRequest, StoreCompiler};
use psvi_host::MemoryTimeline;
use psvi_ir::resolved::{FlipRequest, ResolvedKind, ResolvedSegment};
use psvi_ir::{Op, SegmentOutput};
use psvi_pipeline::bind_facts::{BindFacts, BufferFact, ImageFact, SamplerFact};
use psvi_record::lower::DbRegs;
use psvi_record::pipelines::{PipelineSource, Slot, bound_from_built};
use psvi_resolve::derive::ShaderMapping;
use psvi_resolve::programs::Programs;
use psvi_resolve::stage::ResolveStage;
use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicBool, AtomicU16, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// VRAM above which rendering stops (GPU rule 8).
const VRAM_LIMIT: u64 = 12 << 30;

// ---------------------------------------------------------------- guest memory adapters

/// The live guest memory as resolve and the renderer read it: always through the host's read
/// callback (never faults), as of intake event `seq` (a live host ignores it; a trace host
/// answers with the memory of that event).
struct LiveRead<'m> {
    mem: &'m LiveMemory,
    seq: u64,
}

impl LiveRead<'_> {
    fn bytes(&self, addr: u64, out: &mut [u8]) -> bool {
        self.mem.read_at(self.seq, addr, out).is_ok()
    }
}

impl psvi_shader::GuestReader for LiveRead<'_> {
    fn read(&self, address: u64, out: &mut [u32]) -> bool {
        let mut b = vec![0u8; out.len() * 4];
        if !self.bytes(address, &mut b) {
            return false;
        }
        for (o, c) in out.iter_mut().zip(b.chunks_exact(4)) {
            *o = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
        }
        true
    }
}

impl psvi_resolve::derive::GuestBytes for LiveRead<'_> {
    fn read(&self, address: u64, out: &mut [u8]) -> bool {
        self.bytes(address, out)
    }
}

impl psvi_resolve::heap::TableReader for LiveRead<'_> {
    fn read_dwords(&self, address: u64, out: &mut [u32]) -> bool {
        psvi_shader::GuestReader::read(self, address, out)
    }
    fn mapped(&self, address: u64, bytes: u64) -> bool {
        if bytes == 0 {
            return true;
        }
        let mut b = [0u8; 1];
        self.bytes(address, &mut b) && self.bytes(address.saturating_add(bytes - 1), &mut b)
    }
}

impl psvi_record::bind::GuestRead for LiveRead<'_> {
    fn read(&self, addr: u64, out: &mut [u8]) -> bool {
        self.bytes(addr, out)
    }
}

// ---------------------------------------------------------------- module facts from the store

/// Binding facts of stored modules (the translator's module views).
struct StoreFacts<'s> {
    store: &'s psvi_shader::Store,
    cache: RefCell<HashMap<u64, Option<Arc<BindFacts>>>>,
}

fn facts_of(id: u64, m: &psvi_shader::Module) -> Option<BindFacts> {
    let i = m.info().ok()?;
    Some(BindFacts {
        module_id: id,
        shader_hash: i.shader_hash,
        stage: i.stage,
        user_data_base: i.user_data_base,
        info_flags: i.info_flags,
        has_address_writes: i.has_address_writes != 0,
        mesh_task: i.mesh_task != 0,
        vertex_offset_sgpr: i.vertex_offset_sgpr,
        instance_offset_sgpr: i.instance_offset_sgpr,
        descriptor_counts: i.descriptor_counts.to_vec(),
        descriptor_mask: i.descriptor_mask,
        push_data_start_dword: i.push_data_start_dword,
        memory_offset_dword: i.memory_offset_dword,
        shader_data_dwords: i.shader_data_dwords,
        buffers: m
            .buffers()
            .iter()
            .map(|b| BufferFact {
                descriptor_index: b.descriptor_index,
                flags: b.flags,
                max_byte_extent: b.max_byte_extent,
                packed_stride: b.packed_stride,
                indirect_root: b.indirect_root,
            })
            .collect(),
        images: m
            .images()
            .iter()
            .map(|x| ImageFact {
                descriptor_index: x.descriptor_index,
                binding_kind: x.binding_kind,
                resource_class: x.resource_class,
                numeric_class: x.numeric_class,
                dimension: x.dimension,
                mip_mode: x.mip_mode,
                mip_count: x.mip_count,
                flags: x.flags,
            })
            .collect(),
        samplers: m
            .samplers()
            .iter()
            .map(|s| SamplerFact {
                snapshot_index: s.snapshot_index,
                flags: s.flags,
            })
            .collect(),
        user_data_registers: m.user_data_registers().to_vec(),
        rect: m
            .rect_parameters()
            .iter()
            .map(|r| (r.input_location, r.output_location, r.flat != 0))
            .collect(),
        // Facts added to BindFacts later (e.g. the dispatch thread-extent dword) keep their
        // defaults until this adapter fills them.
        ..Default::default()
    })
}

impl ModuleSource for StoreFacts<'_> {
    fn facts(&self, id: u64) -> Option<Arc<BindFacts>> {
        if let Some(f) = self.cache.borrow().get(&id) {
            return f.clone();
        }
        let f = self
            .store
            .find_module(id)
            .ok()
            .and_then(|i| self.store.load_module(i).ok())
            .and_then(|m| facts_of(id, &m))
            .map(Arc::new);
        self.cache.borrow_mut().insert(id, f.clone());
        f
    }
}

// ---------------------------------------------------------------- pipelines

/// Pipeline counters.
#[derive(Clone, Debug, Default, serde::Serialize)]
pub struct PipeStats {
    /// Distinct pipelines requested (compiles started).
    pub requested: u64,
    /// Lowered ops whose pipeline was not ready yet (their writes are tainted).
    pub not_ready_at_lower: u64,
    /// Record-time decisions: ready / skipped (not ready) / safe lane (cannot be built).
    pub ready: u64,
    pub skipped: u64,
    pub safe_lane: u64,
    /// Compiles that ended without a pipeline.
    pub failed: u64,
}

/// The pipeline source on the rendering device: descriptions interned to keys, every new one
/// compiled at once by the service's workers (from the store only: requests carry no translate
/// inputs); at record time a pipeline that is not ready is skipped, never waited for.
struct LivePipes<'s> {
    service: &'s Service<StoreCompiler>,
    state: Mutex<PipeState>,
    /// Set by `request` during one op's lowering when a pipeline was not ready.
    unready: AtomicBool,
    ready: AtomicU64,
    skipped: AtomicU64,
    safe_lane: AtomicU64,
}

#[derive(Default)]
struct PipeState {
    keys: HashMap<PipelineRequest, u64>,
    handles: Vec<Handle<BuiltPipeline>>,
    not_ready_at_lower: u64,
    failed_seen: std::collections::HashSet<u64>,
}

fn request_of(d: &PipelineDesc) -> PipelineRequest {
    match d {
        PipelineDesc::Graphics { key, rect } => {
            let rect = if key.is_rect_list() {
                rect.iter()
                    .map(|&(i, o, f)| psvi_pipeline::rect_list::RectListParameter {
                        input_location: i,
                        output_location: o,
                        flat: f,
                    })
                    .collect()
            } else {
                Vec::new()
            };
            PipelineRequest::Graphics {
                key: Box::new(**key),
                rect,
                translate: Vec::new(),
            }
        }
        PipelineDesc::Compute { module_id } => PipelineRequest::Compute {
            module_id: *module_id,
            translate: None,
        },
    }
}

impl<'s> LivePipes<'s> {
    fn new(service: &'s Service<StoreCompiler>) -> Self {
        Self {
            service,
            state: Mutex::new(PipeState::default()),
            unready: AtomicBool::new(false),
            ready: AtomicU64::new(0),
            skipped: AtomicU64::new(0),
            safe_lane: AtomicU64::new(0),
        }
    }

    fn begin_op(&self) {
        self.unready.store(false, Relaxed);
    }

    fn op_unready(&self) -> bool {
        self.unready.load(Relaxed)
    }

    fn stats(&self) -> PipeStats {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let mut failed = 0;
        for (i, h) in st.handles.iter().enumerate() {
            if let Some(Outcome::SafeLane(_)) = h.try_get() {
                failed += 1;
                let _ = i;
            }
        }
        st.failed_seen.clear();
        PipeStats {
            requested: st.handles.len() as u64,
            not_ready_at_lower: st.not_ready_at_lower,
            ready: self.ready.load(Relaxed),
            skipped: self.skipped.load(Relaxed),
            safe_lane: self.safe_lane.load(Relaxed),
            failed,
        }
    }

    /// Pending (not finished) compiles.
    fn pending(&self) -> usize {
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.handles.iter().filter(|h| !h.is_ready()).count()
    }
}

impl PipelineRequests for LivePipes<'_> {
    fn request(&self, d: &PipelineDesc) -> u64 {
        let req = request_of(d);
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let key = match st.keys.get(&req) {
            Some(&k) => k,
            None => {
                let h = self.service.request(req.clone(), Priority::NeededNow);
                let k = st.handles.len() as u64;
                st.handles.push(h);
                st.keys.insert(req, k);
                k
            }
        };
        let ready = st
            .handles
            .get(key as usize)
            .is_some_and(|h| matches!(h.try_get(), Some(Outcome::Ready(_))));
        if !ready {
            self.unready.store(true, Relaxed);
            st.not_ready_at_lower += 1;
        }
        key
    }
}

impl PipelineSource for LivePipes<'_> {
    fn resolve(&self, key: u64) -> (Slot, Option<Arc<dyn std::any::Any + Send + Sync>>) {
        let h = {
            let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            st.handles.get(key as usize).cloned()
        };
        match h.and_then(|h| h.try_get()) {
            Some(Outcome::Ready(b)) => {
                self.ready.fetch_add(1, Relaxed);
                (Slot::Ready(bound_from_built(&*b)), Some(b))
            }
            Some(Outcome::SafeLane(_)) => {
                self.safe_lane.fetch_add(1, Relaxed);
                (Slot::SafeLane, None)
            }
            None => {
                // ARCHITECTURE §8: a draw whose pipeline is not ready never stalls the frame.
                self.skipped.fetch_add(1, Relaxed);
                (Slot::Skip, None)
            }
        }
    }
}

// ---------------------------------------------------------------- presentation helpers

/// The renderer's colour target holding the display buffer, if it rendered one.
fn flip_target(
    r: &Renderer<'_>,
    fb: &crate::drive::FlipBuffer,
) -> Option<(u32, ash::vk::Format, bool)> {
    r.lower
        .targets
        .iter()
        .enumerate()
        .filter(|(_, t)| {
            t.alive
                && t.address == fb.address
                && t.width == fb.width
                && t.height == fb.height
                && t.aspects == psvi_record::aspect::COLOR
        })
        .max_by_key(|(_, t)| t.last_frame)
        .map(|(i, t)| (i as u32, t.format, t.defined))
}

/// Read-back bytes of a colour target as tightly packed RGBA8 for display. Float formats are
/// taken as linear and encoded to sRGB; 8- and 10-bit unorm as stored.
pub fn to_rgba8(format: ash::vk::Format, w: u32, h: u32, bytes: &[u8]) -> Option<Vec<u8>> {
    use ash::vk::Format as F;
    let n = w as usize * h as usize;
    let unorm8 = |c: f32| (c.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
    match format {
        F::B10G11R11_UFLOAT_PACK32 => {
            let px = bytes.get(..n * 4)?;
            let f11 = |v: u32, mbits: u32| -> f32 {
                let e = (v >> mbits) & 0x1f;
                let m = (v & ((1 << mbits) - 1)) as f32 / (1u32 << mbits) as f32;
                match e {
                    0 => m * 2f32.powi(-14),
                    31 => 65504.0,
                    e => (1.0 + m) * 2f32.powi(e as i32 - 15),
                }
            };
            let mut out = Vec::with_capacity(n * 4);
            for c in px.chunks_exact(4) {
                let v = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                let rgb = psvi_present::oracle::linear_to_srgb([
                    f11(v & 0x7ff, 6),
                    f11((v >> 11) & 0x7ff, 6),
                    f11((v >> 22) & 0x3ff, 5),
                ]);
                out.extend_from_slice(&[unorm8(rgb[0]), unorm8(rgb[1]), unorm8(rgb[2]), 255]);
            }
            Some(out)
        }
        f => {
            let bpp = psvi_present::oracle::bytes_per_pixel(f)?;
            let img = psvi_present::oracle::CpuImage::new(f, w, h, bytes.get(..n * bpp)?.to_vec())
                .ok()?;
            let float = f == F::R16G16B16A16_SFLOAT;
            let mut out = Vec::with_capacity(n * 4);
            for p in img.decode() {
                let rgb = if float {
                    psvi_present::oracle::linear_to_srgb([p[0], p[1], p[2]])
                } else {
                    [p[0], p[1], p[2]]
                };
                out.extend_from_slice(&[unorm8(rgb[0]), unorm8(rgb[1]), unorm8(rgb[2]), 255]);
            }
            Some(out)
        }
    }
}

/// Writes an RGBA8 PNG.
pub fn write_png(path: &std::path::Path, w: u32, h: u32, rgba: &[u8]) -> Result<(), String> {
    let f = std::fs::File::create(path).map_err(|e| e.to_string())?;
    let mut enc = png::Encoder::new(std::io::BufWriter::new(f), w, h);
    enc.set_color(png::ColorType::Rgba);
    enc.set_depth(png::BitDepth::Eight);
    let mut wr = enc.write_header().map_err(|e| e.to_string())?;
    wr.write_image_data(rgba).map_err(|e| e.to_string())
}

// ---------------------------------------------------------------- the live renderer

/// Counters of the live path (cumulative).
#[derive(Clone, Debug, Default, serde::Serialize)]
pub struct LiveStats {
    pub segments: u64,
    pub shaders_registered: u64,
    /// Registrations without a v5 record (no user-data header: resolve may fail for them).
    pub shaders_without_record: u64,
    /// Draws/dispatches released (in resolved segments) / resolved ops flagged gpu_dependent.
    pub ops_released: u64,
    pub ops_gpu_dependent: u64,
    /// Ops lowered into a unit (before record-time pipeline skips).
    pub ops_lowered: u64,
    /// Lowered ops whose pipeline was not compiled yet (outputs tainted).
    pub ops_pipeline_not_ready: u64,
    pub ops_call_program: u64,
    pub units: u64,
    pub flips: u64,
    pub flips_unknown_buffer: u64,
    pub flips_not_rendered: u64,
    pub flips_read_back: u64,
    pub images_presented: u64,
    pub screenshots: u64,
    pub resolve_ns: u64,
    pub lower_ns: u64,
    pub flush_ns: u64,
    pub vram_max_mib: u64,
    pub cp_writes: u64,
    /// Resolve derivation failures by kind, with the first examples.
    pub derive_no_mapping: u64,
    pub derive_unreadable_code: u64,
    pub derive_unsupported: u64,
    pub derive_examples: Vec<String>,
    /// Memory-identity maps installed.
    pub alias_maps: u64,
}

/// Stop-gap census (Linux): this process's mappings of the guest's direct memory
/// (`memfd:KytyDirectMemory`, file offset = direct-memory offset) at guest addresses (below
/// 1 TiB; the emulator's backing alias of the whole memfd lives elsewhere).
pub fn proc_maps_direct() -> Vec<psvi_ir::alias::PhysMapping> {
    let Ok(t) = std::fs::read_to_string("/proc/self/maps") else {
        return Vec::new();
    };
    parse_maps_direct(&t)
}

fn parse_maps_direct(t: &str) -> Vec<psvi_ir::alias::PhysMapping> {
    t.lines()
        .filter(|l| l.contains("memfd:KytyDirectMemory"))
        .filter_map(|l| {
            let mut f = l.split_whitespace();
            let (a, b) = f.next()?.split_once('-')?;
            let _perm = f.next()?;
            let off = u64::from_str_radix(f.next()?, 16).ok()?;
            let va = u64::from_str_radix(a, 16).ok()?;
            let end = u64::from_str_radix(b, 16).ok()?;
            (va < 1 << 40 && end > va).then_some(psvi_ir::alias::PhysMapping {
                va,
                len: end - va,
                phys: off,
            })
        })
        .collect()
}

struct PendingFlip {
    target: u32,
    format: ash::vk::Format,
    width: u32,
    height: u32,
    flip_no: u64,
    shot: bool,
}

/// The live renderer (one per drive-mode run, on the scan thread).
pub struct LiveRender<'s> {
    ctx: &'s psvi_vk::Context,
    host: Arc<DriveHost>,
    intake: Arc<Intake>,
    mem: Arc<LiveMemory>,
    log: HostLog,
    cfg: RenderConfig,
    resolve: ResolveStage<'s>,
    renderer: Renderer<'s>,
    facts: StoreFacts<'s>,
    pipes: &'s LivePipes<'s>,
    resolved: ResolvedSegment,
    op_index: u32,
    tag: u64,
    frame: Option<u32>,
    pending_flip: Option<PendingFlip>,
    last_value: u64,
    frames_seen: u64,
    /// (census generation used, hash of the mapping set installed).
    alias_source: (u64, u64),
    pool_set: bool,
    next_shot: Instant,
    stopped: Option<String>,
    pub stats: LiveStats,
    last: (LiveStats, BTreeMap<&'static str, u64>, psvi_backend::render::RenderStats, PipeStats),
    /// Seq of the event the walker guard reads memory for (live hosts ignore it).
    guard_seq: Arc<AtomicU64>,
}

impl<'s> LiveRender<'s> {
    #[allow(clippy::too_many_arguments)]
    fn new(
        ctx: &'s psvi_vk::Context,
        programs: &'s Programs,
        pipes: &'s LivePipes<'s>,
        cfg: RenderConfig,
        host: Arc<DriveHost>,
        intake: Arc<Intake>,
        mem: Arc<LiveMemory>,
        log: HostLog,
        guard_seq: Arc<AtomicU64>,
    ) -> Result<Self, String> {
        let mut resolve = ResolveStage::new(programs, psvi_resolve::derive::HostConfig::default())
            .map_err(|e| format!("resolve stage: {e}"))?;
        resolve.threads = cfg.resolve_threads.max(1);
        resolve.direct_reads = false;
        let device = DeviceHalf::new(
            ctx,
            DeviceConfig {
                arena_bytes: cfg.arena_mib << 20,
                presubmit_log: Some(cfg.out.join("presubmit.log")),
                record: psvi_record::RecordConfig {
                    threads: cfg.record_threads.max(1),
                    split_draws: 256,
                    breadcrumbs: true,
                    timing: false,
                    submit: true,
                },
                ..Default::default()
            },
        )
        .map_err(|e| format!("device half: {e}"))?;
        let renderer = Renderer::new(
            LowerConfig {
                gpu_dependent: GpuDependentPolicy::Refuse,
                heap: false,
                target_max_age: 8,
                ..Default::default()
            },
            Some(device),
        );
        Ok(Self {
            ctx,
            host,
            intake,
            mem,
            log,
            resolve,
            renderer,
            facts: StoreFacts {
                store: programs.store(),
                cache: RefCell::new(HashMap::new()),
            },
            pipes,
            resolved: ResolvedSegment::default(),
            op_index: 0,
            tag: 0,
            frame: None,
            pending_flip: None,
            last_value: 0,
            frames_seen: 0,
            alias_source: (0, 0),
            pool_set: false,
            next_shot: Instant::now(),
            stopped: None,
            stats: LiveStats::default(),
            last: Default::default(),
            guard_seq,
            cfg,
        })
    }

    fn seq(&self) -> u64 {
        self.intake.last_seq.load(Relaxed)
    }

    /// The command-chunk pool (memory class A: the GPU only reads released chunks) clips the
    /// GPU-write ranges resolve keeps, once the title created it.
    fn set_pool(&mut self) {
        if self.pool_set {
            return;
        }
        use psvi_title::{POOL_GLOBALS as G, guest};
        let rd = |a: u64, n: usize| {
            let mut b = [0u8; 8];
            self.mem.read_at(0, guest(a), &mut b[..n]).ok()?;
            Some(u64::from_le_bytes(b))
        };
        let pool = (|| {
            let base = rd(G.base, 8)?;
            let total = rd(G.total_u64, 8)?;
            let count = rd(G.count_u32, 4)?;
            let size = rd(G.chunk_size_u32, 4)?;
            let bytes = if total != 0 { total } else { count * size };
            (base != 0 && bytes != 0 && bytes < (1 << 32)).then_some((base, bytes))
        })();
        if let Some((base, bytes)) = pool {
            self.resolve.cpu_only = vec![(base, base + bytes)];
            self.pool_set = true;
            self.log.line(&format!(
                "PSVI-RENDER: command-chunk pool {base:#x}+{bytes:#x} is cpu_only (class A)"
            ));
        }
    }

    /// Memory identity of aliased guest memory: from the host's census (interface v5) when it
    /// sent one, else (stop-gap, Linux) from the `memfd:KytyDirectMemory` mappings of this
    /// process at frames 1, 30 and every 300. A changed mapping set installs a new map.
    fn refresh_aliases(&mut self) {
        let census = self
            .intake
            .phys_census
            .lock()
            .map(|c| (c.0, c.1.clone()))
            .unwrap_or_default();
        let maps: Vec<psvi_ir::alias::PhysMapping> = if census.0 != 0 {
            if census.0 == self.alias_source.0 {
                return;
            }
            self.alias_source.0 = census.0;
            census
                .1
                .iter()
                .map(|r| psvi_ir::alias::PhysMapping {
                    va: r.va,
                    len: r.len,
                    phys: r.phys,
                })
                .collect()
        } else {
            let f = self.frames_seen;
            if !(f == 1 || f == 30 || f % 300 == 0) {
                return;
            }
            proc_maps_direct()
        };
        let mut key = maps.clone();
        key.sort_by_key(|m| (m.va, m.len, m.phys));
        let h = xxhash_rust::xxh3::xxh3_64(format!("{key:?}").as_bytes());
        if h == self.alias_source.1 {
            return;
        }
        self.alias_source.1 = h;
        let map = psvi_ir::alias::AliasMap::from_mappings(maps.iter().copied());
        let st = map.stats();
        self.log.line(&format!(
            "PSVI-RENDER: memory identity from {}: {} direct mappings, {st:?}",
            if census.0 != 0 { "the host census" } else { "/proc/self/maps" },
            maps.len()
        ));
        self.stats.alias_maps += 1;
        self.resolve.set_aliases(Some(Arc::new(map)));
    }

    /// Stops rendering for good (the title continues; host ops complete without GPU work).
    fn stop(&mut self, why: String, fatal: bool) {
        if self.stopped.is_some() {
            return;
        }
        self.log.line(&format!("PSVI-RENDER: STOPPED: {why}"));
        if let Some(d) = self.renderer.device.as_ref() {
            d.note(&format!("STOPPED: {why}"));
        }
        if fatal {
            self.intake.set_fatal(format!("live rendering: {why}"));
        }
        self.stopped = Some(why);
    }

    fn flip(&mut self, f: &FlipRequest) -> bool {
        self.stats.flips += 1;
        let Some(fb) = self.host.flip_buffer(f.handle, f.buffer_index) else {
            self.stats.flips_unknown_buffer += 1;
            return false;
        };
        let Some((ti, format, defined)) = flip_target(&self.renderer, &fb) else {
            self.stats.flips_not_rendered += 1;
            return false;
        };
        if !defined {
            self.stats.flips_not_rendered += 1;
            return false;
        }
        let shot = self.cfg.shot_seconds() > 0.0 && Instant::now() >= self.next_shot;
        if self.host.window.get().is_none() && !shot {
            return false;
        }
        self.renderer
            .lower
            .readback(ti, psvi_record::aspect::COLOR);
        self.pending_flip = Some(PendingFlip {
            target: ti,
            format,
            width: fb.width,
            height: fb.height,
            flip_no: self.stats.flips,
            shot,
        });
        true
    }

    fn present(&mut self, pf: &PendingFlip, bytes: &[u8]) {
        let Some(rgba) = to_rgba8(pf.format, pf.width, pf.height, bytes) else {
            self.log.line(&format!(
                "PSVI-RENDER: flip {}: display target format {:?} not convertible",
                pf.flip_no, pf.format
            ));
            return;
        };
        if pf.shot {
            self.next_shot = Instant::now() + Duration::from_secs_f64(self.cfg.shot_seconds());
            self.stats.screenshots += 1;
            let t = self.intake_seconds();
            let stem = format!("psvi-own-output-flip{:06}-t{:05.1}", pf.flip_no, t);
            let png_path = self.cfg.out.join(format!("{stem}.png"));
            let json_path = self.cfg.out.join(format!("{stem}.counters.json"));
            let r = write_png(&png_path, pf.width, pf.height, &rgba);
            let counters = serde_json::json!({
                "what": "PSVI's own rendered output: the display buffer the title flipped, read back from PSVI's rendering device (not a desktop screenshot)",
                "flip": pf.flip_no,
                "format": format!("{:?}", pf.format),
                "extent": [pf.width, pf.height],
                "t_s": t,
                "live": self.json(),
            });
            let _ = std::fs::write(
                &json_path,
                serde_json::to_vec_pretty(&counters).unwrap_or_default(),
            );
            self.log.line(&format!(
                "PSVI-RENDER: screenshot {} ({}x{} {:?}){}",
                png_path.display(),
                pf.width,
                pf.height,
                pf.format,
                r.err().map_or(String::new(), |e| format!(" FAILED: {e}"))
            ));
        }
        if let Some(w) = self.host.window.get() {
            w.image(psvi_window::ImageFrame {
                width: pf.width,
                height: pf.height,
                rgba,
            });
            self.stats.images_presented += 1;
        }
    }

    fn intake_seconds(&self) -> f64 {
        self.started().elapsed().as_secs_f64()
    }

    fn started(&self) -> Instant {
        self.cfg.started
    }

    fn submit(&mut self, label: &str) {
        if self.stopped.is_some() {
            return;
        }
        if self.renderer.pending() == 0 && self.pending_flip.is_none() {
            return;
        }
        let t = Instant::now();
        let r = self.renderer.flush(&NoSeeds, self.pipes, label);
        self.stats.flush_ns += t.elapsed().as_nanos() as u64;
        self.stats.units += 1;
        match r {
            Ok(Some(rep)) => {
                if let Some(v) = rep.last_value() {
                    self.last_value = self.last_value.max(v);
                }
                if let Some(pf) = self.pending_flip.take() {
                    if let Some((_, _, b)) = rep
                        .readbacks
                        .iter()
                        .find(|(ti, a, _)| *ti == pf.target && *a == psvi_record::aspect::COLOR)
                    {
                        self.stats.flips_read_back += 1;
                        let b = b.clone();
                        self.present(&pf, &b);
                    }
                }
            }
            Ok(None) => {
                self.pending_flip = None;
            }
            Err(e) => {
                self.pending_flip = None;
                // Device errors end GPU use for good: stop the run, keep the pre-submit log.
                self.stop(format!("device error in {label}: {e}"), true);
                return;
            }
        }
        let vram = self.ctx.memory_budget().device_local_usage();
        self.stats.vram_max_mib = self.stats.vram_max_mib.max(vram >> 20);
        if vram > VRAM_LIMIT {
            self.stop(
                format!("VRAM {} MiB above the {} MiB limit", vram >> 20, VRAM_LIMIT >> 20),
                false,
            );
        }
    }
}

impl RenderSide for LiveRender<'_> {
    fn shader(&mut self, rec: crate::abi::PsviShaderRecord) {
        self.stats.shaders_registered += 1;
        if rec.user_data == 0 && rec.input_semantics == 0 && rec.num_input_semantics == 0 {
            self.stats.shaders_without_record += 1;
        }
        self.resolve.register_shader(ShaderMapping {
            address: rec.code_address,
            binary_type: rec.shader_type,
            user_data: rec.user_data,
            input_semantics: rec.input_semantics,
            num_input_semantics: rec.num_input_semantics,
            code_size_bytes: rec.code_size_bytes,
            scratch_size_dwords: rec.scratch_size_dwords,
        });
    }

    #[allow(clippy::too_many_lines)]
    fn segment(&mut self, scan: &SegmentOutput) -> SegRender {
        let mut out = SegRender::default();
        self.stats.segments += 1;
        // Barriers still apply after a stop: the drive loop keeps the stream order.
        let barrier_only = self.stopped.is_some();
        let seq = self.seq();
        self.guard_seq.store(seq, Relaxed);
        let mem = Arc::clone(&self.mem);
        let rd = LiveRead { mem: &mem, seq };
        let mut resolved = std::mem::take(&mut self.resolved);
        if !barrier_only {
            let t = Instant::now();
            let res = self.resolve.run(&rd, scan, self.op_index, &mut resolved);
            self.op_index = self.op_index.wrapping_add(res.len() as u32);
            self.stats.resolve_ns += t.elapsed().as_nanos() as u64;
            for e in res.iter().filter_map(|r| r.derive_error.as_ref()) {
                use psvi_resolve::derive::DeriveError as D;
                match e {
                    D::NoShaderMapping(_) => self.stats.derive_no_mapping += 1,
                    D::UnreadableCode(_) => self.stats.derive_unreadable_code += 1,
                    D::Unsupported(_) => self.stats.derive_unsupported += 1,
                }
                if self.stats.derive_examples.len() < 8 {
                    self.stats.derive_examples.push(format!("{e:?}"));
                }
            }
        } else {
            resolved.begin(scan);
        }
        let t = Instant::now();
        for op in &resolved.ops {
            match op.kind {
                ResolvedKind::Draw(w) | ResolvedKind::Dispatch(w) => {
                    if barrier_only {
                        continue;
                    }
                    self.stats.ops_released += 1;
                    if w.gpu_dependent {
                        self.stats.ops_gpu_dependent += 1;
                    }
                    let Some(sop) = scan.ops.get(op.id.op as usize) else {
                        continue;
                    };
                    let snapshot = match sop {
                        Op::Draw(d) => d.snapshot,
                        Op::Dispatch(d) => d.snapshot,
                        _ => continue,
                    };
                    if self.frame != Some(op.id.frame) {
                        if self.renderer.pending() > 0 {
                            let label = format!("frame change to {}", op.id.frame);
                            self.submit(&label);
                        }
                        self.renderer.begin_frame(op.id.frame);
                        self.frame = Some(op.id.frame);
                    }
                    let regs = self
                        .resolve
                        .regs(snapshot)
                        .map(|f| RegFacts {
                            db: DbRegs::from_cx(|o| f.cx(o)),
                            index_offset: f.uc(psvi_record::lower::GE_INDX_OFFSET),
                            prim_type: f.uc(0x242) & 0x3f,
                            // Facts the renderer adds later (DCC of the colour targets) keep
                            // their defaults until this adapter fills them.
                            ..Default::default()
                        })
                        .unwrap_or_default();
                    self.tag += 1;
                    let inp = OpIn {
                        tag: self.tag,
                        seg: &resolved,
                        op,
                        scan: sop,
                        regs,
                        fill: None,
                    };
                    // Call programs are linked and compiled live by the reference, never stored.
                    if w
                        .stages
                        .get(&resolved.stages)
                        .iter()
                        .any(|sb| sb.call_link != 0)
                    {
                        self.stats.ops_call_program += 1;
                        let _ = self.renderer.lower.refuse_host(
                            &inp,
                            "call program (linked live, not in the store)".into(),
                        );
                        continue;
                    }
                    if matches!(op.kind, ResolvedKind::Draw(_)) {
                        self.renderer.lower.hint_depth_block(&regs.db);
                    }
                    self.pipes.begin_op();
                    let pushed =
                        self.renderer
                            .push(&inp, &rd, &self.facts, self.pipes, &NoSeeds);
                    if pushed.is_ok() {
                        self.stats.ops_lowered += 1;
                        if self.pipes.op_unready() {
                            // Its draw is skipped at record time if still not ready: what it
                            // writes must count as missing for later readers.
                            self.stats.ops_pipeline_not_ready += 1;
                            let _ = self.renderer.lower.refuse_host(
                                &inp,
                                "pipeline not compiled yet (outputs tainted)".into(),
                            );
                        }
                    }
                }
                ResolvedKind::Flip(f) => {
                    out.flush = true;
                    if !barrier_only {
                        self.flip(&f);
                    }
                }
                ResolvedKind::Wait(_) | ResolvedKind::WaitFlipDone { .. } => {
                    out.barrier = true;
                }
                ResolvedKind::Label(l) | ResolvedKind::Drain(l)
                    if l.urgent && self.cfg.urgent_flush =>
                {
                    out.flush = true;
                }
                ResolvedKind::MemWrite(m) if !barrier_only => {
                    // Lands in guest memory only at completion: GPU-written for later walks.
                    self.stats.cp_writes += 1;
                    self.resolve.cp_wrote(m.dst, u64::from(m.bytes));
                }
                _ => {}
            }
        }
        self.stats.lower_ns += t.elapsed().as_nanos() as u64;
        self.resolved = resolved;
        out
    }

    fn pending(&self) -> usize {
        self.renderer.pending()
    }

    fn max_unit_ops(&self) -> usize {
        self.cfg.unit_ops
    }

    fn flush(&mut self) -> u64 {
        let n = self.stats.units + 1;
        let label = format!(
            "unit {n} (frame {}, {} ops)",
            self.frame.unwrap_or(0),
            self.renderer.pending()
        );
        self.submit(&label);
        self.last_value
    }

    fn completed(&self) -> u64 {
        // A lost device never completes anything: let the host ops go (the run is stopped by
        // the fatal flag the failing submit or wait set).
        self.ctx
            .queue()
            .timeline()
            .completed()
            .unwrap_or(u64::MAX)
    }

    fn wait(&self, value: u64, timeout: Duration) -> u64 {
        match self.ctx.queue().wait(value, Some(timeout)) {
            Ok(v) => v,
            // A bounded wait that ran out is normal (the caller polls the intake again).
            Err(psvi_vk::VkError::Timeout(_)) => self.completed(),
            Err(e) => {
                self.intake
                    .set_fatal(format!("live rendering: timeline wait failed: {e}"));
                u64::MAX
            }
        }
    }

    fn suspend_point(&mut self) {
        self.resolve.suspend_point();
        self.set_pool();
        self.frames_seen += 1;
        self.refresh_aliases();
    }

    fn report_line(&mut self, now_s: f64, _dt: f64) -> String {
        let s = &self.stats;
        let (ls, lref, lr, lp) = &self.last;
        let rs = &self.renderer.stats;
        let p = self.pipes.stats();
        let refused = &self.renderer.lower.stats.refused;
        let flips = (s.flips - ls.flips).max(1) as f64;
        let mut by: Vec<String> = refused
            .iter()
            .map(|(k, v)| (k, v - lref.get(k).copied().unwrap_or(0)))
            .filter(|(_, v)| *v > 0)
            .map(|(k, v)| format!("{k}={v}"))
            .collect();
        if by.is_empty() {
            by.push("none".into());
        }
        let refused_n: u64 = refused.values().sum::<u64>() - lref.values().sum::<u64>();
        let line = format!(
            "PSVI-RENDER t={now_s:.1} flips={} released={} gpu_dep={} lowered={} refused={} [{}] not_ready={} call_prog={} derive_fail(nomap={} code={} unsup={}) \
             | units={} submits={} cmdbufs={} passes={} draws={} disp={} rec_rejected={} \
             | pipes requested={} pending={} ready={} skipped={} safelane={} failed={} \
             | flip_readback={} presented={} not_rendered={} unknown_buf={} shots={} \
             | ms/flip resolve={:.2} lower={:.2} flush={:.2} plan={:.2} record={:.2} vram_mib={} stopped={}",
            s.flips - ls.flips,
            s.ops_released - ls.ops_released,
            s.ops_gpu_dependent - ls.ops_gpu_dependent,
            s.ops_lowered - ls.ops_lowered,
            refused_n,
            by.join(" "),
            s.ops_pipeline_not_ready - ls.ops_pipeline_not_ready,
            s.ops_call_program - ls.ops_call_program,
            s.derive_no_mapping - ls.derive_no_mapping,
            s.derive_unreadable_code - ls.derive_unreadable_code,
            s.derive_unsupported - ls.derive_unsupported,
            s.units - ls.units,
            rs.submits - lr.submits,
            rs.cmd_buffers - lr.cmd_buffers,
            rs.passes - lr.passes,
            rs.draws - lr.draws,
            rs.dispatches - lr.dispatches,
            rs.rejected - lr.rejected,
            p.requested,
            self.pipes.pending(),
            p.ready - lp.ready,
            p.skipped - lp.skipped,
            p.safe_lane - lp.safe_lane,
            p.failed,
            s.flips_read_back - ls.flips_read_back,
            s.images_presented - ls.images_presented,
            s.flips_not_rendered - ls.flips_not_rendered,
            s.flips_unknown_buffer - ls.flips_unknown_buffer,
            s.screenshots,
            (s.resolve_ns - ls.resolve_ns) as f64 / 1e6 / flips,
            (s.lower_ns - ls.lower_ns) as f64 / 1e6 / flips,
            (s.flush_ns - ls.flush_ns) as f64 / 1e6 / flips,
            (rs.plan_ns - lr.plan_ns) as f64 / 1e6 / flips,
            (rs.record_ns - lr.record_ns) as f64 / 1e6 / flips,
            self.ctx.memory_budget().device_local_usage() >> 20,
            self.stopped.as_deref().unwrap_or("no"),
        );
        self.last = (
            self.stats.clone(),
            refused.clone(),
            self.renderer.stats.clone(),
            p,
        );
        line
    }

    fn json(&self) -> serde_json::Value {
        let rs = &self.renderer.stats;
        serde_json::json!({
            "live": &self.stats,
            "refused": &self.renderer.lower.stats.refused,
            "refusal_examples": self.renderer.lower.stats.examples.iter().take(12).collect::<Vec<_>>(),
            "renderer": {
                "units": rs.units, "submits": rs.submits, "cmd_buffers": rs.cmd_buffers,
                "passes": rs.passes, "nodes": rs.nodes, "barrier_cmds": rs.barrier_cmds,
                "plan_ops": rs.plan_ops, "rendered_ops": rs.rendered_ops, "draws": rs.draws,
                "dispatches": rs.dispatches, "record_rejected": rs.rejected,
                "lower_ns": rs.lower_ns, "build_ns": rs.build_ns, "setup_ns": rs.setup_ns,
                "plan_ns": rs.plan_ns, "record_ns": rs.record_ns,
            },
            "pipelines": self.pipes.stats(),
            "resolve": {
                "phase_ns": self.resolve.phase_ns,
                "threads": self.resolve.threads,
                "shaders": self.resolve.shader_count(),
                "cpu_only": self.resolve.cpu_only.len(),
            },
            "stopped": self.stopped,
        })
    }
}

// ---------------------------------------------------------------- setup

/// The rendering device: PSVI's own Vulkan context on the real GPU, with platform surfaces so
/// the window presenter can share it.
pub fn make_context(cfg: &RenderConfig) -> Result<psvi_vk::Context, String> {
    let ctx = psvi_vk::Context::with_options(
        &psvi_vk::ContextConfig {
            app_name: "psvi-live".into(),
            policy: psvi_vk::DevicePolicy::RealGpuIfAllowed,
            validation: cfg.validation,
            print_validation: true,
            sync_validation: false,
        },
        &psvi_vk::DeviceOptions {
            surfaces: psvi_vk::SurfaceSupport::Platform,
            robust_buffer_access2: true,
            robust_image_access2: true,
            ..Default::default()
        },
    )
    .map_err(|e| format!("vulkan: {e}"))?;
    if ctx.caps().is_cpu {
        return Err("a CPU device was selected (PSVI_ALLOW_REAL_GPU=1 and a real GPU needed)".into());
    }
    Ok(ctx)
}

/// Runs `f` with the live renderer (device scope, compile service, walker guard and renderer on
/// this thread's stack). Errors are setup failures; `f`'s result is returned otherwise.
pub fn with_live<R>(
    rc: &RenderConfig,
    ctx: &Arc<psvi_vk::Context>,
    host: Arc<DriveHost>,
    intake: Arc<Intake>,
    mem: Arc<LiveMemory>,
    log: HostLog,
    f: impl for<'x> FnOnce(Option<Box<dyn RenderSide + 'x>>) -> R,
) -> Result<R, String> {
    if !psvi_shader::available() {
        return Err("psvi-shader built against the stub (KYTY_SHADER_LIB_DIR at build time)".into());
    }
    psvi_shader::init(false, true).map_err(|e| format!("translator init: {e:?}"))?;
    let programs = Programs::open(&rc.store).map_err(|e| format!("shader store: {e}"))?;
    let store_file = psvi_shader::files::store_file(&rc.store).ok_or("no .shaders file in the store")?;
    let heap_cap = programs
        .store()
        .info()
        .map(|i| i.profile.image_heap_capacity)
        .unwrap_or(psvi_pipeline::layout::IMAGE_HEAP_CAPACITY);
    let ctx: &psvi_vk::Context = ctx;
    log.line(&format!(
        "PSVI-RENDER: device {} ({}), store {} modules indexed, out {}",
        ctx.caps().device_name,
        ctx.caps().driver_name,
        programs.store().info().map(|i| i.record_count).unwrap_or(0),
        rc.out.display()
    ));
    let info = psvi_record::device::device_info(ctx, heap_cap);
    let (r, end) = psvi_record::device::with_pipeline_device(ctx, info, |pdev| {
        let store = psvi_shader::Store::open(&store_file).map_err(|e| format!("store: {e:?}"))?;
        let compiler = StoreCompiler::new(Arc::clone(pdev), store, DriverCacheConfig::default())
            .map_err(|e| format!("store compiler: {e}"))?;
        let service = Service::new(
            compiler,
            ServiceConfig {
                workers: rc.compile_threads.max(1),
                policy: FirstSeenPolicy::Skip,
            },
        );
        let pipes = LivePipes::new(&service);
        // Every walker load goes through the guard (counts all non-zero): guest pages are read
        // through the host callback, so a stale pointer in guest memory can never fault here.
        let counts: Arc<[AtomicU16]> = (0..psvi_shader::GUARD_SLOTS)
            .map(|_| AtomicU16::new(1))
            .collect();
        let guard_seq = Arc::new(AtomicU64::new(0));
        let (gm, gs) = (Arc::clone(&mem), Arc::clone(&guard_seq));
        let load = move |a: u64| -> Option<u32> {
            let mut b = [0u8; 4];
            Some(match gm.read_at(gs.load(Relaxed), a, &mut b) {
                Ok(()) => u32::from_le_bytes(b),
                Err(_) => 0,
            })
        };
        let out = psvi_shader::WalkerGuard::scoped(counts, &load, || {
            let live = LiveRender::new(
                ctx,
                &programs,
                &pipes,
                rc.clone(),
                host,
                intake,
                Arc::clone(&mem),
                log,
                guard_seq,
            )?;
            Ok::<R, String>(f(Some(Box::new(live))))
        })
        .map_err(|e| format!("walker guard: {e:?}"))?;
        drop(pipes);
        drop(service);
        out
    });
    if end == psvi_record::device::ScopeEnd::Leaked {
        log.line("PSVI-RENDER: pipeline device wrapper leaked at shutdown");
    }
    r
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rgba_conversion() {
        use ash::vk::Format as F;
        let px = [10u8, 20, 30, 40, 50, 60, 70, 80];
        assert_eq!(
            to_rgba8(F::B8G8R8A8_UNORM, 2, 1, &px).unwrap(),
            vec![30, 20, 10, 255, 70, 60, 50, 255]
        );
        assert_eq!(
            to_rgba8(F::R8G8B8A8_SRGB, 2, 1, &px).unwrap(),
            vec![10, 20, 30, 255, 50, 60, 70, 255]
        );
        // Extra read-back padding is ignored; short data is refused.
        let mut long = px.to_vec();
        long.extend_from_slice(&[0; 8]);
        assert!(to_rgba8(F::R8G8B8A8_UNORM, 2, 1, &long).is_some());
        assert!(to_rgba8(F::R8G8B8A8_UNORM, 3, 1, &px).is_none());
        assert!(to_rgba8(F::D32_SFLOAT, 1, 1, &px).is_none());
        // R11G11B10 white-ish: 1.0 in every channel (exponent 15, mantissa 0).
        let one = (15u32 << 6) | ((15u32 << 6) << 11) | ((15u32 << 5) << 22);
        let v = to_rgba8(F::B10G11R11_UFLOAT_PACK32, 1, 1, &one.to_le_bytes()).unwrap();
        assert_eq!(v, vec![255, 255, 255, 255]);
    }

    #[test]
    fn maps_parse() {
        let t = "1000000000-1000200000 rw-s 00400000 00:01 7 /memfd:KytyDirectMemory (deleted)\n\
                 1050000000-1050100000 rw-s 00400000 00:01 7 /memfd:KytyDirectMemory (deleted)\n\
                 7f0000000000-7f8000000000 rw-s 00000000 00:01 7 /memfd:KytyDirectMemory (deleted)\n\
                 1100000000-1100001000 rw-p 00000000 00:00 0\n";
        let m = parse_maps_direct(t);
        assert_eq!(m.len(), 2, "the backing alias above 1 TiB is not a guest mapping");
        assert_eq!((m[1].va, m[1].len, m[1].phys), (0x10_5000_0000, 0x10_0000, 0x40_0000));
        let a = psvi_ir::alias::AliasMap::from_mappings(m);
        assert_eq!(a.canonical_addr(0x10_5000_0010), 0x10_0000_0010);
    }

    #[test]
    fn png_roundtrip() {
        let dir = std::env::temp_dir().join(format!("psvi-live-png-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("x.png");
        write_png(&p, 2, 2, &[255u8; 16]).unwrap();
        let b = std::fs::read(&p).unwrap();
        assert_eq!(&b[1..4], b"PNG");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
