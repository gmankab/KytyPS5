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
//!   with `PSVI_RENDER_PIPELINE_WAIT` = `producers` (default) / `all` every pipeline of a
//!   segment is requested once the segment is resolved, and at lowering the ops whose loss
//!   would outlive the frame (`psvi_backend::render::producer`) / all ops wait for their
//!   compile (bounded per op and per frame; past the bound they are refused as before);
//! - pipelines across runs (`psvi_compile::persist`, files beside the store keyed by its
//!   stamp): the driver pipeline cache is loaded at start and saved off the render thread
//!   (`PSVI_PIPELINE_CACHE=0`: off), every new request whose modules are in the store is listed
//!   (`PSVI_PIPELINE_RECORD=0`: off), and the listed ones are compiled again at the next start at
//!   the lowest priority, a few at a time (`PSVI_PIPELINE_PREWARM=0`: off, `=<n>`: n at a time);
//! - presentation from the rendering device: at a flip the display buffer (drive table v2
//!   `flip_buffer`) is looked up among the renderer's targets, copied in the same unit into a
//!   presenter slot on the device and presented by psvi-window from there (GPU path,
//!   [`crate::present_gpu`]), or read back, converted and uploaded (CPU path: PNG due, present
//!   trace, float formats, `PSVI_PRESENT_GPU=0`) and saved as PNG on schedule;
//! - completion at the unit's timeline value: [`crate::drive_run::DriveRun`] gates every
//!   segment's host ops on the value [`LiveRender`] returns from `flush`.
//!
//! - deferred resolve (`PSVI_RENDER_GPU_DEPENDENT=defer`, interim, waits on the GPU; the rule
//!   is in [`crate::defer_deps`]): every draw/dispatch's walk is judged at its own turn against
//!   the GPU-written set of that point of the stream (resolve's set from before the segment,
//!   plus the writes of every op lowered since, plus command-processor writes reached, minus
//!   what was brought back). A walk that loaded nothing GPU-written and nothing that changed
//!   since it was made renders as it is: guest memory is the truth there. Otherwise the open
//!   unit is submitted and waited for, the GPU-written pieces are read back from the arena (or
//!   the frame's command-processor writes are replayed), written into guest memory (a replay:
//!   its overlay, through every alias) and leave the set, and the op is resolved again, up to
//!   `PSVI_RENDER_DEFER_ROUNDS` times. Bytes a refused op wrote (this frame, or carried from an
//!   earlier one) are never vouched for: the op is refused. Later ops of the segment whose
//!   flagged loads can be brought back share the wait; their walks, made ahead of their turn,
//!   are judged again when the turn comes;
//! - call programs (feature `call-link-emit` + `PSVI_RENDER_CALL_PROGRAMS=1`, `crate::callprog`)
//!   and the image heap (`PSVI_RENDER_HEAP=1`, `crate::heap`).
//!
//! Safety policy (non-negotiable): `gpu_dependent` ops are refused (`GpuDependentPolicy::Refuse`)
//! or deferred as above; refusals taint their outputs (renderer rule); indirect draws go
//! through the renderer's guard pass; any device error stops the run (fatal, pre-submit log
//! kept); VRAM above the limit stops rendering.

use crate::defer_deps::{Source, Walk};
use crate::drive::DriveHost;
use crate::drive_run::{RenderSide, SegRender};
use crate::host::HostLog;
use crate::intake::Intake;
use crate::memory::LiveMemory;
use crate::render::RenderConfig;
use psvi_backend::render::{
    DeviceConfig, DeviceHalf, GpuDependentPolicy, LowerConfig, ModuleSource, NoSeeds, OpIn,
    PipelineDesc, PipelineRequests, RegFacts, Renderer, WaitBudget, WaitClass, WaitEnd, WaitMode,
    WaitStats,
};
use psvi_compile::service::{
    FirstSeenPolicy, Handle, Outcome, Priority, SafeLaneReason, Service, ServiceConfig,
};
use psvi_compile::persist::{Persist, PersistConfig};
use psvi_compile::store::{BuiltPipeline, DriverCacheConfig, PipelineRequest, StoreCompiler};
use psvi_host::MemoryTimeline;
use psvi_backend::complete::CompleteHost;
use psvi_ir::resolved::{FlipRequest, GuestRange, ResolvedKind, ResolvedOp, ResolvedSegment, ShaderWork};
use psvi_ir::{Op, SegmentOutput};
use psvi_pipeline::bind_facts::BindFacts;
use psvi_record::lower::DbRegs;
use psvi_record::pipelines::{PipelineSource, Slot, bound_from_built};
use psvi_resolve::derive::ShaderMapping;
use psvi_resolve::programs::Programs;
use psvi_resolve::stage::ResolveStage;
use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicU16, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// VRAM above which rendering stops (GPU rule 8).
const VRAM_LIMIT: u64 = 12 << 30;
/// `PSVI_DIAG_PTW=1`: at most this many lines naming refused page-table writers.
const DIAG_PTW_LINES: u32 = 400;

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
    /// Probes one byte per 64 KiB (the default probes per 4 KiB: 262,144 host reads for a
    /// 1 GiB binding); a smaller hole is zero-filled by the arena's granule fallback.
    fn readable_len(&self, addr: u64, size: u64) -> u64 {
        const G: u64 = 64 << 10;
        let mut ok = 0u64;
        let mut probe = [0u8; 1];
        while ok < size {
            if !self.bytes(addr.wrapping_add(ok), &mut probe) {
                break;
            }
            ok = (addr.wrapping_add(ok) & !(G - 1))
                .wrapping_add(G)
                .wrapping_sub(addr);
        }
        size.min(ok)
    }
}

// ---------------------------------------------------------------- module facts from the store

/// Binding facts of stored modules (the translator's module views).
struct StoreFacts<'s> {
    store: &'s psvi_shader::Store,
    cache: RefCell<HashMap<u64, Option<Arc<BindFacts>>>>,
    /// Call-program modules emitted live (not in the store): resolve's registry
    /// (`Programs::emitted`), so its page-table bound sees them too.
    extra: Arc<psvi_resolve::emitted::EmittedFacts>,
    /// Stored modules that need host data PSVI does not write yet (why).
    unsupported: RefCell<HashMap<u64, &'static str>>,
    /// Stored modules whose loop trip count is a flattened-SRT word (read with their facts).
    trips: RefCell<HashMap<u64, psvi_pipeline::trip::SrtTrip>>,
}

/// Why a module cannot run on PSVI's binding path yet: ray-query modules read the
/// acceleration-structure mirror addresses from a shader-data dword (and TLAS pairs) that the
/// reference's host writes (renderCompute) and PSVI does not: such a module would dereference a
/// guest value as a device address.
pub(crate) fn unsupported_module(i: &psvi_shader::ModuleInfo) -> Option<&'static str> {
    (i.ray_query_dword != psvi_pipeline::layout::PUSH_NO_START || i.ray_query_tlas_count > 0)
        .then_some("ray query (acceleration-structure shader data not written by PSVI)")
}

/// Binding facts of a module (the one shared conversion: [`psvi_compile::facts::bind_facts`]).
pub(crate) fn facts_of(id: u64, m: &psvi_shader::Module) -> Option<BindFacts> {
    psvi_compile::facts::bind_facts(id, m)
}

impl ModuleSource for StoreFacts<'_> {
    fn facts(&self, id: u64) -> Option<Arc<BindFacts>> {
        if let Some(f) = self.extra.get(id) {
            return Some(f);
        }
        if let Some(f) = self.cache.borrow().get(&id) {
            return f.clone();
        }
        let f = self
            .store
            .find_module(id)
            .ok()
            .and_then(|i| self.store.load_module(i).ok())
            .and_then(|m| {
                if let Some(why) = m.info().ok().as_ref().and_then(unsupported_module) {
                    self.unsupported.borrow_mut().insert(id, why);
                }
                if let Some(t) = psvi_pipeline::trip::srt_trip(m.spirv()) {
                    self.trips.borrow_mut().insert(id, t);
                }
                facts_of(id, &m)
            })
            .map(Arc::new);
        self.cache.borrow_mut().insert(id, f.clone());
        f
    }

    fn loop_trip(&self, id: u64) -> Option<psvi_pipeline::trip::SrtTrip> {
        // Read with the facts (lowering asks for the facts first).
        self.trips.borrow().get(&id).copied()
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
    /// Pipelines built again after their compile found a stage module missing, once more live
    /// modules were served (see `PipeState::intern`).
    pub retried: u64,
    /// Producer waits (`PSVI_RENDER_PIPELINE_WAIT`), cumulative.
    pub waits: WaitStats,
}

/// Whether the op being lowered waits for its pipeline / call-program module, until when.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum OpWait {
    /// Not a waiting op (its class or the mode): skipped while compiling.
    #[default]
    No,
    Until(Instant),
    /// A waiting op, but the frame's wait budget is spent: refused as without waiting.
    Spent,
}

/// The pipeline source on the rendering device: descriptions interned to keys, every new one
/// compiled at once by the service's workers (from the store only: requests carry no translate
/// inputs); at record time a pipeline that is not ready is skipped. At lowering an op whose
/// class waits under [`WaitMode`] waits for its compile (bounded by [`WaitBudget`]).
struct LivePipes<'s> {
    service: &'s Service<StoreCompiler>,
    /// Call-program modules emitted live: compute requests for them carry this request (the
    /// store compiler's translator hook hands out the emitted SPIR-V).
    call_requests: Arc<Mutex<HashMap<u64, Arc<psvi_compile::translate::TranslateRequest>>>>,
    /// Records every new request for the next run's prewarm (`psvi_compile::persist`).
    persist: Option<&'s Persist>,
    /// Which ops wait at lowering (`PSVI_RENDER_PIPELINE_WAIT`); `Off`: none (and no up-front
    /// requests: the former behaviour exactly).
    mode: WaitMode,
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
    /// Per key: requested as needed now (an up-front request of a skippable op is not).
    needed_now: Vec<bool>,
    /// Per key: when it was first requested and whether that was up front (the wait lines
    /// say how long a compile had been queued when an op had to wait for it).
    first: Vec<(Instant, bool)>,
    /// The tag of the op being lowered (the wait lines name it).
    op_tag: u64,
    /// Wait lines logged (`PSVI-RENDER: pipeline wait op`), at most [`WAIT_LINES`].
    wait_lines: u32,
    /// Shader work not requested up front, cumulative, by [`UpfrontSkip`].
    upfront_skip: [u64; UpfrontSkip::COUNT],
    /// Deferred (GPU-dependent) ops requested up front from their first walk, cumulative.
    upfront_deferred: u64,
    /// Per key: offered to the persisted list; requested only as a guess (a deferred op's first
    /// walk); requested by a lowered op.
    recorded: Vec<bool>,
    guessed: Vec<bool>,
    used: Vec<bool>,
    /// The guessed key of each deferred op not lowered yet, and the op being lowered: at its
    /// pipeline request the guess is scored (`guess_hits` / `guess_misses`).
    guess_of: HashMap<psvi_ir::OpId, u64>,
    op_id: Option<psvi_ir::OpId>,
    guess_hits: u64,
    guess_misses: u64,
    not_ready_at_lower: u64,
    failed_seen: HashSet<u64>,
    /// Per key: the number of served live modules (`call_requests`) when it was requested, and
    /// a short name of the request (for the failure notes).
    served_at: Vec<usize>,
    labels: Vec<String>,
    /// Failed keys already noted, the failure lines not logged yet, compiles retried.
    failure_noted: HashSet<usize>,
    failures: Vec<String>,
    retried: u64,
    budget: WaitBudget,
    /// The op being lowered.
    op_wait: OpWait,
    waits: WaitStats,
    /// Wait events logged once (bits) and the lines not logged yet.
    logged: u8,
    notes: Vec<String>,
}

impl PipeState {
    /// The key of `req`, its compile requested (`now`: needed now, moving a pending up-front
    /// request forward); new keys are counted up front unless `now`, and offered to `persist`
    /// unless `guess` (requested from a deferred op's first walk: offered once an op lowered
    /// with it, so the next run's prewarm never builds a guess no op used). `served`: the live
    /// modules served so far. A key whose compile found a stage module missing is built again
    /// (same key, new handle; its guess, use and persist state stay) once more live modules were
    /// served than when it was requested: a module the compile did not find may exist now, and
    /// the failure must not stick to the key.
    fn intern(
        &mut self,
        service: &Service<StoreCompiler>,
        persist: Option<&Persist>,
        req: PipelineRequest,
        now: bool,
        guess: bool,
        served: usize,
    ) -> u64 {
        let prio = if now { Priority::NeededNow } else { Priority::Registered };
        match self.keys.get(&req) {
            Some(&k) => {
                let i = k as usize;
                let missing = matches!(
                    self.handles[i].try_get(),
                    Some(Outcome::SafeLane(SafeLaneReason::MissingModule(_)))
                );
                if missing && served > self.served_at[i] {
                    // Only the handle is new: the key's guess, use and persist state stay.
                    let _ = service.forget_failed(&req);
                    self.handles[i] = service.request(req.clone(), prio);
                    self.served_at[i] = served;
                    self.needed_now[i] = now;
                    self.failure_noted.remove(&i);
                    self.retried += 1;
                } else {
                    if now && !self.needed_now[i] && !self.handles[i].is_ready() {
                        // Same handle (de-duplicated), higher priority.
                        let _ = service.request(req.clone(), prio);
                    }
                    self.needed_now[i] |= now;
                }
                if !guess && !self.recorded[i] {
                    self.recorded[i] = true;
                    if let Some(p) = persist {
                        p.record(&req);
                    }
                }
                k
            }
            None => {
                if !guess && let Some(p) = persist {
                    p.record(&req);
                }
                let h = service.request(req.clone(), prio);
                let k = self.handles.len() as u64;
                self.handles.push(h);
                self.needed_now.push(now);
                self.first.push((Instant::now(), false));
                self.recorded.push(!guess);
                self.guessed.push(guess);
                self.used.push(false);
                self.served_at.push(served);
                self.labels.push(request_label(&req));
                self.keys.insert(req, k);
                k
            }
        }
    }

    /// Pipelines requested from deferred ops' first walks: (all, not used by a lowered op yet).
    fn guesses(&self) -> (u64, u64) {
        let all = self.guessed.iter().filter(|&&g| g).count() as u64;
        let unused = self.guessed.iter().zip(&self.used).filter(|&(&g, &u)| g && !u).count() as u64;
        (all, unused)
    }

    /// Notes each key whose compile ended without a pipeline, once per failure (at most
    /// [`FAILURE_NOTES`] lines, then one line saying more are not listed); returns the number of
    /// such keys now.
    fn note_failures(&mut self) -> u64 {
        let mut failed = 0;
        for (i, h) in self.handles.iter().enumerate() {
            if let Some(Outcome::SafeLane(r)) = h.try_get() {
                failed += 1;
                if self.failure_noted.insert(i) {
                    let n = self.failure_noted.len();
                    if n <= FAILURE_NOTES {
                        self.failures
                            .push(format!("{} ({}): {r}", self.labels[i], r.class()));
                    } else if n == FAILURE_NOTES + 1 {
                        self.failures.push(format!(
                            "more than {FAILURE_NOTES} failed pipelines: the rest are not listed (failed= on the status line)"
                        ));
                    }
                }
            }
        }
        failed
    }

    /// Counts a wait's end, charges it to the frame's budget and notes the first of its kind.
    fn note_wait(&mut self, what: &str, e: WaitEnd) {
        self.waits.note(e);
        let (bit, line) = match e {
            WaitEnd::Ready => return,
            WaitEnd::Waited(d) => {
                self.budget.charge(d);
                (1, format!("first {what} wait: {:.1} ms", d.as_secs_f64() * 1e3))
            }
            WaitEnd::TimedOut(d) => {
                self.budget.charge(d);
                (2, format!("first {what} wait timeout after {:.1} ms (the op is refused, outputs tainted)", d.as_secs_f64() * 1e3))
            }
            WaitEnd::NoBudget => (4, format!("first {what} not waited for: the frame's wait budget is spent (refused, outputs tainted)")),
        };
        self.note_once(bit, line);
    }

    /// One line per waiting op's pipeline wait that did not find it ready (at most
    /// [`WAIT_LINES`] per run): the op, the pipeline, how long its compile had been requested
    /// (up front or at lowering) and how the wait ended, with the needed-now jobs still queued.
    fn note_wait_line(&mut self, key: u64, label: &str, e: WaitEnd, queued: usize) {
        if self.wait_lines >= WAIT_LINES || matches!(e, WaitEnd::Ready) {
            return;
        }
        self.wait_lines += 1;
        let (at, upfront) = self.first.get(key as usize).copied().unwrap_or((Instant::now(), false));
        let end = match e {
            WaitEnd::Waited(d) => format!("ready after {:.1} ms", d.as_secs_f64() * 1e3),
            WaitEnd::TimedOut(d) => format!("timed out after {:.1} ms", d.as_secs_f64() * 1e3),
            WaitEnd::NoBudget => "not waited (frame budget spent)".into(),
            WaitEnd::Ready => String::new(),
        };
        self.notes.push(format!(
            "op {} {label}: {end}; requested {:.1} ms before ({}), frame wait {:.1} ms, needed-now jobs queued {queued}",
            self.op_tag,
            at.elapsed().as_secs_f64() * 1e3 - match e {
                WaitEnd::Waited(d) | WaitEnd::TimedOut(d) => d.as_secs_f64() * 1e3,
                _ => 0.0,
            },
            if upfront { "up front" } else { "at lowering" },
            self.budget.used().as_secs_f64() * 1e3,
        ));
    }

    fn note_once(&mut self, bit: u8, line: String) {
        if self.logged & bit == 0 {
            self.logged |= bit;
            self.notes.push(line);
        }
    }
}

/// Why `request_upfront` left an op's pipeline to lowering (counted on the status line).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum UpfrontSkip {
    Safe,
    GpuDependent,
    CallProgram,
    Module,
    NoDesc,
}

impl UpfrontSkip {
    const COUNT: usize = 5;
}

/// How `request_upfront` finds an op's modules before requesting its pipeline.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum UpfrontModules {
    /// Live modules are served (emitted) as for lowering.
    Serve,
    /// A guess from a deferred op's first walk: only modules already known (store or served),
    /// never one emitted for it.
    KnownOnly,
}

/// Whether an op's pipeline is requested before lowering, and how its modules are found; `Err`:
/// left to lowering. Deferred ops (GPU-dependent walks under defer) are lowered late in the
/// frame, after their GPU-written inputs are read back and walked again: their first walk's
/// modules are what the second walk finds unless the GPU changed what selects them, so the
/// compile starts from the guess instead of at lowering (where each such op waited for its own
/// compile in turn).
fn upfront_plan(safe: bool, gpu_dependent: bool, defer: bool, call_program: bool) -> Result<UpfrontModules, UpfrontSkip> {
    if safe {
        return Err(UpfrontSkip::Safe);
    }
    if gpu_dependent && !defer {
        // Refused at lowering.
        return Err(UpfrontSkip::GpuDependent);
    }
    if call_program {
        return Err(UpfrontSkip::CallProgram);
    }
    Ok(if gpu_dependent { UpfrontModules::KnownOnly } else { UpfrontModules::Serve })
}

/// Deferred ops whose guessed pipeline is remembered for scoring at most.
const GUESS_OPS: usize = 1 << 16;

/// Wait lines per run (`PipeState::note_wait_line`).
const WAIT_LINES: u32 = 160;

/// Failed pipelines named in the log (`PSVI-RENDER: pipeline failed`).
const FAILURE_NOTES: usize = 64;

/// A short name of a pipeline request: its stage module ids (live-translated ones marked).
fn request_label(req: &PipelineRequest) -> String {
    let live = |id: u64, t: &[Arc<psvi_compile::translate::TranslateRequest>]| {
        if t.iter().any(|r| r.module_id == id) {
            "*"
        } else {
            ""
        }
    };
    match req {
        PipelineRequest::Graphics { key, translate, .. } => {
            let ids: Vec<String> = key
                .stage_ids
                .iter()
                .filter(|&&id| id != 0)
                .map(|&id| format!("{id:016x}{}", live(id, translate)))
                .collect();
            format!("graphics {}", ids.join("+"))
        }
        PipelineRequest::Compute {
            module_id,
            translate,
        } => format!(
            "compute {module_id:016x}{}",
            live(*module_id, translate.as_slice())
        ),
    }
}

/// Waits for `h` until `deadline`.
fn wait_until(h: &Handle<BuiltPipeline>, deadline: Instant) -> WaitEnd {
    let t = Instant::now();
    if h.is_ready() {
        return WaitEnd::Ready;
    }
    let got = h.wait_timeout(deadline.saturating_duration_since(t)).is_some();
    if got { WaitEnd::Waited(t.elapsed()) } else { WaitEnd::TimedOut(t.elapsed()) }
}

fn request_of(
    d: &PipelineDesc,
    calls: &Mutex<HashMap<u64, Arc<psvi_compile::translate::TranslateRequest>>>,
) -> PipelineRequest {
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
            // Stage modules translated live (not in the store): the compile emits them through the
            // translator hook, which needs their translate requests.
            let translate = match calls.lock() {
                Ok(g) => key
                    .stage_ids
                    .iter()
                    .filter(|&&id| id != 0)
                    .filter_map(|id| g.get(id).cloned())
                    .collect(),
                Err(_) => Vec::new(),
            };
            PipelineRequest::Graphics {
                key: Box::new(**key),
                rect,
                translate,
            }
        }
        PipelineDesc::Compute { module_id } => PipelineRequest::Compute {
            module_id: *module_id,
            translate: calls
                .lock()
                .ok()
                .and_then(|g| g.get(module_id).cloned()),
        },
    }
}

impl<'s> LivePipes<'s> {
    fn new(
        service: &'s Service<StoreCompiler>,
        call_requests: Arc<Mutex<HashMap<u64, Arc<psvi_compile::translate::TranslateRequest>>>>,
        persist: Option<&'s Persist>,
    ) -> Self {
        Self {
            service,
            call_requests,
            persist,
            mode: WaitMode::Off,
            state: Mutex::new(PipeState::default()),
            unready: AtomicBool::new(false),
            ready: AtomicU64::new(0),
            skipped: AtomicU64::new(0),
            safe_lane: AtomicU64::new(0),
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, PipeState> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Starts one op's lowering: `wait` says whether (until when) it waits for its pipeline.
    fn begin_op(&self, wait: OpWait, tag: u64, id: psvi_ir::OpId) {
        self.unready.store(false, Relaxed);
        let mut st = self.lock();
        st.op_wait = wait;
        st.op_tag = tag;
        st.op_id = Some(id);
    }

    /// Ends the op's lowering (later requests outside an op never wait).
    fn end_op(&self) {
        let mut st = self.lock();
        st.op_wait = OpWait::No;
        st.op_id = None;
    }

    fn op_unready(&self) -> bool {
        self.unready.load(Relaxed)
    }

    /// The wait of an op of class `class` in frame `frame` under the mode.
    fn op_wait(&self, class: Option<WaitClass>, frame: u64) -> OpWait {
        match class {
            Some(c) if self.mode.waits(c) => match self.lock().budget.deadline(frame, Instant::now()) {
                Some(d) => OpWait::Until(d),
                None => OpWait::Spent,
            },
            _ => OpWait::No,
        }
    }

    /// The current op's wait (call-program emissions wait the same way).
    fn current_wait(&self) -> OpWait {
        self.lock().op_wait
    }

    /// Notes a call-program wait's end (counted with the pipeline waits).
    fn note_call_wait(&self, e: WaitEnd) {
        self.lock().note_wait("call-program", e);
    }

    /// Requests `d` before lowering (the segment was resolved): `now` for an op that will wait.
    /// Interned like a lowering request, so lowering finds the same compile.
    fn request_upfront(&self, d: &PipelineDesc, now: bool, guess: Option<psvi_ir::OpId>) {
        let req = request_of(d, &self.call_requests);
        let served = self.served();
        let mut st = self.lock();
        let before = st.handles.len();
        let key = st.intern(self.service, self.persist, req, now, guess.is_some(), served);
        if let Some(id) = guess {
            // Bounded: ops refused before lowering never take theirs out.
            if st.guess_of.len() >= GUESS_OPS {
                st.guess_of.clear();
            }
            st.guess_of.insert(id, key);
        }
        if st.handles.len() > before {
            if let Some(f) = st.first.last_mut() {
                f.1 = true;
            }
            st.waits.upfront += 1;
            st.note_once(8, "first pipeline requested up front (when its segment was resolved)".into());
        }
    }

    /// Whether `d` has a pipeline already (a known, finished compile).
    fn is_ready(&self, d: &PipelineDesc) -> bool {
        let req = request_of(d, &self.call_requests);
        let st = self.lock();
        st.keys.get(&req).is_some_and(|&k| st.handles[k as usize].is_ready())
    }

    /// Wait events not logged yet.
    fn take_notes(&self) -> Vec<String> {
        std::mem::take(&mut self.lock().notes)
    }

    /// Failed pipelines not logged yet (checked now).
    fn take_failures(&self) -> Vec<String> {
        let mut st = self.lock();
        st.note_failures();
        std::mem::take(&mut st.failures)
    }

    /// Live modules served to the compiler so far (their translate requests).
    fn served(&self) -> usize {
        self.call_requests.lock().map_or(0, |g| g.len())
    }

    fn stats(&self) -> PipeStats {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let failed = st.note_failures();
        st.failed_seen.clear();
        PipeStats {
            requested: st.handles.len() as u64,
            not_ready_at_lower: st.not_ready_at_lower,
            ready: self.ready.load(Relaxed),
            skipped: self.skipped.load(Relaxed),
            safe_lane: self.safe_lane.load(Relaxed),
            failed,
            retried: st.retried,
            waits: st.waits,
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
        let req = request_of(d, &self.call_requests);
        let label = request_label(&req);
        let served = self.served();
        let mut st = self.lock();
        let key = st.intern(self.service, self.persist, req, true, false, served);
        st.used[key as usize] = true;
        if let Some(g) = st.op_id.and_then(|id| st.guess_of.remove(&id)) {
            if g == key {
                st.guess_hits += 1;
            } else {
                st.guess_misses += 1;
            }
        }
        let h = st.handles[key as usize].clone();
        let ow = st.op_wait;
        let ready = match (h.try_get(), ow) {
            (Some(o), OpWait::No) => matches!(o, Outcome::Ready(_)),
            (Some(o), _) => {
                st.note_wait("pipeline", WaitEnd::Ready);
                matches!(o, Outcome::Ready(_))
            }
            (None, OpWait::Until(deadline)) => {
                // The scan thread waits (later ops are not lowered meanwhile: none overtakes it).
                drop(st);
                let e = wait_until(&h, deadline);
                let queued = self.service.waiting_at_least(Priority::NeededNow);
                st = self.lock();
                st.note_wait("pipeline", e);
                st.note_wait_line(key, &label, e, queued);
                matches!(h.try_get(), Some(Outcome::Ready(_)))
            }
            (None, OpWait::Spent) => {
                st.note_wait("pipeline", WaitEnd::NoBudget);
                st.note_wait_line(key, &label, WaitEnd::NoBudget, 0);
                false
            }
            (None, OpWait::No) => false,
        };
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

/// The texel layout class of a colour format as the video-out unit reads memory: sRGB and the
/// red/blue order are read-side choices over the same bytes, everything else must agree.
fn texel_class(f: ash::vk::Format) -> i32 {
    use ash::vk::Format as F;
    match f {
        F::R8G8B8A8_UNORM | F::R8G8B8A8_SRGB | F::B8G8R8A8_UNORM | F::B8G8R8A8_SRGB => -1,
        F::A2B10G10R10_UNORM_PACK32 | F::A2R10G10B10_UNORM_PACK32 => -2,
        f => f.as_raw(),
    }
}

/// Bytes per texel of the display formats (0: not a display format).
fn texel_bytes(f: ash::vk::Format) -> u32 {
    match texel_class(f) {
        -1 | -2 => 4,
        _ if f == ash::vk::Format::B10G11R11_UFLOAT_PACK32 => 4,
        _ if f == ash::vk::Format::R16G16B16A16_SFLOAT => 8,
        _ => 0,
    }
}

/// Whether a colour target holds the display buffer `fb` names, attribute by attribute as the
/// video-out unit reads it: guest address, extent, texel layout (format modulo sRGB / red-blue
/// order) and bytes per element. Unknown flip attributes (0) are not compared.
fn is_display_buffer(t: &psvi_backend::render::lower::TargetSlot, fb: &crate::drive::FlipBuffer) -> bool {
    let vk = ash::vk::Format::from_raw(fb.vk_format as i32);
    t.alive
        && t.aspects == psvi_record::aspect::COLOR
        && t.address == fb.address
        && t.width == fb.width
        && t.height == fb.height
        && (fb.vk_format == 0 || texel_class(t.format) == texel_class(vk))
        && (fb.bytes_per_element == 0 || texel_bytes(t.format) == fb.bytes_per_element)
}

/// The renderer's colour target that is exactly the display buffer the flip names, complete in
/// this frame: `Ok((index, format))`, or why the window keeps its previous image. Never another
/// image: a target at the flip address with other attributes, one last drawn in an earlier
/// frame, one whose draws came through another (aliased) guest mapping, or one a refused op
/// wrote, is not presented.
fn display_target(
    targets: &[psvi_backend::render::lower::TargetSlot],
    fb: &crate::drive::FlipBuffer,
    frame: u32,
    tainted: impl Fn(u64) -> bool,
) -> Result<(u32, ash::vk::Format), &'static str> {
    let at_address = targets.iter().any(|t| {
        t.alive && t.aspects == psvi_record::aspect::COLOR && t.address == fb.address
    });
    if !at_address {
        return Err("not-rendered");
    }
    if !targets.iter().any(|t| is_display_buffer(t, fb)) {
        return Err("attributes-differ");
    }
    let Some((i, t)) = targets
        .iter()
        .enumerate()
        .filter(|(_, t)| t.defined && is_display_buffer(t, fb))
        .max_by_key(|(_, t)| t.last_frame)
    else {
        // Declared for this frame's draws but not yet defined on the device.
        return Err("not-rendered");
    };
    if t.last_frame != frame {
        return Err("stale");
    }
    if t.drawn_at != fb.address {
        return Err("aliased");
    }
    if tainted(fb.address) {
        return Err("incomplete");
    }
    Ok((i as u32, t.format))
}

/// Overdue diagnostics only (PNG, never the window): the display buffer whatever its state.
fn flip_target(
    r: &Renderer<'_>,
    fb: &crate::drive::FlipBuffer,
) -> Option<(u32, ash::vk::Format, bool)> {
    r.lower
        .targets
        .iter()
        .enumerate()
        .filter(|(_, t)| is_display_buffer(t, fb))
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
        // 8-bit unorm (the display buffers seen so far): bytes as stored, alpha opaque; the
        // same result as the generic decode below without its f32 round trip.
        F::R8G8B8A8_UNORM | F::R8G8B8A8_SRGB => {
            let mut out = bytes.get(..n * 4)?.to_vec();
            for p in out.chunks_exact_mut(4) {
                p[3] = 255;
            }
            Some(out)
        }
        F::B8G8R8A8_UNORM | F::B8G8R8A8_SRGB => {
            let mut out = bytes.get(..n * 4)?.to_vec();
            for p in out.chunks_exact_mut(4) {
                p.swap(0, 2);
                p[3] = 255;
            }
            Some(out)
        }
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

/// Colour formats that make a viewable picture (RGB(A), not two-channel or single-channel
/// targets such as motion vectors).
fn display_like(f: ash::vk::Format) -> bool {
    use ash::vk::Format as F;
    matches!(
        f,
        F::R8G8B8A8_UNORM
            | F::R8G8B8A8_SRGB
            | F::B8G8R8A8_UNORM
            | F::B8G8R8A8_SRGB
            | F::A2B10G10R10_UNORM_PACK32
            | F::A2R10G10B10_UNORM_PACK32
            | F::R16G16B16A16_SFLOAT
            | F::B10G11R11_UFLOAT_PACK32
    )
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

/// CPU time of the live render thread's steps (ns, cumulative), finer than resolve / lower /
/// flush. The `lower_*` fields partition `LiveStats::lower_ns`: each step's time excludes the
/// units submitted inside it, which count once, in `lower_submit` (and also in `flush_ns`, as
/// before: lower and flush overlap by exactly `lower_submit`); what no step covers is the rest.
/// `cpu_writes`, `calls_early` and `upfront` run between resolve and lower and were in no phase.
#[derive(Clone, Copy, Debug, Default, serde::Serialize)]
pub struct StepNs {
    /// apply_cpu_writes before resolve.
    pub cpu_writes: u64,
    /// request_calls_early / request_upfront after resolve.
    pub calls_early: u64,
    pub upfront: u64,
    /// learn_module_facts and the deferred-resolve writer sets of the segment.
    pub lower_facts: u64,
    /// The frame change: write-back, toggles, begin_frame, fault frame start, bookkeeping.
    pub lower_frame_change: u64,
    /// The segment's arena reservation before its first op.
    pub lower_reserve: u64,
    /// Deferred resolve: judging an op at its turn (re-resolves included).
    pub lower_settle: u64,
    /// lower_op (with a newer walk's reservation) for every op that renders.
    pub lower_op: u64,
    /// Ops refused at their turn (deferred resolve).
    pub lower_refuse: u64,
    /// Command-processor writes in the stream (applied or logged).
    pub lower_cp_write: u64,
    /// Flips in the stream.
    pub lower_flip: u64,
    /// Units submitted from inside lower (frame change, extent merges, full units).
    pub lower_submit: u64,
    /// Inside submit, outside flush_ns: the VRAM headroom check and the present after it.
    pub submit_vram_check: u64,
    pub submit_present: u64,
    /// Set while lower runs: submits then add to `lower_submit`.
    #[serde(skip)]
    pub in_lower: bool,
}

impl StepNs {
    /// The `lower_*` steps other than `lower_submit`.
    fn lower_parts(&self) -> [(&'static str, u64); 8] {
        [
            ("facts", self.lower_facts),
            ("frame_change", self.lower_frame_change),
            ("reserve", self.lower_reserve),
            ("settle", self.lower_settle),
            ("op", self.lower_op),
            ("refuse", self.lower_refuse),
            ("cp_write", self.lower_cp_write),
            ("flip", self.lower_flip),
        ]
    }
}

/// The PSVI-STEPS line: ms per flip of every step between two snapshots. `lower_ns` is the
/// lower phase's time over the interval; `rest` is the part of it no step covers.
fn steps_line(now_s: f64, cur: &StepNs, last: &StepNs, lower_ns: u64, flips: f64) -> String {
    let ms = |ns: u64| ns as f64 / 1e6 / flips;
    let parts = cur.lower_parts();
    let before = last.lower_parts();
    let mut covered = cur.lower_submit - last.lower_submit;
    let mut out = format!(
        "PSVI-STEPS t={now_s:.1} ms/flip cpu_writes={:.2} calls_early={:.2} upfront={:.2} | lower",
        ms(cur.cpu_writes - last.cpu_writes),
        ms(cur.calls_early - last.calls_early),
        ms(cur.upfront - last.upfront),
    );
    for ((name, now), (_, then)) in parts.iter().zip(before.iter()) {
        covered += now - then;
        out.push_str(&format!(" {name}={:.2}", ms(now - then)));
    }
    out.push_str(&format!(
        " submit={:.2} rest={:.2} | submit vram_check={:.2} present={:.2}",
        ms(cur.lower_submit - last.lower_submit),
        ms(lower_ns.saturating_sub(covered)),
        ms(cur.submit_vram_check - last.submit_vram_check),
        ms(cur.submit_present - last.submit_present),
    ));
    out
}

/// Runs `$body` and adds its time to `$self.stats.steps.$field`, less the units submitted
/// inside it (those count in `lower_submit`).
macro_rules! step {
    ($self:ident . $field:ident, $body:expr) => {{
        let t0 = Instant::now();
        let n0 = $self.stats.steps.lower_submit;
        let r = $body;
        let nested = $self.stats.steps.lower_submit - n0;
        $self.stats.steps.$field += (t0.elapsed().as_nanos() as u64).saturating_sub(nested);
        r
    }};
}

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
    /// The steps inside and around those phases (PSVI-STEPS line).
    pub steps: StepNs,
    pub vram_max_mib: u64,
    /// Times device-local use went over the VRAM headroom fraction and came back under it
    /// before a pause (fewer than VRAM_STOP_CHECKS submits in a row).
    pub vram_headroom_dips: u64,
    /// VRAM pauses (rendering refused new ops while over the headroom fraction).
    pub vram_pauses: u64,
    /// Time spent in VRAM pauses that ended (ms).
    pub vram_paused_ms: u64,
    /// Ops refused because rendering was paused for VRAM.
    pub ops_vram_paused: u64,
    pub cp_writes: u64,
    /// Command-processor writes with CPU-known data applied in stream order (memory overlay
    /// and arena) instead of being counted as GPU-written.
    pub cp_applied: u64,
    pub cp_applied_bytes: u64,
    /// Capture assist (offline): ops that did not render, ranges / bytes supplied from the
    /// capture, ranges unreadable there.
    pub assist_refused_ops: u64,
    pub assist_ranges: u64,
    pub assist_bytes: u64,
    pub assist_unreadable: u64,
    pub assist_over_budget: u64,
    /// Modules of resolve's live translation served to the store compiler.
    pub live_modules: u64,
    /// Ops refused for a module that needs host data PSVI does not write (ray query).
    pub ops_unsupported_module: u64,
    /// Ops refused because one of their modules ran over the wait probe (1 s) on the GPU
    /// before (`PSVI_RENDER_SLOW_MODULE_GUARD`).
    pub ops_slow_module: u64,
    /// Dispatches lowered with a uniform buffer fill fact (resolve).
    pub ops_fill: u64,
    /// Flips not presented: the display buffer was last rendered in an earlier frame / a
    /// refused op of this frame wrote it.
    pub flips_stale: u64,
    pub flips_incomplete: u64,
    /// Guarded indirect records read back after waited units: zeroed / clamped / out of
    /// range, the largest single launch, mesh groups launched.
    pub guard_zeroed: u64,
    pub guard_clamped: u64,
    pub guard_out_of_range: u64,
    pub guard_max_launch: u64,
    pub guard_mesh_groups: u64,
    /// Retirements of resolve's command-processor overlay.
    pub cp_overlay_retires: u64,
    /// Incomplete / stale display buffers shown after no complete frame for a while.
    pub flips_incomplete_shown: u64,
    /// Resolve derivation failures by kind, with the first examples.
    pub derive_no_mapping: u64,
    pub derive_unreadable_code: u64,
    pub derive_unsupported: u64,
    pub derive_examples: Vec<String>,
    /// Memory-identity maps installed.
    pub alias_maps: u64,
    /// Units submitted early because a segment's ranges merged or grew an arena extent.
    pub arena_merge_flushes: u64,
    /// Ops refused for a module the store lacks: what they were.
    pub no_module_examples: Vec<String>,
    /// Time waiting for each unit (PSVI_RENDER_SUBMIT_WAIT=1).
    pub submit_wait_ns: u64,
    /// CPU writes applied (arena refresh, cached textures, resolve's GPU-written set, heap
    /// tables): ranges and bytes.
    pub cpu_write_ranges: u64,
    pub cpu_write_bytes: u64,
    /// Deferred resolve (`PSVI_RENDER_GPU_DEPENDENT=defer`).
    pub defer: DeferStats,
}

/// Counters of the deferred resolve (cumulative).
#[derive(Clone, Debug, Default, serde::Serialize)]
pub struct DeferStats {
    /// GPU-dependent ops held for their producers.
    pub ops: u64,
    /// Of those: rendered after the re-resolve / dropped as zero work / refused.
    pub rendered: u64,
    pub zero_work: u64,
    pub refused: u64,
    pub refused_by: BTreeMap<&'static str, u64>,
    /// Rounds (bring back + resolve again) over all deferred ops.
    pub rounds: u64,
    /// GPU waits for the producers and their wall time.
    pub waits: u64,
    pub wait_ns: u64,
    /// Ranges read back from the arena and their bytes; bytes that differed from guest memory
    /// and were written back (guest memory, or the replay's overlay).
    pub readback_ranges: u64,
    pub readback_bytes: u64,
    pub written_back_bytes: u64,
    /// Ops resolved again and the time it took.
    pub reresolved_ops: u64,
    pub reresolve_ns: u64,
    /// Bring-back batches (one submit + wait + readback each) and the deferred ops they
    /// resolved again.
    pub batches: u64,
    pub batched_ops: u64,
    /// Arena readbacks (one GPU copy + one wait each; one per batch with arena pieces).
    pub readbacks: u64,
    /// Later ops kept out of a batch because an op between (the deferred op included) writes
    /// what they load (they are deferred at their own turn).
    pub batch_skipped_writer_between: u64,
    /// Walks resolve flagged GPU-dependent that, judged at their op's turn against the
    /// GPU-written set of that point of the stream, loaded nothing GPU-written and nothing
    /// that changed since they were made: rendered as they are (no bring-back, no re-resolve).
    pub flag_cleared: u64,
    /// Ops lowered from a walk made ahead of their turn (in an earlier op's batch) that was
    /// still valid at their turn: no wait of their own.
    pub ahead: u64,
    /// Deferred ops resolve had NOT flagged: a command-processor write of the same segment or
    /// an earlier op lowered from a newer walk writes what they load, or bytes they loaded
    /// were brought back after their walk.
    pub unflagged: u64,
    /// Rounds whose walk was stale (guest bytes it loaded changed since it was made).
    pub stale_walks: u64,
    /// Pieces of later ops left out of a batch's bring-back because they could not be read
    /// back (their op decides at its own turn).
    pub batch_pieces_skipped: u64,
    /// Pieces whose last writers rendered in an earlier frame (untainted arena bytes) brought
    /// back.
    pub earlier_frame_pieces: u64,
    /// Refused writes left out of the GPU-written set at frame ends (`refused_to_forget`):
    /// ranges, bytes.
    pub refused_forgotten: u64,
    pub refused_forgotten_bytes: u64,
    /// Pieces whose last writers rendered in an earlier frame but no arena extent holds a byte
    /// of them (the extent was dropped: a transient extent, an emptied extent region) and no
    /// rendered op of this or the previous frame wrote them: taken from guest memory
    /// ([`crate::defer_deps::lost_earlier`]); pieces, bytes.
    pub earlier_from_guest: u64,
    pub earlier_from_guest_bytes: u64,
    /// Time copying resolve's GPU-written set before each segment's resolve (the start of the
    /// stream-ordered set the walks are judged against).
    pub pre_clone_ns: u64,
    /// Frame-end write-back (`PSVI_RENDER_FRAME_WRITEBACK=1`): ranges / bytes read / written.
    pub frame_wb_ranges: u64,
    pub frame_wb_bytes: u64,
    pub frame_wb_written: u64,
    pub frame_wb_ns: u64,
    /// First examples of refusals with the op and range.
    pub examples: Vec<String>,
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
    /// Not the flipped buffer: `PSVI_RENDER_FLIP_FALLBACK=1` read back another target.
    fallback: Option<u64>,
    /// Shown although not complete ("stale" / "incomplete"): no complete frame for a while.
    partial: Option<&'static str>,
    /// The flipped display buffer: index and guest address (PSVI_PRESENT_TRACE).
    buffer_index: i32,
    buffer_address: u64,
    /// GPU present path: the presenter slot the unit's readback goes into (`None`: the CPU
    /// path). Dropped unused, it is released.
    gpu: Option<psvi_window::GpuSlot>,
}

/// The live renderer (one per drive-mode run, on the scan thread).
pub struct LiveRender<'s> {
    ctx: &'s psvi_vk::Context,
    host: Arc<DriveHost>,
    intake: Arc<Intake>,
    mem: Arc<LiveMemory>,
    log: HostLog,
    /// Module ids of page-table writing stages whose facts were unknown, logged once each
    /// (capped; the `no_facts` refusals' modules).
    facts_unknown_logged: HashSet<u64>,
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
    /// The VRAM headroom pause/resume gate (checked before each submit, and while paused
    /// every VRAM_PAUSE_POLL from the op stream).
    vram_headroom: VramHeadroom,
    /// When the gate last read the budget.
    vram_polled: Instant,
    pub stats: LiveStats,
    last: (LiveStats, BTreeMap<&'static str, u64>, psvi_backend::render::RenderStats, PipeStats),
    /// Texture-cache upload counters and the queue's submit cleanup at the last report line.
    last_upload: (psvi_backend::render::heap::UploadTimes, psvi_vk::CollectStats),
    /// Seq of the event the walker guard reads memory for (live hosts ignore it).
    guard_seq: Arc<AtomicU64>,
    /// This frame: canonical write ranges of ops that did not render (refused, not compiled,
    /// upstream-missing), whether one of them wrote through the page table, write ranges of
    /// rendered ops, command-processor writes.
    unrendered: crate::defer_deps::WriteList,
    unrendered_all: bool,
    /// `PSVI_DIAG_PTW` lines logged so far (at most [`DIAG_PTW_LINES`]).
    diag_ptw_lines: u32,
    /// write_back is writing bytes read back from the arena (no arena refresh).
    from_gpu: bool,
    /// PSVI_RENDER_SUBMIT_WAIT=1: wait for every unit after its submit.
    submit_wait: bool,
    /// CPU writes are applied up to this intake event.
    writes_seq: u64,
    /// PSVI_RENDER_CPU_WRITES=0: the memory's CPU-write source is ignored (diagnostics).
    cpu_writes_off: bool,
    /// PSVI_DIAG_CPU_WRITES=1: the `cpu_writes` step's breakdown (`PSVI-CPUW`).
    cpu_write_steps: Option<crate::cpu_write_diag::CpuWriteSteps>,
    rendered_writes: crate::defer_deps::WriteList,
    /// Stream position (write sequence number) of each `rendered_writes` entry.
    rendered_seq: Vec<u64>,
    write_seq: u64,
    cp_frame: crate::defer_deps::WriteList,
    /// This frame's command-processor writes in stream order with what they store (`None`:
    /// not known on the CPU: GPU clock, GDS).
    cp_log: Vec<CpWrite>,
    /// Call programs emitted live (feature `call-link-emit`).
    calls: crate::callprog::CallPrograms,
    /// Shader registrations by code address (call-program code).
    shader_maps: HashMap<u64, ShaderMapping>,
    profile: psvi_shader::HostProfile,
    /// The live image-heap slot's shared state (`PSVI_RENDER_HEAP=1`) and the mirror batch.
    heap: Option<std::rc::Rc<RefCell<crate::heap::HeapShared>>>,
    heap_batch: u64,
    /// Mirror element index -> the renderer's key (released elements become eviction
    /// candidates in the renderer's residency).
    heap_index_key: HashMap<u32, psvi_backend::render::HeapKey>,
    /// Mirror elements whose slots moved to a new element because the renderer re-admitted
    /// their key under a render target (`crate::heap::readmit`).
    heap_readmit_moved: u64,
    /// `PSVI_RENDER_ORACLE=<dir>` (offline replay only): stages checked against the
    /// reference's snapshots before lowering.
    oracle: Option<crate::oracle_guard::OracleGuard>,
    /// The op being lowered is a re-resolve of the deferred resolve.
    cur_deferred: bool,
    /// `PSVI_RENDER_CAPTURE_ASSIST=<call frame 0>[,<call frame 1>...]` with
    /// `PSVI_FFI_REPLAY_CAPTURE` (offline replay only, a crutch for pictures): the buffer
    /// writes of every op that did not render are supplied from the capture's memory at that
    /// call (the frame's write-back) instead of tainting later readers. Storage images and
    /// page-table writes stay tainted.
    capture_assist: Option<(psvi_capture::Capture, Vec<u32>)>,
    /// Ranges the capture assist supplied in this frame.
    assist_frame: Vec<(u64, u64)>,
    /// With PSVI_RENDER_TRACE_ORD: rendered writes of the frame with (tag, oracle ordinal).
    writer_log: Vec<(u64, u64, u64, Option<u64>)>,
    /// Guard refusals in the open unit: (descriptor guard, oracle guard) totals at its start.
    unit_guard_base: (u64, u64),
    /// DCC facts of the colour targets passed to the renderer (PSVI_RENDER_DCC_FACTS=0: none).
    dcc_facts: bool,
    /// When the last complete display buffer was queued for presentation.
    last_complete: Instant,
    /// PSVI_PRESENT_TRACE=1: one line per title flip (presented or not).
    present_trace: Option<crate::present_trace::PresentTrace>,
    /// PSVI_PRESENT_GPU: the window's GPU present path and its counters.
    gpu_present: crate::present_gpu::GpuPresent,
    /// Page faults of the shaders' device-address reads ([`crate::live_faults`]).
    faults: crate::live_faults::LiveFaults,
    /// Resolve's command-processor overlay (PSVI_RESOLVE_CP_OVERLAY=1): (unit value, last
    /// segment seq of the unit) of flushed units; the segment seen complete at the previous
    /// segment call (retired one call later: the drive loop has applied its host writes by then).
    cp_retire: std::collections::VecDeque<(u64, u32)>,
    cp_retire_next: Option<u32>,
    last_seg: u32,
    /// `PSVI_RENDER_PASS_BUFFERS=<trace dir>` with PSVI_RENDER_ORACLE (offline): after the last
    /// op of every golden pass with recorded GPU-written buffers, the unit is submitted and
    /// waited for and the pass's ranges are compared with the arena (`[pass-buffers]` lines).
    pass_buffers: Option<PassBuffers>,
    /// PSVI_RENDER_TOGGLE_FILE: switches re-read at frame changes (one run, several arms):
    /// lines `dcc=0|1`, `precise=0|1`; (path, last contents).
    toggles: Option<(std::path::PathBuf, String)>,
    /// Deferred resolve: write ranges of the segment's draws/dispatches in their first walk
    /// (a hint for batching).
    seg_writers: crate::defer_deps::SegWriters,
    /// The GPU-written set as of the op being lowered (`crate::defer_deps`): resolve's set from
    /// before the open segment's resolve, plus the writes of every op lowered since (from the
    /// walk the lowering used), plus command-processor writes reached, minus bring-backs.
    /// `Some` while a segment with draws/dispatches is lowered; it replaces resolve's set at
    /// the segment's end.
    now: Option<psvi_resolve::dirty::GpuDirty>,
    /// Guest bytes changed while the open segment is lowered (bring-backs, applied
    /// command-processor data): walks made before are stale where they loaded them.
    seg_changed: crate::defer_deps::Changed,
    /// Something entered the GPU-written set that the segment's first walks did not know (a
    /// command-processor write of the segment, the writes of an op lowered from a newer walk):
    /// walks resolve left unflagged are judged too from here on.
    seg_late: bool,
    /// Lengths of `cp_frame` / `cp_log` after the last draw/dispatch (writes after it belong
    /// to the frame that follows when the frame changes).
    cp_mark: (usize, usize),
    /// Bring-back rounds per deferred op (`PSVI_RENDER_DEFER_ROUNDS`, default 4).
    defer_rounds: u32,
    /// `PSVI_RENDER_TRACE_TAG=<op tags, comma separated>`: the deferral of those ops on stderr.
    trace_tags: Vec<u64>,
    /// The piece the last deferral failed on (for the refusal's example line).
    defer_piece: Option<(u64, u64)>,
    /// `PSVI_DIAG_ROOTS=1`: roots of the frame's refusal chains ([`crate::diag_roots`]).
    roots: Option<crate::diag_roots::Roots>,
    /// `PSVI_RENDER_TEX_SOURCES=1`: sampled textures per frame that neither a seed nor PSVI's
    /// rendering supply ([`crate::tex_sources`]).
    tex_sources: Option<crate::tex_sources::TexSources>,
    /// With [`Self::tex_sources`]: the last op whose resolved write accesses covered each range
    /// (start -> (end, usage, frame, rendered, tag)).
    tex_writers: BTreeMap<u64, (u64, &'static str, u32, bool, u64)>,
    /// The cause of the deferral refusal being recorded (for [`Self::roots`]).
    defer_cause: Option<crate::diag_roots::Cause>,
    /// Frame lines of [`Self::roots`] logged so far (at most 600).
    roots_lines: u32,
    /// Whether the last op [`Self::note_writes`] took note of rendered (`None`: none since the
    /// mark before the op).
    last_noted: Option<bool>,
    /// This frame: the walk writes of ops that did not render, which entered the GPU-written
    /// set ([`crate::defer_deps::refused_to_forget`] at the frame end).
    refused_dirty: Vec<(u64, u64)>,
    /// [`Self::refused_dirty`] leaves the set at frame ends (default on; off with
    /// `PSVI_RENDER_REFUSED_FORGET=0` unless `PSVI_RENDER_CHAIN_EXPIRE=1`).
    refused_forget: bool,
    /// The previous frame's rendered write ranges (merged): an earlier frame's piece no extent
    /// holds is refused only when they cover it ([`crate::defer_deps::lost_earlier`]).
    prev_rendered: Vec<(u64, u64)>,
    /// Modules a "still running" hang report found running (`PSVI_RENDER_SLOW_MODULE_GUARD`,
    /// default on, `0` off): ops using them are refused from then on.
    slow_modules: HashSet<u64>,
    slow_guard: bool,
    /// `PSVI_RENDER_TRACE_MODULE=<hex module ids>[:N]`: the first N (default 2) ops using one of
    /// them log their small buffer reads (guest memory, the arena's copy, write cover, pending
    /// refresh, GPU-written set) before they are lowered ([`Self::trace_module_inputs`]).
    trace_modules: HashSet<u64>,
    trace_modules_left: u32,
    /// Indirect thread-dimension dispatches take their arguments from the GPU's bytes
    /// ([`Self::thread_dims_from_gpu`]); `PSVI_RENDER_THREAD_DIMS=guest` reads guest memory.
    dims_from_gpu: bool,
    /// Indirect thread-dimension ops whose argument words lie in no arena extent: guest memory
    /// is read without the submit and wait (the readback would find nothing either).
    dims_no_extent: u64,
    /// Submit-and-wait round trips made for thread dimensions ([`Self::thread_dims_from_gpu`]):
    /// one per op with `PSVI_RENDER_THREAD_DIMS=arena`, none for ops the GPU feeds (`device`).
    dims_readbacks: u64,
    /// Indirect thread-dimension ops still to be described in the log (`PSVI_RENDER_DIAG_DIMS=<n>`
    /// with `device`: whether the GPU feeds the op, its modules' extent facts, how it was lowered).
    dims_diag_left: u32,
    /// The next submitted unit holds a traced op: its submit-to-completion wait is logged.
    trace_time_next: bool,
    /// Small uniform buffers outside the CPU-write cover, re-read when their bytes changed
    /// ([`crate::ubo_recheck`]; `None`: off, or the arena is per frame).
    ubo_recheck: Option<crate::ubo_recheck::UboRecheck>,
}

/// Golden per-pass GPU-written buffer ranges (offline ground truth).
struct PassBuffers {
    trace: psvi_trace::Trace,
    /// Indices into the trace's pass buffers, by last op ascending; `next` is the first not
    /// yet compared.
    order: Vec<usize>,
    next: usize,
    /// Oracle ordinals of the ops that rendered (not refused) so far.
    rendered: std::collections::HashSet<u64>,
    /// Ranges compared / matching / differing over the run.
    compared: u64,
    matching: u64,
    differing: u64,
    first: Option<String>,
}

impl PassBuffers {
    fn open(dir: &std::path::Path) -> Result<Self, String> {
        let trace = psvi_trace::Trace::open(dir).map_err(|e| format!("PSVI_RENDER_PASS_BUFFERS {}: {e}", dir.display()))?;
        let pb = trace.gold().pass_buffers();
        let mut order: Vec<usize> = (0..pb.len()).filter(|&i| pb[i].last_op >= pb[i].first_op).collect();
        order.sort_by_key(|&i| pb[i].last_op);
        eprintln!("[pass-buffers] {} passes with recorded GPU-written buffers", order.len());
        if std::env::var_os("PSVI_RENDER_ORACLE").is_none() {
            eprintln!("[pass-buffers] PSVI_RENDER_ORACLE is not set: without oracle ordinals no pass boundary is seen and nothing is compared");
        }
        Ok(Self {
            trace,
            order,
            next: 0,
            rendered: Default::default(),
            compared: 0,
            matching: 0,
            differing: 0,
            first: None,
        })
    }
}

/// A command-processor write of the frame (deferred resolve replays it).
struct CpWrite {
    seq: u64,
    dst: u64,
    end: u64,
    data: Option<Vec<u8>>,
    src: Option<u64>,
}

/// A segment's draws/dispatches resolved again from one op on (deferred resolve).
struct Alt {
    seg: ResolvedSegment,
    /// Scan op index -> (op index in `seg`, the new walk). Re-resolved ops missing here were
    /// zero work in the new walk.
    at: HashMap<u32, (usize, Walk)>,
    /// Scan op index -> the new walk's uniform buffer fill ([`buffer_fill`]).
    fills: HashMap<u32, Option<(u64, u64, u32)>>,
}

/// The uniform buffer fill resolve proved for a dispatch (the reference consumes it instead of
/// executing it; the renderer still executes it and uses the fact for its depth/stencil plane
/// bookkeeping), as the render replay passes it: buffer kind only (the stencil-image kind is
/// not consumed yet). Fills the reference executes after its texture-cache checks are passed
/// too (harmless: the dispatch runs either way).
fn buffer_fill(f: Option<psvi_resolve::fill::ComputeFill>) -> Option<(u64, u64, u32)> {
    f.filter(|f| f.kind == psvi_resolve::fill::FillKind::Buffer)
        .map(|f| (f.base, f.bytes, f.value))
}

/// The newest walk of an op resolved again: (alt index, op index in its segment), or None when
/// that walk had no work for it.
type Newest = HashMap<u32, Option<(usize, usize)>>;

/// How a draw/dispatch came out of the deferred resolve at its turn.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Settled {
    /// Its walk is what the CPU sees at this point of the stream: nothing was done.
    AsIs,
    /// It was held (producers brought back and/or resolved again): render its newest walk.
    Deferred,
    /// Zero work in its newest walk.
    Zero,
}

/// Rounds of bring-back + resolve-again per deferred op before it is refused (default of
/// `PSVI_RENDER_DEFER_ROUNDS`).
const DEFER_ROUNDS: u32 = 4;

/// Canonical write ranges of an op (`[start, end)`) into `out`; true if it writes through the
/// page table (anywhere).
fn op_writes(seg: &ResolvedSegment, w: &ShaderWork, out: &mut Vec<(u64, u64)>) -> bool {
    use psvi_ir::resolved::AccessUsage as U;
    let first = w.accesses.start as usize;
    let mut all = false;
    for (i, a) in seg.op_accesses(w).iter().enumerate() {
        if !a.write {
            continue;
        }
        match a.usage {
            U::PageTable => all = true,
            U::ImageHeap => {}
            _ => psvi_backend::render::lower::access_pieces(seg, w, first + i, a, |lo, hi| out.push((lo, hi))),
        }
    }
    all
}

/// Records refused op `tag` in `roots` from `defer_cause` (deferred resolve) or
/// `lower.last_refusal` (lowering / host refusals). Returns a `DIAG-ROOTS example:` line when
/// this is one of the first examples for a new original root reason.
fn record_refused_root(
    roots: &mut crate::diag_roots::Roots,
    lower: &mut psvi_backend::render::Lowering,
    tag: u64,
    defer_cause: Option<crate::diag_roots::Cause>,
    seg: &ResolvedSegment,
    w: &ShaderWork,
) -> Option<String> {
    use crate::diag_roots::{Cause, reason_key};
    use psvi_backend::render::Refusal;
    let last = lower.last_refusal.take().filter(|(t, _)| *t == tag).map(|x| x.1);
    let mut example = None;
    let cause = match (defer_cause, last) {
        (Some(c), _) => c,
        (None, Some(Refusal::Upstream(t))) => Cause::Tag(t),
        (None, Some(Refusal::Carried(t))) => Cause::Carried(t, "upstream-carried"),
        (None, Some(r)) => {
            let raw = r.to_string();
            let key = reason_key(&raw);
            if roots.wants_example(&key) {
                example = Some(format!("DIAG-ROOTS example: op {tag}: {raw}"));
            }
            Cause::Own(key)
        }
        (None, None) => Cause::Own("refused (reason not recorded)".into()),
    };
    let mut writes = Vec::new();
    let all = op_writes(seg, w, &mut writes) && lower.writes_anywhere(seg, w);
    roots.refused(tag, cause, &writes, all);
    example
}

fn hits(list: &[(u64, u64)], lo: u64, hi: u64) -> bool {
    list.iter().any(|&(a, b)| a < hi && lo < b)
}

/// `PSVI_RENDER_TRACE_MODULE`: `<hex id>,<hex id>..[:N]` -> (ids, N; default 2, at most 16).
fn parse_trace_modules(v: &str) -> (HashSet<u64>, u32) {
    let (ids, n) = match v.rsplit_once(':') {
        Some((ids, n)) => (ids, n.trim().parse::<u32>().unwrap_or(2)),
        None => (v, 2),
    };
    let set: HashSet<u64> = ids
        .split(',')
        .filter_map(|x| u64::from_str_radix(x.trim().trim_start_matches("0x"), 16).ok())
        .collect();
    (set, n.min(16))
}

/// Little-endian dwords as hex (diagnostics).
fn hex_words(v: &[u8]) -> String {
    v.chunks_exact(4)
        .map(|c| format!("{:08x}", u32::from_le_bytes([c[0], c[1], c[2], c[3]])))
        .collect::<Vec<_>>()
        .join(" ")
}

/// `[lo, hi)` lies inside the union of `list`.
fn covered(list: &[(u64, u64)], lo: u64, hi: u64) -> bool {
    let mut v: Vec<(u64, u64)> = list.iter().copied().filter(|&(a, b)| a < hi && lo < b).collect();
    v.sort_unstable();
    let mut at = lo;
    for (a, b) in v {
        if a > at {
            return false;
        }
        at = at.max(b);
        if at >= hi {
            return true;
        }
    }
    at >= hi
}

/// The GPU's bytes among the arena copies of one range: all equal -> those; else the one value
/// that differs from guest memory (the copies that kept their copy-time bytes saw no GPU
/// write); else unknown.
fn pick_copy(copies: Vec<Vec<u8>>, guest: Option<&[u8]>) -> Option<Vec<u8>> {
    let first = copies.first()?;
    if copies.iter().all(|c| c == first) {
        return copies.into_iter().next();
    }
    let guest = guest?;
    let mut changed = copies.iter().filter(|c| c.as_slice() != guest);
    let one = changed.next()?;
    if changed.all(|c| c == one) {
        Some(one.clone())
    } else {
        None
    }
}

/// The device-local memory the VRAM headroom pause takes as this process's room (bytes;
/// `PSVI_RENDER_VRAM_FRACTION` of it): the driver's budget (`VK_EXT_memory_budget`), unless it
/// is below the process's own `usage`, then the heaps' `size`.
///
/// The budget is an estimate that includes the memory the process already holds. RADV reports
/// it as that usage plus the VRAM still free, so it is never below the usage and the stop is
/// unchanged there. WDDM lowers it when the OS or other processes ask for memory (budget
/// 5072 MiB at a usage of 5738 MiB on a 16 GiB RTX 5080 with most of it free): that asks the
/// process to give memory back, the OS demotes allocations to system memory if it does not, and
/// it says nothing about how much VRAM is left.
fn vram_room(usage: u64, budget: u64, size: u64) -> u64 {
    if budget >= usage { budget } else { size }
}

/// Device-local bytes the image heap's textures may take (`HeapDevice::vram_budget`; textures
/// created beyond it go to host memory, as in the render replay): the heap textures already
/// device-local (`heap_vram`) plus what is left of `frac` of the process's VRAM `room` at its
/// `usage` (`frac` below the headroom pause's fraction, so heap growth alone never trips it);
/// `fixed` (`PSVI_RENDER_HEAP_VRAM_MIB` in bytes) replaces the derived value. Never 0 (0 means
/// "no limit" to the heap): no room left gives 1 byte, every new texture in host memory.
/// The l2_ghost1 run (heap on, every heap texture device-local) reached 10.1 GiB of 16.
fn heap_vram_cap(heap_vram: u64, usage: u64, room: u64, frac: f64, fixed: Option<u64>) -> u64 {
    if let Some(f) = fixed {
        return f.max(1);
    }
    let allowed = (room as f64 * frac) as u64;
    heap_vram.saturating_add(allowed.saturating_sub(usage)).max(1)
}

/// Device memory by class for the status line (bytes).
#[derive(Default)]
struct VramBy {
    heap: u64,
    cache: u64,
    cache_host: u64,
    frame_tex: u64,
    by: psvi_backend::render::device::MemoryByClass,
}

/// Default share of the VRAM room the image heap's and the texture cache's device-local images
/// may fill the process's usage up to (`PSVI_RENDER_HEAP_VRAM_FRACTION`,
/// `PSVI_RENDER_TEXCACHE_VRAM_FRACTION`); later images go to host memory. 0.55 keeps the
/// steady usage (arena, heap, caches, page table, targets) near 60% of the room on a 16 GiB
/// card, under the resume line (0.70) and under the pause line (0.75) also through a budget
/// dip of 15% (l2_texcache1 settled at 69% with 0.6 and a 4 GiB arena, and paused at the
/// first dip).
const VRAM_CACHE_FRACTION: f64 = 0.55;

/// Bytes the texture cache's images may hold together before the least recently bound ones
/// are evicted (`Lowering::cache_budget`): `fixed` (`PSVI_RENDER_TEXCACHE_MIB`, 0 = no cap),
/// else a tenth of the VRAM `room`, at least 256 MiB (nothing known yet: no cap).
fn texcache_budget(room: u64, fixed: Option<u64>) -> u64 {
    match fixed {
        Some(f) => f,
        None if room == 0 => 0,
        None => (room / 10).max(256 << 20),
    }
}

/// Readings in a row over the fraction before rendering pauses, and under the resume line
/// before it resumes. The check runs once per submit (a unit of at most `PSVI_RENDER_UNIT_OPS`,
/// 64 ops by default, or a frame change) and, while paused, every [`VRAM_PAUSE_POLL`] from the
/// op stream, so 3 is two submits after the first reading over the fraction.
const VRAM_STOP_CHECKS: u32 = 3;

/// Free-VRAM heap budget: `used` (heap bytes admitted) plus what is free under `limit` at
/// `usage`, less the admitted bytes not created on the device yet (`used - created`, not in
/// `usage`). Never below `used` (nothing admitted is taken back here).
fn heap_budget_auto(used: u64, created: u64, usage: u64, limit: u64) -> u64 {
    let pending = used.saturating_sub(created);
    used + limit.saturating_sub(usage).saturating_sub(pending)
}
/// Hysteresis: rendering resumes only under the pause fraction minus this.
const VRAM_RESUME_GAP: f64 = 0.05;
/// Shortest time between two pause/resume transitions: the pause never flaps faster.
const VRAM_MIN_DWELL: Duration = Duration::from_secs(1);
/// Default of `PSVI_RENDER_VRAM_STOP_SECONDS`: how long the process's own usage may stay over
/// the fraction of the LARGEST room seen in the run (runaway growth, not a budget dip) before
/// rendering stops for good.
const VRAM_RUNAWAY_SECS: u64 = 10;
/// While paused, the op stream reads the budget at most this often (no submit runs then).
const VRAM_PAUSE_POLL: Duration = Duration::from_millis(100);

/// What [`VramHeadroom::check`] decided for one reading.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum HeadroomVerdict {
    /// Rendering, under the fraction, no dip ended.
    Under,
    /// Rendering, over the fraction, not yet [`VRAM_STOP_CHECKS`] times in a row (or the last
    /// resume is younger than [`VRAM_MIN_DWELL`]).
    Over,
    /// Back under the fraction after this many readings over it: a dip, counted, no pause.
    Dip(u32),
    /// Over the fraction [`VRAM_STOP_CHECKS`] times in a row: pause (new GPU work refused).
    Pause,
    /// Paused and not yet under the resume line long enough.
    Paused,
    /// Under the resume line [`VRAM_STOP_CHECKS`] times in a row: rendering resumes after a
    /// pause of this long.
    Resume(Duration),
    /// The process's own usage stayed over the fraction of the largest room seen for the
    /// runaway time: stop rendering for good.
    Stop,
}

/// The VRAM headroom gate. The driver's budget moves with other processes (l2_texcache1: the
/// budget fell from 14,780 to 12,736 MiB for a few checks while PSVI stayed at 10,259 MiB, and
/// the old stop ended rendering for the rest of the run), so a usage over the fraction of the
/// room PAUSES rendering (ops refused, frames keep flowing) and rendering resumes when the
/// usage is back under `fraction - VRAM_RESUME_GAP` for [`VRAM_STOP_CHECKS`] readings;
/// transitions are at least [`VRAM_MIN_DWELL`] apart. Runaway growth of the process's own
/// usage (over the fraction even of the largest room seen, so the budget did not merely dip)
/// for `runaway` stops for good.
#[derive(Clone, Copy, Debug)]
struct VramHeadroom {
    /// Readings over the fraction in a row while rendering.
    run: u32,
    /// Readings under the resume line in a row while paused.
    under: u32,
    /// Dips so far: runs over the fraction that ended before a pause.
    dips: u64,
    /// Pauses so far.
    pauses: u64,
    /// Since when rendering is paused.
    paused_since: Option<Instant>,
    /// The last pause or resume.
    last_change: Option<Instant>,
    /// Since when the usage is over the fraction of `peak_room`.
    runaway_since: Option<Instant>,
    /// The largest room seen in the run.
    peak_room: u64,
    /// How long runaway growth may last before the stop.
    runaway: Duration,
}

impl VramHeadroom {
    fn new(runaway: Duration) -> Self {
        Self {
            run: 0,
            under: 0,
            dips: 0,
            pauses: 0,
            paused_since: None,
            last_change: None,
            runaway_since: None,
            peak_room: 0,
            runaway,
        }
    }

    fn paused(&self) -> bool {
        self.paused_since.is_some()
    }

    /// One reading: the process's device-local `usage`, its `room` ([`vram_room`]) and the
    /// pause fraction, at `now`.
    fn check(&mut self, now: Instant, usage: u64, room: u64, frac: f64) -> HeadroomVerdict {
        self.peak_room = self.peak_room.max(room);
        let above = |f: f64, r: u64| r > 0 && usage as f64 > r as f64 * f;
        if above(frac, self.peak_room) {
            let since = *self.runaway_since.get_or_insert(now);
            if now.saturating_duration_since(since) >= self.runaway {
                return HeadroomVerdict::Stop;
            }
        } else {
            self.runaway_since = None;
        }
        let dwell = self
            .last_change
            .is_none_or(|t| now.saturating_duration_since(t) >= VRAM_MIN_DWELL);
        match self.paused_since {
            None if above(frac, room) => {
                self.run += 1;
                if self.run >= VRAM_STOP_CHECKS && dwell {
                    self.run = 0;
                    self.under = 0;
                    self.paused_since = Some(now);
                    self.last_change = Some(now);
                    self.pauses += 1;
                    HeadroomVerdict::Pause
                } else {
                    HeadroomVerdict::Over
                }
            }
            None if self.run > 0 => {
                let run = std::mem::take(&mut self.run);
                self.dips += 1;
                HeadroomVerdict::Dip(run)
            }
            None => HeadroomVerdict::Under,
            Some(since) => {
                let resume_line = frac - VRAM_RESUME_GAP;
                if room > 0 && (usage as f64) < room as f64 * resume_line {
                    self.under += 1;
                    if self.under >= VRAM_STOP_CHECKS && dwell {
                        self.under = 0;
                        self.paused_since = None;
                        self.last_change = Some(now);
                        HeadroomVerdict::Resume(now.saturating_duration_since(since))
                    } else {
                        HeadroomVerdict::Paused
                    }
                } else {
                    self.under = 0;
                    HeadroomVerdict::Paused
                }
            }
        }
    }
}

/// Sorted, merged copy of `[start, end)` ranges.
fn merged(mut v: Vec<(u64, u64)>) -> Vec<(u64, u64)> {
    v.sort_unstable();
    let mut out: Vec<(u64, u64)> = Vec::with_capacity(v.len());
    for (a, b) in v {
        match out.last_mut() {
            Some(l) if a <= l.1 => l.1 = l.1.max(b),
            _ => out.push((a, b)),
        }
    }
    out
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
        calls: crate::callprog::CallPrograms,
        heap_cap: u32,
    ) -> Result<Self, String> {
        // Indirect thread-dimension dispatches as the reference renders them (its command
        // processor reads the arguments and dispatches directly; only that direct variant
        // exists in the store): resolve reads the arguments (GPU-written ones make the walk
        // GPU-dependent: deferred), the renderer dispatches directly.
        // PSVI_RENDER_THREAD_DIMS=gpu keeps them indirect (their variant needs a live translation);
        // `arena` (the default) reads the GPU's words back first, `guest` guest memory;
        // `device` keeps them indirect too, the GPU turning the thread counts into the dispatch
        // with no host wait (modules translated with KYTY_GPU_INDIRECT_THREAD_DIM=1; ops whose
        // module has no extent binding get the `arena` readback)
        // (psvi_backend::render::ThreadDimsSource, shared with the offline replay).
        let dims_src = psvi_backend::render::ThreadDimsSource::from_env();
        let dims_cpu = dims_src.direct();
        let dry = std::env::var("PSVI_RENDER_DRY").as_deref() == Ok("1");
        let dry_render = dry && std::env::var("PSVI_RENDER_DRY_GPU_DEP").as_deref() == Ok("render");
        let mut cfg = cfg;
        if dry_render {
            cfg.defer = false;
        }
        // The host facts of the rendering device, by the reference's rules (subgroup sizes,
        // shared memory, task shaders off AMD, mesh limits, viewport/framebuffer limits, the
        // Z16+S8 and 4_4_4_4 fallbacks): the program keys select the variants the reference
        // compiles on this device.
        let host_cfg = psvi_resolve::derive::HostConfig {
            cpu_reads_thread_dimension_args: dims_cpu,
            ..psvi_resolve::derive::HostConfig::for_device(&crate::hostfacts::host_device(ctx))
        };
        log.line(&format!(
            "PSVI-RENDER: host facts (device {:#06x}): {}",
            ctx.caps().vendor_id,
            host_cfg.summary()
        ));
        let mut resolve = ResolveStage::new(programs, host_cfg)
            .map_err(|e| format!("resolve stage: {e}"))?;
        resolve.threads = cfg.resolve_threads.max(1);
        // Drive mode walks with the Rust walker unless PSVI_WALK says otherwise: it reads its
        // walk programs from the walk cache (no C plan load on a first sight) and matched the C
        // walker on every stage of the gold captures (walk_verify: 0 differences).
        if std::env::var_os("PSVI_WALK").is_none() {
            resolve.walk = psvi_resolve::rwalk::WalkMode::Rust;
        }
        log.line(&format!("PSVI-RENDER: walker {:?} (PSVI_WALK=c|rust|verify)", resolve.walk));
        // Live translations are lowered for the Rust walker on the translator pool, not by
        // their first walk on a resolve worker.
        resolve
            .programs()
            .live()
            .set_lower_in_jobs(resolve.walk != psvi_resolve::rwalk::WalkMode::C);
        resolve.direct_reads = false;
        // The deferred resolve judges every walk itself: it needs all loads and writes.
        resolve.keep_walk = cfg.defer;
        let mut device = DeviceHalf::new(
            ctx,
            DeviceConfig {
                arena_bytes: cfg.arena_mib << 20,
                presubmit_log: Some(cfg.out.join("presubmit.log")),
                presubmit_ops: std::env::var("PSVI_RENDER_PRESUBMIT_OPS").as_deref() != Ok("0"),
                // NVIDIA with Resizable BAR places `Upload` buffers in VRAM (memory type 4
                // spans the VRAM heap): PSVI_RENDER_STAGING_SYSTEM_RAM=1 moves the one-shot
                // staging buffers, PSVI_RENDER_ARENA_SYSTEM_RAM=1 the upload arena and the
                // page table to system RAM. Default off (RADV unchanged).
                staging_system_ram: std::env::var("PSVI_RENDER_STAGING_SYSTEM_RAM").as_deref() == Ok("1"),
                arena_system_ram: std::env::var("PSVI_RENDER_ARENA_SYSTEM_RAM").as_deref() == Ok("1"),
                record: psvi_record::RecordConfig {
                    threads: cfg.record_threads.max(1),
                    split_draws: 256,
                    breadcrumbs: true,
                    // Per-node GPU time, [gpu-time] lines with every report (PSVI_GPU_TIME=1).
                    timing: std::env::var("PSVI_GPU_TIME").as_deref() == Ok("1"),
                    submit: true,
                },
                ..Default::default()
            },
        )
        .map_err(|e| format!("device half: {e}"))?;
        let heap = if cfg.heap {
            let (gpu, mirror) = crate::heap::create(ctx, heap_cap)?;
            resolve.set_heap(mirror);
            let shared = std::rc::Rc::new(RefCell::new(crate::heap::HeapShared::default()));
            device.set_heap_host(Box::new(crate::heap::LiveHeap::new(
                gpu,
                std::rc::Rc::clone(&shared),
            )));
            Some(shared)
        } else {
            None
        };
        let mut renderer = Renderer::new(
            LowerConfig {
                // PSVI_RENDER_DRY=1 with PSVI_RENDER_DRY_GPU_DEP=render (CPU only, diagnostics):
                // GPU-dependent ops are lowered over the memory as it is (a trace's memory holds
                // the reference's GPU results), so their records can be inspected.
                gpu_dependent: if dry_render { GpuDependentPolicy::Render } else { GpuDependentPolicy::Refuse },
                heap: cfg.heap,
                heap_budget: cfg.heap_mib.map_or(0, |m| m << 20),
                target_max_age: 8,
                ..Default::default()
            },
            // PSVI_RENDER_DRY=1 (offline diagnostics): no device half, nothing is submitted;
            // units are built and planned on the CPU only (deferred ops cannot read back).
            (!dry).then_some(device),
        );
        renderer.lower.thread_dims_from_memory = dims_cpu;
        renderer.lower.thread_dims_device = dims_src.device();
        log.line(&format!(
            "PSVI-RENDER: indirect thread dimensions: {} ({}=arena|guest|gpu|device)",
            dims_src.name(),
            psvi_backend::render::lower::THREAD_DIMS_ENV
        ));
        if let Some(h) = renderer.lower.heap.as_mut() {
            h.max_mip_drop = cfg.heap_mip_drop;
        }
        // PSVI_RENDER_HEAP_READMIT=1: heap elements built from guest memory take a render target
        // of their surface that appears later (default off: they keep the guest image).
        if let Some(h) = renderer.lower.heap.as_mut() {
            h.readmit_targets = std::env::var("PSVI_RENDER_HEAP_READMIT").as_deref() == Ok("1");
        }
        // Per-unit budgets of the guarded indirect records: PSVI_RENDER_GUARD_MESH_GROUPS,
        // PSVI_RENDER_GUARD_DRAW_ELEMENTS, PSVI_RENDER_GUARD_DISPATCH_GROUPS (defaults:
        // psvi_record::guard::UnitCaps).
        {
            let n = |k: &str, d: u32| std::env::var(k).ok().and_then(|v| v.parse::<u32>().ok()).filter(|v| *v > 0).unwrap_or(d);
            let d = psvi_record::guard::UnitCaps::default();
            renderer.lower.guard_caps = psvi_record::guard::UnitCaps {
                mesh_groups: n("PSVI_RENDER_GUARD_MESH_GROUPS", d.mesh_groups),
                draw_elements: n("PSVI_RENDER_GUARD_DRAW_ELEMENTS", d.draw_elements),
                dispatch_groups: n("PSVI_RENDER_GUARD_DISPATCH_GROUPS", d.dispatch_groups),
            };
        }
        // PSVI_RENDER_MESH_DRY=1: every guarded indirect mesh record printed ([mesh-dry]).
        renderer.lower.mesh_dump = std::env::var("PSVI_RENDER_MESH_DRY").as_deref() == Ok("1");
        // The render replay's planner declarations: ops declare their buffers' arena ranges
        // instead of the whole arena (PSVI_RENDER_PRECISE_READS=0 restores the harness rule).
        // The replay's heap wildcard (image-heap ops read the heap class) stays opt-in
        // (PSVI_RENDER_HEAP_WILDCARD=1): in the live entry's op order it left heap textures in
        // GENERAL where a draw sampled them read-only (validation, gold-1b offline).
        renderer.lower.heap_wildcard = std::env::var("PSVI_RENDER_HEAP_WILDCARD").as_deref() == Ok("1");
        renderer.lower.precise_arena_reads = std::env::var("PSVI_RENDER_PRECISE_READS").as_deref() != Ok("0");
        renderer.lower.descriptor_guard = std::env::var("PSVI_RENDER_DESC_GUARD").as_deref() != Ok("0");
        // Guest memory never receives GPU results here and the arena and the targets keep
        // GPU-written bytes across frames: a refused op's writes stay tainted until written
        // (PSVI_RENDER_TAINT_CARRY: 1 default, 0 observe only, strict, off = per frame).
        renderer.lower.taint_carry =
            psvi_backend::render::TaintCarry::parse(std::env::var("PSVI_RENDER_TAINT_CARRY").ok().as_deref())?;
        // PSVI_RENDER_TAINT_CARRY_FRAMES=N (experiment, unset = carried until written): a carried
        // taint expires N frames after its refusal unless re-tainted.
        renderer.lower.taint_carry_frames = match std::env::var("PSVI_RENDER_TAINT_CARRY_FRAMES") {
            Ok(v) => Some(v.trim().parse::<u32>().map_err(|e| {
                format!("PSVI_RENDER_TAINT_CARRY_FRAMES={v}: expected a frame count ({e})")
            })?),
            Err(_) => None,
        };
        // PSVI_RENDER_CHAIN_EXPIRE=1 (experiment, default off): refusal chains end after the
        // carry frames: consequences' carried taint is as old as their root's, and a frame's
        // refused writes leave the GPU-written set at its end. Off, readers of an earlier
        // frame's refused writes stay refused ("not in the arena"). The first live run with it
        // on (l2_ghost1) ended in a full GPU reset while ops that read what refused producers
        // never wrote were running; it needs an offline run first.
        let chain_expire = std::env::var("PSVI_RENDER_CHAIN_EXPIRE").as_deref() == Ok("1");
        // A frame's refused writes leave the GPU-written set at its end also without chain
        // expiry (no arena place holds them; the carried taint keeps their consequences): kept
        // in the set, their readers were refused "not in the arena (written in an earlier
        // frame)" in every later frame (l2_heapsafe1: the second root). `0`: kept (old rule).
        let refused_forget = chain_expire || std::env::var("PSVI_RENDER_REFUSED_FORGET").as_deref() != Ok("0");
        renderer.lower.consequence_age = chain_expire;
        // Only a persistent arena keeps bytes across frames (per frame, every binding is read
        // again anyway).
        let ubo_recheck = crate::ubo_recheck::UboRecheck::from_env().filter(|_| cfg.arena_persist_mib > 0);
        let trace_module_ids = std::env::var("PSVI_RENDER_TRACE_MODULE")
            .map(|v| parse_trace_modules(&v))
            .unwrap_or_default();
        // A refused op with page-table write accesses taints all memory only when its modules
        // may write through device addresses (or are not known); `0`: always (the old rule).
        renderer.lower.ptw_bound = std::env::var("PSVI_RENDER_PTW_BOUND").map_or(true, |v| v.trim() != "0");
        // CPU-written frame-table textures go up through unit-local staging buffers, not the
        // arena's frame region (`0`: the frame region, the old rule).
        renderer.lower.textures.stage_guest = std::env::var("PSVI_RENDER_STAGE_GUEST").map_or(true, |v| v.trim() != "0");
        // PSVI_DIAG_ROOTS=1: the roots of the frame's refusal chains (diagnostics).
        let diag_roots = std::env::var("PSVI_DIAG_ROOTS").is_ok_and(|v| v == "1");
        renderer.lower.keep_last_refusal = diag_roots;
        let tex_sources = std::env::var("PSVI_RENDER_TEX_SOURCES").is_ok_and(|v| v == "1");
        renderer.lower.record_sampled_guest = tex_sources;
        // PSVI_RENDER_INDIRECT_CAP (default 2^22, 0 = global caps only): every guarded indirect
        // record (draw elements, groups) is clamped to it while scenes are new.
        renderer.lower.indirect_cap = match std::env::var("PSVI_RENDER_INDIRECT_CAP").ok().and_then(|v| v.parse::<u32>().ok()) {
            Some(0) => None,
            Some(n) => Some(n),
            None => Some(1 << 22),
        };
        // Guest memory on the GPU at one place, kept across frames (GPU-written bytes stay;
        // CPU writes arrive through memory_changed).
        // The whole arena is allocated at the start: it gets a quarter of the device's VRAM room
        // (1..4 GiB; PSVI_RENDER_ARENA_MAX_MIB sets it instead), the persistent region what is
        // left after the two frame regions.
        if cfg.arena_persist_mib > 0 {
            let b = ctx.memory_budget();
            let room = vram_room(b.device_local_usage(), b.device_local_budget(), b.device_local_size());
            let total = std::env::var("PSVI_RENDER_ARENA_MAX_MIB")
                .ok()
                .and_then(|v| v.parse::<u64>().ok())
                .map_or_else(|| psvi_backend::render::lower::arena_max_for_device(room), |mib| mib << 20);
            renderer
                .lower
                .configure_arena_max(cfg.arena_persist_mib << 20, cfg.arena_frame_mib << 20, total);
            log.line(&format!(
                "PSVI-RENDER: arena {} MiB (persistent {} MiB, 2 x {} MiB frame) of {} MiB allowed (VRAM room {} MiB)",
                renderer.lower.arena.capacity().unwrap_or(0) >> 20,
                (renderer.lower.arena.capacity().unwrap_or(0)
                    - 2 * renderer.lower.arena.frame_capacity().unwrap_or(0))
                    >> 20,
                renderer.lower.arena.frame_capacity().unwrap_or(0) >> 20,
                total >> 20,
                room >> 20
            ));
        }
        let pass_buffers = match &cfg.gold_buffers {
            Some(d) => Some(PassBuffers::open(d)?),
            None => None,
        };
        Ok(Self {
            ctx,
            host,
            intake,
            mem,
            log,
            facts_unknown_logged: HashSet::new(),
            resolve,
            renderer,
            facts: StoreFacts {
                store: programs.store(),
                cache: RefCell::new(HashMap::new()),
                extra: Arc::clone(programs.emitted()),
                unsupported: RefCell::new(HashMap::new()),
                trips: RefCell::new(HashMap::new()),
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
            vram_headroom: VramHeadroom::new(Duration::from_secs(
                std::env::var("PSVI_RENDER_VRAM_STOP_SECONDS")
                    .ok()
                    .and_then(|v| v.parse::<u64>().ok())
                    .unwrap_or(VRAM_RUNAWAY_SECS),
            )),
            vram_polled: Instant::now(),
            stats: LiveStats::default(),
            last: Default::default(),
            last_upload: Default::default(),
            guard_seq,
            cfg,
            unrendered: crate::defer_deps::WriteList::new(),
            unrendered_all: false,
            diag_ptw_lines: 0,
            from_gpu: false,
            submit_wait: std::env::var("PSVI_RENDER_SUBMIT_WAIT").as_deref() != Ok("0"),
            writes_seq: 0,
            cpu_writes_off: std::env::var("PSVI_RENDER_CPU_WRITES").as_deref() == Ok("0"),
            cpu_write_steps: crate::cpu_write_diag::CpuWriteSteps::from_env(),
            rendered_writes: crate::defer_deps::WriteList::new(),
            rendered_seq: Vec::new(),
            write_seq: 0,
            cp_frame: crate::defer_deps::WriteList::new(),
            cp_log: Vec::new(),
            calls,
            shader_maps: HashMap::new(),
            profile: programs.profile,
            heap,
            heap_batch: 0,
            heap_index_key: HashMap::new(),
            heap_readmit_moved: 0,
            oracle: match std::env::var_os("PSVI_RENDER_ORACLE") {
                Some(d) => Some(crate::oracle_guard::OracleGuard::open(std::path::Path::new(&d))?),
                None => None,
            },
            cur_deferred: false,
            capture_assist: match (
                std::env::var("PSVI_RENDER_CAPTURE_ASSIST"),
                std::env::var_os("PSVI_FFI_REPLAY_CAPTURE"),
            ) {
                (Ok(calls), Some(dir)) => {
                    let cap = psvi_capture::Capture::open(std::path::Path::new(&dir))
                        .map_err(|e| format!("capture assist: {e}"))?;
                    let calls: Vec<u32> = calls.split(',').filter_map(|c| c.trim().parse().ok()).collect();
                    if calls.is_empty() {
                        return Err("PSVI_RENDER_CAPTURE_ASSIST: no call numbers".into());
                    }
                    Some((cap, calls))
                }
                _ => None,
            },
            unit_guard_base: (0, 0),
            dcc_facts: std::env::var("PSVI_RENDER_DCC_FACTS").as_deref() != Ok("0"),
            last_complete: Instant::now(),
            present_trace: crate::present_trace::PresentTrace::from_env(),
            gpu_present: crate::present_gpu::GpuPresent::from_env(),
            faults: crate::live_faults::LiveFaults::from_env(log),
            cp_retire: std::collections::VecDeque::new(),
            cp_retire_next: None,
            last_seg: 0,
            pass_buffers,
            toggles: std::env::var_os("PSVI_RENDER_TOGGLE_FILE").map(|p| (p.into(), String::new())),
            assist_frame: Vec::new(),
            writer_log: Vec::new(),
            seg_writers: Default::default(),
            now: None,
            seg_changed: Default::default(),
            seg_late: false,
            cp_mark: (0, 0),
            defer_rounds: std::env::var("PSVI_RENDER_DEFER_ROUNDS")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(DEFER_ROUNDS),
            trace_tags: std::env::var("PSVI_RENDER_TRACE_TAG")
                .map(|v| v.split(',').filter_map(|x| x.trim().parse().ok()).collect())
                .unwrap_or_default(),
            defer_piece: None,
            roots: diag_roots.then(Default::default),
            tex_sources: tex_sources.then(Default::default),
            tex_writers: BTreeMap::new(),
            defer_cause: None,
            roots_lines: 0,
            last_noted: None,
            refused_dirty: Vec::new(),
            refused_forget,
            prev_rendered: Vec::new(),
            slow_modules: deny_modules(),
            slow_guard: std::env::var("PSVI_RENDER_SLOW_MODULE_GUARD").as_deref() != Ok("0"),
            trace_modules: trace_module_ids.0,
            trace_modules_left: trace_module_ids.1,
            dims_from_gpu: dims_src.reads_arena() && !dry,
            dims_no_extent: 0,
            dims_readbacks: 0,
            // PSVI_RENDER_DIAG_DIMS=<n>: the first n such ops are described in the log.
            dims_diag_left: std::env::var("PSVI_RENDER_DIAG_DIMS").ok().and_then(|v| v.parse().ok()).unwrap_or(0),
            trace_time_next: false,
            ubo_recheck,
        })
    }

    /// Golden passes whose last op is before oracle ordinal `ord` (all when `None`): submit and
    /// wait, then compare each pass's recorded GPU-written ranges with the arena.
    fn pass_check(&mut self, ord: Option<u64>) {
        let due = |pb: &PassBuffers| {
            let all = pb.trace.gold().pass_buffers();
            pb.order.get(pb.next).is_some_and(|&i| ord.is_none_or(|o| (all[i].last_op as u64) < o))
        };
        if !self.pass_buffers.as_ref().is_some_and(due) {
            return;
        }
        self.submit("pass buffers");
        let _ = self.wait_idle();
        loop {
            let Some(pb) = self.pass_buffers.as_ref() else { return };
            if !due(pb) {
                return;
            }
            let i = pb.order[pb.next];
            let want: Vec<(u64, u64)> = pb.trace.gold().pass_buffers()[i]
                .ranges
                .iter()
                .map(|x| (x.address, x.size))
                .collect();
            // Batches of at most 64 MiB keep staging memory bounded on large passes.
            let got = self.renderer.read_back_guest_batched(&want, 64 << 20);
            let pb = self.pass_buffers.as_mut().expect("pass buffers");
            let g = &pb.trace.gold().pass_buffers()[i];
            let (mut cmp, mut same, mut diff, mut missing) = (0u64, 0u64, 0u64, 0u64);
            let mut lines = Vec::new();
            for (x, have) in g.ranges.iter().zip(&got) {
                if x.status != psvi_trace::gold::DataStatus::Ok {
                    continue;
                }
                let Some(w) = pb.trace.golden_bytes(&x.data) else { continue };
                let Some(h) = have else {
                    missing += 1;
                    continue;
                };
                cmp += 1;
                if h.as_slice() == w {
                    same += 1;
                    continue;
                }
                diff += 1;
                let k = h.iter().zip(w).position(|(a, b)| a != b).unwrap_or(0);
                let n = h.iter().zip(w).filter(|(a, b)| a != b).count();
                let words = |v: &[u8]| -> String {
                    let a = k & !3;
                    v.get(a..(a + 16).min(v.len()))
                        .unwrap_or(&[])
                        .chunks(4)
                        .map(|c| format!("{:08x}", u32::from_le_bytes([c[0], c.get(1).copied().unwrap_or(0), c.get(2).copied().unwrap_or(0), c.get(3).copied().unwrap_or(0)])))
                        .collect::<Vec<_>>()
                        .join(" ")
                };
                let rendered: Vec<String> = x
                    .writer_ops
                    .iter()
                    .map(|o| format!("{o}{}", if pb.rendered.contains(o) { "" } else { "(not rendered)" }))
                    .collect();
                let l = format!(
                    "[pass-buffers] pass {} (frame {} pass {}, ops {}..{}): DIFF {:#x}+{:#x} writers [{}]: {n} bytes differ, first at +{k:#x}: ours {} / reference {}",
                    g.pass, g.frame, g.frame_pass, g.first_op, g.last_op, x.address, x.size,
                    rendered.join(" "), words(h), words(w)
                );
                if pb.first.is_none() && x.writer_ops.iter().all(|o| pb.rendered.contains(o)) {
                    pb.first = Some(l.clone());
                    lines.push(format!("{l}  <== FIRST differing range whose writers all rendered"));
                } else {
                    lines.push(l);
                }
            }
            eprintln!(
                "[pass-buffers] pass {} (frame {} pass {}, ops {}..{}): {} ranges, {cmp} compared, {same} equal, {diff} differ, {missing} not in the arena",
                g.pass, g.frame, g.frame_pass, g.first_op, g.last_op, g.ranges.len()
            );
            for l in lines.iter().take(24) {
                eprintln!("{l}");
            }
            pb.compared += cmp;
            pb.matching += same;
            pb.differing += diff;
            pb.next += 1;
        }
    }

    /// Re-reads PSVI_RENDER_TOGGLE_FILE (between frames, after the last unit was submitted).
    fn apply_toggles(&mut self) {
        let Some((path, last)) = self.toggles.as_mut() else { return };
        let Ok(t) = std::fs::read_to_string(&*path) else { return };
        if t == *last {
            return;
        }
        *last = t.clone();
        for l in t.lines() {
            match l.trim().split_once('=') {
                Some(("dcc", v)) => self.dcc_facts = v.trim() == "1",
                Some(("precise", v)) => self.renderer.lower.precise_arena_reads = v.trim() == "1",
                _ => {}
            }
        }
        self.log.line(&format!(
            "PSVI-RENDER: toggles at t={:.1} frame {:?} flip {}: dcc={} precise={}",
            self.intake_seconds(),
            self.frame,
            self.stats.flips,
            u8::from(self.dcc_facts),
            u8::from(self.renderer.lower.precise_arena_reads)
        ));
    }

    /// (descriptor-guard refusals, oracle-guard refusals) so far.
    fn guard_totals(&self) -> (u64, u64) {
        (
            self.renderer.lower.stats.refused.get("descriptor").copied().unwrap_or(0),
            self.oracle.as_ref().map_or(0, |o| o.stats.refused()),
        )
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
            let count = rd(G.count_u32, 4)? as u32;
            let size = rd(G.chunk_size_u32, 4)? as u32;
            psvi_title::pool_extent(base, total, count, size)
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
        let map = Arc::new(map);
        self.resolve.set_aliases(Some(Arc::clone(&map)));
        // The arena keys guest bytes by the same identity (one GPU place per physical byte).
        self.renderer.lower.set_aliases(Some(map));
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
            self.trace_skip(f.buffer_index, None, "unknown-buffer");
            return false;
        };
        // The window shows exactly the display buffer the flip names (address, extent, texel
        // layout), drawn completely in this frame through that address; otherwise it keeps the
        // last good image. Never another image (live: a world target flickered in front of the
        // loading screen when an overdue fallback handed the largest target to the window).
        let fr = self.frame.unwrap_or(0);
        let exact = {
            let lower = &self.renderer.lower;
            display_target(&lower.targets, &fb, fr, |a| lower.image_tainted(a))
        };
        let skip_why = match exact {
            Ok(_) => None,
            Err(why) => {
                match why {
                    "not-rendered" | "attributes-differ" => self.stats.flips_not_rendered += 1,
                    "stale" => self.stats.flips_stale += 1,
                    _ => self.stats.flips_incomplete += 1,
                }
                Some(why)
            }
        };
        if exact.is_ok() {
            self.last_complete = Instant::now();
        }
        // Diagnostics, PNG only (never the window): after PSVI_RENDER_INCOMPLETE_AFTER seconds
        // (2; 0 = never) without a complete frame, the display buffer in whatever state it is,
        // or (also with PSVI_RENDER_FLIP_FALLBACK=1) the largest defined colour target of this
        // frame, marked "not-flipped", so the pictures show what is missing.
        let after = std::env::var("PSVI_RENDER_INCOMPLETE_AFTER")
            .ok()
            .and_then(|v| v.parse::<f64>().ok())
            .unwrap_or(2.0);
        let overdue = after > 0.0 && self.last_complete.elapsed().as_secs_f64() >= after;
        let env_fallback = std::env::var("PSVI_RENDER_FLIP_FALLBACK").as_deref() == Ok("1");
        let partial_target = (exact.is_err() && overdue)
            .then(|| flip_target(&self.renderer, &fb).filter(|t| t.2))
            .flatten();
        let fallback = (exact.is_err() && partial_target.is_none() && (env_fallback || overdue))
            .then(|| {
                self.renderer
                    .lower
                    .targets
                    .iter()
                    .enumerate()
                    .filter(|(_, t)| {
                        t.alive
                            && t.defined
                            && t.aspects == psvi_record::aspect::COLOR
                            && t.last_frame == fr
                            && display_like(t.format)
                    })
                    .max_by_key(|(_, t)| u64::from(t.width) * u64::from(t.height))
                    .map(|(i, t)| (i as u32, t.format, t.width, t.height, t.address))
            })
            .flatten();
        let (ti, format, width, height, fb_addr, partial) = match (exact, partial_target, fallback) {
            (Ok((ti, format)), _, _) => (ti, format, fb.width, fb.height, None, None),
            (Err(why), Some((ti, format, _)), _) => (ti, format, fb.width, fb.height, None, Some(why)),
            (Err(_), None, Some((ti, f, w, h, a))) => (ti, f, w, h, Some(a), Some("not-flipped")),
            (Err(why), None, None) => {
                // The window keeps showing the previous image.
                self.trace_skip(f.buffer_index, Some(&fb), why);
                return false;
            }
        };
        if partial.is_some() {
            self.stats.flips_incomplete_shown += 1;
        }
        let shot = self.cfg.shot_seconds() > 0.0 && Instant::now() >= self.next_shot;
        // Only the exact, complete display buffer reaches the window.
        let to_window = self.host.window.get().is_some() && partial.is_none();
        if !to_window && !shot {
            if let Some(why) = skip_why {
                self.trace_skip(f.buffer_index, Some(&fb), why);
            }
            return false;
        }
        self.renderer
            .lower
            .readback(ti, psvi_record::aspect::COLOR);
        // GPU present path: the readback goes into a presenter slot on the device instead.
        let gpu = self.gpu_present.choose(
            self.host.window.get(),
            self.ctx,
            format,
            width,
            height,
            to_window,
            shot,
            self.present_trace.is_some(),
            self.log,
        );
        let gpu = match (gpu, self.renderer.device.as_mut()) {
            (Some(s), Some(d)) => {
                d.set_present_slot(ti, Arc::clone(s.buffer()));
                Some(s)
            }
            (Some(_), None) => {
                self.gpu_present.fallback("no rendering device", self.log);
                None
            }
            (None, _) => None,
        };
        self.pending_flip = Some(PendingFlip {
            target: ti,
            format,
            width,
            height,
            flip_no: self.stats.flips,
            shot,
            fallback: fb_addr,
            partial,
            buffer_index: f.buffer_index,
            buffer_address: fb.address,
            gpu,
        });
        true
    }

    /// GPU present path: hands the slot the unit copied the flip target into to the window
    /// (the unit is submitted; the presenter's work follows it on the same queue).
    fn present_gpu(&mut self, pf: PendingFlip) {
        let t = Instant::now();
        let (Some(w), Some(slot)) = (self.host.window.get(), pf.gpu) else {
            return;
        };
        w.gpu_image(psvi_window::GpuFrame {
            slot,
            format: pf.format,
            width: pf.width,
            height: pf.height,
            tag: pf.flip_no,
        });
        self.stats.images_presented += 1;
        self.gpu_present.note_gpu(t.elapsed());
    }

    /// PSVI_PRESENT_TRACE: a title flip that hands nothing to the window.
    fn trace_skip(&self, buffer_index: i32, fb: Option<&crate::drive::FlipBuffer>, why: &str) {
        if self.present_trace.is_some() {
            let fb = fb.copied().unwrap_or_default();
            // The targets at the flip address (index:format:extent:frame:drawn_at) for
            // "attributes-differ" / "aliased".
            let at: Vec<String> = self
                .renderer
                .lower
                .targets
                .iter()
                .enumerate()
                .filter(|(_, t)| t.alive && fb.address != 0 && t.address == fb.address)
                .take(4)
                .map(|(i, t)| {
                    format!("{i}:{:?}:{}x{}:f{}:{:#x}", t.format, t.width, t.height, t.last_frame, t.drawn_at)
                })
                .collect();
            self.log.line(&format!(
                "PSVI-PRESENT: flip={} frame={} buf={buffer_index} addr={:#x} want={}x{} vk={} bpe={} SKIPPED={why} at_addr=[{}] (window keeps the previous image)",
                self.stats.flips,
                self.frame.unwrap_or(0),
                fb.address,
                fb.width,
                fb.height,
                fb.vk_format,
                fb.bytes_per_element,
                at.join(",")
            ));
        }
    }

    /// PSVI_PRESENT_TRACE: the line of a flip handed to the window.
    fn trace_present(&mut self, pf: &PendingFlip, rgba: &[u8], to_window: bool) {
        let Some(mut tr) = self.present_trace.take() else {
            return;
        };
        let t0 = Instant::now();
        let hash = crate::present_trace::pixels_hash(rgba);
        let luma = crate::present_trace::luma(rgba, pf.width, pf.height);
        let (dt, period) = tr.note(hash);
        let rd = LiveRead {
            mem: &self.mem,
            seq: self.seq(),
        };
        let probe = tr
            .probe
            .check(self.renderer.lower.arena.guest_copies(), |a, out| rd.bytes(a, out));
        let arena = &self.renderer.lower.arena;
        self.log.line(&format!(
            "PSVI-PRESENT: flip={} frame={} buf={} addr={:#x} target={} fmt={:?} {}x{} hash={hash:016x} luma={luma:.2} period={} dt_ms={dt:.1} to_window={to_window}{}{} persist={} cpu_writes={} | {probe} | trace_us={}",
            pf.flip_no,
            self.frame.unwrap_or(0),
            pf.buffer_index,
            pf.buffer_address,
            pf.target,
            pf.format,
            pf.width,
            pf.height,
            period.map_or("-".to_string(), |p| p.to_string()),
            pf.partial.map_or(String::new(), |p| format!(" partial={p}")),
            pf.fallback.map_or(String::new(), |a| format!(" fallback_target={a:#x}")),
            arena.persistent(),
            self.mem.has_write_source() && !self.cpu_writes_off,
            t0.elapsed().as_micros()
        ));
        self.present_trace = Some(tr);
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
            let stem = match pf.fallback {
                None => format!(
                    "psvi-own-output-flip{:06}-t{:05.1}{}",
                    pf.flip_no,
                    t,
                    pf.partial.map_or(String::new(), |p| format!("-{p}"))
                ),
                Some(a) => format!(
                    "psvi-own-output-flip{:06}-t{:05.1}-NOT-FLIPPED-largest-target-{a:x}",
                    pf.flip_no, t
                ),
            };
            let png_path = self.cfg.out.join(format!("{stem}.png"));
            let json_path = self.cfg.out.join(format!("{stem}.counters.json"));
            let r = write_png(&png_path, pf.width, pf.height, &rgba);
            let counters = serde_json::json!({
                "what": "PSVI's own rendered output: the display buffer the title flipped, read back from PSVI's rendering device (not a desktop screenshot)",
                "flip": pf.flip_no,
                "fallback_target_address": pf.fallback.map(|a| format!("{a:#x}")),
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
        let to_window = self.host.window.get().is_some() && pf.partial.is_none() && pf.fallback.is_none();
        self.trace_present(pf, &rgba, to_window);
        if let Some(w) = self.host.window.get().filter(|_| to_window) {
            w.image(psvi_window::ImageFrame {
                width: pf.width,
                height: pf.height,
                rgba,
                tag: pf.flip_no,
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

    /// VRAM headroom, read before each submit and (throttled) from the op stream while
    /// paused: device-local usage of this process above PSVI_RENDER_VRAM_FRACTION (0.75) of the
    /// room (the driver's budget, VK_EXT_memory_budget: what the whole system leaves to this
    /// process) at VRAM_STOP_CHECKS readings in a row PAUSES rendering (new ops refused, frames
    /// keep flowing) until it is back under the fraction minus VRAM_RESUME_GAP; a shorter dip
    /// is counted, logged once ([`VramHeadroom`]). Three GPU incidents (w13-3b full reset,
    /// l2_live5a stop, l2_live5c ring timeout) all came at 11.5-12.1 GiB of usage on the
    /// 16 GiB device with the desktop beside it. Also sets the image heap's and the texture
    /// cache's VRAM caps from the reading. Returns false when rendering stopped for good.
    fn vram_check(&mut self, label: &str) -> bool {
        let b = self.ctx.memory_budget();
        let (usage, budget) = (b.device_local_usage(), b.device_local_budget());
        let frac = std::env::var("PSVI_RENDER_VRAM_FRACTION")
            .ok()
            .and_then(|v| v.parse::<f64>().ok())
            .unwrap_or(0.75);
        let room = vram_room(usage, budget, b.device_local_size());
        let what = || {
            format!(
                "VRAM {} MiB vs {:.0}% of {} MiB (driver's budget {} MiB, heaps {} MiB; before {label})",
                usage >> 20,
                frac * 100.0,
                room >> 20,
                budget >> 20,
                b.device_local_size() >> 20
            )
        };
        // The image heap's device-local textures stay under PSVI_RENDER_HEAP_VRAM_FRACTION
        // (VRAM_CACHE_FRACTION) of the room; later ones go to host memory
        // (PSVI_RENDER_HEAP_VRAM_MIB fixes it).
        if self.heap.is_some()
            && let Some(d) = self.renderer.device.as_mut()
        {
            let hf = std::env::var("PSVI_RENDER_HEAP_VRAM_FRACTION")
                .ok()
                .and_then(|v| v.parse::<f64>().ok())
                .filter(|f| (0.0..=frac).contains(f))
                .unwrap_or(VRAM_CACHE_FRACTION.min(frac));
            let fixed = std::env::var("PSVI_RENDER_HEAP_VRAM_MIB")
                .ok()
                .and_then(|v| v.parse::<u64>().ok())
                .map(|m| m << 20);
            d.heap.vram_budget = heap_vram_cap(d.heap.vram_bytes, usage, room, hf, fixed);
        }
        // The texture cache: device-local while the usage stays under
        // PSVI_RENDER_TEXCACHE_VRAM_FRACTION (VRAM_CACHE_FRACTION) of the room, later images in
        // host memory (PSVI_RENDER_TEXCACHE_VRAM_MIB fixes it); its images all together are
        // held under PSVI_RENDER_TEXCACHE_MIB (default a tenth of the room, at least 256 MiB;
        // 0 = no cap) by evicting the least recently bound ones. Run l2_cohlive2 (no cap)
        // reached 3,120 cache images / 1.6 GiB and the headroom stop.
        if let Some(d) = self.renderer.device.as_mut() {
            let cf = std::env::var("PSVI_RENDER_TEXCACHE_VRAM_FRACTION")
                .ok()
                .and_then(|v| v.parse::<f64>().ok())
                .filter(|f| (0.0..=frac).contains(f))
                .unwrap_or(VRAM_CACHE_FRACTION.min(frac));
            let fixed = std::env::var("PSVI_RENDER_TEXCACHE_VRAM_MIB")
                .ok()
                .and_then(|v| v.parse::<u64>().ok())
                .map(|m| m << 20);
            d.cache.vram_budget = heap_vram_cap(d.cache.vram_bytes, usage, room, cf, fixed);
        }
        let fixed = std::env::var("PSVI_RENDER_TEXCACHE_MIB")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .map(|m| m << 20);
        self.renderer.lower.cache_budget = texcache_budget(room, fixed);
        let now = Instant::now();
        self.vram_polled = now;
        match self.vram_headroom.check(now, usage, room, frac) {
            HeadroomVerdict::Under | HeadroomVerdict::Over | HeadroomVerdict::Paused => {}
            HeadroomVerdict::Dip(run) => {
                self.stats.vram_headroom_dips = self.vram_headroom.dips;
                // Logged once: later dips are only counted (vram_headroom_dips).
                if self.vram_headroom.dips == 1 {
                    self.log.line(&format!(
                        "PSVI-RENDER: VRAM was above {:.0}% of the room for {run} check(s) and came back to {} MiB (before {label}): not pausing; later dips are counted in vram_headroom_dips",
                        frac * 100.0,
                        usage >> 20
                    ));
                }
            }
            HeadroomVerdict::Pause => {
                self.stats.vram_pauses = self.vram_headroom.pauses;
                let msg = format!(
                    "VRAM PAUSE {}: {} at {VRAM_STOP_CHECKS} checks in a row: new GPU work refused (frames keep flowing) until under {:.0}% for {VRAM_STOP_CHECKS} checks",
                    self.vram_headroom.pauses,
                    what(),
                    (frac - VRAM_RESUME_GAP) * 100.0
                );
                self.log.line(&format!("PSVI-RENDER: {msg}"));
                if let Some(d) = self.renderer.device.as_ref() {
                    d.note(&msg);
                }
            }
            HeadroomVerdict::Resume(d) => {
                self.stats.vram_paused_ms += d.as_millis() as u64;
                let msg = format!("VRAM RESUME after {:.1} s paused: {}", d.as_secs_f64(), what());
                self.log.line(&format!("PSVI-RENDER: {msg}"));
                if let Some(dv) = self.renderer.device.as_ref() {
                    dv.note(&msg);
                }
            }
            HeadroomVerdict::Stop => {
                let (dips, pauses) = (self.vram_headroom.dips, self.vram_headroom.pauses);
                self.stop(
                    format!(
                        "{}: own usage above {:.0}% of the largest room seen ({} MiB) for {} s ({dips} dips, {pauses} pauses before)",
                        what(),
                        frac * 100.0,
                        self.vram_headroom.peak_room >> 20,
                        self.vram_headroom.runaway.as_secs_f64()
                    ),
                    false,
                );
                return false;
            }
        }
        true
    }

    fn submit(&mut self, label: &str) {
        let t = Instant::now();
        self.submit_unit(label);
        if self.stats.steps.in_lower {
            self.stats.steps.lower_submit += t.elapsed().as_nanos() as u64;
        }
    }

    fn submit_unit(&mut self, label: &str) {
        if self.stopped.is_some() {
            return;
        }
        if self.renderer.pending() == 0 && self.pending_flip.is_none() {
            return;
        }
        let tv = Instant::now();
        let room = self.vram_check(label);
        self.stats.steps.submit_vram_check += tv.elapsed().as_nanos() as u64;
        if !room {
            return;
        }
        let t = Instant::now();
        // Pre-submit line: the unit's guard refusals (descriptor guard, oracle guard).
        let g = self.guard_totals();
        let label = format!(
            "{label} [guards in unit: descriptor {} oracle {}]",
            g.0 - self.unit_guard_base.0,
            g.1 - self.unit_guard_base.1
        );
        let label = label.as_str();
        self.unit_guard_base = g;
        // The heap slot applies the queued mirror packets inside the flush: lend it the mirror.
        if let Some(h) = &self.heap {
            let m = std::mem::replace(
                self.resolve.heap.get_mut().unwrap_or_else(|e| e.into_inner()),
                psvi_imageheap::Mirror::offline(),
            );
            h.borrow_mut().mirror = Some(m);
        }
        // Guest memory for the contents the device reads at flush time (image-heap textures
        // deferred to the device, new texture-cache images), as the render replay passes it.
        let mem = Arc::clone(&self.mem);
        let rd = LiveRead { mem: &mem, seq: self.seq() };
        crate::diag::phase(crate::diag::FLUSH);
        let r = self.renderer.flush_mem(&NoSeeds, self.pipes, label, Some(&rd));
        // A present slot is for this flush's unit only (taken by it, or dropped here).
        if let Some(d) = self.renderer.device.as_mut() {
            d.clear_present_slot();
        }
        if let Some(h) = &self.heap
            && let Some(m) = h.borrow_mut().mirror.take()
        {
            *self.resolve.heap.get_mut().unwrap_or_else(|e| e.into_inner()) = m;
        }
        self.stats.flush_ns += t.elapsed().as_nanos() as u64;
        self.stats.units += 1;
        match r {
            Ok(Some(mut rep)) => {
                if let Some(v) = rep.last_value() {
                    self.last_value = self.last_value.max(v);
                    // PSVI_RENDER_SUBMIT_WAIT=1: every unit completes before the next one is
                    // built (a hang names its unit in the pre-submit log).
                    if self.submit_wait {
                        let tw = Instant::now();
                        // PSVI_RENDER_WAIT_PROBE_MS (1000; 0 off): a unit still running then,
                        // under Windows' 2 s GPU timeout, is reported while the GPU runs it
                        // (breadcrumb node and its ops, guard slots so far), then waited for.
                        let probe = Duration::from_millis(
                            std::env::var("PSVI_RENDER_WAIT_PROBE_MS")
                                .ok()
                                .and_then(|s| s.parse().ok())
                                .unwrap_or(1000u64)
                                .min(9000),
                        );
                        let mut r = self.ctx.queue().wait(v, Some(if probe.is_zero() { Duration::from_secs(10) } else { probe }));
                        if !probe.is_zero() && matches!(r, Err(psvi_vk::VkError::Timeout(_))) {
                            if let Some(d) = self.renderer.device.as_mut() {
                                d.hang_report(&format!("still running {} ms after the submit", probe.as_millis()));
                                // The running node's modules are not run again in this process:
                                // in the live world runs the same compute pair ran for seconds
                                // at every world entry, and repeating it preceded a full reset.
                                if self.slow_guard {
                                    let m = d.running_modules();
                                    if !m.is_empty() {
                                        self.log.line(&format!(
                                            "PSVI-RENDER: modules {:016x?} ran over {} ms: their ops are refused from now on",
                                            m,
                                            probe.as_millis()
                                        ));
                                        self.slow_modules.extend(m);
                                    }
                                }
                            }
                            r = self.ctx.queue().wait(v, Some(Duration::from_secs(10) - probe));
                        }
                        self.stats.submit_wait_ns += tw.elapsed().as_nanos() as u64;
                        if std::mem::take(&mut self.trace_time_next) {
                            self.log.line(&format!(
                                "[trace-module] the unit with the traced op ({label}) completed {:.2} ms after its submit ({r:?})",
                                tw.elapsed().as_secs_f64() * 1e3
                            ));
                        }
                        if let Err(e) = r {
                            if let Some(d) = self.renderer.device.as_mut() {
                                d.hang_report(&format!("wait failed: {e}"));
                            }
                            self.stop(format!("unit wait after {label}: {e}"), true);
                            return;
                        }
                        // What the guard launched in this unit (pre-submit log, counters).
                        if let Some(g) = self.renderer.device.as_mut().and_then(|d| d.guard_summary()) {
                            self.stats.guard_zeroed += u64::from(g.zeroed);
                            self.stats.guard_clamped += u64::from(g.clamped);
                            self.stats.guard_out_of_range += u64::from(g.out_of_range);
                            self.stats.guard_max_launch = self.stats.guard_max_launch.max(g.max_launch);
                            self.stats.guard_mesh_groups += g.mesh_groups;
                        }
                    }
                }
                let tp = Instant::now();
                if let Some(pf) = self.pending_flip.take() {
                    if pf.gpu.is_some() && rep.present_slot_target == Some(pf.target) {
                        self.present_gpu(pf);
                    } else if let Some(i) = rep
                        .readbacks
                        .iter()
                        .position(|(ti, a, l, _)| *ti == pf.target && *a == psvi_record::aspect::COLOR && *l == 0)
                    {
                        let t = Instant::now();
                        self.stats.flips_read_back += 1;
                        // Taken out of the report: no copy of the bytes.
                        let (_, _, _, b) = rep.readbacks.swap_remove(i);
                        self.present(&pf, &b);
                        self.gpu_present
                            .note_cpu(t.elapsed() + Duration::from_nanos(rep.readback_ns));
                    }
                }
                self.stats.steps.submit_present += tp.elapsed().as_nanos() as u64;
            }
            Ok(None) => {
                self.pending_flip = None;
            }
            Err(e) => {
                self.pending_flip = None;
                // Device errors end GPU use for good: stop the run, keep the pre-submit log.
                if let Some(d) = self.renderer.device.as_mut() {
                    d.hang_report(&format!("device error: {e}"));
                }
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

    /// Starts a mirror batch before a resolve call (live heap): completed units release their
    /// elements first.
    fn heap_begin(&mut self) {
        let Some(h) = self.heap.clone() else {
            return;
        };
        let done = RenderSide::completed(self);
        let mut last = None;
        {
            let mut sh = h.borrow_mut();
            while let Some(&(v, b)) = sh.inflight.front() {
                if v > done {
                    break;
                }
                last = Some(b);
                sh.inflight.pop_front();
            }
            sh.stats.batches += 1;
        }
        self.heap_batch += 1;
        let m = self.resolve.heap.get_mut().unwrap_or_else(|e| e.into_inner());
        if let Some(b) = last {
            m.gpu_completed(b);
        }
        m.begin_batch(self.heap_batch);
    }

    /// `PSVI_RENDER_HEAP_MIB` auto: the heap may hold what it holds plus the VRAM still free
    /// under `PSVI_RENDER_HEAP_VRAM_FRACTION` (0.55) of the room, less what it admitted but the
    /// device half has not created yet. Read before every admission, so the heap stays in VRAM
    /// beside the arena, the targets and the texture cache instead of overflowing to host
    /// memory (NVIDIA on Windows places host-memory images in VRAM anyway: psvi-vk example
    /// host_image_budget).
    fn heap_budget_from_free_vram(&mut self) {
        let b = self.ctx.memory_budget();
        let usage = b.device_local_usage();
        let room = vram_room(usage, b.device_local_budget(), b.device_local_size());
        let frac = std::env::var("PSVI_RENDER_VRAM_FRACTION")
            .ok()
            .and_then(|v| v.parse::<f64>().ok())
            .unwrap_or(0.75);
        let hf = std::env::var("PSVI_RENDER_HEAP_VRAM_FRACTION")
            .ok()
            .and_then(|v| v.parse::<f64>().ok())
            .filter(|f| (0.0..=frac).contains(f))
            .unwrap_or(VRAM_CACHE_FRACTION.min(frac));
        let created = self
            .renderer
            .device
            .as_ref()
            .map_or(0, |d| d.heap.vram_bytes + d.heap.host_bytes);
        if let Some(h) = self.renderer.lower.heap.as_mut() {
            h.budget = heap_budget_auto(h.used, created, usage, (room as f64 * hf) as u64);
        }
    }

    /// Ends the mirror batch: its packet is queued for the next unit and its new elements go
    /// to the renderer's residency before the batch's ops are pushed.
    fn heap_end(&mut self, rd: &LiveRead<'_>) {
        let Some(h) = self.heap.clone() else {
            return;
        };
        // Elements built from guest memory whose render target appeared since: the renderer
        // resolves them again and the mirror moves their slots to new elements of the batch.
        let readmit = self.renderer.lower.heap_readmit(rd, &NoSeeds);
        let m = self.resolve.heap.get_mut().unwrap_or_else(|e| e.into_inner());
        self.heap_readmit_moved += crate::heap::readmit(m, &readmit) as u64;
        let pk = m.finish_batch();
        let keys: Vec<psvi_backend::render::HeapKey> = pk
            .new_elements
            .iter()
            .map(|e| crate::heap::heap_key(&e.key))
            .collect();
        if let Some(hc) = self.renderer.lower.heap.as_mut() {
            for i in &pk.released {
                if let Some(k) = self.heap_index_key.remove(i) {
                    hc.element_released(&k);
                }
            }
            for (e, k) in pk.new_elements.iter().zip(&keys) {
                self.heap_index_key.insert(e.index, *k);
                hc.element_used(k);
            }
        }
        if !keys.is_empty() {
            if self.cfg.heap_mib.is_none() {
                self.heap_budget_from_free_vram();
            }
            self.renderer.lower.heap_admit(&keys, rd, &NoSeeds);
            self.note_heap_sources(rd);
        }
        if !pk.is_empty() {
            h.borrow_mut().packets.push_back(pk);
        }
    }

    /// The CPU's writes since the last segment (the memory's write source): the arena reads
    /// them again before the next op, cached textures over them are invalidated, overlay bytes
    /// (GPU write-backs of a replay) under them are dropped, and resolve no longer treats them
    /// as GPU-written (heap tables over them are re-read).
    fn apply_cpu_writes(&mut self, seq: u64) {
        if seq <= self.writes_seq || self.cpu_writes_off {
            return;
        }
        let t0 = Instant::now();
        let mut w = Vec::new();
        let had = self.mem.cpu_writes(self.writes_seq, seq, &mut w);
        self.writes_seq = seq;
        if !had || w.is_empty() {
            return;
        }
        let t1 = Instant::now();
        let (arena_bytes, images0) = match self.cpu_write_steps {
            Some(_) => (
                w.iter().map(|&(a, b)| self.renderer.lower.arena.covered(a, b - a)).sum(),
                self.renderer.lower.cache_stats.invalidated,
            ),
            None => (0, 0),
        };
        // One texture-cache pass for the whole collect.
        self.renderer.lower.memory_changed_ranges(&w);
        let t2 = Instant::now();
        let mut pages = Vec::new();
        for &(a, b) in &w {
            self.mem.overlay_clear(a, b);
            self.stats.cpu_write_ranges += 1;
            self.stats.cpu_write_bytes += b - a;
            let mut p = a & !0xfff;
            while p < b {
                pages.push(p);
                p += 0x1000;
            }
        }
        pages.sort_unstable();
        pages.dedup();
        let t3 = Instant::now();
        self.resolve.cpu_wrote(&pages);
        if let Some(d) = self.cpu_write_steps.as_mut() {
            let images = self.renderer.lower.cache_stats.invalidated - images0;
            d.note([t0, t1, t2, t3, Instant::now()], &w, arena_bytes, images);
            if let Some(l) = d.line() {
                self.log.line(&l);
            }
        }
    }

    /// Lowers one resolved draw/dispatch into the open unit (refusals taint its writes).
    #[allow(clippy::too_many_arguments)]
    fn lower_op(
        &mut self,
        rd: &LiveRead<'_>,
        scan: &SegmentOutput,
        sop: &Op,
        snapshot: psvi_ir::SnapshotId,
        seg: &ResolvedSegment,
        op: &ResolvedOp,
        fill: Option<(u64, u64, u32)>,
    ) {
        let Some(w) = op.kind.shader_work().copied() else {
            return;
        };
        // PSVI_RENDER_STOP_TAG=<n> (diagnostics): rendering stops before op tag n (the open unit
        // is submitted and waited for first), e.g. right before a unit that hung.
        if let Some(n) = std::env::var("PSVI_RENDER_STOP_TAG").ok().and_then(|v| v.parse::<u64>().ok())
            && self.tag + 1 >= n
            && self.stopped.is_none()
        {
            self.submit("before the stop tag");
            // A unit that did not complete is a hang, not a stop: say so (the slots and loop
            // report read below are then not the unit's).
            if let Err(e) = self.wait_idle() {
                self.log.line(&format!("PSVI-RENDER: the wait before stop tag {n} failed ({e}): the last unit did not complete"));
            }
            if let Some(g) = self.renderer.device.as_mut().and_then(|d| d.guard_summary()) {
                self.stats.guard_zeroed += u64::from(g.zeroed);
            }
            self.stop(format!("PSVI_RENDER_STOP_TAG {n} reached"), false);
            return;
        }
        let ord = self.oracle.as_ref().and_then(|g| g.ordinal(op.id.op));
        if self.pass_buffers.is_some() && ord.is_some() {
            self.pass_check(ord);
        }
        let regs = self
            .resolve
            .regs(snapshot)
            .map(|f| RegFacts {
                db: DbRegs::from_cx(|o| f.cx(o)),
                index_offset: f.uc(psvi_record::lower::GE_INDX_OFFSET),
                prim_type: f.uc(0x242) & 0x3f,
                // DCC of the colour targets, as the render replay passes it.
                dcc: if self.dcc_facts { RegFacts::dcc_from_cx(|o| f.cx(o)) } else { Default::default() },
                num_threads: std::array::from_fn(|a| f.sh(psvi_backend::render::lower::COMPUTE_NUM_THREAD_X + a as u32)),
            })
            .unwrap_or_default();
        self.tag += 1;
        let inp = OpIn {
            tag: self.tag,
            seg,
            op,
            scan: sop,
            regs,
            fill,
        };
        if fill.is_some() {
            self.stats.ops_fill += 1;
        }
        self.learn_module_facts(seg, &w);
        // VRAM pause: no new GPU work while the usage is over the headroom line; the op is
        // refused like any other (its writes are tainted, so their readers stay refused after
        // the resume until the writes are rendered again). No submit runs meanwhile, so the
        // gate reads the budget here.
        if self.vram_headroom.paused() {
            if self.vram_polled.elapsed() >= VRAM_PAUSE_POLL {
                // A stop keeps the gate paused: this op is refused as well.
                let _ = self.vram_check("op stream (paused)");
            }
            if self.vram_headroom.paused() {
                self.stats.ops_vram_paused += 1;
                let _ = self.renderer.lower.refuse_host(&inp, "VRAM pause".to_string());
                self.note_writes(seg, op, false);
                return;
            }
        }
        // Modules that ran over the wait probe on the GPU are not run again.
        if !self.slow_modules.is_empty()
            && let Some(id) = w
                .stages
                .get(&seg.stages)
                .iter()
                .filter_map(|sb| sb.module.module_id)
                .find(|m| self.slow_modules.contains(m))
        {
            self.stats.ops_slow_module += 1;
            let _ = self.renderer.lower.refuse_host(&inp, format!("module {id:016x} ran over the wait probe before"));
            self.note_writes(seg, op, false);
            return;
        }
        // Modules that need host data PSVI does not write (ray query) are refused.
        if let Some((id, why)) = self.unsupported_stage(seg, &w) {
            self.stats.ops_unsupported_module += 1;
            let _ = self.renderer.lower.refuse_host(&inp, format!("module {id:016x}: {why}"));
            self.note_writes(seg, op, false);
            return;
        }
        // Offline guard: modules, flattened-SRT pointer words and buffer bases equal the
        // reference's (PSVI_RENDER_ORACLE).
        let mapped = |a: u64| psvi_record::bind::GuestRead::readable_len(rd, a, 1) > 0;
        if let Some(g) = self.oracle.as_mut()
            && let Some(why) = g.check(op.id.op, seg, &w, self.cur_deferred, &mapped)
        {
            let _ = self.renderer.lower.refuse_host(&inp, format!("oracle guard: {why}"));
            self.note_writes(seg, op, false);
            return;
        }
        // Producer waits (PSVI_RENDER_PIPELINE_WAIT): an op whose loss outlives the frame waits
        // for its pipeline (and call-program module) here, bounded by the wait budget; the scan
        // thread lowers ops in stream order, so no later op overtakes a waiting one.
        let class = psvi_backend::render::producer::classify(seg, op, sop, regs.prim_type);
        let wait = self.pipes.op_wait(class, u64::from(op.id.frame));
        self.pipes.begin_op(wait, self.tag, op.id);
        // Live translation (resolve): modules resolve emitted for programs the store lacks or
        // for known programs under a new specialization are served to the store compiler by id
        // (like call programs); a failed module refuses the op, and a waiting op waits for a
        // module still being checked (spirv-val) as for a call-program module.
        if let Err(why) = self.serve_live_modules_waiting(seg, &w, wait) {
            self.pipes.end_op();
            self.log_pipe_notes();
            let _ = self.renderer.lower.refuse_host(&inp, why);
            self.note_writes(seg, op, false);
            return;
        }
        // Call programs are linked and compiled live by the reference, never stored: emitted
        // here (feature call-link-emit); the op is refused while its module is being emitted
        // unless it waits (above).
        if w
            .stages
            .get(&seg.stages)
            .iter()
            .any(|sb| sb.call_link != 0)
        {
            self.stats.ops_call_program += 1;
            if let Err(why) = self.call_ready(rd, scan, sop, snapshot, seg, &w) {
                self.pipes.end_op();
                self.log_pipe_notes();
                // Call-program modules emitted meanwhile bound the refused op's writes.
                self.learn_module_facts(seg, &w);
                let _ = self
                    .renderer
                    .lower
                    .refuse_host(&inp, format!("call program: {why}"));
                self.note_writes(seg, op, false);
                return;
            }
        }
        if matches!(op.kind, ResolvedKind::Draw(_)) {
            self.renderer.lower.hint_depth_block(&regs.db);
        }
        // Before a wait the open unit (ops before this one) goes to the GPU, which works
        // meanwhile.
        if matches!(wait, OpWait::Until(_))
            && self.renderer.pending() > 0
            && let Some(d) = psvi_backend::render::producer::pipeline_desc(seg, op, &self.facts)
            && !self.pipes.is_ready(&d)
        {
            self.submit("pipeline wait");
            // The deadline counts from now (the submit may have waited for the GPU).
            self.pipes.begin_op(self.pipes.op_wait(class, u64::from(op.id.frame)), self.tag, op.id);
        }
        self.recheck_ubos(rd, seg, &w);
        if self.trace_modules_left > 0
            && w
                .stages
                .get(&seg.stages)
                .iter()
                .filter_map(|sb| sb.module.module_id)
                .any(|m| self.trace_modules.contains(&m))
        {
            self.trace_modules_left -= 1;
            self.trace_module_inputs(rd, seg, &w);
            self.trace_time_next = true;
        }
        // `device`: an op whose module reads its extent from the extent binding needs no words
        // (the guard computes the dispatch on the GPU); any other op gets the readback.
        let device_fed = self.renderer.lower.thread_dims_device_fed(&inp, &self.facts);
        self.renderer.lower.dims_from_gpu = if device_fed { None } else { self.thread_dims_from_gpu(sop) };
        let dims_diag = self.renderer.lower.thread_dims_device
            && psvi_backend::render::indirect_thread_dims_address(sop).is_some()
            && self.dims_diag_left > 0;
        let pushed = self.renderer.push(&inp, rd, &self.facts, self.pipes, &NoSeeds);
        if dims_diag {
            self.dims_diag_left -= 1;
            let mods: Vec<String> = w
                .stages
                .get(&seg.stages)
                .iter()
                .map(|sb| match sb.module.module_id {
                    Some(m) => match self.facts.facts(m) {
                        Some(f) => format!(
                            "{m:016x} mask={:#018x} extent={} thread_dword={:?} push_start={:#x}",
                            f.descriptor_mask,
                            f.has_thread_extent_binding(),
                            f.dispatch_thread_dword,
                            f.push_data_start_dword
                        ),
                        None => format!("{m:016x} (no facts)"),
                    },
                    None => "no module".into(),
                })
                .collect();
            self.log.line(&format!(
                "PSVI-RENDER: thread dims (device) op {}: fed={device_fed} gpu_dependent={} modules [{}] -> {}",
                self.tag,
                w.gpu_dependent,
                mods.join("; "),
                match &pushed {
                    Ok(()) => "lowered".to_string(),
                    Err(e) => format!("refused: {e}"),
                }
            ));
        }
        self.renderer.lower.dims_from_gpu = None;
        self.pipes.end_op();
        self.log_pipe_notes();
        self.log_carry_examples();
        if let Err(psvi_backend::render::Refusal::NoModule(slot)) = &pushed
            && self.stats.no_module_examples.len() < 16
        {
            let st: Vec<String> = w
                .stages
                .get(&seg.stages)
                .iter()
                .map(|sb| {
                    format!(
                        "slot {} module {:?} key {:016x} call_link {}",
                        sb.slot, sb.module.module_id, sb.module.program_key_hash, sb.call_link
                    )
                })
                .collect();
            let kind = match sop {
                Op::Dispatch(d) => format!("dispatch initiator {:#x} {:?}", d.initiator, d.kind),
                Op::Draw(d) => format!("draw {:?}", d.kind),
                _ => "other".into(),
            };
            let msg = format!(
                "op {} (segment {} op {}) slot {slot}: {kind}; safe {:?}; gpu_dependent {}; {}",
                self.tag,
                scan.segment.seq,
                op.id.op,
                op.safe,
                w.gpu_dependent,
                st.join("; ")
            );
            // Logged as well as counted: a refused op with no module is the one that leaves
            // everything reading its result refused, so the console names it once.
            self.log.line(&format!("PSVI-RENDER: no module for {msg}"));
            self.stats.no_module_examples.push(msg);
        }
        // PSVI_RENDER_TRACE_RB=<oracle ordinals> (with PSVI_RENDER_ORACLE): after such an op, its
        // unit is submitted and waited for, and the first words of every range it writes are
        // read back from the arena (all copies) and printed with guest memory's words.
        if pushed.is_ok()
            && let Some(ord) = self.oracle.as_ref().and_then(|g| g.ordinal(op.id.op))
            && std::env::var("PSVI_RENDER_TRACE_RB")
                .is_ok_and(|v| v.split(',').any(|x| x.trim().parse::<u64>().ok() == Some(ord)))
        {
            self.submit("trace readback");
            let ok = self.wait_idle();
            let mut r = Vec::new();
            op_writes(seg, &w, &mut r);
            for (a, b) in r {
                let n = (b - a).min(64);
                let mut g = vec![0u8; n as usize];
                let gok = rd.bytes(a, &mut g);
                let words = |v: &[u8]| -> String {
                    v.chunks_exact(4)
                        .map(|c| format!("{:08x}", u32::from_le_bytes([c[0], c[1], c[2], c[3]])))
                        .collect::<Vec<_>>()
                        .join(" ")
                };
                eprintln!("[trace-rb {ord}] wait {ok:?} write range {a:#x}..{b:#x}: guest({gok}) {}", words(&g));
                match self.renderer.read_back_guest(a, n) {
                    Some(copies) => {
                        for (k, c) in copies.iter().enumerate() {
                            eprintln!("[trace-rb {ord}]   arena copy {k}: {}", words(c));
                        }
                    }
                    None => eprintln!("[trace-rb {ord}]   not in the arena"),
                }
            }
        }
        if pushed.is_ok() && self.renderer.pending() > 0 && self.renderer.lower.loop_budget_full() {
            // The unit's compute loops can cost half the loop budget: it ends here.
            self.submit("loop budget");
        }
        if pushed.is_ok() && self.renderer.pending() >= self.cfg.unit_ops.max(1) {
            // Units stay at most PSVI_RENDER_UNIT_OPS ops inside a segment too (the drive loop
            // splits only between segments): with PSVI_RENDER_SUBMIT_WAIT a hang names its
            // small op range in the pre-submit log.
            self.submit("unit size");
        }
        if pushed.is_ok() {
            self.note_tex_sources(rd, op.id.frame);
        }
        if pushed.is_ok() {
            self.stats.ops_lowered += 1;
            if self.pipes.op_unready() {
                // Its draw is skipped at record time if still not ready: what it writes must
                // count as missing for later readers.
                self.stats.ops_pipeline_not_ready += 1;
                let _ = self
                    .renderer
                    .lower
                    .refuse_host(&inp, "pipeline not compiled yet (outputs tainted)".into());
                self.note_writes(seg, op, false);
            } else {
                self.note_writes(seg, op, true);
                if let (Some(pb), Some(o)) = (self.pass_buffers.as_mut(), ord) {
                    pb.rendered.insert(o);
                }
            }
        } else {
            self.note_writes(seg, op, false);
        }
    }

    /// The emission inputs of an op's call-program stages `need` (slot, module id): the per-op
    /// resolve over the same memory (description, program key, walk), then each stage linked
    /// again ([`crate::callprog::prepare`], which checks the id against resolve's).
    fn prepare_calls(
        &mut self,
        rd: &LiveRead<'_>,
        scan: &SegmentOutput,
        sop: &Op,
        snapshot: psvi_ir::SnapshotId,
        need: &[(u8, u64)],
    ) -> Vec<(u64, Result<crate::callprog::EmitJob, String>)> {
        let t = Instant::now();
        let ud = match sop {
            Op::Draw(d) => d.user_data,
            Op::Dispatch(d) => d.user_data,
            _ => return need.iter().map(|&(_, id)| (id, Err("not a draw/dispatch".into()))).collect(),
        };
        let s = ud.start as usize;
        let words = scan.user_data.get(s..s + ud.total() as usize).unwrap_or(&[]);
        self.heap_begin();
        let outcome = self.resolve.resolve_op(
            rd,
            &psvi_resolve::stage::OpInput {
                index: 0,
                queue: scan.segment.queue,
                op: sop,
                snapshot,
                user_data: words,
                counts: ud.counts,
            },
        );
        self.heap_end(rd);
        let out = need
            .iter()
            .map(|&(slot, id)| {
                let job = outcome
                    .stages
                    .iter()
                    .find(|st| st.desc.slot == slot && st.live_call)
                    .ok_or_else(|| "per-op resolve has no live call stage".to_string())
                    .and_then(|st| {
                        crate::callprog::prepare(
                            st,
                            id,
                            self.shader_maps.get(&st.desc.code_addr),
                            rd,
                            rd,
                            self.profile,
                        )
                    });
                (id, job)
            })
            .collect();
        self.calls.stats.prepare_ns += t.elapsed().as_nanos() as u64;
        out
    }

    /// Right after the segment is resolved, before any op is refused or deferred: every
    /// call-program module of its draws/dispatches that was never requested is requested now
    /// (live priority). Before, the emission started only when an op reached lowering, so the
    /// modules of ops refused or deferred first were never emitted and their page-table writes
    /// stayed unbounded (`no_facts`) in every run; emitted, their facts reach the renderer
    /// through [`Self::learn_module_facts`] and the side file keeps them for the next run.
    fn request_calls_early(&mut self, rd: &LiveRead<'_>, scan: &SegmentOutput, seg: &ResolvedSegment) {
        if !cfg!(feature = "call-link-emit") || !self.cfg.call_programs {
            return;
        }
        for op in &seg.ops {
            let Some(w) = op.kind.shader_work() else { continue };
            let need = self.calls.unseen(
                w.stages
                    .get(&seg.stages)
                    .iter()
                    .filter(|sb| sb.call_link != 0)
                    .filter_map(|sb| sb.module.module_id.map(|id| (sb.slot, id))),
            );
            if need.is_empty() {
                continue;
            }
            let Some(sop) = scan.ops.get(op.id.op as usize) else { continue };
            let snapshot = match sop {
                Op::Draw(d) => d.snapshot,
                Op::Dispatch(d) => d.snapshot,
                _ => continue,
            };
            let for_refused = w.gpu_dependent || op.safe.is_some() || self.renderer.lower.refused_up_front(op);
            self.calls.stats.first_sights += 1;
            for (id, job) in self.prepare_calls(rd, scan, sop, snapshot, &need) {
                self.calls.request_early(id, job, for_refused);
            }
        }
    }

    /// Whether every call-program module of the op is emitted; on first sight queues the
    /// emissions (Err while pending or after a failure, with the reason). An op that waits
    /// ([`OpWait::Until`]) waits for pending emissions, its first sight's included: the first
    /// sight is not an observe-first step, only the emission (per-op resolve on this thread,
    /// then translation and spirv-val on the emission workers) not being done yet.
    #[allow(clippy::too_many_arguments)]
    fn call_ready(
        &mut self,
        rd: &LiveRead<'_>,
        scan: &SegmentOutput,
        sop: &Op,
        snapshot: psvi_ir::SnapshotId,
        seg: &ResolvedSegment,
        w: &ShaderWork,
    ) -> Result<(), String> {
        use crate::callprog::CallState;
        for (id, f) in self.calls.poll() {
            self.facts.extra.insert(id, Arc::new(f));
        }
        let mut need: Vec<(u8, u64)> = Vec::new();
        let mut pending = false;
        for sb in w.stages.get(&seg.stages) {
            if sb.call_link == 0 {
                continue;
            }
            let id = sb.module.module_id.ok_or("no module id")?;
            match self.calls.state.get(&id) {
                Some(CallState::Ready) => {}
                Some(CallState::Pending) => {
                    pending = true;
                    self.calls.promote(id);
                }
                Some(CallState::Failed(e)) => {
                    self.calls.stats.ops_failed += 1;
                    return Err(e.clone());
                }
                None => need.push((sb.slot, id)),
            }
        }
        if need.is_empty() && !pending {
            self.calls.stats.ops_ready += 1;
            return Ok(());
        }
        let wait = self.pipes.current_wait();
        if pending && !matches!(wait, OpWait::Until(_)) {
            // Not waiting: refused while emitting (as without wait modes).
            if wait == OpWait::Spent {
                self.pipes.note_call_wait(WaitEnd::NoBudget);
            }
            self.calls.stats.ops_pending += 1;
            return Err("module being emitted".into());
        }
        let first_sight = !need.is_empty();
        if first_sight {
            if !cfg!(feature = "call-link-emit") || !self.cfg.call_programs {
                return Err(
                    "linked live, not in the store (needs feature call-link-emit and \
                     PSVI_RENDER_CALL_PROGRAMS=1)"
                        .into(),
                );
            }
            // First sight: the stage inputs through the per-op resolve over the same memory.
            self.calls.stats.first_sights += 1;
            for (id, job) in self.prepare_calls(rd, scan, sop, snapshot, &need) {
                match job {
                    Ok(j) => self.calls.submit(j),
                    Err(e) => {
                        if self.calls.stats.examples.len() < 12 {
                            self.calls.stats.examples.push(format!("{id:016x}: {e}"));
                        }
                        self.calls.state.insert(id, CallState::Failed(e));
                    }
                }
            }
        }
        match wait {
            OpWait::Until(deadline) => {
                // Like the pipelines of a waiting op: wait for the emissions until the deadline.
                let t = Instant::now();
                loop {
                    for (id, f) in self.calls.poll() {
                        self.facts.extra.insert(id, Arc::new(f));
                    }
                    let mut pending = false;
                    for sb in w.stages.get(&seg.stages) {
                        if sb.call_link == 0 {
                            continue;
                        }
                        match sb.module.module_id.and_then(|id| self.calls.state.get(&id)) {
                            Some(CallState::Ready) => {}
                            Some(CallState::Pending) => pending = true,
                            Some(CallState::Failed(e)) => {
                                let e = e.clone();
                                self.pipes.note_call_wait(WaitEnd::Waited(t.elapsed()));
                                return Err(e);
                            }
                            None => return Err("no module id".into()),
                        }
                    }
                    if !pending {
                        self.pipes.note_call_wait(WaitEnd::Waited(t.elapsed()));
                        self.calls.stats.ops_ready += 1;
                        return Ok(());
                    }
                    if Instant::now() >= deadline {
                        self.pipes.note_call_wait(WaitEnd::TimedOut(t.elapsed()));
                        break;
                    }
                    std::thread::sleep(Duration::from_millis(1));
                }
            }
            OpWait::Spent => self.pipes.note_call_wait(WaitEnd::NoBudget),
            OpWait::No => {}
        }
        if first_sight {
            Err("module being emitted (first sight)".into())
        } else {
            self.calls.stats.ops_pending += 1;
            Err("module being emitted".into())
        }
    }

    /// The first stage of the op whose module needs host data PSVI does not write (ray query).
    fn unsupported_stage(&mut self, seg: &ResolvedSegment, w: &ShaderWork) -> Option<(u64, &'static str)> {
        for sb in w.stages.get(&seg.stages) {
            let Some(id) = sb.module.module_id else { continue };
            match self.resolve.programs().live_module(id) {
                Some(lm) => {
                    if let Some(why) = lm.module.info().ok().as_ref().and_then(unsupported_module) {
                        self.facts.unsupported.borrow_mut().insert(id, why);
                    }
                }
                None => {
                    let _ = self.facts.facts(id);
                }
            }
            let why = self.facts.unsupported.borrow().get(&id).copied();
            if let Some(why) = why {
                return Some((id, why));
            }
        }
        None
    }

    /// Feeds the lowering the address-write facts of the op's modules from their records:
    /// call-program and served live modules ([`StoreFacts::extra`]), then resolve's module
    /// records (live-emitted modules, then the store). A module without a record stays unknown.
    fn learn_module_facts(&mut self, seg: &ResolvedSegment, w: &ShaderWork) {
        // Facts of finished emissions and of call programs loaded from the side file.
        for (id, f) in self.calls.poll() {
            self.facts.extra.insert(id, Arc::new(f));
        }
        let extra = &self.facts.extra;
        let programs = self.resolve.programs();
        let unknown = RefCell::new(Vec::new());
        self.renderer.lower.note_module_facts(seg, w, |id| {
            if let Some(w) = extra.address_writes(id) {
                return Some(w);
            }
            let f = programs.facts(id).map(|f| f.address_writes);
            if f.is_none() {
                unknown.borrow_mut().push(id);
            }
            f
        });
        // The first unknown ids (the `no_facts` page-table writers' modules) with where they
        // are known from.
        for id in unknown.into_inner() {
            if self.facts_unknown_logged.len() < 24 && self.facts_unknown_logged.insert(id) {
                let sb = w
                    .stages
                    .get(&seg.stages)
                    .iter()
                    .find(|sb| sb.module.module_id == Some(id));
                self.log.line(&format!(
                    "PSVI-RENDER: no facts for module {id:#018x}: {} call_link={:#x} call_state={}",
                    self.resolve.programs().facts_origin(id),
                    sb.map_or(0, |sb| sb.call_link),
                    match self.calls.state.get(&id) {
                        None => "none".to_string(),
                        Some(s) => format!("{s:?}"),
                    }
                ));
            }
        }
    }

    /// [`Self::serve_live_modules`]; an op that waits (`wait`) waits for modules still being
    /// checked until its deadline, counted with the call-program waits.
    fn serve_live_modules_waiting(&mut self, seg: &ResolvedSegment, w: &ShaderWork, wait: OpWait) -> Result<(), String> {
        let t = Instant::now();
        let mut waited = false;
        loop {
            match self.serve_live_modules(seg, w) {
                Err(why) if why.ends_with(crate::callprog::LIVE_PENDING) => match wait {
                    OpWait::Until(deadline) if Instant::now() < deadline => {
                        waited = true;
                        std::thread::sleep(Duration::from_millis(1));
                    }
                    OpWait::Until(_) => {
                        self.pipes.note_call_wait(WaitEnd::TimedOut(t.elapsed()));
                        return Err(why);
                    }
                    OpWait::Spent => {
                        self.pipes.note_call_wait(WaitEnd::NoBudget);
                        return Err(why);
                    }
                    OpWait::No => return Err(why),
                },
                r => {
                    if waited {
                        self.pipes.note_call_wait(WaitEnd::Waited(t.elapsed()));
                    }
                    return r;
                }
            }
        }
    }

    /// Serves the op's live-translated modules to the store compiler (idempotent); Err (the
    /// refusal reason) for a failed module.
    fn serve_live_modules(&mut self, seg: &ResolvedSegment, w: &ShaderWork) -> Result<(), String> {
        // Modules checked meanwhile (spirv-val on the emission workers) are ready now.
        for (id, f) in self.calls.poll() {
            self.facts.extra.insert(id, Arc::new(f));
        }
        for sb in w.stages.get(&seg.stages).iter().filter(|sb| sb.call_link == 0) {
            let Some(id) = sb.module.module_id else { continue };
            let Some(lm) = self.resolve.programs().live_module(id) else { continue };
            match self.calls.serve_live(&lm) {
                Ok(Some(f)) => {
                    self.stats.live_modules += 1;
                    self.facts.extra.insert(id, Arc::new(f));
                }
                Ok(None) => {}
                Err(why) => return Err(format!("live translation {id:016x}: {why}")),
            }
        }
        Ok(())
    }

    /// Requests the pipelines of every draw/dispatch of a resolved segment before any is
    /// lowered (any wait mode but off), so the compile threads build them in parallel and a
    /// waiting op waits for the longest compile, not for the sum. Ops that will wait are
    /// requested as needed now, the others behind them. Deferred (GPU-dependent) ops are
    /// requested from their first walk when its modules are known. Ops lowering will refuse
    /// anyway (resolve's safe lane, GPU-dependent walks without defer, unsupported modules),
    /// call programs (their request needs the emitted module) and ops whose description
    /// cannot be known yet (a module still translating) are left to lowering.
    fn request_upfront(&mut self, scan: &SegmentOutput, seg: &ResolvedSegment) {
        use psvi_backend::render::producer::{classify, pipeline_desc};
        for op in &seg.ops {
            let Some(w) = op.kind.shader_work().copied() else { continue };
            let skip = |s: &Self, why: UpfrontSkip| s.pipes.lock().upfront_skip[why as usize] += 1;
            let call = w.stages.get(&seg.stages).iter().any(|sb| sb.call_link != 0);
            match upfront_plan(op.safe.is_some(), w.gpu_dependent, self.cfg.defer, call) {
                Err(why) => {
                    skip(self, why);
                    continue;
                }
                Ok(UpfrontModules::KnownOnly) => {
                    // Every module known already (store or served live module): a request
                    // whose module is missing would end in the safe lane for the real op too.
                    let known = w.stages.get(&seg.stages).iter().all(|sb| {
                        sb.module.module_id.is_some_and(|id| self.facts.facts(id).is_some())
                    });
                    if !known || self.unsupported_stage(seg, &w).is_some() {
                        skip(self, UpfrontSkip::GpuDependent);
                        continue;
                    }
                }
                Ok(UpfrontModules::Serve) => {
                    if self.unsupported_stage(seg, &w).is_some() || self.serve_live_modules(seg, &w).is_err() {
                        skip(self, UpfrontSkip::Module);
                        continue;
                    }
                }
            }
            let Some(sop) = scan.ops.get(op.id.op as usize) else { continue };
            let snapshot = match sop {
                Op::Draw(d) => d.snapshot,
                Op::Dispatch(d) => d.snapshot,
                _ => continue,
            };
            let prim = self.resolve.regs(snapshot).map_or(0, |f| f.uc(0x242) & 0x3f);
            let now = classify(seg, op, sop, prim).is_some_and(|c| self.pipes.mode.waits(c));
            if let Some(d) = pipeline_desc(seg, op, &self.facts) {
                if w.gpu_dependent {
                    self.pipes.lock().upfront_deferred += 1;
                }
                self.pipes.request_upfront(&d, now, w.gpu_dependent.then_some(op.id));
            } else {
                skip(self, UpfrontSkip::NoDesc);
            }
        }
        self.log_pipe_notes();
    }

    /// Logs the producer-wait events seen for the first time (`PSVI-RENDER: pipeline wait`).
    fn log_pipe_notes(&mut self) {
        for n in self.pipes.take_notes() {
            self.log.line(&format!("PSVI-RENDER: pipeline wait ({}): {n}", self.pipes.mode.name()));
        }
        for n in self.pipes.take_failures() {
            self.log.line(&format!("PSVI-RENDER: pipeline failed: {n}"));
        }
    }

    /// The report line's carried-taint part (`Lowering::taint_carry`): the carried taint at the
    /// last frame start, then cumulative counters (the interval's refusals are in the line's
    /// `upstream-carried=` category).
    fn taint_carry_report(&self, line: String) -> String {
        let lw = &self.renderer.lower;
        if lw.taint_carry == psvi_backend::render::TaintCarry::Off {
            return line;
        }
        let (f, c) = (&lw.carry_last, &lw.carry_stats);
        format!(
            "{line} | taint_carry mode={} frames={} expired(kib={} images={} all={}) frame_start: ranges={} kib={} images={} all={} | refused={} unrefused={} wildcard={} healed_kib={} cpu_healed_kib={} host_healed_kib={} healed_images={} pt_dropped={}",
            lw.taint_carry.name(),
            lw.taint_carry_frames.map_or_else(|| "-".to_string(), |n| n.to_string()),
            c.expired_bytes >> 10,
            c.expired_images,
            c.expired_all,
            f.ranges,
            f.bytes >> 10,
            f.images,
            f.all,
            c.refused,
            c.unrefused,
            c.unrefused_wildcard,
            c.healed_bytes >> 10,
            c.healed_cpu_bytes >> 10,
            c.healed_host_bytes >> 10,
            c.healed_images,
            c.page_table_dropped,
        )
    }

    /// Logs the carried-taint examples not logged yet (`PSVI-TAINT-CARRY:` lines: the first hit
    /// per reading module, at most 256, with the op's tag and kind and the producer's tag).
    fn log_carry_examples(&mut self) {
        let c = &mut self.renderer.lower.carry_stats;
        for e in &c.examples[c.examples_logged.min(c.examples.len())..] {
            self.log.line(&format!("PSVI-TAINT-CARRY: {e}"));
        }
        c.examples_logged = c.examples.len();
    }

    /// Records an op's writes of this frame (rendered or not) for `PSVI_DIAG_ROOTS` and the
    /// deferred resolve.
    fn note_writes(&mut self, seg: &ResolvedSegment, op: &ResolvedOp, rendered: bool) {
        self.last_noted = Some(rendered);
        if self.tex_sources.is_some() {
            self.note_tex_writer(seg, op, rendered);
        }
        let Some(w) = op.kind.shader_work() else {
            return;
        };
        let cause = if !rendered { self.defer_cause.clone() } else { None };
        if !rendered && self.roots.is_some() {
            self.note_root(seg, w);
        }
        if !self.cfg.defer {
            return;
        }
        if !rendered && self.capture_assist.is_some() {
            let mut ranges = Vec::new();
            let all = op_writes(seg, w, &mut ranges) && self.renderer.lower.writes_anywhere(seg, w);
            let mut kept = Vec::new();
            for (a, b) in ranges {
                if b - a > (32 << 20) || !self.assist_provide(a, b) {
                    kept.push((a, b));
                }
            }
            self.stats.assist_refused_ops += 1;
            self.unrendered.extend(kept);
            if all {
                self.unrendered_all = true;
            }
            return;
        }
        // PSVI_RENDER_TRACE_ADDR=<hex address>: every op whose writes cover it (stderr).
        if let Ok(v) = std::env::var("PSVI_RENDER_TRACE_ADDR")
            && let Ok(x) = u64::from_str_radix(v.trim_start_matches("0x"), 16)
        {
            let mut r = Vec::new();
            let all = op_writes(seg, w, &mut r);
            if hits(&r, x, x + 1) || (all && !rendered) {
                let ord = self.oracle.as_ref().and_then(|g| g.ordinal(op.id.op));
                let mods: Vec<String> = w
                    .stages
                    .get(&seg.stages)
                    .iter()
                    .map(|sb| format!("{:016x?}", sb.module.module_id))
                    .collect();
                let why = if rendered {
                    String::new()
                } else {
                    psvi_backend::render::lower::DIAG_LAST_REFUSAL.lock().map(|g| g.clone()).unwrap_or_default()
                };
                eprintln!(
                    "[trace-addr {x:#x}] tag {} oracle op {ord:?} rendered {rendered} page-table {all} modules {mods:?} ranges {:x?} cause {cause:x?} refusal {why}",
                    self.tag,
                    r.iter().filter(|(a, b)| *a <= x && x < *b).collect::<Vec<_>>()
                );
            }
        }
        if rendered && std::env::var_os("PSVI_RENDER_TRACE_ORD").is_some() {
            let mut r = Vec::new();
            op_writes(seg, w, &mut r);
            let ord = self.oracle.as_ref().and_then(|g| g.ordinal(op.id.op));
            for (a, b) in r {
                self.writer_log.push((a, b, self.tag, ord));
            }
        }
        if rendered {
            let mut v = Vec::new();
            op_writes(seg, w, &mut v);
            self.rendered_writes.extend(v);
            self.write_seq += 1;
            let n = self.rendered_writes.len() - self.rendered_seq.len();
            self.rendered_seq
                .extend(std::iter::repeat_n(self.write_seq, n));
        } else if {
            let mut v = Vec::new();
            let all = op_writes(seg, w, &mut v);
            self.unrendered.extend(v);
            all
        } && self.renderer.lower.writes_anywhere(seg, w)
        {
            // PSVI_DIAG_PTW=1: every page-table writer that did not render (at most
            // DIAG_PTW_LINES), and why; the frame's first is its all-memory root (from then on
            // every GPU-written piece of the frame is refused under defer).
            if self.diag_ptw_lines < DIAG_PTW_LINES
                && psvi_backend::render::lower::DIAG_LAST_REFUSAL_ON.load(std::sync::atomic::Ordering::Relaxed)
            {
                self.diag_ptw_lines += 1;
                let why = psvi_backend::render::lower::DIAG_LAST_REFUSAL
                    .lock()
                    .map(|g| g.clone())
                    .unwrap_or_default();
                let mods: Vec<String> = w
                    .stages
                    .get(&seg.stages)
                    .iter()
                    .map(|sb| {
                        // Written buffers whose V# resolve could not place (stray descriptors).
                        let stray: Vec<String> = sb
                            .buffers
                            .get(&seg.buffers)
                            .iter()
                            .filter(|b| {
                                (b.access.written || b.access.atomic)
                                    && b.range.address != 0
                                    && b.range.bytes != 0
                                    && (b.range.bytes > 1 << 32
                                        || b.range.address.checked_add(b.range.bytes).is_none_or(|e| e > 1 << 44))
                            })
                            .map(|b| format!("{:08x?} {:#x}+{:#x}", b.vsharp, b.range.address, b.range.bytes))
                            .collect();
                        format!("stage {} module {:016x?} stray {stray:?}", sb.stage, sb.module.module_id)
                    })
                    .collect();
                self.log.line(&format!(
                    "DIAG-PTW frame {:?} op {}: {} page-table writer not rendered ({}, {:?}, {}); cause {cause:x?}; last refusal: {why}",
                    self.frame,
                    self.tag,
                    if self.unrendered_all { "another" } else { "first" },
                    if matches!(op.kind, ResolvedKind::Draw(_)) { "draw" } else { "dispatch" },
                    self.renderer.lower.page_table_writes(seg, w),
                    mods.join(", ")
                ));
            }
            self.unrendered_all = true;
        }
    }

    /// `PSVI_DIAG_ROOTS`: records the refused op (tag `self.tag`) as a root or as chained to
    /// the root whose taint refused it.
    fn note_root(&mut self, seg: &ResolvedSegment, w: &ShaderWork) {
        let Some(r) = self.roots.as_mut() else {
            return;
        };
        if let Some(example) = record_refused_root(
            r,
            &mut self.renderer.lower,
            self.tag,
            self.defer_cause.take(),
            seg,
            w,
        ) {
            self.log.line(&example);
        }
    }

    /// Capture assist: `[a, b)` from the capture's memory at this frame's call into the
    /// overlay and the arena; no longer tainted; a rendered write for the deferred resolve.
    fn assist_provide(&mut self, a: u64, b: u64) -> bool {
        let Some((cap, calls)) = &self.capture_assist else {
            return false;
        };
        // Supplied once per frame (the capture's bytes do not change within a frame).
        if covered(&self.assist_frame, a, b) {
            self.renderer.lower.host_provided_again(a, b);
            self.rendered_writes.push((a, b));
            self.write_seq += 1;
            self.rendered_seq.push(self.write_seq);
            return true;
        }
        // The bytes are staged through the frame's arena region: a budget per frame.
        let budget = std::env::var("PSVI_RENDER_CAPTURE_ASSIST_MIB")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(256)
            << 20;
        let used: u64 = self.assist_frame.iter().map(|(x, y)| y - x).sum();
        if used + (b - a) > budget {
            self.stats.assist_over_budget += 1;
            return false;
        }
        let f = self.frame.unwrap_or(0) as usize;
        let call = calls[f.min(calls.len() - 1)];
        let mut v = vec![0u8; (b - a) as usize];
        if cap.memory_at(call).read(a, &mut v).is_err() {
            self.stats.assist_unreadable += 1;
            return false;
        }
        self.write_guest_as(a, &v, false);
        self.renderer.lower.host_provided(a, b);
        self.resolve.dirty.remove(a, b - a);
        if let Some(now) = &mut self.now {
            now.remove(a, b - a);
        }
        self.rendered_writes.push((a, b));
        self.write_seq += 1;
        self.rendered_seq.push(self.write_seq);
        self.stats.assist_ranges += 1;
        self.stats.assist_bytes += b - a;
        self.assist_frame.push((a, b));
        if self.assist_frame.len() > 64 {
            self.assist_frame = merged(std::mem::take(&mut self.assist_frame));
        }
        true
    }

    /// Writes `data` at `addr` where it differs from `cur` (what guest memory holds), in runs
    /// (gaps under 64 equal bytes are written along). Returns the bytes written.
    fn write_back(&mut self, addr: u64, data: &[u8], cur: Option<&[u8]>) -> u64 {
        let Some(cur) = cur.filter(|c| c.len() == data.len()) else {
            self.write_guest_as(addr, data, self.from_gpu);
            return data.len() as u64;
        };
        let n = data.len();
        let (mut i, mut written) = (0usize, 0u64);
        while i < n {
            if data[i] == cur[i] {
                i += 1;
                continue;
            }
            let (s, mut last, mut j) = (i, i, i);
            while j < n && j - last < 64 {
                if data[j] != cur[j] {
                    last = j;
                }
                j += 1;
            }
            let e = last + 1;
            self.write_guest_as(addr + s as u64, &data[s..e], self.from_gpu);
            written += (e - s) as u64;
            i = e;
        }
        written
    }

    /// Bytes into guest memory (live: the host's memory, as a GPU writes unified memory; a
    /// replay: the memory's overlay). `from_gpu`: the bytes came from the arena (only cached
    /// textures over them are invalidated); else the arena re-reads them too.
    fn write_guest_as(&mut self, addr: u64, data: &[u8], from_gpu: bool) {
        let len = data.len() as u64;
        let end = addr.saturating_add(len);
        // Canonical pieces of the range (aliased memory: one physical page under several
        // guest addresses), in guest order.
        let mut canon: Vec<(u64, u64)> = Vec::new();
        let aliases = self.resolve.dirty.aliases().filter(|m| m.may_alias(addr, len)).cloned();
        match &aliases {
            Some(m) => m.canonical(addr, len, &mut canon),
            None => canon.push((addr, len)),
        }
        if self.mem.overlay_enabled() {
            self.mem.overlay_write(addr, data);
            // The overlay is keyed by guest address: aliased memory is written through every
            // address that shows it (the host's memory does that by itself).
            if let Some(m) = &aliases {
                let mut off = 0u64;
                for &(c, n) in &canon {
                    let Some(piece) = data.get(off as usize..(off + n) as usize) else {
                        break;
                    };
                    let orig = addr + off;
                    if c != orig {
                        self.mem.overlay_write(c, piece);
                    }
                    let mem = &self.mem;
                    crate::defer_deps::other_addresses(m, c, c + n, |o, po, pn| {
                        if o != orig + po {
                            mem.overlay_write(o, &piece[po as usize..(po + pn) as usize]);
                        }
                    });
                    off += n;
                }
            }
        } else {
            let _ = CompleteHost::write(&*self.host, addr, data);
        }
        if self.cfg.defer {
            // Walks made before this are stale where they loaded these bytes.
            for &(c, n) in &canon {
                self.seg_changed.push(c, c.saturating_add(n));
            }
        }
        if from_gpu {
            self.renderer.lower.gpu_bytes_in_guest(addr, end);
        } else {
            self.renderer.lower.memory_changed(addr, end);
        }
    }

    /// [`Self::write_back`] of bytes read back from the arena.
    fn write_back_from_gpu(&mut self, addr: u64, data: &[u8], cur: Option<&[u8]>) -> u64 {
        self.from_gpu = true;
        let w = self.write_back(addr, data, cur);
        self.from_gpu = false;
        w
    }

    /// Waits until every submitted unit completed.
    /// Read-only uniform buffers of the op the CPU-write source does not cover and no GPU op
    /// wrote: those whose guest bytes are new to [`Self::ubo_recheck`] or changed are marked
    /// changed in the arena (re-read before the op: `Lowering::push` refreshes first). The
    /// op's taint is not touched (a CPU write the check sees heals nothing it would not see).
    fn recheck_ubos(&mut self, rd: &LiveRead<'_>, seg: &ResolvedSegment, w: &ShaderWork) {
        use psvi_ir::resolved::AccessUsage as U;
        if self.ubo_recheck.is_none() {
            return;
        }
        let mut buf = Vec::new();
        for a in seg.op_accesses(w) {
            let (lo, n) = (a.range.address, a.range.bytes);
            if !a.read
                || a.write
                || a.usage != U::UniformBuffer
                || !self.ubo_recheck.as_ref().is_some_and(|u| u.eligible(n))
                || (self.mem.writes_covered(lo, lo + n) && !self.ubo_recheck.as_ref().is_some_and(|u| u.include_covered))
                || self.gpu_written().overlaps(lo, n)
            {
                continue;
            }
            buf.clear();
            buf.resize(n as usize, 0);
            if !rd.bytes(lo, &mut buf) {
                continue;
            }
            if self.ubo_recheck.as_mut().is_some_and(|u| u.stale(lo, &buf)) {
                self.renderer.lower.arena.memory_changed(lo, lo + n);
            }
        }
    }

    /// `PSVI_RENDER_TRACE_MODULE` (diagnostics): the open unit is submitted and waited for,
    /// then every buffer read of the op (first 64 bytes) is logged as guest memory has it and
    /// as the arena holds it, with whether the CPU-write source covers it, a refresh of it is
    /// pending and resolve's GPU-written set overlaps it. Bounded: [`Self::trace_modules_left`].
    fn trace_module_inputs(&mut self, rd: &LiveRead<'_>, seg: &ResolvedSegment, w: &ShaderWork) {
        use psvi_ir::resolved::AccessUsage as U;
        self.submit("trace module");
        let ok = self.wait_idle();
        let mods: Vec<String> = w
            .stages
            .get(&seg.stages)
            .iter()
            .map(|sb| format!("{:016x?}", sb.module.module_id))
            .collect();
        self.log.line(&format!(
            "[trace-module] tag {} frame {:?} modules {mods:?} wait {ok:?} gpu_dependent {}",
            self.tag, self.frame, w.gpu_dependent
        ));
        for (i, a) in seg.op_accesses(w).iter().enumerate() {
            if !a.read || !matches!(a.usage, U::UniformBuffer | U::StorageBuffer) {
                continue;
            }
            let (lo, n) = (a.range.address, a.range.bytes.min(64));
            let mut g = vec![0u8; n as usize];
            let gok = rd.bytes(lo, &mut g);
            let covered = self.mem.writes_covered(lo, lo + n);
            let dirty = self.renderer.lower.arena.dirty_overlaps(lo, lo + n);
            let gpu = self.gpu_written().overlaps(lo, n);
            let arena = match self.renderer.read_back_guest(lo, n) {
                Some(c) => c.iter().map(|v| hex_words(v)).collect::<Vec<_>>().join(" | "),
                None => "not in the arena".into(),
            };
            self.log.line(&format!(
                "[trace-module]   access {i} {:?} {lo:#x}+{:#x} write {} host_only {} cover {covered} refresh_pending {dirty} gpu_written {gpu}",
                a.usage, a.range.bytes, a.write, a.host_only
            ));
            self.log.line(&format!("[trace-module]     guest({gok}) {}", hex_words(&g)));
            self.log.line(&format!("[trace-module]     arena {arena}"));
        }
    }

    /// The arguments of an indirect thread-dimension dispatch as the GPU holds them: the open
    /// unit is submitted and every submitted unit waited for, then the three words are read
    /// back from the upload arena. The reference's command processor reads these words on the
    /// CPU from guest memory; the GPU's writes of them (often through the address page table,
    /// which the CPU-side taint does not see) are not in guest memory yet, so a guest read gives
    /// last frame's counts or unrelated bytes (gold-1b: 29 ops over the cap on float words
    /// whose arena words were plausible counts). The direct dispatch the reference's store
    /// holds the module for then runs with these counts. `None` (guest memory is read): not
    /// such an op, switched off, the wait failed or the words are in no arena extent.
    fn thread_dims_from_gpu(&mut self, sop: &Op) -> Option<(u64, [u32; 3])> {
        if !self.dims_from_gpu {
            return None;
        }
        let a = psvi_backend::render::indirect_thread_dims_address(sop)?;
        // No extent holds the words: the readback after the wait would find none either (a
        // submit makes no extents), so the round trip is skipped.
        if !self.renderer.thread_dims_in_arena(a) {
            self.dims_no_extent += 1;
            return None;
        }
        self.dims_readbacks += 1;
        self.submit("thread dims readback");
        self.wait_idle().ok()?;
        Some((a, self.renderer.read_back_thread_dims(a)?))
    }

    fn wait_idle(&mut self) -> Result<(), &'static str> {
        if self.stopped.is_some() {
            return Err("rendering stopped");
        }
        let v = self.last_value;
        if RenderSide::completed(self) >= v {
            return Ok(());
        }
        let t = Instant::now();
        let r = self.ctx.queue().wait(v, Some(Duration::from_secs(10)));
        self.stats.defer.waits += 1;
        self.stats.defer.wait_ns += t.elapsed().as_nanos() as u64;
        match r {
            Ok(_) => Ok(()),
            Err(psvi_vk::VkError::Timeout(_)) => Err("producer wait timed out (10 s)"),
            Err(e) => {
                self.stop(format!("timeline wait for producers: {e}"), true);
                Err("device error")
            }
        }
    }

    /// [`crate::tex_sources`]: the write accesses of an op (rendered or not), by usage.
    fn note_tex_writer(&mut self, seg: &ResolvedSegment, op: &ResolvedOp, rendered: bool) {
        use psvi_ir::resolved::AccessUsage as U;
        let Some(w) = op.kind.shader_work() else {
            return;
        };
        let frame = op.id.frame;
        let tag = self.tag;
        let first = w.accesses.start as usize;
        if self.tex_writers.len() > 500_000 {
            self.tex_writers.clear();
        }
        for (i, a) in seg.op_accesses(w).iter().enumerate() {
            if !a.write {
                continue;
            }
            let kind = match a.usage {
                U::StorageBuffer => "storage-buffer",
                U::StorageImage => "storage-image",
                U::PageTable | U::ImageHeap => continue,
                _ => "other",
            };
            let map = &mut self.tex_writers;
            psvi_backend::render::lower::access_pieces(seg, w, first + i, a, |lo, hi| {
                map.insert(lo, (hi, kind, frame, rendered, tag));
            });
        }
    }

    /// [`crate::tex_sources`]: what the host knows of a sampled surface (guest bytes all zero,
    /// its last writer).
    fn tex_facts(&self, rd: &LiveRead<'_>, g: &psvi_backend::render::GuestSample) -> crate::tex_sources::Facts {
        // The first MiB (heap elements are many; a surface written at all is rarely zero there).
        let n = g.bytes.clamp(1, 1 << 20) as usize;
        let mut buf = vec![0u8; n];
        let zero = rd.bytes(g.address, &mut buf).then(|| buf.iter().all(|&b| b == 0));
        let end = g.address + g.bytes.max(1);
        let writer = self
            .tex_writers
            .range(..end)
            .rev()
            .take(64)
            .find(|(_, v)| v.0 > g.address)
            .map(|(_, v)| (v.1, v.2, v.3, v.4));
        crate::tex_sources::Facts { zero, writer }
    }

    /// [`crate::tex_sources`]: the sampled surfaces the op just lowered bound from guest memory,
    /// judged against the GPU-written set as of the op.
    fn note_tex_sources(&mut self, rd: &LiveRead<'_>, frame: u32) {
        let Some(mut t) = self.tex_sources.take() else {
            return;
        };
        let samples = std::mem::take(&mut self.renderer.lower.sampled_guest);
        if let Some(line) = t.start(frame) {
            self.log.line(&line);
        }
        for g in &samples {
            let gpu = self.gpu_written().overlaps(g.address, g.bytes.max(1));
            let c = crate::tex_sources::Class::of(g, gpu);
            let facts = if c.neither() && t.is_new(frame, g, c) {
                self.tex_facts(rd, g)
            } else {
                crate::tex_sources::Facts::default()
            };
            t.note(frame, g, c, facts);
        }
        self.tex_sources = Some(t);
    }

    /// [`crate::tex_sources`]: heap elements admitted from guest memory.
    fn note_heap_sources(&mut self, rd: &LiveRead<'_>) {
        // Taken whether the diagnostic is on or not (the list would grow).
        let admitted = self
            .renderer
            .lower
            .heap
            .as_mut()
            .map(|h| std::mem::take(&mut h.admitted_guest))
            .unwrap_or_default();
        let Some(mut t) = self.tex_sources.take() else {
            return;
        };
        for g in &admitted {
            let gpu = self.gpu_written().overlaps(g.address, g.bytes.max(1));
            let c = crate::tex_sources::Class::of(g, gpu);
            let facts = if c.neither() {
                self.tex_facts(rd, g)
            } else {
                crate::tex_sources::Facts::default()
            };
            t.note_heap(g, c, facts);
        }
        self.tex_sources = Some(t);
    }

    /// The GPU-written set as of the op being lowered (resolve's own outside a segment).
    fn gpu_written(&self) -> &psvi_resolve::dirty::GpuDirty {
        self.now.as_ref().unwrap_or(&self.resolve.dirty)
    }

    /// Splits pending pieces (canonical) into runs by where their bytes come from
    /// ([`crate::defer_deps::classify`]: rendered ops of this frame, command-processor writes
    /// known on the CPU, or an earlier frame's rendered ops while refused writes are carried
    /// and the arena persists); the error is the reason and the piece. No side effects.
    #[allow(clippy::type_complexity)]
    fn classify_pieces(
        &self,
        pieces: &[(u64, u64)],
    ) -> Result<Vec<(u64, u64, Source)>, (&'static str, u64, u64)> {
        use psvi_backend::render::TaintCarry as C;
        let carried = matches!(self.renderer.lower.taint_carry, C::Refuse | C::Strict)
            && self.cfg.arena_persist_mib > 0;
        let f = crate::defer_deps::FrameWrites {
            unrendered_all: self.unrendered_all,
            unrendered: &self.unrendered,
            cp: &self.cp_frame,
            rendered: &self.rendered_writes,
        };
        let mut out = Vec::new();
        for &(a, b) in pieces {
            crate::defer_deps::classify(
                a,
                b,
                &f,
                carried,
                |x, y| self.renderer.lower.tainted(x, y).is_some(),
                &mut out,
            )
            .map_err(|e| (e, a, b))?;
        }
        Ok(out)
    }

    /// Brings classified runs back from the GPU into guest memory: one submit of the open
    /// unit, one wait, then every arena run read from its one arena place in one GPU copy and
    /// one wait (`read_back_guest_many`); command-processor writes are replayed on the CPU.
    /// Afterwards the runs are no longer GPU-written. A run of `own` (the pieces of the op
    /// being deferred) that cannot be brought back fails the call; other runs (pieces of later
    /// ops of the batch) are left as they are.
    fn fetch(
        &mut self,
        rd: &LiveRead<'_>,
        runs: &[(u64, u64, Source)],
        own: &[(u64, u64)],
    ) -> Result<(), &'static str> {
        if runs.is_empty() {
            return Ok(());
        }
        if self.renderer.pending() > 0 {
            self.submit("deferred resolve: producers");
        }
        self.wait_idle()?;
        let from_arena: Vec<(u64, u64)> = runs
            .iter()
            .filter(|r| r.2 != Source::Cp)
            .map(|&(a, b, _)| (a, b - a))
            .collect();
        let mut arena = if from_arena.is_empty() {
            Vec::new()
        } else {
            self.stats.defer.readbacks += 1;
            self.renderer.read_back_guest_many(&from_arena)
        }
        .into_iter();
        let mut failed: Option<&'static str> = None;
        for &(a, b, src) in runs {
            let n = b - a;
            let mine = hits(own, a, b);
            let mut fail = |me: &mut Self, why: &'static str| {
                if mine {
                    if failed.is_none() {
                        me.defer_piece = Some((a, b));
                    }
                    failed = failed.or(Some(why));
                } else {
                    me.stats.defer.batch_pieces_skipped += 1;
                }
            };
            if src == Source::Cp {
                match self.replay_cp(rd, a, b, 0) {
                    Ok(()) => self.forget_gpu_written(a, b),
                    Err(e) => fail(self, e),
                }
                continue;
            }
            let mut cur = vec![0u8; n as usize];
            let ok = rd.bytes(a, &mut cur);
            let Some(bytes) = arena
                .next()
                .flatten()
                .and_then(|c| pick_copy(vec![c], ok.then_some(&cur[..])))
            else {
                // How much of the piece live extents hold: none (never entered, or a transient
                // extent of an earlier frame that was dropped) or part of it.
                let some = self.renderer.lower.arena.covered(a, n) > 0;
                if ok && crate::defer_deps::lost_earlier(src, some, &self.prev_rendered, a, b) {
                    // Guest memory is the truth for it (as for an expired taint's bytes).
                    self.stats.defer.earlier_from_guest += 1;
                    self.stats.defer.earlier_from_guest_bytes += n;
                    self.forget_gpu_written(a, b);
                    continue;
                }
                fail(
                    self,
                    match (src, some) {
                        (Source::Earlier, false) if !ok => "not in the arena (written in an earlier frame; guest memory unreadable)",
                        (Source::Earlier, false) => "not in the arena (rendered in the previous frame; no byte in an extent)",
                        (Source::Earlier, true) => "not in the arena (written in an earlier frame; partly in extents)",
                        (_, false) => "not in the arena (written in this frame; no byte in an extent)",
                        (_, true) => "not in the arena (written in this frame; partly in extents)",
                    },
                );
                continue;
            };
            self.stats.defer.readback_ranges += 1;
            self.stats.defer.readback_bytes += n;
            if src == Source::Earlier {
                self.stats.defer.earlier_frame_pieces += 1;
            }
            // The arena already holds these bytes: guest memory only.
            let w = self.write_back_from_gpu(a, &bytes, ok.then_some(&cur[..]));
            self.stats.defer.written_back_bytes += w;
            if src == Source::RenderedCp {
                let last = self
                    .rendered_writes
                    .iter()
                    .zip(&self.rendered_seq)
                    .filter(|((x, y), _)| *x < b && a < *y)
                    .map(|(_, &q)| q)
                    .max()
                    .unwrap_or(0);
                if let Err(e) = self.replay_cp(rd, a, b, last) {
                    fail(self, e);
                    continue;
                }
            }
            self.forget_gpu_written(a, b);
        }
        failed.map_or(Ok(()), Err)
    }

    /// A brought-back piece `[a, b)` (canonical) is no longer GPU-written: guest memory holds
    /// its bytes. An op lowered later that writes it puts it back (its writes enter the set
    /// when it is lowered).
    fn forget_gpu_written(&mut self, a: u64, b: u64) {
        self.resolve.dirty.remove(a, b - a);
        if let Some(now) = &mut self.now {
            now.remove(a, b - a);
        }
    }

    /// Performs this frame's command-processor writes over `[a, b)` again, in stream order,
    /// once the GPU work before them completed (what the complete stage does later anyway):
    /// payload data as stored, copies from guest memory (or from the GPU where the source is
    /// GPU-written).
    fn replay_cp(
        &mut self,
        rd: &LiveRead<'_>,
        a: u64,
        b: u64,
        after_seq: u64,
    ) -> Result<(), &'static str> {
        let mut writes: Vec<(u64, Vec<u8>)> = Vec::new();
        for c in self
            .cp_log
            .iter()
            .filter(|c| c.dst < b && a < c.end && c.seq > after_seq)
        {
            let n = c.end - c.dst;
            let bytes = match (&c.data, c.src) {
                (Some(d), _) if d.len() as u64 == n => d.clone(),
                (_, Some(src)) => {
                    if self.gpu_written().overlaps(src, n) {
                        return Err("command-processor copy from GPU-written memory");
                    }
                    let mut v = vec![0u8; n as usize];
                    if !rd.bytes(src, &mut v) {
                        return Err("command-processor copy source unreadable");
                    }
                    v
                }
                _ => return Err("command-processor write not known on the CPU"),
            };
            writes.push((c.dst, bytes));
        }
        for (dst, bytes) in writes {
            let mut cur = vec![0u8; bytes.len()];
            let ok = rd.bytes(dst, &mut cur);
            let w = self.write_back(dst, &bytes, ok.then_some(&cur[..]));
            self.stats.defer.readback_ranges += 1;
            self.stats.defer.readback_bytes += bytes.len() as u64;
            self.stats.defer.written_back_bytes += w;
        }
        Ok(())
    }

    /// Resolves the listed draws/dispatches of the segment again (memory as of now); the new
    /// walks carry the position of [`crate::defer_deps::Changed`] they were made at.
    fn reresolve_ops(
        &mut self,
        rd: &LiveRead<'_>,
        scan: &SegmentOutput,
        first_index: u32,
        ids: &[u32],
    ) -> Alt {
        let t = Instant::now();
        let made = self.seg_changed.mark();
        let items = self.resolve.items(scan, first_index);
        let work: Vec<_> = items
            .into_iter()
            .enumerate()
            .filter(|(i, _)| ids.contains(&(*i as u32)))
            .filter_map(|(_, it)| it)
            .collect();
        let mut seg = ResolvedSegment::default();
        seg.begin(scan);
        self.heap_begin();
        let res = self.resolve.resolve_items(rd, &work, &mut seg);
        self.heap_end(rd);
        let mut at = HashMap::new();
        let mut fills = HashMap::new();
        for (it, r) in work.iter().zip(res) {
            if let Some(k) = r.out {
                fills.insert(it.id.op, buffer_fill(r.fill));
                at.insert(
                    it.id.op,
                    (
                        k as usize,
                        Walk {
                            loads: r.loads,
                            hint: r.gpu_loads,
                            writes: r.writes,
                            made,
                        },
                    ),
                );
            }
        }
        self.stats.defer.reresolved_ops += work.len() as u64;
        self.stats.defer.reresolve_ns += t.elapsed().as_nanos() as u64;
        Alt { seg, at, fills }
    }

    /// The deferral of this op is traced (`PSVI_RENDER_TRACE_TAG`, or `PSVI_RENDER_TRACE_ORD`
    /// with an oracle).
    fn defer_traced(&self, s: u32) -> bool {
        self.trace_tags.contains(&(self.tag + 1))
            || self.oracle.as_ref().and_then(|g| g.ordinal(s)).is_some_and(|o| {
                std::env::var("PSVI_RENDER_TRACE_ORD")
                    .is_ok_and(|v| v.split(',').any(|x| x.trim().parse::<u64>().ok() == Some(o)))
            })
    }

    /// One round of a traced deferral on stderr: the walk (modules, writes, every load with
    /// its guest words), what is pending and where it would come from.
    #[allow(clippy::too_many_arguments)]
    fn defer_trace(
        &self,
        rd: &LiveRead<'_>,
        s: u32,
        round: u32,
        seg: &ResolvedSegment,
        op: &ResolvedOp,
        walk: &Walk,
        j: &crate::defer_deps::Judged,
    ) {
        let p = format!("[defer-trace tag {} scan op {s}]", self.tag + 1);
        let w = op.kind.shader_work();
        let mods: Vec<String> = w
            .map(|w| {
                w.stages
                    .get(&seg.stages)
                    .iter()
                    .map(|sb| format!("{:016x?}", sb.module.module_id))
                    .collect()
            })
            .unwrap_or_default();
        eprintln!(
            "{p} round {round}: walk made at change {} of {}, resolve flag {:?}, modules {mods:?}, {} loads, {} writes {:x?}, stale {}, pending {:x?}",
            walk.made,
            self.seg_changed.mark(),
            w.map(|w| w.gpu_dependent),
            walk.loads.len(),
            walk.writes.len(),
            walk.writes.iter().take(6).collect::<Vec<_>>(),
            j.stale,
            j.pending
        );
        for &(a, b) in &j.pending {
            eprintln!(
                "{p}   pending {a:#x}+{:#x}: {:x?} (unrendered={} cp={} rendered={} tainted={:?})",
                b - a,
                self.classify_pieces(&[(a, b)]),
                hits(&self.unrendered, a, b),
                hits(&self.cp_frame, a, b),
                hits(&self.rendered_writes, a, b),
                self.renderer.lower.tainted(a, b)
            );
        }
        for r in walk.loads.iter().take(96) {
            let mut b = vec![0u8; r.bytes.min(32) as usize];
            let ok = rd.bytes(r.address, &mut b);
            let words: Vec<String> = b
                .chunks_exact(4)
                .map(|c| format!("{:08x}", u32::from_le_bytes([c[0], c[1], c[2], c[3]])))
                .collect();
            eprintln!(
                "{p}   load {:#x}+{:#x} readable={ok} gpu-written={} words {}",
                r.address,
                r.bytes,
                self.gpu_written().overlaps(r.address, r.bytes),
                words.join(" ")
            );
        }
    }

    /// Settles draw/dispatch `s` at its turn (`crate::defer_deps`): its newest walk (`first`,
    /// or a walk made in an earlier batch) is judged against the GPU-written set of this
    /// point of the stream. While loads of it are GPU-written, their producers' bytes are
    /// brought back (one submit, one wait, one readback per round, shared with the later ops
    /// of the segment whose flagged loads can be brought back too) and the op is resolved
    /// again; a stale walk is resolved again without a wait. The walk it ends with loaded
    /// nothing GPU-written and nothing that changed since: its flag is cleared and it goes
    /// through every guard of the lowering like any other op.
    #[allow(clippy::too_many_arguments)]
    fn settle(
        &mut self,
        rd: &LiveRead<'_>,
        scan: &SegmentOutput,
        first_index: u32,
        s: u32,
        resolved: &ResolvedSegment,
        op: &ResolvedOp,
        first: &Walk,
        later: &[(u32, bool, Vec<GuestRange>)],
        alts: &mut Vec<Alt>,
        newest: &mut Newest,
    ) -> Result<Settled, &'static str> {
        use crate::defer_deps::judge;
        let flagged0 = op.kind.shader_work().is_some_and(|w| w.gpu_dependent);
        let traced = self.defer_traced(s);
        let adopt = |a: Alt, ids: &[u32], alts: &mut Vec<Alt>, newest: &mut Newest| {
            let ai = alts.len();
            for &t in ids {
                newest.insert(t, a.at.get(&t).map(|(k, _)| (ai, *k)));
            }
            alts.push(a);
        };
        // "No work" found by a walk made ahead of the turn is decided again now.
        if matches!(newest.get(&s), Some(None)) {
            let a = self.reresolve_ops(rd, scan, first_index, &[s]);
            adopt(a, &[s], alts, newest);
            if matches!(newest.get(&s), Some(None)) {
                return Ok(Settled::Zero);
            }
        }
        let mut held = false;
        for round in 0..=self.defer_rounds {
            let cur = newest.get(&s).copied().flatten();
            let (walk, seg, o) = match cur {
                Some((ai, k)) => match alts[ai].at.get(&s) {
                    Some((_, w)) => (w, &alts[ai].seg, &alts[ai].seg.ops[k]),
                    None => return Ok(Settled::Zero),
                },
                None => (first, resolved, op),
            };
            let j = judge(&walk.loads, walk.made, self.gpu_written(), &self.seg_changed);
            if traced {
                self.defer_trace(rd, s, round, seg, o, walk, &j);
            }
            if j.valid() {
                if let Some((ai, k)) = cur
                    && let ResolvedKind::Draw(w) | ResolvedKind::Dispatch(w) = &mut alts[ai].seg.ops[k].kind
                {
                    w.gpu_dependent = false;
                }
                if held {
                    return Ok(Settled::Deferred);
                }
                if flagged0 {
                    self.stats.defer.flag_cleared += 1;
                }
                return Ok(Settled::AsIs);
            }
            if round == self.defer_rounds {
                self.defer_piece = j.pending.first().copied();
                break;
            }
            if !held {
                held = true;
                self.stats.defer.ops += 1;
                if !flagged0 {
                    self.stats.defer.unflagged += 1;
                }
            }
            self.stats.defer.rounds += 1;
            if j.stale {
                self.stats.defer.stale_walks += 1;
            }
            let mut ids = vec![s];
            if !j.pending.is_empty() {
                if let Err((why, a, b)) = self.classify_pieces(&j.pending) {
                    self.defer_piece = Some((a, b));
                    return Err(why);
                }
                // Later ops of the segment whose flagged loads can be brought back now share
                // the wait; they are resolved again in the same batch (a walk made ahead of
                // its turn: judged again when the turn comes).
                let mut pieces = j.pending.clone();
                for (t, dep0, hint0) in later.iter().filter(|x| x.0 > s) {
                    let (dep, hint, made) = match newest.get(t) {
                        Some(Some((ai, k))) => match alts[*ai].at.get(t) {
                            Some((_, w)) => (
                                alts[*ai].seg.ops[*k]
                                    .kind
                                    .shader_work()
                                    .is_some_and(|w| w.gpu_dependent),
                                &w.hint,
                                w.made,
                            ),
                            None => continue,
                        },
                        Some(None) => continue,
                        None => (*dep0, hint0, 0),
                    };
                    if !dep {
                        continue;
                    }
                    let p = judge(hint, made, self.gpu_written(), &self.seg_changed).pending;
                    if p.is_empty() || self.classify_pieces(&p).is_err() {
                        continue;
                    }
                    // An op between (`s` included) writes what `t` loads and is not lowered
                    // yet: resolved now, `t` would read the bytes from before it.
                    if p.iter().any(|&(a, b)| self.seg_writers.written_in(s, *t, a, b)) {
                        self.stats.defer.batch_skipped_writer_between += 1;
                        continue;
                    }
                    pieces.extend(p);
                    ids.push(*t);
                }
                let runs = match self.classify_pieces(&merged(pieces)) {
                    Ok(r) => r,
                    Err((why, a, b)) => {
                        self.defer_piece = Some((a, b));
                        return Err(why);
                    }
                };
                self.stats.defer.batches += 1;
                self.stats.defer.batched_ops += ids.len() as u64;
                self.fetch(rd, &runs, &j.pending)?;
            }
            let a = self.reresolve_ops(rd, scan, first_index, &ids);
            adopt(a, &ids, alts, newest);
            if matches!(newest.get(&s), Some(None)) {
                return Ok(Settled::Zero);
            }
        }
        Err("still GPU-dependent after the bring-back rounds")
    }

    /// Frame end (`PSVI_RENDER_FRAME_WRITEBACK=1`): the GPU-written ranges of the frame's
    /// rendered ops into guest memory, so the next frame's walks and arena copies see them.
    /// (The writes of the ops still to be lowered are not in the set yet.)
    fn frame_write_back(&mut self, rd: &LiveRead<'_>) {
        let t = Instant::now();
        let ranges = merged(self.rendered_writes.take());
        if ranges.is_empty() || self.wait_idle().is_err() {
            return;
        }
        let mut pieces = Vec::new();
        for (a, b) in ranges {
            if self.unrendered_all || self.unrendered.hits(a, b) || b - a > (64 << 20) {
                continue;
            }
            pieces.clear();
            if !self.gpu_written().intersect(a, b - a, &mut pieces) {
                continue;
            }
            for &(pa, pb) in &pieces {
                let n = pb - pa;
                let mut cur = vec![0u8; n as usize];
                let ok = rd.bytes(pa, &mut cur);
                let Some(bytes) = self
                    .renderer
                    .read_back_guest(pa, n)
                    .and_then(|c| pick_copy(c, ok.then_some(&cur[..])))
                else {
                    continue;
                };
                let w = self.write_back(pa, &bytes, ok.then_some(&cur[..]));
                self.stats.defer.frame_wb_ranges += 1;
                self.stats.defer.frame_wb_bytes += n;
                self.stats.defer.frame_wb_written += w;
                self.forget_gpu_written(pa, pb);
            }
        }
        self.stats.defer.frame_wb_ns += t.elapsed().as_nanos() as u64;
    }
}

impl RenderSide for LiveRender<'_> {
    fn shader(&mut self, rec: crate::abi::PsviShaderRecord) {
        self.stats.shaders_registered += 1;
        if rec.user_data == 0 && rec.input_semantics == 0 && rec.num_input_semantics == 0 {
            self.stats.shaders_without_record += 1;
        }
        let mut m = ShaderMapping {
            address: rec.code_address,
            binary_type: rec.shader_type,
            user_data: rec.user_data,
            input_semantics: rec.input_semantics,
            num_input_semantics: rec.num_input_semantics,
            code_size_bytes: rec.code_size_bytes,
            scratch_size_dwords: rec.scratch_size_dwords,
            code_hash: None,
        };
        // The code hash as of the registration, like the reference's `ShaderMapUserData`: the
        // guest may free or reuse the code memory before a frame uses the shader (issue 123).
        // Unreadable now: hashed at first use as before.
        {
            let mem = Arc::clone(&self.mem);
            let rd = LiveRead { mem: &mem, seq: self.seq() };
            m.code_hash = psvi_resolve::derive::hash_guest_code(&m, &rd);
        }
        self.shader_maps.insert(m.address, m);
        self.resolve.register_shader(m);
    }

    #[allow(clippy::too_many_lines)]
    fn segment(&mut self, scan: &SegmentOutput) -> SegRender {
        let mut out = SegRender::default();
        self.stats.segments += 1;
        if self.resolve.cp_overlay {
            if let Some(s) = self.cp_retire_next.take() {
                self.resolve.retire_cp_overlay(s);
                self.stats.cp_overlay_retires += 1;
            }
            let done = RenderSide::completed(self);
            while let Some(&(v, s)) = self.cp_retire.front() {
                if v > done {
                    break;
                }
                self.cp_retire_next = Some(s);
                self.cp_retire.pop_front();
            }
        }
        self.last_seg = scan.segment.seq;
        // Barriers still apply after a stop: the drive loop keeps the stream order.
        let barrier_only = self.stopped.is_some();
        let seq = self.seq();
        self.guard_seq.store(seq, Relaxed);
        let mem = Arc::clone(&self.mem);
        let rd = LiveRead { mem: &mem, seq };
        if !barrier_only {
            crate::diag::phase(crate::diag::CPU_WRITES);
            step!(self.cpu_writes, self.apply_cpu_writes(seq));
        }
        let mut resolved = std::mem::take(&mut self.resolved);
        let first_index = self.op_index;
        if let Some(g) = self.oracle.as_mut() {
            g.begin_segment(&scan.ops);
        }
        // The first walk of each emitted draw/dispatch, in output order (deferred resolve).
        let mut walks: Vec<Walk> = Vec::new();
        // Uniform buffer fills of each emitted draw/dispatch, in output order.
        let mut fills: Vec<Option<(u64, u64, u32)>> = Vec::new();
        if !barrier_only {
            let t = Instant::now();
            self.heap_begin();
            if self.cfg.defer && scan.ops.iter().any(|o| matches!(o, Op::Draw(_) | Op::Dispatch(_))) {
                let t = Instant::now();
                self.now = Some(self.resolve.dirty.clone());
                self.seg_changed.clear();
                self.seg_late = false;
                self.stats.defer.pre_clone_ns += t.elapsed().as_nanos() as u64;
            }
            // Facts of finished call-program emissions (and side-file entries) before the walks:
            // resolve bounds their device-address writes by them.
            for (id, f) in self.calls.poll() {
                self.facts.extra.insert(id, Arc::new(f));
            }
            crate::diag::phase(crate::diag::RESOLVE);
            let res = self.resolve.run(&rd, scan, self.op_index, &mut resolved);
            crate::diag::phase(crate::diag::SEGMENT);
            self.heap_end(&rd);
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
            for r in res.into_iter().filter(|r| r.out.is_some()) {
                fills.push(buffer_fill(r.fill));
                if self.cfg.defer {
                    walks.push(Walk {
                        loads: r.loads,
                        hint: r.gpu_loads,
                        writes: r.writes,
                        made: 0,
                    });
                }
            }
        } else {
            resolved.begin(scan);
        }
        if !barrier_only {
            // Call programs of every op, refused/deferred ones included, emit from now on.
            step!(
                self.calls_early,
                self.request_calls_early(&rd, scan, &resolved)
            );
        }
        if !barrier_only && self.pipes.mode != WaitMode::Off {
            // Every pipeline of the segment compiles from now on, in parallel.
            step!(self.upfront, self.request_upfront(scan, &resolved));
        }
        let t = Instant::now();
        self.stats.steps.in_lower = true;
        let tf = Instant::now();
        let mut wk = 0usize;
        let mut alts: Vec<Alt> = Vec::new();
        let mut newest: Newest = HashMap::new();
        // Every draw/dispatch of the segment: (scan op, GPU-dependent in the first walk, its
        // GPU-written loads) for batching the deferrals.
        let later: Vec<(u32, bool, Vec<GuestRange>)> = if self.cfg.defer {
            resolved
                .ops
                .iter()
                .filter_map(|o| o.kind.shader_work().map(|w| (o.id.op, w.gpu_dependent)))
                .zip(walks.iter())
                .map(|((op, d), l)| (op, d, l.hint.clone()))
                .collect()
        } else {
            Vec::new()
        };
        // First sight of the segment's modules: their records' address-write facts bound the
        // page-table writes of ops refused before (or without) lowering.
        for o in &resolved.ops {
            if let Some(w) = o.kind.shader_work() {
                self.learn_module_facts(&resolved, w);
            }
        }
        self.seg_writers.clear();
        if self.cfg.defer && !barrier_only {
            for o in &resolved.ops {
                if let Some(w) = o.kind.shader_work() {
                    let mut r = Vec::new();
                    let all = op_writes(&resolved, w, &mut r) && self.renderer.lower.writes_anywhere(&resolved, w);
                    self.seg_writers.push(o.id.op, r, all);
                }
            }
        }
        // Includes building `later` above (nothing in it submits).
        self.stats.steps.lower_facts += tf.elapsed().as_nanos() as u64;
        let mut reserved = false;
        for op in &resolved.ops {
            match op.kind {
                ResolvedKind::Draw(w0) | ResolvedKind::Dispatch(w0) => {
                    let walk0 = walks.get_mut(wk).map(std::mem::take).unwrap_or_default();
                    let fill0 = fills.get(wk).copied().flatten();
                    wk += 1;
                    if barrier_only {
                        continue;
                    }
                    self.stats.ops_released += 1;
                    if w0.gpu_dependent {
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
                    crate::diag::phase(crate::diag::FRAME_CHANGE);
                    let (tb, nb) = (Instant::now(), self.stats.steps.lower_submit);
                    if self.frame != Some(op.id.frame) {
                        if self.renderer.pending() > 0 {
                            let label = format!("frame change to {}", op.id.frame);
                            self.submit(&label);
                        }
                        // The ending frame's refused writes leave the GPU-written set (no arena
                        // place holds them; the carried taint keeps their consequences).
                        if !self.refused_dirty.is_empty() {
                            let refused = std::mem::take(&mut self.refused_dirty);
                            for (a, b) in crate::defer_deps::refused_to_forget(&refused, &self.rendered_writes) {
                                self.stats.defer.refused_forgotten += 1;
                                self.stats.defer.refused_forgotten_bytes += b - a;
                                self.forget_gpu_written(a, b);
                            }
                        }
                        if self.cfg.defer && self.cfg.frame_writeback && self.frame.is_some() {
                            self.frame_write_back(&rd);
                        }
                        self.apply_toggles();
                        if let Some(line) = self.roots.as_mut().and_then(|r| r.end_frame(self.frame))
                            && self.roots_lines < 600
                        {
                            self.roots_lines += 1;
                            self.log.line(&line);
                        }
                        self.renderer.begin_frame(op.id.frame);
                        self.faults.frame_start(&mut self.renderer, &rd, &mem, seq, op.id.frame, self.log);
                        self.frame = Some(op.id.frame);
                        self.unrendered.clear();
                        self.unrendered_all = false;
                        self.assist_frame.clear();
                        self.writer_log.clear();
                        self.prev_rendered = merged(self.rendered_writes.take());
                        self.rendered_seq.clear();
                        // Command-processor writes after the last draw/dispatch of the frame
                        // that ended stay known: they come before this frame's first op.
                        let (cf, cl) = self.cp_mark;
                        self.cp_frame.drain_front(cf);
                        self.cp_log.drain(..cl.min(self.cp_log.len()));
                        self.cp_mark = (0, 0);
                    }
                    let (tr, nr) = (Instant::now(), self.stats.steps.lower_submit);
                    self.stats.steps.lower_frame_change +=
                        ((tr - tb).as_nanos() as u64).saturating_sub(nr - nb);
                    crate::diag::phase(crate::diag::RESERVE);
                    if !reserved {
                        // The segment's buffer ranges mapped into the arena's extents before
                        // its first op (one GPU place per guest byte). Where that merges or
                        // grows an extent, the open unit is submitted first: its page-table
                        // readers must not see the merged extent before the bytes moved over.
                        reserved = true;
                        let mut ranges = Vec::new();
                        // Ops refused before they bind anything get no arena place. Under
                        // deferred resolve a GPU-dependent op gets its place at its turn instead,
                        // from the walk it is lowered with (a re-resolved walk below, or the first
                        // walk when it was judged valid): its first walk's V#s were read from
                        // memory the GPU had not written yet and can name gigabytes.
                        for o in &resolved.ops {
                            if self.renderer.lower.refused_up_front(o) {
                                continue;
                            }
                            if let Some(w) = o.kind.shader_work() {
                                psvi_backend::render::Lowering::bound_ranges(&resolved, w, &mut ranges);
                            }
                        }
                        if self.renderer.lower.reserve_would_retire(&ranges) {
                            self.stats.arena_merge_flushes += 1;
                            self.submit("arena extent merge");
                        }
                        self.renderer.lower.reserve_ranges(&mut ranges, &rd);
                    }
                    self.stats.steps.lower_reserve += (tr.elapsed().as_nanos() as u64)
                        .saturating_sub(self.stats.steps.lower_submit - nr);
                    crate::diag::phase(crate::diag::OP);
                    let s = op.id.op;
                    self.last_noted = None;
                    // Deferred resolve: the op's walk is judged at its turn against the
                    // GPU-written set of this point of the stream. A walk resolve left
                    // unflagged needs no look while nothing entered that set, and no guest
                    // byte changed, that its first walk did not know.
                    let settled = if !self.cfg.defer {
                        Ok(Settled::AsIs)
                    } else if w0.gpu_dependent
                        || newest.contains_key(&s)
                        || self.seg_late
                        || !self.seg_changed.is_empty()
                    {
                        step!(
                            self.lower_settle,
                            self.settle(
                                &rd,
                                scan,
                                first_index,
                                s,
                                &resolved,
                                op,
                                &walk0,
                                &later,
                                &mut alts,
                                &mut newest,
                            )
                        )
                    } else {
                        Ok(Settled::AsIs)
                    };
                    // The walk the lowering gets: the first pass, or the newest re-resolve.
                    let used = newest.get(&s).copied().flatten();
                    let (tm, nm, refused_turn) = (
                        Instant::now(),
                        self.stats.steps.lower_submit,
                        settled.is_err(),
                    );
                    match settled {
                        Ok(Settled::Zero) => {
                            self.stats.defer.zero_work += 1;
                        }
                        Err(why) => {
                            self.stats.defer.refused += 1;
                            *self.stats.defer.refused_by.entry(why).or_default() += 1;
                            let (seg, o) = match used {
                                Some((ai, k)) => (&alts[ai].seg, &alts[ai].seg.ops[k]),
                                None => (&resolved, op),
                            };
                            self.tag += 1;
                            let piece_range = self.defer_piece.take();
                            if self.roots.is_some() {
                                use crate::defer_deps::{EARLIER_TAINTED, NOT_RENDERED, PAGE_TABLE_WRITER};
                                use crate::diag_roots::Cause;
                                self.defer_cause = Some(match (why, piece_range) {
                                    (PAGE_TABLE_WRITER, _) => Cause::AllMemory,
                                    (NOT_RENDERED, Some((a, b))) => {
                                        // Unrendered writes over the piece, else the taint
                                        // over what rendered ops wrote there.
                                        if self.unrendered.hits(a, b) {
                                            Cause::Range(a, b)
                                        } else {
                                            match self.renderer.lower.tainted(a, b) {
                                                Some(t) => Cause::Tag(t),
                                                None => Cause::Range(a, b),
                                            }
                                        }
                                    }
                                    // A consequence of an earlier frame's refusal: its
                                    // producer through the (carried) taint over the piece.
                                    (EARLIER_TAINTED, Some((a, b))) => match self.renderer.lower.tainted(a, b) {
                                        Some(t) => Cause::Carried(t, "deferred: earlier producer"),
                                        None => Cause::Untraced("deferred: earlier producer"),
                                    },
                                    (EARLIER_TAINTED, None) => Cause::Untraced("deferred: earlier producer"),
                                    _ => Cause::Own(format!("deferred: {why}")),
                                });
                            }
                            let piece = piece_range
                                .map(|(a, b)| format!(" (piece {a:#x}+{:#x})", b - a))
                                .unwrap_or_default();
                            if self.stats.defer.examples.len() < 24 {
                                self.stats.defer.examples.push(format!(
                                    "op {} (segment {} op {s}): {why}{piece}",
                                    self.tag, scan.segment.seq
                                ));
                            }
                            let inp = OpIn {
                                tag: self.tag,
                                seg,
                                op: o,
                                scan: sop,
                                regs: RegFacts::default(),
                                fill: None,
                            };
                            if let Some(w) = o.kind.shader_work() {
                                self.learn_module_facts(seg, w);
                            }
                            // A refused producer's piece: the refusal is its consequence (its
                            // carried taint expires with the producer's).
                            let producer = {
                                use crate::defer_deps::{EARLIER_TAINTED, NOT_RENDERED, PAGE_TABLE_WRITER};
                                match (why, piece_range) {
                                    (NOT_RENDERED | EARLIER_TAINTED | PAGE_TABLE_WRITER, Some((a, b))) => {
                                        self.renderer.lower.tainted(a, b)
                                    }
                                    _ => None,
                                }
                            };
                            let _ = self.renderer.lower.refuse_host_consequence(
                                &inp,
                                format!("gpu-dependent, deferred: {why}"),
                                producer,
                            );
                            self.note_writes(seg, o, false);
                        }
                        Ok(how) => {
                            if how == Settled::Deferred {
                                self.stats.defer.rendered += 1;
                            } else if used.is_some() {
                                self.stats.defer.ahead += 1;
                            }
                            match used {
                                Some((ai, k)) => {
                                    let a = &alts[ai];
                                    // The newer walk's buffers get their arena place before
                                    // the op, as the first walks' did before the segment.
                                    if let Some(w) = a.seg.ops[k].kind.shader_work() {
                                        let mut ranges = Vec::new();
                                        psvi_backend::render::Lowering::bound_ranges(&a.seg, w, &mut ranges);
                                        if self.renderer.lower.reserve_would_retire(&ranges) {
                                            self.stats.arena_merge_flushes += 1;
                                            self.submit("arena extent merge");
                                        }
                                        self.renderer.lower.reserve_ranges(&mut ranges, &rd);
                                    }
                                    let fill = a.fills.get(&s).copied().flatten();
                                    self.cur_deferred = true;
                                    self.lower_op(&rd, scan, sop, snapshot, &a.seg, &a.seg.ops[k], fill);
                                    self.cur_deferred = false;
                                }
                                None => {
                                    // Judged at its turn: it loaded nothing GPU-written,
                                    // whatever resolve's flag (set against the writes of the
                                    // whole segment's first walks) says.
                                    let mut first = *op;
                                    if self.cfg.defer
                                        && self.renderer.lower.refused_up_front(op)
                                        && let Some(w) = op.kind.shader_work()
                                    {
                                        // Left out of the segment's reservation: its place now.
                                        let mut ranges = Vec::new();
                                        psvi_backend::render::Lowering::bound_ranges(&resolved, w, &mut ranges);
                                        if self.renderer.lower.reserve_would_retire(&ranges) {
                                            self.stats.arena_merge_flushes += 1;
                                            self.submit("arena extent merge");
                                        }
                                        self.renderer.lower.reserve_ranges(&mut ranges, &rd);
                                    }
                                    if self.cfg.defer
                                        && let ResolvedKind::Draw(w) | ResolvedKind::Dispatch(w) = &mut first.kind
                                    {
                                        w.gpu_dependent = false;
                                    }
                                    self.lower_op(&rd, scan, sop, snapshot, &resolved, &first, fill0);
                                }
                            }
                        }
                    }
                    {
                        let ns = (tm.elapsed().as_nanos() as u64)
                            .saturating_sub(self.stats.steps.lower_submit - nm);
                        if refused_turn {
                            self.stats.steps.lower_refuse += ns;
                        } else {
                            self.stats.steps.lower_op += ns;
                        }
                    }
                    if self.cfg.defer {
                        // The op's writes are GPU-written from here on (rendered or refused:
                        // guest memory does not hold them), from the walk the lowering got.
                        if settled != Ok(Settled::Zero)
                            && let Some(now) = &mut self.now
                        {
                            let writes: &[(u64, u64)] = match used {
                                Some((ai, _)) => alts[ai].at.get(&s).map_or(&[], |x| &x.1.writes),
                                None => &walk0.writes,
                            };
                            for &(a, b) in writes {
                                now.add_canonical(a, b - a);
                            }
                            // A refused op wrote nothing: these leave the set at the frame end.
                            if self.refused_forget && self.last_noted == Some(false) {
                                self.refused_dirty.extend_from_slice(writes);
                            }
                        }
                        self.seg_late |= used.is_some();
                    }
                    self.cp_mark = (self.cp_frame.len(), self.cp_log.len());
                }
                ResolvedKind::Flip(f) => {
                    out.flush = true;
                    if !barrier_only {
                        crate::diag::phase(crate::diag::FLIP);
                        step!(self.lower_flip, self.flip(&f));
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
                    let tc = Instant::now();
                    // Lands in guest memory only at completion: GPU-written for later walks.
                    self.stats.cp_writes += 1;
                    if let Ok(v) = std::env::var("PSVI_RENDER_TRACE_ADDR")
                        && let Ok(x) = u64::from_str_radix(v.trim_start_matches("0x"), 16)
                        && m.dst <= x
                        && x < m.dst + u64::from(m.bytes)
                    {
                        eprintln!(
                            "[trace-addr {x:#x}] command-processor write {:#x}+{:#x} source {:?} (tag {})",
                            m.dst, m.bytes, m.source, self.tag
                        );
                    }
                    // CPU-known data (immediate payload, or a copy from memory no GPU op
                    // wrote): applied at its point of the stream to the memory resolve walks
                    // (overlay) and to the arena (queue-ordered refresh); not a source of GPU
                    // dependence. Only the replay's overlay takes it early: live, the host's
                    // memory is the CPU's too (a fence written ahead of the GPU would release it).
                    {
                        use psvi_ir::resolved::MemWriteSource as S;
                        let n = u64::from(m.bytes);
                        let known: Option<Vec<u8>> = match m.source {
                            S::Data(sp) => {
                                let d: Vec<u8> = sp
                                    .get(&resolved.words)
                                    .iter()
                                    .flat_map(|w| w.to_le_bytes())
                                    .take(m.bytes as usize)
                                    .collect();
                                (d.len() as u64 == n).then_some(d)
                            }
                            S::Copy { src } if !self.gpu_written().overlaps(src, n) => {
                                let mut v = vec![0u8; n as usize];
                                rd.bytes(src, &mut v).then_some(v)
                            }
                            _ => None,
                        };
                        if let Some(d) = known.filter(|_| self.mem.overlay_enabled() && n > 0 && n <= (16 << 20)) {
                            let mut cur = vec![0u8; d.len()];
                            let ok = rd.bytes(m.dst, &mut cur);
                            // Over GPU-written bytes the memory can hold the same bytes as the
                            // write while the arena holds the GPU's: the write goes whole (a
                            // difference against the memory would skip those bytes; gold-1d
                            // pass 34, the V# count at 0x10a46a5868).
                            let gpu = self.gpu_written().overlaps(m.dst, n);
                            self.write_back(m.dst, &d, (ok && !gpu).then_some(&cur[..]));
                            // Resolve's rule: data in the packet / copies from CPU-known
                            // memory are not GPU-written.
                            // (While a segment is lowered the copy's source was judged
                            // against the stream-ordered set above: known.)
                            let cd = match m.source {
                                S::Copy { src } if self.now.is_none() => {
                                    psvi_resolve::stage::CpData::Copy { src }
                                }
                                _ => psvi_resolve::stage::CpData::Known,
                            };
                            self.resolve.cp_wrote_applied(m.dst, n, cd);
                            if let Some(now) = &mut self.now {
                                now.remove(m.dst, n);
                            }
                            self.stats.cp_applied += 1;
                            self.stats.cp_applied_bytes += n;
                            self.stats.steps.lower_cp_write += tc.elapsed().as_nanos() as u64;
                            continue;
                        }
                    }
                    if self.resolve.cp_wrote(m.dst, u64::from(m.bytes))
                        && let Some(now) = &mut self.now
                    {
                        now.add(m.dst, u64::from(m.bytes));
                    }
                    // Later walks of the segment were made without it.
                    self.seg_late = true;
                    let end = m.dst.saturating_add(u64::from(m.bytes));
                    self.cp_frame.push((m.dst, end));
                    if self.cfg.defer {
                        use psvi_ir::resolved::MemWriteSource as S;
                        let (data, src) = match m.source {
                            S::Data(sp) => (
                                Some(
                                    sp.get(&resolved.words)
                                        .iter()
                                        .flat_map(|w| w.to_le_bytes())
                                        .take(m.bytes as usize)
                                        .collect::<Vec<u8>>(),
                                ),
                                None,
                            ),
                            S::Copy { src } => (None, Some(src)),
                            _ => (None, None),
                        };
                        self.write_seq += 1;
                        self.cp_log.push(CpWrite {
                            seq: self.write_seq,
                            dst: m.dst,
                            end,
                            data,
                            src,
                        });
                    }
                    self.stats.steps.lower_cp_write += tc.elapsed().as_nanos() as u64;
                }
                _ => {}
            }
        }
        // The stream-ordered set is resolve's set from here on: the writes of walks the
        // lowering never used (made on bytes a producer replaced since) leave it.
        if let Some(now) = self.now.take() {
            self.resolve.dirty = now;
        }
        self.seg_writers.clear();
        self.seg_changed.clear();
        self.seg_late = false;
        self.stats.lower_ns += t.elapsed().as_nanos() as u64;
        self.stats.steps.in_lower = false;
        crate::diag::phase(crate::diag::IDLE);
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
        if self.resolve.cp_overlay {
            self.cp_retire.push_back((self.last_value, self.last_seg));
        }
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

    fn report_line(&mut self, now_s: f64, dt: f64) -> String {
        if let Some(r) = &self.roots {
            let (exact, wild) = self.renderer.lower.upstream_split;
            self.log.line(&format!("{} | upstream exact={exact} wildcard_only={wild}", r.summary(10)));
        }
        if let Some(t) = &mut self.tex_sources {
            let lower = &self.renderer.lower;
            let target = |a: u64| lower.target_at(a).map(|(w, h, f)| (w, h, format!("{f:?}")));
            for e in std::mem::take(&mut t.examples) {
                self.log.line(&crate::tex_sources::TexSources::example_line(&e, target(e.g.address)));
            }
            // Heap elements built from guest memory that a render target holds by now (any
            // extent / the same extent); of the same-extent ones: the target found by its
            // canonical address only (heap targets match the address), and T#s of more than one
            // level (a target holds level 0 only).
            let (mut any, mut same, mut canon_only, mut multi_level) = (0u64, 0u64, 0u64, 0u64);
            for g in &t.heap_neither {
                if let Some((w, h, _)) = lower.target_at(g.address) {
                    any += 1;
                    if w == g.width && h == g.height {
                        same += 1;
                        canon_only += u64::from(!lower.target_at_address(g.address));
                        multi_level += u64::from(g.levels > 1);
                    }
                }
            }
            // Heap elements re-admitted under a render target that appeared after them, and the
            // ones still built from guest memory under a same-extent target now.
            let readmit = lower.heap.as_ref().map(|h| {
                let (now, shared) = lower.heap_guest_under_targets();
                let why: Vec<String> =
                    h.stats.readmit_kept_why.iter().map(|(k, v)| format!("{k:?}={v}")).collect();
                format!(
                    " same_extent(canon_only={canon_only} multi_level={multi_level}) heap_readmit(on={} keys={} images={} kept={} [{}] shared={} mirror_moved={}) guest_under_target_now={now} (shared {shared})",
                    h.readmit_targets,
                    h.stats.readmit_keys,
                    h.stats.readmit_images,
                    h.stats.readmit_kept,
                    why.join(" "),
                    h.stats.readmit_shared,
                    self.heap_readmit_moved
                )
            });
            // Heap elements that read as null (no contents at all), by reason.
            let null_by: Vec<String> = lower
                .heap
                .as_ref()
                .map(|h| h.stats.refused.iter().map(|(k, v)| format!("{k:?}={v}")).collect())
                .unwrap_or_default();
            self.log.line(&format!(
                "PSVI-RENDER t={now_s:.1} {} heap_neither_kept={} with_target_now(any={any} same_extent={same}){} heap_null[{}]",
                t.summary(),
                t.heap_neither.len(),
                readmit.unwrap_or_default(),
                null_by.join(" ")
            ));
        }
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
        // Ops refused because a stage has no module (an empty or reset shader store shows here).
        let no_module = refused.get("no-module").copied().unwrap_or(0)
            - lref.get("no-module").copied().unwrap_or(0);
        let store_modules = self.resolve.programs().store().info().map_or(0, |i| i.module_count);
        let vb = self.renderer.device.as_ref().map_or_else(VramBy::default, |d| VramBy {
            heap: d.heap.vram_bytes,
            cache: d.cache.vram_bytes,
            cache_host: d.cache.host_bytes,
            frame_tex: d.tex_vram_bytes,
            by: d.memory_by_class(),
        });
        let line = format!(
            "PSVI-RENDER t={now_s:.1} flips={} released={} gpu_dep={} lowered={} refused={} [{}] no_module={no_module}{} not_ready={} call_prog={} fills={} derive_fail(nomap={} code={} unsup={}) \
             | units={} submits={} cmdbufs={} passes={} draws={} disp={} rec_rejected={} \
             | pipes requested={} pending={} ready={} skipped={} safelane={} failed={} retried={} \
             | guard zeroed={} clamped={} oor={} max_launch={} mesh_groups={} \
             | flip_readback={} presented={} not_rendered={} stale={} incomplete={} partial_shown={} unknown_buf={} shots={} dcc_checked={} dcc_cleared={} \
             | texcache alive={} created={} retired={} mib={} invalidated={} evicted={} evicted_mib={} live_mib={} budget_mib={} vram_cap_mib={} host_mib={} host_images={} over_budget_frames={} \
             | vram_by heap={} cache={} cache_host={} frame_tex={} targets={} arena_buf={} page_table={} staging={} \
             | ms/flip resolve={:.2} lower={:.2} flush={:.2} plan={:.2} record={:.2} vram_mib={} vram_budget_mib={} vram_paused={} vram_pauses={} ops_vram_paused={} stopped={}",
            s.flips - ls.flips,
            s.ops_released - ls.ops_released,
            s.ops_gpu_dependent - ls.ops_gpu_dependent,
            s.ops_lowered - ls.ops_lowered,
            refused_n,
            by.join(" "),
            if store_modules == 0 { " STORE-EMPTY" } else { "" },
            s.ops_pipeline_not_ready - ls.ops_pipeline_not_ready,
            s.ops_call_program - ls.ops_call_program,
            s.ops_fill - ls.ops_fill,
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
            p.retried,
            s.guard_zeroed,
            s.guard_clamped,
            s.guard_out_of_range,
            s.guard_max_launch,
            s.guard_mesh_groups,
            s.flips_read_back - ls.flips_read_back,
            s.images_presented - ls.images_presented,
            s.flips_not_rendered - ls.flips_not_rendered,
            s.flips_stale - ls.flips_stale,
            s.flips_incomplete - ls.flips_incomplete,
            s.flips_incomplete_shown - ls.flips_incomplete_shown,
            s.flips_unknown_buffer - ls.flips_unknown_buffer,
            s.screenshots,
            self.renderer.lower.dcc_checked,
            self.renderer.lower.dcc_cleared,
            self.renderer.lower.cache_images_alive(),
            self.renderer.lower.cache_stats.created,
            self.renderer.lower.cache_stats.retired,
            self.renderer
                .device
                .as_ref()
                .map_or(0, |d| (d.cache.vram_bytes + d.cache.host_bytes) >> 20),
            self.renderer.lower.cache_stats.invalidated,
            self.renderer.lower.cache_stats.evicted,
            self.renderer.lower.cache_stats.evicted_bytes >> 20,
            self.renderer.lower.cache_live_bytes >> 20,
            self.renderer.lower.cache_budget >> 20,
            self.renderer.device.as_ref().map_or(0, |d| d.cache.vram_budget >> 20),
            self.renderer.device.as_ref().map_or(0, |d| d.cache.host_bytes >> 20),
            self.renderer.device.as_ref().map_or(0, |d| d.cache.host_images),
            self.renderer.lower.cache_stats.over_budget_frames,
            vb.heap >> 20,
            vb.cache >> 20,
            vb.cache_host >> 20,
            vb.frame_tex >> 20,
            vb.by.targets >> 20,
            vb.by.arena >> 20,
            vb.by.page_table >> 20,
            vb.by.staging >> 20,
            (s.resolve_ns - ls.resolve_ns) as f64 / 1e6 / flips,
            (s.lower_ns - ls.lower_ns) as f64 / 1e6 / flips,
            (s.flush_ns - ls.flush_ns) as f64 / 1e6 / flips,
            (rs.plan_ns - lr.plan_ns) as f64 / 1e6 / flips,
            (rs.record_ns - lr.record_ns) as f64 / 1e6 / flips,
            self.ctx.memory_budget().device_local_usage() >> 20,
            self.ctx.memory_budget().device_local_budget() >> 20,
            self.vram_headroom.paused(),
            s.vram_pauses,
            s.ops_vram_paused,
            self.stopped.as_deref().unwrap_or("no"),
        );
        let line = {
            let a = &self.renderer.lower.arena;
            let f = &self.renderer.lower.arena_last;
            let m = |b: u64| b as f64 / 1048576.0;
            let ls = &self.renderer.lower.stats;
            format!(
                "{line} | arena extents={} ext_mib={:.0} hw_mib={:.0} last_frame: new={} read_mib={:.1} zero_mib={:.1} migr_mib={:.1} retired={} grown={} refresh_mib={:.1} frame_mib={:.1} split={} midunit={} overflow_mib={:.0} resets={} merge_flushes={} cpu_writes={} cpu_write_kib={} frame_max_mib={:.0} op_max_mib={:.0} frame_full(before={} rolled_back={} rolled_back_mib={:.0}) reserve_skipped={} reserve_skipped_mib={:.0} refresh_deferred_mib={:.0}",
                a.guest_copies().len(),
                m(a.extent_bytes()),
                m(a.extent_high_water()),
                f.guest_new,
                m(f.guest_new_bytes),
                m(f.zero_bytes),
                m(f.migrated_bytes),
                f.retired,
                f.grown_in_place,
                m(f.refresh_bytes),
                m(f.frame_bytes),
                f.alias_split,
                f.mid_unit_retires,
                m(f.overflow_bytes),
                f.resets,
                s.arena_merge_flushes,
                s.cpu_write_ranges,
                s.cpu_write_bytes >> 10,
                m(ls.arena_bytes_max),
                m(ls.op_frame_bytes_max),
                ls.frame_full_before,
                ls.frame_full_rolled_back,
                m(ls.frame_full_rolled_back_bytes),
                a.reserve_skipped,
                m(a.reserve_skipped_bytes),
                m(a.refresh_deferred_bytes),
            )
        };
        let line = self.taint_carry_report(line);
        let line = match self.ubo_recheck.as_ref() {
            Some(u) => format!(
                "{line} | ubo_recheck checked={} stale={} changed={} resets={}",
                u.checked, u.stale, u.changed, u.resets
            ),
            None => format!("{line} | ubo_recheck off"),
        };
        let line = {
            // Refused ops with page-table write accesses (cumulative): bounded by their modules'
            // facts (only their bound ranges tainted) / unbounded (all memory tainted) by cause.
            let lw = &self.renderer.lower;
            let p = &lw.ptw_stats;
            format!(
                "{line} | ptw_refused bound={} bounded={} unbounded={} stray={} no_module={} no_facts={} addr_writes={}",
                if lw.ptw_bound { "on" } else { "off" },
                p.bounded,
                p.unbounded(),
                p.stray,
                p.no_module,
                p.no_facts,
                p.address_writes,
            )
        };
        let line = {
            // The loop budget (cumulative): ops refused / indirect group caps lowered / ops over
            // half the budget rendered at the end of their unit.
            let lw = &self.renderer.lower;
            format!(
                "{line} | loop_budget budget={} ceiling={} refused={} capped={} alone={} srt_bounded={} | thread_dims over_cap={} over_cap_upstream={} from_gpu={} from_gpu_differ={} no_extent={} readbacks={} device={} device_unbound={}",
                lw.loop_budget,
                lw.loop_ceiling,
                lw.loop_budget_refused,
                lw.loop_budget_capped,
                lw.loop_budget_alone,
                lw.loop_budget_srt_bounded,
                lw.stats.dims_over_cap,
                lw.stats.dims_over_cap_upstream,
                lw.stats.dims_from_gpu,
                lw.stats.dims_from_gpu_differ,
                self.dims_no_extent,
                self.dims_readbacks,
                lw.stats.dims_device,
                lw.stats.dims_device_unbound
            )
        };
        let line = format!("{line}{}", self.faults.report(&self.renderer, &self.mem));
        let line = if self.pipes.mode == WaitMode::Off {
            line
        } else {
            // Producer waits in the interval (max: cumulative).
            let (w, l) = (&p.waits, &lp.waits);
            let line = format!(
                "{line} | pipe_wait mode={} upfront={} waited={} wait_ms={:.1} max_ms={:.1} timeouts={} no_budget={} ready={}",
                self.pipes.mode.name(),
                w.upfront - l.upfront,
                w.waited - l.waited,
                (w.wait_ns - l.wait_ns) as f64 / 1e6,
                w.max_wait_ns as f64 / 1e6,
                w.timeouts - l.timeouts,
                w.no_budget - l.no_budget,
                w.ready - l.ready,
            );
            let (k, deferred, (guesses, unused), hits, misses) = {
                let st = self.pipes.lock();
                (st.upfront_skip, st.upfront_deferred, st.guesses(), st.guess_hits, st.guess_misses)
            };
            format!(
                "{line} upfront_deferred={deferred} guesses={guesses} guesses_unused={unused} guess_hits={hits} guess_misses={misses} upfront_skipped(safe={} gpu_dep={} call={} module={} no_desc={})",
                k[UpfrontSkip::Safe as usize],
                k[UpfrontSkip::GpuDependent as usize],
                k[UpfrontSkip::CallProgram as usize],
                k[UpfrontSkip::Module as usize],
                k[UpfrontSkip::NoDesc as usize],
            )
        };

        let line = match self.renderer.device.as_ref() {
            // Cumulative image-heap texture uploads (failed: contents unreadable at flush time).
            Some(d) if self.cfg.heap => format!(
                "{line} | heap_tex uploaded_mib={:.1} vram_mib={} vram_cap_mib={} host_mib={} host_images={} failed={} elements={} null={} used_mib={} budget_mib={} mip_dropped={} mip_levels_dropped={} evicted={} evicted_mib={} grow_blocked={} first_failure={:?}",
                d.heap.uploaded_bytes as f64 / 1048576.0,
                d.heap.vram_bytes >> 20,
                d.heap.vram_budget >> 20,
                d.heap.host_bytes >> 20,
                d.heap.host_images,
                d.heap.failed.len(),
                self.renderer.lower.heap.as_ref().map_or(0, |h| h.elements.len()),
                self.renderer.lower.heap.as_ref().map_or(0, |h| h.stats.refused.values().sum::<u64>()),
                self.renderer.lower.heap.as_ref().map_or(0, |h| h.used >> 20),
                self.renderer.lower.heap.as_ref().map_or(0, |h| h.budget >> 20),
                self.renderer.lower.heap.as_ref().map_or(0, |h| h.tex.mip_dropped),
                self.renderer.lower.heap.as_ref().map_or(0, |h| h.tex.mip_dropped_levels),
                self.renderer.lower.heap.as_ref().map_or(0, |h| h.stats.evicted),
                self.renderer.lower.heap.as_ref().map_or(0, |h| h.stats.evicted_bytes >> 20),
                self.renderer.lower.heap.as_ref().map_or(0, |h| h.tex.grow_blocked),
                d.heap.notes.first().map(|n| n.chars().take(120).collect::<String>())
            ),
            _ => line,
        };
        let line = match self.host.window.get() {
            // What the window presenter put on screen (cumulative): images vs all presents.
            Some(w) => {
                let st = &w.stats;
                format!(
                    "{line} | window images_in={} images_presented={} presented={} dropped={} errors={}",
                    st.images_in.load(Relaxed),
                    st.images_presented.load(Relaxed),
                    st.presented.load(Relaxed),
                    st.frames_dropped.load(Relaxed),
                    st.errors.load(Relaxed)
                )
            }
            None => line,
        };
        // Presents per path (GPU / CPU) and what each costs.
        let line = format!("{line}{}", self.gpu_present.report(self.host.window.get()));
        let line = {
            // Cumulative: program lookups resolve could not answer and the live translations
            // (background mode: queued / finished jobs, lookups answered "not ready").
            let c = &self.resolve.counters;
            let l = self.resolve.programs().live().stats();
            format!(
                "{line} | resolve stages={} no_program={} live_programs={} live_new_spec={} live_emit_none={} \
                 | xlate programs={} translated={} call={} failed={} emitted={} emit_failed={} store_probes={} queued={} finished={} not_ready={} translate_ms={:.0} translate_max_ms={:.0} emit_ms={:.0} emit_max_ms={:.0} inline={} inline_ms={:.0} inline_refused={}",
                c.stages,
                c.no_program,
                c.live_programs,
                c.live_new_spec,
                c.live_emit_failed,
                l.programs,
                l.translated,
                l.call_programs,
                l.failed,
                l.emitted,
                l.emit_failed,
                l.store_probes,
                l.queued,
                l.finished,
                l.not_ready,
                l.translate_ns as f64 / 1e6,
                l.translate_max_ns as f64 / 1e6,
                l.emit_ns as f64 / 1e6,
                l.emit_max_ns as f64 / 1e6,
                l.inline_runs,
                l.inline_ns as f64 / 1e6,
                l.inline_refused,
            )
        };
        let line = {
            // Cumulative: resolve's GPU-dependence flags split by cause (only a device-address
            // writer's wildcard / a known write range), and what entered its GPU-written set
            // from device-address writers (wildcard ops; stages unbounded / bounded by module
            // facts / without a module; stray V#s and write ranges clipped to the binding cap).
            let c = &self.resolve.counters;
            format!(
                "{line} | gpu_dep_by flagged={} ptw_only={} range={} args={} | ptw_set wildcards={} unbounded={} bounded={} no_module={} stray_capped={} writes_capped={}",
                c.gpu_dependent,
                c.gpu_dependent_ptw,
                c.gpu_dependent - c.gpu_dependent_ptw,
                c.gpu_dependent_args,
                c.pt_wildcards,
                c.pt_unbounded,
                c.pt_bounded,
                c.pt_no_module,
                c.stray_capped,
                c.writes_capped,
            )
        };
        let line = {
            // Cumulative: walk-cache entries / first sights served, and the live build.
            let p = self.resolve.programs();
            let (entries, hits) = p.walk_cache_stats();
            let b = p.walk_build_stats().map_or([0; 4], |b| {
                [&b.added, &b.uncovered, &b.written_entries, &b.write_errors].map(|a| a.load(Relaxed))
            });
            let s = p.live_store_stats().map_or([0; 3], |s| {
                [&s.appended, &s.refused, &s.busy].map(|a| a.load(Relaxed))
            });
            format!(
                "{line} | walkcache entries={entries} hits={hits} built={} uncovered={} written={} write_err={} | livestore appended={} refused={} busy={}",
                b[0], b[1], b[2], b[3], s[0], s[1], s[2]
            )
        };
        let line = {
            // Cumulative: store first sights on the loader (lookups answered "not ready", jobs
            // a lookup queued / preloaded / done / still queued, the longest job), what they
            // loaded, and the stages resolve refused for them.
            let p = self.resolve.programs();
            match p.first_sight_loader() {
                Some((f, pending)) => {
                    use psvi_resolve::firstsight::LoaderStats as L;
                    format!(
                        "{line} | firstsight not_ready={} stages={} urgent={} preload={} done={} pending={pending} max_ms={:.1} facts_file={} facts_loaded={} facts_written={} plans={} lowered={}",
                        L::get(&f.not_ready),
                        self.resolve.counters.first_sight_pending,
                        L::get(&f.urgent),
                        L::get(&f.preload),
                        L::get(&f.done),
                        L::get(&f.max_ns) as f64 / 1e6,
                        L::get(&f.facts_from_file),
                        L::get(&f.facts_loaded),
                        L::get(&f.facts_written),
                        L::get(&f.plans),
                        L::get(&f.lowered),
                    )
                }
                None => format!("{line} | firstsight off"),
            }
        };
        let line = {
            // Cumulative: call programs across runs (side file beside the store).
            let c = &self.calls.stats;
            format!(
                "{line} | callprog loaded={} rejected={} prewarmed={} prewarm_failed={} emitted_live={} persisted={} failed={} requested_early={} requested_for_refused={} early_failed={}",
                c.loaded,
                c.load_rejected,
                c.prewarmed,
                c.prewarm_failed,
                c.emitted_live,
                self.calls.persisted(),
                c.failed,
                c.requested_early,
                c.requested_for_refused,
                c.early_failed
            )
        };
        let line = match self.pipes.persist {
            // Cumulative: the prewarm of the listed pipelines, new ones listed, cache saves.
            Some(p) => {
                let s = &p.stats;
                format!(
                    "{line} | prewarm queued={} started={} done={} ready={} recorded={} cache_saves={} cache_mib={:.1}",
                    s.prewarm_queued.load(Relaxed),
                    s.prewarm_started.load(Relaxed),
                    s.prewarm_done.load(Relaxed),
                    s.prewarm_ready.load(Relaxed),
                    s.recorded.load(Relaxed),
                    s.cache_saves.load(Relaxed),
                    s.cache_saved_bytes.load(Relaxed) as f64 / (1u64 << 20) as f64
                )
            }
            None => line,
        };
        let line = match &self.oracle {
            // Cumulative counts of the offline oracle guard.
            Some(o) => {
                let g = &o.stats;
                format!(
                    "{line} | oracle matched={} unmatched={} stages={} nosnap={} refused(module={} srt={} buffer={}) callprog_mod_diff={} deferred_equal={}/{} (all words {}) gpu_layout={}",
                    g.matched,
                    g.unmatched,
                    g.stages_compared,
                    g.stages_without_snapshot,
                    g.refused_module,
                    g.refused_srt,
                    g.refused_buffer,
                    g.callprog_module_differs,
                    g.deferred_equal,
                    g.deferred_compared,
                    g.deferred_all_words_equal,
                    g.deferred_gpu_layout
                )
            }
            None => line,
        };
        let line = if self.cfg.defer {
            let (d, l) = (&s.defer, &ls.defer);
            let mut by: Vec<String> = d
                .refused_by
                .iter()
                .map(|(k, v)| (k, v - l.refused_by.get(k).copied().unwrap_or(0)))
                .filter(|(_, v)| *v > 0)
                .map(|(k, v)| format!("{}={v}", k.replace(' ', "_")))
                .collect();
            if by.is_empty() {
                by.push("none".into());
            }
            format!(
                "{line} | defer ops={} rendered={} zero={} refused={} [{}] rounds={} batches={} batched_ops={} waits/f={:.1} wait_ms/f={:.2} rb_ranges/f={:.1} rb_kib/f={:.1} wb_kib/f={:.1} reres_ops/f={:.1} reres_ms/f={:.2} fwb_kib/f={:.1} fwb_ms/f={:.2} readbacks/f={:.1} skipped_writer_between={} flag_cleared={} ahead={} unflagged={} stale_walks={} batch_pieces_skipped={} earlier_frame_pieces={} earlier_from_guest={} earlier_from_guest_kib={} refused_forgotten={} refused_forgotten_kib={} pre_clone_ms/f={:.2}",
                d.ops - l.ops,
                d.rendered - l.rendered,
                d.zero_work - l.zero_work,
                d.refused - l.refused,
                by.join(" "),
                d.rounds - l.rounds,
                d.batches - l.batches,
                d.batched_ops - l.batched_ops,
                (d.waits - l.waits) as f64 / flips,
                (d.wait_ns - l.wait_ns) as f64 / 1e6 / flips,
                (d.readback_ranges - l.readback_ranges) as f64 / flips,
                (d.readback_bytes - l.readback_bytes) as f64 / 1024.0 / flips,
                (d.written_back_bytes - l.written_back_bytes) as f64 / 1024.0 / flips,
                (d.reresolved_ops - l.reresolved_ops) as f64 / flips,
                (d.reresolve_ns - l.reresolve_ns) as f64 / 1e6 / flips,
                (d.frame_wb_bytes - l.frame_wb_bytes) as f64 / 1024.0 / flips,
                (d.frame_wb_ns - l.frame_wb_ns) as f64 / 1e6 / flips,
                (d.readbacks - l.readbacks) as f64 / flips,
                d.batch_skipped_writer_between - l.batch_skipped_writer_between,
                d.flag_cleared - l.flag_cleared,
                d.ahead - l.ahead,
                d.unflagged - l.unflagged,
                d.stale_walks - l.stale_walks,
                d.batch_pieces_skipped - l.batch_pieces_skipped,
                d.earlier_frame_pieces - l.earlier_frame_pieces,
                d.earlier_from_guest - l.earlier_from_guest,
                (d.earlier_from_guest_bytes - l.earlier_from_guest_bytes) / 1024,
                d.refused_forgotten - l.refused_forgotten,
                (d.refused_forgotten_bytes - l.refused_forgotten_bytes) / 1024,
                (d.pre_clone_ns - l.pre_clone_ns) as f64 / 1e6 / flips,
            )
        } else {
            line
        };
        let line = match &self.pass_buffers {
            Some(pb) if pb.compared > 0 => format!(
                "{line} | pass_buffers passes={}/{} equal={}/{} differ={}{}",
                pb.next,
                pb.order.len(),
                pb.matching,
                pb.compared,
                pb.differing,
                if pb.first.is_some() { " (first differing range with all writers rendered: see [pass-buffers])" } else { "" }
            ),
            _ => line,
        };
        // Texture-cache uploads (sync_table parts) and the submit cleanup (deferred destruction
        // of retired images and staging buffers, inside record).
        let up = (
            self.renderer.device.as_ref().map(|d| d.cache.times()).unwrap_or_default(),
            self.ctx.queue().collect_stats(),
        );
        let line = {
            let (u, g) = (up.0.since(&self.last_upload.0), up.1);
            let lg = self.last_upload.1;
            let ms = |ns: u64| ns as f64 / 1e6 / flips;
            format!(
                "{line} | texcache_upload ms/flip setup={:.2} sync={:.2} create={:.2} alloc={:.2} fill={:.2} submit={:.2} submit_gc={:.2} gc_objects={} images={} kib={} chunks={} staging_allocs={} staging_mib={} guest_mib(identity={} linear={} detiled={})",
                ms(rs.setup_ns - lr.setup_ns),
                ms(u.upload_ns),
                ms(u.create_ns),
                ms(u.staging_ns),
                ms(u.fill_ns),
                ms(u.submit_ns),
                ms(g.ns - lg.ns),
                g.objects - lg.objects,
                u.uploaded_images,
                u.uploaded_bytes >> 10,
                u.upload_chunks,
                u.staging_allocs,
                self.renderer.device.as_ref().map_or(0, |d| d.cache.staging_bytes() >> 20),
                self.renderer.lower.cache.identity_bytes >> 20,
                self.renderer.lower.cache.linear_bytes >> 20,
                self.renderer.lower.cache.detiled_bytes >> 20,
            )
        };
        // The setup's parts (device::SETUP_PARTS), ms per flip.
        let line = {
            let parts: Vec<String> = psvi_backend::render::device::SETUP_PARTS
                .iter()
                .zip(rs.setup_parts_ns.iter().zip(lr.setup_parts_ns))
                .map(|(n, (a, b))| format!("{n}={:.2}", a.saturating_sub(b) as f64 / 1e6 / flips))
                .collect();
            format!("{line} | setup_parts ms/flip {}", parts.join(" "))
        };
        self.last_upload = up;
        {
            let (cur, last) = (&self.stats, &self.last.0);
            let steps = steps_line(
                now_s,
                &cur.steps,
                &last.steps,
                cur.lower_ns - last.lower_ns,
                (cur.flips - last.flips).max(1) as f64,
            );
            self.log.line(&steps);
            // GPU time per category and program of the units that completed in the window.
            let flips = cur.flips - last.flips;
            if let Some(gt) = self
                .renderer
                .device
                .as_mut()
                .and_then(|d| d.gpu_time_report(dt, flips, now_s))
            {
                for l in gt.lines().filter(|l| !l.is_empty()) {
                    self.log.line(l);
                }
            }
        }
        self.last = (
            self.stats.clone(),
            refused.clone(),
            self.renderer.stats.clone(),
            p,
        );
        self.log_carry_examples();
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
            "texture_cache_upload": self.renderer.device.as_ref().map(|d| serde_json::json!({
                "times": d.cache.times(),
                "staging_bytes": d.cache.staging_bytes(),
                "vram_bytes": d.cache.vram_bytes,
                "host_bytes": d.cache.host_bytes,
            })),
            "texture_cache_guest_bytes": {
                "identity": self.renderer.lower.cache.identity_bytes,
                "linear": self.renderer.lower.cache.linear_bytes,
                "detiled": self.renderer.lower.cache.detiled_bytes,
            },
            "heap_upload": self.renderer.device.as_ref().map(|d| d.heap.times()),
            "submit_cleanup": {
                "ns": self.ctx.queue().collect_stats().ns,
                "objects": self.ctx.queue().collect_stats().objects,
            },
            "pipelines": self.pipes.stats(),
            "call_programs": &self.calls.stats,
            "oracle_guard": self.oracle.as_ref().map(|o| &o.stats),
            "pass_buffers": self.pass_buffers.as_ref().map(|pb| serde_json::json!({
                "passes_checked": pb.next,
                "passes": pb.order.len(),
                "ranges_compared": pb.compared,
                "ranges_matching": pb.matching,
                "ranges_differing": pb.differing,
                "first": pb.first,
            })),
            "descriptor_guard": self.renderer.lower.stats.refused.get("descriptor"),
            "heap_slot": self.heap.as_ref().map(|h| h.borrow().stats),
            "heap": self.renderer.lower.heap.as_ref().map(|h| serde_json::json!({
                "used_mib": h.used >> 20, "budget_mib": h.budget >> 20,
                "elements": h.elements.len(),
                "refused": &h.stats.refused,
            })),
            "resolve": {
                "phase_ns": self.resolve.phase_ns,
                "threads": self.resolve.threads,
                "shaders": self.resolve.shader_count(),
                "cpu_only": self.resolve.cpu_only.len(),
                "gpu_dependent": self.resolve.counters.gpu_dependent,
                "gpu_dependent_ptw": self.resolve.counters.gpu_dependent_ptw,
                "gpu_dependent_args": self.resolve.counters.gpu_dependent_args,
                "pt_wildcards": self.resolve.counters.pt_wildcards,
                "pt_unbounded": self.resolve.counters.pt_unbounded,
                "pt_bounded": self.resolve.counters.pt_bounded,
                "pt_no_module": self.resolve.counters.pt_no_module,
                "stray_capped": self.resolve.counters.stray_capped,
                "writes_capped": self.resolve.counters.writes_capped,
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

/// Pipelines across runs (`psvi_compile::persist`): files beside the store, keyed by its stamp.
/// Switches: `PSVI_PIPELINE_CACHE=0` (no driver pipeline cache file), `PSVI_PIPELINE_RECORD=0`
/// (the list is not appended to), `PSVI_PIPELINE_PREWARM=0` (no prewarm; `=<n>`: at most n
/// prewarm compiles outstanding, default half the compile workers).
#[derive(Debug)]
struct PersistSetup {
    cache: DriverCacheConfig,
    config: PersistConfig,
}

fn persist_setup(
    dir: Option<&std::path::Path>,
    stamp: Option<u64>,
    workers: usize,
    env: impl Fn(&str) -> Option<String>,
) -> PersistSetup {
    let off = |k: &str| env(k).is_some_and(|v| v.trim() == "0");
    let (Some(dir), Some(stamp)) = (dir, stamp) else {
        return PersistSetup {
            cache: DriverCacheConfig::default(),
            config: PersistConfig::default(),
        };
    };
    let cache_on = !off("PSVI_PIPELINE_CACHE");
    let prewarm = match env("PSVI_PIPELINE_PREWARM").and_then(|v| v.trim().parse::<usize>().ok()) {
        Some(0) => None,
        Some(n) => Some(n),
        None => Some((workers / 2).max(1)),
    };
    let record = !off("PSVI_PIPELINE_RECORD");
    PersistSetup {
        cache: DriverCacheConfig {
            path: cache_on.then(|| psvi_compile::persist::driver_cache_path(dir, stamp)),
            budget_bytes: psvi_compile::persist::DRIVER_CACHE_BUDGET,
        },
        config: PersistConfig {
            list: (record || prewarm.is_some()).then(|| psvi_compile::persist::list_path(dir, stamp)),
            stamp,
            record,
            prewarm,
            save_driver_cache: cache_on,
        },
    }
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
    // Ballot guards in live translations as the reference sets them for this driver.
    let ballot_guards = crate::hostfacts::ballot_guards_default(ctx);
    psvi_shader::init(ballot_guards, true).map_err(|e| format!("translator init: {e:?}"))?;
    // The memory-walk guard as the emulator sets it at device creation: PSVI's copy of the
    // translator otherwise keeps the library default (0), so its live modules lack the guard and
    // its keyed stamp differs from the store's (live translations were never written back).
    // The value comes from the library when it has the ABI 1.8 entry points.
    let emulator_walk_limit = psvi_shader::library_emulator_walk_loop_limit()
        .unwrap_or(psvi_shader::EMULATOR_WALK_LOOP_LIMIT);
    let walk_limit = psvi_shader::set_walk_loop_limit_default(emulator_walk_limit);
    let mut programs = Programs::open(&rc.store).map_err(|e| format!("shader store: {e}"))?;
    // Live translations off the resolving thread: the title cannot wait for them (its GPU
    // watchdog ends it after about 30 s without GPU progress); a stage whose program or module
    // is still translating is refused like a pipeline that is not compiled yet.
    // PSVI_RESOLVE_LIVE_BACKGROUND=<threads> (default 4; 0: on the resolving thread).
    let bg_threads = std::env::var("PSVI_RESOLVE_LIVE_BACKGROUND")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(4);
    programs.set_live_background(bg_threads);
    // Opt-in diagnostics (PSVI_DIAG_STALL, PSVI_DIAG_PROFILE, PSVI_DIAG_PTW); this is the
    // render thread.
    crate::diag::start();
    if std::env::var("PSVI_DIAG_PTW").is_ok_and(|v| v == "1") {
        psvi_backend::render::lower::DIAG_LAST_REFUSAL_ON.store(true, std::sync::atomic::Ordering::Relaxed);
    }
    log.line(&format!(
        "PSVI-RENDER: live translation {}, background translator threads {}",
        if programs.live_translate { "on" } else { "off" },
        programs.live().background_threads()
    ));
    log.line(&match walk_limit {
        Ok(()) => format!(
            "PSVI-RENDER: translator walk-loop limit default {emulator_walk_limit} (as the emulator's; {}){}",
            psvi_shader::walk_loop_limit_binding().map_or("?".into(), |b| b.to_string()),
            match psvi_shader::walk_loop_limit() {
                Some(now) if now != emulator_walk_limit => {
                    format!(", effective {now} (KYTY_SHADER_WALK_LIMIT)")
                }
                _ => String::new(),
            }
        ),
        Err(e) => format!(
            "PSVI-RENDER: WARNING: translator walk-loop limit not set ({e}): live modules differ from the emulator's"
        ),
    });
    // The walk cache (lowered walk programs; first sights without the C plan load) is built
    // from the plans loaded live and written beside the store (PSVI_WALK_CACHE_BUILD=0: off).
    programs.start_walk_cache_build();
    // Modules translated live are appended to the shader store in the background, so the next
    // run finds them (PSVI_RESOLVE_LIVE_STORE=0: off; issue 137).
    match programs.start_live_store() {
        Ok(()) => log.line("PSVI-RENDER: live translations are appended to the shader store"),
        Err(why) => log.line(&format!(
            "PSVI-RENDER: live translations are not written to the shader store: {why}"
        )),
    }
    // Store first sights (module facts, plans, lowerings) load on their own threads, never on
    // a resolve worker or this thread: a lookup that is not loaded yet is not ready this frame.
    // The facts of every stored module come from the facts file beside the store, the rest
    // are preloaded (PSVI_RESOLVE_FIRST_SIGHT_THREADS, default 2; 0: off).
    let fs_threads = psvi_resolve::firstsight::threads_from_env();
    let (facts_file, facts_preload) = programs.start_first_sight_loader(fs_threads, true);
    log.line(&if fs_threads == 0 {
        "PSVI-RENDER: WARNING: first-sight loader off (PSVI_RESOLVE_FIRST_SIGHT_THREADS=0): \
         store first sights load on the resolving threads"
            .to_string()
    } else {
        format!(
            "PSVI-RENDER: first-sight loader {fs_threads} threads: module facts {facts_file} from the facts file, {facts_preload} preloaded{}",
            match programs.store_stamp {
                Some(st) if facts_preload > 0 => format!(
                    " (then written to {})",
                    psvi_resolve::factscache::path(&programs.store_file, st).display()
                ),
                _ => String::new(),
            }
        )
    });
    // An empty store (reset by a translator change) or a missing walk cache is said loudly.
    for n in programs.startup_notes() {
        log.line(&format!("PSVI-RENDER: {n}"));
    }
    let store_file = psvi_shader::files::store_file(&rc.store).ok_or("no .shaders file in the store")?;
    let heap_cap = programs
        .store()
        .info()
        .map(|i| i.profile.image_heap_capacity)
        .unwrap_or(psvi_pipeline::layout::IMAGE_HEAP_CAPACITY);
    let ctx: &psvi_vk::Context = ctx;
    log.line(&format!(
        "PSVI-RENDER: device {} ({}), ballot guards {}, store {} modules indexed, out {}",
        ctx.caps().device_name,
        ctx.caps().driver_name,
        ballot_guards,
        programs.store().info().map(|i| i.record_count).unwrap_or(0),
        rc.out.display()
    ));
    // The reference keeps a store only when its header matches the device (StoreHeader:
    // maxComputeSharedMemorySize among others); one recorded on another device has keys of
    // other host facts, so few stored programs would be found.
    let store_shared = programs.store().info().map_or(0, |i| i.max_compute_shared_memory);
    if store_shared != 0 && store_shared != ctx.caps().limits.max_compute_shared_memory_size {
        log.line(&format!(
            "PSVI-RENDER: warning: the store was recorded on another device (compute shared memory {store_shared}, this device {})",
            ctx.caps().limits.max_compute_shared_memory_size
        ));
    }
    // Before the first module, layout and lowering: this host binds the loop report buffer.
    log.line(&format!(
        "PSVI-RENDER: loop report {} ({}; one line per unit in the pre-submit log)",
        if psvi_pipeline::fuel::host_binds_report() { "on" } else { "off" },
        psvi_pipeline::fuel::REPORT_ENV
    ));
    let info = psvi_record::device::device_info(ctx, heap_cap);
    log.line(&format!(
        "PSVI-RENDER: subgroup size control: compute={} fragment={} (min {} max {}): pipelines require the guest wave",
        info.compute_subgroup_size_control,
        info.fragment_subgroup_size_control,
        info.min_subgroup_size,
        info.max_subgroup_size
    ));
    let (r, end) = psvi_record::device::with_pipeline_device(ctx, info, |pdev| {
        let store = psvi_shader::Store::open(&store_file).map_err(|e| format!("store: {e:?}"))?;
        let translator = crate::callprog::CallTranslator::default();
        // Pipelines across runs: the driver cache file is loaded here, the list read and its
        // prewarm started below (beside the store, keyed by the store's stamp).
        let ps = persist_setup(
            store_file.parent(),
            programs.store_stamp,
            rc.compile_threads.max(1),
            |k| std::env::var(k).ok(),
        );
        let compiler = StoreCompiler::new(Arc::clone(pdev), store, ps.cache.clone())
            .map_err(|e| format!("store compiler: {e}"))?
            .with_translator(Box::new(translator.clone()));
        let cache_note = match (&ps.cache.path, compiler.driver_cache_loaded()) {
            (None, _) if programs.store_stamp.is_none() => "off (the store has no stamp)".to_string(),
            (None, _) => "off (PSVI_PIPELINE_CACHE=0)".to_string(),
            (Some(p), (0, None)) => format!("{} (new)", p.display()),
            (Some(p), (0, Some(why))) => format!("{} started empty: {why}", p.display()),
            (Some(p), (n, _)) => format!("{} loaded {:.1} MiB", p.display(), n as f64 / (1u64 << 20) as f64),
        };
        // Emission workers translate call programs and live modules and run their spirv-val
        // checks (#140). Two were too few once many live modules arrive in one frame (3 to 8 s
        // per flip of waiting in the title's world, under 0.12 s with cores - 4; issue 144).
        // PSVI_RENDER_EMIT_THREADS overrides (1..=16).
        let emit_threads = std::env::var("PSVI_RENDER_EMIT_THREADS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|n| (1..=16).contains(n))
            .unwrap_or_else(|| {
                let cores = std::thread::available_parallelism().map_or(4, |n| n.get());
                cores.saturating_sub(4).clamp(2, 8)
            });
        let mut calls = crate::callprog::CallPrograms::new(emit_threads, translator);
        calls.dump = Some(rc.out.join("callprog"));
        // Call programs across runs: the side file beside the store, keyed by its stamp
        // (PSVI_CALLPROG_PERSIST=0: off).
        let persist_calls = rc.call_programs
            && cfg!(feature = "call-link-emit")
            && std::env::var("PSVI_CALLPROG_PERSIST").ok().as_deref() != Some("0");
        match (persist_calls, store_file.parent(), programs.store_stamp) {
            (true, Some(dir), Some(stamp)) => {
                let path = psvi_compile::callpersist::path(dir, stamp);
                let (keys, warning) = calls.load(&path, stamp);
                let marked = keys.iter().filter(|k| programs.preclassify_call(k)).count();
                if let Some(w) = warning {
                    log.line(&format!("PSVI-RENDER: warning: {w}"));
                }
                log.line(&format!(
                    "PSVI-RENDER: call programs across runs: {}: {} loaded ({} rejected), {} keys marked, prewarm queued",
                    path.display(),
                    calls.stats.loaded,
                    calls.stats.load_rejected,
                    marked
                ));
            }
            (true, _, None) => log.line("PSVI-RENDER: call programs across runs: off (the store has no stamp)"),
            _ => log.line("PSVI-RENDER: call programs across runs: off"),
        }
        let service = Arc::new(Service::new(
            compiler,
            ServiceConfig {
                workers: rc.compile_threads.max(1),
                policy: FirstSeenPolicy::Skip,
            },
        ));
        let persist = if ps.config.list.is_some() || ps.config.save_driver_cache {
            let tlog = log;
            match Persist::start(
                Arc::clone(&service),
                ps.config.clone(),
                Box::new(move |l| tlog.line(&format!("PSVI-RENDER: {l}"))),
            ) {
                Ok((p, info)) => {
                    if let Some(w) = &info.warning {
                        log.line(&format!("PSVI-RENDER: warning: {w}"));
                    }
                    let list = match &ps.config.list {
                        Some(path) => format!(
                            "{}: {} listed, {}, recording {}",
                            path.display(),
                            info.listed,
                            match ps.config.prewarm {
                                Some(n) => format!("{} queued for prewarm (at most {n} at a time)", info.prewarm),
                                None => "prewarm off".into(),
                            },
                            if ps.config.record { "on" } else { "off" }
                        ),
                        None => "off".into(),
                    };
                    log.line(&format!("PSVI-RENDER: pipeline cache {cache_note}; pipeline list {list}"));
                    Some(p)
                }
                Err(e) => {
                    log.line(&format!(
                        "PSVI-RENDER: pipeline cache {cache_note}; pipeline persistence thread failed to start: {e}"
                    ));
                    None
                }
            }
        } else {
            log.line(&format!("PSVI-RENDER: pipeline cache {cache_note}; pipeline list off"));
            None
        };
        let mut pipes = LivePipes::new(&service, Arc::clone(&calls.requests), persist.as_ref());
        pipes.mode = match rc.pipeline_wait {
            crate::render::PipelineWait::Off => WaitMode::Off,
            crate::render::PipelineWait::Producers => WaitMode::Producers,
            crate::render::PipelineWait::All => WaitMode::All,
        };
        pipes.lock().budget = WaitBudget::new(
            Duration::from_millis(rc.pipeline_wait_op_ms),
            Duration::from_millis(rc.pipeline_wait_frame_ms),
        );
        log.line(&format!(
            "PSVI-RENDER: pipeline wait mode={} per_op_ms={} per_frame_ms={} (0 = unbounded; off: never wait, no up-front requests)",
            pipes.mode.name(),
            rc.pipeline_wait_op_ms,
            rc.pipeline_wait_frame_ms
        ));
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
                calls,
                heap_cap,
            )?;
            Ok::<R, String>(f(Some(Box::new(live))))
        })
        .map_err(|e| format!("walker guard: {e:?}"))?;
        drop(pipes);
        if let Some(p) = persist {
            // Pending records written, the driver cache saved (the thread holds the service).
            let st = Arc::clone(&p.stats);
            p.finish();
            log.line(&format!(
                "PSVI-RENDER: pipelines persisted: recorded={} cache_saves={} cache_mib={:.1} errors(record={} save={})",
                st.recorded.load(Relaxed),
                st.cache_saves.load(Relaxed),
                st.cache_saved_bytes.load(Relaxed) as f64 / (1u64 << 20) as f64,
                st.record_errors.load(Relaxed),
                st.cache_save_errors.load(Relaxed)
            ));
        }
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
    fn upfront_plan_requests_deferred_ops_from_known_modules() {
        // Deferred ops: from their first walk, modules never emitted for the guess.
        assert_eq!(upfront_plan(false, true, true, false), Ok(UpfrontModules::KnownOnly));
        // Without defer a GPU-dependent op is refused at lowering: nothing requested.
        assert_eq!(upfront_plan(false, true, false, false), Err(UpfrontSkip::GpuDependent));
        // Ordinary ops as before.
        assert_eq!(upfront_plan(false, false, true, false), Ok(UpfrontModules::Serve));
        assert_eq!(upfront_plan(false, false, false, false), Ok(UpfrontModules::Serve));
        // Safe lane and call programs stay with lowering, deferred or not.
        assert_eq!(upfront_plan(true, true, true, false), Err(UpfrontSkip::Safe));
        assert_eq!(upfront_plan(true, false, true, false), Err(UpfrontSkip::Safe));
        assert_eq!(upfront_plan(false, true, true, true), Err(UpfrontSkip::CallProgram));
        assert_eq!(upfront_plan(false, false, true, true), Err(UpfrontSkip::CallProgram));
    }

    #[test]
    fn guesses_count_until_an_op_uses_them() {
        // Keys: a guess, an ordinary request, a guess a lowered op used.
        let mut st = PipeState {
            guessed: vec![true, false, true],
            used: vec![false, true, true],
            ..Default::default()
        };
        assert_eq!(st.guesses(), (2, 1));
        st.used[0] = true;
        assert_eq!(st.guesses(), (2, 0));
    }

    mod display {
        use super::super::{display_target, is_display_buffer};
        use crate::drive::FlipBuffer;
        use ash::vk::Format as F;
        use psvi_backend::render::lower::TargetSlot;

        const FB: u64 = 0x8000_0000_0000;

        fn tgt(address: u64, w: u32, h: u32, format: F, frame: u32) -> TargetSlot {
            TargetSlot {
                address,
                width: w,
                height: h,
                format,
                aspects: psvi_record::aspect::COLOR,
                id: 0,
                canon: address,
                defined: true,
                storage: false,
                last_frame: frame,
                alive: true,
                tile: Some(0x1b),
                synced: 0,
                drawn_at: address,
                layers: 1,
                layer_stride: 0,
                gpu_written: false,
            }
        }

        fn flip() -> FlipBuffer {
            FlipBuffer {
                size: 48,
                vk_format: F::B8G8R8A8_SRGB.as_raw() as u32,
                address: FB,
                width: 1920,
                height: 1080,
                bytes_per_element: 4,
                ..FlipBuffer::default()
            }
        }

        #[test]
        fn the_display_buffer_is_presented() {
            let ts = vec![
                tgt(0x1000_0000, 3840, 2160, F::R8G8B8A8_UNORM, 7),
                tgt(FB, 1920, 1080, F::R8G8B8A8_UNORM, 7),
            ];
            assert_eq!(display_target(&ts, &flip(), 7, |_| false), Ok((1, F::R8G8B8A8_UNORM)));
        }

        #[test]
        fn other_attributes_at_the_flip_address_are_not_presented() {
            // Same address, drawn this frame, but another extent / texel layout: another image.
            for t in [
                tgt(FB, 1024, 1024, F::R8G8B8A8_UNORM, 7),
                tgt(FB, 1920, 1080, F::R16G16B16A16_SFLOAT, 7),
                tgt(FB, 1920, 1080, F::B10G11R11_UFLOAT_PACK32, 7),
            ] {
                assert!(!is_display_buffer(&t, &flip()));
                assert_eq!(display_target(&[t], &flip(), 7, |_| false), Err("attributes-differ"));
            }
            // A larger target elsewhere is never a substitute.
            let ts = vec![tgt(0x1000_0000, 3840, 2160, F::R8G8B8A8_UNORM, 7)];
            assert_eq!(display_target(&ts, &flip(), 7, |_| false), Err("not-rendered"));
        }

        #[test]
        fn an_aliased_other_surface_is_not_presented() {
            // The target at the flip address received this frame's draws through another guest
            // mapping with the same canonical address.
            let mut t = tgt(FB, 1920, 1080, F::R8G8B8A8_UNORM, 7);
            t.canon = 0x4000;
            t.drawn_at = 0x9000_0000_0000;
            assert_eq!(display_target(&[t], &flip(), 7, |_| false), Err("aliased"));
        }

        #[test]
        fn stale_or_tainted_display_buffers_are_not_presented() {
            let ts = vec![tgt(FB, 1920, 1080, F::R8G8B8A8_UNORM, 6)];
            assert_eq!(display_target(&ts, &flip(), 7, |_| false), Err("stale"));
            let ts = vec![tgt(FB, 1920, 1080, F::R8G8B8A8_UNORM, 7)];
            assert_eq!(display_target(&ts, &flip(), 7, |a| a == FB), Err("incomplete"));
            let mut t = tgt(FB, 1920, 1080, F::R8G8B8A8_UNORM, 7);
            t.defined = false;
            assert_eq!(display_target(&[t], &flip(), 7, |_| false), Err("not-rendered"));
        }

        #[test]
        fn the_matching_target_wins_over_a_newer_foreign_one_at_the_address() {
            let ts = vec![
                tgt(FB, 1920, 1080, F::R8G8B8A8_UNORM, 7),
                tgt(FB, 1920, 1080, F::R16G16B16A16_SFLOAT, 8),
            ];
            assert_eq!(display_target(&ts, &flip(), 7, |_| false), Ok((0, F::R8G8B8A8_UNORM)));
        }
    }

    fn translate_request(module_id: u64) -> Arc<psvi_compile::translate::TranslateRequest> {
        Arc::new(psvi_compile::translate::TranslateRequest {
            module_id,
            key: psvi_shader::ProgramKey {
                stage: 2,
                user_data_count: 0,
                hash: 1,
                static_state: Vec::new(),
            },
            code: Vec::new(),
            back_code: Vec::new(),
            input_info: Vec::new(),
            user_data: Vec::new(),
            user_data_base: 0,
            wave_size: 64,
            specialization: Vec::new(),
            window: (0, 32),
        })
    }

    /// A graphics pipeline whose pixel module was translated live: its request carries that
    /// module's translate request (the store compiler has no other way to get the module; without
    /// it the compile ends in "module not available" for good), and a request made before the
    /// module was served is a different request from the one after (built again).
    #[test]
    fn graphics_requests_carry_their_live_modules() {
        let (stored_vs, live_ps) = (0x1111_u64, 0x2222_u64);
        let key = psvi_pipeline::key::GraphicsPipelineKey {
            stage_ids: [stored_vs, 0, 0, live_ps],
            ..Default::default()
        };
        let d = PipelineDesc::Graphics {
            key: Box::new(key),
            rect: Vec::new(),
        };
        let calls = Mutex::new(HashMap::new());
        let before = request_of(&d, &calls);
        let PipelineRequest::Graphics { translate, .. } = &before else {
            panic!("not graphics")
        };
        assert!(translate.is_empty());
        calls.lock().unwrap().insert(live_ps, translate_request(live_ps));
        calls.lock().unwrap().insert(0x3333, translate_request(0x3333));
        let after = request_of(&d, &calls);
        let PipelineRequest::Graphics { translate, .. } = &after else {
            panic!("not graphics")
        };
        let ids: Vec<u64> = translate.iter().map(|t| t.module_id).collect();
        assert_eq!(ids, vec![live_ps], "only the stage modules served live");
        assert_ne!(before, after, "served later: a new request, not the failed one");
        assert_eq!(
            request_label(&after),
            "graphics 0000000000001111+0000000000002222*"
        );
        // Compute requests did this already.
        let c = request_of(&PipelineDesc::Compute { module_id: 0x3333 }, &calls);
        assert!(matches!(c, PipelineRequest::Compute { translate: Some(_), .. }));
        assert_eq!(request_label(&c), "compute 0000000000003333*");
    }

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

    /// The 8-bit fast paths give exactly what the generic decode gives, for every byte value.
    #[test]
    fn rgba8_fast_path_matches_generic_decode() {
        use ash::vk::Format as F;
        let px: Vec<u8> = (0..256u32 * 4).map(|i| ((i * 7 + i / 4) & 0xff) as u8).collect();
        let (w, h) = (256u32, 1u32);
        let unorm8 = |c: f32| (c.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
        for f in [F::R8G8B8A8_UNORM, F::R8G8B8A8_SRGB, F::B8G8R8A8_UNORM, F::B8G8R8A8_SRGB] {
            let img = psvi_present::oracle::CpuImage::new(f, w, h, px.clone()).unwrap();
            let generic: Vec<u8> = img
                .decode()
                .iter()
                .flat_map(|p| [unorm8(p[0]), unorm8(p[1]), unorm8(p[2]), 255])
                .collect();
            assert_eq!(to_rgba8(f, w, h, &px).unwrap(), generic, "{f:?}");
        }
        // Every value reaches every channel position.
        let all: Vec<u8> = (0..=255u8).flat_map(|v| [v, v, v, v]).collect();
        let img = psvi_present::oracle::CpuImage::new(F::R8G8B8A8_UNORM, 256, 1, all.clone()).unwrap();
        let generic: Vec<u8> = img
            .decode()
            .iter()
            .flat_map(|p| [unorm8(p[0]), unorm8(p[1]), unorm8(p[2]), 255])
            .collect();
        assert_eq!(to_rgba8(F::R8G8B8A8_UNORM, 256, 1, &all).unwrap(), generic);
    }

    /// CPU cost of the display conversion at 3840x2160 (`--ignored --nocapture`).
    #[test]
    #[ignore]
    fn rgba8_conversion_timing_4k() {
        use ash::vk::Format as F;
        let (w, h) = (3840u32, 2160u32);
        let px: Vec<u8> = (0..w as usize * h as usize * 4).map(|i| (i * 31) as u8).collect();
        let unorm8 = |c: f32| (c.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
        let t = Instant::now();
        let img = psvi_present::oracle::CpuImage::new(F::R8G8B8A8_UNORM, w, h, px.clone()).unwrap();
        let generic: Vec<u8> = img
            .decode()
            .iter()
            .flat_map(|p| [unorm8(p[0]), unorm8(p[1]), unorm8(p[2]), 255])
            .collect();
        let tg = t.elapsed();
        let t = Instant::now();
        let fast = to_rgba8(F::R8G8B8A8_UNORM, w, h, &px).unwrap();
        let tf = t.elapsed();
        let t = Instant::now();
        let hsh = crate::present_trace::pixels_hash(&fast);
        let th = t.elapsed();
        assert_eq!(fast, generic);
        eprintln!("4k RGBA8: generic decode {tg:?}, fast path {tf:?}, trace hash {th:?} ({hsh:x})");
    }

    /// The VRAM headroom stop's room: the budget while it covers the process's usage, else the
    /// heaps' size.
    #[test]
    fn heap_vram_cap_leaves_the_headroom_stop_untouched() {
        const G: u64 = 1 << 30;
        // 16 GiB room, 6 GiB used, heap holds 1 GiB: may grow by 0.6 * 16 - 6 GiB.
        let c = heap_vram_cap(G, 6 * G, 16 * G, 0.6, None);
        assert_eq!(c, G + ((16 * G) as f64 * 0.6) as u64 - 6 * G);
        // Usage already above the fraction: no growth, never 0 (0 = unlimited).
        assert_eq!(heap_vram_cap(0, 12 * G, 16 * G, 0.6, None), 1);
        assert_eq!(heap_vram_cap(2 * G, 12 * G, 16 * G, 0.6, None), 2 * G);
        // An explicit cap wins; 0 still means "everything new in host memory".
        assert_eq!(heap_vram_cap(G, 0, 16 * G, 0.6, Some(512 << 20)), 512 << 20);
        assert_eq!(heap_vram_cap(G, 0, 16 * G, 0.6, Some(0)), 1);
    }

    #[test]
    fn texcache_budget_from_the_room() {
        const M: u64 = 1 << 20;
        assert_eq!(texcache_budget(15_537 * M, None), 15_537 * M / 10);
        assert_eq!(texcache_budget(1_000 * M, None), 256 * M);
        assert_eq!(texcache_budget(0, None), 0);
        assert_eq!(texcache_budget(15_537 * M, Some(0)), 0);
        assert_eq!(texcache_budget(15_537 * M, Some(512 * M)), 512 * M);
    }

    #[test]
    fn heap_budget_auto_follows_free_vram() {
        const M: u64 = 1 << 20;
        // 8 GiB card, heap limit 4013 MiB (0.55 of 7296), 3000 MiB in use, nothing admitted.
        assert_eq!(heap_budget_auto(0, 0, 3000 * M, 4013 * M), 1013 * M);
        // 1500 MiB admitted, 1000 created (in the usage), 500 pending: 1500 + 1013 - 500.
        assert_eq!(heap_budget_auto(1500 * M, 1000 * M, 3000 * M, 4013 * M), 2013 * M);
        // Over the limit already: the heap keeps what it has, nothing new.
        assert_eq!(heap_budget_auto(1500 * M, 1500 * M, 6000 * M, 4013 * M), 1500 * M);
    }

    #[test]
    fn vram_room_ignores_a_budget_below_the_usage() {
        const M: u64 = 1 << 20;
        let over = |usage: u64, budget: u64, size: u64| {
            let room = vram_room(usage, budget, size);
            room > 0 && usage as f64 > room as f64 * 0.75
        };
        // RADV (budget = usage + free VRAM): the budget, as before. 16 GiB card with the
        // desktop: stops above 75% of the budget.
        assert_eq!(vram_room(11_000 * M, 15_500 * M, 16_384 * M), 15_500 * M);
        assert!(!over(11_000 * M, 15_500 * M, 16_384 * M));
        assert!(over(11_700 * M, 15_500 * M, 16_384 * M));
        // WDDM, 16 GiB RTX 5080: budget 5072 MiB at a usage of 5738 MiB. The budget stopped
        // rendering at a third of the card; the heap size does not.
        assert_eq!(vram_room(5738 * M, 5072 * M, 16_384 * M), 16_384 * M);
        assert!(!over(5738 * M, 5072 * M, 16_384 * M));
        // Over 75% of the heaps still stops.
        assert!(over(12_400 * M, 12_000 * M, 16_384 * M));
        // Nothing known yet: no stop.
        assert_eq!(vram_room(0, 0, 0), 0);
    }

    /// On a 16 GiB card beside the desktop, the arena plus the image heap and the texture cache
    /// (which fill the usage up to VRAM_CACHE_FRACTION of the room) plus what is allocated after
    /// them (render targets and per-frame textures: 736 MiB in l2_texcache1) stay under 70% of
    /// the room (the resume line), and under the pause line through a 15% budget dip.
    #[test]
    fn vram_sizing_leaves_the_desktop_room() {
        const M: u64 = 1 << 20;
        let later = 736 * M;
        for room in [14_780 * M, 15_500 * M] {
            let arena = psvi_backend::render::lower::arena_max_for_device(room);
            assert!(arena <= room / 4 && arena <= 4 << 30);
            // The arena and the page table (536 MiB) leave the heap and the cache 3 GiB under
            // the cap (the heap held 2,966 MiB in l2_texcache1).
            assert!(arena + 536 * M + 3_072 * M < (room as f64 * VRAM_CACHE_FRACTION) as u64);
            let steady = (room as f64 * VRAM_CACHE_FRACTION) as u64 + later;
            assert!((steady as f64) < room as f64 * 0.70, "{steady} of {room}");
            assert!((steady as f64) < room as f64 * 0.85 * 0.75, "{steady} of {room}");
            // The heap's and the cache's caps stop growth at the fraction.
            let cap = heap_vram_cap(2_000 * M, (room as f64 * VRAM_CACHE_FRACTION) as u64, room, VRAM_CACHE_FRACTION, None);
            assert_eq!(cap, 2_000 * M);
        }
        // l2_texcache1's dip (14,780 -> 12,736 MiB) with this sizing: no pause.
        let steady = (14_780.0 * VRAM_CACHE_FRACTION) as u64 * M + later;
        assert!((steady as f64) < 12_736.0 * M as f64 * 0.75);
    }

    /// A VRAM pause needs VRAM_STOP_CHECKS readings over the fraction in a row; a shorter run
    /// is a dip, counted once when it ends.
    #[test]
    fn vram_headroom_pauses_only_when_it_persists() {
        use HeadroomVerdict::*;
        const M: u64 = 1 << 20;
        assert_eq!(VRAM_STOP_CHECKS, 3);
        let t0 = Instant::now();
        let at = |ms: u64| t0 + Duration::from_millis(ms);
        let mut h = VramHeadroom::new(Duration::from_secs(10));
        let (lo, hi, room) = (10_000 * M, 13_000 * M, 16_000 * M);
        assert_eq!(h.check(at(0), lo, room, 0.75), Under);
        // One reading over: a dip, no pause.
        assert_eq!(h.check(at(10), hi, room, 0.75), Over);
        assert_eq!(h.check(at(20), lo, room, 0.75), Dip(1));
        assert_eq!(h.check(at(30), lo, room, 0.75), Under);
        // Two in a row: still a dip.
        assert_eq!(h.check(at(40), hi, room, 0.75), Over);
        assert_eq!(h.check(at(50), hi, room, 0.75), Over);
        assert_eq!(h.check(at(60), lo, room, 0.75), Dip(2));
        assert_eq!(h.dips, 2);
        // Readings alternating over/under never pause.
        for i in 0..100 {
            assert_eq!(h.check(at(100 + 2 * i), hi, room, 0.75), Over);
            assert_eq!(h.check(at(101 + 2 * i), lo, room, 0.75), Dip(1));
        }
        assert!(!h.paused());
        // Three in a row: pause at the third reading.
        assert_eq!(h.check(at(400), hi, room, 0.75), Over);
        assert_eq!(h.check(at(410), hi, room, 0.75), Over);
        assert_eq!(h.check(at(420), hi, room, 0.75), Pause);
        assert!(h.paused());
        assert_eq!(h.pauses, 1);
    }

    /// l2_texcache1: the driver's budget dipped from 14,780 to 12,736 MiB while PSVI stayed at
    /// 10,259 MiB. The gate pauses, and resumes once the budget is back, with hysteresis and
    /// at most one transition per second; a budget dip never stops for good.
    #[test]
    fn vram_headroom_resumes_after_a_budget_dip() {
        use HeadroomVerdict::*;
        const M: u64 = 1 << 20;
        let t0 = Instant::now();
        let at = |ms: u64| t0 + Duration::from_millis(ms);
        let mut h = VramHeadroom::new(Duration::from_secs(10));
        let usage = 10_259 * M;
        assert_eq!(h.check(at(0), usage, 14_780 * M, 0.75), Under);
        assert_eq!(h.check(at(100), usage, 12_736 * M, 0.75), Over);
        assert_eq!(h.check(at(200), usage, 12_736 * M, 0.75), Over);
        assert_eq!(h.check(at(300), usage, 12_736 * M, 0.75), Pause);
        // Long in the dip: paused, never stopped (the room is below the largest seen).
        for i in 0..300 {
            assert_eq!(h.check(at(400 + 100 * i), usage, 12_736 * M, 0.75), Paused);
        }
        // Between the resume line (70%) and the pause line (75%): stays paused (hysteresis).
        // 10,259 / 14,000 = 73%.
        for i in 0..10 {
            assert_eq!(h.check(at(31_000 + 100 * i), usage, 14_000 * M, 0.75), Paused);
        }
        // Under the resume line, but one reading over it resets the count.
        let room = 15_000 * M; // 68%
        assert_eq!(h.check(at(33_000), usage, room, 0.75), Paused);
        assert_eq!(h.check(at(33_100), usage, room, 0.75), Paused);
        assert_eq!(h.check(at(33_200), usage, 14_000 * M, 0.75), Paused);
        assert_eq!(h.check(at(33_300), usage, room, 0.75), Paused);
        assert_eq!(h.check(at(33_400), usage, room, 0.75), Paused);
        assert_eq!(h.check(at(33_500), usage, room, 0.75), Resume(Duration::from_millis(33_200)));
        assert!(!h.paused());
        // Over again right after the resume: no pause within the dwell time (1 s) ...
        assert_eq!(h.check(at(33_600), usage, 12_736 * M, 0.75), Over);
        assert_eq!(h.check(at(33_700), usage, 12_736 * M, 0.75), Over);
        assert_eq!(h.check(at(33_800), usage, 12_736 * M, 0.75), Over);
        assert_eq!(h.check(at(34_400), usage, 12_736 * M, 0.75), Over);
        // ... then the pause.
        assert_eq!(h.check(at(34_500), usage, 12_736 * M, 0.75), Pause);
        assert_eq!(h.pauses, 2);
        // And no resume within a second of that pause, however low the usage.
        assert_eq!(h.check(at(34_600), M, room, 0.75), Paused);
        assert_eq!(h.check(at(34_700), M, room, 0.75), Paused);
        assert_eq!(h.check(at(34_800), M, room, 0.75), Paused);
        assert_eq!(h.check(at(35_400), M, room, 0.75), Paused);
        assert!(matches!(h.check(at(35_500), M, room, 0.75), Resume(_)));
    }

    /// Runaway growth: the process's own usage over the fraction of the largest room seen for
    /// the runaway time stops for good, paused or not; a shorter excursion does not.
    #[test]
    fn vram_headroom_stops_on_runaway_growth() {
        use HeadroomVerdict::*;
        const M: u64 = 1 << 20;
        let t0 = Instant::now();
        let at = |ms: u64| t0 + Duration::from_millis(ms);
        let room = 15_000 * M;
        let mut h = VramHeadroom::new(Duration::from_secs(10));
        assert_eq!(h.check(at(0), 9_000 * M, room, 0.75), Under);
        // 12,000 of 15,000 MiB: over the fraction of the largest room (no budget dip).
        assert_eq!(h.check(at(100), 12_000 * M, room, 0.75), Over);
        assert_eq!(h.check(at(200), 12_000 * M, room, 0.75), Over);
        assert_eq!(h.check(at(300), 12_000 * M, room, 0.75), Pause);
        assert_eq!(h.check(at(9_000), 12_000 * M, room, 0.75), Paused);
        // Back under the line of the largest room for a moment: the runaway clock restarts.
        assert_eq!(h.check(at(9_100), 11_000 * M, room, 0.75), Paused);
        assert_eq!(h.check(at(9_200), 12_000 * M, room, 0.75), Paused);
        assert_eq!(h.check(at(19_100), 12_000 * M, room, 0.75), Paused);
        assert_eq!(h.check(at(19_200), 12_000 * M, room, 0.75), Stop);
        // Runaway time 0 stops at the first reading over the largest room's line.
        let mut z = VramHeadroom::new(Duration::ZERO);
        assert_eq!(z.check(at(0), 12_000 * M, room, 0.75), Stop);
        // Nothing known yet: nothing happens.
        let mut n = VramHeadroom::new(Duration::ZERO);
        assert_eq!(n.check(at(0), 0, 0, 0.75), Under);
    }

    #[test]
    fn steps_line_partitions_lower() {
        let last = StepNs {
            lower_op: 1_000_000,
            lower_submit: 500_000,
            ..StepNs::default()
        };
        let cur = StepNs {
            cpu_writes: 2_000_000,
            calls_early: 4_000_000,
            lower_facts: 1_000_000,
            lower_settle: 3_000_000,
            lower_op: 9_000_000,
            lower_submit: 4_500_000,
            submit_present: 6_000_000,
            ..last
        };
        // Over 2 flips: lower 20 ms = facts 1 + settle 3 + op 8 + nested submit 4 + 4 not covered.
        let line = steps_line(12.5, &cur, &last, 20_000_000, 2.0);
        assert_eq!(
            line,
            "PSVI-STEPS t=12.5 ms/flip cpu_writes=1.00 calls_early=2.00 upfront=0.00 \
             | lower facts=0.50 frame_change=0.00 reserve=0.00 settle=1.50 op=4.00 refuse=0.00 \
             cp_write=0.00 flip=0.00 submit=2.00 rest=2.00 | submit vram_check=0.00 present=3.00"
        );
        // Steps never exceed the phase: the rest stays at zero rather than wrapping.
        assert!(steps_line(0.0, &cur, &last, 1, 1.0).contains("rest=0.00"));
    }

    #[test]
    fn step_macro_excludes_nested_submits() {
        struct S {
            stats: LiveStats,
        }
        let mut s = S {
            stats: LiveStats::default(),
        };
        let r = step!(s.lower_reserve, {
            std::thread::sleep(Duration::from_millis(50));
            // A unit submitted inside the step that took (as counted) 30 ms.
            s.stats.steps.lower_submit += 30_000_000;
            7
        });
        assert_eq!(r, 7);
        // At least 50 - 30 ms of its own; far below the 50 ms it took with the submit.
        let own = s.stats.steps.lower_reserve;
        assert!((20_000_000..50_000_000).contains(&own), "own time {own} ns");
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
    fn deny_modules_switch() {
        assert!(deny_modules_from(None).is_empty());
        assert!(deny_modules_from(Some("none")).is_empty());
        let ids = deny_modules_from(Some("0x6f71f019d7556004, 3c15a32defc848af"));
        assert_eq!(ids.len(), 2);
        assert!(ids.contains(&0x6f71f019d7556004) && ids.contains(&0x3c15a32defc848af));
    }

    #[test]
    fn persist_switches() {
        let dir = std::path::Path::new("store");
        let env = |vars: &'static [(&'static str, &'static str)]| {
            move |k: &str| vars.iter().find(|(n, _)| *n == k).map(|(_, v)| v.to_string())
        };
        // Defaults: everything on, prewarm with half the workers.
        let s = persist_setup(Some(dir), Some(0xab), 4, env(&[]));
        assert_eq!(s.cache.path, Some(dir.join("pipecache-00000000000000ab-v1.bin")));
        assert_eq!(s.config.list, Some(dir.join("pipelines-00000000000000ab-v1.bin")));
        assert_eq!((s.config.record, s.config.prewarm, s.config.save_driver_cache), (true, Some(2), true));
        assert_eq!(persist_setup(Some(dir), Some(1), 1, env(&[])).config.prewarm, Some(1));
        // Each switch alone.
        let s = persist_setup(Some(dir), Some(1), 4, env(&[("PSVI_PIPELINE_CACHE", "0")]));
        assert!(s.cache.path.is_none() && !s.config.save_driver_cache && s.config.list.is_some());
        let s = persist_setup(Some(dir), Some(1), 4, env(&[("PSVI_PIPELINE_PREWARM", "0")]));
        assert!(s.config.prewarm.is_none() && s.config.record && s.config.list.is_some());
        let s = persist_setup(Some(dir), Some(1), 4, env(&[("PSVI_PIPELINE_PREWARM", "3")]));
        assert_eq!(s.config.prewarm, Some(3));
        let s = persist_setup(
            Some(dir),
            Some(1),
            4,
            env(&[("PSVI_PIPELINE_PREWARM", "0"), ("PSVI_PIPELINE_RECORD", "0")]),
        );
        assert!(s.config.list.is_none() && s.cache.path.is_some());
        // No store stamp: nothing persists.
        let s = persist_setup(Some(dir), None, 4, env(&[]));
        assert!(s.cache.path.is_none() && s.config.list.is_none() && !s.config.save_driver_cache);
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

    /// `PSVI_DIAG_ROOTS=1` in non-defer (`refuse`) mode: a `GpuDependent` refusal from
    /// `Lowering::push` becomes an original root, an in-frame `Upstream` refusal chains to it,
    /// and a next-frame `Carried` refusal traces back to the same original root.
    #[test]
    fn diag_roots_records_refusals_from_lowering() {
        use psvi_backend::render::{Lowering, Refusal, TaintCarry};
        use psvi_ir::resolved::{AccessUsage, GuestAccess};
        use psvi_ir::{DispatchKind, DispatchRecord, OpId, SnapshotId, Span32, UserDataRef};

        struct EmptyMem;
        impl psvi_record::bind::GuestRead for EmptyMem {
            fn read(&self, _addr: u64, _out: &mut [u8]) -> bool {
                false
            }
        }
        struct EmptyMods;
        impl ModuleSource for EmptyMods {
            fn facts(&self, _id: u64) -> Option<Arc<BindFacts>> {
                None
            }
        }
        struct NoPipes;
        impl PipelineRequests for NoPipes {
            fn request(&self, _desc: &PipelineDesc) -> u64 {
                0
            }
        }

        let make_dispatch = |frame: u32, gpu_dependent: bool, accesses: &[GuestAccess]| {
            let mut seg = ResolvedSegment::default();
            seg.accesses.extend_from_slice(accesses);
            let w = ShaderWork {
                snapshot: SnapshotId::default(),
                stages: Span32::EMPTY,
                accesses: Span32 {
                    start: 0,
                    len: accesses.len() as u32,
                },
                uploads: Span32::EMPTY,
                indirect: None,
                targets: None,
                state: None,
                gpu_dependent,
            };
            let op = ResolvedOp {
                id: OpId { frame, queue: 0, segment: 0, op: 0 },
                packet: 0,
                kind: ResolvedKind::Dispatch(w),
                safe: None,
                reasons: Span32::EMPTY,
            };
            let scan = Op::Dispatch(DispatchRecord {
                packet: 0,
                snapshot: SnapshotId::default(),
                kind: DispatchKind::Direct { x: 1, y: 1, z: 1 },
                initiator: 0,
                user_data: UserDataRef::default(),
            });
            (seg, op, w, scan)
        };
        let buf = |address: u64, bytes: u64, read: bool, write: bool| GuestAccess {
            range: GuestRange { address, bytes },
            read,
            write,
            usage: AccessUsage::StorageBuffer,
            stages: 0,
            host_only: false,
            image: None,
        };

        let mut lower = Lowering::new(LowerConfig {
            gpu_dependent: GpuDependentPolicy::Refuse,
            ..Default::default()
        });
        lower.keep_last_refusal = true;
        lower.taint_carry = TaintCarry::Refuse;
        let mut roots = crate::diag_roots::Roots::default();

        // Frame 0, op 1: refused by policy (gpu_dependent), writes 0x1000..0x1100.
        lower.begin_frame(0);
        let (seg1, op1, w1, scan1) = make_dispatch(0, true, &[buf(0x1000, 0x100, false, true)]);
        let inp1 = OpIn { tag: 1, seg: &seg1, op: &op1, scan: &scan1, regs: RegFacts::default(), fill: None };
        assert_eq!(
            lower.push(&inp1, &EmptyMem, &EmptyMods, &NoPipes, &NoSeeds),
            Err(Refusal::GpuDependent)
        );
        let ex1 = record_refused_root(&mut roots, &mut lower, 1, None, &seg1, &w1);
        assert!(ex1.as_deref().is_some_and(|s| s.contains("DIAG-ROOTS example: op 1:")), "{ex1:?}");

        // Frame 0, op 2: reads 0x1000..0x1040 (tainted by op 1) and writes 0x2000..0x2100.
        let (seg2, op2, w2, scan2) = make_dispatch(
            0,
            false,
            &[buf(0x1000, 0x40, true, false), buf(0x2000, 0x100, false, true)],
        );
        let inp2 = OpIn { tag: 2, seg: &seg2, op: &op2, scan: &scan2, regs: RegFacts::default(), fill: None };
        assert_eq!(
            lower.push(&inp2, &EmptyMem, &EmptyMods, &NoPipes, &NoSeeds),
            Err(Refusal::Upstream(1))
        );
        assert_eq!(record_refused_root(&mut roots, &mut lower, 2, None, &seg2, &w2), None);

        let f0 = roots.end_frame(Some(0)).expect("frame 0 root summary");
        assert!(f0.contains("original_roots=1 chained_same=1 from_earlier=0"), "{f0}");
        assert!(f0.contains("op 1 down=1 [walk depends on GPU-written memory (gpu_dependent): refused by policy]"), "{f0}");

        // Frame 1, op 3: reads 0x2000..0x2040 (carried taint of op 2, which chained to root 1).
        lower.begin_frame(1);
        let (seg3, op3, w3, scan3) = make_dispatch(1, false, &[buf(0x2000, 0x40, true, false)]);
        let inp3 = OpIn { tag: 3, seg: &seg3, op: &op3, scan: &scan3, regs: RegFacts::default(), fill: None };
        assert_eq!(
            lower.push(&inp3, &EmptyMem, &EmptyMods, &NoPipes, &NoSeeds),
            Err(Refusal::Carried(2))
        );
        assert_eq!(record_refused_root(&mut roots, &mut lower, 3, None, &seg3, &w3), None);

        let f1 = roots.end_frame(Some(1)).expect("frame 1 root summary");
        assert!(f1.contains("original_roots=0 chained_same=0 from_earlier=1 untraced=0"), "{f1}");
        assert!(f1.contains("previous frame's roots in this frame: op 1 next=1"), "{f1}");
        let tot = roots.summary(4);
        assert!(tot.contains("frames=2 original_roots=1 chained=2 untraced=[] unattributed=0"), "{tot}");
    }
}

/// Modules refused from the start, like the slow-module guard's (`PSVI_RENDER_DENY_MODULES`:
/// comma-separated hex module ids; `none` or unset: no list). It used to default to the
/// mesh-stage modules of the indirect mesh draws that hung the GPU twice on 2026-11-30 (21:25
/// and 21:46, full MODE1 resets, gold-1b frame 0 tags ~3079-3142); their mesh output counts
/// are now clamped to the declared maxima (psvi-pipeline `mesh_outputs`) and the frame ran
/// whole on the GPU with them allowed, so the default is empty.
fn deny_modules() -> HashSet<u64> {
    deny_modules_from(std::env::var("PSVI_RENDER_DENY_MODULES").ok().as_deref())
}

fn deny_modules_from(v: Option<&str>) -> HashSet<u64> {
    match v {
        None => HashSet::new(),
        Some(v) if v.trim() == "none" => HashSet::new(),
        Some(v) => v
            .split(',')
            .filter_map(|x| u64::from_str_radix(x.trim().trim_start_matches("0x"), 16).ok())
            .collect(),
    }
}
