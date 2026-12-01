//! Programs neither the store nor the recipes know, translated live (the reference translates
//! them at first use and compiles their modules; PSVI's store is a copy of an earlier run's).
//!
//! On the first stage with such a key the worker thread that resolves it builds the translation
//! input from the guest code and the stage's registration record (the stage's input info, which
//! the translator library builds from the fields the derivation found: compute the dispatch's
//! `ShaderComputeInputInfo`, graphics the draw's `ShaderVertexInputInfo` /
//! `ShaderPixelInputInfo`, ABI 1.7), classifies the program (GPU-selected calls of a compute
//! program stay with the serial call linker; a graphics program with such calls has none) and
//! translates it; the program and its plan are kept for the session. Each new
//! (specialization, push window) of such a program is emitted once, on the worker that first
//! walks it: the module id is the module's own (the reference's formula over the program key,
//! push-data start and specialization, checked against [`psvi_shader::ProgramKey::module_id`]),
//! and the SPIR-V and binding facts stay in the module table, where consumers that serve modules
//! not in the store (the store compiler's translator hook) find them by module id
//! ([`crate::programs::Programs::live_module`]).
//!
//! Graphics stages are translated per stage, as the reference's `PipelineCache::GetProgram` does:
//! a stage's program depends on its own input info only (program key = stage, code hash, user-data
//! count, `BuildStageStaticKey` of that info), its module on the program, the walk's
//! specialization and the push-data window, which for the vertex stage is the one the pixel module
//! leaves. So a vertex stage's module is emitted only once the draw's pixel module is known (the
//! reference compiles no vertex module for a draw whose pixel stage has none). Tessellation draws
//! are not derived (no program). With a translator library older than ABI 1.7 the input info
//! cannot be built and graphics keys fail ("input info: unsupported").
//!
//! Background mode ([`Live::set_background`], the live renderer): translations and emissions
//! run on a pool of translator threads instead of the resolving thread; until one is done the
//! lookup answers "not ready" (the stage has no program / module yet: the op is refused, its
//! outputs tainted, exactly like a pipeline that is not compiled yet). A live title cannot wait:
//! one new area brings hundreds of translations of up to seconds each, and the title's GPU
//! watchdog ends the process after about 30 s without GPU progress. Without it (offline tools)
//! every translation runs on the calling thread, as the reference does.
//!
//! Inline budget (background mode, [`Live::set_inline_budget`]): a lookup that would answer "not
//! ready" runs the translation or emission on the resolving thread instead while a leaky bucket
//! of resolving-thread time allows it (default: bursts of 2 s, refilled at a quarter of wall
//! time). A known pixel program under a new specialization (the title's full-screen passes:
//! about 1,400 specializations of one program in the recipes, 4-60 ms each) is then ready in the
//! frame that first draws it; in background mode alone, the backlog of a new area (hundreds of
//! jobs) left it "no module" for several frames, and every op after a refused page-table writer
//! with it. The bucket keeps the watchdog's bound: the resolving thread spends at most the burst
//! plus a quarter of the time since.
//!
//! Store writing ([`Live::set_store_sink`], the live renderer): every module emitted here that the
//! reference would store (translate flags 0, the key formula's id) is also offered to
//! [`crate::storewrite::LiveStore`], which appends it to the shader store in the background, so the
//! next run finds it there instead of translating it again.

use crate::programs::{ModuleFacts, Ready};
use psvi_shader::{HostProfile, Module, Plan, Program, ProgramKey, PushWindow, TranslateInput};
use rustc_hash::FxHashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock, mpsc};

/// Owned translation input of a live program (what [`TranslateInput`] borrows).
#[derive(Clone, Debug, Default)]
pub struct LiveInput {
    pub code: Vec<u32>,
    /// GS back half of a split NGG program (recipes only).
    pub back_code: Vec<u32>,
    /// This build's stage input-info bytes.
    pub input_info: Vec<u8>,
    pub user_data: Vec<u32>,
    pub user_data_base: u32,
    pub wave_size: u32,
    /// Translate flags (`KYTY_SHADER_TRANSLATE_*`; 0 = the reference's translation).
    pub flags: u32,
}

impl LiveInput {
    pub fn translate_input<'a>(&'a self, key: &'a ProgramKey) -> TranslateInput<'a> {
        TranslateInput {
            stage: key.stage,
            code: &self.code,
            back_code: &self.back_code,
            input_info: &self.input_info,
            user_data: &self.user_data,
            user_data_count: key.user_data_count,
            user_data_base: self.user_data_base,
            wave_size: self.wave_size,
            shader_hash: key.hash,
            static_state: &key.static_state,
        }
    }
}

/// What a live key turned out to be.
pub enum LiveKind {
    /// A program translated live.
    Program {
        program: Program,
        plan: Arc<Plan>,
        input: LiveInput,
    },
    /// GPU-selected calls: linked per dispatch by the serial call linker.
    Call,
    /// No translation (no registration, unreadable code, no input info, translator error).
    Failed(String),
}

/// One live program (per program-key hash and translate flags).
pub struct LiveProgram {
    pub key: ProgramKey,
    kind: OnceLock<LiveKind>,
    fast: OnceLock<Option<Arc<psvi_walk::fast::Fast>>>,
    /// Background mode: the classification was handed to the translator pool.
    queued: AtomicBool,
    /// Background mode: the lowering was handed to the translator pool.
    lower_queued: AtomicBool,
}

impl LiveProgram {
    /// Background mode: not classified yet (the translator pool is still on it).
    pub fn is_pending(&self) -> bool {
        self.kind.get().is_none()
    }

    pub fn kind(&self) -> Option<&LiveKind> {
        self.kind.get()
    }

    /// The plan of a translated program.
    pub fn plan(&self) -> Option<&Arc<Plan>> {
        match self.kind.get()? {
            LiveKind::Program { plan, .. } => Some(plan),
            _ => None,
        }
    }

    pub fn is_call(&self) -> bool {
        matches!(self.kind.get(), Some(LiveKind::Call))
    }

    /// The compiled Rust walk program of the plan (built on first use).
    pub fn fast(&self) -> Option<&Arc<psvi_walk::fast::Fast>> {
        let plan = self.plan()?;
        self.fast
            .get_or_init(|| crate::rwalk::lower_plan(plan).map(Arc::new))
            .as_ref()
    }
}

/// A module emitted live: everything a consumer needs to serve it by id.
pub struct LiveModule {
    pub id: u64,
    pub key: ProgramKey,
    /// The module (SPIR-V, compiled info, outputs; `Sync`).
    pub module: Module,
    pub facts: ModuleFacts,
    /// The translation input and the emission's specialization and push window (a consumer's
    /// translate request for this module).
    pub input: LiveInput,
    pub specialization: Vec<u8>,
    pub window: (u32, u32),
    /// Planning facts of a variant module (`input.flags != 0`): it reads guest memory through
    /// the page table at V#s the shader loads (`page_table_reads`: unknown ranges, every
    /// earlier GPU write must be complete) and, with address writes, writes through it
    /// (`facts.address_writes`: unknown ranges, as device-address writers); the plan's static
    /// FORWARDED flattened-SRT words (in a variant: device-address loads in the shader).
    pub page_table_reads: bool,
    pub forwarded_words: Vec<u32>,
}

/// Counters (cumulative over the session).
#[derive(Clone, Copy, Debug, Default)]
pub struct LiveStats {
    /// Live keys classified (translations attempted).
    pub programs: u64,
    pub translated: u64,
    pub call_programs: u64,
    pub failed: u64,
    pub translate_ns: u64,
    /// Modules emitted / emission failures / emitted ids that differ from the key formula.
    pub emitted: u64,
    pub emit_failed: u64,
    pub id_formula_mismatch: u64,
    pub emit_ns: u64,
    /// Emissions done by a serial (post-pass) walk rather than a worker.
    pub serial_emits: u64,
    /// Known programs under a specialization FindModule had no module for, answered by a
    /// stored module with the key formula's id (no emission).
    pub store_probes: u64,
    /// Background mode: translations / emissions handed to the pool, finished by it, and
    /// lookups answered "not ready yet".
    pub queued: u64,
    pub finished: u64,
    pub not_ready: u64,
    /// Longest single translation / emission.
    pub translate_max_ns: u64,
    pub emit_max_ns: u64,
    /// Background mode: jobs run on the resolving thread under the inline budget, their time,
    /// and not-ready lookups the empty budget left to the pool.
    pub inline_runs: u64,
    pub inline_ns: u64,
    pub inline_refused: u64,
}

impl Counters {
    /// A finished pool job that translated a recipe ([`crate::programs::Programs`]).
    pub(crate) fn recipe_job_done(&self, translate_ns: u64) {
        self.finished.fetch_add(1, Ordering::Relaxed);
        self.translate_max_ns.fetch_max(translate_ns, Ordering::Relaxed);
    }
}

#[derive(Default)]
pub(crate) struct Counters {
    queued: AtomicU64,
    finished: AtomicU64,
    not_ready: AtomicU64,
    translate_max_ns: AtomicU64,
    emit_max_ns: AtomicU64,
    programs: AtomicU64,
    translated: AtomicU64,
    call_programs: AtomicU64,
    failed: AtomicU64,
    translate_ns: AtomicU64,
    emitted: AtomicU64,
    emit_failed: AtomicU64,
    id_formula_mismatch: AtomicU64,
    emit_ns: AtomicU64,
    serial_emits: AtomicU64,
    store_probes: AtomicU64,
    inline_runs: AtomicU64,
    inline_ns: AtomicU64,
    inline_refused: AtomicU64,
}

/// Environment: the burst of the inline budget in ms (`0`: off; background mode only).
pub const INLINE_MS_ENV: &str = "PSVI_RESOLVE_LIVE_INLINE_MS";
/// Environment: the share of wall time that refills the inline budget (0..=1).
pub const INLINE_SHARE_ENV: &str = "PSVI_RESOLVE_LIVE_INLINE_SHARE";
pub const DEFAULT_INLINE_MS: u64 = 2000;
pub const DEFAULT_INLINE_SHARE: f64 = 0.25;

/// Leaky bucket of resolving-thread time for translations that would otherwise answer "not
/// ready" ([`Live::set_inline_budget`]).
struct InlineBudget {
    burst_ns: i64,
    share: f64,
    /// (tokens in ns, last refill).
    state: Mutex<(i64, std::time::Instant)>,
}

impl InlineBudget {
    fn new(burst_ns: u64, share: f64, now: std::time::Instant) -> Self {
        let burst_ns = i64::try_from(burst_ns).unwrap_or(i64::MAX);
        Self {
            burst_ns,
            share: share.clamp(0.0, 1.0),
            state: Mutex::new((burst_ns, now)),
        }
    }

    /// Whether a run may start now (tokens left after the refill up to `now`).
    fn allows(&self, now: std::time::Instant) -> bool {
        let mut g = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let dt = now.saturating_duration_since(g.1).as_nanos() as f64;
        let refill = (dt * self.share).min(self.burst_ns as f64) as i64;
        g.0 = g.0.saturating_add(refill).min(self.burst_ns);
        g.1 = now;
        g.0 > 0
    }

    /// Charges a finished run.
    fn charge(&self, ns: u64) {
        let mut g = self.state.lock().unwrap_or_else(|e| e.into_inner());
        g.0 = g.0.saturating_sub(i64::try_from(ns).unwrap_or(i64::MAX));
    }
}

type EmitKey = (u64, u32, u64, u32, u32);

/// What an emission translates from: a program and its translation input, once known.
pub trait ProgramSource: Send + Sync + 'static {
    fn program(&self) -> Option<(&Program, &LiveInput)>;
}

impl ProgramSource for LiveProgram {
    fn program(&self) -> Option<(&Program, &LiveInput)> {
        match self.kind.get()? {
            LiveKind::Program { program, input, .. } => Some((program, input)),
            _ => None,
        }
    }
}

/// One emission (module id once emitted; `None` inside: it failed).
#[derive(Default)]
struct EmitCell {
    id: OnceLock<Option<u64>>,
    queued: AtomicBool,
}

type Job = Box<dyn FnOnce() + Send + 'static>;

/// The translator threads of background mode.
struct Pool {
    tx: Mutex<mpsc::Sender<Job>>,
    threads: usize,
}

impl Pool {
    fn start(threads: usize) -> Option<Pool> {
        let (tx, rx) = mpsc::channel::<Job>();
        let rx = Arc::new(Mutex::new(rx));
        let mut started = 0;
        for i in 0..threads {
            let rx = Arc::clone(&rx);
            let r = std::thread::Builder::new()
                .name(format!("psvi-translate-{i}"))
                .spawn(move || {
                    loop {
                        let job = match rx.lock() {
                            Ok(g) => g.recv(),
                            Err(e) => e.into_inner().recv(),
                        };
                        let Ok(job) = job else { break };
                        // A panicking translation leaves its cell unset (the stage stays not
                        // ready); the thread keeps serving.
                        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(job));
                    }
                });
            if r.is_ok() {
                started += 1;
            }
        }
        (started > 0).then(|| Pool {
            tx: Mutex::new(tx),
            threads: started,
        })
    }

    fn spawn(&self, job: Job) -> bool {
        let tx = self.tx.lock().unwrap_or_else(|e| e.into_inner());
        tx.send(job).is_ok()
    }
}

/// The live programs and the module table (owned by [`crate::programs::Programs`]).
#[derive(Default)]
pub struct Live {
    programs: RwLock<FxHashMap<(u64, u32), Arc<LiveProgram>>>,
    /// (key hash, flags, specialization hash, window) -> emitted module id.
    emits: RwLock<FxHashMap<EmitKey, Arc<EmitCell>>>,
    modules: Arc<RwLock<FxHashMap<u64, Arc<LiveModule>>>>,
    counters: Arc<Counters>,
    /// Background mode (`None`: translations run on the calling thread).
    pool: Option<Pool>,
    /// Appends the modules emitted here to the shader store (`None`: kept in memory only).
    store_sink: Option<Arc<crate::storewrite::LiveStore>>,
    /// Background mode: resolving-thread time for jobs that are not ready (`None`: off).
    inline: Option<InlineBudget>,
    /// Lowers the plan of every program translated here into the walk cache (`None`: off).
    walk_sink: Option<Arc<crate::walkcache::LiveBuild>>,
    /// Background mode: a classification job also lowers the plan for the Rust walker
    /// ([`Self::set_lower_in_jobs`]).
    lower_in_jobs: AtomicBool,
}

fn read<T>(l: &RwLock<T>) -> std::sync::RwLockReadGuard<'_, T> {
    l.read().unwrap_or_else(|e| e.into_inner())
}
fn write<T>(l: &RwLock<T>) -> std::sync::RwLockWriteGuard<'_, T> {
    l.write().unwrap_or_else(|e| e.into_inner())
}

impl Live {
    /// Background mode: translations and emissions run on `threads` translator threads, and
    /// lookups answer "not ready" until they are done (0: off, on the calling thread).
    /// The inline budget starts from [`INLINE_MS_ENV`] / [`INLINE_SHARE_ENV`] (defaults
    /// [`DEFAULT_INLINE_MS`], [`DEFAULT_INLINE_SHARE`]).
    pub fn set_background(&mut self, threads: usize) {
        self.pool = (threads > 0).then(|| Pool::start(threads)).flatten();
        let ms = std::env::var(INLINE_MS_ENV)
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(DEFAULT_INLINE_MS);
        let share = std::env::var(INLINE_SHARE_ENV)
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(DEFAULT_INLINE_SHARE);
        self.set_inline_budget(ms, share);
    }

    /// Background mode: a lookup that is not ready runs the job on the resolving thread while
    /// the bucket (burst `burst_ms`, refilled at `share` of wall time) has time left (`0`: off).
    pub fn set_inline_budget(&mut self, burst_ms: u64, share: f64) {
        self.inline = (burst_ms > 0 && self.pool.is_some()).then(|| {
            InlineBudget::new(burst_ms.saturating_mul(1_000_000), share, std::time::Instant::now())
        });
    }

    /// Runs `f` on the calling thread when the inline budget allows it (`None`: no budget left
    /// or off; counted as refused when on). The time is charged after the run.
    pub(crate) fn try_inline<R>(&self, f: impl FnOnce() -> R) -> Option<R> {
        let b = self.inline.as_ref()?;
        let t = std::time::Instant::now();
        if !b.allows(t) {
            self.counters.inline_refused.fetch_add(1, Ordering::Relaxed);
            return None;
        }
        let r = f();
        let ns = t.elapsed().as_nanos() as u64;
        b.charge(ns);
        self.counters.inline_runs.fetch_add(1, Ordering::Relaxed);
        self.counters.inline_ns.fetch_add(ns, Ordering::Relaxed);
        Some(r)
    }

    /// Appends every module emitted from now on that the reference would store (translate flags
    /// 0, the key formula's id) to the shader store through `sink` (`None`: off, the default).
    pub fn set_store_sink(&mut self, sink: Option<Arc<crate::storewrite::LiveStore>>) {
        self.store_sink = sink;
    }

    /// Offers the plan of every program of the default translation (translate flags 0) translated
    /// from now on to the walk-cache builder `sink`, under its program key hash: the module the
    /// store writer appends carries the same plan, so the next run, which loads the program from
    /// the store, finds its lowered walk in the cache instead of loading the C plan on its first
    /// sight (`None`: off, the default). A key the next run's store lacks is never looked up.
    pub fn set_walk_sink(&mut self, sink: Option<Arc<crate::walkcache::LiveBuild>>) {
        self.walk_sink = sink;
    }

    /// The store writer of [`Self::set_store_sink`].
    pub fn store_sink(&self) -> Option<&Arc<crate::storewrite::LiveStore>> {
        self.store_sink.as_ref()
    }

    /// Translator threads of background mode (0: off).
    pub fn background_threads(&self) -> usize {
        self.pool.as_ref().map_or(0, |p| p.threads)
    }

    /// Whether background mode is on.
    pub fn background(&self) -> bool {
        self.pool.is_some()
    }

    /// Runs `job` on the translator pool (background mode); `false`: no pool, or it stopped.
    pub(crate) fn spawn(&self, job: Job) -> bool {
        match &self.pool {
            Some(p) => {
                let ok = p.spawn(job);
                if ok {
                    self.counters.queued.fetch_add(1, Ordering::Relaxed);
                }
                ok
            }
            None => false,
        }
    }

    /// Background mode: the classification jobs lower each translated plan for the Rust walker
    /// right away (a lowering takes ~6 ms, up to ~150 ms; it is not done on the resolving
    /// thread, [`Self::fast_ready`]). For walkers that use the lowered programs.
    pub fn set_lower_in_jobs(&self, on: bool) {
        self.lower_in_jobs.store(on, Ordering::Relaxed);
    }

    /// The lowered walk program of a translated live program: background mode never lowers on
    /// the calling thread; a lowering not done yet is handed to the pool (once) and answered
    /// [`Ready::Pending`]. Without the pool, as [`LiveProgram::fast`].
    pub fn fast_ready<'a>(
        &self,
        lp: &'a Arc<LiveProgram>,
    ) -> Ready<Option<&'a Arc<psvi_walk::fast::Fast>>> {
        if let Some(f) = lp.fast.get() {
            return Ready::Done(f.as_ref());
        }
        if lp.plan().is_none() || self.pool.is_none() {
            return Ready::Done(lp.fast());
        }
        if !lp.lower_queued.swap(true, Ordering::AcqRel) {
            let job_lp = Arc::clone(lp);
            if !self.spawn(Box::new(move || {
                job_lp.fast();
            })) {
                return Ready::Done(lp.fast());
            }
        }
        self.note_not_ready();
        Ready::Pending
    }

    pub(crate) fn note_not_ready(&self) {
        self.counters.not_ready.fetch_add(1, Ordering::Relaxed);
    }

    pub(crate) fn counters_handle(&self) -> Arc<Counters> {
        Arc::clone(&self.counters)
    }

    /// Marks `key` as a program with GPU-selected calls without translating it (a call program
    /// an earlier run emitted, from the side file beside the store): the first stage with this
    /// key goes to the call linker at once instead of waiting for its classification on the
    /// translator pool. A key already known is left as it is; `false` then. A key that is not
    /// a call program after all fails its link (no program), as an unknown key would.
    pub fn preclassify_call(&self, key: &ProgramKey) -> bool {
        let lp = Arc::new(LiveProgram {
            key: key.clone(),
            kind: OnceLock::new(),
            fast: OnceLock::new(),
            queued: AtomicBool::new(true),
            lower_queued: AtomicBool::new(false),
        });
        let _ = lp.kind.set(LiveKind::Call);
        let mut g = write(&self.programs);
        match g.entry((key.packed_hash(), 0)) {
            std::collections::hash_map::Entry::Occupied(_) => false,
            std::collections::hash_map::Entry::Vacant(v) => {
                v.insert(lp);
                true
            }
        }
    }

    /// The live program of this key, classified and translated on first use (by the calling
    /// thread, concurrent callers of the same key wait for it; background mode: by the
    /// translator pool, the program is pending until then). `input` builds the translation
    /// input (`Err`: why there is none); it reads guest memory, so it runs on the caller.
    pub fn program(
        &self,
        key_hash: u64,
        flags: u32,
        key: impl FnOnce() -> ProgramKey,
        input: impl FnOnce() -> Result<LiveInput, String>,
        profile: HostProfile,
    ) -> Arc<LiveProgram> {
        let lp = {
            let g = read(&self.programs);
            g.get(&(key_hash, flags)).cloned()
        };
        let lp = lp.unwrap_or_else(|| {
            write(&self.programs)
                .entry((key_hash, flags))
                .or_insert_with(|| {
                    Arc::new(LiveProgram {
                        key: key(),
                        kind: OnceLock::new(),
                        fast: OnceLock::new(),
                        queued: AtomicBool::new(false),
                        lower_queued: AtomicBool::new(false),
                    })
                })
                .clone()
        });
        if lp.kind.get().is_some() {
            return lp;
        }
        if self.pool.is_some() {
            // Not ready: classified here while the inline budget allows (the pool job, if
            // queued already, then finds it done).
            let mut input = Some(input);
            if let Some(()) = self.try_inline(|| {
                if let Some(i) = input.take() {
                    let mut classified = false;
                    let kind = lp.kind.get_or_init(|| {
                        classified = true;
                        classify_counted(&self.counters, &lp.key, i, profile)
                    });
                    if classified && flags == 0 {
                        offer_walk(self.walk_sink.as_deref(), key_hash, kind);
                    }
                }
            }) && lp.kind.get().is_some()
            {
                return lp;
            }
            let Some(input) = input else {
                return lp;
            };
            if !lp.queued.swap(true, Ordering::AcqRel) {
                let inp = input();
                let (job_lp, c) = (Arc::clone(&lp), Arc::clone(&self.counters));
                let walk = self.walk_sink.clone().filter(|_| flags == 0);
                let lower = self.lower_in_jobs.load(Ordering::Relaxed);
                let queued = self.spawn(Box::new(move || {
                    let kind = job_lp
                        .kind
                        .get_or_init(|| classify_counted(&c, &job_lp.key, || inp, profile));
                    offer_walk(walk.as_deref(), key_hash, kind);
                    // Lowered here, not by the first walk on a resolving thread.
                    if lower && !job_lp.lower_queued.swap(true, Ordering::AcqRel) {
                        job_lp.fast();
                    }
                    c.finished.fetch_add(1, Ordering::Relaxed);
                }));
                if !queued {
                    lp.kind
                        .get_or_init(|| LiveKind::Failed("translator pool stopped".into()));
                    return lp;
                }
            }
            if lp.kind.get().is_none() {
                self.note_not_ready();
            }
            return lp;
        }
        let mut classified = false;
        let kind = lp.kind.get_or_init(|| {
            classified = true;
            classify_counted(&self.counters, &lp.key, input, profile)
        });
        if classified && flags == 0 {
            offer_walk(self.walk_sink.as_deref(), key_hash, kind);
        }
        lp
    }

    /// The module id of a translated live program under this walk's specialization and push
    /// window, emitting the module on first use (by the calling thread; background mode: by the
    /// translator pool, `None` until then). `None`: not translated, or the emission failed.
    #[allow(clippy::too_many_arguments)]
    pub fn module(
        &self,
        key_hash: u64,
        lp: &Arc<LiveProgram>,
        specialization: &[u8],
        specialization_hash: u64,
        window: (u32, u32),
        profile: HostProfile,
        serial: bool,
    ) -> Option<u64> {
        if lp.is_pending() {
            self.note_not_ready();
            return None;
        }
        self.module_of(
            key_hash,
            &lp.key,
            lp,
            specialization,
            specialization_hash,
            window,
            profile,
            serial,
        )
    }

    /// [`Self::module`] for any translated program (e.g. a stored program translated from its
    /// recipe, under a specialization the store has no module for).
    #[allow(clippy::too_many_arguments)]
    pub fn module_of<S: ProgramSource>(
        &self,
        key_hash: u64,
        key: &ProgramKey,
        src: &Arc<S>,
        specialization: &[u8],
        specialization_hash: u64,
        window: (u32, u32),
        profile: HostProfile,
        serial: bool,
    ) -> Option<u64> {
        let (program, input) = src.program()?;
        let ek = (
            key_hash,
            input.flags,
            specialization_hash,
            window.0,
            window.1,
        );
        let cell = {
            let g = read(&self.emits);
            g.get(&ek).cloned()
        };
        let cell = cell.unwrap_or_else(|| write(&self.emits).entry(ek).or_default().clone());
        if let Some(id) = cell.id.get() {
            return *id;
        }
        if self.pool.is_some() {
            if !cell.queued.swap(true, Ordering::AcqRel) {
                let (job_cell, job_src) = (Arc::clone(&cell), Arc::clone(src));
                let (c, modules) = (Arc::clone(&self.counters), Arc::clone(&self.modules));
                let sink = self.store_sink.clone();
                let (key, spec) = (key.clone(), specialization.to_vec());
                let queued = self.spawn(Box::new(move || {
                    job_cell.id.get_or_init(|| {
                        let (program, input) = job_src.program()?;
                        emit_counted(
                            &c,
                            &modules,
                            sink.as_deref(),
                            &key,
                            program,
                            input,
                            &spec,
                            window,
                            profile,
                            serial,
                        )
                    });
                    c.finished.fetch_add(1, Ordering::Relaxed);
                }));
                if !queued {
                    return *cell.id.get_or_init(|| None);
                }
            }
            if let Some(id) = cell.id.get() {
                return *id;
            }
            // Not ready (queued behind other jobs): emitted here while the inline budget allows
            // (the pool job then finds it done; one being emitted on a pool thread is waited for).
            if let Some(id) = self.try_inline(|| {
                *cell.id.get_or_init(|| {
                    emit_counted(
                        &self.counters,
                        &self.modules,
                        self.store_sink.as_deref(),
                        key,
                        program,
                        input,
                        specialization,
                        window,
                        profile,
                        serial,
                    )
                })
            }) {
                return id;
            }
            self.note_not_ready();
            return None;
        }
        *cell.id.get_or_init(|| {
            emit_counted(
                &self.counters,
                &self.modules,
                self.store_sink.as_deref(),
                key,
                program,
                input,
                specialization,
                window,
                profile,
                serial,
            )
        })
    }

    pub(crate) fn note_store_probe(&self) {
        self.counters.store_probes.fetch_add(1, Ordering::Relaxed);
    }

    /// A module emitted live, by id.
    pub fn module_by_id(&self, id: u64) -> Option<Arc<LiveModule>> {
        read(&self.modules).get(&id).cloned()
    }

    /// Facts of a module emitted live.
    pub fn facts(&self, id: u64) -> Option<ModuleFacts> {
        read(&self.modules).get(&id).map(|m| m.facts)
    }

    /// Ids of every module emitted live so far (sorted).
    pub fn module_ids(&self) -> Vec<u64> {
        let mut v: Vec<u64> = read(&self.modules).keys().copied().collect();
        v.sort_unstable();
        v
    }

    /// Failed live keys with the reason (diagnostics; sorted by key hash).
    pub fn failures(&self) -> Vec<(u64, String)> {
        let mut v: Vec<(u64, String)> = read(&self.programs)
            .iter()
            .filter_map(|(&(h, _), lp)| match lp.kind.get() {
                Some(LiveKind::Failed(e)) => Some((h, e.clone())),
                _ => None,
            })
            .collect();
        v.sort();
        v
    }

    /// Every live key with what it turned out to be ("program", "call", "failed", "pending";
    /// sorted by key hash).
    pub fn keys(&self) -> Vec<(u64, u32, &'static str)> {
        let mut v: Vec<(u64, u32, &'static str)> = read(&self.programs)
            .iter()
            .map(|(&(h, f), lp)| {
                let k = match lp.kind.get() {
                    Some(LiveKind::Program { .. }) => "program",
                    Some(LiveKind::Call) => "call",
                    Some(LiveKind::Failed(_)) => "failed",
                    None => "pending",
                };
                (h, f, k)
            })
            .collect();
        v.sort();
        v
    }

    pub fn stats(&self) -> LiveStats {
        let c = &self.counters;
        let l = |a: &AtomicU64| a.load(Ordering::Relaxed);
        LiveStats {
            programs: l(&c.programs),
            translated: l(&c.translated),
            call_programs: l(&c.call_programs),
            failed: l(&c.failed),
            translate_ns: l(&c.translate_ns),
            emitted: l(&c.emitted),
            emit_failed: l(&c.emit_failed),
            id_formula_mismatch: l(&c.id_formula_mismatch),
            emit_ns: l(&c.emit_ns),
            serial_emits: l(&c.serial_emits),
            store_probes: l(&c.store_probes),
            queued: l(&c.queued),
            finished: l(&c.finished),
            not_ready: l(&c.not_ready),
            translate_max_ns: l(&c.translate_max_ns),
            emit_max_ns: l(&c.emit_max_ns),
            inline_runs: l(&c.inline_runs),
            inline_ns: l(&c.inline_ns),
            inline_refused: l(&c.inline_refused),
        }
    }
}

/// Offers a translated program's plan to the walk-cache builder.
fn offer_walk(sink: Option<&crate::walkcache::LiveBuild>, key_hash: u64, kind: &LiveKind) {
    if let (Some(s), LiveKind::Program { plan, .. }) = (sink, kind) {
        s.offer(key_hash, plan);
    }
}

/// [`classify`] with the session counters.
fn classify_counted(
    c: &Counters,
    key: &ProgramKey,
    input: impl FnOnce() -> Result<LiveInput, String>,
    profile: HostProfile,
) -> LiveKind {
    c.programs.fetch_add(1, Ordering::Relaxed);
    let t = std::time::Instant::now();
    let kind = classify(key, input, profile);
    let ns = t.elapsed().as_nanos() as u64;
    c.translate_ns.fetch_add(ns, Ordering::Relaxed);
    c.translate_max_ns.fetch_max(ns, Ordering::Relaxed);
    match &kind {
        LiveKind::Program { .. } => &c.translated,
        LiveKind::Call => &c.call_programs,
        LiveKind::Failed(_) => &c.failed,
    }
    .fetch_add(1, Ordering::Relaxed);
    kind
}

/// [`emit`] with the session counters; the module goes into the module table (and, when the
/// reference would store it, to the store writer).
#[allow(clippy::too_many_arguments)]
fn emit_counted(
    c: &Counters,
    modules: &RwLock<FxHashMap<u64, Arc<LiveModule>>>,
    sink: Option<&crate::storewrite::LiveStore>,
    key: &ProgramKey,
    program: &Program,
    input: &LiveInput,
    specialization: &[u8],
    window: (u32, u32),
    profile: HostProfile,
    serial: bool,
) -> Option<u64> {
    if serial {
        c.serial_emits.fetch_add(1, Ordering::Relaxed);
    }
    let t = std::time::Instant::now();
    let r = emit(key, program, input, specialization, window, profile);
    let ns = t.elapsed().as_nanos() as u64;
    c.emit_ns.fetch_add(ns, Ordering::Relaxed);
    c.emit_max_ns.fetch_max(ns, Ordering::Relaxed);
    match r {
        Some((m, formula_ok)) => {
            c.emitted.fetch_add(1, Ordering::Relaxed);
            if !formula_ok {
                c.id_formula_mismatch.fetch_add(1, Ordering::Relaxed);
            }
            let (id, storable) = (m.id, formula_ok && m.input.flags == 0);
            let m = Arc::clone(write(modules).entry(id).or_insert_with(|| Arc::new(m)));
            if storable
                && let Some(sink) = sink
                && let Ok(plan) = program.plan()
            {
                sink.offer(m, plan);
            }
            Some(id)
        }
        None => {
            c.emit_failed.fetch_add(1, Ordering::Relaxed);
            None
        }
    }
}

fn classify(
    key: &ProgramKey,
    input: impl FnOnce() -> Result<LiveInput, String>,
    profile: HostProfile,
) -> LiveKind {
    let input = match input() {
        Ok(i) => i,
        Err(e) => return LiveKind::Failed(e),
    };
    let ti = input.translate_input(key);
    // A program with GPU-selected calls is linked per dispatch (serial linker); anything else
    // (Unsupported: no supported call) is translated as one program.
    if input.flags == 0 && psvi_shader::CallProgram::new(&ti, profile).is_ok() {
        return LiveKind::Call;
    }
    let program = match psvi_shader::translate_flags(&ti, input.flags, profile) {
        Ok(p) => p,
        Err(e) => return LiveKind::Failed(format!("translate: {e}")),
    };
    match program.plan() {
        Ok(plan) => LiveKind::Program {
            program,
            plan: Arc::new(plan),
            input,
        },
        Err(e) => LiveKind::Failed(format!("plan: {e}")),
    }
}

/// Emits one module; (module, its id equals the key formula).
fn emit(
    key: &ProgramKey,
    program: &Program,
    input: &LiveInput,
    specialization: &[u8],
    window: (u32, u32),
    profile: HostProfile,
) -> Option<(LiveModule, bool)> {
    let pw = PushWindow {
        begin: window.0,
        end: window.1,
    };
    let m = program.emit(specialization, pw, profile).ok()?;
    let info = m.info().ok()?;
    let facts = crate::programs::module_facts(&m)?;
    let forwarded_words = program
        .plan()
        .map(|p| p.forwarded_words())
        .unwrap_or_default();
    let formula = key
        .module_id(info.push_data_start_dword, specialization)
        .ok();
    let formula = if input.flags == 0 {
        formula
    } else {
        formula.and_then(|id| psvi_shader::module_id_variant(id, input.flags).ok())
    };
    Some((
        LiveModule {
            id: info.module_id,
            key: key.clone(),
            module: m,
            facts,
            input: input.clone(),
            specialization: specialization.to_vec(),
            window,
            page_table_reads: input.flags != 0 && facts.device_address,
            forwarded_words,
        },
        formula == Some(info.module_id),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, Instant};

    /// The bucket starts full, a charged run over the burst empties it, and a quarter of the
    /// wall time since refills it (never past the burst).
    #[test]
    fn inline_budget_bursts_then_refills_at_its_share() {
        let t0 = Instant::now();
        let b = InlineBudget::new(2_000_000_000, 0.25, t0);
        assert!(b.allows(t0));
        b.charge(2_500_000_000);
        assert!(!b.allows(t0), "0.5 s over the burst");
        // 1 s later: +0.25 s, still 0.25 s short.
        assert!(!b.allows(t0 + Duration::from_secs(1)));
        // 2 s more: +0.5 s, 0.25 s left.
        assert!(b.allows(t0 + Duration::from_secs(3)));
        // A long idle refills to the burst only.
        let late = t0 + Duration::from_secs(1000);
        assert!(b.allows(late));
        b.charge(2_000_000_001);
        assert!(!b.allows(late));
    }

    /// Off without a pool (the calling thread translates anyway) and with a zero burst.
    #[test]
    fn inline_budget_only_in_background_mode() {
        let mut live = Live::default();
        live.set_inline_budget(2000, 0.25);
        assert!(live.try_inline(|| 1).is_none(), "no pool: off");
        live.set_background(1);
        live.set_inline_budget(2000, 0.25);
        assert_eq!(live.try_inline(|| 7), Some(7));
        assert_eq!(live.stats().inline_runs, 1);
        live.set_inline_budget(0, 0.25);
        assert!(live.try_inline(|| 1).is_none());
    }

    /// A key marked as a call program (side file) is answered as one at once: no translation
    /// input is built and nothing is queued; a known key is left as it is.
    #[test]
    fn preclassified_call_needs_no_translation() {
        let live = Live::default();
        let key = ProgramKey {
            stage: 5,
            user_data_count: 16,
            hash: 0xabcd,
            static_state: vec![1, 2],
        };
        assert!(live.preclassify_call(&key));
        assert!(!live.preclassify_call(&key));
        let lp = live.program(
            key.packed_hash(),
            0,
            || unreachable!("the key is known"),
            || unreachable!("no translation input for a marked call program"),
            HostProfile::default(),
        );
        assert!(lp.is_call() && !lp.is_pending());
        assert_eq!(live.stats().programs, 0);
    }
}
