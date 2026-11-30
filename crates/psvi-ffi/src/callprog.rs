//! Call programs on the live path (feature `call-link-emit`, translator library ABI >= 1.5).
//!
//! The reference links a program with GPU-selected calls per dispatch, compiles it and never
//! stores the module; resolve links it too (`StageBinding::call_link`) and derives the module id
//! from the linked function code. At the first op with an unknown call-program module the live
//! renderer takes the stage's inputs (legacy per-op resolve: description, program key, walk),
//! links it again over the same memory (the function code) and hands the emission to a worker
//! thread: `psvi_shader::call_link_emit` reads no guest memory, so the translation runs off the
//! frame path like a pipeline compile. Until the module is emitted, ops using it are refused
//! (their writes tainted, like a pipeline not compiled yet); then the module's binding facts go
//! to the renderer and its SPIR-V to the store compiler's translator hook (by module id), whose
//! pipeline compiles asynchronously as any other. The emitted module id must equal resolve's
//! (checked twice: from the link's code before the job, from the module after it).
//! Modules are emitted with the store's host profile.
//!
//! `spirv-val` (when the renderer sets [`CallPrograms::dump`]) runs on the same workers: for call
//! programs after their emission, and for modules resolve translated live
//! ([`CallPrograms::serve_live`]). A check of a large module takes seconds; on the frame path a
//! few of them in one frame stopped the renderer long enough for the title's GPU watchdog to end
//! it.
//!
//! Across runs (`psvi_compile::callpersist`): every call program emitted here is appended to a
//! side file beside the store (keyed by the store's stamp) by a writer thread. At the next start
//! [`CallPrograms::load`] reads it: each module's binding facts are known at once (the renderer
//! bounds a refused op's page-table writes with them), its program key is marked as a call
//! program for resolve (no classification on the translator pool), and its check (the module id
//! formula over the stored function code, then `spirv-val` when [`CallPrograms::dump`] is set)
//! is queued on the emission workers behind every live request (prewarm). Once checked, the
//! module is `Ready` exactly like one emitted in this run; an op that sees it still queued moves
//! its check to the front.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::mpsc;
use std::sync::{Arc, Condvar, Mutex};
use std::time::Instant;

use psvi_compile::service::SafeLaneReason;
use psvi_compile::translate::{ModuleTranslator, TranslateRequest, TranslatedModule};
use psvi_pipeline::bind_facts::BindFacts;

/// SPIR-V and pipeline facts of one emitted module.
pub type LiveSpirv = (Arc<Vec<u32>>, psvi_pipeline::layout::ModuleFacts);

/// The store compiler's translator hook: the SPIR-V emitted live, by module id; any other id is
/// refused (the store compiler never translates title shaders on its own).
#[derive(Clone, Default)]
pub struct CallTranslator {
    pub modules: Arc<Mutex<HashMap<u64, LiveSpirv>>>,
}

impl ModuleTranslator for CallTranslator {
    fn translate_emit(&self, req: &TranslateRequest) -> Result<TranslatedModule, SafeLaneReason> {
        let g = self
            .modules
            .lock()
            .map_err(|_| SafeLaneReason::Translator("call modules poisoned".into()))?;
        let (spirv, facts) = g.get(&req.module_id).ok_or_else(|| {
            SafeLaneReason::MissingModule(format!("{:016x} (not emitted live)", req.module_id))
        })?;
        Ok(TranslatedModule {
            spirv: spirv.as_ref().clone(),
            facts: facts.clone(),
        })
    }
}

/// Owned inputs of one emission (everything `call_link_emit` takes).
pub struct EmitJob {
    pub id: u64,
    pub stage: u32,
    pub code: Vec<u32>,
    pub input_info: Vec<u8>,
    pub user_data: Vec<u32>,
    pub wave_size: u32,
    pub code_hash: u64,
    pub static_state: Vec<u32>,
    pub function_code: Vec<u32>,
    pub specialization: Vec<u8>,
    pub window: (u32, u32),
    pub profile: psvi_shader::HostProfile,
    pub key: psvi_shader::ProgramKey,
}

/// The emission of one call program ([`emit`]; tests put a stand-in here).
pub type Emitter = fn(&EmitJob) -> Result<(BindFacts, LiveSpirv), String>;

/// Work for the emission workers.
enum Job {
    /// Emit a call program, then check it (`spirv-val` into the directory, when set).
    Emit(Box<EmitJob>, Option<std::path::PathBuf>, Emitter),
    /// Check a module resolve translated live (already emitted) in the directory.
    Validate(Box<Emitted>, std::path::PathBuf),
    /// Check a call program an earlier run emitted (side file): the id formula over its
    /// function code, then `spirv-val` (when set).
    Prewarm(Box<psvi_compile::callpersist::CallRecord>, Option<std::path::PathBuf>),
}

/// Where a finished job came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Origin {
    /// A call program emitted in this run.
    Emitted,
    /// A module resolve translated live, checked.
    Live,
    /// A call program from the side file, checked.
    Prewarm,
}

impl Job {
    fn id(&self) -> u64 {
        match self {
            Job::Emit(j, _, _) => j.id,
            Job::Validate(e, _) => e.id,
            Job::Prewarm(r, _) => r.id(),
        }
    }

    fn run(self) -> Emitted {
        match self {
            Job::Prewarm(r, dump) => {
                let t = Instant::now();
                let r = *r;
                let id = r.id();
                let result = check_record(&r).and_then(|()| match &dump {
                    Some(dir) => validate_spirv(dir, id, &r.spirv),
                    None => Ok(()),
                });
                let psvi_compile::callpersist::CallRecord {
                    request,
                    function_code,
                    facts,
                    bind,
                    spirv,
                } = r;
                Emitted {
                    id,
                    result: result.map(|()| (bind, (Arc::new(spirv), facts))),
                    ns: t.elapsed().as_nanos() as u64,
                    request: Arc::new(request),
                    function_code: Some(function_code),
                    origin: Origin::Prewarm,
                }
            }
            Job::Emit(job, dump, emit) => {
                let t = Instant::now();
                let request = Arc::new(TranslateRequest {
                    module_id: job.id,
                    key: job.key.clone(),
                    code: job.code.clone(),
                    back_code: Vec::new(),
                    input_info: job.input_info.clone(),
                    user_data: job.user_data.clone(),
                    user_data_base: 0,
                    wave_size: job.wave_size,
                    specialization: job.specialization.clone(),
                    window: job.window,
                });
                let result = emit(&job).and_then(|(facts, spirv)| match &dump {
                    Some(dir) => validate_spirv(dir, job.id, &spirv.0).map(|()| (facts, spirv)),
                    None => Ok((facts, spirv)),
                });
                Emitted {
                    id: job.id,
                    result,
                    ns: t.elapsed().as_nanos() as u64,
                    request,
                    function_code: Some(job.function_code),
                    origin: Origin::Emitted,
                }
            }
            Job::Validate(e, dir) => {
                let Emitted { id, result, request, .. } = *e;
                let t = Instant::now();
                let result = result.and_then(|(facts, spirv)| {
                    validate_spirv(&dir, id, &spirv.0).map(|()| (facts, spirv))
                });
                Emitted {
                    id,
                    result,
                    ns: t.elapsed().as_nanos() as u64,
                    request,
                    function_code: None,
                    origin: Origin::Live,
                }
            }
        }
    }
}

/// The module id formula over a stored call program's key, push start, specialization and
/// function code must give the record's id (a record is never trusted by its own word).
#[cfg(feature = "call-link-emit")]
fn check_record(r: &psvi_compile::callpersist::CallRecord) -> Result<(), String> {
    if !r.consistent() {
        return Err("stored call program inconsistent".into());
    }
    let q = &r.request;
    let id = q
        .key
        .module_id_with_code(q.window.0, &q.specialization, &r.function_code)
        .map_err(|e| format!("module id: {e}"))?;
    if id != q.module_id {
        return Err(format!(
            "stored call program: formula gives {id:016x}, record {:016x}",
            q.module_id
        ));
    }
    Ok(())
}

#[cfg(not(feature = "call-link-emit"))]
fn check_record(_r: &psvi_compile::callpersist::CallRecord) -> Result<(), String> {
    Err("call programs need feature call-link-emit".into())
}

/// The workers' queue: live requests first, prewarm checks behind them.
#[derive(Default)]
struct Queue {
    high: VecDeque<Job>,
    low: VecDeque<Job>,
    closed: bool,
}

type SharedQueue = Arc<(Mutex<Queue>, Condvar)>;

fn next_job(q: &SharedQueue) -> Option<Job> {
    let (m, cv) = &**q;
    let mut g = m.lock().ok()?;
    loop {
        if let Some(j) = g.high.pop_front().or_else(|| g.low.pop_front()) {
            return Some(j);
        }
        if g.closed {
            return None;
        }
        g = cv.wait(g).ok()?;
    }
}

/// A finished emission.
pub struct Emitted {
    pub id: u64,
    pub result: Result<(BindFacts, LiveSpirv), String>,
    pub ns: u64,
    pub request: Arc<TranslateRequest>,
    /// The linked function code of a call program (what the side file keeps).
    pub function_code: Option<Vec<u32>>,
    pub origin: Origin,
}

/// What the renderer knows about a call-program module.
#[derive(Clone, Debug)]
pub enum CallState {
    Pending,
    Ready,
    Failed(String),
}

/// Counters.
#[derive(Clone, Debug, Default, serde::Serialize)]
pub struct CallStats {
    pub first_sights: u64,
    pub jobs: u64,
    pub emitted: u64,
    pub failed: u64,
    pub emit_ns: u64,
    pub prepare_ns: u64,
    /// Ops refused because their module was still being emitted / could not be emitted.
    pub ops_pending: u64,
    pub ops_failed: u64,
    pub ops_ready: u64,
    /// Side file: call programs read at start, rejected there (inconsistent records), checked
    /// by the prewarm and ready, prewarm checks failed, emitted in this run.
    pub loaded: u64,
    pub load_rejected: u64,
    pub prewarmed: u64,
    pub prewarm_failed: u64,
    pub emitted_live: u64,
    /// Emissions requested when the segment is resolved, before any refusal or deferral
    /// decision ([`CallPrograms::unseen`] / [`CallPrograms::request_early`]), and the part of
    /// them whose op was already flagged to be refused or deferred (GPU-dependent walk, safe
    /// lane, refused up front): before, such modules were never emitted (emission started
    /// only when an op reached lowering), so their ops' page-table writes stayed unbounded.
    pub requested_early: u64,
    pub requested_for_refused: u64,
    /// Early requests whose preparation failed (left to the op's own lowering).
    pub early_failed: u64,
    pub examples: Vec<String>,
}

/// Emission workers, module states and the shared tables the store compiler and the renderer
/// read.
pub struct CallPrograms {
    queue: SharedQueue,
    /// Prewarm checks still in the low queue (an op that needs one moves it forward).
    low_ids: HashSet<u64>,
    /// Binding facts of loaded modules, handed to the renderer by the next [`Self::poll`].
    early_facts: Vec<(u64, BindFacts)>,
    /// The side file's writer (`None`: persistence off).
    writer: Option<psvi_compile::callpersist::Writer>,
    rx: mpsc::Receiver<Emitted>,
    workers: Vec<std::thread::JoinHandle<()>>,
    pub state: HashMap<u64, CallState>,
    pub translator: CallTranslator,
    /// Module id -> the request the pipeline source attaches to compute requests.
    pub requests: Arc<Mutex<HashMap<u64, Arc<TranslateRequest>>>>,
    pub stats: CallStats,
    /// Emitted modules are written here as `<id>.spv` and must pass `spirv-val` before any
    /// op may use them (GPU rule: a module kind that never ran is checked first).
    pub dump: Option<std::path::PathBuf>,
    /// Modules whose early request could not be prepared (no retry from the segment scan; the
    /// op's own lowering still tries, and its failure is the one that refuses ops).
    early_failed: HashSet<u64>,
    emitter: Emitter,
}

/// `spirv-val --target-env vulkan1.3` over `words` (written to `dir/<id>.spv`): Err with its
/// message when it fails or cannot run.
fn validate_spirv(dir: &std::path::Path, id: u64, words: &[u32]) -> Result<(), String> {
    let _ = std::fs::create_dir_all(dir);
    let path = dir.join(format!("{id:016x}.spv"));
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    std::fs::write(&path, bytes).map_err(|e| format!("write {}: {e}", path.display()))?;
    let o = std::process::Command::new("spirv-val")
        .args(["--target-env", "vulkan1.3"])
        .arg(&path)
        .output()
        .map_err(|e| format!("spirv-val did not run: {e}"))?;
    if o.status.success() {
        Ok(())
    } else {
        let msg = String::from_utf8_lossy(&o.stderr);
        Err(format!(
            "spirv-val failed: {}",
            msg.lines().next().unwrap_or("").chars().take(200).collect::<String>()
        ))
    }
}

impl CallPrograms {
    pub fn new(threads: usize, translator: CallTranslator) -> Self {
        let queue: SharedQueue = Arc::default();
        let (done, rx) = mpsc::channel::<Emitted>();
        let workers = (0..threads.max(1))
            .map(|i| {
                let (q, done) = (Arc::clone(&queue), done.clone());
                std::thread::Builder::new()
                    .name(format!("psvi-callemit{i}"))
                    .spawn(move || {
                        while let Some(job) = next_job(&q) {
                            if done.send(job.run()).is_err() {
                                return;
                            }
                        }
                    })
                    .ok()
            })
            .collect::<Option<Vec<_>>>()
            .unwrap_or_default();
        if workers.is_empty() {
            // No worker: every queued job fails at once (as a closed channel did).
            if let Ok(mut g) = queue.0.lock() {
                g.closed = true;
            }
        }
        Self {
            queue,
            low_ids: HashSet::new(),
            early_facts: Vec::new(),
            writer: None,
            rx,
            workers,
            state: HashMap::new(),
            translator,
            requests: Arc::new(Mutex::new(HashMap::new())),
            stats: CallStats::default(),
            dump: None,
            early_failed: HashSet::new(),
            emitter: emit,
        }
    }

    /// The call-program modules (slot, module id) of an op's stages that were never requested,
    /// loaded or seen by an early request, each once.
    pub fn unseen(&self, stages: impl IntoIterator<Item = (u8, u64)>) -> Vec<(u8, u64)> {
        let mut out: Vec<(u8, u64)> = Vec::new();
        for (slot, id) in stages {
            if self.state.contains_key(&id)
                || self.early_failed.contains(&id)
                || out.iter().any(|&(_, o)| o == id)
            {
                continue;
            }
            out.push((slot, id));
        }
        out
    }

    /// An emission requested when the segment is resolved (`for_refused`: the op is already
    /// flagged to be refused or deferred), at the priority of a live request. A preparation
    /// that failed is remembered only here (not `Failed`): the op's own lowering may still
    /// emit the module from its own walk.
    pub fn request_early(&mut self, id: u64, prepared: Result<EmitJob, String>, for_refused: bool) {
        match prepared {
            Ok(job) => {
                self.stats.requested_early += 1;
                if for_refused {
                    self.stats.requested_for_refused += 1;
                }
                self.submit(job);
            }
            Err(e) => {
                self.stats.early_failed += 1;
                if self.stats.examples.len() < 12 {
                    self.stats.examples.push(format!("{id:016x}: early: {e}"));
                }
                self.early_failed.insert(id);
            }
        }
    }

    /// Queues an emission (the module becomes `Pending`).
    pub fn submit(&mut self, job: EmitJob) {
        self.stats.jobs += 1;
        let id = job.id;
        let dump = self.dump.clone();
        self.queue(id, Job::Emit(Box::new(job), dump, self.emitter));
    }

    fn queue(&mut self, id: u64, job: Job) {
        self.push(id, job, false);
    }

    fn push(&mut self, id: u64, job: Job, low: bool) {
        self.state.insert(id, CallState::Pending);
        let (m, cv) = &*self.queue;
        let ok = match m.lock() {
            Ok(mut g) if !g.closed => {
                if low {
                    g.low.push_back(job);
                } else {
                    g.high.push_back(job);
                }
                true
            }
            _ => false,
        };
        if ok {
            if low {
                self.low_ids.insert(id);
            }
            cv.notify_one();
        } else {
            self.state
                .insert(id, CallState::Failed("emission workers gone".into()));
        }
    }

    /// An op needs this module now: its prewarm check (if still queued) moves to the front.
    pub fn promote(&mut self, id: u64) {
        if !self.low_ids.remove(&id) {
            return;
        }
        if let Ok(mut g) = self.queue.0.lock()
            && let Some(i) = g.low.iter().position(|j| j.id() == id)
            && let Some(j) = g.low.remove(i)
        {
            g.high.push_front(j);
        }
    }

    /// Starts the side file at `path` (persistence on): reads it, hands every consistent call
    /// program to the prewarm (low priority) and its binding facts to the next [`Self::poll`],
    /// and starts the writer that appends what this run emits. Returns the program keys of the
    /// loaded modules (for resolve: `Programs::preclassify_call`) and a warning (an ignored
    /// file, a cut tail, a file that cannot be written).
    pub fn load(
        &mut self,
        path: &std::path::Path,
        stamp: u64,
    ) -> (Vec<psvi_shader::ProgramKey>, Option<String>) {
        use psvi_compile::callpersist as cp;
        let loaded = cp::read(path, stamp);
        let mut warning = loaded.warning.clone();
        match cp::Writer::start(path, stamp, &loaded) {
            Ok(w) => self.writer = Some(w),
            Err(e) => {
                warning = Some(format!(
                    "{}call-program file {} not writable: {e}",
                    warning.map(|w| format!("{w}; ")).unwrap_or_default(),
                    path.display()
                ));
            }
        }
        self.stats.load_rejected += loaded.rejected;
        let mut keys = Vec::new();
        for r in loaded.entries {
            let id = r.id();
            if self.state.contains_key(&id) {
                continue;
            }
            self.stats.loaded += 1;
            keys.push(r.request.key.clone());
            self.early_facts.push((id, r.bind.clone()));
            let dump = self.dump.clone();
            self.push(id, Job::Prewarm(Box::new(r), dump), true);
        }
        (keys, warning)
    }

    /// Records appended to the side file so far.
    pub fn persisted(&self) -> u64 {
        self.writer.as_ref().map_or(0, |w| {
            w.stats.written.load(std::sync::atomic::Ordering::Relaxed)
        })
    }

    /// Finished emissions: (module id, binding facts) of the new ready modules.
    pub fn poll(&mut self) -> Vec<(u64, BindFacts)> {
        let mut out = std::mem::take(&mut self.early_facts);
        while let Ok(e) = self.rx.try_recv() {
            self.stats.emit_ns += e.ns;
            if e.origin == Origin::Prewarm {
                self.low_ids.remove(&e.id);
            }
            match e.result {
                Ok((facts, spirv)) => {
                    self.stats.emitted += 1;
                    match e.origin {
                        Origin::Emitted => self.stats.emitted_live += 1,
                        Origin::Prewarm => self.stats.prewarmed += 1,
                        Origin::Live => {}
                    }
                    if e.origin == Origin::Emitted
                        && let (Some(w), Some(code)) = (&self.writer, &e.function_code)
                    {
                        w.offer(psvi_compile::callpersist::CallRecord {
                            request: (*e.request).clone(),
                            function_code: code.clone(),
                            facts: spirv.1.clone(),
                            bind: facts.clone(),
                            spirv: spirv.0.as_ref().clone(),
                        });
                    }
                    if let Ok(mut g) = self.translator.modules.lock() {
                        g.insert(e.id, spirv);
                    }
                    if let Ok(mut g) = self.requests.lock() {
                        g.insert(e.id, e.request);
                    }
                    self.state.insert(e.id, CallState::Ready);
                    out.push((e.id, facts));
                }
                Err(why) if e.origin == Origin::Prewarm => {
                    // A stored module that fails its check is forgotten: the op's first sight
                    // emits it as in a run without the file.
                    self.stats.prewarm_failed += 1;
                    if self.stats.examples.len() < 12 {
                        self.stats.examples.push(format!("{:016x}: prewarm: {why}", e.id));
                    }
                    self.state.remove(&e.id);
                }
                Err(why) => {
                    self.stats.failed += 1;
                    if self.stats.examples.len() < 12 {
                        self.stats.examples.push(format!("{:016x}: {why}", e.id));
                    }
                    self.state.insert(e.id, CallState::Failed(why));
                }
            }
        }
        out
    }
}

impl CallPrograms {
    /// A module resolve translated live (a program neither stored nor in the recipes:
    /// `Programs::live_module`), served like a call-program module through the same tables:
    /// spirv-val (when `dump` is set), the translator hook, the request, the binding facts.
    /// Ok(Some(facts)) when it became ready now (the caller adds the facts to its extra facts),
    /// Ok(None) when it was ready before, Err after a failure and, with [`Self::dump`] set,
    /// while the module is checked (`spirv-val` on the emission workers; [`LIVE_PENDING`], the
    /// state is [`CallState::Pending`] and the facts come from [`Self::poll`]).
    pub fn serve_live(
        &mut self,
        lm: &psvi_resolve::live::LiveModule,
    ) -> Result<Option<BindFacts>, String> {
        match self.state.get(&lm.id) {
            Some(CallState::Ready) => return Ok(None),
            Some(CallState::Failed(e)) => return Err(e.clone()),
            Some(CallState::Pending) => {
                self.stats.ops_pending += 1;
                return Err(LIVE_PENDING.into());
            }
            None => {}
        }
        let r = (|| {
            let spirv = lm.module.spirv();
            let mi = lm.module.info().map_err(|e| format!("module info: {e}"))?;
            let facts = crate::live::facts_of(lm.id, &lm.module).ok_or("module facts unreadable")?;
            let pfacts = psvi_compile::facts::module_facts(&mi).ok_or("module stage unknown")?;
            let request = Arc::new(TranslateRequest {
                module_id: lm.id,
                key: lm.key.clone(),
                code: lm.input.code.clone(),
                back_code: lm.input.back_code.clone(),
                input_info: lm.input.input_info.clone(),
                user_data: lm.input.user_data.clone(),
                user_data_base: lm.input.user_data_base,
                wave_size: lm.input.wave_size,
                specialization: lm.specialization.clone(),
                window: lm.window,
            });
            Ok::<_, String>((facts, (Arc::new(spirv.to_vec()), pfacts), request))
        })();
        if let (Ok((facts, spirv, request)), Some(dir)) = (&r, &self.dump) {
            let e = Emitted {
                id: lm.id,
                result: Ok((facts.clone(), spirv.clone())),
                ns: 0,
                request: Arc::clone(request),
                function_code: None,
                origin: Origin::Live,
            };
            let dir = dir.clone();
            self.stats.jobs += 1;
            self.stats.ops_pending += 1;
            self.queue(lm.id, Job::Validate(Box::new(e), dir));
            return Err(LIVE_PENDING.into());
        }
        match r {
            Ok((facts, spirv, request)) => {
                self.stats.emitted += 1;
                if let Ok(mut g) = self.translator.modules.lock() {
                    g.insert(lm.id, spirv);
                }
                if let Ok(mut g) = self.requests.lock() {
                    g.insert(lm.id, request);
                }
                self.state.insert(lm.id, CallState::Ready);
                Ok(Some(facts))
            }
            Err(why) => {
                self.stats.failed += 1;
                if self.stats.examples.len() < 12 {
                    self.stats.examples.push(format!("{:016x}: {why}", lm.id));
                }
                self.state.insert(lm.id, CallState::Failed(why.clone()));
                Err(why)
            }
        }
    }
}

/// [`CallPrograms::serve_live`]'s error while a live module is checked.
pub const LIVE_PENDING: &str = "module being checked (spirv-val)";

impl Drop for CallPrograms {
    fn drop(&mut self) {
        if let Ok(mut g) = self.queue.0.lock() {
            g.closed = true;
            // Prewarm checks nobody waits for are dropped; live work still finishes.
            g.low.clear();
        }
        self.queue.1.notify_all();
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
    }
}

#[cfg(feature = "call-link-emit")]
fn emit(job: &EmitJob) -> Result<(BindFacts, LiveSpirv), String> {
    let input = psvi_shader::TranslateInput {
        stage: job.stage,
        code: &job.code,
        back_code: &[],
        input_info: &job.input_info,
        user_data: &job.user_data,
        user_data_count: job.user_data.len() as u32,
        user_data_base: 0,
        wave_size: job.wave_size,
        shader_hash: job.code_hash,
        static_state: &job.static_state,
    };
    let window = psvi_shader::PushWindow {
        begin: job.window.0,
        end: job.window.1,
    };
    let (m, _) = psvi_shader::call_link_emit(
        &input,
        0,
        job.profile,
        &job.function_code,
        &[],
        &job.specialization,
        window,
        false,
    )
    .map_err(|e| format!("call_link_emit: {e}"))?;
    let mi = m.info().map_err(|e| format!("module info: {e}"))?;
    if mi.module_id != job.id {
        return Err(format!(
            "emitted module {:016x} != resolved {:016x}",
            mi.module_id, job.id
        ));
    }
    let facts = crate::live::facts_of(job.id, &m).ok_or("module facts unreadable")?;
    let pfacts = psvi_compile::facts::module_facts(&mi).ok_or("module stage unknown")?;
    Ok((facts, (Arc::new(m.spirv().to_vec()), pfacts)))
}

#[cfg(not(feature = "call-link-emit"))]
fn emit(_job: &EmitJob) -> Result<(BindFacts, LiveSpirv), String> {
    Err("call-program emission needs feature call-link-emit (library ABI >= 1.5)".into())
}

/// The translator's compute input info of a dispatch.
pub fn compute_info(cf: &psvi_resolve::derive::ComputeFields) -> Result<Vec<u8>, String> {
    let fields = psvi_shader::ComputeInputFields {
        threads_num: cf.threads_num,
        lds_size_dwords: cf.lds_size_dwords,
        scratch_size_dwords: cf.scratch_size_dwords,
        host_subgroup_size: cf.host_subgroup_size,
        wave_size: cf.wave_size,
        workgroup_counts: cf.workgroup_counts,
        indirect_args_address: cf.indirect_args_address,
        thread_ids_num: cf.thread_ids_num as i32,
        workgroup_register: cf.workgroup_register as i32,
        float_mode: cf.float_mode as u8,
        group_id: cf.group_id.map(|g| g as u8),
        dispatch_thread_dimensions: u8::from(cf.dispatch_thread_dimensions),
        lds_storage: u8::from(cf.lds_storage),
        tg_size_en: u8::from(cf.tg_size_en),
        ..Default::default()
    };
    psvi_shader::compute_input_info(&fields).map_err(|e| format!("input info: {e}"))
}

/// The emission inputs of one call-program stage: links it over `mem` (the function code) and
/// checks the id it gives against resolve's.
pub fn prepare(
    st: &psvi_resolve::stage::StageResult,
    expected_id: u64,
    map: Option<&psvi_resolve::derive::ShaderMapping>,
    mem: &dyn psvi_resolve::derive::GuestBytes,
    reader: &dyn psvi_shader::GuestReader,
    profile: psvi_shader::HostProfile,
) -> Result<EmitJob, String> {
    let sd = &st.desc;
    let cf = sd.compute.ok_or("call program without compute fields")?;
    let map = map.ok_or("no shader registration at the code address")?;
    let code = psvi_resolve::derive::code_words(map, mem).ok_or("shader code unreadable")?;
    let walk = match &st.walk {
        Some(Ok(w)) => w,
        _ => return Err("no walk result".into()),
    };
    let info = compute_info(&cf)?;
    let input = psvi_shader::TranslateInput {
        stage: sd.stage,
        code: &code,
        back_code: &[],
        input_info: &info,
        user_data: &sd.user_data,
        user_data_count: sd.user_data.len() as u32,
        user_data_base: 0,
        wave_size: sd.wave_size,
        shader_hash: sd.code_hash,
        static_state: &st.key.static_state,
    };
    let mut cp = psvi_shader::CallProgram::new(&input, profile)
        .map_err(|e| format!("call program: {e}"))?;
    let link = cp
        .link(&sd.user_data, sd.code_addr, reader)
        .map_err(|e| format!("link: {e}"))?;
    let id_code = st
        .key
        .module_id_with_code(sd.push_window.0, &walk.specialization, &link.function_code)
        .map_err(|e| format!("module id: {e}"))?;
    if id_code != expected_id {
        return Err(format!(
            "link gives module {id_code:016x}, resolve {expected_id:016x} (memory changed?)"
        ));
    }
    Ok(EmitJob {
        id: expected_id,
        stage: sd.stage,
        code,
        input_info: info,
        user_data: sd.user_data.clone(),
        wave_size: sd.wave_size,
        code_hash: sd.code_hash,
        static_state: st.key.static_state.clone(),
        function_code: link.function_code,
        specialization: walk.specialization.clone(),
        window: sd.push_window,
        profile,
        key: st.key.clone(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn checked(id: u64, words: Vec<u32>) -> Emitted {
        let facts = psvi_pipeline::layout::ModuleFacts {
            module_id: id,
            shader_hash: 0,
            stage: psvi_pipeline::layout::Stage::Compute,
            wave_size: 64,
            descriptor_counts: Vec::new(),
            descriptor_mask: 0,
            info_flags: 0,
            mesh_task: false,
            vertex_fetch_components: Vec::new(),
            param_export_mask: 0,
            rect_parameter_count: 0,
            push_data_start_dword: 0,
            shader_data_dwords: 0,
        };
        Emitted {
            id,
            function_code: None,
            origin: Origin::Live,
            result: Ok((BindFacts::default(), (Arc::new(words), facts))),
            ns: 0,
            request: Arc::new(TranslateRequest {
                module_id: id,
                key: psvi_shader::ProgramKey {
                    stage: 0,
                    user_data_count: 0,
                    hash: 0,
                    static_state: Vec::new(),
                },
                code: Vec::new(),
                back_code: Vec::new(),
                input_info: Vec::new(),
                user_data: Vec::new(),
                user_data_base: 0,
                wave_size: 64,
                specialization: Vec::new(),
                window: (0, 0),
            }),
        }
    }

    /// The check of a live module runs on the emission workers: the caller sees the module
    /// pending and never blocks; a module that fails the check (here: not SPIR-V at all, or no
    /// spirv-val on the machine) ends Failed, never Ready.
    #[test]
    fn live_module_check_runs_on_the_workers() {
        let dir = std::env::temp_dir().join(format!("psvi-callprog-test-{}", std::process::id()));
        let mut calls = CallPrograms::new(1, CallTranslator::default());
        calls.dump = Some(dir.clone());
        let id = 0x1234_5678_9abc_def0;
        calls.queue(id, Job::Validate(Box::new(checked(id, vec![0xdead_beef; 8])), dir.clone()));
        assert!(matches!(calls.state.get(&id), Some(CallState::Pending)));
        let t = Instant::now();
        let mut ready = Vec::new();
        while matches!(calls.state.get(&id), Some(CallState::Pending)) {
            assert!(t.elapsed().as_secs() < 60, "the worker never finished the check");
            ready.extend(calls.poll());
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert!(ready.is_empty(), "a module that fails the check is never handed out");
        assert!(matches!(calls.state.get(&id), Some(CallState::Failed(_))));
        assert!(calls.translator.modules.lock().unwrap().get(&id).is_none());
        let _ = std::fs::remove_dir_all(dir);
    }

    fn stored(id: u64, key: psvi_shader::ProgramKey, code: Vec<u32>, spec: Vec<u8>) -> psvi_compile::callpersist::CallRecord {
        let mut e = checked(id, vec![0x0723_0203, 0x0001_0600, 0, 64, 0]);
        let Ok((mut bind, (spirv, facts))) = e.result else { unreachable!() };
        bind.module_id = id;
        bind.has_address_writes = false;
        let mut request = Arc::get_mut(&mut e.request).unwrap().clone();
        request.key = key;
        request.specialization = spec;
        request.window = (2, 18);
        psvi_compile::callpersist::CallRecord {
            request,
            function_code: code,
            facts,
            bind,
            spirv: spirv.as_ref().clone(),
        }
    }

    /// A call program from the side file: its facts are known at once, it becomes Ready after
    /// the prewarm check without any emission, and the translator hook and the request table
    /// serve it; a record whose id the formula does not give is forgotten (emitted live later).
    #[test]
    fn loaded_call_program_is_ready_without_emission() {
        let key = psvi_shader::ProgramKey {
            stage: 5,
            user_data_count: 16,
            hash: 0x1111_2222_3333_4444,
            static_state: vec![0; 4],
        };
        let (code, spec) = (vec![0xbf81_0000u32; 8], Vec::new());
        let id = match key.module_id_with_code(2, &spec, &code) { Ok(id) => id, Err(e) => {
            eprintln!("skipped: module id formula unavailable: {e}");
            return;
        }};
        let dir = std::env::temp_dir().join(format!("psvi-callprog-load-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = psvi_compile::callpersist::path(&dir, 9);
        let good = stored(id, key.clone(), code.clone(), spec.clone());
        let bad = stored(id ^ 1, key.clone(), code, spec);
        {
            let w = psvi_compile::callpersist::Writer::start(&path, 9, &Default::default()).unwrap();
            w.offer(good);
            w.offer(bad);
        }
        let mut calls = CallPrograms::new(1, CallTranslator::default());
        let (keys, warning) = calls.load(&path, 9);
        assert!(warning.is_none(), "{warning:?}");
        assert_eq!(keys.len(), 2);
        assert_eq!(calls.stats.loaded, 2);
        // Facts before any check: the renderer bounds a refused op's page-table writes with them.
        let mut facts: HashMap<u64, BindFacts> = calls.poll().into_iter().collect();
        assert_eq!(facts.get(&id).map(|f| f.has_address_writes), Some(false));
        let t = Instant::now();
        while calls.state.values().any(|s| matches!(s, CallState::Pending)) {
            assert!(t.elapsed().as_secs() < 30, "prewarm never finished");
            facts.extend(calls.poll());
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        assert!(matches!(calls.state.get(&id), Some(CallState::Ready)));
        assert!(!calls.state.contains_key(&(id ^ 1)), "a record the formula refutes is forgotten");
        assert_eq!((calls.stats.jobs, calls.stats.emitted_live, calls.stats.prewarmed), (0, 0, 1));
        assert_eq!(calls.stats.prewarm_failed, 1);
        assert!(calls.translator.modules.lock().unwrap().contains_key(&id));
        assert!(calls.requests.lock().unwrap().contains_key(&id));
        // Nothing loaded is appended again.
        drop(calls);
        assert_eq!(psvi_compile::callpersist::read(&path, 9).entries.len(), 2);
        let _ = std::fs::remove_dir_all(dir);
    }

    /// Stand-in for the translator's emission: a module with the job's id whose facts say it
    /// writes no addresses.
    fn fake_emit(job: &EmitJob) -> Result<(BindFacts, LiveSpirv), String> {
        let e = checked(job.id, vec![0x0723_0203, 0x0001_0600, 0, 64, 0]);
        let (mut bind, (spirv, mut facts)) = e.result?;
        bind.module_id = job.id;
        bind.has_address_writes = false;
        facts.module_id = job.id;
        Ok((bind, (spirv, facts)))
    }

    fn job(id: u64) -> EmitJob {
        EmitJob {
            id,
            stage: 5,
            code: vec![0xbf81_0000; 4],
            input_info: Vec::new(),
            user_data: vec![0; 16],
            wave_size: 64,
            code_hash: 0x55,
            static_state: vec![0; 4],
            function_code: vec![0xbf81_0000; 8],
            specialization: Vec::new(),
            window: (2, 18),
            profile: psvi_shader::default_profile(),
            key: psvi_shader::ProgramKey {
                stage: 5,
                user_data_count: 16,
                hash: 0x55,
                static_state: vec![0; 4],
            },
        }
    }

    /// An op refused or deferred before lowering: its call-link stage's module is requested at
    /// the segment scan (counted for refused ops), emitted on the workers, its facts reach the
    /// renderer, and it goes to the side file, whose next run knows the facts at start. Each
    /// module is requested once (two stages with the same id, a second sight, a pending or a
    /// ready module); a failed preparation is not retried by the scan and does not mark the
    /// module failed for the op's own lowering.
    #[test]
    fn refused_op_requests_its_call_program_once() {
        let dir = std::env::temp_dir().join(format!("psvi-callprog-early-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = psvi_compile::callpersist::path(&dir, 7);
        let (id, other, bad) = (0x0abc_0000_0000_0001u64, 0x0abc_0000_0000_0002u64, 0x0abc_0000_0000_0003u64);
        let mut calls = CallPrograms::new(1, CallTranslator::default());
        calls.emitter = fake_emit;
        assert!(calls.load(&path, 7).0.is_empty());
        // The refused op: two stages naming `id`, one naming `other`.
        let need = calls.unseen([(0u8, id), (1, id), (2, other)]);
        assert_eq!(need, vec![(0, id), (2, other)]);
        calls.request_early(id, Ok(job(id)), true);
        calls.request_early(other, Ok(job(other)), false);
        assert!(matches!(calls.state.get(&id), Some(CallState::Pending)));
        // Dedupe: a later sight while pending requests nothing.
        assert!(calls.unseen([(0u8, id), (2, other)]).is_empty());
        assert_eq!(
            (calls.stats.jobs, calls.stats.requested_early, calls.stats.requested_for_refused),
            (2, 2, 1)
        );
        let t = Instant::now();
        let mut facts: HashMap<u64, BindFacts> = HashMap::new();
        while calls.state.values().any(|s| matches!(s, CallState::Pending)) {
            assert!(t.elapsed().as_secs() < 30, "emission never finished");
            facts.extend(calls.poll());
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        assert_eq!(facts.get(&id).map(|f| f.has_address_writes), Some(false));
        assert!(matches!(calls.state.get(&id), Some(CallState::Ready)));
        assert!(calls.unseen([(0u8, id)]).is_empty(), "ready: never requested again");
        assert_eq!(calls.stats.emitted_live, 2);
        // A failed preparation: not retried by the scan, the op's lowering may still emit it.
        calls.request_early(bad, Err("no walk result".into()), true);
        assert!(calls.unseen([(0u8, bad)]).is_empty());
        assert!(!calls.state.contains_key(&bad));
        assert_eq!((calls.stats.early_failed, calls.stats.requested_for_refused), (1, 1));
        // Next run: the facts are known at start.
        drop(calls);
        let mut next = CallPrograms::new(1, CallTranslator::default());
        let (keys, _) = next.load(&path, 7);
        assert_eq!(keys.len(), 2);
        let early: HashMap<u64, BindFacts> = next.poll().into_iter().collect();
        assert_eq!(early.get(&id).map(|f| f.has_address_writes), Some(false));
        assert!(next.unseen([(0u8, id), (1, other)]).is_empty(), "loaded: not requested again");
        drop(next);
        let _ = std::fs::remove_dir_all(dir);
    }
}
