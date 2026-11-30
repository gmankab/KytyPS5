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

use std::collections::HashMap;
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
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

/// Work for the emission workers.
enum Job {
    /// Emit a call program, then check it (`spirv-val` into the directory, when set).
    Emit(Box<EmitJob>, Option<std::path::PathBuf>),
    /// Check a module resolve translated live (already emitted) in the directory.
    Validate(Box<Emitted>, std::path::PathBuf),
}

impl Job {
    fn run(self) -> Emitted {
        match self {
            Job::Emit(job, dump) => {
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
                }
            }
        }
    }
}

/// A finished emission.
pub struct Emitted {
    pub id: u64,
    pub result: Result<(BindFacts, LiveSpirv), String>,
    pub ns: u64,
    pub request: Arc<TranslateRequest>,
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
    pub examples: Vec<String>,
}

/// Emission workers, module states and the shared tables the store compiler and the renderer
/// read.
pub struct CallPrograms {
    tx: Option<mpsc::Sender<Job>>,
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
        let (tx, jobs) = mpsc::channel::<Job>();
        let (done, rx) = mpsc::channel::<Emitted>();
        let jobs = Arc::new(Mutex::new(jobs));
        let workers = (0..threads.max(1))
            .map(|i| {
                let (jobs, done) = (Arc::clone(&jobs), done.clone());
                std::thread::Builder::new()
                    .name(format!("psvi-callemit{i}"))
                    .spawn(move || {
                        loop {
                            let job = match jobs.lock() {
                                Ok(g) => match g.recv() {
                                    Ok(j) => j,
                                    Err(_) => return,
                                },
                                Err(_) => return,
                            };
                            if done.send(job.run()).is_err() {
                                return;
                            }
                        }
                    })
                    .ok()
            })
            .collect::<Option<Vec<_>>>()
            .unwrap_or_default();
        Self {
            tx: Some(tx),
            rx,
            workers,
            state: HashMap::new(),
            translator,
            requests: Arc::new(Mutex::new(HashMap::new())),
            stats: CallStats::default(),
            dump: None,
        }
    }

    /// Queues an emission (the module becomes `Pending`).
    pub fn submit(&mut self, job: EmitJob) {
        self.stats.jobs += 1;
        let id = job.id;
        let dump = self.dump.clone();
        self.queue(id, Job::Emit(Box::new(job), dump));
    }

    fn queue(&mut self, id: u64, job: Job) {
        self.state.insert(id, CallState::Pending);
        if self.tx.as_ref().is_none_or(|tx| tx.send(job).is_err()) {
            self.state
                .insert(id, CallState::Failed("emission workers gone".into()));
        }
    }

    /// Finished emissions: (module id, binding facts) of the new ready modules.
    pub fn poll(&mut self) -> Vec<(u64, BindFacts)> {
        let mut out = Vec::new();
        while let Ok(e) = self.rx.try_recv() {
            self.stats.emit_ns += e.ns;
            match e.result {
                Ok((facts, spirv)) => {
                    self.stats.emitted += 1;
                    if let Ok(mut g) = self.translator.modules.lock() {
                        g.insert(e.id, spirv);
                    }
                    if let Ok(mut g) = self.requests.lock() {
                        g.insert(e.id, e.request);
                    }
                    self.state.insert(e.id, CallState::Ready);
                    out.push((e.id, facts));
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
        self.tx = None;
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
}
