//! Programs neither the store nor the recipes know, translated live (the reference translates
//! them at first use and compiles their modules; PSVI's store is a copy of an earlier run's).
//!
//! On the first stage with such a key the worker thread that resolves it builds the translation
//! input from the guest code and the stage's registration record (compute: the dispatch's
//! `ShaderComputeInputInfo`), classifies the program (GPU-selected calls stay with the serial
//! call linker) and translates it; the program and its plan are kept for the session. Each new
//! (specialization, push window) of such a program is emitted once, on the worker that first
//! walks it: the module id is the module's own (the reference's formula over the program key,
//! push-data start and specialization, checked against [`psvi_shader::ProgramKey::module_id`]),
//! and the SPIR-V and binding facts stay in the module table, where consumers that serve modules
//! not in the store (the store compiler's translator hook) find them by module id
//! ([`crate::programs::Programs::live_module`]).
//!
//! Graphics stages are not translated live: the translation input of a graphics stage (its
//! stage input info) is not derivable from the registers yet; they stay "no program".

use crate::programs::ModuleFacts;
use psvi_shader::{HostProfile, Module, Plan, Program, ProgramKey, PushWindow, TranslateInput};
use rustc_hash::FxHashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock, RwLock};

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
    /// No translation (no registration, unreadable code, graphics stage, translator error).
    Failed(String),
}

/// One live program (per program-key hash and translate flags).
pub struct LiveProgram {
    pub key: ProgramKey,
    kind: OnceLock<LiveKind>,
    fast: OnceLock<Option<Arc<psvi_walk::fast::Fast>>>,
}

impl LiveProgram {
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
}

#[derive(Default)]
struct Counters {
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
}

type EmitKey = (u64, u32, u64, u32, u32);

/// The live programs and the module table (owned by [`crate::programs::Programs`]).
#[derive(Default)]
pub struct Live {
    programs: RwLock<FxHashMap<(u64, u32), Arc<LiveProgram>>>,
    /// (key hash, flags, specialization hash, window) -> emitted module id.
    emits: RwLock<FxHashMap<EmitKey, Arc<OnceLock<Option<u64>>>>>,
    modules: RwLock<FxHashMap<u64, Arc<LiveModule>>>,
    counters: Counters,
}

fn read<T>(l: &RwLock<T>) -> std::sync::RwLockReadGuard<'_, T> {
    l.read().unwrap_or_else(|e| e.into_inner())
}
fn write<T>(l: &RwLock<T>) -> std::sync::RwLockWriteGuard<'_, T> {
    l.write().unwrap_or_else(|e| e.into_inner())
}

impl Live {
    /// The live program of this key, classified and translated on first use (by the calling
    /// thread; concurrent callers of the same key wait for it). `input` builds the translation
    /// input (`Err`: why there is none).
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
                    })
                })
                .clone()
        });
        lp.kind.get_or_init(|| {
            let c = &self.counters;
            c.programs.fetch_add(1, Ordering::Relaxed);
            let t = std::time::Instant::now();
            let kind = classify(&lp.key, input, profile);
            c.translate_ns
                .fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
            match &kind {
                LiveKind::Program { .. } => &c.translated,
                LiveKind::Call => &c.call_programs,
                LiveKind::Failed(_) => &c.failed,
            }
            .fetch_add(1, Ordering::Relaxed);
            kind
        });
        lp
    }

    /// The module id of a translated live program under this walk's specialization and push
    /// window, emitting the module on first use (by the calling thread). `None`: the emission
    /// failed.
    #[allow(clippy::too_many_arguments)]
    pub fn module(
        &self,
        key_hash: u64,
        lp: &LiveProgram,
        specialization: &[u8],
        specialization_hash: u64,
        window: (u32, u32),
        profile: HostProfile,
        serial: bool,
    ) -> Option<u64> {
        let LiveKind::Program { program, input, .. } = lp.kind.get()? else {
            return None;
        };
        self.module_of(
            key_hash,
            &lp.key,
            program,
            input,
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
    pub fn module_of(
        &self,
        key_hash: u64,
        key: &ProgramKey,
        program: &Program,
        input: &LiveInput,
        specialization: &[u8],
        specialization_hash: u64,
        window: (u32, u32),
        profile: HostProfile,
        serial: bool,
    ) -> Option<u64> {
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
        *cell.get_or_init(|| {
            let c = &self.counters;
            if serial {
                c.serial_emits.fetch_add(1, Ordering::Relaxed);
            }
            let t = std::time::Instant::now();
            let r = emit(key, program, input, specialization, window, profile);
            c.emit_ns
                .fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
            match r {
                Some((m, formula_ok)) => {
                    c.emitted.fetch_add(1, Ordering::Relaxed);
                    if !formula_ok {
                        c.id_formula_mismatch.fetch_add(1, Ordering::Relaxed);
                    }
                    let id = m.id;
                    write(&self.modules)
                        .entry(id)
                        .or_insert_with(|| Arc::new(m));
                    Some(id)
                }
                None => {
                    c.emit_failed.fetch_add(1, Ordering::Relaxed);
                    None
                }
            }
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
