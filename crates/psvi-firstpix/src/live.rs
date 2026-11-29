//! Call programs translated live. The reference links a program with GPU-selected calls per
//! dispatch, compiles it and never stores the module; resolve links it too (`StageBinding::
//! call_link`) and derives the module id from the linked function code, but keeps only the link
//! id. The harness links the stage again over the same memory (the inputs of resolve's serial
//! linker, `psvi_resolve::stage::Calls`) and emits the module through the library's call-link
//! entry point (feature `call-link-emit`, library ABI >= 1.5). Its id must equal resolve's.
//!
//! Without the feature (ABI 1.3 bundles) nothing is emitted and such stages stay refused as
//! "not in the store".

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use psvi_compile::translate::{ModuleTranslator, TranslateRequest, TranslatedModule};
use psvi_compile::service::SafeLaneReason;

use crate::modules::ModFacts;

/// A module emitted for a call-program stage of one op.
#[derive(Clone)]
pub struct LiveModule {
    pub slot: u8,
    pub id: u64,
    pub link_id: u64,
    pub spirv: Arc<Vec<u32>>,
    pub facts: ModFacts,
    /// The request the store compiler takes the module through (identity = `id`).
    pub request: Arc<TranslateRequest>,
}

/// The translator's compute input info of a dispatch (resolve's `derive::ComputeFields`).
fn compute_info(cf: &psvi_resolve::derive::ComputeFields) -> Result<Vec<u8>, String> {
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

/// The indirect-argument variant of a stored program (an indirect dispatch with thread-dimension
/// arguments whose indirect key neither the store nor the recipes know: the reference read the
/// arguments on the CPU and only ever translated the direct variant). Translated live from the
/// guest code with resolve's indirect key, walked over the same memory, and accepted only when
/// its walk gives the same specialization, buffers, images, samplers and flattened SRT as
/// resolve's direct-variant walk (`direct`). Resolve has no live-translation source for such
/// keys yet; this belongs there.
pub fn indirect_variant(
    st: &psvi_resolve::stage::StageResult,
    direct: &psvi_resolve::resolve::ResolvedStage,
    map: Option<&psvi_resolve::derive::ShaderMapping>,
    mem: &psvi_resolve::resolve::MapReader<'_, '_>,
    scratch: &mut psvi_shader::WalkScratch,
    profile: psvi_shader::HostProfile,
) -> Result<LiveModule, String> {
    let sd = &st.desc;
    let cf = sd.compute.ok_or("not a compute stage")?;
    let map = map.ok_or("no shader registration at the code address")?;
    let code = psvi_resolve::derive::code_words(map, mem).ok_or("shader code unreadable")?;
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
    let program = psvi_shader::translate(&input, profile).map_err(|e| format!("translate: {e}"))?;
    let plan = program.plan().map_err(|e| format!("plan: {e}"))?;
    let rows = psvi_resolve::heap::HeapRows::default();
    let wi = psvi_shader::WalkInput {
        flags: 0,
        user_data: &sd.user_data,
        shader_base: sd.code_addr,
        memory: Some(mem),
        workgroup_counts: sd.workgroup_counts,
        indirect_args_address: sd.indirect_args,
        image_heap: None,
        heap_rows: Some(&rows),
    };
    let w = scratch.walk(&plan, &wi).map_err(|e| format!("walk: {e}"))?;
    let mine = psvi_resolve::resolve::stage_from_output(&w, &plan, false);
    let mut diff = Vec::new();
    if mine.specialization != direct.specialization {
        diff.push("specialization");
    }
    if mine.buffers != direct.buffers {
        diff.push("buffers");
    }
    if mine.images != direct.images {
        diff.push("images");
    }
    if mine.samplers != direct.samplers {
        diff.push("samplers");
    }
    if mine.flat_srt != direct.flat_srt {
        diff.push("flattened SRT");
    }
    if !diff.is_empty() {
        return Err(format!(
            "indirect variant's walk differs from the direct variant's in {diff:?}"
        ));
    }
    let window = psvi_shader::PushWindow {
        begin: sd.push_window.0,
        end: sd.push_window.1,
    };
    let m = program
        .emit(&mine.specialization, window, profile)
        .map_err(|e| format!("emit: {e}"))?;
    let mi = m.info().map_err(|e| format!("module info: {e}"))?;
    let facts = crate::modules::facts(mi.module_id, &m).map_err(|e| e.to_string())?;
    let request = Arc::new(TranslateRequest {
        module_id: mi.module_id,
        key: st.key.clone(),
        code,
        back_code: Vec::new(),
        input_info: info,
        user_data: sd.user_data.clone(),
        user_data_base: 0,
        wave_size: sd.wave_size,
        specialization: mine.specialization.clone(),
        window: sd.push_window,
    });
    Ok(LiveModule {
        slot: sd.slot,
        id: mi.module_id,
        link_id: 0,
        spirv: Arc::new(m.spirv().to_vec()),
        facts,
        request,
    })
}

/// Emits the module of a call-program stage (`st.live_call`) with memory as resolve saw it
/// (psvi-shader's `call_link_emit` is always present: Unsupported with a library below ABI 1.5).
pub fn emit(
    st: &psvi_resolve::stage::StageResult,
    expected_id: u64,
    map: Option<&psvi_resolve::derive::ShaderMapping>,
    mem: &psvi_resolve::resolve::MapReader<'_, '_>,
    profile: psvi_shader::HostProfile,
) -> Result<LiveModule, String> {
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
        .link(&sd.user_data, sd.code_addr, mem)
        .map_err(|e| format!("link: {e}"))?;
    let window = psvi_shader::PushWindow {
        begin: sd.push_window.0,
        end: sd.push_window.1,
    };
    let (m, _) = psvi_shader::call_link_emit(
        &input,
        0,
        profile,
        &link.function_code,
        &[],
        &walk.specialization,
        window,
        false,
    )
    .map_err(|e| format!("call_link_emit: {e}"))?;
    let mi = m.info().map_err(|e| format!("module info: {e}"))?;
    let id_code = st
        .key
        .module_id_with_code(sd.push_window.0, &walk.specialization, &link.function_code)
        .map_err(|e| format!("module id: {e}"))?;
    if mi.module_id != expected_id || id_code != expected_id {
        return Err(format!(
            "emitted module {:016x} (id from code {id_code:016x}) != resolved {expected_id:016x}",
            mi.module_id
        ));
    }
    let facts = crate::modules::facts(expected_id, &m).map_err(|e| e.to_string())?;
    let request = Arc::new(TranslateRequest {
        module_id: expected_id,
        key: st.key.clone(),
        code,
        back_code: Vec::new(),
        input_info: info,
        user_data: sd.user_data.clone(),
        user_data_base: 0,
        wave_size: sd.wave_size,
        specialization: walk.specialization.clone(),
        window: sd.push_window,
    });
    Ok(LiveModule {
        slot: sd.slot,
        id: expected_id,
        link_id: link.link_id,
        spirv: Arc::new(m.spirv().to_vec()),
        facts,
        request,
    })
}

/// A module resolve translated live (a program neither stored nor in the recipes:
/// `psvi_resolve::programs::Programs::live_module`) as a [`LiveModule`] of stage `slot`.
pub fn from_resolve(slot: u8, lm: &psvi_resolve::live::LiveModule) -> Result<LiveModule, String> {
    let facts = crate::modules::facts(lm.id, &lm.module).map_err(|e| e.to_string())?;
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
    Ok(LiveModule {
        slot,
        id: lm.id,
        link_id: 0,
        spirv: Arc::new(lm.module.spirv().to_vec()),
        facts,
        request,
    })
}

/// SPIR-V and pipeline facts of one live module.
pub type LiveSpirv = (Arc<Vec<u32>>, psvi_pipeline::layout::ModuleFacts);

/// The store compiler's translator for live modules: hands out the SPIR-V emitted in the drive
/// (by module id); anything else is refused.
#[derive(Default)]
pub struct LiveTranslator {
    pub modules: Mutex<HashMap<u64, LiveSpirv>>,
}

impl LiveTranslator {
    pub fn add(&self, m: &LiveModule) -> bool {
        let Some(f) = psvi_compile::facts::module_facts(&m.facts.info) else {
            return false;
        };
        if let Ok(mut g) = self.modules.lock() {
            g.insert(m.id, (Arc::clone(&m.spirv), f));
        }
        true
    }
}

impl ModuleTranslator for LiveTranslator {
    fn translate_emit(&self, req: &TranslateRequest) -> Result<TranslatedModule, SafeLaneReason> {
        let g = self
            .modules
            .lock()
            .map_err(|_| SafeLaneReason::Translator("live modules poisoned".into()))?;
        let (spirv, facts) = g.get(&req.module_id).ok_or_else(|| {
            SafeLaneReason::MissingModule(format!("{:016x} (not emitted live)", req.module_id))
        })?;
        Ok(TranslatedModule {
            spirv: spirv.as_ref().clone(),
            facts: facts.clone(),
        })
    }
}
