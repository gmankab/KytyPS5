//! New shader variants (not in the store): translate + emit + module + pipeline as one
//! asynchronous compile request (review S7, ARCHITECTURE §8 "first sighting of a new variant").
//!
//! The translator is reached through [`ModuleTranslator`]. It is a local stand-in for the
//! `ShaderTranslator` host trait that is being added to `psvi-host` (the C++ translator has
//! process-global state and must live in the host process); when that lands, the store compiler
//! takes the host trait instead and this crate stops depending on `psvi-shader` for translation.
//! [`LibraryTranslator`] implements it over `psvi-shader` for tools and tests.

use std::hash::{Hash, Hasher};

use psvi_pipeline::layout::ModuleFacts;
use psvi_shader::{HostProfile, ProgramKey, PushWindow, TranslateInput};
use serde::{Deserialize, Serialize};

use crate::facts::module_facts;
use crate::service::SafeLaneReason;

/// Everything needed to translate and emit one module (the recipe's translate request plus the
/// walk's specialization and the pipeline's push window).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TranslateRequest {
    /// The module id the result must have (identity: program key + specialization + push start).
    pub module_id: u64,
    pub key: ProgramKey,
    pub code: Vec<u32>,
    pub back_code: Vec<u32>,
    /// Raw bytes of the stage input-info struct.
    pub input_info: Vec<u8>,
    pub user_data: Vec<u32>,
    pub user_data_base: u32,
    pub wave_size: u32,
    /// Serialized ResourceSpecialization from the walk.
    pub specialization: Vec<u8>,
    /// Push window `[begin, end)` in dwords.
    pub window: (u32, u32),
}

// Identity is the module id (it covers key, specialization and push start).
impl PartialEq for TranslateRequest {
    fn eq(&self, o: &Self) -> bool {
        self.module_id == o.module_id
    }
}
impl Eq for TranslateRequest {}
impl Hash for TranslateRequest {
    fn hash<H: Hasher>(&self, h: &mut H) {
        self.module_id.hash(h);
    }
}

/// A translated module: SPIR-V + facts.
pub struct TranslatedModule {
    pub spirv: Vec<u32>,
    pub facts: ModuleFacts,
}

/// Translate + emit. Errors are safe-lane reasons.
pub trait ModuleTranslator: Send + Sync {
    fn translate_emit(&self, req: &TranslateRequest) -> Result<TranslatedModule, SafeLaneReason>;
}

/// [`ModuleTranslator`] over the linked translator library.
pub struct LibraryTranslator {
    pub profile: HostProfile,
}

impl ModuleTranslator for LibraryTranslator {
    fn translate_emit(&self, r: &TranslateRequest) -> Result<TranslatedModule, SafeLaneReason> {
        let tr = |e: psvi_shader::Error| SafeLaneReason::Translator(e.to_string());
        let input = TranslateInput {
            stage: r.key.stage,
            code: &r.code,
            back_code: &r.back_code,
            input_info: &r.input_info,
            user_data: &r.user_data,
            user_data_count: r.key.user_data_count,
            user_data_base: r.user_data_base,
            wave_size: r.wave_size,
            shader_hash: r.key.hash,
            static_state: &r.key.static_state,
        };
        let program = psvi_shader::translate(&input, self.profile).map_err(tr)?;
        let window = PushWindow {
            begin: r.window.0,
            end: r.window.1,
        };
        let m = program
            .emit(&r.specialization, window, self.profile)
            .map_err(tr)?;
        let info = m.info().map_err(tr)?;
        if info.module_id != r.module_id {
            return Err(SafeLaneReason::Translator(format!(
                "emitted module {:016x} != requested {:016x}",
                info.module_id, r.module_id
            )));
        }
        let facts = module_facts(&info)
            .ok_or_else(|| SafeLaneReason::Unsupported("unknown stage".into()))?;
        Ok(TranslatedModule {
            spirv: m.spirv().to_vec(),
            facts,
        })
    }
}
