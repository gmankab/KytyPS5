//! Compiled-module facts descriptor binding needs, loaded from the shader store by module id
//! (the one adapter to psvi-shader's module views).

use std::collections::HashMap;

use psvi_shader::{Module, ModuleInfo, Store};

use crate::Error;

/// One buffer resource (walk-resource order): the shared binding-fact type.
pub type Buf = psvi_pipeline::bind_facts::BufferFact;

/// One image resource (walk-resource order).
pub type Img = psvi_pipeline::bind_facts::ImageFact;

/// One sampler resource.
pub type Smp = psvi_pipeline::bind_facts::SamplerFact;

/// What binding needs of one module.
#[derive(Clone, Debug)]
pub struct ModFacts {
    pub id: u64,
    pub info: ModuleInfo,
    pub buffers: Vec<Buf>,
    pub images: Vec<Img>,
    pub samplers: Vec<Smp>,
    pub user_data_registers: Vec<u32>,
    /// (input location, output location, flat) for rect lists.
    pub rect: Vec<(u32, u32, bool)>,
    /// `psvi_compile::facts::ModuleResources::loop_bound` / `local_size`.
    pub loop_bound: Option<u64>,
    pub local_size: u32,
}

pub(crate) fn facts(id: u64, m: &Module) -> Result<ModFacts, Error> {
    let info = m
        .info()
        .map_err(|e| Error::Stage(format!("module {id:016x} info: {e}")))?;
    // The resource reading every host shares (psvi-compile), so the harness cannot drift from
    // the live entry and the offline replay.
    let r = psvi_compile::facts::module_resources(m);
    Ok(ModFacts {
        id,
        info,
        buffers: r.buffers,
        images: r.images,
        samplers: r.samplers,
        user_data_registers: r.user_data_registers,
        rect: r.rect,
        loop_bound: r.loop_bound,
        local_size: r.local_size,
    })
}

impl ModFacts {
    /// The binding facts of this module (the shared conversion,
    /// [`psvi_compile::facts::bind_facts_from`]).
    #[must_use]
    pub fn bind_facts(&self) -> psvi_pipeline::bind_facts::BindFacts {
        psvi_compile::facts::bind_facts_from(
            self.id,
            &self.info,
            psvi_compile::facts::ModuleResources {
                buffers: self.buffers.clone(),
                images: self.images.clone(),
                samplers: self.samplers.clone(),
                user_data_registers: self.user_data_registers.clone(),
                rect: self.rect.clone(),
                loop_bound: self.loop_bound,
                local_size: self.local_size,
            },
        )
    }
}

/// Module facts by id, loaded once.
#[derive(Default)]
pub struct Modules {
    by_id: HashMap<u64, ModFacts>,
}

impl Modules {
    /// Registers a module emitted live (call programs): later `get`s find it without the store.
    pub fn insert_live(&mut self, facts: ModFacts) {
        self.by_id.entry(facts.id).or_insert(facts);
    }

    pub fn get(&mut self, store: &Store, id: u64) -> Result<&ModFacts, Error> {
        if let std::collections::hash_map::Entry::Vacant(slot) = self.by_id.entry(id) {
            let idx = store
                .find_module(id)
                .map_err(|e| Error::Stage(format!("module {id:016x} not in the store: {e}")))?;
            let m = store
                .load_module(idx)
                .map_err(|e| Error::Stage(format!("module {id:016x} load: {e}")))?;
            // Diagnostic: SPIR-V of every module used, for spirv-dis.
            if let Some(dir) = std::env::var_os("PSVI_FP_DUMP_SPIRV") {
                let bytes: Vec<u8> = m.spirv().iter().flat_map(|w| w.to_le_bytes()).collect();
                let _ = std::fs::write(
                    std::path::Path::new(&dir).join(format!("{id:016x}.spv")),
                    bytes,
                );
            }
            slot.insert(facts(id, &m)?);
        }
        Ok(&self.by_id[&id])
    }
}
