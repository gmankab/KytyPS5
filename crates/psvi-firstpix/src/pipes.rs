//! Pipelines from the shader store through psvi-compile's store compiler (the one adapter to
//! psvi-compile / psvi-pipeline keys).
//!
//! Compute: the request is the resolved CS module id (no assistance). Graphics: the
//! [`GraphicsPipelineKey`] needs the draw-state decode (formats, blend, raster, topology, vertex
//! input from registers + compiled info + targets; REVIEW-1 S6), which nobody produces yet, so it
//! is taken from the store's pipeline records by the oracle's key hash (ORACLE-ASSISTED), and its
//! stage ids must equal the module ids resolve produced.

use std::collections::HashMap;
use std::sync::Arc;

use psvi_compile::service::{BuildMode, Compiler};
use psvi_compile::store::{BuiltPipeline, DriverCacheConfig, PipelineRequest, StoreCompiler};
use psvi_pipeline::device::PipelineDevice;
use psvi_pipeline::key::GraphicsPipelineKey;
use psvi_pipeline::rect_list::RectListParameter;
use psvi_shader::{RecordKind, Store};

use crate::Error;

/// Graphics keys of the store by xxh3 of their byte image (the oracle's `pipeline_key_hash`).
pub fn store_keys(store: &Store) -> Result<HashMap<u64, GraphicsPipelineKey>, Error> {
    let si = store
        .info()
        .map_err(|e| Error::Stage(format!("store info: {e}")))?;
    let mut keys = HashMap::new();
    for i in 0..si.record_count {
        let r = store
            .record(i)
            .map_err(|e| Error::Stage(format!("store record {i}: {e}")))?;
        if r.kind == RecordKind::GraphicsPipeline
            && let Ok(k) = GraphicsPipelineKey::from_bytes(&r.pipeline_key)
        {
            keys.insert(xxhash_rust::xxh3::xxh3_64(&r.pipeline_key), k);
        }
    }
    Ok(keys)
}

/// The compiler and the pipelines built in this run.
pub struct Pipes {
    compiler: StoreCompiler,
    built: HashMap<PipelineRequest, Arc<BuiltPipeline>>,
    dev: Arc<PipelineDevice>,
    /// Stage modules of the built pipelines by (stage, guest wave, required subgroup size).
    subgroup: std::collections::BTreeMap<(String, u32, Option<u32>), u32>,
}

impl Pipes {
    pub fn new(
        dev: Arc<PipelineDevice>,
        store: Store,
        spirv_override: Option<std::path::PathBuf>,
        translator: Option<Box<dyn psvi_compile::translate::ModuleTranslator>>,
    ) -> Result<Self, Error> {
        let mut compiler = StoreCompiler::new(Arc::clone(&dev), store, DriverCacheConfig::default())
            .map_err(|e| Error::Stage(format!("store compiler: {e}")))?;
        if let Some(d) = spirv_override {
            compiler = compiler.with_spirv_override(d);
        }
        if let Some(t) = translator {
            compiler = compiler.with_translator(t);
        }
        Ok(Self {
            compiler,
            built: HashMap::new(),
            dev,
            subgroup: std::collections::BTreeMap::new(),
        })
    }

    /// Module ids whose SPIR-V came from the override directory.
    pub fn overridden(&self) -> Vec<u64> {
        self.compiler.overridden_modules()
    }

    /// Builds (once) the pipeline for `req` (optimised build: the result must be identical).
    pub fn get(&mut self, req: PipelineRequest) -> Result<Arc<BuiltPipeline>, Error> {
        if let Some(p) = self.built.get(&req) {
            return Ok(Arc::clone(p));
        }
        let p = Arc::new(
            self.compiler
                .compile(&req, BuildMode::Optimized)
                .map_err(|e| Error::Stage(format!("pipeline: {e:?}")))?,
        );
        for m in &p.modules {
            let f = &m.facts;
            let need = psvi_pipeline::vk::required_subgroup_size(self.dev.info(), f.stage, f.wave_size);
            *self
                .subgroup
                .entry((format!("{:?}", f.stage), f.wave_size, need))
                .or_default() += 1;
        }
        self.built.insert(req, Arc::clone(&p));
        Ok(p)
    }

    /// One line: stage modules of the built pipelines by stage, guest wave and the required
    /// subgroup size their pipeline was created with (`none`: the driver chooses).
    #[must_use]
    pub fn subgroup_line(&self) -> String {
        let parts: Vec<String> = self
            .subgroup
            .iter()
            .map(|((st, w, n), c)| {
                format!(
                    "{st} wave{w} -> {}: {c}",
                    n.map_or_else(|| "none".to_string(), |n| n.to_string())
                )
            })
            .collect();
        format!(
            "SUBGROUP: stage modules of {} built pipelines: {}",
            self.built.len(),
            parts.join(", ")
        )
    }
}

/// A graphics request for a key (rect lists take the pixel module's rect parameters).
pub fn graphics_request(key: GraphicsPipelineKey, rect: &[(u32, u32, bool)]) -> PipelineRequest {
    let rect = if key.is_rect_list() {
        rect.iter()
            .map(|&(i, o, f)| RectListParameter {
                input_location: i,
                output_location: o,
                flat: f,
            })
            .collect()
    } else {
        Vec::new()
    };
    PipelineRequest::Graphics {
        key: Box::new(key),
        rect,
        translate: Vec::new(),
    }
}

/// A compute request for a resolved module id (`live`: a module emitted live, see `crate::live`).
pub fn compute_request(
    module_id: u64,
    live: Option<&std::sync::Arc<psvi_compile::translate::TranslateRequest>>,
) -> PipelineRequest {
    PipelineRequest::Compute {
        module_id,
        translate: live.cloned(),
    }
}
