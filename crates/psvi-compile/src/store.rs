//! The real [`Compiler`]: stored modules -> Vulkan layouts and pipelines.
//!
//! Modules come from the warm shader store (`psvi-shader`'s read-only reader); shader modules
//! and layouts are cached by module id and layout description; pipelines go through one driver
//! `VkPipelineCache` that can be loaded from and saved to a file under a size budget. Every
//! failure becomes a [`SafeLaneReason`].
//!
//! Fast builds ([`BuildMode::Fast`]): graphics pipelines are fast-linked from graphics pipeline
//! library parts when the device has `VK_EXT_graphics_pipeline_library` (the parts are kept
//! and re-linked with link-time optimisation for the optimised build); otherwise, and for
//! compute, driver optimisation is disabled (what the renderer's `fast_first` does).

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use psvi_pipeline::device::PipelineDevice;
use psvi_pipeline::key::GraphicsPipelineKey;
use psvi_pipeline::layout::{LayoutLimits, PipelineLayoutDesc, Stage};
use psvi_pipeline::rect_list::RectListParameter;
use psvi_pipeline::vk::{
    DriverCache, GplLibraries, Layout, Pipeline, ShaderModule, create_compute, create_graphics,
    create_graphics_libraries,
};
use psvi_shader::{RecordKind, Store};
use serde::{Deserialize, Serialize};

use crate::facts::module_facts;
use crate::service::{BuildMode, Compiler, SafeLaneReason};
use crate::sync::lock;
use crate::translate::{ModuleTranslator, TranslateRequest};

/// What to build.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PipelineRequest {
    /// A compute pipeline (the renderer keys these by the CS module id). `translate` carries
    /// the translate request when the module is a new variant not in the store.
    Compute {
        module_id: u64,
        translate: Option<Arc<TranslateRequest>>,
    },
    /// A graphics pipeline; `rect` are the pixel module's rect-list parameters (rect lists only);
    /// `translate` holds translate requests for stage modules that are not in the store.
    Graphics {
        key: Box<GraphicsPipelineKey>,
        rect: Vec<RectListParameter>,
        translate: Vec<Arc<TranslateRequest>>,
    },
}

/// A built pipeline with what binding needs.
pub struct BuiltPipeline {
    pub pipeline: Pipeline,
    /// Stage modules (kept alive with the pipeline; their facts describe the bindings).
    pub modules: Vec<Arc<ShaderModule>>,
    pub driver_ns: u64,
}

impl psvi_pipeline::vk::HasPipeline for BuiltPipeline {
    fn pipeline(&self) -> &psvi_pipeline::vk::Pipeline {
        &self.pipeline
    }
}

impl BuiltPipeline {
    /// The layout description (where each descriptor kind is bound).
    #[must_use]
    pub fn layout(&self) -> &PipelineLayoutDesc {
        &self.pipeline.layout.desc
    }
}

/// Driver cache persistence settings.
#[derive(Clone, Debug, Default)]
pub struct DriverCacheConfig {
    pub path: Option<PathBuf>,
    /// Largest file loaded or written.
    pub budget_bytes: u64,
}

/// Store-backed compiler.
pub struct StoreCompiler {
    dev: Arc<PipelineDevice>,
    store: Store,
    index: HashMap<u64, u32>,
    limits: LayoutLimits,
    modules: Mutex<HashMap<u64, Arc<ShaderModule>>>,
    layouts: Mutex<HashMap<PipelineLayoutDesc, Arc<Layout>>>,
    cache: DriverCache,
    cache_config: DriverCacheConfig,
    gpl: Mutex<HashMap<GraphicsPipelineKey, Arc<GplLibraries>>>,
    translator: Option<Box<dyn ModuleTranslator>>,
    /// Opt-in SPIR-V replacements by module id ([`crate::spirv_override`]).
    spirv_override: Option<crate::spirv_override::SpirvOverride>,
    /// Module ids whose SPIR-V came from the override directory.
    overridden: Mutex<Vec<u64>>,
}

impl StoreCompiler {
    /// Indexes the store's module records and opens the driver cache.
    pub fn new(
        dev: Arc<PipelineDevice>,
        store: Store,
        cache_config: DriverCacheConfig,
    ) -> Result<Self, String> {
        let si = store.info().map_err(|e| e.to_string())?;
        let mut index = HashMap::new();
        for i in 0..si.record_count {
            let r = store.record(i).map_err(|e| e.to_string())?;
            if r.kind == RecordKind::Module {
                index.entry(r.module_id).or_insert(i);
            }
        }
        let mut limits = dev.info().limits;
        // The stored SPIR-V declares the store profile's heap length.
        limits.image_heap_capacity = si.profile.image_heap_capacity;
        let cache = DriverCache::open(
            &dev,
            cache_config.path.as_deref(),
            cache_config.budget_bytes,
        )
        .map_err(|e| e.to_string())?;
        Ok(Self {
            dev,
            store,
            index,
            limits,
            modules: Mutex::new(HashMap::new()),
            layouts: Mutex::new(HashMap::new()),
            cache,
            cache_config,
            gpl: Mutex::new(HashMap::new()),
            translator: None,
            spirv_override: None,
            overridden: Mutex::new(Vec::new()),
        })
    }

    /// Sets the translator for new variants (requests carrying a [`TranslateRequest`]).
    #[must_use]
    pub fn with_translator(mut self, t: Box<dyn ModuleTranslator>) -> Self {
        self.translator = Some(t);
        self
    }

    /// Replaces stored SPIR-V by `<dir>/<module id:016x>.spv` where such a file exists and its
    /// interface matches (experiments with another compiler; off unless set).
    #[must_use]
    pub fn with_spirv_override(mut self, dir: PathBuf) -> Self {
        self.spirv_override = Some(crate::spirv_override::SpirvOverride { dir });
        self
    }

    /// Module ids whose SPIR-V was taken from the override directory so far.
    #[must_use]
    pub fn overridden_modules(&self) -> Vec<u64> {
        lock(&self.overridden).clone()
    }

    /// Seals pipelines/layouts dropped so far with `timeline_value` (see
    /// [`PipelineDevice::seal_retired`]); call from the submit side.
    pub fn seal_retired(&self, timeline_value: u64) {
        self.dev.seal_retired(timeline_value);
    }

    /// Destroys retired objects the GPU is done with (`completed` timeline value).
    pub fn retire_before(&self, completed: u64) -> usize {
        self.dev.retire_before(completed)
    }

    /// Whether the device could fast-link graphics pipeline libraries.
    #[must_use]
    pub fn gpl_available(&self) -> bool {
        self.dev.info().graphics_pipeline_library && self.dev.info().gpl_fast_linking
    }

    /// Driver cache: bytes loaded at start, and why a file was rejected.
    #[must_use]
    pub fn driver_cache_loaded(&self) -> (usize, Option<String>) {
        (self.cache.loaded_bytes, self.cache.rejected.clone())
    }

    /// Saves the driver cache to the configured path (if any) within the budget.
    pub fn save_driver_cache(&self) -> Result<u64, String> {
        match &self.cache_config.path {
            Some(p) => self.save_driver_cache_to(p),
            None => Ok(0),
        }
    }

    /// Saves the driver cache to `path` within the configured budget.
    pub fn save_driver_cache_to(&self, path: &Path) -> Result<u64, String> {
        self.cache
            .save(path, self.cache_config.budget_bytes)
            .map_err(|e| e.to_string())
    }

    /// Test helper: treat a stored module as absent (exercises the translate path).
    #[doc(hidden)]
    pub fn forget_stored_module(&mut self, id: u64) {
        self.index.remove(&id);
    }

    /// Whether a module id is in the store.
    #[must_use]
    pub fn has_module(&self, id: u64) -> bool {
        self.index.contains_key(&id)
    }

    /// Whether every module `req` needs is in the store (a later run can build it without the
    /// frame that asked for it; translate inputs are not needed then).
    #[must_use]
    pub fn rebuildable(&self, req: &PipelineRequest) -> bool {
        match req {
            PipelineRequest::Compute { module_id, .. } => self.has_module(*module_id),
            PipelineRequest::Graphics { key, .. } => {
                key.stage_ids.iter().any(|&id| id != 0)
                    && key
                        .stage_ids
                        .iter()
                        .all(|&id| id == 0 || self.has_module(id))
            }
        }
    }

    fn module(
        &self,
        id: u64,
        translate: &[Arc<TranslateRequest>],
    ) -> Result<Arc<ShaderModule>, SafeLaneReason> {
        if let Some(m) = lock(&self.modules).get(&id) {
            return Ok(Arc::clone(m));
        }
        let Some(&idx) = self.index.get(&id) else {
            // A new variant: translate + emit here, on the compile worker.
            let req = translate
                .iter()
                .find(|t| t.module_id == id)
                .ok_or_else(|| SafeLaneReason::MissingModule(format!("{id:016x}")))?;
            let tr = self.translator.as_ref().ok_or_else(|| {
                SafeLaneReason::MissingModule(format!("{id:016x} (no translator)"))
            })?;
            let t = tr.translate_emit(req)?;
            let sm = Arc::new(ShaderModule::new(&self.dev, &t.spirv, t.facts).map_err(map_err)?);
            return Ok(Arc::clone(lock(&self.modules).entry(id).or_insert(sm)));
        };
        let m = self
            .store
            .load_module(idx)
            .map_err(|e| SafeLaneReason::Translator(e.to_string()))?;
        let info = m
            .info()
            .map_err(|e| SafeLaneReason::Translator(e.to_string()))?;
        let facts = module_facts(&info)
            .ok_or_else(|| SafeLaneReason::Unsupported("unknown stage".into()))?;
        let replaced = match &self.spirv_override {
            Some(o) => o.load(id, m.spirv()).map_err(|e| {
                SafeLaneReason::Unsupported(format!("SPIR-V override refused: {e}"))
            })?,
            None => None,
        };
        let sm = match &replaced {
            Some(words) => {
                lock(&self.overridden).push(id);
                Arc::new(ShaderModule::new(&self.dev, words, facts).map_err(map_err)?)
            }
            None => Arc::new(ShaderModule::new(&self.dev, m.spirv(), facts).map_err(map_err)?),
        };
        Ok(Arc::clone(lock(&self.modules).entry(id).or_insert(sm)))
    }

    fn layout(
        &self,
        stages: &[&psvi_pipeline::layout::ModuleFacts],
    ) -> Result<Arc<Layout>, SafeLaneReason> {
        let d = PipelineLayoutDesc::build(stages, &self.limits)
            .map_err(|e| SafeLaneReason::Layout(e.to_string()))?;
        if let Some(l) = lock(&self.layouts).get(&d) {
            return Ok(Arc::clone(l));
        }
        let l = Arc::new(Layout::new(&self.dev, d.clone()).map_err(map_err)?);
        Ok(Arc::clone(lock(&self.layouts).entry(d).or_insert(l)))
    }

    /// Number of cached shader modules and layouts.
    #[must_use]
    pub fn cache_sizes(&self) -> (usize, usize) {
        (lock(&self.modules).len(), lock(&self.layouts).len())
    }
}

fn map_err(e: psvi_pipeline::Error) -> SafeLaneReason {
    use psvi_pipeline::Error as E;
    match e {
        E::Unsupported(s) => SafeLaneReason::Unsupported(s),
        E::Layout(l) => SafeLaneReason::Layout(l.to_string()),
        other => SafeLaneReason::Driver(other.to_string()),
    }
}

impl Compiler for StoreCompiler {
    type Request = PipelineRequest;
    type Output = BuiltPipeline;

    fn compile(
        &self,
        req: &PipelineRequest,
        mode: BuildMode,
    ) -> Result<BuiltPipeline, SafeLaneReason> {
        let optimize = mode == BuildMode::Optimized;
        match req {
            PipelineRequest::Compute {
                module_id,
                translate,
            } => {
                let m = self.module(*module_id, translate.as_slice())?;
                if m.facts.stage != Stage::Compute {
                    return Err(SafeLaneReason::Unsupported("not a compute module".into()));
                }
                let l = self.layout(&[&m.facts])?;
                // A driver compile that never returns must be attributable: the module is named
                // before the call, the time after it when it was slow.
                let log = std::env::var_os("PSVI_COMPILE_LOG").is_some_and(|v| v != "0");
                if log {
                    eprintln!("psvi-compile: compute module {module_id:016x}: driver compile starts");
                }
                let t0 = std::time::Instant::now();
                let (p, t) = create_compute(&self.dev, &l, &m, self.cache.raw(), optimize)
                    .map_err(map_err)?;
                if log || t0.elapsed().as_secs() >= 2 {
                    eprintln!(
                        "psvi-compile: compute module {module_id:016x}: driver compile took {:.1} s",
                        t0.elapsed().as_secs_f64()
                    );
                }
                Ok(BuiltPipeline {
                    pipeline: p,
                    modules: vec![m],
                    driver_ns: t.driver_ns,
                })
            }
            PipelineRequest::Graphics {
                key,
                rect,
                translate,
            } => {
                let mut mods: [Option<Arc<ShaderModule>>; 4] = Default::default();
                for (i, &id) in key.stage_ids.iter().enumerate() {
                    if id != 0 {
                        mods[i] = Some(self.module(id, translate)?);
                    }
                }
                let facts: Vec<_> = mods.iter().flatten().map(|m| &m.facts).collect();
                let l = self.layout(&facts)?;
                let st = [
                    mods[0].as_deref(),
                    mods[1].as_deref(),
                    mods[2].as_deref(),
                    mods[3].as_deref(),
                ];
                let (p, t) = if self.gpl_available() && !optimize {
                    let libs = Arc::new(
                        create_graphics_libraries(&self.dev, &l, key, st, rect, self.cache.raw())
                            .map_err(map_err)?,
                    );
                    let r = libs.link(self.cache.raw(), false).map_err(map_err)?;
                    lock(&self.gpl).insert(**key, libs);
                    r
                } else if let Some(libs) =
                    optimize.then(|| lock(&self.gpl).remove(&**key)).flatten()
                {
                    libs.link(self.cache.raw(), true).map_err(map_err)?
                } else {
                    create_graphics(&self.dev, &l, key, st, rect, self.cache.raw(), optimize)
                        .map_err(map_err)?
                };
                Ok(BuiltPipeline {
                    pipeline: p,
                    modules: mods.into_iter().flatten().collect(),
                    driver_ns: t.driver_ns,
                })
            }
        }
    }

    fn has_fast_mode(&self) -> bool {
        true
    }
}

impl crate::persist::Persisted for StoreCompiler {
    fn rebuildable(&self, req: &PipelineRequest) -> bool {
        StoreCompiler::rebuildable(self, req)
    }

    fn persist_driver_cache(&self) -> Result<u64, String> {
        self.save_driver_cache()
    }
}
