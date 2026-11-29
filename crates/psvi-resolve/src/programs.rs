//! Program lookup: oracle program-key hash -> resource plan, from the warm shader store (plans
//! are stored with a program's first module record) or, when the store lacks the program, by
//! translating its recipe. Plans are loaded once and shared (`Plan` is `Sync`). Lookups are
//! lock-free after the first use of an entry (per-entry `OnceLock`), so the per-op resolve
//! function can call them from every worker.

use crate::{Error, Result};
use psvi_shader::{HostProfile, Plan, ProgramKey, Recipes, RecordKind, Store, files};
use rustc_hash::FxHashMap as HashMap;
use std::path::Path;
use std::sync::{Arc, OnceLock};

struct Entry {
    key: ProgramKey,
    src: Source,
    plan: OnceLock<Option<Arc<Plan>>>,
    /// The plan's compiled walk program (`PSVI_WALK=rust|verify`; `None`: not covered).
    fast: OnceLock<Option<Arc<psvi_walk::fast::Fast>>>,
    /// The walk program from the persistent cache (`crate::walkcache`).
    cached: OnceLock<Option<Arc<crate::walkcache::CachedWalk>>>,
}

#[derive(Clone, Copy, Debug)]
enum Source {
    Store(u32),
    Recipe(u32),
}

/// Where plans come from, and what was loaded.
pub struct Programs {
    store: Store,
    recipes: Option<Recipes>,
    pub profile: HostProfile,
    by_hash: HashMap<u64, Entry>,
    /// (program key hash, XXH3 of the serialized specialization) -> compiled module ids.
    modules: HashMap<(u64, u64), Vec<u64>>,
    /// Module id -> facts from the store's module info (every module id the recipes know).
    layouts: HashMap<u64, OnceLock<Option<ModuleFacts>>>,
    /// Programs neither store nor recipes know, translated live, and their emitted modules
    /// ([`crate::live`]).
    live: crate::live::Live,
    /// Program key hash -> its first usable recipe and (on first use) that recipe's
    /// translation: emits modules for specializations none of the compiled modules has.
    recipe_progs: HashMap<u64, (u32, OnceLock<Option<RecipeProgram>>)>,
    /// GPU-side selection (off without a table): programs listed `variant` / `variant-partial`
    /// are translated with the table's flags and walked with the variant plan.
    variants: Option<crate::variant::VariantTable>,
    first_sight: FirstSight,
    /// The persistent walk-program cache (`None`: absent, stale or `PSVI_WALK_CACHE=0`).
    walk_cache: Option<crate::walkcache::WalkCache>,
    /// The store file and its cache stamp (building a cache).
    pub store_file: std::path::PathBuf,
    pub store_stamp: Option<u64>,
    cache_hits: std::sync::atomic::AtomicU64,
    /// Code hash -> program key hashes (prewarm by registered shader).
    by_code: HashMap<u64, Vec<u64>>,
    /// Foreground first sights (plan loaded on a non-prewarm thread) and ns spent waiting for a
    /// plan another thread was loading.
    fg_first: std::sync::atomic::AtomicU64,
    fg_wait_ns: std::sync::atomic::AtomicU64,
    /// Translate unknown programs live (default; `PSVI_RESOLVE_LIVE_TRANSLATE=0` at open turns
    /// it off: such stages stay "no program").
    pub live_translate: bool,
}

/// First-sight cost counters (count, ns, max ns) per kind.
#[derive(Default)]
struct FirstSight([[std::sync::atomic::AtomicU64; 3]; 4]);

impl FirstSight {
    fn note(&self, k: usize, ns: u64) {
        use std::sync::atomic::Ordering::Relaxed;
        self.0[k][0].fetch_add(1, Relaxed);
        self.0[k][1].fetch_add(ns, Relaxed);
        self.0[k][2].fetch_max(ns, Relaxed);
    }
    fn get(&self) -> [(u64, u64, u64); 4] {
        use std::sync::atomic::Ordering::Relaxed;
        let g = |k: usize| {
            (
                self.0[k][0].load(Relaxed),
                self.0[k][1].load(Relaxed),
                self.0[k][2].load(Relaxed),
            )
        };
        [g(0), g(1), g(2), g(3)]
    }
}

/// A recipe's translation and its input (module emission for new specializations).
type RecipeProgram = (psvi_shader::Program, crate::live::LiveInput);

// BuildStageStaticKey records the host compute subgroup in word 2, independently
// of the guest wave size in word 1. Only use it when the stored programs agree.
fn stored_compute_subgroup<'a>(keys: impl Iterator<Item = &'a ProgramKey>) -> Option<u32> {
    let mut sizes = keys
        .filter(|key| key.stage == crate::derive::stage::COMPUTE)
        .map(|key| key.static_state.get(2).copied());
    let size = sizes.next()??;
    (matches!(size, 32 | 64) && sizes.all(|other| other == Some(size))).then_some(size)
}

#[cfg(test)]
mod subgroup_tests {
    use super::*;
    use crate::derive::stage;

    fn key(stage: u32, state: &[u32]) -> ProgramKey {
        ProgramKey {
            stage,
            hash: 0,
            user_data_count: 0,
            static_state: state.to_vec(),
        }
    }

    #[test]
    fn reads_the_host_size_only_from_agreeing_compute_keys() {
        let pixel = key(stage::PIXEL, &[0, 0, 64]);
        for size in [32, 64] {
            let a = key(stage::COMPUTE, &[0, 32, size]);
            let b = key(stage::COMPUTE, &[0, 64, size]);
            assert_eq!(
                stored_compute_subgroup([&pixel, &a, &b].into_iter()),
                Some(size)
            );
        }
        let a = key(stage::COMPUTE, &[0, 64, 32]);
        for state in [&[0, 32, 64][..], &[], &[0, 32, 0]] {
            let b = key(stage::COMPUTE, state);
            assert_eq!(stored_compute_subgroup([&a, &b].into_iter()), None);
        }
        assert_eq!(stored_compute_subgroup([&pixel].into_iter()), None);
    }
}

/// What the resolve output needs of a compiled module.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ModuleFacts {
    pub push_start: u32,
    pub shader_data_dwords: u32,
    /// Reaches guest memory through the address page table.
    pub device_address: bool,
    /// Stores through device addresses.
    pub address_writes: bool,
    /// Locations of its MRT and object/primitive-id outputs (`state.mrt_mask` of a pixel module).
    pub mrt_mask: u32,
    /// Writes a viewport index (vertex stages: indexed viewports).
    pub viewport_index: bool,
    /// Stage the module was compiled for (the translator's numbering, = `derive::stage`).
    pub stage: u32,
    pub wave_size: u32,
    /// Resources the module binds (the walk must produce the same counts).
    pub buffer_count: u32,
    pub image_count: u32,
    pub sampler_count: u32,
    /// Interface: parameter exports of a vertex/mesh module, inputs of a pixel module.
    pub param_export_mask: u32,
    pub input_count: u32,
    pub output_count: u32,
}

/// A program ready to walk.
#[derive(Clone)]
pub struct ProgramRef {
    pub key: ProgramKey,
    pub plan: Arc<Plan>,
    pub from_recipe: bool,
}

impl Programs {
    /// `dir`: a pipeline-cache directory (or a .shaders file next to the .recipes file).
    pub fn open(dir: &Path) -> Result<Self> {
        let sp = files::locate_store(dir).map_err(|e| Error::Input(e.to_string()))?;
        let stamp = crate::walkcache::store_stamp(&sp);
        let store = Store::open(&sp)?;
        let info = store.info()?;
        let mut by_hash = HashMap::default();
        let entry = |key, src| Entry {
            key,
            src,
            plan: OnceLock::new(),
            fast: OnceLock::new(),
            cached: OnceLock::new(),
        };
        for i in 0..info.record_count {
            let r = store.record(i)?;
            if r.kind == RecordKind::Module && r.plan_size > 0 {
                by_hash
                    .entry(r.key.packed_hash())
                    .or_insert_with(|| entry(r.key, Source::Store(i)));
            }
        }
        let recipes = files::locate_recipes(&sp)
            .ok()
            .and_then(|p| Recipes::open(&p).ok());
        let mut modules = HashMap::default();
        let mut layouts = HashMap::default();
        let mut recipe_progs = HashMap::default();
        if let Some(rc) = &recipes {
            let ri = rc.info()?;
            for i in 0..ri.variant_count {
                let r = rc.get(i)?;
                let ids: &mut Vec<u64> = modules
                    .entry((
                        r.key.packed_hash(),
                        xxhash_rust::xxh3::xxh3_64(r.specialization),
                    ))
                    .or_default();
                if !ids.contains(&r.module_id) {
                    ids.push(r.module_id);
                }
                layouts.entry(r.module_id).or_insert_with(OnceLock::new);
                if r.code.is_empty() || !r.input_info_usable {
                    continue;
                }
                recipe_progs
                    .entry(r.key.packed_hash())
                    .or_insert_with(|| (i, OnceLock::new()));
                by_hash
                    .entry(r.key.packed_hash())
                    .or_insert_with(|| entry(r.key.clone(), Source::Recipe(i)));
            }
        }
        let mut by_code: HashMap<u64, Vec<u64>> = HashMap::default();
        for (&h, e) in &by_hash {
            by_code.entry(e.key.hash).or_default().push(h);
        }
        for v in by_code.values_mut() {
            v.sort_unstable();
        }
        Ok(Self {
            store,
            recipes,
            profile: info.profile,
            by_hash,
            modules,
            layouts,
            live: crate::live::Live::default(),
            recipe_progs,
            variants: None,
            first_sight: FirstSight::default(),
            walk_cache: stamp.and_then(|st| {
                (std::env::var("PSVI_WALK_CACHE").as_deref() != Ok("0"))
                    .then(|| {
                        crate::walkcache::WalkCache::open(
                            &crate::walkcache::cache_path(&sp, st),
                            st,
                        )
                    })
                    .flatten()
            }),
            store_file: sp.clone(),
            store_stamp: stamp,
            cache_hits: Default::default(),
            by_code,
            fg_first: Default::default(),
            fg_wait_ns: Default::default(),
            live_translate: std::env::var("PSVI_RESOLVE_LIVE_TRANSLATE").map_or(true, |v| v != "0"),
        })
    }

    /// Hands in a variant table (GPU-side selection; `None` = off, the default).
    pub fn set_variants(&mut self, table: Option<crate::variant::VariantTable>) {
        self.variants = table;
    }

    pub fn variants(&self) -> Option<&crate::variant::VariantTable> {
        self.variants.as_ref()
    }

    /// The translation input a program's first usable recipe gives.
    fn recipe_input(&self, key_hash: u64) -> Option<crate::live::LiveInput> {
        let (i, _) = self.recipe_progs.get(&key_hash)?;
        let r = self.recipes.as_ref()?.get(*i).ok()?;
        Some(crate::live::LiveInput {
            code: r.code.to_vec(),
            back_code: r.back_code.to_vec(),
            input_info: r.input_info.to_vec(),
            user_data: r.user_data.to_vec(),
            user_data_base: r.user_data_base,
            wave_size: r.wave_size,
            flags: 0,
        })
    }

    /// The variant translation of a program the variant table selects (status `variant` or
    /// `variant-partial`, flags != 0): translated with the table's flags from its recipe (or,
    /// without one, from the guest code: `input`) on first use, cached per (key, flags).
    /// `None` without a table, for unlisted programs, or when the variant does not translate.
    pub fn variant_program(
        &self,
        key_hash: u64,
        code_hash: u64,
        key: impl Fn() -> ProgramKey,
        input: impl FnOnce() -> std::result::Result<crate::live::LiveInput, String>,
    ) -> Option<Arc<crate::live::LiveProgram>> {
        let e = self.variants.as_ref()?.lookup(code_hash)?;
        if e.flags == 0 || e.status == crate::variant::VariantStatus::Default {
            return None;
        }
        let lp = self.live.program(
            key_hash,
            e.flags,
            &key,
            || {
                let mut i = match self.recipe_input(key_hash) {
                    Some(i) => i,
                    None => input()?,
                };
                i.flags = e.flags;
                Ok(i)
            },
            self.profile,
        );
        lp.plan().is_some().then_some(lp)
    }

    /// The live translations and their module table.
    pub fn live(&self) -> &crate::live::Live {
        &self.live
    }

    /// A module that is not in the store but was emitted live (a program translated live), by
    /// module id: what the store compiler's translator hook serves for such ids.
    pub fn live_module(&self, module_id: u64) -> Option<Arc<crate::live::LiveModule>> {
        self.live.module_by_id(module_id)
    }

    pub fn known_programs(&self) -> usize {
        self.by_hash.len()
    }

    /// Host settings for replaying a capture with its compiled shader store.
    pub fn capture_host(&self) -> crate::derive::HostConfig {
        let mut host = crate::derive::HostConfig::default();
        // Recipes may include variants collected on a different GPU.
        let keys = self
            .by_hash
            .values()
            .filter_map(|entry| matches!(entry.src, Source::Store(_)).then_some(&entry.key));
        if let Some(size) = stored_compute_subgroup(keys) {
            host.compute_subgroup_size = size;
        }
        host
    }

    /// Every known program key (store and recipes).
    pub fn keys(&self) -> impl Iterator<Item = &ProgramKey> + '_ {
        self.by_hash.values().map(|e| &e.key)
    }

    /// The key with this packed hash, if known.
    pub fn get_key(&self, key_hash: u64) -> Option<&ProgramKey> {
        self.by_hash.get(&key_hash).map(|e| &e.key)
    }

    pub fn store(&self) -> &Store {
        &self.store
    }

    /// The program with this oracle program-key hash, or `None` when neither store nor recipes
    /// know it (or loading failed).
    pub fn get(&self, key_hash: u64) -> Option<ProgramRef> {
        let e = self.by_hash.get(&key_hash)?;
        self.plan(key_hash).map(|plan| ProgramRef {
            key: e.key.clone(),
            plan: plan.clone(),
            from_recipe: matches!(e.src, Source::Recipe(_)),
        })
    }

    /// The plan of the program with this key hash (loaded or translated on first use; lock-free
    /// afterwards).
    pub fn plan(&self, key_hash: u64) -> Option<&Arc<Plan>> {
        let e = self.by_hash.get(&key_hash)?;
        self.entry_plan(e)
    }

    fn entry_plan<'s>(&'s self, e: &'s Entry) -> Option<&'s Arc<Plan>> {
        if let Some(p) = e.plan.get() {
            return p.as_ref();
        }
        let fg = !crate::prewarm::IN_PREWARM.with(|f| f.get());
        let t0 = std::time::Instant::now();
        let mut ran = false;
        let r = e
            .plan
            .get_or_init(|| {
                ran = true;
                let t = std::time::Instant::now();
                let recipe = matches!(e.src, Source::Recipe(_));
                let r = match e.src {
                    Source::Store(i) => self.store.load_plan(i).ok(),
                    Source::Recipe(i) => self
                        .recipes
                        .as_ref()
                        .and_then(|rc| rc.get(i).ok())
                        .and_then(|r| r.translate(self.profile).ok())
                        .and_then(|p| p.plan().ok()),
                }
                .map(Arc::new);
                self.first_sight
                    .note(usize::from(recipe), t.elapsed().as_nanos() as u64);
                r
            })
            .as_ref();
        if fg {
            use std::sync::atomic::Ordering::Relaxed;
            if ran {
                self.fg_first.fetch_add(1, Relaxed);
            } else {
                self.fg_wait_ns
                    .fetch_add(t0.elapsed().as_nanos() as u64, Relaxed);
            }
        }
        r
    }

    /// The program's walk program from the persistent cache (decoded on first use; `None`: no
    /// cache or not in it).
    pub fn cached_walk(&self, key_hash: u64) -> Option<&Arc<crate::walkcache::CachedWalk>> {
        let cache = self.walk_cache.as_ref()?;
        let e = self.by_hash.get(&key_hash)?;
        e.cached
            .get_or_init(|| {
                let t = std::time::Instant::now();
                let r = cache.get(key_hash).map(Arc::new);
                if r.is_some() {
                    self.cache_hits
                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    self.first_sight.note(3, t.elapsed().as_nanos() as u64);
                }
                r
            })
            .as_ref()
    }

    /// Entries in the walk cache (0: none) and first sights served from it.
    pub fn walk_cache_stats(&self) -> (usize, u64) {
        (
            self.walk_cache.as_ref().map_or(0, |c| c.len()),
            self.cache_hits.load(std::sync::atomic::Ordering::Relaxed),
        )
    }

    /// The program's plan loaded WITHOUT keeping it (building the walk cache: the plan is
    /// released when the caller drops it).
    pub fn load_plan_uncached(&self, key_hash: u64) -> Option<Plan> {
        let e = self.by_hash.get(&key_hash)?;
        match e.src {
            Source::Store(i) => self.store.load_plan(i).ok(),
            Source::Recipe(i) => self
                .recipes
                .as_ref()
                .and_then(|rc| rc.get(i).ok())
                .and_then(|r| r.translate(self.profile).ok())
                .and_then(|p| p.plan().ok()),
        }
    }

    /// Whether the program's plan is loaded (or known to fail).
    pub fn plan_loaded(&self, key_hash: u64) -> bool {
        self.by_hash
            .get(&key_hash)
            .is_none_or(|e| e.plan.get().is_some())
    }

    /// Program key hashes of a shader code hash (store and recipes).
    pub fn keys_of_code(&self, code_hash: u64) -> &[u64] {
        self.by_code.get(&code_hash).map_or(&[], |v| v.as_slice())
    }

    /// (foreground first sights, ms waited for a plan another thread was loading).
    pub fn foreground(&self) -> (u64, f64) {
        use std::sync::atomic::Ordering::Relaxed;
        (
            self.fg_first.load(Relaxed),
            self.fg_wait_ns.load(Relaxed) as f64 / 1e6,
        )
    }

    /// First-sight costs so far: (count, total ns, max ns) for store plan loads, recipe
    /// translations, Rust walk-program lowerings.
    pub fn first_sight(&self) -> [(u64, u64, u64); 4] {
        self.first_sight.get()
    }

    /// The compiled Rust walk program of the program's plan (built on first use; `None` when
    /// front end A does not cover the plan).
    pub fn fast(&self, key_hash: u64) -> Option<&Arc<psvi_walk::fast::Fast>> {
        let e = self.by_hash.get(&key_hash)?;
        e.fast
            .get_or_init(|| {
                self.plan(key_hash)
                    .and_then(|p| crate::rwalk::lower_plan(p))
                    .map(Arc::new)
            })
            .as_ref()
    }

    /// The module the old renderer's `FindModule` selects for this program, specialization and
    /// push-data window: a compiled module (known from the recipes, layout from the store) whose
    /// push-data start equals `Window::StartFor(its shader-data size, stage)`. `None` when it
    /// would compile one. The pixel stage is bound first and takes the window's end; the vertex
    /// stage gets the window the pixel module left.
    pub fn module_for(
        &self,
        key_hash: u64,
        stage: u32,
        window: (u32, u32),
        specialization_hash: u64,
    ) -> Option<u64> {
        let ids = self.modules.get(&(key_hash, specialization_hash))?;
        ids.iter().copied().find(|&id| {
            let Some((start, size)) = self.layout(id) else {
                return false;
            };
            let expected = if size == 0 || size > window.1.saturating_sub(window.0) {
                u32::MAX
            } else if stage == 2 {
                window.1 - size
            } else {
                window.0
            };
            start == expected
        })
    }

    /// [`Self::module_for`] with the selected module's facts (one facts lookup per candidate).
    pub fn module_and_facts(
        &self,
        key_hash: u64,
        stage: u32,
        window: (u32, u32),
        specialization_hash: u64,
    ) -> Option<(u64, Option<ModuleFacts>)> {
        let ids = self.modules.get(&(key_hash, specialization_hash))?;
        ids.iter().find_map(|&id| {
            let f = self.facts(id)?;
            let (start, size) = (f.push_start, f.shader_data_dwords);
            let expected = if size == 0 || size > window.1.saturating_sub(window.0) {
                u32::MAX
            } else if stage == 2 {
                window.1 - size
            } else {
                window.0
            };
            (start == expected).then_some((id, Some(f)))
        })
    }

    /// The plan and (when `fast`) the compiled walk program of a program, one map lookup.
    pub fn plan_and_fast(
        &self,
        key_hash: u64,
        fast: bool,
    ) -> Option<(&Arc<Plan>, Option<&Arc<psvi_walk::fast::Fast>>)> {
        let e = self.by_hash.get(&key_hash)?;
        let plan = self.entry_plan(e)?;
        let f = if fast {
            e.fast
                .get_or_init(|| {
                    let t = std::time::Instant::now();
                    let r = crate::rwalk::lower_plan(plan).map(Arc::new);
                    self.first_sight.note(2, t.elapsed().as_nanos() as u64);
                    r
                })
                .as_ref()
        } else {
            None
        };
        Some((plan, f))
    }

    /// (push-data start, shader-data dwords) of a stored module.
    pub fn layout(&self, module_id: u64) -> Option<(u32, u32)> {
        self.facts(module_id)
            .map(|f| (f.push_start, f.shader_data_dwords))
    }

    /// Facts of a stored module (from its compiled info; loaded once for the modules the recipes
    /// know, read from the store every time for others).
    pub fn facts(&self, module_id: u64) -> Option<ModuleFacts> {
        let load = || {
            self.store
                .find_module(module_id)
                .ok()
                .and_then(|i| self.store.load_module(i).ok())
                .and_then(|m| module_facts(&m))
        };
        match self.layouts.get(&module_id) {
            Some(cell) => *cell.get_or_init(load),
            None => self.live.facts(module_id).or_else(load),
        }
    }

    /// The live program of a key neither store nor recipes know (translated on first use by
    /// the calling thread; `None` when live translation is off). `input` builds the translation
    /// input.
    pub fn live_program(
        &self,
        key_hash: u64,
        key: impl FnOnce() -> ProgramKey,
        input: impl FnOnce() -> std::result::Result<crate::live::LiveInput, String>,
    ) -> Option<Arc<crate::live::LiveProgram>> {
        self.live_translate
            .then(|| self.live.program(key_hash, 0, key, input, self.profile))
    }

    /// The module of a known program under a specialization for which FindModule found no
    /// compiled module (the reference compiles one then): a stored module with the key
    /// formula's id when the push-data start fits, else a module emitted live from the
    /// program's recipe translation (compute stages without a recipe: from the guest code,
    /// `input`). `None` when live translation is off or nothing could be emitted.
    #[allow(clippy::too_many_arguments)]
    pub fn module_new_spec(
        &self,
        key_hash: u64,
        key: impl Fn() -> ProgramKey,
        stage: u32,
        window: (u32, u32),
        specialization: &[u8],
        specialization_hash: u64,
        input: impl FnOnce() -> std::result::Result<crate::live::LiveInput, String>,
        compute: bool,
        serial: bool,
    ) -> Option<(u64, Option<ModuleFacts>)> {
        if !self.live_translate {
            return None;
        }
        let k = key();
        if stage != 2 {
            for start in [window.0, u32::MAX] {
                let Ok(id) = k.module_id(start, specialization) else {
                    continue;
                };
                if self.store.find_module(id).is_err() {
                    continue;
                }
                if let Some(f) = self.facts(id) {
                    let size = f.shader_data_dwords;
                    let expected = if size == 0 || size > window.1.saturating_sub(window.0) {
                        u32::MAX
                    } else {
                        window.0
                    };
                    if f.push_start == expected {
                        self.live.note_store_probe();
                        return Some((id, Some(f)));
                    }
                }
            }
        }
        let id = if let Some((i, cell)) = self.recipe_progs.get(&key_hash) {
            let rp = cell.get_or_init(|| {
                let rc = self.recipes.as_ref()?;
                let r = rc.get(*i).ok()?;
                let p = r.translate(self.profile).ok()?;
                Some((
                    p,
                    crate::live::LiveInput {
                        code: r.code.to_vec(),
                        back_code: r.back_code.to_vec(),
                        input_info: r.input_info.to_vec(),
                        user_data: r.user_data.to_vec(),
                        user_data_base: r.user_data_base,
                        wave_size: r.wave_size,
                        flags: 0,
                    },
                ))
            });
            let (p, inp) = rp.as_ref()?;
            self.live.module_of(
                key_hash,
                &k,
                p,
                inp,
                specialization,
                specialization_hash,
                window,
                self.profile,
                serial,
            )?
        } else if compute {
            let lp = self.live.program(key_hash, 0, &key, input, self.profile);
            self.live.module(
                key_hash,
                &lp,
                specialization,
                specialization_hash,
                window,
                self.profile,
                serial,
            )?
        } else {
            return None;
        };
        Some((id, self.facts(id)))
    }

    /// Push-data start of the stored module with this id (needed for module ids).
    pub fn push_start(&self, module_id: u64) -> Option<u32> {
        self.facts(module_id).map(|f| f.push_start)
    }
}

/// [`ModuleFacts`] of a compiled module.
pub fn module_facts(m: &psvi_shader::Module) -> Option<ModuleFacts> {
    let i = m.info().ok()?;
    let mut f = ModuleFacts {
        push_start: i.push_data_start_dword,
        shader_data_dwords: i.shader_data_dwords,
        device_address: i.info_flags & psvi_shader::INFO_USES_DEVICE_ADDRESS != 0,
        address_writes: i.has_address_writes != 0,
        stage: i.stage,
        wave_size: i.wave_size,
        buffer_count: i.buffer_count,
        image_count: i.image_count,
        sampler_count: i.sampler_count,
        param_export_mask: i.param_export_mask,
        input_count: i.input_count,
        output_count: i.output_count,
        ..Default::default()
    };
    use psvi_shader::output_kind as k;
    for o in m.outputs().unwrap_or_default() {
        match o.kind {
            k::MRT | k::OBJECT_PRIMITIVE_ID if o.location < 32 => f.mrt_mask |= 1 << o.location,
            k::VIEWPORT_INDEX => f.viewport_index = true,
            _ => {}
        }
    }
    Some(f)
}
