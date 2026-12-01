//! Program lookup: oracle program-key hash -> resource plan, from the warm shader store (plans
//! are stored with a program's first module record) or, when the store lacks the program, by
//! translating its recipe. Plans are loaded once and shared (`Plan` is `Sync`). Lookups are
//! lock-free after the first use of an entry (per-entry `OnceLock`), so the per-op resolve
//! function can call them from every worker.

use crate::{Error, Result};
use psvi_shader::{HostProfile, Plan, ProgramKey, Recipes, RecordKind, Store, files};
use rustc_hash::FxHashMap as HashMap;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};

struct Entry {
    key: ProgramKey,
    src: Source,
    plan: OnceLock<Option<Arc<Plan>>>,
    /// The plan's compiled walk program (`PSVI_WALK=rust|verify`; `None`: not covered).
    fast: OnceLock<Option<Arc<psvi_walk::fast::Fast>>>,
    /// The walk program from the persistent cache (`crate::walkcache`).
    cached: OnceLock<Option<Arc<crate::walkcache::CachedWalk>>>,
    /// First-sight loader: the plan load / the lowering was queued.
    plan_queued: AtomicBool,
    lower_queued: AtomicBool,
}

/// An answer that may not be loaded yet ([`Programs::start_first_sight_loader`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ready<T> {
    Done(T),
    /// Being loaded off the frame path: ask again later (the stage is not ready this frame).
    Pending,
}

impl<T> Ready<T> {
    /// The answer, `None` while pending.
    pub fn done(self) -> Option<T> {
        match self {
            Ready::Done(t) => Some(t),
            Ready::Pending => None,
        }
    }
}

/// A stored (or recipe-listed) module's facts, loaded once.
struct FactsCell {
    facts: OnceLock<Option<ModuleFacts>>,
    /// The module's store record (index, SPIR-V words); `None`: a recipe lists the id, the store
    /// lacks the module (the cell is set to `None` at open).
    record: Option<(u32, u32)>,
    /// First-sight loader: a lookup queued the load.
    queued: AtomicBool,
}

impl FactsCell {
    fn new(record: Option<(u32, u32)>) -> Self {
        let facts = OnceLock::new();
        if record.is_none() {
            let _ = facts.set(None);
        }
        Self {
            facts,
            record,
            queued: AtomicBool::new(false),
        }
    }
}

/// A stored module's facts from its record (decompresses and decodes the whole record).
fn load_facts(store: &Store, index: u32) -> Option<ModuleFacts> {
    store
        .load_module(index)
        .ok()
        .and_then(|m| module_facts(&m))
}

/// What loading a plan needs (shared with the first-sight loader's jobs).
struct PlanSource {
    store: Arc<Store>,
    recipes: Option<Arc<Recipes>>,
    profile: HostProfile,
    first_sight: Arc<FirstSight>,
}

impl PlanSource {
    /// Loads (store) or translates (recipe) an entry's plan and offers it to the walk-cache
    /// builder.
    fn load(
        &self,
        e: &Entry,
        walk_build: Option<&crate::walkcache::LiveBuild>,
    ) -> Option<Arc<Plan>> {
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
        if let (Some(b), Some(p)) = (walk_build, &r) {
            b.offer(e.key.packed_hash(), p);
        }
        r
    }

    /// Lowers an entry's plan for the Rust walker (once).
    fn lower<'e>(&self, e: &'e Entry, plan: &Plan) -> Option<&'e Arc<psvi_walk::fast::Fast>> {
        e.fast
            .get_or_init(|| {
                let t = std::time::Instant::now();
                let r = crate::rwalk::lower_plan(plan).map(Arc::new);
                self.first_sight.note(2, t.elapsed().as_nanos() as u64);
                r
            })
            .as_ref()
    }
}

#[derive(Clone, Copy, Debug)]
enum Source {
    Store(u32),
    Recipe(u32),
}

/// Where plans come from, and what was loaded.
pub struct Programs {
    store: Arc<Store>,
    recipes: Option<Arc<Recipes>>,
    pub profile: HostProfile,
    by_hash: Arc<HashMap<u64, Entry>>,
    /// (program key hash, XXH3 of the serialized specialization) -> compiled module ids.
    modules: HashMap<(u64, u64), Vec<u64>>,
    /// Module id -> facts from the store's module info (every module id the store or the
    /// recipes know; loaded once, or read from the facts file at open: `crate::factscache`).
    layouts: Arc<HashMap<u64, FactsCell>>,
    /// Program key hash -> the ids of the store's modules of that program (the push-data starts
    /// a stored module of the program can have, for [`Self::module_new_spec`]'s store probe).
    store_modules: HashMap<u64, Vec<u64>>,
    /// [`Self::module_new_spec`]'s store probe per (program key hash, specialization hash,
    /// window): the stored module with the key formula's id, or none (the reader's view of the
    /// store does not change).
    probed: std::sync::RwLock<HashMap<ProbeKey, Option<u64>>>,
    /// Programs neither store nor recipes know, translated live, and their emitted modules
    /// ([`crate::live`]).
    live: crate::live::Live,
    /// Binding facts of the modules the host emits (call programs), shared with the host
    /// ([`Self::emitted`]).
    emitted: Arc<crate::emitted::EmittedFacts>,
    /// Program key hash -> its first usable recipe and (on first use) that recipe's
    /// translation: emits modules for specializations none of the compiled modules has.
    recipe_progs: HashMap<u64, (u32, Arc<RecipeCell>)>,
    /// GPU-side selection (off without a table): programs listed `variant` / `variant-partial`
    /// are translated with the table's flags and walked with the variant plan.
    variants: Option<crate::variant::VariantTable>,
    plan_source: Arc<PlanSource>,
    /// Loads first sights off the frame path (`None`: on the calling thread;
    /// [`Self::start_first_sight_loader`]).
    loader: Option<crate::firstsight::Loader>,
    loader_stats: Arc<crate::firstsight::LoaderStats>,
    /// The persistent walk-program cache (`None`: absent, stale or `PSVI_WALK_CACHE=0`).
    walk_cache: Option<Arc<crate::walkcache::WalkCache>>,
    /// Builds / extends the walk cache from the plans loaded live ([`Self::start_walk_cache_build`]).
    walk_build: Option<Arc<crate::walkcache::LiveBuild>>,
    /// The store file and its cache stamp (building a cache).
    pub store_file: std::path::PathBuf,
    pub store_stamp: Option<u64>,
    /// The distinct depth and stencil attachment formats of the stored graphics pipeline keys.
    stored_depth_formats: Vec<i32>,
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

/// A program's plan and (when asked for) its compiled walk program.
pub type PlanAndFast<'a> = (&'a Arc<Plan>, Option<&'a Arc<psvi_walk::fast::Fast>>);

/// (program key hash, specialization hash, push window begin, end).
type ProbeKey = (u64, u64, u32, u32);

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

/// A recipe's translation, once made (`None` inside: it failed); background mode: queued on the
/// translator pool first.
#[derive(Default)]
struct RecipeCell {
    program: OnceLock<Option<RecipeProgram>>,
    queued: std::sync::atomic::AtomicBool,
}

impl crate::live::ProgramSource for RecipeCell {
    fn program(&self) -> Option<(&psvi_shader::Program, &crate::live::LiveInput)> {
        self.program.get()?.as_ref().map(|(p, i)| (p, i))
    }
}

/// Translates recipe `i` (and keeps the input its modules are emitted from).
fn translate_recipe(rc: &Recipes, i: u32, profile: HostProfile) -> Option<RecipeProgram> {
    let r = rc.get(i).ok()?;
    let p = r.translate(profile).ok()?;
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
}

// BuildStageStaticKey records the host compute subgroup in word 2, independently
// of the guest wave size in word 1. Only use it when the stored programs agree.
fn stored_compute_subgroup<'a>(keys: impl Iterator<Item = &'a ProgramKey>) -> Option<u32> {
    let mut sizes = keys
        .filter(|key| key.stage == crate::derive::stage::COMPUTE)
        .map(|key| key.static_state.get(2).copied());
    let size = sizes.next()??;
    (matches!(size, 32 | 64) && sizes.all(|other| other == Some(size))).then_some(size)
}

/// The device subgroup size the stored mesh keys record (mesh word 2, `host_subgroup_size`,
/// the device's `subgroupSize`: 64 on AMD, 32 on NVIDIA). Only when they all agree.
fn stored_graphics_subgroup<'a>(keys: impl Iterator<Item = &'a ProgramKey>) -> Option<u32> {
    let mut sizes = keys
        .filter(|key| key.stage == crate::derive::stage::MESH)
        .map(|key| crate::derive::vertex_key_mesh(&key.static_state).map(|m| m[2]));
    let size = sizes.next()??;
    (size.is_power_of_two() && size <= 128 && sizes.all(|other| other == Some(size)))
        .then_some(size)
}

/// How the recording host ran indirect mesh draws, as the stored mesh keys show it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StoredMeshIndirect {
    /// No task shaders (AMD): records through the GPU parameter block (word 9 bit 17).
    ParameterBlock,
    /// Task shaders: indirect draws without bit 17. `payload_bytes`: the largest task payload
    /// a stored key needed (the device offers at least that much).
    TaskShader { payload_bytes: u64 },
}

/// `None` when no stored mesh key is drawn indirect (no indirect mesh draws, or the records
/// were read on the CPU: KYTY_MESH_INDIRECT_GPU=0 on AMD) or when keys of both kinds are
/// stored (programs from different hosts).
fn stored_mesh_indirect<'a>(
    keys: impl Iterator<Item = &'a ProgramKey>,
) -> Option<StoredMeshIndirect> {
    use crate::derive::vertex_key_bits::{INDIRECT_DRAW, MESH_INDIRECT_BUFFER};
    let (mut block, mut task, mut payload_bytes) = (false, false, 0);
    for key in keys.filter(|key| key.stage == crate::derive::stage::MESH) {
        let (Some(&word), Some(mesh)) = (
            key.static_state.get(9),
            crate::derive::vertex_key_mesh(&key.static_state),
        ) else {
            continue;
        };
        if word & INDIRECT_DRAW == 0 {
            continue;
        }
        if word & MESH_INDIRECT_BUFFER != 0 {
            block = true;
        } else {
            task = true;
            let bytes = crate::derive::mesh_task_payload_bytes(mesh[3], mesh[9]);
            payload_bytes = payload_bytes.max(bytes);
        }
    }
    match (block, task) {
        (true, false) => Some(StoredMeshIndirect::ParameterBlock),
        (false, true) => Some(StoredMeshIndirect::TaskShader { payload_bytes }),
        _ => None,
    }
}

/// The store header's `maxComputeSharedMemorySize`, when every stored compute key's LDS-storage
/// word (the last) agrees with it.
fn stored_compute_shared_memory<'a>(
    header: u32,
    keys: impl Iterator<Item = &'a ProgramKey>,
) -> Option<u32> {
    let agrees = |s: &[u32]| match s {
        [_, _, _, _, lds_dwords, .., storage] if s.len() == 15 => {
            (*storage != 0) == (u64::from(*lds_dwords) * 4 > u64::from(header))
        }
        _ => false,
    };
    let mut compute = keys.filter(|key| key.stage == crate::derive::stage::COMPUTE);
    (header != 0 && compute.all(|key| agrees(&key.static_state))).then_some(header)
}

/// The recording host's format for Z16 with S8, as the stored graphics pipeline keys' depth /
/// stencil attachment formats (`formats`) show it: D16S8 only arises from Z16 with S8 on a
/// device that has it, D24S8 only from the fallback on one that has not (NVIDIA; Z32F never
/// takes D24S8). `None` when neither or both are stored (no Z16 stencil target, or programs
/// from different hosts); D32S8 cannot be told apart from Z32F with S8.
fn stored_z16_stencil_format(formats: &[i32]) -> Option<ash::vk::Format> {
    use ash::vk::Format as F;
    let has = |f: F| formats.contains(&f.as_raw());
    match (has(F::D16_UNORM_S8_UINT), has(F::D24_UNORM_S8_UINT)) {
        (true, false) => Some(F::D16_UNORM_S8_UINT),
        (false, true) => Some(F::D24_UNORM_S8_UINT),
        _ => None,
    }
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

    /// A mesh key: word 9 = `indirect`, no clip space, then the mesh words with `subgroup`.
    fn mesh(indirect: u32, subgroup: u32, lds: u32, max_vertices: u32) -> ProgramKey {
        let mut s = vec![0, 0, 0, 0, 32, 0, lds, 0, 0, indirect, 0];
        s.extend([64, 32, subgroup, lds, 0, 4, 3, 21, 63, max_vertices, 21, 0, 0, 0, 0]);
        key(stage::MESH, &s)
    }

    #[test]
    fn reads_the_graphics_size_only_from_agreeing_mesh_keys() {
        let vertex = key(stage::VERTEX, &[0; 12]);
        for size in [32, 64] {
            let a = mesh(0xffff, size, 0, 64);
            let b = mesh(0x3ffff, size, 512, 128);
            assert_eq!(
                stored_graphics_subgroup([&vertex, &a, &b].into_iter()),
                Some(size)
            );
        }
        let a = mesh(0xffff, 32, 0, 64);
        let b = mesh(0xffff, 64, 0, 64);
        assert_eq!(stored_graphics_subgroup([&a, &b].into_iter()), None);
        let broken = key(stage::MESH, &[0; 11]);
        assert_eq!(stored_graphics_subgroup([&a, &broken].into_iter()), None);
        assert_eq!(stored_graphics_subgroup([&vertex].into_iter()), None);
        assert_eq!(stored_graphics_subgroup([&mesh(0, 48, 0, 64)].into_iter()), None);
    }

    #[test]
    fn reads_the_indirect_mesh_path_from_mesh_keys() {
        let direct = mesh(0xffff, 64, 0, 64);
        // AMD (run-05 style): bit 17, the GPU parameter block
        let amd = mesh(0x3ffff, 64, 512, 64);
        assert_eq!(
            stored_mesh_indirect([&direct, &amd].into_iter()),
            Some(StoredMeshIndirect::ParameterBlock)
        );
        // task shaders: indirect without bit 17; the largest payload a key needed
        let small = mesh(0x1ffff, 32, 0, 64);
        let large = mesh(0x1ffff, 32, 1024, 128);
        assert_eq!(
            stored_mesh_indirect([&direct, &small, &large].into_iter()),
            Some(StoredMeshIndirect::TaskShader {
                payload_bytes: (1024 + 2 + 128 + 6) * 4
            })
        );
        // no indirect mesh key (or KYTY_MESH_INDIRECT_GPU=0), or both kinds: unknown
        assert_eq!(stored_mesh_indirect([&direct].into_iter()), None);
        assert_eq!(stored_mesh_indirect([&amd, &small].into_iter()), None);
        // indirect vertex keys say nothing about mesh draws
        let vertex = key(stage::VERTEX, &[0, 0, 0, 0, 32, 0, 0, 0, 0, 0x1ffff, 0, 0]);
        assert_eq!(stored_mesh_indirect([&vertex].into_iter()), None);
    }

    /// A compute key with `lds_dwords` and LDS-storage word `storage`.
    fn compute(lds_dwords: u32, storage: u32) -> ProgramKey {
        let mut s = vec![0, 64, 64, 1, lds_dwords, 0, 0];
        s.extend([64, 1, 1, 0, 1, 0, 0, storage]);
        key(stage::COMPUTE, &s)
    }

    #[test]
    fn takes_the_shared_memory_size_when_the_compute_keys_agree() {
        let small = compute(1024, 0);
        // 16384 dwords = 64 KiB: LDS storage on a 48 KiB device, not on a 64 KiB one
        let large_48 = compute(16384, 1);
        let large_64 = compute(16384, 0);
        let keys = [&small, &large_48];
        assert_eq!(stored_compute_shared_memory(49152, keys.into_iter()), Some(49152));
        assert_eq!(stored_compute_shared_memory(65536, keys.into_iter()), None);
        let keys = [&small, &large_64];
        assert_eq!(stored_compute_shared_memory(65536, keys.into_iter()), Some(65536));
        assert_eq!(stored_compute_shared_memory(49152, keys.into_iter()), None);
        assert_eq!(stored_compute_shared_memory(0, [&small].into_iter()), None);
        assert_eq!(
            stored_compute_shared_memory(49152, [&key(stage::COMPUTE, &[0; 7])].into_iter()),
            None
        );
        let pixel = key(stage::PIXEL, &[0; 3]);
        assert_eq!(stored_compute_shared_memory(49152, [&pixel].into_iter()), Some(49152));
    }

    #[test]
    fn stored_z16_stencil() {
        use ash::vk::Format as F;
        let raw = |fs: &[F]| fs.iter().map(|f| f.as_raw()).collect::<Vec<_>>();
        // RADV store: D16S8 beside D32 / D32S8 / no attachment.
        let radv = raw(&[F::UNDEFINED, F::D16_UNORM_S8_UINT, F::D32_SFLOAT_S8_UINT]);
        assert_eq!(stored_z16_stencil_format(&radv), Some(F::D16_UNORM_S8_UINT));
        // NVIDIA store: the fallback D24S8.
        let nv = raw(&[F::UNDEFINED, F::D24_UNORM_S8_UINT, F::D16_UNORM, F::D32_SFLOAT]);
        assert_eq!(stored_z16_stencil_format(&nv), Some(F::D24_UNORM_S8_UINT));
        // No Z16 stencil target, or both (programs from two hosts): undecided.
        assert_eq!(stored_z16_stencil_format(&raw(&[F::D32_SFLOAT_S8_UINT])), None);
        assert_eq!(stored_z16_stencil_format(&[]), None);
        let both = raw(&[F::D16_UNORM_S8_UINT, F::D24_UNORM_S8_UINT]);
        assert_eq!(stored_z16_stencil_format(&both), None);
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
        let store = Arc::new(Store::open(&sp)?);
        let info = store.info()?;
        let stamp = crate::walkcache::cache_stamp(&info, &sp);
        let mut by_hash = HashMap::default();
        let entry = |key, src| Entry {
            key,
            src,
            plan: OnceLock::new(),
            fast: OnceLock::new(),
            cached: OnceLock::new(),
            plan_queued: AtomicBool::new(false),
            lower_queued: AtomicBool::new(false),
        };
        let mut depth_formats = Vec::new();
        let mut layouts = HashMap::default();
        let mut store_modules: HashMap<u64, Vec<u64>> = HashMap::default();
        // SPIR-V words per record (the facts file entries are checked against the record the
        // store serves for the id).
        let mut spirv_words = Vec::with_capacity(info.record_count as usize);
        for i in 0..info.record_count {
            let r = store.record(i)?;
            spirv_words.push(r.spirv_words);
            if r.kind == RecordKind::Module {
                // Every stored module's facts are loaded once (a store without recipes, e.g. one
                // PSVI's live translations filled, would otherwise load the module for every
                // lookup); the record is the one the store serves for the id.
                if !layouts.contains_key(&r.module_id)
                    && let Ok(at) = store.find_module(r.module_id)
                {
                    let words = spirv_words.get(at as usize).copied().unwrap_or(r.spirv_words);
                    layouts.insert(r.module_id, FactsCell::new(Some((at, words))));
                }
                let ids = store_modules.entry(r.key.packed_hash()).or_default();
                if !ids.contains(&r.module_id) {
                    ids.push(r.module_id);
                }
            }
            if r.kind == RecordKind::Module && r.plan_size > 0 {
                by_hash
                    .entry(r.key.packed_hash())
                    .or_insert_with(|| entry(r.key, Source::Store(i)));
            } else if r.kind == RecordKind::GraphicsPipeline
                && let Ok(k) = psvi_pipeline::key::GraphicsPipelineKey::from_bytes(&r.pipeline_key)
            {
                for f in [k.rendering.depth_format, k.rendering.stencil_format] {
                    if !depth_formats.contains(&f) {
                        depth_formats.push(f);
                    }
                }
            }
        }
        let recipes = files::locate_recipes(&sp)
            .ok()
            .and_then(|p| Recipes::open(&p).ok())
            .map(Arc::new);
        let mut modules = HashMap::default();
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
                layouts
                    .entry(r.module_id)
                    .or_insert_with(|| FactsCell::new(None));
                if r.code.is_empty() || !r.input_info_usable {
                    continue;
                }
                recipe_progs
                    .entry(r.key.packed_hash())
                    .or_insert_with(|| (i, Arc::default()));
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
        // Stored modules' facts from the facts file (PSVI_MODULE_FACTS_FILE=0: not read).
        let loader_stats = Arc::new(crate::firstsight::LoaderStats::default());
        if let Some(st) = stamp
            && std::env::var("PSVI_MODULE_FACTS_FILE").as_deref() != Ok("0")
            && let Some(entries) = crate::factscache::read(&crate::factscache::path(&sp, st), st)
        {
            let mut n = 0u64;
            for e in entries {
                if let Some(cell) = layouts.get(&e.id)
                    && cell.record.is_some_and(|(_, words)| words == e.spirv_words)
                    && cell.facts.set(Some(e.facts)).is_ok()
                {
                    n += 1;
                }
            }
            loader_stats.facts_from_file.store(n, Ordering::Relaxed);
        }
        let plan_source = Arc::new(PlanSource {
            store: Arc::clone(&store),
            recipes: recipes.clone(),
            profile: info.profile,
            first_sight: Arc::default(),
        });
        Ok(Self {
            store,
            recipes,
            profile: info.profile,
            by_hash: Arc::new(by_hash),
            modules,
            layouts: Arc::new(layouts),
            store_modules,
            probed: Default::default(),
            live: crate::live::Live::default(),
            emitted: Arc::default(),
            recipe_progs,
            variants: None,
            plan_source,
            loader: None,
            loader_stats,
            walk_cache: stamp.and_then(|st| {
                (std::env::var("PSVI_WALK_CACHE").as_deref() != Ok("0"))
                    .then(|| {
                        crate::walkcache::WalkCache::open(
                            &crate::walkcache::cache_path(&sp, st),
                            st,
                        )
                    })
                    .flatten()
                    .map(Arc::new)
            }),
            walk_build: None,
            store_file: sp.clone(),
            store_stamp: stamp,
            stored_depth_formats: depth_formats,
            cache_hits: Default::default(),
            by_code,
            fg_first: Default::default(),
            fg_wait_ns: Default::default(),
            live_translate: std::env::var("PSVI_RESOLVE_LIVE_TRANSLATE").map_or(true, |v| v != "0"),
        })
    }

    /// Starts building the walk cache in the background from the plans loaded from now on and
    /// those of the programs translated live from now on (`crate::walkcache::LiveBuild`; off with
    /// `PSVI_WALK_CACHE=0` or `PSVI_WALK_CACHE_BUILD=0`, or without a store stamp). Returns the
    /// cache file it writes.
    pub fn start_walk_cache_build(&mut self) -> Option<std::path::PathBuf> {
        let off = |v: &str| std::env::var(v).as_deref() == Ok("0");
        if off("PSVI_WALK_CACHE") || off("PSVI_WALK_CACHE_BUILD") {
            return None;
        }
        let stamp = self.store_stamp?;
        let path = crate::walkcache::cache_path(&self.store_file, stamp);
        match crate::walkcache::LiveBuild::start(path.clone(), stamp, self.walk_cache.clone()) {
            Ok(b) => {
                let b = Arc::new(b);
                self.live.set_walk_sink(Some(Arc::clone(&b)));
                self.walk_build = Some(b);
            }
            Err(e) => {
                eprintln!("psvi-resolve: walk cache {} not built: {e}", path.display());
                return None;
            }
        }
        Some(path)
    }

    /// Appends the modules emitted live from now on to the shader store in the background
    /// ([`crate::storewrite`]), so the next run finds them there. Off with
    /// `PSVI_RESOLVE_LIVE_STORE=0`, and not started (`Err`: why) when this process's translator
    /// switches name another store file than the one read (its variant suffix), or when
    /// `KYTY_SHADER_CACHE_STAMP` names another translator than the store's keyed stamp: the
    /// reference would never read such modules from this file.
    pub fn start_live_store(&mut self) -> std::result::Result<(), String> {
        if std::env::var("PSVI_RESOLVE_LIVE_STORE").as_deref() == Ok("0") {
            return Err("off (PSVI_RESOLVE_LIVE_STORE=0)".into());
        }
        let variant = psvi_shader::store_variant().map_err(|e| e.to_string())?;
        let stem = self
            .store_file
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_default();
        let file_variant = files::split_variant(&stem).1;
        if variant != file_variant {
            return Err(format!(
                "the translator's code-generation switches name the store variant \"{variant}\", the store read is \"{file_variant}\""
            ));
        }
        let info = self.store.info().map_err(|e| e.to_string())?;
        if let Some(t) = std::env::var("KYTY_SHADER_CACHE_STAMP")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .filter(|&t| t != 0)
            && psvi_shader::keyed_stamp(t).is_ok_and(|k| k != info.keyed_stamp)
        {
            return Err(format!(
                "the store was written by another translator build (KYTY_SHADER_CACHE_STAMP={t})"
            ));
        }
        let sink = crate::storewrite::LiveStore::start(Arc::clone(&self.store), &self.store_file)
            .map_err(|e| e.to_string())?;
        self.live.set_store_sink(Some(Arc::new(sink)));
        Ok(())
    }

    /// The live store writer's counters (`None`: not writing).
    pub fn live_store_stats(&self) -> Option<&crate::storewrite::LiveStoreStats> {
        self.live.store_sink().map(|s| &*s.stats)
    }

    /// The live walk-cache builder's counters (`None`: not building).
    pub fn walk_build_stats(&self) -> Option<&crate::walkcache::LiveBuildStats> {
        self.walk_build.as_ref().map(|b| &*b.stats)
    }

    /// Startup notes about the shader store and the walk cache, for the live log: an empty
    /// store, a store written by another translator build (checked when
    /// `KYTY_SHADER_CACHE_STAMP` names the translator), and a missing or stale walk cache.
    /// Lines starting with "WARNING" mean ops will be refused or slow.
    pub fn startup_notes(&self) -> Vec<String> {
        let mut n = Vec::new();
        let file = self.store_file.display();
        match self.store.info() {
            Ok(i) if i.module_count == 0 => n.push(format!(
                "WARNING: the shader store {file} holds no modules ({} bytes; a translator change resets it). \
                 Every program is {}; until a program's translation is done its ops are refused \
                 (no_module= / no_program= on the PSVI-RENDER line).",
                i.file_size,
                if self.live_translate && self.live.store_sink().is_some() {
                    "translated live (slow first sights) and appended to the store for the next run"
                } else if self.live_translate {
                    "translated live, in memory only (slow first sights, nothing is written back)"
                } else {
                    "missing (PSVI_RESOLVE_LIVE_TRANSLATE=0): expect a black screen"
                }
            )),
            Ok(i) => {
                n.push(format!(
                    "shader store {file}: {} modules, {} programs with plans, keyed stamp {:#018x}",
                    i.module_count,
                    self.by_hash.len(),
                    i.keyed_stamp
                ));
                match std::env::var("KYTY_SHADER_CACHE_STAMP").ok().and_then(|v| v.trim().parse::<u64>().ok()) {
                    Some(t) if t != 0 => match psvi_shader::keyed_stamp(t) {
                        Ok(k) if k != i.keyed_stamp => n.push(format!(
                            "WARNING: the shader store {file} was written by another translator build \
                             (store keyed stamp {:#018x}, this translator with KYTY_SHADER_CACHE_STAMP={t}: {k:#018x}); \
                             its modules may not match what this build translates",
                            i.keyed_stamp
                        )),
                        _ => {}
                    },
                    _ => n.push(
                        "shader store stamp not checked against the translator (KYTY_SHADER_CACHE_STAMP unset)".into(),
                    ),
                }
            }
            Err(e) => n.push(format!("WARNING: shader store {file}: no header info ({e})")),
        }
        if self.live_translate
            && psvi_shader::version()
                .is_ok_and(|v| v.capabilities & psvi_shader::CAP_GRAPHICS_INPUT_INFO == 0)
        {
            n.push(
                "WARNING: the translator library is older than ABI 1.7 (no graphics input info): \
                 only compute programs are translated live, graphics stages the store lacks have no program"
                    .into(),
            );
        }
        match (self.store_stamp, &self.walk_cache) {
            _ if std::env::var("PSVI_WALK_CACHE").as_deref() == Ok("0") => {
                n.push("walk cache off (PSVI_WALK_CACHE=0)".into())
            }
            (None, _) => n.push("walk cache unavailable: the store has no stamp".into()),
            (Some(_), Some(c)) => n.push(format!(
                "walk cache: {} programs (used by the Rust walker)",
                c.len()
            )),
            (Some(st), None) => {
                let stale = crate::walkcache::stale_files(&self.store_file, st);
                n.push(format!(
                    "walk cache {} {}: first sights load the C plan (~10-40 ms each); {}",
                    crate::walkcache::cache_path(&self.store_file, st).display(),
                    if stale.is_empty() {
                        "missing".to_string()
                    } else {
                        format!("missing ({} stale file(s) of another translator/store beside it)", stale.len())
                    },
                    if self.walk_build.is_some() {
                        "it is built in the background from the plans loaded and written every minute and at exit"
                    } else {
                        "build it with walkcache_build"
                    }
                ));
            }
        }
        n
    }

    /// Background live translation on `threads` translator threads (0: off, the default;
    /// [`crate::live`]).
    pub fn set_live_background(&mut self, threads: usize) {
        self.live.set_background(threads);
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

    /// The registry of host-emitted modules' binding facts (the host keeps a clone and inserts
    /// what it emits; resolve reads it, [`Self::address_writes`]).
    pub fn emitted(&self) -> &Arc<crate::emitted::EmittedFacts> {
        &self.emitted
    }

    /// Whether module `id` stores through device addresses, from every record known now: the
    /// host-emitted modules ([`Self::emitted`]), then the live-emitted and stored ones
    /// ([`Self::facts`]). `None`: unknown (no record yet).
    pub fn address_writes(&self, id: u64) -> Option<bool> {
        self.emitted
            .address_writes(id)
            .or_else(|| self.facts(id).map(|f| f.address_writes))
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
        // The host facts the stored keys record. Recipes may include variants collected on a
        // different GPU.
        let keys = || {
            self.by_hash
                .values()
                .filter_map(|entry| matches!(entry.src, Source::Store(_)).then_some(&entry.key))
        };
        if let Some(size) = stored_compute_subgroup(keys()) {
            host.compute_subgroup_size = size;
        }
        if let Some(size) = stored_graphics_subgroup(keys()) {
            host.graphics_subgroup_size = size;
        }
        match stored_mesh_indirect(keys()) {
            Some(StoredMeshIndirect::ParameterBlock) => host.task_shader_usable = false,
            Some(StoredMeshIndirect::TaskShader { payload_bytes }) => {
                host.task_shader_usable = true;
                host.max_mesh_payload_and_shared_memory = host
                    .max_mesh_payload_and_shared_memory
                    .max(u32::try_from(payload_bytes).unwrap_or(u32::MAX));
            }
            None => {}
        }
        let header = self.store.info().map_or(0, |i| i.max_compute_shared_memory);
        if let Some(bytes) = stored_compute_shared_memory(header, keys()) {
            host.max_compute_shared_memory = bytes;
        }
        if let Some(f) = self.stored_z16_stencil_format() {
            host.z16_stencil_format = f;
        }
        host
    }

    /// The host format for Z16 with S8 the stored graphics pipeline keys record (`None`: they
    /// do not tell; the default D16S8 stays).
    pub fn stored_z16_stencil_format(&self) -> Option<ash::vk::Format> {
        stored_z16_stencil_format(&self.stored_depth_formats)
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
                self.plan_source.load(e, self.walk_build.as_deref())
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
                    self.plan_source
                        .first_sight
                        .note(3, t.elapsed().as_nanos() as u64);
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

    /// A program's first-sight work done ahead, on any thread: its plan (`recipe` false) or,
    /// when it has a recipe and live translation runs on the calling thread, the recipe's
    /// translation (`recipe` true: what [`Self::module_new_spec`] needs for a specialization
    /// the store has no module for). Both are once-cells keyed by the program: a later first
    /// sight finds them done, one at the same moment waits for this one.
    pub fn warm(&self, key_hash: u64, recipe: bool) {
        if !recipe {
            let _ = self.plan(key_hash);
            return;
        }
        if self.live_translate
            && !self.live.background()
            && let Some((i, cell)) = self.recipe_progs.get(&key_hash)
            && let Some(rc) = self.recipes.as_ref()
        {
            cell.program
                .get_or_init(|| translate_recipe(rc, *i, self.profile));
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
        self.plan_source.first_sight.get()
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
            start == expected_start(size, stage, window)
        })
    }

    /// [`Self::module_for`] with the selected module's facts (one facts lookup per candidate).
    /// [`Ready::Pending`] when a candidate before the first fitting one has facts still loading
    /// (the first-sight loader): the candidates are tried in their order, as FindModule does.
    pub fn module_and_facts(
        &self,
        key_hash: u64,
        stage: u32,
        window: (u32, u32),
        specialization_hash: u64,
    ) -> Ready<Option<(u64, Option<ModuleFacts>)>> {
        let Some(ids) = self.modules.get(&(key_hash, specialization_hash)) else {
            return Ready::Done(None);
        };
        let mut pending = false;
        for &id in ids {
            let f = match self.facts_ready(id) {
                Ready::Done(Some(f)) => f,
                Ready::Done(None) => continue,
                // (Every candidate's load is queued before answering.)
                Ready::Pending => {
                    pending = true;
                    continue;
                }
            };
            if f.push_start == expected_start(f.shader_data_dwords, stage, window) {
                return if pending {
                    Ready::Pending
                } else {
                    Ready::Done(Some((id, Some(f))))
                };
            }
        }
        if pending {
            Ready::Pending
        } else {
            Ready::Done(None)
        }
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
            self.plan_source.lower(e, plan)
        } else {
            None
        };
        Some((plan, f))
    }

    /// [`Self::plan_and_fast`] that never loads on the calling thread while the first-sight
    /// loader runs: a plan (or, with `fast`, a lowering) not loaded yet is queued on the loader
    /// ahead of its preload and answered [`Ready::Pending`]. Without the loader, as
    /// [`Self::plan_and_fast`].
    pub fn plan_and_fast_ready(
        &self,
        key_hash: u64,
        fast: bool,
    ) -> Ready<Option<PlanAndFast<'_>>> {
        let Some(loader) = &self.loader else {
            return Ready::Done(self.plan_and_fast(key_hash, fast));
        };
        let Some(e) = self.by_hash.get(&key_hash) else {
            return Ready::Done(None);
        };
        match e.plan.get() {
            None => {}
            Some(None) => return Ready::Done(None),
            Some(Some(plan)) if !fast => return Ready::Done(Some((plan, None))),
            Some(Some(plan)) => {
                if let Some(f) = e.fast.get() {
                    return Ready::Done(Some((plan, f.as_ref())));
                }
            }
        }
        self.queue_plan(loader, key_hash, e, fast);
        self.loader_stats.not_ready.fetch_add(1, Ordering::Relaxed);
        Ready::Pending
    }

    /// [`Self::plan`] that never loads on the calling thread while the first-sight loader runs
    /// (see [`Self::plan_and_fast_ready`]).
    pub fn plan_ready(&self, key_hash: u64) -> Ready<Option<&Arc<Plan>>> {
        match self.plan_and_fast_ready(key_hash, false) {
            Ready::Done(r) => Ready::Done(r.map(|(p, _)| p)),
            Ready::Pending => Ready::Pending,
        }
    }

    /// Queues the load of an entry's plan (and with `fast` its lowering) on the loader, once
    /// each, ahead of the preload.
    fn queue_plan(&self, loader: &crate::firstsight::Loader, key_hash: u64, e: &Entry, fast: bool) {
        let plan_loaded = e.plan.get().is_some();
        let want_plan = !plan_loaded && !e.plan_queued.swap(true, Ordering::AcqRel);
        let want_lower = fast && e.fast.get().is_none() && !e.lower_queued.swap(true, Ordering::AcqRel);
        if !want_plan && !want_lower {
            return;
        }
        let (map, src, stats) = (
            Arc::clone(&self.by_hash),
            Arc::clone(&self.plan_source),
            Arc::clone(&self.loader_stats),
        );
        let walk_build = self.walk_build.clone();
        loader.urgent(Box::new(move || {
            let Some(e) = map.get(&key_hash) else { return };
            let mut loaded = false;
            let plan = e.plan.get_or_init(|| {
                loaded = true;
                src.load(e, walk_build.as_deref())
            });
            if loaded {
                stats.plans.fetch_add(1, Ordering::Relaxed);
            }
            if want_lower && let Some(p) = plan {
                if e.fast.get().is_none() {
                    stats.lowered.fetch_add(1, Ordering::Relaxed);
                }
                src.lower(e, p);
            }
        }));
    }

    /// (push-data start, shader-data dwords) of a stored module.
    pub fn layout(&self, module_id: u64) -> Option<(u32, u32)> {
        self.facts(module_id)
            .map(|f| (f.push_start, f.shader_data_dwords))
    }

    /// Facts of a stored or live module (a stored module's from its compiled info, loaded once).
    /// While the first-sight loader runs, a stored module's facts that are not loaded yet are
    /// queued on it and answered `None` (unknown) here: [`Self::facts_ready`] tells the two
    /// apart.
    pub fn facts(&self, module_id: u64) -> Option<ModuleFacts> {
        self.facts_ready(module_id).done().flatten()
    }

    /// Facts of a stored or live module: [`Ready::Pending`] while the first-sight loader loads a
    /// stored module's facts (queued ahead of its preload by this call); without the loader the
    /// calling thread loads them (once).
    pub fn facts_ready(&self, module_id: u64) -> Ready<Option<ModuleFacts>> {
        // Every module of the store has a cell (`Self::open`): an id without one is live, a
        // call program or unknown.
        let Some(cell) = self.layouts.get(&module_id) else {
            return Ready::Done(self.live.facts(module_id));
        };
        if let Some(f) = cell.facts.get() {
            // A recipe lists the id but the store may lack the module: then the live emission
            // has it (the cached store answer stays `None`, the store read does not change).
            return Ready::Done(f.or_else(|| self.live.facts(module_id)));
        }
        // Emitted live under the same id: the same module (ids hash what the module is made of).
        if let Some(f) = self.live.facts(module_id) {
            return Ready::Done(Some(f));
        }
        let Some((index, _)) = cell.record else {
            return Ready::Done(None);
        };
        let Some(loader) = &self.loader else {
            return Ready::Done(*cell.facts.get_or_init(|| load_facts(&self.store, index)));
        };
        if !cell.queued.swap(true, Ordering::AcqRel) {
            let (map, store, stats) = (
                Arc::clone(&self.layouts),
                Arc::clone(&self.store),
                Arc::clone(&self.loader_stats),
            );
            loader.urgent(Box::new(move || {
                load_facts_job(&map, &store, &stats, module_id, index)
            }));
        }
        self.loader_stats.not_ready.fetch_add(1, Ordering::Relaxed);
        Ready::Pending
    }

    /// Starts the first-sight loader on `threads` threads (0: off; lookups load on the calling
    /// thread, as before): from now on a lookup of a stored module's facts, a stored program's
    /// plan or its lowering that is not loaded yet never loads on the calling thread; it is
    /// queued on the loader and answered "not ready" ([`Ready::Pending`]). With `preload`, the
    /// facts of every stored module the facts file did not have are preloaded behind those
    /// lookups, and the facts file is written when that pass loaded any (`crate::factscache`;
    /// not without a store stamp, or with `PSVI_MODULE_FACTS_FILE=0`). Returns (facts read from
    /// the file, facts queued for the preload).
    pub fn start_first_sight_loader(&mut self, threads: usize, preload: bool) -> (u64, usize) {
        let from_file = self.loader_stats.facts_from_file.load(Ordering::Relaxed);
        if threads == 0 {
            self.loader = None;
            return (from_file, 0);
        }
        let loader = crate::firstsight::Loader::start(threads, Arc::clone(&self.loader_stats));
        let mut missing: Vec<(u64, u32)> = self
            .layouts
            .iter()
            .filter(|_| preload)
            .filter(|(_, c)| c.facts.get().is_none())
            .filter_map(|(&id, c)| c.record.map(|(index, _)| (id, index)))
            .collect();
        // Store order: the file is read front to back.
        missing.sort_unstable_by_key(|&(_, index)| index);
        let n = missing.len();
        let file = self
            .store_stamp
            .filter(|_| std::env::var("PSVI_MODULE_FACTS_FILE").as_deref() != Ok("0"))
            .map(|st| (crate::factscache::path(&self.store_file, st), st));
        // The preload job that finishes last writes the facts file (the others may still be
        // loading when the last one is taken).
        let file = Arc::new(file);
        let remaining = Arc::new(std::sync::atomic::AtomicUsize::new(n));
        let mut jobs: Vec<Box<dyn FnOnce() + Send>> = Vec::with_capacity(n);
        for (id, index) in missing {
            let (map, store, stats) = (
                Arc::clone(&self.layouts),
                Arc::clone(&self.store),
                Arc::clone(&self.loader_stats),
            );
            let (file, remaining) = (Arc::clone(&file), Arc::clone(&remaining));
            jobs.push(Box::new(move || {
                load_facts_job(&map, &store, &stats, id, index);
                if remaining.fetch_sub(1, Ordering::AcqRel) == 1
                    && let Some((path, stamp)) = &*file
                {
                    write_facts_file(&map, &stats, path, *stamp);
                }
            }));
        }
        loader.preload(jobs);
        self.loader = Some(loader);
        (from_file, n)
    }

    /// The first-sight loader's counters and jobs still queued (`None`: not started).
    pub fn first_sight_loader(&self) -> Option<(&crate::firstsight::LoaderStats, usize)> {
        self.loader
            .as_ref()
            .map(|l| (&*self.loader_stats, l.pending()))
    }

    /// Where module `module_id` is known from (diagnostics for modules without facts): listed
    /// by a recipe, present in the store, emitted live.
    pub fn facts_origin(&self, module_id: u64) -> String {
        format!(
            "recipe-listed={} in-store={} live-emitted={}",
            self.layouts.contains_key(&module_id),
            self.store.find_module(module_id).is_ok(),
            self.live.facts(module_id).is_some()
        )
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

    /// [`crate::live::Live::preclassify_call`] when live translation is on (`false` otherwise).
    pub fn preclassify_call(&self, key: &ProgramKey) -> bool {
        self.live_translate && self.live.preclassify_call(key)
    }

    /// The module of a known program under a specialization for which FindModule found no
    /// compiled module (the reference compiles one then): a stored module with the key
    /// formula's id when the push-data start fits, else a module emitted live from the
    /// program's recipe translation (stages without a recipe whose derivation carries the live
    /// input, `live_input`: from the guest code, `input`). `None` when live translation is off or
    /// nothing could be emitted.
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
        live_input: bool,
        serial: bool,
    ) -> Option<(u64, Option<ModuleFacts>)> {
        if !self.live_translate {
            return None;
        }
        let k = key();
        let mk = (key_hash, specialization_hash, window.0, window.1);
        let probed = self
            .probed
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(&mk)
            .copied();
        let stored = match probed {
            Some(id) => id,
            None => match self.probe_store(key_hash, &k, stage, window, specialization) {
                Ready::Done(id) => {
                    self.probed
                        .write()
                        .unwrap_or_else(|e| e.into_inner())
                        .insert(mk, id);
                    id
                }
                // Facts the probe needs are loading (first-sight loader): not ready; nothing
                // is remembered.
                Ready::Pending => {
                    self.live.note_not_ready();
                    return None;
                }
            },
        };
        if let Some(id) = stored {
            self.live.note_store_probe();
            // (The probe accepted the module by its facts: they are loaded.)
            return Some((id, self.facts(id)));
        }
        let id = if let Some((i, cell)) = self.recipe_progs.get(&key_hash) {
            if cell.program.get().is_none() {
                let rc = self.recipes.as_ref()?;
                if self.live.background() {
                    // Background mode: the translator pool translates the recipe; not ready
                    // until then.
                    if !cell.queued.swap(true, std::sync::atomic::Ordering::AcqRel) {
                        let (rc, cell2, i) = (Arc::clone(rc), Arc::clone(cell), *i);
                        let (profile, c) = (self.profile, self.live.counters_handle());
                        let queued = self.live.spawn(Box::new(move || {
                            let t = std::time::Instant::now();
                            cell2
                                .program
                                .get_or_init(|| translate_recipe(&rc, i, profile));
                            c.recipe_job_done(t.elapsed().as_nanos() as u64);
                        }));
                        if !queued {
                            cell.program.get_or_init(|| None);
                        }
                    }
                    // Not ready: translated here while the inline budget allows (the pool job
                    // then finds it done).
                    if cell.program.get().is_none()
                        && self
                            .live
                            .try_inline(|| {
                                cell.program
                                    .get_or_init(|| translate_recipe(rc, *i, self.profile));
                            })
                            .is_none()
                    {
                        self.live.note_not_ready();
                        return None;
                    }
                } else {
                    cell.program
                        .get_or_init(|| translate_recipe(rc, *i, self.profile));
                }
            }
            cell.program.get()?.as_ref()?;
            self.live.module_of(
                key_hash,
                &k,
                cell,
                specialization,
                specialization_hash,
                window,
                self.profile,
                serial,
            )?
        } else if live_input {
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

    /// The stored module a FindModule miss resolves to: the key formula's id under each push-data
    /// start the stage's module can have (the window's begin or none, and every start of the
    /// program's stored modules: a pixel module's data sits at the window's end) whose module is
    /// in the store and takes its push data where this window puts it (as
    /// [`Self::module_and_facts`] selects). `None`: the reference would compile a new one.
    /// [`Ready::Pending`] while facts it needs are loading (first-sight loader; every missing
    /// one is queued by this call, so the next probe has them together).
    fn probe_store(
        &self,
        key_hash: u64,
        key: &ProgramKey,
        stage: u32,
        window: (u32, u32),
        specialization: &[u8],
    ) -> Ready<Option<u64>> {
        let mut starts = vec![window.0, u32::MAX];
        let ids = self
            .store_modules
            .get(&key_hash)
            .map_or(&[][..], Vec::as_slice);
        let mut pending = false;
        for &id in ids {
            match self.facts_ready(id) {
                Ready::Done(Some(f)) if !starts.contains(&f.push_start) => {
                    starts.push(f.push_start)
                }
                Ready::Done(_) => {}
                Ready::Pending => pending = true,
            }
        }
        if pending {
            return Ready::Pending;
        }
        for start in starts {
            let Ok(id) = key.module_id(start, specialization) else {
                continue;
            };
            if self.store.find_module(id).is_err() {
                continue;
            }
            let f = match self.facts_ready(id) {
                Ready::Done(Some(f)) => f,
                Ready::Done(None) => continue,
                Ready::Pending => return Ready::Pending,
            };
            if f.push_start == expected_start(f.shader_data_dwords, stage, window) {
                return Ready::Done(Some(id));
            }
        }
        Ready::Done(None)
    }

    /// Store probes remembered (diagnostics, tests).
    pub fn store_probes_cached(&self) -> usize {
        self.probed.read().unwrap_or_else(|e| e.into_inner()).len()
    }

    /// Push-data start of the stored module with this id (needed for module ids).
    pub fn push_start(&self, module_id: u64) -> Option<u32> {
        self.facts(module_id).map(|f| f.push_start)
    }
}

/// The push-data start `Window::StartFor` gives a module with `size` shader-data dwords in
/// `window` (the pixel stage takes the window's end; `u32::MAX`: none).
fn expected_start(size: u32, stage: u32, window: (u32, u32)) -> u32 {
    if size == 0 || size > window.1.saturating_sub(window.0) {
        u32::MAX
    } else if stage == 2 {
        window.1 - size
    } else {
        window.0
    }
}

/// A loader job: one stored module's facts.
fn load_facts_job(
    map: &HashMap<u64, FactsCell>,
    store: &Store,
    stats: &crate::firstsight::LoaderStats,
    id: u64,
    index: u32,
) {
    let Some(cell) = map.get(&id) else { return };
    let mut loaded = false;
    cell.facts.get_or_init(|| {
        loaded = true;
        load_facts(store, index)
    });
    if loaded {
        stats.facts_loaded.fetch_add(1, Ordering::Relaxed);
    }
}

/// A loader job: the facts file from every stored module's facts known now.
fn write_facts_file(
    map: &HashMap<u64, FactsCell>,
    stats: &crate::firstsight::LoaderStats,
    path: &Path,
    stamp: u64,
) {
    let mut entries: Vec<crate::factscache::Stored> = map
        .iter()
        .filter_map(|(&id, c)| {
            let (_, spirv_words) = c.record?;
            let facts = (*c.facts.get()?)?;
            Some(crate::factscache::Stored {
                id,
                spirv_words,
                facts,
            })
        })
        .collect();
    match crate::factscache::write(path, stamp, &mut entries) {
        Ok(()) => stats
            .facts_written
            .store(entries.len() as u64, Ordering::Relaxed),
        Err(e) => eprintln!(
            "psvi-resolve: module facts {} not written: {e}",
            path.display()
        ),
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
