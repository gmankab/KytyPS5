//! Program lookup: oracle program-key hash -> resource plan, from the warm shader store (plans
//! are stored with a program's first module record) or, when the store lacks the program, by
//! translating its recipe. Plans are loaded once and shared (`Plan` is `Sync`).

use crate::{Error, Result};
use psvi_shader::{HostProfile, Plan, ProgramKey, Recipes, RecordKind, Store, files};
use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, Mutex};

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
    by_hash: HashMap<u64, (ProgramKey, Source)>,
    plans: Mutex<HashMap<u64, Option<Arc<Plan>>>>,
    push: Mutex<HashMap<u64, Option<u32>>>,
    /// (program key hash, XXH3 of the serialized specialization) -> compiled module ids.
    modules: HashMap<(u64, u64), Vec<u64>>,
    /// Module id -> (push-data start, shader-data dwords) from the store's module info.
    layouts: Mutex<HashMap<u64, Option<ModuleFacts>>>,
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
        let sp = files::store_file(dir)
            .ok_or_else(|| Error::Input(format!("no .shaders under {}", dir.display())))?;
        let store = Store::open(&sp)?;
        let info = store.info()?;
        let mut by_hash = HashMap::new();
        for i in 0..info.record_count {
            let r = store.record(i)?;
            if r.kind == RecordKind::Module && r.plan_size > 0 {
                by_hash
                    .entry(r.key.packed_hash())
                    .or_insert((r.key, Source::Store(i)));
            }
        }
        let recipes = files::recipes_file(dir).and_then(|p| Recipes::open(&p).ok());
        let mut modules = HashMap::new();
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
                if r.code.is_empty() || !r.input_info_usable {
                    continue;
                }
                by_hash
                    .entry(r.key.packed_hash())
                    .or_insert((r.key.clone(), Source::Recipe(i)));
            }
        }
        Ok(Self {
            store,
            recipes,
            profile: info.profile,
            by_hash,
            plans: Mutex::new(HashMap::new()),
            push: Mutex::new(HashMap::new()),
            modules,
            layouts: Mutex::new(HashMap::new()),
        })
    }

    pub fn known_programs(&self) -> usize {
        self.by_hash.len()
    }

    /// Every known program key (store and recipes).
    pub fn keys(&self) -> impl Iterator<Item = &ProgramKey> + '_ {
        self.by_hash.values().map(|(k, _)| k)
    }

    /// The key with this packed hash, if known.
    pub fn get_key(&self, key_hash: u64) -> Option<&ProgramKey> {
        self.by_hash.get(&key_hash).map(|(k, _)| k)
    }

    pub fn store(&self) -> &Store {
        &self.store
    }

    /// The program with this oracle program-key hash, or `None` when neither store nor recipes
    /// know it (or loading failed).
    pub fn get(&self, key_hash: u64) -> Option<ProgramRef> {
        let (key, src) = self.by_hash.get(&key_hash)?;
        if let Some(p) = self.plans.lock().unwrap().get(&key_hash) {
            return p.clone().map(|plan| ProgramRef {
                key: key.clone(),
                plan,
                from_recipe: matches!(src, Source::Recipe(_)),
            });
        }
        let plan = match *src {
            Source::Store(i) => self.store.load_plan(i).ok(),
            Source::Recipe(i) => self
                .recipes
                .as_ref()
                .and_then(|rc| rc.get(i).ok())
                .and_then(|r| r.translate(self.profile).ok())
                .and_then(|p| p.plan().ok()),
        }
        .map(Arc::new);
        self.plans.lock().unwrap().insert(key_hash, plan.clone());
        plan.map(|plan| ProgramRef {
            key: key.clone(),
            plan,
            from_recipe: matches!(src, Source::Recipe(_)),
        })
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
        specialization: &[u8],
    ) -> Option<u64> {
        let ids = self
            .modules
            .get(&(key_hash, xxhash_rust::xxh3::xxh3_64(specialization)))?;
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

    /// (push-data start, shader-data dwords) of a stored module.
    pub fn layout(&self, module_id: u64) -> Option<(u32, u32)> {
        self.facts(module_id)
            .map(|f| (f.push_start, f.shader_data_dwords))
    }

    /// Facts of a stored module (from its compiled info; loaded once).
    pub fn facts(&self, module_id: u64) -> Option<ModuleFacts> {
        if let Some(v) = self.layouts.lock().unwrap().get(&module_id) {
            return *v;
        }
        let v = self
            .store
            .find_module(module_id)
            .ok()
            .and_then(|i| self.store.load_module(i).ok())
            .and_then(|m| m.info().ok())
            .map(|i| ModuleFacts {
                push_start: i.push_data_start_dword,
                shader_data_dwords: i.shader_data_dwords,
                device_address: i.info_flags & psvi_shader::INFO_USES_DEVICE_ADDRESS != 0,
                address_writes: i.has_address_writes != 0,
            });
        self.layouts.lock().unwrap().insert(module_id, v);
        v
    }

    /// Push-data start of the stored module with this id (needed for module ids).
    pub fn push_start(&self, module_id: u64) -> Option<u32> {
        if let Some(v) = self.push.lock().unwrap().get(&module_id) {
            return *v;
        }
        let v = self
            .store
            .find_module(module_id)
            .ok()
            .and_then(|i| self.store.load_module(i).ok())
            .and_then(|m| m.info().ok())
            .map(|i| i.push_data_start_dword);
        self.push.lock().unwrap().insert(module_id, v);
        v
    }
}
