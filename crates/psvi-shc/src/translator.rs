//! `psvi_host::ShaderTranslator` implementation backed by the pure-Rust `psvi-shc` compiler.
//!
//! GPL-2.0-only. Satisfies ARCHITECTURE §10:
//! - Implements `psvi_host::ShaderTranslator` using `psvi-ir` contract types (`BindAccess`).
//! - Zero `unsafe`, zero signal handlers, zero process-global state: every object lives in the
//!   translator instance behind opaque handles (`ProgramHandle`, `PlanHandle`, `ScratchHandle`).
//! - Reusable per-worker `WalkScratch` avoids hot-path allocations across draws.

use crate::{Program, TranslateInput, translate};
use psvi_host::translator::{
    Descriptor as HostDescriptor, EmittedModule as HostEmittedModule, PlanFacts, PlanHandle,
    ProgramHandle, ProgramKeyRef, ScratchHandle, ShaderTranslator, TranslateRequest, WalkRequest,
    WalkResult, WalkTable as HostWalkTable, program_key_hash,
};
use psvi_host::{GuestMemory, TranslateError};
use psvi_ir::resolved::BindAccess;
use psvi_shc_ir::{AccessFlags, ComputeMeta, DeviceAddressAccess, HostProfile, LayoutVersion, Stage};
use psvi_shc_plan::{GuestRead, ResourcePlan, WalkScratch};
use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use xxhash_rust::xxh3::Xxh3;

const MODULE_INFO_MAGIC: &[u8; 8] = b"PSVIMI01";

/// Serialized module metadata stored in [`psvi_host::EmittedModule::info`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModuleInfo {
    pub stage: Stage,
    pub layout: LayoutVersion,
    pub workgroup_size: [u32; 3],
    pub user_data_base: u32,
    pub user_data_count: u32,
    pub buffer_count: u32,
    pub image_count: u32,
    pub sampler_count: u32,
    pub sampled_pairs: Vec<(u32, u32)>,
    pub uses_device_address: bool,
    pub uses_shared_memory: bool,
    pub uses_subgroup_ops: bool,
}

impl ModuleInfo {
    pub fn to_bytes(&self) -> Result<Vec<u8>, TranslateError> {
        let mut out = Vec::with_capacity(64);
        out.extend_from_slice(MODULE_INFO_MAGIC);
        let body =
            postcard::to_stdvec(self).map_err(|e| TranslateError::Failed(e.to_string()))?;
        out.extend_from_slice(&body);
        Ok(out)
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, TranslateError> {
        if bytes.len() < MODULE_INFO_MAGIC.len()
            || &bytes[..MODULE_INFO_MAGIC.len()] != MODULE_INFO_MAGIC
        {
            return Err(TranslateError::Failed("invalid ModuleInfo header".into()));
        }
        postcard::from_bytes(&bytes[MODULE_INFO_MAGIC.len()..])
            .map_err(|e| TranslateError::Failed(e.to_string()))
    }
}

/// Pure-Rust implementation of [`psvi_host::ShaderTranslator`].
///
/// Can be plugged into PSVI anywhere a `&dyn ShaderTranslator` is accepted, side-by-side with the
/// C++ reference translator.
pub struct RustShaderTranslator {
    profile: HostProfile,
    next_id: AtomicU64,
    programs: RwLock<FxHashMap<u64, Arc<Program>>>,
    plans: RwLock<FxHashMap<u64, Arc<ResourcePlan>>>,
    scratches: Mutex<FxHashMap<u64, WalkScratch>>,
}

impl Default for RustShaderTranslator {
    fn default() -> Self {
        Self::new(HostProfile::default())
    }
}

impl RustShaderTranslator {
    /// Creates a new translator emitting SPIR-V for `profile` (Layout v0 or Layout v1).
    pub fn new(profile: HostProfile) -> Self {
        Self {
            profile,
            next_id: AtomicU64::new(1),
            programs: RwLock::new(FxHashMap::default()),
            plans: RwLock::new(FxHashMap::default()),
            scratches: Mutex::new(FxHashMap::default()),
        }
    }

    /// Returns the active [`HostProfile`] used during [`ShaderTranslator::emit`].
    pub fn profile(&self) -> &HostProfile {
        &self.profile
    }

    fn alloc_id(&self) -> u64 {
        self.next_id.fetch_add(1, Ordering::Relaxed)
    }
}

/// Adapts [`psvi_host::GuestMemory`] to [`psvi_shc_plan::GuestRead`] without unsafe code.
struct HostGuestReader<'a>(&'a dyn GuestMemory);

impl GuestRead for HostGuestReader<'_> {
    fn read_dwords(&self, address: u64, out: &mut [u32]) -> bool {
        let Some(byte_len) = out.len().checked_mul(4) else {
            return false;
        };
        let Ok(bytes) = self.0.view(address, byte_len) else {
            return false;
        };
        if bytes.len() != byte_len {
            return false;
        }
        for (dst, chunk) in out.iter_mut().zip(bytes.chunks_exact(4)) {
            *dst = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        }
        true
    }
}

fn map_stage(raw: u32) -> Result<Stage, TranslateError> {
    // Matches KytyPS5 / `kyty_shader.h` stage enum values:
    // 0 = CS, 1 = VS, 2 = PS (also accept 6 = LS/ES mapped to VS).
    match raw {
        0 => Ok(Stage::Compute),
        1 | 6 => Ok(Stage::Vertex),
        2 => Ok(Stage::Pixel),
        other => Err(TranslateError::Failed(format!(
            "unsupported shader stage id {other}"
        ))),
    }
}

fn decode_compute_meta(input_info: &[u8]) -> ComputeMeta {
    // If the caller supplied at least 12 bytes of compute input info (workgroup x/y/z), read them
    // when non-zero; otherwise fall back to safe defaults (64, 1, 1).
    if input_info.len() >= 16 {
        let x = u32::from_le_bytes([input_info[0], input_info[1], input_info[2], input_info[3]]);
        let y = u32::from_le_bytes([input_info[4], input_info[5], input_info[6], input_info[7]]);
        let z = u32::from_le_bytes([input_info[8], input_info[9], input_info[10], input_info[11]]);
        // each axis as given, 0 meaning 1 (reference spirvEmitterModule.cpp:912-918)
        let [x, y, z] = [x, y, z].map(|v| v.max(1));
        if x <= 1024 && y <= 1024 && z <= 1024 {
            return ComputeMeta {
                workgroup_size: [x, y, z],
                lds_size_dwords: u32::from_le_bytes([input_info[12], input_info[13], input_info[14], input_info[15]]),
                inputs: psvi_shc_ir::ComputeInputs::decode(input_info),
            };
        }
    }
    ComputeMeta::default()
}

fn map_access(a: AccessFlags) -> BindAccess {
    BindAccess {
        read: a.read,
        written: a.written,
        atomic: a.atomic,
    }
}

fn map_descriptor(d: psvi_shc_plan::Descriptor) -> HostDescriptor {
    HostDescriptor {
        dwords: d.dwords,
        dword_count: d.dword_count,
    }
}

fn compute_module_id(program_hash: u64, push_data_start: u32, specialization: &[u8]) -> u64 {
    let mut h = Xxh3::new();
    h.update(&program_hash.to_le_bytes());
    h.update(&push_data_start.to_le_bytes());
    h.update(specialization);
    h.digest()
}

impl ShaderTranslator for RustShaderTranslator {
    fn translate(&self, request: &TranslateRequest<'_>) -> Result<ProgramHandle, TranslateError> {
        let stage = map_stage(request.stage)?;
        let compute = if stage == Stage::Compute {
            decode_compute_meta(request.input_info)
        } else {
            ComputeMeta::default()
        };
        let input = TranslateInput {
            stage,
            code: request.code,
            user_data_base: request.user_data_base,
            user_data_count: request.user_data_count,
            wave_size: if request.wave_size == 0 {
                64
            } else {
                request.wave_size
            },
            shader_hash: request.shader_hash,
            compute,
            reference: Default::default(),
        };
        let program = translate(&input).map_err(|e| TranslateError::Failed(e.to_string()))?;
        let id = self.alloc_id();
        let mut map = self
            .programs
            .write()
            .map_err(|_| TranslateError::Failed("program table lock poisoned".into()))?;
        map.insert(id, Arc::new(program));
        Ok(ProgramHandle(id))
    }

    fn plan(&self, program: ProgramHandle) -> Result<PlanHandle, TranslateError> {
        let plan = {
            let map = self
                .programs
                .read()
                .map_err(|_| TranslateError::Failed("program table lock poisoned".into()))?;
            let prog = map
                .get(&program.0)
                .ok_or_else(|| TranslateError::Failed(format!("unknown program handle {}", program.0)))?;
            Arc::new(prog.plan().clone())
        };
        let id = self.alloc_id();
        let mut plans = self
            .plans
            .write()
            .map_err(|_| TranslateError::Failed("plan table lock poisoned".into()))?;
        plans.insert(id, plan);
        Ok(PlanHandle(id))
    }

    fn load_plan(&self, bytes: &[u8]) -> Result<PlanHandle, TranslateError> {
        let plan = ResourcePlan::from_bytes(bytes)
            .map_err(|e| TranslateError::Failed(e.to_string()))?;
        let id = self.alloc_id();
        let mut plans = self
            .plans
            .write()
            .map_err(|_| TranslateError::Failed("plan table lock poisoned".into()))?;
        plans.insert(id, Arc::new(plan));
        Ok(PlanHandle(id))
    }

    fn save_plan(&self, plan: PlanHandle) -> Result<Vec<u8>, TranslateError> {
        let plans = self
            .plans
            .read()
            .map_err(|_| TranslateError::Failed("plan table lock poisoned".into()))?;
        let p = plans
            .get(&plan.0)
            .ok_or_else(|| TranslateError::Failed(format!("unknown plan handle {}", plan.0)))?;
        p.to_bytes()
            .map_err(|e| TranslateError::Failed(e.to_string()))
    }

    fn plan_facts(&self, plan: PlanHandle) -> Result<PlanFacts, TranslateError> {
        let plans = self
            .plans
            .read()
            .map_err(|_| TranslateError::Failed("plan table lock poisoned".into()))?;
        let p = plans
            .get(&plan.0)
            .ok_or_else(|| TranslateError::Failed(format!("unknown plan handle {}", plan.0)))?;
        Ok(PlanFacts {
            buffers: p.buffer_access().into_iter().map(map_access).collect(),
            images: p.image_access().into_iter().map(map_access).collect(),
            uses_device_address: p.device_address_access != DeviceAddressAccess::None,
        })
    }

    fn new_scratch(&self) -> Result<ScratchHandle, TranslateError> {
        let id = self.alloc_id();
        let mut map = self
            .scratches
            .lock()
            .map_err(|_| TranslateError::Failed("scratch table lock poisoned".into()))?;
        map.insert(id, WalkScratch::new());
        Ok(ScratchHandle(id))
    }

    fn walk(
        &self,
        scratch: &mut ScratchHandle,
        plan: PlanHandle,
        request: &WalkRequest<'_>,
        out: &mut WalkResult,
    ) -> Result<(), TranslateError> {
        let plan_arc = {
            let plans = self
                .plans
                .read()
                .map_err(|_| TranslateError::Failed("plan table lock poisoned".into()))?;
            Arc::clone(
                plans
                    .get(&plan.0)
                    .ok_or_else(|| TranslateError::Failed(format!("unknown plan handle {}", plan.0)))?,
            )
        };

        let mut scratches = self
            .scratches
            .lock()
            .map_err(|_| TranslateError::Failed("scratch table lock poisoned".into()))?;
        let local_scratch = scratches
            .get_mut(&scratch.0)
            .ok_or_else(|| TranslateError::Failed(format!("unknown scratch handle {}", scratch.0)))?;

        let reader = request.memory.map(HostGuestReader);
        let reader_ref: Option<&dyn GuestRead> = reader.as_ref().map(|r| r as &dyn GuestRead);

        let summary = plan_arc
            .walk(request.user_data, reader_ref, local_scratch)
            .map_err(|e| TranslateError::Failed(e.to_string()))?;

        out.clear();
        out.buffers
            .extend(local_scratch.buffers.iter().copied().map(map_descriptor));
        out.images
            .extend(local_scratch.images.iter().copied().map(map_descriptor));
        out.samplers
            .extend(local_scratch.samplers.iter().copied().map(map_descriptor));
        out.tables
            .extend(local_scratch.tables.iter().map(|t| HostWalkTable {
                root_resource: t.root_resource,
                header_word: t.header_word,
                entries: t.entries.iter().copied().map(map_descriptor).collect(),
                class_index: t.class_index.clone(),
            }));
        out.specialization
            .extend_from_slice(&local_scratch.specialization);
        out.specialization_hash = summary.specialization_hash;
        out.walker_loads
            .extend_from_slice(&local_scratch.walker_loads);
        Ok(())
    }

    fn emit(
        &self,
        program: ProgramHandle,
        specialization: &[u8],
        push_window: (u32, u32),
    ) -> Result<HostEmittedModule, TranslateError> {
        let prog = {
            let map = self
                .programs
                .read()
                .map_err(|_| TranslateError::Failed("program table lock poisoned".into()))?;
            Arc::clone(map.get(&program.0).ok_or_else(|| {
                TranslateError::Failed(format!("unknown program handle {}", program.0))
            })?)
        };
        let emitted = prog
            .emit(&self.profile)
            .map_err(|e| TranslateError::Failed(e.to_string()))?;
        let ir = prog.ir();
        let info_blob = ModuleInfo {
            stage: ir.stage,
            layout: self.profile.layout,
            workgroup_size: ir.compute.workgroup_size,
            user_data_base: ir.user_data_base,
            user_data_count: ir.user_data_count,
            buffer_count: ir.resources.buffers.len() as u32,
            image_count: ir.resources.images.len() as u32,
            sampler_count: ir.resources.samplers.len() as u32,
            sampled_pairs: ir
                .resources
                .sampled_pairs
                .iter()
                .map(|&(i, s)| (i.0, s.0))
                .collect(),
            uses_device_address: ir.resources.device_address_access != DeviceAddressAccess::None,
            uses_shared_memory: ir.resources.uses_shared_memory,
            uses_subgroup_ops: ir.resources.uses_subgroup_ops,
        }
        .to_bytes()?;
        let module_id = compute_module_id(ir.shader_hash, push_window.0, specialization);
        Ok(HostEmittedModule {
            module_id,
            spirv: emitted.spirv,
            info: info_blob,
            specialization: specialization.to_vec(),
        })
    }

    fn program_key_hash(&self, key: &ProgramKeyRef<'_>) -> u64 {
        program_key_hash(key)
    }

    fn module_id(
        &self,
        key: &ProgramKeyRef<'_>,
        push_data_start: u32,
        specialization: &[u8],
    ) -> Result<u64, TranslateError> {
        let kh = program_key_hash(key);
        Ok(compute_module_id(kh, push_data_start, specialization))
    }

    fn release_program(&self, program: ProgramHandle) {
        if let Ok(mut map) = self.programs.write() {
            map.remove(&program.0);
        }
    }

    fn release_plan(&self, plan: PlanHandle) {
        if let Ok(mut map) = self.plans.write() {
            map.remove(&plan.0);
        }
    }

    fn release_scratch(&self, scratch: ScratchHandle) {
        if let Ok(mut map) = self.scratches.lock() {
            map.remove(&scratch.0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use psvi_host::FlatGuestMemory;

    #[test]
    fn shader_translator_trait_end_to_end() {
        let t = RustShaderTranslator::default();
        let dyn_t: &dyn ShaderTranslator = &t;

        // Compute shader (RDNA2 SMEM 0xF4 prefix):
        // s_load_dwordx4 s[4:7], s[0:1], 0x0; s_buffer_load_dword s8, s[4:7], 0x0;
        // v_mov_b32 v1, s8; buffer_store_dword v1, off, s[4:7], 0; s_endpgm
        // (the loaded value is stored: a dead load creates no resource, as in the reference)
        let code: [u32; 8] = [
            0xF408_0100,
            0xFA00_0000,
            0xF420_0202,
            0xFA00_0000,
            0x7E02_0208,
            0xE070_0000,
            0x8001_0100,
            0xBF81_0000,
        ];
        let req = TranslateRequest {
            stage: 0,
            code: &code,
            back_code: &[],
            input_info: &[],
            user_data: &[],
            user_data_count: 4,
            user_data_base: 0,
            wave_size: 64,
            shader_hash: 0x1234_5678,
            static_state: &[],
        };
        let prog = dyn_t.translate(&req).expect("translate");
        let plan = dyn_t.plan(prog).expect("plan");

        let saved = dyn_t.save_plan(plan).expect("save_plan");
        let loaded = dyn_t.load_plan(&saved).expect("load_plan");

        let facts = dyn_t.plan_facts(loaded).expect("plan_facts");
        assert_eq!(facts.buffers.len(), 1);
        assert!(facts.buffers[0].read);
        assert!(facts.buffers[0].written);
        assert!(!facts.uses_device_address);

        // Guest memory with a 4-dword buffer descriptor at 0x2000.
        let mut bytes = Vec::new();
        for w in [0x0004_0000u32, 0x0000_0000, 0x0000_1000, 0x0002_0000] {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        let mem = FlatGuestMemory {
            base: 0x2000,
            bytes,
        };
        let mut scratch = dyn_t.new_scratch().expect("new_scratch");
        let mut out = WalkResult::default();
        let walk_req = WalkRequest {
            flags: 0,
            user_data: &[0x2000, 0, 0, 0],
            shader_base: 0,
            memory: Some(&mem),
            workgroup_counts: Some([1, 1, 1]),
            indirect_args_address: 0,
            image_heap: None,
            heap_rows: None,
        };
        dyn_t
            .walk(&mut scratch, loaded, &walk_req, &mut out)
            .expect("walk");
        assert_eq!(out.buffers.len(), 1);
        assert_eq!(out.buffers[0].dwords[0], 0x0004_0000);
        assert_eq!(out.buffers[0].dword_count, 4);

        let emitted = dyn_t
            .emit(prog, &out.specialization, (0, 16))
            .expect("emit");
        assert_eq!(emitted.spirv[0], 0x0723_0203);
        assert_ne!(emitted.module_id, 0);
        let info = ModuleInfo::from_bytes(&emitted.info).expect("ModuleInfo");
        assert_eq!(info.buffer_count, 1);
        assert!(!info.uses_device_address);

        let key = ProgramKeyRef {
            stage: 0,
            user_data_count: 4,
            hash: 0x1234_5678,
            static_state: &[],
        };
        assert_eq!(dyn_t.program_key_hash(&key), program_key_hash(&key));
        assert!(dyn_t.module_id(&key, 0, &out.specialization).is_ok());

        dyn_t.release_scratch(scratch);
        dyn_t.release_plan(loaded);
        dyn_t.release_plan(plan);
        dyn_t.release_program(prog);
    }
}
