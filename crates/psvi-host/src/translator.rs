//! The shader translator as a host interface (ARCHITECTURE §10, REVIEW-1 B3).
//!
//! The translator installs a signal handler and keeps process-global state, so it lives in the
//! long-lived host process (the replay server, KytyPS5 through `psvi-ffi`), never in the
//! reloadable backend. The backend and its stages reach it only through [`ShaderTranslator`].
//! The trait is shaped after `psvi-shader`'s safe wrapper: translate -> program, the program's
//! resource plan (or a plan loaded from the store), a walk of the plan per draw with a
//! per-thread scratch, emit of a module under a specialization, and the key helpers.
//!
//! Objects the translator owns are named by opaque handles ([`ProgramHandle`], [`PlanHandle`],
//! [`ScratchHandle`]) that the host maps to its own objects; [`ShaderTranslator::release`]
//! frees them. Outputs are copied into caller-owned buffers ([`WalkResult`],
//! [`EmittedModule`]), so nothing borrowed from the host crosses the reload boundary.
//!
//! Callback inputs of a walk (guest memory, the image heap, heap rows) are trait objects of
//! this crate. Guest memory for the walker must be readable at its guest address: see
//! [`crate::GuestMapping`].

use crate::{GuestMemory, TranslateError};
use psvi_ir::resolved::BindAccess;

/// A translated program (guest code under one register-derived static state).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ProgramHandle(pub u64);

/// A resource plan (from a program, or loaded from the store).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PlanHandle(pub u64);

/// A walk scratch. Not `Clone`: one per worker thread; `&mut` gives the exclusivity the
/// translator's per-thread scratch needs.
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct ScratchHandle(pub u64);

/// The program key (`ProgramKey` of the translator).
#[derive(Clone, Copy, Debug)]
pub struct ProgramKeyRef<'a> {
    pub stage: u32,
    pub user_data_count: u32,
    pub hash: u64,
    pub static_state: &'a [u32],
}

/// Inputs of one translation (`TranslateInput` of the translator).
#[derive(Clone, Copy, Debug)]
pub struct TranslateRequest<'a> {
    pub stage: u32,
    pub code: &'a [u32],
    pub back_code: &'a [u32],
    /// Raw bytes of the stage input-info struct.
    pub input_info: &'a [u8],
    pub user_data: &'a [u32],
    pub user_data_count: u32,
    pub user_data_base: u32,
    pub wave_size: u32,
    pub shader_hash: u64,
    pub static_state: &'a [u32],
}

/// Facts of a plan the resolve stage needs without walking.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PlanFacts {
    pub buffers: Vec<BindAccess>,
    pub images: Vec<BindAccess>,
    /// The module reaches guest memory through device addresses (page table).
    pub uses_device_address: bool,
}

/// A descriptor as the walker reports it (`dword_count` 4 or 8).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Descriptor {
    pub dwords: [u32; 8],
    pub dword_count: u32,
}

/// An image-heap acquisition request of the walker.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HeapRequest {
    pub base: u64,
    pub size: u64,
    pub step: u64,
    pub first: u64,
    pub count: u64,
    pub root_image: u32,
    pub root_key: u32,
}

/// Answer to a [`HeapRequest`]: the table's slots, count and kinds.
#[derive(Clone, Copy, Debug)]
pub struct HeapView<'a> {
    pub slots: u64,
    pub slot_count: u32,
    pub kinds: &'a [Descriptor],
}

/// The image heap as the walker sees it (implemented by the resolve stage).
pub trait ImageHeap: Sync {
    fn acquire(&self, request: &HeapRequest) -> Option<HeapView<'_>>;
}

/// Heap rows (descriptor-pool rows) as the walker sees them.
pub trait HeapRows: Sync {
    /// `(first row, rows)` for `count` rows of `source` of `shader`.
    fn acquire(&self, shader: u64, source: u32, count: u64) -> Option<(u32, &[u32])>;
}

/// Inputs of one walk.
#[derive(Clone, Copy)]
pub struct WalkRequest<'a> {
    pub flags: u32,
    pub user_data: &'a [u32],
    pub shader_base: u64,
    /// Guest memory; must report [`crate::GuestMapping::AtGuestAddress`] for the walker to
    /// read it directly, otherwise the host copies through `read`.
    pub memory: Option<&'a dyn GuestMemory>,
    pub workgroup_counts: Option<[u32; 3]>,
    pub indirect_args_address: u64,
    pub image_heap: Option<&'a dyn ImageHeap>,
    pub heap_rows: Option<&'a dyn HeapRows>,
}

/// One indirect table the walk read.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct WalkTable {
    pub root_resource: u32,
    pub header_word: u32,
    pub entries: Vec<Descriptor>,
    pub class_index: Vec<u32>,
}

/// Outputs of one walk, copied into caller-owned buffers (reused between walks: `clear`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct WalkResult {
    pub buffers: Vec<Descriptor>,
    pub images: Vec<Descriptor>,
    pub samplers: Vec<Descriptor>,
    pub flattened_srt: Vec<u32>,
    pub tables: Vec<WalkTable>,
    /// Serialized ResourceSpecialization (module selection).
    pub specialization: Vec<u8>,
    pub specialization_hash: u64,
    /// Guest addresses the walker loaded (record-reads mode).
    pub walker_loads: Vec<u64>,
}

impl WalkResult {
    pub fn clear(&mut self) {
        self.buffers.clear();
        self.images.clear();
        self.samplers.clear();
        self.flattened_srt.clear();
        self.tables.clear();
        self.specialization.clear();
        self.specialization_hash = 0;
        self.walker_loads.clear();
    }
}

/// A module emitted under a specialization.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct EmittedModule {
    pub module_id: u64,
    pub spirv: Vec<u32>,
    /// The translator's module info blob (binding layout etc.).
    pub info: Vec<u8>,
    pub specialization: Vec<u8>,
}

/// The shader translator (implemented by the host process; object-safe).
pub trait ShaderTranslator: Send + Sync {
    /// Translates guest code to a program.
    fn translate(&self, request: &TranslateRequest<'_>) -> Result<ProgramHandle, TranslateError>;
    /// The resource plan of a program.
    fn plan(&self, program: ProgramHandle) -> Result<PlanHandle, TranslateError>;
    /// A plan from its serialized form (the store's plan records).
    fn load_plan(&self, bytes: &[u8]) -> Result<PlanHandle, TranslateError>;
    /// The serialized form of a plan.
    fn save_plan(&self, plan: PlanHandle) -> Result<Vec<u8>, TranslateError>;
    /// What a plan accesses (without walking).
    fn plan_facts(&self, plan: PlanHandle) -> Result<PlanFacts, TranslateError>;
    /// A walk scratch for the calling worker thread.
    fn new_scratch(&self) -> Result<ScratchHandle, TranslateError>;
    /// Walks `plan` with `request`; results replace the contents of `out`.
    fn walk(
        &self,
        scratch: &mut ScratchHandle,
        plan: PlanHandle,
        request: &WalkRequest<'_>,
        out: &mut WalkResult,
    ) -> Result<(), TranslateError>;
    /// Emits the module of `program` under `specialization` with push-data window
    /// `(start dword, dwords)`.
    fn emit(
        &self,
        program: ProgramHandle,
        specialization: &[u8],
        push_window: (u32, u32),
    ) -> Result<EmittedModule, TranslateError>;
    /// The oracle's program key hash (pure; no translator state).
    fn program_key_hash(&self, key: &ProgramKeyRef<'_>) -> u64;
    /// The module id of a program key under a specialization and push-data start.
    fn module_id(
        &self,
        key: &ProgramKeyRef<'_>,
        push_data_start: u32,
        specialization: &[u8],
    ) -> Result<u64, TranslateError>;
    /// Frees a program (handles of released objects must not be used again).
    fn release_program(&self, program: ProgramHandle);
    fn release_plan(&self, plan: PlanHandle);
    fn release_scratch(&self, scratch: ScratchHandle);
}

/// A translator that is not available (tests, scan-only hosts): every call fails with
/// [`TranslateError::Unavailable`].
#[derive(Clone, Copy, Debug, Default)]
pub struct NoTranslator;

impl ShaderTranslator for NoTranslator {
    fn translate(&self, _: &TranslateRequest<'_>) -> Result<ProgramHandle, TranslateError> {
        Err(TranslateError::Unavailable)
    }
    fn plan(&self, _: ProgramHandle) -> Result<PlanHandle, TranslateError> {
        Err(TranslateError::Unavailable)
    }
    fn load_plan(&self, _: &[u8]) -> Result<PlanHandle, TranslateError> {
        Err(TranslateError::Unavailable)
    }
    fn save_plan(&self, _: PlanHandle) -> Result<Vec<u8>, TranslateError> {
        Err(TranslateError::Unavailable)
    }
    fn plan_facts(&self, _: PlanHandle) -> Result<PlanFacts, TranslateError> {
        Err(TranslateError::Unavailable)
    }
    fn new_scratch(&self) -> Result<ScratchHandle, TranslateError> {
        Err(TranslateError::Unavailable)
    }
    fn walk(
        &self,
        _: &mut ScratchHandle,
        _: PlanHandle,
        _: &WalkRequest<'_>,
        _: &mut WalkResult,
    ) -> Result<(), TranslateError> {
        Err(TranslateError::Unavailable)
    }
    fn emit(
        &self,
        _: ProgramHandle,
        _: &[u8],
        _: (u32, u32),
    ) -> Result<EmittedModule, TranslateError> {
        Err(TranslateError::Unavailable)
    }
    fn program_key_hash(&self, key: &ProgramKeyRef<'_>) -> u64 {
        program_key_hash(key)
    }
    fn module_id(&self, _: &ProgramKeyRef<'_>, _: u32, _: &[u8]) -> Result<u64, TranslateError> {
        Err(TranslateError::Unavailable)
    }
    fn release_program(&self, _: ProgramHandle) {}
    fn release_plan(&self, _: PlanHandle) {}
    fn release_scratch(&self, _: ScratchHandle) {}
}

/// The oracle's program key hash: XXH3-64 over the packed little-endian
/// `{u32 stage, u64 hash, u32 user_data_count, u32 static_state[n]}` (same definition as
/// `psvi_shader::ProgramKey::packed_hash`).
pub fn program_key_hash(key: &ProgramKeyRef<'_>) -> u64 {
    let mut h = xxhash_rust::xxh3::Xxh3::new();
    h.update(&key.stage.to_le_bytes());
    h.update(&key.hash.to_le_bytes());
    h.update(&key.user_data_count.to_le_bytes());
    for w in key.static_state {
        h.update(&w.to_le_bytes());
    }
    h.digest()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn translator_is_object_safe_and_key_hash_matches_packed_form() {
        let t: &dyn ShaderTranslator = &NoTranslator;
        let k = ProgramKeyRef {
            stage: 3,
            user_data_count: 8,
            hash: 0x1122_3344_5566_7788,
            static_state: &[1, 2, 3],
        };
        let mut b = Vec::new();
        b.extend_from_slice(&3u32.to_le_bytes());
        b.extend_from_slice(&0x1122_3344_5566_7788u64.to_le_bytes());
        b.extend_from_slice(&8u32.to_le_bytes());
        for w in [1u32, 2, 3] {
            b.extend_from_slice(&w.to_le_bytes());
        }
        assert_eq!(t.program_key_hash(&k), xxhash_rust::xxh3::xxh3_64(&b));
        assert_eq!(t.new_scratch(), Err(TranslateError::Unavailable));
    }
}
