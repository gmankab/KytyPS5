//! Front door for the pure-Rust PSVI shader compiler (`psvi-shc`).
//!
//! GPL-2.0-only. Mirrors the shape of `psvi-shader` (`translate`, `Program`, `Plan` save/load,
//! `WalkScratch`, `walk`, `emit`, `ProgramKey`) so PSVI can switch between the C++ reference and
//! the Rust compiler by configuration or run both side-by-side (ARCHITECTURE §10).

#![forbid(unsafe_code)]

pub mod translator;

pub use psvi_shc_decode as decode;
pub use psvi_shc_ir as ir;
pub use psvi_shc_plan as plan;
pub use psvi_shc_spirv as spirv;
pub use psvi_shc_translate as translate;
pub use translator::{ModuleInfo, RustShaderTranslator};

use psvi_shc_decode::decode_program;
use psvi_shc_ir::{
    AccessFlags, ComputeMeta, DeviceAddressAccess, HostProfile, IrProgram, LayoutVersion,
    SafeReason, Stage,
};
use psvi_shc_plan::{Descriptor, GuestRead, PlanError, ResourcePlan, WalkScratch, WalkSummary};
use psvi_shc_spirv::{EmittedModule, emit_spirv, verify_spirv_structure};
use psvi_shc_translate::{TranslateConfig, translate_program};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use xxhash_rust::xxh3::xxh3_64;

/// Compiler selection mode for side-by-side validation and gradual rollout.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CompilerMode {
    /// Use the pure-Rust `psvi-shc` compiler only.
    RustOnly,
    /// Use the pure-Rust compiler and fall back to the C++ reference (`psvi-shader`) on
    /// unsupported constructs when the reference library is linked.
    #[default]
    RustWithFallback,
    /// Use the C++ reference (`psvi-shader`) only.
    ReferenceOnly,
}

/// Unified error type for the shader compiler front door.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum Error {
    #[error("safe-lane fallback required: {0}")]
    SafeFallback(#[from] SafeReason),
    #[error("plan error: {0}")]
    Plan(#[from] PlanError),
    #[error("invalid argument: {0}")]
    Argument(String),
    #[error("reference compiler unavailable (stub build)")]
    ReferenceUnavailable,
}

/// Program key matching `psvi_shader::ProgramKey` (`XXH3_64` packed layout).
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ProgramKey {
    pub stage: u32,
    pub user_data_count: u32,
    pub hash: u64,
    pub static_state: Vec<u32>,
}

impl ProgramKey {
    /// Identical to `psvi_shader::ProgramKey::packed_hash`.
    pub fn packed_hash(&self) -> u64 {
        let mut b = Vec::with_capacity(16 + 4 * self.static_state.len());
        b.extend_from_slice(&self.stage.to_le_bytes());
        b.extend_from_slice(&self.hash.to_le_bytes());
        b.extend_from_slice(&self.user_data_count.to_le_bytes());
        for w in &self.static_state {
            b.extend_from_slice(&w.to_le_bytes());
        }
        xxh3_64(&b)
    }

    /// Converts to the reference wrapper's [`psvi_shader::ProgramKey`].
    pub fn to_reference(&self) -> psvi_shader::ProgramKey {
        psvi_shader::ProgramKey {
            stage: self.stage,
            user_data_count: self.user_data_count,
            hash: self.hash,
            static_state: self.static_state.clone(),
        }
    }
}

/// Inputs for translating one guest shader program.
#[derive(Clone, Copy, Debug)]
pub struct TranslateInput<'a> {
    pub stage: Stage,
    pub code: &'a [u32],
    pub user_data_base: u32,
    pub user_data_count: u32,
    pub wave_size: u32,
    pub shader_hash: u64,
    pub compute: ComputeMeta,
    /// The remaining inputs the reference translator receives for the same module (recipe
    /// fields). Carried so callers pass exactly the reference's inputs; see
    /// [`ReferenceInputs::unconsumed`] for what this compiler does not use yet.
    pub reference: ReferenceInputs<'a>,
}

/// Recipe inputs of the reference translator beyond the ones `psvi-shc` consumes today.
#[derive(Clone, Copy, Debug, Default)]
pub struct ReferenceInputs<'a> {
    /// Second half of a merged stage (empty if none).
    pub back_code: &'a [u32],
    /// The stage's register-derived input-info blob (reference struct bytes).
    pub input_info: &'a [u8],
    /// Serialized specialization (descriptor-field facts the reference module is specialised on).
    pub specialization: &'a [u8],
    /// Push-constant window `[begin, end)` in dwords no earlier stage has taken.
    pub push_window: [u32; 2],
    /// Where the module's resources come from (SHC6).
    pub resources: ResourceSource<'a>,
}

/// Where a module's resource lists and each memory operation's resource come from (SHC6).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ResourceSource<'a> {
    /// This compiler's own resource discovery (the long-term path: cheap walk plans need the
    /// compiler to control how resources are reached).
    #[default]
    Own,
    /// The reference translator's resource plan for this program (the bytes of
    /// `kyty_shader_plan_serialize`): every guest memory instruction takes the resource the
    /// reference tracked for it, so the resource lists are the reference's by construction
    /// (`psvi_shc_ir::refplan`). Makes compilation depend on the reference library's output
    /// (once per program, not per draw).
    ReferencePlan(&'a [u8]),
}

/// Decodes the reference plan bytes into the IR's plain data (`psvi_walk::old::decode`, the
/// store format's `IoPlan`, ResourceMaterialization.cpp:2634-2645).
pub fn reference_resources(plan: &[u8]) -> Result<psvi_shc_ir::refplan::ReferenceResources, Error> {
    use psvi_shc_ir::refplan::{RefBuffer, RefImage, RefMemoryEntry, RefSampler, ReferenceResources};
    let p = psvi_walk::old::decode::decode(plan).map_err(|e| Error::Argument(format!("reference plan: {e}")))?;
    Ok(ReferenceResources {
        entries: p
            .memory_info
            .iter()
            .map(|m| RefMemoryEntry {
                kind: m.kind,
                resource: m.words[0],
                sampler: m.words[1],
                offset: m.words[2],
                secondary_offset: m.words[3],
                dmask: m.words[4],
                data_bits: m.words[6],
                component_index: m.words[7],
                image_sample_flags: m.words[11],
                typed: m.flags[2],
                formatted: m.flags[3],
                idxen: m.flags[7],
                offen: m.flags[8],
                planning_only: m.flags[10],
            })
            .collect(),
        // BufferResource bools (ShaderIR.h:199-206): read, written, atomic, formatted, scalar,
        // live, raw, heap_rows
        buffers: p
            .buffers
            .iter()
            .map(|b| RefBuffer { read: b.b[0], written: b.b[1], atomic: b.b[2], formatted: b.b[3], scalar: b.b[4], live: b.b[5] })
            .collect(),
        // ImageResource (ShaderIR.h:225-246): class 2 = Storage (ValueOpcodes.h:23); bools read,
        // written, atomic, atomic64, unfiltered_access_only, sample_access_only, depth_compare,
        // skip_degamma, cube, r128, heap, clamp_half_float
        images: p
            .images
            .iter()
            .map(|i| RefImage {
                storage: i.resource_class == 2,
                dimension: i.dimension,
                mip_dynamic: i.mip_mode == 1,
                read: i.b[0],
                written: i.b[1],
                atomic: i.b[2],
                depth_compare: i.b[6],
                cube: i.b[8],
                r128: i.b[9],
            })
            .collect(),
        // SamplerResource bools (ShaderIR.h:423-426): force_point_filtering, depth_compare,
        // integer_border, gather_lod
        samplers: p.samplers.iter().map(|s| RefSampler { depth_compare: s.b[1] }).collect(),
        sampled_pairs: p.sampled_pairs.iter().map(|q| (q[0], q[1])).collect(),
        // SrtRead (ShaderIR.h:894-899): the kept read (its MemoryFlags: index | pc << 32,
        // ValueOpcodes.h:63-67) and its slot
        srt_reads: p
            .srt_reads
            .iter()
            .filter_map(|&(v, slot)| match v {
                psvi_walk::old::decode::Val::Inst(k) => p.insts.get(k as usize).map(|i| (i.flags as u32, slot)),
                _ => None,
            })
            .collect(),
        srt_words: p.srt_reads.len() as u32,
        // SHC7: the root's indirect descriptor (DescriptorSource::IndirectDescriptor): the key
        // forms of ResourceTracking.cpp:628-662
        image_tables: p.images.iter().map(|i| table_facts(&p, i.source)).collect(),
        sampler_tables: p.samplers.iter().map(|s| table_facts(&p, s.source)).collect(),
    })
}

fn table_facts(p: &psvi_walk::old::decode::Plan, source: u32) -> Option<psvi_shc_ir::indirect::TableFacts> {
    let ind = p.descriptor_sources.get(source as usize)?.indirect.as_ref()?;
    let table = p.descriptor_sources.get(ind.table_source as usize)?;
    Some(psvi_shc_ir::indirect::TableFacts {
        address_table: table.dword_count == 2,
        table_offset: ind.table_offset,
        table_stride: ind.table_stride,
        // the key is the table read's offset when the tracker kept the read (`table_read`): no
        // selector key, or the V# heap branch that keeps it (table_scalar,
        // ResourceTracking.cpp:4201-4207); selector keys of other tables are not derived
        read_offset_key: !ind.indexed && ind.pointer_table.is_none() && (ind.selector.is_none() || ind.table_scalar),
    })
}

impl ReferenceInputs<'_> {
    /// Names of the inputs that are present but not consumed by this compiler yet (honest
    /// accounting for the corpus meter).
    pub fn unconsumed(&self) -> Vec<&'static str> {
        let mut v = Vec::new();
        if !self.back_code.is_empty() {
            v.push("back_code");
        }
        v
    }
}

/// A translated Rust shader program (`Send + Sync`, immutable after creation).
#[derive(Clone, Debug)]
pub struct Program {
    ir: IrProgram,
    plan: ResourcePlan,
}

impl Program {
    /// Returns the immutable compiled [`ResourcePlan`].
    pub fn plan(&self) -> &ResourcePlan {
        &self.plan
    }

    /// Returns the underlying analyzed [`IrProgram`].
    pub fn ir(&self) -> &IrProgram {
        &self.ir
    }

    /// BVH walk loops lowered to inline ray queries ([`TranslateOptions::ray_query_walks`]).
    pub fn ray_query_walks(&self) -> u32 {
        self.ir.ray_query_count
    }

    /// Buffer access flags in walk order.
    pub fn buffer_access(&self) -> Vec<AccessFlags> {
        self.plan.buffer_access()
    }

    /// Image access flags in walk order.
    pub fn image_access(&self) -> Vec<AccessFlags> {
        self.plan.image_access()
    }

    /// Device address access classification.
    pub fn device_address_access(&self) -> DeviceAddressAccess {
        self.ir.resources.device_address_access
    }

    /// Emits SPIR-V 1.5 under `profile` (Layout v0 or v1).
    pub fn emit(&self, profile: &HostProfile) -> Result<EmittedModule, Error> {
        let module = emit_spirv(&self.ir, profile)?;
        verify_spirv_structure(&module.spirv).map_err(SafeReason::SpirvEmit)?;
        Ok(module)
    }
}

/// Translates guest machine code into a compiled [`Program`] (decode -> CFG -> SSA IR -> opt -> plan).
pub fn translate(input: &TranslateInput<'_>) -> Result<Program, Error> {
    translate_with(input, psvi_shc_ir::ModeSemantics::Reference)
}

/// Opt-in compile passes beyond the reference's translation (all off by default).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TranslateOptions {
    /// Lower recognised flat direct BVH walk loops to inline ray queries (`SPV_KHR_ray_query`,
    /// `psvi_shc_ir::ray_query::lower_bvh_walks`, task shc-rt-ray-query-step3). Off: the walks
    /// stay software loops around `BvhIntersectRay`, as the reference translates them.
    pub ray_query_walks: bool,
}

/// [`translate`] with the given MODE semantics.
pub fn translate_with(input: &TranslateInput<'_>, mode: psvi_shc_ir::ModeSemantics) -> Result<Program, Error> {
    translate_with_options(input, mode, TranslateOptions::default())
}

/// [`translate_with`] with opt-in passes ([`TranslateOptions`]).
pub fn translate_with_options(
    input: &TranslateInput<'_>,
    mode: psvi_shc_ir::ModeSemantics,
    options: TranslateOptions,
) -> Result<Program, Error> {
    let decoded =
        decode_program(input.code).map_err(|e| SafeReason::DecodeError(e.to_string()))?;
    let mut cfg = TranslateConfig {
        stage: input.stage,
        shader_hash: input.shader_hash,
        wave_size: input.wave_size,
        user_data_base: input.user_data_base,
        user_data_count: input.user_data_count,
        compute: input.compute,
        run_optimizations: true,
        mesh: None,
        mode,
        keep_scalar_reads_split: matches!(input.reference.resources, ResourceSource::ReferencePlan(_)),
    };
    if input.stage == Stage::Mesh {
        // mesh stage (SHCMESH): the launch facts live in the vertex input info; the workgroup
        // and its LDS come from them (reference ShaderWorkgroupInput for Mesh)
        let m = psvi_shc_ir::MeshInputInfo::parse(input.reference.input_info)
            .ok_or(SafeReason::UnsupportedStage(Stage::Mesh))?;
        cfg.compute = ComputeMeta { workgroup_size: m.threads.map(|t| t.max(1)), lds_size_dwords: m.lds_size_dwords, ..ComputeMeta::default() };
        cfg.mesh = Some(m);
    }
    let mut ir = translate_program(&decoded, &cfg)?;
    let mut plan_refs = None;
    if let ResourceSource::ReferencePlan(bytes) = input.reference.resources {
        let refs = reference_resources(bytes)?;
        let fetch = matches!(input.stage, Stage::Vertex | Stage::Mesh);
        let pcs = psvi_shc_ir::refplan::pair_entries(&decoded, &refs.entries, fetch)
            .map_err(|e| SafeReason::ResourceDiscovery(format!("reference plan: {e}")))?;
        // slots first: a read the reference planned names no buffer
        psvi_shc_ir::refplan::apply_srt(&mut ir, &refs, &pcs)?;
        psvi_shc_ir::refplan::apply(&mut ir, &refs, &pcs)?;
        // reads the reference planned are slot reads now: their address / descriptor
        // computations are dead (and must not count as user-data uses of the shader data)
        // a descriptor read from memory is the walker's (the reference's descriptor source
        // reads it per draw): its load does not stay in the module and does not make its buffer
        // live (ShaderInfoCollection.cpp:296-315 sees only the instructions left after
        // materialization)
        for b in &mut ir.blocks {
            b.insts.retain(|i| !matches!(i.op, psvi_shc_ir::IrOp::DescriptorUse(_)));
        }
        psvi_shc_ir::opt::eliminate_dead_code(&mut ir);
        psvi_shc_ir::opt::propagate_uniformity(&mut ir);
        psvi_shc_ir::opt::recompute_device_address_access(&mut ir);
        plan_refs = Some(refs);
    }
    ir.push_window = input.reference.push_window;
    if input.stage == Stage::Pixel {
        // SHCBIND: interpolator mapping and render-target classes for the stage interface
        ir.pixel = psvi_shc_ir::pixel::PixelInputInfo::parse(input.reference.input_info);
    }
    if input.stage == Stage::Vertex {
        // LDS_SIZE of the GS stage a non-NGG vertex shader runs on (shader.h:163), which sizes the
        // per-invocation array (spirvEmitterMemoryHelpers.cpp:313-314)
        ir.vertex = psvi_shc_ir::vertex::VertexInputInfo::parse(input.reference.input_info);
    }
    // buffer strides (and later image kinds) by the reference's resource index
    ir.specialization = psvi_shc_ir::spec::Specialization::decode(input.reference.specialization);
    if ir.specialization.is_none() {
        ir.gaps.insert("specialization not decodable".into());
    }
    // SHC7: heap / descriptor-table roots and the key of every operation on one (README
    // "Image heap: IR contract for the emitter")
    psvi_shc_ir::indirect::fill_indirect(&mut ir);
    let tables = |l: Option<&Vec<Option<psvi_shc_ir::indirect::TableFacts>>>, r: u32| l.and_then(|l| l.get(r as usize).copied().flatten());
    let missing = psvi_shc_ir::indirect::materialize_keys(
        &mut ir,
        &|r| tables(plan_refs.as_ref().map(|p| &p.image_tables), r),
        &|r| tables(plan_refs.as_ref().map(|p| &p.sampler_tables), r),
    );
    if missing != 0 {
        ir.gaps.insert("indirect image/sampler key not derived (IR)".into());
    }
    if options.ray_query_walks {
        // after every IR change the walk recognition relies on, before the final cleanup and the
        // resource plan (the lowered walk no longer reads the BVH through BvhIntersectRay)
        psvi_shc_ir::ray_query::lower_bvh_walks(&mut ir);
    }
    psvi_shc_ir::opt::eliminate_dead_code(&mut ir);
    psvi_shc_ir::opt::propagate_uniformity(&mut ir);
    let plan = ResourcePlan::from_ir(&ir);
    Ok(Program { ir, plan })
}

/// Serializes a [`ResourcePlan`] to bytes for on-disk caching.
pub fn save_plan(plan: &ResourcePlan) -> Result<Vec<u8>, Error> {
    Ok(plan.to_bytes()?)
}

/// Deserializes a cached [`ResourcePlan`] from bytes.
pub fn load_plan(bytes: &[u8]) -> Result<ResourcePlan, Error> {
    Ok(ResourcePlan::from_bytes(bytes)?)
}

/// Executes a thread-safe, lock-free per-draw resource walk.
pub fn walk(
    plan: &ResourcePlan,
    user_data: &[u32],
    memory: Option<&dyn GuestRead>,
    scratch: &mut WalkScratch,
) -> Result<WalkSummary, Error> {
    Ok(plan.walk(user_data, memory, scratch)?)
}

/// Side-by-side corpus coverage & fallback report (ARCHITECTURE §10).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CoverageReport {
    pub total: usize,
    pub compiled_rust: usize,
    pub fallback_to_reference: usize,
    pub failure_reasons: BTreeMap<String, usize>,
    pub total_guest_instructions: u64,
    pub total_spirv_instructions: u64,
}

impl CoverageReport {
    pub fn record_success(&mut self, guest_insts: u32, spirv_insts: usize) {
        self.total += 1;
        self.compiled_rust += 1;
        self.total_guest_instructions += u64::from(guest_insts);
        self.total_spirv_instructions += spirv_insts as u64;
    }

    pub fn record_fallback(&mut self, reason: &SafeReason) {
        self.total += 1;
        self.fallback_to_reference += 1;
        *self.failure_reasons.entry(reason.to_string()).or_insert(0) += 1;
    }

    /// Instruction ratio (emitted SPIR-V ops / guest instructions).
    pub fn instruction_ratio(&self) -> f64 {
        if self.total_guest_instructions == 0 {
            0.0
        } else {
            self.total_spirv_instructions as f64 / self.total_guest_instructions as f64
        }
    }
}

/// Convenience compiler driver holding profile, mode, and optional reference availability.
#[derive(Clone, Debug)]
pub struct ShaderCompiler {
    pub mode: CompilerMode,
    pub profile: HostProfile,
    /// MODE-dependent float semantics (default: the reference's)
    pub semantics: psvi_shc_ir::ModeSemantics,
    /// Opt-in passes (default: none; [`TranslateOptions`])
    pub options: TranslateOptions,
}

impl Default for ShaderCompiler {
    fn default() -> Self {
        Self {
            mode: CompilerMode::RustWithFallback,
            profile: HostProfile::default(),
            semantics: psvi_shc_ir::ModeSemantics::Reference,
            options: TranslateOptions::default(),
        }
    }
}

impl ShaderCompiler {
    pub fn with_layout(layout: LayoutVersion) -> Self {
        Self {
            mode: CompilerMode::RustWithFallback,
            profile: HostProfile {
                layout,
                ..HostProfile::default()
            },
            semantics: psvi_shc_ir::ModeSemantics::Reference,
            options: TranslateOptions::default(),
        }
    }

    /// Whether the C++ reference library (`psvi-shader`) is linked in this build.
    pub const fn reference_available(&self) -> bool {
        psvi_shader::available()
    }

    /// Compiles a shader end-to-end (translate + emit SPIR-V) according to `self.mode`.
    pub fn compile(&self, input: &TranslateInput<'_>) -> Result<(Program, EmittedModule), Error> {
        if self.mode == CompilerMode::ReferenceOnly {
            return Err(Error::ReferenceUnavailable);
        }
        let prog = translate_with_options(input, self.semantics, self.options)?;
        let module = prog.emit(&self.profile)?;
        Ok((prog, module))
    }

    /// Helper to compare a resolved descriptor slice against a reference slice.
    pub fn descriptors_match(rust_descs: &[Descriptor], ref_descs: &[psvi_shader::Descriptor]) -> bool {
        if rust_descs.len() != ref_descs.len() {
            return false;
        }
        rust_descs
            .iter()
            .zip(ref_descs.iter())
            .all(|(a, b)| a.dword_count == b.dword_count && a.dwords == b.dwords)
    }
}
