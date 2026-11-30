//! Pure-Rust SPIR-V 1.5 emitter for PSVI (`psvi-shc-spirv`).
//!
//! GPL-2.0-only. Supports:
//! - **Layout v0** (`LayoutVersion::V0`): matches `crates/psvi-pipeline/src/layout.rs` (set 0 fixed
//!   58-kind bindings, 128-byte push constant block, page-table BDA).
//! - **Layout v1** (`LayoutVersion::V1`): separate read-only (`NonWritable`) vs read-write buffer
//!   bindings, direct `PhysicalStorageBuffer` device addresses, wide vector constant loads.

#![forbid(unsafe_code)]

pub mod builder;
pub mod legalize;
pub mod images; // image/sampler declarations and operations (SHCBIND)
pub mod heap; // image heap (bindless texture table) declarations and lowering
pub mod mesh; // mesh/primitive stage (SHCMESH)
pub mod page_table; // inline + wave-hoisted Layout v0 BDA page-table lookup

use builder::{SPIRV_MAGIC, SpirvBuilder, builtin, cap, deco, exec_mode, exec_model, glsl, op, storage};
use psvi_shc_ir::{
    AtomicOp, BlockId, DeviceAddressAccess, F64Cmp, F64Op, HostProfile, IrOp, IrProgram, IrTerminator, LayoutVersion,
    PixelInputInfo, SafeReason, Stage, ValueId,
};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Number of binding kinds per stage group (mirrors `psvi-pipeline::layout::BINDING_KIND_COUNT`).
pub const BINDING_KIND_COUNT: usize = 58;
pub const KIND_BUFFERS: u32 = 0;
pub const KIND_SAMPLERS: u32 = 51;
pub const KIND_BDA_PAGETABLE: u32 = 53;
/// Fault and BDA write bitmap buffer (reference `DescriptorBindingKind::FaultBuffer`, ShaderIR.h:517).
pub const KIND_FAULT_BUFFER: u32 = 54;
/// Shader data (user data + buffer offsets/sizes/strides) when it does not fit the push window.
pub const KIND_SHADER_DATA: u32 = 56;
/// Flattened SRT words (reference `DescriptorBindingKind::FlattenedSrt`, ShaderIR.h:518).
pub const KIND_FLATTENED_SRT: u32 = 55;
pub const PUSH_DWORDS: u32 = 32;

/// Native set-0 binding index matching `psvi_pipeline::layout::native_binding`.
pub const fn native_binding(stage: Stage, kind: u32) -> u32 {
    kind + stage.binding_group() * BINDING_KIND_COUNT as u32
}

/// Emitted SPIR-V module and layout metadata matching `psvi_pipeline::layout::ModuleFacts`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EmittedModule {
    pub spirv: Vec<u32>,
    pub stage: Stage,
    pub shader_hash: u64,
    pub wave_size: u32,
    pub layout_version: LayoutVersion,
    pub descriptor_counts: Vec<u32>,
    pub descriptor_mask: u64,
    pub info_flags: u64,
    pub push_data_start_dword: u32,
    pub spirv_instruction_count: usize,
    /// Shader-data dwords (user data, buffer offsets/sizes/strides; reference
    /// `Bindings::ShaderDataDwords`, ShaderIR.h:672-687) and where the buffer offsets start.
    #[serde(default)]
    pub shader_data_dwords: u32,
    #[serde(default)]
    pub memory_offset_dword: u32,
    /// where the dispatch thread extent would start (= `memory_offset_dword` when not used)
    #[serde(default)]
    pub dispatch_thread_dword: u32,
    /// where ray-query context 64-bit addresses start in shader data (spirvEmitterModule.cpp:296-300)
    #[serde(default)]
    pub ray_query_dword: u32,
    /// Places where the module does not compute what the reference computes (see
    /// `IrProgram::gaps`; the translator's and the emitter's, merged).
    #[serde(default)]
    pub gaps: Vec<String>,
}

/// Emits SPIR-V 1.5 binary from an [`IrProgram`] under `profile`.
/// Guest V_MIN/V_MAX_F32: a NaN source gives the other source (src0 when both are NaN), -0 is
/// below +0, and the result is always the exact bits of one source (reference EmitMinMaxF32,
/// spirvEmitterAluHelpers.cpp:96-113). GLSL FMin/FMax are undefined for NaN operands.
#[allow(clippy::too_many_arguments)]
fn emit_guest_min_max(
    b: &mut SpirvBuilder,
    ty_f32: u32,
    ty_u32: u32,
    ty_bool: u32,
    c0: u32,
    c_abs: u32,
    lhs: u32,
    rhs: u32,
    max: bool,
) -> u32 {
    let un = |b: &mut SpirvBuilder, opc: u16, ty: u32, a: u32| {
        let id = b.alloc_id();
        SpirvBuilder::emit_into(&mut b.functions, opc, &[ty, id, a]);
        id
    };
    let lb = un(b, op::BITCAST, ty_u32, lhs);
    let rb = un(b, op::BITCAST, ty_u32, rhs);
    let bin = |b: &mut SpirvBuilder, opc: u16, ty: u32, x: u32, y: u32| {
        let id = b.alloc_id();
        SpirvBuilder::emit_into(&mut b.functions, opc, &[ty, id, x, y]);
        id
    };
    let either = bin(b, op::BITWISE_OR, ty_u32, lb, rb);
    let mag = bin(b, op::BITWISE_AND, ty_u32, either, c_abs);
    let both_zero = bin(b, op::I_EQUAL, ty_bool, mag, c0);
    let zero_bits = if max { bin(b, op::BITWISE_AND, ty_u32, lb, rb) } else { either };
    let keep = bin(b, if max { op::F_ORD_GREATER_THAN_EQUAL } else { op::F_ORD_LESS_THAN }, ty_bool, lhs, rhs);
    let sel = |b: &mut SpirvBuilder, ty: u32, c: u32, t: u32, f: u32| {
        let id = b.alloc_id();
        SpirvBuilder::emit_into(&mut b.functions, op::SELECT, &[ty, id, c, t, f]);
        id
    };
    let ordered = sel(b, ty_u32, keep, lb, rb);
    let numeric = sel(b, ty_u32, both_zero, zero_bits, ordered);
    let rnan = {
        let id = b.alloc_id();
        SpirvBuilder::emit_into(&mut b.functions, op::IS_NAN, &[ty_bool, id, rhs]);
        id
    };
    let bits = sel(b, ty_u32, rnan, lb, numeric);
    let id = b.alloc_id();
    SpirvBuilder::emit_into(&mut b.functions, op::BITCAST, &[ty_f32, id, bits]);
    id
}

/// Guest flush-to-zero that the translator emulates around the inputs of V_RCP / V_RSQ /
/// V_SQRT / V_LOG: `select(|a| < FLT_MIN, a * 0, a)` (EmitFlushF32DenormToSignedZero,
/// spirvEmitterAluHelpers.cpp:163-175; the callers, spirvEmitterAlu.cpp:355-388). With a device
/// that flushes 32-bit denormals natively ([`HostProfile::denorm_flush_to_zero`]) the
/// `DenormFlushToZero` execution mode does the same, so these instructions are not emitted.
/// Returns, per instruction not to emit, the value that replaces it (`None`: no result needed).
fn denorm_flush_elisions(ir: &IrProgram) -> HashMap<ValueId, Option<ValueId>> {
    let mut defs: HashMap<ValueId, &IrOp> = HashMap::new();
    let mut uses: HashMap<ValueId, u32> = HashMap::new();
    for blk in &ir.blocks {
        for i in &blk.insts {
            defs.insert(i.id, &i.op);
            i.op.for_each_operand(|v| *uses.entry(v).or_insert(0) += 1);
        }
        if let IrTerminator::CondBranch { cond, .. } = &blk.terminator {
            *uses.entry(*cond).or_insert(0) += 1;
        }
    }
    // a helper used by anything else stays
    let elide = |out: &mut HashMap<ValueId, Option<ValueId>>, v: ValueId| {
        if uses.get(&v).copied().unwrap_or(0) == 1 {
            out.entry(v).or_insert(None);
        }
    };
    let mut out = HashMap::new();
    let mut seen: std::collections::HashSet<ValueId> = std::collections::HashSet::new();
    for blk in &ir.blocks {
        for i in &blk.insts {
            if let Some((source, helpers)) = denorm_flush_source(&i.op, &defs, &uses, &seen) {
                out.insert(i.id, Some(source));
                for h in helpers {
                    elide(&mut out, h);
                }
            }
            seen.insert(i.id);
        }
    }
    out
}

fn is_f32_const(defs: &HashMap<ValueId, &IrOp>, v: &ValueId, bits: u32) -> bool {
    matches!(defs.get(v), Some(IrOp::ConstF32(b)) if *b == bits)
}

/// The source `a` of one flush-to-zero emulation in `op` and the helper values it alone uses:
/// `select(|a| < FLT_MIN, a * 0, a)` with every helper referenced once.
fn denorm_flush_source(
    op: &IrOp,
    defs: &HashMap<ValueId, &IrOp>,
    uses: &HashMap<ValueId, u32>,
    seen: &std::collections::HashSet<ValueId>,
) -> Option<(ValueId, [ValueId; 5])> {
    let IrOp::Select { cond, if_true, if_false } = op else { return None };
    let (IrOp::FCmpLt(mag, min), IrOp::FMul(x, y)) = (defs.get(cond)?, defs.get(if_true)?) else {
        return None;
    };
    let IrOp::FAbs(a) = defs.get(mag)? else { return None };
    let zero = if x == a { y } else if y == a { x } else { return None };
    let flush = if_false == a
        && seen.contains(a)
        && is_f32_const(defs, min, 0x0080_0000)
        && is_f32_const(defs, zero, 0)
        && uses.get(cond).copied() == Some(1)
        && uses.get(if_true).copied() == Some(1);
    flush.then_some((*a, [*cond, *if_true, *mag, *min, *zero]))
}

pub fn emit_spirv(ir: &IrProgram, profile: &HostProfile) -> Result<EmittedModule, SafeReason> {
    if ir.stage == Stage::Mesh {
        return mesh::emit(ir, profile); // mesh stage (SHCMESH)
    }
    let model = match ir.stage {
        Stage::Compute => exec_model::GL_COMPUTE,
        Stage::Vertex | Stage::Local => exec_model::VERTEX,
        Stage::Pixel => exec_model::FRAGMENT,
        other => return Err(SafeReason::UnsupportedStage(other)),
    };

    let mut b = SpirvBuilder::new();
    b.capability(cap::SHADER);
    // SHCWAVE: a guest wave64 compute program on a 32-lane host subgroup runs as two 32-lane
    // halves inside each host invocation (reference lane_count 2, SpirvEmitter.cpp:45-48): every
    // IR instruction is emitted once per half with its own values; see `halves_order`.
    let halves = ir.stage == Stage::Compute && ir.wave_size == 64 && ir.host_subgroup_size == 32;
    if halves {
        // spirvEmitterModule.cpp:857-867
        b.capability(cap::GROUP_NON_UNIFORM);
        b.capability(cap::GROUP_NON_UNIFORM_BALLOT);
    }
    if ir.resources.uses_subgroup_ops {
        b.capability(cap::GROUP_NON_UNIFORM);
        b.capability(cap::GROUP_NON_UNIFORM_BALLOT);
        b.capability(cap::GROUP_NON_UNIFORM_SHUFFLE);
    }
    let uses_image_query = ir.blocks.iter().any(|blk| {
        blk.insts
            .iter()
            .any(|i| matches!(i.op, IrOp::ImageQuerySize { .. } | IrOp::ImageQueryLod { .. }))
    });
    if uses_image_query {
        b.capability(cap::IMAGE_QUERY);
    }
    // the MinLod image operand of a clamped sample in the implicit/grad/bias shape
    // (spirvEmitterImage.cpp:1310-1317); the explicit-lod shape folds the clamp into the
    // operand instead and needs no capability
    let uses_min_lod = ir.blocks.iter().flat_map(|blk| blk.insts.iter()).any(|i| {
        matches!(&i.op, IrOp::ImageSample { clamp: Some(_), lod, grad, .. }
            if !(grad.is_empty() && (lod.is_some() || ir.stage != Stage::Pixel)))
    });
    if uses_min_lod {
        b.capability(cap::MIN_LOD);
    }
    // horizontal gathers read the four constant x offsets through ConstOffsets, which needs
    // the extended-gather capability (HorizontalOffsets, spirvEmitterImage.cpp:361-373)
    let uses_horizontal_gather = ir
        .blocks
        .iter()
        .flat_map(|blk| blk.insts.iter())
        .any(|i| matches!(&i.op, IrOp::ImageGather4 { horizontal: true, .. }));
    if uses_horizontal_gather {
        b.capability(cap::IMAGE_GATHER_EXTENDED);
    }
    // SHCBIND: per-vertex pixel inputs need the barycentric extension
    // (spirvEmitterModule.cpp:944-945)
    let uses_per_vertex = ir.stage == Stage::Pixel
        && ir.pixel.is_some_and(|p| (0..p.input_num).any(|a| p.per_vertex(a)));
    if uses_per_vertex {
        b.capability(cap::FRAGMENT_BARYCENTRIC_KHR);
        b.extension("SPV_KHR_fragment_shader_barycentric");
    }
    // SHC7: 64-bit LDS atomics read the workgroup array through a second, u64 view
    // (SharedAtomicCmpSwap64 and friends, Memory.cpp:1064-1102; EnsureLdsStorage
    // spirvEmitterMemoryHelpers.cpp:325-343)
    let uses_lds_u64 = ir
        .blocks
        .iter()
        .any(|blk| blk.insts.iter().any(|i| matches!(i.op, IrOp::SharedAtomic64 { .. })));
    if uses_lds_u64 {
        b.capability(cap::INT64);
        b.capability(cap::INT64_ATOMICS);
        if ir.stage == Stage::Compute {
            b.capability(cap::WORKGROUP_MEMORY_EXPLICIT_LAYOUT_KHR);
            b.extension("SPV_KHR_workgroup_memory_explicit_layout");
        }
    }
    let uses_clock = ir.blocks.iter().any(|blk| blk.insts.iter().any(|i| matches!(i.op, IrOp::RealtimeClock)));
    if uses_clock {
        // ReadRealtimeClock (spirvEmitterFlow.cpp:1059-1075): OpReadClockKHR needs the clock
        // extension and Int64 for the u64 result.
        b.capability(cap::INT64);
        b.capability(cap::SHADER_CLOCK_KHR);
        b.extension("SPV_KHR_shader_clock");
    }
    let uses_bvh = ir
        .blocks
        .iter()
        .flat_map(|blk| blk.insts.iter())
        .any(|i| matches!(i.op, IrOp::BvhIntersectRay { .. }));
    let uses_ray_query = ir.ray_query_count > 0
        || ir.blocks.iter().flat_map(|blk| blk.insts.iter()).any(|i| {
            matches!(
                i.op,
                IrOp::RayQueryValid { .. }
                    | IrOp::RayQueryInitialize { .. }
                    | IrOp::RayQueryProceed { .. }
                    | IrOp::RayQueryCandidate { .. }
                    | IrOp::RayQueryCandidateInstance { .. }
                    | IrOp::RayQueryCandidateFrontFace { .. }
                    | IrOp::RayQueryConfirm { .. }
            )
        });
    let has_bda_ops = uses_bvh
        || ir.blocks.iter().flat_map(|blk| blk.insts.iter()).any(|i| {
            matches!(
                i.op,
                IrOp::DeviceAddrLoad { .. }
                    | IrOp::DeviceAddrStore { .. }
                    | IrOp::DeviceAddrLoadSubword { .. }
                    | IrOp::DeviceAddrStoreSubword { .. }
            )
        });
    let uses_bda = ir.resources.device_address_access != DeviceAddressAccess::None || has_bda_ops;
    let uses_v0_bda = profile.layout == LayoutVersion::V0 && uses_bda;
    let uses_v1_bda = profile.layout == LayoutVersion::V1 && uses_bda;
    let uses_bda_psb = uses_v0_bda || uses_v1_bda;
    let has_heap = ir
        .resources
        .images
        .iter()
        .any(|img| img.indirect.as_ref().is_some_and(|ind| ind.heap && ind.indirect_resources.len() >= 2));
    if ir.resources.uses_int64_atomics {
        b.capability(cap::INT64);
        b.capability(cap::INT64_ATOMICS);
    }
    if uses_ray_query {
        // spirvEmitterModule.cpp:904-907
        b.capability(cap::RAY_QUERY_KHR);
        b.extension("SPV_KHR_ray_query");
    }
    if uses_bda_psb || has_heap || uses_ray_query {
        b.capability(cap::INT64);
        b.capability(cap::PHYSICAL_STORAGE_BUFFER_ADDRESSES);
        b.extension("SPV_KHR_physical_storage_buffer");
        b.memory_model(5348, 1); // PhysicalStorageBuffer64, GLSL450
    } else {
        b.memory_model(0, 1); // Logical, GLSL450
    }

    let glsl_ext = b.ext_inst_import("GLSL.std.450");

    // Core types
    let ty_void = b.alloc_id();
    SpirvBuilder::emit_into(&mut b.types_globals, op::TYPE_VOID, &[ty_void]);
    let ty_bool = b.alloc_id();
    SpirvBuilder::emit_into(&mut b.types_globals, op::TYPE_BOOL, &[ty_bool]);
    let ty_u32 = b.alloc_id();
    SpirvBuilder::emit_into(&mut b.types_globals, op::TYPE_INT, &[ty_u32, 32, 0]);
    let ty_i32 = b.alloc_id();
    SpirvBuilder::emit_into(&mut b.types_globals, op::TYPE_INT, &[ty_i32, 32, 1]);
    let ty_f32 = b.alloc_id();
    SpirvBuilder::emit_into(&mut b.types_globals, op::TYPE_FLOAT, &[ty_f32, 32]);
    let ty_v2u32 = b.alloc_id();
    SpirvBuilder::emit_into(&mut b.types_globals, op::TYPE_VECTOR, &[ty_v2u32, ty_u32, 2]);
    // double-precision vector ALU (F64Alu / F64Compare): the Float64 capability and type are only
    // declared for programs that use them
    let uses_f64 = ir.blocks.iter().flat_map(|blk| blk.insts.iter()).any(|i| matches!(i.op, IrOp::F64Alu { .. } | IrOp::F64Compare { .. }));
    let ty_f64 = if uses_f64 {
        b.capability(cap::FLOAT64);
        let id = b.alloc_id();
        SpirvBuilder::emit_into(&mut b.types_globals, op::TYPE_FLOAT, &[id, 64]);
        id
    } else {
        0
    };
    let ty_v2f32 = b.alloc_id();
    SpirvBuilder::emit_into(&mut b.types_globals, op::TYPE_VECTOR, &[ty_v2f32, ty_f32, 2]);
    let ty_v3u32 = b.alloc_id();
    SpirvBuilder::emit_into(&mut b.types_globals, op::TYPE_VECTOR, &[ty_v3u32, ty_u32, 3]);
    let ty_v4u32 = b.alloc_id();
    SpirvBuilder::emit_into(&mut b.types_globals, op::TYPE_VECTOR, &[ty_v4u32, ty_u32, 4]);
    let ty_v4f32 = b.alloc_id();
    SpirvBuilder::emit_into(&mut b.types_globals, op::TYPE_VECTOR, &[ty_v4f32, ty_f32, 4]);
    // result of OpUMulExtended / OpSMulExtended
    let ty_u32_pair = b.alloc_id();
    SpirvBuilder::emit_into(&mut b.types_globals, op::TYPE_STRUCT, &[ty_u32_pair, ty_u32, ty_u32]);
    let ty_fn_void = b.alloc_id();
    SpirvBuilder::emit_into(&mut b.types_globals, op::TYPE_FUNCTION, &[ty_fn_void, ty_void]);

    // Optional 64-bit integer & PhysicalStorageBuffer pointer types for BDA (v0/v1) / image heap
    let (ty_u64, ty_ptr_psb_u32) = if uses_clock && !uses_bda_psb {
        let u64_id = b.alloc_id();
        SpirvBuilder::emit_into(&mut b.types_globals, op::TYPE_INT, &[u64_id, 64, 0]);
        (u64_id, 0)
    } else if uses_bda_psb {
        let u64_id = b.alloc_id();
        SpirvBuilder::emit_into(&mut b.types_globals, op::TYPE_INT, &[u64_id, 64, 0]);
        let psb_struct = b.alloc_id();
        SpirvBuilder::emit_into(&mut b.types_globals, op::TYPE_STRUCT, &[psb_struct, ty_u32]);
        b.decorate(psb_struct, deco::BLOCK, &[]);
        b.member_decorate(psb_struct, 0, deco::OFFSET, &[0]);
        let ptr_psb = b.alloc_id();
        SpirvBuilder::emit_into(
            &mut b.types_globals,
            op::TYPE_POINTER,
            &[ptr_psb, storage::PHYSICAL_STORAGE_BUFFER, psb_struct],
        );
        (u64_id, ptr_psb)
    } else if has_heap || uses_lds_u64 || ir.resources.uses_int64_atomics || uses_ray_query {
        let u64_id = b.alloc_id();
        SpirvBuilder::emit_into(&mut b.types_globals, op::TYPE_INT, &[u64_id, 64, 0]);
        (u64_id, 0)
    } else {
        (0, 0)
    };
    let ty_ptr_psb_elem_u32 = if uses_bda_psb || has_heap || uses_ray_query {
        let id = b.alloc_id();
        SpirvBuilder::emit_into(
            &mut b.types_globals,
            op::TYPE_POINTER,
            &[id, storage::PHYSICAL_STORAGE_BUFFER, ty_u32],
        );
        id
    } else {
        0
    };
    let (ty_ptr_psb_elem_u64, ty_ray_query, ty_ptr_priv_ray_query, ty_accel_struct, rq_c_u64_0, rq_c_u64_16, rq_c_u64_24, rq_c_f32_0, rq_c_f32_inf, rq_c_v4u32_0) =
        if uses_ray_query {
            let p64 = b.alloc_id();
            SpirvBuilder::emit_into(&mut b.types_globals, op::TYPE_POINTER, &[p64, storage::PHYSICAL_STORAGE_BUFFER, ty_u64]);
            let rq = b.alloc_id();
            SpirvBuilder::emit_into(&mut b.types_globals, op::TYPE_RAY_QUERY_KHR, &[rq]);
            let prq = b.alloc_id();
            SpirvBuilder::emit_into(&mut b.types_globals, op::TYPE_POINTER, &[prq, storage::PRIVATE, rq]);
            let acc = b.alloc_id();
            SpirvBuilder::emit_into(&mut b.types_globals, op::TYPE_ACCELERATION_STRUCTURE_KHR, &[acc]);
            let u64_0 = b.alloc_id();
            SpirvBuilder::emit_into(&mut b.types_globals, op::CONSTANT, &[ty_u64, u64_0, 0, 0]);
            let u64_16 = b.alloc_id();
            SpirvBuilder::emit_into(&mut b.types_globals, op::CONSTANT, &[ty_u64, u64_16, 16, 0]);
            let u64_24 = b.alloc_id();
            SpirvBuilder::emit_into(&mut b.types_globals, op::CONSTANT, &[ty_u64, u64_24, 24, 0]);
            let f32_0 = b.alloc_id();
            SpirvBuilder::emit_into(&mut b.types_globals, op::CONSTANT, &[ty_f32, f32_0, 0]);
            let f32_inf = b.alloc_id();
            SpirvBuilder::emit_into(&mut b.types_globals, op::CONSTANT, &[ty_f32, f32_inf, 0x7f80_0000]);
            let v4_0 = b.alloc_id();
            SpirvBuilder::emit_into(&mut b.types_globals, op::CONSTANT_NULL, &[ty_v4u32, v4_0]);
            (p64, rq, prq, acc, u64_0, u64_16, u64_24, f32_0, f32_inf, v4_0)
        } else {
            (0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
        };
    let _ = ty_ray_query;

    // Common constants
    let const_true = b.alloc_id();
    SpirvBuilder::emit_into(&mut b.types_globals, op::CONSTANT_TRUE, &[ty_bool, const_true]);
    let const_false = b.alloc_id();
    SpirvBuilder::emit_into(&mut b.types_globals, op::CONSTANT_FALSE, &[ty_bool, const_false]);

    let mut u32_consts: HashMap<u32, u32> = HashMap::new();
    let get_const_u32 = |b: &mut SpirvBuilder, cache: &mut HashMap<u32, u32>, v: u32| -> u32 {
        if let Some(&id) = cache.get(&v) {
            return id;
        }
        let id = b.alloc_id();
        SpirvBuilder::emit_into(&mut b.types_globals, op::CONSTANT, &[ty_u32, id, v]);
        cache.insert(v, id);
        id
    };

    let c0 = get_const_u32(&mut b, &mut u32_consts, 0);
    let c1 = get_const_u32(&mut b, &mut u32_consts, 1);
    let c2 = get_const_u32(&mut b, &mut u32_consts, 2);
    let c3 = get_const_u32(&mut b, &mut u32_consts, 3);
    let c32 = get_const_u32(&mut b, &mut u32_consts, PUSH_DWORDS);

    // Push constant block: 128 bytes = [u32; 32] (exact v0/v1 contract)
    let ty_push_arr = b.alloc_id();
    SpirvBuilder::emit_into(&mut b.types_globals, op::TYPE_ARRAY, &[ty_push_arr, ty_u32, c32]);
    b.decorate(ty_push_arr, deco::ARRAY_STRIDE, &[4]);
    let ty_push_struct = b.alloc_id();
    SpirvBuilder::emit_into(&mut b.types_globals, op::TYPE_STRUCT, &[ty_push_struct, ty_push_arr]);
    b.decorate(ty_push_struct, deco::BLOCK, &[]);
    b.member_decorate(ty_push_struct, 0, deco::OFFSET, &[0]);
    let ty_ptr_push_struct = b.alloc_id();
    SpirvBuilder::emit_into(
        &mut b.types_globals,
        op::TYPE_POINTER,
        &[ty_ptr_push_struct, storage::PUSH_CONSTANT, ty_push_struct],
    );
    let ty_ptr_push_u32 = b.alloc_id();
    SpirvBuilder::emit_into(
        &mut b.types_globals,
        op::TYPE_POINTER,
        &[ty_ptr_push_u32, storage::PUSH_CONSTANT, ty_u32],
    );
    // Shader data placement (reference DefineDescriptors, spirvEmitterModule.cpp:279-296 and
    // Bindings::ShaderDataDwords, ShaderIR.h:672-687): the user-data registers the program reads,
    // then per buffer the packed 8-bit offsets, bound sizes and 16-bit strides. They live in the
    // push block at `PushData::Window::StartFor` when they fit the window, else in the
    // shader-data binding. Layout v1 keeps user data at push dword = register.
    let user_regs: Vec<u32> = psvi_shc_ir::shader_data_user_registers(ir);
    let mut gaps: std::collections::BTreeSet<String> = ir.gaps.clone();
    let defs: HashMap<ValueId, &IrOp> =
        ir.blocks.iter().flat_map(|blk| blk.insts.iter().map(|i| (i.id, &i.op))).collect();
    // features the emitter does not lower as the reference does
    for i in ir.blocks.iter().flat_map(|blk| blk.insts.iter()) {
        let g = match &i.op {
            // SHC7: one gap per operation kind, so the GPU tests can pick modules by kind
            IrOp::ImageLoad { .. } => Some("image operation: load (results not verified against the reference without a GPU)"),
            IrOp::ImageStore { .. } => Some("image operation: store (results not verified against the reference without a GPU)"),
            IrOp::ImageAtomic { .. } => Some("image operation: atomic (results not verified against the reference without a GPU)"),
            IrOp::ImageSample { .. } => Some("image operation: sample (results not verified against the reference without a GPU)"),
            IrOp::ImageGather4 { .. } => Some("image operation: gather4 (results not verified against the reference without a GPU)"),
            IrOp::ImageQuerySize { .. } => Some("image operation: query size (results not verified against the reference without a GPU)"),
            IrOp::ImageQueryLod { .. } => Some("image operation: query lod (results not verified against the reference without a GPU)"),
            IrOp::BvhIntersectRay { .. } | IrOp::Bvh8IntersectRay { .. } | IrOp::DsBvhStackPushPop { .. } => Some("BVH operation"),
            // SHC7: our read-first-lane carries no EXEC; with halves the lower half's first
            // active host invocation is taken (the reference: first lane of the combined EXEC
            // ballot, EmitReadFirstLane spirvEmitterFlow.cpp:933-937)
            IrOp::SubgroupReadFirstLane(_) if halves => Some("read-first-lane with 32-lane halves (EXEC of the upper half not considered)"),
            IrOp::SubgroupBallot(_)
            | IrOp::SubgroupReadFirstLane(_)
            | IrOp::SubgroupShuffle(..)
            | IrOp::GetSubgroupLocalInvocationId
                if ir.host_subgroup_size != 0 && !halves =>
            {
                Some("wave-level operation with a host subgroup size other than the wave size")
            }
            _ => None,
        };
        if let Some(g) = g {
            gaps.insert(g.into());
        }
    }
    // SHCBIND: the buffers that get a descriptor element, in resource order: those a buffer
    // operation accesses ("live", ShaderInfoCollection.cpp:296-315), not runtime-indexed table
    // roots (DefineDescriptors, spirvEmitterModule.cpp:240-247). Scalar reads that became
    // flattened-SRT reads and descriptor-table reads do not make a buffer live.
    // SHCBIND: scalar reads of a buffer the specialization marks scalar-empty (and not
    // indirect) read 0 and do not make it live (ApplyResourceSpecialization,
    // ResourceMaterialization.cpp:2414-2426)
    let scalar_empty = |id: u32| {
        ir.resources.buffers.get(id as usize).is_some_and(|b| b.scalar_only)
            && ir.specialization.as_ref().and_then(|s| s.buffers.get(id as usize)).is_some_and(|b| b.scalar_empty && b.indirect_root == u32::MAX)
    };
    let buf_desc: Vec<u32> = {
        let n = ir.resources.buffers.len();
        let mut live = vec![false; n];
        for i in ir.blocks.iter().flat_map(|blk| blk.insts.iter()) {
            if let IrOp::BufferLoad { buffer, .. } = &i.op {
                if scalar_empty(buffer.0) {
                    continue;
                }
            }
            if let IrOp::BufferLoad { buffer, .. }
            | IrOp::BufferStore { buffer, .. }
            | IrOp::BufferAtomic { buffer, .. }
            | IrOp::BufferAtomic64 { buffer, .. }
            | IrOp::BufferLoadFormat { buffer, .. }
            | IrOp::BufferStoreFormat { buffer, .. }
            | IrOp::BufferStoreSubword { buffer, .. }
            | IrOp::BufferStride { buffer } = &i.op
            {
                if let Some(l) = live.get_mut(buffer.0 as usize) {
                    *l = true;
                }
            }
        }
        let spec = ir.specialization.as_ref();
        let runtime_table = |i: usize| {
            spec.and_then(|s| s.buffers.get(i)).is_some_and(|b| {
                b.indirect_root != u32::MAX
                    && spec.and_then(|s| s.buffers.get(b.indirect_root as usize)).is_some_and(|r| r.indirect_mapping_offset & 0x4000_0000 != 0)
            })
        };
        if (0..n).any(|i| live[i] && runtime_table(i)) {
            gaps.insert("runtime-indexed buffer table not lowered".into());
        }
        let mut k = 0u32;
        (0..n)
            .map(|i| {
                if live[i] && !runtime_table(i) {
                    k += 1;
                    k - 1
                } else {
                    u32::MAX
                }
            })
            .collect()
    };
    // SHCBIND: the reference's StorageBufferElementBits (Program.cpp:270-278) selects the
    // u8/u16 descriptor alias from each formatted buffer access; packed or unknown formats use u32.
    let (buffer_u8, buffer_u16) = {
        let mut uses_u8 = false;
        let mut uses_u16 = false;
        for i in ir.blocks.iter().flat_map(|blk| blk.insts.iter()) {
            if let IrOp::BufferLoadFormat { buffer, typed_format, .. }
            | IrOp::BufferStoreFormat { buffer, typed_format, .. } = &i.op
            {
                let bi = buffer.0 as usize;
                let fmt = if *typed_format != 0 {
                    Some(*typed_format)
                } else {
                    ir.specialization.as_ref().and_then(|s| s.buffers.get(bi)).map(|b| b.descriptor_format)
                };
                if let Some(info) = fmt.and_then(format_info).filter(|i| !i.packed) {
                    uses_u8 |= info.bits[0] == 8;
                    uses_u16 |= info.bits[0] == 16;
                }
            }
        }
        (uses_u8, uses_u16)
    };
    let n_buf = if profile.layout == LayoutVersion::V0 {
        buf_desc.iter().filter(|&&d| d != u32::MAX).count() as u32
    } else {
        ir.resources.buffers.len() as u32
    };
    // the dispatch thread extent follows the user data (Bindings::dispatch_thread_dword,
    // spirvEmitterModule.cpp:282-285)
    let uses_dispatch_threads =
        ir.blocks.iter().any(|blk| blk.insts.iter().any(|i| matches!(i.op, IrOp::GetDispatchThreadExtent(_))));
    let dispatch_dwords = if uses_dispatch_threads { 3 } else { 0 };
    // spirvEmitterModule.cpp:296-300: 2 dwords per ray-query context address
    let ray_query_dwords = if uses_ray_query { 2 * ir.ray_query_count.max(1) } else { 0 };
    let shader_data_dwords =
        user_regs.len() as u32 + dispatch_dwords + ray_query_dwords + n_buf.div_ceil(4) + n_buf + n_buf.div_ceil(2);
    let [win_begin, win_end] = if ir.push_window == [0, 0] { [0, PUSH_DWORDS] } else { ir.push_window };
    let push_start: Option<u32> = if profile.layout == LayoutVersion::V1 {
        Some(0)
    } else if shader_data_dwords == 0 || shader_data_dwords > win_end.saturating_sub(win_begin) {
        None
    } else if ir.stage == Stage::Pixel {
        Some(win_end - shader_data_dwords)
    } else {
        Some(win_begin)
    };
    let var_push = b.alloc_id();
    if push_start.is_some() || mesh::declares_push(ir) {
        SpirvBuilder::emit_into(
            &mut b.types_globals,
            op::VARIABLE,
            &[ty_ptr_push_struct, var_push, storage::PUSH_CONSTANT],
        );
    }

    // Storage buffer runtime array type: struct { u32 data[]; }
    let ty_rt_u32 = b.alloc_id();
    SpirvBuilder::emit_into(&mut b.types_globals, op::TYPE_RUNTIME_ARRAY, &[ty_rt_u32, ty_u32]);
    b.decorate(ty_rt_u32, deco::ARRAY_STRIDE, &[4]);
    let ty_ssbo_struct = b.alloc_id();
    SpirvBuilder::emit_into(&mut b.types_globals, op::TYPE_STRUCT, &[ty_ssbo_struct, ty_rt_u32]);
    b.decorate(ty_ssbo_struct, deco::BLOCK, &[]);
    b.member_decorate(ty_ssbo_struct, 0, deco::OFFSET, &[0]);
    let ty_ptr_ssbo_u32 = b.alloc_id();
    SpirvBuilder::emit_into(
        &mut b.types_globals,
        op::TYPE_POINTER,
        &[ty_ptr_ssbo_u32, storage::STORAGE_BUFFER, ty_u32],
    );

    // Descriptor counts / mask tracking (v0 contract)
    let mut descriptor_counts = vec![0u32; BINDING_KIND_COUNT];
    let mut descriptor_mask = 0u64;
    let mut var_shader_data = None;
    if push_start.is_none() && shader_data_dwords != 0 {
        let ty_ptr = b.alloc_id();
        SpirvBuilder::emit_into(&mut b.types_globals, op::TYPE_POINTER, &[ty_ptr, storage::STORAGE_BUFFER, ty_ssbo_struct]);
        let var = b.alloc_id();
        SpirvBuilder::emit_into(&mut b.types_globals, op::VARIABLE, &[ty_ptr, var, storage::STORAGE_BUFFER]);
        b.decorate(var, deco::DESCRIPTOR_SET, &[0]);
        b.decorate(var, deco::BINDING, &[native_binding(ir.stage, KIND_SHADER_DATA)]);
        b.decorate(var, deco::NON_WRITABLE, &[]);
        b.decorate(var, deco::RESTRICT, &[]);
        descriptor_counts[KIND_SHADER_DATA as usize] = 1;
        descriptor_mask |= 1u64 << KIND_SHADER_DATA;
        var_shader_data = Some(var);
    }
    // Flattened SRT (reference DefineDescriptors, spirvEmitterModule.cpp:361-364): read-only words
    // the walker fills per draw in the plan's slot order.
    let mut var_flat_srt = None;
    if has_heap
        || ir.blocks.iter().any(|blk| blk.insts.iter().any(|i| matches!(i.op, IrOp::SrtRead { .. })))
    {
        let ty_ptr = b.alloc_id();
        SpirvBuilder::emit_into(&mut b.types_globals, op::TYPE_POINTER, &[ty_ptr, storage::STORAGE_BUFFER, ty_ssbo_struct]);
        let var = b.alloc_id();
        SpirvBuilder::emit_into(&mut b.types_globals, op::VARIABLE, &[ty_ptr, var, storage::STORAGE_BUFFER]);
        b.decorate(var, deco::DESCRIPTOR_SET, &[0]);
        b.decorate(var, deco::BINDING, &[native_binding(ir.stage, KIND_FLATTENED_SRT)]);
        b.decorate(var, deco::NON_WRITABLE, &[]);
        b.decorate(var, deco::RESTRICT, &[]);
        descriptor_counts[KIND_FLATTENED_SRT as usize] = 1;
        descriptor_mask |= 1u64 << KIND_FLATTENED_SRT;
        var_flat_srt = Some(var);
    }
    // One shader-data dword at a constant index (EmitShaderDataDwordLoad,
    // spirvEmitterMemoryHelpers.cpp:19-45): from the push block at the push start, else from the
    // shader-data binding.
    let sd_load = |b: &mut SpirvBuilder, consts: &mut HashMap<u32, u32>, index: u32| -> u32 {
        let ptr = b.alloc_id();
        if let (None, Some(sd)) = (push_start, var_shader_data) {
            let c = get_const_u32(b, consts, index);
            SpirvBuilder::emit_into(&mut b.functions, op::ACCESS_CHAIN, &[ty_ptr_ssbo_u32, ptr, sd, c0, c]);
        } else {
            let c = get_const_u32(b, consts, (push_start.unwrap_or(0) + index).min(PUSH_DWORDS - 1));
            SpirvBuilder::emit_into(&mut b.functions, op::ACCESS_CHAIN, &[ty_ptr_push_u32, ptr, var_push, c0, c]);
        }
        let id = b.alloc_id();
        SpirvBuilder::emit_into(&mut b.functions, op::LOAD, &[ty_u32, id, ptr]);
        id
    };
    let dispatch_thread_dword = user_regs.len() as u32;
    let ray_query_dword = dispatch_thread_dword + dispatch_dwords;
    let memory_offset_dword = ray_query_dword + ray_query_dwords;
    let memory_size_dword = memory_offset_dword + n_buf.div_ceil(4);
    let buffer_stride_dword = memory_size_dword + n_buf;
    let mut info_flags = 0u64;
    if ir.resources.uses_subgroup_ops {
        info_flags |= 1 << 14;
    }
    if uses_bda {
        info_flags |= 1 << 8;
    }

    // Buffer descriptor variable(s)
    let buf_count = n_buf;
    let hw_bounds = profile.layout == LayoutVersion::V0 && profile.robust_buffer_access;
    // Reference KYTY_RO_BUFFERS (spirvEmitterModule.cpp:362-393, spirvEmitterMemoryHelpers.cpp:372-378):
    // descriptor slots that are read and never written/atomically accessed can be read through a
    // NonWritable variable on the same binding, exposing read-only-ness without altering the layout.
    let (ro_slot, any_buf_written): (Vec<bool>, bool) = if profile.layout == LayoutVersion::V0
        && profile.read_only_buffers
        && buf_count > 0
    {
        let n = buf_count as usize;
        let mut read = vec![false; n];
        let mut written = vec![false; n];
        let mut dynamic_write = false;
        let spec_bufs = ir.specialization.as_ref().map(|s| s.buffers.as_slice());
        for (bi, buf) in ir.resources.buffers.iter().enumerate() {
            let di = buf_desc.get(bi).copied().unwrap_or(u32::MAX) as usize;
            let is_indirect = spec_bufs
                .and_then(|s| s.get(bi))
                .is_some_and(|sb| sb.indirect_root != u32::MAX);
            if buf.access.written || buf.access.atomic {
                if is_indirect || di >= n {
                    dynamic_write = true;
                } else {
                    written[di] = true;
                }
            }
            if buf.access.read && di < n {
                read[di] = true;
            }
        }
        // Also scan live IR ops so hand-built IR with incomplete AccessFlags never marks a written slot RO.
        for i in ir.blocks.iter().flat_map(|blk| blk.insts.iter()) {
            match &i.op {
                IrOp::BufferLoad { buffer, .. } if !scalar_empty(buffer.0) => {
                    let di = buf_desc.get(buffer.0 as usize).copied().unwrap_or(u32::MAX) as usize;
                    if di < n {
                        read[di] = true;
                    }
                }
                IrOp::BufferLoadFormat { buffer, .. } => {
                    let di = buf_desc.get(buffer.0 as usize).copied().unwrap_or(u32::MAX) as usize;
                    if di < n {
                        read[di] = true;
                    }
                }
                IrOp::BufferStore { buffer, .. }
                | IrOp::BufferStoreFormat { buffer, .. }
                | IrOp::BufferStoreSubword { buffer, .. }
                | IrOp::BufferAtomic { buffer, .. }
                | IrOp::BufferAtomic64 { buffer, .. } => {
                    let bi = buffer.0 as usize;
                    let di = buf_desc.get(bi).copied().unwrap_or(u32::MAX) as usize;
                    let is_indirect = spec_bufs
                        .and_then(|s| s.get(bi))
                        .is_some_and(|sb| sb.indirect_root != u32::MAX);
                    if is_indirect || di >= n {
                        dynamic_write = true;
                    } else {
                        written[di] = true;
                    }
                }
                _ => {}
            }
        }
        let slots: Vec<bool> = (0..n).map(|di| !dynamic_write && read[di] && !written[di]).collect();
        (slots, dynamic_write || written.iter().any(|&w| w))
    } else {
        (Vec::new(), true)
    };
    // Per-slot hardware-bounds eligibility: unformatted V0 slots can omit explicit bounds checks
    // on raw 32-bit loads/stores when `robust_buffer_access` is enabled (the binder truncates
    // unformatted ranges to `(size + adj) & !3`, or null when `< 4`, so 4-byte accesses never
    // straddle the end or fall into `robustStorageBufferAccessSizeAlignment` <= 4 padding).
    // Formatted slots keep exact byte ranges (for sub-dword views) and therefore keep explicit
    // bounds checks on every op.
    let slot_hw_bounds: Vec<bool> = if hw_bounds {
        let mut formatted_slot = vec![false; buf_count as usize];
        for (bi, buf) in ir.resources.buffers.iter().enumerate() {
            if buf.formatted {
                if let Some(&di) = buf_desc.get(bi) {
                    if let Some(slot) = formatted_slot.get_mut(di as usize) {
                        *slot = true;
                    }
                }
            }
        }
        for i in ir.blocks.iter().flat_map(|blk| blk.insts.iter()) {
            let bi = match &i.op {
                IrOp::BufferStoreFormat { buffer, .. } | IrOp::BufferStoreSubword { buffer, .. } => {
                    Some(buffer.0 as usize)
                }
                IrOp::BufferLoadFormat { buffer, typed_format, .. } => {
                    let b_idx = buffer.0 as usize;
                    let fmt = if *typed_format != 0 {
                        Some(*typed_format)
                    } else {
                        ir.specialization.as_ref().and_then(|s| s.buffers.get(b_idx)).map(|x| x.descriptor_format)
                    };
                    if fmt.and_then(format_info).is_some() { Some(b_idx) } else { None }
                }
                _ => None,
            };
            if let Some(bi) = bi {
                if let Some(&di) = buf_desc.get(bi) {
                    if let Some(slot) = formatted_slot.get_mut(di as usize) {
                        *slot = true;
                    }
                }
            }
        }
        formatted_slot.into_iter().map(|f| !f).collect()
    } else {
        vec![false; buf_count as usize]
    };
    // Which V0 buffer slots still need their bound dword length loaded at entry.
    // Under hw_bounds, raw BufferLoad/BufferStore and format-0 BufferLoadFormat on unformatted
    // slots rely on robustBufferAccess2; formatted slots and atomics keep explicit bounds.
    let needs_len: Vec<bool> = if profile.layout == LayoutVersion::V0 && hw_bounds {
        let mut need: Vec<bool> = slot_hw_bounds.iter().map(|&ok| !ok).collect();
        for i in ir.blocks.iter().flat_map(|blk| blk.insts.iter()) {
            if let IrOp::BufferAtomic { buffer, .. } | IrOp::BufferAtomic64 { buffer, .. } = &i.op {
                let di = buf_desc.get(buffer.0 as usize).copied().unwrap_or(u32::MAX) as usize;
                if let Some(slot) = need.get_mut(di) {
                    *slot = true;
                }
            }
        }
        need
    } else {
        vec![true; buf_count as usize]
    };
    let mut var_buffers_array: Option<u32> = None;
    let mut var_buffers_array_ro: Option<u32> = None;
    let mut var_buffers_array64: Option<u32> = None;
    let mut ty_ptr_ssbo_u64: u32 = 0;
    let mut var_v1_buffers: Vec<u32> = Vec::new();
    if buf_count > 0 {
        descriptor_counts[KIND_BUFFERS as usize] = buf_count;
        descriptor_mask |= 1u64 << KIND_BUFFERS;
        match profile.layout {
            LayoutVersion::V0 => {
                // Reference DefineDescriptors (spirvEmitterModule.cpp:345-355): one array per
                // live element width, all at the same binding and Aliased when widths are mixed.
                let c_bufs = get_const_u32(&mut b, &mut u32_consts, buf_count);
                let aliased = buffer_u8 || buffer_u16 || ir.resources.uses_int64_atomics;
                let has_ro = ro_slot.iter().any(|&r| r);
                let all_ro = has_ro && !any_buf_written;
                let mut ty_ptr_buf_arr_u32: u32 = 0;
                if buffer_u8 {
                    b.extension("SPV_KHR_8bit_storage");
                    b.capability(cap::STORAGE_BUFFER_8_BIT_ACCESS);
                }
                if buffer_u16 {
                    b.capability(cap::STORAGE_BUFFER_16_BIT_ACCESS);
                }
                for (bits, used) in [(8, buffer_u8), (16, buffer_u16), (32, true), (64, ir.resources.uses_int64_atomics)] {
                    if !used {
                        continue;
                    }
                    let (_element, _runtime, block) = if bits == 32 {
                        (ty_u32, ty_rt_u32, ty_ssbo_struct)
                    } else {
                        let element = if bits == 64 {
                            ty_u64
                        } else {
                            let id = b.alloc_id();
                            SpirvBuilder::emit_into(&mut b.types_globals, op::TYPE_INT, &[id, bits, 0]);
                            id
                        };
                        let runtime = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.types_globals, op::TYPE_RUNTIME_ARRAY, &[runtime, element]);
                        b.decorate(runtime, deco::ARRAY_STRIDE, &[bits / 8]);
                        let block = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.types_globals, op::TYPE_STRUCT, &[block, runtime]);
                        b.decorate(block, deco::BLOCK, &[]);
                        b.member_decorate(block, 0, deco::OFFSET, &[0]);
                        (element, runtime, block)
                    };
                    let ty_buf_arr = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.types_globals, op::TYPE_ARRAY, &[ty_buf_arr, block, c_bufs]);
                    let ty_ptr_buf_arr = b.alloc_id();
                    SpirvBuilder::emit_into(
                        &mut b.types_globals,
                        op::TYPE_POINTER,
                        &[ty_ptr_buf_arr, storage::STORAGE_BUFFER, ty_buf_arr],
                    );
                    let var = b.alloc_id();
                    SpirvBuilder::emit_into(
                        &mut b.types_globals,
                        op::VARIABLE,
                        &[ty_ptr_buf_arr, var, storage::STORAGE_BUFFER],
                    );
                    b.decorate(var, deco::DESCRIPTOR_SET, &[0]);
                    b.decorate(var, deco::BINDING, &[native_binding(ir.stage, KIND_BUFFERS)]);
                    if aliased {
                        b.decorate(var, deco::ALIASED, &[]);
                    }
                    if bits == 32 {
                        ty_ptr_buf_arr_u32 = ty_ptr_buf_arr;
                        var_buffers_array = Some(var);
                        if all_ro {
                            b.decorate(var, deco::NON_WRITABLE, &[]);
                            var_buffers_array_ro = Some(var);
                        }
                    }
                    if bits == 64 {
                        var_buffers_array64 = Some(var);
                        let p64 = b.alloc_id();
                        SpirvBuilder::emit_into(
                            &mut b.types_globals,
                            op::TYPE_POINTER,
                            &[p64, storage::STORAGE_BUFFER, ty_u64],
                        );
                        ty_ptr_ssbo_u64 = p64;
                    }
                }
                // Mixed read-only + writable slots: declare a NonWritable alias of the u32 array
                // at the same binding (reference spirvEmitterModule.cpp:385-390).
                if has_ro && !all_ro {
                    let var_ro = b.alloc_id();
                    SpirvBuilder::emit_into(
                        &mut b.types_globals,
                        op::VARIABLE,
                        &[ty_ptr_buf_arr_u32, var_ro, storage::STORAGE_BUFFER],
                    );
                    b.decorate(var_ro, deco::DESCRIPTOR_SET, &[0]);
                    b.decorate(var_ro, deco::BINDING, &[native_binding(ir.stage, KIND_BUFFERS)]);
                    b.decorate(var_ro, deco::NON_WRITABLE, &[]);
                    var_buffers_array_ro = Some(var_ro);
                }
            }
            LayoutVersion::V1 => {
                // Separate per-buffer bindings with NonWritable on read-only buffers (ARCHITECTURE §10)
                let ty_ptr_ssbo = b.alloc_id();
                SpirvBuilder::emit_into(
                    &mut b.types_globals,
                    op::TYPE_POINTER,
                    &[ty_ptr_ssbo, storage::STORAGE_BUFFER, ty_ssbo_struct],
                );
                for (idx, buf) in ir.resources.buffers.iter().enumerate() {
                    let var = b.alloc_id();
                    SpirvBuilder::emit_into(
                        &mut b.types_globals,
                        op::VARIABLE,
                        &[ty_ptr_ssbo, var, storage::STORAGE_BUFFER],
                    );
                    b.decorate(var, deco::DESCRIPTOR_SET, &[0]);
                    b.decorate(var, deco::BINDING, &[idx as u32]);
                    if !buf.access.written && !buf.access.atomic {
                        b.decorate(var, deco::NON_WRITABLE, &[]);
                    }
                    var_v1_buffers.push(var);
                }
            }
        }
    }

    // Declare Layout v0 BDA page-table (binding 53) and fault-buffer (binding 54) storage buffers
    // (spirvEmitterModule.cpp:285-289, 396-404).
    let mut pt_decls = if uses_v0_bda {
        Some(page_table::PageTableDecls::declare(
            &mut b,
            ir.stage,
            uses_bvh,
            ty_bool,
            ty_u32,
            ty_u64,
            ty_v2u32,
            ty_ssbo_struct,
            ty_ptr_ssbo_u32,
            ty_ptr_psb_u32,
            ty_ptr_psb_elem_u32,
            &mut u32_consts,
            &mut descriptor_counts,
            &mut descriptor_mask,
        ))
    } else {
        None
    };

    // Images and samplers as the backend binds them: one array per reference binding kind and
    // one sampler array (SHCBIND; see images.rs for the reference citations).
    let mut img_types = images::TypeCache::default();
    img_types.seed(op::TYPE_VECTOR, &[ty_u32, 2], ty_v2u32);
    img_types.seed(op::TYPE_VECTOR, &[ty_f32, 2], ty_v2f32);
    img_types.seed(op::TYPE_VECTOR, &[ty_u32, 3], ty_v3u32);
    img_types.seed(op::TYPE_VECTOR, &[ty_u32, 4], ty_v4u32);
    img_types.seed(op::TYPE_VECTOR, &[ty_f32, 4], ty_v4f32);
    let mut imgs = images::ImageDecls::declare(
        &mut b,
        ir,
        images::Base { ty_u32, ty_i32, ty_f32, ty_v4f32, ty_v4u32, ty_bool, glsl: glsl_ext },
        img_types,
        &mut u32_consts,
        &mut descriptor_counts,
        &mut descriptor_mask,
    );
    imgs.r8_srgb_views = profile.r8_srgb_views;
    imgs.r8g8_srgb_views = profile.r8g8_srgb_views;
    for g in imgs.gaps(ir) {
        gaps.insert(g.into());
    }

    // Vulkan has no sampling of multisampled images, no depth comparison with a 3D image and
    // no 3D gather: refuse them instead of emitting invalid SPIR-V, as the reference does
    // (spirvEmitterImage.cpp:1166-1188). The indirect candidates of a heap root count too:
    // any of them can be the one the dispatch selects.
    let image_facts = |resource: u32| -> Option<(u32, bool)> {
        // (reference-numbered dimension, depth-compare) of the direct slot or a candidate
        if let Some(Ok(s)) = imgs.slots.get(resource as usize) {
            return Some((s.dimension, s.depth));
        }
        ir.resources.images.get(resource as usize).map(|img| (images::ref_dimension(img.dimension), img.is_depth_compare))
    };
    for i in ir.blocks.iter().flat_map(|blk| blk.insts.iter()) {
        let (image, gather, dref) = match &i.op {
            IrOp::ImageSample { image, dref, .. } => (image.0, false, dref.is_some()),
            IrOp::ImageGather4 { image, .. } => (image.0, true, false),
            _ => continue,
        };
        let mut facts: Vec<(u32, bool)> = image_facts(image).into_iter().collect();
        if let Some(ind) = ir.resources.images.get(image as usize).and_then(|img| img.indirect.as_ref()) {
            facts.extend(ind.indirect_resources.iter().map(|c| (c.dimension, c.depth_compare)));
        }
        let msaa = facts.iter().any(|&(d, _)| d == images::dim::D2_MSAA || d == images::dim::D2_MSAA_ARRAY);
        let volume = facts.iter().any(|&(d, _)| d == images::dim::D3);
        if msaa {
            return Err(SafeReason::SpirvEmit("samples a multisampled image".into()));
        }
        if volume && (gather || dref) {
            let what = if gather { "gathers from a 3D image" } else { "uses depth comparison with a 3D image" };
            return Err(SafeReason::SpirvEmit(what.into()));
        }
    }

    // Image heap declarations (set 1, binding 0)
    let heap = heap::HeapDecls::declare(
        &mut b,
        ir,
        ty_u32,
        ty_i32,
        ty_f32,
        &mut imgs.types,
        &mut u32_consts,
    );
    if heap.used {
        // Set 1 is tracked separately from set 0 descriptor_counts/descriptor_mask.
        // The pipeline layout builder reads uses_image_heap from the EmittedModule facts.
    }

    // Stage interface built-ins
    let mut interfaces: Vec<u32> = Vec::new();
    let ty_ptr_in_v3u32 = b.alloc_id();
    SpirvBuilder::emit_into(
        &mut b.types_globals,
        op::TYPE_POINTER,
        &[ty_ptr_in_v3u32, storage::INPUT, ty_v3u32],
    );
    let ty_ptr_in_u32 = b.alloc_id();
    SpirvBuilder::emit_into(
        &mut b.types_globals,
        op::TYPE_POINTER,
        &[ty_ptr_in_u32, storage::INPUT, ty_u32],
    );
    let ty_ptr_img_u32 = b.alloc_id();
    SpirvBuilder::emit_into(
        &mut b.types_globals,
        op::TYPE_POINTER,
        &[ty_ptr_img_u32, storage::IMAGE, ty_u32],
    );
    let ty_ptr_in_v4f32 = b.alloc_id();
    SpirvBuilder::emit_into(
        &mut b.types_globals,
        op::TYPE_POINTER,
        &[ty_ptr_in_v4f32, storage::INPUT, ty_v4f32],
    );
    let ty_ptr_out_v4f32 = b.alloc_id();
    SpirvBuilder::emit_into(
        &mut b.types_globals,
        op::TYPE_POINTER,
        &[ty_ptr_out_v4f32, storage::OUTPUT, ty_v4f32],
    );
    let ty_ptr_out_f32 = b.alloc_id();
    SpirvBuilder::emit_into(
        &mut b.types_globals,
        op::TYPE_POINTER,
        &[ty_ptr_out_f32, storage::OUTPUT, ty_f32],
    );

    let mut var_local_id = None;
    let mut var_wg_id = None;
    let mut var_global_id = None;
    let mut var_vertex_id = None;
    let mut var_instance_id = None;
    let mut var_frag_coord = None;
    let mut var_out_pos = None;
    let mut var_out_clip: Option<u32> = None;
    let mut var_out_depth = None;
    let mut var_out_colors: HashMap<u32, (u32, u32)> = HashMap::new();
    let mut var_in_attrs: HashMap<u32, u32> = HashMap::new();
    let mut color_locations: HashMap<u32, u32> = HashMap::new();
    let mut var_out_params: HashMap<u32, u32> = HashMap::new();

    // built-ins are declared only when the program reads them (reference: inputs collected
    // from live uses, ShaderInfoCollection.cpp:436-487)
    let uses = |f: &dyn Fn(&IrOp) -> bool| ir.blocks.iter().any(|blk| blk.insts.iter().any(|i| f(&i.op)));
    // SHCBIND: and the compute built-ins the reference declares from the input info whether or
    // not they are read (CollectComputeInputs, ShaderInfoCollection.cpp:120-132)
    let ci = if ir.stage == Stage::Compute { ir.compute.inputs } else { None };
    let uses_lid = uses(&|o| matches!(o, IrOp::GetLocalInvocationId(_))) || ci.is_some_and(|c| c.thread_ids_num > 0);
    let uses_gid = uses(&|o| matches!(o, IrOp::GetGlobalInvocationId(_))) || ci.is_some_and(|c| c.dispatch_thread_dimensions);
    // SHCWAVE: the halves compute the global id from the workgroup id (spirvEmitterModule.cpp:526-530)
    let uses_wid = uses(&|o| matches!(o, IrOp::GetWorkgroupId(_))) || ci.is_some_and(|c| c.group_id.iter().any(|&g| g)) || (halves && uses_gid);
    // SHCWAVE: GetLocalInvocationId(3) is the flattened local invocation index; the halves read
    // every compute input from it (spirvEmitterModule.cpp:524-531)
    let uses_index = uses(&|o| matches!(o, IrOp::GetLocalInvocationId(3)));
    let mut var_local_index = None;
    if ci.is_some_and(|c| c.thread_ids_num > 0 || c.tg_size_en) || (ir.stage == Stage::Compute && (halves || uses_index)) {
        let ty_ptr_in_u32_li = imgs.types.get(&mut b, op::TYPE_POINTER, &[storage::INPUT, ty_u32]);
        let v = b.alloc_id();
        SpirvBuilder::emit_into(&mut b.types_globals, op::VARIABLE, &[ty_ptr_in_u32_li, v, storage::INPUT]);
        b.decorate(v, deco::BUILT_IN, &[builtin::LOCAL_INVOCATION_INDEX]);
        interfaces.push(v);
        var_local_index = Some(v);
    }
    let uses_lane = uses(&|o| matches!(o, IrOp::GetSubgroupLocalInvocationId | IrOp::BufferAddress { .. }));
    if ir.stage == Stage::Compute && uses_lid {
        let lid = b.alloc_id();
        SpirvBuilder::emit_into(&mut b.types_globals, op::VARIABLE, &[ty_ptr_in_v3u32, lid, storage::INPUT]);
        b.decorate(lid, deco::BUILT_IN, &[builtin::LOCAL_INVOCATION_ID]);
        interfaces.push(lid);
        var_local_id = Some(lid);
    }
    if ir.stage == Stage::Compute && uses_wid {
        let wid = b.alloc_id();
        SpirvBuilder::emit_into(&mut b.types_globals, op::VARIABLE, &[ty_ptr_in_v3u32, wid, storage::INPUT]);
        b.decorate(wid, deco::BUILT_IN, &[builtin::WORKGROUP_ID]);
        interfaces.push(wid);
        var_wg_id = Some(wid);
    }
    if ir.stage == Stage::Compute && uses_gid {
        let gid = b.alloc_id();
        SpirvBuilder::emit_into(&mut b.types_globals, op::VARIABLE, &[ty_ptr_in_v3u32, gid, storage::INPUT]);
        b.decorate(gid, deco::BUILT_IN, &[builtin::GLOBAL_INVOCATION_ID]);
        interfaces.push(gid);
        var_global_id = Some(gid);
    }
    if matches!(ir.stage, Stage::Vertex | Stage::Local) {
        // SHCBIND: signed as the reference declares them (DefineInputs :548-555); the legalizer
        // converts the loads
        let ty_ptr_in_i32 = imgs.types.get(&mut b, op::TYPE_POINTER, &[storage::INPUT, ty_i32]);
        let vid = b.alloc_id();
        SpirvBuilder::emit_into(&mut b.types_globals, op::VARIABLE, &[ty_ptr_in_i32, vid, storage::INPUT]);
        b.decorate(vid, deco::BUILT_IN, &[builtin::VERTEX_INDEX]);
        interfaces.push(vid);
        var_vertex_id = Some(vid);

        let iid = b.alloc_id();
        SpirvBuilder::emit_into(&mut b.types_globals, op::VARIABLE, &[ty_ptr_in_i32, iid, storage::INPUT]);
        b.decorate(iid, deco::BUILT_IN, &[builtin::INSTANCE_INDEX]);
        interfaces.push(iid);
        var_instance_id = Some(iid);

        // Position in a gl_PerVertex block, and one clip distance for the zero-position guard
        // (SHCBIND; PerVertexType spirvEmitterModule.cpp:208-214, DefineOutputs :661-686)
        if uses(&|o| matches!(o, IrOp::ExportPosition(_))) {
            let ty_pv = b.alloc_id();
            SpirvBuilder::emit_into(&mut b.types_globals, op::TYPE_STRUCT, &[ty_pv, ty_v4f32]);
            b.member_decorate(ty_pv, 0, deco::BUILT_IN, &[builtin::POSITION]);
            b.decorate(ty_pv, deco::BLOCK, &[]);
            let ty_ptr_pv = b.alloc_id();
            SpirvBuilder::emit_into(&mut b.types_globals, op::TYPE_POINTER, &[ty_ptr_pv, storage::OUTPUT, ty_pv]);
            let pos = b.alloc_id();
            SpirvBuilder::emit_into(&mut b.types_globals, op::VARIABLE, &[ty_ptr_pv, pos, storage::OUTPUT]);
            interfaces.push(pos);
            var_out_pos = Some(pos);
            let ty_clip = b.alloc_id();
            SpirvBuilder::emit_into(&mut b.types_globals, op::TYPE_ARRAY, &[ty_clip, ty_f32, c1]);
            let ty_ptr_clip = b.alloc_id();
            SpirvBuilder::emit_into(&mut b.types_globals, op::TYPE_POINTER, &[ty_ptr_clip, storage::OUTPUT, ty_clip]);
            let clip = b.alloc_id();
            SpirvBuilder::emit_into(&mut b.types_globals, op::VARIABLE, &[ty_ptr_clip, clip, storage::OUTPUT]);
            b.decorate(clip, deco::BUILT_IN, &[builtin::CLIP_DISTANCE]);
            b.capability(cap::CLIP_DISTANCE);
            interfaces.push(clip);
            var_out_clip = Some(clip);
        }
    } else if ir.stage == Stage::Pixel {
        // SHCBIND: FragCoord when the input info enables a position input or the program reads
        // it, FrontFacing as the input info says (CollectPixelInputs :84-90)
        if ir.pixel.is_none_or(|p| p.ps_pos.iter().any(|&x| x)) || uses(&|o| matches!(o, IrOp::GetFragCoord(_))) {
            let fc = b.alloc_id();
            SpirvBuilder::emit_into(&mut b.types_globals, op::VARIABLE, &[ty_ptr_in_v4f32, fc, storage::INPUT]);
            b.decorate(fc, deco::BUILT_IN, &[builtin::FRAG_COORD]);
            interfaces.push(fc);
            var_frag_coord = Some(fc);
        }
        if ir.pixel.is_some_and(|p| p.ps_front_face) {
            let ty_ptr = imgs.types.get(&mut b, op::TYPE_POINTER, &[storage::INPUT, ty_bool]);
            let v = b.alloc_id();
            SpirvBuilder::emit_into(&mut b.types_globals, op::VARIABLE, &[ty_ptr, v, storage::INPUT]);
            b.decorate(v, deco::BUILT_IN, &[builtin::FRONT_FACING]);
            interfaces.push(v);
        }
    }

    // Workgroup shared memory if used
    let mut var_subgroup_local_id = None;
    if uses_lane {
        let sg_id = b.alloc_id();
        SpirvBuilder::emit_into(
            &mut b.types_globals,
            op::VARIABLE,
            &[ty_ptr_in_u32, sg_id, storage::INPUT],
        );
        b.decorate(sg_id, deco::BUILT_IN, &[builtin::SUBGROUP_LOCAL_INVOCATION_ID]);
        interfaces.push(sg_id);
        var_subgroup_local_id = Some(sg_id);
    }

    let mut var_lds = None;
    let mut ty_ptr_lds_u32 = 0u32;
    let mut var_lds_u64 = None;
    let mut ty_ptr_lds_u64 = 0u32;
    // the array length in dwords when LDS is declared: the bound of every LDS access
    // (PrepareMemoryResourceAccess length, spirvEmitterMemoryHelpers.cpp:441-446)
    let mut lds_dwords = 0u32;
    // true when the LDS variables are explicit-layout Blocks (compute + 64-bit atomics):
    // accesses then index member 0 before the element index (EnsureLdsStorage,
    // spirvEmitterMemoryHelpers.cpp:325-343)
    let mut lds_member = false;
    if ir.resources.uses_shared_memory {
        info_flags |= 1 << 4;
        // Only compute has workgroup memory in Vulkan; the reference gives other stages a
        // per-invocation array (spirvEmitterInternal.h:81-88, StorageClassFunction;
        // spirvEmitterMemoryHelpers.cpp:319-340). Private is equivalent here (one function).
        let lds_class = if ir.stage == Stage::Compute { storage::WORKGROUP } else { storage::PRIVATE };
        // LdsDwordCount (spirvEmitterMemoryHelpers.cpp:306-317): the workgroup input (compute, and
        // a mesh module's vertex input info), the pixel / vertex input info, else the reference's
        // fixed fallback; the array type is at least one element (EnsureLdsStorage :326-332).
        lds_dwords = if let Some(m) = ir.mesh {
            m.lds_size_dwords.max(1)
        } else if ir.stage == Stage::Compute {
            (ir.resources.shared_memory_bytes / 4).max(256)
        } else if ir.stage == Stage::Pixel {
            ir.pixel.map_or(1024, |p| p.lds_size_dwords.max(1))
        } else if ir.stage == Stage::Vertex {
            ir.vertex.map_or(1024, |v| v.lds_size_dwords.max(1))
        } else {
            1024
        };
        // compute shaders with 64-bit LDS atomics get a second, u64 view of the same
        // storage; both views are Block structs so SPV_KHR_workgroup_memory_explicit_layout
        // lays them out identically and OpDecorate Aliased lets them overlap
        // (EnsureLdsStorage, spirvEmitterMemoryHelpers.cpp:325-343)
        lds_member = uses_lds_u64 && ir.stage == Stage::Compute;
        let c_lds = get_const_u32(&mut b, &mut u32_consts, lds_dwords);
        let ty_lds_arr = b.alloc_id();
        SpirvBuilder::emit_into(&mut b.types_globals, op::TYPE_ARRAY, &[ty_lds_arr, ty_u32, c_lds]);
        if lds_member {
            b.decorate(ty_lds_arr, deco::ARRAY_STRIDE, &[4]);
        }
        ty_ptr_lds_u32 = b.alloc_id();
        SpirvBuilder::emit_into(
            &mut b.types_globals,
            op::TYPE_POINTER,
            &[ty_ptr_lds_u32, lds_class, ty_u32],
        );
        let var_ty = if lds_member {
            let sty = b.alloc_id();
            SpirvBuilder::emit_into(&mut b.types_globals, op::TYPE_STRUCT, &[sty, ty_lds_arr]);
            b.decorate(sty, deco::BLOCK, &[]);
            b.member_decorate(sty, 0, deco::OFFSET, &[0]);
            let p = b.alloc_id();
            SpirvBuilder::emit_into(&mut b.types_globals, op::TYPE_POINTER, &[p, lds_class, sty]);
            p
        } else {
            let p = b.alloc_id();
            SpirvBuilder::emit_into(&mut b.types_globals, op::TYPE_POINTER, &[p, lds_class, ty_lds_arr]);
            p
        };
        let var = b.alloc_id();
        SpirvBuilder::emit_into(
            &mut b.types_globals,
            op::VARIABLE,
            &[var_ty, var, lds_class],
        );
        if lds_member {
            b.decorate(var, deco::ALIASED, &[]);
        }
        var_lds = Some(var);
        if lds_member {
            // the u64 view: the same dword count rounded down to qwords, same Block layout
            let c_lds64 = get_const_u32(&mut b, &mut u32_consts, (lds_dwords / 2).max(1));
            let ty_lds_arr64 = b.alloc_id();
            SpirvBuilder::emit_into(&mut b.types_globals, op::TYPE_ARRAY, &[ty_lds_arr64, ty_u64, c_lds64]);
            b.decorate(ty_lds_arr64, deco::ARRAY_STRIDE, &[8]);
            let sty64 = b.alloc_id();
            SpirvBuilder::emit_into(&mut b.types_globals, op::TYPE_STRUCT, &[sty64, ty_lds_arr64]);
            b.decorate(sty64, deco::BLOCK, &[]);
            b.member_decorate(sty64, 0, deco::OFFSET, &[0]);
            let var_ty64 = b.alloc_id();
            SpirvBuilder::emit_into(&mut b.types_globals, op::TYPE_POINTER, &[var_ty64, lds_class, sty64]);
            ty_ptr_lds_u64 = b.alloc_id();
            SpirvBuilder::emit_into(
                &mut b.types_globals,
                op::TYPE_POINTER,
                &[ty_ptr_lds_u64, lds_class, ty_u64],
            );
            let var64 = b.alloc_id();
            SpirvBuilder::emit_into(
                &mut b.types_globals,
                op::VARIABLE,
                &[var_ty64, var64, lds_class],
            );
            b.decorate(var64, deco::ALIASED, &[]);
            var_lds_u64 = Some(var64);
        }
    }

    // horizontal gathers: the constant x offsets ((-1..2, 0)) as one array constant
    // (HorizontalOffsets, spirvEmitterImage.cpp:361-373)
    let horizontal_offsets = if uses_horizontal_gather {
        let ty_v2i32 = imgs.types.get(&mut b, op::TYPE_VECTOR, &[ty_i32, 2]);
        let c4 = get_const_u32(&mut b, &mut u32_consts, 4);
        let ty_arr = imgs.types.get(&mut b, op::TYPE_ARRAY, &[ty_v2i32, c4]);
        let lanes: Vec<u32> = (-1i32..=2)
            .map(|x| {
                let cx = b.alloc_id();
                SpirvBuilder::emit_into(&mut b.types_globals, op::CONSTANT, &[ty_i32, cx, x as u32]);
                let c0i = b.alloc_id();
                SpirvBuilder::emit_into(&mut b.types_globals, op::CONSTANT, &[ty_i32, c0i, 0]);
                let v = b.alloc_id();
                SpirvBuilder::emit_into(&mut b.types_globals, op::CONSTANT_COMPOSITE, &[ty_v2i32, v, cx, c0i]);
                v
            })
            .collect();
        let arr = b.alloc_id();
        SpirvBuilder::emit_into(&mut b.types_globals, op::CONSTANT_COMPOSITE, &[ty_arr, arr, lanes[0], lanes[1], lanes[2], lanes[3]]);
        Some(arr)
    } else {
        None
    };

    // SHCBIND: every pixel parameter input the input info lists (CollectPixelInputs,
    // ShaderInfoCollection.cpp:84-117; DefineInputs, spirvEmitterModule.cpp:532-608): vec4 at
    // ShaderPixelParameterLocation, inputs at one location sharing a variable, Flat /
    // NoPerspective as the input info says; per-vertex inputs (mixed interpolation modes at
    // one mapped location) are vec4[3] arrays decorated PerVertexKHR
    // (spirvEmitterModule.cpp:628-657)
    let mut per_vertex_vars: std::collections::HashSet<u32> = std::collections::HashSet::new();
    let mut var_bary = None;
    let mut ty_ptr_in_f32 = 0u32;
    if let (Stage::Pixel, Some(p)) = (ir.stage, ir.pixel) {
        let mut by_location: HashMap<u32, u32> = HashMap::new();
        let mut pv_ptr_ty = 0u32;
        for attr in 0..p.input_num {
            let loc = p.location(attr);
            if let Some(&v) = by_location.get(&loc) {
                var_in_attrs.insert(attr, v);
                continue;
            }
            if p.per_vertex(attr) {
                if pv_ptr_ty == 0 {
                    let ty_arr = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.types_globals, op::TYPE_ARRAY, &[ty_arr, ty_v4f32, c3]);
                    pv_ptr_ty = imgs.types.get(&mut b, op::TYPE_POINTER, &[storage::INPUT, ty_arr]);
                }
                let v = b.alloc_id();
                SpirvBuilder::emit_into(&mut b.types_globals, op::VARIABLE, &[pv_ptr_ty, v, storage::INPUT]);
                b.decorate(v, deco::PER_VERTEX_KHR, &[]);
                b.decorate(v, deco::LOCATION, &[loc]);
                interfaces.push(v);
                by_location.insert(loc, v);
                per_vertex_vars.insert(v);
                var_in_attrs.insert(attr, v);
                continue;
            }
            let ty_ptr = imgs.types.get(&mut b, op::TYPE_POINTER, &[storage::INPUT, ty_v4f32]);
            let v = b.alloc_id();
            SpirvBuilder::emit_into(&mut b.types_globals, op::VARIABLE, &[ty_ptr, v, storage::INPUT]);
            let flat = p.is_flat(attr);
            if flat {
                b.decorate(v, deco::FLAT, &[]);
            } else if p.ps_no_perspective {
                b.decorate(v, deco::NO_PERSPECTIVE, &[]);
            }
            b.decorate(v, deco::LOCATION, &[loc]);
            interfaces.push(v);
            by_location.insert(loc, v);
            var_in_attrs.insert(attr, v);
        }
        // the barycentric weight vector when a non-flat per-vertex input is read
        // (InputVariableForKind, spirvEmitterModule.cpp:546-549; BaryCoordNoPerspKHR when the
        // input info says no-perspective, EmitPixelAttribute spirvEmitterFlow.cpp:217-220)
        let reads_smooth_pv = ir.blocks.iter().any(|blk| {
            blk.insts.iter().any(|i| {
                matches!(&i.op, IrOp::LoadInputAttr { location, .. } if p.per_vertex(*location) && !p.is_flat(*location))
            })
        });
        if reads_smooth_pv {
            // through the type cache: image coordinates may need the same float vec3 later, and
            // SPIR-V forbids declaring a non-aggregate type twice
            let ty_v3f32 = imgs.types.get(&mut b, op::TYPE_VECTOR, &[ty_f32, 3]);
            let ty_ptr = imgs.types.get(&mut b, op::TYPE_POINTER, &[storage::INPUT, ty_v3f32]);
            let v = b.alloc_id();
            SpirvBuilder::emit_into(&mut b.types_globals, op::VARIABLE, &[ty_ptr, v, storage::INPUT]);
            let bi = if p.ps_no_perspective { builtin::BARY_COORD_NO_PERSP_KHR } else { builtin::BARY_COORD_KHR };
            b.decorate(v, deco::BUILT_IN, &[bi]);
            interfaces.push(v);
            var_bary = Some(v);
        }
        if !per_vertex_vars.is_empty() {
            ty_ptr_in_f32 = imgs.types.get(&mut b, op::TYPE_POINTER, &[storage::INPUT, ty_f32]);
        }
    }

    // Pre-declare graphics output locations referenced by IR
    for block in &ir.blocks {
        for inst in &block.insts {
            match inst.op {
                IrOp::ExportColor { target, .. } if !var_out_colors.contains_key(&target) => {
                    // SHCBIND: the render target of the export (ShaderPixelExportTarget via
                    // CollectOutput, ShaderInfoCollection.cpp:243-257) and its class (MrtOutputType,
                    // spirvEmitterAnalysis.cpp:35-40; packed UNorm stores its encoded bits,
                    // spirvEmitterModule.cpp:726-735)
                    let (location, ty) = match ir.pixel {
                        Some(p) => match p.export_target(target) {
                            None => {
                                var_out_colors.insert(target, (0, 0));
                                continue;
                            }
                            Some(t) => {
                                // MrtOutputType / the target masks are indexed by the raw export
                                // index, not the shader-mask-mapped render target
                                // (spirvEmitterAnalysis.cpp:35-40, spirvEmitterFlow.cpp:628-630)
                                let bit = 1u8 << target.min(7);
                                let ty = if p.target_packed_unorm_mask & bit != 0 {
                                    ty_v4u32 // packed UNorm stores its encoded bits (spirvEmitterFlow.cpp:632-646)
                                } else if p.target_sint_mask & bit != 0 {
                                    imgs.vec(&mut b, ty_i32, 4)
                                } else if p.target_uint_mask & bit != 0 {
                                    ty_v4u32
                                } else {
                                    ty_v4f32
                                };
                                (t, ty)
                            }
                        },
                        None => (target, ty_v4f32),
                    };
                    let dual_source = ir.pixel.is_some_and(|p| p.dual_source_blending);
                    // the reference exits on dual-source outputs beyond index 1
                    // (spirvEmitterModule.cpp:796-799)
                    if dual_source && target > 1 {
                        return Err(SafeReason::SpirvEmit(format!(
                            "dual-source export target {target} beyond index 1 not implemented"
                        )));
                    }
                    // dual source: both outputs at location 0 with their own Decoration Index
                    // (spirvEmitterModule.cpp:796-804); they never share a variable
                    if !dual_source {
                        // exports that reach one render target share its variable
                        if let Some(&(v, t)) = var_out_colors.values().find(|&&(v, _)| v != 0 && color_locations.get(&v) == Some(&location)) {
                            var_out_colors.insert(target, (v, t));
                            continue;
                        }
                    }
                    let location = if dual_source { 0 } else { location };
                    let ty_ptr = imgs.types.get(&mut b, op::TYPE_POINTER, &[storage::OUTPUT, ty]);
                    let v = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.types_globals, op::VARIABLE, &[ty_ptr, v, storage::OUTPUT]);
                    b.decorate(v, deco::LOCATION, &[location]);
                    if dual_source {
                        b.decorate(v, deco::INDEX, &[target]);
                    }
                    interfaces.push(v);
                    color_locations.insert(v, location);
                    var_out_colors.insert(target, (v, ty));
                }
                IrOp::LoadInputAttr { location: attr, .. } if ir.stage == Stage::Pixel => {
                    // inputs outside the input info (or without one) are not lowered
                    var_in_attrs.entry(attr).or_insert(0);
                }
                IrOp::ExportParam { location, .. } => {
                    var_out_params.entry(location).or_insert_with(|| {
                        let v = b.alloc_id();
                        SpirvBuilder::emit_into(
                            &mut b.types_globals,
                            op::VARIABLE,
                            &[ty_ptr_out_v4f32, v, storage::OUTPUT],
                        );
                        b.decorate(v, deco::LOCATION, &[location]);
                        interfaces.push(v);
                        v
                    });
                }
                IrOp::ExportDepth(_) if var_out_depth.is_none() && ir.pixel.is_none_or(|p| p.ps_depth_export_enable) => {
                    let v = b.alloc_id();
                    SpirvBuilder::emit_into(
                        &mut b.types_globals,
                        op::VARIABLE,
                        &[ty_ptr_out_f32, v, storage::OUTPUT],
                    );
                    b.decorate(v, deco::BUILT_IN, &[builtin::FRAG_DEPTH]);
                    interfaces.push(v);
                    var_out_depth = Some(v);
                }
                _ => {}
            }
        }
    }

    // One OpTypeRayQueryKHR Private variable per lane half (spirvEmitterRayQuery.cpp:9-17).
    let ray_query_vars = if uses_ray_query {
        let v0 = b.alloc_id();
        SpirvBuilder::emit_into(&mut b.types_globals, op::VARIABLE, &[ty_ptr_priv_ray_query, v0, storage::PRIVATE]);
        let v1 = if halves {
            let v = b.alloc_id();
            SpirvBuilder::emit_into(&mut b.types_globals, op::VARIABLE, &[ty_ptr_priv_ray_query, v, storage::PRIVATE]);
            v
        } else {
            v0
        };
        [v0, v1]
    } else {
        [0, 0]
    };

    // SPIR-V 1.4+: the entry point interface must list every module-scope variable it uses
    // (storage buffers, push constants, images, samplers, workgroup memory), not only Input/Output.
    // Listing all of them is legal; omitting one is rejected by spirv-val and crashes drivers.
    {
        let g = &b.types_globals;
        let mut i = 0usize;
        while i < g.len() {
            let wc = (g[i] >> 16) as usize;
            if wc == 0 {
                break;
            }
            if (g[i] & 0xffff) == u32::from(op::VARIABLE) && wc >= 4 && i + 3 < g.len() {
                let (var, class) = (g[i + 2], g[i + 3]);
                if class != storage::FUNCTION && !interfaces.contains(&var) {
                    interfaces.push(var);
                }
            }
            i += wc;
        }
    }

    // Entry point & execution mode
    let fn_main = b.alloc_id();
    b.entry_point(model, fn_main, "main", &interfaces);
    // GCN/RDNA arithmetic preserves 32-bit signed zero, infinity and NaN (reference
    // spirvEmitterModule.cpp:893-910: SPV_KHR_float_controls, SignedZeroInfNanPreserve 32, and 64
    // when the program uses doubles)
    b.extension("SPV_KHR_float_controls");
    b.capability(4466); // SignedZeroInfNanPreserve
    b.execution_mode(fn_main, 4461, &[32]);
    if ir.resources.uses_float64 {
        b.execution_mode(fn_main, 4461, &[64]);
    }
    if profile.denorm_flush_to_zero {
        // The device flushes fp32 denormals natively
        // (VkPhysicalDeviceFloatControlsProperties::shaderDenormFlushToZeroFloat32): the
        // execution mode replaces the translator's `select(|a| < FLT_MIN, a * 0, a)` on the
        // inputs of V_RCP/V_RSQ/V_SQRT/V_LOG, and `denorm_flush_elisions` drops those
        // instructions (EmitFlushF32DenormToSignedZero, spirvEmitterAluHelpers.cpp:163-175).
        b.capability(4465); // DenormFlushToZero
        b.execution_mode(fn_main, 4460, &[32]);
    }
    if ir.stage == Stage::Compute {
        let [sx, sy, sz] = ir.compute.workgroup_size;
        // SHCWAVE: two guest lanes per host invocation (spirvEmitterModule.cpp:925-931)
        let local = if halves { [(sx.max(1) * sy.max(1) * sz.max(1)).div_ceil(64) * 32, 1, 1] } else { [sx, sy, sz] };
        b.execution_mode(fn_main, exec_mode::LOCAL_SIZE, &local);
    } else if ir.stage == Stage::Pixel {
        b.execution_mode(fn_main, exec_mode::ORIGIN_UPPER_LEFT, &[]);
        if var_out_depth.is_some() {
            b.execution_mode(fn_main, exec_mode::DEPTH_REPLACING, &[]);
        }
        if ir.pixel.is_some_and(|p| p.ps_early_z) {
            // SHCBIND: spirvEmitterModule.cpp:963-965
            b.execution_mode(fn_main, exec_mode::EARLY_FRAGMENT_TESTS, &[]);
        }
    }

    // Allocate one SPIR-V label per IR block.
    let block_labels: Vec<u32> = (0..ir.blocks.len()).map(|_| b.alloc_id()).collect();

    // Emit main function. The first block is a separate entry that only branches to IR
    // block 0 (spirvEmitterProgram.cpp:848-851, :513-515): a loop at guest pc 0 makes that
    // block a branch target, which SPIR-V forbids for the function's first block.
    SpirvBuilder::emit_into(&mut b.functions, op::FUNCTION, &[ty_void, fn_main, 0, ty_fn_void]);
    let entry_label = b.alloc_id();
    SpirvBuilder::emit_into(&mut b.functions, op::LABEL, &[entry_label]);
    SpirvBuilder::emit_into(&mut b.functions, op::BRANCH, &[block_labels[0]]);
    let mut val_map: HashMap<ValueId, u32> = HashMap::new();
    let mut f32_consts: HashMap<u32, u32> = HashMap::new();
    type PhiPatch = (usize, Vec<(BlockId, ValueId)>, u32, u8);
    // SHCWAVE: the other half's values (swapped with `val_map` when the half changes)
    let mut val_map_other: HashMap<ValueId, u32> = HashMap::new();
    let mut pending_phi_patches: Vec<PhiPatch> = Vec::new();
    // Label that ends each IR block (a predicated memory op splits a block, see IrOp::PredBegin).
    let mut exit_labels: Vec<u32> = block_labels.clone();
    let mut spv_insts = 0usize;

    let get_f32_const = |b: &mut SpirvBuilder, cache: &mut HashMap<u32, u32>, bits: u32| -> u32 {
        if let Some(&id) = cache.get(&bits) {
            return id;
        }
        let id = b.alloc_id();
        SpirvBuilder::emit_into(&mut b.types_globals, op::CONSTANT, &[ty_f32, id, bits]);
        cache.insert(bits, id);
        id
    };
    let c_f0 = get_f32_const(&mut b, &mut f32_consts, 0.0_f32.to_bits());
    let c_f1 = get_f32_const(&mut b, &mut f32_consts, 1.0_f32.to_bits());

    // IR type of every value: OpSelect takes its result type from its operands (the translator
    // does not always give a Select the operands' type) and needs a boolean condition.
    let value_types: HashMap<ValueId, psvi_shc_ir::IrType> = ir
        .blocks
        .iter()
        .flat_map(|blk| blk.insts.iter().map(|i| (i.id, i.ty)))
        .collect();

    // Per-buffer binding offsets (8 bits each, four per dword) and bound sizes in bytes, loaded
    // once at entry (EmitMemoryBindings, spirvEmitterMemoryHelpers.cpp:242-296); the access
    // length is the size in dwords (PrepareStorageBufferResourceAccess :427-431).
    let mut buf_off: Vec<u32> = Vec::new();
    let mut buf_len: Vec<u32> = Vec::new();
    let mut mesh_slots = mesh::MeshSlots::default(); // mesh stage (SHCMESH)
    // FTZ: instructions the native DenormFlushToZero execution mode replaces
    let denorm_flush = if profile.denorm_flush_to_zero { denorm_flush_elisions(ir) } else { HashMap::new() };
    // Inline + wave-hoisted Layout v0 BDA page-table analysis and lookup cache
    let (pt_dom, pt_uniform, pt_hoist_plan) = if uses_v0_bda {
        let (dom, in_loop) = page_table::compute_cfg_info(ir);
        let uniform = page_table::compute_uniform_values(ir);
        let plan = page_table::plan_hoisted_lookups(ir, &uniform, &dom, &in_loop);
        (dom, uniform, plan)
    } else {
        (Vec::new(), std::collections::HashSet::new(), HashMap::new())
    };
    let mut pt_cache: HashMap<page_table::LookupKey, page_table::LookupResult> = HashMap::new();

    for (bi, block) in ir.blocks.iter().enumerate() {
        SpirvBuilder::emit_into(&mut b.functions, op::LABEL, &[block_labels[bi]]);
        let mut cur_label = block_labels[bi];
        if bi == 0 && profile.layout == LayoutVersion::V0 {
            let c8 = get_const_u32(&mut b, &mut u32_consts, 8);
            for i in 0..n_buf {
                let word = sd_load(&mut b, &mut u32_consts, memory_offset_dword + i / 4);
                let sh = get_const_u32(&mut b, &mut u32_consts, (i % 4) * 8);
                let off = b.alloc_id();
                SpirvBuilder::emit_into(&mut b.functions, op::BIT_FIELD_U_EXTRACT, &[ty_u32, off, word, sh, c8]);
                buf_off.push(off);
                if needs_len.get(i as usize).copied().unwrap_or(true) {
                    let size = sd_load(&mut b, &mut u32_consts, memory_size_dword + i);
                    let len = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::SHIFT_RIGHT_LOGICAL, &[ty_u32, len, size, c2]);
                    buf_len.push(len);
                } else {
                    buf_len.push(0);
                }
            }
        }
        // (label before the selection, then-label, merge label) of an open PredBegin
        let mut pred_open: Option<(u32, u32, u32)> = None;
        // IMAGE_BVH8 result struct type and its null constant, declared on first use
        let mut ty_bvh8: Option<(u32, u32)> = None;
        let mut pred_inner: Option<(ValueId, psvi_shc_ir::IrType)> = None;
        let mut loop_merge_done = false;

        let mut cur_half = 0u8;
        for (ii, half) in halves_order(&block.insts, halves) {
            let inst = &block.insts[ii];
            if half != cur_half {
                std::mem::swap(&mut val_map, &mut val_map_other);
                cur_half = half;
            }
            // FTZ: the flush-to-zero emulation is the execution mode's job (see
            // `denorm_flush_elisions`); alias the select to its source and skip the helpers.
            if let Some(repl) = denorm_flush.get(&inst.id) {
                if let Some(v) = repl {
                    if let Some(&x) = val_map.get(v) {
                        val_map.insert(inst.id, x);
                    }
                }
                continue;
            }
            match &inst.op {
                IrOp::PredBegin(cond) => {
                    // A loop header keeps its OpLoopMerge in the header block: end the header
                    // here and continue in a new block inside the loop.
                    if block.is_loop_header && !loop_merge_done {
                        if let (Some(merge), Some(cont)) = (block.merge_bb, block.continue_bb) {
                            SpirvBuilder::emit_into(
                                &mut b.functions,
                                op::LOOP_MERGE,
                                &[block_labels[merge.0 as usize], block_labels[cont.0 as usize], 0],
                            );
                            let body = b.alloc_id();
                            SpirvBuilder::emit_into(&mut b.functions, op::BRANCH, &[body]);
                            SpirvBuilder::emit_into(&mut b.functions, op::LABEL, &[body]);
                            cur_label = body;
                        }
                        loop_merge_done = true;
                    }
                    let then_l = b.alloc_id();
                    let merge_l = b.alloc_id();
                    let mut c = *val_map.get(cond).unwrap_or(&const_true);
                    // the condition must be a Boolean defined before the merge instruction
                    // (the legalizer would insert its conversion between merge and branch)
                    if !matches!(value_types.get(cond), Some(psvi_shc_ir::IrType::Bool) | None) {
                        let bc = if matches!(value_types.get(cond), Some(psvi_shc_ir::IrType::U32)) {
                            c
                        } else {
                            let bc = b.alloc_id();
                            SpirvBuilder::emit_into(&mut b.functions, op::BITCAST, &[ty_u32, bc, c]);
                            bc
                        };
                        let nz = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::I_NOT_EQUAL, &[ty_bool, nz, bc, c0]);
                        c = nz;
                    }
                    SpirvBuilder::emit_into(&mut b.functions, op::SELECTION_MERGE, &[merge_l, 0]);
                    SpirvBuilder::emit_into(&mut b.functions, op::BRANCH_CONDITIONAL, &[c, then_l, merge_l]);
                    SpirvBuilder::emit_into(&mut b.functions, op::LABEL, &[then_l]);
                    pred_open = Some((cur_label, then_l, merge_l));
                    pred_inner = None;
                    cur_label = then_l;
                    continue;
                }
                IrOp::DescriptorUse(_) => continue,
                IrOp::PredEnd => {
                    if let Some((pre_l, _then_l, merge_l)) = pred_open.take() {
                        // the predicated op may have opened selections of its own (bounds checks)
                        let then_l = cur_label;
                        SpirvBuilder::emit_into(&mut b.functions, op::BRANCH, &[merge_l]);
                        SpirvBuilder::emit_into(&mut b.functions, op::LABEL, &[merge_l]);
                        cur_label = merge_l;
                        if let Some((v, ty)) = pred_inner.take() {
                            let spv_ty = match ty {
                                psvi_shc_ir::IrType::U32 => Some((ty_u32, c0)),
                                psvi_shc_ir::IrType::I32 => Some((ty_u32, c0)),
                                psvi_shc_ir::IrType::F32 => Some((ty_f32, c_f0)),
                                _ => None,
                            };
                            if let (Some((t, zero)), Some(&r)) = (spv_ty, val_map.get(&v)) {
                                let id = b.alloc_id();
                                SpirvBuilder::emit_into(&mut b.functions, op::PHI, &[t, id, r, then_l, zero, pre_l]);
                                val_map.insert(v, id);
                            }
                        }
                    }
                    continue;
                }
                _ => {
                    if pred_open.is_some() {
                        pred_inner = Some((inst.id, inst.ty));
                    }
                }
            }
            spv_insts += 1;
            let get = |v: ValueId, map: &HashMap<ValueId, u32>| -> u32 {
                *map.get(&v).unwrap_or(&c0)
            };

            let res_id = match &inst.op {
                IrOp::ConstU32(v) => get_const_u32(&mut b, &mut u32_consts, *v),
                IrOp::ConstU64(v) => get_const_u32(&mut b, &mut u32_consts, *v as u32),
                IrOp::ConstF32(bits) => get_f32_const(&mut b, &mut f32_consts, *bits),
                IrOp::ConstBool(flag) => {
                    if *flag {
                        const_true
                    } else {
                        const_false
                    }
                }
                IrOp::GetUserData(idx) => {
                    // v0: the register's position among the read user-data registers
                    // (spirvEmitterFlow.cpp:16), at the push start or in shader data
                    let pos = if profile.layout == LayoutVersion::V1 {
                        *idx
                    } else {
                        user_regs.binary_search(idx).unwrap_or(0) as u32
                    };
                    let ptr = b.alloc_id();
                    if let (None, Some(sd)) = (push_start, var_shader_data) {
                        let c_pos = get_const_u32(&mut b, &mut u32_consts, pos);
                        SpirvBuilder::emit_into(&mut b.functions, op::ACCESS_CHAIN, &[ty_ptr_ssbo_u32, ptr, sd, c0, c_pos]);
                    } else {
                        let at = (push_start.unwrap_or(0) + pos).min(PUSH_DWORDS - 1);
                        let c_idx = get_const_u32(&mut b, &mut u32_consts, at);
                        SpirvBuilder::emit_into(
                            &mut b.functions,
                            op::ACCESS_CHAIN,
                            &[ty_ptr_push_u32, ptr, var_push, c0, c_idx],
                        );
                    }
                    let id = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::LOAD, &[ty_u32, id, ptr]);
                    id
                }
                IrOp::GetLocalInvocationId(axis) if halves || *axis == 3 => {
                    // SHCWAVE: from the guest's local index; with halves host invocation h holds
                    // guest index h + (h & ~31) + 32 * half (EmitLocalInvocationIndex,
                    // spirvEmitterHelpers.cpp:163-176; EmitBuiltinU32, spirvEmitterFlow.cpp:25-45)
                    let g = guest_index(&mut b, &mut u32_consts, &get_const_u32, var_local_index, ty_u32, c0, halves, cur_half);
                    if *axis == 3 { g } else { local_axis(&mut b, &mut u32_consts, &get_const_u32, ir.compute.workgroup_size, g, *axis, ty_u32) }
                }
                IrOp::GetGlobalInvocationId(axis) if halves => {
                    let g = guest_index(&mut b, &mut u32_consts, &get_const_u32, var_local_index, ty_u32, c0, halves, cur_half);
                    let local = local_axis(&mut b, &mut u32_consts, &get_const_u32, ir.compute.workgroup_size, g, *axis, ty_u32);
                    let ax = usize::from(*axis).min(2);
                    match var_wg_id {
                        Some(var) => {
                            let v3 = b.alloc_id();
                            SpirvBuilder::emit_into(&mut b.functions, op::LOAD, &[ty_v3u32, v3, var]);
                            let grp = b.alloc_id();
                            SpirvBuilder::emit_into(&mut b.functions, op::COMPOSITE_EXTRACT, &[ty_u32, grp, v3, ax as u32]);
                            let size = get_const_u32(&mut b, &mut u32_consts, ir.compute.workgroup_size[ax].max(1));
                            let base = b.alloc_id();
                            SpirvBuilder::emit_into(&mut b.functions, op::I_MUL, &[ty_u32, base, grp, size]);
                            let id = b.alloc_id();
                            SpirvBuilder::emit_into(&mut b.functions, op::I_ADD, &[ty_u32, id, local, base]);
                            id
                        }
                        None => local,
                    }
                }
                IrOp::GetLocalInvocationId(axis) => {
                    if let Some(var) = var_local_id {
                        let v3 = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::LOAD, &[ty_v3u32, v3, var]);
                        let id = b.alloc_id();
                        SpirvBuilder::emit_into(
                            &mut b.functions,
                            op::COMPOSITE_EXTRACT,
                            &[ty_u32, id, v3, u32::from(*axis)],
                        );
                        id
                    } else {
                        // not representable on this layout (storage image sampled): zero
                        let z = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::COMPOSITE_CONSTRUCT, &[ty_v2f32, z, c_f0, c_f0]);
                        z
                    }
                }
                IrOp::GetWorkgroupId(axis) => {
                    if let Some(var) = var_wg_id {
                        let v3 = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::LOAD, &[ty_v3u32, v3, var]);
                        let id = b.alloc_id();
                        SpirvBuilder::emit_into(
                            &mut b.functions,
                            op::COMPOSITE_EXTRACT,
                            &[ty_u32, id, v3, u32::from(*axis)],
                        );
                        id
                    } else {
                        c0
                    }
                }
                IrOp::GetGlobalInvocationId(axis) => {
                    if let Some(var) = var_global_id {
                        let v3 = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::LOAD, &[ty_v3u32, v3, var]);
                        let id = b.alloc_id();
                        SpirvBuilder::emit_into(
                            &mut b.functions,
                            op::COMPOSITE_EXTRACT,
                            &[ty_u32, id, v3, u32::from(*axis)],
                        );
                        id
                    } else {
                        c0
                    }
                }
                IrOp::GetVertexId => {
                    if let Some(var) = var_vertex_id {
                        let id = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::LOAD, &[ty_u32, id, var]);
                        id
                    } else {
                        c0
                    }
                }
                IrOp::RealtimeClock => {
                    // OpReadClockKHR(5056) at device scope; low word by truncation, high by a
                    // 32-bit shift (ReadRealtimeClock, spirvEmitterFlow.cpp:1059-1075)
                    let clk = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, 5056, &[ty_u64, clk, c1]);
                    let c32u64 = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.types_globals, op::CONSTANT, &[ty_u64, c32u64, 32, 0]);
                    let shifted = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::SHIFT_RIGHT_LOGICAL, &[ty_u64, shifted, clk, c32u64]);
                    let lo = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::U_CONVERT, &[ty_u32, lo, clk]);
                    let hi = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::U_CONVERT, &[ty_u32, hi, shifted]);
                    let id = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::COMPOSITE_CONSTRUCT, &[ty_v2u32, id, lo, hi]);
                    id
                }
                IrOp::GetInstanceId => {
                    if let Some(var) = var_instance_id {
                        let id = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::LOAD, &[ty_u32, id, var]);
                        id
                    } else {
                        c0
                    }
                }
                IrOp::GetFragCoord(axis) => {
                    if let Some(var) = var_frag_coord {
                        let v4 = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::LOAD, &[ty_v4f32, v4, var]);
                        let id = b.alloc_id();
                        SpirvBuilder::emit_into(
                            &mut b.functions,
                            op::COMPOSITE_EXTRACT,
                            &[ty_f32, id, v4, u32::from(*axis)],
                        );
                        id
                    } else {
                        c_f0
                    }
                }
                IrOp::IAdd(a, rhs) => {
                    let id = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::I_ADD, &[ty_u32, id, get(*a, &val_map), get(*rhs, &val_map)]);
                    id
                }
                IrOp::ISub(a, rhs) => {
                    let id = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::I_SUB, &[ty_u32, id, get(*a, &val_map), get(*rhs, &val_map)]);
                    id
                }
                IrOp::IMul(a, rhs) => {
                    let id = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::I_MUL, &[ty_u32, id, get(*a, &val_map), get(*rhs, &val_map)]);
                    id
                }
                IrOp::BitAnd(a, rhs) => {
                    let id = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::BITWISE_AND, &[ty_u32, id, get(*a, &val_map), get(*rhs, &val_map)]);
                    id
                }
                IrOp::BitOr(a, rhs) => {
                    let id = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::BITWISE_OR, &[ty_u32, id, get(*a, &val_map), get(*rhs, &val_map)]);
                    id
                }
                IrOp::BitXor(a, rhs) => {
                    let id = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::BITWISE_XOR, &[ty_u32, id, get(*a, &val_map), get(*rhs, &val_map)]);
                    id
                }
                IrOp::BitNot(a) => {
                    let id = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::NOT, &[ty_u32, id, get(*a, &val_map)]);
                    id
                }
                IrOp::Shl(a, rhs) => {
                    let id = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::SHIFT_LEFT_LOGICAL, &[ty_u32, id, get(*a, &val_map), get(*rhs, &val_map)]);
                    id
                }
                IrOp::LShr(a, rhs) => {
                    let id = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::SHIFT_RIGHT_LOGICAL, &[ty_u32, id, get(*a, &val_map), get(*rhs, &val_map)]);
                    id
                }
                IrOp::AShr(a, rhs) => {
                    let id = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::SHIFT_RIGHT_ARITHMETIC, &[ty_u32, id, get(*a, &val_map), get(*rhs, &val_map)]);
                    id
                }
                IrOp::UMin(a, rhs) => {
                    let id = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::EXT_INST, &[ty_u32, id, glsl_ext, glsl::U_MIN, get(*a, &val_map), get(*rhs, &val_map)]);
                    id
                }
                IrOp::UMax(a, rhs) => {
                    let id = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::EXT_INST, &[ty_u32, id, glsl_ext, glsl::U_MAX, get(*a, &val_map), get(*rhs, &val_map)]);
                    id
                }
                IrOp::SMin(a, rhs) => {
                    let id = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::EXT_INST, &[ty_u32, id, glsl_ext, glsl::S_MIN, get(*a, &val_map), get(*rhs, &val_map)]);
                    id
                }
                IrOp::SMax(a, rhs) => {
                    let id = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::EXT_INST, &[ty_u32, id, glsl_ext, glsl::S_MAX, get(*a, &val_map), get(*rhs, &val_map)]);
                    id
                }
                IrOp::BitFieldExtractU { base, offset, count } => {
                    let id = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::BIT_FIELD_U_EXTRACT, &[ty_u32, id, get(*base, &val_map), get(*offset, &val_map), get(*count, &val_map)]);
                    id
                }
                IrOp::BitFieldExtractS { base, offset, count } => {
                    let id = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::BIT_FIELD_S_EXTRACT, &[ty_u32, id, get(*base, &val_map), get(*offset, &val_map), get(*count, &val_map)]);
                    id
                }
                IrOp::BitReverse(a) => {
                    let id = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::BIT_REVERSE, &[ty_u32, id, get(*a, &val_map)]);
                    id
                }
                IrOp::BitCount(a) => {
                    let id = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::BIT_COUNT, &[ty_u32, id, get(*a, &val_map)]);
                    id
                }
                IrOp::FindILsb(a) => {
                    let id = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::EXT_INST, &[ty_u32, id, glsl_ext, glsl::FIND_I_LSB, get(*a, &val_map)]);
                    id
                }
                IrOp::FindUMsb(a) => {
                    let id = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::EXT_INST, &[ty_u32, id, glsl_ext, glsl::FIND_U_MSB, get(*a, &val_map)]);
                    id
                }
                IrOp::FAdd(a, rhs) => {
                    let id = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::F_ADD, &[ty_f32, id, get(*a, &val_map), get(*rhs, &val_map)]);
                    id
                }
                IrOp::FSub(a, rhs) => {
                    let id = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::F_SUB, &[ty_f32, id, get(*a, &val_map), get(*rhs, &val_map)]);
                    id
                }
                IrOp::FMul(a, rhs) => {
                    let id = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::F_MUL, &[ty_f32, id, get(*a, &val_map), get(*rhs, &val_map)]);
                    id
                }
                IrOp::FFma(a, rhs, c) => {
                    // fused, NoContraction (reference EmitFPFma32, spirvEmitterAlu.cpp:201-205)
                    let id = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::EXT_INST, &[ty_f32, id, glsl_ext, glsl::FMA, get(*a, &val_map), get(*rhs, &val_map), get(*c, &val_map)]);
                    b.decorate(id, deco::NO_CONTRACTION, &[]);
                    id
                }
                IrOp::FMad(a, rhs, c) => {
                    // unfused multiply then add, both NoContraction (reference EmitFPMad32,
                    // spirvEmitterAlu.cpp:207-220)
                    let p = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::F_MUL, &[ty_f32, p, get(*a, &val_map), get(*rhs, &val_map)]);
                    b.decorate(p, deco::NO_CONTRACTION, &[]);
                    let id = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::F_ADD, &[ty_f32, id, p, get(*c, &val_map)]);
                    b.decorate(id, deco::NO_CONTRACTION, &[]);
                    id
                }
                IrOp::FMin(a, rhs) | IrOp::FMax(a, rhs) => {
                    let c_abs = get_const_u32(&mut b, &mut u32_consts, 0x7fff_ffff);
                    let max = matches!(inst.op, IrOp::FMax(..));
                    emit_guest_min_max(&mut b, ty_f32, ty_u32, ty_bool, c0, c_abs, get(*a, &val_map), get(*rhs, &val_map), max)
                }
                IrOp::FAbs(a) => {
                    let id = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::EXT_INST, &[ty_f32, id, glsl_ext, glsl::F_ABS, get(*a, &val_map)]);
                    id
                }
                IrOp::FNeg(a) => {
                    let id = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::F_NEGATE, &[ty_f32, id, get(*a, &val_map)]);
                    id
                }
                IrOp::FClamp(a) => {
                    let id = b.alloc_id();
                    // DX10 clamp: NaN -> 0 (reference EmitFPSaturate32, spirvEmitterAlu.cpp:291-295)
                    SpirvBuilder::emit_into(&mut b.functions, op::EXT_INST, &[ty_f32, id, glsl_ext, glsl::N_CLAMP, get(*a, &val_map), c_f0, c_f1]);
                    id
                }
                IrOp::FRcp(a) => {
                    let id = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::F_DIV, &[ty_f32, id, c_f1, get(*a, &val_map)]);
                    id
                }
                IrOp::FSqrt(a) => {
                    let id = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::EXT_INST, &[ty_f32, id, glsl_ext, glsl::SQRT, get(*a, &val_map)]);
                    id
                }
                IrOp::FRsq(a) => {
                    let id = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::EXT_INST, &[ty_f32, id, glsl_ext, glsl::INVERSE_SQRT, get(*a, &val_map)]);
                    id
                }
                IrOp::FExp2(a) => {
                    let id = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::EXT_INST, &[ty_f32, id, glsl_ext, glsl::EXP2, get(*a, &val_map)]);
                    id
                }
                IrOp::FLog2(a) => {
                    let id = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::EXT_INST, &[ty_f32, id, glsl_ext, glsl::LOG2, get(*a, &val_map)]);
                    id
                }
                IrOp::FSin(a) => {
                    let id = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::EXT_INST, &[ty_f32, id, glsl_ext, glsl::SIN, get(*a, &val_map)]);
                    id
                }
                IrOp::FCos(a) => {
                    let id = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::EXT_INST, &[ty_f32, id, glsl_ext, glsl::COS, get(*a, &val_map)]);
                    id
                }
                IrOp::FFloor(a) => {
                    let id = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::EXT_INST, &[ty_f32, id, glsl_ext, glsl::FLOOR, get(*a, &val_map)]);
                    id
                }
                IrOp::FCeil(a) => {
                    let id = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::EXT_INST, &[ty_f32, id, glsl_ext, glsl::CEIL, get(*a, &val_map)]);
                    id
                }
                IrOp::FTrunc(a) => {
                    let id = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::EXT_INST, &[ty_f32, id, glsl_ext, glsl::TRUNC, get(*a, &val_map)]);
                    id
                }
                IrOp::FRoundEven(a) => {
                    let id = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::EXT_INST, &[ty_f32, id, glsl_ext, glsl::ROUND_EVEN, get(*a, &val_map)]);
                    id
                }
                IrOp::FFract(a) => {
                    let id = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::EXT_INST, &[ty_f32, id, glsl_ext, glsl::FRACT, get(*a, &val_map)]);
                    id
                }
                IrOp::F32ToI32(a) | IrOp::F32ToU32(a) => {
                    // saturating truncation, NaN -> 0 (reference EmitF32ToU32,
                    // spirvEmitterAlu.cpp:61-79): clamp keeps OpConvertFTo* defined
                    let signed = matches!(inst.op, IrOp::F32ToI32(_));
                    let src = get(*a, &val_map);
                    let lo = get_f32_const(&mut b, &mut f32_consts, if signed { 0xcf00_0000 } else { 0 });
                    let hi = get_f32_const(&mut b, &mut f32_consts, if signed { 0x4eff_ffff } else { 0x4f7f_ffff });
                    let lim = get_f32_const(&mut b, &mut f32_consts, if signed { 0x4f00_0000 } else { 0x4f80_0000 });
                    let sat = get_const_u32(&mut b, &mut u32_consts, if signed { 0x7fff_ffff } else { 0xffff_ffff });
                    let clamped = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::EXT_INST, &[ty_f32, clamped, glsl_ext, glsl::N_CLAMP, src, lo, hi]);
                    let conv = b.alloc_id();
                    if signed {
                        let si = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::CONVERT_F_TO_S, &[ty_i32, si, clamped]);
                        SpirvBuilder::emit_into(&mut b.functions, op::BITCAST, &[ty_u32, conv, si]);
                    } else {
                        SpirvBuilder::emit_into(&mut b.functions, op::CONVERT_F_TO_U, &[ty_u32, conv, clamped]);
                    }
                    let above = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::F_ORD_GREATER_THAN_EQUAL, &[ty_bool, above, src, lim]);
                    let high = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::SELECT, &[ty_u32, high, above, sat, conv]);
                    let nan = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::IS_NAN, &[ty_bool, nan, src]);
                    let id = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::SELECT, &[ty_u32, id, nan, c0, high]);
                    id
                }
                IrOp::I32ToF32(a) => {
                    let si = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::BITCAST, &[ty_i32, si, get(*a, &val_map)]);
                    let id = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::CONVERT_S_TO_F, &[ty_f32, id, si]);
                    id
                }
                IrOp::U32ToF32(a) => {
                    let id = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::CONVERT_U_TO_F, &[ty_f32, id, get(*a, &val_map)]);
                    id
                }
                IrOp::BitcastU32ToF32(a) => {
                    let id = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::BITCAST, &[ty_f32, id, get(*a, &val_map)]);
                    id
                }
                IrOp::BitcastF32ToU32(a) => {
                    let id = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::BITCAST, &[ty_u32, id, get(*a, &val_map)]);
                    id
                }
                IrOp::PackHalf2x16(a, rhs) => {
                    let v2 = b.alloc_id();
                    SpirvBuilder::emit_into(
                        &mut b.functions,
                        op::COMPOSITE_CONSTRUCT,
                        &[ty_v2f32, v2, get(*a, &val_map), get(*rhs, &val_map)],
                    );
                    let id = b.alloc_id();
                    SpirvBuilder::emit_into(
                        &mut b.functions,
                        op::EXT_INST,
                        &[ty_u32, id, glsl_ext, glsl::PACK_HALF_2X16, v2],
                    );
                    id
                }
                IrOp::UnpackHalf2x16Lo(a) | IrOp::UnpackHalf2x16Hi(a) | IrOp::F16ToF32(a) => {
                    let v2 = b.alloc_id();
                    SpirvBuilder::emit_into(
                        &mut b.functions,
                        op::EXT_INST,
                        &[ty_v2f32, v2, glsl_ext, glsl::UNPACK_HALF_2X16, get(*a, &val_map)],
                    );
                    let lane = u32::from(matches!(inst.op, IrOp::UnpackHalf2x16Hi(_)));
                    let id = b.alloc_id();
                    SpirvBuilder::emit_into(
                        &mut b.functions,
                        op::COMPOSITE_EXTRACT,
                        &[ty_f32, id, v2, lane],
                    );
                    id
                }
                IrOp::Select { cond, if_true, if_false } => {
                    use psvi_shc_ir::IrType as T;
                    let ty = match value_types.get(if_true) {
                        Some(T::Bool) => ty_bool,
                        Some(T::F32) => ty_f32,
                        _ => ty_u32,
                    };
                    let mut c = get(*cond, &val_map);
                    if value_types.get(cond).is_some_and(|t| *t != T::Bool) {
                        let nz = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::I_NOT_EQUAL, &[ty_bool, nz, c, c0]);
                        c = nz;
                    }
                    let id = b.alloc_id();
                    SpirvBuilder::emit_into(
                        &mut b.functions,
                        op::SELECT,
                        &[ty, id, c, get(*if_true, &val_map), get(*if_false, &val_map)],
                    );
                    id
                }
                IrOp::CmpEq(a, rhs) => {
                    let id = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::I_EQUAL, &[ty_bool, id, get(*a, &val_map), get(*rhs, &val_map)]);
                    id
                }
                IrOp::CmpNe(a, rhs) => {
                    let id = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::I_NOT_EQUAL, &[ty_bool, id, get(*a, &val_map), get(*rhs, &val_map)]);
                    id
                }
                IrOp::CmpLtS(a, rhs) => {
                    let id = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::S_LESS_THAN, &[ty_bool, id, get(*a, &val_map), get(*rhs, &val_map)]);
                    id
                }
                IrOp::CmpLeS(a, rhs) => {
                    let id = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::S_LESS_THAN_EQUAL, &[ty_bool, id, get(*a, &val_map), get(*rhs, &val_map)]);
                    id
                }
                IrOp::CmpGtS(a, rhs) => {
                    let id = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::S_GREATER_THAN, &[ty_bool, id, get(*a, &val_map), get(*rhs, &val_map)]);
                    id
                }
                IrOp::CmpGeS(a, rhs) => {
                    let id = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::S_GREATER_THAN_EQUAL, &[ty_bool, id, get(*a, &val_map), get(*rhs, &val_map)]);
                    id
                }
                IrOp::CmpLtU(a, rhs) => {
                    let id = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::U_LESS_THAN, &[ty_bool, id, get(*a, &val_map), get(*rhs, &val_map)]);
                    id
                }
                IrOp::CmpLeU(a, rhs) => {
                    let id = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::U_LESS_THAN_EQUAL, &[ty_bool, id, get(*a, &val_map), get(*rhs, &val_map)]);
                    id
                }
                IrOp::CmpGtU(a, rhs) => {
                    let id = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::U_GREATER_THAN, &[ty_bool, id, get(*a, &val_map), get(*rhs, &val_map)]);
                    id
                }
                IrOp::CmpGeU(a, rhs) => {
                    let id = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::U_GREATER_THAN_EQUAL, &[ty_bool, id, get(*a, &val_map), get(*rhs, &val_map)]);
                    id
                }
                IrOp::FCmpEq(a, rhs) => {
                    let id = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::F_ORD_EQUAL, &[ty_bool, id, get(*a, &val_map), get(*rhs, &val_map)]);
                    id
                }
                IrOp::FCmpNe(a, rhs) => {
                    let id = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::F_UNORD_NOT_EQUAL, &[ty_bool, id, get(*a, &val_map), get(*rhs, &val_map)]);
                    id
                }
                IrOp::FCmpLt(a, rhs) => {
                    let id = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::F_ORD_LESS_THAN, &[ty_bool, id, get(*a, &val_map), get(*rhs, &val_map)]);
                    id
                }
                IrOp::FCmpLe(a, rhs) => {
                    let id = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::F_ORD_LESS_THAN_EQUAL, &[ty_bool, id, get(*a, &val_map), get(*rhs, &val_map)]);
                    id
                }
                IrOp::FCmpGt(a, rhs) => {
                    let id = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::F_ORD_GREATER_THAN, &[ty_bool, id, get(*a, &val_map), get(*rhs, &val_map)]);
                    id
                }
                IrOp::FCmpGe(a, rhs) => {
                    let id = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::F_ORD_GREATER_THAN_EQUAL, &[ty_bool, id, get(*a, &val_map), get(*rhs, &val_map)]);
                    id
                }
                IrOp::BoolNot(a) => {
                    let id = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::LOGICAL_NOT, &[ty_bool, id, get(*a, &val_map)]);
                    id
                }
                IrOp::BoolAnd(a, rhs) => {
                    let id = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::LOGICAL_AND, &[ty_bool, id, get(*a, &val_map), get(*rhs, &val_map)]);
                    id
                }
                IrOp::BoolOr(a, rhs) => {
                    let id = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::LOGICAL_OR, &[ty_bool, id, get(*a, &val_map), get(*rhs, &val_map)]);
                    id
                }
                IrOp::BoolXor(a, rhs) => {
                    let id = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::LOGICAL_NOT_EQUAL, &[ty_bool, id, get(*a, &val_map), get(*rhs, &val_map)]);
                    id
                }
                // SHC7: a whole-wave result: the upper half takes the lower half's
                // (EmitDirectInstruction, spirvEmitterProgram.cpp:283-290)
                IrOp::SubgroupReadFirstLane(_) if halves && cur_half == 1 => get(inst.id, &val_map_other),
                IrOp::SubgroupReadFirstLane(a) => {
                    let id = b.alloc_id();
                    SpirvBuilder::emit_into(
                        &mut b.functions,
                        op::GROUP_NON_UNIFORM_BROADCAST_FIRST,
                        &[ty_u32, id, c3, get(*a, &val_map)], // Scope Subgroup = 3
                    );
                    id
                }
                IrOp::GetSubgroupLocalInvocationId => {
                    if let Some(var) = var_subgroup_local_id {
                        let id = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::LOAD, &[ty_u32, id, var]);
                        if halves && cur_half == 1 {
                            // SHCWAVE: the upper half's guest lanes are 32..63
                            // (EmitSubgroupLocalInvocationId, spirvEmitterHelpers.cpp:105-113)
                            let c32 = get_const_u32(&mut b, &mut u32_consts, 32);
                            let r = b.alloc_id();
                            SpirvBuilder::emit_into(&mut b.functions, op::I_ADD, &[ty_u32, r, id, c32]);
                            r
                        } else {
                            id
                        }
                    } else {
                        c0
                    }
                }
                IrOp::SubgroupBallot(a) if halves => {
                    // SHCWAVE: word 0 = the lower half's ballot, word 1 = the upper half's
                    // (ValueEmitContext::Ballot, spirvEmitterProgram.cpp:521-543)
                    let (p0, p1) = if cur_half == 0 { (get(*a, &val_map), get(*a, &val_map_other)) } else { (get(*a, &val_map_other), get(*a, &val_map)) };
                    let lo = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::GROUP_NON_UNIFORM_BALLOT, &[ty_v4u32, lo, c3, p0]);
                    let hi = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::GROUP_NON_UNIFORM_BALLOT, &[ty_v4u32, hi, c3, p1]);
                    let lw = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::COMPOSITE_EXTRACT, &[ty_u32, lw, lo, 0]);
                    let hw = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::COMPOSITE_EXTRACT, &[ty_u32, hw, hi, 0]);
                    let id = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::COMPOSITE_CONSTRUCT, &[ty_v4u32, id, lw, hw, c0, c0]);
                    id
                }
                IrOp::SubgroupBallot(a) => {
                    let id = b.alloc_id();
                    SpirvBuilder::emit_into(
                        &mut b.functions,
                        op::GROUP_NON_UNIFORM_BALLOT,
                        &[ty_v4u32, id, c3, get(*a, &val_map)],
                    );
                    id
                }
                IrOp::SubgroupShuffle(val, lane) if halves => {
                    // SHCWAVE: both halves' values shuffled by lane & 31, bit 5 of the guest lane
                    // picks the half (ValueEmitContext::Shuffle, spirvEmitterProgram.cpp:565-588)
                    let (v0, v1) = if cur_half == 0 { (get(*val, &val_map), get(*val, &val_map_other)) } else { (get(*val, &val_map_other), get(*val, &val_map)) };
                    let l = get(*lane, &val_map);
                    let c31 = get_const_u32(&mut b, &mut u32_consts, 31);
                    let c32 = get_const_u32(&mut b, &mut u32_consts, 32);
                    let phys = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::BITWISE_AND, &[ty_u32, phys, l, c31]);
                    let lo = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::GROUP_NON_UNIFORM_SHUFFLE, &[ty_u32, lo, c3, v0, phys]);
                    let hi = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::GROUP_NON_UNIFORM_SHUFFLE, &[ty_u32, hi, c3, v1, phys]);
                    let bit = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::BITWISE_AND, &[ty_u32, bit, l, c32]);
                    let up = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::I_NOT_EQUAL, &[ty_bool, up, bit, c0]);
                    let id = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::SELECT, &[ty_u32, id, up, hi, lo]);
                    id
                }
                IrOp::SubgroupShuffle(val, lane) => {
                    let id = b.alloc_id();
                    SpirvBuilder::emit_into(
                        &mut b.functions,
                        op::GROUP_NON_UNIFORM_SHUFFLE,
                        &[ty_u32, id, c3, get(*val, &val_map), get(*lane, &val_map)],
                    );
                    id
                }
                IrOp::ExtractElement { composite, index } => {
                    let id = b.alloc_id();
                    SpirvBuilder::emit_into(
                        &mut b.functions,
                        op::COMPOSITE_EXTRACT,
                        &[ty_u32, id, get(*composite, &val_map), u32::from(*index)],
                    );
                    id
                }
                IrOp::BufferLoad { buffer, count, .. } if profile.layout == LayoutVersion::V0 && scalar_empty(buffer.0) => {
                    // SHCBIND: a scalar-empty table reads 0 (see `scalar_empty`)
                    let n = u32::from((*count).max(1));
                    if n == 1 {
                        c0
                    } else {
                        let (ty, k) = if n == 2 { (ty_v2u32, 2) } else { (ty_v4u32, 4) };
                        let id = b.alloc_id();
                        let mut ops = vec![ty, id];
                        ops.extend(std::iter::repeat_n(c0, k));
                        SpirvBuilder::emit_into(&mut b.functions, op::COMPOSITE_CONSTRUCT, &ops);
                        id
                    }
                }
                IrOp::BufferLoad { buffer, dword_offset, count, .. }
                    if profile.layout == LayoutVersion::V0 =>
                {
                    let bi_ = buffer.0 as usize;
                    let di_ = buf_desc.get(bi_).copied().unwrap_or(u32::MAX) as usize; // SHCBIND: descriptor element
                    let (Some(var), Some(&off), Some(&len)) = (var_buffers_array, buf_off.get(di_), buf_len.get(di_)) else {
                        gaps.insert("buffer access without a buffer binding".into());
                        val_map.insert(inst.id, c0);
                        continue;
                    };
                    // Reference PrepareStorageBufferResourceAccess (spirvEmitterMemoryHelpers.cpp:372-378):
                    // never-written slots load through the NonWritable alias when enabled.
                    let load_var = if ro_slot.get(di_).copied().unwrap_or(false) {
                        var_buffers_array_ro.unwrap_or(var)
                    } else {
                        var
                    };
                    let (elem0, bounded30) = buffer_element(&mut b, &mut u32_consts, &defs, &val_map, *dword_offset, off, ty_u32, ty_bool, c2, &get_const_u32);
                    let c_buf = get_const_u32(&mut b, &mut u32_consts, di_ as u32);
                    let use_hw = slot_hw_bounds.get(di_).copied().unwrap_or(false);
                    let n_dw = u32::from((*count).max(1));
                    if !use_hw && (n_dw == 2 || n_dw == 4) {
                        // Coalesced scalar const loads (pull request 211): one bounds check when the
                        // whole vector is in range (and elem0 + n - 1 did not wrap), else the exact
                        // per-dword path (EmitValueOrZeroIfCondition per load,
                        // spirvEmitterMemory.cpp:510-520). With hardware bounds (use_hw) the per-lane
                        // loads below need no software check at all.
                        let ty_vec = if n_dw == 2 { ty_v2u32 } else { ty_v4u32 };
                        let lane_elem = |b: &mut SpirvBuilder, u32_consts: &mut HashMap<u32, u32>, lane: u32| -> u32 {
                            if lane == 0 {
                                elem0
                            } else {
                                let c = get_const_u32(b, u32_consts, lane);
                                let e = b.alloc_id();
                                SpirvBuilder::emit_into(&mut b.functions, op::I_ADD, &[ty_u32, e, elem0, c]);
                                e
                            }
                        };
                        let last = lane_elem(&mut b, &mut u32_consts, n_dw - 1);
                        let last_in = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::U_LESS_THAN, &[ty_bool, last_in, last, len]);
                        let no_wrap = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::U_LESS_THAN_EQUAL, &[ty_bool, no_wrap, elem0, last]);
                        let inb = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::LOGICAL_AND, &[ty_bool, inb, last_in, no_wrap]);
                        begin_loop_body(&mut b, block, &block_labels, &mut loop_merge_done, &mut cur_label);
                        let then_l = b.alloc_id();
                        let else_l = b.alloc_id();
                        let merge_l = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::SELECTION_MERGE, &[merge_l, 0]);
                        SpirvBuilder::emit_into(&mut b.functions, op::BRANCH_CONDITIONAL, &[inb, then_l, else_l]);
                        SpirvBuilder::emit_into(&mut b.functions, op::LABEL, &[then_l]);
                        let mut elems = Vec::with_capacity(n_dw as usize);
                        for lane in 0..n_dw {
                            let elem = lane_elem(&mut b, &mut u32_consts, lane);
                            let ptr = b.alloc_id();
                            SpirvBuilder::emit_into(&mut b.functions, op::ACCESS_CHAIN, &[ty_ptr_ssbo_u32, ptr, load_var, c_buf, c0, elem]);
                            let v = b.alloc_id();
                            SpirvBuilder::emit_into(&mut b.functions, op::LOAD, &[ty_u32, v, ptr]);
                            elems.push(v);
                        }
                        let then_vec = b.alloc_id();
                        let mut cops = vec![ty_vec, then_vec];
                        cops.extend(&elems);
                        SpirvBuilder::emit_into(&mut b.functions, op::COMPOSITE_CONSTRUCT, &cops);
                        SpirvBuilder::emit_into(&mut b.functions, op::BRANCH, &[merge_l]);
                        SpirvBuilder::emit_into(&mut b.functions, op::LABEL, &[else_l]);
                        cur_label = else_l;
                        let mut parts = Vec::new();
                        for lane in 0..n_dw {
                            let elem = lane_elem(&mut b, &mut u32_consts, lane);
                            let inb2 = b.alloc_id();
                            SpirvBuilder::emit_into(&mut b.functions, op::U_LESS_THAN, &[ty_bool, inb2, elem, len]);
                            let pre2 = cur_label;
                            let (then_l2, merge_l2) = open_selection(&mut b, inb2);
                            let ptr = b.alloc_id();
                            SpirvBuilder::emit_into(&mut b.functions, op::ACCESS_CHAIN, &[ty_ptr_ssbo_u32, ptr, load_var, c_buf, c0, elem]);
                            let v = b.alloc_id();
                            SpirvBuilder::emit_into(&mut b.functions, op::LOAD, &[ty_u32, v, ptr]);
                            close_selection(&mut b, merge_l2);
                            let r = b.alloc_id();
                            SpirvBuilder::emit_into(&mut b.functions, op::PHI, &[ty_u32, r, v, then_l2, c0, pre2]);
                            cur_label = merge_l2;
                            parts.push(r);
                        }
                        let else_vec = b.alloc_id();
                        let mut eops = vec![ty_vec, else_vec];
                        eops.extend(&parts);
                        SpirvBuilder::emit_into(&mut b.functions, op::COMPOSITE_CONSTRUCT, &eops);
                        let else_exit = cur_label;
                        SpirvBuilder::emit_into(&mut b.functions, op::BRANCH, &[merge_l]);
                        SpirvBuilder::emit_into(&mut b.functions, op::LABEL, &[merge_l]);
                        cur_label = merge_l;
                        let res = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::PHI, &[ty_vec, res, then_vec, then_l, else_vec, else_exit]);
                        res
                    } else {
                        let mut parts = Vec::new();
                        for lane in 0..u32::from((*count).max(1)) {
                            let mut elem = if lane == 0 {
                                elem0
                            } else {
                                let c = get_const_u32(&mut b, &mut u32_consts, lane);
                                let e = b.alloc_id();
                                SpirvBuilder::emit_into(&mut b.functions, op::I_ADD, &[ty_u32, e, elem0, c]);
                                e
                            };
                            if use_hw {
                                // VK_EXT_robustness2 (robustBufferAccess2 + alignment <= 4 + nullDescriptor,
                                // with unformatted ranges truncated to multiples of 4): each 4-byte scalar
                                // load is bounds-checked by hardware and returns 0 OOB
                                // (EmitStorageElementInBounds spirvEmitterMemoryHelpers.cpp:498-506;
                                // EmitReadConstBuffer 32-bit wrap guard spirvEmitterMemory.cpp:2277-2284).
                                if !bounded30 || lane > 0 {
                                    elem = clamp_dword_elem(&mut b, &mut u32_consts, elem, ty_u32, glsl_ext, &get_const_u32);
                                }
                                let ptr = b.alloc_id();
                                SpirvBuilder::emit_into(&mut b.functions, op::ACCESS_CHAIN, &[ty_ptr_ssbo_u32, ptr, load_var, c_buf, c0, elem]);
                                let v = b.alloc_id();
                                SpirvBuilder::emit_into(&mut b.functions, op::LOAD, &[ty_u32, v, ptr]);
                                parts.push(v);
                            } else {
                                // out of the bound range reads 0 (EmitValueOrZeroIfCondition around the
                                // load, spirvEmitterMemory.cpp:510-520)
                                let inb = b.alloc_id();
                                SpirvBuilder::emit_into(&mut b.functions, op::U_LESS_THAN, &[ty_bool, inb, elem, len]);
                                begin_loop_body(&mut b, block, &block_labels, &mut loop_merge_done, &mut cur_label);
                                let pre = cur_label;
                                let (then_l, merge_l) = open_selection(&mut b, inb);
                                let ptr = b.alloc_id();
                                SpirvBuilder::emit_into(&mut b.functions, op::ACCESS_CHAIN, &[ty_ptr_ssbo_u32, ptr, load_var, c_buf, c0, elem]);
                                let v = b.alloc_id();
                                SpirvBuilder::emit_into(&mut b.functions, op::LOAD, &[ty_u32, v, ptr]);
                                close_selection(&mut b, merge_l);
                                let r = b.alloc_id();
                                SpirvBuilder::emit_into(&mut b.functions, op::PHI, &[ty_u32, r, v, then_l, c0, pre]);
                                cur_label = merge_l;
                                parts.push(r);
                            }
                        }
                        match parts.len() {
                            1 => parts[0],
                            n => {
                                let id = b.alloc_id();
                                let ty = if n == 2 { ty_v2u32 } else { ty_v4u32 };
                                let mut ops = vec![ty, id];
                                ops.extend(&parts);
                                SpirvBuilder::emit_into(&mut b.functions, op::COMPOSITE_CONSTRUCT, &ops);
                                id
                            }
                        }
                    }
                }
                IrOp::BufferStore { buffer, dword_offset, values } if profile.layout == LayoutVersion::V0 => {
                    let bi_ = buffer.0 as usize;
                    let di_ = buf_desc.get(bi_).copied().unwrap_or(u32::MAX) as usize; // SHCBIND: descriptor element
                    let (Some(var), Some(&off), Some(&len)) = (var_buffers_array, buf_off.get(di_), buf_len.get(di_)) else {
                        gaps.insert("buffer access without a buffer binding".into());
                        continue;
                    };
                    let (elem0, bounded30) = buffer_element(&mut b, &mut u32_consts, &defs, &val_map, *dword_offset, off, ty_u32, ty_bool, c2, &get_const_u32);
                    let c_buf = get_const_u32(&mut b, &mut u32_consts, di_ as u32);
                    let use_hw = slot_hw_bounds.get(di_).copied().unwrap_or(false);
                    for (lane, &v) in values.iter().enumerate() {
                        let mut elem = if lane == 0 {
                            elem0
                        } else {
                            let c = get_const_u32(&mut b, &mut u32_consts, lane as u32);
                            let e = b.alloc_id();
                            SpirvBuilder::emit_into(&mut b.functions, op::I_ADD, &[ty_u32, e, elem0, c]);
                            e
                        };
                        if use_hw {
                            // VK_EXT_robustness2 (robustBufferAccess2 + alignment <= 4 + nullDescriptor,
                            // with unformatted ranges truncated to multiples of 4): each 4-byte scalar
                            // OOB store is discarded without modifying memory
                            // (StoreWordPrepared spirvEmitterMemory.cpp:786-798).
                            if !bounded30 || lane > 0 {
                                elem = clamp_dword_elem(&mut b, &mut u32_consts, elem, ty_u32, glsl_ext, &get_const_u32);
                            }
                            let ptr = b.alloc_id();
                            SpirvBuilder::emit_into(&mut b.functions, op::ACCESS_CHAIN, &[ty_ptr_ssbo_u32, ptr, var, c_buf, c0, elem]);
                            SpirvBuilder::emit_into(&mut b.functions, op::STORE, &[ptr, get(v, &val_map)]);
                        } else {
                            // out of range: no store (spirvEmitterMemory.cpp:700-722)
                            let inb = b.alloc_id();
                            SpirvBuilder::emit_into(&mut b.functions, op::U_LESS_THAN, &[ty_bool, inb, elem, len]);
                            begin_loop_body(&mut b, block, &block_labels, &mut loop_merge_done, &mut cur_label);
                            let (_then_l, merge_l) = open_selection(&mut b, inb);
                            let ptr = b.alloc_id();
                            SpirvBuilder::emit_into(&mut b.functions, op::ACCESS_CHAIN, &[ty_ptr_ssbo_u32, ptr, var, c_buf, c0, elem]);
                            SpirvBuilder::emit_into(&mut b.functions, op::STORE, &[ptr, get(v, &val_map)]);
                            close_selection(&mut b, merge_l);
                            cur_label = merge_l;
                        }
                    }
                    0
                }
                IrOp::BufferAtomic { buffer, dword_offset, op: atomic_op, value, compare } if profile.layout == LayoutVersion::V0 => {
                    let bi_ = buffer.0 as usize;
                    let di_ = buf_desc.get(bi_).copied().unwrap_or(u32::MAX) as usize; // SHCBIND: descriptor element
                    let (Some(var), Some(&off), Some(&len)) = (var_buffers_array, buf_off.get(di_), buf_len.get(di_)) else {
                        gaps.insert("buffer access without a buffer binding".into());
                        val_map.insert(inst.id, c0);
                        continue;
                    };
                    let spv_op = match atomic_op {
                        AtomicOp::Add => Some(op::ATOMIC_I_ADD),
                        AtomicOp::Sub => Some(op::ATOMIC_I_SUB),
                        AtomicOp::Swap => Some(op::ATOMIC_EXCHANGE),
                        AtomicOp::SMin => Some(op::ATOMIC_S_MIN),
                        AtomicOp::UMin => Some(op::ATOMIC_U_MIN),
                        AtomicOp::SMax => Some(op::ATOMIC_S_MAX),
                        AtomicOp::UMax => Some(op::ATOMIC_U_MAX),
                        AtomicOp::And => Some(op::ATOMIC_AND),
                        AtomicOp::Or => Some(op::ATOMIC_OR),
                        AtomicOp::Xor => Some(op::ATOMIC_XOR),
                        AtomicOp::CmpSwap => Some(op::ATOMIC_COMPARE_EXCHANGE),
                        _ => None,
                    };
                    let float_minmax = matches!(atomic_op, AtomicOp::FMin | AtomicOp::FMax);
                    let Some(spv_op) = spv_op.or(float_minmax.then_some(op::ATOMIC_COMPARE_EXCHANGE)) else {
                        // other ops have no lowering: never an integer substitute
                        return Err(SafeReason::SpirvEmit(format!("buffer atomic {atomic_op:?} has no lowering")));
                    };
                    let (elem, _) = buffer_element(&mut b, &mut u32_consts, &defs, &val_map, *dword_offset, off, ty_u32, ty_bool, c2, &get_const_u32);
                    let c_buf = get_const_u32(&mut b, &mut u32_consts, di_ as u32);
                    let inb = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::U_LESS_THAN, &[ty_bool, inb, elem, len]);
                    begin_loop_body(&mut b, block, &block_labels, &mut loop_merge_done, &mut cur_label);
                    let pre = cur_label;
                    let (then_l, merge_l) = open_selection(&mut b, inb);
                    let ptr = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::ACCESS_CHAIN, &[ty_ptr_ssbo_u32, ptr, var, c_buf, c0, elem]);
                    let mut then_end = then_l;
                    let v = if float_minmax {
                        // BUFFER_ATOMIC_FMIN/FMAX: compare-exchange loop with the reference's
                        // float ordering (BufferAtomicFMin32/FMax32, Memory.cpp:1056-1059;
                        // EmitBufferFloatAtomic spirvEmitterMemory.cpp:2134-2141)
                        let k = |b: &mut SpirvBuilder, c: &mut HashMap<u32, u32>, v: u32| get_const_u32(b, c, v);
                        let (old, end) = float_atomic_cas_loop(&mut b, &mut u32_consts, &k, ty_u32, ty_bool, ptr, get(*value, &val_map), *atomic_op == AtomicOp::FMax, c1, c0);
                        then_end = end;
                        old
                    } else {
                        let v = b.alloc_id();
                        if *atomic_op == AtomicOp::CmpSwap {
                            // OpAtomicCompareExchange: Value = new data, Comparator = compare
                            let cmp = compare.map_or(c0, |c| get(c, &val_map));
                            SpirvBuilder::emit_into(&mut b.functions, spv_op, &[ty_u32, v, ptr, c1, c0, c0, get(*value, &val_map), cmp]);
                        } else {
                            SpirvBuilder::emit_into(&mut b.functions, spv_op, &[ty_u32, v, ptr, c1, c0, get(*value, &val_map)]);
                        }
                        v
                    };
                    // SHCWAVE: OpMemoryBarrier(Device, AcquireRelease | UniformMemory) after every
                    // buffer atomic (reference EmitAtomicMemoryBarrier, spirvEmitterMemoryHelpers.cpp:829-842)
                    let fsem = get_const_u32(&mut b, &mut u32_consts, 0x48);
                    SpirvBuilder::emit_into(&mut b.functions, op::MEMORY_BARRIER, &[c1, fsem]);
                    close_selection(&mut b, merge_l);
                    let r = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::PHI, &[ty_u32, r, v, then_end, c0, pre]);
                    cur_label = merge_l;
                    r
                }
                IrOp::BufferAtomic64 { buffer, byte_offset, op: atomic_op, value_lo, value_hi } if profile.layout == LayoutVersion::V0 => {
                    // EmitBufferAtomic64 (spirvEmitterMemory.cpp:2408-2447): the byte address
                    // selects a qword of the buffer's u64 view; the value is the VGPR pair,
                    // the old qword returns as a pair (low dword first)
                    let bi_ = buffer.0 as usize;
                    let di_ = buf_desc.get(bi_).copied().unwrap_or(u32::MAX) as usize; // SHCBIND: descriptor element
                    let (Some(var), Some(&off), Some(&len)) = (var_buffers_array64, buf_off.get(di_), buf_len.get(di_)) else {
                        gaps.insert("64-bit buffer atomic without a buffer binding".into());
                        let pair = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::COMPOSITE_CONSTRUCT, &[ty_v2u32, pair, c0, c0]);
                        val_map.insert(inst.id, pair);
                        continue;
                    };
                    let spv_op = match atomic_op {
                        AtomicOp::Add => op::ATOMIC_I_ADD,
                        AtomicOp::UMin => op::ATOMIC_U_MIN,
                        AtomicOp::And => op::ATOMIC_AND,
                        _ => return Err(SafeReason::SpirvEmit(format!("64-bit buffer atomic {atomic_op:?} has no lowering"))),
                    };
                    // the byte address plus the descriptor prefix, saturating on wrap like the
                    // 32-bit path, then the qword index
                    let xa = get(*byte_offset, &val_map);
                    let sum = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::I_ADD, &[ty_u32, sum, xa, off]);
                    let ge = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::U_GREATER_THAN_EQUAL, &[ty_bool, ge, sum, off]);
                    let cmax = get_const_u32(&mut b, &mut u32_consts, u32::MAX);
                    let addr = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::SELECT, &[ty_u32, addr, ge, sum, cmax]);
                    let c3 = get_const_u32(&mut b, &mut u32_consts, 3);
                    let elem = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::SHIFT_RIGHT_LOGICAL, &[ty_u32, elem, addr, c3]);
                    let c1k = get_const_u32(&mut b, &mut u32_consts, 1);
                    let len_q = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::SHIFT_RIGHT_LOGICAL, &[ty_u32, len_q, len, c1k]);
                    let c_buf = get_const_u32(&mut b, &mut u32_consts, di_ as u32);
                    let inb = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::U_LESS_THAN, &[ty_bool, inb, elem, len_q]);
                    begin_loop_body(&mut b, block, &block_labels, &mut loop_merge_done, &mut cur_label);
                    let pre = cur_label;
                    let (then_l, merge_l) = open_selection(&mut b, inb);
                    let ptr = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::ACCESS_CHAIN, &[ty_ptr_ssbo_u64, ptr, var, c_buf, c0, elem]);
                    let pack = |b: &mut SpirvBuilder, lo: u32, hi: u32| -> u32 {
                        let lo64 = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::U_CONVERT, &[ty_u64, lo64, lo]);
                        let hi64 = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::U_CONVERT, &[ty_u64, hi64, hi]);
                        let sh = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::SHIFT_LEFT_LOGICAL, &[ty_u64, sh, hi64, c32]);
                        let packed = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::BITWISE_OR, &[ty_u64, packed, lo64, sh]);
                        packed
                    };
                    let val64 = pack(&mut b, get(*value_lo, &val_map), get(*value_hi, &val_map));
                    let v = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, spv_op, &[ty_u64, v, ptr, c1, c0, val64]);
                    // same trailing barrier as the 32-bit path (EmitAtomicMemoryBarrier,
                    // spirvEmitterMemoryHelpers.cpp:829-842)
                    let fsem = get_const_u32(&mut b, &mut u32_consts, 0x48);
                    SpirvBuilder::emit_into(&mut b.functions, op::MEMORY_BARRIER, &[c1, fsem]);
                    close_selection(&mut b, merge_l);
                    let r = b.alloc_id();
                    let z64 = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.types_globals, op::CONSTANT, &[ty_u64, z64, 0, 0]);
                    SpirvBuilder::emit_into(&mut b.functions, op::PHI, &[ty_u64, r, v, then_l, z64, pre]);
                    cur_label = merge_l;
                    // the old qword back as a Vec2U32 (index 0 = low dword)
                    let lo = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::U_CONVERT, &[ty_u32, lo, r]);
                    let hi_sh = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::SHIFT_RIGHT_LOGICAL, &[ty_u64, hi_sh, r, c32]);
                    let hi = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::U_CONVERT, &[ty_u32, hi, hi_sh]);
                    let pair = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::COMPOSITE_CONSTRUCT, &[ty_v2u32, pair, lo, hi]);
                    pair
                }
                IrOp::BufferLoadFormat { buffer, byte_address, components, typed_format, data_bits, component_count } if profile.layout == LayoutVersion::V0 => {
                    let n = u32::from((*components).clamp(1, 4));
                    let bi_ = buffer.0 as usize;
                    let di_ = buf_desc.get(bi_).copied().unwrap_or(u32::MAX) as usize; // SHCBIND: descriptor element
                    let spec = ir.specialization.as_ref().and_then(|sp| sp.buffers.get(bi_)).copied();
                    let fmt = if *typed_format != 0 { Some(*typed_format) } else { spec.map(|x| x.descriptor_format) };
                    let info = fmt.and_then(format_info);
                    let zero_result = |b: &mut SpirvBuilder| {
                        if n == 1 {
                            c0
                        } else {
                            let id = b.alloc_id();
                            SpirvBuilder::emit_into(&mut b.functions, op::COMPOSITE_CONSTRUCT, &[ty_v4u32, id, c0, c0, c0, c0]);
                            id
                        }
                    };
                    let (Some(var), Some(&off), Some(&len)) = (var_buffers_array, buf_off.get(di_), buf_len.get(di_)) else {
                        gaps.insert("buffer access without a buffer binding".into());
                        let z = zero_result(&mut b);
                        val_map.insert(inst.id, z);
                        continue;
                    };
                    let load_var = if ro_slot.get(di_).copied().unwrap_or(false) {
                        var_buffers_array_ro.unwrap_or(var)
                    } else {
                        var
                    };
                    let Some(info) = info else {
                        if fmt != Some(0) {
                            gaps.insert(format!("formatted buffer access (format {} not lowered)", fmt.unwrap_or(u32::MAX)));
                            let z = zero_result(&mut b);
                            val_map.insert(inst.id, z);
                            continue;
                        }
                        // an invalid descriptor format reads raw dwords, each bounds-checked
                        // (LoadRawBuffer, spirvEmitterMemory.cpp:1439-1502)
                        let a = get(*byte_address, &val_map);
                        let c_buf = get_const_u32(&mut b, &mut u32_consts, di_ as u32);
                        let use_hw = slot_hw_bounds.get(di_).copied().unwrap_or(false);
                        let mut out = Vec::new();
                        for c in 0..n {
                            let byte = if c == 0 {
                                a
                            } else {
                                let k = get_const_u32(&mut b, &mut u32_consts, 4 * c);
                                let x = b.alloc_id();
                                SpirvBuilder::emit_into(&mut b.functions, op::I_ADD, &[ty_u32, x, a, k]);
                                x
                            };
                            let sum = b.alloc_id();
                            SpirvBuilder::emit_into(&mut b.functions, op::I_ADD, &[ty_u32, sum, byte, off]);
                            let ge = b.alloc_id();
                            SpirvBuilder::emit_into(&mut b.functions, op::U_GREATER_THAN_EQUAL, &[ty_bool, ge, sum, off]);
                            let cmax = get_const_u32(&mut b, &mut u32_consts, u32::MAX);
                            let addr = b.alloc_id();
                            SpirvBuilder::emit_into(&mut b.functions, op::SELECT, &[ty_u32, addr, ge, sum, cmax]);
                            let elem = b.alloc_id();
                            SpirvBuilder::emit_into(&mut b.functions, op::SHIFT_RIGHT_LOGICAL, &[ty_u32, elem, addr, c2]);
                            if use_hw {
                                // elem = addr >> 2 <= 0x3fff_ffff, so elem * 4 cannot wrap 32 bits.
                                let ptr = b.alloc_id();
                                SpirvBuilder::emit_into(&mut b.functions, op::ACCESS_CHAIN, &[ty_ptr_ssbo_u32, ptr, load_var, c_buf, c0, elem]);
                                let v = b.alloc_id();
                                SpirvBuilder::emit_into(&mut b.functions, op::LOAD, &[ty_u32, v, ptr]);
                                out.push(v);
                            } else {
                                let inb = b.alloc_id();
                                SpirvBuilder::emit_into(&mut b.functions, op::U_LESS_THAN, &[ty_bool, inb, elem, len]);
                                begin_loop_body(&mut b, block, &block_labels, &mut loop_merge_done, &mut cur_label);
                                let pre = cur_label;
                                let (then_l, merge_l) = open_selection(&mut b, inb);
                                let ptr = b.alloc_id();
                                SpirvBuilder::emit_into(&mut b.functions, op::ACCESS_CHAIN, &[ty_ptr_ssbo_u32, ptr, load_var, c_buf, c0, elem]);
                                let v = b.alloc_id();
                                SpirvBuilder::emit_into(&mut b.functions, op::LOAD, &[ty_u32, v, ptr]);
                                close_selection(&mut b, merge_l);
                                let r = b.alloc_id();
                                SpirvBuilder::emit_into(&mut b.functions, op::PHI, &[ty_u32, r, v, then_l, c0, pre]);
                                cur_label = merge_l;
                                out.push(r);
                            }
                        }
                        let res = if n == 1 {
                            out[0]
                        } else {
                            while out.len() < 4 {
                                out.push(c0);
                            }
                            let id = b.alloc_id();
                            SpirvBuilder::emit_into(&mut b.functions, op::COMPOSITE_CONSTRUCT, &[ty_v4u32, id, out[0], out[1], out[2], out[3]]);
                            id
                        };
                        val_map.insert(inst.id, res);
                        continue;
                    };
                    // the components each output dword takes (ResolveFormattedSource,
                    // spirvEmitterMemory.cpp:604-621; BufferFormat.h:36-49). D16 forms decode
                    // `component_count` 16-bit components and repack them two per dword
                    // (LoadFormattedPrepared, spirvEmitterMemory.cpp:978-1028)
                    let d16 = *data_bits == 16;
                    let elem_count = if d16 { u32::from(*component_count).max(1) } else { n };
                    let swizzle = spec.map_or(0xfac, |x| x.descriptor_swizzle);
                    let mut sources = Vec::new();
                    for c in 0..elem_count {
                        let src = if *typed_format != 0 {
                            if c < info.count { FmtSource::Memory(c) } else { FmtSource::Zero }
                        } else {
                            match (swizzle >> (3 * c)) & 7 {
                                0 => FmtSource::Zero,
                                1 => FmtSource::One,
                                k @ 4..=7 => FmtSource::Memory((k - 4) % info.count),
                                _ => {
                                    gaps.insert("buffer descriptor with a reserved dst_sel".into());
                                    FmtSource::Zero
                                }
                            }
                        };
                        sources.push(src);
                    }
                    let one_bits = if info.integer() { 1 } else { 0x3f80_0000 };
                    let constant = |b: &mut SpirvBuilder, consts: &mut HashMap<u32, u32>, src: FmtSource| match src {
                        FmtSource::One => get_const_u32(b, consts, one_bits),
                        _ => c0,
                    };
                    // the whole format span in range (PrepareFormattedMemory :907-930)
                    let a = get(*byte_address, &val_map);
                    let sum = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::I_ADD, &[ty_u32, sum, a, off]);
                    let ge = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::U_GREATER_THAN_EQUAL, &[ty_bool, ge, sum, off]);
                    let cmax = get_const_u32(&mut b, &mut u32_consts, u32::MAX);
                    let start = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::SELECT, &[ty_u32, start, ge, sum, cmax]);
                    let span = get_const_u32(&mut b, &mut u32_consts, info.byte_size - 1);
                    let end = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::I_ADD, &[ty_u32, end, start, span]);
                    let last = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::SHIFT_RIGHT_LOGICAL, &[ty_u32, last, end, c2]);
                    let no_wrap = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::U_GREATER_THAN_EQUAL, &[ty_bool, no_wrap, end, start]);
                    let fits = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::U_LESS_THAN, &[ty_bool, fits, last, len]);
                    let inb = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::LOGICAL_AND, &[ty_bool, inb, no_wrap, fits]);
                    let align = get_const_u32(&mut b, &mut u32_consts, !(info.byte_size.min(4) - 1));
                    let base = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::BITWISE_AND, &[ty_u32, base, start, align]);
                    let oob: Vec<u32> = sources.iter().map(|&src| constant(&mut b, &mut u32_consts, src)).collect();
                    let c_buf = get_const_u32(&mut b, &mut u32_consts, di_ as u32);
                    begin_loop_body(&mut b, block, &block_labels, &mut loop_merge_done, &mut cur_label);
                    let pre = cur_label;
                    let (then_l, merge_l) = open_selection(&mut b, inb);
                    let mut vals = Vec::new();
                    for &src in &sources {
                        let v = match src {
                            FmtSource::Memory(k) => {
                                let load_at = |b: &mut SpirvBuilder, consts: &mut HashMap<u32, u32>, byte_off: u32| {
                                    let addr = if byte_off == 0 {
                                        base
                                    } else {
                                        let c = get_const_u32(b, consts, byte_off);
                                        let x = b.alloc_id();
                                        SpirvBuilder::emit_into(&mut b.functions, op::I_ADD, &[ty_u32, x, base, c]);
                                        x
                                    };
                                    let idx = b.alloc_id();
                                    SpirvBuilder::emit_into(&mut b.functions, op::SHIFT_RIGHT_LOGICAL, &[ty_u32, idx, addr, c2]);
                                    let ptr = b.alloc_id();
                                    SpirvBuilder::emit_into(&mut b.functions, op::ACCESS_CHAIN, &[ty_ptr_ssbo_u32, ptr, load_var, c_buf, c0, idx]);
                                    let w = b.alloc_id();
                                    SpirvBuilder::emit_into(&mut b.functions, op::LOAD, &[ty_u32, w, ptr]);
                                    (addr, w)
                                };
                                let bits = info.bits[k as usize];
                                let raw = if info.packed {
                                    let (_, w) = load_at(&mut b, &mut u32_consts, 0);
                                    let o = get_const_u32(&mut b, &mut u32_consts, info.bit_offset[k as usize]);
                                    let cb = get_const_u32(&mut b, &mut u32_consts, bits);
                                    let x = b.alloc_id();
                                    let opc = if info.signed() { op::BIT_FIELD_S_EXTRACT } else { op::BIT_FIELD_U_EXTRACT };
                                    SpirvBuilder::emit_into(&mut b.functions, opc, &[ty_u32, x, w, o, cb]);
                                    x
                                } else if bits == 32 {
                                    load_at(&mut b, &mut u32_consts, info.bit_offset[k as usize] / 8).1
                                } else {
                                    // a sub-dword component: its bytes within the loaded dword
                                    let (addr, w) = load_at(&mut b, &mut u32_consts, info.bit_offset[k as usize] / 8);
                                    let c3 = get_const_u32(&mut b, &mut u32_consts, 3);
                                    let lo = b.alloc_id();
                                    SpirvBuilder::emit_into(&mut b.functions, op::BITWISE_AND, &[ty_u32, lo, addr, c3]);
                                    let sh = b.alloc_id();
                                    SpirvBuilder::emit_into(&mut b.functions, op::SHIFT_LEFT_LOGICAL, &[ty_u32, sh, lo, c3]);
                                    let cb = get_const_u32(&mut b, &mut u32_consts, bits);
                                    let x = b.alloc_id();
                                    let opc = if info.signed() { op::BIT_FIELD_S_EXTRACT } else { op::BIT_FIELD_U_EXTRACT };
                                    SpirvBuilder::emit_into(&mut b.functions, opc, &[ty_u32, x, w, sh, cb]);
                                    x
                                };
                                normalize_format_component(&mut b, &mut u32_consts, &info, bits, raw, ty_u32, ty_i32, ty_f32, ty_v2f32, ty_bool, glsl_ext, &get_const_u32)
                            }
                            other => constant(&mut b, &mut u32_consts, other),
                        };
                        vals.push(v);
                    }
                    close_selection(&mut b, merge_l);
                    cur_label = merge_l;
                    let mut elems = Vec::new();
                    for (v, z) in vals.into_iter().zip(oob) {
                        let r = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::PHI, &[ty_u32, r, v, then_l, z, pre]);
                        elems.push(r);
                    }
                    let mut out: Vec<u32> = if d16 {
                        // repack pairs of 16-bit components into dwords: integer kinds keep the
                        // low halves, the rest PackHalf2x16 of the decoded f32 values
                        // (spirvEmitterMemory.cpp:997-1027)
                        let count = elems.len();
                        let integer = info.kind <= 1;
                        let c16 = get_const_u32(&mut b, &mut u32_consts, 16);
                        let cffff = get_const_u32(&mut b, &mut u32_consts, 0xffff);
                        let fzero = {
                            let id = b.alloc_id();
                            SpirvBuilder::emit_into(&mut b.functions, op::BITCAST, &[ty_f32, id, c0]);
                            id
                        };
                        let mut words = Vec::with_capacity(n as usize);
                        for w in 0..n as usize {
                            let mut lanes = [0u32; 2];
                            for (lane, slot) in lanes.iter_mut().enumerate() {
                                let c = w * 2 + lane;
                                if c >= count {
                                    *slot = if integer { c0 } else { fzero };
                                    continue;
                                }
                                let v = elems[c];
                                *slot = match info.kind {
                                    0 => {
                                        // Uint: UMin(v, 0xffff)
                                        let id = b.alloc_id();
                                        SpirvBuilder::emit_into(&mut b.functions, op::EXT_INST, &[ty_u32, id, glsl_ext, glsl::U_MIN, v, cffff]);
                                        id
                                    }
                                    1 => {
                                        // Sint: clamp the sign-extended value to int16
                                        let vi = b.alloc_id();
                                        SpirvBuilder::emit_into(&mut b.functions, op::BITCAST, &[ty_i32, vi, v]);
                                        let lo_c = get_const_u32(&mut b, &mut u32_consts, 0xffff_8000);
                                        let lo = b.alloc_id();
                                        SpirvBuilder::emit_into(&mut b.functions, op::BITCAST, &[ty_i32, lo, lo_c]);
                                        let smax = b.alloc_id();
                                        SpirvBuilder::emit_into(&mut b.functions, op::EXT_INST, &[ty_i32, smax, glsl_ext, glsl::S_MAX, vi, lo]);
                                        let hi_c = get_const_u32(&mut b, &mut u32_consts, 0x7fff);
                                        let hi = b.alloc_id();
                                        SpirvBuilder::emit_into(&mut b.functions, op::BITCAST, &[ty_i32, hi, hi_c]);
                                        let smin = b.alloc_id();
                                        SpirvBuilder::emit_into(&mut b.functions, op::EXT_INST, &[ty_i32, smin, glsl_ext, glsl::S_MIN, smax, hi]);
                                        let r = b.alloc_id();
                                        SpirvBuilder::emit_into(&mut b.functions, op::BITCAST, &[ty_u32, r, smin]);
                                        r
                                    }
                                    _ => {
                                        // float-ish: the normalized u32 is f32 bits
                                        let id = b.alloc_id();
                                        SpirvBuilder::emit_into(&mut b.functions, op::BITCAST, &[ty_f32, id, v]);
                                        id
                                    }
                                };
                            }
                            if integer {
                                let lo = b.alloc_id();
                                SpirvBuilder::emit_into(&mut b.functions, op::BITWISE_AND, &[ty_u32, lo, lanes[0], cffff]);
                                let hi = b.alloc_id();
                                SpirvBuilder::emit_into(&mut b.functions, op::SHIFT_LEFT_LOGICAL, &[ty_u32, hi, lanes[1], c16]);
                                let packed = b.alloc_id();
                                SpirvBuilder::emit_into(&mut b.functions, op::BITWISE_OR, &[ty_u32, packed, lo, hi]);
                                words.push(packed);
                            } else {
                                let pair = b.alloc_id();
                                SpirvBuilder::emit_into(&mut b.functions, op::COMPOSITE_CONSTRUCT, &[ty_v2f32, pair, lanes[0], lanes[1]]);
                                let id = b.alloc_id();
                                SpirvBuilder::emit_into(&mut b.functions, op::EXT_INST, &[ty_u32, id, glsl_ext, glsl::PACK_HALF_2X16, pair]);
                                words.push(id);
                            }
                        }
                        words
                    } else {
                        elems
                    };
                    if n == 1 {
                        out[0]
                    } else {
                        while out.len() < 4 {
                            out.push(c0);
                        }
                        let id = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::COMPOSITE_CONSTRUCT, &[ty_v4u32, id, out[0], out[1], out[2], out[3]]);
                        id
                    }
                }
                IrOp::BufferStoreFormat { buffer, byte_address, values, typed_format, data_bits, component_count } if profile.layout == LayoutVersion::V0 => {
                    let bi_ = buffer.0 as usize;
                    let di_ = buf_desc.get(bi_).copied().unwrap_or(u32::MAX) as usize; // SHCBIND: descriptor element
                    let spec = ir.specialization.as_ref().and_then(|sp| sp.buffers.get(bi_)).copied();
                    let fmt = if *typed_format != 0 { Some(*typed_format) } else { spec.map(|x| x.descriptor_format) };
                    // components are encoded (EncodeFormattedStoreComponent,
                    // spirvEmitterMemoryHelpers.cpp:670-739); sub-dword components are merged
                    // into their dword with the reference's compare-exchange loop
                    // (StoreSubwordInBounds, spirvEmitterMemory.cpp:658-692) and packed bitfield
                    // components are inserted into one dword (spirvEmitterMemory.cpp:1050-1072)
                    let mut info = fmt.and_then(format_info).filter(|i| {
                        i.bits[..i.count as usize].iter().all(|&x| {
                            if i.packed {
                                // packed bitfields: integer and float kinds (11/10-bit floats)
                                true
                            } else {
                                (x == 32 && i.raw32())
                                    || ((x == 8 || x == 16) && i.kind <= 5)
                                    || (x == 16 && i.kind == 6)
                            }
                        })
                    });
                    // an invalid descriptor format stores the raw dwords (spirvEmitterMemory.cpp
                    // store path: StoreRaw for an Unknown format type)
                    let raw = fmt == Some(0);
                    if raw {
                        let count = values.len().clamp(1, 4) as u32;
                        info = Some(FmtInfo { kind: 0, count, byte_size: 4, bits: [32; 4], bit_offset: [0, 32, 64, 96], packed: false });
                    }
                    let (Some(var), Some(&off), Some(&len), Some(info)) = (var_buffers_array, buf_off.get(di_), buf_len.get(di_), info) else {
                        gaps.insert(format!("formatted buffer store (format {} not lowered)", fmt.unwrap_or(u32::MAX)));
                        continue;
                    };
                    let a = get(*byte_address, &val_map);
                    let sum = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::I_ADD, &[ty_u32, sum, a, off]);
                    let ge = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::U_GREATER_THAN_EQUAL, &[ty_bool, ge, sum, off]);
                    let cmax = get_const_u32(&mut b, &mut u32_consts, u32::MAX);
                    let start = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::SELECT, &[ty_u32, start, ge, sum, cmax]);
                    let span = get_const_u32(&mut b, &mut u32_consts, info.byte_size - 1);
                    let end = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::I_ADD, &[ty_u32, end, start, span]);
                    let last = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::SHIFT_RIGHT_LOGICAL, &[ty_u32, last, end, c2]);
                    let no_wrap = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::U_GREATER_THAN_EQUAL, &[ty_bool, no_wrap, end, start]);
                    let fits = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::U_LESS_THAN, &[ty_bool, fits, last, len]);
                    let inb = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::LOGICAL_AND, &[ty_bool, inb, no_wrap, fits]);
                    // the format's own alignment (PrepareFormattedMemory, spirvEmitterMemory.cpp:923-925)
                    let align = get_const_u32(&mut b, &mut u32_consts, !(info.byte_size.min(4) - 1));
                    let base = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::BITWISE_AND, &[ty_u32, base, start, align]);
                    let c_buf = get_const_u32(&mut b, &mut u32_consts, di_ as u32);
                    begin_loop_body(&mut b, block, &block_labels, &mut loop_merge_done, &mut cur_label);
                    let (then_l, merge_l) = open_selection(&mut b, inb);
                    let mut store_label = then_l;
                    let mut packed_word = c0;
                    // D16 forms pack two 16-bit components per VGPR dword; each is split out
                    // before encoding (StoreFormattedPrepared, spirvEmitterMemory.cpp:1050-1072)
                    let d16 = *data_bits == 16;
                    let mut comp_values: Vec<u32> = Vec::new();
                    if d16 {
                        let floatish = !matches!(info.kind, 0 | 1);
                        let c16cnt = get_const_u32(&mut b, &mut u32_consts, 16);
                        for c in 0..u32::from(*component_count).max(1) as usize {
                            let word = values.get(c / 2).map_or(c0, |&v| get(v, &val_map));
                            // signed components sign-extend their lane so the encode-time clamp
                            // sees the true value (EncodeFormattedStoreComponent's
                            // EmitBitFieldSExtract, spirvEmitterMemoryHelpers.cpp:690-693)
                            let lane_off = get_const_u32(&mut b, &mut u32_consts, 16 * (c as u32 % 2));
                            let raw = b.alloc_id();
                            let opc = if info.kind == 1 { op::BIT_FIELD_S_EXTRACT } else { op::BIT_FIELD_U_EXTRACT };
                            SpirvBuilder::emit_into(&mut b.functions, opc, &[ty_u32, raw, word, lane_off, c16cnt]);
                            // non-integer 16-bit components arrive as f16 and are widened to
                            // f32 before encoding (EncodeFormattedStoreComponent's data_bits=16
                            // prelude, spirvEmitterMemoryHelpers.cpp:606-668)
                            comp_values.push(if floatish {
                                f16_bits_to_f32(&mut b, raw, ty_v2f32, ty_f32, ty_u32, glsl_ext)
                            } else {
                                raw
                            });
                        }
                    }
                    // the entire format is written, missing VGPRs as zero (spirvEmitterMemory.cpp:1034-1046)
                    for k in 0..info.count {
                        let comp = k as usize;
                        let data = if d16 {
                            comp_values.get(comp).copied().unwrap_or(c0)
                        } else {
                            values.get(comp).map_or(c0, |&v| get(v, &val_map))
                        };
                        let v = encode_store_component(
                            &mut b,
                            &mut u32_consts,
                            &info,
                            comp,
                            data,
                            ty_u32,
                            ty_i32,
                            ty_f32,
                            ty_v2f32,
                            ty_bool,
                            glsl_ext,
                            &get_const_u32,
                            UnormRounding::RoundEven,
                        );
                        if info.packed {
                            // packed bitfield: every component inserts into the one format dword
                            // (spirvEmitterMemory.cpp:1050-1058), stored whole at the end (:1069-1072)
                            let c_off = get_const_u32(&mut b, &mut u32_consts, info.bit_offset[comp]);
                            let c_bits = get_const_u32(&mut b, &mut u32_consts, info.bits[comp]);
                            let ins = b.alloc_id();
                            SpirvBuilder::emit_into(&mut b.functions, op::BIT_FIELD_INSERT, &[ty_u32, ins, packed_word, v, c_off, c_bits]);
                            packed_word = ins;
                            continue;
                        }
                        // FormattedComponentAddress (spirvEmitterMemory.cpp:928-943): components advance
                        // sequentially from the aligned base
                        let byte_off = info.bit_offset[comp] / 8;
                        let addr = if byte_off == 0 {
                            base
                        } else {
                            let c_off = get_const_u32(&mut b, &mut u32_consts, byte_off);
                            let x = b.alloc_id();
                            SpirvBuilder::emit_into(&mut b.functions, op::I_ADD, &[ty_u32, x, base, c_off]);
                            x
                        };
                        let idx = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::SHIFT_RIGHT_LOGICAL, &[ty_u32, idx, addr, c2]);
                        let bits = info.bits[comp];
                        if bits == 32 {
                            // a whole dword: one store, each its own bounds check for raw
                            let inner = if raw {
                                let ok = b.alloc_id();
                                SpirvBuilder::emit_into(&mut b.functions, op::U_LESS_THAN, &[ty_bool, ok, idx, len]);
                                Some(open_selection(&mut b, ok).1)
                            } else {
                                None
                            };
                            let ptr = b.alloc_id();
                            SpirvBuilder::emit_into(&mut b.functions, op::ACCESS_CHAIN, &[ty_ptr_ssbo_u32, ptr, var, c_buf, c0, idx]);
                            SpirvBuilder::emit_into(&mut b.functions, op::STORE, &[ptr, v]);
                            if let Some(m) = inner {
                                close_selection(&mut b, m);
                            }
                            continue;
                        }
                        // StoreSubwordInBounds: shift/mask within the dword, then a compare-exchange
                        // merge because neighboring lanes share the dword and out-of-range atomics
                        // are undefined (spirvEmitterMemory.cpp:658-692, AtomicUpdate
                        // spirvEmitterInternal.h:736-776)
                        let c3 = get_const_u32(&mut b, &mut u32_consts, 3);
                        let in_dword = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::BITWISE_AND, &[ty_u32, in_dword, addr, c3]);
                        let sh = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::SHIFT_LEFT_LOGICAL, &[ty_u32, sh, in_dword, c3]);
                        let c_maskbits = get_const_u32(&mut b, &mut u32_consts, (1u32 << bits) - 1);
                        let mask = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::SHIFT_LEFT_LOGICAL, &[ty_u32, mask, c_maskbits, sh]);
                        let dv = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::BITWISE_AND, &[ty_u32, dv, v, c_maskbits]);
                        let val = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::SHIFT_LEFT_LOGICAL, &[ty_u32, val, dv, sh]);
                        let ptr = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::ACCESS_CHAIN, &[ty_ptr_ssbo_u32, ptr, var, c_buf, c0, idx]);
                        let init = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::ATOMIC_LOAD, &[ty_u32, init, ptr, c1, c0]);
                        let (header, body, cont, cas_merge) = (b.alloc_id(), b.alloc_id(), b.alloc_id(), b.alloc_id());
                        SpirvBuilder::emit_into(&mut b.functions, op::BRANCH, &[header]);
                        SpirvBuilder::emit_into(&mut b.functions, op::LABEL, &[header]);
                        let (old_v, res) = (b.alloc_id(), b.alloc_id());
                        SpirvBuilder::emit_into(&mut b.functions, op::PHI, &[ty_u32, old_v, init, store_label, res, cont]);
                        SpirvBuilder::emit_into(&mut b.functions, op::LOOP_MERGE, &[cas_merge, cont, 0]);
                        SpirvBuilder::emit_into(&mut b.functions, op::BRANCH, &[body]);
                        SpirvBuilder::emit_into(&mut b.functions, op::LABEL, &[body]);
                        let nmask = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::NOT, &[ty_u32, nmask, mask]);
                        let keep = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::BITWISE_AND, &[ty_u32, keep, old_v, nmask]);
                        let next = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::BITWISE_OR, &[ty_u32, next, keep, val]);
                        SpirvBuilder::emit_into(&mut b.functions, op::ATOMIC_COMPARE_EXCHANGE, &[ty_u32, res, ptr, c1, c0, c0, next, old_v]);
                        let done = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::I_EQUAL, &[ty_bool, done, res, old_v]);
                        SpirvBuilder::emit_into(&mut b.functions, op::BRANCH_CONDITIONAL, &[done, cas_merge, cont]);
                        SpirvBuilder::emit_into(&mut b.functions, op::LABEL, &[cont]);
                        SpirvBuilder::emit_into(&mut b.functions, op::BRANCH, &[header]);
                        SpirvBuilder::emit_into(&mut b.functions, op::LABEL, &[cas_merge]);
                        // EmitAtomicMemoryBarrier for a buffer (spirvEmitterMemoryHelpers.cpp:829-842)
                        let fsem = get_const_u32(&mut b, &mut u32_consts, 0x48);
                        SpirvBuilder::emit_into(&mut b.functions, op::MEMORY_BARRIER, &[c1, fsem]);
                        store_label = cas_merge;
                    }
                    if info.packed {
                        // the assembled format dword is stored whole at the first component's
                        // index (spirvEmitterMemory.cpp:1069-1072)
                        let idx = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::SHIFT_RIGHT_LOGICAL, &[ty_u32, idx, base, c2]);
                        let ptr = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::ACCESS_CHAIN, &[ty_ptr_ssbo_u32, ptr, var, c_buf, c0, idx]);
                        SpirvBuilder::emit_into(&mut b.functions, op::STORE, &[ptr, packed_word]);
                    }
                    close_selection(&mut b, merge_l);
                    cur_label = merge_l;
                    0
                }
                IrOp::F64Alu { op: f64op, args } => {
                    // doubles live as (low, high) u32 words in the IR; each pair is packed into an
                    // f64, operated on, and unpacked (reference FPAdd64/FPMul64/FPFma64/FPMin64/
                    // FPMax64/FPRecip64/FPFloor64/FPCeil64/FPTrunc64/FPFract64 and the F64
                    // conversions, spirvEmitterAlu.cpp, spirvEmitterInstructions.h:179-208)
                    let pair = |b: &mut SpirvBuilder, k: usize| -> (u32, u32) {
                        let v2 = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::COMPOSITE_CONSTRUCT, &[ty_v2u32, v2, get(args[2 * k], &val_map), get(args[2 * k + 1], &val_map)]);
                        let d = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::EXT_INST, &[ty_f64, d, glsl_ext, glsl::PACK_DOUBLE_2X32, v2]);
                        (v2, d)
                    };
                    let unary_ext = |b: &mut SpirvBuilder, ty: u32, inst: u32, x: u32| {
                        let id = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::EXT_INST, &[ty, id, glsl_ext, inst, x]);
                        id
                    };
                    let sel = |b: &mut SpirvBuilder, ty: u32, c: u32, t: u32, f: u32| {
                        let id = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::SELECT, &[ty, id, c, t, f]);
                        id
                    };
                    let bin = |b: &mut SpirvBuilder, opc: u16, ty: u32, x: u32, y: u32| {
                        let id = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, opc, &[ty, id, x, y]);
                        id
                    };
                    let f64_const = |b: &mut SpirvBuilder, lo: u32, hi: u32| {
                        let id = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.types_globals, op::CONSTANT, &[ty_f64, id, lo, hi]);
                        id
                    };
                    let flush_f32 = |b: &mut SpirvBuilder, u32_consts: &mut HashMap<u32, u32>, a: u32| {
                        // select(|a| < FLT_MIN, a * 0, a) (EmitFlushF32DenormToSignedZero,
                        // spirvEmitterAluHelpers.cpp:163-175)
                        let abs = unary_ext(b, ty_f32, glsl::F_ABS, a);
                        let min_bits = get_const_u32(b, u32_consts, 0x0080_0000);
                        let min = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::BITCAST, &[ty_f32, min, min_bits]);
                        let lt = bin(b, op::F_ORD_LESS_THAN, ty_bool, abs, min);
                        let zero_bits = get_const_u32(b, u32_consts, 0);
                        let zero = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::BITCAST, &[ty_f32, zero, zero_bits]);
                        let flushed = bin(b, op::F_MUL, ty_f32, a, zero);
                        sel(b, ty_f32, lt, flushed, a)
                    };
                    let (result_f64, scalar_f32): (u32, Option<u32>) = match f64op {
                        F64Op::Add | F64Op::Mul => {
                            let (_, x) = pair(&mut b, 0);
                            let (_, y) = pair(&mut b, 1);
                            (bin(&mut b, if *f64op == F64Op::Add { op::F_ADD } else { op::F_MUL }, ty_f64, x, y), None)
                        }
                        F64Op::Min | F64Op::Max => {
                            // EmitMinMaxF64 (spirvEmitterAlu.cpp:16-37): ordered compare picks the
                            // operand, equal values merge their bits (min -0, max +0), a NaN rhs
                            // selects lhs
                            let max = *f64op == F64Op::Max;
                            let (xv, x) = pair(&mut b, 0);
                            let (yv, y) = pair(&mut b, 1);
                            let ordered = bin(&mut b, if max { op::F_ORD_GREATER_THAN } else { op::F_ORD_LESS_THAN }, ty_bool, x, y);
                            let r = sel(&mut b, ty_f64, ordered, x, y);
                            let equal = bin(&mut b, op::F_ORD_EQUAL, ty_bool, x, y);
                            let eq_bits = bin(&mut b, if max { op::BITWISE_AND } else { op::BITWISE_OR }, ty_v2u32, xv, yv);
                            let eq_val = unary_ext(&mut b, ty_f64, glsl::PACK_DOUBLE_2X32, eq_bits);
                            let r = sel(&mut b, ty_f64, equal, eq_val, r);
                            let rnan = b.alloc_id();
                            SpirvBuilder::emit_into(&mut b.functions, op::IS_NAN, &[ty_bool, rnan, y]);
                            (sel(&mut b, ty_f64, rnan, x, r), None)
                        }
                        F64Op::Fma => {
                            let (_, x) = pair(&mut b, 0);
                            let (_, y) = pair(&mut b, 1);
                            let (_, z) = pair(&mut b, 2);
                            let id = b.alloc_id();
                            SpirvBuilder::emit_into(&mut b.functions, op::EXT_INST, &[ty_f64, id, glsl_ext, glsl::FMA, x, y, z]);
                            (id, None)
                        }
                        F64Op::Rcp => {
                            let (_, x) = pair(&mut b, 0);
                            let one = f64_const(&mut b, 0, 0x3ff0_0000);
                            (bin(&mut b, op::F_DIV, ty_f64, one, x), None)
                        }
                        F64Op::Fract => {
                            // x - floor(x) rounds to 1.0 for a tiny negative x: v_fract returns the
                            // largest double below one instead (V_FRACT, Float.cpp:124-132)
                            let (_, x) = pair(&mut b, 0);
                            let r = unary_ext(&mut b, ty_f64, glsl::FRACT, x);
                            let below_one = f64_const(&mut b, 0xffff_ffff, 0x3fef_ffff);
                            let above = bin(&mut b, op::F_ORD_GREATER_THAN, ty_bool, r, below_one);
                            (sel(&mut b, ty_f64, above, below_one, r), None)
                        }
                        F64Op::Trunc | F64Op::Ceil | F64Op::Floor => {
                            let (_, x) = pair(&mut b, 0);
                            let inst = match f64op {
                                F64Op::Trunc => glsl::TRUNC,
                                F64Op::Ceil => glsl::CEIL,
                                _ => glsl::FLOOR,
                            };
                            (unary_ext(&mut b, ty_f64, inst, x), None)
                        }
                        F64Op::FromI32 | F64Op::FromU32 => {
                            let id = b.alloc_id();
                            let opc = if *f64op == F64Op::FromI32 { op::CONVERT_S_TO_F } else { op::CONVERT_U_TO_F };
                            SpirvBuilder::emit_into(&mut b.functions, opc, &[ty_f64, id, get(args[0], &val_map)]);
                            (id, None)
                        }
                        F64Op::FromF32 => {
                            let flushed = flush_f32(&mut b, &mut u32_consts, get(args[0], &val_map));
                            let id = b.alloc_id();
                            SpirvBuilder::emit_into(&mut b.functions, op::F_CONVERT, &[ty_f64, id, flushed]);
                            (id, None)
                        }
                        F64Op::ToF32 => {
                            // ConvertF32F64 (spirvEmitterAlu.cpp:245-258): a double beyond the f32
                            // range saturates to the largest finite f32 of its sign, then a denormal
                            // result flushes to signed zero
                            let (v2, x) = pair(&mut b, 0);
                            let converted = b.alloc_id();
                            SpirvBuilder::emit_into(&mut b.functions, op::F_CONVERT, &[ty_f32, converted, x]);
                            let hi = b.alloc_id();
                            SpirvBuilder::emit_into(&mut b.functions, op::COMPOSITE_EXTRACT, &[ty_u32, hi, v2, 1]);
                            let c_exp = get_const_u32(&mut b, &mut u32_consts, 0x7ff0_0000);
                            let exponent = bin(&mut b, op::BITWISE_AND, ty_u32, hi, c_exp);
                            let c_big = get_const_u32(&mut b, &mut u32_consts, 0x47e0_0000);
                            let gt = bin(&mut b, op::U_GREATER_THAN, ty_bool, exponent, c_big);
                            let lt = bin(&mut b, op::U_LESS_THAN, ty_bool, exponent, c_exp);
                            let overflow = bin(&mut b, op::LOGICAL_AND, ty_bool, gt, lt);
                            let c_sign = get_const_u32(&mut b, &mut u32_consts, 0x8000_0000);
                            let sign = bin(&mut b, op::BITWISE_AND, ty_u32, hi, c_sign);
                            let c_max = get_const_u32(&mut b, &mut u32_consts, 0x7f7f_ffff);
                            let clamped_bits = bin(&mut b, op::BITWISE_OR, ty_u32, sign, c_max);
                            let clamped = b.alloc_id();
                            SpirvBuilder::emit_into(&mut b.functions, op::BITCAST, &[ty_f32, clamped, clamped_bits]);
                            let chosen = sel(&mut b, ty_f32, overflow, clamped, converted);
                            let flushed = flush_f32(&mut b, &mut u32_consts, chosen);
                            let bits = b.alloc_id();
                            SpirvBuilder::emit_into(&mut b.functions, op::BITCAST, &[ty_u32, bits, flushed]);
                            (0, Some(bits))
                        }
                    };
                    match scalar_f32 {
                        Some(bits) => bits,
                        None => unary_ext(&mut b, ty_v2u32, glsl::UNPACK_DOUBLE_2X32, result_f64),
                    }
                }
                IrOp::F64Compare { pred, a, b: rhs } => {
                    let pack = |b: &mut SpirvBuilder, w: &[ValueId; 2]| -> u32 {
                        let v2 = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::COMPOSITE_CONSTRUCT, &[ty_v2u32, v2, get(w[0], &val_map), get(w[1], &val_map)]);
                        let d = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::EXT_INST, &[ty_f64, d, glsl_ext, glsl::PACK_DOUBLE_2X32, v2]);
                        d
                    };
                    let x = pack(&mut b, a);
                    let y = pack(&mut b, rhs);
                    let id = b.alloc_id();
                    let opc = match pred {
                        F64Cmp::OrdEq => Some(op::F_ORD_EQUAL),
                        F64Cmp::OrdNe => Some(op::F_ORD_NOT_EQUAL),
                        F64Cmp::OrdLt => Some(op::F_ORD_LESS_THAN),
                        F64Cmp::OrdLe => Some(op::F_ORD_LESS_THAN_EQUAL),
                        F64Cmp::OrdGt => Some(op::F_ORD_GREATER_THAN),
                        F64Cmp::OrdGe => Some(op::F_ORD_GREATER_THAN_EQUAL),
                        F64Cmp::UnordEq => Some(op::F_UNORD_EQUAL),
                        F64Cmp::UnordNe => Some(op::F_UNORD_NOT_EQUAL),
                        F64Cmp::UnordLt => Some(op::F_UNORD_LESS_THAN),
                        F64Cmp::UnordLe => Some(op::F_UNORD_LESS_THAN_EQUAL),
                        F64Cmp::UnordGt => Some(op::F_UNORD_GREATER_THAN),
                        F64Cmp::UnordGe => Some(op::F_UNORD_GREATER_THAN_EQUAL),
                        F64Cmp::Ordered | F64Cmp::Unordered => None,
                    };
                    match opc {
                        Some(opc) => SpirvBuilder::emit_into(&mut b.functions, opc, &[ty_bool, id, x, y]),
                        None => {
                            // EmitFloatOrderedCompare (Compare.cpp:63-77): unordered = isnan(lhs) | isnan(rhs)
                            let (nx, ny) = (b.alloc_id(), b.alloc_id());
                            SpirvBuilder::emit_into(&mut b.functions, op::IS_NAN, &[ty_bool, nx, x]);
                            SpirvBuilder::emit_into(&mut b.functions, op::IS_NAN, &[ty_bool, ny, y]);
                            if *pred == F64Cmp::Unordered {
                                SpirvBuilder::emit_into(&mut b.functions, op::LOGICAL_OR, &[ty_bool, id, nx, ny]);
                            } else {
                                let u = b.alloc_id();
                                SpirvBuilder::emit_into(&mut b.functions, op::LOGICAL_OR, &[ty_bool, u, nx, ny]);
                                SpirvBuilder::emit_into(&mut b.functions, op::LOGICAL_NOT, &[ty_bool, id, u]);
                            }
                        }
                    }
                    id
                }
                IrOp::BufferStoreSubword { buffer, byte_address, value, bits } if profile.layout == LayoutVersion::V0 => {
                    let bi_ = buffer.0 as usize;
                    let di_ = buf_desc.get(bi_).copied().unwrap_or(u32::MAX) as usize; // SHCBIND: descriptor element
                    let (Some(var), Some(&off), Some(&len)) = (var_buffers_array, buf_off.get(di_), buf_len.get(di_)) else {
                        gaps.insert("raw sub-dword buffer store without a buffer binding".into());
                        continue;
                    };
                    // bounds like the formatted path (spirvEmitterMemory.cpp:923-943): the byte
                    // address plus its span must fit the record count, then shift/mask within the
                    // dword and merge with the reference's compare-exchange loop
                    // (StoreSubwordInBounds, spirvEmitterMemory.cpp:658-692) because neighboring
                    // lanes share the host dword
                    let a = get(*byte_address, &val_map);
                    let sum = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::I_ADD, &[ty_u32, sum, a, off]);
                    let ge = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::U_GREATER_THAN_EQUAL, &[ty_bool, ge, sum, off]);
                    let cmax = get_const_u32(&mut b, &mut u32_consts, u32::MAX);
                    let start = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::SELECT, &[ty_u32, start, ge, sum, cmax]);
                    let span = get_const_u32(&mut b, &mut u32_consts, u32::from(*bits) / 8 - 1);
                    let end = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::I_ADD, &[ty_u32, end, start, span]);
                    let last = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::SHIFT_RIGHT_LOGICAL, &[ty_u32, last, end, c2]);
                    let no_wrap = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::U_GREATER_THAN_EQUAL, &[ty_bool, no_wrap, end, start]);
                    let fits = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::U_LESS_THAN, &[ty_bool, fits, last, len]);
                    let inb = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::LOGICAL_AND, &[ty_bool, inb, no_wrap, fits]);
                    let idx = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::SHIFT_RIGHT_LOGICAL, &[ty_u32, idx, start, c2]);
                    let c_buf = get_const_u32(&mut b, &mut u32_consts, di_ as u32);
                    let v = get(*value, &val_map);
                    begin_loop_body(&mut b, block, &block_labels, &mut loop_merge_done, &mut cur_label);
                    let (then_l, merge_l) = open_selection(&mut b, inb);
                    let store_label = then_l;
                    let c3 = get_const_u32(&mut b, &mut u32_consts, 3);
                    let in_dword = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::BITWISE_AND, &[ty_u32, in_dword, start, c3]);
                    let sh = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::SHIFT_LEFT_LOGICAL, &[ty_u32, sh, in_dword, c3]);
                    let c_maskbits = get_const_u32(&mut b, &mut u32_consts, (1u32 << *bits) - 1);
                    let mask = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::SHIFT_LEFT_LOGICAL, &[ty_u32, mask, c_maskbits, sh]);
                    let dv = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::BITWISE_AND, &[ty_u32, dv, v, c_maskbits]);
                    let val = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::SHIFT_LEFT_LOGICAL, &[ty_u32, val, dv, sh]);
                    let ptr = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::ACCESS_CHAIN, &[ty_ptr_ssbo_u32, ptr, var, c_buf, c0, idx]);
                    let init = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::ATOMIC_LOAD, &[ty_u32, init, ptr, c1, c0]);
                    let (header, body, cont, cas_merge) = (b.alloc_id(), b.alloc_id(), b.alloc_id(), b.alloc_id());
                    SpirvBuilder::emit_into(&mut b.functions, op::BRANCH, &[header]);
                    SpirvBuilder::emit_into(&mut b.functions, op::LABEL, &[header]);
                    let (old_v, res) = (b.alloc_id(), b.alloc_id());
                    SpirvBuilder::emit_into(&mut b.functions, op::PHI, &[ty_u32, old_v, init, store_label, res, cont]);
                    SpirvBuilder::emit_into(&mut b.functions, op::LOOP_MERGE, &[cas_merge, cont, 0]);
                    SpirvBuilder::emit_into(&mut b.functions, op::BRANCH, &[body]);
                    SpirvBuilder::emit_into(&mut b.functions, op::LABEL, &[body]);
                    let nmask = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::NOT, &[ty_u32, nmask, mask]);
                    let keep = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::BITWISE_AND, &[ty_u32, keep, old_v, nmask]);
                    let next = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::BITWISE_OR, &[ty_u32, next, keep, val]);
                    SpirvBuilder::emit_into(&mut b.functions, op::ATOMIC_COMPARE_EXCHANGE, &[ty_u32, res, ptr, c1, c0, c0, next, old_v]);
                    let done = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::I_EQUAL, &[ty_bool, done, res, old_v]);
                    SpirvBuilder::emit_into(&mut b.functions, op::BRANCH_CONDITIONAL, &[done, cas_merge, cont]);
                    SpirvBuilder::emit_into(&mut b.functions, op::LABEL, &[cont]);
                    SpirvBuilder::emit_into(&mut b.functions, op::BRANCH, &[header]);
                    SpirvBuilder::emit_into(&mut b.functions, op::LABEL, &[cas_merge]);
                    // EmitAtomicMemoryBarrier for a buffer (spirvEmitterMemoryHelpers.cpp:829-842)
                    let fsem = get_const_u32(&mut b, &mut u32_consts, 0x48);
                    SpirvBuilder::emit_into(&mut b.functions, op::MEMORY_BARRIER, &[c1, fsem]);
                    close_selection(&mut b, merge_l);
                    cur_label = merge_l;
                    0
                }
                IrOp::GetDispatchThreadExtent(axis) => sd_load(&mut b, &mut u32_consts, dispatch_thread_dword + u32::from(*axis).min(2)),
                IrOp::SrtRead { slot } => {
                    // the binding exists by construction: it is declared whenever any block
                    // reads a flattened-SRT slot (or the image heap needs the table)
                    let Some(var) = var_flat_srt else { val_map.insert(inst.id, c0); continue };
                    let c = get_const_u32(&mut b, &mut u32_consts, *slot);
                    let ptr = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::ACCESS_CHAIN, &[ty_ptr_ssbo_u32, ptr, var, c0, c]);
                    let id = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::LOAD, &[ty_u32, id, ptr]);
                    id
                }
                IrOp::BufferStride { buffer } => {
                    // reference BufferByteAddress (spirvEmitterMemory.cpp:118-133): the static
                    // stride of the specialization, or the run-time one from shader data
                    let packed = ir.specialization.as_ref().and_then(|sp| sp.buffers.get(buffer.0 as usize)).map(|bs| bs.packed_stride);
                    match packed {
                        None => {
                            gaps.insert("buffer stride unknown (buffer outside the specialization)".into());
                            c0
                        }
                        Some(p) => {
                            if p & ((1 << 14) | (1 << 20)) != 0 {
                                gaps.insert("swizzled or ADD_TID buffer addressing".into());
                            }
                            if p & (1 << 31) != 0 {
                                // SHCBIND: run-time strides are per descriptor element
                                let d = buf_desc.get(buffer.0 as usize).copied().unwrap_or(0);
                                let word = sd_load(&mut b, &mut u32_consts, buffer_stride_dword + d / 2);
                                let sh = get_const_u32(&mut b, &mut u32_consts, (d % 2) * 16);
                                let c16 = get_const_u32(&mut b, &mut u32_consts, 16);
                                let id = b.alloc_id();
                                SpirvBuilder::emit_into(&mut b.functions, op::BIT_FIELD_U_EXTRACT, &[ty_u32, id, word, sh, c16]);
                                id
                            } else {
                                get_const_u32(&mut b, &mut u32_consts, p & 0x3fff)
                            }
                        }
                    }
                }
                IrOp::BufferAddress {
                    buffer,
                    index,
                    offset,
                    soffset,
                } => {
                    // BufferByteAddress / CalculateBufferAddress (spirvEmitterMemory.cpp:67-133):
                    // `index * stride + offset` with the stride's swizzled or ADD_TID
                    // addressing, the soffset added outside the swizzle.
                    let packed = ir.specialization.as_ref().and_then(|sp| sp.buffers.get(buffer.0 as usize)).map(|bs| bs.packed_stride);
                    let Some(p) = packed else {
                        gaps.insert("buffer stride unknown (buffer outside the specialization)".into());
                        val_map.insert(inst.id, c0);
                        continue;
                    };
                    let runtime = p & (1 << 31) != 0;
                    let swizzle = (runtime || (p & 0x3fff) != 0) && (p & (1 << 14)) != 0;
                    let mut idx = index.map_or(c0, |i| get(i, &val_map));
                    if p & (1 << 20) != 0 {
                        // ADD_TID: the index counts the guest lane too (BufferLane,
                        // spirvEmitterMemory.cpp:111-116)
                        if let Some(var) = var_subgroup_local_id {
                            let mut lane = b.alloc_id();
                            SpirvBuilder::emit_into(&mut b.functions, op::LOAD, &[ty_u32, lane, var]);
                            if halves && cur_half == 1 {
                                let c32 = get_const_u32(&mut b, &mut u32_consts, 32);
                                let r = b.alloc_id();
                                SpirvBuilder::emit_into(&mut b.functions, op::I_ADD, &[ty_u32, r, lane, c32]);
                                lane = r;
                            }
                            let r = b.alloc_id();
                            SpirvBuilder::emit_into(&mut b.functions, op::I_ADD, &[ty_u32, r, idx, lane]);
                            idx = r;
                        } else {
                            gaps.insert("ADD_TID buffer addressing without the lane".into());
                        }
                    }
                    // the stride: static, or run-time from shader data (record 0 starts at
                    // byte 0 whatever the run-time stride when the index is constant zero
                    // and the buffer is not swizzled, spirvEmitterMemory.cpp:126-131)
                    let stride = if !runtime {
                        get_const_u32(&mut b, &mut u32_consts, p & 0x3fff)
                    } else if index.is_none() && !swizzle {
                        c0
                    } else {
                        let d = buf_desc.get(buffer.0 as usize).copied().unwrap_or(0);
                        let word = sd_load(&mut b, &mut u32_consts, buffer_stride_dword + d / 2);
                        let sh = get_const_u32(&mut b, &mut u32_consts, (d % 2) * 16);
                        let c16 = get_const_u32(&mut b, &mut u32_consts, 16);
                        let id = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::BIT_FIELD_U_EXTRACT, &[ty_u32, id, word, sh, c16]);
                        id
                    };
                    let off = get(*offset, &val_map);
                    let scaled = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::I_MUL, &[ty_u32, scaled, idx, stride]);
                    let mut address = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::I_ADD, &[ty_u32, address, scaled, off]);
                    if swizzle {
                        // the swizzled layout spreads the element index over stride-sized
                        // rows of `1 << (index_stride + 3)` dwords (CalculateBufferAddress,
                        // spirvEmitterMemory.cpp:72-110)
                        let shift = ((p >> 16) & 3) + 3;
                        let indices = 1u32 << shift;
                        let c_shift = get_const_u32(&mut b, &mut u32_consts, shift);
                        let c_im1 = get_const_u32(&mut b, &mut u32_consts, indices - 1);
                        let c_not3 = get_const_u32(&mut b, &mut u32_consts, !3u32);
                        let c3_ = get_const_u32(&mut b, &mut u32_consts, 3);
                        let c2_ = get_const_u32(&mut b, &mut u32_consts, 2);
                        let c_indices = get_const_u32(&mut b, &mut u32_consts, indices);
                        let index_msb = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::SHIFT_RIGHT_LOGICAL, &[ty_u32, index_msb, idx, c_shift]);
                        let index_lsb = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::BITWISE_AND, &[ty_u32, index_lsb, idx, c_im1]);
                        let offset_msb = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::BITWISE_AND, &[ty_u32, offset_msb, off, c_not3]);
                        let offset_lsb = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::BITWISE_AND, &[ty_u32, offset_lsb, off, c3_]);
                        let msb_mul = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::I_MUL, &[ty_u32, msb_mul, index_msb, stride]);
                        let msb_sum = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::I_ADD, &[ty_u32, msb_sum, msb_mul, offset_msb]);
                        let msb = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::I_MUL, &[ty_u32, msb, msb_sum, c_indices]);
                        let lsb_sh = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::SHIFT_LEFT_LOGICAL, &[ty_u32, lsb_sh, index_lsb, c2_]);
                        let lsb = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::I_ADD, &[ty_u32, lsb, lsb_sh, offset_lsb]);
                        let a = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::I_ADD, &[ty_u32, a, msb, lsb]);
                        address = a;
                    }
                    if let Some(s) = soffset {
                        let a = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::I_ADD, &[ty_u32, a, address, get(*s, &val_map)]);
                        address = a;
                    }
                    address
                }
                IrOp::BufferLoad {
                    buffer,
                    dword_offset,
                    count,
                    ..
                } => {
                    let base_off = get(*dword_offset, &val_map);
                    let load_one = |b: &mut SpirvBuilder,
                                    u32_consts: &mut HashMap<u32, u32>,
                                    lane: u32|
                     -> u32 {
                        let off = if lane == 0 {
                            base_off
                        } else {
                            let c_lane = get_const_u32(b, u32_consts, lane);
                            let sum = b.alloc_id();
                            SpirvBuilder::emit_into(&mut b.functions, op::I_ADD, &[ty_u32, sum, base_off, c_lane]);
                            sum
                        };
                        let ptr = b.alloc_id();
                        match profile.layout {
                            LayoutVersion::V0 => {
                                let var = var_buffers_array.unwrap();
                                let c_buf = get_const_u32(b, u32_consts, buffer.0);
                                SpirvBuilder::emit_into(
                                    &mut b.functions,
                                    op::ACCESS_CHAIN,
                                    &[ty_ptr_ssbo_u32, ptr, var, c_buf, c0, off],
                                );
                            }
                            LayoutVersion::V1 => {
                                let var = var_v1_buffers[buffer.0 as usize];
                                SpirvBuilder::emit_into(
                                    &mut b.functions,
                                    op::ACCESS_CHAIN,
                                    &[ty_ptr_ssbo_u32, ptr, var, c0, off],
                                );
                            }
                        }
                        let val = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::LOAD, &[ty_u32, val, ptr]);
                        val
                    };

                    if *count == 1 {
                        load_one(&mut b, &mut u32_consts, 0)
                    } else if *count == 2 {
                        let e0 = load_one(&mut b, &mut u32_consts, 0);
                        let e1 = load_one(&mut b, &mut u32_consts, 1);
                        let vec_id = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::COMPOSITE_CONSTRUCT, &[ty_v2u32, vec_id, e0, e1]);
                        vec_id
                    } else {
                        let e0 = load_one(&mut b, &mut u32_consts, 0);
                        let e1 = load_one(&mut b, &mut u32_consts, 1);
                        let e2 = load_one(&mut b, &mut u32_consts, 2);
                        let e3 = load_one(&mut b, &mut u32_consts, 3);
                        let vec_id = b.alloc_id();
                        SpirvBuilder::emit_into(
                            &mut b.functions,
                            op::COMPOSITE_CONSTRUCT,
                            &[ty_v4u32, vec_id, e0, e1, e2, e3],
                        );
                        vec_id
                    }
                }
                IrOp::BufferStore {
                    buffer,
                    dword_offset,
                    values,
                } => {
                    let base_off = get(*dword_offset, &val_map);
                    for (lane, &v) in values.iter().enumerate() {
                        let off = if lane == 0 {
                            base_off
                        } else {
                            let c_lane = get_const_u32(&mut b, &mut u32_consts, lane as u32);
                            let sum = b.alloc_id();
                            SpirvBuilder::emit_into(&mut b.functions, op::I_ADD, &[ty_u32, sum, base_off, c_lane]);
                            sum
                        };
                        let ptr = b.alloc_id();
                        match profile.layout {
                            LayoutVersion::V0 => {
                                let var = var_buffers_array.unwrap();
                                let c_buf = get_const_u32(&mut b, &mut u32_consts, buffer.0);
                                SpirvBuilder::emit_into(
                                    &mut b.functions,
                                    op::ACCESS_CHAIN,
                                    &[ty_ptr_ssbo_u32, ptr, var, c_buf, c0, off],
                                );
                            }
                            LayoutVersion::V1 => {
                                let var = var_v1_buffers[buffer.0 as usize];
                                SpirvBuilder::emit_into(
                                    &mut b.functions,
                                    op::ACCESS_CHAIN,
                                    &[ty_ptr_ssbo_u32, ptr, var, c0, off],
                                );
                            }
                        }
                        SpirvBuilder::emit_into(&mut b.functions, op::STORE, &[ptr, get(v, &val_map)]);
                    }
                    0
                }
                IrOp::BufferAtomic {
                    buffer,
                    dword_offset,
                    op: atomic_op,
                    value,
                    compare,
                } => {
                    let off = get(*dword_offset, &val_map);
                    let ptr = b.alloc_id();
                    match profile.layout {
                        LayoutVersion::V0 => {
                            let var = var_buffers_array.unwrap();
                            let c_buf = get_const_u32(&mut b, &mut u32_consts, buffer.0);
                            SpirvBuilder::emit_into(
                                &mut b.functions,
                                op::ACCESS_CHAIN,
                                &[ty_ptr_ssbo_u32, ptr, var, c_buf, c0, off],
                            );
                        }
                        LayoutVersion::V1 => {
                            let var = var_v1_buffers[buffer.0 as usize];
                            SpirvBuilder::emit_into(
                                &mut b.functions,
                                op::ACCESS_CHAIN,
                                &[ty_ptr_ssbo_u32, ptr, var, c0, off],
                            );
                        }
                    }
                    let spv_op = match atomic_op {
                        AtomicOp::Add => op::ATOMIC_I_ADD,
                        AtomicOp::Sub => op::ATOMIC_I_SUB,
                        AtomicOp::Swap => op::ATOMIC_EXCHANGE,
                        AtomicOp::SMin => op::ATOMIC_S_MIN,
                        AtomicOp::UMin => op::ATOMIC_U_MIN,
                        AtomicOp::SMax => op::ATOMIC_S_MAX,
                        AtomicOp::UMax => op::ATOMIC_U_MAX,
                        AtomicOp::And => op::ATOMIC_AND,
                        AtomicOp::Or => op::ATOMIC_OR,
                        AtomicOp::Xor => op::ATOMIC_XOR,
                        AtomicOp::CmpSwap | AtomicOp::FMin | AtomicOp::FMax => op::ATOMIC_COMPARE_EXCHANGE,
                        other => {
                            return Err(SafeReason::SpirvEmit(format!("buffer atomic {other:?} has no lowering")));
                        }
                    };
                    let mut id = b.alloc_id();
                    if matches!(atomic_op, AtomicOp::FMin | AtomicOp::FMax) {
                        // float min/max: compare-exchange loop with the reference's float
                        // ordering (EmitBufferFloatAtomic spirvEmitterMemory.cpp:2134-2141)
                        begin_loop_body(&mut b, block, &block_labels, &mut loop_merge_done, &mut cur_label);
                        let k = |b: &mut SpirvBuilder, c: &mut HashMap<u32, u32>, v: u32| get_const_u32(b, c, v);
                        let (old, end) = float_atomic_cas_loop(&mut b, &mut u32_consts, &k, ty_u32, ty_bool, ptr, get(*value, &val_map), *atomic_op == AtomicOp::FMax, c1, c0);
                        cur_label = end;
                        id = old;
                    } else if *atomic_op == AtomicOp::CmpSwap {
                        // OpAtomicCompareExchange: Value = new data, Comparator = compare
                        let cmp = compare.map(|c| get(c, &val_map)).unwrap_or(c0);
                        SpirvBuilder::emit_into(
                            &mut b.functions,
                            spv_op,
                            &[ty_u32, id, ptr, c1, c0, c0, get(*value, &val_map), cmp],
                        );
                    } else {
                        SpirvBuilder::emit_into(
                            &mut b.functions,
                            spv_op,
                            &[ty_u32, id, ptr, c1, c0, get(*value, &val_map)], // Device=1, Relaxed=0
                        );
                    }
                    // SHCWAVE: OpMemoryBarrier(Device, AcquireRelease | UniformMemory) after every
                    // buffer atomic (reference EmitAtomicMemoryBarrier, spirvEmitterMemoryHelpers.cpp:829-842)
                    let fsem = get_const_u32(&mut b, &mut u32_consts, 0x48);
                    SpirvBuilder::emit_into(&mut b.functions, op::MEMORY_BARRIER, &[c1, fsem]);
                    id
                }
                IrOp::SharedLoad { byte_offset } => {
                    lds_lane_sync(&mut b, &mut u32_consts, &get_const_u32, halves, cur_half, c3, c2);
                    if let Some(var) = var_lds {
                        let idx = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::SHIFT_RIGHT_LOGICAL, &[ty_u32, idx, get(*byte_offset, &val_map), c2]);
                        // beyond the array reads 0 (EmitValueOrZeroIfCondition around the load,
                        // EmitMemoryElementInBounds spirvEmitterMemory.cpp:851-867; the length is
                        // LdsDwordCount, spirvEmitterMemoryHelpers.cpp:441-446)
                        let len = get_const_u32(&mut b, &mut u32_consts, lds_dwords);
                        let inb = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::U_LESS_THAN, &[ty_bool, inb, idx, len]);
                        begin_loop_body(&mut b, block, &block_labels, &mut loop_merge_done, &mut cur_label);
                        let pre = cur_label;
                        let (then_l, merge_l) = open_selection(&mut b, inb);
                        let ptr = b.alloc_id();
                        let mut ac = vec![ty_ptr_lds_u32, ptr, var];
                        if lds_member {
                            ac.push(c0);
                        }
                        ac.push(idx);
                        SpirvBuilder::emit_into(&mut b.functions, op::ACCESS_CHAIN, &ac);
                        let id = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::LOAD, &[ty_u32, id, ptr]);
                        close_selection(&mut b, merge_l);
                        let r = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::PHI, &[ty_u32, r, id, then_l, c0, pre]);
                        cur_label = merge_l;
                        r
                    } else {
                        c0
                    }
                }
                IrOp::SharedStore { byte_offset, value } => {
                    lds_lane_sync(&mut b, &mut u32_consts, &get_const_u32, halves, cur_half, c3, c2);
                    if let Some(var) = var_lds {
                        let idx = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::SHIFT_RIGHT_LOGICAL, &[ty_u32, idx, get(*byte_offset, &val_map), c2]);
                        // beyond the array the write is dropped (EmitIfCondition,
                        // spirvEmitterMemory.cpp:1696-1702)
                        let len = get_const_u32(&mut b, &mut u32_consts, lds_dwords);
                        let inb = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::U_LESS_THAN, &[ty_bool, inb, idx, len]);
                        begin_loop_body(&mut b, block, &block_labels, &mut loop_merge_done, &mut cur_label);
                        let (then_l, merge_l) = open_selection(&mut b, inb);
                        let _ = then_l;
                        let ptr = b.alloc_id();
                        let mut ac = vec![ty_ptr_lds_u32, ptr, var];
                        if lds_member {
                            ac.push(c0);
                        }
                        ac.push(idx);
                        SpirvBuilder::emit_into(&mut b.functions, op::ACCESS_CHAIN, &ac);
                        SpirvBuilder::emit_into(&mut b.functions, op::STORE, &[ptr, get(*value, &val_map)]);
                        close_selection(&mut b, merge_l);
                        cur_label = merge_l;
                    }
                    0
                }
                IrOp::SharedAtomic {
                    byte_offset,
                    op: atomic_op,
                    value,
                    compare,
                } => {
                    lds_lane_sync(&mut b, &mut u32_consts, &get_const_u32, halves, cur_half, c3, c2);
                    if let Some(var) = var_lds {
                        let idx = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::SHIFT_RIGHT_LOGICAL, &[ty_u32, idx, get(*byte_offset, &val_map), c2]);
                        // region-address truncation is local to DS atomics (EmitAtomicAccess,
                        // spirvEmitterMemory.cpp:860-864), then the access is bounds-checked like
                        // every LDS access: out of range the atomic does not run and reads 0
                        let c_trunc = get_const_u32(&mut b, &mut u32_consts, 0x3fff);
                        let tidx = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::BITWISE_AND, &[ty_u32, tidx, idx, c_trunc]);
                        let len = get_const_u32(&mut b, &mut u32_consts, lds_dwords);
                        let inb = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::U_LESS_THAN, &[ty_bool, inb, tidx, len]);
                        begin_loop_body(&mut b, block, &block_labels, &mut loop_merge_done, &mut cur_label);
                        let pre_sel = cur_label;
                        let (then_l, merge_l) = open_selection(&mut b, inb);
                        cur_label = then_l;
                        let ptr = b.alloc_id();
                        let mut ac = vec![ty_ptr_lds_u32, ptr, var];
                        if lds_member {
                            ac.push(c0);
                        }
                        ac.push(tidx);
                        SpirvBuilder::emit_into(&mut b.functions, op::ACCESS_CHAIN, &ac);
                        let inner = if matches!(atomic_op, AtomicOp::FMin | AtomicOp::FMax | AtomicOp::MaskedOr | AtomicOp::Inc | AtomicOp::Dec) {
                            // SHC7: DS_MIN_F32 / DS_MAX_F32 as a compare-exchange loop over the
                            // reference's float order (EmitSharedFloatAtomic spirvEmitterMemory.cpp
                            // :2141-2149, EmitDsFloatAtomicReplacement spirvEmitterMemoryHelpers.cpp:890-927);
                            // DS_MSKOR_B32 loops the same way with (old & ~mask) | value
                            // (EmitSharedAtomicMaskedOr32 spirvEmitterMemory.cpp:2382-2389)
                            // DS_INC/DEC_U32 share the loop: the hardware wraps at the data operand
                            // (the limit), which OpAtomicIIncrement/IDecrement cannot express
                            // (EmitSharedIncDec spirvEmitterMemory.cpp:2374-2379, AtomicIncrement/
                            // AtomicDecrement :884-899)
                            begin_loop_body(&mut b, block, &block_labels, &mut loop_merge_done, &mut cur_label);
                            let pre = cur_label;
                            let init = b.alloc_id();
                            SpirvBuilder::emit_into(&mut b.functions, op::LOAD, &[ty_u32, init, ptr]);
                            let (header, body, cont, merge) = (b.alloc_id(), b.alloc_id(), b.alloc_id(), b.alloc_id());
                            let (old_v, res) = (b.alloc_id(), b.alloc_id());
                            SpirvBuilder::emit_into(&mut b.functions, op::BRANCH, &[header]);
                            SpirvBuilder::emit_into(&mut b.functions, op::LABEL, &[header]);
                            SpirvBuilder::emit_into(&mut b.functions, op::PHI, &[ty_u32, old_v, init, pre, res, cont]);
                            SpirvBuilder::emit_into(&mut b.functions, op::LOOP_MERGE, &[merge, cont, 0]);
                            SpirvBuilder::emit_into(&mut b.functions, op::BRANCH, &[body]);
                            SpirvBuilder::emit_into(&mut b.functions, op::LABEL, &[body]);
                            let k = |b: &mut SpirvBuilder, c: &mut HashMap<u32, u32>, v: u32| get_const_u32(b, c, v);
                            let new = if *atomic_op == AtomicOp::MaskedOr {
                                // keep = NOT mask (the compare slot), then (old & keep) | value
                                let mask = compare.map_or(c0, |c| get(c, &val_map));
                                let keep = b.alloc_id();
                                SpirvBuilder::emit_into(&mut b.functions, op::NOT, &[ty_u32, keep, mask]);
                                let kept = b.alloc_id();
                                SpirvBuilder::emit_into(&mut b.functions, op::BITWISE_AND, &[ty_u32, kept, old_v, keep]);
                                let merged = b.alloc_id();
                                SpirvBuilder::emit_into(&mut b.functions, op::BITWISE_OR, &[ty_u32, merged, kept, get(*value, &val_map)]);
                                merged
                            } else if matches!(atomic_op, AtomicOp::Inc | AtomicOp::Dec) {
                                ds_inc_dec_replacement(&mut b, &mut u32_consts, &k, ty_u32, ty_bool, old_v, get(*value, &val_map), *atomic_op == AtomicOp::Inc)
                            } else {
                                ds_float_replacement(&mut b, &mut u32_consts, &k, ty_u32, ty_bool, old_v, get(*value, &val_map), *atomic_op == AtomicOp::FMax)
                            };
                            SpirvBuilder::emit_into(&mut b.functions, op::ATOMIC_COMPARE_EXCHANGE, &[ty_u32, res, ptr, c2, c0, c0, new, old_v]);
                            let done = b.alloc_id();
                            SpirvBuilder::emit_into(&mut b.functions, op::I_EQUAL, &[ty_bool, done, res, old_v]);
                            SpirvBuilder::emit_into(&mut b.functions, op::BRANCH_CONDITIONAL, &[done, merge, cont]);
                            SpirvBuilder::emit_into(&mut b.functions, op::LABEL, &[cont]);
                            SpirvBuilder::emit_into(&mut b.functions, op::BRANCH, &[header]);
                            SpirvBuilder::emit_into(&mut b.functions, op::LABEL, &[merge]);
                            cur_label = merge;
                            let fsem = get_const_u32(&mut b, &mut u32_consts, 0x108);
                            SpirvBuilder::emit_into(&mut b.functions, op::MEMORY_BARRIER, &[c2, fsem]);
                            res
                        } else {
                        let spv_op = match atomic_op {
                                AtomicOp::Add => op::ATOMIC_I_ADD,
                                AtomicOp::Sub => op::ATOMIC_I_SUB,
                                AtomicOp::Swap => op::ATOMIC_EXCHANGE,
                                AtomicOp::SMin => op::ATOMIC_S_MIN,
                                AtomicOp::UMin => op::ATOMIC_U_MIN,
                                AtomicOp::SMax => op::ATOMIC_S_MAX,
                                AtomicOp::UMax => op::ATOMIC_U_MAX,
                                AtomicOp::And => op::ATOMIC_AND,
                                AtomicOp::Or => op::ATOMIC_OR,
                                AtomicOp::Xor => op::ATOMIC_XOR,
                                AtomicOp::CmpSwap => op::ATOMIC_COMPARE_EXCHANGE,
                                other => return Err(SafeReason::SpirvEmit(format!("LDS atomic {other:?} has no lowering"))),
                            };
                        let id = b.alloc_id();
                        if spv_op == op::ATOMIC_COMPARE_EXCHANGE {
                            // SHCWAVE: DS_CMPST (was emitted as OpAtomicIAdd): Value = new data,
                            // Comparator = compare (reference Memory.cpp:1099-1102)
                            let cmp = compare.map_or(c0, |c| get(c, &val_map));
                            SpirvBuilder::emit_into(&mut b.functions, spv_op, &[ty_u32, id, ptr, c2, c0, c0, get(*value, &val_map), cmp]);
                        } else {
                            SpirvBuilder::emit_into(
                                &mut b.functions,
                                spv_op,
                                &[ty_u32, id, ptr, c2, c0, get(*value, &val_map)], // Workgroup=2, Relaxed=0
                            );
                        }
                        // SHCWAVE: OpMemoryBarrier(Workgroup, AcquireRelease | WorkgroupMemory)
                        // (spirvEmitterMemoryHelpers.cpp:829-842)
                        let fsem = get_const_u32(&mut b, &mut u32_consts, 0x108);
                        SpirvBuilder::emit_into(&mut b.functions, op::MEMORY_BARRIER, &[c2, fsem]);
                        id
                        };
                        // out of range the atomic never ran: the result is 0
                        // (EmitValueOrZeroIfCondition, spirvEmitterMemory.cpp:866-870)
                        let then_end = cur_label;
                        close_selection(&mut b, merge_l);
                        let r = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::PHI, &[ty_u32, r, inner, then_end, c0, pre_sel]);
                        cur_label = merge_l;
                        r
                    } else {
                        c0
                    }
                }
                IrOp::SharedAtomic64 {
                    byte_offset,
                    op: atomic64_op,
                    value_lo,
                    value_hi,
                    compare_lo,
                    compare_hi,
                } => {
                    lds_lane_sync(&mut b, &mut u32_consts, &get_const_u32, halves, cur_half, c3, c2);
                    if let Some(var) = var_lds_u64 {
                        // EmitSharedAtomic64 (spirvEmitterMemory.cpp:2080-2121): the byte
                        // address is 8-byte aligned and selects a qword of the u64 view;
                        // Value = the stored pair (IR arg2), Comparator = the compared pair
                        // (IR arg1) — RDNA2 DS compares DATA and stores DATA2, opposite to
                        // BUFFER atomics (spirvEmitterMemory.cpp:2116-2119)
                        let c_fff8 = get_const_u32(&mut b, &mut u32_consts, 0xfff8);
                        let aligned = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::BITWISE_AND, &[ty_u32, aligned, get(*byte_offset, &val_map), c_fff8]);
                        let idx = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::SHIFT_RIGHT_LOGICAL, &[ty_u32, idx, aligned, c3]);
                        // the qword view bounds at LdsDwordCount / 2 (spirvEmitterMemory.cpp:2089-2095);
                        // out of range the atomic does not run and the pair reads as zero
                        let len64 = get_const_u32(&mut b, &mut u32_consts, lds_dwords / 2);
                        let inb = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::U_LESS_THAN, &[ty_bool, inb, idx, len64]);
                        begin_loop_body(&mut b, block, &block_labels, &mut loop_merge_done, &mut cur_label);
                        let pre_sel = cur_label;
                        let (then_l, merge_l) = open_selection(&mut b, inb);
                        cur_label = then_l;
                        let ptr = b.alloc_id();
                        let mut ac = vec![ty_ptr_lds_u64, ptr, var];
                        if lds_member {
                            ac.push(c0);
                        }
                        ac.push(idx);
                        SpirvBuilder::emit_into(&mut b.functions, op::ACCESS_CHAIN, &ac);
                        let pack = |b: &mut SpirvBuilder, lo: u32, hi: u32| -> u32 {
                            let lo64 = b.alloc_id();
                            SpirvBuilder::emit_into(&mut b.functions, op::U_CONVERT, &[ty_u64, lo64, lo]);
                            let hi64 = b.alloc_id();
                            SpirvBuilder::emit_into(&mut b.functions, op::U_CONVERT, &[ty_u64, hi64, hi]);
                            let sh = b.alloc_id();
                            SpirvBuilder::emit_into(&mut b.functions, op::SHIFT_LEFT_LOGICAL, &[ty_u64, sh, hi64, c32]);
                            let packed = b.alloc_id();
                            SpirvBuilder::emit_into(&mut b.functions, op::BITWISE_OR, &[ty_u64, packed, lo64, sh]);
                            packed
                        };
                        let val64 = pack(&mut b, get(*value_lo, &val_map), get(*value_hi, &val_map));
                        let cmp64 = pack(&mut b, get(*compare_lo, &val_map), get(*compare_hi, &val_map));
                        let res = b.alloc_id();
                        // same relaxed + trailing barrier shape as the 32-bit path above
                        match atomic64_op {
                            psvi_shc_ir::AtomicOp::CmpSwap => {
                                SpirvBuilder::emit_into(&mut b.functions, op::ATOMIC_COMPARE_EXCHANGE, &[ty_u64, res, ptr, c2, c0, c0, val64, cmp64]);
                            }
                            psvi_shc_ir::AtomicOp::Add => {
                                SpirvBuilder::emit_into(&mut b.functions, op::ATOMIC_I_ADD, &[ty_u64, res, ptr, c2, c0, val64]);
                            }
                            psvi_shc_ir::AtomicOp::Or => {
                                SpirvBuilder::emit_into(&mut b.functions, op::ATOMIC_OR, &[ty_u64, res, ptr, c2, c0, val64]);
                            }
                            psvi_shc_ir::AtomicOp::UMax => {
                                SpirvBuilder::emit_into(&mut b.functions, op::ATOMIC_U_MAX, &[ty_u64, res, ptr, c2, c0, val64]);
                            }
                            other => return Err(SafeReason::SpirvEmit(format!("LDS atomic64 {other:?} has no lowering"))),
                        }
                        let fsem = get_const_u32(&mut b, &mut u32_consts, 0x108);
                        SpirvBuilder::emit_into(&mut b.functions, op::MEMORY_BARRIER, &[c2, fsem]);
                        // the old qword back as a Vec2U32 (index 0 = low dword); out of range both
                        // dwords are 0 (EmitValueOrZeroIfCondition, spirvEmitterMemory.cpp:2093-2099)
                        let lo = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::U_CONVERT, &[ty_u32, lo, res]);
                        let hi_sh = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::SHIFT_RIGHT_LOGICAL, &[ty_u64, hi_sh, res, c32]);
                        let hi = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::U_CONVERT, &[ty_u32, hi, hi_sh]);
                        let then_end = cur_label;
                        close_selection(&mut b, merge_l);
                        let lo_r = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::PHI, &[ty_u32, lo_r, lo, then_end, c0, pre_sel]);
                        let hi_r = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::PHI, &[ty_u32, hi_r, hi, then_end, c0, pre_sel]);
                        cur_label = merge_l;
                        let pair = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::COMPOSITE_CONSTRUCT, &[ty_v2u32, pair, lo_r, hi_r]);
                        pair
                    } else {
                        // non-compute stages have no u64 view (their LDS is already a
                        // declared gap); ExtractElement then reads a zero pair
                        let pair = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::COMPOSITE_CONSTRUCT, &[ty_v2u32, pair, c0, c0]);
                        pair
                    }
                }
                IrOp::DeviceAddrLoad {
                    addr_lo,
                    addr_hi,
                    byte_offset,
                    count,
                } => {
                    if let Some(pt) = pt_decls.as_mut() {
                        begin_loop_body(&mut b, block, &block_labels, &mut loop_merge_done, &mut cur_label);
                        let missing = if pt.uses_bvh {
                            get_const_u32(&mut b, &mut u32_consts, u32::MAX)
                        } else {
                            c0
                        };
                        let is_uniform = pt_uniform.contains(addr_lo) && pt_uniform.contains(addr_hi);
                        let n = usize::from((*count).max(1));
                        let mut loaded_lanes = Vec::with_capacity(n);
                        for lane in 0..n {
                            let off = i64::from(*byte_offset) + (lane as i64) * 4;
                            let key = (cur_half, *addr_lo, *addr_hi, off);
                            let lookup = if let Some(&cached) =
                                pt_cache.get(&key).filter(|c| pt_dom[bi][c.def_block])
                            {
                                cached
                            } else {
                                let raw = pt.pack_guest_addr(
                                    &mut b,
                                    get(*addr_lo, &val_map),
                                    get(*addr_hi, &val_map),
                                    off,
                                );
                                let aligned = b.alloc_id();
                                SpirvBuilder::emit_into(
                                    &mut b.functions,
                                    op::BITWISE_AND,
                                    &[ty_u64, aligned, raw, pt.c_align_mask],
                                );
                                let l = pt.emit_pure_lookup(
                                    &mut b,
                                    aligned,
                                    is_uniform,
                                    bi,
                                    &mut cur_label,
                                );
                                if pred_open.is_none() {
                                    pt_cache.insert(key, l);
                                }
                                l
                            };
                            let val = pt.emit_guarded_load_u32(&mut b, lookup, missing, &mut cur_label);
                            if pred_open.is_none() && !lookup.fault_emitted {
                                // Record that a dominating unpredicated access in `bi` already
                                // checked/recorded any fault for this exact page.
                                let mut updated = lookup;
                                updated.fault_emitted = true;
                                updated.def_block = bi;
                                pt_cache.insert(key, updated);
                            }
                            loaded_lanes.push(val);
                        }
                        match loaded_lanes.len() {
                            1 => loaded_lanes[0],
                            2 => {
                                let pair = b.alloc_id();
                                SpirvBuilder::emit_into(
                                    &mut b.functions,
                                    op::COMPOSITE_CONSTRUCT,
                                    &[ty_v2u32, pair, loaded_lanes[0], loaded_lanes[1]],
                                );
                                pair
                            }
                            4 => {
                                let quad = b.alloc_id();
                                SpirvBuilder::emit_into(
                                    &mut b.functions,
                                    op::COMPOSITE_CONSTRUCT,
                                    &[
                                        ty_v4u32,
                                        quad,
                                        loaded_lanes[0],
                                        loaded_lanes[1],
                                        loaded_lanes[2],
                                        loaded_lanes[3],
                                    ],
                                );
                                quad
                            }
                            _ => loaded_lanes[0],
                        }
                    } else if uses_v1_bda {
                        let lo64 = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::U_CONVERT, &[ty_u64, lo64, get(*addr_lo, &val_map)]);
                        let hi64 = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::U_CONVERT, &[ty_u64, hi64, get(*addr_hi, &val_map)]);
                        let hi_shift = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::SHIFT_LEFT_LOGICAL, &[ty_u64, hi_shift, hi64, c32]);
                        let mut addr = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::BITWISE_OR, &[ty_u64, addr, lo64, hi_shift]);
                        if *byte_offset != 0 {
                            let off_u32 = get_const_u32(&mut b, &mut u32_consts, *byte_offset as u32);
                            let off64 = b.alloc_id();
                            SpirvBuilder::emit_into(&mut b.functions, op::U_CONVERT, &[ty_u64, off64, off_u32]);
                            let sum = b.alloc_id();
                            SpirvBuilder::emit_into(&mut b.functions, op::I_ADD, &[ty_u64, sum, addr, off64]);
                            addr = sum;
                        }
                        let psb_ptr = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::CONVERT_U_TO_PTR, &[ty_ptr_psb_u32, psb_ptr, addr]);
                        let elem_ptr = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::ACCESS_CHAIN, &[ty_ptr_psb_elem_u32, elem_ptr, psb_ptr, c0]);
                        let val = b.alloc_id();
                        // MemoryOperands: Aligned (0x2), alignment = 4
                        SpirvBuilder::emit_into(&mut b.functions, op::LOAD, &[ty_u32, val, elem_ptr, 0x2, 4]);
                        val
                    } else {
                        c0
                    }
                }
                IrOp::DeviceAddrLoadSubword {
                    addr_lo,
                    addr_hi,
                    byte_offset,
                    bits,
                    sign_extend,
                } => {
                    if let Some(pt) = pt_decls.as_mut() {
                        begin_loop_body(&mut b, block, &block_labels, &mut loop_merge_done, &mut cur_label);
                        let off = i64::from(*byte_offset);
                        let raw_addr = pt.pack_guest_addr(
                            &mut b,
                            get(*addr_lo, &val_map),
                            get(*addr_hi, &val_map),
                            off,
                        );
                        let low32_full = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::U_CONVERT, &[ty_u32, low32_full, raw_addr]);
                        let low32 = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::BITWISE_AND, &[ty_u32, low32, low32_full, pt.c3_u32]);
                        let bit = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::SHIFT_LEFT_LOGICAL, &[ty_u32, bit, low32, pt.c3_u32]);
                        let key = (cur_half, *addr_lo, *addr_hi, off);
                        let is_uniform = pt_uniform.contains(addr_lo) && pt_uniform.contains(addr_hi);
                        let lookup = if let Some(&cached) =
                            pt_cache.get(&key).filter(|c| pt_dom[bi][c.def_block])
                        {
                            cached
                        } else {
                            let aligned = b.alloc_id();
                            SpirvBuilder::emit_into(
                                &mut b.functions,
                                op::BITWISE_AND,
                                &[ty_u64, aligned, raw_addr, pt.c_align_mask],
                            );
                            let l = pt.emit_pure_lookup(
                                &mut b,
                                aligned,
                                is_uniform,
                                bi,
                                &mut cur_label,
                            );
                            if pred_open.is_none() {
                                pt_cache.insert(key, l);
                            }
                            l
                        };
                        let raw = pt.emit_guarded_load_u32(&mut b, lookup, c0, &mut cur_label);
                        if pred_open.is_none() && !lookup.fault_emitted {
                            let mut updated = lookup;
                            updated.fault_emitted = true;
                            updated.def_block = bi;
                            pt_cache.insert(key, updated);
                        }
                        let cnt = get_const_u32(&mut b, &mut u32_consts, u32::from(*bits));
                        let val = b.alloc_id();
                        let opc = if *sign_extend { op::BIT_FIELD_S_EXTRACT } else { op::BIT_FIELD_U_EXTRACT };
                        SpirvBuilder::emit_into(&mut b.functions, opc, &[ty_u32, val, raw, bit, cnt]);
                        val
                    } else if uses_v1_bda {
                        // byte-granular sub-dword flat access via the containing aligned dword
                        // (a 16-bit value crossing a dword is not modelled, same caveat as the
                        // buffer path)
                        let lo64 = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::U_CONVERT, &[ty_u64, lo64, get(*addr_lo, &val_map)]);
                        let hi64 = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::U_CONVERT, &[ty_u64, hi64, get(*addr_hi, &val_map)]);
                        let hi_shift = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::SHIFT_LEFT_LOGICAL, &[ty_u64, hi_shift, hi64, c32]);
                        let mut addr = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::BITWISE_OR, &[ty_u64, addr, lo64, hi_shift]);
                        if *byte_offset != 0 {
                            let off_u32 = get_const_u32(&mut b, &mut u32_consts, *byte_offset as u32);
                            let off64 = b.alloc_id();
                            SpirvBuilder::emit_into(&mut b.functions, op::U_CONVERT, &[ty_u64, off64, off_u32]);
                            let sum = b.alloc_id();
                            SpirvBuilder::emit_into(&mut b.functions, op::I_ADD, &[ty_u64, sum, addr, off64]);
                            addr = sum;
                        }
                        let m3 = get_const_u32(&mut b, &mut u32_consts, 3);
                        let m3_64 = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::U_CONVERT, &[ty_u64, m3_64, m3]);
                        let low = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::BITWISE_AND, &[ty_u64, low, addr, m3_64]);
                        let low32 = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::U_CONVERT, &[ty_u32, low32, low]);
                        let sh3 = get_const_u32(&mut b, &mut u32_consts, 3);
                        let bit = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::SHIFT_LEFT_LOGICAL, &[ty_u32, bit, low32, sh3]);
                        let not3 = get_const_u32(&mut b, &mut u32_consts, !3u32);
                        let not3_64 = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::U_CONVERT, &[ty_u64, not3_64, not3]);
                        let aligned = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::BITWISE_AND, &[ty_u64, aligned, addr, not3_64]);
                        let psb_ptr = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::CONVERT_U_TO_PTR, &[ty_ptr_psb_u32, psb_ptr, aligned]);
                        let elem_ptr = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::ACCESS_CHAIN, &[ty_ptr_psb_elem_u32, elem_ptr, psb_ptr, c0]);
                        let raw = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::LOAD, &[ty_u32, raw, elem_ptr, 0x2, 4]);
                        let cnt = get_const_u32(&mut b, &mut u32_consts, u32::from(*bits));
                        let val = b.alloc_id();
                        let opc = if *sign_extend { op::BIT_FIELD_S_EXTRACT } else { op::BIT_FIELD_U_EXTRACT };
                        SpirvBuilder::emit_into(&mut b.functions, opc, &[ty_u32, val, raw, bit, cnt]);
                        val
                    } else {
                        c0
                    }
                }
                IrOp::DeviceAddrStore {
                    addr_lo,
                    addr_hi,
                    byte_offset,
                    values,
                } => {
                    if let Some(pt) = pt_decls.as_mut() {
                        begin_loop_body(&mut b, block, &block_labels, &mut loop_merge_done, &mut cur_label);
                        let is_uniform = pt_uniform.contains(addr_lo) && pt_uniform.contains(addr_hi);
                        for (lane, &v) in values.iter().enumerate() {
                            let off = i64::from(*byte_offset) + (lane as i64) * 4;
                            let key = (cur_half, *addr_lo, *addr_hi, off);
                            let lookup = if let Some(&cached) =
                                pt_cache.get(&key).filter(|c| pt_dom[bi][c.def_block])
                            {
                                cached
                            } else {
                                let raw = pt.pack_guest_addr(
                                    &mut b,
                                    get(*addr_lo, &val_map),
                                    get(*addr_hi, &val_map),
                                    off,
                                );
                                let aligned = b.alloc_id();
                                SpirvBuilder::emit_into(
                                    &mut b.functions,
                                    op::BITWISE_AND,
                                    &[ty_u64, aligned, raw, pt.c_align_mask],
                                );
                                let l = pt.emit_pure_lookup(
                                    &mut b,
                                    aligned,
                                    is_uniform,
                                    bi,
                                    &mut cur_label,
                                );
                                if pred_open.is_none() {
                                    pt_cache.insert(key, l);
                                }
                                l
                            };
                            pt.emit_guarded_store_u32(
                                &mut b,
                                &mut u32_consts,
                                lookup,
                                get(v, &val_map),
                                &mut cur_label,
                            );
                            if pred_open.is_none() && !lookup.fault_emitted {
                                let mut updated = lookup;
                                updated.fault_emitted = true;
                                updated.def_block = bi;
                                pt_cache.insert(key, updated);
                            }
                        }
                    } else if uses_v1_bda {
                        let lo64 = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::U_CONVERT, &[ty_u64, lo64, get(*addr_lo, &val_map)]);
                        let hi64 = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::U_CONVERT, &[ty_u64, hi64, get(*addr_hi, &val_map)]);
                        let hi_shift = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::SHIFT_LEFT_LOGICAL, &[ty_u64, hi_shift, hi64, c32]);
                        let base_addr = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::BITWISE_OR, &[ty_u64, base_addr, lo64, hi_shift]);
                        for (lane, &v) in values.iter().enumerate() {
                            let off_bytes = byte_offset.wrapping_add((lane * 4) as i32) as u32;
                            let addr = if off_bytes != 0 {
                                let off_u32 = get_const_u32(&mut b, &mut u32_consts, off_bytes);
                                let off64 = b.alloc_id();
                                SpirvBuilder::emit_into(&mut b.functions, op::U_CONVERT, &[ty_u64, off64, off_u32]);
                                let sum = b.alloc_id();
                                SpirvBuilder::emit_into(&mut b.functions, op::I_ADD, &[ty_u64, sum, base_addr, off64]);
                                sum
                            } else {
                                base_addr
                            };
                            let psb_ptr = b.alloc_id();
                            SpirvBuilder::emit_into(&mut b.functions, op::CONVERT_U_TO_PTR, &[ty_ptr_psb_u32, psb_ptr, addr]);
                            let elem_ptr = b.alloc_id();
                            SpirvBuilder::emit_into(&mut b.functions, op::ACCESS_CHAIN, &[ty_ptr_psb_elem_u32, elem_ptr, psb_ptr, c0]);
                            SpirvBuilder::emit_into(&mut b.functions, op::STORE, &[elem_ptr, get(v, &val_map), 0x2, 4]);
                        }
                    }
                    0
                }
                IrOp::DeviceAddrStoreSubword {
                    addr_lo,
                    addr_hi,
                    byte_offset,
                    bits,
                    value,
                } => {
                    if let Some(pt) = pt_decls.as_mut() {
                        begin_loop_body(&mut b, block, &block_labels, &mut loop_merge_done, &mut cur_label);
                        let off = i64::from(*byte_offset);
                        let raw_addr = pt.pack_guest_addr(
                            &mut b,
                            get(*addr_lo, &val_map),
                            get(*addr_hi, &val_map),
                            off,
                        );
                        let low32_full = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::U_CONVERT, &[ty_u32, low32_full, raw_addr]);
                        let low32 = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::BITWISE_AND, &[ty_u32, low32, low32_full, pt.c3_u32]);
                        let sh = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::SHIFT_LEFT_LOGICAL, &[ty_u32, sh, low32, pt.c3_u32]);
                        let c_maskbits = get_const_u32(&mut b, &mut u32_consts, (1u32 << *bits) - 1);
                        let mask = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::SHIFT_LEFT_LOGICAL, &[ty_u32, mask, c_maskbits, sh]);
                        let dv = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::BITWISE_AND, &[ty_u32, dv, get(*value, &val_map), c_maskbits]);
                        let shifted_val = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::SHIFT_LEFT_LOGICAL, &[ty_u32, shifted_val, dv, sh]);
                        let key = (cur_half, *addr_lo, *addr_hi, off);
                        let is_uniform = pt_uniform.contains(addr_lo) && pt_uniform.contains(addr_hi);
                        let lookup = if let Some(&cached) =
                            pt_cache.get(&key).filter(|c| pt_dom[bi][c.def_block])
                        {
                            cached
                        } else {
                            let aligned = b.alloc_id();
                            SpirvBuilder::emit_into(
                                &mut b.functions,
                                op::BITWISE_AND,
                                &[ty_u64, aligned, raw_addr, pt.c_align_mask],
                            );
                            let l = pt.emit_pure_lookup(
                                &mut b,
                                aligned,
                                is_uniform,
                                bi,
                                &mut cur_label,
                            );
                            if pred_open.is_none() {
                                pt_cache.insert(key, l);
                            }
                            l
                        };
                        pt.emit_guarded_store_subword(
                            &mut b,
                            &mut u32_consts,
                            lookup,
                            mask,
                            shifted_val,
                            &mut cur_label,
                        );
                        if pred_open.is_none() && !lookup.fault_emitted {
                            let mut updated = lookup;
                            updated.fault_emitted = true;
                            updated.def_block = bi;
                            pt_cache.insert(key, updated);
                        }
                    } else if uses_v1_bda {
                        // byte-granular sub-dword flat store: shift/mask within the containing
                        // aligned dword and merge with the reference's compare-exchange loop
                        // (StoreSubwordInBounds, spirvEmitterMemory.cpp:658-692) because
                        // neighboring lanes share the host dword
                        let lo64 = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::U_CONVERT, &[ty_u64, lo64, get(*addr_lo, &val_map)]);
                        let hi64 = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::U_CONVERT, &[ty_u64, hi64, get(*addr_hi, &val_map)]);
                        let hi_shift = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::SHIFT_LEFT_LOGICAL, &[ty_u64, hi_shift, hi64, c32]);
                        let mut addr = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::BITWISE_OR, &[ty_u64, addr, lo64, hi_shift]);
                        if *byte_offset != 0 {
                            let off_u32 = get_const_u32(&mut b, &mut u32_consts, *byte_offset as u32);
                            let off64 = b.alloc_id();
                            SpirvBuilder::emit_into(&mut b.functions, op::U_CONVERT, &[ty_u64, off64, off_u32]);
                            let sum = b.alloc_id();
                            SpirvBuilder::emit_into(&mut b.functions, op::I_ADD, &[ty_u64, sum, addr, off64]);
                            addr = sum;
                        }
                        let c3u = get_const_u32(&mut b, &mut u32_consts, 3);
                        let c3u64 = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::U_CONVERT, &[ty_u64, c3u64, c3u]);
                        let low = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::BITWISE_AND, &[ty_u64, low, addr, c3u64]);
                        let low32 = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::U_CONVERT, &[ty_u32, low32, low]);
                        let sh = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::SHIFT_LEFT_LOGICAL, &[ty_u32, sh, low32, c3u]);
                        let not3 = get_const_u32(&mut b, &mut u32_consts, !3u32);
                        let not3_64 = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::U_CONVERT, &[ty_u64, not3_64, not3]);
                        let aligned = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::BITWISE_AND, &[ty_u64, aligned, addr, not3_64]);
                        let psb_ptr = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::CONVERT_U_TO_PTR, &[ty_ptr_psb_u32, psb_ptr, aligned]);
                        let ptr = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::ACCESS_CHAIN, &[ty_ptr_psb_elem_u32, ptr, psb_ptr, c0]);
                        let c_maskbits = get_const_u32(&mut b, &mut u32_consts, (1u32 << *bits) - 1);
                        let mask = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::SHIFT_LEFT_LOGICAL, &[ty_u32, mask, c_maskbits, sh]);
                        let dv = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::BITWISE_AND, &[ty_u32, dv, get(*value, &val_map), c_maskbits]);
                        let val = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::SHIFT_LEFT_LOGICAL, &[ty_u32, val, dv, sh]);
                        begin_loop_body(&mut b, block, &block_labels, &mut loop_merge_done, &mut cur_label);
                        let store_label = cur_label;
                        let init = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::ATOMIC_LOAD, &[ty_u32, init, ptr, c1, c0]);
                        let (header, body, cont, cas_merge) = (b.alloc_id(), b.alloc_id(), b.alloc_id(), b.alloc_id());
                        SpirvBuilder::emit_into(&mut b.functions, op::BRANCH, &[header]);
                        SpirvBuilder::emit_into(&mut b.functions, op::LABEL, &[header]);
                        let (old_v, res) = (b.alloc_id(), b.alloc_id());
                        SpirvBuilder::emit_into(&mut b.functions, op::PHI, &[ty_u32, old_v, init, store_label, res, cont]);
                        SpirvBuilder::emit_into(&mut b.functions, op::LOOP_MERGE, &[cas_merge, cont, 0]);
                        SpirvBuilder::emit_into(&mut b.functions, op::BRANCH, &[body]);
                        SpirvBuilder::emit_into(&mut b.functions, op::LABEL, &[body]);
                        let nmask = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::NOT, &[ty_u32, nmask, mask]);
                        let keep = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::BITWISE_AND, &[ty_u32, keep, old_v, nmask]);
                        let next = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::BITWISE_OR, &[ty_u32, next, keep, val]);
                        SpirvBuilder::emit_into(&mut b.functions, op::ATOMIC_COMPARE_EXCHANGE, &[ty_u32, res, ptr, c1, c0, c0, next, old_v]);
                        let done = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::I_EQUAL, &[ty_bool, done, res, old_v]);
                        SpirvBuilder::emit_into(&mut b.functions, op::BRANCH_CONDITIONAL, &[done, cas_merge, cont]);
                        SpirvBuilder::emit_into(&mut b.functions, op::LABEL, &[cont]);
                        SpirvBuilder::emit_into(&mut b.functions, op::BRANCH, &[header]);
                        SpirvBuilder::emit_into(&mut b.functions, op::LABEL, &[cas_merge]);
                        let fsem = get_const_u32(&mut b, &mut u32_consts, 0x48);
                        SpirvBuilder::emit_into(&mut b.functions, op::MEMORY_BARRIER, &[c1, fsem]);
                        cur_label = cas_merge;
                    }
                    0
                }
                IrOp::ImageLoad { image, coords, lod } => {
                    // OpImageFetch (sampled) / OpImageRead (storage) with the kind's texel type
                    // (spirvEmitterImage.cpp ImageLoad paths; CoordU32 :181-196, LodU32 :198-203)
                    let guest: Vec<u32> = coords.iter().map(|v| get(*v, &val_map)).collect();
                    let lod_id = lod.map(|v| get(v, &val_map));
                    let emit_load = |b: &mut SpirvBuilder,
                                     imgs: &mut images::ImageDecls,
                                     u32_consts: &mut HashMap<u32, u32>,
                                     f32_consts: &mut HashMap<u32, u32>,
                                     img_val: u32,
                                     s: images::ImageSlot|
                     -> u32 {
                        let coord = imgs.coord_u32(b, u32_consts, &s, &guest);
                        let sample = guest.get(s.info.coords as usize).copied().unwrap_or(c0);
                        let tt = imgs.texel_type(b, &s);
                        let id = b.alloc_id();
                        let opc = if s.storage { op::IMAGE_READ } else { op::IMAGE_FETCH };
                        let mut ops = vec![tt, id, img_val, coord];
                        if s.info.ms {
                            ops.extend([0x40, sample]); // Sample
                        } else if !s.storage {
                            let l = b.alloc_id();
                            SpirvBuilder::emit_into(&mut b.functions, op::BITCAST, &[ty_u32, l, lod_id.unwrap_or(c0)]);
                            ops.extend([0x2, l]); // Lod
                        }
                        if s.storage && !s.atomic {
                            imgs.caps.insert(images::cap::STORAGE_IMAGE_READ_WITHOUT_FORMAT);
                        }
                        SpirvBuilder::emit_into(&mut b.functions, opc, &ops);
                        if !s.depth && format_info(s.conversion_format).is_some_and(|i| i.packed && matches!(i.kind, 0 | 2)) {
                            let info = format_info(s.conversion_format).unwrap();
                            convert_packed_texel(b, u32_consts, &info, s.shader_swizzle, id, ty_u32, ty_i32, ty_f32, ty_v2f32, ty_v4f32, ty_v4u32, ty_bool, glsl_ext, &get_const_u32)
                        } else {
                            imgs.texel_to_bits(b, f32_consts, &s, id)
                        }
                    };
                    let heap_ind = ir
                        .resources
                        .images
                        .get(image.0 as usize)
                        .and_then(|img| img.indirect.as_ref())
                        .filter(|ind| ind.heap && ind.indirect_resources.len() >= 2);
                    if let (Some(ind), Some(&key_val), Some(flat_srt)) = (heap_ind, ir.image_keys.get(&inst.id.0), var_flat_srt) {
                        if ind.indirect_resources.len() > 2 && block.is_loop_header && !loop_merge_done {
                            if let (Some(merge), Some(cont)) = (block.merge_bb, block.continue_bb) {
                                SpirvBuilder::emit_into(
                                    &mut b.functions,
                                    op::LOOP_MERGE,
                                    &[block_labels[merge.0 as usize], block_labels[cont.0 as usize], 0],
                                );
                                let body = b.alloc_id();
                                SpirvBuilder::emit_into(&mut b.functions, op::BRANCH, &[body]);
                                SpirvBuilder::emit_into(&mut b.functions, op::LABEL, &[body]);
                                cur_label = body;
                            }
                            loop_merge_done = true;
                        }
                        let key_id = get(key_val, &val_map);
                        heap::emit_heap_dispatch(
                            &mut b,
                            &mut u32_consts,
                            flat_srt,
                            ty_bool,
                            ty_u32,
                            ty_u64,
                            ty_ptr_ssbo_u32,
                            ty_ptr_psb_elem_u32,
                            c0,
                            ind,
                            key_id,
                            ty_v4f32,
                            &mut cur_label,
                            |b, u32_consts, cand, element| {
                                if let Some((s, decl)) = heap::candidate_slot(cand).and_then(|s| heap.find_by_kind(s.kind).map(|d| (s, *d))) {
                                    let img_val = heap::HeapDecls::load_image(b, &decl, &s, element);
                                    emit_load(b, &mut imgs, u32_consts, &mut f32_consts, img_val, s)
                                } else {
                                    gaps.insert("heap image (emitter)".into());
                                    let z = b.alloc_id();
                                    SpirvBuilder::emit_into(&mut b.functions, op::COMPOSITE_CONSTRUCT, &[ty_v4f32, z, c_f0, c_f0, c_f0, c_f0]);
                                    z
                                }
                            },
                        )
                    } else if let Some((img_val, s, _)) = imgs.load_image(&mut b, &mut u32_consts, image.0) {
                        emit_load(&mut b, &mut imgs, &mut u32_consts, &mut f32_consts, img_val, s)
                    } else {
                        if imgs.slots.get(image.0 as usize) == Some(&Err(images::NoSlot::Heap)) {
                            gaps.insert("heap image (emitter)".into());
                        }
                        let z = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::COMPOSITE_CONSTRUCT, &[ty_v4f32, z, c_f0, c_f0, c_f0, c_f0]);
                        z
                    }
                }
                IrOp::ImageStore { image, coords, values, .. } => {
                    // OpImageWrite of a four-component texel of the kind's class
                    // (EmitStorageImageWrite, spirvEmitterAnalysis.cpp:228-251)
                    let guest: Vec<u32> = coords.iter().map(|v| get(*v, &val_map)).collect();
                    let vals: Vec<u32> = values.iter().map(|v| get(*v, &val_map)).collect();
                    let emit_store = |b: &mut SpirvBuilder,
                                      imgs: &mut images::ImageDecls,
                                      u32_consts: &mut HashMap<u32, u32>,
                                      img_val: u32,
                                      s: images::ImageSlot| {
                        let coord = imgs.coord_u32(b, u32_consts, &s, &guest);
                        let scalar = match s.numeric_class {
                            images::numeric::UINT => ty_u32,
                            images::numeric::SINT => ty_i32,
                            _ => ty_f32,
                        };
                        let zero = if scalar == ty_f32 { c_f0 } else { c0 };
                        let comps: Vec<u32> = (0..4).map(|i| vals.get(i).copied().unwrap_or(zero)).collect();
                        let texel = imgs.construct(b, scalar, &comps);
                        let mut ops = vec![img_val, coord, texel];
                        if s.info.ms {
                            ops.extend([0x40, guest.get(s.info.coords as usize).copied().unwrap_or(c0)]);
                        }
                        if !s.atomic {
                            imgs.caps.insert(images::cap::STORAGE_IMAGE_WRITE_WITHOUT_FORMAT);
                        }
                        SpirvBuilder::emit_into(&mut b.functions, op::IMAGE_WRITE, &ops);
                    };
                    let heap_ind = ir
                        .resources
                        .images
                        .get(image.0 as usize)
                        .and_then(|img| img.indirect.as_ref())
                        .filter(|ind| ind.heap && ind.indirect_resources.len() >= 2);
                    if let (Some(ind), Some(&key_val), Some(flat_srt)) = (heap_ind, ir.image_keys.get(&inst.id.0), var_flat_srt) {
                        if ind.indirect_resources.len() > 2 && block.is_loop_header && !loop_merge_done {
                            if let (Some(merge), Some(cont)) = (block.merge_bb, block.continue_bb) {
                                SpirvBuilder::emit_into(
                                    &mut b.functions,
                                    op::LOOP_MERGE,
                                    &[block_labels[merge.0 as usize], block_labels[cont.0 as usize], 0],
                                );
                                let body = b.alloc_id();
                                SpirvBuilder::emit_into(&mut b.functions, op::BRANCH, &[body]);
                                SpirvBuilder::emit_into(&mut b.functions, op::LABEL, &[body]);
                                cur_label = body;
                            }
                            loop_merge_done = true;
                        }
                        let key_id = get(key_val, &val_map);
                        heap::emit_heap_dispatch(
                            &mut b,
                            &mut u32_consts,
                            flat_srt,
                            ty_bool,
                            ty_u32,
                            ty_u64,
                            ty_ptr_ssbo_u32,
                            ty_ptr_psb_elem_u32,
                            c0,
                            ind,
                            key_id,
                            0,
                            &mut cur_label,
                            |b, u32_consts, cand, element| {
                                if let Some((s, decl)) = heap::candidate_slot(cand)
                                    .filter(|s| s.storage)
                                    .and_then(|s| heap.find_by_kind(s.kind).map(|d| (s, *d)))
                                {
                                    let img_val = heap::HeapDecls::load_image(b, &decl, &s, element);
                                    emit_store(b, &mut imgs, u32_consts, img_val, s);
                                }
                                0
                            },
                        );
                    } else if let Some((img_val, s, _)) = imgs.load_image(&mut b, &mut u32_consts, image.0) {
                        emit_store(&mut b, &mut imgs, &mut u32_consts, img_val, s);
                    } else if imgs.slots.get(image.0 as usize) == Some(&Err(images::NoSlot::Heap)) {
                        gaps.insert("heap image (emitter)".into());
                    }
                    0
                }
                IrOp::PackImageD16 { source, image, dmask, component_count } if profile.layout == LayoutVersion::V0 => {
                    // ResultVector's data_bits=16 repack (spirvEmitterImage.cpp:241-280): the
                    // dense component sequence (dmask order) pairs into output dwords — integer
                    // textures mask/or the low halves, the rest PackHalf2x16 of the f32 values,
                    // missing lanes zero
                    let src = get(*source, &val_map);
                    let integer = imgs.slot(image.0).is_some_and(|s| matches!(s.numeric_class, images::numeric::UINT | images::numeric::SINT));
                    let count = u32::from(*component_count).max(1);
                    let words = count.div_ceil(2);
                    let c16 = get_const_u32(&mut b, &mut u32_consts, 16);
                    let cffff = get_const_u32(&mut b, &mut u32_consts, 0xffff);
                    let fzero = {
                        let id = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::BITCAST, &[ty_f32, id, c0]);
                        id
                    };
                    let dense_lane = |b: &mut SpirvBuilder, i: u32| {
                        // the texture channel of the i-th set dmask bit (DmaskComponent)
                        let mut seen = 0u32;
                        let mut ch = 0u32;
                        for c in 0..4u32 {
                            if (dmask >> c) & 1 != 0 {
                                if seen == i {
                                    ch = c;
                                    break;
                                }
                                seen += 1;
                            }
                        }
                        let x = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::COMPOSITE_EXTRACT, &[ty_f32, x, src, ch]);
                        x
                    };
                    let mut packed = [c0; 4];
                    for w in 0..words {
                        let lo = dense_lane(&mut b, w * 2);
                        let hi = if w * 2 + 1 < count { dense_lane(&mut b, w * 2 + 1) } else { fzero };
                        if integer {
                            let mut bits = [0u32; 2];
                            for (k, lane) in [lo, hi].iter().enumerate() {
                                let u = b.alloc_id();
                                SpirvBuilder::emit_into(&mut b.functions, op::BITCAST, &[ty_u32, u, *lane]);
                                let m = b.alloc_id();
                                SpirvBuilder::emit_into(&mut b.functions, op::BITWISE_AND, &[ty_u32, m, u, cffff]);
                                bits[k] = m;
                            }
                            let sh = b.alloc_id();
                            SpirvBuilder::emit_into(&mut b.functions, op::SHIFT_LEFT_LOGICAL, &[ty_u32, sh, bits[1], c16]);
                            let id = b.alloc_id();
                            SpirvBuilder::emit_into(&mut b.functions, op::BITWISE_OR, &[ty_u32, id, bits[0], sh]);
                            packed[w as usize] = id;
                        } else {
                            let pair = b.alloc_id();
                            SpirvBuilder::emit_into(&mut b.functions, op::COMPOSITE_CONSTRUCT, &[ty_v2f32, pair, lo, hi]);
                            let id = b.alloc_id();
                            SpirvBuilder::emit_into(&mut b.functions, op::EXT_INST, &[ty_u32, id, glsl_ext, glsl::PACK_HALF_2X16, pair]);
                            packed[w as usize] = id;
                        }
                    }
                    let id = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::COMPOSITE_CONSTRUCT, &[ty_v4u32, id, packed[0], packed[1], packed[2], packed[3]]);
                    id
                }
                IrOp::UnpackImageD16 { source, image, lane } if profile.layout == LayoutVersion::V0 => {
                    // one lane of a packed D16 store texel (StoreTexel, spirvEmitterMemory.cpp-
                    // style, spirvEmitterImage.cpp:621-656): integer textures keep the raw bits,
                    // the rest widen f16 to f32
                    let src = get(*source, &val_map);
                    let integer = imgs.slot(image.0).is_some_and(|s| matches!(s.numeric_class, images::numeric::UINT | images::numeric::SINT));
                    let c_off = get_const_u32(&mut b, &mut u32_consts, 16 * u32::from(*lane));
                    let c_cnt = get_const_u32(&mut b, &mut u32_consts, 16);
                    let raw = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::BIT_FIELD_U_EXTRACT, &[ty_u32, raw, src, c_off, c_cnt]);
                    if integer {
                        raw
                    } else {
                        f16_bits_to_f32(&mut b, raw, ty_v2f32, ty_f32, ty_u32, glsl_ext)
                    }
                }
                IrOp::ImageAtomic { image, coords, op: aop, value, compare } => {
                    let guest: Vec<u32> = coords.iter().map(|v| get(*v, &val_map)).collect();
                    let slot = imgs.slot(image.0).filter(|s| s.atomic);
                    let ptr = if slot.is_some() { imgs.image_pointer(&mut b, &mut u32_consts, image.0) } else { None };
                    if let (Some(s), Some((ptr, _))) = (slot, ptr) {
                        let coord = imgs.coord_u32(&mut b, &mut u32_consts, &s, &guest);
                        let texel_ptr = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::IMAGE_TEXEL_POINTER, &[ty_ptr_img_u32, texel_ptr, ptr, coord, c0]);
                        let val_id = get(*value, &val_map);
                        let result = if matches!(aop, AtomicOp::FMin | AtomicOp::FMax) {
                            // Float image atomic min/max: OpAtomicCompareExchange loop over the
                            // texel pointer with the reference's float ordering
                            // (EmitFloatAtomicReplacement spirvEmitterMemoryHelpers.cpp:866-887,
                            // AtomicUpdate spirvEmitterInternal.h:736-776)
                            let k = |b: &mut SpirvBuilder, c: &mut HashMap<u32, u32>, v: u32| get_const_u32(b, c, v);
                            let (observed, merge) = float_atomic_cas_loop(&mut b, &mut u32_consts, &k, ty_u32, ty_bool, texel_ptr, val_id, *aop == AtomicOp::FMax, c1, c0);
                            cur_label = merge;
                            observed
                        } else {
                            let id = b.alloc_id();
                            if *aop == AtomicOp::CmpSwap {
                                let cmp_id = compare.map_or(c0, |v| get(v, &val_map));
                                SpirvBuilder::emit_into(&mut b.functions, op::ATOMIC_COMPARE_EXCHANGE, &[ty_u32, id, texel_ptr, c1, c0, c0, val_id, cmp_id]);
                            } else {
                                let spv_op = match aop {
                                    AtomicOp::Add => op::ATOMIC_I_ADD,
                                    AtomicOp::Sub => op::ATOMIC_I_SUB,
                                    AtomicOp::Swap => op::ATOMIC_EXCHANGE,
                                    AtomicOp::SMin => op::ATOMIC_S_MIN,
                                    AtomicOp::UMin => op::ATOMIC_U_MIN,
                                    AtomicOp::SMax => op::ATOMIC_S_MAX,
                                    AtomicOp::UMax => op::ATOMIC_U_MAX,
                                    AtomicOp::And => op::ATOMIC_AND,
                                    AtomicOp::Or => op::ATOMIC_OR,
                                    _ => op::ATOMIC_XOR,
                                };
                                SpirvBuilder::emit_into(&mut b.functions, spv_op, &[ty_u32, id, texel_ptr, c1, c0, val_id]);
                            }
                            id
                        };
                        // SHCWAVE: OpMemoryBarrier(Device, AcquireRelease | ImageMemory)
                        // (spirvEmitterMemoryHelpers.cpp:829-842)
                        let fsem = get_const_u32(&mut b, &mut u32_consts, 0x808);
                        SpirvBuilder::emit_into(&mut b.functions, op::MEMORY_BARRIER, &[c1, fsem]);
                        result
                    } else {
                        if imgs.slots.get(image.0 as usize) == Some(&Err(images::NoSlot::Heap)) {
                            gaps.insert("heap image (emitter)".into());
                        }
                        c0
                    }
                }
                IrOp::ImageSample { image, sampler, coords, lod, bias, dref, offset, grad, clamp } => {
                    // (EmitImageSample, spirvEmitterImage.cpp; CoordF32 :150-175): implicit LOD
                    // only in the pixel stage, depth compare returns (d, 0, 0, 0)
                    let guest: Vec<u32> = coords.iter().map(|v| get(*v, &val_map)).collect();
                    let lod_zero = lod.is_some_and(|l| matches!(defs.get(&l), Some(IrOp::ConstU32(0))));
                    let (lod, bias, dref, clamp) = (lod.map(|v| get(v, &val_map)), bias.map(|v| get(v, &val_map)), dref.map(|v| get(v, &val_map)), clamp.map(|v| get(v, &val_map)));
                    let offset_const = offset.and_then(|o| match defs.get(&o) {
                        Some(IrOp::ConstU32(c)) => Some(*c),
                        _ => None,
                    });
                    let offset = offset.map(|v| get(v, &val_map));
                    let grad: Vec<u32> = grad.iter().map(|v| get(*v, &val_map)).collect();
                    let emit_sample = |b: &mut SpirvBuilder,
                                           imgs: &mut images::ImageDecls,
                                           u32_consts: &mut HashMap<u32, u32>,
                                           f32_consts: &mut HashMap<u32, u32>,
                                           gaps: &mut std::collections::BTreeSet<String>,
                                           img_val: u32,
                                           s: images::ImageSlot,
                                           ty_sampled: u32,
                                           samp_val: u32,
                                           is_heap: bool|
                     -> u32 {
                        let combined = if is_heap {
                            heap::HeapDecls::make_sampled_image(b, ty_sampled, img_val, samp_val)
                        } else {
                            let id = b.alloc_id();
                            SpirvBuilder::emit_into(&mut b.functions, op::SAMPLED_IMAGE, &[ty_sampled, id, img_val, samp_val]);
                            id
                        };
                        let coord = imgs.coord_f32(b, u32_consts, f32_consts, &s, &guest);
                        let fbits = |b: &mut SpirvBuilder, v: u32| {
                            let id = b.alloc_id();
                            SpirvBuilder::emit_into(&mut b.functions, op::BITCAST, &[ty_f32, id, v]);
                            id
                        };
                        let implicit = ir.stage == Stage::Pixel && lod.is_none() && grad.is_empty();
                        // packed UNorm conversion on a direct 2D sample_lz: bilinear filtering by
                        // hand (spirvEmitterImage.cpp:1057-1070); other shapes keep the raw path
                        let lz = grad.is_empty()
                            && bias.is_none()
                            && (lod_zero || (lod.is_none() && ir.stage != Stage::Pixel));
                        if !is_heap && !s.depth && s.dimension == images::dim::D2 && lz && format_info(s.conversion_format).is_some_and(|i| i.packed && i.kind == 2) {
                            let info = format_info(s.conversion_format).unwrap();
                            return sample_packed_unorm_lz(b, imgs, u32_consts, &info, s.shader_swizzle, combined, img_val, coord, ty_f32, ty_u32, ty_v4f32, ty_v4u32, glsl_ext, &get_const_u32);
                        }
                        let mut operands: Vec<u32> = Vec::new();
                        // image operands in mask-bit order: Bias, Lod, Grad, ConstOffset/Offset
                        let mut mask = if implicit {
                            if let Some(bv) = bias {
                                operands.push(fbits(b, bv));
                                0x1 // Bias
                            } else {
                                0
                            }
                        } else if !grad.is_empty() {
                            let (dx, dy) = imgs.grad_operands(b, f32_consts, &s, &grad);
                            operands.extend([dx, dy]);
                            0x4 // Grad
                        } else {
                            // explicit lod: the `_cl` clamp folds into the operand
                            // (spirvEmitterImage.cpp:1284-1289)
                            let mut lv = lod.map_or(c_f0, |l| fbits(b, l));
                            if let Some(cl) = clamp {
                                let cl = fbits(b, cl);
                                let m = b.alloc_id();
                                SpirvBuilder::emit_into(&mut b.functions, op::EXT_INST, &[ty_f32, m, glsl_ext, glsl::F_MAX, lv, cl]);
                                lv = m;
                            }
                            operands.push(lv);
                            0x2 // Lod
                        };
                        if let Some(o) = offset {
                            let (m, id) = imgs.offset_operand(b, u32_consts, &s, o, offset_const);
                            mask |= m;
                            operands.push(id);
                        }
                        // MinLod follows the offset in operand order, for the shapes that did not
                        // fold the clamp into an explicit lod (spirvEmitterImage.cpp:1310-1317)
                        if mask & 0x2 == 0 {
                            if let Some(cl) = clamp {
                                mask |= 0x80; // MinLod
                                operands.push(fbits(b, cl));
                            }
                        }
                        let id = b.alloc_id();
                        let tt = imgs.texel_type(b, &s);
                        if s.depth && s.info.spirv_dim == 2 {
                            // Vulkan has no depth-compare sampling of 3D images
                            gaps.insert("depth-compare sampling of a 3D image (compare not applied)".into());
                        }
                        if s.depth && s.info.spirv_dim != 2 {
                            let d = dref.map_or(c_f0, |d| fbits(b, d));
                            let opc = if implicit { op::IMAGE_SAMPLE_DREF_IMPLICIT_LOD } else { op::IMAGE_SAMPLE_DREF_EXPLICIT_LOD };
                            let mut ops = vec![ty_f32, id, combined, coord, d];
                            if mask != 0 {
                                ops.push(mask);
                                ops.extend(&operands);
                            }
                            SpirvBuilder::emit_into(&mut b.functions, opc, &ops);
                            let v = b.alloc_id();
                            SpirvBuilder::emit_into(&mut b.functions, op::COMPOSITE_CONSTRUCT, &[ty_v4f32, v, id, c_f0, c_f0, c_f0]);
                            v
                        } else {
                            let opc = if implicit { op::IMAGE_SAMPLE_IMPLICIT_LOD } else { op::IMAGE_SAMPLE_EXPLICIT_LOD };
                            let mut ops = vec![tt, id, combined, coord];
                            if mask != 0 {
                                ops.push(mask);
                                ops.extend(&operands);
                            }
                            SpirvBuilder::emit_into(&mut b.functions, opc, &ops);
                            imgs.texel_to_bits(b, f32_consts, &s, id)
                        }
                    };
                    let heap_ind = ir
                        .resources
                        .images
                        .get(image.0 as usize)
                        .and_then(|img| img.indirect.as_ref())
                        .filter(|ind| ind.heap && ind.indirect_resources.len() >= 2);
                    if let (Some(ind), Some(&key_val), Some(flat_srt)) = (heap_ind, ir.image_keys.get(&inst.id.0), var_flat_srt) {
                        if let Some(samp_val) = imgs.load_sampler(&mut b, &mut u32_consts, sampler.0) {
                            if ind.indirect_resources.len() > 2 && block.is_loop_header && !loop_merge_done {
                                if let (Some(merge), Some(cont)) = (block.merge_bb, block.continue_bb) {
                                    SpirvBuilder::emit_into(
                                        &mut b.functions,
                                        op::LOOP_MERGE,
                                        &[block_labels[merge.0 as usize], block_labels[cont.0 as usize], 0],
                                    );
                                    let body = b.alloc_id();
                                    SpirvBuilder::emit_into(&mut b.functions, op::BRANCH, &[body]);
                                    SpirvBuilder::emit_into(&mut b.functions, op::LABEL, &[body]);
                                    cur_label = body;
                                }
                                loop_merge_done = true;
                            }
                            let key_id = get(key_val, &val_map);
                            heap::emit_heap_dispatch(
                                &mut b,
                                &mut u32_consts,
                                flat_srt,
                                ty_bool,
                                ty_u32,
                                ty_u64,
                                ty_ptr_ssbo_u32,
                                ty_ptr_psb_elem_u32,
                                c0,
                                ind,
                                key_id,
                                ty_v4f32,
                                &mut cur_label,
                                |b, u32_consts, cand, element| {
                                    if let Some((s, decl)) = heap::candidate_slot(cand)
                                        .filter(|s| !s.storage)
                                        .and_then(|s| heap.find_by_kind(s.kind).map(|d| (s, *d)))
                                    {
                                        let img_val = heap::HeapDecls::load_image(b, &decl, &s, element);
                                        emit_sample(b, &mut imgs, u32_consts, &mut f32_consts, &mut gaps, img_val, s, decl.ty_sampled, samp_val, true)
                                    } else {
                                        let z = b.alloc_id();
                                        SpirvBuilder::emit_into(&mut b.functions, op::COMPOSITE_CONSTRUCT, &[ty_v4f32, z, c_f0, c_f0, c_f0, c_f0]);
                                        z
                                    }
                                },
                            )
                        } else {
                            gaps.insert("heap image (emitter)".into());
                            let z = b.alloc_id();
                            SpirvBuilder::emit_into(&mut b.functions, op::COMPOSITE_CONSTRUCT, &[ty_v4f32, z, c_f0, c_f0, c_f0, c_f0]);
                            z
                        }
                    } else {
                        let loaded = imgs.load_image(&mut b, &mut u32_consts, image.0).filter(|(_, s, _)| !s.storage);
                        let samp = if loaded.is_some() { imgs.load_sampler(&mut b, &mut u32_consts, sampler.0) } else { None };
                        if let (Some((img_val, s, k)), Some(samp_val)) = (loaded, samp) {
                            emit_sample(&mut b, &mut imgs, &mut u32_consts, &mut f32_consts, &mut gaps, img_val, s, k.ty_sampled, samp_val, false)
                        } else {
                            if imgs.slots.get(image.0 as usize) == Some(&Err(images::NoSlot::Heap)) {
                                gaps.insert("heap image (emitter)".into());
                            }
                            let z = b.alloc_id();
                            SpirvBuilder::emit_into(&mut b.functions, op::COMPOSITE_CONSTRUCT, &[ty_v4f32, z, c_f0, c_f0, c_f0, c_f0]);
                            z
                        }
                    }
                }
                IrOp::ImageGather4 { image, sampler, coords, component, dref, offset, lod, horizontal } => {
                    let guest: Vec<u32> = coords.iter().map(|v| get(*v, &val_map)).collect();
                    let dref = dref.map(|v| get(v, &val_map));
                    let offset_const = offset.and_then(|o| match defs.get(&o) {
                        Some(IrOp::ConstU32(c)) => Some(*c),
                        _ => None,
                    });
                    let offset = offset.map(|v| get(v, &val_map));
                    let lod_nonzero = lod.is_some_and(|l| !matches!(defs.get(&l), Some(IrOp::ConstU32(0))));
                    let emit_gather = |b: &mut SpirvBuilder,
                                       imgs: &mut images::ImageDecls,
                                       u32_consts: &mut HashMap<u32, u32>,
                                       f32_consts: &mut HashMap<u32, u32>,
                                       gaps: &mut std::collections::BTreeSet<String>,
                                       img_val: u32,
                                       s: images::ImageSlot,
                                       ty_sampled: u32,
                                       samp_val: u32,
                                       is_heap: bool|
                     -> u32 {
                        let combined = if is_heap {
                            heap::HeapDecls::make_sampled_image(b, ty_sampled, img_val, samp_val)
                        } else {
                            let id = b.alloc_id();
                            SpirvBuilder::emit_into(&mut b.functions, op::SAMPLED_IMAGE, &[ty_sampled, id, img_val, samp_val]);
                            id
                        };
                        let coord = imgs.coord_f32(b, u32_consts, f32_consts, &s, &guest);
                        let tt = imgs.texel_type(b, &s);
                        // gather operands: offsets (an explicit LOD needs ImageGatherBiasLodAMD:
                        // a nonzero LOD is a gap, level 0 is what Vulkan gathers)
                        let mut operands: Vec<u32> = Vec::new();
                        let mut mask = 0u32;
                        if lod_nonzero {
                            gaps.insert("gather with a nonzero explicit LOD (level 0 used)".into());
                        }
                        if *horizontal {
                            // horizontal gather: the constant x offsets replace any texel offset
                            // (spirvEmitterImage.cpp:1209-1215)
                            if let Some(hc) = horizontal_offsets {
                                mask |= 0x20; // ConstOffsets
                                operands.push(hc);
                            }
                        } else if let Some(o) = offset {
                            let (m, oid) = imgs.offset_operand(b, u32_consts, &s, o, offset_const);
                            mask |= m;
                            operands.push(oid);
                        }
                        let id = b.alloc_id();
                        let mut tail = Vec::new();
                        if mask != 0 {
                            tail.push(mask);
                            tail.extend(&operands);
                        }
                        if s.depth {
                            let d = b.alloc_id();
                            SpirvBuilder::emit_into(&mut b.functions, op::BITCAST, &[ty_f32, d, dref.unwrap_or(c0)]);
                            let mut ops = vec![ty_v4f32, id, combined, coord, d];
                            ops.extend(&tail);
                            SpirvBuilder::emit_into(&mut b.functions, op::IMAGE_DREF_GATHER, &ops);
                            id
                        } else {
                            let comp_c = get_const_u32(b, u32_consts, u32::from(*component));
                            let mut ops = vec![tt, id, combined, coord, comp_c];
                            ops.extend(&tail);
                            SpirvBuilder::emit_into(&mut b.functions, op::IMAGE_GATHER, &ops);
                            imgs.texel_to_bits(b, f32_consts, &s, id)
                        }
                    };
                    let heap_ind = ir
                        .resources
                        .images
                        .get(image.0 as usize)
                        .and_then(|img| img.indirect.as_ref())
                        .filter(|ind| ind.heap && ind.indirect_resources.len() >= 2);
                    if let (Some(ind), Some(&key_val), Some(flat_srt)) = (heap_ind, ir.image_keys.get(&inst.id.0), var_flat_srt) {
                        if let Some(samp_val) = imgs.load_sampler(&mut b, &mut u32_consts, sampler.0) {
                            if ind.indirect_resources.len() > 2 && block.is_loop_header && !loop_merge_done {
                                if let (Some(merge), Some(cont)) = (block.merge_bb, block.continue_bb) {
                                    SpirvBuilder::emit_into(
                                        &mut b.functions,
                                        op::LOOP_MERGE,
                                        &[block_labels[merge.0 as usize], block_labels[cont.0 as usize], 0],
                                    );
                                    let body = b.alloc_id();
                                    SpirvBuilder::emit_into(&mut b.functions, op::BRANCH, &[body]);
                                    SpirvBuilder::emit_into(&mut b.functions, op::LABEL, &[body]);
                                    cur_label = body;
                                }
                                loop_merge_done = true;
                            }
                            let key_id = get(key_val, &val_map);
                            heap::emit_heap_dispatch(
                                &mut b,
                                &mut u32_consts,
                                flat_srt,
                                ty_bool,
                                ty_u32,
                                ty_u64,
                                ty_ptr_ssbo_u32,
                                ty_ptr_psb_elem_u32,
                                c0,
                                ind,
                                key_id,
                                ty_v4f32,
                                &mut cur_label,
                                |b, u32_consts, cand, element| {
                                    if let Some((s, decl)) = heap::candidate_slot(cand)
                                        .filter(|s| !s.storage && s.info.spirv_dim == 1)
                                        .and_then(|s| heap.find_by_kind(s.kind).map(|d| (s, *d)))
                                    {
                                        let img_val = heap::HeapDecls::load_image(b, &decl, &s, element);
                                        emit_gather(b, &mut imgs, u32_consts, &mut f32_consts, &mut gaps, img_val, s, decl.ty_sampled, samp_val, true)
                                    } else {
                                        let z = b.alloc_id();
                                        SpirvBuilder::emit_into(&mut b.functions, op::COMPOSITE_CONSTRUCT, &[ty_v4f32, z, c_f0, c_f0, c_f0, c_f0]);
                                        z
                                    }
                                },
                            )
                        } else {
                            gaps.insert("heap image (emitter)".into());
                            let z = b.alloc_id();
                            SpirvBuilder::emit_into(&mut b.functions, op::COMPOSITE_CONSTRUCT, &[ty_v4f32, z, c_f0, c_f0, c_f0, c_f0]);
                            z
                        }
                    } else {
                        let loaded = imgs.load_image(&mut b, &mut u32_consts, image.0).filter(|(_, s, _)| !s.storage && s.info.spirv_dim == 1);
                        let samp = if loaded.is_some() { imgs.load_sampler(&mut b, &mut u32_consts, sampler.0) } else { None };
                        if let (Some((img_val, s, k)), Some(samp_val)) = (loaded, samp) {
                            emit_gather(&mut b, &mut imgs, &mut u32_consts, &mut f32_consts, &mut gaps, img_val, s, k.ty_sampled, samp_val, false)
                        } else {
                            if imgs.slots.get(image.0 as usize) == Some(&Err(images::NoSlot::Heap)) {
                                gaps.insert("heap image (emitter)".into());
                            }
                            let z = b.alloc_id();
                            SpirvBuilder::emit_into(&mut b.functions, op::COMPOSITE_CONSTRUCT, &[ty_v4f32, z, c_f0, c_f0, c_f0, c_f0]);
                            z
                        }
                    }
                }
                IrOp::ImageQuerySize { image, lod } => {
                    // QueryDimensions (spirvEmitterImage.cpp:297-326): guest components (a 1D
                    // image's host height skipped), levels when not multisampled
                    let lod_id = get(*lod, &val_map);
                    let emit_query_size = |b: &mut SpirvBuilder,
                                           imgs: &mut images::ImageDecls,
                                           img_val: u32,
                                           s: images::ImageSlot|
                     -> u32 {
                        let n = s.info.host_coords();
                        let size_ty = imgs.vec(b, ty_u32, n);
                        let size = b.alloc_id();
                        let with_lod = !s.info.ms && !s.storage;
                        if with_lod {
                            let l = b.alloc_id();
                            SpirvBuilder::emit_into(&mut b.functions, op::BITCAST, &[ty_u32, l, lod_id]);
                            SpirvBuilder::emit_into(&mut b.functions, op::IMAGE_QUERY_SIZE_LOD, &[size_ty, size, img_val, l]);
                        } else {
                            SpirvBuilder::emit_into(&mut b.functions, op::IMAGE_QUERY_SIZE, &[size_ty, size, img_val]);
                        }
                        let mut r = [c0, c0, c0, c0];
                        for (i, slot) in r.iter_mut().enumerate().take(s.info.coords as usize) {
                            let comp = if s.info.one_dim && i != 0 { i as u32 + 1 } else { i as u32 };
                            *slot = if n == 1 {
                                size
                            } else {
                                let e = b.alloc_id();
                                SpirvBuilder::emit_into(&mut b.functions, op::COMPOSITE_EXTRACT, &[ty_u32, e, size, comp]);
                                e
                            };
                        }
                        if !s.info.ms {
                            r[3] = if s.storage {
                                c1
                            } else {
                                let lv = b.alloc_id();
                                SpirvBuilder::emit_into(&mut b.functions, op::IMAGE_QUERY_LEVELS, &[ty_u32, lv, img_val]);
                                lv
                            };
                        }
                        let id = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::COMPOSITE_CONSTRUCT, &[ty_v4u32, id, r[0], r[1], r[2], r[3]]);
                        id
                    };
                    let heap_ind = ir
                        .resources
                        .images
                        .get(image.0 as usize)
                        .and_then(|img| img.indirect.as_ref())
                        .filter(|ind| ind.heap && ind.indirect_resources.len() >= 2);
                    if let (Some(ind), Some(&key_val), Some(flat_srt)) = (heap_ind, ir.image_keys.get(&inst.id.0), var_flat_srt) {
                        if ind.indirect_resources.len() > 2 && block.is_loop_header && !loop_merge_done {
                            if let (Some(merge), Some(cont)) = (block.merge_bb, block.continue_bb) {
                                SpirvBuilder::emit_into(
                                    &mut b.functions,
                                    op::LOOP_MERGE,
                                    &[block_labels[merge.0 as usize], block_labels[cont.0 as usize], 0],
                                );
                                let body = b.alloc_id();
                                SpirvBuilder::emit_into(&mut b.functions, op::BRANCH, &[body]);
                                SpirvBuilder::emit_into(&mut b.functions, op::LABEL, &[body]);
                                cur_label = body;
                            }
                            loop_merge_done = true;
                        }
                        let key_id = get(key_val, &val_map);
                        heap::emit_heap_dispatch(
                            &mut b,
                            &mut u32_consts,
                            flat_srt,
                            ty_bool,
                            ty_u32,
                            ty_u64,
                            ty_ptr_ssbo_u32,
                            ty_ptr_psb_elem_u32,
                            c0,
                            ind,
                            key_id,
                            ty_v4u32,
                            &mut cur_label,
                            |b, _u32_consts, cand, element| {
                                if let Some((s, decl)) = heap::candidate_slot(cand).and_then(|s| heap.find_by_kind(s.kind).map(|d| (s, *d))) {
                                    let img_val = heap::HeapDecls::load_image(b, &decl, &s, element);
                                    emit_query_size(b, &mut imgs, img_val, s)
                                } else {
                                    gaps.insert("heap image (emitter)".into());
                                    let z = b.alloc_id();
                                    SpirvBuilder::emit_into(&mut b.functions, op::COMPOSITE_CONSTRUCT, &[ty_v4u32, z, c0, c0, c0, c0]);
                                    z
                                }
                            },
                        )
                    } else if let Some((img_val, s, _)) = imgs.load_image(&mut b, &mut u32_consts, image.0) {
                        emit_query_size(&mut b, &mut imgs, img_val, s)
                    } else {
                        if imgs.slots.get(image.0 as usize) == Some(&Err(images::NoSlot::Heap)) {
                            gaps.insert("heap image (emitter)".into());
                        }
                        let z = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::COMPOSITE_CONSTRUCT, &[ty_v4u32, z, c0, c0, c0, c0]);
                        z
                    }
                }
                IrOp::ImageQueryLod { image, sampler, coords } => {
                    let guest: Vec<u32> = coords.iter().map(|v| get(*v, &val_map)).collect();
                    let emit_query_lod = |b: &mut SpirvBuilder,
                                          imgs: &mut images::ImageDecls,
                                          u32_consts: &mut HashMap<u32, u32>,
                                          f32_consts: &mut HashMap<u32, u32>,
                                          img_val: u32,
                                          s: images::ImageSlot,
                                          ty_sampled: u32,
                                          samp_val: u32,
                                          is_heap: bool|
                     -> u32 {
                        let combined = if is_heap {
                            heap::HeapDecls::make_sampled_image(b, ty_sampled, img_val, samp_val)
                        } else {
                            let id = b.alloc_id();
                            SpirvBuilder::emit_into(&mut b.functions, op::SAMPLED_IMAGE, &[ty_sampled, id, img_val, samp_val]);
                            id
                        };
                        // the query takes the spatial coordinates only (no layer)
                        let mut ss = s;
                        if ss.info.arrayed {
                            ss.info.coords -= 1;
                            ss.cube = false;
                        }
                        let coord = imgs.coord_f32(b, u32_consts, f32_consts, &ss, &guest);
                        let id = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::IMAGE_QUERY_LOD, &[ty_v2f32, id, combined, coord]);
                        id
                    };
                    let heap_ind = ir
                        .resources
                        .images
                        .get(image.0 as usize)
                        .and_then(|img| img.indirect.as_ref())
                        .filter(|ind| ind.heap && ind.indirect_resources.len() >= 2);
                    if let (Some(ind), Some(&key_val), Some(flat_srt), true) =
                        (heap_ind, ir.image_keys.get(&inst.id.0), var_flat_srt, ir.stage == Stage::Pixel)
                    {
                        if let Some(samp_val) = imgs.load_sampler(&mut b, &mut u32_consts, sampler.0) {
                            if ind.indirect_resources.len() > 2 && block.is_loop_header && !loop_merge_done {
                                if let (Some(merge), Some(cont)) = (block.merge_bb, block.continue_bb) {
                                    SpirvBuilder::emit_into(
                                        &mut b.functions,
                                        op::LOOP_MERGE,
                                        &[block_labels[merge.0 as usize], block_labels[cont.0 as usize], 0],
                                    );
                                    let body = b.alloc_id();
                                    SpirvBuilder::emit_into(&mut b.functions, op::BRANCH, &[body]);
                                    SpirvBuilder::emit_into(&mut b.functions, op::LABEL, &[body]);
                                    cur_label = body;
                                }
                                loop_merge_done = true;
                            }
                            let key_id = get(key_val, &val_map);
                            heap::emit_heap_dispatch(
                                &mut b,
                                &mut u32_consts,
                                flat_srt,
                                ty_bool,
                                ty_u32,
                                ty_u64,
                                ty_ptr_ssbo_u32,
                                ty_ptr_psb_elem_u32,
                                c0,
                                ind,
                                key_id,
                                ty_v2f32,
                                &mut cur_label,
                                |b, u32_consts, cand, element| {
                                    if let Some((s, decl)) = heap::candidate_slot(cand)
                                        .filter(|s| !s.storage && !s.info.ms)
                                        .and_then(|s| heap.find_by_kind(s.kind).map(|d| (s, *d)))
                                    {
                                        let img_val = heap::HeapDecls::load_image(b, &decl, &s, element);
                                        emit_query_lod(b, &mut imgs, u32_consts, &mut f32_consts, img_val, s, decl.ty_sampled, samp_val, true)
                                    } else {
                                        let z = b.alloc_id();
                                        SpirvBuilder::emit_into(&mut b.functions, op::COMPOSITE_CONSTRUCT, &[ty_v2f32, z, c_f0, c_f0]);
                                        z
                                    }
                                },
                            )
                        } else {
                            gaps.insert("heap image (emitter)".into());
                            let z = b.alloc_id();
                            SpirvBuilder::emit_into(&mut b.functions, op::COMPOSITE_CONSTRUCT, &[ty_v2f32, z, c_f0, c_f0]);
                            z
                        }
                    } else {
                        let loaded = imgs.load_image(&mut b, &mut u32_consts, image.0).filter(|(_, s, _)| !s.storage && !s.info.ms);
                        let samp = if loaded.is_some() { imgs.load_sampler(&mut b, &mut u32_consts, sampler.0) } else { None };
                        if let (Some((img_val, s, k)), Some(samp_val), true) = (loaded, samp, ir.stage == Stage::Pixel) {
                            emit_query_lod(&mut b, &mut imgs, &mut u32_consts, &mut f32_consts, img_val, s, k.ty_sampled, samp_val, false)
                        } else {
                            if imgs.slots.get(image.0 as usize) == Some(&Err(images::NoSlot::Heap)) {
                                gaps.insert("heap image (emitter)".into());
                            }
                            let z = b.alloc_id();
                            SpirvBuilder::emit_into(&mut b.functions, op::COMPOSITE_CONSTRUCT, &[ty_v2f32, z, c_f0, c_f0]);
                            z
                        }
                    }
                }
                IrOp::BvhIntersectRay {
                    node_ptr_lo,
                    node_ptr_hi,
                    ray_extent,
                    ..
                } => {
                    // Software BVH traversal node fetch: combines 64-bit node pointer and returns
                    // 4 child/hit slots (v0: inline/hoisted page-table lookup with ~0u missing
                    // sentinel; v1: direct PhysicalStorageBuffer load).
                    let invalid_node = get_const_u32(&mut b, &mut u32_consts, u32::MAX);
                    if let Some(pt) = pt_decls.as_mut() {
                        begin_loop_body(&mut b, block, &block_labels, &mut loop_merge_done, &mut cur_label);
                        let key = (cur_half, *node_ptr_lo, *node_ptr_hi, 0i64);
                        let is_uniform =
                            pt_uniform.contains(node_ptr_lo) && pt_uniform.contains(node_ptr_hi);
                        let lookup = if let Some(&cached) =
                            pt_cache.get(&key).filter(|c| pt_dom[bi][c.def_block])
                        {
                            cached
                        } else {
                            let raw = pt.pack_guest_addr(
                                &mut b,
                                get(*node_ptr_lo, &val_map),
                                get(*node_ptr_hi, &val_map),
                                0,
                            );
                            let aligned = b.alloc_id();
                            SpirvBuilder::emit_into(
                                &mut b.functions,
                                op::BITWISE_AND,
                                &[ty_u64, aligned, raw, pt.c_align_mask],
                            );
                            let l = pt.emit_pure_lookup(
                                &mut b,
                                aligned,
                                is_uniform,
                                bi,
                                &mut cur_label,
                            );
                            if pred_open.is_none() {
                                pt_cache.insert(key, l);
                            }
                            l
                        };
                        let child0 =
                            pt.emit_guarded_load_u32(&mut b, lookup, invalid_node, &mut cur_label);
                        if pred_open.is_none() && !lookup.fault_emitted {
                            let mut updated = lookup;
                            updated.fault_emitted = true;
                            updated.def_block = bi;
                            pt_cache.insert(key, updated);
                        }
                        let id = b.alloc_id();
                        SpirvBuilder::emit_into(
                            &mut b.functions,
                            op::COMPOSITE_CONSTRUCT,
                            &[ty_v4u32, id, child0, get(*ray_extent, &val_map), invalid_node, invalid_node],
                        );
                        id
                    } else if uses_v1_bda {
                        let lo64 = b.alloc_id();
                        SpirvBuilder::emit_into(
                            &mut b.functions,
                            op::U_CONVERT,
                            &[ty_u64, lo64, get(*node_ptr_lo, &val_map)],
                        );
                        let hi64 = b.alloc_id();
                        SpirvBuilder::emit_into(
                            &mut b.functions,
                            op::U_CONVERT,
                            &[ty_u64, hi64, get(*node_ptr_hi, &val_map)],
                        );
                        let hi_sh = b.alloc_id();
                        SpirvBuilder::emit_into(
                            &mut b.functions,
                            op::SHIFT_LEFT_LOGICAL,
                            &[ty_u64, hi_sh, hi64, c32],
                        );
                        let addr64 = b.alloc_id();
                        SpirvBuilder::emit_into(
                            &mut b.functions,
                            op::BITWISE_OR,
                            &[ty_u64, addr64, lo64, hi_sh],
                        );
                        let psb_ptr = b.alloc_id();
                        SpirvBuilder::emit_into(
                            &mut b.functions,
                            op::CONVERT_U_TO_PTR,
                            &[ty_ptr_psb_u32, psb_ptr, addr64],
                        );
                        let elem_ptr = b.alloc_id();
                        SpirvBuilder::emit_into(
                            &mut b.functions,
                            op::ACCESS_CHAIN,
                            &[ty_ptr_psb_elem_u32, elem_ptr, psb_ptr, c0],
                        );
                        let child0 = b.alloc_id();
                        SpirvBuilder::emit_into(
                            &mut b.functions,
                            op::LOAD,
                            &[ty_u32, child0, elem_ptr, 0x2, 4],
                        );
                        let id = b.alloc_id();
                        SpirvBuilder::emit_into(
                            &mut b.functions,
                            op::COMPOSITE_CONSTRUCT,
                            &[ty_v4u32, id, child0, get(*ray_extent, &val_map), invalid_node, invalid_node],
                        );
                        id
                    } else {
                        let id = b.alloc_id();
                        SpirvBuilder::emit_into(
                            &mut b.functions,
                            op::COMPOSITE_CONSTRUCT,
                            &[ty_v4u32, id, invalid_node, invalid_node, invalid_node, invalid_node],
                        );
                        id
                    }
                }
                IrOp::Bvh8IntersectRay { origin, dir, node, exec, .. } => {
                    // EmitBvh8Intersect (spirvEmitterTrinityBvh.cpp:488-505): lanes outside EXEC
                    // get the null result, the others the shared intersection function. That
                    // function (node fetch, box/triangle/instance tests and the child sort,
                    // :16-465) is not emitted here: every lane gets the reference's result for a
                    // node it cannot fetch (:369-376; dwords 0-9 ~0, a triangle node's slots a
                    // miss at t = +inf, the ray passed through, not an instance), so guest walk
                    // loops end. The module carries the "BVH operation" gap.
                    let (ty_res, null_res) = match ty_bvh8 {
                        Some(t) => t,
                        None => {
                            // TypeBvh8Result (:5-11): {uvec4, uvec4, uvec4, uvec4, uint}
                            let t = b.alloc_id();
                            SpirvBuilder::emit_into(&mut b.types_globals, op::TYPE_STRUCT, &[t, ty_v4u32, ty_v4u32, ty_v4u32, ty_v4u32, ty_u32]);
                            let null = b.alloc_id();
                            SpirvBuilder::emit_into(&mut b.types_globals, op::CONSTANT_NULL, &[t, null]);
                            ty_bvh8 = Some((t, null));
                            (t, null)
                        }
                    };
                    begin_loop_body(&mut b, block, &block_labels, &mut loop_merge_done, &mut cur_label);
                    let pre = cur_label;
                    let (then_l, merge_l) = open_selection(&mut b, get(*exec, &val_map));
                    let all_ones = get_const_u32(&mut b, &mut u32_consts, u32::MAX);
                    let c7 = get_const_u32(&mut b, &mut u32_consts, 7);
                    let kind = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::BITWISE_AND, &[ty_u32, kind, get(*node, &val_map), c7]);
                    let triangle = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::U_LESS_THAN, &[ty_bool, triangle, kind, c2]);
                    // per triangle slot: t = +inf, 1.0, ~0, 0; other nodes ~0 (invalid[], :369-375)
                    let mut slot = [0u32; 3];
                    for (s, x) in slot.iter_mut().zip([0x7f80_0000u32, 0x3f80_0000, 0]) {
                        let x = get_const_u32(&mut b, &mut u32_consts, x);
                        *s = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::SELECT, &[ty_u32, *s, triangle, x, all_ones]);
                    }
                    let [t, one, zero] = slot;
                    let o = origin.map(|v| get(v, &val_map));
                    let d = dir.map(|v| get(v, &val_map));
                    let mut groups = [0u32; 4];
                    for (id, g) in groups.iter_mut().zip([
                        [t, one, all_ones, zero],
                        [t, one, all_ones, zero],
                        [all_ones, all_ones, o[0], o[1]],
                        [o[2], d[0], d[1], d[2]],
                    ]) {
                        *id = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::COMPOSITE_CONSTRUCT, &[ty_v4u32, *id, g[0], g[1], g[2], g[3]]);
                    }
                    // Result (:84-90): the four groups and the instance flag 0
                    let value = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::COMPOSITE_CONSTRUCT, &[ty_res, value, groups[0], groups[1], groups[2], groups[3], c0]);
                    close_selection(&mut b, merge_l);
                    let r = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::PHI, &[ty_res, r, value, then_l, null_res, pre]);
                    cur_label = merge_l;
                    r
                }
                IrOp::Bvh8Extract { result, index } => {
                    // EmitBvh8Extract (spirvEmitterTrinityBvh.cpp:475-486): dword i is member i/4,
                    // component i%4; dword 16 is member 4
                    let index = u32::from(*index);
                    if index > 16 {
                        return Err(SafeReason::SpirvEmit("invalid BVH8 result component".into()));
                    }
                    let id = b.alloc_id();
                    let mut ops = vec![ty_u32, id, get(*result, &val_map)];
                    if index == 16 {
                        ops.push(4);
                    } else {
                        ops.extend([index / 4, index % 4]);
                    }
                    SpirvBuilder::emit_into(&mut b.functions, op::COMPOSITE_EXTRACT, &ops);
                    id
                }
                IrOp::RayQueryValid { query_index } => {
                    // EmitRayQueryValid (spirvEmitterRayQuery.cpp:39-47)
                    let lo = sd_load(&mut b, &mut u32_consts, ray_query_dword + 2 * *query_index);
                    let hi = sd_load(&mut b, &mut u32_consts, ray_query_dword + 2 * *query_index + 1);
                    let lo64 = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::U_CONVERT, &[ty_u64, lo64, lo]);
                    let hi64 = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::U_CONVERT, &[ty_u64, hi64, hi]);
                    let c32 = get_const_u32(&mut b, &mut u32_consts, 32);
                    let hi_sh = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::SHIFT_LEFT_LOGICAL, &[ty_u64, hi_sh, hi64, c32]);
                    let addr = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::BITWISE_OR, &[ty_u64, addr, lo64, hi_sh]);
                    let present = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::I_NOT_EQUAL, &[ty_bool, present, addr, rq_c_u64_0]);
                    begin_loop_body(&mut b, block, &block_labels, &mut loop_merge_done, &mut cur_label);
                    let pre = cur_label;
                    let (then_l, merge_l) = open_selection(&mut b, present);
                    let ptr = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::CONVERT_U_TO_PTR, &[ty_ptr_psb_elem_u32, ptr, addr]);
                    let valid_w = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::LOAD, &[ty_u32, valid_w, ptr, 2, 4]);
                    let valid = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::I_NOT_EQUAL, &[ty_bool, valid, valid_w, c0]);
                    close_selection(&mut b, merge_l);
                    let r = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::PHI, &[ty_bool, r, valid, then_l, const_false, pre]);
                    cur_label = merge_l;
                    r
                }
                IrOp::RayQueryInitialize {
                    query_index,
                    ray_origin,
                    ray_dir,
                    ray_t_max,
                    cull_mask,
                    active,
                } => {
                    // EmitRayQueryInitialize (spirvEmitterRayQuery.cpp:59-91)
                    let lo = sd_load(&mut b, &mut u32_consts, ray_query_dword + 2 * *query_index);
                    let hi = sd_load(&mut b, &mut u32_consts, ray_query_dword + 2 * *query_index + 1);
                    let lo64 = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::U_CONVERT, &[ty_u64, lo64, lo]);
                    let hi64 = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::U_CONVERT, &[ty_u64, hi64, hi]);
                    let c32 = get_const_u32(&mut b, &mut u32_consts, 32);
                    let hi_sh = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::SHIFT_LEFT_LOGICAL, &[ty_u64, hi_sh, hi64, c32]);
                    let addr = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::BITWISE_OR, &[ty_u64, addr, lo64, hi_sh]);
                    let present = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::I_NOT_EQUAL, &[ty_bool, present, addr, rq_c_u64_0]);
                    let rq_var = ray_query_vars[half as usize];
                    let ty_v3f32 = imgs.types.get(&mut b, op::TYPE_VECTOR, &[ty_f32, 3]);
                    let raw = [
                        get(ray_origin[0], &val_map),
                        get(ray_origin[1], &val_map),
                        get(ray_origin[2], &val_map),
                        get(ray_dir[0], &val_map),
                        get(ray_dir[1], &val_map),
                        get(ray_dir[2], &val_map),
                        get(*ray_t_max, &val_map),
                    ];
                    let act_v = get(*active, &val_map);
                    let mask_v = get(*cull_mask, &val_map);
                    begin_loop_body(&mut b, block, &block_labels, &mut loop_merge_done, &mut cur_label);
                    let (_then_l, merge_l) = open_selection(&mut b, present);
                    let mut ray_f = [0u32; 7];
                    for i in 0..7 {
                        let f = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::BITCAST, &[ty_f32, f, raw[i]]);
                        ray_f[i] = f;
                    }
                    let ge0 = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::F_ORD_GREATER_THAN_EQUAL, &[ty_bool, ge0, ray_f[6], rq_c_f32_0]);
                    let mut traced = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::LOGICAL_AND, &[ty_bool, traced, ge0, act_v]);
                    for &rf in &ray_f[..6] {
                        let abs_v = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::EXT_INST, &[ty_f32, abs_v, glsl_ext, glsl::F_ABS, rf]);
                        let fin = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::F_ORD_LESS_THAN, &[ty_bool, fin, abs_v, rq_c_f32_inf]);
                        let next_t = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::LOGICAL_AND, &[ty_bool, next_t, traced, fin]);
                        traced = next_t;
                    }
                    for rf in &mut ray_f {
                        let sel = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::SELECT, &[ty_f32, sel, traced, *rf, rq_c_f32_0]);
                        *rf = sel;
                    }
                    let orig_v3 = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::COMPOSITE_CONSTRUCT, &[ty_v3f32, orig_v3, ray_f[0], ray_f[1], ray_f[2]]);
                    let dir_v3 = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::COMPOSITE_CONSTRUCT, &[ty_v3f32, dir_v3, ray_f[3], ray_f[4], ray_f[5]]);
                    let acc_at = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::I_ADD, &[ty_u64, acc_at, addr, rq_c_u64_16]);
                    let acc_ptr = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::CONVERT_U_TO_PTR, &[ty_ptr_psb_elem_u64, acc_ptr, acc_at]);
                    let acc_u64 = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::LOAD, &[ty_u64, acc_u64, acc_ptr, 2, 8]);
                    let accel = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::CONVERT_U_TO_ACCELERATION_STRUCTURE_KHR, &[ty_accel_struct, accel, acc_u64]);
                    let sel_mask = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::SELECT, &[ty_u32, sel_mask, traced, mask_v, c0]);
                    SpirvBuilder::emit_into(
                        &mut b.functions,
                        op::RAY_QUERY_INITIALIZE_KHR,
                        &[rq_var, accel, c0, sel_mask, orig_v3, rq_c_f32_0, dir_v3, ray_f[6]],
                    );
                    close_selection(&mut b, merge_l);
                    cur_label = merge_l;
                    0
                }
                IrOp::RayQueryProceed { query_index, active } => {
                    // EmitRayQueryProceed (spirvEmitterRayQuery.cpp:95-101)
                    let lo = sd_load(&mut b, &mut u32_consts, ray_query_dword + 2 * *query_index);
                    let hi = sd_load(&mut b, &mut u32_consts, ray_query_dword + 2 * *query_index + 1);
                    let lo64 = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::U_CONVERT, &[ty_u64, lo64, lo]);
                    let hi64 = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::U_CONVERT, &[ty_u64, hi64, hi]);
                    let c32 = get_const_u32(&mut b, &mut u32_consts, 32);
                    let hi_sh = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::SHIFT_LEFT_LOGICAL, &[ty_u64, hi_sh, hi64, c32]);
                    let addr = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::BITWISE_OR, &[ty_u64, addr, lo64, hi_sh]);
                    let present = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::I_NOT_EQUAL, &[ty_bool, present, addr, rq_c_u64_0]);
                    let rq_var = ray_query_vars[half as usize];
                    begin_loop_body(&mut b, block, &block_labels, &mut loop_merge_done, &mut cur_label);
                    let pre = cur_label;
                    let (then_l, merge_l) = open_selection(&mut b, present);
                    let proc = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::RAY_QUERY_PROCEED_KHR, &[ty_bool, proc, rq_var]);
                    close_selection(&mut b, merge_l);
                    let proceeded = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::PHI, &[ty_bool, proceeded, proc, then_l, const_false, pre]);
                    cur_label = merge_l;
                    let r = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::LOGICAL_AND, &[ty_bool, r, get(*active, &val_map), proceeded]);
                    r
                }
                IrOp::RayQueryCandidate { active } => {
                    // EmitRayQueryCandidate (spirvEmitterRayQuery.cpp:104-130)
                    let rq_var = ray_query_vars[half as usize];
                    begin_loop_body(&mut b, block, &block_labels, &mut loop_merge_done, &mut cur_label);
                    let pre = cur_label;
                    let (then_l, merge_l) = open_selection(&mut b, get(*active, &val_map));
                    let bary_f = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::RAY_QUERY_GET_INTERSECTION_BARYCENTRICS_KHR, &[ty_v2f32, bary_f, rq_var, c0]);
                    let bary_u = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::BITCAST, &[ty_v2u32, bary_u, bary_f]);
                    let u = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::COMPOSITE_EXTRACT, &[ty_u32, u, bary_u, 0]);
                    let v = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::COMPOSITE_EXTRACT, &[ty_u32, v, bary_u, 1]);
                    let sbt = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::RAY_QUERY_GET_INTERSECTION_INSTANCE_SBT_OFFSET_KHR, &[ty_u32, sbt, rq_var, c0]);
                    let prim = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::RAY_QUERY_GET_INTERSECTION_PRIMITIVE_INDEX_KHR, &[ty_u32, prim, rq_var, c0]);
                    let rec = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::I_ADD, &[ty_u32, rec, sbt, prim]);
                    let tf = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::RAY_QUERY_GET_INTERSECTION_T_KHR, &[ty_f32, tf, rq_var, c0]);
                    let tu = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::BITCAST, &[ty_u32, tu, tf]);
                    let cand = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::COMPOSITE_CONSTRUCT, &[ty_v4u32, cand, tu, u, v, rec]);
                    close_selection(&mut b, merge_l);
                    let r = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::PHI, &[ty_v4u32, r, cand, then_l, rq_c_v4u32_0, pre]);
                    cur_label = merge_l;
                    r
                }
                IrOp::RayQueryCandidateInstance { query_index, active } => {
                    // EmitRayQueryCandidateInstance (spirvEmitterRayQuery.cpp:133-143)
                    let lo = sd_load(&mut b, &mut u32_consts, ray_query_dword + 2 * *query_index);
                    let hi = sd_load(&mut b, &mut u32_consts, ray_query_dword + 2 * *query_index + 1);
                    let lo64 = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::U_CONVERT, &[ty_u64, lo64, lo]);
                    let hi64 = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::U_CONVERT, &[ty_u64, hi64, hi]);
                    let c32 = get_const_u32(&mut b, &mut u32_consts, 32);
                    let hi_sh = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::SHIFT_LEFT_LOGICAL, &[ty_u64, hi_sh, hi64, c32]);
                    let addr = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::BITWISE_OR, &[ty_u64, addr, lo64, hi_sh]);
                    let rq_var = ray_query_vars[half as usize];
                    let c7 = get_const_u32(&mut b, &mut u32_consts, 7);
                    begin_loop_body(&mut b, block, &block_labels, &mut loop_merge_done, &mut cur_label);
                    let pre = cur_label;
                    let (then_l, merge_l) = open_selection(&mut b, get(*active, &val_map));
                    let cidx = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::RAY_QUERY_GET_INTERSECTION_INSTANCE_CUSTOM_INDEX_KHR, &[ty_u32, cidx, rq_var, c0]);
                    let cidx64 = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::U_CONVERT, &[ty_u64, cidx64, cidx]);
                    let off = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::SHIFT_LEFT_LOGICAL, &[ty_u64, off, cidx64, c7]);
                    let base_at = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::I_ADD, &[ty_u64, base_at, addr, rq_c_u64_24]);
                    let base_ptr = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::CONVERT_U_TO_PTR, &[ty_ptr_psb_elem_u64, base_ptr, base_at]);
                    let base = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::LOAD, &[ty_u64, base, base_ptr, 2, 8]);
                    let inst_addr = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::I_ADD, &[ty_u64, inst_addr, base, off]);
                    close_selection(&mut b, merge_l);
                    let r = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::PHI, &[ty_u64, r, inst_addr, then_l, rq_c_u64_0, pre]);
                    cur_label = merge_l;
                    r
                }
                IrOp::RayQueryCandidateFrontFace { active } => {
                    // EmitRayQueryCandidateFrontFace (spirvEmitterRayQuery.cpp:145-152)
                    let rq_var = ray_query_vars[half as usize];
                    begin_loop_body(&mut b, block, &block_labels, &mut loop_merge_done, &mut cur_label);
                    let pre = cur_label;
                    let (then_l, merge_l) = open_selection(&mut b, get(*active, &val_map));
                    let ff = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::RAY_QUERY_GET_INTERSECTION_FRONT_FACE_KHR, &[ty_bool, ff, rq_var, c0]);
                    close_selection(&mut b, merge_l);
                    let r = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::PHI, &[ty_bool, r, ff, then_l, const_false, pre]);
                    cur_label = merge_l;
                    r
                }
                IrOp::RayQueryConfirm { active } => {
                    // EmitRayQueryConfirm (spirvEmitterRayQuery.cpp:154-159)
                    let rq_var = ray_query_vars[half as usize];
                    begin_loop_body(&mut b, block, &block_labels, &mut loop_merge_done, &mut cur_label);
                    let (_then_l, merge_l) = open_selection(&mut b, get(*active, &val_map));
                    SpirvBuilder::emit_into(&mut b.functions, op::RAY_QUERY_CONFIRM_INTERSECTION_KHR, &[rq_var]);
                    close_selection(&mut b, merge_l);
                    cur_label = merge_l;
                    0
                }
                IrOp::DsBvhStackPushPop {
                    addr,
                    data0,
                    data1,
                    offset,
                } => {
                    if let Some(svar) = var_lds {
                        let off_c = get_const_u32(&mut b, &mut u32_consts, *offset);
                        let byte_a = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::I_ADD, &[ty_u32, byte_a, get(*addr, &val_map), off_c]);
                        let idx = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::SHIFT_RIGHT_LOGICAL, &[ty_u32, idx, byte_a, c2]);
                        // bounded like every LDS access (EmitAppendConsume,
                        // spirvEmitterMemory.cpp:2208-2213); out of range the count reads 0
                        let len = get_const_u32(&mut b, &mut u32_consts, lds_dwords);
                        let inb = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::U_LESS_THAN, &[ty_bool, inb, idx, len]);
                        begin_loop_body(&mut b, block, &block_labels, &mut loop_merge_done, &mut cur_label);
                        let pre = cur_label;
                        let (then_l, merge_l) = open_selection(&mut b, inb);
                        let ptr = b.alloc_id();
                        let mut ac = vec![ty_ptr_lds_u32, ptr, svar];
                        if lds_member {
                            ac.push(c0);
                        }
                        ac.push(idx);
                        SpirvBuilder::emit_into(&mut b.functions, op::ACCESS_CHAIN, &ac);
                        let old = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::LOAD, &[ty_u32, old, ptr]);
                        let next = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::BITWISE_OR, &[ty_u32, next, get(*data0, &val_map), get(*data1, &val_map)]);
                        SpirvBuilder::emit_into(&mut b.functions, op::STORE, &[ptr, next]);
                        close_selection(&mut b, merge_l);
                        let r = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::PHI, &[ty_u32, r, old, then_l, c0, pre]);
                        cur_label = merge_l;
                        r
                    } else {
                        c0
                    }
                }
                IrOp::Barrier { workgroup: true, .. } => {
                    // SHCWAVE: AcquireRelease | WorkgroupMemory, plus UniformMemory | ImageMemory
                    // when the program writes a buffer or image: shaders read other waves' stores
                    // with plain loads right after S_BARRIER (reference EmitBarrier,
                    // spirvEmitterFlow.cpp:719-739)
                    let writes = ir.blocks.iter().flat_map(|bl| &bl.insts).any(|i| {
                        matches!(
                            i.op,
                            IrOp::BufferStore { .. }
                                | IrOp::BufferStoreFormat { .. }
                                | IrOp::BufferAtomic { .. }
                                | IrOp::BufferAtomic64 { .. }
                                | IrOp::DeviceAddrStore { .. }
                                | IrOp::ImageStore { .. }
                                | IrOp::ImageAtomic { .. }
                        )
                    });
                    let sem = get_const_u32(&mut b, &mut u32_consts, if writes { 0x948 } else { 0x108 });
                    SpirvBuilder::emit_into(&mut b.functions, op::CONTROL_BARRIER, &[c2, c2, sem]);
                    0
                }
                IrOp::Barrier { workgroup: false, memory: true } => {
                    // SHCWAVE: store completion, OpControlBarrier(Subgroup, Device, Release |
                    // UniformMemory | ImageMemory) (EmitStoreCompletion, spirvEmitterFlow.cpp:703-709)
                    let c3 = get_const_u32(&mut b, &mut u32_consts, 3);
                    let sem = get_const_u32(&mut b, &mut u32_consts, 0x844);
                    SpirvBuilder::emit_into(&mut b.functions, op::CONTROL_BARRIER, &[c3, c1, sem]);
                    0
                }
                IrOp::Barrier { workgroup: false, memory: false } => {
                    // SHCWAVE: GL0/GL1 invalidate, OpMemoryBarrier(Device, Acquire | UniformMemory |
                    // ImageMemory) (EmitDataCacheInvalidate, spirvEmitterFlow.cpp:711-717)
                    let sem = get_const_u32(&mut b, &mut u32_consts, 0x842);
                    SpirvBuilder::emit_into(&mut b.functions, op::MEMORY_BARRIER, &[c1, sem]);
                    0
                }
                IrOp::ExportPosition(vals) => {
                    if let Some(var) = var_out_pos {
                        let v4 = b.alloc_id();
                        SpirvBuilder::emit_into(
                            &mut b.functions,
                            op::COMPOSITE_CONSTRUCT,
                            &[ty_v4f32, v4, get(vals[0], &val_map), get(vals[1], &val_map), get(vals[2], &val_map), get(vals[3], &val_map)],
                        );
                        if let Some(clip) = var_out_clip {
                            // zero-position clip guard (spirvEmitterFlow.cpp:662-684): -1 when
                            // the position is all zero, else 0
                            let ty_bv4 = imgs.vec(&mut b, ty_bool, 4);
                            let zero4 = b.alloc_id();
                            SpirvBuilder::emit_into(&mut b.types_globals, op::CONSTANT_NULL, &[ty_v4f32, zero4]);
                            let eq = b.alloc_id();
                            SpirvBuilder::emit_into(&mut b.functions, op::F_ORD_EQUAL, &[ty_bv4, eq, v4, zero4]);
                            let all = b.alloc_id();
                            SpirvBuilder::emit_into(&mut b.functions, op::ALL, &[ty_bool, all, eq]);
                            let m1 = get_f32_const(&mut b, &mut f32_consts, (-1.0f32).to_bits());
                            let d = b.alloc_id();
                            SpirvBuilder::emit_into(&mut b.functions, op::SELECT, &[ty_f32, d, all, m1, c_f0]);
                            let p = b.alloc_id();
                            SpirvBuilder::emit_into(&mut b.functions, op::ACCESS_CHAIN, &[ty_ptr_out_f32, p, clip, c0]);
                            SpirvBuilder::emit_into(&mut b.functions, op::STORE, &[p, d]);
                        }
                        let p = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::ACCESS_CHAIN, &[ty_ptr_out_v4f32, p, var, c0]);
                        SpirvBuilder::emit_into(&mut b.functions, op::STORE, &[p, v4]);
                    }
                    0
                }
                IrOp::ExportColor { target, values, en, compr } => {
                    // packed UNorm render target: the guest's rgb floats are encoded into the
                    // k11_11_10UNorm bitfield and stored as uvec4 (spirvEmitterFlow.cpp:617-646).
                    // The reference refuses the module when the export is compressed, the
                    // output mode is not 9, or the mapped enable mask misses rgb (:627-631).
                    let alpha_src = ir.pixel.map_or(0, |p| p.alpha_blend_source);
                    // dormant color export: with a logical alpha output, exports beyond the
                    // primary are written nowhere (spirvEmitterFlow.cpp:534-538)
                    if alpha_src == 0 || *target == 0 {
                    let packed_unorm = ir.pixel.and_then(|p| {
                        (p.target_packed_unorm_mask & (1u8 << (*target).min(7)) != 0).then_some(p)
                    });
                    if let Some(p) = packed_unorm {
                        let idx = *target as usize;
                        let mapping = p.target_export_mapping.get(idx).copied().unwrap_or(0xe4);
                        let mode = p.target_output_mode.get(idx).copied().unwrap_or(0);
                        // en == 0 exports return before any store (spirvEmitterFlow.cpp:530-532)
                        if *en != 0 && (*compr || mode != 9 || PixelInputInfo::apply_mask(mapping, *en) & 7 != 7) {
                            return Err(SafeReason::SpirvEmit(format!(
                                "packed UNorm export {target} refused (compr={compr} mode={mode} en={en:#x})"
                            )));
                        }
                        if *en != 0 {
                        if let Some(&(var, _)) = var_out_colors.get(target).filter(|v| v.0 != 0) {
                            let rounding = if p.target_round_mode & (1u8 << idx.min(7)) != 0 {
                                UnormRounding::Truncate
                            } else {
                                UnormRounding::HalfUp
                            };
                            let val = b.alloc_id();
                            SpirvBuilder::emit_into(
                                &mut b.functions,
                                op::COMPOSITE_CONSTRUCT,
                                &[ty_v4f32, val, get(values[0], &val_map), get(values[1], &val_map), get(values[2], &val_map), get(values[3], &val_map)],
                            );
                            // component swizzle before packing (:618-625)
                            let val = if PixelInputInfo::mapping_is_identity(mapping) {
                                val
                            } else {
                                let id = b.alloc_id();
                                SpirvBuilder::emit_into(
                                    &mut b.functions,
                                    op::VECTOR_SHUFFLE,
                                    &[
                                        ty_v4f32, id, val, val,
                                        PixelInputInfo::map_component(mapping, 0),
                                        PixelInputInfo::map_component(mapping, 1),
                                        PixelInputInfo::map_component(mapping, 2),
                                        PixelInputInfo::map_component(mapping, 3),
                                    ],
                                );
                                id
                            };
                            let ubits = b.alloc_id();
                            SpirvBuilder::emit_into(&mut b.functions, op::BITCAST, &[ty_v4u32, ubits, val]);
                            let info = format_info(30).expect("k11_11_10UNorm");
                            let mut packed = c0;
                            for comp in 0..3usize {
                                let raw = b.alloc_id();
                                SpirvBuilder::emit_into(
                                    &mut b.functions,
                                    op::COMPOSITE_EXTRACT,
                                    &[ty_u32, raw, ubits, comp as u32],
                                );
                                let enc = encode_store_component(
                                    &mut b,
                                    &mut u32_consts,
                                    &info,
                                    comp,
                                    raw,
                                    ty_u32,
                                    ty_i32,
                                    ty_f32,
                                    ty_v2f32,
                                    ty_bool,
                                    glsl_ext,
                                    &get_const_u32,
                                    rounding,
                                );
                                // EncodePackedColorComponent: clamp handled inside, then shift to
                                // the component's bit offset and OR (spirvEmitterMemoryHelpers.cpp:741-752)
                                let shifted = if info.bit_offset[comp] == 0 {
                                    enc
                                } else {
                                    let sh = get_const_u32(&mut b, &mut u32_consts, info.bit_offset[comp]);
                                    let id = b.alloc_id();
                                    SpirvBuilder::emit_into(&mut b.functions, op::SHIFT_LEFT_LOGICAL, &[ty_u32, id, enc, sh]);
                                    id
                                };
                                packed = if comp == 0 {
                                    shifted
                                } else {
                                    let id = b.alloc_id();
                                    SpirvBuilder::emit_into(&mut b.functions, op::BITWISE_OR, &[ty_u32, id, packed, shifted]);
                                    id
                                };
                            }
                            let out = b.alloc_id();
                            SpirvBuilder::emit_into(
                                &mut b.functions,
                                op::COMPOSITE_CONSTRUCT,
                                &[ty_v4u32, out, packed, c0, c0, c0],
                            );
                            SpirvBuilder::emit_into(&mut b.functions, op::STORE, &[var, out]);
                        }
                        }
                    } else if let Some(&(var, ty)) = var_out_colors.get(target).filter(|v| v.0 != 0).filter(|_| *en != 0) {
                        // ExportVector (spirvEmitterFlow.cpp:297-374): the guest's export values
                        // carry raw bits in f32 lanes; the enable mask fills the rest with
                        // 0/0/0/1 and compressed exports unpack or extract 16-bit fields.
                        let integer_output = ty != ty_v4f32;
                        let raw: Vec<u32> = values
                            .iter()
                            .map(|v| {
                                let id = b.alloc_id();
                                SpirvBuilder::emit_into(&mut b.functions, op::BITCAST, &[ty_u32, id, get(*v, &val_map)]);
                                id
                            })
                            .collect();
                        let v4 = if *compr && !integer_output {
                            // float compressed export: each pair of lanes is a 2x16 packed dword,
                            // unpacked per the output mode (5 unorm, 6 snorm, else half)
                            let mode = ir.pixel.and_then(|p| p.target_output_mode.get(*target as usize).copied()).unwrap_or(0);
                            let unpack = match mode {
                                5 => glsl::UNPACK_UNORM_2X16,
                                6 => glsl::UNPACK_SNORM_2X16,
                                _ => glsl::UNPACK_HALF_2X16,
                            };
                            let mut f32s = [c_f0, c_f0, c_f0, c_f1];
                            for pair in 0..2u32 {
                                if en & (3 << (pair * 2)) == 0 {
                                    continue;
                                }
                                let unpacked = b.alloc_id();
                                SpirvBuilder::emit_into(
                                    &mut b.functions,
                                    op::EXT_INST,
                                    &[ty_v2f32, unpacked, glsl_ext, unpack, raw[pair as usize]],
                                );
                                for lane in 0..2u32 {
                                    let component = pair * 2 + lane;
                                    if (en >> component) & 1 == 0 {
                                        continue;
                                    }
                                    let lane_val = b.alloc_id();
                                    SpirvBuilder::emit_into(
                                        &mut b.functions,
                                        op::COMPOSITE_EXTRACT,
                                        &[ty_f32, lane_val, unpacked, lane],
                                    );
                                    f32s[component as usize] = lane_val;
                                }
                            }
                            let v = b.alloc_id();
                            SpirvBuilder::emit_into(
                                &mut b.functions,
                                op::COMPOSITE_CONSTRUCT,
                                &[ty_v4f32, v, f32s[0], f32s[1], f32s[2], f32s[3]],
                            );
                            v
                        } else {
                            let c_alpha = if integer_output {
                                get_const_u32(&mut b, &mut u32_consts, 1)
                            } else {
                                get_const_u32(&mut b, &mut u32_consts, 0x3f80_0000)
                            };
                            let mut rawout = [c0, c0, c0, c_alpha];
                            if *compr {
                                // integer compressed export: 16-bit fields, signedness of the target
                                let extract = if ty == ty_v4u32 { op::BIT_FIELD_U_EXTRACT } else { op::BIT_FIELD_S_EXTRACT };
                                for pair in 0..2u32 {
                                    if en & (3 << (pair * 2)) == 0 {
                                        continue;
                                    }
                                    for lane in 0..2u32 {
                                        let component = pair * 2 + lane;
                                        if (en >> component) & 1 == 0 {
                                            continue;
                                        }
                                        let off = get_const_u32(&mut b, &mut u32_consts, lane * 16);
                                        let width = get_const_u32(&mut b, &mut u32_consts, 16);
                                        let field = b.alloc_id();
                                        SpirvBuilder::emit_into(
                                            &mut b.functions,
                                            extract,
                                            &[ty_u32, field, raw[pair as usize], off, width],
                                        );
                                        rawout[component as usize] = field;
                                    }
                                }
                            } else {
                                for component in 0..4usize {
                                    if (en >> component) & 1 != 0 {
                                        rawout[component] = raw[component];
                                    }
                                }
                            }
                            let data = b.alloc_id();
                            SpirvBuilder::emit_into(
                                &mut b.functions,
                                op::COMPOSITE_CONSTRUCT,
                                &[ty_v4u32, data, rawout[0], rawout[1], rawout[2], rawout[3]],
                            );
                            if ty == ty_v4u32 {
                                data
                            } else {
                                let v = b.alloc_id();
                                SpirvBuilder::emit_into(&mut b.functions, op::BITCAST, &[ty, v, data]);
                                v
                            }
                        };
                        // broadcast logical alpha before the primary store: replicate the alpha
                        // lane across all components, overwrite the lane the export mapping
                        // routes alpha through with the blend factor, store to the index-1
                        // output (spirvEmitterFlow.cpp:585-611)
                        if alpha_src != 0 && *target == 0 && ty == ty_v4f32 {
                            if let Some(&(blend_var, _)) = var_out_colors.get(&1u32).filter(|v| v.0 != 0) {
                                let mut alpha = b.alloc_id();
                                SpirvBuilder::emit_into(
                                    &mut b.functions,
                                    op::VECTOR_SHUFFLE,
                                    &[ty_v4f32, alpha, v4, v4, 3, 3, 3, 3],
                                );
                                // ShaderAlphaBlendSource: None, SourceAlpha, SourceAlphaOne, SourceAlphaZero
                                let factor = match alpha_src {
                                    2 => Some(1.0f32),
                                    3 => Some(0.0f32),
                                    _ => None,
                                };
                                if let Some(f) = factor {
                                    let mapping = ir.pixel.and_then(|p| p.target_export_mapping.first().copied()).unwrap_or(0xe4);
                                    if let Some(comp) = (0u32..4).find(|&c| PixelInputInfo::map_component(mapping, c) == 3) {
                                        let fc = get_f32_const(&mut b, &mut f32_consts, f.to_bits());
                                        let inserted = b.alloc_id();
                                        SpirvBuilder::emit_into(
                                            &mut b.functions,
                                            op::COMPOSITE_INSERT,
                                            &[ty_v4f32, inserted, fc, alpha, comp],
                                        );
                                        alpha = inserted;
                                    }
                                }
                                SpirvBuilder::emit_into(&mut b.functions, op::STORE, &[blend_var, alpha]);
                            }
                        }
                        // the component swizzle through target_export_mapping applies to every
                        // pixel MRT export after the broadcast (spirvEmitterFlow.cpp:616-625)
                        let v4 = match ir.pixel {
                            Some(p) if (*target as usize) < p.target_export_mapping.len() => {
                                let mapping = p.target_export_mapping[*target as usize];
                                if PixelInputInfo::mapping_is_identity(mapping) {
                                    v4
                                } else {
                                    let mapped = b.alloc_id();
                                    SpirvBuilder::emit_into(
                                        &mut b.functions,
                                        op::VECTOR_SHUFFLE,
                                        &[
                                            ty, mapped, v4, v4,
                                            PixelInputInfo::map_component(mapping, 0),
                                            PixelInputInfo::map_component(mapping, 1),
                                            PixelInputInfo::map_component(mapping, 2),
                                            PixelInputInfo::map_component(mapping, 3),
                                        ],
                                    );
                                    mapped
                                }
                            }
                            _ => v4,
                        };
                        SpirvBuilder::emit_into(&mut b.functions, op::STORE, &[var, v4]);
                    }
                    }
                    0
                }
                IrOp::ExportParam { location, values } => {
                    if let Some(&var) = var_out_params.get(location) {
                        let v4 = b.alloc_id();
                        SpirvBuilder::emit_into(
                            &mut b.functions,
                            op::COMPOSITE_CONSTRUCT,
                            &[ty_v4f32, v4, get(values[0], &val_map), get(values[1], &val_map), get(values[2], &val_map), get(values[3], &val_map)],
                        );
                        SpirvBuilder::emit_into(&mut b.functions, op::STORE, &[var, v4]);
                    }
                    0
                }
                IrOp::ExportDepth(v) => {
                    if let Some(var) = var_out_depth {
                        SpirvBuilder::emit_into(&mut b.functions, op::STORE, &[var, get(*v, &val_map)]);
                    }
                    0
                }
                IrOp::Phi { incoming } => {
                    let id = b.alloc_id();
                    let (spv_ty, default_val) = match inst.ty {
                        psvi_shc_ir::IrType::Bool => (ty_bool, const_false),
                        psvi_shc_ir::IrType::F32 => (ty_f32, c_f0),
                        _ => (ty_u32, c0),
                    };
                    let start_word = b.functions.len();
                    let mut operands = Vec::with_capacity(2 + incoming.len() * 2);
                    operands.push(spv_ty);
                    operands.push(id);
                    let mut incoming_vals = Vec::with_capacity(incoming.len());
                    for &(blk, val) in incoming {
                        operands.push(val_map.get(&val).copied().unwrap_or(default_val));
                        operands.push(block_labels[blk.0 as usize]);
                        incoming_vals.push((blk, val));
                    }
                    SpirvBuilder::emit_into(&mut b.functions, op::PHI, &operands);
                    pending_phi_patches.push((start_word, incoming_vals, default_val, cur_half));
                    id
                }
                IrOp::Discard => {
                    SpirvBuilder::emit_into(&mut b.functions, op::KILL, &[]);
                    0
                }
                IrOp::IMulHiU32(a, rhs) | IrOp::IMulHiI32(a, rhs) => {
                    // high word of the 64-bit product (reference EmitMulHigh,
                    // spirvEmitterAlu.cpp:40-55); was the constant 0
                    let opc = if matches!(inst.op, IrOp::IMulHiI32(..)) { op::S_MUL_EXTENDED } else { op::U_MUL_EXTENDED };
                    let pair = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, opc, &[ty_u32_pair, pair, get(*a, &val_map), get(*rhs, &val_map)]);
                    let id = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::COMPOSITE_EXTRACT, &[ty_u32, id, pair, 1]);
                    id
                }
                IrOp::BitFieldInsert { base, insert, offset, count } => {
                    let id = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::BIT_FIELD_INSERT, &[ty_u32, id, get(*base, &val_map), get(*insert, &val_map), get(*offset, &val_map), get(*count, &val_map)]);
                    id
                }
                // Pixel inputs are not lowered yet (the input info's interpolation layout is not
                // consumed): an explicit gap, so the module is never used, but its resources and
                // interface still measure. Not silent: the module carries the gap.
                IrOp::LoadInputAttr { location, component } => match var_in_attrs.get(location).copied().filter(|&v| v != 0) {
                    Some(var) if per_vertex_vars.contains(&var) => {
                        // SHCBIND: per-vertex input — vec4[3] array read per vertex
                        // (EmitPixelAttribute, spirvEmitterFlow.cpp:204-256). Flat parameters
                        // read the provoking vertex (first or last as parameter_mode says);
                        // smooth ones interpolate manually from the barycentric weights.
                        let chan = match u32::from(*component).min(3) {
                            0 => c0,
                            1 => c1,
                            2 => c2,
                            _ => c3,
                        };
                        let load_vertex = |b: &mut SpirvBuilder, vertex: u32| {
                            let ptr = b.alloc_id();
                            SpirvBuilder::emit_into(&mut b.functions, op::ACCESS_CHAIN, &[ty_ptr_in_f32, ptr, var, vertex, chan]);
                            let v = b.alloc_id();
                            SpirvBuilder::emit_into(&mut b.functions, op::LOAD, &[ty_f32, v, ptr]);
                            v
                        };
                        let p = ir.pixel.expect("per-vertex inputs need the input info");
                        if p.is_flat(*location) {
                            let vertex = if p.parameter_mode == 1 { c2 } else { c0 };
                            load_vertex(&mut b, vertex)
                        } else {
                            let bary = var_bary.expect("smooth per-vertex reads declare the barycentric input");
                            let mut sum = 0u32;
                            for (i, vc) in [c0, c1, c2].into_iter().enumerate() {
                                let wptr = b.alloc_id();
                                SpirvBuilder::emit_into(&mut b.functions, op::ACCESS_CHAIN, &[ty_ptr_in_f32, wptr, bary, vc]);
                                let w = b.alloc_id();
                                SpirvBuilder::emit_into(&mut b.functions, op::LOAD, &[ty_f32, w, wptr]);
                                let value = load_vertex(&mut b, vc);
                                let prod = b.alloc_id();
                                SpirvBuilder::emit_into(&mut b.functions, op::F_MUL, &[ty_f32, prod, value, w]);
                                sum = if i == 0 {
                                    prod
                                } else {
                                    let acc = b.alloc_id();
                                    SpirvBuilder::emit_into(&mut b.functions, op::F_ADD, &[ty_f32, acc, sum, prod]);
                                    acc
                                };
                            }
                            sum
                        }
                    }
                    Some(var) => {
                        // SHCBIND: the interpolated attribute (V_INTERP_P2 / MOV result)
                        let v4 = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::LOAD, &[ty_v4f32, v4, var]);
                        let id = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::COMPOSITE_EXTRACT, &[ty_f32, id, v4, u32::from(*component).min(3)]);
                        id
                    }
                    None => {
                        gaps.insert("pixel input attribute not lowered (reads 0)".into());
                        c_f0
                    }
                },
                // mesh stage (SHCMESH): draw parameters and per-invocation output slots
                IrOp::MeshDrawParameter(n) => {
                    let c_n = get_const_u32(&mut b, &mut u32_consts, *n);
                    mesh::draw_parameter(&mut b, var_push, ty_ptr_push_u32, ty_u32, c0, c_n)
                }
                IrOp::MeshExport { slot, values } => {
                    mesh::export(&mut b, &mut mesh_slots, *slot, ty_v4u32, values.map(|v| get(v, &val_map)));
                    0
                }
                // an IR op without a lowering must not silently become the constant 0 (bug 12)
                other => {
                    let name = format!("{other:?}");
                    let name = name.split(|c: char| !c.is_alphanumeric()).next().unwrap_or("?").to_string();
                    return Err(SafeReason::SpirvEmit(format!("IR op without a SPIR-V lowering: {name}")));
                }
            };

            if res_id != 0 {
                val_map.insert(inst.id, res_id);
            }
        }

        if cur_half != 0 {
            std::mem::swap(&mut val_map, &mut val_map_other);
        }
        // Emit pre-loop hoisted pure wave-uniform BDA page-table lookups at the end of this
        // dominating pre-loop block (fault recording stays inside the loop at each use site).
        if let (Some(pt), Some(keys)) = (pt_decls.as_mut(), pt_hoist_plan.get(&bi)) {
            let half_count = if halves { 2u8 } else { 1u8 };
            for h in 0..half_count {
                let map = if h == 0 { &val_map } else { &val_map_other };
                for &(lo, hi, off) in keys {
                    if let (Some(&lo_id), Some(&hi_id)) = (map.get(&lo), map.get(&hi)) {
                        let key = (h, lo, hi, off);
                        if pt_cache.get(&key).is_some_and(|c| pt_dom[bi][c.def_block]) {
                            continue;
                        }
                        let raw = pt.pack_guest_addr(&mut b, lo_id, hi_id, off);
                        let aligned = b.alloc_id();
                        SpirvBuilder::emit_into(
                            &mut b.functions,
                            op::BITWISE_AND,
                            &[ty_u64, aligned, raw, pt.c_align_mask],
                        );
                        let lookup = pt.emit_pure_lookup(&mut b, aligned, true, bi, &mut cur_label);
                        pt_cache.insert(key, lookup);
                    }
                }
            }
        }
        exit_labels[bi] = cur_label;
        // Structured merge hints & terminator
        if block.is_loop_header && !loop_merge_done {
            if let (Some(merge), Some(cont)) = (block.merge_bb, block.continue_bb) {
                SpirvBuilder::emit_into(
                    &mut b.functions,
                    op::LOOP_MERGE,
                    &[block_labels[merge.0 as usize], block_labels[cont.0 as usize], 0],
                );
            }
        }
        match block.terminator {
            IrTerminator::Return => {
                SpirvBuilder::emit_into(&mut b.functions, op::RETURN, &[]);
            }
            IrTerminator::Branch(target) => {
                SpirvBuilder::emit_into(&mut b.functions, op::BRANCH, &[block_labels[target.0 as usize]]);
            }
            IrTerminator::CondBranch {
                cond,
                true_bb,
                false_bb,
                merge_bb,
            } => {
                if !block.is_loop_header {
                    if let Some(merge) = merge_bb {
                        SpirvBuilder::emit_into(
                            &mut b.functions,
                            op::SELECTION_MERGE,
                            &[block_labels[merge.0 as usize], 0],
                        );
                    }
                }
                let cond_id = *val_map.get(&cond).unwrap_or(&const_true);
                SpirvBuilder::emit_into(
                    &mut b.functions,
                    op::BRANCH_CONDITIONAL,
                    &[
                        cond_id,
                        block_labels[true_bb.0 as usize],
                        block_labels[false_bb.0 as usize],
                    ],
                );
            }
        }
    }

    // Back-patch OpPhi incoming SSA value IDs (needed for loop-header back-edges).
    for (start_word, incoming_vals, default_val, half) in pending_phi_patches {
        let map = if half == 0 { &val_map } else { &val_map_other };
        for (i, (blk, val)) in incoming_vals.into_iter().enumerate() {
            b.functions[start_word + 3 + 2 * i] = map.get(&val).copied().unwrap_or(default_val);
            if let Some(&l) = exit_labels.get(blk.0 as usize) {
                b.functions[start_word + 4 + 2 * i] = l;
            }
        }
    }

    SpirvBuilder::emit_into(&mut b.functions, op::FUNCTION_END, &[]);
    for c in std::mem::take(&mut imgs.caps) {
        b.capability(c);
    }
    let spirv = legalize::legalize_types(&b.finish());

    Ok(EmittedModule {
        spirv,
        stage: ir.stage,
        shader_hash: ir.shader_hash,
        wave_size: ir.wave_size,
        layout_version: profile.layout,
        descriptor_counts,
        descriptor_mask,
        info_flags,
        push_data_start_dword: push_start.unwrap_or(u32::MAX),
        spirv_instruction_count: spv_insts,
        shader_data_dwords,
        memory_offset_dword,
        dispatch_thread_dword,
        ray_query_dword: if uses_ray_query { ray_query_dword } else { 0 },
        gaps: gaps.into_iter().collect(),
    })
}

/// SHCWAVE: (instruction index, half) in emission order. Without halves every instruction once.
/// With halves every instruction twice (lower half, then upper half), a PredBegin..PredEnd span as
/// a whole per half (its selection is per invocation and per half), and S_BARRIER, store
/// completion and cache invalidate only once (EmitBlock, spirvEmitterProgram.cpp:341-361).
fn halves_order(insts: &[psvi_shc_ir::IrInst], halves: bool) -> Vec<(usize, u8)> {
    if !halves {
        return (0..insts.len()).map(|i| (i, 0)).collect();
    }
    let mut out = Vec::with_capacity(insts.len() * 2);
    let mut i = 0;
    while i < insts.len() {
        if matches!(insts[i].op, IrOp::PredBegin(_)) {
            let end = (i + 1..insts.len()).find(|&j| matches!(insts[j].op, IrOp::PredEnd)).unwrap_or(insts.len() - 1);
            for h in 0..2u8 {
                out.extend((i..=end).map(|k| (k, h)));
            }
            i = end + 1;
            continue;
        }
        out.push((i, 0));
        if !matches!(insts[i].op, IrOp::Barrier { .. }) {
            out.push((i, 1));
        }
        i += 1;
    }
    out
}

/// SHCWAVE: the guest's local invocation index (see `halves_order`).
#[allow(clippy::too_many_arguments)]
fn guest_index(b: &mut SpirvBuilder, consts: &mut HashMap<u32, u32>, k: &ConstFn, var: Option<u32>, ty_u32: u32, c0: u32, halves: bool, half: u8) -> u32 {
    let Some(var) = var else { return c0 };
    let h = b.alloc_id();
    SpirvBuilder::emit_into(&mut b.functions, op::LOAD, &[ty_u32, h, var]);
    if !halves {
        return h;
    }
    let mask = k(b, consts, !31u32);
    let base = b.alloc_id();
    SpirvBuilder::emit_into(&mut b.functions, op::BITWISE_AND, &[ty_u32, base, h, mask]);
    let s = b.alloc_id();
    SpirvBuilder::emit_into(&mut b.functions, op::I_ADD, &[ty_u32, s, h, base]);
    if half == 0 {
        return s;
    }
    let c32 = k(b, consts, 32);
    let r = b.alloc_id();
    SpirvBuilder::emit_into(&mut b.functions, op::I_ADD, &[ty_u32, r, s, c32]);
    r
}

/// SHCWAVE: local id component `axis` of guest index `g`: (g / prod(size[..axis])) % size[axis].
fn local_axis(b: &mut SpirvBuilder, consts: &mut HashMap<u32, u32>, k: &ConstFn, size: [u32; 3], g: u32, axis: u8, ty_u32: u32) -> u32 {
    let ax = usize::from(axis).min(2);
    let div: u32 = size[..ax].iter().map(|s| (*s).max(1)).product();
    let c_div = k(b, consts, div);
    let c_size = k(b, consts, size[ax].max(1));
    let q = b.alloc_id();
    SpirvBuilder::emit_into(&mut b.functions, op::U_DIV, &[ty_u32, q, g, c_div]);
    let r = b.alloc_id();
    SpirvBuilder::emit_into(&mut b.functions, op::U_MOD, &[ty_u32, r, q, c_size]);
    r
}

/// SHCWAVE: with halves, a subgroup barrier with LDS acquire/release before each LDS access of
/// the lower half orders the previous instruction's accesses of both halves (EmitLdsLaneSync,
/// spirvEmitterMemory.cpp:815-832).
fn lds_lane_sync(b: &mut SpirvBuilder, consts: &mut HashMap<u32, u32>, k: &ConstFn, halves: bool, half: u8, c3: u32, c2: u32) {
    if halves && half == 0 {
        let sem = k(b, consts, 0x108);
        SpirvBuilder::emit_into(&mut b.functions, op::CONTROL_BARRIER, &[c3, c2, sem]);
    }
}

/// SHC7: the value DS_MIN_F32 / DS_MAX_F32 stores over `old` (EmitDsFloatAtomicReplacement,
/// spirvEmitterMemoryHelpers.cpp:890-927; FloatOrderKey :854-862): denorms order as zeros of their
/// sign (positive ones above +0), NaNs keep the other operand, signaling NaNs are quieted.
#[allow(clippy::too_many_arguments)]
fn ds_float_replacement(b: &mut SpirvBuilder, consts: &mut HashMap<u32, u32>, k: &ConstFn, ty_u32: u32, ty_bool: u32, old: u32, src: u32, max: bool) -> u32 {
    let bin = |b: &mut SpirvBuilder, o: u16, ty: u32, x: u32, y: u32| {
        let id = b.alloc_id();
        SpirvBuilder::emit_into(&mut b.functions, o, &[ty, id, x, y]);
        id
    };
    let sel = |b: &mut SpirvBuilder, c: u32, t: u32, f: u32| {
        let id = b.alloc_id();
        SpirvBuilder::emit_into(&mut b.functions, op::SELECT, &[ty_u32, id, c, t, f]);
        id
    };
    let c_abs = k(b, consts, 0x7fff_ffff);
    let c_inf = k(b, consts, 0x7f80_0000);
    let c_quiet = k(b, consts, 0x0040_0000);
    let c_small = k(b, consts, 0x0080_0000);
    let c_sign = k(b, consts, 0x8000_0000);
    let c0 = k(b, consts, 0);
    let c1 = k(b, consts, 1);
    let classify = |b: &mut SpirvBuilder, bits: u32| {
        let abs = bin(b, op::BITWISE_AND, ty_u32, bits, c_abs);
        let nan = bin(b, op::U_GREATER_THAN, ty_bool, abs, c_inf);
        let q = bin(b, op::BITWISE_AND, ty_u32, bits, c_quiet);
        let qz = bin(b, op::I_EQUAL, ty_bool, q, c0);
        let snan = bin(b, op::LOGICAL_AND, ty_bool, nan, qz);
        let small = bin(b, op::U_LESS_THAN, ty_bool, abs, c_small);
        let sign = bin(b, op::BITWISE_AND, ty_u32, bits, c_sign);
        let pos = bin(b, op::I_EQUAL, ty_bool, sign, c0);
        let nz = bin(b, op::I_NOT_EQUAL, ty_bool, abs, c0);
        let posden = bin(b, op::LOGICAL_AND, ty_bool, pos, nz);
        let small_bits = sel(b, posden, c1, sign);
        let key_bits = sel(b, small, small_bits, bits);
        // FloatOrderKey: negative -> !bits, else bits ^ sign
        let ks = bin(b, op::BITWISE_AND, ty_u32, key_bits, c_sign);
        let neg = bin(b, op::I_NOT_EQUAL, ty_bool, ks, c0);
        let nk = b.alloc_id();
        SpirvBuilder::emit_into(&mut b.functions, op::NOT, &[ty_u32, nk, key_bits]);
        let pk = bin(b, op::BITWISE_XOR, ty_u32, key_bits, c_sign);
        let key = sel(b, neg, nk, pk);
        (nan, snan, key)
    };
    let (l_nan, l_snan, l_key) = classify(b, old);
    let (r_nan, r_snan, r_key) = classify(b, src);
    let choose = bin(b, if max { op::U_GREATER_THAN } else { op::U_LESS_THAN_EQUAL }, ty_bool, r_key, l_key);
    let mut r = sel(b, choose, src, old);
    r = sel(b, l_nan, src, r);
    r = sel(b, r_nan, old, r);
    let sq = bin(b, op::BITWISE_OR, ty_u32, src, c_quiet);
    r = sel(b, r_snan, sq, r);
    let oq = bin(b, op::BITWISE_OR, ty_u32, old, c_quiet);
    sel(b, l_snan, oq, r)
}

/// The value DS_INC_U32 / DS_DEC_U32 stores over `old` with the wrap limit `limit` (the data
/// operand): inc is `old >= limit ? 0 : old + 1`, dec is `old == 0 || old > limit ? limit :
/// old - 1` (AtomicIncrement/AtomicDecrement, spirvEmitterMemory.cpp:884-899). The native
/// OpAtomicIIncrement/IDecrement wrap at the integer type's range instead, so they cannot lower
/// these instructions.
#[allow(clippy::too_many_arguments)]
fn ds_inc_dec_replacement(b: &mut SpirvBuilder, consts: &mut HashMap<u32, u32>, k: &ConstFn, ty_u32: u32, ty_bool: u32, old: u32, limit: u32, inc: bool) -> u32 {
    let bin = |b: &mut SpirvBuilder, o: u16, ty: u32, x: u32, y: u32| {
        let id = b.alloc_id();
        SpirvBuilder::emit_into(&mut b.functions, o, &[ty, id, x, y]);
        id
    };
    let sel = |b: &mut SpirvBuilder, c: u32, t: u32, f: u32| {
        let id = b.alloc_id();
        SpirvBuilder::emit_into(&mut b.functions, op::SELECT, &[ty_u32, id, c, t, f]);
        id
    };
    let c0 = k(b, consts, 0);
    let c1 = k(b, consts, 1);
    let (wrap, next, wrapped) = if inc {
        (bin(b, op::U_GREATER_THAN_EQUAL, ty_bool, old, limit), bin(b, op::I_ADD, ty_u32, old, c1), c0)
    } else {
        let zero = bin(b, op::I_EQUAL, ty_bool, old, c0);
        let above = bin(b, op::U_GREATER_THAN, ty_bool, old, limit);
        (bin(b, op::LOGICAL_OR, ty_bool, zero, above), bin(b, op::I_SUB, ty_u32, old, c1), limit)
    };
    sel(b, wrap, wrapped, next)
}

/// The value a float image atomic min/max stores over `old`
/// (EmitFloatAtomicReplacement, spirvEmitterMemoryHelpers.cpp:866-887, with FloatOrderKey
/// :854-862 and EmitClassifyF32Bits spirvEmitterAluHelpers.cpp:19-24): operands are ordered
/// by a sign-magnitude key, NaN never replaces, and +0/-0 are unordered (keep the old).
#[allow(clippy::too_many_arguments)]
fn float_atomic_replacement(
    b: &mut SpirvBuilder,
    u32_consts: &mut HashMap<u32, u32>,
    k: &ConstFn,
    ty_u32: u32,
    ty_bool: u32,
    old: u32,
    src: u32,
    max: bool,
) -> u32 {
    let c_sign = k(b, u32_consts, 0x8000_0000);
    let c_exp = k(b, u32_consts, 0x7f80_0000);
    let c_abs_mask = k(b, u32_consts, 0x7fff_ffff);
    let c_zero = k(b, u32_consts, 0);
    let bin = |b: &mut SpirvBuilder, opc: u16, ty: u32, a: u32, c: u32| {
        let id = b.alloc_id();
        SpirvBuilder::emit_into(&mut b.functions, opc, &[ty, id, a, c]);
        id
    };
    let sel = |b: &mut SpirvBuilder, c: u32, a: u32, d: u32| {
        let id = b.alloc_id();
        SpirvBuilder::emit_into(&mut b.functions, op::SELECT, &[ty_u32, id, c, a, d]);
        id
    };
    // EmitClassifyF32Bits: nan = |x| >u 0x7f800000, zero = |x| == 0
    let classify = |b: &mut SpirvBuilder, bits: u32| {
        let abs = bin(b, op::BITWISE_AND, ty_u32, bits, c_abs_mask);
        let is_nan = bin(b, op::U_GREATER_THAN, ty_bool, abs, c_exp);
        let is_zero = bin(b, op::I_EQUAL, ty_bool, abs, c_zero);
        // FloatOrderKey: sign ? ~bits : bits ^ sign
        let neg = bin(b, op::BITWISE_AND, ty_u32, bits, c_sign);
        let is_neg = bin(b, op::I_NOT_EQUAL, ty_bool, neg, c_zero);
        let inv_id = b.alloc_id();
        SpirvBuilder::emit_into(&mut b.functions, op::NOT, &[ty_u32, inv_id, bits]);
        let pos = bin(b, op::BITWISE_XOR, ty_u32, bits, c_sign);
        (is_nan, is_zero, sel(b, is_neg, inv_id, pos))
    };
    let (s_nan, s_zero, s_key) = classify(b, src);
    let (o_nan, o_zero, o_key) = classify(b, old);
    let nan_or = bin(b, op::LOGICAL_OR, ty_bool, s_nan, o_nan);
    let both_zero = bin(b, op::LOGICAL_AND, ty_bool, s_zero, o_zero);
    let unordered = bin(b, op::LOGICAL_OR, ty_bool, nan_or, both_zero);
    let unordered_not = {
        let id = b.alloc_id();
        SpirvBuilder::emit_into(&mut b.functions, op::LOGICAL_NOT, &[ty_bool, id, unordered]);
        id
    };
    let cmp_op = if max { op::U_GREATER_THAN } else { op::U_LESS_THAN };
    let compare = bin(b, cmp_op, ty_bool, s_key, o_key);
    let take = bin(b, op::LOGICAL_AND, ty_bool, unordered_not, compare);
    sel(b, take, src, old)
}

/// Float atomic min/max on a u32 pointer as an OpAtomicCompareExchange loop with the
/// reference's float ordering (EmitAtomicUpdate spirvEmitterMemoryHelpers.cpp, AtomicUpdate
/// spirvEmitterInternal.h:736-776, EmitFloatAtomicReplacement :866-887). Ends in a new block
/// (the loop merge) and returns (old value, that block's label).
#[allow(clippy::too_many_arguments)]
fn float_atomic_cas_loop(
    b: &mut SpirvBuilder,
    u32_consts: &mut HashMap<u32, u32>,
    k: &ConstFn,
    ty_u32: u32,
    ty_bool: u32,
    ptr: u32,
    value: u32,
    max: bool,
    c1: u32,
    c0: u32,
) -> (u32, u32) {
    let pre = b.alloc_id();
    let header = b.alloc_id();
    let cont = b.alloc_id();
    let merge = b.alloc_id();
    SpirvBuilder::emit_into(&mut b.functions, op::BRANCH, &[pre]);
    SpirvBuilder::emit_into(&mut b.functions, op::LABEL, &[pre]);
    let init = b.alloc_id();
    SpirvBuilder::emit_into(&mut b.functions, op::ATOMIC_LOAD, &[ty_u32, init, ptr, c1, c0]);
    SpirvBuilder::emit_into(&mut b.functions, op::BRANCH, &[header]);
    SpirvBuilder::emit_into(&mut b.functions, op::LABEL, &[header]);
    let (observed, exchanged) = (b.alloc_id(), b.alloc_id());
    SpirvBuilder::emit_into(&mut b.functions, op::PHI, &[ty_u32, observed, init, pre, exchanged, cont]);
    let new = float_atomic_replacement(b, u32_consts, k, ty_u32, ty_bool, observed, value, max);
    SpirvBuilder::emit_into(&mut b.functions, op::ATOMIC_COMPARE_EXCHANGE, &[ty_u32, exchanged, ptr, c1, c0, c0, new, observed]);
    let done = b.alloc_id();
    SpirvBuilder::emit_into(&mut b.functions, op::I_EQUAL, &[ty_bool, done, exchanged, observed]);
    SpirvBuilder::emit_into(&mut b.functions, op::LOOP_MERGE, &[merge, cont, 0]);
    SpirvBuilder::emit_into(&mut b.functions, op::BRANCH_CONDITIONAL, &[done, merge, cont]);
    SpirvBuilder::emit_into(&mut b.functions, op::LABEL, &[cont]);
    SpirvBuilder::emit_into(&mut b.functions, op::BRANCH, &[header]);
    SpirvBuilder::emit_into(&mut b.functions, op::LABEL, &[merge]);
    (observed, merge)
}

/// Interns a u32 constant (the emitter's constant cache).
type ConstFn<'a> = dyn Fn(&mut SpirvBuilder, &mut HashMap<u32, u32>, u32) -> u32 + 'a;

/// The decoded layout of a buffer format (reference Format::GetFormatInfo / GetFormatComponentType,
/// BufferFormat.h:8-240), for the types the emitter converts.
/// UnormRounding (spirvEmitterInternal.h:510): RoundEven is the buffer-store default;
/// render-target exports pick HalfUp or Truncate per `target_round_mode`.
#[derive(Clone, Copy, PartialEq, Eq)]
enum UnormRounding {
    RoundEven,
    HalfUp,
    Truncate,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct FmtInfo {
    /// 0 uint, 1 sint, 2 unorm, 3 snorm, 4 uscaled, 5 sscaled, 6 float
    pub(crate) kind: u8,
    pub(crate) count: u32,
    byte_size: u32,
    pub(crate) bits: [u32; 4],
    bit_offset: [u32; 4],
    pub(crate) packed: bool,
}

impl FmtInfo {
    fn integer(&self) -> bool {
        self.kind <= 1
    }
    fn signed(&self) -> bool {
        matches!(self.kind, 1 | 3 | 5)
    }
    fn raw32(&self) -> bool {
        self.kind <= 1 || self.kind == 6
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FmtSource {
    Memory(u32),
    Zero,
    One,
}

/// Prospero::BufferFormat (gpu_defs.h:300-390, also the `(nfmt << 4) | dfmt` typed-format
/// encoding of DecodeTBufferFormat, BufferFormat.h:51-54) -> layout; `None` for unknown ones.
pub(crate) fn format_info(f: u32) -> Option<FmtInfo> {
    // (base value of the 6-format group: unorm snorm uscaled sscaled uint sint [float])
    let six = |base: u32| (f >= base && f < base + 6).then(|| [2u8, 3, 4, 5, 0, 1][(f - base) as usize]);
    let mk = |kind, count, byte_size, bits: [u32; 4], off: [u32; 4], packed| Some(FmtInfo { kind, count, byte_size, bits, bit_offset: off, packed });
    match f {
        1..=6 => mk(six(1)?, 1, 1, [8, 0, 0, 0], [0; 4], false),
        7..=12 => mk(six(7)?, 1, 2, [16, 0, 0, 0], [0; 4], false),
        13 => mk(6, 1, 2, [16, 0, 0, 0], [0; 4], false), // k16Float
        14..=19 => mk(six(14)?, 2, 2, [8, 8, 0, 0], [0, 8, 0, 0], false),
        20..=22 => mk([0u8, 1, 6][(f - 20) as usize], 1, 4, [32, 0, 0, 0], [0; 4], false),
        23..=28 => mk(six(23)?, 2, 4, [16, 16, 0, 0], [0, 16, 0, 0], false),
        29 => mk(6, 2, 4, [16, 16, 0, 0], [0, 16, 0, 0], false), // k16_16Float
        30..=35 => mk(six(30)?, 3, 4, [11, 11, 10, 0], [0, 11, 22, 0], true),
        36 => mk(6, 3, 4, [11, 11, 10, 0], [0, 11, 22, 0], true),  // k11_11_10Float
        37..=42 => mk(six(37)?, 3, 4, [10, 11, 11, 0], [0, 10, 21, 0], true),
        43 => mk(6, 3, 4, [10, 11, 11, 0], [0, 10, 21, 0], true),  // k10_11_11Float
        44..=49 => mk(six(44)?, 4, 4, [2, 10, 10, 10], [0, 2, 12, 22], true),
        50..=55 => mk(six(50)?, 4, 4, [10, 10, 10, 2], [0, 10, 20, 30], true),
        56..=61 => mk(six(56)?, 4, 4, [8, 8, 8, 8], [0, 8, 16, 24], false),
        62..=64 => mk([0u8, 1, 6][(f - 62) as usize], 2, 8, [32, 32, 0, 0], [0, 32, 0, 0], false),
        65..=70 => mk(six(65)?, 4, 8, [16, 16, 16, 16], [0, 16, 32, 48], false),
        71 => mk(6, 4, 8, [16, 16, 16, 16], [0, 16, 32, 48], false), // k16_16_16_16Float
        72..=74 => mk([0u8, 1, 6][(f - 72) as usize], 3, 12, [32, 32, 32, 0], [0, 32, 64, 0], false),
        75..=77 => mk([0u8, 1, 6][(f - 75) as usize], 4, 16, [32, 32, 32, 32], [0, 32, 64, 96], false),
        _ => None,
    }
}

/// EmitF16BitsToF32 (spirvEmitterAluHelpers.cpp:193-199): GLSL UnpackHalf2x16, lane 0.
#[allow(clippy::too_many_arguments)]
fn f16_bits_to_f32(
    b: &mut SpirvBuilder,
    bits: u32,
    ty_v2f32: u32,
    ty_f32: u32,
    ty_u32: u32,
    glsl_ext: u32,
) -> u32 {
    let v2 = b.alloc_id();
    SpirvBuilder::emit_into(&mut b.functions, op::EXT_INST, &[ty_v2f32, v2, glsl_ext, glsl::UNPACK_HALF_2X16, bits]);
    let f = b.alloc_id();
    SpirvBuilder::emit_into(&mut b.functions, op::COMPOSITE_EXTRACT, &[ty_f32, f, v2, 0]);
    let id = b.alloc_id();
    SpirvBuilder::emit_into(&mut b.functions, op::BITCAST, &[ty_u32, id, f]);
    id
}

/// EmitUFloatToF32Bits (spirvEmitterMemoryHelpers.cpp:569-596): an unsigned 11/10-bit float is
/// an f16-biased mini-float — 5 exponent bits plus 6/5 mantissa bits, subnormal and infinity
/// handling included.
#[allow(clippy::too_many_arguments)]
fn ufloat_to_f32_bits(
    b: &mut SpirvBuilder,
    consts: &mut HashMap<u32, u32>,
    raw: u32,
    bits: u32,
    ty_u32: u32,
    ty_f32: u32,
    ty_bool: u32,
    get_const_u32: &ConstFn<'_>,
) -> u32 {
    let un = |b: &mut SpirvBuilder, opc: u16, ty: u32, x: u32| {
        let id = b.alloc_id();
        SpirvBuilder::emit_into(&mut b.functions, opc, &[ty, id, x]);
        id
    };
    let bin = |b: &mut SpirvBuilder, opc: u16, ty: u32, x: u32, y: u32| {
        let id = b.alloc_id();
        SpirvBuilder::emit_into(&mut b.functions, opc, &[ty, id, x, y]);
        id
    };
    let mantissa_bits = if bits == 11 { 6u32 } else { 5u32 };
    let k_mask = get_const_u32(b, consts, (1 << mantissa_bits) - 1);
    let k_mb = get_const_u32(b, consts, mantissa_bits);
    let k_1f = get_const_u32(b, consts, 0x1f);
    let k_112 = get_const_u32(b, consts, 127 - 15);
    let k_23 = get_const_u32(b, consts, 23);
    let k_mant_sh = get_const_u32(b, consts, 23 - mantissa_bits);
    let k_inf = get_const_u32(b, consts, 0x7f80_0000);
    let k_scale = get_const_u32(b, consts, f32::powi(2.0, 1 - 15 - mantissa_bits as i32).to_bits());
    let k0 = get_const_u32(b, consts, 0);
    let k31 = get_const_u32(b, consts, 31);
    let mantissa = bin(b, op::BITWISE_AND, ty_u32, raw, k_mask);
    let shifted = bin(b, op::SHIFT_RIGHT_LOGICAL, ty_u32, raw, k_mb);
    let exponent = bin(b, op::BITWISE_AND, ty_u32, shifted, k_1f);
    let exponent_32 = bin(b, op::I_ADD, ty_u32, exponent, k_112);
    let exponent_bits = bin(b, op::SHIFT_LEFT_LOGICAL, ty_u32, exponent_32, k_23);
    let mantissa_bits_32 = bin(b, op::SHIFT_LEFT_LOGICAL, ty_u32, mantissa, k_mant_sh);
    let normal_bits = bin(b, op::BITWISE_OR, ty_u32, exponent_bits, mantissa_bits_32);
    let normal = un(b, op::BITCAST, ty_f32, normal_bits);
    let special_bits = bin(b, op::BITWISE_OR, ty_u32, k_inf, mantissa_bits_32);
    let special = un(b, op::BITCAST, ty_f32, special_bits);
    let mantissa_f32 = un(b, op::CONVERT_U_TO_F, ty_f32, mantissa);
    // ldexp(1.0, 1 - 15 - mantissa_bits)
    let scale_f = un(b, op::BITCAST, ty_f32, k_scale);
    let subnormal = bin(b, op::F_MUL, ty_f32, mantissa_f32, scale_f);
    let zero_exp = bin(b, op::I_EQUAL, ty_bool, exponent, k0);
    let finite = b.alloc_id();
    SpirvBuilder::emit_into(&mut b.functions, op::SELECT, &[ty_f32, finite, zero_exp, subnormal, normal]);
    let special_exp = bin(b, op::I_EQUAL, ty_bool, exponent, k31);
    let result = b.alloc_id();
    SpirvBuilder::emit_into(&mut b.functions, op::SELECT, &[ty_f32, result, special_exp, special, finite]);
    un(b, op::BITCAST, ty_u32, result)
}

/// SamplePackedUnormLz (spirvEmitterImage.cpp:538-607): bilinear filtering of a k11_11_10UNorm
/// conversion image by hand - one gather of the packed texels, fractional weights from the
/// unnormalized coordinate, a dot product per component scaled by the format maximum and the
/// shader swizzle with float constants. Level-zero only: the guest instruction is sample_lz.
#[allow(clippy::too_many_arguments)]
fn sample_packed_unorm_lz(
    b: &mut SpirvBuilder,
    imgs: &mut images::ImageDecls,
    u32c: &mut HashMap<u32, u32>,
    info: &FmtInfo,
    swizzle: u32,
    combined: u32,
    img_val: u32,
    coord: u32,
    ty_f32: u32,
    ty_u32: u32,
    ty_v4f32: u32,
    ty_v4u32: u32,
    glsl_ext: u32,
    get_const_u32: &ConstFn<'_>,
) -> u32 {
    b.capability(cap::IMAGE_QUERY);
    let c0 = get_const_u32(b, u32c, 0);
    // one gather of component 0: the packed dwords of the four surrounding texels
    let gathered = b.alloc_id();
    SpirvBuilder::emit_into(&mut b.functions, op::IMAGE_GATHER, &[ty_v4u32, gathered, combined, coord, c0]);
    // fractions = fract(coord * size - 0.5) per axis (2D)
    let ty_v2u32 = imgs.types.get(b, op::TYPE_VECTOR, &[ty_u32, 2]);
    let ty_v2f32 = imgs.types.get(b, op::TYPE_VECTOR, &[ty_f32, 2]);
    let size = b.alloc_id();
    SpirvBuilder::emit_into(&mut b.functions, op::IMAGE_QUERY_SIZE_LOD, &[ty_v2u32, size, img_val, c0]);
    let size_f = b.alloc_id();
    SpirvBuilder::emit_into(&mut b.functions, op::CONVERT_U_TO_F, &[ty_v2f32, size_f, size]);
    let half = get_const_u32(b, u32c, 0.5f32.to_bits());
    let half_f = b.alloc_id();
    SpirvBuilder::emit_into(&mut b.functions, op::BITCAST, &[ty_f32, half_f, half]);
    let halves = b.alloc_id();
    SpirvBuilder::emit_into(&mut b.types_globals, op::CONSTANT_COMPOSITE, &[ty_v2f32, halves, half_f, half_f]);
    let scaled = b.alloc_id();
    SpirvBuilder::emit_into(&mut b.functions, op::F_MUL, &[ty_v2f32, scaled, coord, size_f]);
    let sub = b.alloc_id();
    SpirvBuilder::emit_into(&mut b.functions, op::F_SUB, &[ty_v2f32, sub, scaled, halves]);
    let fractions = b.alloc_id();
    SpirvBuilder::emit_into(&mut b.functions, op::EXT_INST, &[ty_v2f32, fractions, glsl_ext, glsl::FRACT, sub]);
    let one_u = get_const_u32(b, u32c, 1.0f32.to_bits());
    let one_f = b.alloc_id();
    SpirvBuilder::emit_into(&mut b.functions, op::BITCAST, &[ty_f32, one_f, one_u]);
    let mut fraction = [0u32; 2];
    let mut complement = [0u32; 2];
    for axis in 0..2u32 {
        let f = b.alloc_id();
        SpirvBuilder::emit_into(&mut b.functions, op::COMPOSITE_EXTRACT, &[ty_f32, f, fractions, axis]);
        fraction[axis as usize] = f;
        let c = b.alloc_id();
        SpirvBuilder::emit_into(&mut b.functions, op::F_SUB, &[ty_f32, c, one_f, f]);
        complement[axis as usize] = c;
    }
    // gather order is (x0, y1), (x1, y1), (x1, y0), (x0, y0)
    let fmul = |b: &mut SpirvBuilder, x: u32, y: u32| {
        let id = b.alloc_id();
        SpirvBuilder::emit_into(&mut b.functions, op::F_MUL, &[ty_f32, id, x, y]);
        id
    };
    let w0 = fmul(b, complement[0], fraction[1]);
    let w1 = fmul(b, fraction[0], fraction[1]);
    let w2 = fmul(b, fraction[0], complement[1]);
    let w3 = fmul(b, complement[0], complement[1]);
    let weights = b.alloc_id();
    SpirvBuilder::emit_into(&mut b.functions, op::COMPOSITE_CONSTRUCT, &[ty_v4f32, weights, w0, w1, w2, w3]);
    let sw = if swizzle == 0 { 0xfac } else { swizzle };
    let zero_u = get_const_u32(b, u32c, 0);
    let zero_f = b.alloc_id();
    SpirvBuilder::emit_into(&mut b.functions, op::BITCAST, &[ty_f32, zero_f, zero_u]);
    let mut decoded: [Option<u32>; 4] = [None; 4];
    let mut selected = [zero_f; 4];
    for component in 0..4u32 {
        let selector = (sw >> (component * 3)) & 7;
        if selector == 1 {
            selected[component as usize] = one_f;
        } else if selector >= 4 {
            let physical = ((selector - 4) % info.count) as usize;
            let value = match decoded[physical] {
                Some(v) => v,
                None => {
                    let off = get_const_u32(b, u32c, info.bit_offset[physical]);
                    let width = get_const_u32(b, u32c, info.bits[physical]);
                    let extracted = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::BIT_FIELD_U_EXTRACT, &[ty_v4u32, extracted, gathered, off, width]);
                    let texels = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::CONVERT_U_TO_F, &[ty_v4f32, texels, extracted]);
                    let dot = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::DOT, &[ty_f32, dot, texels, weights]);
                    let invmax = get_const_u32(b, u32c, (1.0f32 / ((1u32 << info.bits[physical]) - 1) as f32).to_bits());
                    let invmax_f = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::BITCAST, &[ty_f32, invmax_f, invmax]);
                    let scaled = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::F_MUL, &[ty_f32, scaled, dot, invmax_f]);
                    decoded[physical] = Some(scaled);
                    scaled
                }
            };
            selected[component as usize] = value;
        }
    }
    let id = b.alloc_id();
    SpirvBuilder::emit_into(&mut b.functions, op::COMPOSITE_CONSTRUCT, &[ty_v4f32, id, selected[0], selected[1], selected[2], selected[3]]);
    id
}

/// The bitfield path of UnpackImageTexel (spirvEmitterImage.cpp:444-506) for a fetched texel of
/// a packed conversion format: components extracted from the packed dword, normalized, replicated
/// modulo the component count and swizzle-selected with integer constants. Sampled texels of
/// packed conversions need the reference's manual filtering and are not lowered.
#[allow(clippy::too_many_arguments)]
fn convert_packed_texel(
    b: &mut SpirvBuilder,
    consts: &mut HashMap<u32, u32>,
    info: &FmtInfo,
    swizzle: u32,
    texel: u32,
    ty_u32: u32,
    ty_i32: u32,
    ty_f32: u32,
    ty_v2f32: u32,
    ty_v4f32: u32,
    ty_v4u32: u32,
    ty_bool: u32,
    glsl_ext: u32,
    get_const_u32: &ConstFn<'_>,
) -> u32 {
    let packed = b.alloc_id();
    SpirvBuilder::emit_into(&mut b.functions, op::COMPOSITE_EXTRACT, &[ty_u32, packed, texel, 0]);
    let mut comps = [0u32; 4];
    for c in 0..info.count as usize {
        let off = get_const_u32(b, consts, info.bit_offset[c]);
        let width = get_const_u32(b, consts, info.bits[c]);
        let raw = b.alloc_id();
        SpirvBuilder::emit_into(&mut b.functions, op::BIT_FIELD_U_EXTRACT, &[ty_u32, raw, packed, off, width]);
        comps[c] = normalize_format_component(b, consts, info, info.bits[c], raw, ty_u32, ty_i32, ty_f32, ty_v2f32, ty_bool, glsl_ext, get_const_u32);
    }
    for c in info.count as usize..4 {
        comps[c] = comps[c % info.count as usize];
    }
    let zero = get_const_u32(b, consts, 0);
    let one = get_const_u32(b, consts, if info.kind == 0 { 1 } else { 1.0f32.to_bits() });
    let sw = if swizzle == 0 { 0xfac } else { swizzle };
    let mut selected = [zero; 4];
    for (c, slot) in selected.iter_mut().enumerate() {
        let selector = (sw >> (c as u32 * 3)) & 7;
        *slot = if selector == 1 { one } else if selector >= 4 { comps[(selector - 4) as usize] } else { zero };
    }
    let v = b.alloc_id();
    SpirvBuilder::emit_into(&mut b.functions, op::COMPOSITE_CONSTRUCT, &[ty_v4u32, v, selected[0], selected[1], selected[2], selected[3]]);
    let id = b.alloc_id();
    SpirvBuilder::emit_into(&mut b.functions, op::BITCAST, &[ty_v4f32, id, v]);
    id
}

/// A raw format component as its guest dword (NormalizeFormatComponent,
/// spirvEmitterMemoryHelpers.cpp:599-646).
#[allow(clippy::too_many_arguments)]
fn normalize_format_component(
    b: &mut SpirvBuilder,
    consts: &mut HashMap<u32, u32>,
    info: &FmtInfo,
    bits: u32,
    raw: u32,
    ty_u32: u32,
    ty_i32: u32,
    ty_f32: u32,
    ty_v2f32: u32,
    ty_bool: u32,
    glsl_ext: u32,
    get_const_u32: &ConstFn<'_>,
) -> u32 {
    let un = |b: &mut SpirvBuilder, opc: u16, ty: u32, x: u32| {
        let id = b.alloc_id();
        SpirvBuilder::emit_into(&mut b.functions, opc, &[ty, id, x]);
        id
    };
    let f32c = |b: &mut SpirvBuilder, consts: &mut HashMap<u32, u32>, v: f32| {
        let u = get_const_u32(b, consts, v.to_bits());
        un(b, op::BITCAST, ty_f32, u)
    };
    match info.kind {
        2..=5 => {
            let signed = matches!(info.kind, 3 | 5);
            let fv = if signed {
                let s = un(b, op::BITCAST, ty_i32, raw);
                un(b, op::CONVERT_S_TO_F, ty_f32, s)
            } else {
                un(b, op::CONVERT_U_TO_F, ty_f32, raw)
            };
            let fv = match info.kind {
                2..=3 => {
                    let max = if signed { (1u32 << (bits - 1)) - 1 } else { (1u32 << bits) - 1 };
                    let m = f32c(b, consts, max as f32);
                    let q = b.alloc_id();
                    SpirvBuilder::emit_into(&mut b.functions, op::F_DIV, &[ty_f32, q, fv, m]);
                    if signed {
                        let lo = f32c(b, consts, -1.0);
                        let c = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::EXT_INST, &[ty_f32, c, glsl_ext, glsl::F_MAX, q, lo]);
                        c
                    } else {
                        q
                    }
                }
                _ => fv,
            };
            un(b, op::BITCAST, ty_u32, fv)
        }
        6 => {
            // Float (spirvEmitterMemoryHelpers.cpp:644-652): 32 bits pass through, 16 bits are
            // an f16, narrower packed components are the unsigned mini-floats
            if bits == 32 {
                raw
            } else if bits == 16 {
                f16_bits_to_f32(b, raw, ty_v2f32, ty_f32, ty_u32, glsl_ext)
            } else {
                ufloat_to_f32_bits(b, consts, raw, bits, ty_u32, ty_f32, ty_bool, get_const_u32)
            }
        }
        _ => raw,
    }
}

/// EmitF32BitsToF16RtzBits (spirvEmitterAlu.cpp:83-124): compact integer f32->f16 with
/// round-toward-zero, half subnormals, finite-overflow saturation and quiet NaN.
#[allow(clippy::too_many_arguments)]
fn f32_bits_to_f16_rtz(
    b: &mut SpirvBuilder,
    consts: &mut HashMap<u32, u32>,
    data: u32,
    ty_u32: u32,
    ty_bool: u32,
    glsl_ext: u32,
    get_const_u32: &ConstFn<'_>,
) -> u32 {
    let c = |b: &mut SpirvBuilder, consts: &mut HashMap<u32, u32>, v: u32| get_const_u32(b, consts, v);
    let bin = |b: &mut SpirvBuilder, opc: u16, ty: u32, x: u32, y: u32| {
        let id = b.alloc_id();
        SpirvBuilder::emit_into(&mut b.functions, opc, &[ty, id, x, y]);
        id
    };
    let ext = |b: &mut SpirvBuilder, num: u32, ty: u32, xs: &[u32]| {
        let id = b.alloc_id();
        let mut args = vec![ty, id, glsl_ext, num];
        args.extend_from_slice(xs);
        SpirvBuilder::emit_into(&mut b.functions, op::EXT_INST, &args);
        id
    };
    let sel = |b: &mut SpirvBuilder, cond: u32, a: u32, z: u32| {
        let id = b.alloc_id();
        SpirvBuilder::emit_into(&mut b.functions, op::SELECT, &[ty_u32, id, cond, a, z]);
        id
    };
    let cmp = |b: &mut SpirvBuilder, opc: u16, x: u32, y: u32| {
        let id = b.alloc_id();
        SpirvBuilder::emit_into(&mut b.functions, opc, &[ty_bool, id, x, y]);
        id
    };
    let k_abs_mask = c(b, consts, 0x7fff_ffff);
    let k_16 = c(b, consts, 16);
    let k_sign = c(b, consts, 0x8000);
    let k_23 = c(b, consts, 23);
    let k_mant_mask = c(b, consts, 0x007f_ffff);
    let k_126 = c(b, consts, 126);
    let k_31 = c(b, consts, 31);
    let k_hidden = c(b, consts, 0x0080_0000);
    let k_13 = c(b, consts, 13);
    let k_1c000 = c(b, consts, 0x1c000);
    let k_7bff = c(b, consts, 0x7bff);
    let k_small = c(b, consts, 0x3880_0000);
    let k_low10 = c(b, consts, 0x03ff);
    let k_7e00 = c(b, consts, 0x7e00);
    let k_inf16 = c(b, consts, 0x7c00);
    let k_big32 = c(b, consts, 0x7f80_0000);
    let k_zero = c(b, consts, 0);
    let abs = bin(b, op::BITWISE_AND, ty_u32, data, k_abs_mask);
    // (data >> 16) & 0x8000 keeps the sign in the half's top bit
    let shr16 = bin(b, op::SHIFT_RIGHT_LOGICAL, ty_u32, data, k_16);
    let sign = bin(b, op::BITWISE_AND, ty_u32, shr16, k_sign);
    let exp = bin(b, op::SHIFT_RIGHT_LOGICAL, ty_u32, abs, k_23);
    let mant = bin(b, op::BITWISE_AND, ty_u32, abs, k_mant_mask);
    // align the hidden bit to the half subnormal mantissa; the wrap keeps the shift < 32
    let e126 = bin(b, op::I_SUB, ty_u32, k_126, exp);
    let shift = ext(b, glsl::U_MIN, ty_u32, &[e126, k_31]);
    let hidden_or = bin(b, op::BITWISE_OR, ty_u32, mant, k_hidden);
    let sub = bin(b, op::SHIFT_RIGHT_LOGICAL, ty_u32, hidden_or, shift);
    // drop 13 mantissa bits and rebias; finite overflow saturates to the largest half
    let truncated = bin(b, op::SHIFT_RIGHT_LOGICAL, ty_u32, abs, k_13);
    let t_minus = bin(b, op::I_SUB, ty_u32, truncated, k_1c000);
    let normal = ext(b, glsl::U_MIN, ty_u32, &[t_minus, k_7bff]);
    let lt_small = cmp(b, op::U_LESS_THAN, abs, k_small);
    let finite = sel(b, lt_small, sub, normal);
    let low10 = bin(b, op::BITWISE_AND, ty_u32, truncated, k_low10);
    let nan = bin(b, op::BITWISE_OR, ty_u32, low10, k_7e00);
    let mant_zero = cmp(b, op::I_EQUAL, mant, k_zero);
    let special = sel(b, mant_zero, k_inf16, nan);
    let ge_big = cmp(b, op::U_GREATER_THAN_EQUAL, abs, k_big32);
    let magnitude = sel(b, ge_big, special, finite);
    bin(b, op::BITWISE_OR, ty_u32, sign, magnitude)
}

/// EncodeFormattedStoreComponent (spirvEmitterMemoryHelpers.cpp:670-739) for stores whose data is
/// 32 bits per component (D16 stores never reach `BufferStoreFormat`): unsigned integer and
/// 32-bit float pass through, signed integers clamp to the component width, normalized and scaled
/// components run the reference's float conversion chain.
#[allow(clippy::too_many_arguments)]
fn encode_store_component(
    b: &mut SpirvBuilder,
    consts: &mut HashMap<u32, u32>,
    info: &FmtInfo,
    component: usize,
    data: u32,
    ty_u32: u32,
    ty_i32: u32,
    ty_f32: u32,
    ty_v2f32: u32,
    ty_bool: u32,
    glsl_ext: u32,
    get_const_u32: &ConstFn<'_>,
    rounding: UnormRounding,
) -> u32 {
    let bits = info.bits[component];
    let kind = info.kind;
    let un = |b: &mut SpirvBuilder, opc: u16, ty: u32, x: u32| {
        let id = b.alloc_id();
        SpirvBuilder::emit_into(&mut b.functions, opc, &[ty, id, x]);
        id
    };
    let bin = |b: &mut SpirvBuilder, opc: u16, ty: u32, x: u32, y: u32| {
        let id = b.alloc_id();
        SpirvBuilder::emit_into(&mut b.functions, opc, &[ty, id, x, y]);
        id
    };
    let ext = |b: &mut SpirvBuilder, num: u32, ty: u32, xs: &[u32]| {
        let id = b.alloc_id();
        let mut args = vec![ty, id, glsl_ext, num];
        args.extend_from_slice(xs);
        SpirvBuilder::emit_into(&mut b.functions, op::EXT_INST, &args);
        id
    };
    let f32c = |b: &mut SpirvBuilder, consts: &mut HashMap<u32, u32>, v: f32| {
        let u = get_const_u32(b, consts, v.to_bits());
        un(b, op::BITCAST, ty_f32, u)
    };
    if kind == 6 {
        if bits < 16 {
            // packed 11/10-bit float: truncate to f16 (RTZ), drop mantissa bits; negatives
            // and NaN, whose f16 bits lie above +inf, store zero
            // (spirvEmitterMemoryHelpers.cpp:675-684)
            let half = f32_bits_to_f16_rtz(b, consts, data, ty_u32, ty_bool, glsl_ext, get_const_u32);
            let k_inf16 = get_const_u32(b, consts, 0x7c00);
            let big = b.alloc_id();
            SpirvBuilder::emit_into(
                &mut b.functions,
                op::U_GREATER_THAN,
                &[ty_bool, big, half, k_inf16],
            );
            let sh_c = get_const_u32(b, consts, 15 - bits);
            let shifted = b.alloc_id();
            SpirvBuilder::emit_into(&mut b.functions, op::SHIFT_RIGHT_LOGICAL, &[ty_u32, shifted, half, sh_c]);
            let k_zero = get_const_u32(b, consts, 0);
            let id = b.alloc_id();
            SpirvBuilder::emit_into(&mut b.functions, op::SELECT, &[ty_u32, id, big, k_zero, shifted]);
            return id;
        }
        if bits == 16 {
            // k16Float formats: the driver's PackHalf2x16 of (value, +0.0), low half
            // (spirvEmitterMemoryHelpers.cpp:731-737); KYTY_F16_STORE_CLAMP is opt-in and
            // not ported (default off)
            let fv = un(b, op::BITCAST, ty_f32, data);
            let zero = f32c(b, consts, 0.0);
            let pair = b.alloc_id();
            SpirvBuilder::emit_into(&mut b.functions, op::COMPOSITE_CONSTRUCT, &[ty_v2f32, pair, fv, zero]);
            let id = b.alloc_id();
            SpirvBuilder::emit_into(&mut b.functions, op::EXT_INST, &[ty_u32, id, glsl_ext, glsl::PACK_HALF_2X16, pair]);
            return id;
        }
        return data;
    }
    if kind == 1 && bits < 32 {
        // signed integer: clamp to [-2^(bits-1), 2^(bits-1)-1], then mask (spirvEmitterMemoryHelpers.cpp:690-696)
        let maximum = (1u32 << (bits - 1)) - 1;
        let di = un(b, op::BITCAST, ty_i32, data);
        let lo_c = get_const_u32(b, consts, !maximum);
        let lo = un(b, op::BITCAST, ty_i32, lo_c);
        let hi_c = get_const_u32(b, consts, maximum);
        let hi = un(b, op::BITCAST, ty_i32, hi_c);
        let smax = ext(b, glsl::S_MAX, ty_i32, &[di, lo]);
        let clamped = ext(b, glsl::S_MIN, ty_i32, &[smax, hi]);
        let u = un(b, op::BITCAST, ty_u32, clamped);
        let mask_c = get_const_u32(b, consts, (1u32 << bits) - 1);
        return bin(b, op::BITWISE_AND, ty_u32, u, mask_c);
    }
    if (2..=5).contains(&kind) {
        // unorm / snorm / uscaled / sscaled: NaN becomes zero, clamp, scale and round for the
        // normalized kinds (spirvEmitterMemoryHelpers.cpp:697-735)
        let is_signed = bits != 2 && matches!(kind, 3 | 5);
        let max_u = (1u32 << (bits - is_signed as u32)) - 1;
        let max_value = max_u as f32;
        let lower = if matches!(kind, 2 | 4) {
            if is_signed { -max_value - 1.0 } else { 0.0 }
        } else {
            if is_signed { -1.0 } else { 0.0 }
        };
        let upper = if matches!(kind, 2 | 3) { 1.0 } else { max_value };
        let fv_bits = un(b, op::BITCAST, ty_f32, data);
        let isnan = un(b, op::IS_NAN, ty_bool, fv_bits);
        let zero = f32c(b, consts, 0.0);
        let sel = b.alloc_id();
        SpirvBuilder::emit_into(&mut b.functions, op::SELECT, &[ty_f32, sel, isnan, zero, fv_bits]);
        let lo_c = f32c(b, consts, lower);
        let hi_c = f32c(b, consts, upper);
        let clamped = ext(b, glsl::F_CLAMP, ty_f32, &[sel, lo_c, hi_c]);
        let mut out = clamped;
        if matches!(kind, 2 | 3) {
            let m = f32c(b, consts, max_value);
            out = bin(b, op::F_MUL, ty_f32, out, m);
            match rounding {
                UnormRounding::RoundEven => out = ext(b, glsl::ROUND_EVEN, ty_f32, &[out]),
                UnormRounding::HalfUp => {
                    let half = f32c(b, consts, 0.5);
                    out = bin(b, op::F_ADD, ty_f32, out, half);
                }
                UnormRounding::Truncate => {}
            }
        }
        let conv = un(
            b,
            if is_signed { op::CONVERT_F_TO_S } else { op::CONVERT_F_TO_U },
            if is_signed { ty_i32 } else { ty_u32 },
            out,
        );
        return if is_signed { un(b, op::BITCAST, ty_u32, conv) } else { conv };
    }
    data
}

/// Starts a structured selection on `cond`: returns (then label, merge label); the caller emits
/// the guarded code and calls [`close_selection`].
fn open_selection(b: &mut SpirvBuilder, cond: u32) -> (u32, u32) {
    let then_l = b.alloc_id();
    let merge_l = b.alloc_id();
    SpirvBuilder::emit_into(&mut b.functions, op::SELECTION_MERGE, &[merge_l, 0]);
    SpirvBuilder::emit_into(&mut b.functions, op::BRANCH_CONDITIONAL, &[cond, then_l, merge_l]);
    SpirvBuilder::emit_into(&mut b.functions, op::LABEL, &[then_l]);
    (then_l, merge_l)
}

fn close_selection(b: &mut SpirvBuilder, merge_l: u32) {
    SpirvBuilder::emit_into(&mut b.functions, op::BRANCH, &[merge_l]);
    SpirvBuilder::emit_into(&mut b.functions, op::LABEL, &[merge_l]);
}

/// A loop header keeps its OpLoopMerge in the header block: before the first selection inside
/// a header, end the header there and continue in a new block inside the loop.
fn begin_loop_body(
    b: &mut SpirvBuilder,
    block: &psvi_shc_ir::IrBlock,
    labels: &[u32],
    done: &mut bool,
    cur_label: &mut u32,
) {
    if !block.is_loop_header || *done {
        return;
    }
    if let (Some(merge), Some(cont)) = (block.merge_bb, block.continue_bb) {
        SpirvBuilder::emit_into(&mut b.functions, op::LOOP_MERGE, &[labels[merge.0 as usize], labels[cont.0 as usize], 0]);
        let body = b.alloc_id();
        SpirvBuilder::emit_into(&mut b.functions, op::BRANCH, &[body]);
        SpirvBuilder::emit_into(&mut b.functions, op::LABEL, &[body]);
        *cur_label = body;
    }
    *done = true;
}

/// The dword element a buffer access reads in its binding (reference ByteAddress / DwordIndex,
/// spirvEmitterMemory.cpp:314-342; scalar buffers ReadConstBuffer :2202-2234): a guest byte
/// address `x` (the access's dword offset is `x >> 2`) becomes `(x + prefix) >> 2`, with an
/// address that wraps past the prefix out of range; any other dword offset `d` becomes
/// `d + (prefix >> 2)` (base and offset aligned independently, as scalar buffer reads do).
///
/// Returns `(element_id, bounded_30bit)` where `bounded_30bit` is `true` iff the returned dword
/// index is statically `<= 0x3fff_ffff` (so `element * 4` cannot wrap 32-bit byte offsets).
#[allow(clippy::too_many_arguments)]
fn buffer_element(
    b: &mut SpirvBuilder,
    consts: &mut HashMap<u32, u32>,
    defs: &HashMap<ValueId, &IrOp>,
    val_map: &HashMap<ValueId, u32>,
    dword_offset: ValueId,
    prefix: u32,
    ty_u32: u32,
    ty_bool: u32,
    c2: u32,
    get_const_u32: &ConstFn<'_>,
) -> (u32, bool) {
    let get = |v: ValueId| val_map.get(&v).copied();
    if let Some(IrOp::LShr(x, k)) = defs.get(&dword_offset) {
        if matches!(defs.get(k), Some(IrOp::ConstU32(2))) {
            if let Some(xa) = get(*x) {
                let sum = b.alloc_id();
                SpirvBuilder::emit_into(&mut b.functions, op::I_ADD, &[ty_u32, sum, xa, prefix]);
                let ge = b.alloc_id();
                SpirvBuilder::emit_into(&mut b.functions, op::U_GREATER_THAN_EQUAL, &[ty_bool, ge, sum, prefix]);
                let max = get_const_u32(b, consts, u32::MAX);
                let addr = b.alloc_id();
                SpirvBuilder::emit_into(&mut b.functions, op::SELECT, &[ty_u32, addr, ge, sum, max]);
                let e = b.alloc_id();
                SpirvBuilder::emit_into(&mut b.functions, op::SHIFT_RIGHT_LOGICAL, &[ty_u32, e, addr, c2]);
                return (e, true);
            }
        }
    }
    let d = get(dword_offset).unwrap_or_else(|| get_const_u32(b, consts, 0));
    let q = b.alloc_id();
    SpirvBuilder::emit_into(&mut b.functions, op::SHIFT_RIGHT_LOGICAL, &[ty_u32, q, prefix, c2]);
    let e = b.alloc_id();
    SpirvBuilder::emit_into(&mut b.functions, op::I_ADD, &[ty_u32, e, d, q]);
    (e, false)
}

/// Clamps a dword index to `u32::MAX >> 2` (`0x3fff_ffff`) so hardware 32-bit byte-offset
/// calculation (`elem * 4`) cannot wrap elements `>= 2^30` back into range under
/// `robustBufferAccess2` (reference `EmitReadConstBuffer`, spirvEmitterMemory.cpp:2277-2284).
fn clamp_dword_elem(
    b: &mut SpirvBuilder,
    consts: &mut HashMap<u32, u32>,
    elem: u32,
    ty_u32: u32,
    glsl_ext: u32,
    get_const_u32: &ConstFn<'_>,
) -> u32 {
    let last = get_const_u32(b, consts, u32::MAX >> 2);
    let clamped = b.alloc_id();
    SpirvBuilder::emit_into(&mut b.functions, op::EXT_INST, &[ty_u32, clamped, glsl_ext, glsl::U_MIN, elem, last]);
    clamped
}

/// Validates basic SPIR-V binary structure (header magic, version, instruction word boundaries,
/// and non-zero bound).
pub fn verify_spirv_structure(words: &[u32]) -> Result<(), String> {
    if words.len() < 5 {
        return Err("SPIR-V binary shorter than 5-word header".to_owned());
    }
    if words[0] != SPIRV_MAGIC {
        return Err(format!("bad SPIR-V magic: {:#010x}", words[0]));
    }
    let bound = words[3];
    if bound == 0 {
        return Err("SPIR-V ID bound is 0".to_owned());
    }
    let mut i = 5usize;
    let mut saw_entry = false;
    let mut saw_fn_end = false;
    while i < words.len() {
        let word = words[i];
        let count = (word >> 16) as usize;
        let opcode = (word & 0xffff) as u16;
        if count == 0 || i + count > words.len() {
            return Err(format!(
                "invalid SPIR-V instruction word count {count} at offset {i}"
            ));
        }
        if opcode == op::ENTRY_POINT {
            saw_entry = true;
        }
        if opcode == op::FUNCTION_END {
            saw_fn_end = true;
        }
        i += count;
    }
    if !saw_entry {
        return Err("SPIR-V module missing OpEntryPoint".to_owned());
    }
    if !saw_fn_end {
        return Err("SPIR-V module missing OpFunctionEnd".to_owned());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use psvi_shc_ir::pixel::PixelInputInfo;
    use psvi_shc_ir::{MeshInputInfo, VertexInputInfo};

    /// Length of the LDS array: the constant in the `OpTypeArray` a private/workgroup pointer
    /// points at.
    fn lds_len(ir: &IrProgram) -> u32 {
        let module = emit_spirv(ir, &HostProfile::default()).unwrap();
        let w = &module.spirv;
        let mut consts: HashMap<u32, u32> = HashMap::new();
        let mut arrays: HashMap<u32, u32> = HashMap::new();
        let mut pointers: Vec<(u32, u32)> = Vec::new();
        let mut i = 5;
        while i < w.len() {
            let n = (w[i] >> 16) as usize;
            match (w[i] & 0xffff) as u16 {
                op::CONSTANT => {
                    consts.insert(w[i + 2], w[i + 3]);
                }
                op::TYPE_ARRAY => {
                    arrays.insert(w[i + 1], w[i + 3]);
                }
                op::TYPE_POINTER => pointers.push((w[i + 2], w[i + 3])),
                _ => {}
            }
            i += n;
        }
        let class = if matches!(ir.stage, Stage::Compute | Stage::Mesh) {
            storage::WORKGROUP
        } else {
            storage::PRIVATE
        };
        let (_, pointee) = pointers.iter().find(|(c, t)| *c == class && arrays.contains_key(t)).unwrap();
        consts[&arrays[pointee]]
    }

    fn shared(stage: Stage) -> IrProgram {
        let mut ir = IrProgram::new(stage, 0x5a, 64);
        ir.compute.workgroup_size = [64, 1, 1];
        ir.resources.uses_shared_memory = true;
        ir.add_block();
        ir
    }

    /// LdsDwordCount (spirvEmitterMemoryHelpers.cpp:306-317): the reference sizes the
    /// per-invocation array from the stage input info, not the 1024-dword fallback.
    #[test]
    fn non_compute_lds_is_sized_from_the_stage_input_info() {
        let mut pixel = shared(Stage::Pixel);
        pixel.pixel = Some(PixelInputInfo { lds_size_dwords: 96, ..PixelInputInfo::default() });
        assert_eq!(lds_len(&pixel), 96);
        let mut vertex = shared(Stage::Vertex);
        vertex.vertex = Some(VertexInputInfo { lds_size_dwords: 40 });
        assert_eq!(lds_len(&vertex), 40);
        // no input info: the reference's fixed fallback (spirvEmitterMemoryHelpers.cpp:304)
        assert_eq!(lds_len(&shared(Stage::Vertex)), 1024);
        // a mesh module's workgroup input info, below the compute path's 256-dword minimum
        let mut mesh = shared(Stage::Mesh);
        mesh.mesh = Some(MeshInputInfo {
            threads: [64, 1, 1],
            lds_size_dwords: 128,
            host_subgroup_size: 64,
            wave_size: 64,
            output_primitive_size: 3,
            primitives_per_group: 1,
            max_vertices: 64,
            ..MeshInputInfo::default()
        });
        assert_eq!(lds_len(&mesh), 128);
    }
}
