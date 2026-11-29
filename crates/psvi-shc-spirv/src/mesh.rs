// GPL-2.0-only. Mesh/primitive stage emission (SHCMESH).
//
// The guest program body is emitted by the compute path of `emit_spirv` (workgroup, LDS,
// built-ins, bindings of group 0), with every mesh output kept in a private per-invocation slot
// (`IrOp::MeshExport`). `finish` then turns that GLCompute module into a MeshEXT module the way
// the reference builds one (backend/spirv/spirvEmitterModule.cpp:773-795,
// spirvEmitterMesh.cpp:45-252): the guest body becomes a function called by a new entry point,
// which publishes the allocation, synchronises the workgroup, calls SetMeshOutputsEXT and copies
// invocation i's slots to vertex i and primitive i.

use crate::builder::{SpirvBuilder, deco, op, storage};
use crate::{EmittedModule, emit_spirv};
use psvi_shc_ir::mesh::{MeshInputInfo, slot};
use psvi_shc_ir::{HostProfile, IrProgram, SafeReason, Stage};
use std::collections::BTreeMap;

const OP_TYPE_FUNCTION: u32 = 33;
const OP_CONSTANT_NULL: u32 = 46;
const OP_FUNCTION_CALL: u32 = 57;
const OP_EXECUTION_MODE_ID: u32 = 331;
const OP_SET_MESH_OUTPUTS_EXT: u32 = 5295;
const EXEC_MODEL_MESH_EXT: u32 = 5365;
const CAP_CLIP_DISTANCE: u32 = 32;
const CAP_CULL_DISTANCE: u32 = 33;
const CAP_MESH_SHADING_EXT: u32 = 5283;
const MODE_OUTPUT_VERTICES: u32 = 26;
const MODE_OUTPUT_POINTS: u32 = 27;
const MODE_OUTPUT_LINES_EXT: u32 = 5269;
const MODE_OUTPUT_PRIMITIVES_EXT: u32 = 5270;
const MODE_OUTPUT_TRIANGLES_EXT: u32 = 5298;
const BUILTIN_POSITION: u32 = 0;
const BUILTIN_CLIP_DISTANCE: u32 = 3;
const BUILTIN_CULL_DISTANCE: u32 = 4;
const BUILTIN_LOCAL_INVOCATION_INDEX: u32 = 29;
const BUILTIN_PRIMITIVE_POINT_INDICES_EXT: u32 = 5294;
const BUILTIN_CULL_PRIMITIVE_EXT: u32 = 5299;
const DECO_PER_PRIMITIVE_EXT: u32 = 5271;
const GLSL_U_MIN: u32 = 38;

/// Private per-invocation slot variables created while the guest body is emitted.
#[derive(Default)]
pub struct MeshSlots {
    ptr_private_v4u32: u32,
    null_v4u32: u32,
    vars: BTreeMap<u32, u32>,
}

/// Whether the push block is declared although no shader data lives in it: a mesh module always
/// declares it (its draw parameters are push dwords 0..4; spirvEmitterModule.cpp:293-294).
pub fn declares_push(ir: &IrProgram) -> bool {
    ir.mesh.is_some()
}

/// Push dword `index` (absolute; EmitPushDataLoad).
pub fn draw_parameter(b: &mut SpirvBuilder, var_push: u32, ty_ptr_push_u32: u32, ty_u32: u32, c0: u32, c_index: u32) -> u32 {
    let ptr = b.alloc_id();
    SpirvBuilder::emit_into(&mut b.functions, op::ACCESS_CHAIN, &[ty_ptr_push_u32, ptr, var_push, c0, c_index]);
    let id = b.alloc_id();
    SpirvBuilder::emit_into(&mut b.functions, op::LOAD, &[ty_u32, id, ptr]);
    id
}

/// Stores four raw dwords into this invocation's copy of `slot_id`. The slot variable is marked
/// with a temporary Location decoration = slot (removed by [`finish`]).
pub fn export(b: &mut SpirvBuilder, slots: &mut MeshSlots, slot_id: u32, ty_v4u32: u32, vals: [u32; 4]) {
    if slots.ptr_private_v4u32 == 0 {
        slots.ptr_private_v4u32 = b.alloc_id();
        SpirvBuilder::emit_into(&mut b.types_globals, op::TYPE_POINTER, &[slots.ptr_private_v4u32, storage::PRIVATE, ty_v4u32]);
        slots.null_v4u32 = b.alloc_id();
        SpirvBuilder::emit_into(&mut b.types_globals, OP_CONSTANT_NULL as u16, &[ty_v4u32, slots.null_v4u32]);
    }
    let var = match slots.vars.get(&slot_id) {
        Some(&v) => v,
        None => {
            let v = b.alloc_id();
            SpirvBuilder::emit_into(&mut b.types_globals, op::VARIABLE, &[slots.ptr_private_v4u32, v, storage::PRIVATE, slots.null_v4u32]);
            b.decorate(v, deco::LOCATION, &[slot_id]);
            slots.vars.insert(slot_id, v);
            v
        }
    };
    let v4 = b.alloc_id();
    SpirvBuilder::emit_into(&mut b.functions, op::COMPOSITE_CONSTRUCT, &[ty_v4u32, v4, vals[0], vals[1], vals[2], vals[3]]);
    SpirvBuilder::emit_into(&mut b.functions, op::STORE, &[var, v4]);
}

/// Emits a mesh program: the body through the compute path, then [`finish`].
pub fn emit(ir: &IrProgram, profile: &HostProfile) -> Result<EmittedModule, SafeReason> {
    let m = ir.mesh.ok_or(SafeReason::UnsupportedStage(Stage::Mesh))?;
    let mut body = ir.clone();
    body.stage = Stage::Compute;
    body.compute.workgroup_size = m.threads.map(|t| t.max(1));
    let mut module = emit_spirv(&body, profile)?;
    module.spirv = finish(&module.spirv, &m).map_err(SafeReason::SpirvEmit)?;
    module.stage = Stage::Mesh;
    if ir.resources.uses_shared_memory && m.lds_size_dwords < 256 {
        // the compute path sizes LDS at 256 dwords at least and does not bounds-check it; the
        // reference uses the stage's LDS size and drops accesses beyond it
        // (spirvEmitterMemoryHelpers.cpp:298-316)
        module.gaps.push("mesh LDS size (at least 256 dwords, unchecked)".into());
    }
    module.gaps.sort();
    module.gaps.dedup();
    Ok(module)
}

/// One parsed instruction.
#[derive(Clone)]
struct Inst(Vec<u32>);

impl Inst {
    fn op(&self) -> u32 {
        self.0[0] & 0xffff
    }
}

fn mk(opcode: u32, operands: &[u32]) -> Inst {
    let mut v = Vec::with_capacity(operands.len() + 1);
    v.push(((operands.len() as u32 + 1) << 16) | opcode);
    v.extend_from_slice(operands);
    Inst(v)
}

/// Words of a literal string operand starting at `w[at]`.
fn string_words(w: &[u32], at: usize) -> usize {
    let mut n = 0;
    while at + n < w.len() {
        let word = w[at + n];
        n += 1;
        if word.to_le_bytes().contains(&0) {
            break;
        }
    }
    n
}

struct Ids(u32);

impl Ids {
    fn next(&mut self) -> u32 {
        let id = self.0;
        self.0 += 1;
        id
    }
}

/// Output variable of one vertex slot.
struct VertexOut {
    slot: u32,
    var: u32,
}

/// Turns the GLCompute module of a mesh program into a MeshEXT module (see the file header).
pub fn finish(words: &[u32], m: &MeshInputInfo) -> Result<Vec<u32>, String> {
    if words.len() < 5 {
        return Err("mesh: module too short".into());
    }
    let mut ids = Ids(words[3]);
    let mut insts = Vec::new();
    let mut i = 5;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        if wc == 0 || i + wc > words.len() {
            return Err("mesh: malformed module".into());
        }
        insts.push(Inst(words[i..i + wc].to_vec()));
        i += wc;
    }
    // sections
    let first_fn = insts.iter().position(|x| x.op() == u32::from(op::FUNCTION)).ok_or("mesh: no function")?;
    let (head, funcs) = insts.split_at(first_fn);
    let mut caps = Vec::new();
    let mut exts = Vec::new();
    let mut imports = Vec::new();
    let mut model = Vec::new();
    let mut entry = None;
    let mut modes = Vec::new();
    let mut annotations = Vec::new();
    let mut globals = Vec::new();
    for x in head {
        match x.op() {
            17 => caps.push(x.clone()),
            10 => exts.push(x.clone()),
            11 => imports.push(x.clone()),
            14 => model.push(x.clone()),
            15 => entry = Some(x.clone()),
            16 | OP_EXECUTION_MODE_ID => modes.push(x.clone()),
            71..=78 | 332 => annotations.push(x.clone()),
            _ => globals.push(x.clone()),
        }
    }
    let entry = entry.ok_or("mesh: no entry point")?;
    let old_main = *entry.0.get(2).ok_or("mesh: short entry point")?;
    let glsl = imports.first().and_then(|x| x.0.get(1).copied()).ok_or("mesh: no GLSL import")?;

    // existing types the epilogue needs
    let find = |pred: &dyn Fn(&[u32]) -> bool| globals.iter().find(|x| pred(&x.0)).and_then(|x| x.0.get(1).copied());
    let ty_void = find(&|w| w[0] & 0xffff == 19).ok_or("mesh: no void")?;
    let ty_bool = find(&|w| w[0] & 0xffff == 20).ok_or("mesh: no bool")?;
    let ty_u32 = find(&|w| w[0] & 0xffff == 21 && w.len() == 4 && w[2] == 32 && w[3] == 0).ok_or("mesh: no u32")?;
    let ty_f32 = find(&|w| w[0] & 0xffff == 22 && w.len() == 3 && w[2] == 32).ok_or("mesh: no f32")?;
    let vec = |c: u32, n: u32| find(&|w| w[0] & 0xffff == 23 && w.len() == 4 && w[2] == c && w[3] == n);
    let ty_v4u32 = vec(ty_u32, 4).ok_or("mesh: no uvec4")?;
    let ty_v4f32 = vec(ty_f32, 4).ok_or("mesh: no vec4")?;
    let ty_fn_void = find(&|w| w[0] & 0xffff == OP_TYPE_FUNCTION && w.len() == 3 && w[2] == ty_void).ok_or("mesh: no void()")?;
    let prim_size = m.output_primitive_size;
    let ty_prim = match prim_size {
        1 => ty_u32,
        n => vec(ty_u32, n).ok_or("mesh: no index vector")?,
    };

    // slot variables (temporary Location marks)
    let mut slots: BTreeMap<u32, u32> = BTreeMap::new();
    let private_vars: Vec<u32> = globals
        .iter()
        .filter(|x| x.op() == u32::from(op::VARIABLE) && x.0.get(3) == Some(&storage::PRIVATE))
        .map(|x| x.0[2])
        .collect();
    annotations.retain(|x| {
        let w = &x.0;
        if x.op() == u32::from(op::DECORATE) && w.len() == 4 && w[2] == deco::LOCATION && private_vars.contains(&w[1]) {
            slots.insert(w[3], w[1]);
            false
        } else {
            true
        }
    });
    if let Some(&bad) = slots.keys().find(|&&s| !slot::valid(s)) {
        return Err(format!("mesh: unknown slot {bad:#x}"));
    }

    // constants
    let mut new_globals: Vec<Inst> = Vec::new();
    let mut consts: BTreeMap<u32, u32> = BTreeMap::new();
    let mut cu = |ids: &mut Ids, g: &mut Vec<Inst>, v: u32| -> u32 {
        *consts.entry(v).or_insert_with(|| {
            let id = ids.next();
            g.push(mk(u32::from(op::CONSTANT), &[ty_u32, id, v]));
            id
        })
    };
    let ptr = |ids: &mut Ids, g: &mut Vec<Inst>, class: u32, pointee: u32| -> u32 {
        let id = ids.next();
        g.push(mk(u32::from(op::TYPE_POINTER), &[id, class, pointee]));
        id
    };
    let mut new_annotations: Vec<Inst> = Vec::new();
    let max_v = m.max_vertices;
    let max_p = m.max_primitives;
    let c_mv = cu(&mut ids, &mut new_globals, max_v);
    let c_mp = cu(&mut ids, &mut new_globals, max_p);
    let array = |ids: &mut Ids, g: &mut Vec<Inst>, elem: u32, len_const: u32| -> u32 {
        let id = ids.next();
        g.push(mk(u32::from(op::TYPE_ARRAY), &[id, elem, len_const]));
        id
    };
    let var = |ids: &mut Ids, g: &mut Vec<Inst>, ptr_ty: u32, class: u32| -> u32 {
        let id = ids.next();
        g.push(mk(u32::from(op::VARIABLE), &[ptr_ty, id, class]));
        id
    };

    // vertex outputs: position, parameters (Location n), clip / cull distance arrays
    let p_out_v4f32 = ptr(&mut ids, &mut new_globals, storage::OUTPUT, ty_v4f32);
    let p_out_f32 = ptr(&mut ids, &mut new_globals, storage::OUTPUT, ty_f32);
    let arr_v4f32 = array(&mut ids, &mut new_globals, ty_v4f32, c_mv);
    let p_out_arr_v4f32 = ptr(&mut ids, &mut new_globals, storage::OUTPUT, arr_v4f32);
    let mut vertex_outs: Vec<VertexOut> = Vec::new();
    for (&s, _) in slots.iter().filter(|(s, _)| **s == slot::POSITION || **s < 32) {
        let v = var(&mut ids, &mut new_globals, p_out_arr_v4f32, storage::OUTPUT);
        if s == slot::POSITION {
            new_annotations.push(mk(u32::from(op::DECORATE), &[v, deco::BUILT_IN, BUILTIN_POSITION]));
        } else {
            new_annotations.push(mk(u32::from(op::DECORATE), &[v, deco::LOCATION, s - slot::PARAM]));
        }
        vertex_outs.push(VertexOut { slot: s, var: v });
    }
    // distances: one f32[n][max_vertices] per kind, n = highest index + 1 (DefineOutputs)
    let mut distance_vars: Vec<(u32, u32)> = Vec::new(); // (slot base, var)
    let mut caps_new: Vec<u32> = vec![CAP_MESH_SHADING_EXT];
    for (base, builtin, cap) in [(slot::CLIP, BUILTIN_CLIP_DISTANCE, CAP_CLIP_DISTANCE), (slot::CULL, BUILTIN_CULL_DISTANCE, CAP_CULL_DISTANCE)] {
        let Some(n) = slots.keys().filter(|&&s| s >= base && s < base + 8).map(|&s| s - base + 1).max() else { continue };
        let c_n = cu(&mut ids, &mut new_globals, n);
        let inner = array(&mut ids, &mut new_globals, ty_f32, c_n);
        let outer = array(&mut ids, &mut new_globals, inner, c_mv);
        let p = ptr(&mut ids, &mut new_globals, storage::OUTPUT, outer);
        let v = var(&mut ids, &mut new_globals, p, storage::OUTPUT);
        new_annotations.push(mk(u32::from(op::DECORATE), &[v, deco::BUILT_IN, builtin]));
        distance_vars.push((base, v));
        caps_new.push(cap);
    }
    // primitive outputs: indices and the cull flag (always declared, spirvEmitterMesh.cpp:86-109)
    let arr_prim = array(&mut ids, &mut new_globals, ty_prim, c_mp);
    let p_out_arr_prim = ptr(&mut ids, &mut new_globals, storage::OUTPUT, arr_prim);
    let p_out_prim = ptr(&mut ids, &mut new_globals, storage::OUTPUT, ty_prim);
    let var_prims = var(&mut ids, &mut new_globals, p_out_arr_prim, storage::OUTPUT);
    new_annotations.push(mk(u32::from(op::DECORATE), &[var_prims, deco::BUILT_IN, BUILTIN_PRIMITIVE_POINT_INDICES_EXT + prim_size - 1]));
    let arr_bool = array(&mut ids, &mut new_globals, ty_bool, c_mp);
    let p_out_arr_bool = ptr(&mut ids, &mut new_globals, storage::OUTPUT, arr_bool);
    let p_out_bool = ptr(&mut ids, &mut new_globals, storage::OUTPUT, ty_bool);
    let var_cull = var(&mut ids, &mut new_globals, p_out_arr_bool, storage::OUTPUT);
    new_annotations.push(mk(u32::from(op::DECORATE), &[var_cull, deco::BUILT_IN, BUILTIN_CULL_PRIMITIVE_EXT]));
    new_annotations.push(mk(u32::from(op::DECORATE), &[var_cull, DECO_PER_PRIMITIVE_EXT]));
    // the allocation pair in workgroup memory and LocalInvocationIndex
    let c2n = cu(&mut ids, &mut new_globals, 2);
    let arr_alloc = array(&mut ids, &mut new_globals, ty_u32, c2n);
    let p_wg_arr = ptr(&mut ids, &mut new_globals, storage::WORKGROUP, arr_alloc);
    let p_wg_u32 = ptr(&mut ids, &mut new_globals, storage::WORKGROUP, ty_u32);
    let var_alloc = var(&mut ids, &mut new_globals, p_wg_arr, storage::WORKGROUP);
    let p_in_u32 = ptr(&mut ids, &mut new_globals, storage::INPUT, ty_u32);
    let var_lidx = var(&mut ids, &mut new_globals, p_in_u32, storage::INPUT);
    new_annotations.push(mk(u32::from(op::DECORATE), &[var_lidx, deco::BUILT_IN, BUILTIN_LOCAL_INVOCATION_INDEX]));

    let c0 = cu(&mut ids, &mut new_globals, 0);
    let c1 = cu(&mut ids, &mut new_globals, 1);
    let c9 = cu(&mut ids, &mut new_globals, 9);
    let c10 = cu(&mut ids, &mut new_globals, 10);
    let c11 = cu(&mut ids, &mut new_globals, 11);
    let c12 = cu(&mut ids, &mut new_globals, 12);
    let c20 = cu(&mut ids, &mut new_globals, 20);
    let c_wg = cu(&mut ids, &mut new_globals, 2); // Scope Workgroup
    let c_sem = cu(&mut ids, &mut new_globals, 0x108); // AcquireRelease | WorkgroupMemory
    let c_null_bit = cu(&mut ids, &mut new_globals, 0x8000_0000);
    let c_dist: Vec<u32> = (0..8).map(|k| cu(&mut ids, &mut new_globals, k)).collect();

    // the new entry function
    let mut f: Vec<Inst> = Vec::new();
    let new_main = ids.next();
    f.push(mk(u32::from(op::FUNCTION), &[ty_void, new_main, 0, ty_fn_void]));
    f.push(mk(u32::from(op::LABEL), &[ids.next()]));
    f.push(mk(OP_FUNCTION_CALL, &[ty_void, ids.next(), old_main]));
    let lidx = ids.next();
    f.push(mk(u32::from(op::LOAD), &[ty_u32, lidx, var_lidx]));
    let load_slot = |ids: &mut Ids, f: &mut Vec<Inst>, s: u32| -> Option<u32> {
        let v = *slots.get(&s)?;
        let id = ids.next();
        f.push(mk(u32::from(op::LOAD), &[ty_v4u32, id, v]));
        Some(id)
    };
    let extract = |ids: &mut Ids, f: &mut Vec<Inst>, ty: u32, v: u32, k: u32| -> u32 {
        let id = ids.next();
        f.push(mk(u32::from(op::COMPOSITE_EXTRACT), &[ty, id, v, k]));
        id
    };
    let bin = |ids: &mut Ids, f: &mut Vec<Inst>, opc: u16, ty: u32, a: u32, b: u32| -> u32 {
        let id = ids.next();
        f.push(mk(u32::from(opc), &[ty, id, a, b]));
        id
    };
    let bfe = |ids: &mut Ids, f: &mut Vec<Inst>, v: u32, off: u32, cnt: u32| -> u32 {
        let id = ids.next();
        f.push(mk(u32::from(op::BIT_FIELD_U_EXTRACT), &[ty_u32, id, v, off, cnt]));
        id
    };
    let open_if = |ids: &mut Ids, f: &mut Vec<Inst>, cond: u32| -> u32 {
        let then_l = ids.next();
        let merge_l = ids.next();
        f.push(mk(u32::from(op::SELECTION_MERGE), &[merge_l, 0]));
        f.push(mk(u32::from(op::BRANCH_CONDITIONAL), &[cond, then_l, merge_l]));
        f.push(mk(u32::from(op::LABEL), &[then_l]));
        merge_l
    };
    let close_if = |f: &mut Vec<Inst>, merge_l: u32| {
        f.push(mk(u32::from(op::BRANCH), &[merge_l]));
        f.push(mk(u32::from(op::LABEL), &[merge_l]));
    };
    // invocation 0 publishes its allocation (EmitMeshAllocate, spirvEmitterMesh.cpp:132-150)
    let is0 = bin(&mut ids, &mut f, op::I_EQUAL, ty_bool, lidx, c0);
    let merge = open_if(&mut ids, &mut f, is0);
    let a0 = match load_slot(&mut ids, &mut f, slot::ALLOC) {
        Some(v) => extract(&mut ids, &mut f, ty_u32, v, 0),
        None => c0,
    };
    let nv = bfe(&mut ids, &mut f, a0, c0, c10);
    let np = bfe(&mut ids, &mut f, a0, c12, c11);
    for (k, val) in [(c0, nv), (c1, np)] {
        let p = ids.next();
        f.push(mk(u32::from(op::ACCESS_CHAIN), &[p_wg_u32, p, var_alloc, k]));
        f.push(mk(u32::from(op::STORE), &[p, val]));
    }
    close_if(&mut f, merge);
    // all guest waves finish before the allocation and the output stores (spirvEmitterMesh.cpp:158)
    f.push(mk(u32::from(op::CONTROL_BARRIER), &[c_wg, c_wg, c_sem]));
    let mut counts = [0u32; 2];
    for (k, idx) in [c0, c1].into_iter().enumerate() {
        let p = ids.next();
        f.push(mk(u32::from(op::ACCESS_CHAIN), &[p_wg_u32, p, var_alloc, idx]));
        let v = ids.next();
        f.push(mk(u32::from(op::LOAD), &[ty_u32, v, p]));
        // never above the declared maxima (a larger request is invalid on the hardware and
        // undefined in Vulkan; the reference passes it through)
        let cl = ids.next();
        f.push(mk(u32::from(op::EXT_INST), &[ty_u32, cl, glsl, GLSL_U_MIN, v, if k == 0 { c_mv } else { c_mp }]));
        counts[k] = cl;
    }
    f.push(mk(OP_SET_MESH_OUTPUTS_EXT, &[counts[0], counts[1]]));
    // vertex i <- invocation i's slots
    let is_vertex = bin(&mut ids, &mut f, op::U_LESS_THAN, ty_bool, lidx, counts[0]);
    let merge = open_if(&mut ids, &mut f, is_vertex);
    for o in &vertex_outs {
        let Some(raw) = load_slot(&mut ids, &mut f, o.slot) else { continue };
        let fv = ids.next();
        f.push(mk(u32::from(op::BITCAST), &[ty_v4f32, fv, raw]));
        let p = ids.next();
        f.push(mk(u32::from(op::ACCESS_CHAIN), &[p_out_v4f32, p, o.var, lidx]));
        f.push(mk(u32::from(op::STORE), &[p, fv]));
    }
    for &(base, v) in &distance_vars {
        for (&s, _) in slots.iter().filter(|(s, _)| **s >= base && **s < base + 8) {
            let Some(raw) = load_slot(&mut ids, &mut f, s) else { continue };
            let x = extract(&mut ids, &mut f, ty_u32, raw, 0);
            let fx = ids.next();
            f.push(mk(u32::from(op::BITCAST), &[ty_f32, fx, x]));
            let p = ids.next();
            f.push(mk(u32::from(op::ACCESS_CHAIN), &[p_out_f32, p, v, lidx, c_dist[(s - base) as usize]]));
            f.push(mk(u32::from(op::STORE), &[p, fx]));
        }
    }
    close_if(&mut f, merge);
    // primitive i <- invocation i's primitive export
    let is_prim = bin(&mut ids, &mut f, op::U_LESS_THAN, ty_bool, lidx, counts[1]);
    let merge = open_if(&mut ids, &mut f, is_prim);
    let packed = match load_slot(&mut ids, &mut f, slot::PRIMITIVE) {
        Some(v) => extract(&mut ids, &mut f, ty_u32, v, 0),
        None => c0,
    };
    let offsets = [c0, c10, c20];
    let mut vertex = [0u32; 3];
    for k in 0..prim_size as usize {
        vertex[k] = bfe(&mut ids, &mut f, packed, offsets[k], c9);
    }
    let prim = if prim_size == 1 {
        vertex[0]
    } else {
        let id = ids.next();
        let mut ops = vec![ty_prim, id];
        ops.extend_from_slice(&vertex[..prim_size as usize]);
        f.push(mk(u32::from(op::COMPOSITE_CONSTRUCT), &ops));
        id
    };
    let p = ids.next();
    f.push(mk(u32::from(op::ACCESS_CHAIN), &[p_out_prim, p, var_prims, lidx]));
    f.push(mk(u32::from(op::STORE), &[p, prim]));
    let null_bit = bin(&mut ids, &mut f, op::BITWISE_AND, ty_u32, packed, c_null_bit);
    let culled = bin(&mut ids, &mut f, op::I_NOT_EQUAL, ty_bool, null_bit, c0);
    let p = ids.next();
    f.push(mk(u32::from(op::ACCESS_CHAIN), &[p_out_bool, p, var_cull, lidx]));
    f.push(mk(u32::from(op::STORE), &[p, culled]));
    close_if(&mut f, merge);
    f.push(mk(u32::from(op::RETURN), &[]));
    f.push(mk(u32::from(op::FUNCTION_END), &[]));

    // assemble
    for c in caps_new {
        if !caps.iter().any(|x| x.0.get(1) == Some(&c)) {
            caps.push(mk(17, &[c]));
        }
    }
    let mut ext = vec![];
    ext.extend(SpirvBuilder::emit_string_words("SPV_EXT_mesh_shader"));
    exts.push(mk(10, &ext));
    for x in &mut modes {
        if x.0.get(1) == Some(&old_main) {
            x.0[1] = new_main;
        }
    }
    let topology = match prim_size {
        1 => MODE_OUTPUT_POINTS,
        2 => MODE_OUTPUT_LINES_EXT,
        _ => MODE_OUTPUT_TRIANGLES_EXT,
    };
    modes.push(mk(16, &[new_main, topology]));
    modes.push(mk(16, &[new_main, MODE_OUTPUT_VERTICES, max_v]));
    modes.push(mk(16, &[new_main, MODE_OUTPUT_PRIMITIVES_EXT, max_p]));
    globals.extend(new_globals);
    annotations.extend(new_annotations);
    // the interface lists every module-scope variable (SPIR-V 1.4+), the new ones included
    let mut interface: Vec<u32> = globals
        .iter()
        .filter(|x| x.op() == u32::from(op::VARIABLE) && x.0.len() >= 4 && x.0[3] != storage::FUNCTION)
        .map(|x| x.0[2])
        .collect();
    interface.dedup();
    let name_at = 3;
    let name_len = string_words(&entry.0, name_at);
    let mut ep = vec![EXEC_MODEL_MESH_EXT, new_main];
    ep.extend_from_slice(&entry.0[name_at..name_at + name_len]);
    ep.extend(interface);
    let entry = mk(15, &ep);

    let mut out = vec![words[0], words[1], words[2], ids.0, words[4]];
    for x in caps.iter().chain(&exts).chain(&imports).chain(&model).chain(std::iter::once(&entry)).chain(&modes).chain(&annotations).chain(&globals).chain(funcs.iter()).chain(&f) {
        out.extend_from_slice(&x.0);
    }
    Ok(out)
}
