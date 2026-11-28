//! Per-module construct counts of a translated SPIR-V module.
//!
//! Patterns recognised (all derived from the translator's emitted code, see README):
//! - **page-table helper**: a function `(u64) -> u64` that translates a guest address through the
//!   address page table (loads a u64 page entry from a storage buffer, sets a fault bit with an
//!   atomic OR when the page is not resident). Every device-address access calls it.
//! - **guarded access**: `OpBranchConditional %c %T %M` where block `%T` holds exactly one memory
//!   access to a storage buffer / physical storage buffer and branches to `%M`. `%c` from an
//!   unsigned less-than is a *bounds* guard (descriptor buffers), from `!= 0` on a u64 a *null*
//!   guard (page-table result).
//! - **denorm flush**: `OpFOrdLessThan(|x|, FLT_MIN)` (the emulated flush-to-zero of a result).
//! - **bitmap update**: `OpAtomicOr` whose value is `1 << n` (fault / write bitmaps).

use crate::error::Result;
use crate::spirv::{Module, deco, has_result_type, op, sc};

/// Kind of a type id (only what the counters need).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
enum Ty {
    #[default]
    Unknown,
    Void,
    Bool,
    Int(u32),
    Float(u32),
    Vector(u32, u32),
    Pointer(u32, u32),
    Function(u32),
    Other,
}

/// Counts for one module. Field names are the CSV column names.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ModuleStats {
    /// SPIR-V words.
    pub words: u64,
    /// All instructions incl. declarations.
    pub insts_total: u64,
    /// Instructions inside function bodies, without labels, merges and function framing.
    pub ops: u64,
    /// `ops` with every call site expanded by its callee's ops (what the driver sees after inlining).
    pub ops_inlined: u64,
    pub functions: u64,
    pub calls: u64,
    pub calls_in_loops: u64,
    pub pt_helper_ops: u64,
    pub pt_helper_calls: u64,
    pub pt_helper_calls_in_loops: u64,
    pub loads_sb: u64,
    pub stores_sb: u64,
    pub loads_psb: u64,
    pub stores_psb: u64,
    pub loads_push: u64,
    pub loads_uniform: u64,
    pub loads_io: u64,
    pub stores_io: u64,
    pub loads_wg: u64,
    pub stores_wg: u64,
    pub loads_local: u64,
    pub stores_local: u64,
    pub access_chains: u64,
    pub u_to_ptr: u64,
    pub volatile_accesses: u64,
    pub coherent_decorations: u64,
    pub volatile_decorations: u64,
    pub atomics: u64,
    pub atomics_buffer: u64,
    pub atomics_wg: u64,
    pub atomics_image: u64,
    pub bitmap_atomic_or: u64,
    pub bitmap_atomic_or_in_helper: u64,
    pub guard_bounds: u64,
    pub guard_null: u64,
    pub guard_other: u64,
    pub guards_in_loops: u64,
    pub branch_cond: u64,
    pub switches: u64,
    pub selects: u64,
    pub phis: u64,
    pub loops: u64,
    pub max_loop_depth: u64,
    pub ops_in_loops: u64,
    pub denorm_flush: u64,
    pub nan_inf_checks: u64,
    pub image_sample: u64,
    pub image_sample_implicit: u64,
    pub image_fetch: u64,
    pub image_gather: u64,
    pub image_read: u64,
    pub image_write: u64,
    pub image_query: u64,
    pub image_ops_in_loops: u64,
    pub int64_ops: u64,
    pub f_alu: u64,
    pub i_alu: u64,
    pub cmp_logic: u64,
    pub convert_bitcast: u64,
    pub composite: u64,
    pub ext_inst: u64,
    pub sg_shuffle: u64,
    pub sg_ballot: u64,
    pub sg_quad: u64,
    pub sg_other: u64,
    pub derivatives: u64,
    pub kills: u64,
    pub barriers: u64,
    pub ray_query: u64,
}

/// Generates the CSV header / row helpers from one field list.
macro_rules! stats_fields {
    ($($f:ident),* $(,)?) => {
        impl ModuleStats {
            /// CSV column names.
            pub const COLUMNS: &'static [&'static str] = &[$(stringify!($f)),*];
            /// Values in `COLUMNS` order.
            pub fn values(&self) -> Vec<u64> { vec![$(self.$f),*] }
            /// Adds another module's counts (max for `max_loop_depth`).
            pub fn add(&mut self, o: &ModuleStats) {
                let depth = self.max_loop_depth.max(o.max_loop_depth);
                $(self.$f += o.$f;)*
                self.max_loop_depth = depth;
            }
        }
    };
}
stats_fields!(
    words,
    insts_total,
    ops,
    ops_inlined,
    functions,
    calls,
    calls_in_loops,
    pt_helper_ops,
    pt_helper_calls,
    pt_helper_calls_in_loops,
    loads_sb,
    stores_sb,
    loads_psb,
    stores_psb,
    loads_push,
    loads_uniform,
    loads_io,
    stores_io,
    loads_wg,
    stores_wg,
    loads_local,
    stores_local,
    access_chains,
    u_to_ptr,
    volatile_accesses,
    coherent_decorations,
    volatile_decorations,
    atomics,
    atomics_buffer,
    atomics_wg,
    atomics_image,
    bitmap_atomic_or,
    bitmap_atomic_or_in_helper,
    guard_bounds,
    guard_null,
    guard_other,
    guards_in_loops,
    branch_cond,
    switches,
    selects,
    phis,
    loops,
    max_loop_depth,
    ops_in_loops,
    denorm_flush,
    nan_inf_checks,
    image_sample,
    image_sample_implicit,
    image_fetch,
    image_gather,
    image_read,
    image_write,
    image_query,
    image_ops_in_loops,
    int64_ops,
    f_alu,
    i_alu,
    cmp_logic,
    convert_bitcast,
    composite,
    ext_inst,
    sg_shuffle,
    sg_ballot,
    sg_quad,
    sg_other,
    derivatives,
    kills,
    barriers,
    ray_query,
);

/// A basic block: label id and instruction index range [start, end] (end = terminator).
#[derive(Clone, Debug)]
pub(crate) struct Block {
    pub label: u32,
    pub start: usize,
    pub end: usize,
    pub succ: Vec<u32>,
    pub loop_merge: Option<(u32, u32)>,
}

/// A function: id, instruction index range, blocks.
#[derive(Clone, Debug)]
pub(crate) struct Func {
    pub id: u32,
    pub start: usize,
    pub end: usize,
    pub ret_ty: u32,
    pub params: Vec<u32>,
    pub blocks: Vec<Block>,
}

/// Type and definition tables of a module.
pub(crate) struct Index {
    ty: Vec<Ty>,
    /// result type id per result id
    pub result_ty: Vec<u32>,
    /// defining instruction per result id
    pub def: Vec<usize>,
    pub funcs: Vec<Func>,
}

const NONE: usize = usize::MAX;

impl Index {
    pub fn build(m: &Module) -> Index {
        let n = m.bound() as usize + 1;
        let mut ty = vec![Ty::Unknown; n];
        let mut result_ty = vec![0u32; n];
        let mut def = vec![NONE; n];
        let mut funcs = Vec::new();
        let mut cur: Option<Func> = None;
        let mut blk: Option<Block> = None;
        for (i, inst) in m.insts.iter().enumerate() {
            let set_ty = |t: &mut Vec<Ty>, id: u32, v: Ty| {
                if let Some(s) = t.get_mut(id as usize) {
                    *s = v;
                }
            };
            #[allow(clippy::match_overlapping_arm)] // the catch-all type range is intended
            match inst.op {
                op::TYPE_VOID => set_ty(&mut ty, inst.at(0), Ty::Void),
                op::TYPE_BOOL => set_ty(&mut ty, inst.at(0), Ty::Bool),
                op::TYPE_INT => set_ty(&mut ty, inst.at(0), Ty::Int(inst.at(1))),
                op::TYPE_FLOAT => set_ty(&mut ty, inst.at(0), Ty::Float(inst.at(1))),
                op::TYPE_VECTOR => set_ty(&mut ty, inst.at(0), Ty::Vector(inst.at(1), inst.at(2))),
                op::TYPE_POINTER => {
                    set_ty(&mut ty, inst.at(0), Ty::Pointer(inst.at(1), inst.at(2)))
                }
                op::TYPE_FUNCTION => set_ty(&mut ty, inst.at(0), Ty::Function(inst.at(1))),
                19..=39 => set_ty(&mut ty, inst.at(0), Ty::Other),
                _ => {}
            }
            let in_func = cur.is_some();
            if (inst.op >= 19 && inst.op <= 39) || inst.op == op::LABEL {
                if let Some(d) = def.get_mut(inst.at(0) as usize) {
                    *d = i;
                }
            } else if (in_func
                || matches!(
                    inst.op,
                    op::CONSTANT
                        | op::CONSTANT_TRUE
                        | op::CONSTANT_FALSE
                        | op::VARIABLE
                        | 44
                        | 46
                        | 48
                        | 50
                        | 51
                        | 52
                ))
                && has_result_type(inst.op)
                && inst.w.len() >= 2
            {
                let id = inst.at(1) as usize;
                if id < n {
                    def[id] = i;
                    result_ty[id] = inst.at(0);
                }
            }
            match inst.op {
                op::FUNCTION => {
                    cur = Some(Func {
                        id: inst.at(1),
                        start: i,
                        end: i,
                        ret_ty: inst.at(0),
                        params: Vec::new(),
                        blocks: Vec::new(),
                    })
                }
                op::FUNCTION_PARAMETER => {
                    if let Some(f) = cur.as_mut() {
                        f.params.push(inst.at(1));
                    }
                }
                op::LABEL => {
                    blk = Some(Block {
                        label: inst.at(0),
                        start: i,
                        end: i,
                        succ: Vec::new(),
                        loop_merge: None,
                    })
                }
                op::LOOP_MERGE => {
                    if let Some(b) = blk.as_mut() {
                        b.loop_merge = Some((inst.at(0), inst.at(1)));
                    }
                }
                op::BRANCH
                | op::BRANCH_CONDITIONAL
                | op::SWITCH
                | op::KILL
                | op::RETURN
                | op::RETURN_VALUE
                | op::UNREACHABLE
                | op::TERMINATE_INVOCATION => {
                    if let Some(mut b) = blk.take() {
                        b.end = i;
                        b.succ = match inst.op {
                            op::BRANCH => vec![inst.at(0)],
                            op::BRANCH_CONDITIONAL => vec![inst.at(1), inst.at(2)],
                            op::SWITCH => {
                                let mut s = vec![inst.at(1)];
                                let mut k = 3;
                                while k < inst.w.len() {
                                    s.push(inst.w[k]);
                                    k += 2;
                                }
                                s
                            }
                            _ => Vec::new(),
                        };
                        if let Some(f) = cur.as_mut() {
                            f.blocks.push(b);
                        }
                    }
                }
                op::FUNCTION_END => {
                    if let Some(mut f) = cur.take() {
                        f.end = i;
                        funcs.push(f);
                    }
                }
                _ => {}
            }
        }
        Index {
            ty,
            result_ty,
            def,
            funcs,
        }
    }

    fn ty_of(&self, type_id: u32) -> Ty {
        self.ty.get(type_id as usize).copied().unwrap_or_default()
    }

    /// Type kind of the value `id`.
    fn val_ty(&self, id: u32) -> Ty {
        self.ty_of(self.result_ty.get(id as usize).copied().unwrap_or(0))
    }

    /// Storage class of a pointer value.
    pub fn ptr_sc(&self, id: u32) -> Option<u32> {
        match self.val_ty(id) {
            Ty::Pointer(s, _) => Some(s),
            _ => None,
        }
    }

    pub fn def_inst<'a>(&self, m: &'a Module, id: u32) -> Option<&'a crate::spirv::Inst> {
        let d = *self.def.get(id as usize)?;
        if d == NONE { None } else { m.insts.get(d) }
    }

    fn is_int64(&self, type_id: u32) -> bool {
        match self.ty_of(type_id) {
            Ty::Int(64) => true,
            Ty::Vector(c, _) => matches!(self.ty_of(c), Ty::Int(64)),
            _ => false,
        }
    }

    /// Is `f` the page-table helper: `(u64) -> u64`, loads a u64 from a storage buffer.
    pub fn is_pt_helper(&self, m: &Module, f: &Func) -> bool {
        if !matches!(self.ty_of(f.ret_ty), Ty::Int(64)) || f.params.len() != 1 {
            return false;
        }
        if !matches!(self.val_ty(f.params[0]), Ty::Int(64)) {
            return false;
        }
        m.insts[f.start..=f.end].iter().any(|i| {
            i.op == op::LOAD
                && matches!(self.ty_of(i.at(0)), Ty::Int(64))
                && self.ptr_sc(i.at(2)) == Some(sc::STORAGE_BUFFER)
        })
    }

    /// Loop depth per block of a function (natural loops of the structured back edges).
    pub fn loop_depths(f: &Func) -> Vec<u32> {
        let pos: std::collections::HashMap<u32, usize> = f
            .blocks
            .iter()
            .enumerate()
            .map(|(i, b)| (b.label, i))
            .collect();
        let mut preds: Vec<Vec<usize>> = vec![Vec::new(); f.blocks.len()];
        for (i, b) in f.blocks.iter().enumerate() {
            for s in &b.succ {
                if let Some(&j) = pos.get(s) {
                    preds[j].push(i);
                }
            }
        }
        let mut depth = vec![0u32; f.blocks.len()];
        for (h, b) in f.blocks.iter().enumerate() {
            let Some((_merge, cont)) = b.loop_merge else {
                continue;
            };
            let Some(&c) = pos.get(&cont) else { continue };
            let mut seen = vec![false; f.blocks.len()];
            seen[h] = true;
            let mut stack = vec![c];
            while let Some(x) = stack.pop() {
                if seen[x] {
                    continue;
                }
                seen[x] = true;
                stack.extend(preds[x].iter().copied());
            }
            for (i, s) in seen.iter().enumerate() {
                if *s {
                    depth[i] += 1;
                }
            }
        }
        depth
    }
}

/// Is the instruction one that reads or writes memory through a pointer operand; returns the
/// pointer operand.
fn mem_pointer(i: &crate::spirv::Inst) -> Option<u32> {
    match i.op {
        op::LOAD => Some(i.at(2)),
        op::STORE => Some(i.at(0)),
        op::ATOMIC_LOAD..=op::ATOMIC_XOR => Some(if i.op == 228 { i.at(0) } else { i.at(2) }),
        op::ATOMIC_F_ADD_EXT | op::ATOMIC_F_MIN_EXT | op::ATOMIC_F_MAX_EXT => Some(i.at(2)),
        _ => None,
    }
}

/// Classification of a conditional branch that guards a single buffer access.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GuardKind {
    /// Unsigned / signed range compare (descriptor buffer bounds).
    Bounds,
    /// Pointer-is-not-null compare (page-table result).
    Null,
    /// Any other condition.
    Other,
}

/// Finds guarded single accesses: (instruction index of the OpBranchConditional, kind, block idx).
pub(crate) fn find_guards(m: &Module, ix: &Index, f: &Func) -> Vec<(usize, GuardKind, usize)> {
    let pos: std::collections::HashMap<u32, usize> = f
        .blocks
        .iter()
        .enumerate()
        .map(|(i, b)| (b.label, i))
        .collect();
    let mut out = Vec::new();
    for (bi, b) in f.blocks.iter().enumerate() {
        let term = &m.insts[b.end];
        if term.op != op::BRANCH_CONDITIONAL {
            continue;
        }
        let (c, t, e) = (term.at(0), term.at(1), term.at(2));
        let Some(&ti) = pos.get(&t) else { continue };
        let tb = &f.blocks[ti];
        let tterm = &m.insts[tb.end];
        if tterm.op != op::BRANCH || tterm.at(0) != e {
            continue;
        }
        let body = &m.insts[tb.start + 1..tb.end];
        if body.len() > 6 {
            continue;
        }
        let mut accesses = 0;
        let mut buffer_access = false;
        for i in body {
            if let Some(p) = mem_pointer(i) {
                accesses += 1;
                let s = ix.ptr_sc(p);
                buffer_access |=
                    s == Some(sc::STORAGE_BUFFER) || s == Some(sc::PHYSICAL_STORAGE_BUFFER);
            }
        }
        if accesses != 1 || !buffer_access {
            continue;
        }
        let kind = match ix.def_inst(m, c) {
            Some(d) if matches!(d.op, op::U_LESS_THAN | 177 | 178 | 179) => GuardKind::Bounds,
            Some(d)
                if d.op == 171
                    && ix.is_int64(ix.result_ty.get(d.at(2) as usize).copied().unwrap_or(0)) =>
            {
                GuardKind::Null
            }
            _ => GuardKind::Other,
        };
        out.push((m.insts.len().min(b.end), kind, bi));
    }
    out
}

fn is_float_min_const(m: &Module, ix: &Index, id: u32) -> bool {
    match ix.def_inst(m, id) {
        Some(d) if d.op == op::CONSTANT => {
            matches!(ix.ty_of(d.at(0)), Ty::Float(32)) && d.at(2) == 0x0080_0000
        }
        _ => false,
    }
}

/// Counts constructs of one module.
pub fn analyze(m: &Module) -> Result<ModuleStats> {
    let ix = Index::build(m);
    let mut s = ModuleStats {
        words: m.to_words().len() as u64,
        insts_total: m.insts.len() as u64,
        functions: ix.funcs.len() as u64,
        ..Default::default()
    };
    for inst in &m.insts {
        if inst.op == op::DECORATE {
            match inst.at(1) {
                deco::COHERENT => s.coherent_decorations += 1,
                deco::VOLATILE => s.volatile_decorations += 1,
                _ => {}
            }
        } else if inst.op == op::MEMBER_DECORATE {
            match inst.at(2) {
                deco::COHERENT => s.coherent_decorations += 1,
                deco::VOLATILE => s.volatile_decorations += 1,
                _ => {}
            }
        }
    }
    // Ops per function (for inlining) and the helper set.
    let mut fn_ops: std::collections::HashMap<u32, u64> = std::collections::HashMap::new();
    let mut helpers = std::collections::HashSet::new();
    for f in &ix.funcs {
        let n = m.insts[f.start..=f.end]
            .iter()
            .filter(|i| counts_as_op(i.op))
            .count() as u64;
        fn_ops.insert(f.id, n);
        if ix.is_pt_helper(m, f) {
            helpers.insert(f.id);
            s.pt_helper_ops += n;
        }
    }
    for f in &ix.funcs {
        let in_helper = helpers.contains(&f.id);
        let depths = Index::loop_depths(f);
        for (bi, b) in f.blocks.iter().enumerate() {
            let d = depths[bi] as u64;
            if b.loop_merge.is_some() {
                s.loops += 1;
            }
            s.max_loop_depth = s.max_loop_depth.max(d);
            for inst in &m.insts[b.start..=b.end] {
                count_inst(m, &ix, inst, d, in_helper, &helpers, &fn_ops, &mut s);
            }
        }
        for (_, kind, bi) in find_guards(m, &ix, f) {
            match kind {
                GuardKind::Bounds => s.guard_bounds += 1,
                GuardKind::Null => s.guard_null += 1,
                GuardKind::Other => s.guard_other += 1,
            }
            if depths[bi] > 0 {
                s.guards_in_loops += 1;
            }
        }
    }
    s.ops_inlined = s.ops;
    for f in &ix.funcs {
        for inst in &m.insts[f.start..=f.end] {
            if inst.op == op::FUNCTION_CALL {
                s.ops_inlined += fn_ops.get(&inst.at(2)).copied().unwrap_or(0);
            }
        }
    }
    // the callee bodies themselves are not executed on their own
    s.ops_inlined = s.ops_inlined.saturating_sub(
        ix.funcs
            .iter()
            .filter(|f| f.id != entry_function(m))
            .map(|f| fn_ops[&f.id])
            .sum(),
    );
    Ok(s)
}

fn entry_function(m: &Module) -> u32 {
    m.insts
        .iter()
        .find(|i| i.op == 15)
        .map(|i| i.at(1))
        .unwrap_or(0)
}

fn counts_as_op(opc: u16) -> bool {
    !matches!(
        opc,
        op::LABEL
            | op::SELECTION_MERGE
            | op::LOOP_MERGE
            | op::FUNCTION
            | op::FUNCTION_PARAMETER
            | op::FUNCTION_END
    )
}

#[allow(clippy::too_many_arguments)]
fn count_inst(
    m: &Module,
    ix: &Index,
    inst: &crate::spirv::Inst,
    depth: u64,
    in_helper: bool,
    helpers: &std::collections::HashSet<u32>,
    fn_ops: &std::collections::HashMap<u32, u64>,
    s: &mut ModuleStats,
) {
    let _ = fn_ops;
    if !counts_as_op(inst.op) {
        return;
    }
    s.ops += 1;
    if depth > 0 {
        s.ops_in_loops += 1;
    }
    if has_result_type(inst.op) && inst.w.len() >= 2 && ix.is_int64(inst.at(0)) {
        s.int64_ops += 1;
    }
    let opc = inst.op;
    match opc {
        op::LOAD => {
            let mask = inst.at(3);
            if inst.w.len() > 3 && mask & 1 != 0 {
                s.volatile_accesses += 1;
            }
            match ix.ptr_sc(inst.at(2)) {
                Some(sc::STORAGE_BUFFER) => s.loads_sb += 1,
                Some(sc::PHYSICAL_STORAGE_BUFFER) => s.loads_psb += 1,
                Some(sc::PUSH_CONSTANT) => s.loads_push += 1,
                Some(sc::UNIFORM) => s.loads_uniform += 1,
                Some(sc::INPUT) | Some(sc::OUTPUT) => s.loads_io += 1,
                Some(sc::WORKGROUP) => s.loads_wg += 1,
                Some(sc::FUNCTION) | Some(sc::PRIVATE) => s.loads_local += 1,
                _ => {}
            }
        }
        op::STORE => {
            if inst.w.len() > 2 && inst.at(2) & 1 != 0 {
                s.volatile_accesses += 1;
            }
            match ix.ptr_sc(inst.at(0)) {
                Some(sc::STORAGE_BUFFER) => s.stores_sb += 1,
                Some(sc::PHYSICAL_STORAGE_BUFFER) => s.stores_psb += 1,
                Some(sc::OUTPUT) => s.stores_io += 1,
                Some(sc::WORKGROUP) => s.stores_wg += 1,
                Some(sc::FUNCTION) | Some(sc::PRIVATE) => s.stores_local += 1,
                _ => {}
            }
        }
        op::ACCESS_CHAIN | op::IN_BOUNDS_ACCESS_CHAIN | op::PTR_ACCESS_CHAIN => {
            s.access_chains += 1
        }
        op::CONVERT_U_TO_PTR => s.u_to_ptr += 1,
        op::ATOMIC_LOAD..=op::ATOMIC_XOR
        | op::ATOMIC_F_ADD_EXT
        | op::ATOMIC_F_MIN_EXT
        | op::ATOMIC_F_MAX_EXT => {
            s.atomics += 1;
            let p = mem_pointer(inst).unwrap_or(0);
            match ix.ptr_sc(p) {
                Some(sc::STORAGE_BUFFER) | Some(sc::PHYSICAL_STORAGE_BUFFER) => {
                    s.atomics_buffer += 1
                }
                Some(sc::WORKGROUP) => s.atomics_wg += 1,
                Some(sc::IMAGE) => s.atomics_image += 1,
                _ => {}
            }
            if opc == op::ATOMIC_OR {
                let is_bit = matches!(ix.def_inst(m, inst.at(5)), Some(d) if d.op == 196);
                if is_bit {
                    s.bitmap_atomic_or += 1;
                    if in_helper {
                        s.bitmap_atomic_or_in_helper += 1;
                    }
                }
            }
        }
        op::FUNCTION_CALL => {
            s.calls += 1;
            if depth > 0 {
                s.calls_in_loops += 1;
            }
            if helpers.contains(&inst.at(2)) {
                s.pt_helper_calls += 1;
                if depth > 0 {
                    s.pt_helper_calls_in_loops += 1;
                }
            }
        }
        op::BRANCH_CONDITIONAL => s.branch_cond += 1,
        op::SWITCH => s.switches += 1,
        op::SELECT => s.selects += 1,
        op::PHI => s.phis += 1,
        op::F_ORD_LESS_THAN => {
            s.cmp_logic += 1;
            let abs_arg = matches!(ix.def_inst(m, inst.at(2)), Some(d) if d.op == op::EXT_INST && d.at(3) == 4);
            if abs_arg && is_float_min_const(m, ix, inst.at(3)) {
                s.denorm_flush += 1;
            }
        }
        op::IS_NAN | op::IS_INF => s.nan_inf_checks += 1,
        op::IMAGE_SAMPLE_IMPLICIT_LOD..=op::IMAGE_SAMPLE_PROJ_DREF_EXPLICIT_LOD
        | op::IMAGE_SPARSE_SAMPLE_IMPLICIT_LOD..=312 => {
            s.image_sample += 1;
            if matches!(opc, 87 | 89 | 91 | 93 | 305 | 307 | 309 | 311) {
                s.image_sample_implicit += 1;
            }
        }
        op::IMAGE_FETCH | 313 => s.image_fetch += 1,
        op::IMAGE_GATHER | op::IMAGE_DREF_GATHER | 314 | 315 => s.image_gather += 1,
        op::IMAGE_READ | op::IMAGE_SPARSE_READ => s.image_read += 1,
        op::IMAGE_WRITE => s.image_write += 1,
        op::IMAGE_QUERY_FORMAT..=op::IMAGE_QUERY_SAMPLES => s.image_query += 1,
        op::S_NEGATE
        | op::I_ADD
        | 130
        | 132
        | 134
        | 135
        | 137
        | 138
        | 139
        | 194..=205
        | 149..=152 => s.i_alu += 1,
        op::F_NEGATE | 129 | 131 | 133 | 136 | 140 | op::F_MOD | 142..=148 => s.f_alu += 1,
        op::LOGICAL_EQUAL..=op::LOGICAL_NOT
        | 153..=155
        | 158..=163
        | op::I_EQUAL..=op::F_UNORD_GREATER_THAN_EQUAL => s.cmp_logic += 1,
        op::CONVERT_F_TO_U..=op::BITCAST => s.convert_bitcast += 1,
        op::VECTOR_EXTRACT_DYNAMIC..=op::COPY_OBJECT => s.composite += 1,
        op::EXT_INST => s.ext_inst += 1,
        op::GROUP_NON_UNIFORM_SHUFFLE..=348 => s.sg_shuffle += 1,
        op::GROUP_NON_UNIFORM_BALLOT..=344 => s.sg_ballot += 1,
        365 | op::GROUP_NON_UNIFORM_QUAD_SWAP => s.sg_quad += 1,
        op::GROUP_NON_UNIFORM_ELECT..=338 | 349..=364 => s.sg_other += 1,
        op::DPDX..=op::FWIDTH_COARSE => s.derivatives += 1,
        op::KILL | op::TERMINATE_INVOCATION | op::DEMOTE_TO_HELPER => s.kills += 1,
        op::CONTROL_BARRIER | op::MEMORY_BARRIER => s.barriers += 1,
        op::RAY_QUERY_FIRST..=op::RAY_QUERY_LAST | 6016..=6034 => s.ray_query += 1,
        _ => {}
    }
    if depth > 0
        && matches!(opc, op::IMAGE_SAMPLE_IMPLICIT_LOD..=op::IMAGE_WRITE | op::IMAGE_SPARSE_SAMPLE_IMPLICIT_LOD..=op::IMAGE_SPARSE_READ)
    {
        s.image_ops_in_loops += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spirv::MAGIC;

    /// Arbitrary instruction streams (structurally valid word counts, random opcodes and
    /// operands) never panic the analyser, the reflection or the rewrites.
    #[test]
    fn random_streams_do_not_panic() {
        let mut x: u64 = 0x9e37_79b9_7f4a_7c15;
        let mut next = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        let ops: [u16; 24] = [19, 20, 21, 22, 32, 33, 43, 54, 55, 56, 57, 59, 61, 62, 65, 71, 184, 241, 245, 246, 247, 248, 249, 250];
        for _ in 0..300 {
            let mut words = vec![MAGIC, 0x0001_0300, 0, 64, 0];
            for _ in 0..(next() % 200) {
                let op = ops[(next() % ops.len() as u64) as usize];
                let n = 1 + (next() % 6) as u32;
                words.push(((n + 1) << 16) | op as u32);
                for _ in 0..n {
                    words.push((next() % 80) as u32);
                }
            }
            let m = Module::parse(&words).unwrap();
            let _ = analyze(&m).unwrap();
            let _ = crate::reflect::reflect(&m);
            let v = crate::rewrite::Variant {
                direct_pointers: true,
                drop_null_guards: true,
                drop_bounds_guards: true,
                drop_denorm_flush: true,
                readonly_buffers: true,
            };
            let _ = crate::rewrite::apply(&m, v).unwrap();
        }
    }
}
