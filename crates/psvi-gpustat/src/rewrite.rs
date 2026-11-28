//! SPIR-V rewrite variants for A/B compile comparisons. They are NOT semantically equivalent:
//! they remove the emulation overhead so the driver's code size can be compared with and without
//! it (compile-only; never executed).

use crate::analyze::{GuardKind, Index, find_guards};
use crate::error::Result;
use crate::spirv::{Inst, Module, op};

/// Which overheads to remove.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Variant {
    /// Page-table helper returns its argument (guest address used as a direct device address).
    pub direct_pointers: bool,
    /// Guards of single page-table accesses (`ptr != 0`) always taken.
    pub drop_null_guards: bool,
    /// Bounds guards of single descriptor-buffer accesses always taken (robust buffer access).
    pub drop_bounds_guards: bool,
    /// Emulated flush-to-zero compares become false (native denorm mode).
    pub drop_denorm_flush: bool,
    /// Storage-buffer variables the module never writes get `NonWritable` (lets the driver use
    /// scalar loads for uniform reads). Legal: it only states what the module already does.
    pub readonly_buffers: bool,
}

impl Variant {
    /// Short name for file names and tables.
    pub fn name(&self) -> String {
        let mut parts = Vec::new();
        if self.direct_pointers {
            parts.push("ptr");
        }
        if self.drop_null_guards {
            parts.push("null");
        }
        if self.drop_bounds_guards {
            parts.push("bounds");
        }
        if self.drop_denorm_flush {
            parts.push("denorm");
        }
        if self.readonly_buffers {
            parts.push("ro");
        }
        if parts.is_empty() {
            "orig".into()
        } else {
            parts.join("+")
        }
    }
}

/// Counts of what a rewrite changed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RewriteReport {
    /// Helper bodies replaced.
    pub helpers: u32,
    /// Guards forced taken.
    pub guards: u32,
    /// Denorm compares replaced.
    pub denorm: u32,
    /// Variables marked NonWritable.
    pub readonly: u32,
}

fn find_or_add_bool_const(m: &mut Module, value: bool) -> Option<u32> {
    let want = if value {
        op::CONSTANT_TRUE
    } else {
        op::CONSTANT_FALSE
    };
    let bool_ty = m
        .insts
        .iter()
        .find(|i| i.op == op::TYPE_BOOL)
        .map(|i| i.at(0))?;
    if let Some(i) = m.insts.iter().find(|i| i.op == want && i.at(0) == bool_ty) {
        return Some(i.at(1));
    }
    let pos = m.insts.iter().position(|i| i.op == op::TYPE_BOOL)?;
    let id = m.fresh_id();
    m.insts.insert(
        pos + 1,
        Inst {
            op: want,
            w: vec![bool_ty, id],
        },
    );
    Some(id)
}

/// Applies a variant.
pub fn apply(src: &Module, v: Variant) -> Result<(Module, RewriteReport)> {
    let mut m = src.clone();
    let mut rep = RewriteReport::default();
    if v.drop_null_guards || v.drop_bounds_guards {
        let t = find_or_add_bool_const(&mut m, true);
        let ix = Index::build(&m);
        let mut edits = Vec::new();
        for f in &ix.funcs {
            for (term, kind, _) in find_guards(&m, &ix, f) {
                let hit = (kind == GuardKind::Null && v.drop_null_guards)
                    || (kind == GuardKind::Bounds && v.drop_bounds_guards);
                if hit {
                    edits.push(term);
                }
            }
        }
        if let Some(t) = t {
            for e in edits {
                if let Some(inst) = m.insts.get_mut(e) {
                    if inst.op == op::BRANCH_CONDITIONAL && !inst.w.is_empty() {
                        inst.w[0] = t;
                        rep.guards += 1;
                    }
                }
            }
        }
    }
    if v.drop_denorm_flush {
        let f = find_or_add_bool_const(&mut m, false);
        let ix = Index::build(&m);
        let mut edits = Vec::new();
        for (i, inst) in m.insts.iter().enumerate() {
            if inst.op != op::F_ORD_LESS_THAN {
                continue;
            }
            let abs = matches!(ix.def_inst(&m, inst.at(2)), Some(d) if d.op == op::EXT_INST && d.at(3) == 4);
            let fmin = matches!(ix.def_inst(&m, inst.at(3)), Some(d) if d.op == op::CONSTANT && d.at(2) == 0x0080_0000);
            if abs && fmin {
                edits.push(i);
            }
        }
        if let Some(f) = f {
            for e in edits {
                // OpFOrdLessThan %bool %id a b  ->  OpCopyObject %bool %id %false
                let inst = &mut m.insts[e];
                let (ty, id) = (inst.at(0), inst.at(1));
                *inst = Inst {
                    op: op::COPY_OBJECT,
                    w: vec![ty, id, f],
                };
                rep.denorm += 1;
            }
        }
    }
    if v.readonly_buffers {
        rep.readonly = mark_readonly(&mut m);
        rep.readonly += alias_readonly_elements(&mut m);
    }
    if v.direct_pointers {
        let ix = Index::build(&m);
        let helpers: Vec<(usize, usize, u32)> = ix
            .funcs
            .iter()
            .filter(|f| ix.is_pt_helper(&m, f))
            .map(|f| (f.start, f.end, f.params[0]))
            .collect();
        // Replace back to front so indices stay valid.
        for (start, end, param) in helpers.into_iter().rev() {
            let head: Vec<Inst> = m.insts[start..=end]
                .iter()
                .take_while(|i| i.op == op::FUNCTION || i.op == op::FUNCTION_PARAMETER)
                .cloned()
                .collect();
            let label = m.insts[start..=end]
                .iter()
                .find(|i| i.op == op::LABEL)
                .cloned();
            let Some(label) = label else { continue };
            let mut body = head;
            body.push(label);
            body.push(Inst {
                op: op::RETURN_VALUE,
                w: vec![param],
            });
            body.push(Inst {
                op: op::FUNCTION_END,
                w: vec![],
            });
            m.insts.splice(start..=end, body);
            rep.helpers += 1;
        }
        // Names of removed ids may remain in OpName; harmless. Decorations on removed ids
        // (NoContraction) would dangle: drop decorations whose target no longer exists.
        let ix = Index::build(&m);
        let defined = |id: u32| ix.def.get(id as usize).is_some_and(|d| *d != usize::MAX);
        m.insts.retain(|i| {
            if i.op == op::DECORATE || i.op == op::NAME {
                defined(i.at(0)) || is_global_target(i.at(0), src)
            } else {
                true
            }
        });
    }
    Ok((m, rep))
}

/// Adds `NonWritable` to storage-buffer variables without stores / atomics through them.
fn mark_readonly(m: &mut Module) -> u32 {
    use crate::spirv::sc;
    let ix = Index::build(m);
    let n = m.bound() as usize + 1;
    // root variable of every pointer id derived by access chains
    let mut root: Vec<u32> = (0..n as u32).collect();
    for i in &m.insts {
        if matches!(
            i.op,
            op::ACCESS_CHAIN | op::IN_BOUNDS_ACCESS_CHAIN | op::PTR_ACCESS_CHAIN | op::COPY_OBJECT
        ) {
            let (id, base) = (i.at(1) as usize, i.at(2) as usize);
            if id < n && base < n {
                root[id] = root[base];
            }
        }
    }
    let mut written = std::collections::HashSet::new();
    for i in &m.insts {
        let p = match i.op {
            op::STORE => Some(i.at(0)),
            228 => Some(i.at(0)),
            op::ATOMIC_LOAD..=op::ATOMIC_XOR
            | op::ATOMIC_F_ADD_EXT
            | op::ATOMIC_F_MIN_EXT
            | op::ATOMIC_F_MAX_EXT => Some(i.at(2)),
            op::FUNCTION_CALL => {
                // pointers passed to functions: be conservative
                for a in i.w.iter().skip(3) {
                    if let Some(r) = root.get(*a as usize) {
                        written.insert(*r);
                    }
                }
                None
            }
            _ => None,
        };
        if let Some(p) = p {
            if let Some(r) = root.get(p as usize) {
                written.insert(*r);
            }
        }
    }
    let already: std::collections::HashSet<u32> = m
        .insts
        .iter()
        .filter(|i| i.op == op::DECORATE && i.at(1) == 24)
        .map(|i| i.at(0))
        .collect();
    let vars: Vec<u32> = m
        .insts
        .iter()
        .filter(|i| i.op == op::VARIABLE && i.at(2) == sc::STORAGE_BUFFER)
        .map(|i| i.at(1))
        .filter(|v| {
            !written.contains(v)
                && !already.contains(v)
                && ix.ptr_sc(*v) == Some(sc::STORAGE_BUFFER)
        })
        .collect();
    let Some(pos) = m.insts.iter().position(|i| i.op == op::DECORATE) else {
        return 0;
    };
    for v in &vars {
        m.insts.insert(
            pos,
            Inst {
                op: op::DECORATE,
                w: vec![*v, 24],
            },
        );
    }
    vars.len() as u32
}

/// For descriptor-array storage-buffer variables (one binding holding many buffers), routes the
/// constant-index accesses of elements the module never writes through a `NonWritable` alias
/// variable on the same set/binding. Returns the number of aliased variables.
fn alias_readonly_elements(m: &mut Module) -> u32 {
    use crate::spirv::sc;
    use std::collections::{HashMap, HashSet};
    const DYN: u32 = u32::MAX;
    let consts: HashMap<u32, u32> = m
        .insts
        .iter()
        .filter(|i| i.op == op::CONSTANT)
        .map(|i| (i.at(1), i.at(2)))
        .collect();
    let const_val = |id: u32| consts.get(&id).copied();
    // descriptor-array storage-buffer variables
    let mut arrays: HashSet<u32> = HashSet::new();
    let mut var_ty: HashMap<u32, u32> = HashMap::new();
    let array_types: HashSet<u32> = m
        .insts
        .iter()
        .filter(|i| i.op == op::TYPE_ARRAY)
        .map(|i| i.at(0))
        .collect();
    let ptr_pointee: HashMap<u32, u32> = m
        .insts
        .iter()
        .filter(|i| i.op == op::TYPE_POINTER)
        .map(|i| (i.at(0), i.at(2)))
        .collect();
    for i in &m.insts {
        if i.op == op::VARIABLE && i.at(2) == sc::STORAGE_BUFFER {
            if let Some(pt) = ptr_pointee.get(&i.at(0)) {
                if array_types.contains(pt) {
                    arrays.insert(i.at(1));
                    var_ty.insert(i.at(1), i.at(0));
                }
            }
        }
    }
    if arrays.is_empty() {
        return 0;
    }
    // (root var, element) per pointer id
    let mut elem: HashMap<u32, (u32, u32)> = HashMap::new();
    for i in &m.insts {
        if matches!(
            i.op,
            op::ACCESS_CHAIN | op::IN_BOUNDS_ACCESS_CHAIN | op::COPY_OBJECT
        ) {
            let (id, base) = (i.at(1), i.at(2));
            if arrays.contains(&base) {
                let k = if i.op == op::COPY_OBJECT {
                    DYN
                } else {
                    const_val(i.at(3)).unwrap_or(DYN)
                };
                elem.insert(id, (base, k));
            } else if let Some(e) = elem.get(&base).copied() {
                elem.insert(id, e);
            }
        }
    }
    let mut written: HashMap<u32, HashSet<u32>> = HashMap::new();
    for i in &m.insts {
        let ptrs: Vec<u32> = match i.op {
            op::STORE | 228 => vec![i.at(0)],
            op::ATOMIC_LOAD..=op::ATOMIC_XOR
            | op::ATOMIC_F_ADD_EXT
            | op::ATOMIC_F_MIN_EXT
            | op::ATOMIC_F_MAX_EXT => {
                vec![i.at(2)]
            }
            op::FUNCTION_CALL => i.w.iter().skip(3).copied().collect(),
            op::PHI | op::SELECT => i.w.iter().skip(2).copied().collect(),
            _ => Vec::new(),
        };
        for p in ptrs {
            if arrays.contains(&p) {
                written.entry(p).or_default().insert(DYN);
            } else if let Some((v, k)) = elem.get(&p) {
                written.entry(*v).or_default().insert(*k);
            }
        }
    }
    let mut count = 0;
    let vars: Vec<u32> = arrays.iter().copied().collect();
    for var in vars {
        let w = written.get(&var).cloned().unwrap_or_default();
        if w.contains(&DYN) {
            continue;
        }
        // first-level chains on read-only constant elements
        let targets: Vec<usize> = m
            .insts
            .iter()
            .enumerate()
            .filter(|(_, i)| {
                matches!(i.op, op::ACCESS_CHAIN | op::IN_BOUNDS_ACCESS_CHAIN) && i.at(2) == var
            })
            .filter(|(_, i)| const_val(i.at(3)).is_some_and(|k| !w.contains(&k)))
            .map(|(n, _)| n)
            .collect();
        if targets.is_empty() || w.is_empty() {
            continue; // nothing to split (fully read-only arrays are handled by mark_readonly)
        }
        let alias = m.fresh_id();
        for t in &targets {
            m.insts[*t].w[2] = alias;
        }
        let Some(vpos) = m
            .insts
            .iter()
            .position(|i| i.op == op::VARIABLE && i.at(1) == var)
        else {
            continue;
        };
        m.insts.insert(
            vpos + 1,
            Inst {
                op: op::VARIABLE,
                w: vec![var_ty[&var], alias, sc::STORAGE_BUFFER],
            },
        );
        let decos: Vec<Inst> = m
            .insts
            .iter()
            .filter(|i| i.op == op::DECORATE && i.at(0) == var && matches!(i.at(1), 33 | 34))
            .map(|i| {
                let mut c = i.clone();
                c.w[0] = alias;
                c
            })
            .collect();
        if let Some(dpos) = m.insts.iter().position(|i| i.op == op::DECORATE) {
            m.insts.insert(
                dpos,
                Inst {
                    op: op::DECORATE,
                    w: vec![alias, 24],
                },
            );
            for d in decos {
                m.insts.insert(dpos, d);
            }
        }
        // SPIR-V >= 1.4 lists every global variable in the entry point interface
        if m.header[1] >= 0x0001_0400 {
            for i in m.insts.iter_mut().filter(|i| i.op == 15) {
                i.w.push(alias);
            }
        }
        count += 1;
    }
    count
}

fn is_global_target(id: u32, m: &Module) -> bool {
    // ids defined outside functions that Index does not track (types, variables are tracked;
    // this covers anything else such as ext-inst imports and the entry point function).
    m.insts.iter().any(|i| match i.op {
        11 => i.at(0) == id,
        op::FUNCTION => i.at(1) == id,
        _ => false,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn variant_names() {
        assert_eq!(Variant::default().name(), "orig");
        let v = Variant {
            direct_pointers: true,
            drop_null_guards: true,
            ..Default::default()
        };
        assert_eq!(v.name(), "ptr+null");
    }
}
