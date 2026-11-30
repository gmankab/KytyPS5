//! Mesh output clamp: no translated mesh module may announce more vertices or primitives than
//! it declares, whatever its inputs.
//!
//! Translated mesh modules compute the counts of `OpSetMeshOutputsEXT` from guest data (the
//! guest's `GS_ALLOC_REQ` message: vertices = meshlets in the group x the meshlet's vertex
//! count, the meshlets in the group = min(visible count, group start + per group) - group
//! start). With inputs that are not the guest's (a visible count from a producer that did not
//! run, or that ran with other inputs than the indirect launch) the subtraction wraps and the
//! counts are garbage up to 1023 / 2047, far above the module's `OutputVertices` /
//! `OutputPrimitivesEXT` (128). The Vulkan spec makes that undefined behaviour; on the test
//! card the job never completes and the reset can take the desktop with it (gold-1b frame 0,
//! 2026-11-30 21:25 and 21:46). The loop cap does not help: there is no loop.
//!
//! [`clamp`] is a SPIR-V to SPIR-V pass: before every `OpSetMeshOutputsEXT` each count becomes
//! `count < max ? count : max` (`OpULessThan` + `OpSelect`) with the module's declared maxima.
//! Counts within the maxima are unchanged, so a module run on the guest's inputs computes
//! exactly what it did before. A module the pass cannot clamp (no declared maximum, a count
//! that is no 32-bit integer) is an error: the caller refuses it.

use std::borrow::Cow;
use std::collections::HashMap;

const OP_TYPE_BOOL: u32 = 20;
const OP_TYPE_INT: u32 = 21;
const OP_CONSTANT: u32 = 43;
const OP_FUNCTION: u32 = 54;
const OP_FUNCTION_PARAMETER: u32 = 55;
const OP_EXECUTION_MODE: u32 = 16;
const OP_SELECT: u32 = 169;
const OP_ULESS_THAN: u32 = 176;
const OP_SET_MESH_OUTPUTS: u32 = 5295;
const MODE_OUTPUT_VERTICES: u32 = 26;
const MODE_OUTPUT_PRIMITIVES: u32 = 5270;

#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum ClampError {
    #[error("malformed SPIR-V: {0}")]
    Malformed(&'static str),
    #[error("OpSetMeshOutputsEXT without a declared OutputVertices / OutputPrimitivesEXT")]
    NoMaximum,
    #[error("mesh output count %{0} is no 32-bit integer")]
    CountType(u32),
}

/// What [`clamp`] did.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ClampStats {
    /// `OpSetMeshOutputsEXT` instructions clamped.
    pub clamped: u32,
    /// The declared maxima (vertices, primitives).
    pub max: (u32, u32),
}

fn inst(w: &[u32], at: usize) -> Result<(u32, usize), ClampError> {
    let x = *w.get(at).ok_or(ClampError::Malformed("truncated"))?;
    let n = (x >> 16) as usize;
    if n == 0 || at + n > w.len() {
        return Err(ClampError::Malformed("instruction length"));
    }
    Ok((x & 0xffff, n))
}

fn word(opcode: u32, operands: &[u32], out: &mut Vec<u32>) {
    out.push(((operands.len() as u32 + 1) << 16) | opcode);
    out.extend_from_slice(operands);
}

/// Clamps the counts of every `OpSetMeshOutputsEXT` of `w` to the module's declared maxima.
/// A module without the instruction comes back borrowed and unchanged.
pub fn clamp(w: &[u32]) -> Result<(Cow<'_, [u32]>, ClampStats), ClampError> {
    if w.len() < 5 || w[0] != 0x0723_0203 {
        return Err(ClampError::Malformed("header"));
    }
    // One pass over the module: the sites, the maxima, the 32-bit int types, the bool type,
    // the 32-bit constants, result types, and where the functions start.
    let (mut max_v, mut max_p) = (None::<u32>, None::<u32>);
    let mut sites = Vec::new();
    let mut int32: HashMap<u32, ()> = HashMap::new();
    let mut boolean = None;
    let mut consts: HashMap<(u32, u32), u32> = HashMap::new();
    let mut result_type: HashMap<u32, u32> = HashMap::new();
    let mut functions_at = None;
    let mut at = 5;
    while at < w.len() {
        let (o, n) = inst(w, at)?;
        let ops = &w[at + 1..at + n];
        match o {
            OP_EXECUTION_MODE if ops.len() >= 3 => {
                // Several mesh entry points: the smallest maximum covers all of them.
                let keep = |m: &mut Option<u32>, v: u32| *m = Some(m.map_or(v, |x: u32| x.min(v)));
                match ops[1] {
                    MODE_OUTPUT_VERTICES => keep(&mut max_v, ops[2]),
                    MODE_OUTPUT_PRIMITIVES => keep(&mut max_p, ops[2]),
                    _ => {}
                }
            }
            OP_TYPE_INT if ops.len() >= 2 && ops[1] == 32 => {
                int32.insert(ops[0], ());
            }
            OP_TYPE_BOOL if !ops.is_empty() => boolean = boolean.or(Some(ops[0])),
            OP_CONSTANT if ops.len() == 3 => {
                consts.entry((ops[0], ops[2])).or_insert(ops[1]);
                result_type.insert(ops[1], ops[0]);
            }
            OP_FUNCTION => {
                functions_at.get_or_insert(at);
            }
            OP_SET_MESH_OUTPUTS if ops.len() == 2 => sites.push(at),
            _ => {
                // Inside functions every value instruction is [type, result, ..]; parameters
                // too. Only those are looked up (the counts are values).
                if functions_at.is_some() && ops.len() >= 2 && (o == OP_FUNCTION_PARAMETER || o > OP_FUNCTION) {
                    result_type.entry(ops[1]).or_insert(ops[0]);
                }
            }
        }
        at += n;
    }
    if sites.is_empty() {
        return Ok((Cow::Borrowed(w), ClampStats::default()));
    }
    let (Some(max_v), Some(max_p)) = (max_v, max_p) else {
        return Err(ClampError::NoMaximum);
    };
    let functions_at = functions_at.ok_or(ClampError::Malformed("OpSetMeshOutputsEXT outside a function"))?;
    let mut bound = w[3];
    let mut fresh = || {
        let id = bound;
        bound += 1;
        id
    };
    // Declarations the clamps need that the module lacks: appended to the global section.
    let mut decls = Vec::new();
    let bool_t = match boolean {
        Some(b) => b,
        None => {
            let b = fresh();
            word(OP_TYPE_BOOL, &[b], &mut decls);
            b
        }
    };
    let mut constant = |ty: u32, v: u32, decls: &mut Vec<u32>, fresh: &mut dyn FnMut() -> u32| {
        *consts.entry((ty, v)).or_insert_with(|| {
            let id = fresh();
            word(OP_CONSTANT, &[ty, id, v], decls);
            id
        })
    };
    // Per site: the replacement instruction sequence.
    let mut patches: Vec<(usize, Vec<u32>)> = Vec::new();
    for &s in &sites {
        let (counts, maxima) = ([w[s + 1], w[s + 2]], [max_v, max_p]);
        let mut seq = Vec::new();
        let mut out = [0u32; 2];
        for k in 0..2 {
            let ty = *result_type.get(&counts[k]).ok_or(ClampError::CountType(counts[k]))?;
            if !int32.contains_key(&ty) {
                return Err(ClampError::CountType(counts[k]));
            }
            let c = constant(ty, maxima[k], &mut decls, &mut fresh);
            let (lt, sel) = (fresh(), fresh());
            word(OP_ULESS_THAN, &[bool_t, lt, counts[k], c], &mut seq);
            word(OP_SELECT, &[ty, sel, lt, counts[k], c], &mut seq);
            out[k] = sel;
        }
        word(OP_SET_MESH_OUTPUTS, &out, &mut seq);
        patches.push((s, seq));
    }
    let mut o = Vec::with_capacity(w.len() + decls.len() + patches.iter().map(|p| p.1.len()).sum::<usize>());
    o.extend_from_slice(&w[..functions_at]);
    o.extend_from_slice(&decls);
    let mut from = functions_at;
    for (s, seq) in &patches {
        o.extend_from_slice(&w[from..*s]);
        o.extend_from_slice(seq);
        from = s + 3;
    }
    o.extend_from_slice(&w[from..]);
    o[3] = bound;
    Ok((
        Cow::Owned(o),
        ClampStats {
            clamped: sites.len() as u32,
            max: (max_v, max_p),
        },
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A minimal mesh module: `OpSetMeshOutputsEXT %v %p` with the counts loaded from a
    /// workgroup array (as the translator emits them), maxima 128 / 64.
    fn module(with_bool: bool) -> Vec<u32> {
        let mut w = vec![0x0723_0203, 0x0001_0600, 0, 40, 0];
        let p = |o: u32, ops: &[u32], w: &mut Vec<u32>| word(o, ops, w);
        p(17, &[1], &mut w); // OpCapability Shader
        p(17, &[5283], &mut w); // OpCapability MeshShadingEXT
        let mut ext: Vec<u32> = b"SPV_EXT_mesh_shader\0"
            .chunks(4)
            .map(|c| c.iter().rev().fold(0u32, |a, &b| (a << 8) | u32::from(b)))
            .collect();
        if ext.last().is_some_and(|&x| x >> 24 != 0) {
            ext.push(0);
        }
        p(10, &ext, &mut w); // OpExtension
        p(14, &[0, 1], &mut w); // OpMemoryModel Logical GLSL450
        p(15, &[5365, 1, 0x6e69_616d, 0, 8], &mut w); // OpEntryPoint MeshEXT %1 "main" %8
        p(OP_EXECUTION_MODE, &[1, 17, 1, 1, 1], &mut w); // LocalSize 1 1 1
        p(OP_EXECUTION_MODE, &[1, 5298], &mut w); // OutputTrianglesEXT
        p(OP_EXECUTION_MODE, &[1, MODE_OUTPUT_VERTICES, 128], &mut w);
        p(OP_EXECUTION_MODE, &[1, MODE_OUTPUT_PRIMITIVES, 64], &mut w);
        p(19, &[2], &mut w); // %2 void
        p(33, &[3, 2], &mut w); // %3 fn void
        p(OP_TYPE_INT, &[4, 32, 0], &mut w); // %4 uint
        if with_bool {
            p(OP_TYPE_BOOL, &[5], &mut w);
        }
        p(OP_CONSTANT, &[4, 6, 128], &mut w);
        p(32, &[7, 4, 4], &mut w); // %7 ptr Workgroup uint
        p(59, &[7, 8, 4], &mut w); // %8 var Workgroup
        p(OP_FUNCTION, &[2, 1, 0, 3], &mut w);
        p(248, &[9], &mut w); // label
        p(61, &[4, 10, 8], &mut w); // %10 = load
        p(61, &[4, 11, 8], &mut w); // %11 = load
        p(OP_SET_MESH_OUTPUTS, &[10, 11], &mut w);
        p(253, &[], &mut w); // return
        p(56, &[], &mut w); // function end
        w
    }

    fn find(w: &[u32], opcode: u32) -> Vec<Vec<u32>> {
        let mut v = Vec::new();
        let mut at = 5;
        while at < w.len() {
            let (o, n) = inst(w, at).unwrap();
            if o == opcode {
                v.push(w[at + 1..at + n].to_vec());
            }
            at += n;
        }
        v
    }

    #[test]
    fn counts_are_clamped_to_the_declared_maxima() {
        for with_bool in [true, false] {
            let m = module(with_bool);
            let (out, st) = clamp(&m).unwrap();
            assert_eq!(st, ClampStats { clamped: 1, max: (128, 64) });
            let set = find(&out, OP_SET_MESH_OUTPUTS);
            assert_eq!(set.len(), 1);
            let sel = find(&out, OP_SELECT);
            let lt = find(&out, OP_ULESS_THAN);
            assert_eq!((sel.len(), lt.len()), (2, 2));
            // The new counts are the selects, each `count < max ? count : max`.
            assert_eq!(set[0], vec![sel[0][1], sel[1][1]]);
            let consts = find(&out, OP_CONSTANT);
            let value = |id: u32| consts.iter().find(|c| c[1] == id).map(|c| c[2]);
            assert_eq!((sel[0][2], sel[0][3], value(sel[0][4])), (lt[0][1], 10, Some(128)));
            assert_eq!((sel[1][2], sel[1][3], value(sel[1][4])), (lt[1][1], 11, Some(64)));
            // The existing 128 constant is reused; one bool type; ids below the new bound.
            assert_eq!(consts.len(), 2);
            assert_eq!(find(&out, OP_TYPE_BOOL).len(), 1);
            assert!(out[3] > m[3]);
            let all_ids = sel.iter().chain(lt.iter()).map(|s| s[1]);
            assert!(all_ids.into_iter().all(|id| id < out[3]));
        }
    }

    #[test]
    fn modules_without_mesh_outputs_are_unchanged() {
        let mut m = module(true);
        // No OpSetMeshOutputsEXT: drop the module's function.
        let f = m.iter().position(|&x| x & 0xffff == OP_FUNCTION && x >> 16 == 5).unwrap();
        m.truncate(f);
        let (out, st) = clamp(&m).unwrap();
        assert!(matches!(out, Cow::Borrowed(_)));
        assert_eq!(st, ClampStats::default());
    }

    #[test]
    fn a_module_without_maxima_is_refused() {
        let m: Vec<u32> = module(true);
        // Remove both execution modes.
        let mut w = m[..5].to_vec();
        let mut at = 5;
        while at < m.len() {
            let (o, n) = inst(&m, at).unwrap();
            if o != OP_EXECUTION_MODE {
                w.extend_from_slice(&m[at..at + n]);
            }
            at += n;
        }
        assert_eq!(clamp(&w).unwrap_err(), ClampError::NoMaximum);
    }

    #[test]
    fn spirv_val_accepts_the_output_when_available() {
        // spirv-val on the clamped module (skipped without the tool).
        let m = module(false);
        let (out, _) = clamp(&m).unwrap();
        let dir = std::env::temp_dir().join(format!("psvi-mesh-clamp-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let f = dir.join("m.spv");
        let bytes: Vec<u8> = out.iter().flat_map(|x| x.to_le_bytes()).collect();
        std::fs::write(&f, bytes).unwrap();
        match std::process::Command::new("spirv-val").arg("--target-env").arg("vulkan1.3").arg(&f).output() {
            Ok(r) => assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr)),
            Err(_) => eprintln!("spirv-val not found: skipped"),
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Real data (skipped unless `PSVI_MESH_CLAMP_SPV_DIR` names a directory of `.spv` mesh
    /// modules, e.g. `shc-mesh --dump`): each module through the loop fuel pass and the clamp,
    /// every `OpSetMeshOutputsEXT` clamped, spirv-val clean.
    #[test]
    fn store_mesh_modules_clamp_and_validate() {
        let Some(dir) = std::env::var_os("PSVI_MESH_CLAMP_SPV_DIR") else {
            eprintln!("PSVI_MESH_CLAMP_SPV_DIR unset: skipped");
            return;
        };
        let out_dir = std::env::temp_dir().join(format!("psvi-mesh-clamp-real-{}", std::process::id()));
        std::fs::create_dir_all(&out_dir).unwrap();
        let (mut n, mut clamped) = (0, 0);
        for e in std::fs::read_dir(dir).unwrap().flatten() {
            let path = e.path();
            if path.extension().is_none_or(|x| x != "spv") {
                continue;
            }
            let b = std::fs::read(&path).unwrap();
            let w: Vec<u32> = b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            let Ok((fueled, _)) = crate::fuel::apply(&w) else { continue };
            let (out, st) = clamp(&fueled).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
            n += 1;
            clamped += u32::from(st.clamped > 0);
            let f = out_dir.join("m.spv");
            std::fs::write(&f, out.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
            if let Ok(r) = std::process::Command::new("spirv-val").arg("--target-env").arg("vulkan1.3").arg(&f).output() {
                assert!(r.status.success(), "{}: {}", path.display(), String::from_utf8_lossy(&r.stderr));
            }
        }
        let _ = std::fs::remove_dir_all(&out_dir);
        eprintln!("{n} modules, {clamped} clamped");
        assert!(n == 0 || clamped > 0);
    }
}
