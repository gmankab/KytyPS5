//! Mesh/primitive stage: the recipe's mesh input info and the structural comparison of a mesh
//! module against the stored reference module (execution model, output topology, max
//! vertices/primitives, local size, outputs by location/built-in with types and per-primitive
//! decoration, built-ins written).

use std::collections::{BTreeMap, BTreeSet, HashMap};

/// `ShaderMeshInputInfo` as the recipe stores it inside the vertex input info (reference
/// shader.h:76-100; offsets of this build's 2112-byte `ShaderVertexInputInfo`, checked against
/// `logical_stage == Mesh`).
pub use psvi_shc::ir::MeshInputInfo as MeshInfo;

/// Structure of a mesh module as comparable values.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MeshStructure {
    /// OpEntryPoint execution model (5365 = MeshEXT)
    pub model: u32,
    /// output topology mode (27 points, 5269 lines, 5298 triangles), 0 if none
    pub topology: u32,
    pub max_vertices: u32,
    pub max_primitives: u32,
    pub local_size: [u32; 3],
    /// output key ("loc N" / "builtin N", "+prim" when per-primitive) -> type signature
    pub outputs: BTreeMap<String, String>,
    /// built-in outputs stored to
    pub builtins_written: BTreeSet<u32>,
}

impl MeshStructure {
    pub fn summary(&self) -> String {
        format!(
            "model {} topo {} v{} p{} ls{:?} outs [{}]",
            self.model,
            self.topology,
            self.max_vertices,
            self.max_primitives,
            self.local_size,
            self.outputs.iter().map(|(k, v)| format!("{k}:{v}")).collect::<Vec<_>>().join(" ")
        )
    }
}

/// Reads the mesh structure of a SPIR-V module.
pub fn structure(spv: &[u32]) -> MeshStructure {
    let mut s = MeshStructure::default();
    let mut deco: HashMap<u32, Vec<(u32, u32)>> = HashMap::new();
    let mut types: HashMap<u32, Vec<u32>> = HashMap::new();
    let mut consts: HashMap<u32, u32> = HashMap::new();
    let mut vars: Vec<(u32, u32, u32)> = Vec::new();
    let mut chains: HashMap<u32, u32> = HashMap::new(); // access-chain result -> base
    let mut stored: BTreeSet<u32> = BTreeSet::new();
    let mut i = 5;
    while i < spv.len() {
        let wc = (spv[i] >> 16) as usize;
        let op = spv[i] & 0xffff;
        if wc == 0 || i + wc > spv.len() {
            break;
        }
        let w = &spv[i..i + wc];
        match op {
            15 if wc >= 3 => s.model = w[1],
            16 if wc >= 3 => match w[2] {
                17 if wc >= 6 => s.local_size = [w[3], w[4], w[5]],
                26 if wc >= 4 => s.max_vertices = w[3],
                5270 if wc >= 4 => s.max_primitives = w[3],
                27 | 5269 | 5298 => s.topology = w[2],
                _ => {}
            },
            71 if wc >= 3 => deco.entry(w[1]).or_default().push((w[2], *w.get(3).unwrap_or(&0))),
            19..=30 | 32 if wc >= 2 => {
                let mut v = vec![op];
                v.extend_from_slice(&w[2..]);
                types.insert(w[1], v);
            }
            43 if wc >= 4 => {
                consts.insert(w[2], w[3]);
            }
            59 if wc >= 4 => vars.push((w[2], w[1], w[3])),
            65 | 66 if wc >= 4 => {
                chains.insert(w[2], w[3]);
            }
            62 if wc >= 3 => {
                stored.insert(w[1]);
            }
            _ => {}
        }
        i += wc;
    }
    // LocalSizeId (mode 38) through constants
    let mut i = 5;
    while i < spv.len() {
        let wc = (spv[i] >> 16) as usize;
        if wc == 0 || i + wc > spv.len() {
            break;
        }
        if spv[i] & 0xffff == 331 && wc >= 6 && spv[i + 2] == 38 {
            for k in 0..3 {
                s.local_size[k] = consts.get(&spv[i + 3 + k]).copied().unwrap_or(0);
            }
        }
        i += wc;
    }
    fn sig(t: u32, types: &HashMap<u32, Vec<u32>>, consts: &HashMap<u32, u32>, depth: u32) -> String {
        if depth > 8 {
            return "?".into();
        }
        let Some(v) = types.get(&t) else { return "?".into() };
        let s = |x: u32| sig(x, types, consts, depth + 1);
        match v[0] {
            20 => "bool".into(),
            21 => format!("{}{}", if v.get(2) == Some(&1) { "i" } else { "u" }, v[1]),
            22 => format!("f{}", v[1]),
            23 => format!("vec{}<{}>", v[2], s(v[1])),
            28 => format!("{}[{}]", s(v[1]), consts.get(&v[2]).copied().unwrap_or(0)),
            30 => format!("struct{{{}}}", v[1..].iter().map(|&m| s(m)).collect::<Vec<_>>().join(",")),
            _ => "?".into(),
        }
    }
    let root = |mut p: u32| {
        for _ in 0..16 {
            match chains.get(&p) {
                Some(&b) => p = b,
                None => break,
            }
        }
        p
    };
    let written: BTreeSet<u32> = stored.iter().map(|&p| root(p)).collect();
    let get = |id: u32, d: u32| deco.get(&id).and_then(|v| v.iter().find(|x| x.0 == d)).map(|x| x.1);
    for (id, pty, sc) in vars {
        if sc != 3 {
            continue;
        }
        let pointee = types.get(&pty).and_then(|v| v.get(2)).copied().unwrap_or(0);
        let prim = deco.get(&id).is_some_and(|v| v.iter().any(|x| x.0 == 5271));
        let key = if let Some(b) = get(id, 11) {
            if written.contains(&id) {
                s.builtins_written.insert(b);
            }
            format!("builtin{b}")
        } else {
            format!("loc{}", get(id, 30).unwrap_or(u32::MAX))
        };
        s.outputs.insert(format!("{key}{}", if prim { "+prim" } else { "" }), sig(pointee, &types, &consts, 0));
    }
    s
}

/// First structural difference of our mesh module from the reference's, as a reason class.
pub fn structure_diff(ours: &MeshStructure, rf: &MeshStructure) -> Option<String> {
    if ours.model != rf.model {
        return Some(format!("execution model differs (ours {}, reference {})", ours.model, rf.model));
    }
    if ours.topology != rf.topology {
        return Some("output topology differs".into());
    }
    if ours.max_vertices != rf.max_vertices {
        return Some("max vertices differ".into());
    }
    if ours.max_primitives != rf.max_primitives {
        return Some("max primitives differ".into());
    }
    if ours.local_size != rf.local_size {
        return Some("local size differs".into());
    }
    for (k, v) in &rf.outputs {
        match ours.outputs.get(k) {
            None => return Some(format!("reference output {} missing", class(k))),
            Some(o) if o != v => return Some(format!("output {} type differs", class(k))),
            _ => {}
        }
    }
    if let Some(k) = ours.outputs.keys().find(|k| !rf.outputs.contains_key(*k)) {
        return Some(format!("output {} not in reference", class(k)));
    }
    if ours.builtins_written != rf.builtins_written {
        return Some("built-ins written differ".into());
    }
    None
}

fn class(k: &str) -> String {
    if k.starts_with("loc") { format!("location{}", if k.ends_with("+prim") { " per-primitive" } else { "" }) } else { k.to_string() }
}
