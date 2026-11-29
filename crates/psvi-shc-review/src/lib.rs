//! Shared helpers of the psvi-shc review harness: SPIR-V interface reflection and the
//! interface-equality comparison used by `shc-override` and `shc-meter`.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, HashMap};

pub fn le_u32(b: &[u8], off: usize) -> Option<u32> {
    b.get(off..off + 4).map(|s| u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

/// The interface of a SPIR-V module as comparable strings.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Interface {
    /// (set, binding) -> descriptor kind incl. array length
    pub descriptors: BTreeMap<(u32, u32), String>,
    /// push-constant block signature (members with offsets), empty if none
    pub push: Vec<String>,
    /// "in"/"out" + location or builtin -> type
    pub io: BTreeMap<String, String>,
}

pub fn interface(spv: &[u32]) -> Interface {
    let mut deco: HashMap<u32, Vec<(u32, u32)>> = HashMap::new();
    let mut member_off: HashMap<(u32, u32), u32> = HashMap::new();
    let mut types: HashMap<u32, Vec<u32>> = HashMap::new(); // id -> [opcode, operands after id]
    let mut consts: HashMap<u32, u32> = HashMap::new();
    let mut vars: Vec<(u32, u32, u32)> = Vec::new(); // (id, ptr type, storage class)
    let mut i = 5;
    while i < spv.len() {
        let wc = (spv[i] >> 16) as usize;
        let op = spv[i] & 0xffff;
        if wc == 0 || i + wc > spv.len() {
            break;
        }
        let w = &spv[i..i + wc];
        match op {
            71 if wc >= 3 => deco.entry(w[1]).or_default().push((w[2], *w.get(3).unwrap_or(&0))),
            72 if wc >= 5 && w[3] == 35 => {
                member_off.insert((w[1], w[2]), w[4]);
            }
            19..=30 | 32 if wc >= 2 => {
                let mut v = vec![op];
                v.extend_from_slice(&w[2..]);
                types.insert(w[1], v);
            }
            43 if wc >= 4 => {
                consts.insert(w[2], w[3]);
            }
            59 if wc >= 4 => vars.push((w[2], w[1], w[3])),
            _ => {}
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
            19 => "void".into(),
            20 => "bool".into(),
            21 => format!("{}{}", if v.get(2) == Some(&1) { "i" } else { "u" }, v[1]),
            22 => format!("f{}", v[1]),
            23 => format!("vec{}<{}>", v[2], s(v[1])),
            24 => format!("mat{}<{}>", v[2], s(v[1])),
            25 => format!(
                "image(dim{},depth{},arr{},ms{},sampled{},fmt{},{})",
                v[2], v[3], v[4], v[5], v[6], v[7], s(v[1])
            ),
            26 => "sampler".into(),
            27 => format!("sampledimage<{}>", s(v[1])),
            28 => format!("{}[{}]", s(v[1]), consts.get(&v[2]).copied().unwrap_or(0)),
            29 => format!("{}[]", s(v[1])),
            30 => format!("struct{{{}}}", v[1..].iter().map(|&m| s(m)).collect::<Vec<_>>().join(",")),
            32 => format!("ptr<{}>", s(v[2])),
            _ => "?".into(),
        }
    }
    let get = |id: u32, d: u32| deco.get(&id).and_then(|v| v.iter().find(|x| x.0 == d)).map(|x| x.1);
    let mut out = Interface::default();
    for (id, pty, sc) in vars {
        let pointee = types.get(&pty).and_then(|v| v.get(2)).copied().unwrap_or(0);
        match sc {
            0 | 2 | 12 => {
                let set = get(id, 34).unwrap_or(u32::MAX);
                let b = get(id, 33).unwrap_or(u32::MAX);
                let kind = format!("sc{}:{}", sc, sig(pointee, &types, &consts, 0));
                let e = out.descriptors.entry((set, b)).or_default();
                if !e.is_empty() {
                    e.push_str(" + "); // several variables on one binding (aliasing)
                }
                e.push_str(&kind);
            }
            9 => {
                // members with offsets
                if let Some(v) = types.get(&pointee) {
                    for (m, &mt) in v[1..].iter().enumerate() {
                        let off = member_off.get(&(pointee, m as u32)).copied().unwrap_or(u32::MAX);
                        out.push.push(format!("{off}:{}", sig(mt, &types, &consts, 0)));
                    }
                }
            }
            1 | 3 => {
                let dir = if sc == 1 { "in" } else { "out" };
                let key = if let Some(bi) = get(id, 11) {
                    format!("{dir}:builtin{bi}")
                } else {
                    format!("{dir}:loc{}c{}", get(id, 30).unwrap_or(u32::MAX), get(id, 31).unwrap_or(0))
                };
                out.io.insert(key, sig(pointee, &types, &consts, 0));
            }
            _ => {}
        }
    }
    out
}

/// First difference between two interfaces as a short reason class (no ids).
pub fn diff(pr: &Interface, rf: &Interface) -> Option<String> {
    if pr.push != rf.push {
        return Some(format!(
            "push-constant block differs (rust {} members, reference {})",
            pr.push.len(),
            rf.push.len()
        ));
    }
    for (k, v) in &pr.descriptors {
        match rf.descriptors.get(k) {
            None => return Some(format!("binding (set {}, kind {}) not in reference module", k.0, k.1 % 58)),
            Some(r) if r != v => {
                let strip = |s: &str| s.split('[').next().unwrap_or(s).to_string();
                return Some(if v.contains(" + ") {
                    "several variables on one binding".into()
                } else if strip(v) == strip(r) {
                    "array length differs".into()
                } else {
                    "descriptor type differs".into()
                });
            }
            _ => {}
        }
    }
    for k in rf.descriptors.keys() {
        if !pr.descriptors.contains_key(k) {
            return Some(format!("reference binding (set {}, kind {}) missing", k.0, k.1 % 58));
        }
    }
    for (k, v) in &pr.io {
        match rf.io.get(k) {
            None => return Some(format!("stage input/output {k} not in reference")),
            Some(r) if r != v => return Some("stage input/output type differs".into()),
            _ => {}
        }
    }
    if let Some(k) = rf.io.keys().find(|k| !pr.io.contains_key(*k)) {
        return Some(format!("reference stage input/output {k} missing"));
    }
    None
}


/// One stored reference module's recipe, owned (the recipes reader is not `Sync`).
#[derive(Clone, Debug)]
pub struct OwnedRecipe {
    pub stage: u32,
    pub hash: u64,
    pub module_id: u64,
    pub user_data_count: u32,
    pub user_data_base: u32,
    pub wave_size: u32,
    pub code: Vec<u32>,
    pub back_code: Vec<u32>,
    pub input_info: Vec<u8>,
    pub specialization: Vec<u8>,
    pub window: [u32; 2],
}

impl OwnedRecipe {
    pub fn from_recipe(r: &psvi_shader::Recipe<'_>) -> Self {
        Self {
            stage: r.key.stage,
            hash: r.key.hash,
            module_id: r.module_id,
            user_data_count: r.key.user_data_count,
            user_data_base: r.user_data_base,
            wave_size: r.wave_size,
            code: r.code.to_vec(),
            back_code: r.back_code.to_vec(),
            input_info: r.input_info.to_vec(),
            specialization: r.specialization.to_vec(),
            window: [r.window.begin, r.window.end],
        }
    }

    /// Stage class of the meter table.
    pub fn stage_class(&self) -> &'static str {
        stage_class(self.stage)
    }

    /// Exactly the reference's inputs for this module, as a psvi-shc translate input.
    pub fn input(&self) -> psvi_shc::TranslateInput<'_> {
        use psvi_shc::ir::{ComputeMeta, Stage};
        let mut compute = ComputeMeta::default();
        if self.stage == 3 && self.input_info.len() >= 16 {
            let x = le_u32(&self.input_info, 0).unwrap_or(0);
            let y = le_u32(&self.input_info, 4).unwrap_or(0);
            let z = le_u32(&self.input_info, 8).unwrap_or(0);
            if x > 0 && y > 0 && z > 0 && x.saturating_mul(y).saturating_mul(z) <= 1024 {
                compute.workgroup_size = [x, y, z];
            }
            compute.lds_size_dwords = le_u32(&self.input_info, 12).unwrap_or(0);
        }
        psvi_shc::TranslateInput {
            stage: Stage::from_raw(self.stage).unwrap_or(Stage::Compute),
            code: &self.code,
            user_data_base: self.user_data_base,
            user_data_count: self.user_data_count,
            wave_size: if self.wave_size == 0 { 64 } else { self.wave_size },
            shader_hash: self.hash,
            compute,
            reference: psvi_shc::ReferenceInputs {
                back_code: &self.back_code,
                input_info: &self.input_info,
                specialization: &self.specialization,
                push_window: self.window,
            },
        }
    }
}

/// Stage class name for a reference stage number.
pub fn stage_class(stage: u32) -> &'static str {
    match stage {
        1 => "vertex",
        2 => "pixel",
        3 => "compute",
        4 => "mesh",
        _ => "other",
    }
}

/// Normalises a diagnostic to a reason class: digits collapse to `N`, ids and quoted names go.
pub fn reason_class(s: &str) -> String {
    let mut out = String::new();
    let mut last_n = false;
    for c in s.chars() {
        if c.is_ascii_digit() {
            if !last_n {
                out.push('N');
            }
            last_n = true;
        } else {
            last_n = false;
            out.push(c);
        }
    }
    out.chars().take(110).collect()
}

/// Reference image dimension number (`Decoder::ImageDimension`, ShaderDecoder.h:845-854) of ours.
pub fn ref_dimension(d: psvi_shc::decode::ImageDimension) -> u32 {
    use psvi_shc::decode::ImageDimension as D;
    match d {
        D::Unknown => 0,
        D::Dim1D => 1,
        D::Dim1DArray => 2,
        D::Dim2D => 3,
        D::Dim3D => 4,
        D::Dim2DArray => 5,
        D::Dim2DMsaa => 6,
        D::Dim2DMsaaArray => 7,
    }
}

/// Resource lists of one module in comparable form (reference `ShaderInfo` fields that decide
/// the interface: ShaderIR.h:184-252, spirvEmitterModule.cpp:235-299).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ResourceLists {
    /// per buffer: (read, written, atomic)
    pub buffers: Vec<(bool, bool, bool)>,
    /// per image: (resource class 1 sampled / 2 storage, dimension, read, written, atomic, depth compare)
    pub images: Vec<(u32, u32, bool, bool, bool, bool)>,
    pub samplers: usize,
    /// (image, sampler) pairs
    pub sampled_pairs: Vec<(u32, u32)>,
    /// user-data registers read as shader data (relative to the user-data base)
    pub user_data: Vec<u32>,
}

/// The reference module's lists (module accessors of `psvi-shader`).
pub fn reference_lists(m: &psvi_shader::Module) -> ResourceLists {
    use psvi_shader as r;
    let f = |flags: u32, bit: u32| flags & bit != 0;
    ResourceLists {
        buffers: m
            .buffers()
            .iter()
            .map(|b| (f(b.flags, r::BUFFER_READ), f(b.flags, r::BUFFER_WRITTEN), f(b.flags, r::BUFFER_ATOMIC)))
            .collect(),
        images: m
            .images()
            .iter()
            .map(|i| {
                (
                    i.resource_class,
                    i.dimension,
                    f(i.flags, r::IMAGE_READ),
                    f(i.flags, r::IMAGE_WRITTEN),
                    f(i.flags, r::IMAGE_ATOMIC),
                    f(i.flags, r::IMAGE_DEPTH_COMPARE),
                )
            })
            .collect(),
        samplers: m.samplers().len(),
        sampled_pairs: m.sampled_pairs().iter().map(|p| (p.image, p.sampler)).collect(),
        user_data: m.user_data_registers().to_vec(),
    }
}

/// This compiler's lists from its resource table.
pub fn our_lists(ir: &psvi_shc::ir::IrProgram) -> ResourceLists {
    let t = &ir.resources;
    let mut user_data: Vec<u32> = ir
        .blocks
        .iter()
        .flat_map(|b| b.insts.iter())
        .filter_map(|i| if let psvi_shc::ir::IrOp::GetUserData(r) = i.op { Some(r) } else { None })
        .collect();
    user_data.sort_unstable();
    user_data.dedup();
    ResourceLists {
        buffers: t.buffers.iter().map(|b| (b.access.read, b.access.written, b.access.atomic)).collect(),
        images: t
            .images
            .iter()
            .map(|i| {
                (
                    if i.storage { 2 } else { 1 },
                    ref_dimension(i.dimension),
                    i.access.read,
                    i.access.written,
                    i.access.atomic,
                    i.is_depth_compare,
                )
            })
            .collect(),
        samplers: t.samplers.len(),
        sampled_pairs: t.sampled_pairs.iter().map(|(i, s)| (i.0, s.0)).collect(),
        user_data,
    }
}

/// First difference between our resource lists and the reference's, as a reason class.
pub fn resource_diff(pr: &ResourceLists, rf: &ResourceLists) -> Option<String> {
    let cmp = |what: &str, a: usize, b: usize| {
        format!("{what} count {}", match a.cmp(&b) {
            std::cmp::Ordering::Less => "lower",
            std::cmp::Ordering::Greater => "higher",
            std::cmp::Ordering::Equal => "equal",
        })
    };
    if pr.buffers.len() != rf.buffers.len() {
        return Some(cmp("buffer", pr.buffers.len(), rf.buffers.len()));
    }
    if pr.images.len() != rf.images.len() {
        return Some(cmp("image", pr.images.len(), rf.images.len()));
    }
    if pr.samplers != rf.samplers {
        return Some(cmp("sampler", pr.samplers, rf.samplers));
    }
    if let Some((a, b)) = pr.buffers.iter().zip(&rf.buffers).find(|(a, b)| a != b) {
        return Some(format!("buffer access differs (rust rwa {a:?}, reference {b:?})"));
    }
    if let Some((a, b)) = pr.images.iter().zip(&rf.images).find(|(a, b)| a != b) {
        return Some(if a.0 != b.0 {
            "image resource class differs".into()
        } else if a.1 != b.1 {
            "image dimension differs".into()
        } else if a.5 != b.5 {
            "image depth-compare differs".into()
        } else {
            "image access differs".into()
        });
    }
    if pr.sampled_pairs != rf.sampled_pairs {
        return Some("sampled pairs differ".into());
    }
    if pr.user_data.len() != rf.user_data.len() {
        return Some(cmp("user-data register", pr.user_data.len(), rf.user_data.len()));
    }
    if pr.user_data != rf.user_data {
        return Some("user-data registers differ".into());
    }
    None
}

/// Resources of the reference's translation before specialization: the specialization appends
/// copies of indirect roots (ResourceMaterialization.cpp:2316-2321, :2342-2347, :2382-2388) and
/// the sampler plan appends per-class sampler copies (:2400-2412); roots point to themselves.
/// Truncates `rf` to the translated prefix.
pub fn reference_prefix(rf: &ResourceLists, spec: &[u8]) -> ResourceLists {
    let Ok(s) = psvi_shader::Specialization::decode(spec) else { return rf.clone() };
    fn first_copy(roots: impl Iterator<Item = u32>) -> Option<usize> {
        roots.enumerate().find(|&(i, r)| r != u32::MAX && (r as usize) < i).map(|(i, _)| i)
    }
    let nb = first_copy(s.buffers.iter().map(|b| b.indirect_root)).unwrap_or(rf.buffers.len());
    let ni = first_copy(s.images.iter().map(|b| b.indirect_root)).unwrap_or(rf.images.len());
    let ns = first_copy(s.samplers.iter().map(|b| b.indirect_root)).unwrap_or(s.samplers.len());
    let mut out = rf.clone();
    out.buffers.truncate(nb);
    out.images.truncate(ni);
    out.samplers = out.samplers.min(ns);
    out.sampled_pairs.retain(|p| (p.0 as usize) < ni);
    out
}

/// Splits one variable signature into (type without the outer array length, array length).
fn split_array(v: &str) -> (&str, Option<u32>) {
    if let Some(stripped) = v.strip_suffix(']') {
        if let Some(p) = stripped.rfind('[') {
            if let Ok(n) = stripped[p + 1..].parse::<u32>() {
                return (&v[..p], Some(n));
            }
        }
    }
    (v, None)
}

/// Whether the module is BINDABLE by the existing backend, which fills the reference's fixed
/// binding scheme for the stored module: every descriptor we declare sits at a (set, binding)
/// the reference module declares, with the same descriptor type (storage class, element type,
/// image type), an array no longer than the reference's, and only variables (aliases) the
/// reference also declares there; a push block, if declared, has the reference's members at
/// the reference's offsets (a prefix is fine); every stage input/output at a location exists in
/// the reference with the same type (built-in inputs may be omitted or added; built-in outputs
/// must exist in the reference). Returns the first reason it is not, as a class.
pub fn bindable(pr: &Interface, rf: &Interface) -> Option<String> {
    for (k, v) in &pr.descriptors {
        let Some(r) = rf.descriptors.get(k) else {
            return Some(format!("binding (set {}, kind {}) not bound by the backend", k.0, k.1 % 58));
        };
        let rvars: Vec<(&str, Option<u32>)> = r.split(" + ").map(split_array).collect();
        for var in v.split(" + ") {
            let (ty, n) = split_array(var);
            let Some(&(_, rn)) = rvars.iter().find(|(rt, _)| *rt == ty) else {
                return Some(if rvars.len() > 1 || v.contains(" + ") {
                    format!("variable type not among the reference's aliases (kind {})", k.1 % 58)
                } else if ty.contains("image(") && rvars[0].0.contains("image(") {
                    format!("image type differs (kind {})", k.1 % 58)
                } else {
                    format!("descriptor type differs (kind {})", k.1 % 58)
                });
            };
            match (n, rn) {
                (Some(a), Some(b)) if a > b => return Some(format!("array longer than the reference's (kind {})", k.1 % 58)),
                (Some(_), None) | (None, Some(_)) => return Some(format!("array vs single descriptor (kind {})", k.1 % 58)),
                _ => {}
            }
        }
    }
    if !pr.push.is_empty() && (rf.push.len() < pr.push.len() || rf.push[..pr.push.len()] != pr.push[..]) {
        return Some("push-constant members differ from the reference's".into());
    }
    for (k, v) in &pr.io {
        let builtin = k.contains("builtin");
        if builtin && k.starts_with("in:") {
            continue;
        }
        match rf.io.get(k) {
            None => return Some(format!("stage {} not in the reference", if builtin { "built-in output" } else { "input/output location" })),
            Some(r) if r != v => return Some("stage input/output type differs".into()),
            _ => {}
        }
    }
    // outputs the next stage / render targets consume must be written
    if let Some(k) = rf.io.keys().find(|k| k.starts_with("out:") && !pr.io.contains_key(*k)) {
        return Some(format!("reference output {} missing", if k.contains("builtin") { "built-in" } else { "location" }));
    }
    None
}
