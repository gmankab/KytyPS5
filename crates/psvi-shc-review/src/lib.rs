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
