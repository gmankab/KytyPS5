//! Shared helpers of the psvi-shc review harness: SPIR-V interface reflection and the
//! interface-equality comparison used by `shc-override` and `shc-meter`.

#![forbid(unsafe_code)]

pub mod mesh; // mesh stage (SHCMESH)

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
    /// the LocalSize execution mode, when declared
    pub local_size: Option<[u32; 3]>,
}

pub fn interface(spv: &[u32]) -> Interface {
    let mut deco: HashMap<u32, Vec<(u32, u32)>> = HashMap::new();
    let mut member_off: HashMap<(u32, u32), u32> = HashMap::new();
    let mut member_builtin: HashMap<u32, Vec<u32>> = HashMap::new();
    let mut types: HashMap<u32, Vec<u32>> = HashMap::new(); // id -> [opcode, operands after id]
    let mut consts: HashMap<u32, u32> = HashMap::new();
    let mut vars: Vec<(u32, u32, u32)> = Vec::new(); // (id, ptr type, storage class)
    let mut local_size = None;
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
            // a built-in block (gl_PerVertex): member built-ins (SHCBIND)
            72 if wc >= 5 && w[3] == 11 => member_builtin.entry(w[1]).or_default().push(w[4]),
            19..=30 | 32 if wc >= 2 => {
                let mut v = vec![op];
                v.extend_from_slice(&w[2..]);
                types.insert(w[1], v);
            }
            43 if wc >= 4 => {
                consts.insert(w[2], w[3]);
            }
            59 if wc >= 4 => vars.push((w[2], w[1], w[3])),
            16 if wc >= 6 && w[2] == 17 => local_size = Some([w[3], w[4], w[5]]),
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
    let mut out = Interface { local_size, ..Interface::default() };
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
                } else if let Some(m) = member_builtin.get(&pointee) {
                    format!("{dir}:builtin-block{m:?}")
                } else {
                    format!("{dir}:loc{}c{}", get(id, 30).unwrap_or(u32::MAX), get(id, 31).unwrap_or(0))
                };
                // SHC5: interpolation decorations of located I/O are part of the signature
                // (NoPerspective 13, Flat 14, Centroid 16, Sample 17)
                let mut t = sig(pointee, &types, &consts, 0);
                if get(id, 11).is_none() {
                    for (d, n) in [(13, "noperspective"), (14, "flat"), (16, "centroid"), (17, "sample")] {
                        if deco.get(&id).is_some_and(|v| v.iter().any(|x| x.0 == d)) {
                            t.push_str(&format!(" {n}"));
                        }
                    }
                }
                out.io.insert(key, t);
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
    /// the program key (finds the stored plan)
    pub key: psvi_shader::ProgramKey,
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
            key: r.key.clone(),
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
        self.input_with(psvi_shc::ResourceSource::Own)
    }

    /// [`OwnedRecipe::input`] with the given resource source (SHC6).
    pub fn input_with<'a>(&'a self, resources: psvi_shc::ResourceSource<'a>) -> psvi_shc::TranslateInput<'a> {
        use psvi_shc::ir::{ComputeMeta, Stage};
        let mut compute = ComputeMeta::default();
        if self.stage == 3 && self.input_info.len() >= 16 {
            let x = le_u32(&self.input_info, 0).unwrap_or(0);
            let y = le_u32(&self.input_info, 4).unwrap_or(0);
            let z = le_u32(&self.input_info, 8).unwrap_or(0);
            // each axis as given, 0 meaning 1 (reference spirvEmitterModule.cpp:912-918)
            let [x, y, z] = [x, y, z].map(|v| v.max(1));
            if x.saturating_mul(y).saturating_mul(z) <= 1024 {
                compute.workgroup_size = [x, y, z];
            }
            compute.lds_size_dwords = le_u32(&self.input_info, 12).unwrap_or(0);
            compute.inputs = psvi_shc::ir::ComputeInputs::decode(&self.input_info);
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
                resources,
            },
        }
    }

    /// The serialized stored resource plan of this recipe's program (SHC6 plan source).
    pub fn stored_plan(&self, store: &psvi_shader::Store) -> Option<psvi_shader::Blob> {
        store.find_program(&self.key).and_then(|p| store.load_plan(p)).and_then(|p| p.serialize()).ok()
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
        // SHC7: a native filtering / border variant of a sampler (the sampler plan's copy,
        // ResourceMaterialization.cpp:2400-2412) names the sampler whose descriptor it shares
        sampled_pairs: {
            let samplers = m.samplers();
            m.sampled_pairs()
                .iter()
                .map(|p| {
                    let snap = samplers.get(p.sampler as usize).map_or(p.sampler, |s| s.snapshot_index);
                    (p.image, if snap < p.sampler { snap } else { p.sampler })
                })
                .collect()
        },
        user_data: m.user_data_registers().to_vec(),
    }
}

/// This compiler's lists from its resource table.
pub fn our_lists(ir: &psvi_shc::ir::IrProgram) -> ResourceLists {
    let t = &ir.resources;
    let user_data = psvi_shc::ir::shader_data_user_registers(ir);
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
    bindable_with(pr, rf, false)
}

/// [`bindable`] without the array-length comparison (SHCBIND): a module that is bindable this
/// way but not by [`bindable`] differs from the reference only in how many resources of a kind
/// it found (a resource-discovery matter).
pub fn bindable_modulo_counts(pr: &Interface, rf: &Interface) -> Option<String> {
    bindable_with(pr, rf, true)
}

fn bindable_with(pr: &Interface, rf: &Interface, ignore_lengths: bool) -> Option<String> {
    // the backend dispatches the reference's workgroups: the local size must be the reference's
    // (it differs where the reference runs a wave64 program as 32-lane halves)
    if let (Some(a), Some(b)) = (pr.local_size, rf.local_size) {
        if a != b {
            return Some("workgroup size differs".into());
        }
    }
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
                (Some(a), Some(b)) if a > b && !ignore_lengths => {
                    return Some(format!("array longer than the reference's (kind {})", k.1 % 58));
                }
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


/// First difference of the shader-data layout the backend fills for the stored module (push start,
/// user-data/buffer-offset positions, size; reference `Bindings`, ShaderIR.h:672-700) from ours.
pub fn layout_diff(ours: &psvi_shc::spirv::EmittedModule, rf: &psvi_shader::ModuleInfo) -> Option<String> {
    let our_push = if ours.push_data_start_dword == u32::MAX { u32::MAX } else { ours.push_data_start_dword };
    let ref_push = rf.push_data_start_dword;
    if rf.ray_query_dword != u32::MAX {
        return Some("reference shader data has ray-query words".into());
    }
    if (rf.dispatch_thread_dword != u32::MAX) != (ours.memory_offset_dword != ours.dispatch_thread_dword) {
        return Some("dispatch-thread words differ".into());
    }
    if ours.shader_data_dwords != rf.shader_data_dwords {
        return Some("shader-data size differs".into());
    }
    if ours.shader_data_dwords != 0 && our_push != ref_push {
        return Some("push-data start differs".into());
    }
    if ours.memory_offset_dword != rf.memory_offset_dword {
        return Some("buffer-offset position differs".into());
    }
    if rf.address_base_count != 0 || rf.user_address_base_count != 0 || rf.ray_query_tlas_count != 0 {
        return Some("reference has device-address bases".into());
    }
    None
}

/// The synthetic guest memory of the flattened-SRT parity check: every dword is a hash of its
/// address, so a word read from another address almost surely differs.
pub fn synthetic_word(address: u64) -> u32 {
    let mut z = (address & !3).wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    (z ^ (z >> 31)) as u32
}

/// Guard counts that send every walker load to the guard callback (see `psvi_shader::WalkerGuard`).
pub fn all_guarded() -> std::sync::Arc<[std::sync::atomic::AtomicU16]> {
    (0..psvi_shader::GUARD_SLOTS).map(|_| std::sync::atomic::AtomicU16::new(1)).collect()
}

struct SyntheticReader;
impl psvi_shader::GuestReader for SyntheticReader {
    fn read(&self, address: u64, out: &mut [u32]) -> bool {
        for (i, w) in out.iter_mut().enumerate() {
            *w = synthetic_word(address + 4 * i as u64);
        }
        true
    }
}

/// Whether our flattened SRT has the reference plan's words in the same order: walks the stored
/// plan on synthetic user data and memory (CPU; must run inside a `WalkerGuard::scoped` with
/// [`all_guarded`] and [`synthetic_word`]) and evaluates our slots on the same inputs, for two
/// user-data seeds.
pub fn srt_parity(
    plan: &psvi_shader::Plan,
    ir: &psvi_shc::ir::IrProgram,
    scratch: &mut psvi_shader::WalkScratch,
) -> Result<(), String> {
    let info = plan.info().map_err(|e| format!("plan info: {e}"))?;
    let detail = std::env::var_os("SHC_SRT_DETAIL").is_some();
    if info.srt_read_count as usize != ir.srt_slots.len() && !detail {
        return Err(format!(
            "flattened-SRT word count {} the reference's",
            if (info.srt_read_count as usize) < ir.srt_slots.len() { "above" } else { "below" }
        ));
    }
    if ir.srt_slots.is_empty() {
        return Ok(());
    }
    let n = (info.walker_user_data.max(ir.user_data_count)).max(16) as usize;
    // the walker skips reads under branches its walked values do not take (the word stays 0):
    // a zero reference word verifies nothing, so up to eight seeds must verify every slot
    let mut verified = vec![false; ir.srt_slots.len()];
    for seed in (1..=8u64).map(|k| 0x5eed_0000 + k) {
        if verified.iter().all(|&v| v) {
            break;
        }
        let ud: Vec<u32> = (0..n).map(|i| synthetic_word(seed.wrapping_mul(0x1_0000) + 4 * i as u64)).collect();
        let reader = SyntheticReader;
        let input = psvi_shader::WalkInput {
            flags: 0,
            user_data: &ud,
            shader_base: 0,
            memory: Some(&reader),
            workgroup_counts: None,
            indirect_args_address: 0,
            image_heap: None,
            heap_rows: None,
        };
        let out = scratch.walk(plan, &input).map_err(|e| format!("reference walk: {}", reason_class(&e.to_string())))?;
        let theirs = out.flattened_srt().to_vec();
        let mut ours: Vec<u32> = Vec::with_capacity(ir.srt_slots.len());
        for (k, slot) in ir.srt_slots.iter().enumerate() {
            let user = |r: u32| ud.get(r.wrapping_sub(ir.user_data_base) as usize).copied().unwrap_or(0);
            // scalar reads use 48-bit addresses; buffer reads past the V#'s range read 0
            match slot.address(&user, &ours) {
                None => return Err(format!("slot {k} not evaluable")),
                Some(None) => ours.push(0),
                Some(Some(addr)) => ours.push(synthetic_word(addr)),
            }
        }
        if detail {
            eprintln!("srt seed {seed:x}: user data {:x?}\n  reference {:x?}\n  ours      {:x?}\n  slots {:?}", &ud[..n.min(16)], theirs, ours, ir.srt_slots);
            // identify each reference word's address: a user-data pair or an earlier word pair, plus an offset
            for (k, &w) in theirs.iter().enumerate() {
                let mut found = String::from("?");
                'search: for (name, lo, hi) in (0..n.saturating_sub(1))
                    .map(|i| (format!("ud{i}"), ud[i], ud[i + 1]))
                    .chain((0..k).flat_map(|j| (j + 1..k).map(move |h| (j, h))).map(|(j, h)| (format!("w{j}/w{h}"), theirs[j], theirs[h])))
                {
                    let base = (u64::from(hi & 0xffff) << 32) | u64::from(lo);
                    for off in (0..0x4000u64).step_by(4) {
                        if synthetic_word(base.wrapping_add(off)) == w {
                            found = format!("{name}+{off:#x}");
                            break 'search;
                        }
                    }
                }
                eprintln!("    ref word {k}: {found}");
            }
        }
        if theirs.len() != ours.len() {
            return Err("flattened-SRT word count differs".into());
        }
        if let Some(k) = (0..ours.len()).find(|&k| theirs[k] != 0 && ours[k] != theirs[k]) {
            return Err(format!("flattened-SRT word {} differs", if k == 0 { "0" } else { "N" }));
        }
        for k in 0..ours.len() {
            verified[k] |= theirs[k] != 0;
        }
    }
    if verified.iter().any(|&v| !v) {
        return Err("flattened-SRT word never read by the reference walk".into());
    }
    Ok(())
}

/// SHC5: what READY additionally requires of a pixel or vertex module: the same located inputs (with
/// interpolation) and the same outputs (render targets, depth, sample mask) as the stored module,
/// so every value the reference exports is exported and every interpolant is read as the
/// reference reads it. `None` when equal.
pub fn pixel_io_diff(pr: &Interface, rf: &Interface) -> Option<String> {
    let located = |i: &Interface, dir: &str| -> Vec<(String, String)> {
        i.io.iter().filter(|(k, _)| k.starts_with(dir) && (dir == "out:" || k.contains(":loc"))).map(|(k, v)| (k.clone(), v.clone())).collect()
    };
    if located(pr, "out:") != located(rf, "out:") {
        return Some("stage outputs differ".into());
    }
    // built-in inputs (vertex/instance index, base vertex/instance, frag coord, front face,
    // sample id) as the reference reads them: a built-in the reference reads and we do not
    // means a value computed differently
    let builtins = |i: &Interface| -> Vec<(String, String)> {
        i.io.iter().filter(|(k, _)| k.starts_with("in:builtin")).map(|(k, v)| (k.clone(), v.clone())).collect()
    };
    if builtins(pr) != builtins(rf) {
        return Some("stage built-in inputs differ".into());
    }
    let (a, b) = (located(pr, "in:"), located(rf, "in:"));
    // inputs we do not read may be absent; the ones we read must be the reference's
    if a.iter().any(|x| !b.contains(x)) {
        return Some("stage inputs differ (location, type or interpolation)".into());
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use psvi_shc::ir::spec::{BufferSpec, Specialization};
    use psvi_shc::ir::{AccessFlags, HostProfile, IrOp, IrProgram, IrType, ResourceSource, Uniformity};
    use psvi_shc::spirv::builder::{cap, deco, op};
    use psvi_shc::spirv::{KIND_BUFFERS, emit_spirv, native_binding, verify_spirv_structure};

    /// SHCBIND: the reference declares buffer aliases in u8/u16/u32/u64 order, with the
    /// corresponding runtime-array strides (spirvEmitterModule.cpp:125-140, :345-355). The
    /// specialization's 8/16-bit formats set buffer_u8/buffer_u16
    /// (ShaderInfoCollection.cpp:343-352); buffer_int64_atomics sets the u64 alias.
    #[test]
    fn buffer_aliases_validate_and_are_bindable() {
        let mut ir = IrProgram::new(psvi_shc::ir::Stage::Compute, 0xa1, 64);
        ir.compute.workgroup_size = [64, 1, 1];
        let b8 = ir.resources.get_or_insert_buffer(
            ResourceSource::UserData { start_sgpr: 0, dwords: 4 },
            AccessFlags::READ,
            false,
            true,
        );
        let b16 = ir.resources.get_or_insert_buffer(
            ResourceSource::UserData { start_sgpr: 4, dwords: 4 },
            AccessFlags::READ,
            false,
            true,
        );
        let b64 = ir.resources.get_or_insert_buffer(
            ResourceSource::UserData { start_sgpr: 8, dwords: 4 },
            AccessFlags::READ,
            false,
            false,
        );
        ir.specialization = Some(Specialization {
            buffers: vec![
                BufferSpec { descriptor_format: 1, ..BufferSpec::default() },
                BufferSpec { descriptor_format: 7, ..BufferSpec::default() },
                BufferSpec::default(),
            ],
            ..Specialization::default()
        });
        // The IR's summary of the reference's buffer_int64_atomics flag (ShaderIR.h:829).
        ir.resources.uses_int64_atomics = true;
        let bb = ir.add_block();
        let zero = ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(0));
        ir.emit(
            bb,
            IrType::U32,
            Uniformity::Varying,
            IrOp::BufferLoadFormat { buffer: b8, byte_address: zero, components: 1, typed_format: 0, data_bits: 32, component_count: 1 },
        );
        ir.emit(
            bb,
            IrType::U32,
            Uniformity::Varying,
            IrOp::BufferLoadFormat { buffer: b16, byte_address: zero, components: 1, typed_format: 0, data_bits: 32, component_count: 1 },
        );
        ir.emit(
            bb,
            IrType::Vec2U32,
            Uniformity::Varying,
            IrOp::BufferLoad { buffer: b64, dword_offset: zero, count: 2, unchecked_bounds: false },
        );

        let module = emit_spirv(&ir, &HostProfile::default()).unwrap();
        verify_spirv_structure(&module.spirv).unwrap();
        assert_eq!(module.descriptor_counts[KIND_BUFFERS as usize], 3);
        let ours = interface(&module.spirv);
        let key = (0, native_binding(ir.stage, KIND_BUFFERS));
        let expected = "sc12:struct{u8[]}[3] + sc12:struct{u16[]}[3] + sc12:struct{u32[]}[3] + sc12:struct{u64[]}[3]";
        assert_eq!(ours.descriptors.get(&key).map(String::as_str), Some(expected));
        let mut capabilities = std::collections::HashSet::new();
        let mut aliased = 0;
        let mut at = 5;
        while at < module.spirv.len() {
            let wc = (module.spirv[at] >> 16) as usize;
            let opcode = module.spirv[at] & 0xffff;
            let w = &module.spirv[at..at + wc];
            match opcode {
                x if x == u32::from(op::CAPABILITY) => {
                    capabilities.insert(w[1]);
                }
                x if x == u32::from(op::DECORATE) && w[2] == deco::ALIASED => aliased += 1,
                _ => {}
            }
            at += wc;
        }
        assert!(capabilities.contains(&cap::STORAGE_BUFFER_8_BIT_ACCESS));
        assert!(capabilities.contains(&cap::STORAGE_BUFFER_16_BIT_ACCESS));
        assert!(capabilities.contains(&cap::INT64));
        assert!(capabilities.contains(&cap::INT64_ATOMICS));
        assert_eq!(aliased, 4);
        let mut reference = Interface {
            descriptors: ours.descriptors.clone(),
            push: ours.push.clone(),
            io: ours.io.clone(),
            local_size: ours.local_size,
        };
        reference.descriptors.insert(key, expected.to_owned());
        assert_eq!(bindable(&ours, &reference), None);

        let Ok(version) = std::process::Command::new("spirv-val").arg("--version").output() else {
            eprintln!("spirv-val unavailable; skipping external validation");
            return;
        };
        if !version.status.success() {
            eprintln!("spirv-val unavailable; skipping external validation");
            return;
        }
        let path = std::env::temp_dir().join(format!("psvi-shc-buffer-aliases-{}.spv", std::process::id()));
        let bytes: Vec<u8> = module.spirv.iter().flat_map(|w| w.to_le_bytes()).collect();
        std::fs::write(&path, bytes).unwrap();
        let result = std::process::Command::new("spirv-val")
            .args(["--target-env", "vulkan1.3"])
            .arg(&path)
            .output()
            .unwrap();
        let _ = std::fs::remove_file(&path);
        assert!(result.status.success(), "spirv-val: {}", String::from_utf8_lossy(&result.stderr));
    }
}
