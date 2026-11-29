//! `shc-override --recipes <file> --store <file> --modules <file|all> --out <dir> [--layout v0|v1]`
//!
//! For each requested module (module ids as 16 hex digits, or program hashes meaning every module
//! of that program, first whitespace-separated column of each line; `all` = every recipe
//! variant), compiles the recipe's inputs with psvi-shc and writes `<module id>.spv` only when
//! (a) `spirv-val --target-env vulkan1.3` passes and (b) the module interface (descriptor
//! set/binding/kind/array length, push-constant block, stage inputs/outputs) equals the stored
//! reference module's. Every decision goes to `<out>/report.tsv`; a summary goes to stdout.

use psvi_shc::ir::{ComputeMeta, LayoutVersion, Stage};
use psvi_shc::{ShaderCompiler, TranslateInput};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn le_u32(b: &[u8], off: usize) -> Option<u32> {
    b.get(off..off + 4).map(|s| u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

/// The interface of a SPIR-V module as comparable strings.
#[derive(Debug, Default, PartialEq, Eq)]
struct Interface {
    /// (set, binding) -> descriptor kind incl. array length
    descriptors: BTreeMap<(u32, u32), String>,
    /// push-constant block signature (members with offsets), empty if none
    push: Vec<String>,
    /// "in"/"out" + location or builtin -> type
    io: BTreeMap<String, String>,
}

fn interface(spv: &[u32]) -> Interface {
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
fn diff(pr: &Interface, rf: &Interface) -> Option<String> {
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

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let arg = |n: &str| a.iter().position(|x| x == n).and_then(|i| a.get(i + 1)).cloned();
    let (Some(recipes), Some(store), Some(modules), Some(out)) =
        (arg("--recipes"), arg("--store"), arg("--modules"), arg("--out"))
    else {
        eprintln!("usage: shc-override --recipes <file> --store <file> --modules <file|all> --out <dir> [--layout v0|v1]");
        std::process::exit(2);
    };
    let layout = if arg("--layout").as_deref() == Some("v1") { LayoutVersion::V1 } else { LayoutVersion::V0 };
    let out = PathBuf::from(out);
    fs::create_dir_all(&out).unwrap();
    psvi_shader::init(true, true).ok();
    let rec = psvi_shader::Recipes::open(Path::new(&recipes)).expect("recipes");
    let st = psvi_shader::Store::open(Path::new(&store)).expect("store");
    let info = rec.info().unwrap();
    let want: Option<HashSet<u64>> = if modules == "all" {
        None
    } else {
        Some(
            fs::read_to_string(&modules)
                .unwrap()
                .lines()
                .filter_map(|l| l.split_whitespace().next())
                .filter_map(|t| u64::from_str_radix(t.trim_start_matches("0x"), 16).ok())
                .collect(),
        )
    };
    let comp = ShaderCompiler::with_layout(layout);
    let tmp = out.join(".tmp.spv");
    let mut report = String::from("stage\tprogram_hash\tmodule_id\tmodules_of_program\tresult\treason\n");
    let mut summary: BTreeMap<(String, String), u64> = BTreeMap::new();
    let mut per_prog: HashMap<(u32, u64), u32> = HashMap::new();
    for i in 0..info.variant_count {
        if let Ok(r) = rec.get(i) {
            *per_prog.entry((r.key.stage, r.key.hash)).or_default() += 1;
        }
    }
    let mut done = HashSet::new();
    let mut cache: HashMap<(u32, u64), Result<psvi_shc::spirv::EmittedModule, String>> = HashMap::new();
    for i in 0..info.variant_count {
        let Ok(r) = rec.get(i) else { continue };
        if let Some(w) = &want {
            if !w.contains(&r.module_id) && !w.contains(&r.key.hash) {
                continue;
            }
        }
        if !done.insert(r.module_id) {
            continue;
        }
        let stage_class = match r.key.stage {
            3 => "compute",
            2 => "pixel",
            _ => "vertex+mesh",
        };
        let nmod = per_prog[&(r.key.stage, r.key.hash)];
        let mut compute = ComputeMeta::default();
        if r.key.stage == 3 && r.input_info.len() >= 16 {
            let x = le_u32(r.input_info, 0).unwrap();
            let y = le_u32(r.input_info, 4).unwrap();
            let z = le_u32(r.input_info, 8).unwrap();
            if x > 0 && y > 0 && z > 0 && x * y * z <= 1024 {
                compute.workgroup_size = [x, y, z];
            }
            compute.lds_size_dwords = le_u32(r.input_info, 12).unwrap();
        }
        // What psvi-shc cannot consume: back code, the specialization, the push window.
        let input = TranslateInput {
            stage: Stage::from_raw(r.key.stage).unwrap_or(Stage::Compute),
            code: r.code,
            user_data_base: r.user_data_base,
            user_data_count: r.key.user_data_count,
            wave_size: if r.wave_size == 0 { 64 } else { r.wave_size },
            shader_hash: r.key.hash,
            compute,
        };
        // psvi-shc output depends only on the program (not on the specialization): compile once.
        let compiled = cache.entry((r.key.stage, r.key.hash)).or_insert_with(|| comp.compile(&input).map(|(_, m)| m).map_err(|e| e.to_string()));
        let (result, reason) = match compiled.clone() {
            Err(e) => ("fail", format!("not compiled: {}", e.split(" at pc ").next().unwrap_or(""))),
            Ok(m) => {
                let bytes: Vec<u8> = m.spirv.iter().flat_map(|w| w.to_le_bytes()).collect();
                fs::write(&tmp, &bytes).unwrap();
                let val = Command::new("spirv-val").args(["--target-env", "vulkan1.3"]).arg(&tmp).output();
                let val_err = match val {
                    Ok(o) if o.status.success() => None,
                    Ok(o) => Some(
                        String::from_utf8_lossy(&o.stderr)
                            .lines()
                            .next()
                            .unwrap_or("")
                            .chars()
                            .map(|c| if c.is_ascii_digit() { 'N' } else { c })
                            .collect::<String>(),
                    ),
                    Err(e) => Some(format!("spirv-val not runnable: {e}")),
                };
                if let Some(e) = val_err {
                    ("fail", format!("spirv-val: {e}"))
                } else {
                    match st.find_module(r.module_id).and_then(|ix| st.load_module(ix)) {
                        Err(e) => ("fail", format!("stored module not found: {e}")),
                        Ok(refm) => match diff(&interface(&m.spirv), &interface(refm.spirv())) {
                            Some(d) => ("fail", format!("interface: {d}")),
                            None => {
                                fs::write(out.join(format!("{:016x}.spv", r.module_id)), &bytes).unwrap();
                                ("written", String::new())
                            }
                        },
                    }
                }
            }
        };
        let _ = writeln!(
            report,
            "{}\t{:016x}\t{:016x}\t{}\t{}\t{}",
            stage_class, r.key.hash, r.module_id, nmod, result, reason
        );
        let cls = if result == "written" { "written".to_string() } else { reason.chars().take(90).collect::<String>() };
        *summary.entry((stage_class.to_string(), cls)).or_default() += 1;
    }
    let _ = fs::remove_file(&tmp);
    fs::write(out.join("report.tsv"), report).unwrap();
    for ((s, c), n) in summary {
        println!("{n:7}  {s:12}  {c}");
    }
}
