//! `shc-bvh-walks --recipes <file> [--programs] [--dump N] [--emit]`
//!
//! Per-program report of the BVH walks `psvi_shc_ir::bvh_walk` recognises: for every program
//! whose guest code holds an IMAGE_BVH*_INTERSECT_RAY, the number of intersect instructions
//! (decoded) and in the IR, whether each sits in a recognised walk loop, and why not when it
//! does not. Reads the code and variant records of a shader recipes file (`.recipes2`, or the
//! earlier `.recipes`) directly, so it needs neither the reference library nor the store.
//! `--programs` prints one line per program (keep that output outside git: it names shader
//! hashes); the default prints aggregate counts only. `--dump N` prints the IR of the Nth
//! program with an intersect. `--emit` also emits every program with an intersect (layouts v0
//! and v1) and counts the modules that emit, that carry the "BVH operation" gap or any gap (by
//! gap class), and that `spirv-val --target-env vulkan1.3` accepts when it is on PATH. CPU only.

use std::collections::BTreeMap;
use std::path::Path;

use psvi_shc::decode::{Opcode, decode_program};
use psvi_shc::ir::{ComputeInputs, ComputeMeta, HostProfile, LayoutVersion, Stage};
use psvi_shc::ir::bvh_walk::{WalkStatus, analyze_bvh_walks};

const MAGIC_OLD: u64 = 0x3150_4352_5954_4B59; // YKTYRCP1
const MAGIC_NEW: u64 = 0x3250_4352_5954_4B59; // YKTYRCP2
/// DescriptorBindingKind::Count (ShaderIR.h): Bindings is u32[COUNT], u64 mask, 4 x u32.
const BINDINGS_BYTES: usize = 4 * 58 + 8 + 16;

struct Rd<'a> {
    b: &'a [u8],
    at: usize,
}

impl Rd<'_> {
    fn take(&mut self, n: usize) -> Option<&[u8]> {
        let s = self.b.get(self.at..self.at.checked_add(n)?)?;
        self.at += n;
        Some(s)
    }
    fn u8(&mut self) -> Option<u8> {
        self.take(1).map(|s| s[0])
    }
    fn u32(&mut self) -> Option<u32> {
        self.take(4).map(|s| u32::from_le_bytes(s.try_into().unwrap_or_default()))
    }
    fn u64(&mut self) -> Option<u64> {
        self.take(8).map(|s| u64::from_le_bytes(s.try_into().unwrap_or_default()))
    }
    fn vec32(&mut self) -> Option<Vec<u32>> {
        let n = self.u32()? as usize;
        let s = self.take(n.checked_mul(4)?)?;
        Some(s.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
    }
    fn vec8(&mut self) -> Option<Vec<u8>> {
        let n = self.u32()? as usize;
        self.take(n).map(<[u8]>::to_vec)
    }
    fn skip(&mut self, n: usize) -> Option<()> {
        self.take(n).map(|_| ())
    }
}

/// The translate inputs of a variant record (first variant per program wins).
struct Variant {
    wave_size: u32,
    user_data_base: u32,
    user_data_count: u32,
    input_info: Vec<u8>,
}

/// YKTYRCP2 variant record (kind 3; layout in scripts/recipe-capsule.py of the project and
/// pipelineSerialization.cpp of the reference).
fn parse_variant_v2(raw: &[u8]) -> Option<((u32, u64), Variant)> {
    let mut r = Rd { b: raw, at: 1 };
    let stage = r.u32()?;
    let hash = r.u64()?;
    let user_data_count = r.u32()?;
    r.vec32()?; // static state
    let wave_size = r.u32()?;
    let user_data_base = r.u32()?;
    r.vec32()?; // user data
    r.u64()?; // shader base
    r.skip(1 + 1 + 1 + 4 + 4 + 4)?; // window
    for _ in 0..r.u32()? {
        r.skip(8 + 4 + BINDINGS_BYTES)?; // predecessors
    }
    for _ in 0..r.u32()? {
        r.u64()?; // memory runs
        r.vec32()?;
    }
    for _ in 0..r.u32()? {
        r.skip(5 * 8 + 4 + 4 + 8 + 4)?; // image heaps
        let kinds = r.u32()? as usize;
        r.skip(kinds.checked_mul(36)?)?;
    }
    for _ in 0..r.u32()? {
        r.skip(8 + 4 + 8 + 1 + 4)?; // heap rows
        r.vec32()?;
    }
    r.skip(2)?;
    let input_info = r.vec8()?;
    Some(((stage, hash), Variant { wave_size, user_data_base, user_data_count, input_info }))
}

/// YKTYRCP1 variant record (kind 1): the input is the record's last field.
fn parse_variant_v1(raw: &[u8]) -> Option<((u32, u64), Variant)> {
    let mut r = Rd { b: raw, at: 1 };
    let stage = r.u32()?;
    let hash = r.u64()?;
    let user_data_count = r.u32()?;
    r.vec32()?;
    let wave_size = r.u32()?;
    let user_data_base = r.u32()?;
    let input_info = (1..raw.len().saturating_sub(4)).rev().find_map(|n| {
        let at = raw.len() - 4 - n;
        let count = u32::from_le_bytes(raw[at..at + 4].try_into().ok()?) as usize;
        (count == n).then(|| raw[raw.len() - n..].to_vec())
    })?;
    Some(((stage, hash), Variant { wave_size, user_data_base, user_data_count, input_info }))
}

type Codes = BTreeMap<(u32, u64), Vec<u32>>;
type Variants = BTreeMap<(u32, u64), Variant>;

fn read_recipes(path: &Path) -> Result<(Codes, Variants), String> {
    let data = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let magic = data.get(..8).map(|m| u64::from_le_bytes(m.try_into().unwrap_or_default()));
    if magic != Some(MAGIC_OLD) && magic != Some(MAGIC_NEW) {
        return Err("not a recipes file".into());
    }
    let (mut codes, mut variants) = (Codes::new(), Variants::new());
    let mut at = 8usize;
    while at + 16 <= data.len() {
        let csize = u32::from_le_bytes(data[at..at + 4].try_into().unwrap_or_default()) as usize;
        let rsize = u32::from_le_bytes(data[at + 4..at + 8].try_into().unwrap_or_default()) as usize;
        let Some(frame) = data.get(at + 16..at + 16 + csize) else { break };
        let Ok(raw) = zstd::bulk::decompress(frame, rsize) else { break };
        at += 16 + csize;
        let mut r = Rd { b: &raw, at: 0 };
        match r.u8() {
            Some(0) => {
                let (Some(stage), Some(hash), Some(code)) = (r.u32(), r.u64(), r.vec32()) else { continue };
                codes.insert((stage, hash), code);
            }
            Some(1) => {
                if let Some((k, v)) = parse_variant_v1(&raw) {
                    variants.entry(k).or_insert(v);
                }
            }
            Some(3) => {
                if let Some((k, v)) = parse_variant_v2(&raw) {
                    variants.entry(k).or_insert(v);
                }
            }
            Some(2 | 4..=6) => {}
            _ => break,
        }
    }
    Ok((codes, variants))
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let arg = |n: &str| a.iter().position(|x| x == n).and_then(|i| a.get(i + 1)).cloned();
    let Some(recipes) = arg("--recipes") else {
        eprintln!("usage: shc-bvh-walks --recipes <file> [--programs] [--dump N] [--emit]");
        std::process::exit(2);
    };
    let per_program = a.iter().any(|x| x == "--programs");
    let emit = a.iter().any(|x| x == "--emit");
    let spirv_val = emit && std::process::Command::new("spirv-val").arg("--version").output().is_ok_and(|o| o.status.success());
    // (layout, counter) -> modules
    let mut emitted: BTreeMap<(&str, String), usize> = BTreeMap::new();
    let dump: Option<usize> = arg("--dump").and_then(|d| d.parse().ok());
    let (codes, variants) = read_recipes(Path::new(&recipes)).unwrap_or_else(|e| {
        eprintln!("{e}");
        std::process::exit(1)
    });

    let mut programs = 0usize;
    let mut decode_failed = 0usize;
    let mut bvh_programs = 0usize;
    let mut translate_failed = 0usize;
    let mut decoded_sites = 0usize;
    let mut ir_sites = 0usize;
    let mut count_mismatch = 0usize;
    let mut recognised = 0usize;
    let mut programs_all_recognised = 0usize;
    let mut by_op: BTreeMap<String, usize> = BTreeMap::new();
    let mut reasons: BTreeMap<String, usize> = BTreeMap::new();
    let mut kinds: BTreeMap<String, usize> = BTreeMap::new();
    let mut walk_loops = 0usize;
    let mut seen = 0usize;
    for ((stage, hash), code) in &codes {
        programs += 1;
        let Ok(decoded) = decode_program(code) else {
            decode_failed += 1;
            continue;
        };
        let ops: Vec<u32> = decoded
            .instructions
            .iter()
            .filter(|i| matches!(i.opcode, Opcode::ImageBvhIntersectRay | Opcode::ImageBvh8IntersectRay))
            .map(|i| i.opcode_id)
            .collect();
        if ops.is_empty() {
            continue;
        }
        bvh_programs += 1;
        decoded_sites += ops.len();
        for op in &ops {
            *by_op.entry(format!("op 0x{op:02x}")).or_default() += 1;
        }
        let v = variants.get(&(*stage, *hash));
        let mut compute = ComputeMeta::default();
        let info = v.map(|v| v.input_info.as_slice()).unwrap_or(&[]);
        if *stage == 3 && info.len() >= 16 {
            let w = |o: usize| u32::from_le_bytes(info[o..o + 4].try_into().unwrap_or_default());
            let [x, y, z] = [w(0), w(4), w(8)].map(|v| v.max(1));
            if x.saturating_mul(y).saturating_mul(z) <= 1024 {
                compute.workgroup_size = [x, y, z];
            }
            compute.lds_size_dwords = w(12);
            compute.inputs = ComputeInputs::decode(info);
        }
        let input = psvi_shc::TranslateInput {
            stage: Stage::from_raw(*stage).unwrap_or(Stage::Compute),
            code,
            user_data_base: v.map_or(0, |v| v.user_data_base),
            user_data_count: v.map_or(16, |v| v.user_data_count),
            wave_size: v.map_or(64, |v| if v.wave_size == 0 { 64 } else { v.wave_size }),
            shader_hash: *hash,
            compute,
            reference: psvi_shc::ReferenceInputs { input_info: info, ..Default::default() },
        };
        let prog = match psvi_shc::translate(&input) {
            Ok(p) => p,
            Err(e) => {
                translate_failed += 1;
                *reasons.entry(format!("translate failed: {}", e.to_string().chars().take(60).collect::<String>())).or_default() += ops.len();
                if per_program {
                    println!("{stage} {hash:016x} intersects {} translate failed: {e}", ops.len());
                }
                continue;
            }
        };
        let ir = prog.ir();
        if dump == Some(seen) {
            for b in &ir.blocks {
                println!("block {:?} header={} cont={:?} merge={:?} -> {:?}", b.id, b.is_loop_header, b.continue_bb, b.merge_bb, b.terminator);
                for i in &b.insts {
                    println!("  %{} {:?} = {:?}", i.id.0, i.ty, i.op);
                }
            }
        }
        seen += 1;
        if emit {
            for (name, layout) in [("v0", LayoutVersion::V0), ("v1", LayoutVersion::V1)] {
                let mut count = |k: String| *emitted.entry((name, k)).or_default() += 1;
                match prog.emit(&HostProfile { layout, ..HostProfile::default() }) {
                    Ok(m) => {
                        count("emitted".into());
                        if m.gaps.iter().any(|g| g == "BVH operation") {
                            count("with the BVH operation gap".into());
                        }
                        if m.gaps.is_empty() {
                            count("with no gap".into());
                        }
                        for g in &m.gaps {
                            count(format!("gap: {}", g.chars().take(70).collect::<String>()));
                        }
                        if spirv_val {
                            let path = std::env::temp_dir().join(format!("shc-bvh-walks-{}.spv", std::process::id()));
                            let bytes: Vec<u8> = m.spirv.iter().flat_map(|w| w.to_le_bytes()).collect();
                            let ok = std::fs::write(&path, bytes).is_ok()
                                && std::process::Command::new("spirv-val")
                                    .args(["--target-env", "vulkan1.3"])
                                    .arg(&path)
                                    .output()
                                    .is_ok_and(|o| o.status.success());
                            let _ = std::fs::remove_file(&path);
                            count(if ok { "spirv-val clean".into() } else { "spirv-val rejects".into() });
                        }
                    }
                    Err(e) => count(format!("emit failed: {}", e.to_string().chars().take(120).collect::<String>())),
                }
            }
        }
        let report = analyze_bvh_walks(ir);
        ir_sites += report.sites.len();
        if report.sites.len() != ops.len() {
            count_mismatch += 1;
            *reasons.entry("intersect removed or duplicated in IR".into()).or_default() += ops.len().abs_diff(report.sites.len());
        }
        walk_loops += report.walk_loops();
        let mut ok = 0usize;
        for s in &report.sites {
            match &s.status {
                WalkStatus::Recognised(w) => {
                    ok += 1;
                    *kinds.entry(w.summary_class()).or_default() += 1;
                }
                WalkStatus::NotRecognised(r) => *reasons.entry(r.to_string()).or_default() += 1,
            }
        }
        recognised += ok;
        if ok == ops.len() && ok == report.sites.len() {
            programs_all_recognised += 1;
        }
        if per_program {
            println!("{stage} {hash:016x} wave {} intersects {} (IR {}) recognised {} walk loops {}", input.wave_size, ops.len(), report.sites.len(), ok, report.walk_loops());
            for s in &report.sites {
                println!("    {s}");
            }
        }
    }
    println!("programs {programs} (decode failed {decode_failed})");
    println!("programs with an intersect {bvh_programs} (translate failed {translate_failed}, IR count differs {count_mismatch})");
    println!("intersects decoded {decoded_sites}, in IR {ir_sites}, recognised in a walk loop {recognised}, walk loops {walk_loops}");
    println!("programs with every intersect recognised {programs_all_recognised}");
    for (k, n) in &by_op {
        println!("  {k}: {n}");
    }
    for (k, n) in &kinds {
        println!("  recognised {k}: {n}");
    }
    for (k, n) in &reasons {
        println!("  not recognised, {k}: {n}");
    }
    if emit {
        println!("emitted programs with an intersect{}:", if spirv_val { "" } else { " (spirv-val not on PATH)" });
        for ((layout, k), n) in &emitted {
            println!("  {layout} {k}: {n}");
        }
    }
}
