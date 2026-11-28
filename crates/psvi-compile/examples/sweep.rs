//! Sweep over the shader store: build layouts, shader modules and pipelines for stored modules
//! and stored graphics pipeline keys, report failures by class and driver compile times; check
//! pipeline-key parity against oracle dumps.
//!
//! ```text
//! sweep --store <dir|.shaders> [--compute N] [--graphics N] [--seed S] [--threads T]
//!       [--real-gpu] [--no-validation] [--twice] [--oracle <dir>]... [--out report.json]
//! ```
//! Lavapipe by default (`VK_DRIVER_FILES` should point at the lvp ICD). `--real-gpu` needs
//! `PSVI_ALLOW_REAL_GPU=1` and only creates modules, layouts and pipelines (the device cannot
//! submit). `--twice` creates every pipeline a second time with the now warm driver cache.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use psvi_compile::facts::module_facts;
use psvi_pipeline::device::{CompileDeviceConfig, PipelineDevice};
use psvi_pipeline::key::GraphicsPipelineKey;
use psvi_pipeline::layout::{PipelineLayoutDesc, Stage};
use psvi_pipeline::rect_list::{RectListParameter, interface_locations};
use psvi_pipeline::vk::{
    DriverCache, Layout, ShaderModule, create_compute, create_graphics, create_graphics_libraries,
};
use psvi_shader::{RecordKind, Store};
use serde::Serialize;

struct Args {
    store: PathBuf,
    compute: usize,
    graphics: usize,
    seed: u64,
    threads: usize,
    real_gpu: bool,
    validation: bool,
    twice: bool,
    gpl: bool,
    oracles: Vec<PathBuf>,
    out: Option<PathBuf>,
}

fn args() -> Args {
    let mut a = Args {
        store: PathBuf::new(),
        compute: 200,
        graphics: 100,
        seed: 1,
        threads: 1,
        real_gpu: false,
        validation: true,
        twice: false,
        gpl: false,
        oracles: vec![],
        out: None,
    };
    let mut it = std::env::args().skip(1);
    while let Some(x) = it.next() {
        let mut v = || it.next().unwrap_or_else(|| panic!("{x} needs a value"));
        match x.as_str() {
            "--store" => a.store = v().into(),
            "--compute" => a.compute = parse_n(&v()),
            "--graphics" => a.graphics = parse_n(&v()),
            "--seed" => a.seed = v().parse().unwrap(),
            "--threads" => a.threads = v().parse().unwrap(),
            "--real-gpu" => a.real_gpu = true,
            "--no-validation" => a.validation = false,
            "--twice" => a.twice = true,
            "--gpl" => a.gpl = true,
            "--oracle" => a.oracles.push(v().into()),
            "--out" => a.out = Some(v().into()),
            _ => panic!("unknown argument {x}"),
        }
    }
    if a.store.as_os_str().is_empty() {
        a.store = std::env::var_os("PSVI_SHADER_STORE")
            .map(PathBuf::from)
            .expect("--store or PSVI_SHADER_STORE");
    }
    a
}

fn parse_n(s: &str) -> usize {
    if s == "all" {
        usize::MAX
    } else {
        s.parse().unwrap()
    }
}

/// Deterministic sample of `n` of `v` (Fisher-Yates prefix with xorshift).
fn sample<T: Clone>(v: &[T], n: usize, seed: u64) -> Vec<T> {
    let mut v = v.to_vec();
    let n = n.min(v.len());
    let mut x = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    for i in 0..n {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        let j = i + (x % (v.len() - i) as u64) as usize;
        v.swap(i, j);
    }
    v.truncate(n);
    v
}

#[derive(Default, Serialize)]
struct Times {
    count: usize,
    median_ms: f64,
    p95_ms: f64,
    max_ms: f64,
    total_s: f64,
}

fn times(mut ns: Vec<u64>) -> Times {
    if ns.is_empty() {
        return Times::default();
    }
    ns.sort_unstable();
    let ms = |v: u64| v as f64 / 1e6;
    let q = |p: f64| ns[((ns.len() - 1) as f64 * p).round() as usize];
    Times {
        count: ns.len(),
        median_ms: ms(q(0.5)),
        p95_ms: ms(q(0.95)),
        max_ms: ms(*ns.last().unwrap()),
        total_s: ns.iter().sum::<u64>() as f64 / 1e9,
    }
}

#[derive(Default, Serialize)]
struct Part {
    attempted: usize,
    ok: usize,
    failed_by_class: BTreeMap<String, usize>,
    examples: BTreeMap<String, String>,
    validation_errors: u64,
    validation_by_vuid: BTreeMap<String, usize>,
    validation_examples: BTreeMap<String, String>,
    cold: Times,
    warm: Times,
    by_stage: BTreeMap<String, usize>,
    spirv_words_median: u32,
    gpl_parts: Times,
    gpl_fast_link: Times,
    gpl_optimized_link: Times,
    gpl_failed: BTreeMap<String, usize>,
}

impl Part {
    fn fail(&mut self, class: String, example: String) {
        *self.failed_by_class.entry(class.clone()).or_default() += 1;
        self.examples.entry(class).or_insert(example);
    }
}

fn classify(e: &psvi_pipeline::Error) -> String {
    use psvi_pipeline::Error as E;
    match e {
        E::Vulkan { what, result } => format!("vulkan {what} {result}"),
        E::Unsupported(s) => format!("unsupported: {}", s.split(':').next().unwrap_or(s)),
        E::Layout(l) => format!(
            "layout: {}",
            format!("{l:?}").split(['{', '(']).next().unwrap_or("")
        ),
        other => format!("{other}"),
    }
}

fn vuid(msg: &str) -> String {
    if let Some(i) = msg.find("VUID-") {
        let rest = &msg[i..];
        let end = rest.find([' ', ']', '"']).unwrap_or(rest.len());
        return rest[..end].to_string();
    }
    if let Some(i) = msg.find("MessageID") {
        return msg[i..msg.len().min(i + 30)].to_string();
    }
    msg.chars().take(60).collect()
}

fn take_validation(dev: &PipelineDevice, part: &mut Part) {
    for m in dev.validation().drain() {
        let Some(m) = m.strip_prefix("E: ") else {
            continue;
        };
        let v = vuid(m);
        *part.validation_by_vuid.entry(v.clone()).or_default() += 1;
        part.validation_examples
            .entry(v)
            .or_insert_with(|| m.chars().take(600).collect());
    }
}

#[derive(Default, Serialize)]
struct Parity {
    store_pipeline_keys: usize,
    keys_round_trip_ok: usize,
    keys_decode_errors: usize,
    oracle: Vec<OracleParity>,
}

#[derive(Default, Serialize)]
struct OracleParity {
    dir: String,
    graphics_ops_with_key: usize,
    graphics_distinct_keys: usize,
    graphics_keys_in_store: usize,
    graphics_ops_key_in_store: usize,
    stage_ids_match: usize,
    stage_ids_mismatch: usize,
    color_formats_match: usize,
    color_formats_mismatch: usize,
    topology_match: usize,
    topology_mismatch: usize,
    compute_ops: usize,
    compute_distinct: usize,
    compute_modules_in_store: usize,
    module_ids_in_store: usize,
    module_ids_total: usize,
}

const NONE64: u64 = u64::MAX;

fn u32at(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes(b[o..o + 4].try_into().unwrap())
}
fn u64at(b: &[u8], o: usize) -> u64 {
    u64::from_le_bytes(b[o..o + 8].try_into().unwrap())
}

fn oracle_parity(
    dir: &std::path::Path,
    keys: &HashMap<u64, GraphicsPipelineKey>,
    modules: &HashMap<u64, u32>,
) -> OracleParity {
    let ops = std::fs::read(dir.join("ops.bin")).expect("ops.bin");
    let mut p = OracleParity {
        dir: dir.file_name().unwrap().to_string_lossy().into(),
        ..Default::default()
    };
    let mut gk = HashSet::new();
    let mut ck = HashSet::new();
    let mut mids = HashSet::new();
    for r in ops.chunks_exact(1024) {
        let kind = r[0x15];
        let status = u32at(r, 0x18);
        let flags = u32at(r, 0x1c);
        if status != 0 || flags & 8 == 0 {
            continue;
        }
        let khash = u64at(r, 0x1e0);
        let slot_ids: Vec<u64> = (0..4).map(|s| u64at(r, 0xa0 + s * 0x50 + 0x10)).collect();
        for &m in &slot_ids {
            if m != NONE64 && m != 0 {
                mids.insert(m);
            }
        }
        if kind == 1 {
            p.graphics_ops_with_key += 1;
            gk.insert(khash);
            let Some(k) = keys.get(&khash) else { continue };
            p.graphics_ops_key_in_store += 1;
            let want: Vec<u64> = slot_ids
                .iter()
                .map(|&m| if m == NONE64 { 0 } else { m })
                .collect();
            if want == k.stage_ids {
                p.stage_ids_match += 1;
            } else {
                p.stage_ids_mismatch += 1;
            }
            let mut ok = true;
            for c in 0..8 {
                let o = 0x1f0 + c * 32;
                let vkf = u32at(r, o + 8);
                let slot = u32at(r, o + 24);
                if vkf == u32::MAX || slot == u32::MAX {
                    continue;
                }
                if k.rendering.color_formats.get(slot as usize).copied() != Some(vkf as i32) {
                    ok = false;
                }
            }
            if ok {
                p.color_formats_match += 1;
            } else {
                p.color_formats_mismatch += 1;
            }
            if u32at(r, 0x34c) as i32 == k.static_params.topology {
                p.topology_match += 1;
            } else {
                p.topology_mismatch += 1;
            }
        } else if kind == 2 {
            p.compute_ops += 1;
            ck.insert(khash);
        }
    }
    p.graphics_distinct_keys = gk.len();
    p.graphics_keys_in_store = gk.iter().filter(|h| keys.contains_key(h)).count();
    p.compute_distinct = ck.len();
    p.compute_modules_in_store = ck.iter().filter(|h| modules.contains_key(h)).count();
    p.module_ids_total = mids.len();
    p.module_ids_in_store = mids.iter().filter(|h| modules.contains_key(h)).count();
    p
}

#[derive(Serialize)]
struct Report {
    device: psvi_pipeline::device::DeviceInfo,
    validation: bool,
    store_modules: usize,
    store_modules_by_stage: BTreeMap<String, usize>,
    parity: Parity,
    layouts_distinct: usize,
    compute: Part,
    graphics: Part,
    driver_cache_bytes: usize,
    wall_s: f64,
}

fn main() {
    let a = args();
    let t0 = Instant::now();
    psvi_shader::init(false, true).expect("translator library (build with KYTY_SHADER_LIB_DIR)");
    let store_path = psvi_shader::files::store_file(&a.store).expect("no .shaders file");
    let store = Store::open(&store_path).expect("open store");
    let si = store.info().unwrap();
    eprintln!(
        "store: {} records, {} modules, {} pipelines",
        si.record_count, si.module_count, si.pipeline_count
    );

    // Index records.
    let mut modules: HashMap<u64, u32> = HashMap::new();
    let mut by_stage: BTreeMap<String, usize> = BTreeMap::new();
    let mut compute_ids = Vec::new();
    let mut parity = Parity::default();
    let mut keys: HashMap<u64, GraphicsPipelineKey> = HashMap::new();
    for i in 0..si.record_count {
        let r = store.record(i).unwrap();
        match r.kind {
            RecordKind::Module => {
                let st = Stage::from_raw(r.key.stage);
                *by_stage.entry(format!("{st:?}")).or_default() += 1;
                if modules.insert(r.module_id, i).is_none() && st == Some(Stage::Compute) {
                    compute_ids.push(r.module_id);
                }
            }
            RecordKind::GraphicsPipeline => {
                parity.store_pipeline_keys += 1;
                match GraphicsPipelineKey::from_bytes(&r.pipeline_key) {
                    Ok(k) => {
                        if k.to_bytes()[..] == r.pipeline_key[..] {
                            parity.keys_round_trip_ok += 1;
                        }
                        keys.insert(xxhash_rust::xxh3::xxh3_64(&r.pipeline_key), k);
                    }
                    Err(_) => parity.keys_decode_errors += 1,
                }
            }
            _ => {}
        }
    }
    for d in &a.oracles {
        let p = oracle_parity(d, &keys, &modules);
        eprintln!("oracle {}: {}", p.dir, serde_json::to_string(&p).unwrap());
        parity.oracle.push(p);
    }

    let dev = PipelineDevice::create_compile_device(&CompileDeviceConfig {
        real_gpu: a.real_gpu,
        validation: a.validation,
        print_validation: false,
    })
    .expect("device");
    let mut info = dev.info().clone();
    // The SPIR-V declares the store profile's heap length.
    info.limits.image_heap_capacity = si.profile.image_heap_capacity;
    eprintln!(
        "device: {} ({}), heap {}",
        info.device_name, info.driver_name, info.limits.image_heap_capacity
    );
    let cache = DriverCache::open(&dev, None, u64::MAX).unwrap();
    let layouts: Mutex<HashMap<PipelineLayoutDesc, Arc<Layout>>> = Mutex::new(HashMap::new());
    let get_layout = |d: PipelineLayoutDesc| -> Result<Arc<Layout>, psvi_pipeline::Error> {
        let mut g = layouts.lock().unwrap();
        if let Some(l) = g.get(&d) {
            return Ok(Arc::clone(l));
        }
        let l = Arc::new(Layout::new(&dev, d.clone())?);
        g.insert(d, Arc::clone(&l));
        Ok(l)
    };
    let spirv_of = |id: u64| -> Vec<u32> {
        modules
            .get(&id)
            .and_then(|&i| store.load_module(i).ok())
            .map(|m| m.spirv().to_vec())
            .unwrap_or_default()
    };
    let load = |id: u64| -> Result<ShaderModule, String> {
        let idx = *modules.get(&id).ok_or("module not in store")?;
        let m = store.load_module(idx).map_err(|e| format!("load: {e}"))?;
        let info = m.info().map_err(|e| format!("info: {e}"))?;
        let f = module_facts(&info).ok_or("unknown stage")?;
        ShaderModule::new(&dev, m.spirv(), f).map_err(|e| format!("module: {e}"))
    };

    // Compute sweep.
    let mut cp = Part::default();
    let ids = sample(&compute_ids, a.compute, a.seed);
    eprintln!("compute: {} of {}", ids.len(), compute_ids.len());
    let mut cold = vec![];
    let mut warm = vec![];
    let mut words = vec![];
    for (n, id) in ids.iter().enumerate() {
        cp.attempted += 1;
        let before = dev.validation().error_count();
        let m = match load(*id) {
            Ok(m) => m,
            Err(e) => {
                cp.fail(
                    e.split(':').next().unwrap_or(&e).to_string(),
                    format!("{id:016x}: {e}"),
                );
                continue;
            }
        };
        let idx = modules[id];
        words.push(store.record(idx).map(|r| r.spirv_words).unwrap_or(0));
        let r = PipelineLayoutDesc::build(&[&m.facts], &info.limits)
            .map_err(psvi_pipeline::Error::from)
            .and_then(get_layout)
            .and_then(|l| create_compute(&dev, &l, &m, cache.raw(), true).map(|p| (l, p)));
        match r {
            Ok((l, (_p, t))) => {
                cold.push(t.driver_ns);
                if a.twice {
                    if let Ok((_p2, t2)) = create_compute(&dev, &l, &m, cache.raw(), true) {
                        warm.push(t2.driver_ns);
                    }
                }
                if dev.validation().error_count() == before {
                    cp.ok += 1;
                } else {
                    cp.fail("validation error".into(), format!("{id:016x}"));
                }
            }
            Err(e) => cp.fail(classify(&e), format!("{id:016x}: {e}")),
        }
        take_validation(&dev, &mut cp);
        if (n + 1) % 50 == 0 {
            eprintln!(
                "  compute {}/{} ok {} ({:.0} s)",
                n + 1,
                ids.len(),
                cp.ok,
                t0.elapsed().as_secs_f64()
            );
        }
    }
    cp.validation_errors = cp.validation_by_vuid.values().map(|&v| v as u64).sum();
    cp.cold = times(cold);
    cp.warm = times(warm);
    words.sort_unstable();
    cp.spirv_words_median = words.get(words.len() / 2).copied().unwrap_or(0);

    // Graphics sweep over stored keys.
    let mut gp = Part::default();
    let mut key_list: Vec<(u64, GraphicsPipelineKey)> =
        keys.iter().map(|(h, k)| (*h, *k)).collect();
    key_list.sort_by_key(|(h, _)| *h);
    let ks = sample(&key_list, a.graphics, a.seed);
    let (mut gpl_parts, mut gpl_fast, mut gpl_opt) = (vec![], vec![], vec![]);
    eprintln!("graphics: {} of {}", ks.len(), key_list.len());
    let mut cold = vec![];
    let mut warm = vec![];
    let mut words = vec![];
    for (n, (h, k)) in ks.iter().enumerate() {
        gp.attempted += 1;
        let before = dev.validation().error_count();
        let mut mods: Vec<Option<ShaderModule>> = Vec::new();
        let mut err = None;
        let mut w = 0u32;
        for &id in &k.stage_ids {
            if id == 0 {
                mods.push(None);
                continue;
            }
            match load(id) {
                Ok(m) => {
                    w += store
                        .record(modules[&id])
                        .map(|r| r.spirv_words)
                        .unwrap_or(0);
                    mods.push(Some(m));
                }
                Err(e) => {
                    err = Some(e);
                    break;
                }
            }
        }
        if let Some(e) = err {
            gp.fail(
                e.split(':').next().unwrap_or(&e).to_string(),
                format!("{h:016x}: {e}"),
            );
            continue;
        }
        words.push(w);
        let stage_name = mods
            .iter()
            .flatten()
            .map(|m| format!("{:?}", m.facts.stage))
            .collect::<Vec<_>>()
            .join("+");
        *gp.by_stage.entry(stage_name).or_default() += 1;
        let refs: Vec<&psvi_pipeline::layout::ModuleFacts> =
            mods.iter().flatten().map(|m| &m.facts).collect();
        let st = [
            mods[0].as_ref(),
            mods[1].as_ref(),
            mods[2].as_ref(),
            mods[3].as_ref(),
        ];
        // Rect lists: parameters from the stage interfaces (the stored rect parameters are not
        // exposed by psvi-shader yet): each pixel input at its own location, fed by the vertex
        // export at the same location when exported, else by the k-th export.
        let rect: Vec<RectListParameter> = if k.is_rect_list() {
            let vs = interface_locations(&spirv_of(k.stage_ids[0]));
            let ps = if k.stage_ids[3] != 0 {
                interface_locations(&spirv_of(k.stage_ids[3]))
            } else {
                Default::default()
            };
            let exports = &vs.outputs;
            ps.inputs
                .iter()
                .enumerate()
                .filter(|_| !exports.is_empty())
                .map(|(i, &(loc, flat))| RectListParameter {
                    input_location: if exports.contains(&loc) {
                        loc
                    } else {
                        exports[i % exports.len()]
                    },
                    output_location: loc,
                    flat,
                })
                .collect()
        } else {
            vec![]
        };
        if k.is_rect_list() {
            *gp.by_stage.entry("rect_list".into()).or_default() += 1;
        }
        let r = PipelineLayoutDesc::build(&refs, &info.limits)
            .map_err(psvi_pipeline::Error::from)
            .and_then(get_layout)
            .and_then(|l| {
                create_graphics(&dev, &l, k, st, &rect, cache.raw(), true).map(|p| (l, p))
            });
        match r {
            Ok((l, (_p, t))) => {
                cold.push(t.driver_ns);
                if a.gpl {
                    match create_graphics_libraries(&dev, &l, k, st, &rect, cache.raw())
                        .and_then(|libs| libs.link(cache.raw(), false).map(|f| (libs, f)))
                        .and_then(|(libs, f)| libs.link(cache.raw(), true).map(|o| (libs, f, o)))
                    {
                        Ok((libs, (_f, tf), (_o, to))) => {
                            gpl_parts.push(libs.parts_ns);
                            gpl_fast.push(tf.driver_ns);
                            gpl_opt.push(to.driver_ns);
                        }
                        Err(e) => *gp.gpl_failed.entry(classify(&e)).or_default() += 1,
                    }
                }
                if a.twice {
                    if let Ok((_p2, t2)) =
                        create_graphics(&dev, &l, k, st, &rect, cache.raw(), true)
                    {
                        warm.push(t2.driver_ns);
                    }
                }
                if dev.validation().error_count() == before {
                    gp.ok += 1;
                } else {
                    gp.fail("validation error".into(), format!("{h:016x}"));
                }
            }
            Err(e) => gp.fail(classify(&e), format!("{h:016x}: {e}")),
        }
        take_validation(&dev, &mut gp);
        if (n + 1) % 50 == 0 {
            eprintln!(
                "  graphics {}/{} ok {} ({:.0} s)",
                n + 1,
                ks.len(),
                gp.ok,
                t0.elapsed().as_secs_f64()
            );
        }
    }
    gp.validation_errors = gp.validation_by_vuid.values().map(|&v| v as u64).sum();
    gp.gpl_parts = times(gpl_parts);
    gp.gpl_fast_link = times(gpl_fast);
    gp.gpl_optimized_link = times(gpl_opt);
    gp.cold = times(cold);
    gp.warm = times(warm);
    words.sort_unstable();
    gp.spirv_words_median = words.get(words.len() / 2).copied().unwrap_or(0);

    let report = Report {
        device: info,
        validation: a.validation,
        store_modules: modules.len(),
        store_modules_by_stage: by_stage,
        parity,
        layouts_distinct: layouts.lock().unwrap().len(),
        compute: cp,
        graphics: gp,
        driver_cache_bytes: cache.size().unwrap_or(0),
        wall_s: t0.elapsed().as_secs_f64(),
    };
    let js = serde_json::to_string_pretty(&report).unwrap();
    if let Some(o) = &a.out {
        std::fs::write(o, &js).unwrap();
    }
    println!("{js}");
    let _ = a.threads;
}
