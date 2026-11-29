//! `shc-meter --recipes <file> --store <file> --out <file.tsv> [--threads N] [--limit N] [--stage S] [--keep-spv DIR]
//!  [--dump DIR] [--module HEXID]`
//!
//! The corpus meter of psvi-shc. For EVERY stored reference module named by the recipes (one row
//! per distinct module id), compiles exactly the inputs the reference had (code, back code, stage,
//! input info, user-data count/base, wave size, specialization, push window) and reports:
//! compiled / `spirv-val --target-env vulkan1.3` clean / interface equal to the stored module
//! (descriptor set/binding/kind/array length, push-constant block, stage inputs/outputs), plus the
//! first failure as a reason class. Writes one machine-readable row per module to `--out` and
//! prints a compact table by stage and the top reason classes. Read-only on recipes and store.
//! CPU only: nothing here touches a GPU.

use psvi_shc::ShaderCompiler;
use psvi_shc::ir::LayoutVersion;
use psvi_shc_review::{
    OwnedRecipe, all_guarded, bindable, diff, interface, layout_diff, our_lists, reason_class, reference_lists, reference_prefix,
    resource_diff, srt_parity, synthetic_word,
};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt::Write as _;
use std::fs;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

#[derive(Clone, Debug, Default)]
struct Row {
    compiled: bool,
    val_clean: bool,
    iface_equal: bool,
    has_ref: bool,
    /// first failure class (empty when everything passed)
    reason: String,
    val_reason: String,
    iface_reason: String,
    unconsumed: String,
    /// resource lists equal to the reference module's (count, order, class, access, pairs, user data)
    res_equal: bool,
    res_reason: String,
    /// bindable by the existing backend (see `psvi_shc_review::bindable`)
    bindable: bool,
    bind_reason: String,
    /// not bindable only because of resource counts (array lengths: more buffers/images/samplers
    /// found or live than the reference has): a discovery / memory-path matter (SHCBIND)
    discovery_only: bool,
    /// gap classes of the module (places it does not compute what the reference does), `;`-joined
    gaps: String,
    /// shader-data layout equal to the stored module's (empty) or the first difference
    layout: String,
    /// flattened SRT equal to the stored plan's (empty) or the first difference
    srt: String,
    /// pixel stage: located inputs and outputs equal to the stored module's (empty) or the difference
    pixel_io: String,
    /// READY to replace the stored module: compute, spirv-val clean, bindable, resource lists
    /// equal, no gaps, same shader-data layout, same flattened SRT
    ready: bool,
    /// mesh stage (SHCMESH): first structural difference from the stored module (empty = equal)
    mesh: String,
    /// image operation classes of the module (`;`-joined; SHCBIND): op, operands, dimension,
    /// numeric class / storage
    image_ops: String,
}

/// Image operation classes of a program (SHCBIND): what kinds of image work the corpus needs.
fn image_op_classes(ir: &psvi_shc::ir::IrProgram) -> String {
    use psvi_shc::ir::IrOp;
    use std::collections::BTreeSet;
    let (slots, _) = psvi_shc::spirv::images::plan(ir);
    let kind = |img: u32| match slots.get(img as usize) {
        Some(Ok(s)) => {
            let d = match s.dimension {
                1 => "1d",
                2 => "1darr",
                3 => "2d",
                4 => "3d",
                5 if s.cube => "cube",
                5 => "2darr",
                6 => "2dms",
                7 => "2dmsarr",
                _ => "?",
            };
            let c = match (s.storage, s.atomic, s.numeric_class) {
                (_, true, _) => "atomic",
                (true, _, 2) => "storage-u",
                (true, _, _) => "storage-f",
                (false, _, 2) => "u",
                (false, _, 3) => "s",
                (false, _, _) if s.depth => "depth",
                _ => "f",
            };
            format!("{d}:{c}")
        }
        Some(Err(psvi_shc::spirv::images::NoSlot::Heap)) => "heap".into(),
        _ => "refused".into(),
    };
    let mut set = BTreeSet::new();
    for i in ir.blocks.iter().flat_map(|b| b.insts.iter()) {
        let c = match &i.op {
            IrOp::ImageSample { image, lod, bias, dref, offset, grad, .. } => format!(
                "sample{}{}{}{}{}:{}",
                if dref.is_some() { "_c" } else { "" },
                if !grad.is_empty() { "_d" } else { "" },
                if bias.is_some() { "_b" } else { "" },
                if lod.is_some() { "_l" } else { "" },
                if offset.is_some() { "_o" } else { "" },
                kind(image.0)
            ),
            IrOp::ImageGather4 { image, dref, offset, .. } => {
                format!("gather4{}{}:{}", if dref.is_some() { "_c" } else { "" }, if offset.is_some() { "_o" } else { "" }, kind(image.0))
            }
            IrOp::ImageLoad { image, lod, .. } => format!("load{}:{}", if lod.is_some() { "_mip" } else { "" }, kind(image.0)),
            IrOp::ImageStore { image, lod, .. } => format!("store{}:{}", if lod.is_some() { "_mip" } else { "" }, kind(image.0)),
            IrOp::ImageAtomic { image, op, .. } => format!("atomic_{op:?}:{}", kind(image.0)),
            IrOp::ImageQuerySize { image, .. } => format!("resinfo:{}", kind(image.0)),
            IrOp::ImageQueryLod { image, .. } => format!("get_lod:{}", kind(image.0)),
            _ => continue,
        };
        set.insert(c);
    }
    set.into_iter().collect::<Vec<_>>().join(";")
}

fn spirv_val(path: &Path, words: &[u32]) -> Result<(), String> {
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    fs::write(path, &bytes).map_err(|e| format!("write: {e}"))?;
    match Command::new("spirv-val").args(["--target-env", "vulkan1.3"]).arg(path).output() {
        Ok(o) if o.status.success() => Ok(()),
        Ok(o) => {
            let err = String::from_utf8_lossy(&o.stderr);
            let first = err.lines().find(|l| l.starts_with("error")).or_else(|| err.lines().next()).unwrap_or("");
            Err(reason_class(first.trim_start_matches("error: ").trim_start_matches("line N: ")))
        }
        Err(e) => Err(format!("spirv-val not runnable: {e}")),
    }
}

#[allow(clippy::too_many_arguments)]
fn measure(
    r: &OwnedRecipe,
    comp: &ShaderCompiler,
    store: &psvi_shader::Store,
    scratch: Option<&mut psvi_shader::WalkScratch>,
    tmp: &Path,
    keep: Option<&Path>,
    dump: Option<&Path>,
    detail: bool,
    plan_source: bool,
) -> Row {
    let mut row = Row::default();
    // SHC6: --source plan compiles with the reference plan's resources
    let blob = if plan_source { r.stored_plan(store) } else { None };
    if plan_source && blob.is_none() {
        row.reason = "not compiled: no stored plan".into();
        return row;
    }
    let input = match &blob {
        Some(b) => r.input_with(psvi_shc::ResourceSource::ReferencePlan(b.bytes())),
        None => r.input(),
    };
    row.unconsumed = input.reference.unconsumed().join(",");
    let res = catch_unwind(AssertUnwindSafe(|| comp.compile(&input)));
    let module = match res {
        Err(_) => {
            row.reason = "not compiled: PANIC".into();
            return row;
        }
        Ok(Err(e)) => {
            let e = e.to_string();
            if detail {
                eprintln!("module {:016x}: {e}", r.module_id);
            }
            row.reason = format!("not compiled: {}", reason_class(e.split(" at pc ").next().unwrap_or("")));
            return row;
        }
        Ok(Ok(pm)) => pm,
    };
    let (prog, module) = module;
    row.compiled = true;
    row.image_ops = image_op_classes(prog.ir());
    row.gaps = module.gaps.iter().map(|g| reason_class(g)).collect::<Vec<_>>().join(";");
    match spirv_val(tmp, &module.spirv) {
        Ok(()) => row.val_clean = true,
        Err(e) => row.val_reason = e,
    }
    // --keep-spv keeps the modules spirv-val rejects (for diagnosis)
    if let (Some(k), false) = (keep, row.val_clean) {
        let bytes: Vec<u8> = module.spirv.iter().flat_map(|w| w.to_le_bytes()).collect();
        let _ = fs::write(k.join(format!("{:016x}.spv", r.module_id)), bytes);
    }
    match store.find_module(r.module_id).and_then(|ix| store.load_module(ix)) {
        Err(e) => row.iface_reason = format!("stored module not found: {}", reason_class(&e.to_string())),
        Ok(refm) => {
            row.has_ref = true;
            // --dump writes this compiler's module and the stored reference module side by side
            if let Some(d) = dump {
                let b = |w: &[u32]| w.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
                let _ = fs::write(d.join(format!("{:016x}.rust.spv", r.module_id)), b(&module.spirv));
                let _ = fs::write(d.join(format!("{:016x}.ref.spv", r.module_id)), b(refm.spirv()));
                let _ = fs::write(d.join(format!("{:016x}.code.bin", r.module_id)), b(&r.code));
            }
            let ours = our_lists(prog.ir());
            let theirs = reference_prefix(&reference_lists(&refm), &r.specialization);
            if detail {
                eprintln!("module {:016x}\n  rust      {ours:?}\n  reference {theirs:?}", r.module_id);
                let (a, b) = (interface(&module.spirv), interface(refm.spirv()));
                eprintln!("  spec {:?}", psvi_shader::Specialization::decode(&r.specialization));
                eprintln!("  rust iface      {:?}\n  reference iface {:?}", a, b);
                eprintln!("  gaps {:?}", module.gaps);
                for b in &prog.ir().resources.buffers {
                    eprintln!("  buffer {:?} source {:?} identity {:?}", b.id, b.source, b.identity);
                }
                if std::env::var_os("SHC_RAW_IR").is_some() {
                    let raw = psvi_shc::translate::translate_program(
                        &psvi_shc::decode::decode_program(&r.code).unwrap(),
                        &psvi_shc::translate::TranslateConfig {
                            stage: input.stage, shader_hash: r.hash, wave_size: 64, user_data_base: r.user_data_base,
                            user_data_count: r.user_data_count, compute: input.compute, run_optimizations: false, mesh: None, mode: Default::default(), keep_scalar_reads_split: false,
                        },
                    );
                    if let Ok(ir) = raw {
                        let ops: std::collections::HashMap<u32, String> = ir.blocks.iter().flat_map(|bl| bl.insts.iter().map(move |i| (i.id.0, format!("b{} {:?}", bl.id.0, i.op)))).collect();
                        for b in &ir.resources.buffers {
                            let mut v = b.identity.first().copied().unwrap_or(0);
                            let mut line = format!("  raw buffer {:?}:", b.id);
                            for _ in 0..4 {
                                let o = ops.get(&v).cloned().unwrap_or_default();
                                line.push_str(&format!(" [{v}: {}]", o.chars().take(160).collect::<String>()));
                                match o.split("ValueId(").nth(1).and_then(|t| t.split(')').next()).and_then(|t| t.parse().ok()) {
                                    Some(n) if o.contains("Phi") => v = n,
                                    _ => break,
                                }
                            }
                            eprintln!("{line}");
                        }
                    }
                }
            }
            match resource_diff(&ours, &theirs) {
                None => row.res_equal = true,
                Some(d) => row.res_reason = d,
            }
            if r.stage == 4 {
                // mesh stage (SHCMESH): structure against the stored module
                let (a, b) = (psvi_shc_review::mesh::structure(&module.spirv), psvi_shc_review::mesh::structure(refm.spirv()));
                row.mesh = psvi_shc_review::mesh::structure_diff(&a, &b).unwrap_or_default();
            }
            let (ia, ib) = (interface(&module.spirv), interface(refm.spirv()));
            if r.stage == 2 || r.stage == 1 {
                row.pixel_io = psvi_shc_review::pixel_io_diff(&ia, &ib).unwrap_or_default();
            }
            match bindable(&ia, &ib) {
                None => row.bindable = true,
                // the bindable reasons carry binding kinds, not ids: kept as they are (SHCBIND)
                Some(d) => row.bind_reason = d,
            }
            row.discovery_only = !row.bindable && psvi_shc_review::bindable_modulo_counts(&ia, &ib).is_none();
            match diff(&ia, &ib) {
                None => row.iface_equal = true,
                Some(d) => row.iface_reason = reason_class(&d),
            }
            row.layout = match refm.info() {
                Ok(ri) => layout_diff(&module, &ri).unwrap_or_default(),
                Err(e) => format!("module info: {}", reason_class(&e.to_string())),
            };
            // plan source: every scalar read has the reference's slot by construction
            // (psvi_shc_ir::refplan::apply_srt); the walk comparison applies to own discovery
            row.srt = if plan_source { String::new() } else { match (store.find_program(&r.key).and_then(|ix| store.load_plan(ix)), scratch) {
                (Ok(plan), Some(sc)) => srt_parity(&plan, prog.ir(), sc).err().unwrap_or_default(),
                (Err(e), _) => format!("stored plan: {}", reason_class(&e.to_string())),
                (_, None) => "no walk scratch".into(),
            } };
        }
    }
    // SHC5: pixel and vertex modules are READY under the same gate plus equal stage I/O
    row.ready = (r.stage == 3 || ((r.stage == 2 || r.stage == 1) && row.pixel_io.is_empty() && row.has_ref))
        && row.val_clean
        && row.bindable
        && row.res_equal
        && row.gaps.is_empty()
        && row.layout.is_empty()
        && row.srt.is_empty();
    row.reason = if !row.val_clean {
        format!("spirv-val: {}", row.val_reason)
    } else if !row.iface_equal {
        format!("interface: {}", row.iface_reason)
    } else {
        String::new()
    };
    row
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let arg = |n: &str| a.iter().position(|x| x == n).and_then(|i| a.get(i + 1)).cloned();
    let (Some(recipes), Some(store), Some(out)) = (arg("--recipes"), arg("--store"), arg("--out")) else {
        eprintln!(
            "usage: shc-meter --recipes <file> --store <file> --out <file.tsv> [--threads N] [--limit N] [--stage compute|pixel|vertex|mesh] [--keep-spv DIR] [--modules FILE] [--every N] [--module ID] [--resources-detail] [--source own|plan]"
        );
        std::process::exit(2);
    };
    let threads: usize = arg("--threads")
        .and_then(|t| t.parse().ok())
        .unwrap_or_else(|| std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4));
    let limit: usize = arg("--limit").and_then(|t| t.parse().ok()).unwrap_or(usize::MAX);
    let only_stage = arg("--stage");
    let keep = arg("--keep-spv").map(PathBuf::from);
    let dump = arg("--dump").map(PathBuf::from);
    if let Some(d) = &dump {
        fs::create_dir_all(d).expect("create --dump dir");
    }
    let detail = a.iter().any(|x| x == "--resources-detail");
    // --source own|plan (SHC6): resources from our discovery (default) or the reference plan
    let plan_source = match arg("--source").as_deref() {
        None | Some("own") => false,
        Some("plan") => true,
        Some(o) => panic!("--source {o}: own or plan"),
    };
    println!("resource source: {}", if plan_source { "reference plan" } else { "own discovery" });
    let only_module = arg("--module").and_then(|m| u64::from_str_radix(m.trim_start_matches("0x"), 16).ok());
    // --modules FILE: module ids (hex, first column) to measure; --every N: every Nth module (sampled runs)
    let only_modules: Option<HashSet<u64>> = arg("--modules").map(|f| {
        fs::read_to_string(&f)
            .expect("read --modules")
            .lines()
            .filter_map(|l| l.split_whitespace().next())
            .filter_map(|m| u64::from_str_radix(m.trim_start_matches("0x"), 16).ok())
            .collect()
    });
    let every: usize = arg("--every").and_then(|t| t.parse().ok()).unwrap_or(1).max(1);
    let mut nth = 0usize;
    if let Some(k) = &keep {
        fs::create_dir_all(k).expect("create --keep-spv dir");
    }
    psvi_shader::init(true, true).ok();
    let rec = psvi_shader::Recipes::open(Path::new(&recipes)).expect("open recipes");
    let st = psvi_shader::Store::open(Path::new(&store)).expect("open store");
    let info = rec.info().expect("recipes info");

    let mut seen = HashSet::new();
    let mut not_stored = 0usize;
    let mut work: Vec<OwnedRecipe> = Vec::new();
    for i in 0..info.variant_count {
        let Ok(r) = rec.get(i) else { continue };
        if !seen.insert(r.module_id) {
            continue;
        }
        if st.find_module(r.module_id).is_err() {
            not_stored += 1;
            continue;
        }
        let o = OwnedRecipe::from_recipe(&r);
        if only_module.is_some_and(|m| m != o.module_id) {
            continue;
        }
        if only_stage.as_deref().is_some_and(|s| s != o.stage_class()) {
            continue;
        }
        if only_modules.as_ref().is_some_and(|m| !m.contains(&o.module_id)) {
            continue;
        }
        nth += 1;
        if (nth - 1) % every != 0 {
            continue;
        }
        work.push(o);
        if work.len() >= limit {
            break;
        }
    }
    drop(rec);
    eprintln!("{} stored reference modules to measure ({not_stored} recipe module ids have no stored module and are skipped)", work.len());
    let comp = ShaderCompiler::with_layout(LayoutVersion::V0);
    let tmpdir = PathBuf::from(&out).with_extension("tmp.d");
    fs::create_dir_all(&tmpdir).expect("create temp dir beside --out");
    let next = AtomicUsize::new(0);
    let rows: Mutex<Vec<Option<Row>>> = Mutex::new(vec![None; work.len()]);
    // the flattened-SRT parity walks serve every walker load from synthetic memory
    let load = |a: u64| Some(synthetic_word(a));
    let guarded = psvi_shader::WalkerGuard::scoped(all_guarded(), &load, || std::thread::scope(|sc| {
        for t in 0..threads.max(1) {
            let (work, comp, st, next, rows, tmpdir, keep, dump) =
                (&work, &comp, &st, &next, &rows, &tmpdir, keep.as_deref(), dump.as_deref());
            sc.spawn(move || {
                let tmp = tmpdir.join(format!("t{t}.spv"));
                let mut scratch = psvi_shader::WalkScratch::new().ok();
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    let Some(r) = work.get(i) else { break };
                    let row = measure(r, comp, st, scratch.as_mut(), &tmp, keep, dump, detail, plan_source);
                    if let Ok(mut g) = rows.lock() {
                        g[i] = Some(row);
                    }
                }
                let _ = fs::remove_file(&tmp);
            });
        }
    }));
    if let Err(e) = guarded {
        eprintln!("walker guard: {e} (flattened-SRT parity not measured)");
    }
    let _ = fs::remove_dir(&tmpdir);
    let rows: Vec<Row> = rows.into_inner().unwrap_or_default().into_iter().map(Option::unwrap_or_default).collect();

    let mut tsv = String::from(
        "stage\tprogram_hash\tmodule_id\tcompiled\tspirv_val_clean\tinterface_equal\treason\tspirv_val_reason\tinterface_reason\tunconsumed_inputs\tresources_equal\tresource_reason\tbindable\tbind_reason\tdiscovery_only\tgaps\tlayout\tsrt\tready\tmesh_structure\timage_ops\tsource\n",
    );
    // mesh stage (SHCMESH): [compared, structure equal] and difference classes
    let mut mesh_table = [0usize; 2];
    let mut mesh_reasons: BTreeMap<(&str, String), usize> = BTreeMap::new();
    // stage -> [modules, programs, compiled, val, iface, both, bindable, val+bindable]
    let mut table: BTreeMap<&str, [usize; 8]> = BTreeMap::new();
    let mut progs: HashMap<&str, HashSet<u64>> = HashMap::new();
    let mut reasons: BTreeMap<(&str, String), usize> = BTreeMap::new();
    let mut iface_reasons: BTreeMap<(&str, String), usize> = BTreeMap::new();
    let mut res_reasons: BTreeMap<(&str, String), usize> = BTreeMap::new();
    let mut bind_reasons: BTreeMap<(&str, String), usize> = BTreeMap::new();
    // stage -> modules not bindable only because of resource counts (SHCBIND)
    let mut discovery_only: BTreeMap<&str, usize> = BTreeMap::new();
    // stage -> [compared, equal]
    let mut res_table: BTreeMap<&str, [usize; 2]> = BTreeMap::new();
    // stage -> [no gaps, layout equal, flattened SRT equal, ready]
    let mut ready_table: BTreeMap<&str, [usize; 4]> = BTreeMap::new();
    let mut gap_reasons: BTreeMap<(&str, String), usize> = BTreeMap::new();
    let mut image_ops: BTreeMap<(&str, String), usize> = BTreeMap::new();
    let mut srt_reasons: BTreeMap<(&str, String), usize> = BTreeMap::new();
    let mut layout_reasons: BTreeMap<(&str, String), usize> = BTreeMap::new();
    for (r, row) in work.iter().zip(&rows) {
        let s = r.stage_class();
        let _ = writeln!(
            tsv,
            "{s}\t{:016x}\t{:016x}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            r.hash,
            r.module_id,
            u8::from(row.compiled),
            u8::from(row.val_clean),
            u8::from(row.iface_equal),
            row.reason,
            row.val_reason,
            row.iface_reason,
            row.unconsumed,
            u8::from(row.res_equal),
            row.res_reason,
            u8::from(row.bindable),
            row.bind_reason,
            u8::from(row.discovery_only),
            row.gaps,
            row.layout,
            row.srt,
            u8::from(row.ready),
            row.mesh,
            row.image_ops,
            if plan_source { "plan" } else { "own" }
        );
        if r.stage == 4 && row.compiled && row.has_ref {
            mesh_table[0] += 1;
            mesh_table[1] += usize::from(row.mesh.is_empty());
            if !row.mesh.is_empty() {
                *mesh_reasons.entry((s, row.mesh.clone())).or_default() += 1;
            }
        }
        if row.compiled {
            let e = ready_table.entry(s).or_default();
            e[0] += usize::from(row.gaps.is_empty());
            e[1] += usize::from(row.layout.is_empty() && row.has_ref);
            e[2] += usize::from(row.srt.is_empty() && row.has_ref);
            e[3] += usize::from(row.ready);
            for c in row.image_ops.split(';').filter(|c| !c.is_empty()) {
                *image_ops.entry((s, c.to_string())).or_default() += 1;
            }
            for g in row.gaps.split(';').filter(|g| !g.is_empty()) {
                *gap_reasons.entry((s, g.to_string())).or_default() += 1;
            }
            if !row.srt.is_empty() {
                *srt_reasons.entry((s, row.srt.clone())).or_default() += 1;
            }
            if !row.layout.is_empty() {
                *layout_reasons.entry((s, row.layout.clone())).or_default() += 1;
            }
        }
        let e = table.entry(s).or_default();
        e[0] += 1;
        progs.entry(s).or_default().insert(r.hash);
        e[2] += usize::from(row.compiled);
        e[3] += usize::from(row.val_clean);
        e[4] += usize::from(row.iface_equal);
        e[5] += usize::from(row.val_clean && row.iface_equal);
        e[6] += usize::from(row.bindable);
        e[7] += usize::from(row.val_clean && row.bindable);
        if row.compiled && !row.bindable {
            *bind_reasons.entry((s, row.bind_reason.clone())).or_default() += 1;
            *discovery_only.entry(s).or_default() += usize::from(row.discovery_only);
        }
        if !row.reason.is_empty() {
            *reasons.entry((s, row.reason.clone())).or_default() += 1;
        }
        if row.has_ref {
            let e = res_table.entry(s).or_default();
            e[0] += 1;
            e[1] += usize::from(row.res_equal);
            if !row.res_equal {
                *res_reasons.entry((s, row.res_reason.clone())).or_default() += 1;
            }
        }
        if row.compiled && !row.iface_equal {
            *iface_reasons.entry((s, row.iface_reason.clone())).or_default() += 1;
        }
    }
    fs::write(&out, tsv).expect("write --out");
    let hdr = ["stage", "modules", "programs", "compiled", "spirv-val", "iface-eq", "val+eq", "bindable", "val+bind"];
    println!("{:<8} {:>7} {:>8} {:>8} {:>9} {:>8} {:>7} {:>8} {:>8}", hdr[0], hdr[1], hdr[2], hdr[3], hdr[4], hdr[5], hdr[6], hdr[7], hdr[8]);
    let mut tot = [0usize; 8];
    let line = |s: &str, e: &[usize; 8]| {
        println!("{:<8} {:>7} {:>8} {:>8} {:>9} {:>8} {:>7} {:>8} {:>8}", s, e[0], e[1], e[2], e[3], e[4], e[5], e[6], e[7]);
    };
    for (s, e) in &mut table {
        e[1] = progs.get(s).map_or(0, HashSet::len);
        line(s, e);
        for k in 0..8 {
            tot[k] += e[k];
        }
    }
    line("total", &tot);
    let top = |m: &BTreeMap<(&str, String), usize>, title: &str| {
        let mut v: Vec<_> = m.iter().collect();
        v.sort_by(|a, b| b.1.cmp(a.1));
        println!("\n{title}");
        for ((s, c), n) in v.into_iter().take(25) {
            println!("{n:6}  {s:<8} {c}");
        }
    };
    top(&reasons, "first failure classes (top 25):");
    top(&iface_reasons, "interface difference classes among compiled modules (top 25):");
    println!("\nresource lists equal to the reference module's (buffers/images/samplers/pairs/user data):");
    for (s, e) in &res_table {
        println!("{:<8} {:>6} / {:<6} {:5.1}%", s, e[1], e[0], 100.0 * e[1] as f64 / e[0].max(1) as f64);
    }
    top(&res_reasons, "resource-list difference classes (top 25):");
    top(&bind_reasons, "not-bindable classes among compiled modules (top 25):");
    println!("\nnot bindable ONLY because of resource counts (array lengths: discovery / live buffers):");
    for (s, n) in &discovery_only {
        println!("{s:<8} {n:>6}");
    }
    println!("\nsemantic readiness among compiled modules (no gaps / same shader-data layout / same flattened SRT / READY):");
    for (s, e) in &ready_table {
        println!("{:<8} {:>6} {:>6} {:>6} {:>6}", s, e[0], e[1], e[2], e[3]);
    }
    top(&gap_reasons, "gap classes (modules per class, top 25):");
    top(&image_ops, "image operation classes (modules per class, top 25):");
    top(&layout_reasons, "shader-data layout difference classes (top 25):");
    top(&srt_reasons, "flattened-SRT difference classes (top 25):");
    if mesh_table[0] > 0 {
        println!("\nmesh structure equal to the stored module's (model, topology, max vertices/primitives, local size, outputs, built-ins written): {} / {}", mesh_table[1], mesh_table[0]);
        top(&mesh_reasons, "mesh structure difference classes (top 25):");
    }
}
