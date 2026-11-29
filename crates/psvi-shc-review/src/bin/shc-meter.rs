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
use psvi_shc_review::{OwnedRecipe, diff, interface, reason_class};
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

fn measure(
    r: &OwnedRecipe,
    comp: &ShaderCompiler,
    store: &psvi_shader::Store,
    tmp: &Path,
    keep: Option<&Path>,
    dump: Option<&Path>,
) -> Row {
    let mut row = Row::default();
    let input = r.input();
    row.unconsumed = input.reference.unconsumed().join(",");
    let res = catch_unwind(AssertUnwindSafe(|| comp.compile(&input)));
    let module = match res {
        Err(_) => {
            row.reason = "not compiled: PANIC".into();
            return row;
        }
        Ok(Err(e)) => {
            let e = e.to_string();
            row.reason = format!("not compiled: {}", reason_class(e.split(" at pc ").next().unwrap_or("")));
            return row;
        }
        Ok(Ok((_, m))) => m,
    };
    row.compiled = true;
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
            }
            match diff(&interface(&module.spirv), &interface(refm.spirv())) {
                None => row.iface_equal = true,
                Some(d) => row.iface_reason = reason_class(&d),
            }
        }
    }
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
            "usage: shc-meter --recipes <file> --store <file> --out <file.tsv> [--threads N] [--limit N] [--stage compute|pixel|vertex|mesh] [--keep-spv DIR]"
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
    let only_module = arg("--module").and_then(|m| u64::from_str_radix(m.trim_start_matches("0x"), 16).ok());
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
    std::thread::scope(|sc| {
        for t in 0..threads.max(1) {
            let (work, comp, st, next, rows, tmpdir, keep, dump) =
                (&work, &comp, &st, &next, &rows, &tmpdir, keep.as_deref(), dump.as_deref());
            sc.spawn(move || {
                let tmp = tmpdir.join(format!("t{t}.spv"));
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    let Some(r) = work.get(i) else { break };
                    let row = measure(r, comp, st, &tmp, keep, dump);
                    if let Ok(mut g) = rows.lock() {
                        g[i] = Some(row);
                    }
                }
                let _ = fs::remove_file(&tmp);
            });
        }
    });
    let _ = fs::remove_dir(&tmpdir);
    let rows: Vec<Row> = rows.into_inner().unwrap_or_default().into_iter().map(Option::unwrap_or_default).collect();

    let mut tsv = String::from(
        "stage\tprogram_hash\tmodule_id\tcompiled\tspirv_val_clean\tinterface_equal\treason\tspirv_val_reason\tinterface_reason\tunconsumed_inputs\n",
    );
    // stage -> [modules, programs, compiled, val, iface, both]
    let mut table: BTreeMap<&str, [usize; 6]> = BTreeMap::new();
    let mut progs: HashMap<&str, HashSet<u64>> = HashMap::new();
    let mut reasons: BTreeMap<(&str, String), usize> = BTreeMap::new();
    let mut iface_reasons: BTreeMap<(&str, String), usize> = BTreeMap::new();
    for (r, row) in work.iter().zip(&rows) {
        let s = r.stage_class();
        let _ = writeln!(
            tsv,
            "{s}\t{:016x}\t{:016x}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            r.hash,
            r.module_id,
            u8::from(row.compiled),
            u8::from(row.val_clean),
            u8::from(row.iface_equal),
            row.reason,
            row.val_reason,
            row.iface_reason,
            row.unconsumed
        );
        let e = table.entry(s).or_default();
        e[0] += 1;
        progs.entry(s).or_default().insert(r.hash);
        e[2] += usize::from(row.compiled);
        e[3] += usize::from(row.val_clean);
        e[4] += usize::from(row.iface_equal);
        e[5] += usize::from(row.val_clean && row.iface_equal);
        if !row.reason.is_empty() {
            *reasons.entry((s, row.reason.clone())).or_default() += 1;
        }
        if row.compiled && !row.iface_equal {
            *iface_reasons.entry((s, row.iface_reason.clone())).or_default() += 1;
        }
    }
    fs::write(&out, tsv).expect("write --out");
    println!("{:<8} {:>7} {:>8} {:>8} {:>10} {:>10} {:>8}", "stage", "modules", "programs", "compiled", "spirv-val", "interface", "both");
    let mut tot = [0usize; 6];
    for (s, e) in &mut table {
        e[1] = progs.get(s).map_or(0, HashSet::len);
        println!("{:<8} {:>7} {:>8} {:>8} {:>10} {:>10} {:>8}", s, e[0], e[1], e[2], e[3], e[4], e[5]);
        for k in 0..6 {
            tot[k] += e[k];
        }
    }
    println!("{:<8} {:>7} {:>8} {:>8} {:>10} {:>10} {:>8}", "total", tot[0], tot[1], tot[2], tot[3], tot[4], tot[5]);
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
}
