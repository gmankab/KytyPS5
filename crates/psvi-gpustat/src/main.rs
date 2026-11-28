//! psvi-gpustat: command-line front end of the static shader study. See README.md.
#![deny(unsafe_code)]

#[allow(unsafe_code)]
mod vkprobe;

use std::collections::{BTreeMap, HashMap};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, mpsc};

use psvi_gpustat::analyze::{ModuleStats, analyze};
use psvi_gpustat::guest::{GuestStats, count as guest_count};
use psvi_gpustat::rewrite::{Variant, apply};
use psvi_gpustat::spirv::Module;
use psvi_gpustat::table::{Table, percentile};
use psvi_gpustat::{GpustatError, Result};

const USAGE: &str = "\
psvi-gpustat scan CODE_DIR OUT_CSV < stream          per-module counts of all modules (stream from gpustat_dump stream)
psvi-gpustat analyze CODE_DIR OUT_CSV FILE.spv...     per-module counts of selected modules (<hash>_<module>.spv)
psvi-gpustat variants OUT_DIR OUT_CSV FILE.spv...     rewrite variants + spirv-opt; counts; spirv-val
psvi-gpustat summary MODULES_CSV WEIGHTS_CSV OUT_DIR [NAMES_TSV]   markdown tables
psvi-gpustat compile OUT_CSV [--real] [--isa DIR] FILE.spv...      driver statistics, compile only
psvi-gpustat devices                                   list Vulkan devices (no device is created)";

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let r = match args.first().map(String::as_str) {
        Some("scan") if args.len() >= 3 => cmd_scan(Path::new(&args[1]), Path::new(&args[2])),
        Some("analyze") if args.len() >= 4 => {
            cmd_analyze(Path::new(&args[1]), Path::new(&args[2]), &args[3..])
        }
        Some("variants") if args.len() >= 4 => {
            cmd_variants(Path::new(&args[1]), Path::new(&args[2]), &args[3..])
        }
        Some("summary") if args.len() >= 4 => cmd_summary(
            Path::new(&args[1]),
            Path::new(&args[2]),
            Path::new(&args[3]),
            args.get(4).map(Path::new),
        ),
        Some("compile") if args.len() >= 3 => cmd_compile(&args[1..]),
        Some("devices") => vkprobe::list_devices(),
        _ => {
            eprintln!("{USAGE}");
            std::process::exit(2);
        }
    };
    if let Err(e) = r {
        eprintln!("psvi-gpustat: {e}");
        std::process::exit(1);
    }
}

fn read_words(path: &Path) -> Result<Vec<u32>> {
    let b = std::fs::read(path)?;
    Ok(b.chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

fn guest_for(code_dir: &Path, stage: u32, hash: &str) -> Option<GuestStats> {
    let p = code_dir.join(format!("{stage}_{hash}.bin"));
    read_words(&p).ok().map(|w| guest_count(&w))
}

const GUEST_COLS: &[&str] = &[
    "guest_insts",
    "guest_dwords",
    "g_salu",
    "g_valu",
    "g_smem",
    "g_vmem",
    "g_mimg",
    "g_ds",
    "g_exp",
    "g_branches",
    "g_dpp",
    "g_vgprs",
    "g_sbuf_dwords",
];

fn guest_vals(g: &Option<GuestStats>) -> Vec<u64> {
    match g {
        Some(g) => vec![
            g.insts,
            g.dwords,
            g.salu,
            g.valu,
            g.smem,
            g.vmem,
            g.mimg,
            g.ds,
            g.exp,
            g.branches,
            g.dpp_sdwa,
            g.vgprs,
            g.sbuf_dwords,
        ],
        None => vec![0; GUEST_COLS.len()],
    }
}

fn csv_header() -> String {
    let mut h = vec!["module_id", "hash", "stage"];
    h.extend_from_slice(GUEST_COLS);
    h.extend_from_slice(ModuleStats::COLUMNS);
    h.join(",")
}

fn csv_row(
    module: &str,
    hash: &str,
    stage: u32,
    g: &Option<GuestStats>,
    s: &ModuleStats,
) -> String {
    let mut f = vec![module.to_string(), hash.to_string(), stage.to_string()];
    f.extend(guest_vals(g).iter().map(u64::to_string));
    f.extend(s.values().iter().map(u64::to_string));
    f.join(",")
}

/// One module from the binary stream.
struct StreamItem {
    module: u64,
    hash: u64,
    stage: u32,
    words: Vec<u32>,
}

fn read_stream_item(r: &mut impl Read) -> Result<Option<StreamItem>> {
    let mut hdr = [0u8; 24];
    match r.read_exact(&mut hdr) {
        Ok(()) => {}
        Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => return Ok(None),
        Err(e) => return Err(e.into()),
    }
    let module = u64::from_le_bytes(hdr[0..8].try_into().unwrap_or_default());
    let hash = u64::from_le_bytes(hdr[8..16].try_into().unwrap_or_default());
    let stage = u32::from_le_bytes(hdr[16..20].try_into().unwrap_or_default());
    let n = u32::from_le_bytes(hdr[20..24].try_into().unwrap_or_default()) as usize;
    if n > 64 << 20 {
        return Err(GpustatError::Parse(format!("module of {n} words")));
    }
    let mut b = vec![0u8; n * 4];
    r.read_exact(&mut b)?;
    let words = b
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    Ok(Some(StreamItem {
        module,
        hash,
        stage,
        words,
    }))
}

fn cmd_scan(code_dir: &Path, out: &Path) -> Result<()> {
    let (tx, rx) = mpsc::sync_channel::<StreamItem>(16);
    let rx = Arc::new(Mutex::new(rx));
    let (otx, orx) = mpsc::channel::<String>();
    let workers: Vec<_> = (0..6)
        .map(|_| {
            let rx = Arc::clone(&rx);
            let otx = otx.clone();
            let code_dir = code_dir.to_path_buf();
            std::thread::spawn(move || {
                loop {
                    let item = match rx.lock() {
                        Ok(g) => g.recv(),
                        Err(_) => break,
                    };
                    let Ok(item) = item else { break };
                    let hash = format!("{:016x}", item.hash);
                    let module = format!("{:016x}", item.module);
                    let row = match Module::parse(&item.words).and_then(|m| analyze(&m)) {
                        Ok(s) => csv_row(
                            &module,
                            &hash,
                            item.stage,
                            &guest_for(&code_dir, item.stage, &hash),
                            &s,
                        ),
                        Err(e) => {
                            eprintln!("module {module}: {e}");
                            continue;
                        }
                    };
                    if otx.send(row).is_err() {
                        break;
                    }
                }
            })
        })
        .collect();
    drop(otx);
    let out_path = out.to_path_buf();
    let writer = std::thread::spawn(move || -> Result<u64> {
        let mut f = std::io::BufWriter::new(std::fs::File::create(out_path)?);
        writeln!(f, "{}", csv_header())?;
        let mut n = 0;
        for row in orx {
            writeln!(f, "{row}")?;
            n += 1;
        }
        Ok(n)
    });
    let mut stdin = std::io::BufReader::with_capacity(1 << 22, std::io::stdin().lock());
    while let Some(item) = read_stream_item(&mut stdin)? {
        if tx.send(item).is_err() {
            break;
        }
    }
    drop(tx);
    for w in workers {
        let _ = w.join();
    }
    let n = writer
        .join()
        .map_err(|_| GpustatError::Parse("writer panicked".into()))??;
    eprintln!("scan: {n} modules");
    Ok(())
}

/// `<hash>_<module>.spv` -> (hash, module).
fn split_name(path: &Path) -> (String, String) {
    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("");
    let stem = stem.split('.').next().unwrap_or(stem);
    match stem.split_once('_') {
        Some((h, m)) => (h.to_string(), m.to_string()),
        None => (stem.to_string(), String::new()),
    }
}

fn stage_of(path: &Path) -> u32 {
    let desc = path.with_extension("desc");
    std::fs::read_to_string(desc)
        .ok()
        .and_then(|t| {
            t.lines()
                .find_map(|l| l.strip_prefix("stage ").and_then(|v| v.trim().parse().ok()))
        })
        .unwrap_or(0)
}

fn cmd_analyze(code_dir: &Path, out: &Path, files: &[String]) -> Result<()> {
    let mut f = std::io::BufWriter::new(std::fs::File::create(out)?);
    writeln!(f, "{}", csv_header())?;
    for file in files {
        let p = Path::new(file);
        let m = Module::parse(&read_words(p)?)?;
        let s = analyze(&m)?;
        let (h, id) = split_name(p);
        let stage = stage_of(p);
        writeln!(
            f,
            "{}",
            csv_row(&id, &h, stage, &guest_for(code_dir, stage, &h), &s)
        )?;
    }
    Ok(())
}

fn run_tool(cmd: &str, args: &[&str]) -> Result<bool> {
    let out = std::process::Command::new(cmd)
        .args(args)
        .output()
        .map_err(|e| GpustatError::Tool(format!("{cmd}: {e}")))?;
    if !out.status.success() {
        let msg = String::from_utf8_lossy(&out.stderr);
        eprintln!(
            "{cmd} {}: {}",
            args.join(" "),
            msg.lines().next().unwrap_or("")
        );
    }
    Ok(out.status.success())
}

/// spirv-val with the environment the translator targets.
fn validate(path: &Path) -> Result<bool> {
    let p = path.to_string_lossy();
    run_tool(
        "spirv-val",
        &["--target-env", "vulkan1.3", "--scalar-block-layout", &p],
    )
}

fn cmd_variants(out_dir: &Path, out_csv: &Path, files: &[String]) -> Result<()> {
    std::fs::create_dir_all(out_dir)?;
    let variants = [
        Variant {
            direct_pointers: true,
            ..Default::default()
        },
        Variant {
            direct_pointers: true,
            drop_null_guards: true,
            ..Default::default()
        },
        Variant {
            drop_bounds_guards: true,
            ..Default::default()
        },
        Variant {
            drop_denorm_flush: true,
            ..Default::default()
        },
        Variant {
            direct_pointers: true,
            drop_null_guards: true,
            drop_bounds_guards: true,
            drop_denorm_flush: true,
            readonly_buffers: false,
        },
        Variant {
            readonly_buffers: true,
            ..Default::default()
        },
        Variant {
            readonly_buffers: true,
            drop_bounds_guards: true,
            ..Default::default()
        },
        Variant {
            direct_pointers: true,
            drop_null_guards: true,
            drop_bounds_guards: true,
            drop_denorm_flush: true,
            readonly_buffers: true,
        },
    ];
    let mut f = std::io::BufWriter::new(std::fs::File::create(out_csv)?);
    writeln!(
        f,
        "file,variant,valid,changed,words,ops,ops_inlined,selects,branch_cond,phis,loads_sb,loads_psb"
    )?;
    for file in files {
        let p = Path::new(file);
        let base = p
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("x")
            .to_string();
        let m = Module::parse(&read_words(p)?)?;
        let row = |f: &mut std::io::BufWriter<std::fs::File>,
                   v: &str,
                   valid: bool,
                   changed: u32,
                   s: &ModuleStats| {
            writeln!(
                f,
                "{base},{v},{},{changed},{},{},{},{},{},{},{},{}",
                valid as u8,
                s.words,
                s.ops,
                s.ops_inlined,
                s.selects,
                s.branch_cond,
                s.phis,
                s.loads_sb,
                s.loads_psb
            )
        };
        let orig = out_dir.join(format!("{base}.orig.spv"));
        std::fs::write(&orig, m.to_bytes())?;
        let valid = validate(&orig)?;
        row(&mut f, "orig", valid, 0, &analyze(&m)?)?;
        // copy the descriptor facts next to every variant for `compile`
        let desc = p.with_extension("desc");
        for v in variants {
            let (vm, rep) = apply(&m, v)?;
            let vp = out_dir.join(format!("{base}.{}.spv", v.name()));
            std::fs::write(&vp, vm.to_bytes())?;
            let _ = std::fs::copy(&desc, vp.with_extension("desc"));
            let valid = validate(&vp)?;
            row(
                &mut f,
                &v.name(),
                valid,
                rep.helpers + rep.guards + rep.denorm + rep.readonly,
                &analyze(&vm)?,
            )?;
        }
        let _ = std::fs::copy(&desc, orig.with_extension("desc"));
        for (tag, flags) in [
            ("opt", vec!["-O"]),
            (
                "opt-inline",
                vec![
                    "--inline-entry-points-exhaustive",
                    "--eliminate-dead-functions",
                ],
            ),
        ] {
            let op = out_dir.join(format!("{base}.{tag}.spv"));
            let o = op.to_string_lossy().to_string();
            let src = orig.to_string_lossy().to_string();
            let mut a: Vec<&str> = flags.iter().map(|s| &**s).collect();
            a.extend_from_slice(&["--target-env=vulkan1.3", &src, "-o", &o]);
            if run_tool("spirv-opt", &a)? {
                let om = Module::parse(&read_words(&op)?)?;
                let _ = std::fs::copy(&desc, op.with_extension("desc"));
                let valid = validate(&op)?;
                row(&mut f, tag, valid, 0, &analyze(&om)?)?;
            } else {
                writeln!(f, "{base},{tag},0,0,0,0,0,0,0,0,0,0")?;
            }
        }
        f.flush()?;
    }
    Ok(())
}

fn cmd_compile(args: &[String]) -> Result<()> {
    let out = PathBuf::from(&args[0]);
    let mut real = false;
    let mut isa: Option<PathBuf> = None;
    let mut files = Vec::new();
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--real" => real = true,
            "--isa" => {
                isa = args.get(i + 1).map(PathBuf::from);
                i += 1;
            }
            f => files.push(PathBuf::from(f)),
        }
        i += 1;
    }
    vkprobe::compile_files(&out, real, isa.as_deref(), &files)
}

/// Per-stage aggregate: module count, column sums, per-module ratios.
type StageAgg = (u64, HashMap<String, f64>, Vec<f64>);

/// Per-program aggregate over its stored modules (mean over specialisations).
#[derive(Default, Clone)]
struct Prog {
    stage: u32,
    n: u64,
    guest: f64,
    sum: HashMap<String, f64>,
}

fn cmd_summary(modules: &Path, weights: &Path, out_dir: &Path, names: Option<&Path>) -> Result<()> {
    std::fs::create_dir_all(out_dir)?;
    let t = Table::read(modules, ',')?;
    let w = Table::read(weights, ',')?;
    let names: HashMap<String, String> = match names {
        Some(p) => std::fs::read_to_string(p)?
            .lines()
            .filter_map(|l| {
                l.split_once('\t')
                    .map(|(a, b)| (a.to_string(), b.to_string()))
            })
            .collect(),
        None => HashMap::new(),
    };
    let numeric: Vec<String> = t.header.iter().skip(3).cloned().collect();
    let mut progs: HashMap<String, Prog> = HashMap::new();
    let mut by_stage: BTreeMap<u32, StageAgg> = BTreeMap::new();
    for r in &t.rows {
        let h = t.get(r, "hash").to_string();
        let stage = t.num(r, "stage") as u32;
        let p = progs.entry(h).or_default();
        p.stage = stage;
        p.n += 1;
        p.guest = t.num(r, "guest_insts");
        let st = by_stage.entry(stage).or_default();
        st.0 += 1;
        for c in &numeric {
            let v = t.num(r, c);
            *p.sum.entry(c.clone()).or_default() += v;
            *st.1.entry(c.clone()).or_default() += v;
        }
        let g = t.num(r, "guest_insts");
        if g > 0.0 {
            st.2.push(t.num(r, "ops_inlined") / g);
        }
    }
    let stage_name = |s: u32| match s {
        1 => "vertex",
        2 => "pixel",
        3 => "compute",
        4 => "mesh",
        _ => "other",
    };
    let mut md = String::new();
    md.push_str("# Translated shader statistics (static)\n\n## All stored modules by stage\n\n");
    md.push_str("Sums over modules; ratio = SPIR-V ops (calls inlined) per guest instruction.\n\n");
    let cols = [
        "guest_insts",
        "g_sbuf_dwords",
        "ops",
        "ops_inlined",
        "pt_helper_calls",
        "guard_bounds",
        "guard_null",
        "loads_sb",
        "stores_sb",
        "loads_psb",
        "stores_psb",
        "volatile_accesses",
        "coherent_decorations",
        "bitmap_atomic_or",
        "selects",
        "branch_cond",
        "phis",
        "loops",
        "denorm_flush",
        "nan_inf_checks",
        "int64_ops",
        "atomics",
        "image_sample",
        "image_fetch",
        "image_read",
        "image_write",
        "sg_shuffle",
        "sg_ballot",
        "sg_quad",
        "convert_bitcast",
    ];
    md.push_str("| stage | modules | ");
    md.push_str(&cols.join(" | "));
    md.push_str(" | ratio sum/sum | ratio p10 | p50 | p90 |\n|");
    md.push_str(&"---|".repeat(cols.len() + 6));
    md.push('\n');
    let mut all = (0u64, HashMap::<String, f64>::new(), Vec::<f64>::new());
    for (s, (n, sums, ratios)) in by_stage.iter_mut() {
        ratios.sort_by(f64::total_cmp);
        all.0 += *n;
        for (k, v) in sums.iter() {
            *all.1.entry(k.clone()).or_default() += v;
        }
        all.2.extend(ratios.iter());
        md.push_str(&format!("| {} | {} | ", stage_name(*s), n));
        for c in cols {
            md.push_str(&format!("{:.0} | ", sums.get(c).copied().unwrap_or(0.0)));
        }
        let g = sums.get("guest_insts").copied().unwrap_or(0.0);
        let o = sums.get("ops_inlined").copied().unwrap_or(0.0);
        md.push_str(&format!(
            "{:.1} | {:.1} | {:.1} | {:.1} |\n",
            if g > 0.0 { o / g } else { 0.0 },
            percentile(ratios, 10.0),
            percentile(ratios, 50.0),
            percentile(ratios, 90.0)
        ));
    }
    all.2.sort_by(f64::total_cmp);
    md.push_str(&format!("| all | {} | ", all.0));
    for c in cols {
        md.push_str(&format!("{:.0} | ", all.1.get(c).copied().unwrap_or(0.0)));
    }
    let g = all.1.get("guest_insts").copied().unwrap_or(0.0);
    let o = all.1.get("ops_inlined").copied().unwrap_or(0.0);
    md.push_str(&format!(
        "{:.1} | {:.1} | {:.1} | {:.1} |\n\n",
        o / g.max(1.0),
        percentile(&all.2, 10.0),
        percentile(&all.2, 50.0),
        percentile(&all.2, 90.0)
    ));
    let psb = all.1.get("loads_psb").copied().unwrap_or(0.0)
        + all.1.get("stores_psb").copied().unwrap_or(0.0);
    let sb = all.1.get("loads_sb").copied().unwrap_or(0.0)
        + all.1.get("stores_sb").copied().unwrap_or(0.0);
    md.push_str(&format!(
        "Buffer accesses: {sb:.0} descriptor-buffer, {psb:.0} device-address; page-table helper call sites {:.0} \
         ({:.0} inside loops); bounds-guarded accesses {:.0}, null-guarded {:.0}.\n\n",
        all.1.get("pt_helper_calls").copied().unwrap_or(0.0),
        all.1.get("pt_helper_calls_in_loops").copied().unwrap_or(0.0),
        all.1.get("guard_bounds").copied().unwrap_or(0.0),
        all.1.get("guard_null").copied().unwrap_or(0.0)
    ));

    // Top programs by measured time.
    let mut md_named = md.clone();
    let mut csv = String::from(
        "rank,hash,kind,ms_per_frame,source,stage,modules,guest_insts,ops,ops_inlined,ratio,pt_calls,pt_helper_ops,pt_share,guard_bounds,guard_null,guard_share,denorm,loops,max_depth,ops_in_loops,selects,branches,phis,images,image_in_loops,int64,shuffles,ballots,volatile,bitmap_or\n",
    );
    let head = "| # | hash | kind | ms/f | modules | guest insts | SPIR-V ops (inl.) | ratio | PT calls | PT share | guards b/n | guard share | denorm | loops (depth) | % ops in loops | selects | branches | image ops (in loops) | int64 | shuffles | volatile |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|\n";
    md.push_str("## Programs by measured GPU time\n\nPer program: mean over its stored specialisations. PT share = page-table \
                 helper ops x call sites / inlined ops; guard share = guarded-access branches x 4 ops / inlined ops (both \
                 SPIR-V level).\n\n");
    md.push_str(head);
    md_named.push_str("## Programs by measured GPU time (with names; local only)\n\n");
    md_named.push_str(
        &head
            .replace("| hash |", "| hash | name |")
            .replace("|---|---|---|", "|---|---|---|---|"),
    );
    for (rank, r) in w.rows.iter().enumerate() {
        let h = w.get(r, "hash");
        let ms = w.num(r, "ms_per_frame");
        let kind = w.get(r, "kind");
        let src = w.get(r, "source");
        let Some(p) = progs.get(h) else {
            md.push_str(&format!(
                "| {} | {h} | {kind} | {ms:.2} | not in store |\n",
                rank + 1
            ));
            continue;
        };
        let n = p.n as f64;
        let m = |k: &str| p.sum.get(k).copied().unwrap_or(0.0) / n;
        let ops_i = m("ops_inlined");
        let pt_share = if ops_i > 0.0 {
            m("pt_helper_calls") * m("pt_helper_ops") / ops_i
        } else {
            0.0
        };
        let guards = m("guard_bounds") + m("guard_null");
        let guard_share = if ops_i > 0.0 {
            guards * 4.0 / ops_i
        } else {
            0.0
        };
        let ratio = if p.guest > 0.0 { ops_i / p.guest } else { 0.0 };
        let images = m("image_sample")
            + m("image_fetch")
            + m("image_gather")
            + m("image_read")
            + m("image_write");
        let row = format!(
            "| {} | {h} | {kind} | {ms:.2} | {} | {:.0} | {:.0} | {ratio:.1} | {:.0} | {:.0}% | {:.0}/{:.0} | {:.0}% | {:.0} | {:.0} ({:.0}) | {:.0}% | {:.0} | {:.0} | {:.0} ({:.0}) | {:.0} | {:.0} | {:.0} |\n",
            rank + 1,
            p.n,
            p.guest,
            ops_i,
            m("pt_helper_calls"),
            pt_share * 100.0,
            m("guard_bounds"),
            m("guard_null"),
            guard_share * 100.0,
            m("denorm_flush"),
            m("loops"),
            m("max_loop_depth"),
            100.0 * m("ops_in_loops") / m("ops").max(1.0),
            m("selects"),
            m("branch_cond"),
            images,
            m("image_ops_in_loops"),
            m("int64_ops"),
            m("sg_shuffle"),
            m("volatile_accesses"),
        );
        md.push_str(&row);
        let name = names.get(h).cloned().unwrap_or_default();
        md_named.push_str(&row.replacen(&format!("| {h} |"), &format!("| {h} | {name} |"), 1));
        csv.push_str(&format!(
            "{},{h},{kind},{ms:.3},{src},{},{},{:.0},{:.0},{ops_i:.0},{ratio:.2},{:.0},{:.0},{pt_share:.4},{:.0},{:.0},{guard_share:.4},{:.0},{:.0},{:.0},{:.0},{:.0},{:.0},{:.0},{images:.0},{:.0},{:.0},{:.0},{:.0},{:.0},{:.0}\n",
            rank + 1,
            p.stage,
            p.n,
            p.guest,
            m("ops"),
            m("pt_helper_calls"),
            m("pt_helper_ops"),
            m("guard_bounds"),
            m("guard_null"),
            m("denorm_flush"),
            m("loops"),
            m("max_loop_depth"),
            m("ops_in_loops"),
            m("selects"),
            m("branch_cond"),
            m("phis"),
            m("image_ops_in_loops"),
            m("int64_ops"),
            m("sg_shuffle"),
            m("sg_ballot"),
            m("volatile_accesses"),
            m("bitmap_atomic_or"),
        ));
    }
    std::fs::write(out_dir.join("summary.md"), md)?;
    std::fs::write(out_dir.join("summary_named.md"), md_named)?;
    std::fs::write(out_dir.join("top_programs.csv"), csv)?;
    eprintln!(
        "summary: {} programs, {} modules",
        progs.len(),
        t.rows.len()
    );
    Ok(())
}
