//! `shc-gpu <create|diff|time> --store <file> --ovr <dir> --modules <file> --out <tsv> --log <presubmit.log>
//!   [--no-validation] [--groups X,Y,Z] [--repeat N]`
//!
//! For each module id (first column of each line of `--modules`): the stored reference module and
//! the override `<ovr>/<id>.spv` (written by `shc-override`).
//! - `create`: compute pipelines of both on the device, with the reference's layout; per module the
//!   validation errors and the driver statistics.
//! - `diff`: additionally both dispatched (`--groups`, default 2,2,1) on identical deterministic
//!   inputs, twice each; every bound buffer compared byte for byte (equal / different / refused).
//! - `time`: alternating dispatches, `--repeat` (default 21) each, median GPU time (use
//!   `--no-validation`).
//!
//! Run every invocation under the GPU lock: `flock <gpu lock file> shc-gpu ...`; the
//! pre-submit log names the module and step before each pipeline creation and submit. A submit
//! that does not finish within the timeout ends the process with exit code 3 (stop the class).

use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use psvi_shc_gpu::run::{Gpu, Outcome, Stats, compat, facts_of, reflect_pair, written_buffers};
use psvi_shc_gpu::{Error, Result};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let arg = |n: &str| a.iter().position(|x| x == n).and_then(|i| a.get(i + 1)).cloned();
    let mode = a.get(1).cloned().unwrap_or_default();
    let (Some(store), Some(ovr), Some(modules), Some(out), Some(log)) =
        (arg("--store"), arg("--ovr"), arg("--modules"), arg("--out"), arg("--log"))
    else {
        eprintln!("usage: shc-gpu <create|diff|time> --store S --ovr DIR --modules FILE --out TSV --log LOG [--no-validation] [--groups X,Y,Z] [--repeat N]");
        std::process::exit(2);
    };
    let validation = !a.iter().any(|x| x == "--no-validation");
    let groups: [u32; 3] = arg("--groups")
        .map(|g| {
            let v: Vec<u32> = g.split(',').filter_map(|t| t.parse().ok()).collect();
            [v.first().copied().unwrap_or(1), v.get(1).copied().unwrap_or(1), v.get(2).copied().unwrap_or(1)]
        })
        .unwrap_or([2, 2, 1]);
    let groups = groups.map(|g| g.clamp(1, 4096));
    let repeat: usize = arg("--repeat").and_then(|r| r.parse().ok()).unwrap_or(21).clamp(1, 1000);
    let ids: Vec<u64> = std::fs::read_to_string(&modules)
        .expect("modules file")
        .lines()
        .filter_map(|l| l.split_whitespace().next())
        .filter_map(|t| u64::from_str_radix(t.trim_start_matches("0x"), 16).ok())
        .collect();
    match run(&mode, &store, Path::new(&ovr), &ids, &PathBuf::from(out), Path::new(&log), validation, groups, repeat) {
        Ok(()) => {}
        Err(Error::Hang(w)) => {
            eprintln!("HANG: {w}: stop this class");
            std::process::exit(3);
        }
        Err(e) => {
            eprintln!("error: {e}");
            std::process::exit(1);
        }
    }
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn run(
    mode: &str,
    store: &str,
    ovr: &Path,
    ids: &[u64],
    out: &Path,
    log: &Path,
    validation: bool,
    groups: [u32; 3],
    repeat: usize,
) -> Result<()> {
    if !matches!(mode, "create" | "diff" | "time" | "dump") {
        return Err(Error::Input(format!("mode {mode}")));
    }
    psvi_shader::init(true, true).ok();
    let st = psvi_shader::Store::open(Path::new(store)).map_err(|e| Error::Input(format!("store: {e}")))?;
    if mode == "dump" {
        // CPU only: the stored reference modules as `<out>/<id>.ref.spv` (`--out` is a directory)
        std::fs::create_dir_all(out)?;
        for &id in ids {
            let m = st.find_module(id).and_then(|ix| st.load_module(ix)).map_err(|e| Error::Input(format!("{id:016x}: {e}")))?;
            let b: Vec<u8> = m.spirv().iter().flat_map(|w| w.to_le_bytes()).collect();
            std::fs::write(out.join(format!("{id:016x}.ref.spv")), b)?;
        }
        return Ok(());
    }
    let mut gpu = Gpu::new(validation, log)?;
    let mut tsv = std::fs::OpenOptions::new().create(true).append(true).open(out)?;
    let header_needed = std::fs::metadata(out).map(|m| m.len() == 0).unwrap_or(true);
    use std::io::Write as _;
    if header_needed {
        let h = match mode {
            "create" => "module_id\tref_words\trust_words\tresult\tvalidation_errors\tref_instr\tref_code\tref_vgpr\tref_sgpr\tref_waves\trust_instr\trust_code\trust_vgpr\trust_sgpr\trust_waves\tdetail",
            "diff" => "module_id\tref_words\trust_words\tresult\tvalidation_errors\tgroups\tdetail\twritten_buffers",
            _ => "module_id\tref_words\trust_words\tresult\tref_median_us\trust_median_us\tratio\tref_instr\trust_instr\trepeat\tgroups",
        };
        writeln!(tsv, "{h}")?;
    }
    for &id in ids {
        gpu.take_validation();
        let ix = st.find_module(id).map_err(|e| Error::Input(format!("{id:016x}: {e}")))?;
        let refm = st.load_module(ix).map_err(|e| Error::Input(format!("{id:016x}: {e}")))?;
        let bytes = std::fs::read(ovr.join(format!("{id:016x}.spv")))?;
        let ours: Vec<u32> = bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let theirs = refm.spirv().to_vec();
        let facts = facts_of(&refm)?;
        let (rr, or) = reflect_pair(&theirs, &ours);
        let words = format!("{id:016x}\t{}\t{}", theirs.len(), ours.len());
        gpu.note(&format!("module {id:016x} mode {mode}"))?;
        if let Some(d) = compat(&or, &rr) {
            writeln!(tsv, "{words}\trefused\t0\t{}", clean(&format!("layout: {d}")))?;
            continue;
        }
        let one = |gpu: &mut Gpu| -> Result<String> {
            match mode {
                "create" => {
                    let push = rr.push_bytes.max(or.push_bytes).min(gpu.ctx.caps().limits.max_push_constants_size);
                    let layout = gpu.layout(&rr, &facts, psvi_vk::vk::ShaderStageFlags::COMPUTE, push)?;
                    let (_rp, rs) = gpu.compute(&format!("{id:016x}.reference"), &theirs, &layout)?;
                    let (_op, os) = gpu.compute(&format!("{id:016x}.rust"), &ours, &layout)?;
                    let (n, msgs) = gpu.take_validation();
                    Ok(format!(
                        "{}\t{n}\t{}\t{}\t{}",
                        if n == 0 { "ok" } else { "validation" },
                        rs.tsv(),
                        os.tsv(),
                        clean(&msgs.join(" | "))
                    ))
                }
                "diff" => {
                    let mut s = gpu.setup(&rr, &or, &facts, id, groups)?;
                    let (rp, _) = gpu.compute(&format!("{id:016x}.reference"), &theirs, &s.layout)?;
                    let (op, _) = gpu.compute(&format!("{id:016x}.rust"), &ours, &s.layout)?;
                    let (n0, m0) = gpu.take_validation();
                    if n0 != 0 {
                        return Ok(format!("validation\t{n0}\t{groups:?}\tat creation: {}\t{}", clean(&m0.join(" | ")), written_buffers(&facts)));
                    }
                    let o = gpu.differential(id, &rp, &op, &mut s)?;
                    let (n, msgs) = gpu.take_validation();
                    let (res, det) = match o {
                        Outcome::Equal { bytes, written_bytes_changed } => {
                            ("equal", format!("{bytes} bytes compared, {written_bytes_changed} bytes changed by the dispatch"))
                        }
                        Outcome::Different { binding, element, offset, ref_word, rust_word, words_differing } => (
                            "different",
                            format!("binding {binding} element {element} offset {offset:#x}: reference {ref_word:#010x} rust {rust_word:#010x}; {words_differing} dwords differ"),
                        ),
                        Outcome::NondeterministicRef { binding, element, offset } => {
                            ("nondeterministic-ref", format!("reference runs differ at binding {binding} element {element} offset {offset:#x}"))
                        }
                        Outcome::NondeterministicRust { binding, element, offset } => {
                            ("nondeterministic-rust", format!("rust runs differ at binding {binding} element {element} offset {offset:#x}"))
                        }
                    };
                    let res = if n != 0 { "validation" } else { res };
                    let mut d = det;
                    if n != 0 {
                        let _ = write!(d, "; validation: {}", msgs.join(" | "));
                    }
                    Ok(format!("{res}\t{n}\t{groups:?}\t{}\t{}", clean(&d), written_buffers(&facts)))
                }
                _ => {
                    let mut s = gpu.setup(&rr, &or, &facts, id, groups)?;
                    let (rp, rs) = gpu.compute(&format!("{id:016x}.reference"), &theirs, &s.layout)?;
                    let (op, os) = gpu.compute(&format!("{id:016x}.rust"), &ours, &s.layout)?;
                    let ts = psvi_vk::TimestampPool::new(&gpu.ctx, "shc-gpu.ts", 2)?;
                    let (mut tr, mut to) = (Vec::new(), Vec::new());
                    // warm-up, then alternate
                    gpu.dispatch(&format!("{id:016x} reference warm-up"), &rp, &mut s, Some(&ts))?;
                    gpu.dispatch(&format!("{id:016x} rust warm-up"), &op, &mut s, Some(&ts))?;
                    for k in 0..repeat {
                        if let Some(t) = gpu.dispatch(&format!("{id:016x} reference t{k}"), &rp, &mut s, Some(&ts))? {
                            tr.push(t);
                        }
                        if let Some(t) = gpu.dispatch(&format!("{id:016x} rust t{k}"), &op, &mut s, Some(&ts))? {
                            to.push(t);
                        }
                    }
                    let (mr, mo) = (median(&mut tr) / 1000.0, median(&mut to) / 1000.0);
                    Ok(format!(
                        "timed\t{mr:.3}\t{mo:.3}\t{:.3}\t{}\t{}\t{}\t{groups:?}",
                        mo / mr,
                        stat(&rs),
                        stat(&os),
                        tr.len().min(to.len())
                    ))
                }
            }
        };
        let row = match one(&mut gpu) {
            Ok(r) => r,
            Err(Error::Vk(e)) if e.to_string().to_lowercase().contains("device lost") || e.to_string().contains("DEVICE_LOST") => {
                let w = format!("device lost: {e}");
                writeln!(tsv, "{words}\tHANG\t0\t{}", clean(&w))?;
                tsv.sync_all()?;
                return Err(Error::Hang(w));
            }
            Err(Error::Hang(w)) => {
                writeln!(tsv, "{words}\tHANG\t0\t{}", clean(&w))?;
                tsv.sync_all()?;
                return Err(Error::Hang(w));
            }
            Err(Error::Refused(w)) => format!("refused\t0\t{}", clean(&w)),
            Err(e) => {
                let (n, msgs) = gpu.take_validation();
                format!("error\t{n}\t{}", clean(&format!("{e}; {}", msgs.join(" | "))))
            }
        };
        writeln!(tsv, "{words}\t{row}")?;
        tsv.sync_all()?;
    }
    gpu.note("end")?;
    Ok(())
}

fn stat(s: &Stats) -> i64 {
    s.instructions
}

fn median(v: &mut [f64]) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

fn clean(s: &str) -> String {
    let t: String = s.chars().map(|c| if c == '\t' || c == '\n' { ' ' } else { c }).collect();
    t.chars().take(600).collect()
}
