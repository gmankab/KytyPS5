//! `shc-gpu-real <list|diff|time> --oracle <dir> --capture <dir> --ovr <dir> --modules <file>
//!   --out <tsv> --log <presubmit.log> [--per-module N] [--cases <file>] [--repeat N] [--warmup N]
//!   [--no-validation] [--driver-wave] [--cpu-inputs]`
//!
//! Differential execution and timing with REAL op inputs: for every module of `--modules` that
//! has an override `<ovr>/<id>.spv`, up to `--per-module` (default 3) executed dispatches of the
//! capture that ran it (or the `module ordinal` pairs of `--cases`) get their actual inputs (see
//! `psvi_shc_gpu::real`). The shader store directory comes from `PSVI_SHADER_STORE`.
//! - `list`: CPU only: per case the inputs or the skip reason.
//! - `diff`: the reference module first, alone; only when it finished within 500 ms, the reference
//!   again and the Rust module twice on the same inputs; the whole arena (every bound buffer,
//!   overlapping ranges shared as in the harness) compared byte for byte.
//! - `time`: warm-up, then `--repeat` (default 41) alternating timed dispatches of both modules
//!   (GPU timestamps around the dispatch alone); medians and the 10th/90th percentiles.
//!
//! Pipelines get the module's guest wave as REQUIRED subgroup size (as the reference renderer
//! creates compute pipelines); `--driver-wave` leaves the driver's choice (RADV: wave32), as
//! psvi-vk pipelines (and the harness) get it.
//!
//! `--cpu-inputs`: cases whose op reads guest memory an earlier op of the same frame wrote
//! (resolve's contract accesses, as the harness's upstream analysis) are skipped
//! (`skipped-gpu-input`): the capture holds stale bytes there.
//!
//! Run every device invocation under the GPU lock (`flock <gpu lock> shc-gpu-real ...`); exit 3:
//! a submit timed out or the device was lost (stop this class).

use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use psvi_shc_gpu::real::{self, Case, Prepared};
use psvi_shc_gpu::realgpu::{RealSetup, compare, real_layout, slow};
use psvi_shc_gpu::reflect::Reflection;
use psvi_shc_gpu::run::{Gpu, RefFacts, Stats, compat, facts_of, reflect_pair};
use psvi_shc_gpu::wave::{self, WavePipeline};
use psvi_shc_gpu::{Error, Result};

struct Args {
    mode: String,
    oracle: PathBuf,
    capture: PathBuf,
    ovr: PathBuf,
    modules: PathBuf,
    out: PathBuf,
    log: PathBuf,
    per_module: usize,
    cases: Option<PathBuf>,
    repeat: usize,
    warmup: usize,
    validation: bool,
    driver_wave: bool,
    cpu_inputs: bool,
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let arg = |n: &str| a.iter().position(|x| x == n).and_then(|i| a.get(i + 1)).cloned();
    let (Some(oracle), Some(capture), Some(ovr), Some(modules), Some(out), Some(log)) =
        (arg("--oracle"), arg("--capture"), arg("--ovr"), arg("--modules"), arg("--out"), arg("--log"))
    else {
        eprintln!("usage: shc-gpu-real <list|diff|time> --oracle D --capture D --ovr D --modules F --out TSV --log LOG [--per-module N] [--cases F] [--repeat N] [--warmup N] [--no-validation]");
        std::process::exit(2);
    };
    let args = Args {
        mode: a.get(1).cloned().unwrap_or_default(),
        oracle: oracle.into(),
        capture: capture.into(),
        ovr: ovr.into(),
        modules: modules.into(),
        out: out.into(),
        log: log.into(),
        per_module: arg("--per-module").and_then(|v| v.parse().ok()).unwrap_or(3).clamp(1, 64),
        cases: arg("--cases").map(PathBuf::from),
        repeat: arg("--repeat").and_then(|v| v.parse().ok()).unwrap_or(41).clamp(1, 1000),
        warmup: arg("--warmup").and_then(|v| v.parse().ok()).unwrap_or(5).clamp(0, 100),
        validation: !a.iter().any(|x| x == "--no-validation"),
        driver_wave: a.iter().any(|x| x == "--driver-wave"),
        cpu_inputs: a.iter().any(|x| x == "--cpu-inputs"),
    };
    match run(&args) {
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

fn hex(t: &str) -> Option<u64> {
    u64::from_str_radix(t.trim().trim_start_matches("0x"), 16).ok()
}

/// Layout, push bytes, both psvi-vk pipelines with their statistics, and (unless
/// `--driver-wave`) both pipelines with the guest wave as required subgroup size.
type Dev = (Arc<psvi_vk::Layout>, u32, psvi_vk::ComputePipeline, psvi_vk::ComputePipeline, Stats, Stats, Option<(WavePipeline, WavePipeline)>);

/// Per module: reflections, facts, layout and both pipelines (created once).
struct Pair {
    theirs: Vec<u32>,
    ours: Vec<u32>,
    rr: Reflection,
    facts: RefFacts,
    dev: Option<Dev>,
    refused: Option<String>,
}

#[allow(clippy::too_many_lines)]
fn run(a: &Args) -> Result<()> {
    if !matches!(a.mode.as_str(), "list" | "diff" | "time") {
        return Err(Error::Input(format!("mode {}", a.mode)));
    }
    psvi_shader::init(false, true).ok();
    let store_dir = std::env::var_os("PSVI_SHADER_STORE").map(PathBuf::from).ok_or_else(|| Error::Input("PSVI_SHADER_STORE".into()))?;
    let programs = psvi_resolve::programs::Programs::open(&store_dir).map_err(|e| Error::Input(format!("store: {e}")))?;
    let oracle = psvi_oracle::OracleDump::open(&a.oracle).map_err(|e| Error::Input(format!("oracle: {e}")))?;
    let cap = psvi_capture::Capture::open(&a.capture).map_err(|e| Error::Input(format!("capture: {e}")))?;
    let want: HashSet<u64> = std::fs::read_to_string(&a.modules)?
        .lines()
        .filter_map(|l| l.split_whitespace().next().and_then(hex))
        .filter(|id| a.ovr.join(format!("{id:016x}.spv")).exists())
        .collect();
    let cases: Vec<Case> = if let Some(f) = &a.cases {
        let mut v: Vec<Case> = std::fs::read_to_string(f)?
            .lines()
            .filter_map(|l| {
                let mut it = l.split_whitespace();
                let m = it.next().and_then(hex)?;
                let o: u64 = it.next()?.parse().ok()?;
                let frame = oracle.ops.get(o as usize).map_or(0, |r| r.frame);
                Some(Case { ordinal: o, module: m, frame })
            })
            .filter(|c| want.contains(&c.module))
            .collect();
        v.sort();
        v.dedup();
        v
    } else {
        let sel = real::select(&oracle, &want, if a.cpu_inputs { (a.per_module * 8).min(64) } else { a.per_module });
        let mut sk = std::fs::File::create(a.out.with_extension("modules.tsv"))?;
        writeln!(sk, "module_id\texecuted_dispatches\tstatus")?;
        let mut all: BTreeMap<u64, String> = BTreeMap::new();
        for (m, r) in &sel.skipped {
            all.insert(*m, format!("skipped: {r}"));
        }
        for c in &sel.cases {
            all.entry(c.module).or_insert_with(|| "cases".into());
        }
        for (m, s) in &all {
            writeln!(sk, "{m:016x}\t{}\t{s}", sel.uses.get(m).copied().unwrap_or(0))?;
        }
        eprintln!(
            "{} modules with overrides; {} used with buffer-only cases ({} cases); skipped: {}",
            want.len(),
            sel.cases.iter().map(|c| c.module).collect::<HashSet<_>>().len(),
            sel.cases.len(),
            sel.skipped.len()
        );
        sel.cases
    };
    // Cases whose inputs an earlier GPU op of the same frame wrote (stale capture bytes).
    // Wildcard writers (page-table writes = all memory) only mark a case; an explicit range
    // written earlier drops it. Classification of every case: <out>.inputs.tsv.
    let all_inputs: HashMap<Case, (bool, String)> = if a.cpu_inputs { gpu_produced(&cap, &oracle, &programs, &cases)? } else { HashMap::new() };
    if a.cpu_inputs {
        let mut f = std::fs::File::create(a.out.with_extension("inputs.tsv"))?;
        writeln!(f, "module_id\tordinal\tframe\tinputs\twriter")?;
        for c in &cases {
            let (k, w) = match all_inputs.get(c) {
                Some((true, w)) => ("gpu-written-range", w.as_str()),
                Some((false, w)) => ("wildcard-writer-only", w.as_str()),
                None => ("cpu", ""),
            };
            writeln!(f, "{:016x}\t{}\t{}\t{k}\t{w}", c.module, c.ordinal, c.frame)?;
        }
    }
    let gpu_input: HashMap<Case, String> = all_inputs.into_iter().filter(|(_, (x, _))| *x).map(|(c, (_, w))| (c, w)).collect();
    let mut cases: Vec<Case> = cases.into_iter().filter(|c| !gpu_input.contains_key(c)).collect();
    if a.cpu_inputs && a.cases.is_none() {
        // selected wider (8x) for the filter: keep per_module spread over the remaining ones
        let mut by: BTreeMap<u64, Vec<Case>> = BTreeMap::new();
        for c in &cases {
            by.entry(c.module).or_default().push(*c);
        }
        cases = by
            .values()
            .flat_map(|v| {
                let k = a.per_module.min(v.len());
                let mut ix: Vec<usize> = (0..k).map(|i| if k == 1 { 0 } else { i * (v.len() - 1) / (k - 1) }).collect();
                ix.dedup();
                ix.into_iter().map(|i| v[i]).collect::<Vec<_>>()
            })
            .collect();
        cases.sort();
    }
    let mut gpu = if a.mode == "list" { None } else { Some(Gpu::new(a.validation, &a.log)?) };
    let header_needed = std::fs::metadata(&a.out).map(|m| m.len() == 0).unwrap_or(true);
    let mut tsv = std::fs::OpenOptions::new().create(true).append(true).open(&a.out)?;
    if header_needed {
        let h = match a.mode.as_str() {
            "time" => "module_id\tordinal\tframe\tgroups_real\tgroups\tresult\tref_med_us\tref_p10_us\tref_p90_us\trust_med_us\trust_p10_us\trust_p90_us\tratio\tref_instr\trust_instr\tn\tdetail",
            _ => "module_id\tordinal\tframe\tgroups_real\tgroups\tresult\tvalidation_errors\tref_us\trust_us\tarena_bytes\tchanged_bytes\tdetail",
        };
        writeln!(tsv, "{h}")?;
    }
    let mut gi: Vec<(&Case, &String)> = gpu_input.iter().collect();
    gi.sort();
    for (c, why) in gi {
        row(&mut tsv, c, "", "skipped-gpu-input", why)?;
    }
    let mut pairs: HashMap<u64, Pair> = HashMap::new();
    let mut modules = psvi_firstpix::modules::Modules::default();
    // chunks: one drive per run of cases in one frame spanning <= 1500 ordinals
    let mut i = 0;
    while i < cases.len() {
        let mut j = i + 1;
        while j < cases.len() && cases[j].frame == cases[i].frame && cases[j].ordinal - cases[i].ordinal <= 1500 {
            j += 1;
        }
        let chunk = &cases[i..j];
        i = j;
        let range = chunk[0].ordinal..chunk[chunk.len() - 1].ordinal + 1;
        let driven = match real::drive_range(&cap, &oracle, &programs, range.clone(), false) {
            Ok(d) => d,
            Err(e) => {
                for c in chunk {
                    row(&mut tsv, c, "", "skipped", &format!("drive {range:?}: {e}"))?;
                }
                continue;
            }
        };
        let mut late: Option<Option<psvi_firstpix::drive::Driven<'_>>> = None;
        for &c in chunk {
            let p = match real::prepare(&driven, &programs, &mut modules, c) {
                Ok(p) => Ok(p),
                Err(why) if why.starts_with("resolve module") => {
                    // the release-time walk chose another variant: late memory (harness shortcut)
                    let d = late.get_or_insert_with(|| real::drive_range(&cap, &oracle, &programs, range.clone(), true).ok());
                    match d {
                        Some(d) => real::prepare(d, &programs, &mut modules, c)
                            .map(|mut p| {
                                p.notes.push("late memory (module variant as the reference's)".into());
                                p
                            })
                            .map_err(|w| format!("{why}; with late memory: {w}")),
                        None => Err(why),
                    }
                }
                Err(why) => Err(why),
            };
            let p = match p {
                Ok(p) => p,
                Err(why) => {
                    row(&mut tsv, &c, "", "skipped", &why)?;
                    continue;
                }
            };
            let groups = format!("{:?}\t{:?}", p.groups_real, p.groups);
            let Some(gpu) = gpu.as_mut() else {
                row(&mut tsv, &c, &groups, "ready", &format!("arena {} bytes, {} descs, push {}; {}", p.arena.len(), p.descs.len(), p.push.as_ref().map_or(0, |x| x.1.len()), p.notes.join("; ")))?;
                continue;
            };
            let pair = match pairs.entry(c.module) {
                std::collections::hash_map::Entry::Occupied(o) => o.into_mut(),
                std::collections::hash_map::Entry::Vacant(v) => v.insert(load_pair(programs.store(), &a.ovr, c.module)?),
            };
            if pair.refused.is_none() && pair.dev.is_none() {
                gpu.take_validation();
                let r = (|| -> Result<_> {
                    let (layout, push) = real_layout(gpu, &pair.rr, &reflect_pair(&pair.theirs, &pair.ours).1, &pair.facts)?;
                    let (rp, rs) = gpu.compute(&format!("{:016x}.reference", c.module), &pair.theirs, &layout)?;
                    let (op, os) = gpu.compute(&format!("{:016x}.rust", c.module), &pair.ours, &layout)?;
                    let w = pair.facts.wave_size;
                    let waves = if a.driver_wave || (rs.subgroup == w && os.subgroup == w) {
                        None
                    } else {
                        gpu.note(&format!("create wave{w} pipelines {:016x}", c.module))?;
                        let r = wave::create(&gpu.ctx, &layout, &format!("{:016x}.reference.wave{w}", c.module), &pair.theirs, w)?;
                        let o = wave::create(&gpu.ctx, &layout, &format!("{:016x}.rust.wave{w}", c.module), &pair.ours, w)?;
                        Some((r, o))
                    };
                    Ok((layout, push, rp, op, rs, os, waves))
                })();
                match r {
                    Ok(d) => pair.dev = Some(d),
                    Err(e @ Error::Hang(_)) => return Err(e),
                    Err(e) => pair.refused = Some(e.to_string()),
                }
            }
            if let Some(why) = &pair.refused {
                row(&mut tsv, &c, &groups, "refused", why)?;
                continue;
            }
            let Some((layout, push, rp, op, rs0, os0, waves)) = pair.dev.as_ref() else { continue };
            let (rw, ow) = (waves.as_ref().map(|w| w.0.raw), waves.as_ref().map(|w| w.1.raw));
            let (rs, os) = waves.as_ref().map_or((rs0, os0), |w| (&w.0.stats, &w.1.stats));
            let mut s = match gpu.real_setup(layout, *push, &pair.rr, &pair.facts, &p) {
                Ok(s) => s,
                Err(e @ Error::Hang(_)) => return Err(e),
                Err(e) => {
                    row(&mut tsv, &c, &groups, "error", &e.to_string())?;
                    continue;
                }
            };
            let probe = match gpu.probe_groups(&format!("{:016x}@{} reference", c.module, c.ordinal), rp, rw, &mut s) {
                Ok(Ok(n)) => n,
                Ok(Err(why)) => {
                    row(&mut tsv, &c, &groups, "ref-slow", &why)?;
                    continue;
                }
                Err(e @ Error::Hang(_)) => {
                    row(&mut tsv, &c, &groups, "HANG", &e.to_string())?;
                    return Err(e);
                }
                Err(e) => {
                    row(&mut tsv, &c, &groups, "error", &e.to_string())?;
                    continue;
                }
            };
            let groups = format!("{:?}\t{:?}", p.groups_real, s.groups);
            let res = if a.mode == "diff" { diff(gpu, &c, (rp, rw), (op, ow), &s, &p) } else { time(gpu, &c, (rp, rw), (op, ow), &s, a, rs, os) };
            let sg = if rs.subgroup == pair.facts.wave_size && os.subgroup == pair.facts.wave_size {
                format!("; wave {}", pair.facts.wave_size)
            } else {
                format!("; SUBGROUP guest wave {} vs executable reference {} rust {}", pair.facts.wave_size, rs.subgroup, os.subgroup)
            };
            let sg = if waves.is_some() { format!("{sg}; required subgroup size {}", pair.facts.wave_size) } else { sg };
            let res = res.map(|l| if probe.is_empty() { format!("{l}{sg}") } else { format!("{l}; {probe}{sg}") });
            match res {
                Ok(line) => {
                    writeln!(tsv, "{:016x}\t{}\t{}\t{groups}\t{line}", c.module, c.ordinal, c.frame)?;
                    tsv.sync_all()?;
                }
                Err(e @ Error::Hang(_)) => {
                    row(&mut tsv, &c, &groups, "HANG", &e.to_string())?;
                    return Err(e);
                }
                Err(Error::Vk(e)) if e.to_string().to_uppercase().contains("DEVICE_LOST") || e.to_string().to_lowercase().contains("device lost") => {
                    row(&mut tsv, &c, &groups, "HANG", &e.to_string())?;
                    return Err(Error::Hang(e.to_string()));
                }
                Err(e) => {
                    let (n, m) = gpu.take_validation();
                    row(&mut tsv, &c, &groups, "error", &format!("{e}; {n} validation: {}", m.join(" | ")))?;
                }
            }
        }
    }
    if let Some(g) = gpu.as_mut() {
        g.note("end")?;
    }
    Ok(())
}

/// Per case: the earlier op of the same frame whose side-effect write (resolve's contract
/// accesses, as the harness's upstream analysis takes them) overlaps a read of the case's op.
/// The capture holds GPU-written bytes only when the emulator wrote them back, so such inputs
/// are stale; `--cpu-inputs` drops these cases. Frames are driven from their first op in
/// chunks of 2000 ordinals (CPU only).
fn gpu_produced(
    cap: &psvi_capture::Capture,
    oracle: &psvi_oracle::OracleDump,
    programs: &psvi_resolve::programs::Programs,
    cases: &[Case],
) -> Result<HashMap<Case, (bool, String)>> {
    use psvi_firstpix::upstream::{Touch, touches};
    let mut out = HashMap::new();
    let mut frames: BTreeMap<u32, u64> = BTreeMap::new();
    for c in cases {
        let e = frames.entry(c.frame).or_insert(0);
        *e = (*e).max(c.ordinal);
    }
    for (&frame, &last) in &frames {
        let Some(start) = oracle.ops.iter().find(|o| o.frame == frame).map(|o| o.ordinal) else { continue };
        let mut writes: Vec<(u64, Touch)> = Vec::new();
        let mut reads: HashMap<u64, Vec<Touch>> = HashMap::new();
        let want: HashSet<u64> = cases.iter().filter(|c| c.frame == frame).map(|c| c.ordinal).collect();
        let mut s = start;
        while s <= last {
            let e = (s + 2000).min(last + 1);
            let d = real::drive_range(cap, oracle, programs, s..e, false)?;
            for po in &d.ops {
                let Some(seg) = &po.contract else { continue };
                let t = touches(0, po.ordinal, seg);
                if want.contains(&po.ordinal) {
                    reads.insert(po.ordinal, t.reads.clone());
                }
                writes.extend(t.writes.into_iter().map(|w| (po.ordinal, w)));
            }
            eprintln!("frame {frame}: producers driven {s}..{e} ({} writes so far)", writes.len());
            s = e;
        }
        for c in cases.iter().filter(|c| c.frame == frame) {
            let r = reads.get(&c.ordinal).map(Vec::as_slice).unwrap_or(&[]);
            let hit = |explicit: bool| {
                writes.iter().find(|(o, t)| *o < c.ordinal && (*t != Touch::AllMemory) == explicit && r.iter().any(|x| x.overlaps(t)))
            };
            if let Some((w, t)) = hit(true) {
                out.insert(*c, (true, format!("input written by GPU op {w} earlier in frame {frame} ({t:?})")));
            } else if let Some((w, _)) = hit(false) {
                out.insert(*c, (false, format!("only a page-table (all-memory) writer earlier: op {w}")));
            }
        }
    }
    Ok(out)
}

/// A psvi-vk pipeline and the raw required-subgroup-size pipeline bound over it.
type Pipe<'a> = (&'a psvi_vk::ComputePipeline, Option<psvi_vk::vk::Pipeline>);

fn load_pair(st: &psvi_shader::Store, ovr: &Path, id: u64) -> Result<Pair> {
    let m = st.find_module(id).and_then(|ix| st.load_module(ix)).map_err(|e| Error::Input(format!("{id:016x}: {e}")))?;
    let theirs = m.spirv().to_vec();
    let bytes = std::fs::read(ovr.join(format!("{id:016x}.spv")))?;
    let ours: Vec<u32> = bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let facts = facts_of(&m)?;
    let (rr, or) = reflect_pair(&theirs, &ours);
    let refused = compat(&or, &rr).map(|d| format!("layout: {d}"));
    Ok(Pair { theirs, ours, rr, facts, dev: None, refused })
}

fn row(tsv: &mut std::fs::File, c: &Case, groups: &str, res: &str, detail: &str) -> Result<()> {
    let g = if groups.is_empty() { "-\t-" } else { groups };
    writeln!(tsv, "{:016x}\t{}\t{}\t{g}\t{res}\t0\t\t\t\t\t{}", c.module, c.ordinal, c.frame, clean(detail))?;
    tsv.sync_all()?;
    Ok(())
}

fn clean(s: &str) -> String {
    let t: String = s.chars().map(|c| if c == '\t' || c == '\n' { ' ' } else { c }).collect();
    t.chars().take(600).collect()
}

/// result, validation errors, ref us, rust us, arena bytes, changed bytes, detail
fn diff(gpu: &mut Gpu, c: &Case, (rp, rw): Pipe<'_>, (op, ow): Pipe<'_>, s: &RealSetup, p: &Prepared) -> Result<String> {
    let id = format!("{:016x}@{}", c.module, c.ordinal);
    gpu.take_validation();
    let t1 = gpu.real_dispatch(&format!("{id} reference #1"), rp, rw, s, None)?;
    let r1 = gpu.real_readback(&id, s)?;
    let changed = r1.iter().zip(&p.arena).filter(|(x, y)| x != y).count();
    let base = |res: &str, rust_us: String, det: String, n: u64| {
        format!("{res}\t{n}\t{}\t{rust_us}\t{}\t{changed}\t{}", t1.wall.as_micros(), p.arena.len(), clean(&det))
    };
    if slow(&t1) {
        return Ok(base("ref-slow", String::new(), format!("reference took {} ms: Rust module not run", t1.wall.as_millis()), 0));
    }
    let _t2 = gpu.real_dispatch(&format!("{id} reference #2"), rp, rw, s, None)?;
    let r2 = gpu.real_readback(&id, s)?;
    let ndr = compare(&r1, &r2);
    let sorted = |v: &[u8]| {
        let mut w: Vec<u32> = v.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        w.sort_unstable();
        w
    };
    let refs_multiset_equal = ndr.is_some() && sorted(&r1) == sorted(&r2);
    drop(r2);
    let o1t = gpu.real_dispatch(&format!("{id} rust #1"), op, ow, s, None)?;
    let o1 = gpu.real_readback(&id, s)?;
    let d = compare(&r1, &o1);
    gpu.real_dispatch(&format!("{id} rust #2"), op, ow, s, None)?;
    let o2 = gpu.real_readback(&id, s)?;
    let ndo = compare(&o1, &o2);
    let (n, msgs) = gpu.take_validation();
    let mut det = String::new();
    let res = match (ndr, d, ndo) {
        (Some((off, ..)), d, _) => {
            // order-dependent results (atomics): compare the dword multisets of the runs
            let same = refs_multiset_equal && sorted(&r1) == sorted(&o1);
            det = format!(
                "reference runs differ at {off:#x} ({}); vs rust: {}; dword multisets: reference #1 {} #2, rust {} reference #1",
                real::locate(p, off),
                d.map_or("equal to ref #1".into(), |x| format!("first diff {:#x}", x.0)),
                if refs_multiset_equal { "==" } else { "!=" },
                if same { "==" } else { "!=" }
            );
            if same { "nondeterministic-ref-multiset-equal" } else { "nondeterministic-ref" }
        }
        (None, _, Some((off, ..))) => {
            det = format!("rust runs differ at {off:#x} ({})", real::locate(p, off));
            "nondeterministic-rust"
        }
        (None, Some((off, a, b, nd)), None) => {
            // same dwords in another order (atomic appends scheduled differently) or real values?
            let order_only = sorted(&r1) == sorted(&o1);
            det = format!(
                "first diff at arena {off:#x} ({}): reference {a:#010x} rust {b:#010x}; {nd} dwords differ; dword multiset {}",
                real::locate(p, off),
                if order_only { "EQUAL (order only)" } else { "differs" }
            );
            if order_only { "different-order-only" } else { "different" }
        }
        (None, None, None) => {
            if !p.notes.is_empty() {
                det = p.notes.join("; ");
            }
            "equal"
        }
    };
    if n != 0 {
        det = format!("{det}; validation: {}", msgs.join(" | "));
    }
    let res = if n != 0 && res == "equal" { "equal-validation" } else { res };
    Ok(base(res, o1t.wall.as_micros().to_string(), det, n))
}

fn pct(v: &mut [f64], q: f64) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    v.sort_by(f64::total_cmp);
    let i = ((v.len() - 1) as f64 * q).round() as usize;
    v[i]
}

#[allow(clippy::too_many_arguments)]
fn time(
    gpu: &mut Gpu,
    c: &Case,
    (rp, rw): Pipe<'_>,
    (op, ow): Pipe<'_>,
    s: &RealSetup,
    a: &Args,
    rs: &Stats,
    os: &Stats,
) -> Result<String> {
    let id = format!("{:016x}@{}", c.module, c.ordinal);
    let ts = psvi_vk::TimestampPool::new(&gpu.ctx, "shc-gpu.real.ts", 2)?;
    let t = gpu.real_dispatch(&format!("{id} reference probe"), rp, rw, s, Some(&ts))?;
    if slow(&t) {
        return Ok(format!("ref-slow\t\t\t\t\t\t\t\t{}\t{}\t0\treference {} ms", rs.instructions, os.instructions, t.wall.as_millis()));
    }
    for k in 0..a.warmup {
        gpu.real_dispatch(&format!("{id} reference warm-up {k}"), rp, rw, s, Some(&ts))?;
        gpu.real_dispatch(&format!("{id} rust warm-up {k}"), op, ow, s, Some(&ts))?;
    }
    let (mut tr, mut to) = (Vec::new(), Vec::new());
    for k in 0..a.repeat {
        // alternate which goes first
        let order: [(bool, Pipe<'_>); 2] = if k % 2 == 0 { [(true, (rp, rw)), (false, (op, ow))] } else { [(false, (op, ow)), (true, (rp, rw))] };
        for (is_ref, (p, pw)) in order {
            let what = format!("{id} {} t{k}", if is_ref { "reference" } else { "rust" });
            if let Some(ns) = gpu.real_dispatch(&what, p, pw, s, Some(&ts))?.gpu_ns {
                if is_ref { tr.push(ns / 1000.0) } else { to.push(ns / 1000.0) }
            }
        }
    }
    let (rm, r10, r90) = (pct(&mut tr, 0.5), pct(&mut tr, 0.1), pct(&mut tr, 0.9));
    let (om, o10, o90) = (pct(&mut to, 0.5), pct(&mut to, 0.1), pct(&mut to, 0.9));
    Ok(format!(
        "timed\t{rm:.2}\t{r10:.2}\t{r90:.2}\t{om:.2}\t{o10:.2}\t{o90:.2}\t{:.3}\t{}\t{}\t{}\t",
        om / rm,
        rs.instructions,
        os.instructions,
        tr.len().min(to.len())
    ))
}
