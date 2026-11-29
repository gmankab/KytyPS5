// SPDX-License-Identifier: GPL-2.0-only
//! `psvi-firstpix --trace <dir> --oracle <dir> --pass N [--capture <dir>] [--out <dir>]
//! [--device real|lavapipe] [--no-validation] [--prefix] [--tolerance exact|lsb1|float] [--from M | --frame F] [--bda-pages FILE] [--list]`
//!
//! Runs golden pass N of the trace through PSVI's own stages (scan, resolve, pipelines from the
//! shader store, descriptors, plan, record) on the device and compares every target with the
//! golden image. `--capture` defaults to the oracle directory's parent (the capture the trace
//! was converted from: resolve walks its guest memory). The shader store comes from
//! `PSVI_SHADER_STORE`. `--device real` needs `PSVI_ALLOW_REAL_GPU=1`.
#![forbid(unsafe_code)]

use std::path::PathBuf;
use std::process::ExitCode;

use psvi_firstpix::frame::{RunConfig, run};

const USAGE: &str = "usage: psvi-firstpix --trace <dir> --oracle <dir> --pass N [--capture <dir>] [--out <dir>] [--device real|lavapipe] [--no-validation] [--prefix] [--tolerance exact|lsb1|float] [--from M | --frame F] [--list] [--spirv-override DIR] [--list-modules] [--oracle-key] [--no-gpu] [--no-late-memory] [--accept-modules ID,...] [--omit-ops A-B,...] [--late-cpu-memory] [--split-ops N]";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let arg = |n: &str| {
        args.iter()
            .position(|a| a == n)
            .and_then(|i| args.get(i + 1))
            .cloned()
    };
    let flag = |n: &str| args.iter().any(|a| a == n);
    let (Some(trace_dir), Some(oracle_dir)) = (
        arg("--trace").map(PathBuf::from),
        arg("--oracle").map(PathBuf::from),
    ) else {
        eprintln!("{USAGE}");
        return ExitCode::from(2);
    };
    let trace = match psvi_trace::Trace::open(&trace_dir) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("trace: {e}");
            return ExitCode::FAILURE;
        }
    };
    if flag("--list") {
        for p in trace.gold().passes() {
            let t: Vec<String> = p
                .targets
                .iter()
                .map(|t| {
                    format!(
                        "{}{} vk{} {}x{} {}",
                        t.role.name(),
                        t.slot,
                        t.format,
                        t.layout.width,
                        t.layout.height,
                        t.status.name()
                    )
                })
                .collect();
            println!(
                "pass {:3} frame {} ops {:5}..{:5} ({:4}) | {}",
                p.pass,
                p.frame,
                p.first_op,
                p.last_op,
                p.op_count(),
                t.join(", ")
            );
        }
        return ExitCode::SUCCESS;
    }
    let frame: Option<u32> = arg("--frame").and_then(|v| v.parse().ok());
    let mut from: Option<u32> = arg("--from").and_then(|v| v.parse().ok());
    let pass = match frame {
        Some(f) => {
            let ps: Vec<u32> = trace
                .gold()
                .passes()
                .iter()
                .filter(|p| p.frame == f && p.kind == psvi_trace::gold::PassKind::Pass)
                .map(|p| p.pass)
                .collect();
            let (Some(&a), Some(&b)) = (ps.first(), ps.last()) else {
                eprintln!("frame {f}: no golden passes");
                return ExitCode::from(2);
            };
            from = Some(a);
            // `--frame F --pass N`: the frame's passes up to N only.
            arg("--pass")
                .and_then(|v| v.parse::<u32>().ok())
                .map_or(b, |n| n.clamp(a, b))
        }
        None => match arg("--pass").and_then(|v| v.parse().ok()) {
            Some(p) => p,
            None => {
                eprintln!("{USAGE}");
                return ExitCode::from(2);
            }
        },
    };
    let cap_dir = arg("--capture")
        .map(PathBuf::from)
        .or_else(|| oracle_dir.parent().map(PathBuf::from));
    let Some(cap_dir) = cap_dir else {
        eprintln!("--capture needed");
        return ExitCode::from(2);
    };
    let Some(store) = std::env::var_os("PSVI_SHADER_STORE").map(PathBuf::from) else {
        eprintln!("set PSVI_SHADER_STORE (pipeline-cache dir of the translator's store)");
        return ExitCode::from(2);
    };
    let real = match arg("--device").as_deref() {
        None | Some("real") => true,
        Some("lavapipe") => false,
        Some(o) => {
            eprintln!("--device {o}: real|lavapipe");
            return ExitCode::from(2);
        }
    };
    if !psvi_shader::available() {
        eprintln!("psvi-shader built against the stub: set KYTY_SHADER_LIB_DIR at build time");
        return ExitCode::from(2);
    }
    let _ = psvi_shader::init(false, true);
    let cap = match psvi_capture::Capture::open_with(&cap_dir, &psvi_capture::OpenOptions::lean()) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("capture: {e}");
            return ExitCode::FAILURE;
        }
    };
    let oracle = match psvi_oracle::OracleDump::open(&oracle_dir) {
        Ok(o) => o,
        Err(e) => {
            eprintln!("oracle: {e}");
            return ExitCode::FAILURE;
        }
    };
    let programs = match psvi_resolve::programs::Programs::open(&store) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("store: {e}");
            return ExitCode::FAILURE;
        }
    };
    // The harness's own repeat timing (last batch submitted again) faulted the GPU at "repeat
    // timing run 2" and times the harness's rendering path, which the shared renderer replaced:
    // timing runs go through `psvi-render-replay --repeat N` (and its GPU timestamps).
    if flag("--repeat") {
        eprintln!("--repeat was removed from psvi-firstpix: use psvi-render-replay --repeat N (the shared renderer)");
        return ExitCode::from(2);
    }
    let cfg = RunConfig {
        pass,
        out: arg("--out").map(PathBuf::from),
        real_gpu: real,
        validation: !flag("--no-validation"),
        resolve_prefix: flag("--prefix"),
        tolerance: arg("--tolerance"),
        repeat: 0,
        from,
        frame,
        bda_pages: arg("--bda-pages")
            .and_then(|f| std::fs::read_to_string(f).ok())
            .map(|t| {
                t.lines()
                    .filter_map(|l| u64::from_str_radix(l.trim().trim_start_matches("0x"), 16).ok())
                    .collect()
            })
            .unwrap_or_default(),
        spirv_override: arg("--spirv-override")
            .or_else(|| std::env::var("PSVI_SPIRV_OVERRIDE_DIR").ok())
            .map(PathBuf::from),
        list_modules: flag("--list-modules"),
        oracle_key: flag("--oracle-key"),
        no_gpu: flag("--no-gpu"),
        late_memory: !flag("--no-late-memory"),
        accept_modules: arg("--accept-modules")
            .map(|v| {
                v.split(',')
                    .filter_map(|x| u64::from_str_radix(x.trim().trim_start_matches("0x"), 16).ok())
                    .collect()
            })
            .unwrap_or_default(),
        late_cpu_memory: flag("--late-cpu-memory"),
        split_ops: arg("--split-ops").and_then(|v| v.parse().ok()).unwrap_or(0),
        omit_ops: arg("--omit-ops")
            .map(|v| {
                v.split(',')
                    .filter_map(|r| {
                        let (a, b) = r.split_once('-').unwrap_or((r, r));
                        Some((a.trim().parse().ok()?, b.trim().parse().ok()?))
                    })
                    .collect()
            })
            .unwrap_or_default(),
    };
    // GPU shader clock sampled during the run (sysfs, every 100 ms, side thread).
    let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let sampler = {
        let stop = std::sync::Arc::clone(&stop);
        std::thread::spawn(move || {
            let mut mhz = Vec::new();
            while !stop.load(std::sync::atomic::Ordering::Relaxed) {
                if let Some(v) = psvi_firstpix::safety::gpu_sclk().and_then(|l| {
                    l.split_whitespace().nth(1).and_then(|f| {
                        f.trim_end_matches("Mhz")
                            .trim_end_matches("MHz")
                            .parse::<u32>()
                            .ok()
                    })
                }) {
                    mhz.push(v);
                }
                std::thread::sleep(std::time::Duration::from_millis(100));
            }
            mhz
        })
    };
    let result = run(&trace, &oracle, &cap, &programs, &cfg);
    stop.store(true, std::sync::atomic::Ordering::Relaxed);
    let mut mhz = sampler.join().unwrap_or_default();
    mhz.sort_unstable();
    let clock = if mhz.is_empty() {
        "no sysfs clock".to_string()
    } else {
        format!(
            "{} samples, min {} / median {} / max {} MHz",
            mhz.len(),
            mhz[0],
            mhz[mhz.len() / 2],
            mhz[mhz.len() - 1]
        )
    };
    println!("GPU clock during the run: {clock}");
    match result {
        Ok(rep) => {
            for l in rep.keys.lines() {
                println!("{l}");
            }
            if let Some(f) = frame {
                let r = psvi_firstpix::summary::frame_result(&trace, &rep);
                println!("{}", r.summary.render());
                println!("skip reasons (assisted passes):");
                for (k, n) in &r.reasons {
                    println!("  {n:4}  {k}");
                }
                if let Some((p, why)) = &r.first_divergence {
                    println!("first divergence: pass {p}: {why}");
                }
                println!(
                    "PROGRESS frame {f}: STRICT {} (rendered and matching, no golden data upstream), ASSISTED-UPSTREAM {} (matching, golden data reached an input); {} of the {} matching before the first divergence; {} differing, {} not rendered (of which {} upstream-missing), of {} passes",
                    r.strict_matching,
                    r.assisted_upstream_matching,
                    r.leading_matching,
                    r.unassisted_matching,
                    r.differing,
                    r.assisted,
                    r.upstream_missing,
                    rep.passes.len()
                );
                let lp: Vec<String> = rep
                    .passes
                    .iter()
                    .filter(|p| p.skipped.is_none() && p.late_changed > 0)
                    .map(|p| format!("{}:{}/{}", p.pass, p.late_changed, p.late_ops))
                    .collect();
                println!(
                    "LATE MEMORY frame {f}: {} GPU-dependent ops resolved again, {} changed; rendered passes using changed results (late-memory assisted; pass:changed/late ops): {}",
                    rep.passes.iter().map(|p| p.late_ops).sum::<u32>(),
                    rep.passes.iter().map(|p| p.late_changed).sum::<u32>(),
                    lp.join(" ")
                );
                let keyed: Vec<String> = rep
                    .passes
                    .iter()
                    .filter(|p| p.skipped.is_none() && p.oracle_keys > 0)
                    .map(|p| format!("{}:{}", p.pass, p.oracle_keys))
                    .collect();
                println!(
                    "oracle-assisted items per rendered pass (pass:draws whose pipeline key came from the oracle store): {}",
                    keyed.join(" ")
                );
                let c = rep.cpu;
                println!(
                    "CPU (ms): resolve {:.1} ({:.2} us/op), plan {:.1}, record {:.1}, record+submit wall {:.1}; {} ops",
                    c.resolve_ns as f64 / 1e6,
                    c.resolve_ns as f64 / 1e3 / c.ops.max(1) as f64,
                    c.plan_ns as f64 / 1e6,
                    c.record_ns as f64 / 1e6,
                    c.wall_ns as f64 / 1e6,
                    c.ops
                );
                let gpu: f64 = rep
                    .passes
                    .iter()
                    .filter(|p| p.skipped.is_none())
                    .map(|p| p.gpu_ns)
                    .sum();
                let mut progs: std::collections::HashMap<u64, (f64, u32)> =
                    std::collections::HashMap::new();
                for (h, ns) in rep
                    .passes
                    .iter()
                    .filter(|p| p.skipped.is_none())
                    .flat_map(|p| p.programs.iter())
                {
                    let e = progs.entry(*h).or_default();
                    e.0 += ns;
                    e.1 += 1;
                }
                let mut top: Vec<_> = progs.into_iter().collect();
                top.sort_by(|a, b| b.1.0.total_cmp(&a.1.0));
                println!("top GPU programs (rendered passes; node time incl. its barrier):");
                for (h, (ns, n)) in top.iter().take(12) {
                    println!(
                        "  {h:016x}: {:.1} us total, {n} nodes, {:.1} us per node",
                        ns / 1e3,
                        ns / 1e3 / f64::from(*n)
                    );
                }
                let vram = rep.passes.iter().map(|p| p.vram).max().unwrap_or(0);
                println!(
                    "GPU: {:.2} ms over the rendered passes (timestamps, a barrier per node); peak VRAM {:.2} GiB; clock {}",
                    gpu / 1e6,
                    vram as f64 / (1u64 << 30) as f64,
                    psvi_firstpix::safety::gpu_sclk().unwrap_or_default()
                );
                if let Some(dir) = &cfg.out {
                    if let Err(e) = psvi_firstpix::summary::write(
                        dir,
                        f,
                        &r,
                        cfg.tolerance.as_deref().unwrap_or("per-class"),
                    ) {
                        eprintln!("summary write: {e}");
                    }
                }
                return if rep.validation_errors > 0 {
                    ExitCode::FAILURE
                } else {
                    ExitCode::SUCCESS
                };
            }
            println!("ORACLE-ASSISTED in this run ({}):", rep.assisted.len());
            for a in &rep.assisted {
                println!("  - {a}");
            }
            let last: &[psvi_firstpix::report::TargetResult] =
                rep.passes.last().map_or(&[], |p| &p.targets[..]);
            let verdict = if rep.rejected_ops > 0 {
                "INCOMPLETE (ops rejected by record)"
            } else if last.iter().all(|t| t.result.identical()) {
                "IDENTICAL"
            } else if last.iter().all(|t| t.result.within_tolerance()) {
                "WITHIN TOLERANCE"
            } else {
                "DIFFERS"
            };
            println!(
                "scissor cross-check: {} draws whose register-decoded scissor differs from the oracle record",
                rep.scissor_mismatches
            );
            println!(
                "VERDICT pass {pass}: {verdict} ({} ops executed, {} rejected, {} validation errors)",
                rep.executed_ops, rep.rejected_ops, rep.validation_errors
            );
            if verdict == "DIFFERS" || rep.validation_errors > 0 {
                ExitCode::FAILURE
            } else {
                ExitCode::SUCCESS
            }
        }
        Err(e) => {
            eprintln!("FAILED pass {pass}: {e}");
            ExitCode::FAILURE
        }
    }
}
