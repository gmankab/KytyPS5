// SPDX-License-Identifier: GPL-2.0-only
//! `psvi-firstpix --trace <dir> --oracle <dir> --pass N [--capture <dir>] [--out <dir>]
//! [--device real|lavapipe] [--no-validation] [--prefix] [--tolerance exact|lsb1|float] [--from M] [--repeat N] [--list]`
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

const USAGE: &str = "usage: psvi-firstpix --trace <dir> --oracle <dir> --pass N [--capture <dir>] [--out <dir>] [--device real|lavapipe] [--no-validation] [--prefix] [--tolerance exact|lsb1|float] [--from M] [--repeat N] [--list]";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let arg = |n: &str| args.iter().position(|a| a == n).and_then(|i| args.get(i + 1)).cloned();
    let flag = |n: &str| args.iter().any(|a| a == n);
    let (Some(trace_dir), Some(oracle_dir)) = (arg("--trace").map(PathBuf::from), arg("--oracle").map(PathBuf::from)) else {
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
                .map(|t| format!("{}{} vk{} {}x{} {}", t.role.name(), t.slot, t.format, t.layout.width, t.layout.height, t.status.name()))
                .collect();
            println!("pass {:3} frame {} ops {:5}..{:5} ({:4}) | {}", p.pass, p.frame, p.first_op, p.last_op, p.op_count(), t.join(", "));
        }
        return ExitCode::SUCCESS;
    }
    let Some(pass) = arg("--pass").and_then(|v| v.parse().ok()) else {
        eprintln!("{USAGE}");
        return ExitCode::from(2);
    };
    let cap_dir = arg("--capture").map(PathBuf::from).or_else(|| oracle_dir.parent().map(PathBuf::from));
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
    let cap = match psvi_capture::Capture::open(&cap_dir) {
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
    let cfg = RunConfig {
        pass,
        out: arg("--out").map(PathBuf::from),
        real_gpu: real,
        validation: !flag("--no-validation"),
        resolve_prefix: flag("--prefix"),
        tolerance: arg("--tolerance"),
        repeat: arg("--repeat").and_then(|v| v.parse().ok()).unwrap_or(0),
        from: arg("--from").and_then(|v| v.parse().ok()),
    };
    match run(&trace, &oracle, &cap, &programs, &cfg) {
        Ok(rep) => {
            println!("ORACLE-ASSISTED in this run ({}):", rep.assisted.len());
            for a in &rep.assisted {
                println!("  - {a}");
            }
            let verdict = if rep.targets.iter().all(|t| t.result.identical()) {
                "IDENTICAL"
            } else if rep.targets.iter().all(|t| t.result.within_tolerance()) {
                "WITHIN TOLERANCE"
            } else {
                "DIFFERS"
            };
            println!("scissor cross-check: {} draws whose register-decoded scissor differs from the oracle record", rep.scissor_mismatches);
            println!("VERDICT pass {pass}: {verdict} ({} ops executed, {} rejected, {} validation errors)", rep.executed_ops, rep.rejected_ops, rep.validation_errors);
            if verdict == "DIFFERS" || rep.validation_errors > 0 { ExitCode::FAILURE } else { ExitCode::SUCCESS }
        }
        Err(e) => {
            eprintln!("FAILED pass {pass}: {e}");
            ExitCode::FAILURE
        }
    }
}
