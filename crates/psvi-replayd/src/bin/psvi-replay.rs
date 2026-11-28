//! `psvi-replay`: thin client of `psvi-replayd`.

#![forbid(unsafe_code)]

use psvi_replayd::{Endpoint, transport};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

const USAGE: &str = "usage: psvi-replay [--socket <endpoint>] [--json] <command>
  load <trace>
  run <trace> [--frames A..B] [--repeat N] [--segments] [--backend <lib>] [--misses-out <file>]
  ab <trace> --a <lib> --b <lib> [--rounds N] [--frames A..B]
  status
  shutdown";

fn abs(p: &str) -> PathBuf {
    let p = Path::new(p);
    std::fs::canonicalize(p).unwrap_or_else(|_| {
        std::env::current_dir()
            .map(|d| d.join(p))
            .unwrap_or_else(|_| p.to_path_buf())
    })
}

fn frames(s: &str) -> Option<Value> {
    let (a, b) = s.split_once("..")?;
    Some(json!([a.parse::<usize>().ok()?, b.parse::<usize>().ok()?]))
}

fn f(v: &Value) -> String {
    v.as_f64().map_or("-".into(), |x| format!("{x:.3}"))
}

fn print_run(r: &Value) {
    let b = &r["backend"];
    println!(
        "backend {} (gen {}{}), frames {}..{}, repeat {}",
        b["name"].as_str().unwrap_or("?"),
        b["generation"],
        if b["reloaded"].as_bool() == Some(true) {
            format!(", reloaded in {} ms", f(&b["load_ms"]))
        } else {
            String::new()
        },
        r["frames"][0],
        r["frames"][1],
        r["repeat"]
    );
    println!(
        "total: wall median {} ms (min {}, max {}), cpu median {} ms, instructions median {}",
        f(&r["wall_ms"]["median"]),
        f(&r["wall_ms"]["min"]),
        f(&r["wall_ms"]["max"]),
        f(&r["cpu_ms"]["median"]),
        r["instructions"]["median"]
            .as_f64()
            .map_or("-".into(), |x| format!("{x:.0}"))
    );
    for pf in r["per_frame"].as_array().into_iter().flatten() {
        let stages: Vec<String> = pf["stages_ms_median"]
            .as_object()
            .into_iter()
            .flatten()
            .map(|(k, v)| format!("{k} {}", f(v)))
            .collect();
        println!(
            "  frame {}: {} events, wall {} ms, cpu {} ms, instr {}, stages: {}",
            pf["frame"],
            pf["events"],
            f(&pf["wall_ms"]["median"]),
            f(&pf["cpu_ms_median"]),
            pf["instructions_median"]
                .as_f64()
                .map_or("-".into(), |x| format!("{x:.0}")),
            stages.join(", ")
        );
    }
    println!("counters: {}", r["counters"]);
    println!(
        "digest {} (deterministic across repeats: {}), misses {}, server request {} ms",
        r["digest"].as_str().unwrap_or("?"),
        r["deterministic_across_repeats"],
        r["misses"],
        f(&r["request_ms"])
    );
}

fn print_ab(r: &Value) {
    println!("A: {} {}", r["a"]["name"], r["a"]["path"]);
    println!("B: {} {}", r["b"]["name"], r["b"]["path"]);
    println!(
        "frames {}..{}, {} rounds ABBA, outputs identical: {}",
        r["frames"][0], r["frames"][1], r["rounds"], r["outputs_identical"]
    );
    for k in ["wall_ms", "cpu_ms", "instructions"] {
        let c = &r[k];
        if c.is_null() {
            continue;
        }
        println!(
            "  {k:<12} A median {} (sd {})  B median {} (sd {})  B/A {} [95% CI {} .. {}]{}",
            f(&c["a"]["median"]),
            f(&c["a"]["stddev"]),
            f(&c["b"]["median"]),
            f(&c["b"]["stddev"]),
            f(&c["ratio"]),
            f(&c["ci95_low"]),
            f(&c["ci95_high"]),
            if c["significant"].as_bool() == Some(true) {
                "  significant"
            } else {
                ""
            }
        );
    }
}

fn main() -> ExitCode {
    let t0 = Instant::now();
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let mut ep = Endpoint::default_endpoint();
    let mut raw = false;
    let opt = |args: &mut Vec<String>, name: &str| -> Option<String> {
        let i = args.iter().position(|a| a == name)?;
        args.remove(i);
        (i < args.len()).then(|| args.remove(i))
    };
    if let Some(s) = opt(&mut args, "--socket") {
        ep = Endpoint::parse(&s);
    }
    if let Some(i) = args.iter().position(|a| a == "--json") {
        args.remove(i);
        raw = true;
    }
    let flag = |args: &mut Vec<String>, name: &str| -> bool {
        if let Some(i) = args.iter().position(|a| a == name) {
            args.remove(i);
            true
        } else {
            false
        }
    };
    let req = match args.first().map(String::as_str) {
        Some("load") if args.len() == 2 => json!({"cmd": "load", "trace": abs(&args[1])}),
        Some("status") => json!({"cmd": "status"}),
        Some("shutdown") => json!({"cmd": "shutdown"}),
        Some("run") => {
            let fr = opt(&mut args, "--frames");
            let repeat = opt(&mut args, "--repeat")
                .and_then(|s| s.parse::<u32>().ok())
                .unwrap_or(1);
            let backend = opt(&mut args, "--backend").map(|p| abs(&p));
            let misses = opt(&mut args, "--misses-out").map(|p| abs(&p));
            let segments = flag(&mut args, "--segments");
            let Some(t) = args.get(1) else {
                eprintln!("{USAGE}");
                return ExitCode::from(2);
            };
            json!({"cmd": "run", "trace": abs(t), "frames": fr.as_deref().and_then(frames), "repeat": repeat,
                   "backend": backend, "segments": segments, "misses_out": misses})
        }
        Some("ab") => {
            let fr = opt(&mut args, "--frames");
            let rounds = opt(&mut args, "--rounds")
                .and_then(|s| s.parse::<u32>().ok())
                .unwrap_or(10);
            let (Some(a), Some(b), Some(t)) = (
                opt(&mut args, "--a"),
                opt(&mut args, "--b"),
                args.get(1).cloned(),
            ) else {
                eprintln!("{USAGE}");
                return ExitCode::from(2);
            };
            json!({"cmd": "ab", "trace": abs(&t), "a": abs(&a), "b": abs(&b), "rounds": rounds,
                   "frames": fr.as_deref().and_then(frames)})
        }
        _ => {
            eprintln!("{USAGE}");
            return ExitCode::from(2);
        }
    };
    let resp = match transport::request(&ep, &req) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("psvi-replay: {e}");
            return ExitCode::FAILURE;
        }
    };
    if resp["ok"].as_bool() != Some(true) {
        eprintln!(
            "psvi-replay: {}",
            resp["error"].as_str().unwrap_or("request failed")
        );
        return ExitCode::FAILURE;
    }
    let r = &resp["result"];
    if raw {
        println!("{}", serde_json::to_string_pretty(r).unwrap_or_default());
    } else {
        match req["cmd"].as_str() {
            Some("run") => print_run(r),
            Some("ab") => print_ab(r),
            _ => println!("{}", serde_json::to_string_pretty(r).unwrap_or_default()),
        }
    }
    eprintln!("client wall {:.1} ms", t0.elapsed().as_secs_f64() * 1e3);
    ExitCode::SUCCESS
}
