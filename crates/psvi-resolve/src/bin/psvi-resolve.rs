//! `psvi-resolve [--frame N] [--max-ops N] [--threads 1,4,8] [--repeats N] [--census]`
//! Paths from the environment: PSVI_CAPTURE (KytyPS5 capture dir), PSVI_ORACLE (oracle dump dir),
//! PSVI_SHADER_STORE (pipeline-cache dir), optional PSVI_ORACLE_ALT (a second oracle run of the
//! same capture: ops whose snapshot differ between the two are reported as unstable).

use psvi_resolve::census::{Census, PoolBounds, written_pages};
use psvi_resolve::oracle::Oracle;
use psvi_resolve::programs::Programs;
use psvi_resolve::run::{RunConfig, run_frame};
use std::collections::HashSet;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

fn env_path(k: &str) -> Option<PathBuf> {
    std::env::var_os(k).map(PathBuf::from)
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let arg = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned();
    let flag = |name: &str| args.iter().any(|a| a == name);
    let (Some(cap_dir), Some(oracle_dir), Some(store_dir)) = (env_path("PSVI_CAPTURE"), env_path("PSVI_ORACLE"), env_path("PSVI_SHADER_STORE"))
    else {
        eprintln!("set PSVI_CAPTURE, PSVI_ORACLE and PSVI_SHADER_STORE");
        return ExitCode::from(2);
    };
    if !psvi_shader::available() {
        eprintln!("psvi-shader built against the stub: set KYTY_SHADER_LIB_DIR at build time");
        return ExitCode::from(2);
    }
    let _ = psvi_shader::init(false, std::env::var_os("PSVI_RESOLVE_VERBOSE").is_none());
    let t = Instant::now();
    let cap = match psvi_capture::Capture::open(&cap_dir) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("capture: {e}");
            return ExitCode::FAILURE;
        }
    };
    let oracle = match Oracle::open(&oracle_dir) {
        Ok(o) => o,
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::FAILURE;
        }
    };
    let programs = match Programs::open(&store_dir) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::FAILURE;
        }
    };
    if let Some(r) = arg("--dump-calls") {
        let (a, b) = r.split_once("..").map(|(a, b)| (a.parse().unwrap_or(0), b.parse().unwrap_or(0))).unwrap_or((0, 0));
        for i in a..b.min(cap.num_calls()) {
            if let Ok(rec) = cap.call(i) {
                let w: Vec<String> = rec.waits().map(|w| format!("q{}:{:?}={}", w.queue, w.kind, w.completed)).collect();
                println!("call {i} {:?} t={} waits [{}]", rec.call(), rec.header.time_ns, w.join(" "));
            }
        }
        return ExitCode::SUCCESS;
    }
    let mut unstable = HashSet::new();
    if let Some(alt) = env_path("PSVI_ORACLE_ALT")
        && let Ok(o2) = Oracle::open(&alt)
    {
        for (a, b) in oracle.ops.iter().zip(&o2.ops) {
            let differs = a.status != b.status
                || a.pipeline_key_hash != b.pipeline_key_hash
                || a.slots.iter().zip(&b.slots).any(|(x, y)| x.snapshot_hash != y.snapshot_hash || x.module_id != y.module_id);
            if differs {
                unstable.insert(a.ordinal);
            }
        }
    }
    println!(
        "opened in {:.1} s: {} calls, {} oracle ops, {} snapshots, {} programs known, {} unstable ops",
        t.elapsed().as_secs_f64(),
        cap.num_calls(),
        oracle.ops.len(),
        oracle.snaps.len(),
        programs.known_programs(),
        unstable.len()
    );
    let cfg = RunConfig {
        frame: arg("--frame").and_then(|v| v.parse().ok()).unwrap_or(0),
        max_ops: arg("--max-ops").and_then(|v| v.parse().ok()).unwrap_or(0),
        timing_threads: arg("--threads").map(|v| v.split(',').filter_map(|x| x.parse().ok()).collect()).unwrap_or_default(),
        timing_repeats: arg("--repeats").and_then(|v| v.parse().ok()).unwrap_or(3),
        census: flag("--census"),
        unstable,
        examples_per_class: arg("--examples").and_then(|v| v.parse().ok()).unwrap_or(4),
        late_memory: flag("--late-memory"),
        cp_writes: flag("--cp-writes"),
        late_slack: arg("--late-slack").and_then(|v| v.parse().ok()).unwrap_or(0),
        probe_ops: arg("--probe").map(|v| v.split(',').filter_map(|x| x.parse().ok()).collect()).unwrap_or_default(),
    };
    let (rep, census) = match run_frame(&cap, &oracle, &programs, &cfg) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("run: {e}");
            return ExitCode::FAILURE;
        }
    };
    println!("PARITY frame {} ({:.1} s, {:.0} MiB populated)", cfg.frame, rep.parity_time.as_secs_f64(), rep.map_populated_bytes as f64 / 1048576.0);
    println!(
        "  ops in frame {}, not executed (status) {}, without stage info {}, unmatched to the chain {}",
        rep.ops_in_frame, rep.ops_skipped_status, rep.ops_without_stages, rep.ops_unmatched
    );
    println!("  ops compared {}, exact {}", rep.ops_compared, rep.ops_exact);
    println!(
        "  stages compared {}, exact {}, no snapshot {}, no program {}, from recipe {}, walk failed {}",
        rep.stages_compared, rep.stages_exact, rep.stages_no_snapshot, rep.stages_no_program, rep.stages_from_recipe, rep.stages_walk_failed
    );
    println!("  image-heap stages {}, exact {}", rep.stages_heap, rep.stages_heap_exact);
    for (class, (n, n_unstable, ex)) in &rep.classes {
        println!("  mismatch {class}: {n} stages ({n_unstable} in unstable ops)");
        for e in ex {
            println!("      {e}");
        }
    }
    println!("  user data from the raw SH registers != oracle snapshot user data: {} stages", rep.user_data_reg_mismatch);
    for e in &rep.user_data_reg_examples {
        println!("      {e}");
    }
    for p in &rep.chain_problems {
        println!("  chain: {p}");
    }
    if let Some(ci) = census {
        let pool = PoolBounds::read(&cap, ci.first_call);
        let range = ci.first_call..ci.last_call + 1;
        let written = written_pages(&cap, range.clone()).unwrap_or_default();
        println!("CENSUS frame {} (calls {}..={}; CPU-written pages in that call range: {})", cfg.frame, ci.first_call, ci.last_call, written.len());
        match pool {
            Some(p) => println!("  pool from the capture's globals: base {:#x} total {:#x} ({} x {:#x})", p.base, p.total, p.count, p.chunk_size),
            None => println!("  pool globals unreadable: everything counted as 'other'"),
        }
        Census::build(&ci.walk_pages, pool, &written).print("pages read by the walks");
        Census::build(&ci.chain_pages, pool, &written).print("pages read by the command-chain scan");
        let all: std::collections::BTreeSet<u64> = ci.walk_pages.union(&ci.chain_pages).copied().collect();
        Census::build(&all, pool, &written).print("union");
    }
    ExitCode::SUCCESS
}
