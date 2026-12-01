//! `psvi-resolve [--frames N] [--max-ops N] [--timing-frame F] [--threads 1,4,6] [--repeats N]
//! [--census] [--full-heap-refresh] [--examples N] [--no-late-memory] [--no-cp-writes] [--cp-writes-gpu] [--variant-table FILE] [--indirect-args-gpu] [--late-check]`
//! Paths from the environment: PSVI_CAPTURE (KytyPS5 capture dir), PSVI_SHADER_STORE
//! (pipeline-cache dir), optional PSVI_ORACLE (oracle dump: comparison target) and
//! PSVI_ORACLE_ALT (a second oracle run: ops whose records differ are reported as unstable).

use psvi_resolve::oracle::Oracle;
use psvi_resolve::programs::Programs;
use psvi_resolve::run::{FrameStats, RunConfig, run};
use std::collections::HashSet;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

fn env_path(k: &str) -> Option<PathBuf> {
    std::env::var_os(k).map(PathBuf::from)
}

fn print_frame(f: u32, s: &FrameStats) {
    let pct = |a: usize, b: usize| {
        if b == 0 {
            0.0
        } else {
            100.0 * a as f64 / b as f64
        }
    };
    println!(
        "  frame {f}: scan ops {}, resolved {}, zero-work skipped {}; oracle ops {}: compared {}, exact {} ({:.2}%); stages compared {}, exact {} ({:.2}%); heap stages {} exact {}; keys exact {}, user data exact {}",
        s.scan_ops,
        s.resolved_ops,
        s.skipped_zero_work,
        s.oracle_ops,
        s.ops_compared,
        s.ops_exact,
        pct(s.ops_exact, s.ops_compared),
        s.stages_compared,
        s.stages_exact,
        pct(s.stages_exact, s.stages_compared),
        s.heap_stages,
        s.heap_exact,
        s.keys_exact,
        s.user_data_exact
    );
    let m = &s.modules;
    let mp = |i: usize| format!("{}/{} ({:.2}%)", m[i].1, m[i].0, pct(m[i].1, m[i].0));
    println!(
        "    module ids equal: mesh {}, vertex {}, pixel {}, compute {}; differing: {} flagged GPU-dependent, {} by a self-check only, {} unflagged",
        mp(0),
        mp(1),
        mp(2),
        mp(3),
        s.module_flagged_gpu,
        s.module_flagged_check,
        s.module_unflagged
    );
    println!(
        "    GPU-dependent ops (walk read memory an earlier GPU op writes): {} compared, {} of them equal the oracle",
        s.gpu_dependent_ops, s.gpu_dependent_exact
    );
    if s.late_ops > 0 {
        println!(
            "    late-memory check: {} ops, {} flagged GPU-dependent ({:.1}%); unflagged whose late walk differs: {} (GPU/other bytes), {} (late CPU writes only), {} (later CP data writes); unflagged with a late difference that also differ from the oracle: {}",
            s.late_ops,
            s.late_flagged,
            pct(s.late_flagged, s.late_ops),
            s.late_unflagged_differ,
            s.late_unflagged_differ_cpu,
            s.late_cp_explained,
            s.late_unflagged_differ_inexact
        );
        for e in &s.late_examples {
            println!("        {e}");
        }
    }
    println!(
        "    uniform fills: detected buffer {} image {}; oracle consumed {}: detected {}, missed {}; detected but executed by the reference {}",
        s.fill_detected[0],
        s.fill_detected[1],
        s.fill_consumed,
        s.fill_agree,
        s.fill_missed,
        s.fill_extra
    );
    for e in &s.fill_examples {
        println!("        {e}");
    }
    println!(
        "    self-checks failed (all / on stages equal to the oracle): {}",
        psvi_resolve::work::check::NAMES
            .iter()
            .enumerate()
            .map(|(b, n)| format!("{n} {}/{}", s.check_fail[b], s.check_fail_exact[b]))
            .collect::<Vec<_>>()
            .join(", ")
    );
    println!(
        "    self-checks failed per op (all / ops equal to the oracle): {}",
        psvi_resolve::work::check::NAMES
            .iter()
            .enumerate()
            .map(|(b, n)| format!("{n} {}/{}", s.op_check_fail[b], s.op_check_fail_exact[b]))
            .collect::<Vec<_>>()
            .join(", ")
    );
    println!(
        "    zero work: skipped {} (oracle skipped {}, oracle executed {}); executed with possibly GPU-written arguments {} (oracle executed {})",
        s.skipped_zero_work,
        s.zero_skip_agree,
        s.zero_skip_oracle_exec,
        s.zero_unknown_exec,
        s.zero_unknown_oracle_exec
    );
    let k = &s.keys;
    if k.draws > 0 {
        println!(
            "    pipeline keys: {} draws, exact {} ({:.2}%), exact with oracle module ids {} ({:.2}%), no state {}, reference key unknown {}",
            k.draws,
            k.exact,
            pct(k.exact, k.draws),
            k.exact_with_oracle_ids,
            pct(k.exact_with_oracle_ids, k.draws),
            k.no_state,
            k.unknown_reference
        );
        println!(
            "      dynamic state vs the oracle record: viewport 0 differs {}, scissor 0 differs {}, viewport count differs {}",
            k.viewport_mismatch, k.scissor_mismatch, k.viewport_count_mismatch
        );
        for (field, n) in &k.fields {
            println!("      key field {field}: {n}");
        }
        for e in &k.examples {
            println!("        {e}");
        }
    }
    for (class, (n, nu, ex)) in &s.classes {
        println!("    mismatch {class}: {n} stages ({nu} in unstable ops)");
        for e in ex {
            println!("        {e}");
        }
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let arg = |name: &str| {
        args.iter()
            .position(|a| a == name)
            .and_then(|i| args.get(i + 1))
            .cloned()
    };
    let flag = |name: &str| args.iter().any(|a| a == name);
    let (Some(cap_dir), Some(store_dir)) =
        (env_path("PSVI_CAPTURE"), env_path("PSVI_SHADER_STORE"))
    else {
        eprintln!("set PSVI_CAPTURE and PSVI_SHADER_STORE (PSVI_ORACLE optional)");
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
    let oracle = match env_path("PSVI_ORACLE").map(|d| Oracle::open(&d)) {
        Some(Ok(o)) => Some(o),
        Some(Err(e)) => {
            eprintln!("{e}");
            return ExitCode::FAILURE;
        }
        None => None,
    };
    let mut programs = match Programs::open(&store_dir) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::FAILURE;
        }
    };
    // `--variant-table FILE`: GPU-side selection (variant plans for the listed programs).
    if let Some(p) = arg("--variant-table") {
        match psvi_resolve::variant::VariantTable::load(std::path::Path::new(&p)) {
            Ok(t) => {
                println!(
                    "variant table: {} programs, {} selectable (variant / variant-partial)",
                    t.len(),
                    t.selectable()
                );
                programs.set_variants(Some(t));
            }
            Err(e) => {
                eprintln!("{e}");
                return ExitCode::FAILURE;
            }
        }
    }
    // `--prewarm THREADS [--prewarm-head SECONDS]`: background plan prewarm.
    let programs = std::sync::Arc::new(programs);
    let prewarm = arg("--prewarm")
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&t| t > 0)
        .map(|t| {
            std::sync::Arc::new(psvi_resolve::prewarm::Prewarm::start(
                std::sync::Arc::clone(&programs),
                t,
                matches!(
                    std::env::var("PSVI_WALK").as_deref(),
                    Ok("rust") | Ok("verify")
                ),
                psvi_resolve::prewarm::max_plans_from_env(),
            ))
        });
    let mut unstable = HashSet::new();
    let mut alt_map = std::collections::HashMap::new();
    if let (Some(o), Some(alt)) = (&oracle, env_path("PSVI_ORACLE_ALT"))
        && let Ok(o2) = Oracle::open(&alt)
    {
        for b in &o2.ops {
            let mut v = [(0u64, 0u64); 4];
            for (k, sl) in b.slots.iter().enumerate() {
                v[k] = (sl.snapshot_hash, sl.specialization_hash);
            }
            alt_map.insert(b.ordinal, v);
        }
        for (a, b) in o.ops.iter().zip(&o2.ops) {
            let differs = a.status != b.status
                || a.pipeline_key_hash != b.pipeline_key_hash
                || a.slots
                    .iter()
                    .zip(&b.slots)
                    .any(|(x, y)| x.snapshot_hash != y.snapshot_hash || x.module_id != y.module_id);
            if differs {
                unstable.insert(a.ordinal);
            }
        }
    }
    println!(
        "opened in {:.1} s: {} calls, {} oracle ops, {} programs known, {} unstable ops",
        t.elapsed().as_secs_f64(),
        cap.num_calls(),
        oracle.as_ref().map_or(0, |o| o.ops.len()),
        programs.known_programs(),
        unstable.len()
    );
    let mut cfg = RunConfig {
        host: programs.capture_host(),
        max_frames: arg("--frames").and_then(|v| v.parse().ok()),
        max_ops: arg("--max-ops").and_then(|v| v.parse().ok()).unwrap_or(0),
        timing_threads: arg("--threads")
            .map(|v| v.split(',').filter_map(|x| x.parse().ok()).collect())
            .unwrap_or_default(),
        timing_repeats: arg("--repeats").and_then(|v| v.parse().ok()).unwrap_or(3),
        timing_frame: arg("--timing-frame").and_then(|v| v.parse().ok()),
        census: flag("--census"),
        unstable,
        examples_per_class: arg("--examples").and_then(|v| v.parse().ok()).unwrap_or(4),
        late_memory: !flag("--no-late-memory"),
        memory_diff: flag("--memory-diff"),
        why: flag("--why"),
        gpu_pages_from_capture: flag("--gpu-pages"),
        late_check: flag("--late-check"),
        gpu_writes_pool: flag("--gpu-writes-pool"),
        late_slack: arg("--late-slack")
            .and_then(|v| v.parse().ok())
            .unwrap_or(0),
        cp_writes: !flag("--no-cp-writes"),
        cp_writes_gpu: flag("--cp-writes-gpu"),
        live_cp: flag("--live-cp"),
        prewarm: prewarm.clone(),
        prewarm_head_start: arg("--prewarm-head")
            .and_then(|v| v.parse().ok())
            .unwrap_or(0.0),
        full_heap_refresh: flag("--full-heap-refresh"),
        alt: alt_map,
        stage_repeats: arg("--stage-repeats")
            .and_then(|v| v.parse().ok())
            .unwrap_or(0),
        direct_stage_timing: !flag("--guarded-stage-timing"),
        scale_threads: arg("--scale")
            .map(|v| v.split(',').filter_map(|x| x.parse().ok()).collect())
            .unwrap_or_default(),
        ..Default::default()
    };
    // `--indirect-args-gpu`: the production configuration (indirect dispatch arguments stay on
    // the GPU; the walk does not see CPU-read group counts).
    cfg.host.cpu_reads_thread_dimension_args = !flag("--indirect-args-gpu");
    let rep = match run(&cap, oracle.as_ref(), &programs, &cfg) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("run: {e}");
            return ExitCode::FAILURE;
        }
    };
    println!(
        "PARITY (scan {:.1} s, resolve {:.1} s, {:.0} MiB populated; {} shaders registered; oracle ops unmatched {}, frame index differs on {} ops)",
        rep.scan_time.as_secs_f64(),
        rep.resolve_time.as_secs_f64(),
        rep.map_populated_bytes as f64 / 1048576.0,
        rep.shaders_registered,
        rep.oracle_unmatched_ops,
        rep.frame_offset_mismatches
    );
    for (f, s) in &rep.frames {
        print_frame(*f, s);
    }
    let md = &rep.memdiff;
    if md.stages > 0 {
        println!(
            "  memory diff (release-time vs paced): {} stages, {} with a differing walker load; {} differ from the oracle, {} of them with a differing load",
            md.stages, md.stages_with_diff, md.stages_mismatch, md.stages_mismatch_with_diff
        );
        for (class, (loads, stages, mism)) in &md.by_region {
            let pages = md.pages.get(class);
            println!(
                "    {class}: {loads} loads, {} pages, {stages} stages ({mism} differ from the oracle); pages {:x?}",
                pages.map_or(0, |p| p.len()),
                pages.map(|p| p.iter().take(12).collect::<Vec<_>>())
            );
        }
        println!(
            "    differ from the oracle without a differing walker load: {} image-heap stages with descriptor-pool pages rewritten after release, {} other image-heap stages, {} others",
            md.mismatch_heap_pool_rewritten, md.mismatch_heap_other, md.mismatch_other
        );
    }
    if !rep.why.by_cause.is_empty() {
        println!("  mismatch causes (stage kind, cause: stages, of them module-id mismatches):");
        for ((kind, cause), (n, nm, ex)) in &rep.why.by_cause {
            println!("    {kind:>7} | {cause}: {n} ({nm} module)");
            for e in ex {
                println!("        {e}");
            }
        }
        for (cause, (sum, max, n)) in &rep.why.delay {
            println!(
                "    delay of the first rewrite after the paced point, {cause}: mean {:.1} calls, max {max} ({n} stages)",
                *sum as f64 / (*n).max(1) as f64
            );
        }
    }
    let c = &rep.counters;
    println!(
        "  GPU-written set: {} ops flagged GPU-dependent ({} only by a device-address wildcard, {} by write ranges, {} by thread-dimension arguments); {} ops wrote the wildcard; device-address write stages unbounded {}, bounded by facts {}, without a module {}; stray V#s capped {}, write ranges clipped to the binding cap {}",
        c.gpu_dependent,
        c.gpu_dependent_ptw,
        c.gpu_dependent - c.gpu_dependent_ptw,
        c.gpu_dependent_args,
        c.pt_wildcards,
        c.pt_unbounded,
        c.pt_bounded,
        c.pt_no_module,
        c.stray_capped,
        c.writes_capped
    );
    let h = rep.heap;
    println!(
        "  image heap (psvi-imageheap-core): {:.1} ms in walks that acquired; {} acquires ({} misses), {} dwords read ({} changed), {} probes classified, {} elements, {} views, {} tables ({} moved, {} dropped)",
        rep.heap_time.as_secs_f64() * 1e3,
        h.acquires,
        h.acquire_misses,
        h.dwords_read,
        h.dwords_changed,
        h.probes_updated,
        h.elements_created,
        h.views_created,
        h.memories_created,
        h.memories_moved,
        h.memories_dropped
    );
    println!(
        "  snapshot store after the pass: {} group versions, {} snapshots, {} register files",
        rep.snapshots_held.0, rep.snapshots_held.1, rep.snapshots_held.2
    );
    for p in &rep.chain_problems {
        println!("  chain: {p}");
    }
    ExitCode::SUCCESS
}
