//! Plans real frames of a capture through the contract (env-gated):
//! `PSVI_CAPTURE=<capture dir> PSVI_SHADER_STORE=<store dir>` and a build with the translator
//! library (`KYTY_SHADER_LIB_DIR`). Run in release mode with `--nocapture` for the numbers.

#[test]
fn plan_real_frames_and_check_them() {
    let (Some(cap), Some(store)) = (
        std::env::var_os("PSVI_CAPTURE"),
        std::env::var_os("PSVI_SHADER_STORE"),
    ) else {
        eprintln!("skipped: set PSVI_CAPTURE=<capture dir> and PSVI_SHADER_STORE=<store dir>");
        return;
    };
    if !psvi_shader::available() {
        eprintln!("skipped: psvi-shader built against the stub (set KYTY_SHADER_LIB_DIR)");
        return;
    }
    let cap_dir = std::env::split_paths(&cap).next().unwrap();
    let _ = psvi_shader::init(false, true);
    let cap = psvi_capture::Capture::open(&cap_dir).unwrap();
    let ends = cap
        .ranges()
        .iter()
        .map(|r| r.start + r.size)
        .max()
        .unwrap_or(0);
    eprintln!(
        "guest ranges: {} (highest end {ends:#x})",
        cap.ranges().len()
    );
    let t = std::time::Instant::now();
    let r = psvi_chainprobe::probe(
        &cap,
        std::path::Path::new(&store),
        &psvi_chainprobe::ProbeOptions {
            max_frames: None,
            check: true,
            explain: std::env::var_os("PSVI_PROBE_EXPLAIN").is_some(),
            known_always: std::env::var_os("PSVI_PROBE_KNOWN_ALWAYS").is_some(),
        },
    )
    .unwrap();
    eprintln!(
        "{} segments, {} scan ops, {} resolved draws/dispatches, {} zero-work, in {:?}\nadapter {:?}",
        r.segments,
        r.scan_ops,
        r.resolved_shader_ops,
        r.zero_work,
        t.elapsed(),
        r.adapter
    );
    for f in &r.frames {
        let s = &f.stats;
        eprintln!(
            "frame {}: {} plan ops, {} draws, {} dispatches; {} passes, {} groups, {} batches; barrier cmds {} (global {}, image {}, full {}); safe lane {} {:?}; check {:?}; resolve reasons {:?}",
            f.frame,
            f.plan_ops,
            s.draws,
            s.dispatches,
            s.passes,
            s.groups,
            s.batches,
            s.barrier_cmds,
            s.global_barriers,
            s.image_barriers,
            s.full_barriers,
            s.safe_lane,
            psvi_ir::SafeReason::ALL
                .iter()
                .filter(|r| s.safe_by_reason.get(r.index()).copied().unwrap_or(0) > 0)
                .map(|r| (r.name(), s.safe_by_reason[r.index()]))
                .collect::<Vec<_>>(),
            f.check,
            f.resolve_reasons
        );
        eprintln!(
            "  splits: hazard {} change {} cut {} full {}; hints {} (with barrier {}), barriers without hint {}; wildcard ops {}, heap reads {}; folded clears {}, load dont-care {}",
            s.split_hazard,
            s.split_change,
            s.split_cut,
            s.split_full,
            s.hints,
            s.hints_with_barrier,
            s.barriers_without_hint,
            s.wildcard_ops,
            s.heap_read_ops,
            s.folded_clears,
            s.load_dont_care
        );
        eprintln!(
            "  planner {:.1} ms, {:.0} ns per plan op",
            f.plan_ns as f64 / 1e6,
            f.plan_ns as f64 / f.plan_ops.max(1) as f64
        );
        if let Some(e) = &f.explain {
            psvi_chainprobe::explain::print(f.frame, e, 25);
        }
        for v in &f.violations {
            eprintln!("  {v}");
        }
    }
    for f in &r.frames {
        assert!(f.check.is_ok(), "frame {}: plan not safe", f.frame);
    }
    assert!(!r.frames.is_empty());
}
