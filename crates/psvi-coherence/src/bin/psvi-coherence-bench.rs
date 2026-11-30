//! Benchmark of the write-detection mechanisms on a model of the title's write pattern
//! (see `psvi_coherence::workload`). One configuration per invocation; prints one result line.
//!
//! Example: `psvi-coherence-bench --mech uffd --writers 6 --total-gib 4 --registered-gib 2.5
//! --ranges 10000 --hz 30 --seconds 10`
//!
//! Windows: `--mech vprotect --backing section` is the live tracker (`psvi_coherence::vprotect`,
//! `VirtualProtect` + a vectored exception handler) on guest memory mapped like the emulator's
//! (section views); `--fault-window-kib` sets its fault window (live default 4). `--mech
//! writewatch` needs `--backing watched`; `--mech hash` runs on any backing. Thread CPU time
//! there has clock-tick resolution, so per-collect costs are also reported from cycles
//! (`QueryThreadCycleTime`) converted with the measured counter rate (`tsc_ghz`, `*_cyc_us`);
//! instructions are not available (printed as 0).

#[cfg(any(target_os = "linux", windows))]
fn main() {
    use psvi_coherence::workload::{Backing, Config, Mech, quantiles, run};
    use std::time::Duration;
    let mut cfg = Config {
        total_bytes: 4 << 30,
        registered_bytes: 5 << 29,
        ranges: 10_000,
        writers: 3,
        cold_pages_per_frame: 300,
        hot_pages: 256,
        unregistered_bytes_per_frame: 64 << 20,
        hz: Some(30.0),
        duration: Duration::from_secs(10),
        verify: true,
        ..Default::default()
    };
    let mut label = String::new();
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    let gib = |s: &str| (s.parse::<f64>().expect("number") * (1u64 << 30) as f64) as u64;
    while i < args.len() {
        let v = args.get(i + 1).cloned().unwrap_or_default();
        match args[i].as_str() {
            "--mech" => cfg.mech = Mech::parse(&v).expect("mech"),
            "--backing" => cfg.backing = Backing::parse(&v).expect("backing"),
            "--total-gib" => cfg.total_bytes = gib(&v),
            "--registered-gib" => cfg.registered_bytes = gib(&v),
            "--registered-mib" => cfg.registered_bytes = gib(&v) >> 10,
            "--ranges" => cfg.ranges = v.parse().expect("ranges"),
            "--writers" => cfg.writers = v.parse().expect("writers"),
            "--cold" => cfg.cold_pages_per_frame = v.parse().expect("cold"),
            "--hot" => cfg.hot_pages = v.parse().expect("hot"),
            "--unreg-mib" => {
                cfg.unregistered_bytes_per_frame = v.parse::<u64>().expect("mib") << 20
            }
            "--hz" => {
                cfg.hz = if v == "0" {
                    None
                } else {
                    Some(v.parse().expect("hz"))
                }
            }
            "--seconds" => cfg.duration = Duration::from_secs_f64(v.parse().expect("seconds")),
            "--no-verify" => {
                cfg.verify = false;
                i += 1;
                continue;
            }
            "--label" => label = v,
            "--coalesce-kib" => cfg.coalesce_gap = v.parse::<u64>().expect("kib") << 10,
            "--fault-window-kib" => cfg.fault_window = v.parse::<u64>().expect("kib") << 10,
            "--seed" => cfg.seed = v.parse().expect("seed"),
            "--help" | "-h" => {
                println!(
                    "options: --mech none|mprotect|uffd|softdirty|softdirty-scan|hash (Linux) | \
                     none|vprotect|writewatch|hash (Windows) \
                     --backing anon|anon-thp|memfd (Linux) | anon|section|watched (Windows) \
                     --total-gib G --registered-gib G | --registered-mib M --ranges N --writers N \
                     --cold N --hot N --unreg-mib M --hz HZ (0 = lock-step) --seconds S --no-verify \
                     --label L --coalesce-kib K --fault-window-kib K (vprotect, default 4) --seed N"
                );
                return;
            }
            a => panic!("unknown argument {a}"),
        }
        i += 2;
    }
    let r = match run(&cfg) {
        Ok(r) => r,
        Err(e) => {
            println!("{label} mech={} ERROR {e}", cfg.mech.name());
            std::process::exit(1);
        }
    };
    let q = [0.5, 0.1, 0.9];
    let cc = quantiles(&r.collect_cpu_ns, &q);
    let cw = quantiles(&r.collect_wall_ns, &q);
    let wl = quantiles(&r.write_lat_ns, &[0.5, 0.99, 0.999, 1.0]);
    let ch = quantiles(&r.chunk_lat_ns, &[0.5, 0.99, 0.999]);
    let wf = quantiles(&r.writer_frame_cpu_ns, &q);
    let ci = quantiles(&r.collect_instr, &q);
    let cy = quantiles(&r.collect_cycles, &q);
    let wi = quantiles(&r.writer_frame_instr, &q);
    let wy = quantiles(&r.writer_frame_cycles, &q);
    let ghz = tsc_ghz();
    let cyc_us = |c: u64| if ghz > 0.0 { c as f64 / ghz / 1e3 } else { 0.0 };
    let reg_gib = r.registered_bytes as f64 / (1u64 << 30) as f64;
    let fps = r.frames as f64 / cfg.duration.as_secs_f64();
    println!(
        "{label} mech={} backing={:?} fault_window_kib={} writers={} hz={} frames={} fps={:.1} reg_gib={:.2} ranges={} register_ms={:.1} \
collect_cpu_us med={:.0} p10={:.0} p90={:.0} wall_us med={:.0} p90={:.0} per_gib_us={:.0} \
dirty_pages/frame={:.0} syscalls/frame={:.0} \
write_ns p50={} p99={} p999={} max={} chunk64k_us p50={:.1} p99={:.1} p999={:.1} \
writer_frame_cpu_ms med={:.2} p10={:.2} p90={:.2} minflt/writer-frame={:.0} sigfaults/frame={:.0} \
tracked_writes={} missed={} fp_pages/frame={:.1} \
collect_minstr med={:.2} p90={:.2} collect_mcycles med={:.2} writer_frame_minstr med={:.2} p90={:.2} \
writer_frame_mcycles med={:.2} p90={:.2} tsc_ghz={:.2} collect_cyc_us med={:.0} p90={:.0} writer_frame_cyc_ms med={:.2} p90={:.2}",
        cfg.mech.name(),
        cfg.backing,
        cfg.fault_window >> 10,
        cfg.writers,
        cfg.hz
            .map(|h| h.to_string())
            .unwrap_or_else(|| "max".into()),
        r.frames,
        fps,
        reg_gib,
        r.ranges,
        r.register_ms,
        cc[0] as f64 / 1e3,
        cc[1] as f64 / 1e3,
        cc[2] as f64 / 1e3,
        cw[0] as f64 / 1e3,
        cw[2] as f64 / 1e3,
        if reg_gib > 0.0 {
            cc[0] as f64 / 1e3 / reg_gib
        } else {
            0.0
        },
        r.collect_stats.dirty_pages as f64 / r.frames.max(1) as f64,
        r.collect_stats.syscalls as f64 / r.frames.max(1) as f64,
        wl[0],
        wl[1],
        wl[2],
        wl[3],
        ch[0] as f64 / 1e3,
        ch[1] as f64 / 1e3,
        ch[2] as f64 / 1e3,
        wf[0] as f64 / 1e6,
        wf[1] as f64 / 1e6,
        wf[2] as f64 / 1e6,
        r.writer_minor_faults as f64 / r.writer_frames.max(1) as f64,
        r.signal_faults as f64 / r.frames.max(1) as f64,
        r.tracked_writes,
        r.missed,
        r.false_positive_pages as f64 / r.frames.max(1) as f64,
        ci[0] as f64 / 1e6,
        ci[2] as f64 / 1e6,
        cy[0] as f64 / 1e6,
        wi[0] as f64 / 1e6,
        wi[2] as f64 / 1e6,
        wy[0] as f64 / 1e6,
        wy[2] as f64 / 1e6,
        ghz,
        cyc_us(cy[0]),
        cyc_us(cy[2]),
        cyc_us(wy[0]) / 1e3,
        cyc_us(wy[2]) / 1e3,
    );
}

/// Thread cycles per nanosecond of a busy loop on this thread (the counter's rate: on Windows
/// `QueryThreadCycleTime` counts time-stamp-counter ticks); 0 without a cycle counter.
#[cfg(any(target_os = "linux", windows))]
fn tsc_ghz() -> f64 {
    let Some(p) = psvi_coherence::util::PerfCounter::for_this_thread() else {
        return 0.0;
    };
    let (_, c0) = p.read();
    let t0 = std::time::Instant::now();
    let mut x = 1u64;
    while t0.elapsed() < std::time::Duration::from_millis(100) {
        x = std::hint::black_box(x.wrapping_mul(6364136223846793005).wrapping_add(1));
    }
    let (_, c1) = p.read();
    (c1 - c0) as f64 / t0.elapsed().as_nanos() as f64
}

#[cfg(not(any(target_os = "linux", windows)))]
fn main() {
    eprintln!("the benchmark needs Linux or Windows");
}
