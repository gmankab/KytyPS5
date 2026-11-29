//! Measurement: first-sight plan loads of N store programs on T threads (fresh `Programs` per
//! run). `plan_load_bench N T1,T2,...`; store dir from PSVI_SHADER_STORE.
use psvi_resolve::programs::Programs;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

fn rss_mib() -> f64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("VmRSS:"))
                .and_then(|l| l.split_whitespace().nth(1)?.parse::<f64>().ok())
        })
        .map_or(0.0, |kib| kib / 1024.0)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let n: usize = args.get(1).and_then(|v| v.parse().ok()).unwrap_or(1354);
    let threads: Vec<usize> = args
        .get(2)
        .map(|v| v.split(',').filter_map(|x| x.parse().ok()).collect())
        .unwrap_or_else(|| vec![1, 6]);
    let _ = psvi_shader::init(false, true);
    let dir =
        std::path::PathBuf::from(std::env::var("PSVI_SHADER_STORE").expect("PSVI_SHADER_STORE"));
    for &t in &threads {
        let p = Programs::open(&dir).expect("store");
        let mut keys: Vec<u64> = p.keys().map(|k| k.packed_hash()).collect();
        keys.sort_unstable();
        keys.truncate(n);
        let rss0 = rss_mib();
        let next = AtomicUsize::new(0);
        let start = Instant::now();
        std::thread::scope(|s| {
            for _ in 0..t {
                s.spawn(|| {
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        let Some(&k) = keys.get(i) else { break };
                        let _ = p.plan(k);
                    }
                });
            }
        });
        let wall = start.elapsed().as_secs_f64();
        let fs = p.first_sight();
        let rss1 = rss_mib();
        let mut lowered = 0usize;
        if std::env::var_os("LOWER").is_some() {
            for &k in &keys {
                lowered += usize::from(p.plan_and_fast(k, true).is_some_and(|(_, f)| f.is_some()));
            }
        }
        let rss2 = rss_mib();
        if std::env::var_os("SPLIT").is_some() {
            // Lowering split: serialize (C) / decode / lower / Fast::new (Rust), plan bytes.
            let (mut ts, mut td, mut tl, mut tf, mut bytes, mut n) = (0f64, 0f64, 0f64, 0f64, 0usize, 0usize);
            for &k in &keys {
                let Some(plan) = p.plan(k) else { continue };
                let t = Instant::now();
                let Ok(b) = plan.serialize() else { continue };
                ts += t.elapsed().as_secs_f64();
                bytes += b.bytes().len();
                let t = Instant::now();
                let Ok(d) = psvi_walk::old::decode::decode(b.bytes()) else { continue };
                td += t.elapsed().as_secs_f64();
                let t = Instant::now();
                let Ok(prog) = psvi_walk::old::lower(&d) else { continue };
                tl += t.elapsed().as_secs_f64();
                let t = Instant::now();
                let _f = psvi_walk::fast::Fast::new(prog);
                tf += t.elapsed().as_secs_f64();
                n += 1;
            }
            let ms = |x: f64| x * 1e3 / n.max(1) as f64;
            println!(
                "  lowering split over {n}: serialize {:.3} ms, decode {:.3} ms, lower {:.3} ms, Fast::new {:.3} ms per plan; plan bytes mean {:.0} KiB",
                ms(ts), ms(td), ms(tl), ms(tf), bytes as f64 / 1024.0 / n.max(1) as f64
            );
        }
        println!(
            "  RSS: before {rss0:.0} MiB, after plans {rss1:.0} MiB ({:.2} MiB/plan), after {lowered} lowerings {rss2:.0} MiB ({:.2} MiB/lowering)",
            (rss1 - rss0) / keys.len().max(1) as f64,
            (rss2 - rss1) / lowered.max(1) as f64
        );
        println!(
            "{t} thread(s): {} plans in {wall:.2} s wall ({:.2} ms/plan wall); store loads {} cpu {:.1} s, recipe translations {} cpu {:.1} s",
            keys.len(),
            wall * 1e3 / keys.len().max(1) as f64,
            fs[0].0,
            fs[0].1 as f64 / 1e9,
            fs[1].0,
            fs[1].1 as f64 / 1e9
        );
    }
}
