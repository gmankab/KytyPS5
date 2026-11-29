//! Measurement: first-sight plan loads of N store programs on T threads (fresh `Programs` per
//! run). `plan_load_bench N T1,T2,...`; store dir from PSVI_SHADER_STORE.
use psvi_resolve::programs::Programs;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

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
