//! Builds the persistent walk-program cache of a shader store (`crate::walkcache`): every
//! program's plan is loaded, lowered and released again (bounded memory). The file is derived
//! from the title's shaders: it stays next to the store (or in PSVI_WALK_CACHE_DIR), never in
//! the repository. `walkcache_build [THREADS]`; store dir from PSVI_SHADER_STORE.
use psvi_resolve::programs::Programs;
use psvi_resolve::walkcache;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

fn main() {
    let threads: usize = std::env::args()
        .nth(1)
        .and_then(|v| v.parse().ok())
        .unwrap_or(6);
    let _ = psvi_shader::init(false, true);
    let dir =
        std::path::PathBuf::from(std::env::var("PSVI_SHADER_STORE").expect("PSVI_SHADER_STORE"));
    let p = Programs::open(&dir).expect("store");
    let stamp = p.store_stamp.expect("store stamp");
    let path = walkcache::cache_path(&p.store_file, stamp);
    let mut keys: Vec<u64> = p.keys().map(|k| k.packed_hash()).collect();
    keys.sort_unstable();
    let b = walkcache::Builder::new(&path, stamp).expect("cache file");
    let (next, ok, uncovered, failed) = (
        AtomicUsize::new(0),
        AtomicUsize::new(0),
        AtomicUsize::new(0),
        AtomicUsize::new(0),
    );
    let t = Instant::now();
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    let Some(&k) = keys.get(i) else { break };
                    let Some(plan) = p.load_plan_uncached(k) else {
                        failed.fetch_add(1, Ordering::Relaxed);
                        continue;
                    };
                    match walkcache::Entry::of_plan(&plan) {
                        Some(e) => {
                            if b.add(k, &e).is_ok() {
                                ok.fetch_add(1, Ordering::Relaxed);
                            }
                        }
                        None => {
                            uncovered.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                }
            });
        }
    });
    let (n, bytes) = b.finish().expect("finish");
    println!(
        "walk cache {}: {n} entries ({} lowered, {} not covered by front end A, {} without a plan), {:.1} MiB, {:.1} s on {threads} threads",
        path.display(),
        ok.load(Ordering::Relaxed),
        uncovered.load(Ordering::Relaxed),
        failed.load(Ordering::Relaxed),
        bytes as f64 / 1048576.0,
        t.elapsed().as_secs_f64()
    );
}
