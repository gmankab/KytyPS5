//! Measurement: what a store's first sights cost when they are paid by loading from the store.
//! `facts_load_bench [threads,...]`; store dir from PSVI_SHADER_STORE.
//!
//! - module facts: every stored module decompressed and decoded (`Store::load_module`, what
//!   `Programs::facts` did on a first lookup), serial and on T threads;
//! - plans: the stored programs the walk cache does not cover, loaded from the store.
use psvi_shader::{RecordKind, Store};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

fn main() {
    let threads: Vec<usize> = std::env::args()
        .nth(1)
        .map(|v| v.split(',').filter_map(|x| x.parse().ok()).collect())
        .unwrap_or_else(|| vec![1, 2, 4]);
    let _ = psvi_shader::init(false, true);
    let dir =
        std::path::PathBuf::from(std::env::var("PSVI_SHADER_STORE").expect("PSVI_SHADER_STORE"));
    let sp = psvi_shader::files::locate_store(&dir).expect("store");
    let t = Instant::now();
    let p = psvi_resolve::programs::Programs::open(&dir).expect("store");
    println!("Programs::open {:.1} ms", t.elapsed().as_secs_f64() * 1e3);
    // PRELOAD=<threads>: the first-sight loader's preload of every module's facts and the facts
    // file it writes (beside the store!), then a second open that reads it.
    if let Some(t) = std::env::var("PRELOAD")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
    {
        use psvi_resolve::firstsight::LoaderStats as L;
        let mut q = psvi_resolve::programs::Programs::open(&dir).expect("store");
        let start = Instant::now();
        let (file, n) = q.start_first_sight_loader(t, true);
        while L::get(&q.first_sight_loader().unwrap().0.facts_written) == 0 && n > 0 {
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        let (st, _) = q.first_sight_loader().unwrap();
        println!(
            "preload on {t} loader threads: {file} from the file, {n} queued, {} loaded, file of {} written after {:.2} s, longest job {:.1} ms",
            L::get(&st.facts_loaded),
            L::get(&st.facts_written),
            start.elapsed().as_secs_f64(),
            L::get(&st.max_ns) as f64 / 1e6
        );
        drop(q);
        let t0 = Instant::now();
        let mut r = psvi_resolve::programs::Programs::open(&dir).expect("store");
        let open_ms = t0.elapsed().as_secs_f64() * 1e3;
        let (file, n) = r.start_first_sight_loader(t, true);
        let ids: Vec<u64> = (0..store_ids_len(&sp))
            .filter_map(|i| store_id(&sp, i))
            .collect();
        let t1 = Instant::now();
        let pending = ids
            .iter()
            .filter(|&&id| r.facts_ready(id) == psvi_resolve::programs::Ready::Pending)
            .count();
        println!(
            "next open {open_ms:.0} ms: {file} facts from the file, {n} to preload; {} lookups in {:.3} ms, {pending} not ready",
            ids.len(),
            t1.elapsed().as_secs_f64() * 1e3
        );
        // Every fact from the file equals the module's own.
        let store = Store::open(&sp).expect("store");
        let differ = ids
            .iter()
            .filter(|&&id| {
                let own = store
                    .find_module(id)
                    .ok()
                    .and_then(|i| store.load_module(i).ok())
                    .and_then(|m| psvi_resolve::programs::module_facts(&m));
                r.facts_ready(id) != psvi_resolve::programs::Ready::Done(own)
            })
            .count();
        println!("facts from the file that differ from the module's: {differ}");
        return;
    }
    let store = Store::open(&sp).expect("store");
    let info = store.info().expect("info");
    let mut modules = Vec::new();
    let mut plans = Vec::new();
    for i in 0..info.record_count {
        let r = store.record(i).expect("record");
        if r.kind == RecordKind::Module {
            modules.push(i);
            if r.plan_size > 0 {
                plans.push((i, r.key.packed_hash()));
            }
        }
    }
    println!(
        "store: {} records, {} modules, {} with plans, {:.0} MiB",
        info.record_count,
        modules.len(),
        plans.len(),
        info.file_size as f64 / 1048576.0
    );
    for &n in &threads {
        let next = AtomicUsize::new(0);
        let max_ns = std::sync::atomic::AtomicU64::new(0);
        let start = Instant::now();
        std::thread::scope(|s| {
            for _ in 0..n {
                s.spawn(|| {
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        let Some(&idx) = modules.get(i) else { break };
                        let t = Instant::now();
                        let f = store
                            .load_module(idx)
                            .ok()
                            .and_then(|m| psvi_resolve::programs::module_facts(&m));
                        assert!(f.is_some(), "record {idx}: no facts");
                        max_ns.fetch_max(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
                    }
                });
            }
        });
        let wall = start.elapsed().as_secs_f64();
        println!(
            "module facts, {n} thread(s): {:.2} s wall, {:.2} ms/module (wall/count), max {:.1} ms",
            wall,
            wall * 1e3 / modules.len().max(1) as f64 * n as f64,
            max_ns.load(Ordering::Relaxed) as f64 / 1e6
        );
    }
    let (cache_len, _) = p.walk_cache_stats();
    let uncovered: Vec<_> = plans
        .iter()
        .filter(|&&(_, k)| p.cached_walk(k).is_none())
        .collect();
    println!(
        "walk cache: {cache_len} entries; stored programs without an entry: {}",
        uncovered.len()
    );
    let t = Instant::now();
    let mut max = 0f64;
    for &&(i, _) in &uncovered {
        let t1 = Instant::now();
        let _ = store.load_plan(i);
        max = max.max(t1.elapsed().as_secs_f64());
    }
    println!(
        "plan loads of those: {:.2} s serial, {:.1} ms mean, max {:.1} ms",
        t.elapsed().as_secs_f64(),
        t.elapsed().as_secs_f64() * 1e3 / uncovered.len().max(1) as f64,
        max * 1e3
    );
    // A fresh reader: walk-cache first sights (file read + decode), every cached program.
    let q = psvi_resolve::programs::Programs::open(&dir).expect("store");
    let (mut sum, mut max, mut n) = (0f64, 0f64, 0usize);
    for &(_, k) in &plans {
        let t = Instant::now();
        if q.cached_walk(k).is_some() {
            let s = t.elapsed().as_secs_f64();
            sum += s;
            max = max.max(s);
            n += 1;
        }
    }
    println!(
        "walk-cache first sights: {n}, {:.3} ms mean, max {:.2} ms",
        sum * 1e3 / n.max(1) as f64,
        max * 1e3
    );
    // LOWER=<n>: plan load + lowering (what a first sight without a cache entry costs) of the
    // first n stored programs.
    if let Some(n) = std::env::var("LOWER")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
    {
        let mut seen = rustc_hash::FxHashSet::default();
        let (mut ls, mut lm, mut ps, mut pm, mut c) = (0f64, 0f64, 0f64, 0f64, 0usize);
        for &(i, k) in plans.iter().filter(|&&(_, k)| seen.insert(k)).take(n) {
            let _ = k;
            let t = Instant::now();
            let Ok(plan) = store.load_plan(i) else {
                continue;
            };
            let p = t.elapsed().as_secs_f64();
            let t = Instant::now();
            let _ = psvi_resolve::rwalk::lower_plan(&plan);
            let l = t.elapsed().as_secs_f64();
            (ps, pm, ls, lm, c) = (ps + p, pm.max(p), ls + l, lm.max(l), c + 1);
        }
        println!(
            "first sight without cache over {c} programs: plan load {:.1} ms mean / {:.1} max, lowering {:.1} ms mean / {:.1} max",
            ps * 1e3 / c.max(1) as f64,
            pm * 1e3,
            ls * 1e3 / c.max(1) as f64,
            lm * 1e3
        );
    }
}

fn store_ids_len(sp: &std::path::Path) -> u32 {
    Store::open(sp)
        .and_then(|s| s.info())
        .map_or(0, |i| i.record_count)
}

fn store_id(sp: &std::path::Path, i: u32) -> Option<u64> {
    thread_local! {
        static S: std::cell::OnceCell<Store> = const { std::cell::OnceCell::new() };
    }
    S.with(|s| {
        let s = s.get_or_init(|| Store::open(sp).expect("store"));
        s.record(i)
            .ok()
            .filter(|r| r.kind == RecordKind::Module)
            .map(|r| r.module_id)
    })
}
