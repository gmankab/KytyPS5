//! Alias-map statistics and lookup cost of captures (CPU only).
//! `cargo run --release -p psvi-guestmap --example alias_map -- <capture dir>... [--lookups N]`
//! Lookups mix addresses inside the aliased windows (pool pages) and outside; with
//! `PSVI_PERF_LOOP=1` only the lookup loop runs (for `perf stat -e instructions`).
use psvi_guestmap::alias_map;
use std::time::Instant;

fn main() {
    let mut dirs = Vec::new();
    let mut n: u64 = 20_000_000;
    let mut it = std::env::args().skip(1);
    while let Some(a) = it.next() {
        if a == "--lookups" {
            n = it.next().and_then(|v| v.parse().ok()).unwrap_or(n);
        } else {
            dirs.push(a);
        }
    }
    for d in dirs {
        let cap = match psvi_capture::Capture::open(std::path::Path::new(&d)) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("{d}: {e}");
                continue;
            }
        };
        let t = Instant::now();
        let m = alias_map(&cap);
        let build = t.elapsed();
        let s = m.stats();
        let (lo, hi) = m.aliased_span();
        println!(
            "{}: build {:.1} ms, generation {}, {:?}, aliased span {lo:#x}..{hi:#x} ({:.0} MiB), table {:.0} KiB",
            std::path::Path::new(&d)
                .file_name()
                .map_or(d.clone(), |f| f.to_string_lossy().into_owned()),
            build.as_secs_f64() * 1e3,
            m.generation(),
            s,
            (hi - lo) as f64 / 1048576.0,
            s.table_entries as f64 * 8.0 / 1024.0
        );
        // Lookup cost: xorshift addresses, half inside the aliased span, half outside.
        let mut x = 0x9e37_79b9_7f4a_7c15u64;
        let mut out = Vec::with_capacity(8);
        let mut acc = 0u64;
        // The pool window(s) proper: the first 3.4 GiB above the lowest aliased page.
        let pool_lo = lo;
        let pool_span = (hi - lo).clamp(1, 0x0d4_0000_0000 - 0x0d3_2c3d_0000 + 0xc_0000_0000);
        let only = std::env::var("PSVI_ALIAS_ONLY").ok();
        for (label, inside) in [
            ("inside aliased span", true),
            ("outside (common case)", false),
        ] {
            if only.as_deref().is_some_and(|o| (o == "inside") != inside) {
                continue;
            }
            let t = Instant::now();
            for _ in 0..n {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                let a = if inside {
                    pool_lo + x % pool_span
                } else {
                    0x10_0000_0000 + (x & 0xff_ffff_fff0)
                };
                out.clear();
                m.canonical(a, 256, &mut out);
                acc = acc.wrapping_add(out[0].0);
            }
            let ns = t.elapsed().as_nanos() as f64 / n as f64;
            println!("  canonical(addr, 256) {label}: {ns:.2} ns per lookup");
        }
        println!("  (checksum {acc:#x})");
    }
}
