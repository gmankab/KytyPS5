//! Executor cost over dumped walks (`walk_parity --dump FILE`): plans, per-walk inputs and every
//! page the walks touch, so executor changes are measured in seconds and without the translator.
//!
//! `walk_bench FILE [--walker fast|reference] [--repeats R] [--check] [--direct-only]`
//! `--check` compares the compiled and the reference executor on every walk. Perf counters
//! (PSVI_PERF_CTL / PSVI_PERF_ACK fifos, `perf stat --control`) are enabled around the timed loop.

use psvi_walk::fast::Fast;
use psvi_walk::{Config, Descriptor, Inputs, Program, WalkContext, WalkMemory};
use std::collections::HashMap;
use std::io::{BufRead, Write};

struct Rd<'a>(&'a [u8]);

impl<'a> Rd<'a> {
    fn take(&mut self, n: usize) -> &'a [u8] {
        let (h, t) = self.0.split_at(n);
        self.0 = t;
        h
    }
    fn u8(&mut self) -> u8 {
        self.take(1)[0]
    }
    fn u32(&mut self) -> u32 {
        u32::from_le_bytes(self.take(4).try_into().unwrap())
    }
    fn u64(&mut self) -> u64 {
        u64::from_le_bytes(self.take(8).try_into().unwrap())
    }
}

struct Case {
    entry: usize,
    user_data: Vec<u32>,
    base: u64,
    wg: Option<[u32; 3]>,
    indirect: u64,
    heap: Vec<(u32, Vec<Descriptor>)>,
}

struct Pages(rustc_hash::FxHashMap<u64, Box<[u32; 1024]>>);

impl WalkMemory for Pages {
    fn read_dword(&self, a: u64) -> Option<u32> {
        self.0
            .get(&(a & !0xfff))
            .map(|p| p[((a & 0xfff) >> 2) as usize])
    }
    fn page(&self, page: u64) -> Option<&[u32; 1024]> {
        self.0.get(&page).map(|b| &**b)
    }
    fn read_dwords(&self, address: u64, out: &mut [u32]) -> bool {
        if address & 3 != 0 {
            return out.iter_mut().enumerate().all(|(k, o)| {
                let a = address + 4 * k as u64;
                let (Some(lo), Some(hi)) = (self.read_dword(a & !3), self.read_dword((a & !3) + 4))
                else {
                    return false;
                };
                *o = ((u64::from(lo) | (u64::from(hi) << 32)) >> ((a & 3) * 8)) as u32;
                true
            });
        }
        let mut done = 0;
        while done < out.len() {
            let a = address + 4 * done as u64;
            let Some(p) = self.0.get(&(a & !0xfff)) else {
                return false;
            };
            let w = ((a & 0xfff) >> 2) as usize;
            let n = (1024 - w).min(out.len() - done);
            out[done..done + n].copy_from_slice(&p[w..w + n]);
            done += n;
        }
        true
    }
}

struct Heap<'a>(&'a [(u32, Vec<Descriptor>)], std::cell::Cell<usize>);

impl psvi_walk::ImageHeap for Heap<'_> {
    fn acquire(&self, _r: &psvi_walk::HeapRequest, kinds: &mut Vec<Descriptor>) -> Option<(u64, u32)> {
        let i = self.1.get();
        self.1.set(i + 1);
        let (n, k) = self.0.get(i)?;
        kinds.extend_from_slice(k);
        Some((0x5107_0000_0000, *n))
    }
}

#[derive(Default)]
struct Rows(std::cell::RefCell<(u32, HashMap<(u64, u32, u64), u32>)>);

impl psvi_walk::HeapRows for Rows {
    fn acquire(&self, shader: u64, source: u32, count: u64, _rows: &mut Vec<u32>) -> Option<u32> {
        let mut s = self.0.borrow_mut();
        let next = s.0;
        let f = *s.1.entry((shader, source, count)).or_insert_with(|| {
            if count <= (1 << 24) - u64::from(next) {
                next
            } else {
                u32::MAX
            }
        });
        if f == next {
            s.0 += count as u32;
        }
        (f != u32::MAX).then_some(f)
    }
}

fn perf_cmd(cmd: &str) {
    let (Some(ctl), Some(ack)) = (
        std::env::var_os("PSVI_PERF_CTL"),
        std::env::var_os("PSVI_PERF_ACK"),
    ) else {
        return;
    };
    if let Ok(mut f) = std::fs::OpenOptions::new().write(true).open(&ctl) {
        let _ = writeln!(f, "{cmd}");
    }
    if let Ok(f) = std::fs::File::open(&ack) {
        let mut l = String::new();
        let _ = std::io::BufReader::new(f).read_line(&mut l);
    }
}

fn main() {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let Some(path) = argv.first() else {
        eprintln!("usage: walk_bench FILE [--walker fast|reference] [--repeats R] [--check]");
        std::process::exit(2);
    };
    let mut walker = "fast".to_string();
    let mut repeats = 10usize;
    let mut check = false;
    let mut direct_only = false;
    let mut indirect_only = false;
    let mut limit: Option<usize> = None;
    let mut it = argv[1..].iter();
    while let Some(x) = it.next() {
        match x.as_str() {
            "--walker" => walker = it.next().cloned().unwrap_or_default(),
            "--repeats" => repeats = it.next().and_then(|v| v.parse().ok()).unwrap_or(10),
            "--check" => check = true,
            "--direct-only" => direct_only = true,
            "--indirect-only" => indirect_only = true,
            "--limit" => limit = it.next().and_then(|v| v.parse().ok()),
            o => {
                eprintln!("unknown argument {o}");
                std::process::exit(2);
            }
        }
    }
    let bytes = std::fs::read(path).expect("dump");
    let mut r = Rd(&bytes);
    assert_eq!(r.take(5), b"WLKB1");
    let n = r.u32() as usize;
    let mut plan_bytes: Vec<Option<&[u8]>> = Vec::with_capacity(n);
    for _ in 0..n {
        if r.u8() == 0 {
            plan_bytes.push(None);
            continue;
        }
        let len = r.u32() as usize;
        plan_bytes.push(Some(r.take(len)));
    }
    let nc = r.u32() as usize;
    let mut cases = Vec::with_capacity(nc);
    for _ in 0..nc {
        let entry = r.u32() as usize;
        let nu = r.u32() as usize;
        let user_data = (0..nu).map(|_| r.u32()).collect();
        let base = r.u64();
        let has = r.u8() != 0;
        let w = [r.u32(), r.u32(), r.u32()];
        let indirect = r.u64();
        let nh = r.u32() as usize;
        let heap = (0..nh)
            .map(|_| {
                let n = r.u32();
                let k = r.u32() as usize;
                let kinds = (0..k)
                    .map(|_| {
                        let mut d = Descriptor::default();
                        for x in &mut d.dwords {
                            *x = r.u32();
                        }
                        d.count = r.u32();
                        d
                    })
                    .collect();
                (n, kinds)
            })
            .collect();
        cases.push(Case {
            entry,
            user_data,
            base,
            wg: has.then_some(w),
            indirect,
            heap,
        });
    }
    // Only the programs the selected walks use are lowered (`--limit N`: the first N walks).
    if direct_only || indirect_only {
        let ind: Vec<Option<bool>> = plan_bytes
            .iter()
            .map(|b| {
                b.and_then(|b| psvi_walk::old::decode::decode(b).ok())
                    .map(|d| d.descriptor_sources.iter().any(|s| s.indirect.is_some()))
            })
            .collect();
        cases.retain(|c| match ind[c.entry] {
            Some(i) => (direct_only && !i) || (indirect_only && i),
            None => false,
        });
    }
    if let Some(l) = limit {
        cases.truncate(l);
    }
    let mut used = vec![false; n];
    for c in &cases {
        used[c.entry] = true;
    }
    let progs: Vec<Option<(Program, Fast)>> = plan_bytes
        .iter()
        .zip(&used)
        .map(|(b, &u)| {
            let p = b
                .filter(|_| u)
                .and_then(|b| psvi_walk::old::decode::decode(b).ok())
                .and_then(|d| psvi_walk::old::lower(&d).ok());
            p.map(|p| (p.clone(), Fast::new(p)))
        })
        .collect();
    let np = r.u32() as usize;
    let mut pages = Pages(rustc_hash::FxHashMap::default());
    for _ in 0..np {
        let a = r.u64();
        let mut b = Box::new([0u32; 1024]);
        for x in b.iter_mut() {
            *x = r.u32();
        }
        pages.0.insert(a, b);
    }
    let cases: Vec<&Case> = cases
        .iter()
        .filter(|c| {
            progs[c.entry]
                .as_ref()
                .is_some_and(|(p, _)| {
                    (!direct_only || p.indirect.is_empty()) && (!indirect_only || !p.indirect.is_empty())
                })
        })
        .collect();
    let cfg = Config {
        record_values: false,
        ..Config::from_env()
    };
    let mut cx = WalkContext::new(cfg);
    let walk = |cx: &mut WalkContext, c: &Case, fast: bool| -> u64 {
        let (p, f) = progs[c.entry].as_ref().unwrap();
        let heap = Heap(&c.heap, Default::default());
        let rows = Rows::default();
        let i = Inputs {
            user_data: &c.user_data,
            shader_base: c.base,
            indirect_args_address: c.indirect,
            workgroup_counts: c.wg,
            image_heap: Some(&heap),
            heap_rows: Some(&rows),
        };
        let r = if fast {
            cx.walk_fast(f, &i, &pages, false)
        } else {
            cx.walk(p, &i, &pages, false)
        };
        match r {
            Ok(o) => o.specialization().len() as u64,
            Err(_) => 1 << 40,
        }
    };
    if check {
        let mut a = WalkContext::new(Config {
            record_values: true,
            ..cfg
        });
        let mut b = WalkContext::new(Config {
            record_values: true,
            ..cfg
        });
        let mut diff = 0;
        for c in &cases {
            let (p, f) = progs[c.entry].as_ref().unwrap();
            let heap = Heap(&c.heap, Default::default());
            let heap2 = Heap(&c.heap, Default::default());
            let (rows, rows2) = (Rows::default(), Rows::default());
            let i = |h, r| Inputs {
                user_data: &c.user_data,
                shader_base: c.base,
                indirect_args_address: c.indirect,
                workgroup_counts: c.wg,
                image_heap: Some(h),
                heap_rows: Some(r),
            };
            let x = a.walk_fast(f, &i(&heap, &rows), &pages, false);
            let y = b.walk(p, &i(&heap2, &rows2), &pages, false);
            let same = match (x, y) {
                (Ok(x), Ok(y)) => {
                    x.specialization() == y.specialization()
                        && x.buffers() == y.buffers()
                        && x.images() == y.images()
                        && x.samplers() == y.samplers()
                        && x.flattened_srt() == y.flattened_srt()
                        && x.loads() == y.loads()
                        && x.load_ranges() == y.load_ranges()
                        && x.indirect_tables() == y.indirect_tables()
                        && x.specialization_reads() == y.specialization_reads()
                }
                (Err(x), Err(y)) => x == y,
                _ => false,
            };
            diff += usize::from(!same);
        }
        println!("check: {} walks, {diff} differ (compiled vs reference)", cases.len());
    }
    if std::env::var_os("WB_STATS").is_some() {
        use psvi_walk::program::Op;
        let (mut nb0, mut lazy0, mut both0) = (0, 0, 0);
        let mut hist = [0usize; 6];
        for c in &cases {
            let p = &progs[c.entry].as_ref().unwrap().0;
            let lazy = p
                .nodes
                .iter()
                .filter(|n| matches!(n.op, Op::Select | Op::ULt | Op::ULe | Op::And | Op::Or | Op::Phi { .. }))
                .count();
            nb0 += usize::from(p.blocks.is_empty());
            lazy0 += usize::from(lazy == 0);
            both0 += usize::from(lazy == 0 && p.blocks.is_empty());
            hist[[0, 1, 4, 16, 64, usize::MAX].iter().position(|&b| p.blocks.len() <= b).unwrap()] += 1;
        }
        println!(
            "walks {}: no blocks {nb0}, no lazy nodes {lazy0}, neither {both0}; blocks <=0/1/4/16/64/more: {hist:?}",
            cases.len()
        );
    }
    let fast = walker == "fast";
    for c in &cases {
        walk(&mut cx, c, fast);
    }
    let mut sink = 0u64;
    let mut nodes = 0u64;
    let mut visits = 0u64;
    perf_cmd("enable");
    let t = std::time::Instant::now();
    for _ in 0..repeats {
        for c in &cases {
            sink = sink.wrapping_add(walk(&mut cx, c, fast));
            nodes += u64::from(cx.stats.nodes_evaluated);
            visits += u64::from(cx.stats.block_visits);
        }
    }
    let ns = t.elapsed().as_nanos() as f64 / (repeats * cases.len()).max(1) as f64;
    perf_cmd("disable");
    println!(
        "walker {walker}: {} walks x {repeats}, {ns:.0} ns/walk, {:.1} nodes/walk, {:.1} block visits/walk (sink {sink})",
        cases.len(),
        nodes as f64 / (repeats * cases.len()).max(1) as f64,
        visits as f64 / (repeats * cases.len()).max(1) as f64
    );
}
