//! Diagnostic: for every executed oracle stage, the code hash resolve computes from the capture's
//! memory at the stage's code address (registered size, `compute_code_hash`) against the hash the
//! reference used. A differing hash makes resolve pick another program than the reference ran.
//! Also reports whether the reference's hash is the hash of any registered shader's code in the
//! capture (code moved) and the first differing dword against the recipes' code of that hash.
//! Paths from PSVI_CAPTURE, PSVI_ORACLE, PSVI_SHADER_STORE.
use psvi_guestmap::GuestMap;
use psvi_resolve::derive::compute_code_hash;
use psvi_resolve::oracle::{Oracle, STATUS_EXECUTED};
use psvi_resolve::resolve::MapReader;
use psvi_resolve::run::Registry;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;

fn main() {
    let env = |k: &str| std::env::var(k).unwrap_or_else(|_| panic!("{k} unset"));
    let cap = psvi_capture::Capture::open(Path::new(&env("PSVI_CAPTURE"))).unwrap();
    let o = Oracle::open(Path::new(&env("PSVI_ORACLE"))).unwrap();
    let reg = Registry::from_capture(&cap);
    let calls = cap.num_calls();
    // CODE_DUMP=<hex address>: the registered code's dwords at capture start.
    if let Ok(a) = std::env::var("CODE_DUMP") {
        let a = u64::from_str_radix(a.trim_start_matches("0x"), 16).unwrap();
        let m = reg.maps.get(&a).expect("not a registered shader");
        let mut page = [0u8; 4096];
        match cap.memory_at(0).read(a & !4095, &mut page) {
            Ok(_) => println!("capture read of page {:#x}: ok, nonzero bytes {}", a & !4095, page.iter().filter(|&&x| x != 0).count()),
            Err(e) => println!("capture read of page {:#x}: error {e}", a & !4095),
        }
        let map = GuestMap::new(&cap, 0).unwrap();
        let mut b = vec![0u8; m.code_size_bytes as usize];
        assert!(MapReader(&map).0.read(a, &mut b));
        let w: Vec<u32> = b.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        println!("code {a:#x} size {:#x}: {w:?}", m.code_size_bytes);
        return;
    }
    // ZERO_SCAN=<other capture dir>: per range kind, pages that read as zero here and as data in
    // the other capture at the same address (22 threads).
    if let Ok(other) = std::env::var("ZERO_SCAN") {
        let cap2 = psvi_capture::Capture::open(Path::new(&other)).unwrap();
        let ranges = cap.ranges();
        let next = std::sync::atomic::AtomicUsize::new(0);
        let totals: std::sync::Mutex<BTreeMap<String, [u64; 4]>> = Default::default();
        let ranges_hit: std::sync::Mutex<Vec<(u64, u64, String, u64)>> = Default::default();
        std::thread::scope(|sc| {
            for _ in 0..22 {
                sc.spawn(|| {
                    let (m1, m2) = (cap.memory_at(0), cap2.memory_at(0));
                    let (mut b1, mut b2) = ([0u8; 4096], [0u8; 4096]);
                    loop {
                        let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        let Some(r) = ranges.get(i) else { break };
                        let key = format!("{:?} prot {:#x}", r.kind, r.protection);
                        let mut t = [0u64; 4]; // pages, zero here, zero here + data there, data here
                        let mut p = r.start;
                        while p < r.end() {
                            t[0] += 1;
                            let z1 = m1.read(p, &mut b1).is_err() || b1.iter().all(|&x| x == 0);
                            if z1 {
                                t[1] += 1;
                                if m2.read(p, &mut b2).is_ok() && b2.iter().any(|&x| x != 0) {
                                    t[2] += 1;
                                }
                            } else {
                                t[3] += 1;
                            }
                            p += 4096;
                        }
                        if t[2] > 0 {
                            ranges_hit.lock().unwrap().push((r.start, r.end(), key.clone(), t[2]));
                        }
                        let mut g = totals.lock().unwrap();
                        let e = g.entry(key).or_default();
                        for k in 0..4 {
                            e[k] += t[k];
                        }
                    }
                });
            }
        });
        for (k, t) in totals.lock().unwrap().iter() {
            println!("{k}: pages {}, zero here {}, of them data in the other {}, data here {}", t[0], t[1], t[2], t[3]);
        }
        let mut hits = ranges_hit.into_inner().unwrap();
        hits.sort();
        println!("ranges with pages zero here and data in the other: {}", hits.len());
        for (s, e, k, n) in hits.iter().take(40) {
            println!("    {s:#x}..{e:#x} {k}: {n} pages");
        }
        return;
    }
    // PAGE_CMP=<other capture dir>: the committed ranges within 64 MiB of PAGE_AT (hex) and, per
    // run of pages, whether they read as zero here and as data in the other capture.
    if let Ok(other) = std::env::var("PAGE_CMP") {
        let at = u64::from_str_radix(env("PAGE_AT").trim_start_matches("0x"), 16).unwrap();
        let cap2 = psvi_capture::Capture::open(Path::new(&other)).unwrap();
        let (m1, m2) = (cap.memory_at(0), cap2.memory_at(0));
        let class = |m: &psvi_capture::GuestMemory, p: u64| {
            let mut b = [0u8; 4096];
            match m.read(p, &mut b) {
                Err(_) => (b'u', b),
                Ok(_) if b.iter().all(|&x| x == 0) => (b'0', b),
                Ok(_) => (b'd', b),
            }
        };
        for r in cap.ranges().iter().filter(|r| r.end() + (64 << 20) > at && r.start < at + (64 << 20)) {
            let r2 = cap2.range_of(r.start).map(|r2| (r2.start, r2.size, r2.protection, r2.offset));
            println!(
                "range {:#x}..{:#x} prot {:#x} type {} kind {:?} offset {:#x}; other: {r2:x?}",
                r.start, r.end(), r.protection, r.memory_type, r.kind, r.offset
            );
            let mut runs: Vec<(u64, u64, String)> = Vec::new();
            let mut p = r.start;
            while p < r.end() {
                let (c1, b1) = class(&m1, p);
                let (c2, b2) = class(&m2, p);
                let k = format!(
                    "{}/{}{}",
                    c1 as char,
                    c2 as char,
                    if c1 == b'd' && c2 == b'd' { if b1 == b2 { " same" } else { " differ" } } else { "" }
                );
                match runs.last_mut() {
                    Some(l) if l.2 == k && l.1 == p => l.1 = p + 4096,
                    _ => runs.push((p, p + 4096, k)),
                }
                p += 4096;
            }
            for (s, e, k) in runs.iter().filter(|r| !r.2.starts_with("d/d same")) {
                println!("    {s:#x}..{e:#x} ({} pages): here/other {k}", (e - s) / 4096);
            }
            let same: u64 = runs.iter().filter(|r| r.2 == "d/d same").map(|r| (r.1 - r.0) / 4096).sum();
            println!("    pages with the same data in both: {same}");
        }
        return;
    }
    // Registered shaders whose code reads as all zeros at capture start (missing from the
    // recording), with their address range.
    {
        let map = GuestMap::new(&cap, 0).unwrap();
        let (mut zero, mut lo, mut hi, mut bytes) = (0usize, u64::MAX, 0u64, 0u64);
        for (a, m) in &reg.maps {
            let mut b = vec![0u8; m.code_size_bytes as usize];
            if MapReader(&map).0.read(*a, &mut b) && b.iter().all(|&x| x == 0) {
                zero += 1;
                lo = lo.min(*a);
                hi = hi.max(*a + u64::from(m.code_size_bytes));
                bytes += u64::from(m.code_size_bytes);
            }
        }
        println!("registered shaders with all-zero code: {zero} ({bytes} bytes, {lo:#x}..{hi:#x})");
    }
    // RESTORE_FROM=<other capture dir>: whether that capture's code at each differing address
    // hashes to what the reference used here (the code can be restored from it).
    if let Ok(other) = std::env::var("RESTORE_FROM") {
        let cap2 = psvi_capture::Capture::open(Path::new(&other)).unwrap();
        let reg2 = Registry::from_capture(&cap2);
        let mut want: BTreeMap<u64, u64> = BTreeMap::new();
        {
            let map = GuestMap::new(&cap, 0).unwrap();
            let mem = MapReader(&map);
            for op in &o.ops {
                if op.status != STATUS_EXECUTED || op.flags & 8 == 0 {
                    continue;
                }
                for s in op.slots.iter().filter(|s| s.present()) {
                    if let Some(m) = reg.maps.get(&s.code_addr)
                        && compute_code_hash(m, &mem) != Some(s.code_hash)
                    {
                        want.insert(s.code_addr, s.code_hash);
                    }
                }
            }
        }
        let map2 = GuestMap::new(&cap2, 0).unwrap();
        let mem2 = MapReader(&map2);
        let (mut ok, mut bad, mut missing) = (0, 0, 0);
        for (a, h) in &want {
            match (reg2.maps.get(a), reg.maps.get(a)) {
                (Some(m2), Some(m)) if m2.code_size_bytes == m.code_size_bytes => {
                    if compute_code_hash(m2, &mem2) == Some(*h) {
                        ok += 1;
                    } else {
                        bad += 1;
                    }
                }
                _ => missing += 1,
            }
        }
        println!("restore from {other}: {} shaders to restore, hash matches {ok}, differs {bad}, not registered alike {missing}", want.len());
        return;
    }
    println!("registered shaders {}, oracle ops {}, calls {calls}", reg.len(), o.ops.len());
    for (label, call) in [("capture start", 0u32), ("capture end", calls.saturating_sub(1))] {
        let map = GuestMap::new(&cap, call).unwrap();
        let mem = MapReader(&map);
        let mut by_addr: HashMap<u64, Option<u64>> = HashMap::new();
        let mut all_hashes: HashMap<u64, u64> = HashMap::new();
        for (addr, m) in &reg.maps {
            let h = compute_code_hash(m, &mem);
            by_addr.insert(*addr, h);
            if let Some(h) = h {
                all_hashes.insert(h, *addr);
            }
        }
        let (mut same, mut differ, mut unmapped, mut unreadable) = (0usize, 0usize, 0usize, 0usize);
        let mut moved = 0usize;
        let mut differ_codes: BTreeMap<(u64, u64, u64), usize> = BTreeMap::new();
        let mut seen_ops: HashSet<u64> = HashSet::new();
        let mut differ_ops = 0usize;
        for op in &o.ops {
            if op.status != STATUS_EXECUTED || op.flags & 8 == 0 {
                continue;
            }
            for s in op.slots.iter().filter(|s| s.present()) {
                match by_addr.get(&s.code_addr) {
                    None => unmapped += 1,
                    Some(None) => unreadable += 1,
                    Some(Some(h)) if *h == s.code_hash => same += 1,
                    Some(Some(h)) => {
                        differ += 1;
                        if seen_ops.insert(op.ordinal) {
                            differ_ops += 1;
                        }
                        if all_hashes.contains_key(&s.code_hash) {
                            moved += 1;
                        }
                        *differ_codes.entry((s.code_addr, *h, s.code_hash)).or_default() += 1;
                    }
                }
            }
        }
        println!(
            "{label} (call {call}): stages same {same}, differ {differ} (in {differ_ops} ops; reference hash found at another address {moved}), not registered {unmapped}, unreadable {unreadable}; distinct differing shaders {}",
            differ_codes.len()
        );
        for ((addr, ours, theirs), n) in differ_codes.iter().take(25) {
            let m = reg.maps.get(addr).unwrap();
            println!(
                "    code {addr:#x} size {:#x}: ours {ours:016x} reference {theirs:016x} ({n} stages)",
                m.code_size_bytes
            );
        }
    }
}
