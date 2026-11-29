//! Benchmark over saved real planner input streams (from `real_dump`).
//!
//! Usage: `plan_bench [stream files...] [--reps N] [--check] [--always] [--batch-split K]
//! [--plans <out file>]`; without file arguments the files come from `PSVI_PLAN_STREAMS`
//! (path list). Each repetition plans every frame of every file in order with a fresh planner
//! (`KnownOrdering::TitleSyncPoints`, the production setting; `--always` for `Always`), so
//! state carries across frames exactly as in the probe. Prints ns per op (best and mean over
//! the repetitions), the plan statistics, and an FNV hash of the encoded plans (plan equality
//! across planner versions); `--plans` writes the encoded plans. `--check` runs the checker
//! (not timed). `--batch-split K` cuts each frame into inputs of about K ops (per-batch
//! planning; cuts only before a GPU op).

use psvi_plan::codec;
use psvi_plan::model::PlanInput;
use psvi_plan::plan::Plan;
use psvi_plan::{Checker, Config, KnownOrdering, Planner, WildcardOrdering};
use std::time::Instant;

fn arg<T: std::str::FromStr>(a: &[String], name: &str) -> Option<T> {
    a.iter()
        .position(|x| x == name)
        .and_then(|i| a.get(i + 1))
        .and_then(|s| s.parse().ok())
}

fn fnv(h: &mut u64, b: &[u8]) {
    for &x in b {
        *h ^= x as u64;
        *h = h.wrapping_mul(0x100_0000_01b3);
    }
}

/// Cut a frame into consecutive inputs of about `k` ops each (sub-inputs reference their own
/// slice of the access and target tables).
fn split(f: &PlanInput, k: usize) -> Vec<PlanInput> {
    let mut v = Vec::new();
    let mut cur = PlanInput::default();
    for (i, op) in f.ops.iter().enumerate() {
        if cur.ops.len() >= k && op.is_gpu_work() {
            v.push(std::mem::take(&mut cur));
        }
        let mut op = *op;
        if let psvi_plan::model::OpKind::Draw { target, depth } = op.kind {
            cur.targets.push(f.targets[target as usize]);
            op.kind = psvi_plan::model::OpKind::Draw {
                target: cur.targets.len() as u32 - 1,
                depth,
            };
        }
        let acc = f.op_accesses(&op).to_vec();
        match f.meta.get(i) {
            Some(m) => cur.push_meta(op.kind, op.flags, op.safe, &acc, *m),
            None => cur.push(op.kind, op.flags, op.safe, &acc),
        }
    }
    if !cur.ops.is_empty() {
        v.push(cur);
    }
    v
}

/// Redo the backend's host-only marking per batch (as the backend does when it plans per
/// released batch): a buffer read is host-only when no GPU write up to the end of its own
/// batch overlaps it (the written set only grows). A later batch may then write a range an
/// earlier batch read host-only: the cross-batch case the planner must order.
fn mark_host_only_per_batch(batches: &mut [PlanInput]) {
    use psvi_plan::model::{Range, access_flags};
    use std::collections::BTreeMap;
    // Disjoint written intervals: start -> end.
    let mut written: BTreeMap<u64, u64> = BTreeMap::new();
    let overlaps = |w: &BTreeMap<u64, u64>, lo: u64, hi: u64| {
        w.range(..hi).next_back().is_some_and(|(_, &e)| e > lo)
    };
    for b in batches.iter_mut() {
        for x in &b.accesses {
            if let Range::Buffer { offset, len } = x.range
                && x.kind.writes()
            {
                let (mut lo, mut hi) = (offset, offset.saturating_add(len));
                let keys: Vec<u64> = written
                    .range(..=hi)
                    .filter(|(_, e)| **e >= lo)
                    .map(|(s, _)| *s)
                    .collect();
                for k in keys {
                    let e = written.remove(&k).unwrap_or(k);
                    lo = lo.min(k);
                    hi = hi.max(e);
                }
                written.insert(lo, hi);
            }
        }
        for x in &mut b.accesses {
            if let Range::Buffer { offset, len } = x.range
                && !x.kind.writes()
            {
                if overlaps(&written, offset, offset.saturating_add(len)) {
                    x.flags &= !access_flags::CPU_ONLY;
                } else {
                    x.flags |= access_flags::CPU_ONLY;
                }
            }
        }
    }
}

/// The access distribution of one input (what the tracking structures must be sized for).
fn print_stats(name: &str, fi: usize, f: &PlanInput) {
    use psvi_plan::model::{Range, access_flags};
    use std::collections::{BTreeMap, BTreeSet};
    let mut bufs: BTreeMap<u32, BTreeSet<(u64, u64)>> = BTreeMap::new();
    let mut imgs: BTreeSet<u32> = BTreeSet::new();
    let (mut nb, mut nbw, mut ncpu, mut ni, mut niw, mut heap, mut mem) = (0, 0, 0, 0, 0, 0, 0);
    let mut heap_ops = 0;
    let mut max_acc = 0;
    for op in &f.ops {
        let acc = f.op_accesses(op);
        max_acc = max_acc.max(acc.len());
        if acc.iter().any(|a| a.range == Range::ImageHeap) {
            heap_ops += 1;
        }
        for x in acc {
            match x.range {
                Range::Buffer { offset, len } => {
                    nb += 1;
                    if x.kind.writes() {
                        nbw += 1;
                    }
                    if x.flags & access_flags::CPU_ONLY != 0 {
                        ncpu += 1;
                    }
                    bufs.entry(x.res).or_default().insert((offset, len));
                }
                Range::Image(_) => {
                    ni += 1;
                    if x.kind.writes() {
                        niw += 1;
                    }
                    imgs.insert(x.res);
                }
                Range::ImageHeap => heap += 1,
                Range::Memory => mem += 1,
            }
        }
    }
    let (mut defs, mut rets, mut max_id) = (0, 0, 0u32);
    for op in &f.ops {
        match op.kind {
            psvi_plan::model::OpKind::Define { res, .. } => {
                defs += 1;
                max_id = max_id.max(res);
            }
            psvi_plan::model::OpKind::Retire { .. } => rets += 1,
            _ => {}
        }
    }
    let ranges: usize = bufs.values().map(|s| s.len()).sum();
    let maxr = bufs.values().map(|s| s.len()).max().unwrap_or(0);
    println!(
        "{name} frame {fi} stats: {} ops (heap-read ops {heap_ops}, max accesses/op {max_acc}); buffer accesses {nb} (writes {nbw}, host-only {ncpu}) over {} buffers, {ranges} distinct ranges (max {maxr} in one buffer); image accesses {ni} (writes {niw}) over {} images; heap accesses {heap}, page-table accesses {mem}; {} targets; defines {defs} retires {rets} max defined id {max_id}",
        f.ops.len(),
        bufs.len(),
        imgs.len(),
        f.targets.len()
    );
}

/// Compare one plan with the next one of a reference plans file (advancing it).
fn compare(name: &str, fi: usize, f: &PlanInput, r: &mut &[u8], enc: &[u8], plan: &Plan) {
    if r.len() < 4 {
        println!("{name} frame {fi}: reference exhausted");
        return;
    }
    let n = u32::from_le_bytes([r[0], r[1], r[2], r[3]]) as usize;
    let body = &r[4..4 + n];
    *r = &r[4 + n..];
    if body == enc {
        return;
    }
    let mut rp = codec::decode_plan(body).expect("decode reference plan");
    // The safe-reason table grows with the contract: compare without trailing zeros.
    let trim = |v: &mut Vec<u32>| {
        while v.last() == Some(&0) {
            v.pop();
        }
    };
    let mut np = plan.clone();
    trim(&mut rp.stats.safe_by_reason);
    trim(&mut np.stats.safe_by_reason);
    if rp == np {
        return;
    }
    EQUAL.with(|e| e.set(false));
    let k = rp
        .nodes
        .iter()
        .zip(&plan.nodes)
        .position(|(a, b)| a != b || rp.images(&a.pre) != plan.images(&b.pre))
        .unwrap_or(rp.nodes.len().min(plan.nodes.len()));
    if rp.passes != plan.passes {
        let j = rp.passes.iter().zip(&plan.passes).position(|(a, b)| a != b);
        println!("  passes differ at {j:?}");
        if let Some(j) = j {
            println!("  ref {:?}\n  new {:?}", rp.passes[j], plan.passes[j]);
        }
    }
    if rp.batches != plan.batches || rp.labels != plan.labels {
        println!("  batches/labels differ");
    }
    if rp.stats != plan.stats {
        println!(
            "  stats differ:\n  ref {:?}\n  new {:?}",
            rp.stats, plan.stats
        );
    }
    println!(
        "{name} frame {fi}: DIFFERS at node {k} (nodes {} vs {})",
        rp.nodes.len(),
        plan.nodes.len()
    );
    for (tag, p) in [("ref", &rp), ("new", plan)] {
        if let Some(nd) = p.nodes.get(k) {
            println!("  {tag}: {nd:?}");
            for b in p.images(&nd.pre) {
                println!("       {b:?}");
            }
        }
    }
    if let Some(nd) = rp.nodes.get(k) {
        for o in nd.ops_start..(nd.ops_end).min(nd.ops_start + 3) {
            let op = &f.ops[o as usize];
            println!("  op {o}: {:?} {:?}", op.kind, f.op_accesses(op));
        }
    }
}

/// `--buf-causes`: for every barrier command whose primary cause (first non-transition part,
/// as `--explain` counts them) is a buffer RAW or WAW, the declared ranges of the access and of
/// the latest earlier write overlapping the hazard range, and whether a title barrier packet
/// lies between the two ops. Classes: same range, one inside the other, partial overlap;
/// "unbounded" when either range is >= 256 MiB (descriptor without a real size).
fn buf_causes(name: &str, fi: usize, f: &PlanInput, plan: &Plan, e: &psvi_plan::explain::Explain) {
    use psvi_plan::explain::HazardKind;
    use psvi_plan::model::{OpKind, Range, access_flags};
    use std::collections::BTreeMap;
    let mut first: BTreeMap<u32, psvi_plan::explain::BarrierPart> = BTreeMap::new();
    for p in &e.parts {
        if !p.full && !p.transition {
            first.entry(p.node).or_insert(*p);
        }
    }
    let mut classes: BTreeMap<String, u32> = BTreeMap::new();
    let mut overlap_hist: BTreeMap<String, u32> = BTreeMap::new();
    for (ni, n) in plan.nodes.iter().enumerate() {
        if n.pre.is_empty() {
            continue;
        }
        // Primary: the first non-transition part unless the node only has transitions.
        let Some(p) = first.get(&(ni as u32)) else {
            continue;
        };
        let h = p.hazard;
        if h.image || !matches!(h.kind, HazardKind::Raw | HazardKind::Waw) {
            continue;
        }
        let want_write = h.kind == HazardKind::Waw;
        let ov = |a: &psvi_plan::model::Access| match a.range {
            Range::Buffer { offset, len } => {
                a.res == h.res
                    && a.flags & access_flags::CPU_ONLY == 0
                    && offset < h.hi
                    && h.lo < offset.saturating_add(len)
            }
            _ => false,
        };
        let mut dst = None;
        for o in n.ops_start..n.ops_end {
            let op = &f.ops[o as usize];
            if let Some(a) = f
                .op_accesses(op)
                .iter()
                .find(|a| ov(a) && a.kind.writes() == want_write || (want_write && ov(a) && a.kind.writes()))
            {
                dst = Some((o, *a));
                break;
            }
        }
        let Some((dop, da)) = dst else {
            *classes.entry("dst not found".into()).or_default() += 1;
            continue;
        };
        let mut src = None;
        let mut title = 0u32;
        for o in (0..n.ops_start).rev() {
            let op = &f.ops[o as usize];
            if let OpKind::Sync(k) = op.kind
                && k.is_title_barrier()
            {
                title += 1;
            }
            if let Some(a) = f.op_accesses(op).iter().find(|a| ov(a) && a.kind.writes()) {
                src = Some((o, *a));
                break;
            }
        }
        let rng = |a: &psvi_plan::model::Access| match a.range {
            Range::Buffer { offset, len } => (offset, offset.saturating_add(len)),
            _ => (0, 0),
        };
        let (dl, dh) = rng(&da);
        let kind = if want_write { "WAW" } else { "RAW" };
        let Some((sop, sa)) = src else {
            *classes.entry(format!("{kind} src in an earlier input")).or_default() += 1;
            continue;
        };
        let (sl, sh) = rng(&sa);
        let big = 1u64 << 28;
        let cls = if dh - dl >= big || sh - sl >= big {
            "unbounded (>= 256 MiB) range"
        } else if (dl, dh) == (sl, sh) {
            "same range"
        } else if sl <= dl && dh <= sh {
            "access inside the write"
        } else if dl <= sl && sh <= dh {
            "write inside the access"
        } else {
            "partial overlap"
        };
        let tb = if title > 0 { "title barrier between" } else { "NO title barrier between" };
        *classes.entry(format!("{kind}: {cls}; {tb}")).or_default() += 1;
        let olen = dh.min(sh) - dl.max(sl);
        let frac = olen as f64 / (dh - dl).max(1) as f64;
        let b = if frac >= 0.999 { "100%" } else if frac >= 0.5 { ">=50%" } else if frac >= 0.1 { "10-50%" } else { "<10%" };
        *overlap_hist.entry(format!("{kind}: overlap {b} of the access")).or_default() += 1;
        let _ = (dop, sop);
    }
    println!("{name} frame {fi}: buffer RAW/WAW barrier commands by range relation:");
    for (k, v) in &classes {
        println!("  {v:6}  {k}");
    }
    for (k, v) in &overlap_hist {
        println!("  {v:6}  {k}");
    }
}

thread_local! {
    static EQUAL: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let mut files: Vec<String> = Vec::new();
    let mut skip = false;
    for x in &a[1..] {
        if skip {
            skip = false;
            continue;
        }
        if matches!(
            x.as_str(),
            "--reps" | "--plans" | "--batch-split" | "--compare" | "--write-random"
        ) {
            skip = true;
            continue;
        }
        if !x.starts_with("--") {
            files.push(x.clone());
        }
    }
    if files.is_empty() {
        if let Some(p) = std::env::var_os("PSVI_PLAN_STREAMS") {
            files = std::env::split_paths(&p)
                .map(|p| p.to_string_lossy().into_owned())
                .collect();
        }
    }
    if let Some(w) = arg::<String>(&a, "--write-random") {
        // Random property-test streams (and synthetic frames) as a stream file, for plan
        // equality checks between planner versions.
        let mut v: Vec<PlanInput> = (0..400u64)
            .map(|seed| {
                psvi_plan::synth::random_stream(
                    seed,
                    psvi_plan::synth::RandomOpts {
                        ops: 60 + (seed % 5) as usize * 30,
                        ..Default::default()
                    },
                )
            })
            .collect();
        let mut prof = psvi_plan::synth::FrameProfile::rf();
        prof.wild_dispatch = 0.05;
        prof.wild_draw = 0.02;
        prof.heap_frac = 0.2;
        v.extend((0..3).map(|f| psvi_plan::synth::synth_frame(&prof, 1, f, f == 0)));
        std::fs::write(&w, codec::encode_stream(&v).expect("encode")).expect("write");
        println!("wrote {} inputs to {w}", v.len());
        return;
    }
    if files.is_empty() {
        eprintln!("skipped: no stream files (arguments or PSVI_PLAN_STREAMS)");
        return;
    }
    let reps: u32 = arg(&a, "--reps").unwrap_or(5);
    let check = a.iter().any(|x| x == "--check");
    let known = if a.iter().any(|x| x == "--always") {
        KnownOrdering::Always
    } else {
        KnownOrdering::TitleSyncPoints
    };
    let batch: Option<usize> = arg(&a, "--batch-split");
    let cfg = Config {
        known,
        ..Config::default()
    };
    let mut streams: Vec<(String, Vec<PlanInput>)> = Vec::new();
    for f in &files {
        let bytes = std::fs::read(f).expect("read stream file");
        let mut frames = codec::decode_stream(&bytes).expect("decode stream");
        if let Some(k) = batch {
            frames = frames.iter().flat_map(|f| split(f, k)).collect();
            if a.iter().any(|x| x == "--batch-host-only") {
                mark_host_only_per_batch(&mut frames);
            }
        }
        if a.iter().any(|x| x == "--no-heap") {
            // Diagnostic: the image-heap reads turned into nothing (a sampled read of no image).
            for f in &mut frames {
                for x in &mut f.accesses {
                    if x.range == psvi_plan::model::Range::ImageHeap {
                        x.flags |= psvi_plan::model::access_flags::CPU_ONLY;
                        x.range = psvi_plan::model::Range::Buffer { offset: 0, len: 1 };
                        x.usage = psvi_plan::model::Usage::Uniform;
                    }
                }
            }
        }
        let name = std::path::Path::new(f)
            .file_stem()
            .map_or(f.clone(), |s| s.to_string_lossy().into_owned());
        streams.push((name, frames));
    }
    if a.iter().any(|x| x == "--stats") {
        for (name, frames) in &streams {
            for (fi, f) in frames.iter().enumerate() {
                print_stats(name, fi, f);
            }
        }
    }
    let mut plan = Plan::default();
    let mut plans_out: Vec<u8> = Vec::new();
    // `--compare <plans file>`: report the first difference against earlier plans.
    let mut reference: Option<&[u8]> = None;
    let ref_bytes = arg::<String>(&a, "--compare").map(|p| std::fs::read(p).expect("read plans"));
    if let Some(b) = &ref_bytes {
        reference = Some(b.as_slice());
    }
    let mut total_hash = 0xcbf2_9ce4_8422_2325u64;
    for (name, frames) in &streams {
        let ops: usize = frames.iter().map(|f| f.ops.len()).sum();
        let mut best = vec![f64::MAX; frames.len()];
        let mut sum = vec![0f64; frames.len()];
        for rep in 0..reps.max(1) {
            let mut planner = Planner::new(cfg);
            // `--explain`: cause tables (diagnostics on; first repetition only).
            let explain = rep == 0 && a.iter().any(|x| x == "--explain");
            planner.set_explain(explain);
            let mut checker = Checker::with_known(WildcardOrdering::TitleSyncPoints, known);
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            let mut tot = [0u32; 6];
            let mut nviol = 0usize;
            for (fi, f) in frames.iter().enumerate() {
                let t0 = Instant::now();
                planner.plan(f, &mut plan).expect("plan");
                let ns = t0.elapsed().as_nanos() as f64;
                best[fi] = best[fi].min(ns);
                sum[fi] += ns;
                if let Some(e) = planner.take_explain()
                    && f.ops.len() > 1000
                {
                    if a.iter().any(|x| x == "--buf-causes") {
                        buf_causes(name, fi, f, &plan, &e);
                    }
                    let fe = psvi_chainprobe::explain::classify(f, &plan, &e);
                    psvi_chainprobe::explain::print(fi as u32, &fe, 12);
                }
                if rep == 0 {
                    let enc = codec::encode_plan(&plan).expect("encode");
                    if let Some(r) = reference.as_mut() {
                        compare(name, fi, f, r, &enc, &plan);
                    }
                    fnv(&mut h, &enc);
                    if a.iter().any(|x| x == "--plans") {
                        plans_out.extend_from_slice(&(enc.len() as u32).to_le_bytes());
                        plans_out.extend_from_slice(&enc);
                    }
                    let chk = if check {
                        match checker.check(f, &plan) {
                            Ok(_) => "SAFE".to_string(),
                            Err(v) => {
                                nviol += v.len();
                                format!("VIOLATIONS {} {:?}", v.len(), &v[..v.len().min(2)])
                            }
                        }
                    } else {
                        "unchecked".into()
                    };
                    let s = &plan.stats;
                    for (t, v) in tot.iter_mut().zip([
                        s.passes,
                        s.groups,
                        s.barrier_cmds,
                        s.image_barriers,
                        s.full_barriers,
                        s.batches,
                    ]) {
                        *t += v;
                    }
                    if batch.is_none() || f.ops.len() > 1000 {
                        println!(
                            "{name} frame {fi}: {} ops ({} draws, {} dispatches): passes {} groups {} barrier cmds {} (global {}, image {}, full {}) batches {}; splits hazard {} change {} cut {} full {} [{chk}]",
                            s.ops,
                            s.draws,
                            s.dispatches,
                            s.passes,
                            s.groups,
                            s.barrier_cmds,
                            s.global_barriers,
                            s.image_barriers,
                            s.full_barriers,
                            s.batches,
                            s.split_hazard,
                            s.split_change,
                            s.split_cut,
                            s.split_full
                        );
                    } else if !chk.starts_with("SAFE") && check {
                        println!("{name} input {fi}: {chk}");
                    }
                    if s.safe_lane > 0 && (batch.is_none() || f.ops.len() > 1000) {
                        let by: Vec<String> = psvi_ir::SafeReason::ALL
                            .iter()
                            .filter_map(|r| {
                                let n = s.safe_by_reason.get(r.index()).copied().unwrap_or(0);
                                (n > 0).then(|| format!("{} {n}", r.name()))
                            })
                            .collect();
                        println!("  safe lane {}: {}", s.safe_lane, by.join(", "));
                    }
                }
            }
            if rep == 0 {
                println!(
                    "{name}: totals over {} inputs: passes {} groups {} barrier cmds {} image barriers {} full {} batches {}{}",
                    frames.len(),
                    tot[0],
                    tot[1],
                    tot[2],
                    tot[3],
                    tot[4],
                    tot[5],
                    if check { format!("; violations {nviol}") } else { String::new() }
                );
                println!("{name}: plan hash {h:016x}");
                fnv(&mut total_hash, &h.to_le_bytes());
            }
        }
        let n = reps.max(1) as f64;
        let tb: f64 = best.iter().sum();
        let tm: f64 = sum.iter().sum::<f64>() / n;
        if batch.is_none() {
            for (fi, f) in frames.iter().enumerate() {
                if f.ops.len() > 100 {
                    println!(
                        "{name} frame {fi}: best {:.0} ns/op, mean {:.0} ns/op ({:.2} ms best)",
                        best[fi] / f.ops.len() as f64,
                        sum[fi] / n / f.ops.len() as f64,
                        best[fi] / 1e6
                    );
                }
            }
        }
        println!(
            "{name}: {} inputs, {ops} ops, {reps} reps: best {:.0} ns/op, mean {:.0} ns/op",
            frames.len(),
            tb / ops as f64,
            tm / ops as f64
        );
    }
    println!("all streams: plan hash {total_hash:016x}");
    if ref_bytes.is_some() {
        println!(
            "compare: {}",
            if EQUAL.with(|e| e.get()) {
                "ALL PLANS EQUAL to the reference plans"
            } else {
                "PLANS DIFFER"
            }
        );
    }
    if let Some(p) = arg::<String>(&a, "--plans") {
        std::fs::write(&p, &plans_out).expect("write plans");
    }
}
