//! Drives one oracle frame: parity pass (walk every executed op's stages in order, with guest
//! memory advanced to the op's call), then optional timing passes over the same frame with
//! memory resident, and the memory census.

use crate::chain::{self, OpRegs};
use crate::heap::{HeapRows, ImageHeap};
use crate::oracle::{Oracle, STATUS_EXECUTED};
use crate::programs::Programs;
use crate::resolve::{MapReader, StageRequest, resolve_stage};
use crate::verify::{Diff, compare};
use crate::{Error, Result};
use psvi_capture::Capture;
use psvi_guestmap::GuestMap;
use psvi_shader::{Descriptor, Plan, WalkInput, WalkScratch, WalkerGuard};
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::sync::Arc;
use std::time::{Duration, Instant};

#[derive(Clone, Debug)]
pub struct RunConfig {
    pub frame: u32,
    /// Stop after this many ops (0 = all).
    pub max_ops: usize,
    pub timing_threads: Vec<usize>,
    pub timing_repeats: usize,
    pub census: bool,
    /// Ops whose oracle record differs between two oracle runs (unstable in the old renderer).
    pub unstable: HashSet<u64>,
    pub examples_per_class: usize,
    /// Guest memory for an op: `false` = as of the call that released its segment; `true` = as
    /// late as the capture's pacing allows (every memory record whose GPU-progress wait the op
    /// does not block).
    pub late_memory: bool,
    /// Packets added to an op's count before the late-memory lookup (calibration of this
    /// walker's packet count against the capture's).
    pub late_slack: u64,
    /// Debug: for these op ordinals, walk at every memory-record ordinal from the release call
    /// to the end and print where the result equals the oracle's.
    pub probe_ops: Vec<u64>,
    /// Apply the command processor's memory writes (WRITE_DATA, DMA/COPY_DATA, RELEASE_MEM data)
    /// to the guest map in stream order.
    pub cp_writes: bool,
}

/// The latest call whose memory the GPU may already see at an op: the call before the first
/// memory record (after `call`) whose wait needs more than `packets` executed packets on queue 0.
pub fn late_ordinal(cap: &Capture, waits: &[(u32, u64)], call: u32, packets: u64) -> u32 {
    let i = waits.partition_point(|&(c, _)| c <= call);
    for &(c, n) in &waits[i..] {
        if n > packets {
            return c.saturating_sub(1).max(call);
        }
    }
    cap.num_calls().saturating_sub(1)
}

/// (call, queue-0 packets completed) of every memory record.
pub fn memory_waits(cap: &Capture) -> Vec<(u32, u64)> {
    let mut v = Vec::new();
    for i in 0..cap.num_calls() {
        if cap.call_kind(i) != Some(psvi_capture::CallKind::Memory) {
            continue;
        }
        if let Ok(rec) = cap.call(i)
            && let Some(w) = rec.waits().find(|w| w.queue == 0 && w.kind == psvi_capture::WaitKind::Packets)
        {
            v.push((i, w.completed));
        }
    }
    v
}

/// One stage walk prepared for re-running (timing, census).
#[derive(Clone)]
pub struct Job {
    pub op: u64,
    pub plan: Arc<Plan>,
    pub user_data: Vec<u32>,
    pub shader_base: u64,
    pub workgroup_counts: Option<[u32; 3]>,
    pub indirect_args_address: u64,
    pub kinds: Vec<Descriptor>,
    pub heap: bool,
}

#[derive(Default)]
pub struct Report {
    pub ops_in_frame: usize,
    pub ops_skipped_status: usize,
    pub ops_without_stages: usize,
    pub ops_unmatched: usize,
    pub ops_compared: usize,
    pub ops_exact: usize,
    pub stages_compared: usize,
    pub stages_exact: usize,
    pub stages_no_snapshot: usize,
    pub stages_no_program: usize,
    pub stages_from_recipe: usize,
    pub stages_walk_failed: usize,
    pub stages_heap: usize,
    pub stages_heap_exact: usize,
    /// class -> (count, count in unstable ops, examples)
    pub classes: BTreeMap<&'static str, (usize, usize, Vec<String>)>,
    pub user_data_reg_mismatch: usize,
    pub user_data_reg_examples: Vec<String>,
    pub jobs: Vec<Job>,
    pub parity_time: Duration,
    pub map_populated_bytes: u64,
    pub chain_problems: Vec<String>,
    pub census_lines: Vec<String>,
}

fn regs_for(stage_type: u32, r: &OpRegs) -> &[u32] {
    match stage_type {
        2 => &r.ps,
        3 => &r.cs,
        6 => &r.hs,
        _ => &r.gs,
    }
}

/// Runs the parity pass of `cfg.frame`.
pub fn run_frame(cap: &Capture, oracle: &Oracle, programs: &Programs, cfg: &RunConfig) -> Result<(Report, Option<CensusInput>)> {
    let mut rep = Report::default();
    let started = Instant::now();
    let frame_ops: Vec<usize> = oracle.ops.iter().enumerate().filter(|(_, o)| o.frame == cfg.frame).map(|(i, _)| i).collect();
    rep.ops_in_frame = frame_ops.len();
    let scan = chain::scan(cap, cap.num_calls(), None).map_err(|e| Error::Capture(e.to_string()))?;
    rep.chain_problems = scan.problems.clone();
    // Match every oracle op (all frames, in order) to its site.
    let mut by_addr = scan.by_address();
    let mut site_of: Vec<Option<usize>> = vec![None; oracle.ops.len()];
    for (i, o) in oracle.ops.iter().enumerate() {
        site_of[i] = by_addr.get_mut(&o.packet_addr).and_then(|q| q.pop_front());
    }
    if std::env::var_os("PSVI_RESOLVE_DEBUG").is_some() {
        let mut prev: Option<(usize, u64)> = None;
        let mut inv = 0;
        for (i, o) in oracle.ops.iter().enumerate() {
            if o.queue != 0 {
                continue;
            }
            if let Some(si) = site_of[i] {
                if let Some((p, pk)) = prev
                    && si < p
                {
                    inv += 1;
                    if inv < 6 {
                        eprintln!("order: oracle op {} site {} (k {}) after site {} (k {})", o.ordinal, si, scan.sites[si].packets_before, p, pk);
                    }
                }
                prev = Some((si, scan.sites[si].packets_before));
            }
        }
        eprintln!("order inversions (queue 0): {inv}");
    }
    let first_call = frame_ops.iter().filter_map(|&i| site_of[i]).map(|s| scan.sites[s].call).min().unwrap_or(0);
    let last_call = frame_ops.iter().filter_map(|&i| site_of[i]).map(|s| scan.sites[s].call).max().unwrap_or(0);
    // Heap rows are allocated in first-acquisition order from the start of the run, so frames
    // after the first see different `first` bits than a run started at that frame.
    let rows = HeapRows::default();
    let waits = memory_waits(cap);
    let _ = &waits;
    if !cfg.probe_ops.is_empty() {
        let _ = psvi_shader::install_walker_fault_handler();
        for (i, o) in oracle.ops.iter().enumerate() {
            if cfg.probe_ops.contains(&o.ordinal)
                && let Some(si) = site_of[i]
            {
                probe(cap, oracle, programs, o, &scan.sites[si], &waits, &rows)?;
            }
        }
        return Ok((rep, None));
    }
    let mut map = GuestMap::new(cap, first_call)?;
    let _ = psvi_shader::install_walker_fault_handler();
    let mut scratch = WalkScratch::new()?;
    let mut done = 0usize;
    let mut next_cp = 0usize;
    for &oi in &frame_ops {
        let op = &oracle.ops[oi];
        if op.status != STATUS_EXECUTED {
            rep.ops_skipped_status += 1;
            continue;
        }
        if op.flags & 8 == 0 {
            rep.ops_without_stages += 1;
            continue;
        }
        let Some(si) = site_of[oi] else {
            rep.ops_unmatched += 1;
            continue;
        };
        if cfg.max_ops != 0 && done >= cfg.max_ops {
            break;
        }
        done += 1;
        let site = &scan.sites[si];
        if std::env::var_os("PSVI_RESOLVE_DEBUG").is_some() && op.ordinal % 500 == 0 {
            let i = waits.partition_point(|&(c, _)| c <= site.call);
            eprintln!("dbg op {} call {} q{} packets_before {} next waits {:?}", op.ordinal, site.call, site.queue, site.packets_before, &waits[i..(i + 3).min(waits.len())]);
        }
        let want = if cfg.late_memory && site.queue == 0 { late_ordinal(cap, &waits, site.call, site.packets_before + cfg.late_slack) } else { site.call };
        if want > map.ordinal() {
            map.advance(want)?;
        }
        if cfg.cp_writes {
            while next_cp < scan.cp_writes.len() && scan.cp_writes[next_cp].before_site <= si {
                apply_cp(&map, &scan.cp_writes[next_cp].write);
                next_cp += 1;
            }
        }
        let g = WalkerGuard::install(map.guard_counts(), Box::new(|a| map.guard_load(a)))?;
        let unstable = cfg.unstable.contains(&op.ordinal);
        let mut op_exact = true;
        let mut any_stage = false;
        for (slot_i, slot) in op.slots.iter().enumerate() {
            if !slot.present() {
                continue;
            }
            any_stage = true;
            let Some(snap) = oracle.snaps.get(&(op.ordinal, slot_i as u32)) else {
                rep.stages_no_snapshot += 1;
                op_exact = false;
                continue;
            };
            let Some(prog) = programs.get(slot.program_key_hash) else {
                rep.stages_no_program += 1;
                op_exact = false;
                continue;
            };
            if prog.from_recipe {
                rep.stages_from_recipe += 1;
            }
            // User data from the raw register state vs the oracle's snapshot user data.
            let regs = regs_for(slot.stage_type, &site.regs);
            let n = snap.user_data.len().min(regs.len());
            if regs[..n] != snap.user_data[..n] {
                rep.user_data_reg_mismatch += 1;
                if rep.user_data_reg_examples.len() < 4 {
                    let k = (0..n).find(|&k| regs[k] != snap.user_data[k]).unwrap_or(0);
                    rep.user_data_reg_examples.push(format!(
                        "op {} slot {} stage {}: user[{k}] regs {:08x} oracle {:08x}",
                        op.ordinal, slot_i, slot.stage_type, regs[k], snap.user_data[k]
                    ));
                }
            }
            let _ = prog.plan.info()?;
            let wg = if op.is_dispatch() {
                if op.opcode == 0x15 {
                    let mut c = [op.params[0], op.params[1], op.params[2]];
                    if op.params[3] & (1 << 5) != 0 {
                        for (k, v) in c.iter_mut().enumerate() {
                            let size = site.regs.num_thread[k].max(1);
                            *v = v.div_ceil(size);
                        }
                    }
                    Some(c)
                } else {
                    Some([0, 0, 0])
                }
            } else {
                None
            };
            let ind = if op.is_dispatch() && op.opcode == 0x16 && op.indirect_args_addr != u64::MAX { op.indirect_args_addr } else { 0 };
            let req = StageRequest { user_data: &snap.user_data, shader_base: slot.code_addr, workgroup_counts: wg, indirect_args_address: ind };
            let push = programs.push_start(slot.module_id);
            rep.stages_compared += 1;
            // Pass 1 without heap kinds; if the stage acquired an image heap, the oracle's images
            // past our own become the kinds (see heap.rs) and the stage is walked again.
            let hs0 = ImageHeap::new(&[]);
            let r0 = resolve_stage(&mut scratch, &prog.plan, &prog.key, push, &map, Some(&hs0), Some(&rows), &req, None);
            let heap = !hs0.requests.lock().unwrap().is_empty();
            let mut kinds: Vec<Descriptor> = Vec::new();
            let result = match r0 {
                Ok(r) if heap => {
                    let m0 = crate::oracle::Core::decode(&r.core).map_or(0, |c| c.images.len());
                    kinds = crate::oracle::Core::decode(&snap.core)
                        .map(|c| {
                            c.images
                                .iter()
                                .skip(m0)
                                .map(|w| {
                                    let mut dw = [0u32; 8];
                                    dw.copy_from_slice(&w[1..9]);
                                    Descriptor { dwords: dw, dword_count: w[0] }
                                })
                                .collect()
                        })
                        .unwrap_or_default();
                    let hs = ImageHeap::new(&kinds);
                    resolve_stage(&mut scratch, &prog.plan, &prog.key, push, &map, Some(&hs), Some(&rows), &req, None)
                }
                other => other,
            };
            let diffs: Vec<Diff> = match result {
                Ok(r) => compare(&r, snap, slot.module_id),
                Err(e) => {
                    rep.stages_walk_failed += 1;
                    vec![Diff { class: "walk_failed", detail: e.to_string() }]
                }
            };
            if heap {
                rep.stages_heap += 1;
            }
            if diffs.is_empty() {
                rep.stages_exact += 1;
                if heap {
                    rep.stages_heap_exact += 1;
                }
            } else {
                op_exact = false;
                let mut seen = HashSet::new();
                for df in diffs {
                    if !seen.insert(df.class) {
                        continue;
                    }
                    let e = rep.classes.entry(df.class).or_default();
                    e.0 += 1;
                    if unstable {
                        e.1 += 1;
                    }
                    if e.2.len() < cfg.examples_per_class {
                        e.2.push(format!(
                            "op {} q{} opc {:#x} slot {} (stage {} key {:#x} call {} lo {}): {}",
                            op.ordinal, op.queue, op.opcode, slot_i, slot.stage_type, slot.program_key_hash, map.ordinal(), site.call, df.detail
                        ));
                    }
                }
            }
            rep.jobs.push(Job {
                op: op.ordinal,
                plan: prog.plan.clone(),
                user_data: snap.user_data.clone(),
                shader_base: slot.code_addr,
                workgroup_counts: wg,
                indirect_args_address: ind,
                kinds,
                heap,
            });
        }
        drop(g);
        if any_stage {
            rep.ops_compared += 1;
            if op_exact {
                rep.ops_exact += 1;
            }
        }
    }
    rep.parity_time = started.elapsed();
    rep.map_populated_bytes = map.populated_bytes();
    let census = cfg.census.then(|| CensusInput { first_call, last_call, ..Default::default() });
    // Timing and census need the map: run them here while it lives.
    let mut census_out = None;
    if let Some(mut ci) = census {
        // Chain reads of the frame's calls.
        let sc = chain::scan(cap, last_call + 1, Some(first_call..last_call + 1)).map_err(|e| Error::Capture(e.to_string()))?;
        ci.chain_pages = sc.read_pages;
        map.invalidate_all();
        {
            let g = WalkerGuard::install(map.guard_counts(), Box::new(|a| map.guard_load(a)))?;
            let mut s = WalkScratch::new()?;
            for j in &rep.jobs {
                let _ = walk_job(&mut s, j, &map, &rows);
            }
            drop(g);
        }
        ci.walk_pages = map.populated_pages().into_iter().collect();
        census_out = Some(ci);
    }
    if !cfg.timing_threads.is_empty() {
        timing(&rep.jobs, &map, &rows, cfg)?;
    }
    Ok((rep, census_out))
}

/// Census input gathered by [`run_frame`].
#[derive(Debug, Default)]
pub struct CensusInput {
    pub first_call: u32,
    pub last_call: u32,
    pub chain_pages: BTreeSet<u64>,
    pub walk_pages: BTreeSet<u64>,
}

fn walk_job(s: &mut WalkScratch, j: &Job, map: &GuestMap<'_>, rows: &HeapRows) -> bool {
    walk_job_mode(s, j, map, rows, false)
}

/// `direct`: memory is resident and unguarded: table reads dereference guest addresses directly.
fn walk_job_mode(s: &mut WalkScratch, j: &Job, map: &GuestMap<'_>, rows: &HeapRows, direct: bool) -> bool {
    let reader = MapReader(map);
    let hs = ImageHeap::new(&j.kinds);
    let input = WalkInput {
        flags: if direct { psvi_shader::WALK_DIRECT_TABLE_READS } else { 0 },
        user_data: &j.user_data,
        shader_base: j.shader_base,
        memory: if direct { None } else { Some(&reader) },
        workgroup_counts: j.workgroup_counts,
        indirect_args_address: j.indirect_args_address,
        image_heap: Some(&hs),
        heap_rows: Some(rows),
    };
    s.walk(&j.plan, &input).is_ok()
}

/// Per-class timing summary.
#[derive(Clone, Copy, Debug, Default)]
pub struct ClassTime {
    pub walks: u64,
    pub ns: u64,
}

fn timing(jobs: &[Job], map: &GuestMap<'_>, rows: &HeapRows, cfg: &RunConfig) -> Result<()> {
    let ops: HashSet<u64> = jobs.iter().map(|j| j.op).collect();
    let g = WalkerGuard::install(map.guard_counts(), Box::new(|a| map.guard_load(a)))?;
    // Warm pass: populates every page the walks read (page-in cost separated out).
    let warm = Instant::now();
    let mut s = WalkScratch::new()?;
    for j in jobs {
        walk_job(&mut s, j, map, rows);
    }
    let warm = warm.elapsed();
    println!("TIMING ({} stage walks over {} ops; memory resident after a warm pass of {:.1} ms)", jobs.len(), ops.len(), warm.as_secs_f64() * 1e3);
    let mut g = Some(g);
    for direct in [false, true] {
        if direct {
            // Every page the walks read is populated now: drop the guard, read tables directly.
            drop(g.take());
            println!("  -- resident, unguarded, direct table reads --");
        } else {
            println!("  -- through the walker guard and the read callback --");
        }
        // Single thread, per-walk timing by class.
        let mut best: Vec<u64> = vec![u64::MAX; jobs.len()];
        let mut fails = 0;
        for _ in 0..cfg.timing_repeats.max(1) {
            for (k, j) in jobs.iter().enumerate() {
                let t = Instant::now();
                if !walk_job_mode(&mut s, j, map, rows, direct) {
                    fails += 1;
                }
                best[k] = best[k].min(t.elapsed().as_nanos() as u64);
            }
        }
        let mut cls = [ClassTime::default(); 2];
        for (k, j) in jobs.iter().enumerate() {
            let c = &mut cls[usize::from(j.heap)];
            c.walks += 1;
            c.ns += best[k];
        }
        let total_ns: u64 = cls.iter().map(|c| c.ns).sum();
        println!(
            "  1 thread (best of {}): {:.2} us/op, {:.2} us/stage walk; failed walks {}",
            cfg.timing_repeats.max(1),
            total_ns as f64 / 1e3 / ops.len() as f64,
            total_ns as f64 / 1e3 / jobs.len() as f64,
            fails / cfg.timing_repeats.max(1)
        );
        for (i, name) in ["non-heap", "heap"].iter().enumerate() {
            let c = cls[i];
            if c.walks > 0 {
                println!(
                    "    {name:>8}: {:>6} walks, {:>7.2} us/walk, {:>5.1}% of walks, {:>5.1}% of walk time",
                    c.walks,
                    c.ns as f64 / 1e3 / c.walks as f64,
                    100.0 * c.walks as f64 / jobs.len() as f64,
                    100.0 * c.ns as f64 / total_ns.max(1) as f64
                );
            }
        }
        let mut sorted = best.clone();
        sorted.sort_unstable();
        let pct = |p: f64| sorted[((sorted.len() as f64 - 1.0) * p) as usize] as f64 / 1e3;
        println!("    per-walk us: p50 {:.2} p90 {:.2} p99 {:.2} max {:.2}", pct(0.5), pct(0.9), pct(0.99), pct(1.0));
        // Single-thread wall over the frame, then N threads over the same frame.
        for &n in &cfg.timing_threads {
            let mut best_wall = Duration::MAX;
            for _ in 0..cfg.timing_repeats.max(1) {
                let t = Instant::now();
                std::thread::scope(|sc| {
                    for w in 0..n {
                        sc.spawn(move || {
                            let mut s = WalkScratch::new().expect("scratch");
                            for j in jobs.iter().skip(w).step_by(n) {
                                walk_job_mode(&mut s, j, map, rows, direct);
                            }
                        });
                    }
                });
                best_wall = best_wall.min(t.elapsed());
            }
            println!(
                "  {n} thread(s): frame wall {:.2} ms -> {:.2} us/op effective ({:.2} us/op per thread)",
                best_wall.as_secs_f64() * 1e3,
                best_wall.as_secs_f64() * 1e6 / ops.len() as f64,
                best_wall.as_secs_f64() * 1e6 * n as f64 / ops.len() as f64
            );
        }
    }
    drop(g);
    Ok(())
}

fn probe(
    cap: &Capture,
    oracle: &Oracle,
    programs: &Programs,
    op: &crate::oracle::OpRecord,
    site: &chain::OpSite,
    waits: &[(u32, u64)],
    rows: &HeapRows,
) -> Result<()> {
    let mut m = GuestMap::new(cap, site.call)?;
    let mut s = WalkScratch::new()?;
    let mut line = String::new();
    let mut ords: Vec<u32> = vec![site.call];
    ords.extend(waits.iter().filter(|w| w.0 > site.call).map(|w| w.0));
    ords.push(cap.num_calls() - 1);
    let mut last: Option<bool> = None;
    for &o in &ords {
        if o > m.ordinal() {
            m.advance(o)?;
        }
        let g = WalkerGuard::install(m.guard_counts(), Box::new(|a| m.guard_load(a)))?;
        let mut all = true;
        for (slot_i, slot) in op.slots.iter().enumerate() {
            if !slot.present() {
                continue;
            }
            let (Some(snap), Some(prog)) = (oracle.snaps.get(&(op.ordinal, slot_i as u32)), programs.get(slot.program_key_hash)) else { continue };
            let req = StageRequest { user_data: &snap.user_data, shader_base: slot.code_addr, workgroup_counts: None, indirect_args_address: 0 };
            let wg = if op.is_dispatch() { Some([op.params[0], op.params[1], op.params[2]]) } else { None };
            let req = StageRequest { workgroup_counts: wg, ..req };
            let hs = ImageHeap::new(&[]);
            let ok = resolve_stage(&mut s, &prog.plan, &prog.key, programs.push_start(slot.module_id), &m, Some(&hs), Some(rows), &req, None)
                .map(|r| r.core == snap.core)
                .unwrap_or(false);
            all &= ok;
        }
        drop(g);
        if last != Some(all) {
            let n = waits.iter().find(|w| w.0 == o).map_or(0, |w| w.1);
            line.push_str(&format!(" [{o} N={n}: {}]", if all { "MATCH" } else { "differ" }));
            last = Some(all);
        }
    }
    eprintln!("probe op {} call {} k {}:{line}", op.ordinal, site.call, site.packets_before);
    Ok(())
}

fn apply_cp(map: &GuestMap<'_>, w: &chain::CpWrite) {
    match w {
        chain::CpWrite::Data { address, bytes } => {
            map.write(*address, bytes);
        }
        chain::CpWrite::Fill { dst, value, bytes } => {
            let b: Vec<u8> = (0..*bytes as usize).map(|i| value.to_le_bytes()[i % 4]).collect();
            map.write(*dst, &b);
        }
        chain::CpWrite::Copy { dst, src, bytes } => {
            if *bytes <= 64 << 20 {
                let mut b = vec![0u8; *bytes as usize];
                if map.read(*src, &mut b) {
                    map.write(*dst, &b);
                }
            }
        }
    }
}
