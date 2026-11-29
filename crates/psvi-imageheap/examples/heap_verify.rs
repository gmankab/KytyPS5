//! Offline verification of the image heap against the reference, with real data.
//!
//! Drives the resolve stage over a capture exactly as its parity harness does (scan, memory
//! pacing, command-processor writes; `psvi-resolve` `run.rs:442-620`), and for every stage that
//! acquired an image heap walks the same plan again with THIS crate's heap answering:
//! - the walk's answers (slot count, kinds) are compared with the resolve stage's parity model
//!   and with the oracle's record of the reference (image list incl. heap kinds, slot count in
//!   the flattened SRT);
//! - the slot words of every acquired view are checked against the reference's semantics
//!   (`Mirror::check_view`);
//! - the table changes are fed as they happen (pages the capture wrote, CP writes), not per draw.
//!
//! Env: PSVI_CAPTURE, PSVI_ORACLE, PSVI_SHADER_STORE (paths). Args: `--frames N` (default 1),
//! `--census FILE` (writes the per-element texture identities of the last frame).

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::path::PathBuf;
use std::sync::Mutex;
use std::time::Instant;

use psvi_imageheap::mirror::{ELEMENT_MASK, Mirror, TableSource};
use psvi_imageheap::source::SerialSource;
use psvi_ir::Op;
use psvi_resolve::chain::{self, CpWrite};
use psvi_resolve::oracle::{Core, Oracle, STATUS_EXECUTED};
use psvi_resolve::programs::Programs;
use psvi_resolve::resolve::MapReader;
use psvi_resolve::run::{Registry, RunConfig, late_ordinal, memory_waits};
use psvi_resolve::stage::{OpInput, ResolveStage};
use psvi_shader::{WalkInput, WalkScratch, WalkerGuard};

struct Tables<'a, 'c>(&'a psvi_guestmap::GuestMap<'c>);
impl TableSource for Tables<'_, '_> {
    fn mapped(&self, a: u64, n: u64) -> bool {
        n == 0 || (self.0.contains(a) && self.0.contains(a + n - 1))
    }
    fn read(&self, a: u64, out: &mut [u32]) -> bool {
        self.0.read_dwords(a, out)
    }
}

fn apply_cp(map: &psvi_guestmap::GuestMap<'_>, w: &CpWrite) -> Option<(u64, u64)> {
    // `run.rs:415-440`.
    match w {
        CpWrite::Data { address, bytes } => {
            map.write(*address, bytes);
            Some((*address, bytes.len() as u64))
        }
        CpWrite::Fill { dst, value, bytes } => {
            let b: Vec<u8> = (0..*bytes as usize)
                .map(|i| value.to_le_bytes()[i % 4])
                .collect();
            map.write(*dst, &b);
            Some((*dst, u64::from(*bytes)))
        }
        CpWrite::Copy { dst, src, bytes } => {
            if *bytes <= 64 << 20 {
                let mut b = vec![0u8; *bytes as usize];
                if map.read(*src, &mut b) {
                    map.write(*dst, &b);
                    return Some((*dst, u64::from(*bytes)));
                }
            }
            None
        }
    }
}

#[derive(Default, Debug)]
struct Tally {
    heap_stages: u64,
    acquisitions: u64,
    vs_model_equal: u64,
    vs_model_diff: u64,
    oracle_stages: u64,
    oracle_images_equal: u64,
    oracle_slotcount_equal: u64,
    oracle_slotcount_checked: u64,
    views_checked: u64,
    views_ok: u64,
    probes: u64,
    probes_selected: u64,
    walk_failed: u64,
}

fn main() {
    let get = |k: &str| std::env::var_os(k).map(PathBuf::from);
    let (Some(c), Some(o), Some(s)) = (
        get("PSVI_CAPTURE"),
        get("PSVI_ORACLE"),
        get("PSVI_SHADER_STORE"),
    ) else {
        eprintln!("SKIP: PSVI_CAPTURE / PSVI_ORACLE / PSVI_SHADER_STORE unset");
        return;
    };
    if !psvi_shader::available() {
        eprintln!("SKIP: psvi-shader built against the stub (set KYTY_SHADER_LIB_DIR)");
        return;
    }
    let args: Vec<String> = std::env::args().collect();
    let arg = |n: &str| {
        args.iter()
            .position(|a| a == n)
            .and_then(|i| args.get(i + 1))
            .cloned()
    };
    let frames: u32 = arg("--frames").and_then(|v| v.parse().ok()).unwrap_or(1);
    let census = arg("--census").map(PathBuf::from);
    let _ = psvi_shader::init(false, true);
    let cap = psvi_capture::Capture::open(&c).expect("capture");
    let oracle = Oracle::open(&o).expect("oracle");
    let programs = Programs::open(&s).expect("store");
    let cfg = RunConfig::default();

    // ---- scan (run.rs:442-500) ----
    let events = psvi_scan::capture::intake_events(&cap).expect("events");
    struct ScanOp {
        frame: Option<u32>,
        queue: u32,
        call: u32,
        op: Op,
        snapshot: psvi_ir::SnapshotId,
        ud_start: usize,
        ud: psvi_ir::UserDataRef,
    }
    let mut ops: Vec<ScanOp> = Vec::new();
    let mut ud: Vec<u32> = Vec::new();
    let mut segs: Vec<(usize, psvi_ir::SegmentOutput)> = Vec::new();
    let opts = psvi_scan::capture::RunOptions {
        scan: psvi_scan::ScanConfig {
            hash_segments: false,
            self_containment: false,
            ..Default::default()
        },
        max_frames: Some(frames),
        measure: false,
        replay_repeat: 1,
    };
    psvi_scan::capture::run_capture(&cap, &opts, |frame, out| {
        if !out.groups.is_empty() || !out.snapshots.is_empty() {
            let mut keep = out.clone();
            keep.ops.clear();
            keep.user_data.clear();
            keep.payload.clear();
            segs.push((ops.len(), keep));
        }
        let call = events
            .get(out.segment.event_seq as usize)
            .map_or(0, |e| e.origin);
        for op in &out.ops {
            let (snapshot, r) = match op {
                Op::Draw(d) => (d.snapshot, d.user_data),
                Op::Dispatch(d) => (d.snapshot, d.user_data),
                _ => continue,
            };
            let start = ud.len();
            let s = r.start as usize;
            ud.extend_from_slice(out.user_data.get(s..s + r.total() as usize).unwrap_or(&[]));
            ops.push(ScanOp {
                frame,
                queue: out.segment.queue,
                call,
                op: *op,
                snapshot,
                ud_start: start,
                ud: r,
            });
        }
    })
    .expect("scan");
    let chain = chain::scan(&cap, cap.num_calls(), None).expect("chain");
    let mut by_addr = chain.by_address();
    let site_of: Vec<Option<usize>> = ops
        .iter()
        .map(|o| by_addr.get_mut(&o.op.packet()).and_then(|q| q.pop_front()))
        .collect();
    let waits = memory_waits(&cap);
    let no_waits = Vec::new();
    let mut q: HashMap<u64, VecDeque<usize>> = HashMap::new();
    for (i, r) in oracle.ops.iter().enumerate() {
        q.entry(r.packet_addr).or_default().push_back(i);
    }
    let oracle_of: Vec<Option<usize>> = ops
        .iter()
        .map(|op| q.get_mut(&op.op.packet()).and_then(|v| v.pop_front()))
        .collect();

    // ---- resolve stage (parity model) + our heap ----
    let registry = Registry::from_capture(&cap);
    let mut stage = ResolveStage::new(&programs, cfg.host).expect("stage");
    stage.verify = true;
    for m in registry.maps.values() {
        stage.register_shader(*m);
    }
    let first_call = ops.first().map_or(0, |o| o.call);
    let mut map = psvi_guestmap::GuestMap::new(&cap, first_call).expect("map");
    let _ = psvi_shader::install_walker_fault_handler();
    let heap = Mutex::new(Mirror::offline());
    let mut scratch = WalkScratch::new().expect("scratch");
    let rows = psvi_resolve::heap::HeapRows::default();
    let mut t = Tally::default();
    let (mut change_ns, mut change_calls, mut changed_dwords) = (0u64, 0u64, 0u64);
    let mut acquire_ns = 0u64;
    let mut next_cp = 0usize;
    let mut next_seg = 0usize;
    let mut cur_frame = ops.first().and_then(|o| o.frame);
    let mut examples: BTreeMap<&'static str, Vec<String>> = BTreeMap::new();
    let mut note = |k: &'static str, s: String| {
        let e = examples.entry(k).or_default();
        if e.len() < 4 {
            e.push(s);
        }
    };
    let mut frame_requests: HashSet<(u64, u64, u64, u64, u64, u32)> = HashSet::new();
    let mut all_requests: Vec<psvi_shader::ImageHeapRequest> = Vec::new();
    let t_all = Instant::now();
    for (i, op) in ops.iter().enumerate() {
        while next_seg < segs.len() && segs[next_seg].0 <= i {
            stage.add_segment(&segs[next_seg].1);
            next_seg += 1;
        }
        if op.frame != cur_frame {
            let steps = op
                .frame
                .unwrap_or(0)
                .saturating_sub(cur_frame.unwrap_or(0))
                .max(1);
            for _ in 0..steps {
                stage.suspend_point();
                heap.lock().unwrap().suspend_point();
            }
            frame_requests.clear();
            cur_frame = op.frame;
        }
        // Memory as of the op; every written page goes to our heap as a change.
        let site = site_of[i].map(|s| &chain.sites[s]);
        let want = match site {
            Some(s) if cfg.late_memory => {
                let qn = if s.queue == 0 {
                    0
                } else {
                    s.queue.saturating_sub(0x20) + 1
                };
                late_ordinal(
                    &cap,
                    waits.get(&qn).unwrap_or(&no_waits),
                    s.call,
                    s.packets_before + cfg.late_slack,
                )
            }
            Some(s) => s.call,
            None => op.call,
        };
        if want > map.ordinal() {
            let pages = map.advance(want).expect("advance");
            stage.cpu_wrote(&pages);
            let tables = Tables(&map);
            let t0 = Instant::now();
            let mut h = heap.lock().unwrap();
            let mut k = 0;
            while k < pages.len() {
                let mut e = k + 1;
                while e < pages.len() && pages[e] == pages[e - 1] + 4096 {
                    e += 1;
                }
                if let Some(n) = h.apply_written(pages[k]..pages[e - 1] + 4096, &tables) {
                    changed_dwords += n;
                }
                change_calls += 1;
                k = e;
            }
            change_ns += t0.elapsed().as_nanos() as u64;
        }
        if let Some(si) = site_of[i] {
            while next_cp < chain.cp_writes.len() && chain.cp_writes[next_cp].before_site <= si {
                if let Some((a, n)) = apply_cp(&map, &chain.cp_writes[next_cp].write) {
                    stage.cp_wrote(a, n);
                    let t0 = Instant::now();
                    heap.lock().unwrap().apply_written(a..a + n, &Tables(&map));
                    change_ns += t0.elapsed().as_nanos() as u64;
                    change_calls += 1;
                }
                next_cp += 1;
            }
        }
        let reader = MapReader(&map);
        let load = |a| map.guard_load(a);
        let inp = OpInput {
            index: i as u32,
            queue: op.queue,
            op: &op.op,
            snapshot: op.snapshot,
            user_data: &ud[op.ud_start..op.ud_start + op.ud.total() as usize],
            counts: op.ud.counts,
        };
        let out = WalkerGuard::scoped(map.guard_counts(), &load, || {
            stage.resolve_op(&reader, &inp)
        })
        .expect("resolve");
        if out.op.is_none() {
            continue; // zero work: the reference acquires nothing (no BeginDraw either).
        }
        heap.lock().unwrap().begin_draw();
        let orec = oracle_of[i].map(|k| &oracle.ops[k]);
        let executed = orec.is_some_and(|r| r.status == STATUS_EXECUTED && r.flags & 8 != 0);
        let tables = Tables(&map);
        for st in &out.stages {
            let (Some(plan), Some(Ok(theirs))) = (&st.plan, &st.walk) else {
                continue;
            };
            if st.heap.is_empty() {
                continue;
            }
            t.heap_stages += 1;
            let mut src = SerialSource::new(&heap, &tables);
            let input = WalkInput {
                flags: 0,
                user_data: &st.desc.user_data,
                shader_base: st.desc.code_addr,
                memory: Some(&reader),
                workgroup_counts: st.desc.workgroup_counts,
                indirect_args_address: st.desc.indirect_args,
                image_heap: Some(&src),
                heap_rows: Some(&rows),
            };
            let t0 = Instant::now();
            let walked = WalkerGuard::scoped(map.guard_counts(), &load, || {
                scratch
                    .walk(plan, &input)
                    .map(|w| psvi_resolve::resolve::stage_from_output(&w, plan, true))
            });
            acquire_ns += t0.elapsed().as_nanos() as u64;
            let mut acq = Vec::new();
            src.drain(&mut acq);
            let mine = match walked.and_then(|r| r) {
                Ok(m) => m,
                Err(e) => {
                    t.walk_failed += 1;
                    note("walk_failed", format!("op {i}: {e}"));
                    continue;
                }
            };
            t.acquisitions += acq.len() as u64;
            // vs the parity model: same answers (slot count + kinds) in the same order.
            let same = acq.len() == st.heap.len()
                && acq.iter().zip(&st.heap).all(|(a, (n, k))| {
                    a.answer
                        .as_ref()
                        .is_some_and(|x| x.slot_count == *n && x.kinds[..] == k[..])
                });
            if same && mine.images == theirs.images && mine.specialization == theirs.specialization
            {
                t.vs_model_equal += 1;
            } else {
                t.vs_model_diff += 1;
                note(
                    "vs_model",
                    format!(
                        "op {i} slot {}: ours {:?} model {:?}",
                        st.desc.slot,
                        acq.iter()
                            .map(|a| a.answer.as_ref().map(|x| (x.slot_count, x.kinds.len())))
                            .collect::<Vec<_>>(),
                        st.heap
                            .iter()
                            .map(|(n, k)| (*n, k.len()))
                            .collect::<Vec<_>>()
                    ),
                );
            }
            // vs the oracle: the image list (heap kinds included) and the slot count words.
            if let (true, Some(r)) = (executed, orec)
                && let Some(snap) = oracle.snaps.get(&(r.ordinal, u32::from(st.desc.slot)))
                && let Some(core) = Core::decode(&snap.core)
            {
                t.oracle_stages += 1;
                let ours: Vec<[u32; 9]> = mine
                    .images
                    .iter()
                    .map(|(w, n)| {
                        let mut a = [0u32; 9];
                        a[0] = *n;
                        a[1..].copy_from_slice(w);
                        a
                    })
                    .collect();
                if ours == core.images {
                    t.oracle_images_equal += 1;
                } else {
                    note(
                        "oracle_images",
                        format!(
                            "op {i} ord {} slot {}: {} vs {} images",
                            r.ordinal,
                            st.desc.slot,
                            ours.len(),
                            core.images.len()
                        ),
                    );
                }
                if let Ok(sp) = psvi_shader::Specialization::decode(&mine.specialization) {
                    let mut ok = true;
                    let mut any = false;
                    for im in sp.images.iter().filter(|im| im.heap) {
                        let o = im.indirect_mapping_offset as usize;
                        if let (Some(a), Some(b)) = (mine.flat_srt.get(o), core.flat.get(o)) {
                            any = true;
                            ok &= a == b;
                        }
                    }
                    if any {
                        t.oracle_slotcount_checked += 1;
                        t.oracle_slotcount_equal += u64::from(ok);
                    }
                }
            }
            // Slot words vs the reference's semantics.
            let h = heap.lock().unwrap();
            for a in &acq {
                if a.answer.is_none() {
                    continue;
                }
                t.views_checked += 1;
                match h.check_view(&a.request) {
                    Ok(c) => {
                        t.views_ok += 1;
                        t.probes += c.probes;
                        t.probes_selected += c.selected;
                    }
                    Err(e) => note("check_view", format!("op {i}: {e}")),
                }
                let r = &a.request;
                if frame_requests.insert((r.base, r.size, r.step, r.first, r.count, r.root_key)) {
                    all_requests.push(*r);
                }
            }
        }
    }
    let wall = t_all.elapsed();
    let h = heap.lock().unwrap();
    println!("{t:#?}");
    println!(
        "changes: {change_calls} calls, {changed_dwords} table dwords changed, {:.2} ms total ({:.2} us/call)",
        change_ns as f64 / 1e6,
        change_ns as f64 / 1e3 / change_calls.max(1) as f64
    );
    println!("re-walks with our heap: {:.2} ms", acquire_ns as f64 / 1e6);
    println!("mirror counters: {:#?}", h.counters);
    let (probes, distinct, total) = h.probe_census();
    let reach = h.reachable_elements();
    println!(
        "tables {} views {} | probes {probes} distinct table dwords probed {distinct} of {total} | live elements {} reachable {}",
        h.table_count(),
        h.view_count(),
        h.live_elements(),
        reach.len()
    );
    for (k, v) in &examples {
        println!("-- {k}");
        for e in v {
            println!("   {e}");
        }
    }
    println!("wall {:.1} s", wall.as_secs_f64());
    if let Some(path) = census {
        // One line per reachable element: index, kind, dimension, r128, depth view, T# words.
        let mut s = String::new();
        for &e in &reach {
            let el = &h.elements()[e as usize];
            s.push_str(&format!(
                "{} {} {} {} {}",
                e & ELEMENT_MASK,
                el.kind,
                el.key.dimension,
                u8::from(el.key.r128),
                u8::from(el.key.depth_view)
            ));
            for w in el.key.dwords {
                s.push_str(&format!(" {w:08x}"));
            }
            s.push('\n');
        }
        let mut rq = String::new();
        for r in &all_requests {
            rq.push_str(&format!(
                "{:x} {} {} {} {} {:x}\n",
                r.base, r.size, r.step, r.first, r.count, r.root_key
            ));
        }
        std::fs::write(&path, s).expect("census");
        std::fs::write(path.with_extension("requests"), rq).expect("requests");
    }
}
