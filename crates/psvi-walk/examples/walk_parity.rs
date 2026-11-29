//! Parity and cost of the Rust walker against the C walker on a reference capture.
//!
//! `walk_parity [--frames N] [--time-frame F] [--threads 1,2,3,6] [--repeats R] [--examples K]
//!  [--perf-walker c|rust]`
//!
//! Drives psvi-resolve's stage like its harness (scan, replay pacing of guest memory,
//! command-processor writes) and, for every stage of every op of the first N frames (default 2),
//! walks the stage's plan with the C walker (psvi-shader, same inputs as the stage) and with the
//! program front end A built from the plan's bytes, and compares every output: failure, buffers,
//! images, samplers, flattened SRT, specialization bytes (which select the module id), uniform
//! fill, indirect tables, specialization reads and the load list (address, value, order).
//! Then times both walkers over frame F's stages on 1..n threads (memory resident). With
//! `--perf-walker`, perf counters (PSVI_PERF_CTL / PSVI_PERF_ACK fifos, `perf stat --control`)
//! are enabled only around that walker's single-thread timing loop.
//! Env: PSVI_CAPTURE, PSVI_SHADER_STORE (KYTY_SHADER_LIB_DIR at build time).

use psvi_capture::Capture;
use psvi_guestmap::GuestMap;
use psvi_ir::Op;
use psvi_resolve::chain::{self, CpWrite};
use psvi_resolve::derive::{self, HostConfig};
use psvi_resolve::heap::{HeapAnswer, HeapRows};
use psvi_resolve::programs::Programs;
use psvi_resolve::resolve::MapReader;
use psvi_resolve::run::{Registry, ScanOp, late_ordinal, memory_waits};
use psvi_resolve::stage::{OpInput, ResolveStage};
use psvi_shader::{Plan, WalkInput, WalkScratch, WalkerGuard};
use psvi_walk::old::{self, Coverage};
use psvi_walk::fast::Fast;
use psvi_walk::partition::{self, Partition};
use psvi_walk::{Config, Inputs, Program, WalkContext, WalkError, WalkMemory};
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::hash::BuildHasherDefault;
use std::io::{BufRead, Write};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

struct MapMem<'a, 'c>(&'a GuestMap<'c>);

impl WalkMemory for MapMem<'_, '_> {
    fn read_dword(&self, address: u64) -> Option<u32> {
        let mut b = [0u8; 4];
        self.0.read(address, &mut b).then(|| u32::from_le_bytes(b))
    }
    fn read_dwords(&self, address: u64, out: &mut [u32]) -> bool {
        self.0.read_dwords(address, out)
    }
}

/// Replays recorded image-heap answers in order (Rust walker side).
struct RAnswers<'a> {
    answers: &'a [HeapAnswer],
    next: std::cell::Cell<usize>,
}

impl psvi_walk::ImageHeap for RAnswers<'_> {
    fn acquire(
        &self,
        _r: &psvi_walk::HeapRequest,
        kinds: &mut Vec<psvi_walk::Descriptor>,
    ) -> Option<(u64, u32)> {
        let i = self.next.get();
        self.next.set(i + 1);
        let (n, k) = self.answers.get(i)?;
        kinds.extend(k.iter().map(|d| psvi_walk::Descriptor {
            dwords: d.dwords,
            count: d.dword_count,
        }));
        Some((psvi_resolve::heap::FAKE_SLOTS, *n))
    }
}

/// Heap-row bits allocated per walk in first-acquisition order (as `HeapRows`).
#[derive(Default)]
struct RRows(std::cell::RefCell<psvi_resolve::heap::RowState>);

impl psvi_walk::HeapRows for RRows {
    fn acquire(&self, shader: u64, source: u32, count: u64, _rows: &mut Vec<u32>) -> Option<u32> {
        let f = self.0.borrow_mut().acquire(shader, source, count);
        (f != u32::MAX).then_some(f)
    }
}

/// Resident pages (built from the pages the walks touched); table reads of the rules go to the
/// map (as the C walker's do).
struct PageMem<'a, 'c>(
    HashMap<u64, Box<[u32; 1024]>, BuildHasherDefault<PageHash>>,
    &'a GuestMap<'c>,
);

/// Page addresses are already well spread: a multiply is enough.
#[derive(Default)]
struct PageHash(u64);

impl std::hash::Hasher for PageHash {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, b: &[u8]) {
        for &x in b {
            self.0 = (self.0 << 8 | u64::from(x)).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        }
    }
    fn write_u64(&mut self, v: u64) {
        self.0 = (v >> 12).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }
}

impl WalkMemory for PageMem<'_, '_> {
    fn read_dword(&self, address: u64) -> Option<u32> {
        self.0
            .get(&(address & !0xfff))
            .map(|p| p[((address & 0xfff) >> 2) as usize])
    }
    fn read_dwords(&self, address: u64, out: &mut [u32]) -> bool {
        self.1.read_dwords(address, out)
    }
    fn page(&self, page: u64) -> Option<&[u32; 1024]> {
        self.0.get(&page).map(|b| &**b)
    }
}

/// Replays recorded image-heap answers in order.
struct Answers<'a> {
    answers: &'a [HeapAnswer],
    next: std::sync::atomic::AtomicUsize,
}

impl psvi_shader::ImageHeapSource for Answers<'_> {
    fn acquire(
        &self,
        _r: &psvi_shader::ImageHeapRequest,
    ) -> Option<psvi_shader::ImageHeapView<'_>> {
        let i = self.next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let (n, k) = self.answers.get(i)?;
        Some(psvi_shader::ImageHeapView {
            slots: psvi_resolve::heap::FAKE_SLOTS,
            slot_count: *n,
            kinds: k,
        })
    }
}

fn apply_cp(map: &GuestMap<'_>, w: &CpWrite) -> Option<(u64, u64)> {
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

fn kind_name(stage: u32) -> &'static str {
    match stage {
        derive::stage::MESH => "mesh",
        derive::stage::VERTEX => "vertex",
        derive::stage::PIXEL => "pixel",
        _ => "compute",
    }
}

/// One program from a plan: lowered, or the reason it is not.
struct Entry {
    /// Keeps the plan alive: entries are found by plan address, which must not be reused.
    _plan: Arc<Plan>,
    prog: Result<Arc<Program>, Coverage>,
    fast: Option<Arc<Fast>>,
    part: Partition,
    hash: u64,
}

/// A stage to re-walk in the timing passes.
#[derive(Clone)]
struct Case {
    entry: usize,
    plan: Arc<Plan>,
    user_data: Vec<u32>,
    base: u64,
    wg: Option<[u32; 3]>,
    indirect: u64,
    heap: Vec<HeapAnswer>,
}

/// The C walker's output in comparable form.
#[derive(Default, Debug, PartialEq)]
struct Out {
    buffers: Vec<([u32; 8], u32)>,
    images: Vec<([u32; 8], u32)>,
    samplers: Vec<([u32; 8], u32)>,
    flat: Vec<u32>,
    spec: Vec<u8>,
    fill: [u32; 8],
    loads: Vec<(u64, u32)>,
    spec_reads: Vec<(u64, u64)>,
    tables: Vec<(u32, u32, Vec<([u32; 8], u32)>, Vec<u32>)>,
}

fn c_walk(
    s: &mut WalkScratch,
    c: &Case,
    reader: &MapReader<'_, '_>,
    flags: u32,
) -> Result<Out, String> {
    let heap = Answers {
        answers: &c.heap,
        next: Default::default(),
    };
    let rows = HeapRows::default();
    let input = WalkInput {
        flags,
        user_data: &c.user_data,
        shader_base: c.base,
        memory: Some(reader),
        workgroup_counts: c.wg,
        indirect_args_address: c.indirect,
        image_heap: Some(&heap),
        heap_rows: Some(&rows),
    };
    let o = s.walk(&c.plan, &input).map_err(|e| e.to_string())?;
    let d = |v: &[psvi_shader::Descriptor]| v.iter().map(|d| (d.dwords, d.dword_count)).collect();
    let uf = o.uniform_fill();
    Ok(Out {
        buffers: d(o.buffers()),
        images: d(o.images()),
        samplers: d(o.samplers()),
        flat: o.flattened_srt().to_vec(),
        spec: o.specialization().to_vec(),
        fill: [
            uf.kind,
            uf.resource,
            uf.group_stride[0],
            uf.group_stride[1],
            uf.group_stride[2],
            uf.words,
            uf.value,
            uf.bounded_elements,
        ],
        loads: o
            .walker_loads()
            .chunks_exact(2)
            .map(|c| (c[0], c[1] as u32))
            .collect(),
        spec_reads: o
            .specialization_reads()
            .chunks_exact(2)
            .map(|c| (c[0], c[1]))
            .collect(),
        tables: o
            .indirect_tables()
            .iter()
            .map(|t| {
                (
                    t.root_resource,
                    t.header_word,
                    t.entries.iter().map(|d| (d.dwords, d.dword_count)).collect(),
                    t.class_index.to_vec(),
                )
            })
            .collect(),
    })
}

/// One Rust walk of a case (recorded heap answers, per-walk heap-row allocation).
fn walk_case<'c>(
    ctx: &'c mut WalkContext,
    p: &Program,
    c: &Case,
    mem: &dyn WalkMemory,
    want_pages: bool,
) -> Result<psvi_walk::WalkOutput<'c>, WalkError> {
    let heap = RAnswers {
        answers: &c.heap,
        next: Default::default(),
    };
    let rows = RRows::default();
    ctx.walk(
        p,
        &Inputs {
            user_data: &c.user_data,
            shader_base: c.base,
            indirect_args_address: c.indirect,
            workgroup_counts: c.wg,
            image_heap: Some(&heap),
            heap_rows: Some(&rows),
        },
        mem,
        want_pages,
    )
}

fn walk_case_fast<'c>(
    ctx: &'c mut WalkContext,
    f: &Fast,
    c: &Case,
    mem: &dyn WalkMemory,
    want_pages: bool,
) -> Result<psvi_walk::WalkOutput<'c>, WalkError> {
    let heap = RAnswers {
        answers: &c.heap,
        next: Default::default(),
    };
    let rows = RRows::default();
    ctx.walk_fast(
        f,
        &Inputs {
            user_data: &c.user_data,
            shader_base: c.base,
            indirect_args_address: c.indirect,
            workgroup_counts: c.wg,
            image_heap: Some(&heap),
            heap_rows: Some(&rows),
        },
        mem,
        want_pages,
    )
}

fn rust_walk(
    ctx: &mut WalkContext,
    p: &Program,
    c: &Case,
    mem: &dyn WalkMemory,
) -> Result<Out, WalkError> {
    let o = walk_case(ctx, p, c, mem, false)?;
    Ok(out_of(&o))
}

fn rust_walk_fast(
    ctx: &mut WalkContext,
    f: &Fast,
    c: &Case,
    mem: &dyn WalkMemory,
) -> Result<Out, WalkError> {
    let o = walk_case_fast(ctx, f, c, mem, false)?;
    Ok(out_of(&o))
}

fn out_of(o: &psvi_walk::WalkOutput<'_>) -> Out {
    let d =
        |v: &[psvi_walk::materialize::Descriptor]| v.iter().map(|d| (d.dwords, d.count)).collect();
    let uf = o.uniform_fill();
    Out {
        buffers: d(o.buffers()),
        images: d(o.images()),
        samplers: d(o.samplers()),
        flat: o.flattened_srt().to_vec(),
        spec: o.specialization().to_vec(),
        fill: [
            uf.kind,
            uf.resource,
            uf.group_stride[0],
            uf.group_stride[1],
            uf.group_stride[2],
            uf.words,
            uf.value,
            uf.bounded_elements,
        ],
        loads: o.loads().to_vec(),
        spec_reads: o.specialization_reads().to_vec(),
        tables: o
            .indirect_tables()
            .iter()
            .map(|t| {
                (
                    t.root_resource,
                    t.header_word,
                    t.entries.iter().map(|d| (d.dwords, d.count)).collect(),
                    t.class_index.clone(),
                )
            })
            .collect(),
    }
}

fn first_diff(a: &Out, b: &Out) -> Option<&'static str> {
    if a.loads != b.loads {
        let sa: HashSet<_> = a.loads.iter().collect();
        let sb: HashSet<_> = b.loads.iter().collect();
        return Some(if sa == sb { "load order" } else { "load set" });
    }
    if a.flat != b.flat {
        return Some("flat srt");
    }
    if a.buffers != b.buffers {
        return Some("buffers");
    }
    if a.images != b.images {
        return Some("images");
    }
    if a.samplers != b.samplers {
        return Some("samplers");
    }
    if a.spec != b.spec {
        return Some("specialization");
    }
    if a.fill != b.fill {
        return Some("uniform fill");
    }
    if a.spec_reads != b.spec_reads {
        return Some("specialization reads");
    }
    if a.tables != b.tables {
        return Some("indirect tables");
    }
    None
}

#[derive(Default)]
struct Tally {
    fast_diff: u64,
    stages: u64,
    covered: u64,
    exact: u64,
    both_failed: u64,
    mismatch: BTreeMap<String, u64>,
    refused: BTreeMap<&'static str, u64>,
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
    let mut frames = 2u32;
    let mut time_frame = 1u32;
    let mut threads = vec![1usize, 2, 3, 6];
    let mut repeats = 3usize;
    let mut examples = 3usize;
    let mut perf_walker: Option<String> = None;
    let mut no_values = false;
    // Timing over programs without indirect roots only (the set the first version covered).
    let mut direct_only = false;
    // Writes the timing cases (plans, inputs, touched pages) for `walk_bench`.
    let mut dump: Option<String> = None;
    let mut it = argv.iter();
    while let Some(x) = it.next() {
        let mut v = || it.next().cloned().unwrap_or_default();
        match x.as_str() {
            "--frames" => frames = v().parse().unwrap_or(2),
            "--time-frame" => time_frame = v().parse().unwrap_or(1),
            "--threads" => threads = v().split(',').filter_map(|t| t.parse().ok()).collect(),
            "--repeats" => repeats = v().parse().unwrap_or(3),
            "--examples" => examples = v().parse().unwrap_or(3),
            "--perf-walker" => perf_walker = Some(v()),
            "--ranges-only" => no_values = true,
            "--direct-only" => direct_only = true,
            "--dump" => dump = Some(v()),
            o => {
                eprintln!("unknown argument {o}");
                std::process::exit(2);
            }
        }
    }
    if !psvi_shader::available() {
        eprintln!("SKIP: psvi-shader built against the stub (set KYTY_SHADER_LIB_DIR)");
        return;
    }
    let get = |k: &str| std::env::var_os(k).map(PathBuf::from);
    let (Some(cp), Some(sp)) = (get("PSVI_CAPTURE"), get("PSVI_SHADER_STORE")) else {
        eprintln!("SKIP: PSVI_CAPTURE / PSVI_SHADER_STORE unset");
        return;
    };
    let _ = psvi_shader::init(false, true);
    let cap = Capture::open(&cp).expect("capture");
    let programs = Programs::open(&sp).expect("store");
    let set = cp
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    let cfg = Config::from_env();

    // ---- scan (as psvi_resolve::run) ----
    let events = psvi_scan::capture::intake_events(&cap).expect("intake");
    let mut ops: Vec<ScanOp> = Vec::new();
    let mut ud: Vec<u32> = Vec::new();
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
    let mut segs: Vec<(usize, psvi_ir::SegmentOutput)> = Vec::new();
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
        .map(|o| {
            by_addr
                .get_mut(&o.packet())
                .and_then(|q: &mut VecDeque<usize>| q.pop_front())
        })
        .collect();
    let waits = memory_waits(&cap);
    let no_waits = Vec::new();

    // ---- resolve + parity ----
    let registry = Registry::from_capture(&cap);
    let host = HostConfig {
        cpu_reads_thread_dimension_args: true,
        ..programs.capture_host()
    };
    let mut stage = ResolveStage::new(&programs, host).expect("stage");
    stage.verify = true;
    for m in registry.maps.values() {
        stage.register_shader(*m);
    }
    let first_call = ops.first().map_or(0, |o| o.call);
    let mut map = GuestMap::new(&cap, first_call).expect("map");
    let _ = psvi_shader::install_walker_fault_handler();
    let mut scratch = WalkScratch::new().expect("scratch");
    let mut ctx = WalkContext::new(cfg);
    let mut entries: Vec<Entry> = Vec::new();
    let mut by_plan: HashMap<usize, usize> = HashMap::new();
    let mut tally: BTreeMap<(u32, &'static str), Tally> = BTreeMap::new();
    let mut shown: HashMap<String, usize> = HashMap::new();
    let mut cases: Vec<Case> = Vec::new();
    // Per-walk statistics of covered stages: nodes evaluated, loads, material-only shares.
    let (mut sum_nodes, mut sum_mat_nodes, mut sum_loads, mut sum_mat_loads, mut sum_walks) =
        (0u64, 0u64, 0u64, 0u64, 0u64);
    let mut sum_ranges = 0u64;
    let (mut sum_eval, mut sum_restarts) = (0u64, 0u64);
    let mut per_prog: HashMap<usize, (u64, u64)> = HashMap::new();
    let mut max_depth = 0u32;
    // Material key recurrence: keys of frame f-1 vs frame f.
    let mut mat_keys: Vec<HashSet<u64>> = vec![HashSet::new(); frames as usize];
    let mut mat_keyed = vec![0u64; frames as usize];
    // Content keys: program + the image and sampler descriptor words (what the material rules see).
    let mut content_keys: Vec<HashSet<u64>> = vec![HashSet::new(); frames as usize];
    let mut next_cp = 0usize;
    let mut next_seg = 0usize;
    let mut cur_frame = ops.first().and_then(|o| o.frame);
    let t0 = Instant::now();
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
            }
            cur_frame = op.frame;
        }
        let frame = op.frame.unwrap_or(0);
        let want = match site_of[i].map(|s| &chain.sites[s]) {
            Some(s) => {
                let q = if s.queue == 0 {
                    0
                } else {
                    s.queue.saturating_sub(0x20) + 1
                };
                late_ordinal(
                    &cap,
                    waits.get(&q).unwrap_or(&no_waits),
                    s.call,
                    s.packets_before,
                )
            }
            None => op.call,
        };
        if want > map.ordinal() {
            let pages = map.advance(want).expect("advance");
            stage.cpu_wrote(&pages);
        }
        if let Some(si) = site_of[i] {
            while next_cp < chain.cp_writes.len() && chain.cp_writes[next_cp].before_site <= si {
                if let Some((ad, n)) = apply_cp(&map, &chain.cp_writes[next_cp].write) {
                    stage.cp_wrote(ad, n);
                }
                next_cp += 1;
            }
        }
        let reader = MapReader(&map);
        let load = |x| map.guard_load(x);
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
        .expect("guard");
        if out.op.is_none() || out.derive_error.is_some() {
            continue;
        }
        for st in &out.stages {
            let Some(plan) = &st.plan else { continue };
            let sd = &st.desc;
            let kind = kind_name(sd.stage);
            let t = tally.entry((frame, kind)).or_default();
            t.stages += 1;
            let key = Arc::as_ptr(plan) as usize;
            let ei = *by_plan.entry(key).or_insert_with(|| {
                let prog = match plan.serialize() {
                    Ok(b) => match old::decode::decode(b.bytes()) {
                        Ok(d) => old::lower(&d).map(Arc::new),
                        Err(e) => {
                            eprintln!("decode {:016x}: {e}", sd.code_hash);
                            Err(Coverage::Malformed)
                        }
                    },
                    Err(_) => Err(Coverage::Malformed),
                };
                let part = prog
                    .as_ref()
                    .map(|p| partition::partition(p))
                    .unwrap_or_default();
                let fast = prog.as_ref().ok().map(|p| Arc::new(Fast::new((**p).clone())));
                entries.push(Entry {
                    _plan: plan.clone(),
                    fast,
                    prog,
                    part,
                    hash: sd.code_hash,
                });
                entries.len() - 1
            });
            let case = Case {
                entry: ei,
                plan: plan.clone(),
                user_data: sd.user_data.clone(),
                base: sd.code_addr,
                wg: sd.workgroup_counts,
                indirect: sd.indirect_args,
                heap: st.heap.clone(),
            };
            let e = &entries[ei];
            let prog = match &e.prog {
                Ok(p) => p.clone(),
                Err(c) => {
                    *t.refused.entry(c.name()).or_default() += 1;
                    continue;
                }
            };
            t.covered += 1;
            let c_out = WalkerGuard::scoped(map.guard_counts(), &load, || {
                c_walk(&mut scratch, &case, &reader, 0)
            })
            .expect("guard");
            let mem = MapMem(&map);
            let r_out = rust_walk(&mut ctx, &prog, &case, &mem);
            if let Some(f) = &e.fast {
                let f_out = rust_walk_fast(&mut ctx, f, &case, &mem);
                let same = match (&r_out, &f_out) {
                    (Ok(a), Ok(b)) => first_diff(a, b).is_none(),
                    (Err(a), Err(b)) => a == b,
                    _ => false,
                };
                if !same {
                    t.fast_diff += 1;
                    if t.fast_diff <= 3 {
                        eprintln!("FASTDIFF {set} f{frame} op {i} {kind} {:016x}", e.hash);
                    }
                }
            }
            let verdict = match (&c_out, &r_out) {
                (Err(_), Err(WalkError::Failed(_))) => {
                    t.both_failed += 1;
                    t.exact += 1;
                    None
                }
                (Ok(a), Ok(b)) => first_diff(a, b).map(str::to_string),
                (Ok(_), Err(e)) => Some(format!("rust: {e}")),
                (Err(e), Ok(_)) => Some(format!(
                    "c failed only: {}",
                    e.chars().take(60).collect::<String>()
                )),
                (Err(_), Err(e)) => Some(format!("rust: {e}")),
            };
            match verdict {
                None => {
                    if c_out.is_ok() {
                        t.exact += 1;
                    }
                }
                Some(v) => {
                    let n = shown.entry(v.clone()).or_default();
                    if *n < examples {
                        *n += 1;
                        eprintln!("MISMATCH {set} f{frame} op {i} {kind} {:016x}: {v}", e.hash);
                        if let (Ok(a), Ok(b)) = (&c_out, &r_out) {
                            let k = a
                                .spec_reads
                                .iter()
                                .zip(&b.spec_reads)
                                .position(|(x, y)| x != y);
                            eprintln!(
                                "  spec reads c {} r {} first diff {:?}: {:x?} / {:x?}",
                                a.spec_reads.len(),
                                b.spec_reads.len(),
                                k,
                                k.and_then(|k| a.spec_reads.get(k)),
                                k.and_then(|k| b.spec_reads.get(k))
                            );
                            let k = a.loads.iter().zip(&b.loads).position(|(x, y)| x != y);
                            eprintln!(
                                "  loads first diff {:?}: c {:x?} r {:x?}",
                                k,
                                k.map(|k| &a.loads[k.saturating_sub(1)..(k + 3).min(a.loads.len())]),
                                k.map(|k| &b.loads[k.saturating_sub(1)..(k + 3).min(b.loads.len())])
                            );
                            let fa: Vec<_> = a.loads.iter().take(12).collect();
                            let fb: Vec<_> = b.loads.iter().take(12).collect();
                            eprintln!(
                                "  c loads {} {:x?}\n  r loads {} {:x?}",
                                a.loads.len(),
                                fa,
                                b.loads.len(),
                                fb
                            );
                        }
                    }
                    *t.mismatch.entry(v).or_default() += 1;
                }
            }
            if r_out.is_ok() {
                let st = ctx.stats;
                max_depth = max_depth.max(st.max_depth);
                sum_eval += u64::from(st.nodes_evaluated);
                sum_restarts += u64::from(st.restarts);
                let pp = per_prog.entry(ei).or_default();
                pp.0 += 1;
                pp.1 += u64::from(st.nodes_evaluated);
                // The walk's states and load nodes are still in the context (the next walk
                // overwrites them).
                let o = walk_case(&mut ctx, &prog, &case, &mem, false).ok();
                if let Some(o) = o {
                    let states = o.node_states();
                    let evaluated = states.iter().filter(|&&s| s != 0).count() as u64;
                    let mat = states
                        .iter()
                        .enumerate()
                        .filter(|&(k, &s)| s != 0 && e.part.material_only(k))
                        .count() as u64;
                    let mat_loads: Vec<(u64, u32)> = o
                        .loads()
                        .iter()
                        .zip(o.load_nodes())
                        .filter(|(_, n)| e.part.material_only(**n as usize))
                        .map(|(l, _)| *l)
                        .collect();
                    if (frame as usize) < content_keys.len()
                        && !(o.images().is_empty() && o.samplers().is_empty())
                    {
                        let mut h = std::hash::DefaultHasher::new();
                        use std::hash::{Hash, Hasher};
                        ei.hash(&mut h);
                        o.images().hash(&mut h);
                        o.samplers().hash(&mut h);
                        content_keys[frame as usize].insert(h.finish());
                    }
                    sum_nodes += evaluated;
                    sum_mat_nodes += mat;
                    sum_loads += o.loads().len() as u64;
                    sum_mat_loads += mat_loads.len() as u64;
                    sum_ranges += o.load_ranges().len() as u64;
                    sum_walks += 1;
                    if !e.part.class.contains(&partition::MATERIAL) {
                        // no material part
                    } else if (frame as usize) < mat_keys.len() {
                        // Key: program, material user data, material load (address, value).
                        let mut h = std::hash::DefaultHasher::new();
                        use std::hash::{Hash, Hasher};
                        ei.hash(&mut h);
                        for &u in &e.part.material_user_data {
                            case.user_data.get(u as usize).hash(&mut h);
                        }
                        mat_loads.hash(&mut h);
                        mat_keys[frame as usize].insert(h.finish());
                        mat_keyed[frame as usize] += 1;
                    }
                }
            }
            if frame == time_frame {
                cases.push(case);
            }
        }
        if i % 4000 == 0 {
            eprintln!("op {i}/{} {:.0} s", ops.len(), t0.elapsed().as_secs_f64());
        }
    }

    // ---- report ----
    println!(
        "== {set}: {} programs lowered of {}",
        entries.iter().filter(|e| e.prog.is_ok()).count(),
        entries.len()
    );
    println!("frame kind      stages  covered  exact  (both failed)  mismatches  refused");
    for ((f, k), t) in &tally {
        println!(
            "f{f} {k:8} {:8} {:8} {:6} {:6}  {:?}  {:?}  fast!=reference {}",
            t.stages, t.covered, t.exact, t.both_failed, t.mismatch, t.refused, t.fast_diff
        );
    }
    let (s, c, x): (u64, u64, u64) = tally.values().fold((0, 0, 0), |a, t| {
        (a.0 + t.stages, a.1 + t.covered, a.2 + t.exact)
    });
    println!(
        "total: {s} stages, covered {c} ({:.1}%), exact {x} ({:.2}% of covered)",
        100.0 * c as f64 / s.max(1) as f64,
        100.0 * x as f64 / c.max(1) as f64
    );
    let w = sum_walks.max(1) as f64;
    println!(
        "per covered walk: {:.0} nodes evaluated ({:.0} material-only = {:.1}%), {:.1} loads ({:.1} material-only), {:.1} coalesced load ranges; max depth {max_depth}",
        sum_nodes as f64 / w,
        sum_mat_nodes as f64 / w,
        100.0 * sum_mat_nodes as f64 / sum_nodes.max(1) as f64,
        sum_loads as f64 / w,
        sum_mat_loads as f64 / w,
        sum_ranges as f64 / w
    );
    println!(
        "node evaluations per walk incl. restarts: {:.0}, restarts per walk {:.2}",
        sum_eval as f64 / w,
        sum_restarts as f64 / w
    );
    {
        let mut acc = [0f64; 7];
        let mut nw = 0f64;
        for (e, (n, _)) in &per_prog {
            let p = entries[*e].prog.as_ref().unwrap();
            let n = *n as f64;
            nw += n;
            for (a, v) in acc.iter_mut().zip([
                p.nodes.len(),
                p.operands.len(),
                p.sources.len(),
                p.flat_len as usize,
                p.blocks.len(),
                p.images.len() + p.buffers.len() + p.samplers.len(),
                p.load_nodes(),
            ]) {
                *a += n * v as f64;
            }
        }
        let a: Vec<String> = acc
            .iter()
            .map(|v| format!("{:.0}", v / nw.max(1.0)))
            .collect();
        println!(
            "program size per walk (nodes, operands, sources, flat words, blocks, resources, load nodes): {}",
            a.join(" / ")
        );
    }
    let mut top: Vec<_> = per_prog.iter().collect();
    top.sort_by_key(|(_, v)| std::cmp::Reverse(v.1));
    for (e, (n, ev)) in top.iter().take(8) {
        let p = entries[**e].prog.as_ref().unwrap();
        println!(
            "  program {:016x}: {n} walks, {:.0} evaluations/walk, {} nodes, {} blocks, {} flat, {} loads in program",
            entries[**e].hash,
            *ev as f64 / *n as f64,
            p.nodes.len(),
            p.blocks.len(),
            p.flat.len(),
            p.load_nodes()
        );
    }
    for f in 1..frames as usize {
        let hits = content_keys[f]
            .iter()
            .filter(|k| content_keys[f - 1].contains(k))
            .count();
        println!(
            "material content (program + T#/S# words) f{f}: {} distinct, {} recur from f{} ({:.1}%)",
            content_keys[f].len(),
            hits,
            f - 1,
            100.0 * hits as f64 / content_keys[f].len().max(1) as f64
        );
        let hits = mat_keys[f]
            .iter()
            .filter(|k| mat_keys[f - 1].contains(k))
            .count();
        println!(
            "material keys f{f}: {} walks, {} distinct, {} distinct recur from f{} ({:.1}%)",
            mat_keyed[f],
            mat_keys[f].len(),
            hits,
            f - 1,
            100.0 * hits as f64 / mat_keys[f].len().max(1) as f64
        );
    }

    // ---- timing over frame F (memory resident, as of the end of the run) ----
    let cases: Vec<Case> = cases
        .into_iter()
        .filter(|c| {
            entries[c.entry]
                .prog
                .as_ref()
                .is_ok_and(|p| !direct_only || p.indirect.is_empty())
        })
        .collect();
    if cases.is_empty() {
        return;
    }
    let reader = MapReader(&map);
    let load = |x| map.guard_load(x);
    let mut pages = PageMem(Default::default(), &map);
    WalkerGuard::scoped(map.guard_counts(), &load, || {
        for c in &cases {
            let _ = c_walk(&mut scratch, c, &reader, psvi_shader::WALK_SKIP_LOADS);
            let p = entries[c.entry].prog.as_ref().unwrap();
            if let Ok(o) = walk_case(&mut ctx, p, c, &MapMem(&map), true) {
                for &pg in o.pages() {
                    pages.0.entry(pg).or_insert_with(|| {
                        let mut b = Box::new([0u32; 1024]);
                        let _ = map.read_dwords(pg, &mut b[..]);
                        b
                    });
                }
            }
        }
    })
    .expect("guard");
    if let Some(path) = &dump {
        // Pages the rules' table reads touch, too.
        let rec = RecMem(MapMem(&map), Default::default());
        for c in &cases {
            let p = entries[c.entry].prog.as_ref().unwrap();
            let _ = walk_case(&mut ctx, p, c, &rec, false);
        }
        for (a, n) in rec.1.borrow().iter() {
            let mut pg = a & !0xfff;
            while pg < a + 4 * *n as u64 {
                pages.0.entry(pg).or_insert_with(|| {
                    let mut b = Box::new([0u32; 1024]);
                    let _ = map.read_dwords(pg, &mut b[..]);
                    b
                });
                pg += 0x1000;
            }
        }
        write_dump(path, &entries, &cases, &pages);
        eprintln!("dumped {} cases, {} pages to {path}", cases.len(), pages.0.len());
    }
    let progs: Vec<Option<Arc<Program>>> = entries
        .iter()
        .map(|e| e.prog.as_ref().ok().cloned())
        .collect();
    let fasts: Vec<Option<Arc<Fast>>> = entries.iter().map(|e| e.fast.clone()).collect();
    let counted = std::sync::atomic::AtomicU64::new(0);
    let run = |walker: &str, nthreads: usize, reps: usize| -> f64 {
        let chunk = cases.len().div_ceil(nthreads);
        let t = Instant::now();
        std::thread::scope(|s| {
            for part in cases.chunks(chunk) {
                let progs = &progs;
                let fasts = &fasts;
                let pages = &pages;
                let reader = MapReader(&map);
                let counted = &counted;
                s.spawn(move || {
                    let mut sc = WalkScratch::new().expect("scratch");
                    let mut cx = WalkContext::new(Config {
                        record_values: !no_values,
                        ..cfg
                    });
                    for _ in 0..reps {
                        for c in part {
                            if walker == "c" {
                                let _ = c_walk_fast(
                                    &mut sc,
                                    c,
                                    &reader,
                                    if no_values {
                                        psvi_shader::WALK_SKIP_LOADS
                                    } else {
                                        0
                                    },
                                );
                            } else if walker == "fast" {
                                let f = fasts[c.entry].as_ref().unwrap();
                                let r = walk_case_fast(&mut cx, f, c, pages, false);
                                let ok = r.is_ok();
                                let n = cx.stats.nodes_evaluated;
                                counted.fetch_add(
                                    u64::from(n) | (u64::from(!ok) << 40),
                                    std::sync::atomic::Ordering::Relaxed,
                                );
                            } else {
                                let p = progs[c.entry].as_ref().unwrap();
                                let r = walk_case(&mut cx, p, c, pages, false);
                                let ok = r.is_ok();
                                let n = cx.stats.nodes_evaluated;
                                counted.fetch_add(
                                    u64::from(n) | (u64::from(!ok) << 40),
                                    std::sync::atomic::Ordering::Relaxed,
                                );
                            }
                        }
                    }
                });
            }
        });
        t.elapsed().as_nanos() as f64 / (reps * cases.len()) as f64
    };
    if let Some(wk) = &perf_walker {
        perf_cmd("enable");
        let ns = run(wk, 1, repeats);
        perf_cmd("disable");
        let c = counted.load(std::sync::atomic::Ordering::Relaxed);
        println!(
            "perf walker {wk}: {} walks x {repeats}, {ns:.0} ns/walk, {:.1} nodes/walk, {} failed walks",
            cases.len(),
            (c & ((1 << 40) - 1)) as f64 / (cases.len() * repeats) as f64,
            c >> 40
        );
        return;
    }
    println!(
        "timing f{time_frame}: {} covered stages, {} resident pages, {repeats} repeats (ns per walk, wall / walks)",
        cases.len(),
        pages.0.len()
    );
    for &n in &threads {
        let c = run("c", n, repeats);
        let r = run("rust", n, repeats);
        let f = run("fast", n, repeats);
        println!(
            "  threads {n}: C {c:.0} ns, Rust {r:.0} ns, compiled {f:.0} ns, C/compiled {:.2}",
            c / f
        );
    }
}

/// Records the rules' table reads (dump only).
struct RecMem<'a, 'c>(MapMem<'a, 'c>, std::cell::RefCell<Vec<(u64, usize)>>);

impl WalkMemory for RecMem<'_, '_> {
    fn read_dword(&self, address: u64) -> Option<u32> {
        self.0.read_dword(address)
    }
    fn read_dwords(&self, address: u64, out: &mut [u32]) -> bool {
        self.1.borrow_mut().push((address, out.len()));
        self.0.read_dwords(address, out)
    }
}

fn write_dump(path: &str, entries: &[Entry], cases: &[Case], pages: &PageMem<'_, '_>) {
    let mut o: Vec<u8> = b"WLKB1".to_vec();
    let u32_ = |o: &mut Vec<u8>, v: u32| o.extend_from_slice(&v.to_le_bytes());
    let u64_ = |o: &mut Vec<u8>, v: u64| o.extend_from_slice(&v.to_le_bytes());
    u32_(&mut o, entries.len() as u32);
    for e in entries {
        match (&e.prog, e._plan.serialize()) {
            (Ok(_), Ok(b)) => {
                o.push(1);
                u32_(&mut o, b.bytes().len() as u32);
                o.extend_from_slice(b.bytes());
            }
            _ => o.push(0),
        }
    }
    u32_(&mut o, cases.len() as u32);
    for c in cases {
        u32_(&mut o, c.entry as u32);
        u32_(&mut o, c.user_data.len() as u32);
        for &w in &c.user_data {
            u32_(&mut o, w);
        }
        u64_(&mut o, c.base);
        o.push(u8::from(c.wg.is_some()));
        for w in c.wg.unwrap_or_default() {
            u32_(&mut o, w);
        }
        u64_(&mut o, c.indirect);
        u32_(&mut o, c.heap.len() as u32);
        for (n, k) in &c.heap {
            u32_(&mut o, *n);
            u32_(&mut o, k.len() as u32);
            for d in k.iter() {
                for w in d.dwords {
                    u32_(&mut o, w);
                }
                u32_(&mut o, d.dword_count);
            }
        }
    }
    u32_(&mut o, pages.0.len() as u32);
    for (a, p) in &pages.0 {
        u64_(&mut o, *a);
        for &w in p.iter() {
            u32_(&mut o, w);
        }
    }
    let _ = std::fs::write(path, o);
}

/// The C walk as resolve's batched path runs it (direct table reads, loads kept).
fn c_walk_fast(s: &mut WalkScratch, c: &Case, reader: &MapReader<'_, '_>, flags: u32) -> bool {
    let heap = Answers {
        answers: &c.heap,
        next: Default::default(),
    };
    let rows = HeapRows::default();
    let input = WalkInput {
        flags,
        user_data: &c.user_data,
        shader_base: c.base,
        memory: Some(reader),
        workgroup_counts: c.wg,
        indirect_args_address: c.indirect,
        image_heap: Some(&heap),
        heap_rows: Some(&rows),
    };
    s.walk(&c.plan, &input).is_ok()
}
