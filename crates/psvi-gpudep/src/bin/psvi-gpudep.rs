//! `psvi-gpudep [--set NAME] [--frames N] [--frame F] [--max-loads N] [--out FILE] [--loads-out FILE]`
//! `psvi-gpudep summarize FILE...`
//!
//! Drives the resolve stage over a capture exactly like the resolve harness (scan, replay pacing of
//! guest memory, command-processor writes, oracle matching) and, for every stage of frame F (all
//! frames when unset) whose walk loads memory an earlier GPU op of the frame writes, classifies each
//! such load ([`psvi_gpudep::classify`]): perturbation walks plus the walker's load tags (feature
//! `load-tags`, library ABI 1.4). Paths from the environment: PSVI_CAPTURE, PSVI_SHADER_STORE,
//! optional PSVI_ORACLE. Writes one TSV row per analysed stage ([`StageRow`]) and one per
//! sensitive load; `summarize` prints the per-set tables from such files.

use psvi_capture::Capture;
use psvi_gpudep::{
    Effect, REMEDIES, StageRow, Summary, Tag, UseClass, class_letters, classify, diff, load_set,
};
use psvi_guestmap::GuestMap;
use psvi_ir::Op;
use psvi_resolve::chain::{self, CpWrite};
use psvi_resolve::derive::{self, HostConfig};
use psvi_resolve::dirty::GpuDirty;
use psvi_resolve::heap::{HeapAnswer, HeapRows};
use psvi_resolve::oracle::{Oracle, STATUS_EXECUTED};
use psvi_resolve::programs::Programs;
use psvi_resolve::resolve::{MapReader, ResolvedStage, StageRequest, resolve_stage};
use psvi_resolve::run::{Registry, ScanOp, late_ordinal, memory_waits};
use psvi_resolve::stage::{OpInput, ResolveStage};
use psvi_resolve::verify::compare;
use psvi_shader::{GUARD_SLOTS, GuestReader, Plan, ProgramKey, WalkScratch, WalkerGuard};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::io::Write;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::atomic::AtomicU16;
use std::sync::{Arc, Mutex};

#[cfg(feature = "load-tags")]
mod tags {
    //! `kyty_shader_set_walker_load_tags` (library ABI 1.4), declared here: the psvi-shader
    //! wrapper predates it. The bundle is linked through psvi-shader-sys.
    #![allow(unsafe_code)]
    use std::cell::RefCell;

    unsafe extern "C" {
        fn kyty_shader_set_walker_load_tags(
            tag: Option<unsafe extern "C" fn(u64, u32, u32)>,
        ) -> i32;
    }

    thread_local! {
        static TAGS: RefCell<Vec<(u64, u32)>> = const { RefCell::new(Vec::new()) };
    }

    unsafe extern "C" fn on_tag(address: u64, kind: u32, _word: u32) {
        TAGS.with(|t| t.borrow_mut().push((address & !3, kind)));
    }

    /// Turns tag reporting on for the process (walks run on this thread only).
    pub fn enable() -> bool {
        // SAFETY: the callback is a plain function that only touches a thread-local; the library
        // calls it synchronously on the walking thread while a guard is installed.
        unsafe { kyty_shader_set_walker_load_tags(Some(on_tag)) == 0 }
    }

    pub fn take() -> Vec<(u64, u32)> {
        TAGS.with(|t| std::mem::take(&mut *t.borrow_mut()))
    }
}

#[cfg(not(feature = "load-tags"))]
mod tags {
    pub fn enable() -> bool {
        false
    }
    pub fn take() -> Vec<(u64, u32)> {
        Vec::new()
    }
}

const PAGE: u64 = 4096;

fn env_path(k: &str) -> Option<PathBuf> {
    std::env::var_os(k).map(PathBuf::from)
}

/// Capture memory as of one call ordinal, by page.
struct LatePages<'c> {
    cap: &'c Capture,
    at: u32,
    pages: HashMap<u64, Option<Box<[u8; 4096]>>>,
}

impl<'c> LatePages<'c> {
    fn new(cap: &'c Capture, at: u32) -> Self {
        Self {
            cap,
            at,
            pages: HashMap::new(),
        }
    }
    fn dword(&mut self, a: u64) -> Option<u32> {
        let p = a & !(PAGE - 1);
        let (cap, at) = (self.cap, self.at);
        let e = self.pages.entry(p).or_insert_with(|| {
            let mut b = Box::new([0u8; 4096]);
            cap.memory_at(at).read(p, &mut b[..]).ok().map(|_| b)
        });
        let o = (a - p) as usize;
        e.as_ref()
            .filter(|_| o + 4 <= 4096)
            .map(|b| u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]]))
    }
}

/// Table reads of the materializer through the map, recorded.
struct RecReader<'a, 'c> {
    map: &'a GuestMap<'c>,
    log: Mutex<Vec<u64>>,
}

impl GuestReader for RecReader<'_, '_> {
    fn read(&self, address: u64, out: &mut [u32]) -> bool {
        if let Ok(mut l) = self.log.lock() {
            for k in 0..out.len() as u64 {
                l.push(address + 4 * k);
            }
        }
        self.map.read_dwords(address, out)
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
        _request: &psvi_shader::ImageHeapRequest,
    ) -> Option<psvi_shader::ImageHeapView<'_>> {
        let i = self
            .next
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let (n, k) = self.answers.get(i)?;
        Some(psvi_shader::ImageHeapView {
            slots: psvi_resolve::heap::FAKE_SLOTS,
            slot_count: *n,
            kinds: k,
        })
    }
}

struct Case<'a> {
    plan: &'a Arc<Plan>,
    key: &'a ProgramKey,
    user_data: &'a [u32],
    shader_base: u64,
    workgroup_counts: Option<[u32; 3]>,
    indirect_args: u64,
    heap: &'a [HeapAnswer],
}

/// One walk under an all-pages guard (every load reports its tag); returns the stage, its load
/// set (walker loads + table reads) and the tags.
fn walk(
    s: &mut WalkScratch,
    map: &GuestMap<'_>,
    all: &Arc<[AtomicU16]>,
    c: &Case<'_>,
) -> Option<(ResolvedStage, Vec<u64>, Vec<(u64, u32)>)> {
    let reader = RecReader {
        map,
        log: Mutex::new(Vec::new()),
    };
    let heap = Answers {
        answers: c.heap,
        next: Default::default(),
    };
    let rows = HeapRows::default();
    let req = StageRequest {
        user_data: c.user_data,
        shader_base: c.shader_base,
        workgroup_counts: c.workgroup_counts,
        indirect_args_address: c.indirect_args,
    };
    let mut rec = Vec::new();
    let load = |a| map.guard_load(a);
    let _ = tags::take();
    let r = WalkerGuard::scoped(all.clone(), &load, || {
        resolve_stage(
            s,
            c.plan,
            c.key,
            None,
            Some(&reader),
            0,
            Some(&heap),
            Some(&rows),
            &req,
            Some(&mut rec),
            true,
        )
    })
    .ok()?
    .ok()?;
    let t = tags::take();
    rec.extend(reader.log.into_inner().unwrap_or_default());
    Some((r, load_set(rec), t))
}

fn same_core(a: &ResolvedStage, b: &ResolvedStage) -> bool {
    a.core == b.core
        && a.specialization == b.specialization
        && a.indirect_tables == b.indirect_tables
        && a.misc == b.misc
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

/// Write ranges of earlier ops, newest last: (start, end, op, program, kind).
#[derive(Default)]
struct Writers {
    list: Vec<(u64, u64, u32, u64, &'static str)>,
}

impl Writers {
    /// The newest writer covering `a`.
    fn find(&self, a: u64) -> Option<(u32, u64, &'static str)> {
        self.list
            .iter()
            .rev()
            .find(|w| a >= w.0 && a < w.1)
            .map(|w| (w.2, w.3, w.4))
    }
}

#[derive(Default)]
struct Args {
    set: String,
    frames: Option<u32>,
    frame: Option<u32>,
    max_loads: usize,
    out: Option<PathBuf>,
    loads_out: Option<PathBuf>,
}

fn kind_name(stage: u32) -> &'static str {
    match stage {
        derive::stage::MESH => "mesh",
        derive::stage::VERTEX => "vertex",
        derive::stage::PIXEL => "pixel",
        _ => "compute",
    }
}

fn main() -> ExitCode {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    if argv.first().map(String::as_str) == Some("summarize") {
        return summarize(&argv[1..]);
    }
    let mut a = Args {
        max_loads: 64,
        ..Default::default()
    };
    let mut it = argv.iter();
    while let Some(x) = it.next() {
        let mut v = || it.next().cloned().unwrap_or_default();
        match x.as_str() {
            "--set" => a.set = v(),
            "--frames" => a.frames = v().parse().ok(),
            "--frame" => a.frame = v().parse().ok(),
            "--max-loads" => a.max_loads = v().parse().unwrap_or(64),
            "--out" => a.out = Some(PathBuf::from(v())),
            "--loads-out" => a.loads_out = Some(PathBuf::from(v())),
            o => {
                eprintln!("unknown argument {o}");
                return ExitCode::from(2);
            }
        }
    }
    match analyse(&a) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

fn analyse(a: &Args) -> Result<(), String> {
    if !psvi_shader::available() {
        return Err("psvi-shader built against the stub (set KYTY_SHADER_LIB_DIR)".into());
    }
    let (Some(cp), Some(sp)) = (env_path("PSVI_CAPTURE"), env_path("PSVI_SHADER_STORE")) else {
        return Err("PSVI_CAPTURE / PSVI_SHADER_STORE unset".into());
    };
    let _ = psvi_shader::init(false, true);
    let tags_on = tags::enable();
    eprintln!("walker load tags: {}", if tags_on { "on" } else { "off" });
    let cap = Capture::open(&cp).map_err(|e| e.to_string())?;
    let oracle = match env_path("PSVI_ORACLE") {
        Some(p) => Some(Oracle::open(&p).map_err(|e| e.to_string())?),
        None => None,
    };
    let programs = Programs::open(&sp).map_err(|e| e.to_string())?;
    let set = if a.set.is_empty() {
        cp.file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default()
    } else {
        a.set.clone()
    };

    // ---- scan (as psvi_resolve::run) ----
    let events = psvi_scan::capture::intake_events(&cap).map_err(|e| e.to_string())?;
    let mut ops: Vec<ScanOp> = Vec::new();
    let mut ud: Vec<u32> = Vec::new();
    let opts = psvi_scan::capture::RunOptions {
        scan: psvi_scan::ScanConfig {
            hash_segments: false,
            self_containment: false,
            ..Default::default()
        },
        max_frames: a.frames.or(a.frame.map(|f| f + 1)),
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
    .map_err(|e| e.to_string())?;
    let chain = chain::scan(&cap, cap.num_calls(), None).map_err(|e| e.to_string())?;
    let mut by_addr = chain.by_address();
    let site_of: Vec<Option<usize>> = ops
        .iter()
        .map(|o| by_addr.get_mut(&o.packet()).and_then(|q| q.pop_front()))
        .collect();
    let waits = memory_waits(&cap);
    let no_waits = Vec::new();
    let mut oracle_of: Vec<Option<usize>> = vec![None; ops.len()];
    if let Some(o) = &oracle {
        let mut q: HashMap<u64, VecDeque<usize>> = HashMap::new();
        for (i, r) in o.ops.iter().enumerate() {
            q.entry(r.packet_addr).or_default().push_back(i);
        }
        for (i, op) in ops.iter().enumerate() {
            oracle_of[i] = q.get_mut(&op.packet()).and_then(|v| v.pop_front());
        }
    }

    // ---- resolve ----
    let registry = Registry::from_capture(&cap);
    let host = HostConfig {
        cpu_reads_thread_dimension_args: true,
        ..HostConfig::default()
    };
    let mut stage = ResolveStage::new(&programs, host).map_err(|e| e.to_string())?;
    let last_release = ops.iter().map(|o| o.call).max().unwrap_or(0);
    let wb_pages: HashSet<u64> =
        psvi_resolve::census::written_pages(&cap, last_release + 1..cap.num_calls())
            .map_err(|e| e.to_string())?
            .into_iter()
            .collect();
    stage.gpu_pages = Some(wb_pages.iter().copied().collect());
    stage.verify = true;
    for m in registry.maps.values() {
        stage.register_shader(*m);
    }
    let first_call = ops.first().map_or(0, |o| o.call);
    let mut map = GuestMap::new(&cap, first_call).map_err(|e| e.to_string())?;
    let _ = psvi_shader::install_walker_fault_handler();
    let all: Arc<[AtomicU16]> = (0..GUARD_SLOTS).map(|_| AtomicU16::new(1)).collect();
    let last_call = cap.num_calls().saturating_sub(1);
    let mut late_end = LatePages::new(&cap, last_call);
    let mut scratch = WalkScratch::new().map_err(|e| e.to_string())?;
    let mut writers = Writers::default();
    let mut next_cp = 0usize;
    let mut next_seg = 0usize;
    let mut cur_frame = ops.first().and_then(|o| o.frame);
    let mut rows: Vec<StageRow> = Vec::new();
    let mut load_rows: Vec<String> = Vec::new();
    let mut walks = 0u64;
    let mut truncated = 0usize;
    let mut rewalk_differs = 0usize;
    let t0 = std::time::Instant::now();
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
            // Producers are per frame.
            writers.list.clear();
        }
        let frame = op.frame.unwrap_or(0);
        let want = match site_of[i].map(|s| &chain.sites[s]) {
            Some(s) => {
                let q = if s.queue == 0 {
                    0
                } else {
                    s.queue.saturating_sub(0x20) + 1
                };
                late_ordinal(&cap, waits.get(&q).unwrap_or(&no_waits), s.call, s.packets_before)
            }
            None => op.call,
        };
        if want > map.ordinal() {
            let pages = map.advance(want).map_err(|e| e.to_string())?;
            let (gpu, cpu): (Vec<u64>, Vec<u64>) =
                pages.iter().partition(|p| wb_pages.contains(&(*p & !0xfff)));
            stage.memory_replaced(&gpu);
            stage.cpu_wrote(&cpu);
        }
        if let Some(si) = site_of[i] {
            while next_cp < chain.cp_writes.len() && chain.cp_writes[next_cp].before_site <= si {
                if let Some((ad, n)) = apply_cp(&map, &chain.cp_writes[next_cp].write) {
                    stage.cp_wrote(ad, n);
                    writers.list.push((ad, ad + n, i as u32, 0, "cp"));
                }
                next_cp += 1;
            }
        }
        let dirty_before: GpuDirty = stage.dirty.clone();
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
        .map_err(|e| e.to_string())?;
        // This op's writes (for later producers).
        let writer_prog = out
            .stages
            .iter()
            .find(|s| s.desc.stage != derive::stage::VERTEX && s.desc.stage != derive::stage::MESH)
            .or(out.stages.first())
            .map_or(0, |s| s.desc.code_hash);
        let writer_kind = if matches!(op.op, Op::Dispatch(_)) {
            "dispatch"
        } else {
            "draw"
        };
        let mut op_writes: Vec<(u64, u64)> = Vec::new();
        if let Some(seg) = &out.segment {
            for g in &seg.accesses {
                if g.write && g.range.bytes > 0 {
                    op_writes.push((g.range.address, g.range.address + g.range.bytes));
                }
            }
        }
        let analyse_frame = a.frame.is_none_or(|f| f == frame);
        if analyse_frame && out.op.is_some() && out.derive_error.is_none() {
            let orec = oracle_of[i].and_then(|k| oracle.as_ref().map(|o| &o.ops[k]));
            let oracle_executed =
                orec.is_some_and(|r| r.status == STATUS_EXECUTED && r.flags & 8 != 0);
            for st in &out.stages {
                let (Some(Ok(r)), Some(plan)) = (&st.walk, &st.plan) else {
                    continue;
                };
                let sd = &st.desc;
                let snap = orec
                    .filter(|_| oracle_executed)
                    .and_then(|o| oracle.as_ref()?.snaps.get(&(o.ordinal, u32::from(sd.slot))));
                let slot_module = orec
                    .filter(|_| oracle_executed)
                    .map(|o| o.slots[usize::from(sd.slot)].module_id);
                let oracle_equal = match (snap, slot_module) {
                    (Some(sn), Some(m)) => compare(r, sn, m).is_empty(),
                    _ => true,
                };
                let module_equal = slot_module.is_none_or(|m| r.module_id == Some(m));
                let case = Case {
                    plan,
                    key: &st.key,
                    user_data: &sd.user_data,
                    shader_base: sd.code_addr,
                    workgroup_counts: sd.workgroup_counts,
                    indirect_args: sd.indirect_args,
                    heap: &st.heap,
                };
                let mut row = StageRow {
                    set: set.clone(),
                    frame,
                    op: orec.map_or(i as u32, |o| o.ordinal as u32),
                    kind: kind_name(sd.stage).into(),
                    program: sd.code_hash,
                    oracle_equal,
                    module_equal,
                    ..Default::default()
                };
                // Cheap pre-check on the stage's own walker loads (table reads are added by the
                // re-walk below).
                let pre_dirty = r.load_addrs.iter().any(|&x| dirty_before.overlaps(x & !3, 4));
                let Some((base, base_loads, base_tags)) = walk(&mut scratch, &map, &all, &case)
                else {
                    continue;
                };
                walks += 1;
                if !same_core(&base, r) {
                    rewalk_differs += 1;
                }
                row.loads = base_loads.len() as u32;
                let dirty: Vec<u64> = base_loads
                    .iter()
                    .copied()
                    .filter(|&x| dirty_before.overlaps(x, 4))
                    .collect();
                let _ = pre_dirty;
                row.dirty = dirty.len() as u32;
                row.dirty_pages = dirty
                    .iter()
                    .filter(|&&x| wb_pages.contains(&(x & !(PAGE - 1))))
                    .count() as u32;
                if dirty.is_empty() {
                    rows.push(row);
                    continue;
                }
                let tag_of: HashMap<u64, Tag> = base_tags
                    .iter()
                    .map(|&(ad, k)| {
                        (
                            ad,
                            if k == 1 {
                                Tag::Forwarded
                            } else {
                                Tag::BranchOnly
                            },
                        )
                    })
                    .collect();
                if dirty.len() > a.max_loads {
                    truncated += 1;
                }
                let mut fields = BTreeSet::new();
                let mut best_producer: Option<(u32, u64, &str)> = None;
                for &ad in dirty.iter().take(a.max_loads) {
                    let mut cur = [0u8; 4];
                    if !map.read(ad, &mut cur) {
                        continue;
                    }
                    let v = u32::from_le_bytes(cur);
                    let mut vals: Vec<u32> = Vec::new();
                    if let Some(l) = late_end.dword(ad).filter(|&l| l != v) {
                        vals.push(l);
                    }
                    vals.push(v.wrapping_add(1));
                    vals.push(if v != 0 { 0 } else { 0x7fff });
                    vals.push(!v);
                    let mut effects = Vec::new();
                    let mut lf = BTreeSet::new();
                    for nv in vals {
                        map.write(ad, &nv.to_le_bytes());
                        let e = match walk(&mut scratch, &map, &all, &case) {
                            Some((alt, alt_loads, _)) => {
                                diff(&base, &base_loads, &alt, &alt_loads, ad, &mut lf)
                            }
                            None => Effect(Effect::FAIL),
                        };
                        walks += 1;
                        effects.push(e);
                        map.write(ad, &cur);
                    }
                    let tag = tag_of.get(&ad).copied().unwrap_or_default();
                    let class = classify(tag, &effects);
                    row.analysed += 1;
                    row.classes |= class.bit();
                    if wb_pages.contains(&(ad & !(PAGE - 1))) {
                        row.classes_pages |= class.bit();
                    }
                    if class == UseClass::Insensitive {
                        continue;
                    }
                    fields.extend(lf.iter().cloned());
                    let prod = writers.find(ad);
                    if let Some(p) = prod
                        && best_producer.is_none_or(|b| p.0 > b.0)
                    {
                        best_producer = Some(p);
                    }
                    let all_e = effects.iter().fold(0, |m, e| m | e.0);
                    load_rows.push(format!(
                        "{set}\t{frame}\t{}\t{}\t{:016x}\t{ad:#x}\t{v:#x}\t{}\t{:?}\t{}\t{}\t{}\t{}",
                        row.op,
                        row.kind,
                        row.program,
                        class.letter(),
                        tag,
                        Effect(all_e).names(),
                        u8::from(wb_pages.contains(&(ad & !(PAGE - 1)))),
                        prod.map_or("-".to_string(), |p| format!(
                            "{}:{:016x}:{}",
                            i as u32 - p.0,
                            p.1,
                            p.2
                        )),
                        if lf.is_empty() {
                            "-".to_string()
                        } else {
                            lf.into_iter().collect::<Vec<_>>().join(",")
                        }
                    ));
                }
                row.fields = fields.into_iter().collect::<Vec<_>>().join(",");
                row.producer = best_producer.map_or(String::new(), |p| {
                    format!("{}:{:016x}:{}", i as u32 - p.0, p.1, p.2)
                });
                // Late walk: every dirty load at its capture-end value (path changes followed).
                let mut saved: Vec<(u64, [u8; 4])> = Vec::new();
                let mut seen: HashSet<u64> = HashSet::new();
                let mut loads = dirty.clone();
                let mut last: Option<ResolvedStage> = None;
                for _ in 0..4 {
                    let mut changed = false;
                    for &x in &loads {
                        if !seen.insert(x) || !dirty_before.overlaps(x, 4) {
                            continue;
                        }
                        let mut c = [0u8; 4];
                        if !map.read(x, &mut c) {
                            continue;
                        }
                        if let Some(l) = late_end.dword(x)
                            && l.to_le_bytes() != c
                        {
                            saved.push((x, c));
                            map.write(x, &l.to_le_bytes());
                            changed = true;
                        }
                    }
                    if !changed {
                        break;
                    }
                    match walk(&mut scratch, &map, &all, &case) {
                        Some((s2, l2, _)) => {
                            walks += 1;
                            loads = l2;
                            last = Some(s2);
                        }
                        None => break,
                    }
                }
                for &(x, c) in saved.iter().rev() {
                    map.write(x, &c);
                }
                if let Some(l) = &last {
                    row.late_differs = !same_core(l, &base);
                    row.late_equals_oracle = match (snap, slot_module) {
                        (Some(sn), Some(m)) => compare(l, sn, m)
                            .iter()
                            .all(|d| d.class == "module_id" || d.class == "module_not_compiled"),
                        _ => false,
                    };
                }
                rows.push(row);
            }
        }
        for (s, e) in op_writes {
            writers.list.push((s, e, i as u32, writer_prog, writer_kind));
        }
        if i % 2000 == 0 {
            eprintln!(
                "op {i}/{}: {} stage rows, {walks} walks, {:.0} s",
                ops.len(),
                rows.len(),
                t0.elapsed().as_secs_f64()
            );
        }
    }
    eprintln!(
        "{} ops, {} stage rows, {walks} walks, {truncated} stages truncated at {} loads, {rewalk_differs} re-walks differ from the stage's walk, {:.0} s",
        ops.len(),
        rows.len(),
        a.max_loads,
        t0.elapsed().as_secs_f64()
    );
    if let Some(p) = &a.out {
        let mut f = std::fs::File::create(p).map_err(|e| e.to_string())?;
        writeln!(f, "{}", StageRow::HEADER).map_err(|e| e.to_string())?;
        for r in &rows {
            writeln!(f, "{}", r.to_tsv()).map_err(|e| e.to_string())?;
        }
    }
    if let Some(p) = &a.loads_out {
        let mut f = std::fs::File::create(p).map_err(|e| e.to_string())?;
        writeln!(
            f,
            "set\tframe\top\tkind\tprogram\taddress\tvalue\tclass\ttag\teffects\twb_page\tproducer(dist:prog:kind)\tfields"
        )
        .map_err(|e| e.to_string())?;
        for r in &load_rows {
            writeln!(f, "{r}").map_err(|e| e.to_string())?;
        }
    }
    let mut by_frame: BTreeMap<(String, u32), Summary> = BTreeMap::new();
    for r in &rows {
        by_frame.entry((r.set.clone(), r.frame)).or_default().add(r);
    }
    for ((s, f), sm) in &by_frame {
        print_summary(&format!("{s} frame {f}"), sm);
    }
    Ok(())
}

fn print_summary(title: &str, s: &Summary) {
    println!(
        "== {title}: stages {}, GPU-dependent {} (page level {}), sensitive {} (late values change the walk: {}); oracle mismatches {} (sensitive {})",
        s.stages,
        s.dependent,
        s.dependent_pages,
        s.sensitive,
        s.late_differs,
        s.oracle_mismatch,
        s.oracle_mismatch_sensitive
    );
    for (c, (n, p)) in &s.by_class {
        let kinds: Vec<String> = s
            .by_class_kind
            .iter()
            .filter(|((cc, _), _)| cc == c)
            .map(|((_, k), (n, p))| format!("{k} {n}/{}", p.len()))
            .collect();
        println!(
            "  class ({}) {:?}: {n} stages, {} programs [{}]",
            c.letter(),
            c,
            p.len(),
            kinds.join(", ")
        );
    }
    let cov: Vec<String> = REMEDIES
        .iter()
        .zip(&s.coverage)
        .map(|((n, _), (c, l))| format!("{n} {c} ({l} of the late-differing)"))
        .collect();
    println!("  remedy coverage of sensitive stages: {}", cov.join(", "));
    let fl: Vec<String> = s.fields.iter().map(|(k, v)| format!("{k} {v}")).collect();
    println!("  specialization fields (stages): {}", fl.join(", "));
}

fn summarize(files: &[String]) -> ExitCode {
    let mut by: BTreeMap<String, Summary> = BTreeMap::new();
    let mut progs: BTreeMap<(String, u64), (String, u8, usize)> = BTreeMap::new();
    for f in files {
        let Ok(t) = std::fs::read_to_string(f) else {
            eprintln!("cannot read {f}");
            return ExitCode::FAILURE;
        };
        for r in t.lines().filter_map(StageRow::from_tsv) {
            let key = format!("{} f{}", r.set, r.frame);
            by.entry(key.clone()).or_default().add(&r);
            let sens = r.classes & !UseClass::Insensitive.bit();
            if sens != 0 {
                let e = progs.entry((key, r.program)).or_insert((r.kind.clone(), 0, 0));
                e.1 |= sens;
                e.2 += 1;
            }
        }
    }
    for (k, s) in &by {
        print_summary(k, s);
    }
    println!("== programs with sensitive GPU-dependent loads (set frame, program, kind, classes, stages)");
    for ((k, p), (kind, c, n)) in &progs {
        println!("{k}\t{p:016x}\t{kind}\t{}\t{n}", class_letters(*c));
    }
    ExitCode::SUCCESS
}
