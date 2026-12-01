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
    Effect, Population, REMEDIES, StageRow, Summary, Tag, UseClass, class_letters, classify, diff,
    load_set,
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
        static TAGS: RefCell<Vec<(u64, u32, u32)>> = const { RefCell::new(Vec::new()) };
    }

    unsafe extern "C" fn on_tag(address: u64, kind: u32, word: u32) {
        TAGS.with(|t| t.borrow_mut().push((address & !3, kind, word)));
    }

    /// Turns tag reporting on for the process (walks run on this thread only).
    pub fn enable() -> bool {
        // SAFETY: the callback is a plain function that only touches a thread-local; the library
        // calls it synchronously on the walking thread while a guard is installed.
        unsafe { kyty_shader_set_walker_load_tags(Some(on_tag)) == 0 }
    }

    pub fn take() -> Vec<(u64, u32, u32)> {
        TAGS.with(|t| std::mem::take(&mut *t.borrow_mut()))
    }
}

#[cfg(not(feature = "load-tags"))]
mod tags {
    pub fn enable() -> bool {
        false
    }
    pub fn take() -> Vec<(u64, u32, u32)> {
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
        // Bounded (~256 MiB): the capture is the backing store.
        if self.pages.len() >= 65536 && !self.pages.contains_key(&p) {
            self.pages.clear();
        }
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

/// A walk's stage, load set and walker load tags (address, kind, word).
type Walked = (ResolvedStage, Vec<u64>, Vec<(u64, u32, u32)>);

/// Per (set frame, program): kind, classes, stages, specialization fields.
type ProgramClasses = BTreeMap<(String, u64), (String, u8, usize, BTreeSet<String>)>;

/// One walk under an all-pages guard (every load reports its tag); returns the stage, its load
/// set (walker loads + table reads) and the tags.
fn walk(
    s: &mut WalkScratch,
    map: &GuestMap<'_>,
    all: &Arc<[AtomicU16]>,
    c: &Case<'_>,
) -> Option<Walked> {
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
    let r = match WalkerGuard::scoped(all.clone(), &load, || {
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
    }) {
        Ok(Ok(r)) => r,
        Ok(Err(e)) => {
            walk_error(format!("{e}"));
            return None;
        }
        Err(e) => {
            walk_error(format!("guard: {e}"));
            return None;
        }
    };
    let t = tags::take();
    rec.extend(reader.log.into_inner().unwrap_or_default());
    Some((r, load_set(rec), t))
}

thread_local! {
    static WALK_ERRORS: std::cell::RefCell<BTreeMap<String, usize>> = const { std::cell::RefCell::new(BTreeMap::new()) };
}

fn walk_error(e: String) {
    let e: String = e.chars().take(120).collect();
    WALK_ERRORS.with(|n| *n.borrow_mut().entry(e).or_default() += 1);
}

#[cfg_attr(not(feature = "variants"), allow(dead_code))]
fn xxh(b: &[u8]) -> u64 {
    // FNV-1a (file names only).
    b.iter().fold(0xcbf29ce484222325u64, |h, &x| (h ^ u64::from(x)).wrapping_mul(0x100000001b3))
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
    /// Variant check: TSV path (feature `variants`).
    variant: Option<PathBuf>,
    /// Translate flags of the variant (1 = GPU descriptors, 3 = + writes).
    flags: u32,
    /// Class (a) plan facts: forwarded words to copy on the GPU (feature `variants`).
    forward_out: Option<PathBuf>,
    /// Variant modules emitted per program (distinct specializations).
    emit_max: usize,
    /// Per-program variant table (feature `variants`): program, flags, status, ids, cost.
    variant_table: Option<PathBuf>,
    /// Call-program cases (feature `variants`): every live call stage emitted from its link through
    /// kyty_shader_call_link_emit and compared with the live path, resolve's id and the oracle.
    call_cases: Option<PathBuf>,
    /// Production host config: indirect dispatch thread dimensions stay in GPU memory (program
    /// keys carry the argument address; such modules are not in the reference's store).
    gpu_thread_dims: bool,
    /// Directory for the variant modules' SPIR-V (one per program and specialization).
    spirv_dir: Option<PathBuf>,
    /// Op trace: oracle ordinals lo..=hi of frame F, every stage's base and variant walk against
    /// the GPU writes of the frame (which loads read GPU-written memory, their producers).
    trace_ops: Option<(u32, u32)>,
    trace_out: Option<PathBuf>,
    /// Translate flags of call-program variants (default: `flags` without the writes flag, which
    /// older libraries cannot walk for call programs; libraries that keep source reads walkable
    /// under GPU-descriptor writes take `--call-flags 3`).
    call_flags: Option<u32>,
}

#[cfg(feature = "variants")]
impl Args {
    fn call_flags(&self) -> u32 {
        self.call_flags.unwrap_or(self.flags & !psvi_gpudep::raw::GPU_DESCRIPTOR_WRITES)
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

fn main() -> ExitCode {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    if argv.first().map(String::as_str) == Some("summarize") {
        return summarize(&argv[1..]);
    }
    let mut a = Args {
        max_loads: 64,
        flags: 1,
        emit_max: 1,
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
            "--variant" => a.variant = Some(PathBuf::from(v())),
            "--spirv-dir" => a.spirv_dir = Some(PathBuf::from(v())),
            "--flags" => a.flags = v().parse().unwrap_or(1),
            "--forward-out" => a.forward_out = Some(PathBuf::from(v())),
            "--emit-max" => a.emit_max = v().parse().unwrap_or(1),
            "--variant-table" => a.variant_table = Some(PathBuf::from(v())),
            "--call-cases" => a.call_cases = Some(PathBuf::from(v())),
            "--gpu-thread-dims" => a.gpu_thread_dims = true,
            "--trace-ops" => {
                let t = v();
                let (l, h) = t.split_once('-').unwrap_or((&t, &t));
                a.trace_ops = l.parse().ok().zip(h.parse().ok());
            }
            "--trace-out" => a.trace_out = Some(PathBuf::from(v())),
            "--call-flags" => a.call_flags = v().parse().ok(),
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
    let _ = psvi_shader::init(false, std::env::var_os("PSVI_GPUDEP_LOG").is_none());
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
        cpu_reads_thread_dimension_args: !a.gpu_thread_dims,
        ..programs.capture_host()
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
    // The command-chunk pool is CPU-only, as live (the same rule: psvi_title::pool_extent).
    if let Some(p) = psvi_resolve::census::PoolBounds::read(&cap, ops.first().map_or(0, |o| o.call)) {
        stage.cpu_only.push(p.cpu_only());
    }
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
    // Variant check: recipes by program key, variants translated on first use.
    let variant_on = a.variant.is_some();
    #[cfg(not(feature = "variants"))]
    if variant_on {
        return Err("--variant needs the `variants` feature (library ABI >= 1.5)".into());
    }
    #[cfg(feature = "variants")]
    let mut vstate = vcheck::State::new(&sp, a.flags, programs.profile, &registry, variant_on)?;
    #[cfg(feature = "variants")]
    {
        vstate.emit_max = a.emit_max;
        vstate.call_flags = a.call_flags();
    }
    #[cfg_attr(not(feature = "variants"), allow(unused_mut))]
    let mut vrows: Vec<String> = Vec::new();
    #[cfg(feature = "variants")]
    let mut calls = match &a.call_cases {
        Some(d) => Some(ccase::Cases::new(d, programs.profile, &registry)?),
        None => None,
    };
    #[cfg(feature = "variants")]
    let mut forward = match &a.forward_out {
        Some(_) => Some(fwd::Facts::new(&sp)?),
        None => None,
    };
    let mut next_cp = 0usize;
    let mut next_seg = 0usize;
    let mut cur_frame = ops.first().and_then(|o| o.frame);
    let mut rows: Vec<StageRow> = Vec::new();
    let mut load_rows: Vec<String> = Vec::new();
    let mut trace_rows: Vec<String> = Vec::new();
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
                let ck = match &chain.cp_writes[next_cp].write {
                    CpWrite::Data { .. } => "cp-data",
                    CpWrite::Fill { .. } => "cp-fill",
                    CpWrite::Copy { .. } => "cp-copy",
                };
                if let Some((ad, n)) = apply_cp(&map, &chain.cp_writes[next_cp].write) {
                    stage.cp_wrote(ad, n);
                    writers.list.push((ad, ad + n, i as u32, 0, ck));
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
                #[cfg(feature = "variants")]
                if st.plan.is_none()
                    && !st.live_call
                    && let Some(cc) = calls.as_mut()
                {
                    cc.noprogram(&mut scratch, &map, &all, &st.key, &st.heap, &st.desc);
                }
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
                #[cfg(feature = "variants")]
                if st.live_call
                    && let Some(cc) = calls.as_mut()
                {
                    cc.stage(&mut scratch, &map, &all, &case, sd, r, slot_module, &set, frame, row.op);
                }
                #[cfg(feature = "variants")]
                if !st.live_call
                    && let Some(cc) = calls.as_mut()
                    && let Some(id) = r.module_id
                    && programs.store().find_module(id).is_err()
                {
                    cc.unstored(&map, &case, sd, r, id, slot_module);
                }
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
                let mut dirty: Vec<u64> = base_loads
                    .iter()
                    .copied()
                    .filter(|&x| dirty_before.overlaps(x, 4))
                    .collect();
                // GPU-produced values the release-time walk did not see: on a write-back page and
                // different at the end of the capture. Analysed first (the cap may cut the rest).
                let on_wb = |x: u64| wb_pages.contains(&(x & !(PAGE - 1)));
                let mut changed_set: HashSet<u64> = HashSet::new();
                for &x in &dirty {
                    let mut c = [0u8; 4];
                    if on_wb(x)
                        && map.read(x, &mut c)
                        && late_end.dword(x).is_some_and(|l| l != u32::from_le_bytes(c))
                    {
                        changed_set.insert(x);
                    }
                }
                dirty.sort_by_key(|&x| (!changed_set.contains(&x), !on_wb(x), x));
                let _ = pre_dirty;
                if let Some((lo, hi)) = a.trace_ops
                    && (lo..=hi).contains(&row.op)
                {
                    let prod_of = |x: u64| -> String {
                        writers.find(x).map_or("?".into(), |p| {
                            let o = oracle_of[p.0 as usize].and_then(|k| oracle.as_ref().map(|or| or.ops[k].ordinal));
                            format!("{}:{}:{:016x}", o.map_or(format!("s{}", p.0), |o| o.to_string()), p.2, p.1)
                        })
                    };
                    let summarize_loads = |ls: &[u64]| -> String {
                        let mut by: BTreeMap<String, (u32, u64, u64)> = BTreeMap::new();
                        for &x in ls.iter().filter(|&&x| dirty_before.overlaps(x, 4)) {
                            let e = by.entry(prod_of(x)).or_insert((0, u64::MAX, 0));
                            e.0 += 1;
                            e.1 = e.1.min(x);
                            e.2 = e.2.max(x);
                        }
                        if by.is_empty() {
                            return "-".into();
                        }
                        by.iter().map(|(k, (n, lo, hi))| format!("{k}x{n}[{lo:#x}..{hi:#x}]")).collect::<Vec<_>>().join(" ")
                    };
                    let odiff = match (snap, slot_module) {
                        (Some(sn), Some(m)) => {
                            let d: BTreeSet<&str> = compare(&base, sn, m).iter().map(|d| d.class).collect();
                            if d.is_empty() { "equal".to_string() } else { d.into_iter().collect::<Vec<_>>().join(",") }
                        }
                        _ => "no-snapshot".into(),
                    };
                    let hexw = |v: &[u32]| v.iter().take(12).map(|w| format!("{w:x}")).collect::<Vec<_>>().join(",");
                    let oflat = snap.map_or("-".to_string(), |sn| {
                        psvi_resolve::oracle::Core::decode(&sn.core).map_or("-".into(), |c| hexw(&c.flat))
                    });
                    // The default walk with every GPU-dirty load on a write-back page at its
                    // capture-end value (what a late-memory resolve sees).
                    let late_flat = {
                        let mut saved: Vec<(u64, [u8; 4])> = Vec::new();
                        let mut seen: HashSet<u64> = HashSet::new();
                        let mut loads = base_loads.clone();
                        let mut last: Option<ResolvedStage> = None;
                        for _ in 0..4 {
                            let mut changed = false;
                            for &x in &loads {
                                if !seen.insert(x) || !dirty_before.overlaps(x, 4) || !on_wb(x) {
                                    continue;
                                }
                                let mut c = [0u8; 4];
                                if map.read(x, &mut c)
                                    && let Some(l) = late_end.dword(x)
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
                                    loads = l2;
                                    last = Some(s2);
                                }
                                None => break,
                            }
                        }
                        for &(x, c) in saved.iter().rev() {
                            map.write(x, &c);
                        }
                        last.map_or("=".to_string(), |l| hexw(&l.flat_srt))
                    };
                    #[cfg(not(feature = "variants"))]
                    let vcols = "-\t-\t-\t-\t-\t-".to_string();
                    #[cfg(feature = "variants")]
                    let vcols = {
                        let ctx = vcheck::Ctx {
                            map: &map,
                            all: &all,
                            case: &case,
                            sd,
                            key_hash: st.key_hash,
                            live_call: st.live_call,
                            base: &base,
                            dirty_before: &dirty_before,
                            wb_pages: &wb_pages,
                            max_loads: a.max_loads,
                            spirv_dir: a.spirv_dir.as_deref(),
                            base_module: r.module_id,
                            base_late: false,
                            kind: kind_name(sd.stage),
                            programs: &programs,
                        };
                        match vstate.probe(&mut scratch, &ctx) {
                            Ok((vs, vl, _, m)) => format!(
                                "{m}\t{}\t{}\t{}\t{}\t{}",
                                vl.len(),
                                vl.iter().filter(|&&x| dirty_before.overlaps(x, 4)).count(),
                                summarize_loads(&vl),
                                vs.buffers.len(),
                                hexw(&vs.flat_srt)
                            ),
                            Err(e) => format!("{e}\t-\t-\t-\t-\t-"),
                        }
                    };
                    trace_rows.push(format!(
                        "{}\t{}\t{:016x}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{late_flat}\t{vcols}",
                        row.op,
                        row.kind,
                        row.program,
                        u8::from(st.live_call),
                        r.module_id.map_or("-".into(), |m| format!("{m:016x}")),
                        slot_module.map_or("-".into(), |m| format!("{m:016x}")),
                        odiff,
                        base_loads.len(),
                        dirty.len(),
                        changed_set.len(),
                        summarize_loads(&base_loads),
                        hexw(&base.flat_srt),
                        oflat,
                    ));
                }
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
                    .map(|&(ad, k, _)| {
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
                #[cfg(feature = "variants")]
                if let Some(fw) = forward.as_mut() {
                    fw.stage(&set, frame, row.op, sd.code_hash, plan, r.module_id, &base, &base_tags, &map, &writers, &changed_set, i as u32);
                }
                if dirty.len() > a.max_loads {
                    truncated += 1;
                }
                row.changed = changed_set.len() as u32;
                let mut fields = BTreeSet::new();
                let mut fields_changed = BTreeSet::new();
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
                    let is_changed = changed_set.contains(&ad);
                    if is_changed {
                        row.classes_changed |= class.bit();
                    }
                    if class == UseClass::Insensitive {
                        continue;
                    }
                    fields.extend(lf.iter().cloned());
                    if is_changed {
                        fields_changed.extend(lf.iter().cloned());
                    }
                    let prod = writers.find(ad);
                    if let Some(p) = prod
                        && best_producer.is_none_or(|b| p.0 > b.0)
                    {
                        best_producer = Some(p);
                    }
                    let all_e = effects.iter().fold(0, |m, e| m | e.0);
                    load_rows.push(format!(
                        "{set}\t{frame}\t{}\t{}\t{:016x}\t{ad:#x}\t{v:#x}\t{}\t{}\t{:?}\t{}\t{}\t{}\t{}",
                        row.op,
                        row.kind,
                        row.program,
                        u8::from(is_changed),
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
                row.fields_changed = fields_changed.into_iter().collect::<Vec<_>>().join(",");
                row.producer = best_producer.map_or(String::new(), |p| {
                    format!("{}:{:016x}:{}", i as u32 - p.0, p.1, p.2)
                });
                // Late walk: every dirty load at its capture-end value (path changes followed).
                let mut saved: Vec<(u64, [u8; 4])> = Vec::new();
                let mut seen: HashSet<u64> = HashSet::new();
                let mut loads: Vec<u64> = changed_set.iter().copied().collect();
                loads.sort_unstable();
                let mut last: Option<ResolvedStage> = None;
                for _ in 0..4 {
                    let mut changed = false;
                    for &x in &loads {
                        if !seen.insert(x) || !dirty_before.overlaps(x, 4) || !on_wb(x) {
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
                #[cfg(feature = "variants")]
                if variant_on && row.classes & !UseClass::Insensitive.bit() != 0 {
                    let ctx = vcheck::Ctx {
                        map: &map,
                        all: &all,
                        case: &case,
                        sd,
                        key_hash: st.key_hash,
                        live_call: st.live_call,
                        base: &base,
                        dirty_before: &dirty_before,
                        wb_pages: &wb_pages,
                        max_loads: a.max_loads,
                        spirv_dir: a.spirv_dir.as_deref(),
                        base_module: r.module_id,
                        base_late: row.late_differs,
                        kind: kind_name(sd.stage),
                        programs: &programs,
                    };
                    let v = vstate.check(&mut scratch, &mut late_end, &ctx, &mut walks);
                    vrows.push(format!(
                        "{set}\t{frame}\t{}\t{}\t{:016x}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                        row.op, row.kind, row.program, u8::from(st.live_call),
                        row.loads, row.dirty, row.dirty_pages, row.changed,
                        class_letters(row.classes), class_letters(row.classes_changed), u8::from(row.late_differs),
                        base.buffers.len(), base.flat_srt.len(), v
                    ));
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
    #[cfg(feature = "variants")]
    if let Some(cc) = &calls {
        cc.finish().map_err(|e| e.to_string())?;
    }
    #[cfg(feature = "variants")]
    if let (Some(fw), Some(p)) = (&forward, &a.forward_out) {
        fw.write(p).map_err(|e| e.to_string())?;
        eprintln!("{}", fw.summary());
    }
    #[cfg(feature = "variants")]
    if let Some(p) = &a.variant_table {
        let mut f = std::fs::File::create(p).map_err(|e| e.to_string())?;
        writeln!(f, "set\tframe\tprogram\tkind\tcall\tflags\tlate_stages\twalk_independent\tmodule_independent\tvariant_classes\tvariant_module_ids\tspirv_words_ratio").map_err(|e| e.to_string())?;
        for (prog, ag) in &vstate.table {
            let flags = if ag.call { a.call_flags() } else { a.flags };
            let ids: Vec<String> = ag.ids.iter().map(|i| format!("{i:016x}")).collect();
            let ratio = if ag.words.0 > 0 { format!("{:.3}", ag.words.1 as f64 / ag.words.0 as f64) } else { "-".into() };
            writeln!(
                f,
                "{set}\t{}\t{prog:016x}\t{}\t{}\t{flags}\t{}\t{}\t{}\t{}\t{}\t{ratio}",
                a.frame.map_or("all".to_string(), |x| x.to_string()),
                ag.kind,
                u8::from(ag.call),
                ag.late,
                ag.walk_independent,
                ag.module_independent,
                class_letters(ag.classes),
                if ids.is_empty() { "-".to_string() } else { ids.join(",") },
            )
            .map_err(|e| e.to_string())?;
        }
    }
    #[cfg(feature = "variants")]
    for (e, n) in &vstate.failures {
        eprintln!("variant not made: {n} programs: {e}");
    }
    let mut errs: Vec<(String, usize)> = WALK_ERRORS.with(|n| n.borrow().clone()).into_iter().collect();
    errs.sort_by_key(|e| std::cmp::Reverse(e.1));
    for (e, n) in errs.iter().take(20) {
        eprintln!("walk error: {n}x {e}");
    }
    #[cfg(feature = "variants")]
    for (e, n) in vcheck::notes() {
        eprintln!("variant walk failure: {n}x {e}");
    }
    if let Some(p) = &a.out {
        let mut f = std::fs::File::create(p).map_err(|e| e.to_string())?;
        writeln!(f, "{}", StageRow::HEADER).map_err(|e| e.to_string())?;
        for r in &rows {
            writeln!(f, "{}", r.to_tsv()).map_err(|e| e.to_string())?;
        }
    }
    if let Some(p) = &a.variant {
        let mut f = std::fs::File::create(p).map_err(|e| e.to_string())?;
        writeln!(f, "set\tframe\top\tkind\tprogram\tcall\tloads\tdirty\tdirty_pages\tchanged\tclasses\tclasses_changed\tlate_differs\tbuffers\tflat\t{}", VARIANT_HEADER).map_err(|e| e.to_string())?;
        for r in &vrows {
            writeln!(f, "{r}").map_err(|e| e.to_string())?;
        }
    }
    if let Some(p) = &a.trace_out {
        let mut f = std::fs::File::create(p).map_err(|e| e.to_string())?;
        writeln!(f, "op\tkind\tprogram\tcall\tmodule\toracle_module\toracle_diff\tloads\tdirty\tlate_changed\tdirty_by_producer(op:kind:prog x n [lo..hi])\tflat_srt\toracle_flat_srt\tlate_flat_srt\tv_module\tv_loads\tv_dirty\tv_dirty_by_producer\tv_buffers\tv_flat_srt").map_err(|e| e.to_string())?;
        for r in &trace_rows {
            writeln!(f, "{r}").map_err(|e| e.to_string())?;
        }
    }
    if let Some(p) = &a.loads_out {
        let mut f = std::fs::File::create(p).map_err(|e| e.to_string())?;
        writeln!(
            f,
            "set\tframe\top\tkind\tprogram\taddress\tvalue\tchanged\tclass\ttag\teffects\twb_page\tproducer(dist:prog:kind)\tfields"
        )
        .map_err(|e| e.to_string())?;
        for r in &load_rows {
            writeln!(f, "{r}").map_err(|e| e.to_string())?;
        }
    }
    let mut keys: BTreeSet<(String, u32)> = BTreeSet::new();
    for r in &rows {
        keys.insert((r.set.clone(), r.frame));
    }
    for (st, f) in keys {
        let sel: Vec<&StageRow> = rows.iter().filter(|r| r.set == st && r.frame == f).collect();
        print_all(&format!("{st} f{f}"), &sel);
    }
    Ok(())
}

fn print_all(title: &str, rows: &[&StageRow]) {
    for pop in Population::ALL {
        let mut s = Summary::default();
        for r in rows {
            s.add(r, pop);
        }
        print_summary(title, pop, &s);
    }
}

fn print_summary(title: &str, pop: Population, s: &Summary) {
    println!(
        "== {title} [{}]: {} of {} stages, {} programs; {} with a load that changes the walk",
        pop.name(),
        s.members,
        s.stages,
        s.programs.len(),
        s.sensitive
    );
    for (c, (n, p)) in &s.by_class {
        let kinds: Vec<String> = s
            .by_class_kind
            .iter()
            .filter(|((cc, _), _)| cc == c)
            .map(|((_, k), (n, p))| format!("{k} {n}/{}", p.len()))
            .collect();
        println!(
            "  ({}) {:?}: {n} stages / {} programs [{}]",
            c.letter(),
            c,
            p.len(),
            kinds.join(", ")
        );
    }
    let cov: Vec<String> = REMEDIES
        .iter()
        .zip(&s.coverage)
        .map(|((n, _), c)| {
            format!(
                "{n} {c} ({:.1}%)",
                if s.members == 0 {
                    0.0
                } else {
                    100.0 * *c as f64 / s.members as f64
                }
            )
        })
        .collect();
    println!("  covered (all its loads in the remedy set): {}", cov.join(", "));
    let fl: Vec<String> = s
        .fields
        .iter()
        .map(|(k, (n, p))| format!("{k} {n}/{}", p.len()))
        .collect();
    println!("  specialization fields (stages/programs): {}", fl.join(", "));
    let mut pr: Vec<(&String, &usize)> = s.producers.iter().collect();
    pr.sort_by(|a, b| b.1.cmp(a.1));
    let top: Vec<String> = pr.iter().take(8).map(|(k, v)| format!("{k} {v}")).collect();
    if s.distance.1 > 0 {
        println!(
            "  nearest producer (op kind:program stages): {}; distance mean {:.1} max {} ops",
            top.join(", "),
            s.distance.0 as f64 / s.distance.1 as f64,
            s.distance.2
        );
    }
}

fn summarize(files: &[String]) -> ExitCode {
    let mut rows: Vec<StageRow> = Vec::new();
    for f in files {
        let Ok(t) = std::fs::read_to_string(f) else {
            eprintln!("cannot read {f}");
            return ExitCode::FAILURE;
        };
        rows.extend(t.lines().filter_map(StageRow::from_tsv));
    }
    let mut keys: BTreeSet<(String, u32)> = BTreeSet::new();
    for r in &rows {
        keys.insert((r.set.clone(), r.frame));
    }
    for (st, f) in &keys {
        let sel: Vec<&StageRow> = rows.iter().filter(|r| &r.set == st && r.frame == *f).collect();
        print_all(&format!("{st} f{f}"), &sel);
    }
    println!("== programs in the late-differing population (set frame, program, kind, classes, stages, fields)");
    let mut progs: ProgramClasses = BTreeMap::new();
    for r in rows.iter().filter(|r| r.late_differs) {
        let e = progs
            .entry((format!("{} f{}", r.set, r.frame), r.program))
            .or_insert((r.kind.clone(), 0, 0, BTreeSet::new()));
        e.1 |= r.classes_changed;
        e.2 += 1;
        e.3.extend(r.fields_changed.split(',').filter(|x| !x.is_empty()).map(String::from));
    }
    for ((k, p), (kind, c, n, fl)) in &progs {
        println!(
            "{k}\t{p:016x}\t{kind}\t{}\t{n}\t{}",
            class_letters(*c),
            fl.iter().cloned().collect::<Vec<_>>().join(",")
        );
    }
    ExitCode::SUCCESS
}

#[cfg(feature = "variants")]
const VARIANT_HEADER: &str = "v_loads\tv_dirty\tv_dirty_pages\tv_changed\tv_classes\tv_late_differs\tv_late_spec\tv_late_link\tv_buffers\tv_flat\tv_link\temit\tspec_projection\tlib_projection\tv_module";
#[cfg(not(feature = "variants"))]
const VARIANT_HEADER: &str = "";

/// The variant check: the GPU-descriptor translation of each sensitive stage's program (recipes for
/// stored programs, call programs linked live with the flags), walked over the same memory,
/// perturbed, and walked over the GPU-produced (late) values.
#[cfg(feature = "variants")]
mod vcheck {
    use super::*;
    use psvi_gpudep::raw::{RawCall, RawPlan, RawProgram, RawRecipes};
    use psvi_resolve::derive::ShaderMapping;
    use psvi_shader::{HostProfile, PushWindow};
    use std::path::Path;

    pub struct Ctx<'a, 'c> {
        pub map: &'a GuestMap<'c>,
        pub all: &'a Arc<[AtomicU16]>,
        pub case: &'a Case<'a>,
        pub sd: &'a derive::StageDesc,
        pub key_hash: u64,
        pub live_call: bool,
        pub base: &'a ResolvedStage,
        pub dirty_before: &'a GpuDirty,
        pub wb_pages: &'a HashSet<u64>,
        pub max_loads: usize,
        pub spirv_dir: Option<&'a Path>,
        pub base_module: Option<u64>,
        pub base_late: bool,
        pub kind: &'static str,
        pub programs: &'a Programs,
    }

    enum Kind {
        Plain {
            program: RawProgram,
            plan: Arc<Plan>,
            raw_plan: RawPlan,
            /// The default translation's plan (library projection), on first use.
            base_plan: Option<Option<RawPlan>>,
            index: u32,
            window: PushWindow,
        },
        Call {
            call: RawCall,
            plans: HashMap<u64, Arc<Plan>>,
        },
    }

    struct Variant {
        kind: Kind,
        emitted: BTreeSet<u64>,
    }

    /// Per program, over the stages whose base walk depends on GPU-produced values.
    #[derive(Default)]
    pub struct Agg {
        pub kind: &'static str,
        pub call: bool,
        pub late: u32,
        pub walk_independent: u32,
        pub module_independent: u32,
        pub classes: u8,
        pub ids: BTreeSet<u64>,
        pub words: (u64, u64),
    }

    pub struct State {
        pub table: BTreeMap<u64, Agg>,
        flags: u32,
        profile: HostProfile,
        raw: Option<RawRecipes>,
        rmap: HashMap<u64, (u32, PushWindow)>,
        maps: HashMap<u64, ShaderMapping>,
        cache: HashMap<u64, Option<Variant>>,
        pub failures: BTreeMap<String, usize>,
        pub emit_max: usize,
        pub call_flags: u32,
    }

    type VWalk = (ResolvedStage, Vec<u64>, Vec<(u64, u32, u32)>, u64);

    thread_local! {
        static NOTES: std::cell::RefCell<BTreeMap<String, usize>> = const { std::cell::RefCell::new(BTreeMap::new()) };
    }

    fn note(e: String) {
        let e: String = e.chars().take(160).collect();
        NOTES.with(|n| *n.borrow_mut().entry(e).or_default() += 1);
    }

    /// Variant link / plan failures seen (message, count).
    pub fn notes() -> BTreeMap<String, usize> {
        NOTES.with(|n| n.borrow().clone())
    }

    impl State {
        pub fn new(
            sp: &Path,
            flags: u32,
            profile: HostProfile,
            registry: &Registry,
            on: bool,
        ) -> Result<Self, String> {
            let mut rmap = HashMap::new();
            let mut raw = None;
            if on {
                let path = psvi_shader::files::recipes_file(sp).ok_or("no recipes file")?;
                let rc = psvi_shader::Recipes::open(&path).map_err(|e| e.to_string())?;
                let n = rc.info().map_or(0, |i| i.variant_count);
                for k in 0..n {
                    if let Ok(r) = rc.get(k)
                        && !r.code.is_empty()
                        && r.input_info_usable
                    {
                        rmap.entry(r.key.packed_hash()).or_insert((k, r.window));
                    }
                }
                raw = Some(RawRecipes::open(&path)?);
            }
            Ok(Self {
                flags,
                profile,
                raw,
                rmap,
                maps: registry.maps.clone(),
                cache: HashMap::new(),
                failures: BTreeMap::new(),
                emit_max: 1,
                call_flags: flags & !psvi_gpudep::raw::GPU_DESCRIPTOR_WRITES,
                table: BTreeMap::new(),
            })
        }

        fn make(&mut self, ctx: &Ctx<'_, '_>) -> Result<Variant, String> {
            let kind = if ctx.live_call {
                let sd = ctx.sd;
                let cf = sd.compute.ok_or("call program without compute fields")?;
                let m = self.maps.get(&sd.code_addr).ok_or("no shader mapping")?;
                let code = derive::code_words(m, &MapReader(ctx.map)).ok_or("code unreadable")?;
                let fields = psvi_shader::ComputeInputFields {
                    threads_num: cf.threads_num,
                    lds_size_dwords: cf.lds_size_dwords,
                    scratch_size_dwords: cf.scratch_size_dwords,
                    host_subgroup_size: cf.host_subgroup_size,
                    wave_size: cf.wave_size,
                    workgroup_counts: cf.workgroup_counts,
                    indirect_args_address: cf.indirect_args_address,
                    thread_ids_num: cf.thread_ids_num as i32,
                    workgroup_register: cf.workgroup_register as i32,
                    float_mode: cf.float_mode as u8,
                    group_id: cf.group_id.map(|g| g as u8),
                    dispatch_thread_dimensions: u8::from(cf.dispatch_thread_dimensions),
                    lds_storage: u8::from(cf.lds_storage),
                    tg_size_en: u8::from(cf.tg_size_en),
                    ..Default::default()
                };
                let info = psvi_shader::compute_input_info(&fields).map_err(|e| e.to_string())?;
                let input = psvi_shader::TranslateInput {
                    stage: sd.stage,
                    code: &code,
                    back_code: &[],
                    input_info: &info,
                    user_data: &sd.user_data,
                    user_data_count: sd.user_data.len() as u32,
                    user_data_base: 0,
                    wave_size: sd.wave_size,
                    shader_hash: sd.code_hash,
                    static_state: &ctx.case.key.static_state,
                };
                // Call programs without the writes flag: a plan with source reads (callee code) and
                // device-address writes is not walkable (the shader could rewrite what selected its
                // callees; ExtractResourcePlan marks such plans incomplete).
                Kind::Call {
                    call: RawCall::new(&input, self.call_flags, self.profile)?,
                    plans: HashMap::new(),
                }
            } else {
                let (index, window) = *self.rmap.get(&ctx.key_hash).ok_or("no recipe")?;
                let rc = self.raw.as_ref().ok_or("no recipes")?;
                let program = rc.translate(index, self.flags, self.profile)?;
                let raw_plan = program.plan()?;
                let plan = Arc::new(raw_plan.to_plan()?);
                Kind::Plain {
                    program,
                    plan,
                    raw_plan,
                    base_plan: None,
                    index,
                    window,
                }
            };
            Ok(Variant {
                kind,
                emitted: BTreeSet::new(),
            })
        }

        fn vwalk(var: &mut Variant, s: &mut WalkScratch, ctx: &Ctx<'_, '_>) -> Option<VWalk> {
            match &mut var.kind {
                Kind::Plain { plan, .. } => {
                    let c = Case { plan, ..*ctx.case };
                    walk(s, ctx.map, ctx.all, &c).map(|(r, l, t)| (r, l, t, 0))
                }
                Kind::Call { call, plans } => {
                    let reader = MapReader(ctx.map);
                    let load = |x| ctx.map.guard_load(x);
                    let link = match WalkerGuard::scoped(ctx.all.clone(), &load, || {
                        call.link(&ctx.sd.user_data, ctx.sd.code_addr, &reader)
                    }) {
                        Ok(Ok(l)) => l,
                        Ok(Err(e)) => {
                            note(format!("link: {e}"));
                            return None;
                        }
                        Err(e) => {
                            note(format!("link guard: {e}"));
                            return None;
                        }
                    };
                    let plan = match plans.get(&link.link_id) {
                        Some(p) => p.clone(),
                        None => {
                            let p = match link.plan.to_plan() {
                                Ok(p) => Arc::new(p),
                                Err(e) => {
                                    note(format!("plan: {e}"));
                                    return None;
                                }
                            };
                            plans.insert(link.link_id, p.clone());
                            p
                        }
                    };
                    if let Ok(i) = plan.info()
                        && (i.resource_tracking_complete == 0 || i.srt_plan_complete == 0 || i.has_walker == 0)
                    {
                        note(format!(
                            "call variant plan incomplete: tracking {} srt {} walker {}",
                            i.resource_tracking_complete, i.srt_plan_complete, i.has_walker
                        ));
                    }
                    let c = Case {
                        plan: &plan,
                        ..*ctx.case
                    };
                    walk(s, ctx.map, ctx.all, &c).map(|(r, l, t)| (r, l, t, link.link_id))
                }
            }
        }

        /// The variant columns of one stage (tab-separated, [`VARIANT_HEADER`]).
        pub fn check(
            &mut self,
            s: &mut WalkScratch,
            late: &mut LatePages<'_>,
            ctx: &Ctx<'_, '_>,
            walks: &mut u64,
        ) -> String {
            let dash = |emit: &str| format!("-\t-\t-\t-\t-\t-\t-\t-\t-\t-\t-\t{emit}\t-\t-\t-");
            if !self.cache.contains_key(&ctx.key_hash) {
                let v = match self.make(ctx) {
                    Ok(v) => Some(v),
                    Err(e) => {
                        *self.failures.entry(e).or_default() += 1;
                        None
                    }
                };
                self.cache.insert(ctx.key_hash, v);
            }
            let (flags, profile) = (self.flags, self.profile);
            let Some(Some(var)) = self.cache.get_mut(&ctx.key_hash) else {
                return dash("no-variant");
            };
            let Some((vs, vl, vt, vlink)) = Self::vwalk(var, s, ctx) else {
                if ctx.base_late {
                    let a = self.table.entry(ctx.sd.code_hash).or_default();
                    a.kind = ctx.kind;
                    a.call = ctx.live_call;
                    a.late += 1;
                }
                return dash("walk-failed");
            };
            *walks += 1;
            let map = ctx.map;
            let on_wb = |x: u64| ctx.wb_pages.contains(&(x & !(PAGE - 1)));
            // Emit now, while a call program's current link is the release-time one.
            let mut emit = "-".to_string();
            let mut vmodule = "-".to_string();
            let h = xxh(&vs.specialization) ^ vlink;
            if var.emitted.len() < self.emit_max && !var.emitted.contains(&h) {
                let window = match &var.kind {
                    Kind::Plain { window, .. } => *window,
                    Kind::Call { .. } => PushWindow {
                        begin: ctx.sd.push_window.0,
                        end: ctx.sd.push_window.1,
                    },
                };
                let r = match &mut var.kind {
                    Kind::Plain { program, .. } => program.emit(&vs.specialization, window, profile),
                    Kind::Call { call, .. } => call.emit(vlink, &vs.specialization, window, profile),
                };
                var.emitted.insert(h);
                match r {
                    Ok(m) => {
                        vmodule = format!("{:016x}", m.module_id);
                        if ctx.base_late {
                            let a = self.table.entry(ctx.sd.code_hash).or_default();
                            a.ids.insert(m.module_id);
                            if let Some(id) = ctx.base_module
                                && let Ok(ix) = ctx.programs.store().find_module(id)
                                && let Ok(bm) = ctx.programs.store().load_module(ix)
                            {
                                a.words.0 += bm.spirv().len() as u64;
                                a.words.1 += m.spirv.len() as u64;
                            }
                        }
                        emit = "ok".into();
                        if let Some(dir) = ctx.spirv_dir {
                            let path = dir.join(format!("{:016x}-{:016x}-f{flags}.spv", ctx.sd.code_hash, m.module_id));
                            let bytes: Vec<u8> = m.spirv.iter().flat_map(|w| w.to_le_bytes()).collect();
                            emit = if std::fs::write(&path, bytes).is_ok() { "written".into() } else { "write-failed".into() };
                            if let Some(id) = ctx.base_module
                                && let Ok(ix) = ctx.programs.store().find_module(id)
                                && let Ok(bm) = ctx.programs.store().load_module(ix)
                            {
                                let bp = dir.join(format!("base-{:016x}-{id:016x}.spv", ctx.sd.code_hash));
                                if !bp.exists() {
                                    let b: Vec<u8> = bm.spirv().iter().flat_map(|w| w.to_le_bytes()).collect();
                                    let _ = std::fs::write(&bp, b);
                                }
                            }
                        }
                    }
                    Err(e) => {
                        emit = format!("emit-failed:{}", e.replace(['\t', '\n'], " ").chars().take(160).collect::<String>());
                    }
                }
            }
            let vd: Vec<u64> = vl.iter().copied().filter(|&x| ctx.dirty_before.overlaps(x, 4)).collect();
            let vtag: HashMap<u64, Tag> = vt
                .iter()
                .map(|&(ad, k, _)| (ad, if k == 1 { Tag::Forwarded } else { Tag::BranchOnly }))
                .collect();
            let mut vchanged = 0u32;
            let mut classes = 0u8;
            for &ad in vd.iter().take(ctx.max_loads) {
                let mut cur = [0u8; 4];
                if !map.read(ad, &mut cur) {
                    continue;
                }
                let v = u32::from_le_bytes(cur);
                if on_wb(ad) && late.dword(ad).is_some_and(|l| l != v) {
                    vchanged += 1;
                }
                let mut effects = Vec::new();
                let mut lf = BTreeSet::new();
                for nv in [v.wrapping_add(1), if v != 0 { 0 } else { 0x7fff }, !v] {
                    map.write(ad, &nv.to_le_bytes());
                    effects.push(match Self::vwalk(var, s, ctx) {
                        Some((alt, al, _, lk)) => {
                            let mut e = diff(&vs, &vl, &alt, &al, ad, &mut lf);
                            if lk != vlink {
                                e.0 |= Effect::LINK;
                            }
                            e
                        }
                        None => Effect(Effect::FAIL),
                    });
                    *walks += 1;
                    map.write(ad, &cur);
                }
                classes |= classify(vtag.get(&ad).copied().unwrap_or_default(), &effects).bit();
            }
            // Late walk: every dirty load on a write-back page at its capture-end value, path
            // changes followed (as for the base walk).
            let mut saved: Vec<(u64, [u8; 4])> = Vec::new();
            let mut seen: HashSet<u64> = HashSet::new();
            let mut loads = vl.clone();
            let mut last: Option<(ResolvedStage, u64)> = None;
            let mut late_failed = false;
            for _ in 0..4 {
                let mut changed = false;
                for &x in &loads {
                    if !seen.insert(x) || !ctx.dirty_before.overlaps(x, 4) || !on_wb(x) {
                        continue;
                    }
                    let mut c = [0u8; 4];
                    if !map.read(x, &mut c) {
                        continue;
                    }
                    if let Some(l) = late.dword(x)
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
                match Self::vwalk(var, s, ctx) {
                    Some((s2, l2, _, lk)) => {
                        *walks += 1;
                        loads = l2;
                        last = Some((s2, lk));
                    }
                    None => {
                        late_failed = true;
                        break;
                    }
                }
            }
            for &(x, c) in saved.iter().rev() {
                map.write(x, &c);
            }
            let (late_differs, late_spec, late_link) = match (&last, late_failed) {
                (_, true) => (true, true, true),
                (Some((l, lk)), _) => (!same_core(l, &vs), l.specialization != vs.specialization, *lk != vlink),
                (None, _) => (false, false, false),
            };
            if ctx.base_late {
                let a = self.table.entry(ctx.sd.code_hash).or_default();
                a.kind = ctx.kind;
                a.call = ctx.live_call;
                a.late += 1;
                a.walk_independent += u32::from(!late_differs);
                a.module_independent += u32::from(!late_spec && !late_link);
                a.classes |= classes;
            }
            let projection = psvi_gpudep::spec_projection_detail(&ctx.base.specialization, &vs.specialization)
                .unwrap_or("undecodable");
            let lib_projection = match &mut var.kind {
                Kind::Plain {
                    raw_plan,
                    base_plan,
                    index,
                    ..
                } => {
                    let raw = self.raw.as_ref();
                    let bp = base_plan.get_or_insert_with(|| {
                        raw.and_then(|rc| rc.translate(*index, 0, profile).ok())
                            .and_then(|p| p.plan().ok())
                    });
                    match bp {
                        None => "no-base".to_string(),
                        Some(bp) => match raw_plan.project_from(bp, &ctx.base.specialization) {
                            Ok(p) if p == vs.specialization => "equal".into(),
                            Ok(p) => format!("differs:{}", psvi_gpudep::spec_field_diff(&p, &vs.specialization)),
                            Err(e) => format!("failed:{}", e.replace(['\t', '\n'], " ").chars().take(80).collect::<String>()),
                        },
                    }
                }
                Kind::Call { .. } => "call".into(),
            };
            format!(
                "{}\t{}\t{}\t{vchanged}\t{}\t{}\t{}\t{}\t{}\t{}\t{vlink:016x}\t{emit}\t{projection}\t{lib_projection}\t{vmodule}",
                vl.len(),
                vd.len(),
                vd.iter().filter(|&&x| on_wb(x)).count(),
                class_letters(classes),
                u8::from(late_differs),
                u8::from(late_spec),
                u8::from(late_link),
                vs.buffers.len(),
                vs.flat_srt.len(),
            )
        }

        /// Op trace: the variant's walk (stage, load set, link id) and its emitted module (id or
        /// error; SPIR-V written to the spirv dir when set).
        pub fn probe(
            &mut self,
            s: &mut WalkScratch,
            ctx: &Ctx<'_, '_>,
        ) -> Result<(ResolvedStage, Vec<u64>, u64, String), String> {
            if !self.cache.contains_key(&ctx.key_hash) {
                let v = self.make(ctx);
                if let Err(e) = &v {
                    *self.failures.entry(e.clone()).or_default() += 1;
                }
                self.cache.insert(ctx.key_hash, v.ok());
            }
            let (flags, profile) = (self.flags, self.profile);
            let Some(Some(var)) = self.cache.get_mut(&ctx.key_hash) else {
                return Err("no-variant".into());
            };
            let (vs, vl, _, vlink) = Self::vwalk(var, s, ctx).ok_or("variant walk failed")?;
            let window = match &var.kind {
                Kind::Plain { window, .. } => *window,
                Kind::Call { .. } => PushWindow {
                    begin: ctx.sd.push_window.0,
                    end: ctx.sd.push_window.1,
                },
            };
            let r = match &mut var.kind {
                Kind::Plain { program, .. } => program.emit(&vs.specialization, window, profile),
                Kind::Call { call, .. } => call.emit(vlink, &vs.specialization, window, profile),
            };
            let m = match r {
                Ok(m) => {
                    if let Some(dir) = ctx.spirv_dir {
                        let path = dir.join(format!("{:016x}-{:016x}-f{flags}.spv", ctx.sd.code_hash, m.module_id));
                        let bytes: Vec<u8> = m.spirv.iter().flat_map(|w| w.to_le_bytes()).collect();
                        let _ = std::fs::write(&path, bytes);
                    }
                    format!("{:016x}", m.module_id)
                }
                Err(e) => format!("emit-failed:{}", e.replace(['\t', '\n'], " ").chars().take(120).collect::<String>()),
            };
            Ok((vs, vl, vlink, m))
        }
    }
}

/// Class (a) plan facts ([`psvi_gpudep::ForwardCopy`]) of the base walks, with an exactness check:
/// every copied word equals the guest dword at its address at release.
#[cfg(feature = "variants")]
mod fwd {
    use super::*;
    use psvi_gpudep::raw::{RawStore, plan_forwarded_words};
    use psvi_gpudep::{ForwardRefusal, forward_copies};
    use std::path::Path;

    pub struct Facts {
        store: Option<RawStore>,
        words: HashMap<usize, Vec<u32>>,
        slots: HashMap<u64, Vec<u32>>,
        rows: Vec<String>,
        /// tags, copies, not-in-plan, host-read, value mismatches, changed loads covered by copies,
        /// changed loads in total, stages with copies.
        pub n: [u64; 8],
    }

    impl Facts {
        pub fn new(sp: &Path) -> Result<Self, String> {
            let dir = if sp.is_file() { sp.parent().map(Path::to_path_buf).unwrap_or_default() } else { sp.to_path_buf() };
            let store = std::fs::read_dir(&dir)
                .ok()
                .and_then(|d| d.flatten().map(|e| e.path()).find(|p| p.extension().is_some_and(|x| x == "shaders")))
                .and_then(|p| RawStore::open(&p).ok());
            Ok(Self { store, words: HashMap::new(), slots: HashMap::new(), rows: Vec::new(), n: [0; 8] })
        }

        #[allow(clippy::too_many_arguments)]
        pub fn stage(
            &mut self,
            set: &str,
            frame: u32,
            op: u32,
            program: u64,
            plan: &Arc<Plan>,
            module: Option<u64>,
            base: &ResolvedStage,
            tags: &[(u64, u32, u32)],
            map: &GuestMap<'_>,
            writers: &Writers,
            changed: &HashSet<u64>,
            index: u32,
        ) {
            let fw: Vec<(u64, u32)> = tags.iter().filter(|t| t.1 == 1).map(|t| (t.0, t.2)).collect();
            self.n[6] += changed.len() as u64;
            if fw.is_empty() {
                return;
            }
            self.n[0] += fw.len() as u64;
            let words = self
                .words
                .entry(Arc::as_ptr(plan) as usize)
                .or_insert_with(|| plan_forwarded_words(plan).unwrap_or_default());
            let store = self.store.as_ref();
            let slots = match module {
                Some(m) => self.slots.entry(m).or_insert_with(|| store.and_then(|s| s.host_slots(m)).unwrap_or_default()),
                None => &mut Vec::new(),
            };
            let (copies, refused) = forward_copies(&fw, words, slots, |a| writers.find(a).map(|w| w.0));
            for (_, r) in &refused {
                match r {
                    ForwardRefusal::NotInPlan => self.n[2] += 1,
                    ForwardRefusal::HostRead => self.n[3] += 1,
                }
            }
            if !copies.is_empty() {
                self.n[7] += 1;
            }
            for c in &copies {
                self.n[1] += 1;
                let mut b = [0u8; 4];
                let guest = map.read(c.address, &mut b).then(|| u32::from_le_bytes(b));
                let flat = base.flat_srt.get(c.flat_word as usize).copied();
                let exact = guest.is_some() && guest == flat;
                if !exact {
                    self.n[4] += 1;
                }
                if changed.contains(&c.address) {
                    self.n[5] += 1;
                }
                let p = writers.find(c.address);
                self.rows.push(format!(
                    "{set}\t{frame}\t{op}\t{program:016x}\t{}\t{:#x}\t{}\t{}\t{}\t{}",
                    c.flat_word,
                    c.address,
                    p.map_or("-".to_string(), |p| format!("{}:{:016x}:{}", index - p.0, p.1, p.2)),
                    u8::from(exact),
                    u8::from(changed.contains(&c.address)),
                    refused.len()
                ));
            }
        }

        pub fn write(&self, p: &Path) -> std::io::Result<()> {
            let mut f = std::fs::File::create(p)?;
            writeln!(f, "set\tframe\top\tprogram\tflat_word\taddress\tproducer(dist:prog:kind)\texact\tchanged\trefused_in_stage")?;
            for r in &self.rows {
                writeln!(f, "{r}")?;
            }
            Ok(())
        }

        pub fn summary(&self) -> String {
            let n = &self.n;
            format!(
                "forward facts: {} forwarded tags, {} GPU copies in {} stages (refused: {} not in plan, {} host-read), {} copies whose word differs from the guest dword, {} of {} late-changed dirty loads are copied words",
                n[0], n[1], n[7], n[2], n[3], n[4], n[5], n[6]
            )
        }
    }
}

/// Call-program cases: kyty_shader_call_link_emit (from the link's function code, no memory)
/// against the live path (kyty_shader_call_program_emit after a link), resolve's module id and the
/// oracle's; one SPIR-V file per distinct module and a case file for the C test.
#[cfg(feature = "variants")]
mod ccase {
    use super::*;
    use psvi_gpudep::raw::RawCall;
    use psvi_resolve::derive::ShaderMapping;
    use psvi_shader::{HostProfile, PushWindow};
    use std::path::Path;

    /// A call program (flags 0), its code and input-info bytes.
    type CallInputs = (RawCall, Vec<u32>, Vec<u8>);

    pub struct Cases {
        dir: PathBuf,
        profile: HostProfile,
        maps: HashMap<u64, ShaderMapping>,
        calls: HashMap<u64, Option<CallInputs>>,
        seen: HashSet<(u64, u64)>,
        lines: Vec<String>,
        /// stages, links failed, emits failed, live == link_emit (id+SPIR-V), id == resolve's,
        /// id == oracle's (of stages with an oracle module), stages with an oracle module, spec == resolve walk.
        pub n: [u64; 8],
        /// Unstored modules: stages, not made, id == resolve's, id == oracle's, distinct.
        pub u: [u64; 5],
        /// Stages without a stored program: stages, not made, made, id == key formula, distinct.
        pub p: [u64; 5],
        fails: BTreeMap<String, usize>,
    }

    fn hex32(v: &[u32]) -> String {
        if v.is_empty() {
            return "-".into();
        }
        v.iter().map(|w| format!("{w:08x}")).collect::<Vec<_>>().join(",")
    }

    fn hex8(v: &[u8]) -> String {
        if v.is_empty() {
            return "-".into();
        }
        v.iter().map(|b| format!("{b:02x}")).collect()
    }

    impl Cases {
        pub fn new(dir: &Path, profile: HostProfile, registry: &Registry) -> Result<Self, String> {
            std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
            Ok(Self {
                dir: dir.to_path_buf(),
                profile,
                maps: registry.maps.clone(),
                calls: HashMap::new(),
                seen: HashSet::new(),
                lines: Vec::new(),
                n: [0; 8],
                u: [0; 5],
                p: [0; 5],
                fails: BTreeMap::new(),
            })
        }

        fn fail(&mut self, e: String) {
            *self.fails.entry(e.chars().take(140).collect()).or_default() += 1;
        }

        #[allow(clippy::too_many_arguments)]
        pub fn stage(
            &mut self,
            s: &mut WalkScratch,
            map: &GuestMap<'_>,
            all: &Arc<[AtomicU16]>,
            case: &Case<'_>,
            sd: &derive::StageDesc,
            r: &ResolvedStage,
            oracle_module: Option<u64>,
            set: &str,
            frame: u32,
            op: u32,
        ) {
            self.n[0] += 1;
            let profile = self.profile;
            let key = case.key.packed_hash();
            if !self.calls.contains_key(&key) {
                let made = (|| -> Option<CallInputs> {
                    let cf = sd.compute?;
                    let m = self.maps.get(&sd.code_addr)?;
                    let code = derive::code_words(m, &MapReader(map))?;
                    let fields = psvi_shader::ComputeInputFields {
                        threads_num: cf.threads_num,
                        lds_size_dwords: cf.lds_size_dwords,
                        scratch_size_dwords: cf.scratch_size_dwords,
                        host_subgroup_size: cf.host_subgroup_size,
                        wave_size: cf.wave_size,
                        workgroup_counts: cf.workgroup_counts,
                        indirect_args_address: cf.indirect_args_address,
                        thread_ids_num: cf.thread_ids_num as i32,
                        workgroup_register: cf.workgroup_register as i32,
                        float_mode: cf.float_mode as u8,
                        group_id: cf.group_id.map(|g| g as u8),
                        dispatch_thread_dimensions: u8::from(cf.dispatch_thread_dimensions),
                        lds_storage: u8::from(cf.lds_storage),
                        tg_size_en: u8::from(cf.tg_size_en),
                        ..Default::default()
                    };
                    let info = psvi_shader::compute_input_info(&fields).ok()?;
                    let input = psvi_shader::TranslateInput {
                        stage: sd.stage,
                        code: &code,
                        back_code: &[],
                        input_info: &info,
                        user_data: &sd.user_data,
                        user_data_count: sd.user_data.len() as u32,
                        user_data_base: 0,
                        wave_size: sd.wave_size,
                        shader_hash: sd.code_hash,
                        static_state: &case.key.static_state,
                    };
                    let call = RawCall::new(&input, 0, profile).ok()?;
                    Some((call, code, info))
                })();
                self.calls.insert(key, made);
            }
            let Some(Some((call, code, info))) = self.calls.get_mut(&key) else {
                self.n[1] += 1;
                return;
            };
            let reader = MapReader(map);
            let load = |x| map.guard_load(x);
            let link = match WalkerGuard::scoped(all.clone(), &load, || call.link(&sd.user_data, sd.code_addr, &reader)) {
                Ok(Ok(l)) => l,
                _ => {
                    self.n[1] += 1;
                    return;
                }
            };
            let Ok(plan) = link.plan.to_plan().map(Arc::new) else {
                self.n[1] += 1;
                return;
            };
            let c2 = Case { plan: &plan, ..*case };
            let Some((w, _, _)) = walk(s, map, all, &c2) else {
                self.n[1] += 1;
                return;
            };
            if w.specialization == r.specialization {
                self.n[7] += 1;
            }
            let window = PushWindow {
                begin: sd.push_window.0,
                end: sd.push_window.1,
            };
            let live = call.emit(link.link_id, &w.specialization, window, profile);
            let input = psvi_shader::TranslateInput {
                stage: sd.stage,
                code,
                back_code: &[],
                input_info: info,
                user_data: &sd.user_data,
                user_data_count: sd.user_data.len() as u32,
                user_data_base: 0,
                wave_size: sd.wave_size,
                shader_hash: sd.code_hash,
                static_state: &case.key.static_state,
            };
            let off = psvi_shader::call_link_emit(&input, 0, profile, &link.function_code, &[], &w.specialization, window, false);
            let (live, off) = match (live, off) {
                (Ok(l), Ok((m, _))) => (l, m),
                (Err(e), _) => {
                    self.n[2] += 1;
                    self.fail(format!("live emit: {e}"));
                    return;
                }
                (_, Err(e)) => {
                    self.n[2] += 1;
                    self.fail(format!("call_link_emit: {e}"));
                    return;
                }
            };
            let oid = off.info().map_or(0, |i| i.module_id);
            let same = live.module_id == oid && live.spirv.as_slice() == off.spirv();
            if same {
                self.n[3] += 1;
            }
            if r.module_id == Some(oid) {
                self.n[4] += 1;
            }
            if let Some(o) = oracle_module {
                self.n[6] += 1;
                if o == oid {
                    self.n[5] += 1;
                }
            }
            if self.seen.insert((sd.code_hash, oid)) {
                let bytes: Vec<u8> = off.spirv().iter().flat_map(|w| w.to_le_bytes()).collect();
                let _ = std::fs::write(self.dir.join(format!("{:016x}_{oid:016x}.spv", sd.code_hash)), &bytes);
                self.lines.push(format!(
                    "{set}\t{frame}\t{op}\t{}\t{:016x}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{oid:016x}\t{:016x}\t{:016x}\t{}",
                    sd.stage,
                    sd.code_hash,
                    sd.wave_size,
                    hex32(code),
                    hex32(&sd.user_data),
                    hex32(&case.key.static_state),
                    hex8(info),
                    hex32(&link.function_code),
                    hex8(&w.specialization),
                    format_args!("{}:{}", window.begin, window.end),
                    r.module_id.unwrap_or(0),
                    oracle_module.unwrap_or(0),
                    xxh(&bytes) as u32 as u64 | ((u64::from(same)) << 63),
                ));
            }
        }

        /// A stage whose module the store lacks (e.g. an indirect dispatch whose thread dimensions
        /// stay in GPU memory: its key holds the argument address and the reference never compiled
        /// it): kyty_shader_translate + kyty_shader_emit from the stage inputs must give resolve's id.
        pub fn unstored(
            &mut self,
            map: &GuestMap<'_>,
            case: &Case<'_>,
            sd: &derive::StageDesc,
            r: &ResolvedStage,
            id: u64,
            oracle_module: Option<u64>,
        ) {
            self.u[0] += 1;
            let Some(cf) = sd.compute else {
                self.u[1] += 1;
                return;
            };
            let made = (|| -> Result<(u64, Vec<u32>), String> {
                let m = self.maps.get(&sd.code_addr).ok_or("no mapping")?;
                let code = derive::code_words(m, &MapReader(map)).ok_or("code unreadable")?;
                let fields = psvi_shader::ComputeInputFields {
                    threads_num: cf.threads_num,
                    lds_size_dwords: cf.lds_size_dwords,
                    scratch_size_dwords: cf.scratch_size_dwords,
                    host_subgroup_size: cf.host_subgroup_size,
                    wave_size: cf.wave_size,
                    workgroup_counts: cf.workgroup_counts,
                    indirect_args_address: cf.indirect_args_address,
                    thread_ids_num: cf.thread_ids_num as i32,
                    workgroup_register: cf.workgroup_register as i32,
                    float_mode: cf.float_mode as u8,
                    group_id: cf.group_id.map(|g| g as u8),
                    dispatch_thread_dimensions: u8::from(cf.dispatch_thread_dimensions),
                    lds_storage: u8::from(cf.lds_storage),
                    tg_size_en: u8::from(cf.tg_size_en),
                    ..Default::default()
                };
                let info = psvi_shader::compute_input_info(&fields).map_err(|e| e.to_string())?;
                let input = psvi_shader::TranslateInput {
                    stage: sd.stage,
                    code: &code,
                    back_code: &[],
                    input_info: &info,
                    user_data: &sd.user_data,
                    user_data_count: sd.user_data.len() as u32,
                    user_data_base: 0,
                    wave_size: sd.wave_size,
                    shader_hash: sd.code_hash,
                    static_state: &case.key.static_state,
                };
                let p = psvi_shader::translate(&input, self.profile).map_err(|e| e.to_string())?;
                let window = PushWindow {
                    begin: sd.push_window.0,
                    end: sd.push_window.1,
                };
                let m = p.emit(&r.specialization, window, self.profile).map_err(|e| e.to_string())?;
                Ok((m.info().map_or(0, |i| i.module_id), m.spirv().to_vec()))
            })();
            match made {
                Ok((mid, spirv)) => {
                    if mid == id {
                        self.u[2] += 1;
                    }
                    if oracle_module.is_some_and(|o| o == mid) {
                        self.u[3] += 1;
                    }
                    if self.seen.insert((sd.code_hash, mid)) {
                        let bytes: Vec<u8> = spirv.iter().flat_map(|w| w.to_le_bytes()).collect();
                        let _ = std::fs::write(self.dir.join(format!("u_{:016x}_{mid:016x}.spv", sd.code_hash)), &bytes);
                        self.u[4] += 1;
                    }
                }
                Err(e) => {
                    self.u[1] += 1;
                    self.fail(format!("unstored: {e}"));
                }
            }
        }

        /// A stage without a stored program (e.g. an indirect dispatch whose thread dimensions stay
        /// on the GPU: the key carries the argument address): kyty_shader_translate from the stage
        /// inputs, walk of that plan, kyty_shader_emit; the emitted id must be the key's formula.
        pub fn noprogram(
            &mut self,
            s: &mut WalkScratch,
            map: &GuestMap<'_>,
            all: &Arc<[AtomicU16]>,
            key: &ProgramKey,
            heap: &[HeapAnswer],
            sd: &derive::StageDesc,
        ) {
            self.p[0] += 1;
            let Some(cf) = sd.compute else {
                self.p[1] += 1;
                return;
            };
            let made = (|| -> Result<(u64, u64), String> {
                let m = self.maps.get(&sd.code_addr).ok_or("no mapping")?;
                let code = derive::code_words(m, &MapReader(map)).ok_or("code unreadable")?;
                let fields = psvi_shader::ComputeInputFields {
                    threads_num: cf.threads_num,
                    lds_size_dwords: cf.lds_size_dwords,
                    scratch_size_dwords: cf.scratch_size_dwords,
                    host_subgroup_size: cf.host_subgroup_size,
                    wave_size: cf.wave_size,
                    workgroup_counts: cf.workgroup_counts,
                    indirect_args_address: cf.indirect_args_address,
                    thread_ids_num: cf.thread_ids_num as i32,
                    workgroup_register: cf.workgroup_register as i32,
                    float_mode: cf.float_mode as u8,
                    group_id: cf.group_id.map(|g| g as u8),
                    dispatch_thread_dimensions: u8::from(cf.dispatch_thread_dimensions),
                    lds_storage: u8::from(cf.lds_storage),
                    tg_size_en: u8::from(cf.tg_size_en),
                    ..Default::default()
                };
                let info = psvi_shader::compute_input_info(&fields).map_err(|e| e.to_string())?;
                let input = psvi_shader::TranslateInput {
                    stage: sd.stage,
                    code: &code,
                    back_code: &[],
                    input_info: &info,
                    user_data: &sd.user_data,
                    user_data_count: sd.user_data.len() as u32,
                    user_data_base: 0,
                    wave_size: sd.wave_size,
                    shader_hash: sd.code_hash,
                    static_state: &key.static_state,
                };
                let p = psvi_shader::translate(&input, self.profile).map_err(|e| e.to_string())?;
                let plan = Arc::new(p.plan().map_err(|e| e.to_string())?);
                let c = Case {
                    plan: &plan,
                    key,
                    user_data: &sd.user_data,
                    shader_base: sd.code_addr,
                    workgroup_counts: sd.workgroup_counts,
                    indirect_args: sd.indirect_args,
                    heap,
                };
                let (w, _, _) = walk(s, map, all, &c).ok_or("walk failed")?;
                let window = PushWindow {
                    begin: sd.push_window.0,
                    end: sd.push_window.1,
                };
                let m = p.emit(&w.specialization, window, self.profile).map_err(|e| e.to_string())?;
                let info = m.info().map_err(|e| e.to_string())?;
                let formula = key.module_id(info.push_data_start_dword, &w.specialization).map_err(|e| e.to_string())?;
                if self.seen.insert((sd.code_hash, info.module_id)) {
                    let bytes: Vec<u8> = m.spirv().iter().flat_map(|w| w.to_le_bytes()).collect();
                    let _ = std::fs::write(self.dir.join(format!("p_{:016x}_{:016x}.spv", sd.code_hash, info.module_id)), &bytes);
                    self.p[4] += 1;
                }
                Ok((info.module_id, formula))
            })();
            match made {
                Ok((id, formula)) => {
                    self.p[2] += 1;
                    if id == formula {
                        self.p[3] += 1;
                    }
                }
                Err(e) => {
                    self.p[1] += 1;
                    self.fail(format!("no program: {e}"));
                }
            }
        }

        pub fn finish(&self) -> std::io::Result<()> {
            let p = &self.p;
            eprintln!(
                "stages without a stored program: {} (compute), {} not made, {} translated+walked+emitted, id == key formula {}, {} distinct modules",
                p[0], p[1], p[2], p[3], p[4]
            );
            let u = &self.u;
            eprintln!(
                "unstored modules: {} stages, {} not made (graphics or error), id == resolve's {}, id == oracle's {}, {} distinct",
                u[0], u[1], u[2], u[3], u[4]
            );
            let mut f = std::fs::File::create(self.dir.join("cases.tsv"))?;
            writeln!(f, "set\tframe\top\tstage\thash\twave\tcode\tuser_data\tstatic_state\tinput_info\tfunction_code\tspecialization\twindow\tmodule_id\tresolve_id\toracle_id\tspirv_fnv(bit63=live equal)")?;
            for l in &self.lines {
                writeln!(f, "{l}")?;
            }
            let n = &self.n;
            eprintln!(
                "call cases: {} stages, {} link/walk failed, {} emit failed; call_link_emit == live link+emit {}; id == resolve's {}; id == oracle's {} of {} with an oracle module; link walk spec == resolve walk {}; {} distinct modules",
                n[0], n[1], n[2], n[3], n[4], n[5], n[6], n[7], self.lines.len()
            );
            for (e, k) in &self.fails {
                eprintln!("call case failure: {k}x {e}");
            }
            Ok(())
        }
    }
}
