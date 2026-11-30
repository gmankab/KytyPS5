//! Scan + resolve up to the ops of one pass (the one adapter to psvi-scan / psvi-resolve).
//!
//! Inputs, all PSVI's own: `psvi-scan` over the capture's intake events (ops in publish order,
//! state snapshots, user data), the capture's shader registrations, guest memory through
//! `psvi-guestmap` (mapped at guest addresses, advanced with the capture-replay pacing the
//! resolve parity harness uses), programs from the shader store. The oracle is used only to
//! find which scan ops form the golden pass (oracle ordinal -> packet address, matched to scan
//! ops by packet address and occurrence order, the same identity rule as psvi-resolve's harness).

use std::collections::{HashMap, VecDeque};
use std::sync::Arc;

use psvi_capture::Capture;
use psvi_guestmap::GuestMap;
use psvi_imageheap::mirror::{Mirror, TableSource};
use psvi_imageheap::{Packet, SerialSource};
use psvi_ir::{Op, SnapshotId, UserDataRef};
use psvi_resolve::chain::{self, CpWrite};
use psvi_resolve::output::ResolvedOp;
use psvi_resolve::programs::Programs;
use psvi_resolve::regs::{RegFile, SnapshotStore};
use psvi_resolve::resolve::MapReader;
use psvi_resolve::run::{Registry, late_ordinal, memory_waits};
use psvi_resolve::stage::{OpInput, ResolveStage};
use psvi_shader::{ImageHeapRequest, WalkInput, WalkScratch, WalkerGuard};

use crate::Error;

/// One scan op kept for resolve.
#[derive(Clone, Debug)]
struct ScanOp {
    frame: Option<u32>,
    queue: u32,
    call: u32,
    op: Op,
    snapshot: SnapshotId,
    ud_start: usize,
    ud: UserDataRef,
}

/// One resolved op of the pass.
pub struct PassOp {
    /// Oracle ordinal (golden pass identity).
    pub ordinal: u64,
    /// Index in the scan's publish order (draws/dispatches only).
    pub scan_index: usize,
    pub op: Op,
    /// The register file of the op's state snapshot (scan output).
    pub regs: Option<Arc<RegFile>>,
    /// `None`: resolve returned a zero-work op.
    pub resolved: Option<ResolvedOp>,
    /// The op in resolve's contract form (a one-op segment: bindings, accesses, render
    /// targets, draw state).
    pub contract: Option<psvi_ir::resolved::ResolvedSegment>,
    pub derive_error: Option<String>,
    /// Per stage: (slot, walk error) for stages whose walk failed or had no program.
    pub stage_errors: Vec<(u8, String)>,
    /// CPU time of `resolve_op` for this op (walks included), ns.
    pub resolve_ns: u64,
    /// Mesh launch info of a primitive-shader (mesh) vertex stage.
    pub mesh: Option<MeshLaunch>,
    /// PA_CL_CLIP_CNTL user clip plane mask of the last vertex stage (0: none).
    pub user_clip_planes: u32,
    /// Image-heap acquisitions of the op's stages (requests answered by the heap mirror).
    pub heap_requests: Vec<ImageHeapRequest>,
    /// Dispatches the translator proved to be a uniform buffer fill: (V# base, V# bytes, value
    /// dword) of the filled buffer (the reference turns them into a guest-memory fill, which
    /// also replaces the contents of any image in that memory: renderCompute.cpp:112-236).
    pub uniform_fill: Option<(u64, u64, u32)>,
    /// The release-time walk was GPU-dependent: resolved again over late memory.
    pub late: bool,
    /// ... and the late result differs (modules or bindings): late-memory assisted.
    pub late_changed: bool,
    /// The memory point (release, frame end, capture end) was chosen by the reference's module
    /// (oracle-assisted).
    pub late_oracle_pick: bool,
    /// Call-program modules emitted live for this op (`crate::live`), one per stage.
    pub live: Vec<crate::live::LiveModule>,
    /// Indirect thread-dimension dispatch: the guest address of its three argument dwords (thread
    /// counts), read when the op executes (command-processor semantics); the op is resolved as
    /// the direct variant.
    pub cp_read_args: Option<u64>,
    /// Capture call of the op's submission (its release-time memory).
    pub call: u32,
    /// Guest addresses (dword aligned) the op's final walks loaded (`--gpu-resolve` only).
    pub loads: Vec<u64>,
    /// The walk ran on words the run's own GPU produced (`--gpu-resolve`).
    pub run_data: bool,
}

/// The image heap during the drive: the mirror answers every heap acquisition again (a re-walk
/// of the stage with the mirror as source), so the flattened SRT carries the slot-word device
/// addresses of the mirror's arena instead of resolve's placeholder, and the table follows the
/// pages the capture and the command processor write. `batch_of(ordinal)`: the batch an op's
/// slot changes belong to (monotonic; the harness uses one batch per chain pass).
pub struct HeapDrive<'m> {
    pub mirror: &'m std::sync::Mutex<Mirror>,
    pub batch_of: &'m dyn Fn(u64) -> u64,
}

struct Tables<'a, 'c>(&'a GuestMap<'c>);
impl TableSource for Tables<'_, '_> {
    fn mapped(&self, a: u64, n: u64) -> bool {
        n == 0 || (self.0.contains(a) && self.0.contains(a + n - 1))
    }
    fn read(&self, a: u64, out: &mut [u32]) -> bool {
        self.0.read_dwords(a, out)
    }
}

/// Resolve's placeholder slot address in the flattened SRT (`psvi_resolve::heap::FAKE_SLOTS`).
const FAKE_SLOTS_HI: u32 = (psvi_resolve::heap::FAKE_SLOTS >> 32) as u32;
const FAKE_SLOTS_LO: u32 = psvi_resolve::heap::FAKE_SLOTS as u32;

/// Feeds a range of written guest memory to the mirror (page runs merged).
fn heap_written(h: &HeapDrive<'_>, map: &GuestMap<'_>, pages: &[u64]) {
    let Ok(mut m) = h.mirror.lock() else { return };
    let t = Tables(map);
    let mut k = 0;
    while k < pages.len() {
        let mut e = k + 1;
        while e < pages.len() && pages[e] == pages[e - 1] + 4096 {
            e += 1;
        }
        m.apply_written(pages[k]..pages[e - 1] + 4096, &t);
        k = e;
    }
}

/// The mesh launch fields of the translator's `ShaderMeshInputInfo` (what the reference's
/// renderDraw.cpp:1391-1433 and the mesh push dwords use).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MeshLaunch {
    pub input_primitive: u32,
    pub primitives_per_group: u32,
    pub fast_launch: bool,
    /// The draw takes its parameters from a block a compute pass wrote (indirect mesh path).
    pub indirect_buffer: bool,
}

impl MeshLaunch {
    pub fn input_primitive_size(&self) -> u32 {
        match self.input_primitive {
            1 => 1, // point list
            2 => 2, // line list
            _ => 3,
        }
    }
    pub fn input_primitive_step(&self) -> u32 {
        match self.input_primitive {
            5 | 6 => 1, // tri fan, tri strip
            _ => self.input_primitive_size(),
        }
    }
    pub fn input_primitive_count(&self, vertices: u32) -> u32 {
        let s = self.input_primitive_size();
        if vertices < s {
            0
        } else {
            (vertices - s) / self.input_primitive_step() + 1
        }
    }
    /// Mesh workgroups for `vertices` input vertices (indices).
    pub fn groups(&self, vertices: u32) -> u32 {
        let p = self.input_primitive_count(vertices);
        if p == 0 || self.primitives_per_group == 0 {
            0
        } else {
            (p - 1) / self.primitives_per_group + 1
        }
    }
}

/// Mesh launch info and user clip planes from a vertex stage's static key (the layout of
/// psvi-resolve's `derive::vertex_key`: 11 fixed words, 6 clip words when word 10 is set, then
/// the 15 mesh words when the first is non-zero). Adapter until the resolve contract carries
/// these fields (`DrawState`).
pub fn mesh_from_static_key(k: &[u32]) -> (Option<MeshLaunch>, u32) {
    let clip_planes = k.get(8).copied().unwrap_or(0);
    let indirect = k.get(9).copied().unwrap_or(0);
    let mut i = 11;
    if k.get(10).copied().unwrap_or(0) != 0 {
        i += 6;
    }
    if k.get(i).copied().unwrap_or(0) == 0 || k.len() < i + 15 {
        return (None, clip_planes);
    }
    let m = &k[i..i + 15];
    (
        Some(MeshLaunch {
            input_primitive: m[5],
            primitives_per_group: m[7],
            fast_launch: m[12] != 0,
            indirect_buffer: indirect & (1 << 17) != 0,
        }),
        clip_planes,
    )
}

/// One line comparing the production (indirect-argument) result of an indirect thread-dimension
/// dispatch with the reference's way (CPU-read arguments, direct dispatch): module ids, the
/// static-state words that differ, and whether specialization, buffers, images, samplers and
/// flattened SRT are equal.
fn indirect_proof_line(
    ord: u64,
    ind: &psvi_resolve::stage::OpOutcome,
    dir: &psvi_resolve::stage::OpOutcome,
    reference: &[u64],
) -> String {
    let mut parts = Vec::new();
    for a in &ind.stages {
        let Some(b) = dir.stages.iter().find(|s| s.desc.slot == a.desc.slot) else {
            parts.push(format!("slot {}: no direct stage", a.desc.slot));
            continue;
        };
        let mid = |o: &psvi_resolve::stage::OpOutcome| {
            o.op.as_ref()
                .and_then(|r| r.stages.iter().find(|s| s.slot == a.desc.slot))
                .and_then(|s| s.module_id)
                .unwrap_or(0)
        };
        let (mi, md) = (mid(ind), mid(dir));
        let r = reference.get(a.desc.slot as usize).copied().unwrap_or(0);
        let ks: Vec<String> = (0..a.key.static_state.len().max(b.key.static_state.len()))
            .filter(|&k| a.key.static_state.get(k) != b.key.static_state.get(k))
            .map(|k| {
                format!(
                    "{k}:{:#x}->{:#x}",
                    a.key.static_state.get(k).copied().unwrap_or(0),
                    b.key.static_state.get(k).copied().unwrap_or(0)
                )
            })
            .collect();
        let (wa, wb) = (
            a.walk.as_ref().and_then(|w| w.as_ref().ok()),
            b.walk.as_ref().and_then(|w| w.as_ref().ok()),
        );
        let same = |f: &dyn Fn(&psvi_resolve::resolve::ResolvedStage) -> String| match (wa, wb) {
            (Some(x), Some(y)) => {
                if f(x) == f(y) {
                    "="
                } else {
                    "DIFF"
                }
            }
            _ => "n/a",
        };
        let rops = |o: &psvi_resolve::stage::OpOutcome| {
            o.op.as_ref()
                .and_then(|r| r.stages.iter().find(|s| s.slot == a.desc.slot))
                .map(|s| {
                    (
                        format!("{:?}", s.buffers.iter().map(|b| (b.range.address, b.range.bytes, b.vsharp)).collect::<Vec<_>>()),
                        format!("{:?}", s.images.iter().map(|i| i.tsharp).collect::<Vec<_>>()),
                        format!("{:?}{:?}", s.samplers, s.flat_srt),
                        (s.workgroup_counts, s.indirect_args),
                    )
                })
        };
        let (ra, rb) = (rops(ind), rops(dir));
        let eq = |x: bool| if x { "=" } else { "DIFF" };
        parts.push(format!(
            "slot {}: indirect {mi:016x} (live call {}) / direct {md:016x} (live call {}) / reference {r:016x} [direct==reference: {}]; key words differing {:?}; specialization {}, bindings: buffers {}, images {}, samplers+flat SRT {}; dims indirect {:?} direct {:?}",
            a.desc.slot,
            a.live_call,
            b.live_call,
            md == r,
            ks,
            same(&|w| format!("{:?}", w.specialization)),
            eq(ra.as_ref().map(|x| &x.0) == rb.as_ref().map(|x| &x.0)),
            eq(ra.as_ref().map(|x| &x.1) == rb.as_ref().map(|x| &x.1)),
            eq(ra.as_ref().map(|x| &x.2) == rb.as_ref().map(|x| &x.2)),
            ra.as_ref().map(|x| x.3),
            rb.as_ref().map(|x| x.3),
        ));
    }
    format!("indirect proof: op {ord}: {}", parts.join("; "))
}

/// What the drive produced.
pub struct Driven<'c> {
    pub ops: Vec<PassOp>,
    /// Guest memory as of the last pass op (mapped at guest addresses).
    pub map: GuestMap<'c>,
    pub scan_ops: usize,
    pub resolved_before: usize,
    pub notes: Vec<String>,
    /// Image-heap packets, one per batch, in order (empty without a heap).
    pub heap_packets: Vec<Packet>,
    /// Memory as of each op: every guest page the capture's memory records or the command
    /// processor changed from the first pass op on, with its contents before the first change
    /// (ordinal 0) and after each change ((oracle ordinal of the first op that sees it,
    /// contents)). `map` holds the last version.
    pub versions: MemVersions,
    /// The command processor's memory writes (WRITE_DATA, RELEASE_MEM data, DMA_DATA) recorded
    /// in [`Self::versions`], in stream order. A version change they explain is a write in the
    /// stream, not the reference's GPU output written back to guest memory.
    pub cp_written: Vec<CpWritten>,
}

/// One command-processor write of [`Driven::cp_written`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CpWritten {
    /// Oracle ordinal of the first op that sees it (the version's ordinal).
    pub ordinal: u64,
    pub address: u64,
    pub bytes: u64,
    /// A copy whose source a shader wrote: the versioned bytes are the CPU-known source, not
    /// what the GPU copied.
    pub from_shader: bool,
    /// The bytes written (CPU-known: packet data, fill, copy of CPU-known memory), at most
    /// [`CP_DATA_MAX`]; empty for a copy of shader-written bytes or a larger write. A write can
    /// leave the CPU-side memory as it was (it held the same bytes) while the GPU's copy holds
    /// other ones: a version difference does not show it, these bytes do.
    pub data: Vec<u8>,
}

/// Largest command-processor write whose bytes [`CpWritten::data`] keeps.
pub const CP_DATA_MAX: u64 = 1 << 20;

/// Page -> versions (see [`Driven::versions`]).
pub type MemVersions = HashMap<u64, Vec<(u64, Box<[u8; 4096]>)>>;

/// Cap on the bytes kept in [`MemVersions`] (recording stops beyond it, noted).
const VERSION_BYTES_MAX: u64 = 2 << 30;

/// Records the contents of `page` before (`old`, when the page has no version yet) and after a
/// change seen first by op `ord`.
fn version_page(
    v: &mut MemVersions,
    bytes: &mut u64,
    page: u64,
    ord: u64,
    old: impl FnOnce() -> Option<Box<[u8; 4096]>>,
    new: Option<Box<[u8; 4096]>>,
) {
    let Some(new) = new else { return };
    let list = v.entry(page).or_default();
    if list.is_empty() {
        match old() {
            Some(o) => {
                list.push((0, o));
                *bytes += 4096;
            }
            None => {
                v.remove(&page);
                return;
            }
        }
    }
    let last = list.last().map(|l| (l.0, l.1 == new));
    match last {
        Some((_, true)) => {}
        Some((o, false)) if o == ord && list.len() > 1 => {
            if let Some(l) = list.last_mut() {
                l.1 = new;
            }
        }
        _ => {
            list.push((ord, new));
            *bytes += 4096;
        }
    }
}

fn read_page(map: &GuestMap<'_>, page: u64) -> Option<Box<[u8; 4096]>> {
    let mut b = Box::new([0u8; 4096]);
    map.read(page, &mut b[..]).then_some(b)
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

/// Scans the capture, then resolves the ops whose oracle ordinals are `want` (ascending), and
/// (with `resolve_prefix`) every earlier op of the same frame so the stage's persistent state
/// (GPU-written ranges, heap model) has seen them.
#[allow(clippy::too_many_arguments)]
pub fn drive<'c>(
    cap: &'c Capture,
    oracle_ops: &[psvi_oracle::OpRecord],
    want: std::ops::Range<u64>,
    programs: &Programs,
    resolve_prefix: bool,
    heap: Option<&HeapDrive<'_>>,
    late_memory: bool,
    run_words: Option<&HashMap<u64, Vec<(u64, u32)>>>,
) -> Result<Driven<'c>, Error> {
    drive_with(cap, oracle_ops, want, programs, resolve_prefix, heap, late_memory, run_words, None)
}

/// Interval set helpers (start -> end) for the newest-writer tracking.
fn iv_remove(m: &mut std::collections::BTreeMap<u64, u64>, lo: u64, hi: u64) {
    let hit: Vec<(u64, u64)> = m
        .range(..hi)
        .rev()
        .take_while(|(_, h)| **h > lo)
        .map(|(l, h)| (*l, *h))
        .collect();
    for (l, h) in hit {
        m.remove(&l);
        if l < lo {
            m.insert(l, lo);
        }
        if h > hi {
            m.insert(hi, h);
        }
    }
}
fn iv_insert(m: &mut std::collections::BTreeMap<u64, u64>, lo: u64, hi: u64) {
    let (mut lo, mut hi) = (lo, hi);
    let over: Vec<(u64, u64)> = m
        .range(..=hi)
        .rev()
        .take_while(|(_, h)| **h >= lo)
        .map(|(l, h)| (*l, *h))
        .collect();
    for (l, h) in over {
        m.remove(&l);
        lo = lo.min(l);
        hi = hi.max(h);
    }
    m.insert(lo, hi);
}
fn iv_hits(m: &std::collections::BTreeMap<u64, u64>, lo: u64, hi: u64) -> bool {
    m.range(..hi).next_back().is_some_and(|(_, &h)| h > lo)
}

/// [`drive`] with the reference's flattened SRTs: a GPU-dependent stage takes the walk (release
/// time or late memory) whose pointer-like words equal the reference's (oracle-assisted).
#[allow(clippy::too_many_arguments)]
pub fn drive_with<'c>(
    cap: &'c Capture,
    oracle_ops: &[psvi_oracle::OpRecord],
    want: std::ops::Range<u64>,
    programs: &Programs,
    resolve_prefix: bool,
    heap: Option<&HeapDrive<'_>>,
    late_memory: bool,
    run_words: Option<&HashMap<u64, Vec<(u64, u32)>>>,
    reference_srts: Option<&crate::srt::ReferenceSrts>,
) -> Result<Driven<'c>, Error> {
    drive_late(cap, oracle_ops, want, programs, resolve_prefix, heap, late_memory, run_words, reference_srts, None)
}

/// The reference's GPU-written words as late-memory points (isolation: golden per-pass buffer
/// records). Tried before the frame end, in order; the first point whose walk gives the
/// reference's modules and pointer words is taken (oracle-assisted, counted).
pub trait LateWords {
    /// Number of memory points.
    fn points(&self) -> usize;
    /// The dword at `addr` (aligned) as op `ord` would see it at memory point `point`, when the
    /// source holds it (otherwise the release-time word stays).
    fn word(&self, ord: u64, point: usize, addr: u64) -> Option<[u8; 4]>;
    /// A name for point `point` (notes).
    fn name(&self, point: usize) -> String;
}

/// What the drive's op loop shares with the threads that load programs ahead of it
/// ([`Programs::warm`]): the plans of all keys first, then their recipe translations, each
/// list in the order the loop meets the programs.
#[derive(Default)]
struct WarmState {
    jobs: std::sync::OnceLock<Vec<(u64, bool)>>,
    next: std::sync::atomic::AtomicUsize,
    done: std::sync::atomic::AtomicUsize,
    stop: std::sync::atomic::AtomicBool,
}

impl WarmState {
    /// One pool thread: loads until the list ends or the drive is over (a load in flight is
    /// finished).
    fn work(&self, programs: &Programs) {
        use std::sync::atomic::Ordering::Relaxed;
        let Some(jobs) = self.jobs.get() else { return };
        while !self.stop.load(Relaxed) {
            let Some(&(key, recipe)) = jobs.get(self.next.fetch_add(1, Relaxed)) else {
                break;
            };
            programs.warm(key, recipe);
            self.done.fetch_add(1, Relaxed);
        }
    }
}

/// [`drive_with`] with extra late-memory points before the frame end ([`LateWords`]).
#[allow(clippy::too_many_arguments)]
pub fn drive_late<'c>(
    cap: &'c Capture,
    oracle_ops: &[psvi_oracle::OpRecord],
    want: std::ops::Range<u64>,
    programs: &Programs,
    resolve_prefix: bool,
    heap: Option<&HeapDrive<'_>>,
    late_memory: bool,
    run_words: Option<&HashMap<u64, Vec<(u64, u32)>>>,
    reference_srts: Option<&crate::srt::ReferenceSrts>,
    late_words: Option<&dyn LateWords>,
) -> Result<Driven<'c>, Error> {
    // The program warm-up pool lives in this scope: it is stopped when the drive returns and
    // joined when the scope ends.
    let warm = WarmState::default();
    std::thread::scope(|sc| {
        let r = drive_late_in(
            cap,
            oracle_ops,
            want,
            programs,
            resolve_prefix,
            heap,
            late_memory,
            run_words,
            reference_srts,
            late_words,
            &warm,
            sc,
        );
        warm.stop.store(true, std::sync::atomic::Ordering::Relaxed);
        r
    })
}
/// [`drive_late`] inside the scope of its warm-up pool (`warm`, `sc`).
#[allow(clippy::too_many_arguments)]
fn drive_late_in<'c, 's, 'e>(
    cap: &'c Capture,
    oracle_ops: &[psvi_oracle::OpRecord],
    want: std::ops::Range<u64>,
    programs: &'e Programs,
    resolve_prefix: bool,
    heap: Option<&HeapDrive<'_>>,
    late_memory: bool,
    run_words: Option<&HashMap<u64, Vec<(u64, u32)>>>,
    reference_srts: Option<&crate::srt::ReferenceSrts>,
    late_words: Option<&dyn LateWords>,
    warm_state: &'e WarmState,
    sc: &'s std::thread::Scope<'s, 'e>,
) -> Result<Driven<'c>, Error> {
    let mut notes = Vec::new();
    let n_words = late_words.map_or(0, LateWords::points);
    let mut word_picks: Vec<u64> = vec![0; n_words];
    // Where the drive's time goes (one note at the end).
    let t_phase = std::time::Instant::now();
    let mut phase_s: Vec<(&str, f64)> = Vec::new();
    let (mut advance_ns, mut cp_ns, mut resolve_all_ns) = (0u64, 0u64, 0u64);
    let (mut first_ns, mut late_ns, mut late_read_ns) = (0u64, 0u64, 0u64);
    let mut slowest: Vec<(u64, u64, [u64; 7])> = Vec::new();
    // ---- scan ----
    let events =
        psvi_scan::capture::intake_events(cap).map_err(|e| Error::Stage(format!("intake: {e}")))?;
    let mut ops: Vec<ScanOp> = Vec::new();
    let mut ud: Vec<u32> = Vec::new();
    let opts = psvi_scan::capture::RunOptions {
        scan: psvi_scan::ScanConfig {
            hash_segments: false,
            self_containment: false,
            ..Default::default()
        },
        max_frames: None,
        measure: false,
        replay_repeat: 1,
    };
    let mut segs: Vec<(usize, psvi_ir::SegmentOutput)> = Vec::new();
    psvi_scan::capture::run_capture(cap, &opts, |frame, out| {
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
    .map_err(|e| Error::Stage(format!("scan: {e}")))?;
    notes.push(crate::safety::rss_line(&format!("after scan ({} ops, {} segments)", ops.len(), segs.len())));
    phase_s.push(("scan", t_phase.elapsed().as_secs_f64()));

    // ---- oracle ordinal -> scan op (identity only) ----
    let mut by_packet: HashMap<u64, VecDeque<usize>> = HashMap::new();
    for (i, o) in ops.iter().enumerate() {
        by_packet.entry(o.op.packet()).or_default().push_back(i);
    }
    let mut scan_of: HashMap<u64, usize> = HashMap::new();
    for r in oracle_ops {
        if r.ordinal >= want.end {
            break;
        }
        if !(r.is_draw() || r.is_dispatch()) {
            continue;
        }
        if let Some(i) = by_packet
            .get_mut(&r.packet_addr)
            .and_then(|q| q.pop_front())
            && want.contains(&r.ordinal)
        {
            scan_of.insert(r.ordinal, i);
        }
    }
    let mut targets: Vec<(u64, usize)> = scan_of.iter().map(|(o, i)| (*o, *i)).collect();
    targets.sort_unstable();
    for o in want.clone() {
        if !scan_of.contains_key(&o) {
            notes.push(format!("oracle op {o}: no scan op with its packet address (not a draw/dispatch, or unmatched)"));
        }
    }
    let Some(&(_, last)) = targets.iter().max_by_key(|t| t.1) else {
        return Err(Error::Stage(
            "no scan op matches the pass's oracle ops".into(),
        ));
    };
    let first_target = targets.iter().map(|t| t.1).min().unwrap_or(0);
    let target_frame = ops[first_target].frame;

    // ---- memory pacing (the capture-replay model of psvi-resolve's harness) ----
    let chain =
        chain::scan(cap, cap.num_calls(), None).map_err(|e| Error::Stage(format!("chain: {e}")))?;
    let mut by_addr = chain.by_address();
    let site_of: Vec<Option<usize>> = ops
        .iter()
        .take(last + 1)
        .map(|o| by_addr.get_mut(&o.op.packet()).and_then(|q| q.pop_front()))
        .collect();
    let waits = memory_waits(cap);
    let no_waits = Vec::new();
    notes.push(crate::safety::rss_line("after chain scan"));
    phase_s.push(("chain scan", t_phase.elapsed().as_secs_f64()));

    // ---- resolve ----
    let registry = Registry::from_capture(cap);
    let mut stage = ResolveStage::new(programs, programs.capture_host())
        .map_err(|e| Error::Stage(format!("resolve stage: {e}")))?;
    for m in registry.maps.values() {
        stage.register_shader(*m);
    }
    // Memory identity (canonical addresses of aliased physical pages; `PSVI_NO_ALIASES=1`: off).
    if std::env::var_os("PSVI_NO_ALIASES").is_none() {
        stage.set_aliases(Some(Arc::new(psvi_guestmap::alias_map(cap))));
    }
    // The command-chunk pool: memory no shader writes (shader write ranges are clipped against
    // it, so a binding spanning the pool does not make its constants GPU-written).
    if let Some(p) =
        psvi_resolve::census::PoolBounds::read(cap, ops.first().map_or(0, |o| o.call))
    {
        stage.cpu_only.push((p.base, p.base + p.total));
    }
    let mut snaps = SnapshotStore::default();
    let first_call = ops.first().map_or(0, |o| o.call);
    let mut map =
        GuestMap::new(cap, first_call).map_err(|e| Error::Stage(format!("guest map: {e}")))?;
    let _ = psvi_shader::install_walker_fault_handler();
    phase_s.push(("resolve stage and guest map", t_phase.elapsed().as_secs_f64()));
    // ---- program warm-up (the other hardware threads, while the loop below runs) ----
    // The loop resolves one op at a time (each op has its own memory state), so every
    // program's first sight (store plan load, recipe translation) used to run on this thread:
    // 14 of 17 s of the drive of a 3951-op frame. Here the ops' program keys are derived
    // first (derivation only, memory as of now: a hint), in the order the loop meets them,
    // and a pool loads those programs ahead of the loop: all plans first, then the recipe
    // translations. The loop never waits for the pool: a program the pool has not reached
    // loads on first sight as before (one the pool is loading at that moment is waited for).
    // The pool stops when the drive returns.
    // `PSVI_DRIVE_WARM_THREADS=N`: pool threads (default: the machine's hardware threads
    // less three, at least one: with this thread that leaves two hardware threads free on any
    // machine, so it stays usable; 0: off).
    let warm_threads = std::env::var("PSVI_DRIVE_WARM_THREADS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or_else(|| {
            std::thread::available_parallelism().map_or(1, |n| n.get().saturating_sub(3).max(1))
        });
    let warm_pool = warm_threads > 0;
    if warm_pool {
        let mut warm = ResolveStage::new(programs, programs.capture_host())
            .map_err(|e| Error::Stage(format!("warm-up stage: {e}")))?;
        for m in registry.maps.values() {
            warm.register_shader(*m);
        }
        let want_idx: std::collections::HashSet<usize> = targets.iter().map(|t| t.1).collect();
        let reader = MapReader(&map);
        let mut keys: Vec<u64> = Vec::new();
        let mut next_seg = 0usize;
        let mut n = 0usize;
        // Op by op, each with its segment's snapshots added first (as the loop below).
        for (i, op) in ops.iter().enumerate().take(last + 1) {
            while next_seg < segs.len() && segs[next_seg].0 <= i {
                warm.add_segment(&segs[next_seg].1);
                next_seg += 1;
            }
            if !(want_idx.contains(&i)
                || (resolve_prefix && op.frame == target_frame && i < first_target))
            {
                continue;
            }
            n += 1;
            let inp = OpInput {
                index: i as u32,
                queue: op.queue,
                op: &op.op,
                snapshot: op.snapshot,
                user_data: &ud[op.ud_start..op.ud_start + op.ud.total() as usize],
                counts: op.ud.counts,
            };
            warm.program_keys(&reader, &inp, &mut keys);
            // Thread-dimension dispatches are also resolved as the direct variant (below).
            if let Op::Dispatch(d) = &op.op
                && d.initiator & (1 << 5) != 0
                && !matches!(d.kind, psvi_ir::DispatchKind::Direct { .. })
            {
                warm.host.cpu_reads_thread_dimension_args = true;
                warm.program_keys(&reader, &inp, &mut keys);
                warm.host.cpu_reads_thread_dimension_args = false;
            }
        }
        // First use first.
        let mut seen: std::collections::HashSet<u64> = Default::default();
        keys.retain(|k| seen.insert(*k));
        notes.push(format!(
            "program warm-up: {} programs of {n} ops queued for {warm_threads} pool threads ({:.2} s to derive the keys; PSVI_DRIVE_WARM_THREADS)",
            keys.len(),
            t_phase.elapsed().as_secs_f64() - phase_s.last().map_or(0.0, |p| p.1)
        ));
        // Plans only: translating every program's recipe ahead (most are never needed) cost
        // more at exit than it saved in the loop (run-06 frame 0: 1261 programs).
        let jobs: Vec<(u64, bool)> = keys.iter().map(|k| (*k, false)).collect();
        let workers = warm_threads.min(jobs.len());
        let _ = warm_state.jobs.set(jobs);
        for i in 0..workers {
            let _ = std::thread::Builder::new()
                .name(format!("psvi-drive-warm{i}"))
                .spawn_scoped(sc, move || warm_state.work(programs));
        }
    }    phase_s.push(("program warm-up", t_phase.elapsed().as_secs_f64()));
    // Late memory (harness shortcut for GPU-dependent walks): the words a GPU-dependent walk
    // loaded are overlaid with the capture's memory as of the end of the targets' frame (what
    // the reference effectively read: the GPU had produced them by then), following path
    // changes (as psvi-resolve's `why::try_late`), the op is resolved again, its re-walks run
    // on that memory, and the release-time bytes are restored before the next op.
    let late_at: Option<u32> = late_memory.then(|| {
        target_frame
            .and_then(|f| cap.frames().get(f as usize))
            .map(|f| f.end_call.saturating_sub(1))
            .unwrap_or(cap.num_calls().saturating_sub(1))
    });
    if run_words.is_some() {
        stage.verify = true; // walker load addresses: GPU-dependent resolve at execution time
    }
    let (mut run_ops, mut run_late) = (0u64, 0u64);
    if let Some(at) = late_at {
        stage.verify = true; // walker load addresses (`load_addrs`)
        notes.push(format!(
            "late memory: GPU-dependent walks overlaid with the capture's memory at call {at} (frame end)"
        ));
    }
    let mut late_pages: HashMap<u64, Option<Box<[u8; 4096]>>> = HashMap::new();
    // Late memory for every walk resolve flags GPU-dependent (resolve's rule, with CP data
    // writes not GPU-written); `PSVI_FP_LATE=shader`: additionally only where the newest
    // writer of a loaded word is a shader (the drive's own tracking, diagnostics).
    let late_shader_only = std::env::var("PSVI_FP_LATE").as_deref() == Ok("shader");
    let mut shader_written: std::collections::BTreeMap<u64, u64> = std::collections::BTreeMap::new();
    let mut late_cp_only = 0u64;
    let (mut srt_to_release, mut srt_to_late) = (0u64, 0u64);
    let mut srt_still_bad: Vec<u64> = Vec::new();
    let mut end_pages: HashMap<u64, Option<Box<[u8; 4096]>>> = HashMap::new();
    let mut late_picks = 0u64;
    let (mut late_used, mut late_changed) = (0u64, 0u64);
    let mut next_cp = 0usize;
    let mut next_seg = 0usize;
    let mut cur_frame = ops.first().and_then(|o| o.frame);
    let want_idx: HashMap<usize, u64> = targets.iter().map(|(o, i)| (*i, *o)).collect();
    let mut out_ops = Vec::new();
    let mut resolved_before = 0usize;
    let mut heap_packets: Vec<Packet> = Vec::new();
    let mut heap_batch: Option<u64> = None;
    let mut scratch = WalkScratch::new().map_err(|e| Error::Stage(format!("walk scratch: {e}")))?;
    let rows = psvi_resolve::heap::HeapRows::default();
    let (mut heap_stages, mut heap_row_diffs) = (0u64, 0u64);
    let (mut live_emitted, mut live_ns, mut live_variants) = (0u64, 0u64, 0u64);
    let mut live_translated = 0u64;
    let mut versions: MemVersions = HashMap::new();
    let mut versions_bytes = 0u64;
    let mut cp_written: Vec<CpWritten> = Vec::new();
    let indirect_proof = std::env::var_os("PSVI_FP_INDIRECT_PROOF").is_some();
    for (i, op) in ops.iter().enumerate().take(last + 1) {
        while next_seg < segs.len() && segs[next_seg].0 <= i {
            stage.add_segment(&segs[next_seg].1);
            snaps.add_segment(&segs[next_seg].1);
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
                if let Some(h) = heap
                    && let Ok(mut m) = h.mirror.lock()
                {
                    m.suspend_point();
                }
            }
            cur_frame = op.frame;
        }
        let target = want_idx.get(&i).copied();
        let prefix = resolve_prefix && op.frame == target_frame && i < first_target;
        if target.is_none() && !prefix {
            continue;
        }
        let site = site_of[i].map(|s| &chain.sites[s]);
        let want_call = match site {
            Some(s) => {
                let q = if s.queue == 0 {
                    0
                } else {
                    s.queue.saturating_sub(0x20) + 1
                };
                late_ordinal(
                    cap,
                    waits.get(&q).unwrap_or(&no_waits),
                    s.call,
                    s.packets_before,
                )
            }
            None => op.call,
        };
        let record_ord = target.filter(|_| versions_bytes < VERSION_BYTES_MAX);
        let t_adv = std::time::Instant::now();
        if want_call > map.ordinal() {
            let old_ord = map.ordinal();
            let pages = map
                .advance(want_call)
                .map_err(|e| Error::Stage(format!("guest map advance: {e}")))?;
            if let Some(ord) = record_ord {
                let before = cap.memory_at(old_ord);
                for &p in &pages {
                    version_page(
                        &mut versions,
                        &mut versions_bytes,
                        p,
                        ord,
                        || {
                            let mut b = Box::new([0u8; 4096]);
                            before.read(p, &mut b[..]).ok().map(|_| b)
                        },
                        read_page(&map, p),
                    );
                }
            }
            stage.cpu_wrote(&pages);
            if let Some(h) = heap {
                heap_written(h, &map, &pages);
            }
        }
        advance_ns += t_adv.elapsed().as_nanos() as u64;
        let t_cp = std::time::Instant::now();
        if let Some(si) = site_of[i] {
            while next_cp < chain.cp_writes.len() && chain.cp_writes[next_cp].before_site <= si {
                // Pages the write will touch: their contents before it (first change only).
                let (wa, wn) = match &chain.cp_writes[next_cp].write {
                    CpWrite::Data { address, bytes } => (*address, bytes.len() as u64),
                    CpWrite::Fill { dst, bytes, .. } => (*dst, u64::from(*bytes)),
                    CpWrite::Copy { dst, bytes, .. } => (*dst, u64::from(*bytes)),
                };
                let cp_pages: Vec<u64> = if record_ord.is_some() && wn > 0 && wn <= 64 << 20 {
                    (wa & !4095..wa + wn).step_by(4096).collect()
                } else {
                    Vec::new()
                };
                let olds: Vec<Option<Box<[u8; 4096]>>> =
                    cp_pages.iter().map(|&p| read_page(&map, p)).collect();
                let applied = apply_cp(&map, &chain.cp_writes[next_cp].write);
                if let (Some(ord), Some(_)) = (record_ord, applied) {
                    for (p, o) in cp_pages.iter().zip(olds) {
                        version_page(&mut versions, &mut versions_bytes, *p, ord, || o, read_page(&map, *p));
                    }
                }
                if let Some((a, n)) = applied {
                    // Newest writer: command-processor data/fill packets carry CPU-known bytes;
                    // a copy carries its source's writer kind.
                    let from_shader = match &chain.cp_writes[next_cp].write {
                        CpWrite::Copy { src, bytes, .. } => {
                            iv_hits(&shader_written, *src, src.saturating_add(u64::from(*bytes)))
                        }
                        _ => false,
                    };
                    if let Some(ord) = record_ord {
                        let mut data = Vec::new();
                        if !from_shader && n <= CP_DATA_MAX {
                            data.resize(n as usize, 0);
                            if !map.read(a, &mut data) {
                                data.clear();
                            }
                        }
                        cp_written.push(CpWritten { ordinal: ord, address: a, bytes: n, from_shader, data });
                    }
                    if from_shader {
                        iv_insert(&mut shader_written, a, a.saturating_add(n));
                    } else {
                        iv_remove(&mut shader_written, a, a.saturating_add(n));
                    }
                    // Resolve's rule (ONE rule): data/fill in the packet and copies from
                    // CPU-known memory are not GPU-written.
                    let data = match &chain.cp_writes[next_cp].write {
                        CpWrite::Copy { src, .. } => psvi_resolve::stage::CpData::Copy { src: *src },
                        _ => psvi_resolve::stage::CpData::Known,
                    };
                    stage.cp_wrote_applied(a, n, data);
                    if let Some(h) = heap
                        && let Ok(mut m) = h.mirror.lock()
                    {
                        m.apply_written(a..a + n, &Tables(&map));
                    }
                }
                next_cp += 1;
            }
        }
        cp_ns += t_cp.elapsed().as_nanos() as u64;
        // Words the run's own GPU produced for this op's walk (read back at a deferral point of
        // an earlier process of the same run, `--gpu-resolve`): written over the release-time
        // memory for this op only.
        let mut pre_saved: Vec<(u64, [u8; 4])> = Vec::new();
        let run_data = target
            .and_then(|o| run_words.and_then(|r| r.get(&o)))
            .is_some_and(|ws| {
                for &(a, v) in ws {
                    let mut x = [0u8; 4];
                    if map.read(a, &mut x) {
                        pre_saved.push((a, x));
                        map.write(a, &v.to_le_bytes());
                    }
                }
                true
            });
        if run_data {
            run_ops += 1;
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
        let t_op = std::time::Instant::now();
        let ph0 = stage.phase_ns;
        let rel = std::sync::atomic::Ordering::Relaxed;
        let st0 = [
            map.stats.populated.load(rel),
            map.stats.guard_calls.load(rel),
            map.stats.read_calls.load(rel),
        ];
        let out = WalkerGuard::scoped(map.guard_counts(), &load, || {
            stage.resolve_op(&reader, &inp)
        })
        .map_err(|e| Error::Stage(format!("walker guard: {e}")))?;
        let first_parts = [
            (stage.phase_ns[0] - ph0[0]) / 1_000_000,
            (stage.phase_ns[1] - ph0[1]) / 1_000_000,
            (stage.phase_ns[2] - ph0[2]) / 1_000_000,
            out.heap_ns / 1_000_000,
            map.stats.populated.load(rel) - st0[0],
            map.stats.guard_calls.load(rel) - st0[1],
            map.stats.read_calls.load(rel) - st0[2],
        ];
        first_ns += t_op.elapsed().as_nanos() as u64;
        let t_late = std::time::Instant::now();
        // GPU-dependent walk: take the late-memory resolve (counted; changed = the bindings or
        // a module differ from the release-time result).
        let gpu_dependent = out.segment.as_ref().is_some_and(|seg| {
            seg.ops
                .iter()
                .filter_map(|o| o.kind.shader_work())
                .any(|w| w.gpu_dependent)
        });
        let mut used_late = false;
        let mut changed_late = false;
        let mut late_oracle_pick = false;
        let mut out = out;
        let mut saved: Vec<(u64, [u8; 4])> = Vec::new();
        // Ops the reference recorded no module for: nothing to check a late result against;
        // they keep the release-time result.
        let has_reference = target
            .and_then(|o| oracle_ops.get(o as usize))
            .is_some_and(|r| r.slots.iter().any(|s| s.present() && s.module_id != 0));
        if gpu_dependent && run_data {
            run_late += 1;
        }
        // Late memory only for walks that load words a SHADER of the run wrote earlier: words
        // only command-processor writes produced are CPU-known and already applied in stream
        // order (the release-time walk over them is the reference's; late memory gave op 1464
        // of gold-1b frame 0 wrong descriptor words). `PSVI_FP_LATE=all`: every GPU-dependent walk.
        let shader_loaded = !late_shader_only
            || out
                .stages
                .iter()
                .filter_map(|st| st.walk.as_ref().and_then(|w| w.as_ref().ok()))
                .flat_map(|w| w.load_addrs.iter().copied())
                .any(|a| iv_hits(&shader_written, a & !3, (a & !3) + 4));
        // The reference's flattened SRT as judge (pointer-like words): Some(true) = some stage
        // differs, None = nothing to compare.
        let srt_bad = |o: &psvi_resolve::stage::OpOutcome, map: &GuestMap<'_>| -> Option<bool> {
            let refs = reference_srts?;
            let ord = target?;
            let r = o.op.as_ref()?;
            let mut any = false;
            let mut bad = false;
            for st in &r.stages {
                if let Some(f) = refs.get(&(ord, u32::from(st.slot))) {
                    any = true;
                    bad |= crate::srt::pointer_diff(&st.flat_srt, f, &|a| map.contains(a)).is_some();
                }
            }
            any.then_some(bad)
        };
        // Every op with a reference SRT is judged (also walks resolve did not flag GPU-dependent:
        // their words may come from memory the capture records late).
        let release_bad = srt_bad(&out, &map);
        if gpu_dependent && has_reference && !run_data && late_at.is_some() && !shader_loaded {
            late_cp_only += 1;
        }
        if ((gpu_dependent && shader_loaded) || release_bad == Some(true))
            && has_reference
            && !run_data
            && let Some(at) = late_at
        {
            used_late = true;
            late_used += 1;
            let key = |o: &psvi_resolve::stage::OpOutcome| {
                o.op.as_ref().map(|r| {
                    r.stages
                        .iter()
                        .map(|s| {
                            (
                                s.slot,
                                s.module_id,
                                s.flat_srt.clone(),
                                s.images.iter().map(|i| i.tsharp).collect::<Vec<_>>(),
                                s.buffers.len(),
                            )
                        })
                        .collect::<Vec<_>>()
                })
            };
            let release_key = key(&out);
            // Candidates in order: frame end, capture end (`why::classify`'s order). The first
            // whose modules equal the reference's is taken; that choice consults the oracle and
            // is counted as such. None matching: the frame-end result (refused later).
            let reference: Vec<(u8, u64)> = oracle_ops
                .get(target.unwrap_or(u64::MAX) as usize)
                .map(|r| {
                    r.slots
                        .iter()
                        .enumerate()
                        .filter(|(_, s)| s.present() && s.module_id != 0)
                        .map(|(i, s)| (i as u8, s.module_id))
                        .collect()
                })
                .unwrap_or_default();
            let modules_ok = |o: &psvi_resolve::stage::OpOutcome| {
                o.op.as_ref().is_some_and(|r| {
                    reference.iter().all(|(slot, m)| {
                        r.stages
                            .iter()
                            .find(|s| s.slot == *slot)
                            .is_none_or(|s| s.module_id == Some(*m))
                    })
                })
            };
            let release_ok = modules_ok(&out);
            let release_out = out;
            // Candidates: the late-word points (isolation), then frame end, capture end.
            let cap_end = cap.num_calls().saturating_sub(1);
            let mut cands: Vec<(Option<usize>, u32)> = (0..n_words).map(|p| (Some(p), at)).collect();
            cands.push((None, at));
            if cap_end != at {
                cands.push((None, cap_end));
            }
            let mut first: Option<psvi_resolve::stage::OpOutcome> = None;
            let mut chosen = None;
            for (ci, &(wp, end)) in cands.iter().enumerate() {
                let frame_end = wp.is_none() && end == at;
                let cache = if frame_end {
                    &mut late_pages
                } else {
                    &mut end_pages
                };
                let mut sv: Vec<(u64, [u8; 4])> = Vec::new();
                let mut seen: std::collections::HashSet<u64> = Default::default();
                let mut cur: Option<psvi_resolve::stage::OpOutcome> = None;
                for _ in 0..6 {
                    let src = cur.as_ref().unwrap_or(&release_out);
                    let loads: Vec<u64> = src
                        .stages
                        .iter()
                        .filter_map(|st| st.walk.as_ref().and_then(|w| w.as_ref().ok()))
                        .flat_map(|w| w.load_addrs.iter().copied())
                        .collect();
                    let mut changed = false;
                    for a in loads {
                        let a = a & !3;
                        if !seen.insert(a) {
                            continue;
                        }
                        let mut x = [0u8; 4];
                        if !map.read(a, &mut x) {
                            continue;
                        }
                        let y = if let (Some(p), Some(lw)) = (wp, late_words) {
                            match lw.word(target.unwrap_or(0), p, a) {
                                Some(y) => y,
                                None => continue,
                            }
                        } else {
                            let pg = a & !4095;
                            let page = cache.entry(pg).or_insert_with(|| {
                                let t_rd = std::time::Instant::now();
                                let mut b = Box::new([0u8; 4096]);
                                let r = cap.memory_at(end).read(pg, &mut b[..]).ok().map(|_| b);
                                late_read_ns += t_rd.elapsed().as_nanos() as u64;
                                r
                            });
                            let Some(page) = page.as_ref() else { continue };
                            let o = (a - pg) as usize;
                            [page[o], page[o + 1], page[o + 2], page[o + 3]]
                        };
                        if x != y {
                            sv.push((a, x));
                            map.write(a, &y);
                            changed = true;
                        }
                    }
                    if !changed {
                        break;
                    }
                    let reader = MapReader(&map);
                    let load = |a| map.guard_load(a);
                    cur = Some(
                        WalkerGuard::scoped(map.guard_counts(), &load, || {
                            stage.resolve_op(&reader, &inp)
                        })
                        .map_err(|e| Error::Stage(format!("walker guard: {e}")))?,
                    );
                }
                // With the reference's SRT: a candidate must also give its pointer words (the
                // capture end may where the frame end does not).
                let ok = cur.as_ref().map_or(release_ok, modules_ok)
                    && cur.as_ref().map_or(release_bad, |c| srt_bad(c, &map)) != Some(true);
                if ok {
                    chosen = Some((cur, sv, ci));
                    break;
                }
                // Not this candidate: restore, remember the frame-end one.
                for &(a, x) in sv.iter().rev() {
                    map.write(a, &x);
                }
                if frame_end {
                    first = cur;
                }
            }
            out = match chosen {
                Some((cur, sv, ci)) => {
                    saved = sv;
                    match cands[ci] {
                        (Some(p), _) => {
                            late_oracle_pick = true;
                            word_picks[p] += 1;
                        }
                        (None, end) if end != at => {
                            late_oracle_pick = true;
                            late_picks += 1;
                        }
                        _ => {}
                    }
                    cur.unwrap_or(release_out)
                }
                None if release_ok => {
                    // Late memory breaks a module the release-time bytes got right.
                    late_oracle_pick = true;
                    late_picks += 1;
                    release_out
                }
                None => {
                    let mods = |o: &psvi_resolve::stage::OpOutcome| {
                        o.op.as_ref().map(|r| {
                            r.stages
                                .iter()
                                .map(|s| (s.slot, s.module_id.map(|m| format!("{m:016x}"))))
                                .collect::<Vec<_>>()
                        })
                    };
                    notes.push(format!(
                        "late memory: op {}: no memory point gives the reference's modules {:x?}: release {:?}, frame end {:?}",
                        target.unwrap_or(0),
                        reference,
                        mods(&release_out),
                        first.as_ref().and_then(mods)
                    ));
                    // The frame-end result (refused later): its overlay again for the re-walks.
                    match first {
                        Some(c) => {
                            // Re-apply frame-end overlay bytes for the re-walks below.
                            for st in &c.stages {
                                if let Some(Ok(w)) = &st.walk {
                                    for &a in &w.load_addrs {
                                        let a = a & !3;
                                        let pg = a & !4095;
                                        if let Some(Some(page)) = late_pages.get(&pg) {
                                            let mut x = [0u8; 4];
                                            if map.read(a, &mut x) {
                                                let o = (a - pg) as usize;
                                                let y = [
                                                    page[o],
                                                    page[o + 1],
                                                    page[o + 2],
                                                    page[o + 3],
                                                ];
                                                if x != y {
                                                    saved.push((a, x));
                                                    map.write(a, &y);
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            c
                        }
                        None => release_out,
                    }
                }
            };
            changed_late = key(&out) != release_key;
            // Judge: late result differs from the reference's pointer words while the release
            // walk matches them: back to the release walk (oracle-assisted).
            if changed_late && release_bad == Some(false) && srt_bad(&out, &map) == Some(true) {
                for &(a, x) in saved.iter().rev() {
                    map.write(a, &x);
                }
                saved.clear();
                let reader = MapReader(&map);
                let load = |a| map.guard_load(a);
                out = WalkerGuard::scoped(map.guard_counts(), &load, || stage.resolve_op(&reader, &inp))
                    .map_err(|e| Error::Stage(format!("walker guard: {e}")))?;
                changed_late = false;
                late_oracle_pick = true;
                srt_to_release += 1;
            } else if changed_late && !shader_loaded && release_bad == Some(true) {
                // Entered only because the release walk mismatched: the late one is the
                // oracle's choice.
                late_oracle_pick = true;
                srt_to_late += 1;
            }
            if srt_bad(&out, &map) == Some(true) {
                srt_still_bad.push(target.unwrap_or(0));
            }
            late_changed += u64::from(changed_late);
        }
        late_ns += t_late.elapsed().as_nanos() as u64;
        // `--gpu-resolve` diagnostics: an op walked on the run's own GPU words whose modules are
        // not the reference's (refused later). Its run words that differ from the capture's
        // frame-end memory are noted (address, run word, frame-end word): the reference's GPU
        // produced the frame-end bytes, so these name the GPU output of the run that differs.
        if run_data && has_reference {
            let reference: Vec<(u8, u64)> = oracle_ops
                .get(target.unwrap_or(u64::MAX) as usize)
                .map(|r| {
                    r.slots
                        .iter()
                        .enumerate()
                        .filter(|(_, s)| s.present() && s.module_id != 0)
                        .map(|(i, s)| (i as u8, s.module_id))
                        .collect()
                })
                .unwrap_or_default();
            let bad: Vec<String> = out
                .op
                .as_ref()
                .map(|r| {
                    reference
                        .iter()
                        .filter_map(|(slot, m)| {
                            let s = r.stages.iter().find(|s| s.slot == *slot)?;
                            (s.module_id != Some(*m))
                                .then(|| format!("slot {slot}: {:016x} vs reference {m:016x}", s.module_id.unwrap_or(0)))
                        })
                        .collect()
                })
                .unwrap_or_default();
            if !bad.is_empty() {
                let end = late_at.unwrap_or(cap.num_calls().saturating_sub(1));
                let ws = target.and_then(|o| run_words.and_then(|r| r.get(&o))).map_or(&[][..], Vec::as_slice);
                let mut diffs = Vec::new();
                let mut n_diff = 0usize;
                for &(a, v) in ws {
                    let pg = a & !4095;
                    let page = late_pages.entry(pg).or_insert_with(|| {
                        let mut b = Box::new([0u8; 4096]);
                        cap.memory_at(end).read(pg, &mut b[..]).ok().map(|_| b)
                    });
                    let Some(page) = page.as_ref() else { continue };
                    let o = (a - pg) as usize;
                    let y = u32::from_le_bytes([page[o], page[o + 1], page[o + 2], page[o + 3]]);
                    if y != v {
                        n_diff += 1;
                        if diffs.len() < 16 {
                            // The release-time word (CPU-known memory with the command
                            // processor's writes applied in stream order) the run word replaced.
                            let rel = pre_saved
                                .iter()
                                .find(|x| x.0 == a)
                                .map_or("?".to_string(), |x| format!("{:08x}", u32::from_le_bytes(x.1)));
                            diffs.push(format!("{a:#x}: run {v:08x} frame end {y:08x} release {rel}"));
                        }
                    }
                }
                notes.push(format!(
                    "gpu-resolve: op {}: modules not the reference's ({}); {n_diff} of {} run words differ from the frame-end memory: {}",
                    target.unwrap_or(0),
                    bad.join(", "),
                    ws.len(),
                    diffs.join(", ")
                ));
            }
        }
        // Indirect thread-dimension dispatch (DISPATCH_INITIATOR.USE_THREAD_DIMENSIONS with an
        // argument address): the command processor reads the arguments when it reaches the
        // packet and dispatches directly (graphicsRun.cpp DispatchIndirect -> DispatchDirect), so
        // the program is the direct variant the reference ran (thread counts bounded by the
        // dispatch thread extent). Resolve it that way; the harness reads the arguments from the
        // run's own memory when the work before the op completed (`cp_read_args`), not from the
        // capture (GPU-written arguments: the capture holds stale bytes there).
        let mut cp_read_args = None;
        if let (Some(ord), Op::Dispatch(d)) = (target, &op.op)
            && d.initiator & (1 << 5) != 0
            && !matches!(d.kind, psvi_ir::DispatchKind::Direct { .. })
        {
            let reader = MapReader(&map);
            let load = |a| map.guard_load(a);
            stage.host.cpu_reads_thread_dimension_args = true;
            let direct = WalkerGuard::scoped(map.guard_counts(), &load, || {
                stage.resolve_op(&reader, &inp)
            });
            stage.host.cpu_reads_thread_dimension_args = false;
            match direct {
                Ok(dout) if dout.op.is_some() => {
                    cp_read_args = Some(match d.kind {
                        psvi_ir::DispatchKind::Indirect { base, offset } => {
                            base.wrapping_add(u64::from(offset))
                        }
                        psvi_ir::DispatchKind::IndirectAddress { address } => address,
                        psvi_ir::DispatchKind::Direct { .. } => 0,
                    });
                    live_variants += 1;
                    out = dout;
                }
                Ok(_) => notes.push(format!(
                    "thread-dimension dispatch: op {ord}: the direct variant resolved to zero work"
                )),
                Err(e) => notes.push(format!(
                    "thread-dimension dispatch: op {ord}: walker guard: {e}"
                )),
            }
        }
        let resolve_ns = t_op.elapsed().as_nanos() as u64;
        resolve_all_ns += resolve_ns;
        slowest.push((resolve_ns, target.unwrap_or(u64::MAX), first_parts));
        let use_map: &GuestMap<'_> = &map;
        let reader = MapReader(use_map);
        let load = |a| use_map.guard_load(a);
        // The image heap answers the op's acquisitions (zero-work ops acquire nothing).
        let mut heap_requests = Vec::new();
        let mut heap_errors: Vec<(u8, String)> = Vec::new();
        // Uniform fill from resolve (the reference's dispatch/descriptor guards, psvi_resolve::fill;
        // the stencil-image kind is not consumed here yet).
        let uniform_fill = out
            .fill
            .filter(|f| f.kind == psvi_resolve::fill::FillKind::Buffer && target.is_some())
            .map(|f| (f.base, f.bytes, f.value));
        if let (Some(h), Some(rop)) = (heap, out.op.as_mut()) {
            let b = target.map_or(heap_batch.unwrap_or(1), |o| (h.batch_of)(o));
            if heap_batch != Some(b) {
                if let Ok(mut m) = h.mirror.lock() {
                    if heap_batch.is_some() {
                        heap_packets.push(m.finish_batch());
                    }
                    m.begin_batch(b);
                }
                heap_batch = Some(b);
            }
            if let Ok(mut m) = h.mirror.lock() {
                m.begin_draw();
            }
            let tables = Tables(&map);
            for st in &out.stages {
                let (Some(plan), Some(Ok(theirs))) = (&st.plan, &st.walk) else {
                    continue;
                };
                if st.heap.is_empty() {
                    continue;
                }
                heap_stages += 1;
                let mut src = SerialSource::new(h.mirror, &tables);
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
                let walked = WalkerGuard::scoped(use_map.guard_counts(), &load, || {
                    scratch.walk(plan, &input).map(|w| {
                        (
                            psvi_resolve::resolve::stage_from_output(&w, plan, false),
                            w.uniform_fill(),
                        )
                    })
                });
                let mut acq = Vec::new();
                src.drain(&mut acq);
                let mine = match walked {
                    Ok(Ok((m, _uf))) => m,
                    Ok(Err(e)) => {
                        heap_errors.push((st.desc.slot, format!("image heap re-walk failed: {e}")));
                        continue;
                    }
                    Err(e) => {
                        heap_errors.push((st.desc.slot, format!("image heap re-walk guard: {e}")));
                        continue;
                    }
                };
                // Same answers (slot count, kinds) as resolve's model, in the same order.
                let same = acq.len() == st.heap.len()
                    && acq.iter().zip(&st.heap).all(|(a, (n, k))| {
                        a.answer
                            .as_ref()
                            .is_some_and(|x| x.slot_count == *n && x.kinds[..] == k[..])
                    });
                if !same
                    || mine.images != theirs.images
                    || mine.specialization != theirs.specialization
                    || mine.flat_srt.len() != theirs.flat_srt.len()
                {
                    heap_errors.push((
                        st.desc.slot,
                        format!(
                            "image heap answers differ from resolve's model ({} vs {} acquisitions)",
                            acq.len(),
                            st.heap.len()
                        ),
                    ));
                    continue;
                }
                heap_requests.extend(acq.iter().map(|a| a.request));
                // Copy the slot addresses (where resolve wrote its placeholder) from our walk.
                let Some(sb) = rop.stages.iter_mut().find(|s| s.slot == st.desc.slot) else {
                    continue;
                };
                let f = &theirs.flat_srt;
                let mut patched = 0;
                for k in 0..f.len().saturating_sub(1) {
                    if f[k] == FAKE_SLOTS_LO
                        && f[k + 1] == FAKE_SLOTS_HI
                        && k + 1 < sb.flat_srt.len()
                    {
                        sb.flat_srt[k] = mine.flat_srt[k];
                        sb.flat_srt[k + 1] = mine.flat_srt[k + 1];
                        patched += 1;
                    }
                }
                heap_row_diffs += f
                    .iter()
                    .zip(&mine.flat_srt)
                    .enumerate()
                    .filter(|(k, (a, b))| {
                        a != b
                            && !(**a == FAKE_SLOTS_HI
                                || (**a == FAKE_SLOTS_LO && f.get(k + 1) == Some(&FAKE_SLOTS_HI)))
                    })
                    .count() as u64;
                if patched == 0 {
                    heap_errors.push((
                        st.desc.slot,
                        "image heap: no slot address in the flattened SRT".into(),
                    ));
                }
            }
        }
        // Call programs: link again over the memory resolve used and emit the module.
        let mut live = Vec::new();
        if target.is_some()
            && let Some(rop) = out.op.as_ref()
        {
            for st in out.stages.iter().filter(|s| s.live_call) {
                let Some(id) = rop
                    .stages
                    .iter()
                    .find(|s| s.slot == st.desc.slot)
                    .and_then(|s| s.module_id)
                else {
                    continue;
                };
                let t_emit = std::time::Instant::now();
                let r = WalkerGuard::scoped(use_map.guard_counts(), &load, || {
                    crate::live::emit(
                        st,
                        id,
                        registry.maps.get(&st.desc.code_addr),
                        &reader,
                        programs.profile,
                    )
                });
                match r {
                    Ok(Ok(m)) => {
                        live_emitted += 1;
                        live_ns += t_emit.elapsed().as_nanos() as u64;
                        live.push(m);
                    }
                    Ok(Err(e)) => notes.push(format!(
                        "live call program: op {} slot {} module {id:016x}: {e}",
                        target.unwrap_or(0),
                        st.desc.slot
                    )),
                    Err(e) => notes.push(format!(
                        "live call program: op {} slot {}: walker guard: {e}",
                        target.unwrap_or(0),
                        st.desc.slot
                    )),
                }
            }
        }
        // Programs missing from the store (or known ones under a new specialization): resolve
        // translated and emitted them; served by module id like call programs.
        if target.is_some()
            && let Some(rop) = out.op.as_ref()
        {
            for sb in &rop.stages {
                let Some(id) = sb.module_id else { continue };
                if live.iter().any(|m: &crate::live::LiveModule| m.id == id)
                    || programs.store().find_module(id).is_ok()
                {
                    continue;
                }
                if let Some(lm) = programs.live_module(id) {
                    match crate::live::from_resolve(sb.slot, &lm) {
                        Ok(m) => {
                            live_translated += 1;
                            live.push(m);
                        }
                        Err(e) => notes.push(format!(
                            "live translation: op {} slot {} module {id:016x}: {e}",
                            target.unwrap_or(0),
                            sb.slot
                        )),
                    }
                }
            }
        }
        // Diagnostic (`PSVI_FP_INDIRECT_PROOF=1`): an indirect thread-dimension dispatch resolved
        // again as the reference did it (arguments read on the CPU, direct dispatch) and the two
        // results compared stage by stage. Resolving twice touches the stage's GPU-written set
        // with the same ranges (idempotent); not for production use.
        if let (Some(ord), Op::Dispatch(d)) = (target, &op.op)
            && indirect_proof
            && d.initiator & (1 << 5) != 0
            && !matches!(d.kind, psvi_ir::DispatchKind::Direct { .. })
        {
            stage.host.cpu_reads_thread_dimension_args = true;
            let direct = WalkerGuard::scoped(use_map.guard_counts(), &load, || {
                stage.resolve_op(&reader, &inp)
            });
            stage.host.cpu_reads_thread_dimension_args = false;
            let reference: Vec<u64> = oracle_ops
                .get(ord as usize)
                .map(|r| r.slots.iter().map(|s| s.module_id).collect())
                .unwrap_or_default();
            match direct {
                Ok(dout) => notes.push(indirect_proof_line(ord, &out, &dout, &reference)),
                Err(e) => notes.push(format!("indirect proof: op {ord}: walker guard: {e}")),
            }
        }
        // Every address the final walks loaded (dword aligned), for the execution-time check.
        let mut loads: Vec<u64> = if run_words.is_some() {
            out.stages
                .iter()
                .filter_map(|st| st.walk.as_ref().and_then(|w| w.as_ref().ok()))
                .flat_map(|w| w.load_addrs.iter().map(|a| a & !3))
                .collect()
        } else {
            Vec::new()
        };
        loads.sort_unstable();
        loads.dedup();
        for &(a, x) in saved.iter().rev() {
            map.write(a, &x);
        }
        for &(a, x) in pre_saved.iter().rev() {
            map.write(a, &x);
        }
        // Shader writes of this op (merged into the written set; page-table writes, which may
        // reach any memory, are not modelled here).
        if let Some(seg) = out.segment.as_ref() {
            for w in seg.ops.iter().filter_map(|o| o.kind.shader_work()) {
                for a in seg.op_accesses(w) {
                    if !a.write
                        || a.range.bytes == 0
                        || matches!(
                            a.usage,
                            psvi_ir::resolved::AccessUsage::PageTable
                                | psvi_ir::resolved::AccessUsage::ImageHeap
                        )
                    {
                        continue;
                    }
                    iv_insert(&mut shader_written, a.range.address, a.range.address.saturating_add(a.range.bytes));
                }
            }
        }
        let Some(ordinal) = target else {
            resolved_before += 1;
            continue;
        };
        let mut stage_errors = heap_errors;
        let (mut mesh, mut user_clip_planes) = (None, 0);
        if let Some(st) = out
            .stages
            .iter()
            .find(|s| s.desc.slot == 0 && matches!(op.op, Op::Draw(_)))
        {
            (mesh, user_clip_planes) = mesh_from_static_key(&st.desc.static_state);
        }
        for st in &out.stages {
            match &st.walk {
                None => stage_errors.push((
                    st.desc.slot,
                    "no program (neither stored nor a call program)".to_string(),
                )),
                Some(Err(e)) => stage_errors.push((st.desc.slot, e.clone())),
                Some(Ok(_)) => {}
            }
        }
        out_ops.push(PassOp {
            ordinal,
            scan_index: i,
            op: op.op,
            regs: snaps.file(op.snapshot),
            resolved: out.op,
            contract: out.segment,
            derive_error: out.derive_error.map(|e| format!("{e:?}")),
            stage_errors,
            resolve_ns,
            mesh,
            user_clip_planes,
            heap_requests,
            uniform_fill,
            late: used_late,
            late_changed: changed_late,
            late_oracle_pick,
            live,
            cp_read_args,
            call: op.call,
            loads,
            run_data,
        });
    }
    if let (Some(h), Some(_)) = (heap, heap_batch)
        && let Ok(mut m) = h.mirror.lock()
    {
        heap_packets.push(m.finish_batch());
        notes.push(format!(
            "image heap: {heap_stages} stages answered by the mirror ({} tables, {} views, {} live elements); {heap_row_diffs} flattened-SRT words besides slot addresses differ from resolve's walk (kept resolve's)",
            m.table_count(),
            m.view_count(),
            m.live_elements()
        ));
    }
    notes.push(format!(
        "memory versions: {} pages changed by the capture's memory records or the CP from the first pass op on, {} versions, {} MiB{}",
        versions.len(),
        versions.values().map(|v| v.len()).sum::<usize>(),
        versions_bytes >> 20,
        if versions_bytes >= VERSION_BYTES_MAX { " (cap reached: later changes not recorded)" } else { "" }
    ));
    if live_variants > 0 {
        notes.push(format!(
            "thread-dimension dispatches: {live_variants} indirect ones resolved as the reference's direct variant (arguments read by the harness at execution time)"
        ));
    }
    if live_translated > 0 {
        notes.push(format!(
            "live translation: {live_translated} stages use modules resolve translated live (programs missing from the store or new specializations)"
        ));
    }
    if live_emitted > 0 {
        notes.push(format!(
            "live call programs: {live_emitted} modules emitted from resolve's call link ({:.1} ms)",
            live_ns as f64 / 1e6
        ));
    }
    if late_at.is_some() {
        notes.push(format!(
            "late memory: {late_used} GPU-dependent ops resolved again, {late_changed} of them changed (modules or bindings), {late_picks} with the memory point chosen by the reference's module (oracle-assisted); {late_cp_only} GPU-dependent ops kept their release-time walk (no load from shader-written memory: command-processor data only{})",
            if late_shader_only { "; PSVI_FP_LATE=shader" } else { "; rule off: resolve's flag decides" }
        ));
        notes.push(format!(
            "late memory judged by the reference's flattened SRT (pointer-like words): {srt_to_release} ops back to the release walk, {srt_to_late} ops to late memory (release walk differed); {} GPU-dependent ops differ from the reference with both walks: {:?}",
            srt_still_bad.len(),
            &srt_still_bad[..srt_still_bad.len().min(40)]
        ));
    }
    if let Some(lw) = late_words {
        let picks: Vec<String> = word_picks.iter().enumerate().map(|(p, n)| format!("{}: {n}", lw.name(p))).collect();
        notes.push(format!("late words (reference's GPU-written words): ops whose walk took them: {}", picks.join(", ")));
    }
    if let Some(r) = run_words {
        notes.push(format!(
            "gpu-resolve: {run_ops} ops resolved on words the run's own GPU produced ({} words; {run_late} of them GPU-dependent: late memory not used for them)",
            r.values().map(Vec::len).sum::<usize>()
        ));
    }
    notes.push(crate::safety::rss_line(&format!(
        "after resolve ({} guest pages populated, {} MiB)",
        map.populated_pages().len(),
        map.populated_bytes() >> 20
    )));
    {
        let mut prev = 0.0;
        let mut parts: Vec<String> = Vec::new();
        for (name, at) in &phase_s {
            parts.push(format!("{name} {:.1} s", at - prev));
            prev = *at;
        }
        notes.push(format!(
            "drive timing: {}, op loop {:.1} s (memory advance {:.1} s, command-processor writes {:.1} s, resolve {:.1} s: first walk {:.1} s, late memory {:.1} s of which late page reads {:.1} s)",
            parts.join(", "),
            t_phase.elapsed().as_secs_f64() - prev,
            advance_ns as f64 / 1e9,
            cp_ns as f64 / 1e9,
            resolve_all_ns as f64 / 1e9,
            first_ns as f64 / 1e9,
            late_ns as f64 / 1e9,
            late_read_ns as f64 / 1e9
        ));
        slowest.sort_unstable_by(|a, b| b.cmp(a));
        let over = slowest.iter().filter(|s| s.0 > 10_000_000).count();
        notes.push(format!(
            "drive timing: {} of {} resolved ops took over 10 ms ({:.1} s together); slowest (ms, op, [parallel phase, post-pass, serial redos, heap] ms, pages populated, guard loads, map reads): {:?}",
            over,
            slowest.len(),
            slowest.iter().take(over).map(|s| s.0).sum::<u64>() as f64 / 1e9,
            slowest.iter().take(8).map(|s| (s.0 / 1_000_000, s.1, s.2)).collect::<Vec<_>>()
        ));
    }
    if warm_pool {
        use std::sync::atomic::Ordering::Relaxed;
        warm_state.stop.store(true, Relaxed);
        notes.push(format!(
            "program warm-up: the pool had done {} of {} loads when the op loop ended",
            warm_state.done.load(Relaxed),
            warm_state.jobs.get().map_or(0, Vec::len)
        ));
    }    out_ops.sort_by_key(|o| o.ordinal);
    Ok(Driven {
        ops: out_ops,
        map,
        scan_ops: ops.len(),
        resolved_before,
        notes,
        heap_packets,
        versions,
        cp_written,
    })
}
