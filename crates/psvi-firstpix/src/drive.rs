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

/// A uniform buffer fill (kind 1, 1-4 dword elements of one replicated dword value) of `buffers[resource]`: (base, bytes, value).
fn fill_of(uf: &psvi_shader::UniformFill, buffers: &[[u32; 4]]) -> Option<(u64, u64, u32)> {
    if uf.kind != 1 || !(1..=4).contains(&uf.words) {
        return None;
    }
    let d = buffers.get(uf.resource as usize)?;
    let mut w = [0u32; 8];
    w[..4].copy_from_slice(d);
    let (base, bytes) = psvi_resolve::resolve::vsharp_range(&w);
    (base != 0 && bytes != 0).then_some((base, bytes, uf.value))
}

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
pub fn drive<'c>(
    cap: &'c Capture,
    oracle_ops: &[psvi_oracle::OpRecord],
    want: std::ops::Range<u64>,
    programs: &Programs,
    resolve_prefix: bool,
    heap: Option<&HeapDrive<'_>>,
) -> Result<Driven<'c>, Error> {
    let mut notes = Vec::new();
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

    // ---- resolve ----
    let registry = Registry::from_capture(cap);
    let mut stage = ResolveStage::new(programs, psvi_resolve::derive::HostConfig::default())
        .map_err(|e| Error::Stage(format!("resolve stage: {e}")))?;
    for m in registry.maps.values() {
        stage.register_shader(*m);
    }
    let mut snaps = SnapshotStore::default();
    let first_call = ops.first().map_or(0, |o| o.call);
    let mut map =
        GuestMap::new(cap, first_call).map_err(|e| Error::Stage(format!("guest map: {e}")))?;
    let _ = psvi_shader::install_walker_fault_handler();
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
        if want_call > map.ordinal() {
            let pages = map
                .advance(want_call)
                .map_err(|e| Error::Stage(format!("guest map advance: {e}")))?;
            stage.cpu_wrote(&pages);
            if let Some(h) = heap {
                heap_written(h, &map, &pages);
            }
        }
        if let Some(si) = site_of[i] {
            while next_cp < chain.cp_writes.len() && chain.cp_writes[next_cp].before_site <= si {
                if let Some((a, n)) = apply_cp(&map, &chain.cp_writes[next_cp].write) {
                    stage.cp_wrote(a, n);
                    if let Some(h) = heap
                        && let Ok(mut m) = h.mirror.lock()
                    {
                        m.apply_written(a..a + n, &Tables(&map));
                    }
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
        let t_op = std::time::Instant::now();
        let out = WalkerGuard::scoped(map.guard_counts(), &load, || {
            stage.resolve_op(&reader, &inp)
        })
        .map_err(|e| Error::Stage(format!("walker guard: {e}")))?;
        let resolve_ns = t_op.elapsed().as_nanos() as u64;
        let mut out = out;
        // The image heap answers the op's acquisitions (zero-work ops acquire nothing).
        let mut heap_requests = Vec::new();
        let mut heap_errors: Vec<(u8, String)> = Vec::new();
        let mut uniform_fill = None;
        // Dispatches without a heap: walk again for the translator's uniform-fill proof.
        if matches!(op.op, Op::Dispatch(_)) && target.is_some() {
            for st in out.stages.iter().filter(|st| st.heap.is_empty()) {
                let Some(plan) = &st.plan else { continue };
                let input = WalkInput {
                    flags: 0,
                    user_data: &st.desc.user_data,
                    shader_base: st.desc.code_addr,
                    memory: Some(&reader),
                    workgroup_counts: st.desc.workgroup_counts,
                    indirect_args_address: st.desc.indirect_args,
                    image_heap: None,
                    heap_rows: Some(&rows),
                };
                if let Ok(Ok(Some(f))) = WalkerGuard::scoped(map.guard_counts(), &load, || {
                    scratch.walk(plan, &input).map(|w| {
                        let uf = w.uniform_fill();
                        if std::env::var_os("PSVI_FP_FILLS").is_some() && uf.kind != 0 {
                            eprintln!("[psvi-firstpix] op index {i}: uniform fill {uf:?}");
                        }
                        let b: Vec<[u32; 4]> = w
                            .buffers()
                            .iter()
                            .map(|d| [d.dwords[0], d.dwords[1], d.dwords[2], d.dwords[3]])
                            .collect();
                        fill_of(&uf, &b)
                    })
                }) {
                    uniform_fill = Some(f);
                }
            }
        }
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
                let walked = WalkerGuard::scoped(map.guard_counts(), &load, || {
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
                    Ok(Ok((m, uf))) => {
                        if matches!(op.op, Op::Dispatch(_)) {
                            uniform_fill = fill_of(&uf, &m.buffers);
                        }
                        m
                    }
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
    out_ops.sort_by_key(|o| o.ordinal);
    Ok(Driven {
        ops: out_ops,
        map,
        scan_ops: ops.len(),
        resolved_before,
        notes,
        heap_packets,
    })
}
