//! Offline replay of a reference capture through the SHARED rendering path
//! (`psvi_backend::render::Renderer`), for equivalence with the offline harness and for
//! measurements.
//!
//! `psvi-render-replay --trace <dir> --oracle <dir> [--capture <dir>] (--frame F | --pass N)
//! [--compare 1,4,5] [--unit pass|frame] [--out <dir>] [--no-gpu] [--no-validation]`
//!
//! Inputs: the same scan + resolve drive the harness uses (psvi-firstpix `drive`, late memory
//! for GPU-dependent walks, no image heap), the shader store from `PSVI_SHADER_STORE`. Every op
//! goes through the renderer; the harness-only parts stay here: the module-equality refusal
//! against the reference (GPU rule 1), seeds (frame mode: the capture's GPU state at the window
//! start; single-pass mode: earlier golden pass images), readbacks compared with the golden
//! pass images (byte equality plus the harness's metrics).
//!
//! GPU (`PSVI_ALLOW_REAL_GPU=1`; run under `flock ~/.psvi-gpu.lock`): kernel log checked before
//! and after, validation on unless `--no-validation`, pre-submit log `<out>/presubmit.log`,
//! VRAM checked after every unit (stop above 12 GiB).
//!
//! Shortcuts (all counted in the METER section at the end):
//! - `--from-capture a,b --gpu-memory-call C` (or `PSVI_FP_PASSES_FROM_CAPTURE` /
//!   `PSVI_FP_GPU_MEMORY_CALL`): those passes stay off the GPU; their buffer outputs are supplied
//!   from the capture's memory at call C (the emulator's write-back), their targets from golden
//!   end images, and their dependants run ([`psvi_backend::render::Lowering::host_provided`]).
//!   Outputs the capture cannot supply (page-table writes, unreadable ranges) stay tainted.
//! - SRT guard (on; `--no-srt-strict` off): an op whose flattened SRT differs from the
//!   reference's in a pointer-like word (`psvi_firstpix::srt`) is refused.
//! - Units of at most `--unit-ops` (default 64) ops, each waited for, so a hang names its unit.
//! - `PSVI_RENDER_THREAD_DIMS` as in the live host (default `arena`): indirect thread-dimension
//!   dispatches are dispatched directly; with `arena` each starts a unit and its argument words
//!   are read back from the upload arena after every earlier op completed; `guest` reads guest
//!   memory as of the op; `gpu` keeps them indirect (the behaviour before); `device` keeps them
//!   indirect with the GPU turning the thread counts into the dispatch (no unit start, no
//!   readback) for ops whose module has the thread-extent binding, `arena` for the others.
//!
//! `--gpu-resolve FILE` (opt-in, iterations; [`psvi_replayd::gpu_resolve`]): ops whose walks
//! load words an earlier op of the window writes resolve on the words earlier runs read back
//! from their arena (FILE). The first op not covered yet is a deferral point: the run stops
//! before it, appends the words and exits with status 3 ("run again"). Without a device
//! (`--no-gpu`) FILE's words are used and the deferral point is only reported.
//!
//! Memory as of the op (default; `--window-end-memory` off): pages no op of the window writes
//! are read as the unit's first op saw them (the drive's page versions) and reported changed
//! between units. Pages GPU ops of the window write start in the arena as the window's first
//! op saw them (not as the window end, which holds the reference's results of the window's own
//! ops written back); later only the CPU's changes are entered. Image-heap textures beyond `PSVI_HEAP_VRAM_MIB` (6144) of VRAM go to host
//! memory, so every element is resident (`PSVI_HEAP_BUDGET_MIB`, 16384). Passes with GPU-written
//! buffer ranges in the capture (golden/buffers) compare them with the arena after the pass.

use std::cell::RefCell;
use std::collections::HashMap;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use ash::vk;
use psvi_backend::render::{
    Assist, TargetDecl, DeviceConfig, DeviceHalf, GpuDependentPolicy, LowerConfig, ModuleSource, OpIn, PipelineDesc,
    PipelineRequests, RegFacts, Renderer, SeedImage, Seeds,
};
use psvi_compile::service::{BuildMode, Compiler};
use psvi_compile::store::{BuiltPipeline, DriverCacheConfig, PipelineRequest, StoreCompiler};
use psvi_pipeline::bind_facts::BindFacts;
use psvi_record::bind::GuestRead;
use psvi_record::lower::DbRegs;
use psvi_record::pipelines::{PipelineSource, Slot, bound_from_built};
use psvi_replayd::gpu_resolve::{self, RunWords};
use psvi_trace::Trace;
use psvi_trace::gold::{Aspect, DataStatus, GoldenTarget, ImageQuery, PassKind, Role};

const USAGE: &str = "usage: psvi-render-replay --trace <dir> --oracle <dir> [--capture <dir>] (--frame F [--last N] | --pass N) [--compare 1,4,5] [--no-compare-buffers] [--compare-buffers 49,122] [--unit pass|frame] [--out <dir>] [--no-gpu] [--no-validation] [--op-refusals] [--repeat N] [--no-texture-cache] [--per-frame-arena] [--heap-target-reads] [--whole-arena-reads] [--from-capture 15,.. --gpu-memory-call C] [--unit-ops 64] [--no-srt-strict] [--reserve-batch-mib 256] [--pictures DIR] [--no-srt-judge] [--omit-srt-refused] [--op-info a,b] [--window-end-memory] [--late-changes P] [--omit-ops a-b,c] [--isolate] [--gold-buffers-before] [--append-list ADDR:RECORD_BYTES]... [--gpu-resolve FILE] [--dump-before OP --dump-ranges ADDR:LEN,..] [--page-faults] [--fault-pages FILE] [--zero-start ADDR:LEN,..]";

/// Whether the environment variable `k` is `1`.
fn env_on(k: &str) -> bool {
    std::env::var(k).is_ok_and(|v| v == "1")
}

struct Mem<'a, 'c>(&'a psvi_guestmap::GuestMap<'c>);
impl GuestRead for Mem<'_, '_> {
    fn read(&self, addr: u64, out: &mut [u8]) -> bool {
        self.0.read(addr, out)
    }
    /// A range check against the map's reserved spans (no page is populated).
    fn readable_len(&self, addr: u64, size: u64) -> u64 {
        let mut end = addr;
        for (s, n) in self.0.regions() {
            if s <= end && end < s + n {
                end = s + n;
            } else if s > end {
                break;
            }
            if end >= addr.saturating_add(size) {
                break;
            }
        }
        // Page granular, as the probing default.
        size.min(end.saturating_sub(addr))
    }
}

/// Guest memory with host-supplied ranges: bytes inside a provided range come from the
/// capture's memory at the write-back call (outputs of a pass kept off the GPU).
struct FcMem<'a, 'c> {
    base: Mem<'a, 'c>,
    late: Option<psvi_capture::GuestMemory<'c>>,
    /// Provided ranges (start, end), sorted, disjoint after `normalize`.
    ranges: RefCell<Vec<(u64, u64)>>,
    /// `--memory-as-of-op`: page versions of the window (the drive's [`MemVersions`]); reads
    /// return each page as the op `cur` saw it instead of the window-end memory.
    versions: Option<&'a psvi_firstpix::drive::MemVersions>,
    cur: std::cell::Cell<u64>,
    /// Page versions of pages GPU ops of the window write (kept apart from `versions`: their
    /// later versions hold the reference's GPU results written back). Read as of `cur` only
    /// while `gpu_start` is set: the arena's first copies of the window's buffer ranges (and of
    /// the fault pages) take the window start's bytes, not the window end's; every other read
    /// (walks, guards) keeps the map's own (window-end) bytes.
    gpu_versions: Option<&'a psvi_firstpix::drive::MemVersions>,
    gpu_start: std::cell::Cell<bool>,
    /// `--isolate`: golden bytes of GPU-written buffer ranges of earlier passes (start, end,
    /// bytes of exactly that span), sorted and disjoint; they win over every other source.
    gold: RefCell<Vec<(u64, u64, &'a [u8])>>,
    /// `--zero-start ADDR:LEN,..` (diagnostic): these ranges read as zeros (the capture's CPU
    /// memory of a GPU-only buffer is stale; the reference's GPU copy may hold zeros there).
    zero: Vec<(u64, u64)>,
}
impl<'a> FcMem<'a, '_> {
    /// `--isolate`: `[lo, lo + data.len())` reads `data` from now on (the newest record wins:
    /// overlapped parts of older records are cut away).
    fn gold_put(&self, lo: u64, data: &'a [u8]) {
        let hi = lo + data.len() as u64;
        if data.is_empty() {
            return;
        }
        let mut v = self.gold.borrow_mut();
        let mut out: Vec<(u64, u64, &'a [u8])> = Vec::with_capacity(v.len() + 2);
        for &(a, b, d) in v.iter() {
            if b <= lo || a >= hi {
                out.push((a, b, d));
                continue;
            }
            if a < lo {
                out.push((a, lo, &d[..(lo - a) as usize]));
            }
            if b > hi {
                out.push((hi, b, &d[(hi - a) as usize..]));
            }
        }
        out.push((lo, hi, data));
        out.sort_unstable_by_key(|x| x.0);
        *v = out;
    }
    fn gold_bytes(&self) -> u64 {
        self.gold.borrow().iter().map(|x| x.1 - x.0).sum()
    }
}
impl FcMem<'_, '_> {
    fn provide(&self, lo: u64, hi: u64) {
        let mut v = self.ranges.borrow_mut();
        v.push((lo, hi));
        v.sort_unstable();
        let mut out: Vec<(u64, u64)> = Vec::with_capacity(v.len());
        for &(a, b) in v.iter() {
            match out.last_mut() {
                Some(l) if a <= l.1 => l.1 = l.1.max(b),
                _ => out.push((a, b)),
            }
        }
        *v = out;
    }
}
/// Overwrites the parts of `out` (guest bytes at `addr`) on pages `v` versions with the newest
/// version the op `cur` sees; a page whose newest seen version is the last one (the map's own)
/// is left as read.
fn as_of_version(v: &psvi_firstpix::drive::MemVersions, cur: u64, addr: u64, out: &mut [u8]) {
    let end = addr.saturating_add(out.len() as u64);
    let mut page = addr & !4095;
    while page < end {
        if let Some(list) = v.get(&page) {
            let k = list.partition_point(|e| e.0 <= cur);
            if k < list.len() {
                let src = &list[k.saturating_sub(1)].1;
                let (lo, hi) = (page.max(addr), (page + 4096).min(end));
                let o = (lo - addr) as usize;
                let po = (lo - page) as usize;
                let n = (hi - lo) as usize;
                out[o..o + n].copy_from_slice(&src[po..po + n]);
            }
        }
        page += 4096;
    }
}

impl GuestRead for FcMem<'_, '_> {
    fn read(&self, addr: u64, out: &mut [u8]) -> bool {
        if !self.base.read(addr, out) {
            return false;
        }
        let gpu = self.gpu_versions.filter(|_| self.gpu_start.get());
        for v in [self.versions, gpu].into_iter().flatten() {
            as_of_version(v, self.cur.get(), addr, out);
        }
        let end = addr.saturating_add(out.len() as u64);
        for &(a, b) in self.zero.iter().filter(|r| r.0 < end && addr < r.1) {
            let (lo, hi) = (a.max(addr), b.min(end));
            let o = (lo - addr) as usize;
            out[o..o + (hi - lo) as usize].fill(0);
        }
        if let Some(late) = &self.late {
            let v = self.ranges.borrow();
            let i = v.partition_point(|r| r.1 <= addr);
            for &(a, b) in v[i..].iter().take_while(|r| r.0 < end) {
                let (lo, hi) = (a.max(addr), b.min(end));
                let o = (lo - addr) as usize;
                let _ = late.read(lo, &mut out[o..o + (hi - lo) as usize]);
            }
        }
        let g = self.gold.borrow();
        let i = g.partition_point(|r| r.1 <= addr);
        for &(a, b, d) in g[i..].iter().take_while(|r| r.0 < end) {
            let (lo, hi) = (a.max(addr), b.min(end));
            let o = (lo - addr) as usize;
            out[o..o + (hi - lo) as usize].copy_from_slice(&d[(lo - a) as usize..(hi - a) as usize]);
        }
        true
    }
    fn readable_len(&self, addr: u64, size: u64) -> u64 {
        self.base.readable_len(addr, size)
    }
}

/// `--isolate`: the reference's GPU-written words for the drive's late walks (golden/buffers):
/// point 0 = what the passes before the op's pass left, point 1 = also the op's own pass's end.
/// One pass's record: (pass, first op, last op, ranges (address, bytes) sorted by address).
type GoldPass<'t> = (u32, u64, u64, Vec<(u64, &'t [u8])>);
struct GoldWords<'t> {
    /// By pass number.
    passes: Vec<GoldPass<'t>>,
}
impl<'t> GoldWords<'t> {
    fn new(trace: &'t Trace) -> Self {
        let mut passes: Vec<GoldPass<'t>> = trace
            .gold()
            .pass_buffers()
            .iter()
            .map(|pb| {
                let mut v: Vec<(u64, &'t [u8])> = pb
                    .ranges
                    .iter()
                    .filter(|r| r.status == DataStatus::Ok)
                    .filter_map(|r| Some((r.address, trace.golden_bytes(&r.data)?)))
                    .collect();
                v.sort_unstable_by_key(|x| x.0);
                (pb.pass, pb.first_op.max(0) as u64, pb.last_op.max(0) as u64, v)
            })
            .collect();
        passes.sort_unstable_by_key(|x| x.0);
        Self { passes }
    }
}
impl psvi_firstpix::drive::LateWords for GoldWords<'_> {
    fn points(&self) -> usize {
        2
    }
    fn word(&self, ord: u64, point: usize, addr: u64) -> Option<[u8; 4]> {
        // The op's pass: the last record starting at or before it.
        let k = self.passes.partition_point(|p| p.1 <= ord);
        let upto = if point == 0 && k > 0 && ord <= self.passes[k - 1].2 { k - 1 } else { k };
        for (_, _, _, v) in self.passes[..upto].iter().rev() {
            let i = v.partition_point(|r| r.0 <= addr);
            if i > 0 {
                let (a, d) = v[i - 1];
                let o = (addr - a) as usize;
                if let Some(w) = d.get(o..o + 4) {
                    return Some([w[0], w[1], w[2], w[3]]);
                }
            }
        }
        None
    }
    fn name(&self, point: usize) -> String {
        if point == 0 { "golden before the op's pass".into() } else { "golden at the op's pass end".into() }
    }
}

/// `--isolate`: image writes of `ops` into golden targets `tgt` whose end images the host
/// supplies: the image and its memory are no longer tainted by a refused writer. Returns how
/// many tainted writes were covered.
fn untaint_target_writes(lower: &mut psvi_backend::render::Lowering, ops: &[OpIn<'_>], tgt: &[u64]) -> usize {
    let mut n = 0;
    for op in ops {
        let Some(w) = op.op.kind.shader_work() else { continue };
        let first = w.accesses.start as usize;
        for (i, a) in op.seg.op_accesses(w).iter().enumerate() {
            use psvi_ir::resolved::AccessUsage as U;
            if !a.write || !matches!(a.usage, U::Sampled | U::StorageImage) || !tgt.contains(&a.range.address) {
                continue;
            }
            let base = op.seg.canonical_base(a.range.address);
            let mut hit = lower.image_tainted(base);
            lower.host_provided_image(base);
            for cr in op.seg.canonical_ranges(first + i) {
                hit |= lower.tainted(cr.address, cr.address + cr.bytes).is_some();
                lower.untaint(cr.address, cr.address + cr.bytes);
            }
            n += usize::from(hit);
        }
    }
    n
}

/// `--isolate`: of the bytes where the run (`got`) differs from the reference (`want`), how many
/// the run left as its input memory held them (`input`, the pass's input bytes). Returns
/// `Some((record bytes, records))` when `got` and `want` hold the same multiset of records of
/// 4, 8, 16 or 32 bytes in another order (an atomic append list), smallest size first.
fn reordered_records(got: &[u8], want: &[u8]) -> Option<(usize, u64)> {
    if got.len() != want.len() || got == want {
        return None;
    }
    [4usize, 8, 16, 32].into_iter().filter(|&r| got.len() >= 2 * r).find_map(|r| {
        match psvi_trace::gold::compare_records(got, want, r) {
            psvi_trace::gold::RecordCompare::Reordered { records } => Some((r, records)),
            _ => None,
        }
    })
}

/// (differing, unwritten). All differing bytes unwritten means no op of the run changed them:
/// either the reference's ops wrote there and ours did not, or the reference's buffer started
/// from other bytes than the run's memory (frame start: GPU state the capture does not hold).
fn unwritten_diffs(got: &[u8], want: &[u8], input: &[u8]) -> (usize, usize) {
    let (mut differ, mut unwritten) = (0, 0);
    for ((g, w), i) in got.iter().zip(want).zip(input) {
        if g != w {
            differ += 1;
            unwritten += usize::from(g == i);
        }
    }
    (differ, unwritten)
}

/// A pass with an op refused up front stays one unit only when a refusal drops the whole pass
/// (`atomic`): then none of it may reach the GPU. With per-op refusals it is split into units
/// like any other pass, so memory as of op (unit cuts, CPU changes entered between units)
/// applies to it.
fn whole_pass_unit(atomic: bool, refused_up_front: bool) -> bool {
    atomic && refused_up_front
}

/// Memory as of op: how many of the next ops (`tags`, at least one, at most `chunk`) form one
/// unit. Ops of a unit read the memory of its first op, so the unit ends before the first op
/// that reads a page a change event (`events`: (first op that sees it, page), sorted) inside
/// the unit replaced, i.e. with `tags[0] < ord <= tags[i]` (a DMA copy the command processor
/// makes right before a dispatch that reads its destination: pass 3 op 707 of gold-1d read
/// the previous frame's copy). `reads(tag)`: the op's read ranges (address, bytes).
fn unit_len<'r>(
    tags: &[u64],
    chunk: usize,
    events: &[(u64, u64)],
    reads: impl Fn(u64) -> &'r [(u64, u64)],
) -> usize {
    let n = chunk.min(tags.len()).max(1);
    let Some(&first) = tags.first() else { return n };
    let lo = events.partition_point(|e| e.0 <= first);
    for (i, &t) in tags.iter().enumerate().take(n).skip(1) {
        let hi = events.partition_point(|e| e.0 <= t);
        let r = reads(t);
        if !r.is_empty()
            && events[lo..hi]
                .iter()
                .any(|&(_, pg)| r.iter().any(|&(a, b)| a < pg + 4096 && pg < a.saturating_add(b)))
        {
            return i;
        }
    }
    n
}

/// Arena thread dimensions (`PSVI_RENDER_THREAD_DIMS=arena`): how many of the next ops go into
/// one unit, `dims[i]` telling whether op `i` is an indirect thread-dimension dispatch. Such an
/// op starts a unit: the host submits every earlier op, waits for it and reads the op's
/// argument words back from the arena before pushing it (only the first op of a push takes
/// them, as in the live host). At least one op.
fn dims_unit_len(dims: &[bool]) -> usize {
    dims.iter().skip(1).position(|&d| d).map_or(dims.len(), |p| p + 1).max(1)
}

/// `--isolate`: how the golden bytes `w` of one recorded GPU-written range become the run's
/// memory, per 64 KiB canonical granule: (canonical start, end, offset into `w`, same). `canon`
/// is the range's canonical split (pieces in range order). `same` granules hold what the run
/// read back (`got`) already, so only their taint is dropped; the others are supplied (the
/// arena reads them again). Without a read-back (a skipped pass, or `--no-gpu` where nothing
/// is read back) every granule is supplied.
fn gold_granules(canon: &[(u64, u64)], w: &[u8], got: Option<&[u8]>) -> Vec<(u64, u64, usize, bool)> {
    const G: u64 = 64 << 10;
    let mut out = Vec::new();
    let mut off = 0usize;
    for &(c0, cn) in canon {
        let mut a = 0u64;
        while a < cn {
            let n = (cn - a).min(G - ((c0 + a) & (G - 1)));
            let (lo, hi) = (off + a as usize, off + (a + n) as usize);
            let same = got.is_some_and(|g| g.get(lo..hi).is_some() && g.get(lo..hi) == w.get(lo..hi));
            out.push((c0 + a, c0 + a + n, lo, same));
            a += n;
        }
        off += cn as usize;
    }
    out
}

/// `--isolate`: the golden bytes `w` of the recorded range at `address` become the run's memory
/// (guest and canonical addresses) and are untainted (see [`gold_granules`]). Returns the bytes
/// supplied to the arena.
fn gold_supply<'a>(
    mem: &FcMem<'a, '_>,
    amap: &psvi_ir::alias::AliasMap,
    lower: &mut psvi_backend::render::Lowering,
    address: u64,
    w: &'a [u8],
    got: Option<&[u8]>,
) -> u64 {
    mem.gold_put(address, w);
    let mut canon = Vec::new();
    amap.canonical(address, w.len() as u64, &mut canon);
    let mut off = 0usize;
    for &(c0, cn) in &canon {
        if c0 != address + off as u64 {
            mem.gold_put(c0, &w[off..off + cn as usize]);
        }
        off += cn as usize;
    }
    let mut supplied = 0;
    for (lo, hi, _, same) in gold_granules(&canon, w, got) {
        if same {
            lower.untaint(lo, hi);
        } else {
            lower.host_provided(lo, hi);
            supplied += hi - lo;
        }
    }
    supplied
}

/// The words (4-byte aligned runs, as byte offsets) in which page version `new` differs from the
/// version before it: what the CPU wrote between the two. A word is taken whole (a byte the
/// write left equal is part of the value written).
fn cpu_delta_words(old: &[u8], new: &[u8]) -> Vec<(usize, usize)> {
    let mut out: Vec<(usize, usize)> = Vec::new();
    for (i, (a, b)) in old.chunks(4).zip(new.chunks(4)).enumerate() {
        if a != b {
            let (s, e) = (i * 4, i * 4 + b.len());
            match out.last_mut() {
                Some(l) if l.1 == s => l.1 = e,
                _ => out.push((s, e)),
            }
        }
    }
    out
}

/// The CPU wrote `w` at guest `address` on a page GPU ops write too: these bytes (and only
/// these) are read again by the arena, at the guest and the canonical addresses.
fn cpu_supply<'a>(
    mem: &FcMem<'a, '_>,
    amap: &psvi_ir::alias::AliasMap,
    lower: &mut psvi_backend::render::Lowering,
    address: u64,
    w: &'a [u8],
) {
    mem.gold_put(address, w);
    lower.memory_changed(address, address + w.len() as u64);
    let mut canon = Vec::new();
    amap.canonical(address, w.len() as u64, &mut canon);
    let mut off = 0usize;
    for &(c0, cn) in &canon {
        if c0 != address + off as u64 {
            mem.gold_put(c0, &w[off..off + cn as usize]);
            lower.memory_changed(c0, c0 + cn);
        }
        off += cn as usize;
    }
}

/// The capture's change events on GPU-written pages also carry the reference's OWN GPU results
/// written back to guest memory (gold-1d pass 34: the dispatch counts at 0x10a4623e00 that ops
/// 2111.. compute appear as a change seen by op 2789). Entering them would replace the run's
/// results with the reference's. A changed word inside a golden GPU-written range (`outputs`:
/// start, end, writer ops) that one of its writers wrote between the previous version (`from`,
/// inclusive) and this one (`to`, exclusive) is such a write-back and is left out, unless a
/// command-processor write of CPU-known bytes (`cp`: (first op that sees it, start, end), from
/// the drive's [`psvi_firstpix::drive::Driven::cp_written`]) explains the change: that is a
/// write in the stream (gold-1d pass 34: the WRITE_DATA of 0xe0 bytes at 0x10a469bfc8 seen by
/// op 2669 puts the SRT pointers ops 2730.. load inside op 2375's golden range). `runs`: the
/// changed byte runs (offsets into page `pg`, word aligned); returns the runs that remain.
fn without_writebacks(
    outputs: &[(u64, u64, Vec<u64>)],
    cp: &[(u64, u64, u64)],
    pg: u64,
    runs: &[(usize, usize)],
    from: u64,
    to: u64,
) -> Vec<(usize, usize)> {
    let cp_hit: Vec<(u64, u64)> = cp
        .iter()
        .filter(|(o, a, b)| from < *o && *o <= to && *a < pg + 4096 && pg < *b)
        .map(|(_, a, b)| (*a, *b))
        .collect();
    let hit: Vec<(u64, u64)> = outputs
        .iter()
        .filter(|(a, b, w)| *a < pg + 4096 && pg < *b && w.iter().any(|&o| from <= o && o < to))
        .map(|(a, b, _)| (*a, *b))
        .collect();
    if hit.is_empty() {
        return runs.to_vec();
    }
    let mut out: Vec<(usize, usize)> = Vec::new();
    for &(s, e) in runs {
        let mut i = s;
        while i < e {
            let j = (i + 4).min(e);
            let addr = pg + i as u64;
            if !hit.iter().any(|&(a, b)| a <= addr && addr < b) || cp_hit.iter().any(|&(a, b)| a <= addr && addr < b) {
                match out.last_mut() {
                    Some(l) if l.1 == i => l.1 = j,
                    _ => out.push((i, j)),
                }
            }
            i = j;
        }
    }
    out
}

/// The value the CPU gave the word at `a` in the newest of `events` (those not entered into the
/// arena yet; (op, page, version index), in order) that op `o` sees and that changed the word:
/// (the event's op, value).
fn cpu_word(
    versions: &psvi_firstpix::drive::MemVersions,
    events: &[(u64, u64, usize)],
    o: u64,
    a: u64,
) -> Option<(u64, u32)> {
    let (pg, off) = (a & !4095, (a & 4092) as usize);
    let list = versions.get(&pg)?;
    events
        .iter()
        .take_while(|e| e.0 <= o)
        .filter(|e| e.1 == pg)
        .filter_map(|&(e, _, k)| {
            let (old, new) = (&list[k - 1].1[off..off + 4], &list[k].1[off..off + 4]);
            (old != new).then(|| (e, u32::from_le_bytes([new[0], new[1], new[2], new[3]])))
        })
        .last()
}

/// The word at `a` in the newest of the command-processor writes `cp` (not entered into the
/// arena yet, in ordinal order) that op `o` sees: (the write's op, value).
fn cp_word(cp: &[psvi_firstpix::drive::CpWritten], o: u64, a: u64) -> Option<(u64, u32)> {
    cp.iter()
        .take_while(|w| w.ordinal <= o)
        .filter(|w| w.address <= a && a + 4 <= w.address + w.data.len() as u64)
        .map(|w| {
            let i = (a - w.address) as usize;
            (w.ordinal, u32::from_le_bytes([w.data[i], w.data[i + 1], w.data[i + 2], w.data[i + 3]]))
        })
        .last()
}

/// Outputs supplied from the capture (counters).
#[derive(Default)]
struct FcStats {
    ranges: u64,
    bytes: u64,
    uncovered: u64,
    /// Supplied bytes equal to the run's memory (not re-read by the arena).
    same: u64,
    examples: Vec<String>,
}

/// Supplies the buffer (and non-target image) writes of `ops` from the capture's memory at the
/// write-back call: provided ranges of `mem`, untainted and re-read by the arena. Page-table
/// writes are not covered here; unreadable ranges are counted as uncovered.
fn provide_writes(
    lower: &mut psvi_backend::render::Lowering,
    mem: &FcMem<'_, '_>,
    late: &psvi_capture::GuestMemory<'_>,
    ops: &[&OpIn<'_>],
    tgt: &[u64],
    st: &mut FcStats,
) {
    let mut tmp = vec![0u8; 1 << 20];
    let mut seen: std::collections::HashSet<(u64, u64)> = Default::default();
    for op in ops {
        let Some(w) = op.op.kind.shader_work() else { continue };
        let first = w.accesses.start as usize;
        for (i, a) in op.seg.op_accesses(w).iter().enumerate() {
            use psvi_ir::resolved::AccessUsage as U;
            if !a.write || matches!(a.usage, U::ImageHeap | U::PageTable) {
                continue;
            }
            let image = matches!(a.usage, U::Sampled | U::StorageImage);
            let (addr, bytes) = (a.range.address, a.range.bytes);
            if image && tgt.contains(&addr) {
                // A golden target: its end image supplies the contents (image and memory).
                lower.host_provided_image(op.seg.canonical_base(addr));
                for cr in op.seg.canonical_ranges(first + i) {
                    lower.untaint(cr.address, cr.address + cr.bytes);
                }
                continue;
            }
            if !seen.insert((addr, bytes)) {
                continue;
            }
            let mut ok = bytes > 0;
            let mut off = 0u64;
            while ok && off < bytes {
                let n = (bytes - off).min(tmp.len() as u64) as usize;
                ok = late.read(addr + off, &mut tmp[..n]).is_ok();
                off += n as u64;
            }
            if !ok {
                st.uncovered += 1;
                if st.examples.len() < 8 {
                    st.examples.push(format!(
                        "op {}: {:?} {addr:#x}+{bytes:#x} unreadable at the write-back call",
                        op.tag, a.usage
                    ));
                }
                continue;
            }
            st.ranges += 1;
            st.bytes += bytes;
            mem.provide(addr, addr + bytes);
            // Only granules whose capture bytes differ from the run's memory are re-read by the
            // arena (the page-table rule's comparison): re-reading all of a pass's outputs
            // staged ~1.1 GiB in the frame region (gold-1b frame 0, pass 15) and overflowed it.
            const G: u64 = 64 << 10;
            let (mut x, mut y) = (vec![0u8; G as usize], vec![0u8; G as usize]);
            for cr in op.seg.canonical_ranges(first + i) {
                let (a, b) = (cr.address, cr.address + cr.bytes);
                mem.provide(a, b);
                let mut g = a & !(G - 1);
                while g < b {
                    let (lo, hi) = (g.max(a), (g + G).min(b));
                    g += G;
                    let n = (hi - lo) as usize;
                    let same = mem.base.read(lo, &mut x[..n])
                        && late.read(lo, &mut y[..n]).is_ok()
                        && x[..n] == y[..n];
                    if same {
                        st.same += n as u64;
                        lower.untaint(lo, hi);
                    } else {
                        lower.host_provided(lo, hi);
                    }
                }
            }
            if image {
                lower.host_provided_image(op.seg.canonical_base(addr));
            }
        }
    }
}

/// An assist that refuses every op of a group whose earlier chunk was dropped (the group's
/// targets already got their golden contents).
struct RefuseRest(String);
impl Assist for RefuseRest {
    fn check(&self, _op: &OpIn<'_>) -> Option<String> {
        Some(self.0.clone())
    }
    fn atomic_groups(&self) -> bool {
        true
    }
}

/// One target's comparison with its golden image (the bytes, the harness's metrics, the picture
/// and the raw dumps). It runs on a worker thread, so the render thread goes on with the next
/// pass meanwhile.
struct CmpJob {
    pass: u32,
    t: GoldenTarget,
    got: Vec<u8>,
    want: Vec<u8>,
    pcfg: psvi_firstpix::frame::RunConfig,
    final_pass: bool,
    /// Picture name prefix: the run's identity (replay, frame, assisted or strict).
    picture_prefix: String,
    out: Option<PathBuf>,
}

/// What a [`CmpJob`] found: its output lines and the meter's figures.
struct CmpDone {
    pass: u32,
    same: bool,
    diff_bytes: u64,
    lines: Vec<String>,
    busy: std::time::Duration,
}

fn run_cmp(j: CmpJob) -> CmpDone {
    let t0 = Instant::now();
    let (pass, t, got) = (j.pass, &j.t, &j.got[..]);
    let want = psvi_firstpix::gold::Texels {
        format: t.format,
        layout: t.layout,
        bytes: &j.want,
    };
    let n = want.bytes.len().min(got.len());
    let same = got.len() >= want.bytes.len() && got[..n] == want.bytes[..n];
    let diff = if same {
        0
    } else {
        got[..n].iter().zip(&want.bytes[..n]).filter(|(a, b)| a != b).count()
    };
    let mut lines = vec![format!(
        "  pass {pass} {}{} {}: {} ({} of {} bytes differ from golden)",
        t.role.name(),
        t.slot,
        t.aspect.name(),
        if same { "IDENTICAL" } else { "DIFFERENT" },
        diff,
        n
    )];
    // The harness's own metrics on our bytes (same tolerance policy and lines).
    if let Ok(cr) = psvi_firstpix::report::compare_target(&j.pcfg, t, got, &want, None, j.final_pass) {
        for l in cr.lines.iter().take(2) {
            lines.push(format!("    {l}"));
        }
        if let Some(p) = &cr.png {
            let name = p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
            let q = p.with_file_name(format!("{}{name}", j.picture_prefix));
            if std::fs::rename(p, &q).is_ok() {
                lines.push(format!(
                    "    PICTURE{}: {}",
                    if j.final_pass { " (FINAL PASS)" } else { "" },
                    q.display()
                ));
            }
        }
    }
    if let Some(o) = &j.out {
        let stem = format!("pass{pass:03}-{}{}-{}", t.role.name(), t.slot, t.aspect.name());
        let _ = std::fs::write(o.join(format!("{stem}.raw")), &got[..n]);
        let _ = std::fs::write(o.join(format!("{stem}.golden.raw")), want.bytes);
        lines.push(format!(
            "    target vk format {} (view {}), {}x{}",
            t.format, t.view_format, t.layout.width, t.layout.height
        ));
    }
    CmpDone {
        pass,
        same,
        diff_bytes: diff as u64,
        lines,
        busy: t0.elapsed(),
    }
}

/// Worker threads for [`CmpJob`]s: the machine's hardware threads less three, at least one
/// (`std::thread::available_parallelism`; with the render thread that leaves two hardware
/// threads free on any machine, so it stays usable; `PSVI_COMPARE_THREADS=N` overrides, 0 = on
/// the render thread as before). Results come back in submission order, so the output reads as
/// before.
struct CmpPool {
    tx: Option<std::sync::mpsc::SyncSender<(usize, CmpJob)>>,
    rx: std::sync::mpsc::Receiver<(usize, CmpDone)>,
    workers: Vec<std::thread::JoinHandle<()>>,
    threads: usize,
    submitted: usize,
    next: usize,
    ready: std::collections::BTreeMap<usize, CmpDone>,
    /// Work done by the jobs (summed over threads) and time the render thread waited for them.
    busy: std::time::Duration,
    waited: std::time::Duration,
}

impl CmpPool {
    /// `inline`: no threads (measurement repeats: nothing else may load the CPU).
    fn new(inline: bool) -> Self {
        let threads = if inline {
            0
        } else {
            std::env::var("PSVI_COMPARE_THREADS")
                .ok()
                .and_then(|v| v.trim().parse::<usize>().ok())
                .unwrap_or_else(|| {
                    std::thread::available_parallelism().map_or(1, |n| n.get().saturating_sub(3).max(1))
                })
        };
        // The queue is bounded: a job holds two images, and a render thread that is ahead of
        // the workers waits instead of piling them up.
        let (tx, jobs) = std::sync::mpsc::sync_channel::<(usize, CmpJob)>(threads.max(1));
        let (done, rx) = std::sync::mpsc::channel::<(usize, CmpDone)>();
        let jobs = Arc::new(Mutex::new(jobs));
        let workers = (0..threads)
            .filter_map(|i| {
                let (jobs, done) = (Arc::clone(&jobs), done.clone());
                std::thread::Builder::new()
                    .name(format!("psvi-compare-{i}"))
                    .spawn(move || {
                        loop {
                            let next = jobs.lock().ok().and_then(|q| q.recv().ok());
                            let Some((k, j)) = next else { break };
                            let pass = j.pass;
                            let d = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run_cmp(j)))
                                .unwrap_or_else(|_| CmpDone {
                                    pass,
                                    same: false,
                                    diff_bytes: 0,
                                    lines: vec![format!("  pass {pass}: the comparison of a target panicked (counted as differing)")],
                                    busy: Default::default(),
                                });
                            if done.send((k, d)).is_err() {
                                break;
                            }
                        }
                    })
                    .ok()
            })
            .collect::<Vec<_>>();
        Self {
            tx: Some(tx),
            rx,
            threads: workers.len(),
            workers,
            submitted: 0,
            next: 0,
            ready: Default::default(),
            busy: Default::default(),
            waited: Default::default(),
        }
    }

    fn submit(&mut self, j: CmpJob) {
        let k = self.submitted;
        self.submitted += 1;
        if self.threads == 0 {
            self.ready.insert(k, run_cmp(j));
            return;
        }
        let t0 = Instant::now();
        if let Some(tx) = &self.tx {
            if let Err(e) = tx.send((k, j)) {
                // No worker left: on this thread.
                let (_, j) = e.0;
                self.ready.insert(k, run_cmp(j));
            }
        }
        self.waited += t0.elapsed();
    }

    /// The finished comparisons, in submission order; `all`: waits for every submitted one.
    fn take(&mut self, all: bool) -> Vec<CmpDone> {
        let t0 = Instant::now();
        let mut out = Vec::new();
        loop {
            while let Ok((k, d)) = self.rx.try_recv() {
                self.ready.insert(k, d);
            }
            while let Some(d) = self.ready.remove(&self.next) {
                self.next += 1;
                self.busy += d.busy;
                out.push(d);
            }
            if !all || self.next == self.submitted {
                break;
            }
            match self.rx.recv() {
                Ok((k, d)) => {
                    self.ready.insert(k, d);
                }
                Err(_) => break,
            }
        }
        if all {
            self.waited += t0.elapsed();
        }
        out
    }
}

impl Drop for CmpPool {
    fn drop(&mut self) {
        self.tx = None;
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
    }
}

/// Prints finished comparisons and enters them into the meter.
fn apply_cmp(done: Vec<CmpDone>, meter: &mut [PassMeter], all_ok: &mut bool) {
    use std::io::Write;
    let mut o = std::io::stdout().lock();
    for d in done {
        *all_ok &= d.same;
        if let Some(m) = meter.iter_mut().find(|m| m.pass == d.pass) {
            if d.same {
                m.identical += 1;
            } else {
                m.differing += 1;
                m.diff_bytes += d.diff_bytes;
            }
        }
        for l in &d.lines {
            let _ = writeln!(o, "{l}");
        }
    }
}

/// Per pass of the meter.
#[derive(Default, Clone)]
struct PassMeter {
    pass: u32,
    ops: u32,
    refused: u32,
    skipped: Option<String>,
    identical: u32,
    differing: u32,
    diff_bytes: u64,
    no_target: u32,
    /// GPU-written buffer ranges of the pass compared with the capture's (golden/buffers).
    buf_compared: u32,
    buf_matching: u32,
    /// First differing buffer range: address, writer ops.
    buf_first: Option<(u64, Vec<u64>)>,
}

/// Binding facts from the shader store (the translator's module views).
struct StoreFacts<'s> {
    store: &'s psvi_shader::Store,
    cache: RefCell<HashMap<u64, Option<Arc<BindFacts>>>>,
}

impl ModuleSource for StoreFacts<'_> {
    fn facts(&self, id: u64) -> Option<Arc<BindFacts>> {
        if let Some(f) = self.cache.borrow().get(&id) {
            return f.clone();
        }
        // (live modules are inserted into the cache up front)
        let f = self
            .store
            .find_module(id)
            .ok()
            .and_then(|i| self.store.load_module(i).ok())
            .and_then(|m| psvi_compile::facts::bind_facts(id, &m))
            .map(Arc::new);
        self.cache.borrow_mut().insert(id, f.clone());
        f
    }
}

/// Pipelines: descriptions interned to keys; built through psvi-compile's store compiler on
/// first resolve (policy Wait: identical output).
struct Pipes {
    /// Translate requests of the modules emitted live (call programs), by module id.
    live: HashMap<u64, Arc<psvi_compile::translate::TranslateRequest>>,
    reqs: Mutex<Vec<PipelineRequest>>,
    compiler: Option<StoreCompiler>,
    built: Mutex<HashMap<u64, Arc<BuiltPipeline>>>,
    failed: Mutex<Vec<String>>,
}

impl PipelineRequests for Pipes {
    fn request(&self, d: &PipelineDesc) -> u64 {
        let r = match d {
            PipelineDesc::Graphics { key, rect } => {
                let mut r = psvi_firstpix::pipes::graphics_request(**key, rect);
                if let PipelineRequest::Graphics { translate, .. } = &mut r {
                    translate.extend(key.stage_ids.iter().filter_map(|id| self.live.get(id).cloned()));
                }
                r
            }
            PipelineDesc::Compute { module_id } => {
                psvi_firstpix::pipes::compute_request(*module_id, self.live.get(module_id))
            }
        };
        let mut v = self.reqs.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(i) = v.iter().position(|x| *x == r) {
            return i as u64;
        }
        v.push(r);
        v.len() as u64 - 1
    }
}

impl PipelineSource for Pipes {
    fn resolve(&self, key: u64) -> (Slot, Option<Arc<dyn std::any::Any + Send + Sync>>) {
        if let Some(b) = self.built.lock().ok().and_then(|m| m.get(&key).cloned()) {
            return (Slot::Ready(bound_from_built(&b)), Some(b));
        }
        let Some(req) = self
            .reqs
            .lock()
            .ok()
            .and_then(|v| v.get(key as usize).cloned())
        else {
            return (Slot::SafeLane, None);
        };
        let Some(c) = &self.compiler else {
            return (Slot::SafeLane, None);
        };
        // No lock around the driver compile: the record stage resolves a unit's pipelines on
        // several threads at once (psvi_record::stage), and a compile takes seconds.
        let r = c.compile(&req, BuildMode::Optimized).map_err(|e| format!("{e:?}"));
        match r {
            Ok(b) => {
                let b = Arc::new(b);
                if let Ok(mut m) = self.built.lock() {
                    m.insert(key, Arc::clone(&b));
                }
                (Slot::Ready(bound_from_built(&b)), Some(b))
            }
            Err(e) => {
                if let Ok(mut f) = self.failed.lock() {
                    f.push(format!("pipeline {key}: {e}"));
                }
                (Slot::SafeLane, None)
            }
        }
    }
}

/// Seeds from the trace: frame mode = GPU state at the window start; single-pass mode also the
/// latest earlier golden pass image.
struct TraceSeeds<'t> {
    trace: &'t Trace,
    /// (chain pass number, target) of every golden target of the run.
    targets: Vec<(u32, GoldenTarget)>,
    frame_mode: bool,
    first_pass: u32,
    /// Bytes of seed textures handed out (staged in the arena's frame region): count, bytes.
    texture_bytes: std::cell::Cell<(u64, u64)>,
}

impl Seeds for TraceSeeds<'_> {
    fn has_texture(&self, address: u64, width: u32, height: u32) -> bool {
        let gold = self.trace.gold();
        if !self.frame_mode
            && gold.passes().iter().any(|p| {
                p.pass < self.first_pass
                    && p.kind == PassKind::Pass
                    && p.targets.iter().any(|t| {
                        t.guest_address == address
                            && t.layout.width == width
                            && t.layout.height == height
                            && t.status == DataStatus::Ok
                            && t.data.is_some()
                            && t.aspect != Aspect::Stencil
                    })
            })
        {
            return true;
        }
        let q = ImageQuery {
            width: Some(width),
            height: Some(height),
            ..Default::default()
        };
        gold.lookup(address, &q).iter().any(|m| {
            if !m.mismatches.is_empty() {
                return false;
            }
            let img = &gold.gpu_images()[m.index];
            let f = vk::Format::from_raw(img.backing.format as i32);
            let asp = if psvi_backend::render::tex::format_aspects(f) == psvi_record::aspect::COLOR
            {
                Aspect::Color
            } else {
                Aspect::Depth
            };
            img.subresource(asp, 0, 0)
                .is_some_and(|s| s.status == DataStatus::Ok)
        })
    }

    fn texture(&self, address: u64, width: u32, height: u32) -> Option<SeedImage> {
        let gold = self.trace.gold();
        if !self.frame_mode {
            for p in gold
                .passes()
                .iter()
                .rev()
                .filter(|p| p.pass < self.first_pass && p.kind == PassKind::Pass)
            {
                if let Some(t) = p.targets.iter().find(|t| {
                    t.guest_address == address
                        && t.layout.width == width
                        && t.layout.height == height
                        && t.status == DataStatus::Ok
                        && t.data.is_some()
                        && t.aspect != Aspect::Stencil
                }) && let Some(b) = self.trace.golden_bytes(&t.data)
                {
                    println!(
                        "  seed: texture {address:#x} {width}x{height} from golden pass {} (vk {})",
                        p.pass, t.format
                    );
                    return Some(SeedImage {
                        format: vk::Format::from_raw(t.format as i32),
                        extent: [width, height, 1],
                        layers: 1,
                        volume: false,
                        levels: vec![(0, 1, [width, height, 1], b.to_vec())],
                    });
                }
            }
        }
        let q = ImageQuery {
            width: Some(width),
            height: Some(height),
            ..Default::default()
        };
        for m in gold.lookup(address, &q) {
            if !m.mismatches.is_empty() {
                continue;
            }
            let img = &gold.gpu_images()[m.index];
            let f = vk::Format::from_raw(img.backing.format as i32);
            let asp = if psvi_backend::render::tex::format_aspects(f) == psvi_record::aspect::COLOR
            {
                Aspect::Color
            } else {
                Aspect::Depth
            };
            let mut levels = Vec::new();
            for l in 0..img.backing.levels.max(1) {
                let Some(s) = img.subresource(asp, l, 0) else {
                    break;
                };
                if s.status != DataStatus::Ok {
                    break;
                }
                let Some(b) = self.trace.gpu_state_bytes(&s.data) else {
                    break;
                };
                levels.push((
                    s.layout.base_layer,
                    s.layout.layers.max(1),
                    [s.layout.width, s.layout.height, s.layout.depth.max(1)],
                    b.to_vec(),
                ));
            }
            if levels.is_empty() {
                continue;
            }
            let (n, b) = self.texture_bytes.get();
            let add: usize = levels.iter().map(|l| l.3.len()).sum();
            self.texture_bytes.set((n + 1, b + add as u64));
            return Some(SeedImage {
                format: f,
                extent: [
                    img.backing.width,
                    img.backing.height,
                    img.backing.depth.max(1),
                ],
                layers: img.backing.layers.max(1),
                volume: img.backing.image_type == 2,
                levels,
            });
        }
        None
    }

    fn target_start(&self, address: u64, width: u32, height: u32, aspect: u8) -> Option<Vec<u8>> {
        self.layer_start(address, 0, width, height, aspect)
    }

    fn target_layer_start(&self, base: u64, layer: u32, width: u32, height: u32, aspect: u8) -> Option<Vec<u8>> {
        self.layer_start(base, layer, width, height, aspect)
    }

    fn target_layers(&self, address: u64, width: u32, height: u32, _aspect: u8) -> Option<u32> {
        let golden = self
            .targets
            .iter()
            .filter(|(_, t)| t.guest_address == address && t.layout.width == width && t.layout.height == height)
            .map(|(_, t)| t.layout.base_layer + 1)
            .max()
            .unwrap_or(1);
        Some(gold_layers(self.trace, address, width, height).max(golden))
    }
}

/// Array layers of the reference's GPU-state image of the surface at `address` (1 if none): the
/// array a render target of that surface is made with.
fn gold_layers(trace: &Trace, address: u64, width: u32, height: u32) -> u32 {
    let q = ImageQuery {
        width: Some(width),
        height: Some(height),
        ..Default::default()
    };
    let gold = trace.gold();
    gold.lookup(address, &q)
        .iter()
        .filter(|m| m.mismatches.is_empty())
        .map(|m| &gold.gpu_images()[m.index])
        .filter(|i| i.key.address == address && i.backing.image_type != 2)
        .map(|i| i.backing.layers)
        .max()
        .unwrap_or(1)
        .max(1)
}

impl TraceSeeds<'_> {
    /// Start contents of layer `layer` of the target at `address`: the golden target of that
    /// layer if the window has one, else any golden target at the address read at `layer`.
    fn layer_start(&self, address: u64, layer: u32, width: u32, height: u32, aspect: u8) -> Option<Vec<u8>> {
        let want = if aspect == psvi_record::aspect::STENCIL {
            Aspect::Stencil
        } else if aspect == psvi_record::aspect::DEPTH {
            Aspect::Depth
        } else {
            Aspect::Color
        };
        let at = |t: &GoldenTarget| {
            t.guest_address == address && t.layout.width == width && t.layout.height == height && t.aspect == want
        };
        let (pass, mut t) = self
            .targets
            .iter()
            .find(|(_, t)| at(t) && t.layout.base_layer == layer)
            .or_else(|| self.targets.iter().find(|(_, t)| at(t)))
            .copied()?;
        t.layout.base_layer = layer;
        let (src, tex) = psvi_firstpix::gold::start(self.trace, pass, &t, self.frame_mode);
        println!(
            "  seed: target {address:#x} layer {layer} {width}x{height} aspect {aspect}: start {src:?} ({} bytes)",
            tex.as_ref().map_or(0, |t| t.bytes.len())
        );
        if let (Some(d), Some(t)) = (std::env::var_os("PSVI_RENDER_DUMP_SEEDS"), &tex) {
            let _ = std::fs::write(
                std::path::Path::new(&d).join(format!("start-{address:x}-{aspect}.raw")),
                t.bytes,
            );
        }
        // Undefined starts are zero (the renderer clears to zero).
        tex.map(|t| t.bytes.to_vec())
    }
}

/// The offline shortcuts ([`Assist`]): late memory (the drive re-resolved GPU-dependent walks
/// over frame-end memory and checked their modules), the oracle check (GPU rule 1: modules equal
/// the reference's; ops the drive could not resolve completely are refused too, as in the
/// harness) and the harness's pass semantics (a pass with a refused op is not rendered; its
/// targets get the golden end images).
struct ReplayAssist<'t> {
    refuse: HashMap<u64, String>,
    /// Refusals by the SRT guard (also in `refuse`).
    srt_refused: u32,
    /// `--omit-srt-refused`: SRT-guard refusals left out of their pass instead (outputs from
    /// the capture); not in `refuse`.
    omit: std::collections::HashSet<u64>,
    /// Ops whose flattened SRT differs from the reference's in a pointer-like word, per pass
    /// (all ops, also those refused for another reason).
    srt_per_pass: std::collections::BTreeMap<u32, u32>,
    /// Ops resolved on the run's own GPU words (`--gpu-resolve`) that differ from the reference
    /// and run all the same (ordinal, what differs): there the reference's bits only report
    /// (another module = another specialization of the same program; another pointer = a valid
    /// descriptor the run's GPU put elsewhere). Validity is what refuses.
    own_words: Vec<(u64, String)>,
    trace: &'t Trace,
    chain: &'t [psvi_trace::gold::GoldenPass],
    atomic: bool,
}

impl<'t> ReplayAssist<'t> {
    #[allow(clippy::too_many_arguments)]
    fn new(
        ops: &[psvi_firstpix::drive::PassOp],
        oracle: &psvi_oracle::OracleDump,
        facts: &dyn ModuleSource,
        trace: &'t Trace,
        chain: &'t [psvi_trace::gold::GoldenPass],
        atomic: bool,
        from_capture: &[u32],
        gpu_memory_call: Option<u32>,
        reference: &psvi_firstpix::srt::ReferenceSrts,
        srt_guard: Option<&dyn Fn(u64) -> bool>,
        omit_srt: bool,
    ) -> Self {
        let mut omit = std::collections::HashSet::new();
        let mut refuse = HashMap::new();
        let mut srt_refused = 0u32;
        let mut srt_per_pass: std::collections::BTreeMap<u32, u32> = Default::default();
        let mut own_words: Vec<(u64, String)> = Vec::new();
        for po in ops {
            // The walk ran on words this run's GPU produced: the reference's bits are no guard
            // for it (TEST ORACLE: module id and pointer equality only say "not the reference's
            // run"), validity is (SAFETY: resolved completely, heap answered, pointers that
            // differ are mapped guest pointers on both sides).
            let own = po.run_data;
            let srt = srt_guard.map(|m| (reference, m));
            if let (Some((refs, mapped)), Some(seg), Some(c)) = (
                srt,
                &po.contract,
                chain.iter().find(|c| c.ops().contains(&po.ordinal)),
            ) && seg.ops.iter().filter_map(|o| o.kind.shader_work()).any(|w| {
                w.stages.get(&seg.stages).iter().any(|sb| {
                    let (a, n) = (sb.flat_srt.start as usize, sb.flat_srt.len as usize);
                    refs.get(&(po.ordinal, u32::from(sb.slot)))
                        .zip(seg.words.get(a..a + n))
                        .is_some_and(|(f, ours)| psvi_firstpix::srt::pointer_diff(ours, f, mapped).is_some())
                })
            }) {
                *srt_per_pass.entry(c.pass).or_default() += 1;
            }
            if let Some(c) = chain.iter().find(|c| c.ops().contains(&po.ordinal))
                && from_capture.contains(&c.pass)
            {
                refuse.insert(
                    po.ordinal,
                    format!(
                        "from capture (pass {} off the GPU: buffer outputs from the capture's memory at call {}, targets from golden)",
                        c.pass,
                        gpu_memory_call.unwrap_or(0)
                    ),
                );
                continue;
            }
            let (Some(seg), Some(lr)) = (&po.contract, &po.resolved) else {
                continue;
            };
            let Some(w) = seg.ops.iter().find_map(|o| o.kind.shader_work()) else {
                continue;
            };
            let why = if !po.stage_errors.is_empty() || !lr.unresolved.is_empty() {
                Some(format!("unresolved {:?}", po.stage_errors))
            } else if po.heap_requests.is_empty()
                && w.stages.get(&seg.stages).iter().any(|sb| {
                    sb.module
                        .module_id
                        .and_then(|m| facts.facts(m))
                        .is_some_and(|f| f.uses_image_heap())
                })
            {
                Some("image-heap module but no heap acquisition answered by the mirror".into())
            } else {
                let orec = &oracle.ops[po.ordinal as usize];
                let mismatch = w.stages.get(&seg.stages).iter().find_map(|sb| {
                    let i = usize::from(sb.slot.min(3));
                    let sl = &orec.slots[i];
                    let m = sb.module.module_id.unwrap_or(0);
                    (sl.present() && sl.module_id != 0 && m != 0 && m != sl.module_id).then(|| {
                        // What selected another module: the specialization field(s) that differ
                        // from the reference's (diagnostics).
                        let detail = lr
                            .stages
                            .iter()
                            .find(|x| x.slot == sb.slot)
                            .zip(reference.get(&(po.ordinal, u32::from(sb.slot))))
                            .map_or(String::new(), |(st, r)| {
                                let ours = psvi_shader::Specialization::decode(&st.specialization)
                                    .map(|s| s.to_oracle_bytes())
                                    .unwrap_or_default();
                                let d = psvi_firstpix::srt::specialization_diff(&ours, &r.specialization);
                                if d.is_empty() {
                                    " (specialization equal to the reference's)".to_string()
                                } else {
                                    format!(" (specialization: {})", d.join("; "))
                                }
                            });
                        format!(
                            "module mismatch slot {i}: {m:016x} vs reference {:016x}{detail}",
                            sl.module_id
                        )
                    })
                });
                match mismatch {
                    // Another specialization of the same program, selected by the descriptors
                    // this run's GPU built: reported, the op runs on its own module.
                    Some(m) if own => {
                        own_words.push((po.ordinal, m));
                        None
                    }
                    m => m,
                }
            };
            let why = why.or_else(|| {
                let (refs, mapped) = srt?;
                w.stages.get(&seg.stages).iter().find_map(|sb| {
                    let f = refs.get(&(po.ordinal, u32::from(sb.slot)))?;
                    let (a, n) = (sb.flat_srt.start as usize, sb.flat_srt.len as usize);
                    let ours = seg.words.get(a..a + n)?;
                    if own {
                        // A pointer-like pair only in our words that the op never addresses
                        // is data the GPU computed (gold-1d op 2164: counts `37a 10`).
                        let acc = seg.op_accesses(w);
                        let (accepted, bad) = psvi_firstpix::srt::pointer_diff_own_words_addressed(ours, f, mapped, &|p| {
                            psvi_backend::render::assist::op_addresses(acc, p)
                        });
                        if accepted > 0
                            && let Some(d) = psvi_firstpix::srt::pointer_diff(ours, f, mapped)
                        {
                            own_words.push((
                                po.ordinal,
                                format!(
                                    "{accepted} valid guest pointer(s) not the reference's, first: {}",
                                    psvi_firstpix::srt::describe(sb.slot, d, po.late)
                                ),
                            ));
                        }
                        let d = bad?;
                        srt_refused += 1;
                        return Some(format!(
                            "SRT guard (own GPU words: no mapped guest pointer on both sides): {}",
                            psvi_firstpix::srt::describe(sb.slot, d, po.late)
                        ));
                    }
                    let d = psvi_firstpix::srt::pointer_diff(ours, f, mapped)?;
                    srt_refused += 1;
                    Some(format!("SRT guard: {}", psvi_firstpix::srt::describe(sb.slot, d, po.late)))
                })
            });
            if let Some(w) = why {
                // Refused after all: its differences are not "reported and run".
                own_words.retain(|x| x.0 != po.ordinal);
                if omit_srt && w.starts_with("SRT guard") {
                    omit.insert(po.ordinal);
                } else {
                    refuse.insert(po.ordinal, w);
                }
            }
        }
        Self {
            omit,
            refuse,
            srt_refused,
            srt_per_pass,
            own_words,
            trace,
            chain,
            atomic,
        }
    }
}

impl Assist for ReplayAssist<'_> {
    fn check(&self, op: &OpIn<'_>) -> Option<String> {
        self.refuse.get(&op.tag).cloned()
    }
    fn late_memory(&self) -> bool {
        true
    }
    fn atomic_groups(&self) -> bool {
        self.atomic
    }
    fn skipped_group(&self, group: u64) -> Vec<(TargetDecl, u8, Vec<u8>)> {
        let Some(c) = self.chain.get(group as usize) else {
            return Vec::new();
        };
        psvi_firstpix::gold::targets(c)
            .into_iter()
            .filter_map(|t| {
                let g = psvi_firstpix::gold::expected(self.trace, &t)?;
                Some((
                    TargetDecl {
                        address: t.guest_address,
                        width: t.layout.width,
                        height: t.layout.height,
                        format: vk::Format::from_raw(t.view_format as i32),
                        color: t.role == Role::Color,
                        layer: t.layout.base_layer,
                    },
                    plan_aspect(t.aspect),
                    g.bytes.to_vec(),
                ))
            })
            .collect()
    }
}

fn plan_aspect(a: Aspect) -> u8 {
    match a {
        Aspect::Depth => psvi_record::aspect::DEPTH,
        Aspect::Stencil => psvi_record::aspect::STENCIL,
        _ => psvi_record::aspect::COLOR,
    }
}

#[allow(clippy::too_many_lines)]
/// Profiling of the measured repeat only: with `PSVI_PERF_CTL=<fifo>` (perf record
/// `--control fifo:<fifo> -D -1`), the last repeat enables and disables the counters.
fn perf_ctl(cmd: &str) {
    if let Some(p) = std::env::var_os("PSVI_PERF_CTL") {
        use std::io::Write;
        if let Ok(mut f) = std::fs::OpenOptions::new().write(true).open(p) {
            let _ = writeln!(f, "{cmd}");
        }
    }
}

/// One frame's arena upload counters.
fn print_arena(s: &psvi_record::upload::ArenaStats, frame: u32) {
    let m = |b: u64| b as f64 / (1u64 << 20) as f64;
    println!(
        "uploads frame {frame}: {:.1} MiB written by the CPU (frame region {:.1} MiB, {} new extents: {:.1} MiB read from guest memory + {:.1} MiB zero, {} refreshed ranges {:.1} MiB staged, {:.1} MiB moved on the GPU from {} retired extents, {:.1} MiB overflow, {} resets, {} shared bindings)",
        m(s.upload_bytes()),
        m(s.frame_bytes),
        s.guest_new,
        m(s.guest_new_bytes),
        m(s.zero_bytes),
        s.refreshes,
        m(s.refresh_bytes),
        m(s.migrated_bytes),
        s.retired,
        m(s.overflow_bytes),
        s.resets,
        s.shared
    );
}

/// The per-pass meter: identical / differing / refused, the first differing pass, shortcuts.
fn print_meter(
    meter: &[PassMeter],
    driven: &psvi_firstpix::drive::Driven<'_>,
    assist: &ReplayAssist<'_>,
    from_capture: &[u32],
    fc: (u64, u64, u64),
) {
    let cat = |w: &str| -> String {
        let w = w.split_once(": ").map_or(w, |x| x.1);
        let w = w.trim_start_matches("host check: ");
        let cut = w.find(|c: char| c.is_ascii_digit()).unwrap_or(w.len()).min(60);
        w[..cut].trim().to_string()
    };
    println!("METER (per pass: ops, refused, verdict):");
    let (mut ident, mut differ, mut refused, mut empty) = (0u32, 0u32, 0u32, 0u32);
    let mut reasons: std::collections::BTreeMap<String, u32> = Default::default();
    let mut first_diff = None;
    let mut first_refused = None;
    let mut buf_first = None;
    for m in meter {
        let verdict = if let Some(w) = &m.skipped {
            refused += 1;
            *reasons.entry(cat(w)).or_default() += 1;
            first_refused.get_or_insert(m.pass);
            format!("REFUSED ({w})")
        } else if m.differing > 0 {
            differ += 1;
            first_diff.get_or_insert(m.pass);
            format!("DIFFERING ({} targets, {} bytes; {} identical)", m.differing, m.diff_bytes, m.identical)
        } else if m.identical > 0 {
            ident += 1;
            format!("IDENTICAL ({} targets)", m.identical)
        } else {
            empty += 1;
            format!("NO COMPARISON ({} targets without a shared-path target)", m.no_target)
        };
        let mut w: String = verdict.chars().take(220).collect();
        if m.buf_compared > 0 {
            w.push_str(&format!("; buffers {}/{} matching", m.buf_matching, m.buf_compared));
            if let Some((a, ops)) = &m.buf_first {
                w.push_str(&format!(", first differing {a:#x} (writers {ops:?})"));
                buf_first.get_or_insert(m.pass);
            }
        }
        println!("  pass {:3}: {:4} ops, {:4} refused: {w}", m.pass, m.ops, m.refused);
    }
    let (bc, bm): (u32, u32) = meter.iter().fold((0, 0), |a, m| (a.0 + m.buf_compared, a.1 + m.buf_matching));
    if bc > 0 {
        println!("BUFFERS: {bm}/{bc} GPU-written ranges matching the capture; first pass with a differing range {buf_first:?}");
    }
    println!(
        "METER: {} passes: {ident} identical, {differ} differing, {refused} refused (golden end images copied), {empty} without comparison; first differing pass {first_diff:?}, first refused pass {first_refused:?}",
        meter.len()
    );
    for (k, n) in &reasons {
        println!("  refused passes by reason: {n:4}  {k}");
    }
    let late = driven.ops.iter().filter(|o| o.late).count();
    let late_changed = driven.ops.iter().filter(|o| o.late_changed).count();
    let picks = driven.ops.iter().filter(|o| o.late_oracle_pick).count();
    println!(
        "SHORTCUTS: passes from capture {from_capture:?} ({} ranges, {} MiB supplied, {} outputs uncovered); golden end images for {refused} refused passes; late memory {late} GPU-dependent ops ({late_changed} changed, {picks} memory points chosen by the reference's module); SRT guard refusals {}; ops refused up front {}",
        fc.0,
        fc.1 >> 20,
        fc.2,
        assist.srt_refused,
        assist.refuse.len()
    );
}

/// The run stopped at a `--gpu-resolve` deferral point (exit status 3: run again).
const GPU_RESOLVE_DEFERRED: &str = "GPU-RESOLVE DEFERRED";

/// The run found page faults of pages not in `--fault-pages FILE` yet: its results are not
/// final (exit status 3, "run again").
const PAGE_FAULTS_AGAIN: &str = "PAGE-FAULTS";

/// `--fault-pages FILE` / `--page-faults`: the bench form of the renderer's page-fault handling
/// (`psvi_backend::render::faults`). A replayed frame cannot be "one frame later" as in the
/// reference, where a faulted page is mapped after the fault: the pages a run faults on are
/// appended to FILE (hex, one per line), the next run enters FILE's pages into the arena before
/// the window, and a run that found new pages ends with status 3.
struct FaultBench {
    file: Option<PathBuf>,
    /// `--page-faults`: a line per scan (also "none").
    verbose: bool,
    /// Pages appended to the file by this run.
    new_pages: usize,
    /// Without a file or `--page-faults`: faulted pages seen at the pass ends (zeros read).
    unseen: usize,
}

impl FaultBench {
    fn on(&self) -> bool {
        self.verbose || self.file.is_some()
    }

    /// Scans the fault bitmap after the submitted work completed (`label`: which work), reports,
    /// and with a file remembers the new pages (entered into the arena for the units after this).
    fn step(&mut self, r: &mut Renderer<'_>, mem: &dyn GuestRead, label: &str) -> Result<(), String> {
        if !self.on() {
            // Without `--fault-pages` the reads stay zeros: say so instead of comparing a run
            // whose ops silently read zeros (pass 34's op 2674 built degenerate boxes that way).
            if let Some(f) = r.take_page_faults().filter(|f| !f.is_empty()) {
                self.unseen += f.pages.len();
                println!(
                    "  page faults {label}: {} guest pages read by device address had no page-table entry (the shaders read zeros); results are not final: run with --fault-pages FILE",
                    f.pages.len()
                );
            }
            return Ok(());
        }
        let Some(f) = r.take_page_faults() else {
            return Ok(());
        };
        if f.is_empty() {
            if self.verbose {
                println!("  page faults {label}: none");
            }
            return Ok(());
        }
        let page = r.fault_pages.page_bytes();
        let runs = psvi_backend::render::faults::page_runs(f.pages.iter().copied(), page);
        let probe = |a: u64| {
            let mut b = [0u8; 1];
            mem.read(a, &mut b)
        };
        let in_capture = f.pages.iter().filter(|p| (0..page).step_by(4096).any(|o| probe(**p + o))).count();
        let known = f.pages.iter().filter(|p| r.fault_pages.contains(**p)).count();
        println!(
            "  page faults {label}: {} guest pages ({} KiB) read by device address had no page-table entry (the shaders read zeros); {in_capture} mapped in the capture's memory, {known} from the fault-pages file; {} heap rows; {} runs{}",
            f.pages.len(),
            (f.pages.len() as u64 * page) >> 10,
            f.heap_rows.len(),
            runs.len(),
            runs.iter()
                .take(if self.verbose { 24 } else { 4 })
                .map(|(a, n)| format!("\n      {a:#x}+{n:#x}"))
                .collect::<String>()
        );
        if let Some(file) = &self.file {
            let new = r.enter_fault_pages(&f.pages, mem);
            if !new.is_empty() {
                use std::io::Write;
                let text: String = new.iter().map(|p| format!("{p:x}\n")).collect();
                std::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(file)
                    .and_then(|mut o| o.write_all(text.as_bytes()))
                    .map_err(|e| format!("{}: {e}", file.display()))?;
                self.new_pages += new.len();
                println!(
                    "  page faults {label}: {} new pages appended to {} and entered into the arena for the units after this (this run's results are not final)",
                    new.len(),
                    file.display()
                );
            }
        }
        Ok(())
    }
}

/// The run stopped at a `--dump-before` op after writing its dumps (exit status 0).
const DUMP_BEFORE_DONE: &str = "DUMP-BEFORE";

fn main() -> ExitCode {
    // Before the first module, layout and lowering: this host binds the loop report buffer.
    eprintln!(
        "psvi-render-replay: loop report {} ({}; one line per unit in the pre-submit log)",
        if psvi_pipeline::fuel::host_binds_report() { "on" } else { "off" },
        psvi_pipeline::fuel::REPORT_ENV
    );
    let args: Vec<String> = std::env::args().skip(1).collect();
    let arg = |n: &str| {
        args.iter()
            .position(|a| a == n)
            .and_then(|i| args.get(i + 1))
            .cloned()
    };
    let flag = |n: &str| args.iter().any(|a| a == n);
    let (Some(trace_dir), Some(oracle_dir)) = (
        arg("--trace").map(PathBuf::from),
        arg("--oracle").map(PathBuf::from),
    ) else {
        eprintln!("{USAGE}");
        return ExitCode::from(2);
    };
    let fail = |w: &str, e: String| {
        eprintln!("{w}: {e}");
        ExitCode::FAILURE
    };
    let trace = match Trace::open(&trace_dir) {
        Ok(t) => t,
        Err(e) => return fail("trace", e.to_string()),
    };
    let frame: Option<u32> = arg("--frame").and_then(|v| v.parse().ok());
    let single: Option<u32> = arg("--pass").and_then(|v| v.parse().ok());
    let last_pass: u32 = arg("--last")
        .and_then(|v| v.parse().ok())
        .unwrap_or(u32::MAX);
    let chain: Vec<psvi_trace::gold::GoldenPass> = trace
        .gold()
        .passes()
        .iter()
        .filter(|p| {
            p.kind == PassKind::Pass
                && p.pass <= last_pass
                && match (frame, single) {
                    (Some(f), _) => p.frame == f,
                    (None, Some(n)) => p.pass == n,
                    _ => false,
                }
        })
        .cloned()
        .collect();
    if chain.is_empty() {
        eprintln!("{USAGE}\nno golden passes selected");
        return ExitCode::from(2);
    }
    let compare: Vec<u32> = match arg("--compare") {
        Some(s) => s.split(',').filter_map(|x| x.trim().parse().ok()).collect(),
        None => chain.iter().map(|c| c.pass).collect(),
    };
    let per_frame = arg("--unit").as_deref() == Some("frame");
    let no_gpu = flag("--no-gpu");
    let out = arg("--out").map(PathBuf::from);
    if let Some(o) = &out {
        let _ = std::fs::create_dir_all(o);
    }
    let cap_dir = arg("--capture")
        .map(PathBuf::from)
        .or_else(|| oracle_dir.parent().map(PathBuf::from));
    let Some(cap_dir) = cap_dir else {
        eprintln!("--capture needed");
        return ExitCode::from(2);
    };
    let Some(store_dir) = std::env::var_os("PSVI_SHADER_STORE").map(PathBuf::from) else {
        eprintln!("set PSVI_SHADER_STORE");
        return ExitCode::from(2);
    };
    if !psvi_shader::available() {
        eprintln!("psvi-shader built against the stub: set KYTY_SHADER_LIB_DIR at build time");
        return ExitCode::from(2);
    }
    let _ = psvi_shader::init(false, true);
    let cap = match psvi_capture::Capture::open_with(&cap_dir, &psvi_capture::OpenOptions::lean()) {
        Ok(c) => c,
        Err(e) => return fail("capture", e.to_string()),
    };
    let oracle = match psvi_oracle::OracleDump::open(&oracle_dir) {
        Ok(o) => o,
        Err(e) => return fail("oracle", e.to_string()),
    };
    let programs = match psvi_resolve::programs::Programs::open(&store_dir) {
        Ok(p) => p,
        Err(e) => return fail("store", e.to_string()),
    };
    let ops_range = chain[0].ops().start..chain[chain.len() - 1].ops().end;
    println!(
        "render-replay: {} golden passes {}..={} (oracle ops {}..{}), unit per {}, {}",
        chain.len(),
        chain[0].pass,
        chain[chain.len() - 1].pass,
        ops_range.start,
        ops_range.end,
        if per_frame { "frame" } else { "pass" },
        if no_gpu {
            "dry run (no device)"
        } else {
            "device"
        }
    );
    // ---- device ----
    let ctx = if no_gpu {
        None
    } else {
        let h = psvi_firstpix::safety::kernel_hits();
        if !h.is_empty() {
            return fail(
                "kernel log",
                format!("GPU trouble before the run, not starting: {h:?}"),
            );
        }
        match psvi_vk::Context::with_options(
            &psvi_vk::ContextConfig {
                app_name: "psvi-render-replay".into(),
                policy: psvi_vk::DevicePolicy::RealGpuIfAllowed,
                validation: !flag("--no-validation"),
                print_validation: true,
                // Diagnostic `PSVI_RR_SYNC_VALIDATION=1`: the layer's synchronization
                // validation (missing barriers between ops are reported as hazards).
                sync_validation: env_on("PSVI_RR_SYNC_VALIDATION"),
            },
            &psvi_vk::DeviceOptions {
                robust_buffer_access2: true,
                robust_image_access2: true,
                ..Default::default()
            },
        ) {
            Ok(c) => {
                if c.caps().is_cpu {
                    return fail(
                        "device",
                        "a CPU device was selected (PSVI_ALLOW_REAL_GPU=1?)".into(),
                    );
                }
                println!(
                    "device: {} ({}); maxStorageBufferRange {} bytes",
                    c.caps().device_name,
                    c.caps().driver_name,
                    c.caps().limits.max_storage_buffer_range
                );
                Some(c)
            }
            Err(e) => return fail("vulkan", e.to_string()),
        }
    };
    // Z16 with stencil: resolve takes the capture's format (its golden depth images are in it);
    // the device has to support it (NVIDIA has no D16_UNORM_S8_UINT, the reference took
    // D24_UNORM_S8_UINT there).
    {
        let capture = programs.capture_host().z16_stencil_format;
        let source = if programs.stored_z16_stencil_format().is_some() {
            "the store's pipeline keys"
        } else {
            "default, the store's pipeline keys do not tell"
        };
        match &ctx {
            Some(c) => {
                let device = psvi_backend::render::z16_stencil_format(c);
                println!(
                    "depth host format (Z16 with stencil): capture {capture:?} ({source}), device {device:?}{}",
                    if device == capture {
                        ""
                    } else {
                        " -- MISMATCH: the reference would take the device's format here; the capture's is kept (its golden depth images are in it)"
                    }
                );
            }
            None => println!("depth host format (Z16 with stencil): capture {capture:?} ({source})"),
        }
    }
    let heap_cap = programs
        .store()
        .info()
        .map(|i| i.profile.image_heap_capacity)
        .unwrap_or(psvi_pipeline::layout::IMAGE_HEAP_CAPACITY);

    // ---- image heap: set 1 and the slot arena first (its device addresses go into the walks'
    // flattened SRTs); without a device an offline mirror with placeholder addresses ----
    let (gpu_heap, mirror) = match &ctx {
        Some(c) => match psvi_imageheap::GpuHeap::new(
            c,
            psvi_imageheap::HeapConfig {
                capacity: heap_cap,
                arena_bytes: 128 << 20,
            },
        ) {
            Ok((h, arena)) => {
                if h.capacity() != heap_cap {
                    println!(
                        "image heap: device capacity {} differs from the store's {heap_cap}",
                        h.capacity()
                    );
                }
                let m = psvi_imageheap::Mirror::new(
                    Box::new(psvi_imageheap::mirror::TranslatorClassifier),
                    Box::new(arena),
                    h.capacity(),
                );
                (Some(h), m)
            }
            Err(e) => return fail("image heap", e.to_string()),
        },
        None => (None, psvi_imageheap::Mirror::offline()),
    };
    let mirror = Mutex::new(mirror);
    let heap_batch_of = |ord: u64| {
        chain
            .iter()
            .position(|c| c.ops().contains(&ord))
            .unwrap_or(chain.len().saturating_sub(1)) as u64
            + 1
    };
    // ---- the harness's drive (scan + resolve, late memory, the heap mirror's re-walks) ----
    let t = Instant::now();
    // The reference's flattened SRTs: the drive's judge between release-time and late walks
    // (`--no-srt-judge` off) and the SRT guard.
    let srt_all = psvi_firstpix::srt::reference_srts(&oracle);
    let gold_words = flag("--isolate").then(|| GoldWords::new(&trace));
    // `--gpu-resolve FILE`: GPU-dependent walks on words earlier runs read back from their own
    // arena (psvi_replayd::gpu_resolve); a missing file is the first iteration.
    let gpu_resolve: Option<PathBuf> = arg("--gpu-resolve").map(PathBuf::from);
    let run_words = match gpu_resolve.as_deref().map(RunWords::load).transpose() {
        Ok(w) => w,
        Err(e) => return fail("--gpu-resolve", e.to_string()),
    };
    let mut driven = match psvi_firstpix::drive::drive_late(
        &cap,
        &oracle.ops,
        ops_range.clone(),
        &programs,
        true,
        Some(&psvi_firstpix::drive::HeapDrive {
            mirror: &mirror,
            batch_of: &heap_batch_of,
        }),
        true,
        run_words.as_ref().map(|w| &w.words),
        (!flag("--no-srt-judge")).then_some(&srt_all),
        gold_words.as_ref().map(|g| g as &dyn psvi_firstpix::drive::LateWords),
    ) {
        Ok(d) => d,
        Err(e) => return fail("drive", e.to_string()),
    };
    let drive_s = t.elapsed().as_secs_f64();
    println!(
        "drive: {:.1} s, {} ops resolved in the window",
        drive_s,
        driven.ops.len()
    );
    for n in &driven.notes {
        println!("  note: {n}");
    }
    // The drive's heap re-walk patched the slot addresses into the legacy output only: copy them
    // into the contract segment (where resolve left its placeholder).
    let fake_lo = psvi_resolve::heap::FAKE_SLOTS as u32;
    let fake_hi = (psvi_resolve::heap::FAKE_SLOTS >> 32) as u32;
    let mut patched_words = 0u64;
    for po in driven.ops.iter_mut() {
        let (Some(seg), Some(lr)) = (po.contract.as_mut(), po.resolved.as_ref()) else {
            continue;
        };
        for i in 0..seg.stages.len() {
            let sb = seg.stages[i];
            let Some(l) = lr.stages.iter().find(|x| x.slot == sb.slot) else {
                continue;
            };
            let (a, n) = (sb.flat_srt.start as usize, sb.flat_srt.len as usize);
            let Some(w) = seg.words.get_mut(a..a + n) else {
                continue;
            };
            for k in 0..n.saturating_sub(1) {
                if w[k] == fake_lo && w[k + 1] == fake_hi && k + 1 < l.flat_srt.len() {
                    w[k] = l.flat_srt[k];
                    w[k + 1] = l.flat_srt[k + 1];
                    patched_words += 2;
                }
            }
        }
    }
    let heap_packets = std::mem::take(&mut driven.heap_packets);
    // The per-op memory versions serve only the repeats' change information.
    // Memory as of each unit's first op (default; `--window-end-memory`: every read sees the
    // window-end memory, the earlier rule: textures streamed in and constants rewritten later
    // in the frame were read by earlier ops (gold-1b pass 8)).
    let as_of_op = !flag("--window-end-memory");
    if arg("--repeat").and_then(|v| v.parse::<u32>().ok()).unwrap_or(0) == 0 && !as_of_op {
        driven.versions = Default::default();
    }
    // `--memory-as-of-op`: page change events (oracle ordinal of the first op that sees the
    // change, page), in order: before each unit the pages changed since the previous unit are
    // reported to the renderer (`memory_changed`) and reads return the unit's memory.
    // Only pages no op of the window writes (CPU data: constants, streamed textures): a page a
    // GPU op writes holds GPU results in the arena, which a CPU-side version must not replace.
    let mut gpu_pages: std::collections::HashSet<u64> = Default::default();
    let mut gpu_versions: psvi_firstpix::drive::MemVersions = Default::default();
    if as_of_op {
        for po in &driven.ops {
            let Some(seg) = &po.contract else { continue };
            for w in seg.ops.iter().filter_map(|o| o.kind.shader_work()) {
                for a in seg.op_accesses(w) {
                    use psvi_ir::resolved::AccessUsage as U;
                    if !a.write || matches!(a.usage, U::PageTable | U::ImageHeap) || a.range.bytes > 1 << 32 {
                        continue;
                    }
                    let mut pg = a.range.address & !4095;
                    while pg < a.range.address + a.range.bytes {
                        gpu_pages.insert(pg);
                        pg += 4096;
                    }
                }
            }
        }
        let before = driven.versions.len();
        // A page a GPU op writes can also be written by the CPU inside the window (descriptor
        // tables whose pointers the CPU fills while a GPU op writes their counts): its versions
        // are kept apart and only the words the CPU changed from one version to the next are
        // entered into the arena (`cpu_delta_words`), so GPU results on the page stay.
        let pages: Vec<u64> = driven.versions.keys().copied().filter(|p| gpu_pages.contains(p)).collect();
        for p in pages {
            if let Some(l) = driven.versions.remove(&p) {
                gpu_versions.insert(p, l);
            }
        }
        println!(
            "memory as of op: {} of {before} versioned pages are CPU-only (not written by any op of the window: used whole); {} pages are also written by GPU ops ({} change events: only the words the CPU changed are used)",
            driven.versions.len(),
            gpu_versions.len(),
            gpu_versions.values().map(|l| l.len().saturating_sub(1)).sum::<usize>()
        );
    }
    let gpu_versions = gpu_versions;
    // `PSVI_RR_TRACE_WORD=ADDR` (diagnostics): the versions of that word the window's memory
    // records (first op that sees each version, value).
    let trace_word: Option<u64> = std::env::var("PSVI_RR_TRACE_WORD")
        .ok()
        .and_then(|v| u64::from_str_radix(v.trim().trim_start_matches("0x"), 16).ok())
        .map(|a| a & !3);
    // Command-processor writes of CPU-known bytes in the window: (first op that sees it, start,
    // end). Never taken for the reference's GPU results written back (`without_writebacks`).
    let cp_known: Vec<(u64, u64, u64)> = driven
        .cp_written
        .iter()
        .filter(|w| !w.from_shader)
        .map(|w| (w.ordinal, w.address, w.address.saturating_add(w.bytes)))
        .collect();
    // Their bytes, for the writes on pages GPU ops write: entered at their point of the stream
    // (before the first op that sees them) whatever the CPU-side versions show. A version only
    // shows the words a write changed in the CPU's memory; the GPU's copy can hold other bytes
    // there (gold-1d pass 34: the WRITE_DATA seen by op 2670 sets the V# record count at
    // 0x10a46a5868 to 1, the value the CPU memory had already, over op 2375's float in the arena;
    // op 2739's descriptor guard refused the float).
    let cp_supplies: Vec<psvi_firstpix::drive::CpWritten> = if as_of_op {
        let mut v: Vec<_> = driven
            .cp_written
            .iter()
            .filter(|w| !w.data.is_empty())
            .filter(|w| {
                let end = w.address.saturating_add(w.bytes);
                (w.address & !4095..end).step_by(4096).any(|p| gpu_pages.contains(&p))
            })
            .cloned()
            .collect();
        v.sort_by_key(|w| w.ordinal);
        v
    } else {
        Vec::new()
    };
    if let Some(a) = trace_word {
        // The window's ops whose accesses (resolved) cover the word.
        for po in &driven.ops {
            let Some(seg) = &po.contract else { continue };
            for w in seg.ops.iter().filter_map(|o| o.kind.shader_work()) {
                for x in seg.op_accesses(w) {
                    if x.range.address <= a && a < x.range.address.saturating_add(x.range.bytes) {
                        println!(
                            "trace word {a:#x}: op {} {:?} {:#x}+{:#x} read {} write {}",
                            po.ordinal, x.usage, x.range.address, x.range.bytes, x.read, x.write
                        );
                    }
                }
            }
        }
        for w in driven.cp_written.iter().filter(|w| w.address <= a && a < w.address.saturating_add(w.bytes)) {
            println!(
                "trace word {a:#x}: command-processor write {:#x}+{:#x} seen by op {}{}",
                w.address,
                w.bytes,
                w.ordinal,
                if w.from_shader { " (a copy of shader-written bytes)" } else { "" }
            );
        }
        let (pg, o) = (a & !4095, (a & 4095) as usize);
        for (what, v) in [("CPU-only", &driven.versions), ("GPU-written", &gpu_versions)] {
            if let Some(l) = v.get(&pg) {
                let s: Vec<String> = l
                    .iter()
                    .map(|(ord, b)| format!("op {ord}: {:08x}", u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])))
                    .collect();
                println!("trace word {a:#x}: {what} page, {} versions: {}", l.len(), s.join(", "));
            }
        }
    }
    // (first op that sees the change, page, version index), in order.
    let mut gpu_events: Vec<(u64, u64, usize)> = gpu_versions
        .iter()
        .flat_map(|(p, l)| l.iter().enumerate().skip(1).map(move |(k, e)| (e.0, *p, k)))
        .collect();
    gpu_events.sort_unstable();
    let mut mem_events: Vec<(u64, u64)> = if as_of_op {
        driven
            .versions
            .iter()
            .flat_map(|(p, l)| l.iter().skip(1).map(move |e| (e.0, *p)))
            .collect()
    } else {
        Vec::new()
    };
    mem_events.sort_unstable();
    // Units end before an op that reads a page changed inside the unit (`unit_len`): every
    // change event (CPU-only pages and the CPU's changes on GPU-written pages), and each op's
    // read ranges.
    let mut page_events: Vec<(u64, u64)> = mem_events.clone();
    page_events.extend(gpu_events.iter().map(|e| (e.0, e.1)));
    page_events.sort_unstable();
    let mut op_reads: HashMap<u64, Vec<(u64, u64)>> = HashMap::new();
    if as_of_op {
        for po in &driven.ops {
            let Some(seg) = &po.contract else { continue };
            for w in seg.ops.iter().filter_map(|o| o.kind.shader_work()) {
                for a in seg.op_accesses(w) {
                    use psvi_ir::resolved::AccessUsage as U;
                    if a.read && !matches!(a.usage, U::PageTable | U::ImageHeap) && a.range.bytes <= 1 << 32 {
                        op_reads.entry(po.ordinal).or_default().push((a.range.address, a.range.bytes));
                    }
                }
            }
        }
    }
    // Diagnostic `--late-changes P` (with --memory-as-of-op): the reads of pass P's ops whose
    // pages change after the pass within the window (window-end memory differs from the op's).
    if let Some(pn) = arg("--late-changes").and_then(|v| v.parse::<u32>().ok())
        && let Some(c) = chain.iter().find(|c| c.pass == pn)
    {
        let last = c.ops().end.saturating_sub(1);
        for po in driven.ops.iter().filter(|po| c.ops().contains(&po.ordinal)) {
            let Some(seg) = &po.contract else { continue };
            for w in seg.ops.iter().filter_map(|o| o.kind.shader_work()) {
                for (i, a) in seg.op_accesses(w).iter().enumerate() {
                    if a.range.bytes == 0 || a.range.bytes > 1 << 30 {
                        continue;
                    }
                    let (lo, hi) = (a.range.address & !4095, a.range.address + a.range.bytes);
                    let mut pages = 0u64;
                    let mut evs = 0u64;
                    let mut first: Option<u64> = None;
                    let mut pg = lo;
                    while pg < hi {
                        if let Some(l) = driven.versions.get(&pg) {
                            let later: Vec<u64> = l.iter().skip(1).map(|e| e.0).filter(|&o| o > last).collect();
                            if !later.is_empty() {
                                pages += 1;
                                evs += later.len() as u64;
                                first = Some(first.map_or(later[0], |f: u64| f.min(later[0])));
                            }
                        }
                        pg += 4096;
                    }
                    if pages > 0 {
                        println!(
                            "  late-changes op {}: access {i} {:?} {:#x}+{:#x} read {} write {}: {pages} pages change after pass {pn} ({evs} changes, first seen by op {first:?})",
                            po.ordinal, a.usage, a.range.address, a.range.bytes, a.read, a.write
                        );
                    }
                }
            }
        }
    }
    println!(
        "image heap: {} packets, {} slot words patched into contract segments",
        heap_packets.len(),
        patched_words
    );
    // Diagnostic `--op-info a,b,..`: the accesses of these ops (oracle ordinals).
    for ord in arg("--op-info")
        .map(|v| v.split(',').filter_map(|x| x.trim().parse::<u64>().ok()).collect::<Vec<_>>())
        .unwrap_or_default()
    {
        let Some(po) = driven.ops.iter().find(|p| p.ordinal == ord) else { continue };
        if let Some(o) = oracle.ops.get(ord as usize) {
            println!("  op-info {ord}: oracle status {} flags {:#x} kind {}; uniform fill {:?}", o.status, o.flags, o.kind, po.uniform_fill);
        }
        // Bound images: the T# words and their decode (image identity, format, tiling).
        for (si, sb) in po.resolved.iter().flat_map(|r| r.stages.iter()).enumerate() {
            for ib in &sb.images {
                let text = psvi_backend::render::lower::Lowering::describe_tsharp(&ib.tsharp, ib.dword_count);
                println!(
                    "  op-info {ord}: stage {si} image {:x?} written {}: {}",
                    ib.tsharp,
                    ib.access.written,
                    text.chars().take(400).collect::<String>()
                );
            }
        }
        let Some(seg) = &po.contract else { continue };
        for w in seg.ops.iter().filter_map(|o| o.kind.shader_work()) {
            if let Some(t) = &w.targets {
                let cs: Vec<String> = t
                    .color
                    .iter()
                    .flatten()
                    .map(|c| format!("slot {} {:#x} {}x{} fmt {}", c.slot, c.image.address, c.image.width, c.image.height, c.view_format))
                    .collect();
                println!("  op-info {ord}: targets [{}] depth {:?}", cs.join("; "), t.depth.as_ref().map(|d| d.image.address));
            }
            if let Some(st) = &w.state {
                let (a, n) = (st.colors.start as usize, st.colors.len as usize);
                for c in seg.color_states.get(a..a + n).unwrap_or(&[]) {
                    println!(
                        "  op-info {ord}: colour state slot {} fmt {} write mask {:#x} blend {} ({} {} {})",
                        c.slot, c.view_format, c.write_mask, c.blend_enable, c.color_srcblend, c.color_comb_fcn, c.color_destblend
                    );
                }
            }
            if let Some(f) = po.regs.as_ref() {
                println!(
                    "  op-info {ord}: CB_TARGET_MASK {:#010x} CB_SHADER_MASK {:#010x} CB_COLOR_CONTROL {:#010x}",
                    f.cx(0x8e),
                    f.cx(0x8f),
                    f.cx(0x202)
                );
                if w.targets.as_ref().is_some_and(|t| t.depth.is_some()) {
                    // Depth block: DB_RENDER_CONTROL, DB_DEPTH_CONTROL, DB_DEPTH_VIEW, the clear
                    // values, DB_Z_INFO / DB_STENCIL_INFO, HTile and plane bases.
                    let db = psvi_record::lower::DbRegs::from_cx(|o| f.cx(o));
                    println!(
                        "  op-info {ord}: DB_RENDER_CONTROL {:#010x} DB_DEPTH_CONTROL {:#010x} DB_DEPTH_VIEW {:#010x} DB_DEPTH_CLEAR {:?} DB_STENCIL_CLEAR {:#x} DB_Z_INFO {:#010x} DB_STENCIL_INFO {:#010x} clear {:?} htile {:x?} planes {:x?}",
                        db.render_control,
                        f.cx(0x200),
                        f.cx(0x002),
                        f32::from_bits(db.depth_clear),
                        db.stencil_clear,
                        db.z_info,
                        db.stencil_info,
                        db.clear(),
                        db.htile(),
                        db.planes()
                    );
                }
                if w.targets.is_none() {
                    // Compute: COMPUTE_NUM_THREAD_X/Y/Z, COMPUTE_USER_DATA_0..15.
                    let ud: Vec<String> = (0..16).map(|k| format!("{:08x}", f.sh(0x240 + k))).collect();
                    println!(
                        "  op-info {ord}: num_thread {:#x} {:#x} {:#x}; user data {}; op {}",
                        f.sh(0x207),
                        f.sh(0x208),
                        f.sh(0x209),
                        ud.join(" "),
                        format!("{:?}", po.op).chars().take(300).collect::<String>()
                    );
                }
            }
            for (i, a) in seg.op_accesses(w).iter().enumerate() {
                println!(
                    "  op-info {ord}: access {i}: {:?} {:#x}+{:#x} read {} write {} (late {}, gpu-dependent {})",
                    a.usage, a.range.address, a.range.bytes, a.read, a.write, po.late, w.gpu_dependent
                );
            }
            // The flattened SRT per stage, ours and the reference's (the SRT guard's inputs).
            for sb in w.stages.get(&seg.stages) {
                let (a, n) = (sb.flat_srt.start as usize, sb.flat_srt.len as usize);
                let hex = |v: &[u32]| v.iter().take(32).map(|x| format!("{x:x}")).collect::<Vec<_>>().join(" ");
                let rm = oracle.ops.get(ord as usize).map_or(0, |o| o.slots[usize::from(sb.slot.min(3))].module_id);
                println!(
                    "  op-info {ord}: slot {} module {:016x} (reference {rm:016x}) flat SRT (run data {}) ours [{}] reference [{}]",
                    sb.slot,
                    sb.module.module_id.unwrap_or(0),
                    po.run_data,
                    hex(seg.words.get(a..a + n).unwrap_or(&[])),
                    srt_all.get(&(ord, u32::from(sb.slot))).map_or("-".into(), |r| hex(&r.flat))
                );
                // The stage's user data and buffer bindings (V# and resolved range), for
                // following a shader's own reads by hand.
                let view = psvi_record::bind::StageView::of(seg, sb);
                println!(
                    "  op-info {ord}: slot {} user data [{}]",
                    sb.slot,
                    view.user_data.iter().map(|x| format!("{x:08x}")).collect::<Vec<_>>().join(" ")
                );
                for (bi, bb) in view.buffers.iter().enumerate() {
                    println!(
                        "  op-info {ord}: slot {} buffer {bi}: v# {:08x?} {:#x}+{:#x}",
                        sb.slot, bb.vsharp, bb.range.address, bb.range.bytes
                    );
                }
            }
        }
    }
    // Diagnostic `PSVI_RR_READABLE=addr:len,..` (hex): readable prefix and mapped pages.
    if let Ok(spec) = std::env::var("PSVI_RR_READABLE") {
        let m = Mem(&driven.map);
        for item in spec.split(',') {
            let v: Vec<u64> = item.split(':').filter_map(|x| u64::from_str_radix(x.trim_start_matches("0x"), 16).ok()).collect();
            if let [a, n] = v[..] {
                let pages = (a..a + n).step_by(4096).filter(|p| driven.map.contains(*p)).count();
                println!("readable {a:#x}+{n:#x}: readable prefix {:#x}, {pages} of {} pages mapped", m.readable_len(a, n), n.div_ceil(4096));
                for (s0, sn) in driven.map.regions().filter(|(s0, sn)| *s0 < a + n && a < s0 + sn) {
                    println!("  region {s0:#x}+{sn:#x}");
                }
            }
        }
    }
    // Diagnostic `PSVI_RR_DUMP=addr:len,..` (hex): the words of the window's guest memory there
    // (e.g. the indirect records the capture's CPU wrote).
    if let Ok(spec) = std::env::var("PSVI_RR_DUMP") {
        let m = Mem(&driven.map);
        for item in spec.split(',') {
            let v: Vec<u64> = item.split(':').filter_map(|x| u64::from_str_radix(x.trim_start_matches("0x"), 16).ok()).collect();
            if let [a, n] = v[..] {
                let mut b = vec![0u8; n.min(1 << 16) as usize];
                let ok = m.read(a, &mut b);
                let w: Vec<String> = b.chunks_exact(4).map(|c| format!("{:08x}", u32::from_le_bytes([c[0], c[1], c[2], c[3]]))).collect();
                println!("dump {a:#x}+{n:#x} (read {ok}): {}", w.join(" "));
            }
        }
    }
    // Diagnostic `PSVI_RR_EVENTS=addr:len,..` (hex): the memory change events (first op that
    // sees the change) of the pages there, CPU-only pages and GPU-written pages.
    if let Ok(spec) = std::env::var("PSVI_RR_EVENTS") {
        for item in spec.split(',') {
            let v: Vec<u64> = item.split(':').filter_map(|x| u64::from_str_radix(x.trim_start_matches("0x"), 16).ok()).collect();
            if let [a, n] = v[..] {
                let mut pg = a & !4095;
                while pg < a.saturating_add(n) {
                    for (kind, l) in [("cpu-only", driven.versions.get(&pg)), ("gpu-written", gpu_versions.get(&pg))] {
                        if let Some(l) = l {
                            let o: Vec<u64> = l.iter().map(|e| e.0).collect();
                            println!("events {pg:#x} ({kind}): versions seen from ops {o:?}");
                            for k in 1..l.len() {
                                for (s, e) in cpu_delta_words(&l[k - 1].1[..], &l[k].1[..]) {
                                    let (w0, w1) = (pg + s as u64, pg + e as u64);
                                    if w0 < a.saturating_add(n) && a < w1 {
                                        let hex = |b: &[u8]| b.chunks_exact(4).take(16).map(|c| format!("{:08x}", u32::from_le_bytes([c[0], c[1], c[2], c[3]]))).collect::<Vec<_>>().join(" ");
                                        println!("  op {}: {w0:#x}+{:#x}: {} -> {}", l[k].0, e - s, hex(&l[k - 1].1[s..e]), hex(&l[k].1[s..e]));
                                    }
                                }
                            }
                        }
                    }
                    pg += 4096;
                }
            }
        }
    }
    // Diagnostic `--writers <hex address>`: every op of the window whose write accesses or
    // render targets cover the address.
    if let Some(addr) = arg("--writers").and_then(|v| u64::from_str_radix(v.trim_start_matches("0x"), 16).ok()) {
        for po in &driven.ops {
            let Some(seg) = &po.contract else { continue };
            for w in seg.ops.iter().filter_map(|o| o.kind.shader_work()) {
                for (i, a) in seg.op_accesses(w).iter().enumerate() {
                    if a.write && a.range.address <= addr && addr < a.range.address.saturating_add(a.range.bytes) {
                        println!("  writers {addr:#x}: op {} access {i} {:?} {:#x}+{:#x}", po.ordinal, a.usage, a.range.address, a.range.bytes);
                    }
                }
                if let Some(t) = &w.targets {
                    for c in t.color.iter().flatten() {
                        if c.image.address == addr {
                            println!("  writers {addr:#x}: op {} colour slot {} fmt {}", po.ordinal, c.slot, c.view_format);
                        }
                    }
                    if t.depth.as_ref().is_some_and(|d| d.image.address == addr) {
                        println!("  writers {addr:#x}: op {} depth", po.ordinal);
                    }
                }
            }
            if let Some(f) = po.uniform_fill.as_ref()
                && f.0 <= addr
                && addr < f.0.saturating_add(f.1)
            {
                println!("  writers {addr:#x}: op {} is a uniform fill {:#x}+{:#x} value {:#x}", po.ordinal, f.0, f.1, f.2);
            }
        }
    }
    // Diagnostic `--target-buffer-writers`: ops that write a golden target's memory through a
    // buffer (not as an attachment or image), with the target's first attachment use after it:
    // the renderer's target image does not see such writes.
    if flag("--target-buffer-writers") {
        let mut tg: Vec<(u64, u64, u32, u32, u32)> = Vec::new();
        for c in &chain {
            for t in psvi_firstpix::gold::targets(c) {
                let bytes = u64::from(t.layout.width) * u64::from(t.layout.height) * 4;
                if !tg.iter().any(|x| x.0 == t.guest_address) {
                    tg.push((t.guest_address, bytes, t.layout.width, t.layout.height, c.pass));
                }
            }
        }
        for po in &driven.ops {
            let Some(seg) = &po.contract else { continue };
            for w in seg.ops.iter().filter_map(|o| o.kind.shader_work()) {
                for a in seg.op_accesses(w) {
                    use psvi_ir::resolved::AccessUsage as U;
                    if !a.write || !matches!(a.usage, U::StorageBuffer) {
                        continue;
                    }
                    let (lo, hi) = (a.range.address, a.range.address.saturating_add(a.range.bytes));
                    for &(ta, tb, tw, th, tp) in &tg {
                        if lo < ta + tb && ta < hi {
                            let pass = chain.iter().find(|c| c.ops().contains(&po.ordinal)).map(|c| c.pass);
                            println!(
                                "  target-buffer-writer: op {} (pass {pass:?}, oracle status {}, fill {:?}) writes {lo:#x}..{hi:#x} over target {ta:#x} {tw}x{th} (first golden pass {tp})",
                                po.ordinal,
                                oracle.ops.get(po.ordinal as usize).map_or(0, |o| o.status),
                                po.uniform_fill
                            );
                        }
                    }
                }
            }
        }
    }
    // ---- shortcuts ----
    let list = |k: &str, env: &str| -> Vec<u32> {
        arg(k)
            .or_else(|| std::env::var(env).ok())
            .map(|v| v.split(',').filter_map(|x| x.trim().parse().ok()).collect())
            .unwrap_or_default()
    };
    let from_capture: Vec<u32> = list("--from-capture", "PSVI_FP_PASSES_FROM_CAPTURE");
    let gpu_memory_call: Option<u32> = arg("--gpu-memory-call")
        .or_else(|| std::env::var("PSVI_FP_GPU_MEMORY_CALL").ok())
        .and_then(|v| v.parse().ok());
    if (!from_capture.is_empty() || flag("--omit-srt-refused")) && gpu_memory_call.is_none() {
        eprintln!("--from-capture needs --gpu-memory-call C (the capture call whose memory holds the written-back outputs)");
        return ExitCode::from(2);
    }
    // Pictures of differing targets and of the final pass (default <out>/pictures).
    let pictures: Option<PathBuf> = arg("--pictures")
        .map(PathBuf::from)
        .or_else(|| out.as_ref().map(|o| o.join("pictures")));
    let unit_ops: usize = arg("--unit-ops")
        .and_then(|v| v.parse().ok())
        .filter(|n| *n > 0)
        .unwrap_or(64);
    let srt_strict = !flag("--no-srt-strict");
    println!(
        "shortcuts: from capture {from_capture:?} (memory at call {gpu_memory_call:?}); SRT guard {} ({} reference SRTs); units of at most {unit_ops} ops, each waited for",
        if srt_strict { "on" } else { "off" },
        if srt_strict { srt_all.len() } else { 0 }
    );
    let mem = FcMem {
        base: Mem(&driven.map),
        late: gpu_memory_call.map(|c| cap.memory_at(c)),
        ranges: RefCell::new(Vec::new()),
        versions: as_of_op.then_some(&driven.versions),
        cur: std::cell::Cell::new(ops_range.start),
        gpu_versions: as_of_op.then_some(&gpu_versions),
        gpu_start: std::cell::Cell::new(as_of_op),
        gold: RefCell::new(Vec::new()),
        zero: arg("--zero-start")
            .unwrap_or_default()
            .split(',')
            .filter_map(|x| {
                let (a, n) = x.split_once(':')?;
                let hex = |v: &str| u64::from_str_radix(v.trim().trim_start_matches("0x"), 16).ok();
                let a = hex(a)?;
                Some((a, a.saturating_add(hex(n)?)))
            })
            .collect(),
    };
    // `--isolate`: every pass runs on the reference's inputs: after each pass the GPU-written
    // buffer ranges the capture recorded for it (golden/buffers) replace the arena's bytes and
    // its targets get the golden end images, so the next pass reads what the reference's did and
    // each pass gets its own verdict (nothing cascades).
    let isolate = flag("--isolate");
    // `--append-list <address>:<record bytes>` (repeatable): a recorded buffer range holding that
    // address is an atomic append list from there on; when it differs, it is compared as a
    // multiset of fixed-size records ("same records, different order" is not a difference).
    let mut append_lists: Vec<psvi_trace::gold::RecordRange> = Vec::new();
    for (i, a) in args.iter().enumerate() {
        if a == "--append-list" {
            match args.get(i + 1).map(|v| psvi_trace::gold::RecordRange::parse(v)) {
                Some(Ok(r)) => append_lists.push(r),
                Some(Err(e)) => return fail("--append-list", e),
                None => return fail("--append-list", "needs <address>:<record bytes>".into()),
            }
        }
    }
    // Structural verdict of a differing range under `--append-list` (None: not an append list).
    let record_verdict = |address: u64, got: &[u8], want: &[u8]| -> Option<psvi_trace::gold::RecordCompare> {
        let (off, rec) = psvi_trace::gold::RecordRange::within(&append_lists, address, want.len())?;
        if got.len() != want.len() || got[..off] != want[..off] {
            return Some(psvi_trace::gold::compare_records(got, want, 0));
        }
        Some(psvi_trace::gold::compare_records(&got[off..], &want[off..], rec))
    };
    let record_bytes_at = |address: u64, len: usize| {
        psvi_trace::gold::RecordRange::within(&append_lists, address, len).map_or(0, |x| x.1)
    };
    if isolate {
        println!("isolation: after every pass its golden buffer ranges and end images replace the run's (inputs of the next pass from the reference)");
    }
    if as_of_op {
        println!(
            "memory as of op: {} page change events in the window (reads return the memory of the unit's first op)",
            mem_events.len()
        );
    }
    let facts = StoreFacts {
        store: programs.store(),
        cache: RefCell::new(
            driven
                .ops
                .iter()
                .flat_map(|po| po.live.iter())
                .map(|m| (m.id, Some(Arc::new(m.facts.bind_facts()))))
                .collect(),
        ),
    };
    println!(
        "live modules (call programs emitted in the drive): {} (facts and SPIR-V served by module id)",
        facts.cache.borrow().len()
    );
    let mut targets = Vec::new();
    for c in &chain {
        for t in psvi_firstpix::gold::targets(c) {
            targets.push((c.pass, t));
        }
    }
    let seeds = TraceSeeds {
        trace: &trace,
        targets: targets.clone(),
        frame_mode: frame.is_some(),
        first_pass: chain[0].pass,
        texture_bytes: Default::default(),
    };

    let atomic = !flag("--op-refusals");
    let repeat: u32 = arg("--repeat").and_then(|v| v.parse().ok()).unwrap_or(0);
    let heap_parts = RefCell::new(gpu_heap.map(|h| (h, mirror, heap_packets.clone())));
    let run = |pdev: Option<&Arc<psvi_pipeline::device::PipelineDevice>>| -> Result<bool, String> {
        let compiler = match pdev {
            Some(d) => {
                let store = psvi_shader::Store::open(
                    &psvi_shader::files::store_file(&store_dir).ok_or("no .shaders file")?,
                )
                .map_err(|e| format!("store: {e}"))?;
                let lt = psvi_firstpix::live::LiveTranslator::default();
                for m in driven.ops.iter().flat_map(|po| po.live.iter()) {
                    lt.add(m);
                }
                Some(
                    StoreCompiler::new(Arc::clone(d), store, DriverCacheConfig::default())
                        .map_err(|e| format!("store compiler: {e}"))?
                        .with_translator(Box::new(lt)),
                )
            }
            None => None,
        };
        let pipes = Pipes {
            live: driven
                .ops
                .iter()
                .flat_map(|po| po.live.iter())
                .map(|m| (m.id, Arc::clone(&m.request)))
                .collect(),
            reqs: Mutex::new(Vec::new()),
            compiler,
            built: Mutex::new(HashMap::new()),
            failed: Mutex::new(Vec::new()),
        };
        let device = match &ctx {
            Some(c) => Some(
                DeviceHalf::new(
                    c,
                    DeviceConfig {
                        arena_bytes: std::env::var("PSVI_RENDER_ARENA_MIB")
                            .ok()
                            .and_then(|v| v.parse::<u64>().ok())
                            .unwrap_or(2048)
                            << 20,
                        presubmit_log: out.as_ref().map(|o| o.join("presubmit.log")),
                        presubmit_ops: flag("--presubmit-ops"),
                        // NVIDIA with Resizable BAR: `Upload` buffers land in VRAM (memory
                        // type 4 spans the whole VRAM heap); these move them to system RAM.
                        staging_system_ram: env_on("PSVI_STAGING_SYSTEM_RAM"),
                        arena_system_ram: env_on("PSVI_ARENA_SYSTEM_RAM"),
                        // Device-local use checked once a unit's resources exist, before its
                        // submit: the setup of one unit (heap, seed and frame textures) can
                        // add several GiB.
                        vram_stop: psvi_firstpix::safety::vram_stop(&c.memory_budget()),
                        record: psvi_record::RecordConfig {
                            threads: 4,
                            split_draws: 256,
                            breadcrumbs: true,
                            // Per-node GPU time, [gpu-time] lines in the summary.
                            timing: env_on("PSVI_GPU_TIME"),
                            submit: true,
                        },
                        ..Default::default()
                    },
                )
                .map_err(|e| e.to_string())?,
            ),
            None => None,
        };
        let mut r = Renderer::new(
            LowerConfig {
                gpu_dependent: GpuDependentPolicy::Render,
                heap: true,
                heap_budget: std::env::var("PSVI_HEAP_BUDGET_MIB")
                    .ok()
                    .and_then(|v| v.parse::<u64>().ok())
                    .unwrap_or(16384)
                    << 20,
                target_max_age: 8,
                texture_cache: !flag("--no-texture-cache"),
            },
            device,
        );
        // Heap textures beyond PSVI_HEAP_VRAM_MIB (default 6144) of device-local memory are
        // created in host memory: every element resident (a null element changes what draws
        // sample: gold-1b pass 8) without crossing the VRAM limit.
        if let Some(d) = r.device.as_mut() {
            d.heap.vram_budget = std::env::var("PSVI_HEAP_VRAM_MIB")
                .ok()
                .and_then(|v| v.parse::<u64>().ok())
                .unwrap_or(6144)
                << 20;
            // The texture cache (directly bound textures) likewise beyond PSVI_CACHE_VRAM_MIB.
            d.cache.vram_budget = std::env::var("PSVI_CACHE_VRAM_MIB")
                .ok()
                .and_then(|v| v.parse::<u64>().ok())
                .unwrap_or(1536)
                << 20;
            // The frame table's textures (seed images: ~2.1 GiB on gold-1b frame 0) beyond
            // PSVI_TEX_VRAM_MIB.
            d.tex_vram_budget = std::env::var("PSVI_TEX_VRAM_MIB")
                .ok()
                .and_then(|v| v.parse::<u64>().ok())
                .unwrap_or(1024)
                << 20;
        }
        // Persistent guest copies (class B); --per-frame-arena: everything copied again every
        // frame (the harness's model).
        let mib = |k: &str, d: u64| {
            std::env::var(k)
                .ok()
                .and_then(|v| v.parse::<u64>().ok())
                .unwrap_or(d)
                << 20
        };
        r.lower.configure_arena(
            if flag("--per-frame-arena") {
                0
            } else {
                mib("PSVI_RENDER_PERSIST_MIB", 3264)
            },
            mib("PSVI_RENDER_FRAME_MIB", 384),
        );
        // One arena place per physical guest byte (aliased pages under their home address);
        // --no-alias-arena keys the arena by guest address.
        let amap = Arc::new(psvi_guestmap::alias_map(&cap));
        // The trace word's canonical (arena) address.
        let trace_canon: Option<u64> = trace_word.map(|a| {
            let mut v = Vec::new();
            amap.canonical(a, 4, &mut v);
            let c = v.first().map_or(a, |x| x.0);
            let mut al = Vec::new();
            amap.aliases(a & !4095, &mut al);
            println!("trace word {a:#x}: canonical {c:#x}; aliases of its page {al:x?}");
            c
        });
        // `PSVI_RR_CANON=ADDR:LEN,..` (hex, diagnostics): the canonical pieces of each range
        // (more than one: the arena keys a binding of it by its guest address, alias-split).
        if let Ok(spec) = std::env::var("PSVI_RR_CANON") {
            for item in spec.split(',') {
                let hex = |v: &str| u64::from_str_radix(v.trim().trim_start_matches("0x"), 16).ok();
                if let Some((a, n)) = item.split_once(':').and_then(|(a, n)| Some((hex(a)?, hex(n)?))) {
                    let mut v = Vec::new();
                    amap.canonical(a, n.max(1), &mut v);
                    println!("canon {a:#x}+{n:#x}: {} pieces {:x?}", v.len(), &v[..v.len().min(24)]);
                }
            }
        }
        if !flag("--no-alias-arena") {
            r.lower.set_aliases(Some(Arc::clone(&amap)));
        }
        // `--isolate` or `--gold-buffers-before`, with a window that starts after the frame's
        // first pass (`--pass N`): the reference's GPU-written buffer ranges of the EARLIER
        // passes (golden/buffers; the newest record of a byte wins) are the window's memory from
        // the start, as the pass-by-pass isolation leaves them. So one pass is judged on the
        // reference's inputs without running the passes before it (the capture's CPU memory
        // holds older bytes where an earlier pass wrote on the GPU). `--gold-buffers-before`
        // does only this: with `--gpu-resolve` the pass still resolves on its own GPU words.
        if isolate || flag("--gold-buffers-before") {
            let mut before: Vec<_> =
                trace.gold().pass_buffers().iter().filter(|p| p.pass < chain[0].pass).collect();
            before.sort_by_key(|p| p.pass);
            let (mut n, mut bytes) = (0u32, 0u64);
            let mut canon = Vec::new();
            for pb in before {
                for x in pb.ranges.iter().filter(|x| x.status == DataStatus::Ok) {
                    let Some(w) = trace.golden_bytes(&x.data) else { continue };
                    mem.gold_put(x.address, w);
                    canon.clear();
                    amap.canonical(x.address, x.size, &mut canon);
                    let mut off = 0usize;
                    for &(c0, cn) in &canon {
                        if c0 != x.address + off as u64 {
                            mem.gold_put(c0, &w[off..off + cn as usize]);
                        }
                        off += cn as usize;
                    }
                    n += 1;
                    bytes += x.size;
                }
            }
            if n > 0 {
                println!(
                    "golden buffers before the window: {n} ranges ({} MiB recorded, {} MiB overlay) of the passes before pass {} are the window's memory from the start",
                    bytes >> 20,
                    mem.gold_bytes() >> 20,
                    chain[0].pass
                );
            }
        }
        r.lower.heap_wildcard = !flag("--heap-target-reads");
        // The loop budget ends a unit like `--unit-ops` does (the chunk loop below flushes and
        // pushes the rest, as the live host flushes). `--unit frame` keeps a frame in one unit:
        // there an op that would bring it over the budget is refused.
        r.lower.loop_budget_hard = per_frame;
        // The budget is off here unless PSVI_RENDER_LOOP_BUDGET is set: its default is an
        // estimate, and this frame's real compute ops are over it by their static bound (run-06
        // frame 0: 262,144 invocations x 1,179,648 iterations for one op), so the default would
        // refuse a frame that renders. The loop cap still ends every loop.
        if std::env::var_os("PSVI_RENDER_LOOP_BUDGET").is_none() {
            r.lower.loop_budget = 0;
        }
        r.lower.precise_arena_reads = !flag("--whole-arena-reads");
        // PSVI_RENDER_MESH_DRY=1 (diagnostics, as in the live path): one [mesh-dry] line per
        // guarded indirect mesh record (the record as guest memory holds it, its groups).
        r.lower.mesh_dump = std::env::var("PSVI_RENDER_MESH_DRY").as_deref() == Ok("1");
        println!(
            "renderer paths: arena {}{}, staging in {}, heap reads {}, arena reads {}",
            if r.lower.arena.persistent() { "persistent" } else { "per frame" },
            if env_on("PSVI_ARENA_SYSTEM_RAM") { " (system RAM)" } else { "" },
            if env_on("PSVI_STAGING_SYSTEM_RAM") { "system RAM" } else { "upload memory" },
            if r.lower.heap_wildcard { "wildcard" } else { "per target" },
            if r.lower.precise_arena_reads { "per buffer" } else { "whole arena (harness rule)" }
        );
        r.begin_frame(frame.unwrap_or(0));
        // Depth-block facts of every draw of the window (the harness sees all ops at once).
        for po in &driven.ops {
            if let (psvi_ir::Op::Draw(_), Some(f)) = (&po.op, po.regs.as_ref()) {
                r.lower.hint_depth_block(&DbRegs::from_cx(|o| f.cx(o)));
            }
        }
        // ---- offline hints (the harness sees the whole window at once) ----
        // Render targets of the window (golden pass targets), declared before any op so heap
        // elements and seeds can refer to them.
        if frame.is_some() {
            for (_, t) in &targets {
                let color = t.role == Role::Color;
                let fmt = vk::Format::from_raw(t.view_format as i32);
                // An array surface is one image of all its layers (golden targets name one).
                let layers = seeds
                    .target_layers(t.guest_address, t.layout.width, t.layout.height, plan_aspect(t.aspect))
                    .unwrap_or(1);
                let _ = r.lower.ensure_target(
                    t.guest_address,
                    t.layout.width,
                    t.layout.height,
                    fmt,
                    color,
                    layers,
                );
            }
        }
        // One arena copy per overlapping group of the window's buffer ranges.
        {
            let mut ranges: Vec<(u64, u64)> = driven
                .ops
                .iter()
                .filter_map(|po| po.resolved.as_ref())
                .flat_map(|r| r.stages.iter())
                .flat_map(|sb| sb.buffers.iter())
                .filter(|bb| bb.range.address != 0 && bb.range.bytes != 0)
                .map(|bb| {
                    (
                        bb.range.address,
                        bb.range.bytes.min(psvi_record::bind::buffer_cap(&bb.vsharp)),
                    )
                })
                .collect();
            let n = ranges.len();
            // In batches of overlapping groups of ~256 MiB, each uploaded (an empty unit)
            // before the next is read: the read guest bytes wait for their upload in host
            // memory, so the whole window at once held ~3 GiB (`--reserve-batch-mib 0`: one batch).
            let batch_bytes = arg("--reserve-batch-mib")
                .and_then(|v| v.parse::<u64>().ok())
                .unwrap_or(256)
                << 20;
            ranges.sort_unstable();
            let (mut k, mut bytes, mut batches) = (0usize, 0u64, 0u32);
            let mut i = 0;
            while i < ranges.len() {
                let start = i;
                let mut acc = 0u64;
                let mut end = 0u64;
                while i < ranges.len() {
                    let (a, len) = ranges[i];
                    if i > start && a >= end && batch_bytes > 0 && acc >= batch_bytes {
                        break;
                    }
                    acc += len.saturating_sub(end.saturating_sub(a)).min(len);
                    end = end.max(a.saturating_add(len));
                    i += 1;
                }
                let mut part: Vec<(u64, u64)> = ranges[start..i].to_vec();
                let (kk, bb) = r.lower.reserve_ranges(&mut part, &mem);
                k += kk;
                bytes += bb;
                batches += 1;
                if i < ranges.len() || batches > 1 {
                    r.flush_mem(&seeds, &pipes, &format!("arena uploads batch {batches}"), Some(&mem))
                        .map_err(|e| e.to_string())?;
                }
            }
            println!(
                "arena: {n} buffer ranges reserved as {k} disjoint copies ({} MiB) in {batches} upload batches",
                bytes >> 20
            );
            println!("{}", psvi_firstpix::safety::rss_line("after the arena reservation"));
        }
        // `--fault-pages FILE`: the pages earlier runs faulted on are in the arena (and so in
        // the page table) from the window's first op on.
        let mut fault_bench = FaultBench {
            file: arg("--fault-pages").map(PathBuf::from),
            verbose: flag("--page-faults"),
            new_pages: 0,
            unseen: 0,
        };
        if let Some(file) = &fault_bench.file {
            let pages: Vec<u64> = std::fs::read_to_string(file)
                .unwrap_or_default()
                .lines()
                .filter_map(|l| u64::from_str_radix(l.trim(), 16).ok())
                .collect();
            let known = r.enter_fault_pages(&pages, &mem);
            let st = r.fault_pages.stats;
            println!(
                "fault pages: {} of {} pages of {} entered into the arena ({} new extents, {} KiB; {} not mapped in the capture's memory, {} over the cap)",
                known.len(),
                pages.len(),
                file.display(),
                st.extents,
                st.extent_bytes >> 10,
                st.unmapped,
                st.over_cap
            );
        }
        // From here on reads of GPU-written pages are the map's own again (the arena's copies
        // hold the window start; CPU changes are entered as they come).
        if mem.gpu_start.replace(false) {
            println!(
                "memory as of op: the arena's first copies of {} GPU-written pages with versions took the window start's bytes (not the window end's)",
                gpu_versions.len()
            );
        }
        // Image-heap residency over every element of the window's packets.
        r.lower.heap_hint_direct(
            driven
                .ops
                .iter()
                .filter_map(|po| po.resolved.as_ref())
                .flat_map(|r| r.stages.iter())
                .flat_map(|sb| sb.images.iter())
                .map(|ib| ib.address),
        );
        // Surfaces the window's ops store to: their heap textures are shared with those
        // bindings (heap elements see the GPU's writes, as in the reference's texture cache).
        r.lower.heap_hint_storage(
            driven
                .ops
                .iter()
                .filter_map(|po| po.resolved.as_ref())
                .flat_map(|r| r.stages.iter())
                .flat_map(|sb| sb.images.iter())
                .filter(|ib| ib.access.written)
                .map(|ib| (&ib.tsharp, ib.dword_count)),
        );
        if let Some(h) = r.lower.heap.as_mut() {
            h.use_targets = frame.is_some();
        }
        let keys = psvi_replayd::render_heap::packet_keys(&heap_packets);
        r.lower.heap_admit(&keys, &mem, &seeds);
        if let Some(h) = &r.lower.heap {
            println!(
                "image heap: {} storage-written surfaces hinted, {} heap textures shared with their bindings, not shared: {:?}",
                h.storage_hint.len(),
                h.shared.len(),
                h.shared_skipped
            );
        }
        println!("{}", psvi_firstpix::safety::rss_line("after heap residency"));
        // Diagnostic `PSVI_RR_HEAP_LOG=<file>`: every element's resolution (key words, the image
        // and view it got), sorted by key, for comparing two runs' residency.
        if let (Ok(path), Some(h)) = (std::env::var("PSVI_RR_HEAP_LOG"), &r.lower.heap) {
            let mut lines: Vec<String> = h
                .elements
                .iter()
                .map(|(k, v)| {
                    let what = match v {
                        Ok(vi) => {
                            let tv = &h.tex.views[*vi];
                            let t = &h.tex.images[tv.image];
                            let floor = match &t.deferred {
                                Some(psvi_backend::render::tex::Deferred::Guest { floor, .. }) => format!(" floor {floor}"),
                                _ => String::new(),
                            };
                            format!(
                                "image {:#x} {:?} {}x{}x{} levels {} layers {} src {:?}{floor} | view {:?} {:?} levels {}+{} layers {}+{}",
                                t.address, t.format, t.extent[0], t.extent[1], t.extent[2], t.levels, t.layers, t.source,
                                tv.view_type, tv.format, tv.base_level, tv.level_count, tv.base_layer, tv.layer_count
                            )
                        }
                        Err(e) => format!("NULL {e}"),
                    };
                    format!("{:08x?} dim {} r128 {} depth {}: {what}", k.dwords, k.dimension, k.r128, k.depth_view)
                })
                .collect();
            lines.sort();
            let _ = std::fs::write(&path, lines.join("\n"));
            println!("heap element log: {} lines -> {path}", lines.len());
        }
        if let Some(h) = &r.lower.heap {
            let st = &h.stats;
            println!(
                "image heap residency: {} elements reached ({} packets): {} on targets, {} on textures ({:.1} MiB new, budget {} MiB), {} null; {:.1} ms",
                st.admitted_keys,
                heap_packets.len(),
                st.on_target,
                st.on_texture,
                st.new_bytes as f64 / (1u64 << 20) as f64,
                h.budget >> 20,
                st.refused.values().sum::<u64>(),
                st.admit_ns as f64 / 1e6
            );
            for (k, n) in &st.refused {
                println!("  heap elements null: {n:6}  {k}");
            }
        }
        // Heap slot (device): packets per unit in batch order. Unit-per-frame mode flushes
        // early where a batch rewrites slot words an earlier batch of the unit uploaded.
        let mut heap_flush_before: Vec<bool> = vec![false; chain.len()];
        if per_frame {
            let mut seen: HashMap<(u64, u32), u32> = HashMap::new();
            for (ci, flag) in heap_flush_before.iter_mut().enumerate() {
                let b = ci as u64 + 1;
                let mut conflict = false;
                for p in heap_packets.iter().filter(|p| p.batch == b) {
                    for u in &p.uploads {
                        for (k, w) in u.words.iter().enumerate() {
                            if seen
                                .get(&(u.address, u.offset_words + k as u32))
                                .is_some_and(|o| o != w)
                            {
                                conflict = true;
                            }
                        }
                    }
                }
                if conflict {
                    *flag = true;
                    seen.clear();
                }
                for p in heap_packets.iter().filter(|p| p.batch == b) {
                    for u in &p.uploads {
                        for (k, w) in u.words.iter().enumerate() {
                            seen.insert((u.address, u.offset_words + k as u32), *w);
                        }
                    }
                }
            }
        }
        let heap_batch = std::rc::Rc::new(std::cell::Cell::new(0u64));
        let mut heap_stats = None;
        if let (Some(d), Some(h)) = (r.device.as_mut(), heap_parts.borrow_mut().take()) {
            let mut rh = psvi_replayd::render_heap::ReplayHeap::new(h.0, h.1, h.2);
            rh.batch = std::rc::Rc::clone(&heap_batch);
            heap_stats = Some(std::rc::Rc::clone(&rh.stats));
            d.set_heap_host(Box::new(rh));
        }
        let chain_of = |ord: u64| chain.iter().position(|c| c.ops().contains(&ord));
        // Ops per golden pass (indices into driven.ops), computed once.
        let mut pass_ops: Vec<Vec<usize>> = vec![Vec::new(); chain.len()];
        for (k, po) in driven.ops.iter().enumerate() {
            if let Some(ci) = chain_of(po.ordinal) {
                pass_ops[ci].push(k);
            }
        }
        let mapped = |a: u64| driven.map.contains(a);
        let mut assist = ReplayAssist::new(
            &driven.ops,
            &oracle,
            &facts,
            &trace,
            &chain,
            atomic,
            &from_capture,
            gpu_memory_call,
            &srt_all,
            srt_strict.then_some(&mapped as &dyn Fn(u64) -> bool),
            flag("--omit-srt-refused"),
        );
        // `--omit-ops a-b,c` (bisection): these ops are left out of their pass; their buffer
        // outputs come from the capture's memory at the write-back call (as for SRT-guard
        // omissions), their target writes are simply missing.
        let mut omitted_by_flag = 0u32;
        for part in arg("--omit-ops").unwrap_or_default().split(',').filter(|x| !x.is_empty()) {
            let (a, b) = part.split_once('-').unwrap_or((part, part));
            if let (Ok(a), Ok(b)) = (a.trim().parse::<u64>(), b.trim().parse::<u64>()) {
                for po in driven.ops.iter().filter(|po| (a..=b).contains(&po.ordinal)) {
                    if !assist.refuse.contains_key(&po.ordinal) && assist.omit.insert(po.ordinal) {
                        omitted_by_flag += 1;
                    }
                }
            }
        }
        if omitted_by_flag > 0 {
            if gpu_memory_call.is_none() {
                return Err("--omit-ops needs --gpu-memory-call C (omitted ops' buffer outputs come from the capture)".into());
            }
            println!("omit-ops: {omitted_by_flag} ops left out (diagnostic)");
        }
        println!(
            "assist: {} ops refused up front ({} by the SRT guard); SRT vs REFERENCE (pointer-like words) ops per pass: {:?}",
            assist.refuse.len(),
            assist.srt_refused,
            assist.srt_per_pass
        );
        if !assist.own_words.is_empty() {
            let ops_n = {
                let mut o: Vec<u64> = assist.own_words.iter().map(|x| x.0).collect();
                o.dedup();
                o.len()
            };
            println!(
                "assist: {ops_n} ops resolved on the run's own GPU words differ from the reference and RUN (reported, not refused: valid descriptors of this run){}",
                assist
                    .own_words
                    .iter()
                    .take(8)
                    .map(|(o, w)| format!("\n    op {o}: {w}"))
                    .collect::<String>()
            );
        }
        // `--gpu-resolve`: the ops (execution order) whose GPU-dependent walks load words an
        // earlier op of the window writes and FILE does not hold yet; the first is the deferral
        // point.
        // Indirect thread-dimension dispatches (`cp_read_args`): the reference's command
        // processor reads the three argument words when it reaches the packet and dispatches
        // directly with those thread counts. They are loads of the op (an earlier op of the
        // window may write them: gold-1d pass 34 ops 2206/2248, arguments built by the BVH pass
        // before them), so FILE gets the run's own values; an op with all three in FILE is
        // dispatched directly with them. Before, it went through the indirect guard as group
        // counts while the program's dispatch thread extent stayed zero: no invocation ran.
        let io_loads: HashMap<u64, Vec<u64>> = driven
            .ops
            .iter()
            .filter_map(|po| {
                let a = po.cp_read_args?;
                let mut v: Vec<u64> = if po.late || po.run_data { po.loads.clone() } else { Vec::new() };
                v.extend(gpu_resolve::thread_dim_words(a));
                v.sort_unstable();
                v.dedup();
                Some((po.ordinal, v))
            })
            .collect();
        let direct_scans: HashMap<u64, psvi_ir::Op> = run_words
            .as_ref()
            .map(|rw| {
                driven
                    .ops
                    .iter()
                    .filter_map(|po| {
                        let dims = gpu_resolve::run_thread_dims(rw, po.ordinal, po.cp_read_args?)?;
                        Some((po.ordinal, gpu_resolve::direct_thread_dispatch(&po.op, dims)?))
                    })
                    .collect()
            })
            .unwrap_or_default();
        if run_words.is_some() {
            // The rest read their arguments from the window's memory as of the op (no window
            // op writes them, or `--isolate` supplies an earlier pass's golden bytes; with a
            // window writer the op is a deferral point until FILE holds them).
            r.lower.thread_dims_from_memory = true;
            println!(
                "thread-dimension dispatches: {} indirect ones with arguments, {} of them dispatched directly on FILE's words",
                io_loads.len(),
                direct_scans.len()
            );
        }
        // `PSVI_RENDER_THREAD_DIMS` as in the live host (psvi_backend::render::ThreadDimsSource,
        // default `arena`): `arena` and `guest` dispatch the indirect thread-dimension ops
        // directly with read arguments; `arena` first submits every earlier op, waits and reads
        // the three words back from the upload arena (the GPU's bytes, which the capture's
        // memory as of the op does not hold yet). `gpu` keeps them indirect (this tool's
        // behaviour before; the drive resolved the direct variant, so no invocation ran).
        let dims_src = psvi_backend::render::ThreadDimsSource::from_env();
        if dims_src.direct() {
            r.lower.thread_dims_from_memory = true;
        }
        r.lower.thread_dims_device = dims_src.device();
        let dims_arena = dims_src.reads_arena() && ctx.is_some() && !per_frame;
        // Arena readbacks: (read back, no extent holds the words, readback failed).
        let mut dims_readbacks = (0u64, 0u64, 0u64);
        // Per golden pass: (pass, indirect thread-dimension ops).
        let dims_per_pass: Vec<(u32, usize)> = pass_ops
            .iter()
            .enumerate()
            .map(|(ci, v)| {
                (chain[ci].pass, v.iter().filter(|&&k| psvi_backend::render::indirect_thread_dims_address(&driven.ops[k].op).is_some()).count())
            })
            .filter(|x| x.1 > 0)
            .collect();
        println!(
            "thread-dimension dispatches: {}={} ({}), {} indirect ones in the window; per pass {dims_per_pass:?}",
            psvi_backend::render::lower::THREAD_DIMS_ENV,
            dims_src.name(),
            match dims_src {
                _ if dims_src.device() => "kept indirect, dispatch computed on the GPU where the module has the extent binding (arena readback for the others)",
                _ if !dims_src.direct() && run_words.is_none() => "kept indirect",
                _ if dims_arena => "direct, arguments read back from the arena before each",
                psvi_backend::render::ThreadDimsSource::Arena => "direct, arguments from guest memory (no device or --unit frame: no readback)",
                _ => "direct, arguments from guest memory",
            },
            driven.ops.iter().filter(|po| psvi_backend::render::indirect_thread_dims_address(&po.op).is_some()).count()
        );
        let deferral = run_words.as_ref().map(|rw| {
            let io: Vec<gpu_resolve::OpIo<'_>> = pass_ops
                .iter()
                .enumerate()
                .flat_map(|(ci, v)| v.iter().map(move |&k| (ci, k)))
                .map(|(ci, k)| (ci, &driven.ops[k]))
                .filter(|(_, po)| po.resolved.is_some())
                .filter_map(|(ci, po)| {
                    let seg = po.contract.as_ref()?;
                    let mut writes = Vec::new();
                    for w in seg.ops.iter().filter_map(|o| o.kind.shader_work()) {
                        for a in seg.op_accesses(w) {
                            use psvi_ir::resolved::AccessUsage as U;
                            if a.write && a.range.bytes > 0 && !matches!(a.usage, U::PageTable | U::ImageHeap) {
                                writes.push((a.range.address, a.range.address.saturating_add(a.range.bytes)));
                            }
                        }
                    }
                    // Loads count only for the walks resolve flagged GPU-dependent (the drive
                    // re-resolved them over late memory) or that ran on run words: words the
                    // capture's memory records after their GPU write are not needed.
                    let loads: &[u64] = match io_loads.get(&po.ordinal) {
                        Some(v) => v,
                        None if po.late || po.run_data => &po.loads,
                        None => &[],
                    };
                    // Refused up front: its writes do not reach the arena (ops of a pass from
                    // the capture get their outputs supplied: not counted as refused here).
                    let refused = assist
                        .refuse
                        .get(&po.ordinal)
                        .is_some_and(|w| !w.starts_with("from capture"));
                    // Refused only because the walk over the capture's memory is not the
                    // reference's (GPU-dependent, no run words yet): the capture's bytes are
                    // not this run's; with a window writer of its loads it is a deferral point.
                    let stale = refused
                        && po.late
                        && !po.run_data
                        && assist
                            .refuse
                            .get(&po.ordinal)
                            .is_some_and(|w| w.starts_with("module mismatch") || w.starts_with("SRT guard:"));
                    Some(gpu_resolve::OpIo { ordinal: po.ordinal, loads, writes, group: ci, refused, stale })
                })
                .collect();
            // `--isolate`: earlier passes' words are the reference's (golden), not this run's.
            let d = gpu_resolve::plan_with(&io, rw, atomic, isolate);
            // Diagnostic `--op-info`: the walk's loads and their newest earlier writer
            // (`+`: the word is in FILE).
            for ord in arg("--op-info")
                .map(|v| v.split(',').filter_map(|x| x.trim().parse::<u64>().ok()).collect::<Vec<_>>())
                .unwrap_or_default()
            {
                let Some(o) = io.iter().find(|o| o.ordinal == ord) else { continue };
                let lw = gpu_resolve::load_writers(&io, ord);
                println!(
                    "  op-info {ord}: gpu-resolve: refused {} stale {} ({} loads counted): {}",
                    o.refused,
                    o.stale,
                    lw.len(),
                    lw.iter()
                        .take(96)
                        .map(|(a, w)| format!(
                            "{a:#x}:{}{}",
                            w.map_or("-".to_string(), |w| w.to_string()),
                            if rw.covers(ord, *a) { "+" } else { "" }
                        ))
                        .collect::<Vec<_>>()
                        .join(" ")
                );
            }
            if !d.pending.is_empty() {
                println!(
                    "GPU-RESOLVE: {} ops refused only by their walk over the capture's memory (not the reference's) load words an op of the window writes: deferral points instead of refusals: {:?}",
                    d.pending.len(),
                    &d.pending[..d.pending.len().min(32)]
                );
            }
            // Upstream missing: refused now (a later run would read the same tainted words).
            for (o, why) in &d.missing {
                assist.refuse.entry(*o).or_insert_with(|| format!("upstream missing: {why}"));
            }
            println!(
                "GPU-RESOLVE: {} ops refused as upstream missing (they load words whose writer does not run, or the run's words record unreadable){}; {} ops off the GPU with them or their passes",
                d.missing.len(),
                d.missing
                    .iter()
                    .take(12)
                    .map(|(o, w)| format!("\n    op {o}: {w}"))
                    .collect::<String>(),
                d.not_run
            );
            let rounds = d.rounds();
            println!(
                "GPU-RESOLVE: {} ops resolved on run words ({} words, {} unreadable); {} ops load words an earlier op of the window writes and are not covered yet{}; deferral points if the loads stay: {} {:?}",
                driven.ops.iter().filter(|po| po.run_data).count(),
                rw.words.values().map(Vec::len).sum::<usize>(),
                rw.unreadable.len(),
                d.needs.len(),
                d.at.map_or(String::new(), |(_, o)| format!(
                    "; deferral point before op {o}{}",
                    if ctx.is_none() { " (not taken: no device)" } else { "" }
                )),
                rounds.len(),
                &rounds[..rounds.len().min(24)]
            );
            d
        });
        // Log `<out>/refusals.txt`: every op refused up front (ordinal, pass, reason), in order.
        if let Some(o) = &out {
            let mut v: Vec<(&u64, &String)> = assist.refuse.iter().collect();
            v.sort();
            let text: String = v
                .iter()
                .map(|(ord, why)| {
                    let pass = chain_of(**ord).map_or(-1, |ci| i64::from(chain[ci].pass));
                    format!("{ord} pass {pass}: {why}\n")
                })
                .collect();
            if let Err(e) = std::fs::write(o.join("refusals.txt"), text) {
                println!("refusals.txt: {e}");
            }
            // `<out>/own-words.txt`: every difference from the reference that was reported
            // instead of refused (ops resolved on the run's own GPU words).
            let text: String = assist
                .own_words
                .iter()
                .map(|(ord, why)| {
                    let pass = chain_of(*ord).map_or(-1, |ci| i64::from(chain[ci].pass));
                    format!("{ord} pass {pass}: {why}\n")
                })
                .collect();
            if let Err(e) = std::fs::write(o.join("own-words.txt"), text) {
                println!("own-words.txt: {e}");
            }
        }
        let stop_before: Option<u64> = deferral.as_ref().and_then(|d| d.at).filter(|_| ctx.is_some()).map(|a| a.1);
        // `--dump-before OP --dump-ranges ADDR:LEN,..` (hex; bisection inside a pass): the run
        // stops before op OP as at a deferral point (everything before it flushed and waited
        // for), writes the arena's bytes of each range to <dir>/before<OP>-<addr>.bin (dir:
        // PSVI_RR_BUF_DUMP, else <out>) and exits. The golden record holds a pass's END state
        // only; this gives the run's state between two ops of it. An earlier `--gpu-resolve`
        // deferral point wins (run the rounds first).
        let dump_before: Option<u64> = arg("--dump-before").and_then(|v| v.parse().ok());
        let dump_ranges: Vec<(u64, u64)> = arg("--dump-ranges")
            .unwrap_or_default()
            .split(',')
            .filter_map(|x| {
                let (a, n) = x.split_once(':')?;
                let hex = |v: &str| u64::from_str_radix(v.trim().trim_start_matches("0x"), 16).ok();
                Some((hex(a)?, hex(n)?))
            })
            .collect();
        let dump_stop = dump_before.filter(|d| ctx.is_some() && stop_before.is_none_or(|s| *d <= s));
        let stop_before = dump_stop.or(stop_before);
        // Strict = no shortcut: no pass from the capture, no up-front refusal, no late memory.
        let shortcut_free = from_capture.is_empty()
            && assist.refuse.is_empty()
            && !driven.ops.iter().any(|o| o.late);
        let mut meter: Vec<PassMeter> = chain
            .iter()
            .map(|c| PassMeter {
                pass: c.pass,
                ..Default::default()
            })
            .collect();
        let mut fc = FcStats::default();
        let mut fc_ops = FcStats::default();
        let mut skipped_passes = 0u32;
        let mut all_ok = true;
        let mut refused_ops = 0u32;
        let mut module_refusals = 0u32;
        let mut pending_cmp: Vec<(u32, GoldenTarget, u32)> = Vec::new();
        // Target comparisons run on the hardware threads but two (on this thread in a
        // measurement repeat, where nothing else may load the CPU).
        let mut cmp_pool = CmpPool::new(repeat > 0);
        let mut iso_rows: Vec<String> = Vec::new();
        // golden/buffers comparison after every pass that has a record (on by default).
        let compare_buffers = !flag("--no-compare-buffers");
        // `--compare-buffers 49,122`: the buffer comparison (a readback of every recorded range)
        // only after those passes; with `--compare 49,122` a run reads back, dumps and compares
        // nothing else (`--isolate` needs every pass's ranges and ignores it).
        let buffer_passes: Option<Vec<u32>> =
            arg("--compare-buffers").map(|s| s.split(',').filter_map(|x| x.trim().parse().ok()).collect());
        if let Some(mut c) = psvi_replayd::perf::InstructionCounter::new() {
            c.start();
            let c = Arc::new(c);
            r.meter = Some(Arc::new(move || c.read().unwrap_or(0)));
        }
        let mut t_cpu = Instant::now();
        let (mut ev_next, mut mem_changed_pages, mut mem_intra_unit) = (0usize, 0u64, 0u64);
        let mut units_cut = 0u64;
        // CPU changes on GPU-written pages: next event; (word runs, bytes) entered; words of a
        // deferral read-back taken from a change not entered yet.
        let (mut gev_next, mut cpu_delta, mut cpu_words) = (0usize, (0u64, 0u64), 0u64);
        // Command-processor writes on GPU-written pages: next one; (writes, bytes) entered.
        let (mut cp_next, mut cp_supplied) = (0usize, (0u64, 0u64));
        // Changes on GPU-written pages that are the reference's own GPU results written back
        // (`without_writebacks`): bytes left out.
        let mut writeback_bytes = 0u64;
        // The golden GPU-written ranges of the window's passes: (start, end, writer ops).
        let gpu_outputs: Vec<(u64, u64, Vec<u64>)> = chain
            .iter()
            .filter_map(|c| trace.gold().pass_buffers_for(c.pass))
            .flat_map(|gb| gb.ranges.iter().map(|x| (x.address, x.address.saturating_add(x.size), x.writer_ops.clone())))
            .collect();
        while ev_next < mem_events.len() && mem_events[ev_next].0 <= ops_range.start {
            ev_next += 1;
        }
        for it in 0..=repeat {
        if it > 0 {
            // Measurement repeat: the same window as the next frame (warm memory, persistent
            // caches); counters restart.
            r.begin_frame(frame.unwrap_or(0) + it);
            r.stats = Default::default();
            print_arena(&r.lower.arena_last, it - 1);
            // Change information from the capture: every page the window's memory records or
            // the command processor wrote (the drive's versioned pages) was written again by
            // the time the window repeats; contiguous pages as one range.
            let mut pages: Vec<u64> = driven.versions.keys().copied().collect();
            pages.sort_unstable();
            let mut runs = 0usize;
            let mut i = 0;
            while i < pages.len() {
                let lo = pages[i];
                let mut hi = lo + 4096;
                i += 1;
                while i < pages.len() && pages[i] == hi {
                    hi += 4096;
                    i += 1;
                }
                r.lower.memory_changed(lo, hi);
                runs += 1;
            }
            println!(
                "repeat {it}: {} changed pages ({runs} ranges) reported as memory_changed",
                pages.len()
            );
            let mut ranges: Vec<(u64, u64)> = driven
                .ops
                .iter()
                .filter_map(|po| po.resolved.as_ref())
                .flat_map(|r| r.stages.iter())
                .flat_map(|sb| sb.buffers.iter())
                .map(|bb| (bb.range.address, bb.range.bytes.min(psvi_record::bind::buffer_cap(&bb.vsharp))))
                .collect();
            r.lower.reserve_ranges(&mut ranges, &mem);
            skipped_passes = 0;
            t_cpu = Instant::now();
            if it == repeat {
                perf_ctl("enable");
            }
        }
        for (ci, c) in chain.iter().enumerate() {
            if heap_flush_before[ci] && r.pending() > 0 {
                let rep = r
                    .flush_mem(&seeds, &pipes, &format!("before pass {} (heap slot rewrite)", c.pass), Some(&mem))
                    .map_err(|e| e.to_string())?;
                let _ = rep;
            }
            heap_batch.set(ci as u64 + 1);
            let mut pass_inputs: Vec<OpIn<'_>> = Vec::new();
            for po in pass_ops[ci].iter().map(|&k| &driven.ops[k]) {
                let (Some(seg), Some(_)) = (&po.contract, &po.resolved) else {
                    continue;
                };
                let Some(rop) = seg.ops.iter().find(|o| o.kind.is_shader_work()) else {
                    continue;
                };
                let regs = po.regs.as_ref().map(|f| RegFacts {
                    db: DbRegs::from_cx(|o| f.cx(o)),
                    index_offset: f.uc(psvi_record::lower::GE_INDX_OFFSET),
                    prim_type: f.uc(0x242) & 0x3f,
                    dcc: RegFacts::dcc_from_cx(|o| f.cx(o)),
                    num_threads: std::array::from_fn(|a| {
                        f.sh(psvi_backend::render::lower::COMPUTE_NUM_THREAD_X + a as u32)
                    }),
                });
                pass_inputs.push(OpIn {
                    tag: po.ordinal,
                    seg,
                    op: rop,
                    scan: direct_scans.get(&po.ordinal).unwrap_or(&po.op),
                    regs: regs.unwrap_or_default(),
                    fill: po.uniform_fill,
                });
            }
            // Units of at most `unit_ops` ops (each flushed and waited for). A pass refused up
            // front is pushed whole (nothing of it reaches the GPU); a chunk dropped by the
            // renderer drops the rest of its pass.
            // `--omit-srt-refused`: ops the SRT guard refused are left out; their outputs come
            // from the capture before the pass (shortcut, counted).
            if !assist.omit.is_empty() && pass_inputs.iter().any(|op| assist.omit.contains(&op.tag)) {
                let left: Vec<&OpIn<'_>> = pass_inputs.iter().filter(|op| assist.omit.contains(&op.tag)).collect();
                if let Some(late) = &mem.late {
                    let tgt: Vec<u64> = psvi_firstpix::gold::targets(c).iter().map(|t| t.guest_address).collect();
                    provide_writes(&mut r.lower, &mem, late, &left, &tgt, &mut fc_ops);
                }
                println!(
                    "  pass {}: {} ops left out (SRT guard), outputs from the capture: {:?}",
                    c.pass,
                    left.len(),
                    left.iter().map(|o| o.tag).collect::<Vec<_>>()
                );
                pass_inputs.retain(|op| !assist.omit.contains(&op.tag));
            }
            // `--gpu-resolve` deferral point in this pass: only the ops before it run; the run
            // stops after them (below). A `--dump-before` op that is no rendered op of the pass
            // (a wait, a command-processor write) stops before the next one that is.
            let stop_here = it == 0
                && stop_before.is_some_and(|d| match pass_inputs.iter().position(|op| op.tag >= d) {
                    Some(p) => {
                        pass_inputs.truncate(p);
                        true
                    }
                    None => false,
                });
            // `--stop-after-op N` (diagnostic, with `--last` at N's pass): the ops after N in
            // its pass are left out, so the pass-end dumps show the state right after N.
            if it == 0
                && let Some(n) = arg("--stop-after-op").and_then(|v| v.parse::<u64>().ok())
                && let Some(p) = pass_inputs.iter().position(|op| op.tag == n)
            {
                println!(
                    "  pass {}: stop after op {n}: {} later ops left out (diagnostic)",
                    c.pass,
                    pass_inputs.len() - p - 1
                );
                pass_inputs.truncate(p + 1);
            }
            // Only a pass that is DROPPED for its refusal (atomic groups) must stay one unit.
            // With per-op refusals (`--op-refusals`) the pass is split like any other: one
            // unit over the whole pass made every op read the pass's first op's memory and
            // entered no CPU change of the pass (pass 34 of gold-1d: op 2111 read the counter
            // words 0x10a464db00 without the CPU's reset seen from op 2108).
            let known = whole_pass_unit(assist.atomic_groups(), pass_inputs.iter().any(|op| assist.refuse.contains_key(&op.tag)));
            let chunk = if known || per_frame { pass_inputs.len().max(1) } else { unit_ops };
            // A pass that is dropped as a whole must not be split by the loop budget either
            // (its first part would reach the GPU).
            r.lower.loop_budget_hard = per_frame || known;
            let mut o = psvi_backend::render::GroupOutcome::default();
            let n_chunks = pass_inputs.len().div_ceil(chunk).max(1);
            // A unit ends after `chunk` ops, or earlier when the loop budget is full (push_group
            // then takes fewer ops than offered; the rest starts the next unit).
            let (mut at, mut k) = (0usize, 0usize);
            while at < pass_inputs.len() {
                let mut part = &pass_inputs[at..(at + chunk).min(pass_inputs.len())];
                // Not for a pass pushed whole (refused up front, or `--unit frame`): it must stay one unit.
                if as_of_op && it == 0 && !known && !per_frame && part.len() > 1 {
                    let tags: Vec<u64> = part.iter().map(|op| op.tag).collect();
                    let n = unit_len(&tags, chunk, &page_events, |t| op_reads.get(&t).map_or(&[], Vec::as_slice));
                    if n < part.len() {
                        units_cut += 1;
                        part = &part[..n];
                    }
                }
                // Arena thread dimensions: such an op starts a unit (its words are read back
                // after every earlier op completed, below).
                if dims_arena && !known && !o.skipped {
                    let dims: Vec<bool> = part
                        .iter()
                        .map(|op| {
                            psvi_backend::render::indirect_thread_dims_address(op.scan).is_some()
                                && !r.lower.thread_dims_device_fed(op, &facts)
                        })
                        .collect();
                    part = &part[..dims_unit_len(&dims)];
                }
                if as_of_op && it == 0 && let Some(first) = part.first() {
                    let to = first.tag;
                    let mut n = 0u64;
                    while ev_next < mem_events.len() && mem_events[ev_next].0 <= to {
                        let pg = mem_events[ev_next].1;
                        r.lower.memory_changed(pg, pg + 4096);
                        let mut canon = Vec::new();
                        amap.canonical(pg, 4096, &mut canon);
                        if let Some(c) = trace_canon.filter(|c| pg != c & !4095 && canon.iter().any(|&(c0, cn)| c0 <= *c && *c < c0 + cn)) {
                            println!(
                                "trace word {c:#x}: CPU-only page {pg:#x} (an alias) changed, seen by op {}: its canonical bytes re-read before op {to}",
                                mem_events[ev_next].0
                            );
                        }
                        for &(c0, cn) in &canon {
                            r.lower.memory_changed(c0, c0 + cn);
                        }
                        n += 1;
                        ev_next += 1;
                    }
                    // CPU changes on pages GPU ops write: the changed words only; and the
                    // command processor's writes there whole. In ordinal order (a write before
                    // a CPU change of the same op: the change is the newer state).
                    loop {
                        let ev_due = gev_next < gpu_events.len() && gpu_events[gev_next].0 <= to;
                        if let Some(w) = cp_supplies.get(cp_next).filter(|w| w.ordinal <= to)
                            && (!ev_due || w.ordinal <= gpu_events[gev_next].0)
                        {
                            cpu_supply(&mem, &amap, &mut r.lower, w.address, &w.data);
                            cp_supplied.0 += 1;
                            cp_supplied.1 += w.bytes;
                            if let Some(a) = trace_word.filter(|a| w.address <= *a && *a < w.address + w.bytes) {
                                println!(
                                    "trace word {a:#x}: command-processor write {:#x}+{:#x} seen by op {} entered before op {to}",
                                    w.address, w.bytes, w.ordinal
                                );
                            }
                            cp_next += 1;
                            continue;
                        }
                        if !ev_due {
                            break;
                        }
                        let (ord, pg, k) = gpu_events[gev_next];
                        let list = &gpu_versions[&pg];
                        let runs = cpu_delta_words(&list[k - 1].1[..], &list[k].1[..]);
                        let n0: usize = runs.iter().map(|r| r.1 - r.0).sum();
                        let kept = without_writebacks(&gpu_outputs, &cp_known, pg, &runs, list[k - 1].0, ord);
                        if let Some(a) = trace_word.filter(|a| a & !4095 == pg) {
                            let o = (a - pg) as usize;
                            let has = |rs: &[(usize, usize)]| rs.iter().any(|r| r.0 <= o && o < r.1);
                            if has(&runs) {
                                println!(
                                    "trace word {a:#x}: change seen by op {ord} (previous version op {}): {} before op {to}",
                                    list[k - 1].0,
                                    if has(&kept) { "entered" } else { "left out as a write-back" }
                                );
                            }
                        }
                        let runs = kept;
                        writeback_bytes += (n0 - runs.iter().map(|r| r.1 - r.0).sum::<usize>()) as u64;
                        for (s, e) in runs {
                            cpu_supply(&mem, &amap, &mut r.lower, pg + s as u64, &list[k].1[s..e]);
                            cpu_delta.0 += 1;
                            cpu_delta.1 += (e - s) as u64;
                            if cpu_delta.0 <= 12 {
                                println!(
                                    "  memory as of op: CPU change on a GPU-written page seen by op {ord}: {:#x}+{:#x} entered before op {to}",
                                    pg + s as u64,
                                    e - s
                                );
                            }
                        }
                        gev_next += 1;
                    }
                    mem.cur.set(to);
                    mem_changed_pages += n;
                }
                let dims_at = part
                    .first()
                    .filter(|op| dims_arena && !known && !o.skipped && !r.lower.thread_dims_device_fed(op, &facts))
                    .and_then(|op| Some((op.tag, psvi_backend::render::indirect_thread_dims_address(op.scan)?)));
                if let (Some((tag, a)), Some(vk)) = (dims_at, &ctx) {
                    if r.thread_dims_in_arena(a) {
                        let label = format!("pass {} (chain {ci}) before thread-dimension op {tag}", c.pass);
                        if r.pending() > 0 {
                            r.flush_mem(&seeds, &pipes, &label, Some(&mem)).map_err(|e| e.to_string())?;
                        }
                        let v = vk.queue().timeline().last_submitted();
                        vk.queue()
                            .wait(v, Some(std::time::Duration::from_secs(10)))
                            .map_err(|e| format!("unit wait {label}: {e}"))?;
                        let h = psvi_firstpix::safety::kernel_hits();
                        if !h.is_empty() {
                            return Err(format!("kernel log reports GPU trouble {label}: {h:?}"));
                        }
                        match r.read_back_thread_dims(a) {
                            Some(words) => {
                                dims_readbacks.0 += 1;
                                r.lower.dims_from_gpu = Some((a, words));
                            }
                            None => dims_readbacks.2 += 1,
                        }
                    } else {
                        dims_readbacks.1 += 1;
                    }
                }
                let p = if o.skipped {
                    r.push_group(
                        ci as u64,
                        part,
                        &mem,
                        &facts,
                        &pipes,
                        &seeds,
                        &RefuseRest(format!("pass {} dropped in an earlier unit", c.pass)),
                    )
                } else {
                    r.push_group(ci as u64, part, &mem, &facts, &pipes, &seeds, &assist)
                };
                o.ops += p.ops;
                o.refused += p.refused;
                o.checks_failed += if o.skipped { 0 } else { p.checks_failed };
                if o.first.is_none() {
                    o.first = p.first;
                }
                o.skipped |= p.skipped;
                // Words not taken (the op was refused before it was lowered) are no later op's.
                r.lower.dims_from_gpu = None;
                // What the unit took: all of `part`, or less when the loop budget ended it.
                let used = (p.ops as usize).clamp(1, part.len());
                let by_budget = used < part.len();
                let part = &part[..used];
                at += used;
                k += 1;
                if as_of_op && it == 0 && let Some(z) = part.last() {
                    mem_intra_unit += mem_events[ev_next..].iter().take_while(|e| e.0 <= z.tag).count() as u64;
                }
                if at < pass_inputs.len() && r.pending() > 0 {
                    let label = format!(
                        "pass {} (chain {ci}) unit {k} of {}{} ({} ops)",
                        c.pass,
                        n_chunks.max(k + 1),
                        if by_budget { ", ended by the loop budget" } else { "" },
                        part.len()
                    );
                    r.flush_mem(&seeds, &pipes, &label, Some(&mem))
                        .map_err(|e| e.to_string())?;
                    if let Some(c) = &ctx {
                        let v = c.queue().timeline().last_submitted();
                        c.queue()
                            .wait(v, Some(std::time::Duration::from_secs(10)))
                            .map_err(|e| format!("unit wait after {label}: {e}"))?;
                        let h = psvi_firstpix::safety::kernel_hits();
                        if !h.is_empty() {
                            return Err(format!("kernel log reports GPU trouble after {label}: {h:?}"));
                        }
                        if fault_bench.on() && let (Some(a), Some(z)) = (part.first(), part.last()) {
                            let l = format!("pass {} ops {}..={}", chain[ci].pass, a.tag, z.tag);
                            fault_bench.step(&mut r, &mem, &l)?;
                        }
                        // What the indirect guard did in this unit (pre-submit log).
                        let _ = r.device.as_mut().and_then(|d| d.guard_summary());
                        let b = c.memory_budget();
                        let (vram, stop) = (b.device_local_usage(), psvi_firstpix::safety::vram_stop(&b));
                        if vram > stop {
                            return Err(format!(
                                "VRAM {} MiB over the {} MiB limit after {label}: stopping",
                                vram >> 20,
                                stop >> 20
                            ));
                        }
                    }
                }
            }
            if stop_here
                && let (Some(c), Some(at)) = (&ctx, dump_stop)
            {
                let label = format!("pass {} (chain {ci}) up to the --dump-before op {at}", chain[ci].pass);
                if r.pending() > 0 {
                    r.flush_mem(&seeds, &pipes, &label, Some(&mem)).map_err(|e| e.to_string())?;
                }
                let v = c.queue().timeline().last_submitted();
                c.queue()
                    .wait(v, Some(std::time::Duration::from_secs(10)))
                    .map_err(|e| format!("unit wait after {label}: {e}"))?;
                let h = psvi_firstpix::safety::kernel_hits();
                if !h.is_empty() {
                    return Err(format!("kernel log reports GPU trouble after {label}: {h:?}"));
                }
                let on = std::mem::replace(&mut fault_bench.verbose, true);
                fault_bench.step(&mut r, &mem, &format!("before op {at}"))?;
                fault_bench.verbose = on;
                let dir = std::env::var("PSVI_RR_BUF_DUMP")
                    .ok()
                    .map(PathBuf::from)
                    .or_else(|| out.clone())
                    .ok_or("--dump-before needs PSVI_RR_BUF_DUMP or --out")?;
                let _ = std::fs::create_dir_all(&dir);
                for &(a, n) in &dump_ranges {
                    let mut cv = Vec::new();
                    amap.canonical(a, n, &mut cv);
                    let taint = cv.iter().find_map(|&(c0, cn)| r.lower.tainted(c0, c0 + cn));
                    match r.read_back_guest(a, n).map(|v| v.concat()) {
                        Some(b) => {
                            let f = dir.join(format!("before{at}-{a:x}.bin"));
                            std::fs::write(&f, &b).map_err(|e| format!("{}: {e}", f.display()))?;
                            println!(
                                "  dump before op {at}: {a:#x}+{n:#x}: {} bytes{} -> {}",
                                b.len(),
                                taint.map_or(String::new(), |t| format!(" (TAINTED: {t:?})")),
                                f.display()
                            );
                        }
                        None => println!("  dump before op {at}: {a:#x}+{n:#x}: not in the arena (canonical {cv:x?})"),
                    }
                }
                if fault_bench.new_pages > 0 {
                    return Err(format!(
                        "{PAGE_FAULTS_AGAIN}: {} new pages before the --dump-before op {at}: the dumps are of a run that read zeros there; run again",
                        fault_bench.new_pages
                    ));
                }
                return Err(format!(
                    "{DUMP_BEFORE_DONE} op {at} (pass {}): {} ranges; {} ops of this pass pushed, {} refused, {} dropped by the recorder so far",
                    chain[ci].pass,
                    dump_ranges.len(),
                    o.ops,
                    refused_ops + o.refused,
                    r.stats.rejected
                ));
            }
            if stop_here
                && let (Some(c), Some(d), Some(f)) = (&ctx, &deferral, &gpu_resolve)
            {
                // Flush and wait for everything before the deferral op, then read its words (and
                // every later op's whose newest writer ran before it) back from the arena. A word
                // a refused op wrote (tainted) or outside the arena is recorded as unreadable.
                let label = format!("pass {} (chain {ci}) up to the GPU-resolve deferral point", chain[ci].pass);
                if r.pending() > 0 {
                    r.flush_mem(&seeds, &pipes, &label, Some(&mem)).map_err(|e| e.to_string())?;
                }
                let v = c.queue().timeline().last_submitted();
                c.queue()
                    .wait(v, Some(std::time::Duration::from_secs(10)))
                    .map_err(|e| format!("unit wait after {label}: {e}"))?;
                let h = psvi_firstpix::safety::kernel_hits();
                if !h.is_empty() {
                    return Err(format!("kernel log reports GPU trouble after {label}: {h:?}"));
                }
                // Ops that read zeros through page faults wrote words that are not this frame's:
                // nothing is read back from such a run (the pages are in the file now).
                fault_bench.step(&mut r, &mem, &label)?;
                if fault_bench.new_pages > 0 {
                    return Err(format!(
                        "{PAGE_FAULTS_AGAIN}: {} new pages up to {label}: no words read back; run again",
                        fault_bench.new_pages
                    ));
                }
                // An op the recorder dropped wrote nothing on the GPU: the arena holds the
                // capture's words where it would have written, not PSVI's output. Nothing is
                // read back then (the words file would claim GPU results that are not).
                if r.stats.rejected > 0 {
                    return Err(format!(
                        "GPU-RESOLVE: the recorder dropped {} ops up to {label}; the arena is not this run's GPU output there, nothing read back",
                        r.stats.rejected
                    ));
                }
                let take = d.take();
                let tainted = |a: u64| {
                    let mut cv = Vec::new();
                    amap.canonical(a, 4, &mut cv);
                    cv.iter().any(|&(c0, cn)| r.lower.tainted(c0, c0 + cn).is_some())
                };
                let clean: Vec<bool> = take.iter().map(|&(_, a)| !tainted(a)).collect();
                let want: Vec<(u64, u64)> =
                    take.iter().zip(&clean).filter(|x| *x.1).map(|(&(_, a), _)| (a, 4)).collect();
                let mut got = r.read_back_guest_many(&want).into_iter();
                let mut lines = String::new();
                let (mut words, mut unreadable) = (0usize, 0usize);
                for (&(o, a), ok) in take.iter().zip(&clean) {
                    let w = if *ok { got.next().flatten() } else { None }
                        .filter(|b| b.len() >= 4)
                        .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]));
                    // A CPU change or command-processor write of this word that op `o` sees and
                    // the arena does not hold yet (after the last unit's first op); the newer
                    // of the two (a CPU change of the same op is the newer state).
                    let late = match (
                        cpu_word(&gpu_versions, &gpu_events[gev_next..], o, a),
                        cp_word(&cp_supplies[cp_next..], o, a),
                    ) {
                        (Some(c), Some(p)) => Some(if p.0 > c.0 { p.1 } else { c.1 }),
                        (c, p) => c.or(p).map(|x| x.1),
                    };
                    let w = w.map(|v| match late {
                        Some(c) => {
                            cpu_words += u64::from(c != v);
                            c
                        }
                        None => v,
                    });
                    words += usize::from(w.is_some());
                    unreadable += usize::from(w.is_none());
                    lines.push_str(&gpu_resolve::line(o, a, w));
                }
                use std::io::Write;
                std::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(f)
                    .and_then(|mut fh| fh.write_all(lines.as_bytes()))
                    .map_err(|e| format!("--gpu-resolve {}: {e}", f.display()))?;
                let ops_n = {
                    let mut o: Vec<u64> = take.iter().map(|x| x.0).collect();
                    o.dedup();
                    o.len()
                };
                println!(
                    "memory as of op: {} CPU word runs ({} bytes) on GPU-written pages entered into the arena up to the deferral point; {cpu_words} read-back words replaced by a CPU change not entered yet",
                    cpu_delta.0, cpu_delta.1
                );
                return Err(format!(
                    "{GPU_RESOLVE_DEFERRED} before op {} (pass {}): {words} words of {ops_n} ops read back from the run's arena ({unreadable} unreadable or written by refused ops); run again to resolve on them",
                    d.at.map_or(0, |a| a.1),
                    chain[ci].pass
                ));
            }
            module_refusals += o.checks_failed;
            refused_ops += o.refused;
            if o.skipped {
                skipped_passes += 1;
            }
            if it == 0 {
                meter[ci].ops = o.ops;
                meter[ci].refused = o.refused;
                meter[ci].skipped = o.skipped.then(|| o.first.clone().unwrap_or_default());
            }
            // A pass from the capture: its buffer outputs come from the capture's memory at
            // the write-back call; its dependants may read them.
            if it == 0
                && from_capture.contains(&c.pass)
                && let Some(late) = &mem.late
            {
                let tgt: Vec<u64> = psvi_firstpix::gold::targets(c)
                    .iter()
                    .map(|t| t.guest_address)
                    .collect();
                let all: Vec<&OpIn<'_>> = pass_inputs.iter().collect();
                provide_writes(&mut r.lower, &mem, late, &all, &tgt, &mut fc);
                // Page-table writes (any memory): every range a later op reads that no later op
                // writes holds, at the write-back call, what passes up to this one left; the
                // granules that differ from the run's memory are supplied from there. Ranges a
                // later op writes keep the run's bytes (a page-table write of this pass into
                // them is lost: counted).
                let pt = pass_inputs.iter().any(|op| {
                    op.op.kind.shader_work().is_some_and(|w| {
                        op.seg.op_accesses(w).iter().any(|a| {
                            a.write && a.usage == psvi_ir::resolved::AccessUsage::PageTable
                        })
                    })
                });
                if pt {
                    let later = |po: &&psvi_firstpix::drive::PassOp| chain_of(po.ordinal).is_some_and(|k| k > ci);
                    let mut reads: Vec<(u64, u64)> = Vec::new();
                    let mut writes: Vec<(u64, u64)> = Vec::new();
                    for po in driven.ops.iter().filter(later) {
                        let Some(seg) = &po.contract else { continue };
                        for o in &seg.ops {
                            let Some(w) = o.kind.shader_work() else { continue };
                            for a in seg.op_accesses(w) {
                                use psvi_ir::resolved::AccessUsage as U;
                                if matches!(a.usage, U::PageTable | U::ImageHeap) || a.range.bytes == 0 {
                                    continue;
                                }
                                let r = (a.range.address, a.range.address.saturating_add(a.range.bytes.min(1 << 30)));
                                if a.write {
                                    writes.push(r);
                                }
                                if a.read || !a.write {
                                    reads.push(r);
                                }
                            }
                        }
                    }
                    let merge = |v: &mut Vec<(u64, u64)>| {
                        v.sort_unstable();
                        let mut out: Vec<(u64, u64)> = Vec::new();
                        for &(a, b) in v.iter() {
                            match out.last_mut() {
                                Some(l) if a <= l.1 => l.1 = l.1.max(b),
                                _ => out.push((a, b)),
                            }
                        }
                        *v = out;
                    };
                    merge(&mut reads);
                    merge(&mut writes);
                    const G: u64 = 64 << 10;
                    let (mut kept, mut diff_bytes, mut same_bytes) = (0u64, 0u64, 0u64);
                    let (mut x, mut y) = (vec![0u8; G as usize], vec![0u8; G as usize]);
                    let mut canon = Vec::new();
                    for &(a, b) in &reads {
                        let mut g = a & !(G - 1);
                        while g < b {
                            let (lo, hi) = (g.max(a), (g + G).min(b));
                            g += G;
                            let n = (hi - lo) as usize;
                            let wi = writes.partition_point(|w| w.1 <= lo);
                            if writes.get(wi).is_some_and(|w| w.0 < hi) {
                                kept += n as u64;
                                continue;
                            }
                            if !mem.base.read(lo, &mut x[..n]) || late.read(lo, &mut y[..n]).is_err() {
                                continue;
                            }
                            if x[..n] == y[..n] {
                                same_bytes += n as u64;
                                continue;
                            }
                            diff_bytes += n as u64;
                            mem.provide(lo, hi);
                            canon.clear();
                            amap.canonical(lo, hi - lo, &mut canon);
                            for &(c, cn) in &canon {
                                mem.provide(c, c + cn);
                            }
                            r.lower.memory_changed(lo, hi);
                        }
                    }
                    r.lower.host_provided_page_table();
                    println!(
                        "  PASS {} FROM CAPTURE page-table writes (shortcut): ranges later ops read: {} MiB supplied from the capture (differing granules), {} MiB equal, {} MiB kept from the run (a later op writes them: a page-table write of this pass there would be lost)",
                        c.pass,
                        diff_bytes >> 20,
                        same_bytes >> 20,
                        kept >> 20
                    );
                    fc.bytes += diff_bytes;
                }
                println!("  taint after pass {} from capture: {}", c.pass, r.lower.taint_summary());
                println!(
                    "  PASS {} FROM CAPTURE (shortcut): {} written ranges ({} MiB) supplied from the capture's memory at call {} ({} MiB equal to the run's memory, not re-read); {} outputs not covered {:?}",
                    c.pass,
                    fc.ranges,
                    fc.bytes >> 20,
                    gpu_memory_call.unwrap_or(0),
                    fc.same >> 20,
                    fc.uncovered,
                    fc.examples
                );
            }
            if it == 0 {
            println!(
                "  pass {}: {} ops, {} refused{}{}",
                c.pass,
                o.ops,
                o.refused,
                if o.skipped { ", SKIPPED (golden end images copied)" } else { "" },
                o.first.map_or(String::new(), |f| format!(" (first: {f})"))
            );
            let s = &r.lower.arena.stats;
            println!(
                "    arena after pass {}: frame region {:.1} MiB so far (refreshed {:.1} MiB, new extents {:.1} MiB, overflow extents {:.1} MiB; seed textures {} handed out, {:.1} MiB)",
                c.pass,
                r.lower.arena.bytes.len() as f64 / 1048576.0,
                s.refresh_bytes as f64 / 1048576.0,
                s.guest_new_bytes as f64 / 1048576.0,
                s.overflow_bytes as f64 / 1048576.0,
                seeds.texture_bytes.get().0,
                seeds.texture_bytes.get().1 as f64 / 1048576.0
            );
            }
            let last = ci + 1 == chain.len();
            if it == 0 && compare.contains(&c.pass) {
                for t in psvi_firstpix::gold::targets(c) {
                    let color = t.role == Role::Color;
                    let fmt = vk::Format::from_raw(t.view_format as i32);
                    // The golden image is one layer of the reference's image: the target of
                    // that layer (a layer above 0 a draw rendered lives at its own address).
                    let layer = t.layout.base_layer;
                    let ti = if color {
                        r.lower
                            .find_target_layer(
                                t.guest_address,
                                t.layout.width,
                                t.layout.height,
                                Some(fmt),
                                layer,
                            )
                            .or_else(|| {
                                r.lower.find_target_layer(
                                    t.guest_address,
                                    t.layout.width,
                                    t.layout.height,
                                    Some(vk::Format::from_raw(t.format as i32)),
                                    layer,
                                )
                            })
                    } else {
                        r.lower.find_target_layer(
                            t.guest_address,
                            t.layout.width,
                            t.layout.height,
                            None,
                            layer,
                        )
                    };
                    match ti {
                        Some(ti) => {
                            r.lower.readback_layer(ti, plan_aspect(t.aspect), layer);
                            pending_cmp.push((c.pass, t, ti));
                        }
                        None => { meter[ci].no_target += 1; println!(
                            "  pass {} {}{} {}: not rendered by the shared path (no target)",
                            c.pass,
                            t.role.name(),
                            t.slot,
                            t.aspect.name()
                        ) }
                    }
                }
            }
            if per_frame && !last {
                continue;
            }
            let label = format!(
                "pass {} (chain {ci}) oracle ops {}..={}",
                c.pass, c.first_op, c.last_op
            );
            let rep = r
                .flush_mem(&seeds, &pipes, &label, Some(&mem))
                .map_err(|e| e.to_string())?;
            if let Some(c) = &ctx {
                let v = c.queue().timeline().last_submitted();
                c.queue()
                    .wait(v, Some(std::time::Duration::from_secs(10)))
                    .map_err(|e| format!("unit wait after {label}: {e}"))?;
                let _ = r.device.as_mut().and_then(|d| d.guard_summary());
                let b = c.memory_budget();
                let (vram, stop) = (b.device_local_usage(), psvi_firstpix::safety::vram_stop(&b));
                // What the textures took by placement, and what the driver charges to the
                // system-RAM heaps: host-memory textures should show up there, not in VRAM.
                let d = r.device.as_ref();
                let parts = format!(
                    "heap textures {} MiB device-local + {} MiB host, texture cache {} + {} MiB, frame textures {} + {} MiB; system-RAM heaps {} MiB",
                    d.map_or(0, |d| d.heap.vram_bytes >> 20),
                    d.map_or(0, |d| d.heap.host_bytes >> 20),
                    d.map_or(0, |d| d.cache.vram_bytes >> 20),
                    d.map_or(0, |d| d.cache.host_bytes >> 20),
                    d.map_or(0, |d| d.tex_vram_bytes >> 20),
                    d.map_or(0, |d| d.tex_host_bytes >> 20),
                    psvi_firstpix::safety::host_heap_usage(&b) >> 20
                );
                println!(
                    "    vram after pass {}: {} MiB (stop {} MiB, budget {} MiB; {parts})",
                    chain[ci].pass,
                    vram >> 20,
                    stop >> 20,
                    b.device_local_budget() >> 20
                );
                if vram > stop {
                    return Err(format!(
                        "VRAM {} MiB over the {} MiB limit after {label}: stopping ({parts})",
                        vram >> 20,
                        stop >> 20
                    ));
                }
                let h = psvi_firstpix::safety::kernel_hits();
                if !h.is_empty() {
                    return Err(format!(
                        "kernel log reports GPU trouble after {label}: {h:?}"
                    ));
                }
                // `--page-faults` / `--fault-pages`: the guest pages this pass's shaders read by
                // device address without a page-table entry (zeros read).
                fault_bench.step(&mut r, &mem, &format!("pass {} (its last unit)", chain[ci].pass))?;
                // Diagnostic `PSVI_RR_DUMP_GUEST=pass:addr:len` (hex addr/len): the arena's bytes
                // of the range after that pass, as a histogram of its dwords.
                if let Ok(spec) = std::env::var("PSVI_RR_DUMP_GUEST") {
                    for item in spec.split(',') {
                        let v: Vec<&str> = item.split(':').collect();
                        let hex = |x: &str| u64::from_str_radix(x.trim_start_matches("0x"), 16).ok();
                        if let [p, a, n] = v[..]
                            && p.parse::<u32>().ok() == Some(chain[ci].pass)
                            && let (Some(a), Some(n)) = (hex(a), hex(n))
                        {
                            match r.read_back_guest(a, n).map(|v| v.concat()) {
                                Some(b) => {
                                    // With `PSVI_RR_BUF_DUMP=<dir>` the bytes go to
                                    // passNNN-<address>-guest.bin as well.
                                    if let Ok(dir) = std::env::var("PSVI_RR_BUF_DUMP") {
                                        let _ = std::fs::create_dir_all(&dir);
                                        let _ = std::fs::write(
                                            format!("{dir}/pass{:03}-{a:x}-guest.bin", chain[ci].pass),
                                            &b,
                                        );
                                    }
                                    let mut h: HashMap<u32, u64> = HashMap::new();
                                    for w in b.chunks_exact(4) {
                                        *h.entry(u32::from_le_bytes([w[0], w[1], w[2], w[3]])).or_default() += 1;
                                    }
                                    let mut top: Vec<(u32, u64)> = h.into_iter().collect();
                                    top.sort_by_key(|x| std::cmp::Reverse(x.1));
                                    top.truncate(6);
                                    println!("    guest {a:#x}+{n:#x} after pass {p}: top dwords {top:x?}");
                                }
                                None => {
                                    let ov: Vec<String> = r
                                        .lower
                                        .arena
                                        .guest_copies()
                                        .iter()
                                        .filter(|e| e.0 < a + n && a < e.0 + e.1)
                                        .map(|e| format!("{:#x}+{:#x}", e.0, e.1))
                                        .collect();
                                    let mut cv = Vec::new();
                                    amap.canonical(a, n, &mut cv);
                                    println!("    guest {a:#x}+{n:#x} after pass {p}: not in the arena (overlapping copies {ov:?}; canonical {cv:x?}, may alias {})", amap.may_alias(a, n))
                                }
                            }
                        }
                    }
                }
                // GPU-written buffer ranges the capture recorded at the end of this pass
                // (golden/buffers), against the arena's bytes after the pass.
                if it == 0
                    && (compare_buffers || isolate)
                    && (isolate || buffer_passes.as_ref().is_none_or(|v| v.contains(&chain[ci].pass)))
                    && let Some(gb) = trace.gold().pass_buffers_for(chain[ci].pass)
                {
                    let want: Vec<(u64, u64)> = gb.ranges.iter().map(|x| (x.address, x.size)).collect();
                    // Batches of at most 64 MiB keep staging memory bounded on large passes.
                    let got = r.read_back_guest_batched(&want, 64 << 20);
                    let mut k = 0usize;
                    let br = psvi_trace::gold::compare_pass_buffers(
                        chain[ci].pass,
                        gb,
                        |a, n| {
                            let i = want[k..].iter().position(|w| *w == (a, n)).map_or(want.len(), |p| p + k);
                            k = (i + 1).min(want.len());
                            Ok::<_, std::convert::Infallible>(got.get(i).cloned().flatten())
                        },
                        |d| trace.golden_bytes(d),
                    );
                    match br {
                        Ok(br) if compare_buffers => {
                            let m = &mut meter[ci];
                            m.buf_compared += br.compared as u32;
                            m.buf_matching += br.matching as u32;
                            m.buf_first = br.first_diff.as_ref().map(|d| (d.address, d.writer_ops.clone()));
                            for l in &br.lines {
                                println!("{l}");
                            }
                            // Every differing range (address, size, writers, differing bytes);
                            // a recorded range the arena does not hold is named too (it is
                            // not compared: "missing from arena").
                            for (x, g) in gb.ranges.iter().zip(&got) {
                                if g.is_none() {
                                    println!(
                                        "    buffer MISSING pass {}: {:#x}+{:#x} writers {:?}: not in the arena, not compared",
                                        chain[ci].pass, x.address, x.size, x.writer_ops
                                    );
                                }
                                let (Some(g), Some(w)) = (g, trace.golden_bytes(&x.data)) else { continue };
                                if g.as_slice() != w {
                                    let d = g.iter().zip(w).filter(|(p, q)| p != q).count();
                                    let rv = record_verdict(x.address, g, w).map_or(String::new(), |v| {
                                        format!(" (append list: {})", v.describe(record_bytes_at(x.address, w.len())))
                                    });
                                    println!(
                                        "    buffer DIFF pass {}: {:#x}+{:#x} writers {:?}: {d} bytes differ{rv}",
                                        chain[ci].pass, x.address, x.size, x.writer_ops
                                    );
                                    // Diagnostic `PSVI_RR_BUF_DUMP=<dir>`: both sides of every
                                    // differing range (passNNN-<address>-psvi.bin / -gold.bin);
                                    // `PSVI_RR_BUF_DUMP_PASSES=49,50` limits it to those passes.
                                    let wanted = std::env::var("PSVI_RR_BUF_DUMP_PASSES").map_or(true, |v| {
                                        v.split(',').any(|p| p.trim().parse::<u32>().ok() == Some(chain[ci].pass))
                                    });
                                    if let Ok(dir) = std::env::var("PSVI_RR_BUF_DUMP")
                                        && wanted
                                    {
                                        let stem = format!("{dir}/pass{:03}-{:x}", chain[ci].pass, x.address);
                                        let _ = std::fs::create_dir_all(&dir);
                                        let _ = std::fs::write(format!("{stem}-psvi.bin"), g);
                                        let _ = std::fs::write(format!("{stem}-gold.bin"), w);
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                    if isolate {
                        let (mut eq, mut ne, mut absent, mut supplied) = (0u32, 0u32, 0u32, 0u64);
                        let (mut reordered, mut unwritten) = (0u32, 0u32);
                        let mut first: Option<String> = None;
                        // Every range that is not equal, by its first writer op (the earliest
                        // real difference is the one to explain first).
                        let mut classes: Vec<(u64, String)> = Vec::new();
                        let first_writer = |x: &psvi_trace::gold::GoldenBufferRange| x.writer_ops.iter().min().copied().unwrap_or(u64::MAX);
                        for (x, g) in gb.ranges.iter().zip(&got) {
                            let Some(w) = trace.golden_bytes(&x.data).filter(|_| x.status == DataStatus::Ok) else {
                                continue;
                            };
                            match g {
                                Some(g) if g.as_slice() == w => eq += 1,
                                Some(g)
                                    if matches!(
                                        record_verdict(x.address, g, w),
                                        Some(psvi_trace::gold::RecordCompare::Reordered { .. })
                                    ) =>
                                {
                                    reordered += 1;
                                    classes.push((first_writer(x), format!("{:#x}+{:#x}: reordered (--append-list)", x.address, x.size)));
                                }
                                Some(g) if reordered_records(g, w).is_some() => {
                                    // Without `--append-list`: the same multiset of records of
                                    // some size (an append list filled in another order).
                                    reordered += 1;
                                    let (rec, n) = reordered_records(g, w).unwrap_or_default();
                                    classes.push((
                                        first_writer(x),
                                        format!("{:#x}+{:#x}: reordered (same {n} records of {rec} bytes, other order)", x.address, x.size),
                                    ));
                                }
                                Some(g) => {
                                    ne += 1;
                                    // The pass's input bytes (before the golden ones replace
                                    // them below): differing bytes the run never changed.
                                    let mut input = vec![0u8; g.len()];
                                    let (nd, nu) = if mem.read(x.address, &mut input) {
                                        unwritten_diffs(g, w, &input)
                                    } else {
                                        (g.iter().zip(w).filter(|(p, q)| p != q).count(), 0)
                                    };
                                    if nd > 0 && nu == nd {
                                        unwritten += 1;
                                    }
                                    let k = g.iter().zip(w).position(|(p, q)| p != q).unwrap_or(0) & !3;
                                    let word = |b: &[u8]| {
                                        b.get(k..k + 4).map_or(0, |c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                                    };
                                    classes.push((
                                        first_writer(x),
                                        format!(
                                            "{:#x}+{:#x}: {} ({nd} bytes differ, {nu} unwritten; first at +{k:#x}: ours {:08x} reference {:08x}) writers {:?}",
                                            x.address,
                                            x.size,
                                            if nd > 0 && nu == nd { "only unwritten" } else { "REAL" },
                                            word(g),
                                            word(w),
                                            &x.writer_ops[..x.writer_ops.len().min(12)]
                                        ),
                                    ));
                                    if first.is_none() {
                                        let k = g.iter().zip(w).position(|(p, q)| p != q).unwrap_or(0) & !3;
                                        let words = |b: &[u8]| -> String {
                                            b.get(k..(k + 16).min(b.len()))
                                                .unwrap_or(&[])
                                                .chunks_exact(4)
                                                .map(|c| format!("{:08x}", u32::from_le_bytes([c[0], c[1], c[2], c[3]])))
                                                .collect::<Vec<_>>()
                                                .join(" ")
                                        };
                                        first = Some(format!(
                                            "{:#x}+{:#x} writers {:?}: {nd} bytes differ ({nu} of them unwritten by the run: ours = the pass's input), first at +{k:#x}: ours [{}] reference [{}]",
                                            x.address,
                                            x.size,
                                            x.writer_ops,
                                            words(g),
                                            words(w)
                                        ));
                                    }
                                }
                                None => absent += 1,
                            }
                            // The golden bytes become the run's memory (guest and canonical
                            // addresses); only granules that differ are read again by the arena.
                            supplied += gold_supply(&mem, &amap, &mut r.lower, x.address, w, g.as_deref());
                        }
                        // Device-address stores are in the record too: the "all memory" taint
                        // of a refused page-table writer is covered.
                        r.lower.host_provided_page_table();
                        classes.sort_by_key(|c| c.0);
                        for (fw, c) in &classes {
                            println!("    ISO range pass {} first writer {fw}: {c}", chain[ci].pass);
                        }
                        iso_rows.push(format!(
                            "ISO pass {:3} ops {:5}..={:5} {:4} ops {:4} refused{}: ranges {:3} compared {:3} equal {:3} differ ({:3} only unwritten) {:2} absent{}{}",
                            chain[ci].pass,
                            chain[ci].first_op,
                            chain[ci].last_op,
                            meter[ci].ops,
                            meter[ci].refused,
                            if meter[ci].skipped.is_some() { " (SKIPPED)" } else { "" },
                            eq + ne + reordered,
                            eq,
                            ne,
                            unwritten,
                            absent,
                            if reordered > 0 { format!(" {reordered:3} reordered (append lists: same records, different order)") } else { String::new() },
                            first.as_ref().map_or(String::new(), |f| format!("; first differing {f}"))
                        ));
                        println!(
                            "  isolation after pass {}: {} MiB of golden bytes supplied to the arena ({} MiB golden overlay in all)",
                            chain[ci].pass,
                            supplied >> 20,
                            mem.gold_bytes() >> 20
                        );
                    }
                }
            }
            // Isolation: the pass's targets hold the golden end images for the passes after it.
            if isolate && it == 0 {
                let skipped = if meter[ci].skipped.is_some() { " (SKIPPED)" } else { "" };
                match trace.gold().pass_buffers_for(c.pass) {
                    None => iso_rows.push(format!(
                        "ISO pass {:3} ops {:5}..={:5} {:4} ops {:4} refused{skipped}: no buffer record",
                        c.pass, c.first_op, c.last_op, meter[ci].ops, meter[ci].refused,
                    )),
                    // Without a GPU nothing is read back (the block above needs one): the
                    // golden buffer ranges of every pass, rendered or skipped, are supplied and
                    // untainted here, so readers of a refused writer's outputs are not refused
                    // as upstream-missing in a dry run either.
                    Some(gb) if ctx.is_none() => {
                        let (mut n, mut supplied) = (0u32, 0u64);
                        for x in &gb.ranges {
                            let Some(w) = trace.golden_bytes(&x.data).filter(|_| x.status == DataStatus::Ok) else {
                                continue;
                            };
                            n += 1;
                            supplied += gold_supply(&mem, &amap, &mut r.lower, x.address, w, None);
                        }
                        r.lower.host_provided_page_table();
                        iso_rows.push(format!(
                            "ISO pass {:3} ops {:5}..={:5} {:4} ops {:4} refused{skipped}: ranges {n:3} supplied (no GPU: not compared)",
                            c.pass, c.first_op, c.last_op, meter[ci].ops, meter[ci].refused,
                        ));
                        println!(
                            "  isolation after pass {}: {} MiB of golden bytes supplied without a read-back ({} MiB golden overlay in all)",
                            c.pass,
                            supplied >> 20,
                            mem.gold_bytes() >> 20
                        );
                    }
                    Some(_) => {}
                }
                // The golden end images become the targets' contents (a skipped pass's were
                // copied when it was skipped). They are the reference's contents: what a refused
                // op of the pass wrote into them (storage-image writes, gold run-06 pass 49 op
                // 2322; every op of a skipped pass) is supplied, so its taint must not refuse
                // later readers.
                let mut tgt = Vec::new();
                if meter[ci].skipped.is_some() {
                    tgt.extend(psvi_firstpix::gold::targets(c).iter().map(|t| t.guest_address));
                } else {
                    for (t, a, bytes) in assist.skipped_group(ci as u64) {
                        if let Ok(ti) = r.lower.ensure_target(t.address, t.width, t.height, t.format, t.color, t.layer + 1) {
                            r.lower.host_contents_layer(ti, a, t.layer, bytes);
                            tgt.push(t.address);
                        }
                    }
                }
                let n = untaint_target_writes(&mut r.lower, &pass_inputs, &tgt);
                if n > 0 {
                    println!("  isolation after pass {}: {n} refused-op writes into golden targets supplied by their end images (untainted)", c.pass);
                }
                if meter[ci].refused > 0 {
                    println!("  isolation after pass {}: still tainted: {}", c.pass, r.lower.taint_summary());
                }
            }
            if let Some(rep) = rep {
                for (pass, t, ti) in pending_cmp.drain(..) {
                    let Some((_, _, _, got)) = rep
                        .readbacks
                        .iter()
                        .find(|(x, a, l, _)| *x == ti && *a == plan_aspect(t.aspect) && *l == t.layout.base_layer)
                    else {
                        continue;
                    };
                    let Some(want) = psvi_firstpix::gold::expected(&trace, &t) else {
                        continue;
                    };
                    // The comparison itself (bytes, metrics, picture, raw dumps) runs on the
                    // compare threads; its lines are printed in this order when it is done.
                    let pcfg = psvi_firstpix::frame::RunConfig {
                        pass,
                        out: pictures.clone(),
                        real_gpu: true,
                        validation: false,
                        resolve_prefix: true,
                        tolerance: None,
                        from: None,
                        repeat: 0,
                        bda_pages: Vec::new(),
                        frame: None,
                        spirv_override: None,
                        list_modules: false,
                        oracle_key: false,
                        no_gpu: false,
                        late_memory: true,
                        accept_modules: Vec::new(),
                        omit_ops: Vec::new(),
                        // Buffers here hold the window-end memory (the drive's map).
                        late_cpu_memory: true,
                        split_ops: 0,
                    };
                    let final_pass = chain.last().is_some_and(|c| c.pass == pass);
                    // Pictures carry the run's identity: replay, frame, assisted or strict.
                    let tag = if shortcut_free && skipped_passes == 0 { "STRICT" } else { "assisted" };
                    cmp_pool.submit(CmpJob {
                        pass,
                        t,
                        got: got.clone(),
                        want: want.bytes.to_vec(),
                        pcfg,
                        final_pass,
                        picture_prefix: format!("render-replay-frame{}-{tag}-", frame.unwrap_or(0)),
                        out: out.clone(),
                    });
                }
            } else {
                pending_cmp.clear();
            }
            // Comparisons that are done by now (in order); a measurement repeat waits for all.
            apply_cmp(cmp_pool.take(false), &mut meter, &mut all_ok);
        }
        }
        apply_cmp(cmp_pool.take(true), &mut meter, &mut all_ok);
        println!(
            "compare: {} targets on {} threads: {:.1} s of work, the render thread waited {:.1} s for it",
            cmp_pool.submitted,
            cmp_pool.threads.max(1),
            cmp_pool.busy.as_secs_f64(),
            cmp_pool.waited.as_secs_f64()
        );
        let cpu_s = t_cpu.elapsed().as_secs_f64();
        if repeat > 0 {
            perf_ctl("disable");
        }
        // The planner on the same ops through the plan adapter (the chain's planning of the
        // contract): the figures the shared path's passes and barriers compare with.
        {
            let mut ad = psvi_backend::plan_adapter::PlanAdapter::new();
            let mut input = psvi_ir::plan::input::PlanInput::default();
            for &tag in &r.lower.rendered_tags {
                let Some(po) = driven.ops.iter().find(|po| po.ordinal == tag) else {
                    continue;
                };
                let Some(seg) = &po.contract else { continue };
                if let Some(op) = seg.ops.iter().find(|o| o.kind.is_shader_work()) {
                    ad.append_ops(seg, std::slice::from_ref(op), &mut input);
                }
            }
            ad.mark_host_only(&mut input);
            let mut planner = psvi_plan::Planner::new(psvi_plan::Config::default());
            let mut plan = psvi_ir::plan::output::Plan::default();
            match planner.plan(&input, &mut plan) {
                Ok(()) => println!(
                    "planner on the same {} ops (plan adapter, frame unit): {} passes, {} groups, {} barrier commands; splits hazard {} change {} cut {} full {}",
                    r.lower.rendered_tags.len(),
                    plan.stats.passes,
                    plan.stats.groups,
                    plan.stats.barrier_cmds,
                    plan.stats.split_hazard,
                    plan.stats.split_change,
                    plan.stats.split_cut,
                    plan.stats.split_full
                ),
                Err(e) => println!("planner on the same ops: {e}"),
            }
        }
        let red = &r.lower.textures.sampler_reduction;
        println!(
            "samplers: {} ({} min, {} max reduction)",
            red.len(),
            red.iter().filter(|x| **x == Some(1)).count(),
            red.iter().filter(|x| **x == Some(2)).count()
        );
        println!(
            "target reloads after buffer writes: {} reloaded, {} stale not reloaded{}",
            r.lower.target_reloads,
            r.lower.target_reload_skipped,
            if r.lower.target_reload { "" } else { " (off: PSVI_TARGET_RELOAD=0)" }
        );
        let s = &r.stats;
        let ops = s.rendered_ops.max(1) as f64;
        println!(
            "refused ops: {refused_ops} ({module_refusals} module mismatches); renderer refusals {:?}",
            r.lower.stats.refused
        );
        for e in r.lower.stats.examples.iter().take(12) {
            println!("  refusal: {e}");
        }
        println!(
            "SHARED PATH: {} units, {} plan ops, {} rendered ops, {} HTile clears; {} submits, {} command buffers, {} passes, {} nodes, {} barrier commands",
            s.units,
            s.plan_ops,
            s.rendered_ops,
            s.htile_clears,
            s.submits,
            s.cmd_buffers,
            s.passes,
            s.nodes,
            s.barrier_cmds
        );
        println!(
            "plan: {} groups; node splits: hazard {}, target/kind change {}, batch cut {}, full barrier {}; {} full barrier sets",
            s.groups, s.split_hazard, s.split_change, s.split_cut, s.split_full, s.full_barriers
        );
        println!(
            "CPU ns/op: lower {:.0}, unit build {:.0}, device setup {:.0}, plan {:.0}, record+submit {:.0}; wall {:.2} s",
            s.lower_ns as f64 / ops,
            s.build_ns as f64 / ops,
            s.setup_ns as f64 / ops,
            s.plan_ns as f64 / ops,
            s.record_ns as f64 / ops,
            cpu_s
        );
        let ops_all = s.rendered_ops.max(1) as f64;
        println!(
            "CPU instructions/op (calling thread): lower {:.0}, unit build {:.0}, device setup {:.0}, plan {:.0}, record+submit {:.0}; record workers {:.0} ns/op",
            s.lower_instr as f64 / ops_all,
            s.build_instr as f64 / ops_all,
            s.setup_instr as f64 / ops_all,
            s.plan_instr as f64 / ops_all,
            s.record_instr as f64 / ops_all,
            s.record_worker_ns as f64 / ops_all
        );
        // GPU time per category and program (PSVI_GPU_TIME=1): every unit's stamps once the
        // queue drained; one window over the whole run, `repeat + 1` frames.
        if let Some(d) = r.device.as_mut()
            && d.gpu_time.is_some()
        {
            let v = d.context().queue().timeline().last_submitted();
            if v > 0 && let Err(e) = d.wait(v, std::time::Duration::from_secs(20)) {
                println!("[gpu-time] not all units completed: {e}");
            }
            if let Some(gt) = d.gpu_time_report(cpu_s, u64::from(repeat) + 1, cpu_s) {
                for l in gt.lines().filter(|l| !l.is_empty()) {
                    println!("{l}");
                }
            }
            if let Some(t) = d.gpu_time.as_ref() {
                println!(
                    "[gpu-time] units read {}, unreadable {}, still pending {} (node stamps; breadcrumbs on: a full barrier per node)",
                    t.units_read,
                    t.unreadable,
                    t.pending()
                );
            }
        }
        let last = r.lower.arena.take_stats();
        print_arena(&last, repeat);
        {
            let c = &r.lower.cache_stats;
            let d = r.device.as_ref();
            println!(
                "texture cache: {} lookups, {} created, {} invalidated, {} retired, {} evicted ({:.1} MiB), {} images alive, {:.1} MiB live (budget {:.0} MiB, PSVI_RENDER_TEXCACHE_MIB), {} frames over budget; device {:.1} MiB VRAM + {:.1} MiB host",
                c.lookups,
                c.created,
                c.invalidated,
                c.retired,
                c.evicted,
                c.evicted_bytes as f64 / 1048576.0,
                r.lower.cache_images_alive(),
                r.lower.cache_live_bytes as f64 / 1048576.0,
                r.lower.cache_budget as f64 / 1048576.0,
                c.over_budget_frames,
                d.map_or(0.0, |d| d.cache.vram_bytes as f64 / 1048576.0),
                d.map_or(0.0, |d| d.cache.host_bytes as f64 / 1048576.0),
            );
        }
        println!(
            "arena: frame region {} KiB in use; {} live extents, {:.1} MiB, extent region high water {:.1} MiB (mode {}); {} alias-split bindings (homes copied in {:.1} MiB, written back {:.1} MiB), {} extents retired mid-unit",
            r.lower.arena.end().saturating_sub(r.lower.arena.frame_base()) / 1024,
            r.lower.arena.guest_copies().len(),
            r.lower.arena.extent_bytes() as f64 / 1048576.0,
            r.lower.arena.extent_high_water() as f64 / 1048576.0,
            if r.lower.arena.persistent() { "persistent" } else { "per frame" },
            last.alias_split,
            last.alias_sync_in_bytes as f64 / 1048576.0,
            last.alias_sync_out_bytes as f64 / 1048576.0,
            last.mid_unit_retires
        );
        println!("skipped passes (harness rule): {skipped_passes}");
        if dims_arena {
            println!(
                "thread dims ({}): {} computed on the GPU (no wait), {} without extent binding; {} read back ({} taken by their op, {} differing from guest memory), {} in no arena extent (guest memory), {} readbacks failed; over the cap {}",
                dims_src.name(),
                r.lower.stats.dims_device,
                r.lower.stats.dims_device_unbound,
                dims_readbacks.0,
                r.lower.stats.dims_from_gpu,
                r.lower.stats.dims_from_gpu_differ,
                dims_readbacks.1,
                dims_readbacks.2,
                r.lower.stats.dims_over_cap
            );
        }
        if as_of_op {
            println!(
                "memory as of op: {mem_changed_pages} page changes reported between units; {mem_intra_unit} (counted once per unit) fall inside a unit (its ops read the unit's first op's memory); {units_cut} units ended early before an op reading a page changed inside them"
            );
            println!(
                "memory as of op: {} CPU word runs ({} bytes) on GPU-written pages entered into the arena ({} of {} change events); {writeback_bytes} changed bytes left out as the reference's GPU results written back",
                cpu_delta.0,
                cpu_delta.1,
                gev_next,
                gpu_events.len()
            );
            println!(
                "memory as of op: {} command-processor writes ({} bytes) on GPU-written pages entered whole ({} in the window)",
                cp_supplied.0,
                cp_supplied.1,
                cp_supplies.len()
            );
        }
        println!("{}", psvi_firstpix::safety::rss_line("end of the passes"));
        print_meter(&meter, &driven, &assist, &from_capture, (fc.ranges, fc.bytes, fc.uncovered));
        if isolate {
            println!("ISOLATION TABLE (each pass on the reference's inputs; buffers vs golden/buffers):");
            for l in &iso_rows {
                println!("  {l}");
            }
        }
        if fc_ops.ranges + fc_ops.uncovered > 0 || !assist.omit.is_empty() {
            println!(
                "SHORTCUTS (ops from capture): {} ops left out (SRT guard; --omit-srt-refused): {} written ranges ({} MiB) supplied from the capture, {} outputs not covered {:?}",
                assist.omit.len(),
                fc_ops.ranges,
                fc_ops.bytes >> 20,
                fc_ops.uncovered,
                fc_ops.examples
            );
        }
        if let Some(st) = &heap_stats {
            let st = st.get();
            println!(
                "image heap slot: {} packets, {} new elements, {} KiB slot words in {} submits",
                st.packets,
                st.new_elements,
                st.slot_upload_bytes / 1024,
                st.slot_submits
            );
        }
        if let Some(d) = &r.device {
            println!(
                "heap textures: {:.1} MiB uploaded in {} chunks ({:.1} MiB device-local, {:.1} MiB in host memory: {} images), {:.1} ms, {} not resident (null): {:?}",
                d.heap.uploaded_bytes as f64 / (1u64 << 20) as f64,
                d.heap.upload_chunks,
                d.heap.vram_bytes as f64 / (1u64 << 20) as f64,
                d.heap.host_bytes as f64 / (1u64 << 20) as f64,
                d.heap.host_images,
                d.heap.upload_ns as f64 / 1e6,
                d.heap.failed.len(),
                &d.heap.notes[..d.heap.notes.len().min(4)]
            );
        }
        for f in pipes
            .failed
            .lock()
            .map(|f| f.clone())
            .unwrap_or_default()
            .iter()
            .take(10)
        {
            println!("  {f}");
        }
        drop(r);
        drop(pipes);
        if let Some(c) = &ctx {
            let v = c.queue().timeline().last_submitted();
            let _ = c.queue().wait(v, Some(std::time::Duration::from_secs(20)));
            let _ = c.queue().timeline().collect();
        }
        if fault_bench.unseen > 0 {
            println!(
                "PAGE FAULTS: {} guest pages read as zeros (no --fault-pages FILE): the comparisons above are not final",
                fault_bench.unseen
            );
        }
        if fault_bench.new_pages > 0 {
            return Err(format!(
                "{PAGE_FAULTS_AGAIN}: {} new pages in this run: ops read zeros there, the results are not final; run again",
                fault_bench.new_pages
            ));
        }
        Ok(all_ok)
    };
    let result = match &ctx {
        Some(c) => {
            let info = psvi_record::device::device_info(c, heap_cap);
            let (r, end) = psvi_record::device::with_pipeline_device(c, info, |d| run(Some(d)));
            if end == psvi_record::device::ScopeEnd::Leaked {
                println!("note: pipeline device wrapper leaked");
            }
            println!("validation errors: {}", c.validation().error_count());
            r
        }
        None => run(None),
    };
    drop(ctx);
    if !no_gpu {
        let h = psvi_firstpix::safety::kernel_hits();
        if !h.is_empty() {
            eprintln!("kernel log reports GPU trouble after the run: {h:?}");
            return ExitCode::FAILURE;
        }
        println!("kernel log clean");
    }
    match result {
        Err(e) if e.starts_with(GPU_RESOLVE_DEFERRED) || e.starts_with(PAGE_FAULTS_AGAIN) => {
            println!("{e}");
            ExitCode::from(3)
        }
        Err(e) if e.starts_with(DUMP_BEFORE_DONE) => {
            println!("{e}");
            ExitCode::SUCCESS
        }
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::from(1),
        Err(e) => fail("run", e),
    }
}

#[cfg(test)]
mod tests {
    use super::{
        as_of_version, cp_word, dims_unit_len, gold_granules, reordered_records, unit_len, unwritten_diffs, whole_pass_unit,
        without_writebacks,
    };

    /// Arena thread dimensions: an indirect thread-dimension op starts a unit (its words are
    /// read back after every earlier op completed); one at the front stays in the unit.
    #[test]
    fn thread_dims_ops_start_a_unit() {
        assert_eq!(dims_unit_len(&[false, false, true, false]), 2);
        assert_eq!(dims_unit_len(&[true, false, false]), 3);
        assert_eq!(dims_unit_len(&[true, true]), 1);
        assert_eq!(dims_unit_len(&[false, false]), 2);
        assert_eq!(dims_unit_len(&[]), 1);
    }

    #[test]
    fn as_of_version_reads_the_page_as_the_op_saw_it() {
        // One page with three versions: before the window (op 0), after a change op 2621 sees,
        // and the window end (op 2789, the map's own: the reference's results written back).
        let page = |b: u8| Box::new([b; 4096]);
        let mut v = psvi_firstpix::drive::MemVersions::default();
        v.insert(0x8000, vec![(0, page(1)), (2621, page(2)), (2789, page(3))]);
        // The map's own bytes (window end) as read before the versions are applied.
        let read = |cur: u64, addr: u64, n: usize| {
            let mut out = vec![3u8; n];
            as_of_version(&v, cur, addr, &mut out);
            out
        };
        // The window start sees the version before any change: not the window end's results.
        assert_eq!(read(2001, 0x8000, 8), vec![1u8; 8]);
        assert_eq!(read(2621, 0x8ff8, 8), vec![2u8; 8]);
        // From the last version on the map's own bytes stay.
        assert_eq!(read(2789, 0x8000, 8), vec![3u8; 8]);
        // A read across the page end: only the versioned page's part is replaced.
        assert_eq!(read(2001, 0x8ffc, 8), [vec![1u8; 4], vec![3u8; 4]].concat());
    }

    #[test]
    fn cp_word_takes_the_newest_write_the_op_sees() {
        use psvi_firstpix::drive::CpWritten;
        let w = |ordinal: u64, address: u64, v: u32| CpWritten {
            ordinal,
            address,
            bytes: 8,
            from_shader: false,
            data: [v.to_le_bytes(), v.to_le_bytes()].concat(),
        };
        let cp = [w(10, 0x100, 1), w(20, 0x104, 2), w(30, 0x100, 3)];
        assert_eq!(cp_word(&cp, 25, 0x104), Some((20, 2)));
        assert_eq!(cp_word(&cp, 25, 0x100), Some((10, 1)));
        assert_eq!(cp_word(&cp, 30, 0x104), Some((30, 3)));
        assert_eq!(cp_word(&cp, 5, 0x100), None);
        // Past the end of every write.
        assert_eq!(cp_word(&cp, 40, 0x10c), None);
    }

    #[test]
    fn writebacks_of_gpu_results_are_left_out() {
        // Range 0x1100..0x1200 written by op 50: a change seen by op 60 (previous version 40)
        // is its write-back there; the bytes outside the range stay.
        let outputs = vec![(0x1100u64, 0x1200u64, vec![50u64])];
        assert_eq!(without_writebacks(&outputs, &[], 0x1000, &[(0xf8, 0x210)], 40, 60), vec![(0xf8, 0x100), (0x200, 0x210)]);
        // The writer ran before the previous version: a real CPU change, entered whole.
        assert_eq!(without_writebacks(&outputs, &[], 0x1000, &[(0xf8, 0x210)], 51, 60), vec![(0xf8, 0x210)]);
        // The writer runs after the change: entered (the CPU prepared the memory it reads).
        assert_eq!(without_writebacks(&outputs, &[], 0x1000, &[(0x100, 0x108)], 0, 50), vec![(0x100, 0x108)]);
    }

    #[test]
    fn command_processor_writes_are_not_writebacks() {
        // Op 50 writes 0x1100..0x1200 (golden); a WRITE_DATA seen by op 60 puts 0x1110..0x1120
        // there: those words are a write in the stream and are entered, the rest of the change
        // stays a write-back.
        let outputs = vec![(0x1100u64, 0x1200u64, vec![50u64])];
        let cp = [(60u64, 0x1110u64, 0x1120u64)];
        assert_eq!(
            without_writebacks(&outputs, &cp, 0x1000, &[(0x100, 0x130)], 40, 60),
            vec![(0x110, 0x120)]
        );
        // A CP write of another version (seen by op 40, the previous one) explains nothing here.
        let cp = [(40u64, 0x1110u64, 0x1120u64)];
        assert!(without_writebacks(&outputs, &cp, 0x1000, &[(0x100, 0x130)], 40, 60).is_empty());
    }

    #[test]
    fn only_a_dropped_pass_stays_one_unit() {
        assert!(whole_pass_unit(true, true));
        assert!(!whole_pass_unit(false, true));
        assert!(!whole_pass_unit(true, false));
        assert!(!whole_pass_unit(false, false));
    }

    #[test]
    fn unit_ends_before_an_op_reading_a_page_changed_inside_it() {
        let reads = |t: u64| -> &'static [(u64, u64)] {
            match t {
                12 => &[(0x5000 + 0x10, 0x20)],
                13 => &[(0x9000, 0x10)],
                _ => &[],
            }
        };
        // Page 0x5000 changes for op 12: ops 10, 11 form the unit.
        assert_eq!(unit_len(&[10, 11, 12, 13], 64, &[(12, 0x5000)], reads), 2);
        // A change at the unit's first op is entered before the unit: no cut.
        assert_eq!(unit_len(&[12, 13], 64, &[(12, 0x5000)], reads), 2);
        // A change no op of the unit reads: no cut; the chunk still bounds the unit.
        assert_eq!(unit_len(&[10, 11, 12, 13], 3, &[(11, 0x7000)], reads), 3);
        // Op 13 reads a page changed for op 11.
        assert_eq!(unit_len(&[10, 11, 12, 13], 64, &[(11, 0x9000)], reads), 3);
    }

    const G: u64 = 64 << 10;

    #[test]
    fn reordered_records_finds_append_lists() {
        let w = |v: &[u32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        assert_eq!(reordered_records(&w(&[0x36, 0x64, 0x37, 0xd]), &w(&[0x64, 0x36, 0x37, 0xd])), Some((4, 4)));
        // Pairs of dwords swapped as a whole: 8-byte records (4-byte multiset equal too).
        assert_eq!(reordered_records(&w(&[1, 2, 3, 4]), &w(&[3, 4, 1, 2])), Some((4, 4)));
        assert_eq!(reordered_records(&w(&[1, 2]), &w(&[1, 2])), None);
        assert_eq!(reordered_records(&w(&[1, 2]), &w(&[1, 3])), None);
    }

    #[test]
    fn unwritten_diffs_counts_bytes_the_run_left_as_input() {
        // Byte 0 equal; byte 1 written by the run but wrong; bytes 2-3 never written (stale
        // input) where the reference has zeros.
        let input = [1u8, 2, 3, 4];
        let got = [9u8, 8, 3, 4];
        let want = [9u8, 7, 0, 0];
        assert_eq!(unwritten_diffs(&got, &want, &input), (3, 2));
        assert_eq!(unwritten_diffs(&want, &want, &input), (0, 0));
    }

    #[test]
    fn no_read_back_supplies_every_granule() {
        // A skipped pass or `--no-gpu`: nothing read back, every byte is supplied.
        let w = vec![7u8; (2 * G + 100) as usize];
        let canon = [(0x10_0000_0000 - 50, w.len() as u64)];
        let g = gold_granules(&canon, &w, None);
        assert!(g.iter().all(|x| !x.3));
        assert_eq!(g.iter().map(|x| x.1 - x.0).sum::<u64>(), w.len() as u64);
        assert_eq!((g[0].0, g[0].1), (0x10_0000_0000 - 50, 0x10_0000_0000), "granules stop at 64 KiB boundaries");
        assert!(g.windows(2).all(|p| p[0].1 == p[1].0));
    }

    #[test]
    fn equal_granules_only_drop_taint() {
        let w: Vec<u8> = (0..3 * G).map(|i| i as u8).collect();
        let mut got = w.clone();
        got[(G + 5) as usize] ^= 1;
        let g = gold_granules(&[(0x20_0000_0000, 3 * G)], &w, Some(&got));
        assert_eq!(g.iter().map(|x| x.3).collect::<Vec<_>>(), [true, false, true]);
        // A short read-back is not "same".
        let g = gold_granules(&[(0x20_0000_0000, 3 * G)], &w, Some(&got[..G as usize]));
        assert_eq!(g.iter().map(|x| x.3).collect::<Vec<_>>(), [true, false, false]);
    }

    #[test]
    fn canonical_pieces_keep_their_offsets() {
        // An aliased range: two canonical pieces, the second elsewhere.
        let w: Vec<u8> = (0..2 * G).map(|i| (i / 7) as u8).collect();
        let canon = [(0x30_0000_0000, G), (0x40_0000_8000, G)];
        let g = gold_granules(&canon, &w, Some(&w));
        assert!(g.iter().all(|x| x.3));
        assert_eq!(g.iter().map(|x| (x.0, x.2)).collect::<Vec<_>>(), [
            (0x30_0000_0000, 0),
            (0x40_0000_8000, G as usize),
            (0x40_0001_0000, (G + 0x8000) as usize)
        ]);
    }
}
