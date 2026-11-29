//! Harness: why a resolved stage differs from the oracle (`RunConfig::why`).
//!
//! The walk is repeated with the bytes its loads read replaced by what the capture holds for
//! them at the END of the capture (memory written after the paced point: CPU writes after the
//! release, GPU results the old renderer wrote back, descriptor edits). Loads that change the
//! walk's path are followed (a few rounds). A stage whose late-memory walk equals the oracle
//! was decided by the reference from memory later than the one resolve read; the region of the
//! changed bytes (GPU-written by an earlier op of the frame, texture/buffer descriptor pools,
//! command-chunk pool, other CPU memory) and the delay in capture calls say which. A stage that
//! late memory does not explain is classified by its loads: inside a range an earlier op of the
//! frame writes on the GPU (values the CPU never saw), after a device-address writer of the
//! frame (a store through the page table may have produced them), or unexplained.

use crate::dirty::GpuDirty;
use crate::heap::HeapRows;
use crate::oracle::SnapRecord;
use crate::resolve::{MapReader, ResolvedStage, StageRequest, resolve_stage};
use crate::run::HeapAnswer;
use crate::verify::compare;
use psvi_capture::Capture;
use psvi_guestmap::GuestMap;
use psvi_shader::{Plan, ProgramKey, WalkScratch};
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

const PAGE: u64 = 4096;

/// Per (stage kind, cause): stages, of them module-id mismatches, examples.
#[derive(Clone, Debug, Default)]
pub struct Why {
    pub by_cause: BTreeMap<(String, String), (usize, usize, Vec<String>)>,
    /// Delay (capture calls after the paced point) of the first record that changed a byte the
    /// late walk needed, per cause: (sum, max, n).
    pub delay: BTreeMap<String, (u64, u64, u64)>,
}

impl Why {
    pub fn note(&mut self, kind: &str, cause: &str, module: bool, example: String, max: usize) {
        let e = self
            .by_cause
            .entry((kind.to_string(), cause.to_string()))
            .or_default();
        e.0 += 1;
        e.1 += usize::from(module);
        if e.2.len() < max {
            e.2.push(example);
        }
    }
}

/// Context of one stage under analysis.
pub struct StageCase<'a> {
    pub plan: &'a Arc<Plan>,
    pub key: &'a ProgramKey,
    pub user_data: &'a [u32],
    pub shader_base: u64,
    pub workgroup_counts: Option<[u32; 3]>,
    pub indirect_args: u64,
    pub heap: &'a [HeapAnswer],
    pub ours: &'a ResolvedStage,
    pub snap: &'a SnapRecord,
    pub oracle_module: u64,
}

/// Memory facts of the run at the op.
pub struct MemCtx<'a> {
    pub cap: &'a Capture,
    /// Ordinal the map is at (paced).
    pub at: u32,
    pub dirty: &'a GpuDirty,
    /// An earlier op of the frame stores through device addresses.
    pub pt_writer: bool,
    /// Region classifier: (texture pool, buffer pool, chunk pool contains).
    pub texture_pool: (u64, u64),
    pub buffer_pool: (u64, u64),
    pub chunk_pool: Option<crate::census::PoolBounds>,
    /// Page -> call ordinals of memory records that wrote it (sorted).
    pub written: &'a HashMap<u64, Vec<u32>>,
}

impl MemCtx<'_> {
    fn region(&self, a: u64) -> &'static str {
        if self.dirty.overlaps(a, 4) {
            "gpu-written-by-earlier-op"
        } else if a >= self.texture_pool.0 && a < self.texture_pool.1 {
            "texture-descriptor-pool"
        } else if a >= self.buffer_pool.0 && a < self.buffer_pool.1 {
            "buffer-view-pool"
        } else if self.chunk_pool.is_some_and(|p| p.contains(a)) {
            "command-chunk-pool"
        } else {
            "other-cpu-memory"
        }
    }

    /// First memory record after the paced point that wrote the page of `a`.
    fn first_write_after(&self, a: u64) -> Option<u32> {
        self.written
            .get(&(a & !(PAGE - 1)))
            .and_then(|v| v.iter().copied().find(|&o| o > self.at))
    }
}

/// Page cache of the capture's memory as of one call ordinal.
pub struct LatePages {
    pub at: u32,
    pages: HashMap<u64, Option<Box<[u8; 4096]>>>,
}

impl LatePages {
    pub fn new(at: u32) -> Self {
        Self {
            at,
            pages: HashMap::new(),
        }
    }

    /// Moves to another ordinal (drops the cache when it changes).
    pub fn set(&mut self, at: u32) {
        if at != self.at {
            self.at = at;
            self.pages.clear();
        }
    }

    fn dword(&mut self, cap: &Capture, a: u64) -> Option<[u8; 4]> {
        let p = a & !(PAGE - 1);
        let at = self.at;
        let e = self.pages.entry(p).or_insert_with(|| {
            let mut b = Box::new([0u8; 4096]);
            cap.memory_at(at).read(p, &mut b[..]).ok().map(|_| b)
        });
        let o = (a - p) as usize;
        e.as_ref()
            .filter(|_| o + 4 <= 4096)
            .map(|b| [b[o], b[o + 1], b[o + 2], b[o + 3]])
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
        let i = self.next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let (n, k) = self.answers.get(i)?;
        Some(psvi_shader::ImageHeapView {
            slots: crate::heap::FAKE_SLOTS,
            slot_count: *n,
            kinds: k,
        })
    }
}

fn walk_rec(
    s: &mut WalkScratch,
    map: &GuestMap<'_>,
    c: &StageCase<'_>,
    rec: Option<&mut Vec<u64>>,
) -> Option<ResolvedStage> {
    let reader = MapReader(map);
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
    let load = |a| map.guard_load(a);
    psvi_shader::WalkerGuard::scoped(map.guard_counts(), &load, || {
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
            rec,
            true,
        )
    })
    .ok()?
    .ok()
}

/// Ignores the module id (the late walk has none) when comparing with the oracle.
fn same_as_oracle(r: &ResolvedStage, c: &StageCase<'_>) -> bool {
    compare(r, c.snap, c.oracle_module)
        .iter()
        .all(|d| d.class == "module_id" || d.class == "module_not_compiled")
}

/// Walk with the bytes of every load (followed through path changes) as of `late`; restores
/// the map. Returns (walk equals the oracle, overlaid bytes per region, delay in calls).
fn try_late(
    s: &mut WalkScratch,
    map: &GuestMap<'_>,
    late: &mut LatePages,
    m: &MemCtx<'_>,
    c: &StageCase<'_>,
) -> (
    bool,
    BTreeMap<&'static str, usize>,
    Option<u64>,
    usize,
    String,
) {
    let mut saved: Vec<(u64, [u8; 4])> = Vec::new();
    let mut seen: std::collections::HashSet<u64> = Default::default();
    let mut cur: Option<ResolvedStage> = None;
    let mut loads = c.ours.load_addrs.clone();
    for _ in 0..6 {
        let mut changed = false;
        for &a in &loads {
            let a = a & !3;
            if !seen.insert(a) {
                continue;
            }
            let mut x = [0u8; 4];
            if !map.read(a, &mut x) {
                continue;
            }
            let Some(y) = late.dword(m.cap, a) else {
                continue;
            };
            if x != y {
                saved.push((a, x));
                map.write(a, &y);
                changed = true;
            }
        }
        if !changed {
            break;
        }
        let mut rec = Vec::new();
        match walk_rec(s, map, c, Some(&mut rec)) {
            Some(r) => cur = Some(r),
            None => break,
        }
        loads = rec;
    }
    let matches = cur.as_ref().is_some_and(|r| same_as_oracle(r, c));
    let mut regions: BTreeMap<&'static str, usize> = BTreeMap::new();
    let mut delay: Option<u64> = None;
    for &(a, _) in &saved {
        *regions.entry(m.region(a)).or_default() += 1;
        if let Some(o) = m.first_write_after(a) {
            let d = u64::from(o - m.at);
            delay = Some(delay.map_or(d, |x: u64| x.min(d)));
        }
    }
    let sample: Vec<String> = saved
        .iter()
        .take(3)
        .map(|&(a, x)| {
            let y = late.dword(m.cap, a).unwrap_or_default();
            format!(
                "{a:#x}: {:08x}->{:08x} (writes after: {:?})",
                u32::from_le_bytes(x),
                u32::from_le_bytes(y),
                m.written.get(&(a & !(PAGE - 1))).map(|v| v
                    .iter()
                    .filter(|&&o| o > m.at)
                    .take(4)
                    .collect::<Vec<_>>())
            )
        })
        .collect();
    for &(a, x) in saved.iter().rev() {
        map.write(a, &x);
    }
    (matches, regions, delay, saved.len(), sample.join("; "))
}

/// Classifies one mismatching stage: `lates` are tried in order (e.g. the end of the op's
/// frame, then the end of the capture). Returns (cause, detail, delay in calls).
pub fn classify(
    s: &mut WalkScratch,
    map: &GuestMap<'_>,
    lates: &mut [&mut LatePages],
    m: &MemCtx<'_>,
    c: &StageCase<'_>,
) -> (String, String, Option<u64>) {
    // Sanity: the standalone walk must reproduce the stage's own result.
    let Some(base) = walk_rec(s, map, c, None) else {
        return ("rewalk-failed".into(), String::new(), None);
    };
    if base.core != c.ours.core || base.specialization_oracle != c.ours.specialization_oracle {
        return (
            "rewalk-differs (heap rows / order-dependent input)".into(),
            String::new(),
            None,
        );
    }
    let mut any_late = 0usize;
    let mut last_regions = BTreeMap::new();
    for (li, late) in lates.iter_mut().enumerate() {
        let (ok, regions, delay, n, sample) = try_late(s, map, late, m, c);
        any_late += n;
        if ok && n > 0 {
            let main_region = regions
                .iter()
                .max_by_key(|(_, n)| **n)
                .map(|(r, _)| *r)
                .unwrap_or("none");
            let when = if li == 0 { "frame-end" } else { "capture-end" };
            let detail = format!(
                "{when} (call {}, paced {}) bytes {regions:?}, first rewrite +{delay:?} calls: {sample}",
                late.at, m.at
            );
            return (format!("late-memory: {main_region}"), detail, delay);
        }
        last_regions = regions;
    }
    let dirty_loads = c
        .ours
        .load_addrs
        .iter()
        .filter(|&&a| m.dirty.overlaps(a & !3, 4))
        .count();
    let cause = if dirty_loads > 0 {
        "gpu-written-in-frame (value never in CPU memory)"
    } else if m.pt_writer {
        "after a device-address writer of the frame"
    } else if any_late > 0 {
        "late memory changes the walk but not to the oracle"
    } else {
        "unexplained"
    };
    (
        cause.into(),
        format!("{dirty_loads} loads GPU-written, late bytes {last_regions:?}"),
        None,
    )
}

/// What a late-memory re-walk changed for one stage ([`late_check`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LateCheck {
    /// The walk's result (descriptors, flattened SRT, specialization) differs.
    pub differs: bool,
    /// Overlaid dwords (bytes that differ between the op's memory and the late point).
    pub changed: usize,
    /// Of them, on pages a CPU memory record wrote after the op's memory point and before
    /// `cpu_until` (late CPU writes, not GPU results).
    pub cpu_late: usize,
    /// Of them, inside a later command-processor write with data in the stream (ring reuse:
    /// known at release, not GPU results) and not counted in `cpu_late`.
    pub cp_late: usize,
}

/// Walks the stage again with every load's bytes (followed through path changes) as of
/// `late` and compares the result with `ours`; restores the map. `written`: page -> memory
/// record ordinals (to tell late CPU writes from GPU write-back, which follows `cpu_until`).
#[allow(clippy::too_many_arguments)]
pub fn late_check(
    s: &mut WalkScratch,
    map: &GuestMap<'_>,
    late: &mut LatePages,
    cap: &Capture,
    at: u32,
    cpu_until: u32,
    written: &HashMap<u64, Vec<u32>>,
    cp_later: &dyn Fn(u64) -> bool,
    c: &StageCase<'_>,
) -> LateCheck {
    let mut saved: Vec<(u64, [u8; 4])> = Vec::new();
    let mut seen: std::collections::HashSet<u64> = Default::default();
    let mut cur: Option<ResolvedStage> = None;
    let mut loads = c.ours.load_addrs.clone();
    for _ in 0..6 {
        let mut changed = false;
        for &a in &loads {
            let a = a & !3;
            if !seen.insert(a) {
                continue;
            }
            let mut x = [0u8; 4];
            if !map.read(a, &mut x) {
                continue;
            }
            let Some(y) = late.dword(cap, a) else {
                continue;
            };
            if x != y {
                saved.push((a, x));
                map.write(a, &y);
                changed = true;
            }
        }
        if !changed {
            break;
        }
        let mut rec = Vec::new();
        match walk_rec(s, map, c, Some(&mut rec)) {
            Some(r) => cur = Some(r),
            None => break,
        }
        loads = rec;
    }
    let differs = cur.as_ref().is_some_and(|r| {
        r.core != c.ours.core || r.specialization_oracle != c.ours.specialization_oracle
    });
    let is_cpu = |a: u64| {
        written
            .get(&(a & !(PAGE - 1)))
            .is_some_and(|v| v.iter().any(|&o| o > at && o <= cpu_until))
    };
    let cpu_late = saved.iter().filter(|(a, _)| is_cpu(*a)).count();
    let cp_late = saved
        .iter()
        .filter(|(a, _)| !is_cpu(*a) && cp_later(*a))
        .count();
    for &(a, x) in saved.iter().rev() {
        map.write(a, &x);
    }
    LateCheck {
        differs,
        changed: saved.len(),
        cpu_late,
        cp_late,
    }
}
