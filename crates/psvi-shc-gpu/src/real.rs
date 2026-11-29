//! Real op inputs for the differential run: the ACTUAL inputs of one reference dispatch, built
//! the way the first-pictures harness binds them (`psvi_firstpix::drive` = scan + resolve,
//! `psvi_firstpix::bind::stage_descs` = the reference renderer's descriptor materialisation):
//! guest buffers from the capture's memory as of that op (versioned pages), the flattened SRT
//! and shader data resolve produced, push data, real group counts (clamped). Everything lands in
//! one upload arena; the device side binds the arena ranges at the reference's bindings.
//!
//! CPU only. Modules with images, samplers, device addresses (page table) or the image heap are
//! skipped with a reason (this step binds buffers only).

use std::collections::{BTreeMap, HashSet};

use psvi_firstpix::bind::{self, Arena, BoundBuffer, GuestRead};
use psvi_firstpix::drive::{Driven, MemVersions};
use psvi_firstpix::modules::Modules;
use psvi_ir::{DispatchKind, Op};
use psvi_record::input::DescKind as RecDesc;
use psvi_resolve::output::OpClass;
use psvi_resolve::programs::Programs;

use crate::{Error, Result};

/// The CS slot of an oracle op record.
pub const CS_SLOT: usize = 0;
/// Largest arena (guest buffers + SRT + shader data) a case may need.
pub const MAX_ARENA: u64 = 384 << 20;
/// Group-count clamp: at most this many groups per dispatch (z, then y, then x reduced).
pub const MAX_TOTAL_GROUPS: u64 = 1 << 16;

/// One (module, op) case.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Case {
    pub ordinal: u64,
    pub module: u64,
    pub frame: u32,
}

/// Per-module selection result.
#[derive(Default, Debug)]
pub struct Selection {
    pub cases: Vec<Case>,
    /// module -> reason it has no case (images, not executed, not used).
    pub skipped: BTreeMap<u64, String>,
    /// module -> executed dispatch ops in the capture
    pub uses: BTreeMap<u64, usize>,
}

/// Picks up to `per_module` executed dispatch ops of every module in `want`, spread evenly over
/// the module's uses (first, last, evenly between). Image/sampler modules are skipped (counted).
#[must_use]
pub fn select(oracle: &psvi_oracle::OracleDump, want: &HashSet<u64>, per_module: usize) -> Selection {
    let mut by: BTreeMap<u64, Vec<(u64, u32)>> = BTreeMap::new();
    let mut seen: BTreeMap<u64, (usize, usize)> = BTreeMap::new();
    let mut imgs: HashSet<u64> = HashSet::new();
    for op in &oracle.ops {
        if op.kind != 2 {
            continue;
        }
        let s = &op.slots[CS_SLOT];
        if !s.present() || !want.contains(&s.module_id) {
            continue;
        }
        let e = seen.entry(s.module_id).or_default();
        e.0 += 1;
        if op.status != psvi_oracle::status::EXECUTED {
            continue;
        }
        e.1 += 1;
        if s.n_images != 0 || s.n_samplers != 0 {
            imgs.insert(s.module_id);
            continue;
        }
        by.entry(s.module_id).or_default().push((op.ordinal, op.frame));
    }
    let mut out = Selection::default();
    for &m in want {
        match seen.get(&m) {
            None => {
                out.skipped.insert(m, "not used by this capture".into());
            }
            Some(&(_, 0)) => {
                out.skipped.insert(m, "no executed dispatch".into());
            }
            Some(&(_, n)) => {
                out.uses.insert(m, n);
                if imgs.contains(&m) && !by.contains_key(&m) {
                    out.skipped.insert(m, "images/samplers".into());
                }
            }
        }
    }
    for (m, ops) in by {
        let n = ops.len();
        let k = per_module.min(n).max(1);
        let mut picked = Vec::new();
        for i in 0..k {
            let ix = if k == 1 { 0 } else { i * (n - 1) / (k - 1) };
            if !picked.contains(&ix) {
                picked.push(ix);
            }
        }
        for ix in picked {
            out.cases.push(Case { ordinal: ops[ix].0, module: m, frame: ops[ix].1 });
        }
    }
    out.cases.sort();
    out
}

/// Guest memory as of op `ord`: per page the last version whose first reader is at or before
/// `ord` (the first version = before the first change), else the drive's map.
pub struct AsOf<'a, 'c> {
    pub map: &'a psvi_guestmap::GuestMap<'c>,
    pub versions: &'a MemVersions,
    pub ord: u64,
}

impl GuestRead for AsOf<'_, '_> {
    fn read(&self, addr: u64, out: &mut [u8]) -> bool {
        let mut done = 0usize;
        while done < out.len() {
            let a = addr + done as u64;
            let page = a & !4095;
            let o = (a - page) as usize;
            let n = (4096 - o).min(out.len() - done);
            let v = self
                .versions
                .get(&page)
                .and_then(|l| l.iter().rev().find(|(first, _)| *first <= self.ord).or_else(|| l.first()));
            match v {
                Some((_, b)) => out[done..done + n].copy_from_slice(&b[o..o + n]),
                None => {
                    if !self.map.read(a, &mut out[done..done + n]) {
                        return false;
                    }
                }
            }
            done += n;
        }
        true
    }
}

/// One descriptor of the case: (binding, element, arena offset, range).
pub type ArenaDesc = (u32, u32, u64, u64);

/// The inputs of one case.
pub struct Prepared {
    pub case: Case,
    pub arena: Vec<u8>,
    pub descs: Vec<ArenaDesc>,
    /// (push dword offset, words)
    pub push: Option<(u32, Vec<u32>)>,
    /// Group counts as dispatched (after the clamp) and as the op had them.
    pub groups: [u32; 3],
    pub groups_real: [u32; 3],
    pub buffers: Vec<BoundBuffer>,
    pub notes: Vec<String>,
}

/// Why a case is not run.
pub type Skip = String;

/// Builds the inputs of `case` from a drive that covers its ordinal.
pub fn prepare(
    driven: &Driven<'_>,
    programs: &Programs,
    modules: &mut Modules,
    case: Case,
) -> std::result::Result<Prepared, Skip> {
    let po = driven
        .ops
        .iter()
        .find(|p| p.ordinal == case.ordinal)
        .ok_or_else(|| "op not in the drive".to_string())?;
    let r = po.resolved.as_ref().ok_or_else(|| "zero-work (resolve skipped it)".to_string())?;
    if let Some(e) = &po.derive_error {
        return Err(format!("derive: {e}"));
    }
    if !po.stage_errors.is_empty() || !r.unresolved.is_empty() {
        return Err(format!("unresolved {:?} {:?}", po.stage_errors, r.unresolved).chars().take(200).collect());
    }
    if !matches!(r.class, OpClass::Dispatch { .. }) {
        return Err("not a dispatch".into());
    }
    let sb = r.stages.first().ok_or_else(|| "no stage".to_string())?;
    let mid = sb.module_id.ok_or_else(|| "no stored module".to_string())?;
    if mid != case.module {
        return Err(format!("resolve module {mid:016x} != reference {:016x}", case.module));
    }
    if !po.heap_requests.is_empty() {
        return Err("image heap".into());
    }
    let m = modules.get(programs.store(), mid).map_err(|e| format!("facts: {e}"))?.clone();
    if m.info.info_flags & (1 << 7) != 0 {
        return Err("image heap".into());
    }
    if !m.images.is_empty() || !m.samplers.is_empty() {
        return Err("images/samplers".into());
    }
    let d = match &po.op {
        Op::Dispatch(d) => d,
        _ => return Err("not a dispatch op".into()),
    };
    let mem = AsOf { map: &driven.map, versions: &driven.versions, ord: case.ordinal };
    let mut notes = Vec::new();
    let thread_dims = match d.kind {
        DispatchKind::Direct { x, y, z } if d.initiator & (1 << 5) != 0 => Some([x, y, z]),
        _ => None,
    };
    let groups_real = match d.kind {
        DispatchKind::Direct { x, y, z } => sb.workgroup_counts.unwrap_or([x, y, z]),
        DispatchKind::Indirect { base, offset } => {
            notes.push("indirect: arguments from CPU memory as of the op".into());
            read3(&mem, base.wrapping_add(u64::from(offset)))?
        }
        DispatchKind::IndirectAddress { address } => {
            notes.push("indirect: arguments from CPU memory as of the op".into());
            read3(&mem, address)?
        }
    };
    if d.initiator & (1 << 5) != 0 && !matches!(d.kind, DispatchKind::Direct { .. }) {
        return Err("indirect thread-dimension dispatch".into());
    }
    if groups_real.contains(&0) {
        return Err(format!("zero groups {groups_real:?}"));
    }
    // Indirect arguments read from CPU memory may be stale (GPU-written in the frame): an
    // implausible record (a 2026-11-29 14:44 ring timeout: z = 0xffffffff, clamped to 43776
    // groups, the reference ran 2.9 s) is refused, not clamped.
    if !matches!(d.kind, DispatchKind::Direct { .. })
        && (groups_real.iter().any(|&g| g > 65535) || groups_real.iter().map(|&g| u64::from(g)).product::<u64>() > MAX_TOTAL_GROUPS)
    {
        return Err(format!("indirect arguments implausible {groups_real:?} (stale CPU memory)"));
    }
    let groups = clamp_groups(groups_real);
    let mut arena = Arena::new(256);
    let sd = bind::stage_descs(sb, &m, &mut arena, &mem, thread_dims).map_err(|e| format!("descs: {e}"))?;
    if sd.page_table {
        return Err("device addresses (page table)".into());
    }
    if !sd.images.is_empty() || !sd.samplers.is_empty() {
        return Err("images/samplers".into());
    }
    notes.extend(sd.notes.iter().cloned());
    let mut descs = Vec::new();
    for x in &sd.descs {
        match x.kind {
            RecDesc::Buffer { res, offset, range } if res == bind::ARENA => {
                descs.push((u32::from(x.binding), u32::from(x.element), offset, range));
            }
            ref k => return Err(format!("descriptor kind {k:?}")),
        }
    }
    if arena.bytes.len() as u64 > MAX_ARENA {
        return Err(format!("arena {} MiB > {} MiB", arena.bytes.len() >> 20, MAX_ARENA >> 20));
    }
    // A zero tail for elements the reference declares but the op leaves unbound.
    let tail = (arena.bytes.len() as u64).next_multiple_of(256);
    arena.bytes.resize(tail as usize + 4096, 0);
    descs.push((u32::MAX, 0, tail, 4096));
    Ok(Prepared {
        case,
        arena: arena.bytes,
        descs,
        push: sd.push,
        groups,
        groups_real,
        buffers: sd.buffers,
        notes,
    })
}

fn read3(mem: &dyn GuestRead, a: u64) -> std::result::Result<[u32; 3], Skip> {
    let mut b = [0u8; 12];
    if !mem.read(a, &mut b) {
        return Err(format!("indirect arguments at {a:#x} unreadable"));
    }
    Ok([0, 4, 8].map(|o| u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])))
}

/// Groups reduced (z, then y, then x) until the total is at most [`MAX_TOTAL_GROUPS`].
#[must_use]
pub fn clamp_groups(g: [u32; 3]) -> [u32; 3] {
    let mut g = g.map(|v| v.max(1));
    for k in [2, 1, 0] {
        let total: u64 = g.iter().map(|&v| u64::from(v)).product();
        if total <= MAX_TOTAL_GROUPS {
            break;
        }
        let rest = total / u64::from(g[k]);
        g[k] = (MAX_TOTAL_GROUPS / rest).max(1) as u32;
    }
    g
}

/// Scan + resolve over `ops` (ascending ordinals of one frame). `late`: GPU-dependent walks
/// again over later capture memory (the harness's late memory: the memory point whose modules
/// equal the reference's), used when the release-time walk selects another module variant.
pub fn drive_range<'c>(
    cap: &'c psvi_capture::Capture,
    oracle: &psvi_oracle::OracleDump,
    programs: &Programs,
    ops: std::ops::Range<u64>,
    late: bool,
) -> Result<Driven<'c>> {
    psvi_firstpix::drive::drive(cap, &oracle.ops, ops, programs, false, None, late, None)
        .map_err(|e| Error::Input(format!("drive: {e}")))
}

/// Which descriptor (and guest address) holds arena byte `off`.
#[must_use]
pub fn locate(p: &Prepared, off: u64) -> String {
    let mut s = String::new();
    for &(b, e, o, r) in &p.descs {
        if off >= o && off < o + r && b != u32::MAX {
            use std::fmt::Write as _;
            let _ = write!(s, "binding {b}[{e}]+{:#x} ", off - o);
        }
    }
    for bb in &p.buffers {
        if off >= bb.arena_offset && off < bb.arena_offset + bb.bytes {
            use std::fmt::Write as _;
            let _ = write!(s, "guest {:#x} (written {})", bb.guest + (off - bb.arena_offset), bb.written);
            break;
        }
    }
    if s.is_empty() { "outside every binding".into() } else { s.trim_end().into() }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clamp() {
        assert_eq!(clamp_groups([10, 10, 1]), [10, 10, 1]);
        let g = clamp_groups([4096, 4096, 4]);
        assert!(g.iter().map(|&v| u64::from(v)).product::<u64>() <= MAX_TOTAL_GROUPS);
        assert_eq!(g[0], 4096);
        assert_eq!(clamp_groups([0, 1, 1]), [1, 1, 1]);
    }
}
