//! The rules of the deferred resolve of the live entry (`crate::live`,
//! `PSVI_RENDER_GPU_DEPENDENT=defer`), kept here as tested functions.
//!
//! Resolve walks a whole segment before its ops are lowered, so its GPU-written set
//! (`ResolveStage::dirty`) is not the set of any one point of the stream: after the segment's
//! run it holds the writes of EVERY op of the segment, of the ops after the one being lowered
//! too, and the writes of every walk it ever made, also of walks made on stale bytes that never
//! reached the lowering. Judging an op against that set refuses ops for writes that do not
//! exist (run-06: op 1713 was refused "not in the arena" for `0xd3000002ec+0x20`, a range only
//! the stale first walks of its neighbours "wrote": their descriptor table at `0x10a4646000`
//! held counters, not V#s, before its producer ran).
//!
//! So the live entry keeps its own set, in stream order ([`judge`]'s `now`): the set from
//! before the segment's resolve, plus the writes of each op once it was lowered (from the walk
//! the lowering used, rendered or refused), plus command-processor writes when their op is
//! reached, minus what was brought back into guest memory. A walk is judged at its op's own
//! turn:
//! - it is *stale* when guest bytes it loaded changed since it was made (a bring-back wrote
//!   them: [`Changed`]);
//! - a load is *pending* when it lies in the set: the bytes the op must see are on the GPU;
//! - a walk that is neither is what the CPU would have seen at this point of the stream: guest
//!   memory is the truth for every byte no GPU op wrote (rule a), whatever resolve's flag says.
//!
//! Pending pieces are brought back when their producers rendered ([`classify`]): from the
//! arena where rendered ops of this frame wrote them, or where nothing of this frame wrote
//! them and no refused op's taint (carried over frames) covers them (rule b: the last writers
//! rendered in an earlier frame); never where an op that did not render writes them (rule c).
//! Then the op is resolved again and judged again.

use psvi_ir::alias::AliasMap;
use psvi_ir::resolved::GuestRange;
use psvi_resolve::dirty::GpuDirty;

/// Write ranges `[start, end)` (canonical guest addresses, as `ResolveStage::dirty` keys them)
/// of the draws/dispatches of one segment in their first walk, by scan op index, ascending.
/// A hint only (which later ops are worth resolving again in a batch): the walks the lowering
/// uses are judged by [`judge`].
#[derive(Debug, Default)]
pub struct SegWriters {
    ops: Vec<(u32, Vec<(u64, u64)>)>,
}

/// The write range of an op that writes through the page table (anywhere).
pub const ALL: (u64, u64) = (0, u64::MAX);

fn overlap(a: u64, b: u64, x: u64, y: u64) -> Option<(u64, u64)> {
    let (lo, hi) = (a.max(x), b.min(y));
    (lo < hi).then_some((lo, hi))
}

fn hits(list: &[(u64, u64)], lo: u64, hi: u64) -> bool {
    list.iter().any(|&(a, b)| a < hi && lo < b)
}

/// Sorted, coalesced (overlapping or touching ranges become one).
pub fn merged(mut v: Vec<(u64, u64)>) -> Vec<(u64, u64)> {
    v.retain(|&(a, b)| a < b);
    v.sort_unstable();
    let mut out: Vec<(u64, u64)> = Vec::with_capacity(v.len());
    for (a, b) in v {
        match out.last_mut() {
            Some(l) if a <= l.1 => l.1 = l.1.max(b),
            _ => out.push((a, b)),
        }
    }
    out
}

impl SegWriters {
    pub fn clear(&mut self) {
        self.ops.clear();
    }

    pub fn is_empty(&self) -> bool {
        self.ops.is_empty()
    }

    /// The writes of scan op `op` (ops in ascending order); `all`: it writes through the page
    /// table.
    pub fn push(&mut self, op: u32, mut ranges: Vec<(u64, u64)>, all: bool) {
        debug_assert!(self.ops.last().is_none_or(|l| l.0 < op), "ops in ascending order");
        if all {
            ranges = vec![ALL];
        }
        ranges.retain(|&(a, b)| a < b);
        if !ranges.is_empty() {
            self.ops.push((op, ranges));
        }
    }

    /// Some op in `from..to` writes a byte of `[a, b)`.
    pub fn written_in(&self, from: u32, to: u32, a: u64, b: u64) -> bool {
        self.ops
            .iter()
            .filter(|(o, _)| (from..to).contains(o))
            .any(|(_, r)| r.iter().any(|&(x, y)| overlap(a, b, x, y).is_some()))
    }
}

/// Guest byte runs `[start, end)` (canonical addresses) whose bytes changed in guest memory
/// while a segment is lowered (bring-backs from the GPU, command-processor data applied at its
/// point of the stream), in the order they happened. A walk remembers [`Changed::mark`] when it
/// is made; it is stale once a later run covers a byte it loaded.
#[derive(Debug, Default)]
pub struct Changed {
    runs: Vec<(u64, u64)>,
}

impl Changed {
    pub fn clear(&mut self) {
        self.runs.clear();
    }

    pub fn is_empty(&self) -> bool {
        self.runs.is_empty()
    }

    /// The position a walk made now starts from.
    pub fn mark(&self) -> usize {
        self.runs.len()
    }

    pub fn push(&mut self, a: u64, b: u64) {
        if a < b {
            self.runs.push((a, b));
        }
    }

    /// A run recorded at or after `mark` covers a byte of `[a, b)`.
    pub fn hits_since(&self, mark: usize, a: u64, b: u64) -> bool {
        self.runs.get(mark..).is_some_and(|r| hits(r, a, b))
    }
}

/// One walk of an op as the deferred resolve needs it.
#[derive(Clone, Debug, Default)]
pub struct Walk {
    /// Every load of the walk (guest ranges; `OpResult::loads`).
    pub loads: Vec<GuestRange>,
    /// The loads resolve flagged against its own set (`OpResult::gpu_loads`): the pieces worth
    /// bringing back ahead of the op's turn (a hint; the turn uses `loads`).
    pub hint: Vec<GuestRange>,
    /// The canonical ranges `[start, end)` the walk's op writes (`OpResult::writes`).
    pub writes: Vec<(u64, u64)>,
    /// [`Changed::mark`] when the walk was made.
    pub made: usize,
}

/// What [`judge`] found for a walk at its op's turn.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Judged {
    /// The canonical pieces `[start, end)` of its loads that are GPU-written now (sorted,
    /// coalesced): to bring back before the op is resolved again.
    pub pending: Vec<(u64, u64)>,
    /// Guest bytes it loaded changed since it was made: resolve the op again.
    pub stale: bool,
}

impl Judged {
    /// The walk saw what the CPU sees at this point of the stream.
    pub fn valid(&self) -> bool {
        self.pending.is_empty() && !self.stale
    }
}

/// Judges a walk (`loads`, made at `made`) against the GPU-written set of this point of the
/// stream (`now`) and the guest bytes changed so far (`changed`). Loads in aliased memory are
/// judged through their canonical ranges (the set and `changed` hold canonical addresses).
pub fn judge(loads: &[GuestRange], made: usize, now: &GpuDirty, changed: &Changed) -> Judged {
    let aliases = now.aliases().map(|m| &**m);
    let check_changed = changed.mark() > made;
    let mut pending = Vec::new();
    let mut stale = false;
    let mut canon = Vec::new();
    for r in loads.iter().filter(|r| r.bytes != 0) {
        let mut one = |a: u64, n: u64| {
            if !now.is_empty() {
                now.intersect_canonical(a, n, &mut pending);
            }
            if check_changed && !stale {
                stale = changed.hits_since(made, a, a.saturating_add(n));
            }
        };
        match aliases {
            Some(m) if m.may_alias(r.address, r.bytes) => {
                canon.clear();
                m.canonical(r.address, r.bytes, &mut canon);
                for &(a, n) in &canon {
                    one(a, n);
                }
            }
            _ => one(r.address, r.bytes),
        }
    }
    Judged { pending: merged(pending), stale }
}

/// Where the bytes of a pending piece come from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    /// Rendered ops of this frame wrote it: the arena.
    Rendered,
    /// Rendered ops of this frame wrote it and command-processor writes of the frame lie over
    /// it: the arena, then those writes after the last shader write, replayed on the CPU.
    RenderedCp,
    /// Only command-processor writes of this frame: replayed on the CPU.
    Cp,
    /// Nothing of this frame wrote it and no refused write covers it: its last writers
    /// rendered in an earlier frame, the (persistent) arena holds their bytes.
    Earlier,
}

/// The writes of the frame so far, by who made them (canonical `[start, end)` ranges).
#[derive(Clone, Copy, Debug, Default)]
pub struct FrameWrites<'a> {
    /// An op that writes through the page table (anywhere) did not render.
    pub unrendered_all: bool,
    /// Shader writes of ops that did not render.
    pub unrendered: &'a [(u64, u64)],
    /// Command-processor writes (they land in guest memory at completion).
    pub cp: &'a [(u64, u64)],
    /// Shader writes of rendered ops.
    pub rendered: &'a [(u64, u64)],
}

pub const PAGE_TABLE_WRITER: &str = "a page-table writer did not render";
pub const NOT_RENDERED: &str = "a producer did not render";
pub const EARLIER_NOT_CARRIED: &str = "written in an earlier frame (refused writes are not carried)";
pub const EARLIER_TAINTED: &str = "a producer of an earlier frame did not render";

/// Splits the pending piece `[a, b)` into runs by where their bytes come from, appended to
/// `out` (ascending, neighbours of one source merged), or says why the piece cannot be brought
/// back. `carried`: refused writes outlive their frame and the arena persists (else an earlier
/// frame's refusal would not be seen, and its bytes would not be there); `tainted(x, y)`: a
/// refused op's taint (carried taint included) covers a byte of `[x, y)`.
pub fn classify(
    a: u64,
    b: u64,
    f: &FrameWrites<'_>,
    carried: bool,
    tainted: impl Fn(u64, u64) -> bool,
    out: &mut Vec<(u64, u64, Source)>,
) -> Result<(), &'static str> {
    if a >= b {
        return Ok(());
    }
    if f.unrendered_all {
        return Err(PAGE_TABLE_WRITER);
    }
    if hits(f.unrendered, a, b) {
        return Err(NOT_RENDERED);
    }
    // Cut at every edge of a rendered or command-processor write inside the piece: each run
    // between two cuts is wholly inside or outside each of the two unions.
    let mut cuts = vec![a, b];
    for &(x, y) in f.rendered.iter().chain(f.cp) {
        if x < b && a < y {
            cuts.push(x.clamp(a, b));
            cuts.push(y.clamp(a, b));
        }
    }
    cuts.sort_unstable();
    cuts.dedup();
    let first = out.len();
    for w in cuts.windows(2) {
        let (x, y) = (w[0], w[1]);
        let src = match (hits(f.rendered, x, y), hits(f.cp, x, y)) {
            // The arena's bytes are the GPU's only where no refused write covers them (the
            // lowering's own taint; a rendered writer heals carried taint over its ranges).
            (true, _) if tainted(x, y) => {
                out.truncate(first);
                return Err(NOT_RENDERED);
            }
            (true, false) => Source::Rendered,
            (true, true) => Source::RenderedCp,
            (false, true) => Source::Cp,
            (false, false) => {
                if !carried {
                    out.truncate(first);
                    return Err(EARLIER_NOT_CARRIED);
                }
                if tainted(x, y) {
                    out.truncate(first);
                    return Err(EARLIER_TAINTED);
                }
                Source::Earlier
            }
        };
        let n = out.len();
        match out.last_mut() {
            Some(l) if n > first && l.1 == x && l.2 == src => l.1 = y,
            _ => out.push((x, y, src)),
        }
    }
    Ok(())
}

/// An earlier frame's piece `[a, b)` (source `src`) that no arena extent holds a byte of
/// (`some`: part of it is in extents) is taken from guest memory instead of refusing its
/// reader, unless a rendered op of the previous frame wrote some of it (`prev_rendered`,
/// sorted and merged). Its last GPU writers rendered two or more frames ago and the extent
/// that held their bytes was dropped (a transient extent at a frame end, an emptied extent
/// region), or its writers did not render and their carried taint expired: either way the
/// bytes are lost on the GPU, and guest memory is the truth for them, as for the bytes of an
/// expired taint (`PSVI_RENDER_TAINT_CARRY_FRAMES`). A piece the previous frame rendered stays
/// refused (its bytes were the GPU's a frame ago; guest memory is a frame staler).
pub fn lost_earlier(src: Source, some: bool, prev_rendered: &[(u64, u64)], a: u64, b: u64) -> bool {
    if src != Source::Earlier || some || a >= b {
        return false;
    }
    // Sorted and disjoint: only the last range starting before `b` can reach above `a`.
    let i = prev_rendered.partition_point(|r| r.0 < b);
    !(i > 0 && prev_rendered[i - 1].1 > a)
}

/// Write ranges larger than this are page-table wildcards (`(0, PT_WILDCARD_END)`), not
/// writes of a known place: [`refused_to_forget`] keeps them.
pub const FORGET_MAX: u64 = 1 << 32;

/// At a frame end: the parts of the frame's refused writes (`refused`: the walk writes of ops
/// that did not render, which entered the GPU-written set although nothing was written) that no
/// rendered op of the frame wrote (`rendered`), sorted and coalesced. They leave the
/// GPU-written set: no arena place holds bytes for them (a refused op binds nothing), so a
/// later frame's reader of such a piece was refused "not in the arena (written in an earlier
/// frame)" for as long as the run lasted, and refused again in every frame after, its own
/// writes joining the set. The refusal's consequences are the carried taint's job (it expires
/// after `PSVI_RENDER_TAINT_CARRY_FRAMES`); afterwards guest memory is the truth for them, as
/// for any byte no rendered op wrote. Wildcards ([`FORGET_MAX`]) stay.
pub fn refused_to_forget(refused: &[(u64, u64)], rendered: &[(u64, u64)]) -> Vec<(u64, u64)> {
    let r = merged(refused.iter().copied().filter(|&(a, b)| b.saturating_sub(a) <= FORGET_MAX).collect());
    let keep = merged(rendered.to_vec());
    let mut out = Vec::new();
    for (mut a, b) in r {
        for &(x, y) in &keep {
            if y <= a || x >= b {
                continue;
            }
            if x > a {
                out.push((a, x));
            }
            a = a.max(y);
            if a >= b {
                break;
            }
        }
        if a < b {
            out.push((a, b));
        }
    }
    out
}

/// The other guest addresses that show the canonical range `[a, b)` (aliased memory only):
/// `f(address, offset into the range, bytes)` for each. A memory view that is not the host's
/// (the replay's overlay) must be written through every one of them.
pub fn other_addresses(m: &AliasMap, a: u64, b: u64, mut f: impl FnMut(u64, u64, u64)) {
    let g = m.granule();
    if g == 0 || a >= b || !m.may_alias(a, b - a) {
        return;
    }
    let mut v = Vec::new();
    let mut x = a;
    while x < b {
        let stop = ((x / g + 1) * g).min(b);
        m.aliases(x, &mut v);
        for &o in v.iter().skip(1) {
            f(o, x - a, stop - x);
        }
        x = stop;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gr(address: u64, bytes: u64) -> GuestRange {
        GuestRange { address, bytes }
    }

    // run-06, segment 85: the descriptor table tag 1697 (oracle op 1708) writes, and the loads
    // of the first walk of tag 1713 (oracle op 1724; scan op 222) as the test bench logged them.
    const TABLE: (u64, u64) = (0x10a4646000, 0x10a4646118);
    const TABLE2: (u64, u64) = (0x10a4648600, 0x10a4648608);
    // What the stale first walks of tags 1713/1714 "write": V#s read from the table before
    // its producer ran (it held counters: (0x2e8, 0xd3) read as a pointer is 0xd3000002e8).
    const GHOST: [(u64, u64); 3] = [
        (0xd3000002e8, 0xd3000005d0),
        (0xd3000002ea, 0xd3000005d4),
        (0xd3000002e6, 0xd3000019e6),
    ];

    fn loads_1713() -> Vec<GuestRange> {
        vec![
            gr(0x10a46460b0, 0x10),
            gr(0x10a4648600, 0x4),
            gr(0x10a46460c0, 0x10),
            gr(0x10a46460e0, 0x10),
            gr(0x10a4646084, 0x4),
            gr(0x10a4646040, 0x8),
            gr(0x10a4646080, 0x4),
            gr(0x10a46460a0, 0x8),
            gr(0xd3000002fc, 0x10),
            gr(0xd3000002ec, 0x10),
        ]
    }

    fn set(ranges: &[(u64, u64)]) -> GpuDirty {
        let mut d = GpuDirty::default();
        for &(a, b) in ranges {
            d.add_canonical(a, b - a);
        }
        d
    }

    #[test]
    fn lost_earlier_pieces_come_from_guest_memory_unless_rendered_last_frame() {
        let prev = [(0x1000, 0x2000), (0x8000, 0x9000)];
        // Nothing of the previous frame wrote it, no extent holds it: guest memory.
        assert!(lost_earlier(Source::Earlier, false, &prev, 0x3000, 0x3010));
        assert!(lost_earlier(Source::Earlier, false, &prev, 0x2000, 0x8000), "touching is not overlapping");
        assert!(lost_earlier(Source::Earlier, false, &[], 0x3000, 0x3010));
        // The previous frame rendered a byte of it: still refused.
        assert!(!lost_earlier(Source::Earlier, false, &prev, 0x1ff0, 0x2010));
        assert!(!lost_earlier(Source::Earlier, false, &prev, 0x7000, 0x8001));
        assert!(!lost_earlier(Source::Earlier, false, &prev, 0x8800, 0x8804));
        // Part of it is in an extent (the arena's copy failed for another reason): refused.
        assert!(!lost_earlier(Source::Earlier, true, &prev, 0x3000, 0x3010));
        // This frame's pieces are never taken from guest memory.
        for s in [Source::Rendered, Source::RenderedCp, Source::Cp] {
            assert!(!lost_earlier(s, false, &prev, 0x3000, 0x3010));
        }
        assert!(!lost_earlier(Source::Earlier, false, &prev, 0x3010, 0x3010), "empty piece");
    }

    #[test]
    fn writers_between_ops() {
        let mut w = SegWriters::default();
        w.push(2, vec![(0x1000, 0x2000)], false);
        w.push(5, vec![(0x1800, 0x1900), (0x8000, 0x9000)], false);
        w.push(7, vec![], false);
        w.push(9, vec![(0x10, 0x20)], true);
        assert!(w.written_in(0, 3, 0x1ffc, 0x2000));
        assert!(!w.written_in(0, 2, 0x1000, 0x2000), "op 2 itself is not before 2");
        assert!(!w.written_in(3, 5, 0x1000, 0x2000));
        assert!(w.written_in(3, 6, 0x18f0, 0x1a00));
        assert!(!w.written_in(3, 6, 0x1900, 0x1a00));
        // A page-table writer writes everything.
        assert!(w.written_in(6, 10, 0xdead_0000, 0xdead_0004));
        assert!(!w.written_in(6, 9, 0xdead_0000, 0xdead_0004));
    }

    /// What refused op 1713: judged against resolve's set (every walk's writes, the stale
    /// first walks of the segment included) its loads at `0xd3000002ec` are "GPU-written".
    #[test]
    fn resolves_own_set_holds_writes_that_never_happen() {
        let resolve_set = set(&GHOST);
        let j = judge(&loads_1713(), 0, &resolve_set, &Changed::default());
        assert_eq!(j.pending, vec![(0xd3000002ec, 0xd30000030c)], "the piece the bench saw");
        // No op of the frame wrote it and nothing taints it: the old rule took it for an
        // earlier frame's bytes, and the arena has no such place ("not in the arena").
        let mut runs = Vec::new();
        let f = FrameWrites { rendered: &[TABLE, TABLE2], ..Default::default() };
        assert_eq!(classify(0xd3000002ec, 0xd30000030c, &f, true, |_, _| false, &mut runs), Ok(()));
        assert_eq!(runs, vec![(0xd3000002ec, 0xd30000030c, Source::Earlier)]);
    }

    /// Rule (a): bytes no lowered op wrote are not GPU-written; guest memory is their truth.
    /// Op 1713 at its turn: the table was written by tag 1697 (rendered) and brought back for
    /// an op between; the set of this point of the stream holds no write over `0xd3...`.
    #[test]
    fn op_1713_is_stale_then_independent() {
        let mut now = set(&[TABLE, TABLE2]);
        let mut changed = Changed::default();
        let first = loads_1713();
        // Before the bring-back: the table loads are pending, from this frame's rendered op.
        let j = judge(&first, 0, &now, &changed);
        assert_eq!(
            j.pending,
            vec![
                (0x10a4646040, 0x10a4646048),
                (0x10a4646080, 0x10a4646088),
                (0x10a46460a0, 0x10a46460a8),
                (0x10a46460b0, 0x10a46460d0),
                (0x10a46460e0, 0x10a46460f0),
                (0x10a4648600, 0x10a4648604),
            ]
        );
        assert!(!j.stale);
        let f = FrameWrites { rendered: &[TABLE, TABLE2], ..Default::default() };
        let mut runs = Vec::new();
        for &(a, b) in &j.pending {
            classify(a, b, &f, true, |_, _| false, &mut runs).unwrap();
        }
        assert_eq!(runs.len(), 6);
        assert!(runs.iter().all(|r| r.2 == Source::Rendered));
        // The bring-back (for an op between): the table leaves the set, its bytes changed.
        for &(a, b) in &j.pending {
            now.remove(a, b - a);
            changed.push(a, b);
        }
        // The first walk of 1713 read the table before that: stale, nothing pending.
        let j = judge(&first, 0, &now, &changed);
        assert_eq!(j, Judged { pending: vec![], stale: true });
        // Resolved again at its own turn: the real loads; nothing pending, not stale.
        let again: Vec<GuestRange> = first.iter().copied().filter(|r| r.address < 0xd3_0000_0000).collect();
        let j = judge(&again, changed.mark(), &now, &changed);
        assert!(j.valid());
        // Its own writes enter the set only once it was lowered: the next op (tag 1714, which
        // reads the same table) is not judged against them before.
        assert!(judge(&[gr(0xd300000364, 0x10), gr(0xd300000374, 0x10)], 0, &now, &changed).pending.is_empty());
    }

    /// A walk made ahead of its turn (batched re-resolve) is judged like any other: it is
    /// stale when a later bring-back changed what it loaded, and its loads are pending when
    /// an op lowered after it was made writes them.
    #[test]
    fn walks_made_ahead_are_judged_at_their_turn() {
        let mut now = GpuDirty::default();
        let mut changed = Changed::default();
        changed.push(0x5000, 0x5010);
        let made = changed.mark();
        let loads = [gr(0x5000, 0x10), gr(TABLE.0 + 0xb0, 0x10)];
        assert!(judge(&loads, made, &now, &changed).valid(), "the earlier change is in the walk");
        // The producer between is lowered: its write is pending for the walk.
        now.add_canonical(TABLE.0, TABLE.1 - TABLE.0);
        assert_eq!(judge(&loads, made, &now, &changed).pending, vec![(TABLE.0 + 0xb0, TABLE.0 + 0xc0)]);
        // Brought back with other bytes: no longer pending, but the walk is stale.
        now.remove(TABLE.0, TABLE.1 - TABLE.0);
        changed.push(TABLE.0 + 0xb8, TABLE.0 + 0xbc);
        assert_eq!(judge(&loads, made, &now, &changed), Judged { pending: vec![], stale: true });
        // Brought back with the bytes the walk saw (nothing written): the walk stands.
        let unchanged = Changed::default();
        assert!(judge(&loads, 0, &now, &unchanged).valid());
    }

    /// Rule (c): a piece an op that did not render writes is never brought back. Tag 1714
    /// after the refusal of tag 1713 (whose walk wrote `GHOST`), and any piece after a
    /// page-table writer that did not render.
    #[test]
    fn unrendered_producers_refuse() {
        let unrendered = GHOST;
        let f = FrameWrites { unrendered: &unrendered, rendered: &[TABLE], ..Default::default() };
        let mut runs = Vec::new();
        assert_eq!(classify(0xd300000364, 0xd300000384, &f, true, |_, _| false, &mut runs), Err(NOT_RENDERED));
        assert!(runs.is_empty());
        // The table itself is not touched by those writes.
        assert_eq!(classify(TABLE.0 + 0xb0, TABLE.0 + 0xd0, &f, true, |_, _| false, &mut runs), Ok(()));
        let all = FrameWrites { unrendered_all: true, rendered: &[TABLE], ..Default::default() };
        assert_eq!(
            classify(TABLE.0 + 0xb0, TABLE.0 + 0xd0, &all, true, |_, _| false, &mut runs),
            Err(PAGE_TABLE_WRITER)
        );
    }

    /// Rule (b): a piece nothing of this frame wrote comes from the arena only while refused
    /// writes are carried over frames and none covers it.
    #[test]
    fn earlier_frame_pieces_need_carried_taint() {
        let f = FrameWrites::default();
        let mut runs = Vec::new();
        assert_eq!(classify(0x4000, 0x4010, &f, true, |_, _| false, &mut runs), Ok(()));
        assert_eq!(runs, vec![(0x4000, 0x4010, Source::Earlier)]);
        runs.clear();
        assert_eq!(classify(0x4000, 0x4010, &f, false, |_, _| false, &mut runs), Err(EARLIER_NOT_CARRIED));
        assert_eq!(classify(0x4000, 0x4010, &f, true, |_, _| true, &mut runs), Err(EARLIER_TAINTED));
        assert!(runs.is_empty());
    }

    /// One piece with several producers splits; each run has one source. (The old rule
    /// refused a piece only partly written by this frame's rendered ops.)
    #[test]
    fn pieces_split_by_producer() {
        let rendered = [(0x1000, 0x1040), (0x1020, 0x1080)];
        let cp = [(0x1070, 0x10a0), (0x10c0, 0x10d0)];
        let f = FrameWrites { rendered: &rendered, cp: &cp, ..Default::default() };
        let mut runs = Vec::new();
        // Taint only over the last 16 bytes.
        let tainted = |x: u64, y: u64| x < 0x1100 && 0x10f0 < y;
        assert_eq!(classify(0x1010, 0x10e0, &f, true, tainted, &mut runs), Ok(()));
        assert_eq!(
            runs,
            vec![
                (0x1010, 0x1070, Source::Rendered),
                (0x1070, 0x1080, Source::RenderedCp),
                (0x1080, 0x10a0, Source::Cp),
                (0x10a0, 0x10c0, Source::Earlier),
                (0x10c0, 0x10d0, Source::Cp),
                (0x10d0, 0x10e0, Source::Earlier),
            ]
        );
        // A refused write over what a rendered op wrote: the arena's bytes there are not the
        // reference's.
        let over_rendered = |x: u64, y: u64| x < 0x1030 && 0x1028 < y;
        let mut none = Vec::new();
        assert_eq!(classify(0x1010, 0x1050, &f, true, over_rendered, &mut none), Err(NOT_RENDERED));
        assert!(none.is_empty());
        // A second piece appends; a failing piece leaves the earlier runs alone.
        assert_eq!(classify(0x10e8, 0x10f8, &f, true, tainted, &mut runs), Err(EARLIER_TAINTED));
        assert_eq!(runs.len(), 6);
        assert_eq!(classify(0x2000, 0x2000, &f, true, tainted, &mut runs), Ok(()));
        assert_eq!(runs.len(), 6);
    }

    /// Loads in aliased memory are judged through the canonical (home) address the set is
    /// keyed by, whatever address the walk or the writer used.
    #[test]
    fn aliased_loads_use_the_canonical_piece() {
        use psvi_ir::alias::PhysMapping;
        use std::sync::Arc;
        let g = 0x1_0000u64;
        let m = Arc::new(AliasMap::from_mappings([
            PhysMapping { va: 0xfb00_0000, len: 2 * g, phys: 0 },
            PhysMapping { va: 0xfc00_0000, len: g, phys: g },
            PhysMapping { va: 0xfd00_0000, len: g, phys: g },
        ]));
        let mut now = GpuDirty::default();
        now.set_aliases(Some(Arc::clone(&m)));
        // Written through the third address; loaded through the second.
        now.add(0xfd00_0100, 0x40);
        let mut changed = Changed::default();
        let j = judge(&[gr(0xfc00_0120, 0x10), gr(0x7000, 8)], 0, &now, &changed);
        let home = 0xfb00_0000 + g;
        assert_eq!(j.pending, vec![(home + 0x120, home + 0x130)]);
        // A bring-back records the canonical run: the walk through the other address is stale.
        now.remove(home + 0x120, 0x10);
        changed.push(home + 0x120, home + 0x130);
        assert_eq!(judge(&[gr(0xfc00_0120, 0x10)], 0, &now, &changed), Judged { pending: vec![], stale: true });
        // The replay's overlay is written through every address of the piece.
        let mut seen = Vec::new();
        other_addresses(&m, home + 0x120, home + 0x130, |a, off, n| seen.push((a, off, n)));
        seen.sort_unstable();
        assert_eq!(seen, vec![(0xfc00_0120, 0, 0x10), (0xfd00_0120, 0, 0x10)]);
        // Unaliased memory has no other address.
        other_addresses(&m, 0x7000, 0x7010, |_, _, _| panic!("not aliased"));
    }

    #[test]
    fn merged_coalesces() {
        assert_eq!(
            merged(vec![(0x30, 0x40), (0x10, 0x20), (0x20, 0x28), (0x38, 0x48), (5, 5)]),
            vec![(0x10, 0x28), (0x30, 0x48)]
        );
    }

    /// A refused op's walk writes leave the GPU-written set at the frame end, except where a
    /// rendered op of the frame wrote (its bytes are in the arena) and page-table wildcards.
    #[test]
    fn refused_writes_leave_the_set_at_frame_end() {
        let refused = [(0x1000, 0x1008), (0x1004, 0x1010), (0x2000, 0x3000), (0, 0x1_0000_0000_0000)];
        let rendered = [(0x2100, 0x2200), (0x2800, 0x3800), (0x1010, 0x1020)];
        assert_eq!(
            refused_to_forget(&refused, &rendered),
            vec![(0x1000, 0x1010), (0x2000, 0x2100), (0x2200, 0x2800)]
        );
        assert!(refused_to_forget(&[(0x10, 0x20)], &[(0, 0x100)]).is_empty());
        assert_eq!(refused_to_forget(&[(0x10, 0x20)], &[]), vec![(0x10, 0x20)]);
        // After the forget, a later frame's piece over them is no longer pending: the reader is
        // not refused "not in the arena (written in an earlier frame)".
        let mut now = GpuDirty::default();
        now.add_canonical(0x1000, 0x10);
        now.add_canonical(0x2100, 0x100);
        for (a, b) in refused_to_forget(&refused, &rendered) {
            now.remove(a, b - a);
        }
        let j = judge(&[gr(0x1004, 4), gr(0x2180, 8)], 0, &now, &Changed::default());
        assert_eq!(j.pending, vec![(0x2180, 0x2188)], "the rendered write stays GPU-written");
    }
}
