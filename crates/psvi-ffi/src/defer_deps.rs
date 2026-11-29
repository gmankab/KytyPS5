//! Writer facts of the segment being lowered, for the deferred resolve of the live entry
//! (`crate::live`, `PSVI_RENDER_GPU_DEPENDENT=defer`).
//!
//! Resolve walks a whole segment before its ops are lowered, so after its run the GPU-written
//! set (`ResolveStage::dirty`) already holds the writes of EVERY op of the segment, also of the
//! ops after the one being deferred. Three rules follow, each kept here as a tested function:
//! - a bring-back removes a piece from the set although a later op of the segment writes it
//!   again on the GPU: the piece goes back into the set once that writer was lowered
//!   ([`Readd`]), else later walks would take the brought-back bytes for current;
//! - a later op `t` may join the bring-back of op `s` only if no op in `s..t` (`s` included)
//!   writes the pieces `t` loads: its re-resolve would read the bytes from before that writer
//!   ([`SegWriters::written_in`]);
//! - a re-resolve of `s` is judged against the set at its batch start, which holds the writes of
//!   `s` itself and of later ops: a hit whose bytes only those ops write is not a dependence of
//!   `s` (the first walk's write index excludes them too), so it neither needs a bring-back nor
//!   refuses the op ([`only_later_writers`]).

/// Write ranges `[start, end)` (canonical guest addresses, as `ResolveStage::dirty` keys them)
/// of the draws/dispatches of one segment, by scan op index, ascending.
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

    /// The parts of `[a, b)` that ops from `from` on write, with the writer, into `out`.
    pub fn overlaps_from(&self, from: u32, a: u64, b: u64, out: &mut Vec<(u32, u64, u64)>) {
        for (o, r) in self.ops.iter().filter(|(o, _)| *o >= from) {
            for &(x, y) in r {
                if let Some((lo, hi)) = overlap(a, b, x, y) {
                    out.push((*o, lo, hi));
                }
            }
        }
    }
}

/// Pieces a bring-back removed from the GPU-written set that a later op of the segment writes
/// again: (writer, start, end). They go back into the set once the writer was lowered (rendered,
/// refused or zero work: the set means "the GPU may have written it").
#[derive(Debug, Default)]
pub struct Readd {
    pending: Vec<(u32, u64, u64)>,
}

impl Readd {
    /// A bring-back for op `s` removed `[a, b)`: remember the parts ops from `s` on write.
    pub fn note(&mut self, writers: &SegWriters, s: u32, a: u64, b: u64) {
        writers.overlaps_from(s, a, b, &mut self.pending);
    }

    /// The pieces whose writer comes before scan op `next` (every piece with `None`: the
    /// segment ended), removed from the list.
    pub fn due(&mut self, next: Option<u32>) -> Vec<(u64, u64)> {
        let mut out = Vec::new();
        self.pending.retain(|&(w, a, b)| {
            if next.is_none_or(|n| w < n) {
                out.push((a, b));
                false
            } else {
                true
            }
        });
        out
    }

    pub fn len(&self) -> usize {
        self.pending.len()
    }

    pub fn is_empty(&self) -> bool {
        self.pending.is_empty()
    }
}

/// Whether every GPU-written piece `[a, b)` that a re-resolved walk of scan op `s` loaded is
/// written ONLY by ops from `s` on in this segment, so its guest bytes are still the ones the
/// walk must see: not GPU-written before the segment (`pre`, the set as it was before the
/// segment's resolve, minus what bring-backs removed since), not written by an op before `s`
/// in the segment, and not by a command-processor write of the frame (`cp`: those enter the
/// set while the segment is lowered, after the walk; conservative over the frame). `false` for
/// an empty list (nothing to judge).
pub fn only_later_writers(
    pieces: &[(u64, u64)],
    s: u32,
    writers: &SegWriters,
    pre: impl Fn(u64, u64) -> bool,
    cp: &[(u64, u64)],
) -> bool {
    !pieces.is_empty()
        && pieces.iter().all(|&(a, b)| {
            !pre(a, b)
                && !writers.written_in(0, s, a, b)
                && !cp.iter().any(|&(x, y)| overlap(a, b, x, y).is_some())
                && writers.written_in(s, u32::MAX, a, b)
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn writers() -> SegWriters {
        let mut w = SegWriters::default();
        w.push(2, vec![(0x1000, 0x2000)], false);
        w.push(5, vec![(0x1800, 0x1900), (0x8000, 0x9000)], false);
        w.push(7, vec![], false);
        w.push(9, vec![(0x10, 0x20)], true);
        w
    }

    #[test]
    fn writers_between_ops() {
        let w = writers();
        assert!(w.written_in(0, 3, 0x1ffc, 0x2000));
        assert!(!w.written_in(0, 2, 0x1000, 0x2000), "op 2 itself is not before 2");
        assert!(!w.written_in(3, 5, 0x1000, 0x2000));
        assert!(w.written_in(3, 6, 0x18f0, 0x1a00));
        assert!(!w.written_in(3, 6, 0x1900, 0x1a00));
        // A page-table writer writes everything.
        assert!(w.written_in(6, 10, 0xdead_0000, 0xdead_0004));
        assert!(!w.written_in(6, 9, 0xdead_0000, 0xdead_0004));
        let mut v = Vec::new();
        w.overlaps_from(3, 0x1000, 0x8800, &mut v);
        assert_eq!(v, vec![(5, 0x1800, 0x1900), (5, 0x8000, 0x8800), (9, 0x1000, 0x8800)]);
    }

    #[test]
    fn brought_back_pieces_return_after_their_writer() {
        let mut w = SegWriters::default();
        w.push(1, vec![(0x1000, 0x2000)], false);
        w.push(4, vec![(0x1800, 0x2800)], false);
        w.push(6, vec![(0x1000, 0x1100)], false);
        let mut r = Readd::default();
        // Bring-back for op 4 of [0x1000, 0x2000) (written by op 1): ops 4 and 6 write parts of
        // it again on the GPU.
        r.note(&w, 4, 0x1000, 0x2000);
        assert_eq!(r.len(), 2);
        assert!(r.due(Some(4)).is_empty(), "op 4 not lowered yet");
        assert_eq!(r.due(Some(5)), vec![(0x1800, 0x2000)]);
        assert!(r.due(Some(6)).is_empty());
        assert_eq!(r.due(None), vec![(0x1000, 0x1100)]);
        assert!(r.is_empty());
        // Nothing later writes it: nothing to re-add.
        r.note(&w, 7, 0x1000, 0x2000);
        assert!(r.is_empty());
    }

    #[test]
    fn hits_only_on_own_and_later_writes_are_not_dependences() {
        let mut w = SegWriters::default();
        w.push(1, vec![(0x1000, 0x2000)], false);
        w.push(3, vec![(0x4000, 0x5000)], false);
        w.push(8, vec![(0x6000, 0x7000)], false);
        let none = |_: u64, _: u64| false;
        // Op 3 loads what it writes itself, and what op 8 writes later.
        assert!(only_later_writers(&[(0x4000, 0x4010), (0x6000, 0x6100)], 3, &w, none, &[]));
        // ... and what op 1 wrote before it: a real dependence.
        assert!(!only_later_writers(&[(0x4000, 0x4010), (0x1f00, 0x1f10)], 3, &w, none, &[]));
        // GPU-written before the segment: real.
        let pre = |a: u64, b: u64| a < 0x4008 && 0x4000 < b;
        assert!(!only_later_writers(&[(0x4000, 0x4010)], 3, &w, pre, &[]));
        // A command-processor write of the frame over it: real (conservative).
        assert!(!only_later_writers(&[(0x4000, 0x4010)], 3, &w, none, &[(0x400c, 0x4010)]));
        // In the set for no known reason: not judged spurious.
        assert!(!only_later_writers(&[(0x9000, 0x9010)], 3, &w, none, &[]));
        assert!(!only_later_writers(&[], 3, &w, none, &[]));
    }
}
