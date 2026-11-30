//! Roots of refusal chains (`PSVI_DIAG_ROOTS=1`, off by default; diagnostics of the live
//! entry).
//!
//! An op that did not render taints what it writes; ops that read it are refused in turn
//! (upstream-missing in the lowering; "a producer / page-table writer did not render" in the
//! deferred resolve; carried taint of an earlier frame), and so on. Each refused op is either
//! an *original root* (refused for its own reason in its frame: safe lane, loop budget,
//! descriptor guard, pipeline not ready, a deferral that ran out of rounds, ...) or a
//! *consequence* chained to the root whose taint refused it, in the same frame or (carried
//! taint, an earlier frame's producer) in a later one. A chained op's writes belong to its
//! root, so the whole chain counts to the root it started from.
//!
//! Each root's downstream damage is counted by distance: the same frame, the next frame, and
//! later frames. Original roots are ranked by the damage of the same and the next frame.
//! Consequences that cannot be traced to a root (its frame is out of the kept history, or the
//! taint has no producer the diagnostics saw) are counted apart as *untraced*, never as roots.

use std::collections::HashMap;

/// Frames a root's tags stay known for tracing consequences in later frames (chains of
/// carried taint run over many frames: a consequence re-taints what it writes).
const HISTORY: u64 = 64;

/// Why an op that did not render was refused.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Cause {
    /// Its own reason (an original root).
    Own(String),
    /// The taint of refused op `tag` (this frame or a traced earlier one).
    Tag(u64),
    /// The writes of the frame's first refused unbounded page-table writer.
    AllMemory,
    /// The writes of a refused op over `[a, b)` (the piece the op loads).
    Range(u64, u64),
    /// Carried taint of refused op `tag` of an earlier frame; `kind` names the consequence
    /// when the producer cannot be traced.
    Carried(u64, &'static str),
    /// A consequence of an earlier frame whose producer is unknown.
    Untraced(&'static str),
}

#[derive(Clone, Debug)]
struct Root {
    tag: u64,
    reason: String,
    /// Frame sequence number (counted by [`Roots::end_frame`]).
    seq: u64,
    /// Ops refused downstream: same frame, next frame, later frames.
    down: [u64; 3],
}

/// Run totals of one original root reason.
#[derive(Clone, Copy, Debug, Default)]
struct Total {
    roots: u64,
    down: [u64; 3],
}

/// Roots of the last [`HISTORY`] frames, which root each refused op belongs to, the write
/// ranges of the open frame's refused ops by root; across frames: totals by root reason.
#[derive(Debug, Default)]
pub struct Roots {
    /// Root id -> root (the last [`HISTORY`] frames).
    roots: HashMap<u64, Root>,
    next_id: u64,
    /// The open frame's roots.
    cur: Vec<u64>,
    /// Refused op tag -> (root id, frame sequence number), the last [`HISTORY`] frames.
    of_tag: HashMap<u64, (u64, u64)>,
    ranges: Vec<(u64, u64, u64)>,
    all: Option<u64>,
    seq: u64,
    /// The open frame: refused ops whose in-frame cause could not be traced to a root, by
    /// the kind of cause (tag / range / all-memory).
    unattributed: [u64; 3],
    /// The open frame: ops chained to roots of earlier frames.
    from_earlier: u64,
    /// The open frame: untraced consequences by kind.
    untraced: HashMap<&'static str, u64>,
    total: HashMap<String, Total>,
    /// Raw reasons logged so far by key (a few per key).
    examples: HashMap<String, u32>,
    total_untraced: HashMap<&'static str, u64>,
    total_unattributed: [u64; 3],
    frames: u64,
}

/// A reason without addresses, ids and counts (`N`), at most 96 characters: the key roots
/// are ranked by.
pub fn reason_key(text: &str) -> String {
    let mut out = String::with_capacity(text.len().min(96));
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        if c.is_ascii_digit() {
            // A number (decimal, 0x hex, or a hex id that starts with a digit).
            while chars.peek().is_some_and(|d| d.is_ascii_hexdigit() || *d == 'x') {
                chars.next();
            }
            out.push('N');
        } else {
            out.push(c);
        }
        if out.len() >= 96 {
            break;
        }
    }
    out
}

impl Roots {
    /// Whether the raw text of a root with reason `key` should be logged (the first three of
    /// each key).
    pub fn wants_example(&mut self, key: &str) -> bool {
        let n = self.examples.entry(key.to_owned()).or_default();
        *n += 1;
        *n <= 3
    }

    fn root_of_range(&self, a: u64, b: u64) -> Option<u64> {
        self.ranges.iter().rev().find(|&&(x, y, _)| x < b && a < y).map(|r| r.2)
    }

    fn root_of_tag(&self, t: u64) -> Option<u64> {
        self.of_tag.get(&t).map(|x| x.0).filter(|id| self.roots.contains_key(id))
    }

    /// Records refused op `tag` (its `cause`; `writes`: its write ranges; `all`: it taints all
    /// memory). Returns the id of the root it belongs to.
    pub fn refused(&mut self, tag: u64, cause: Cause, writes: &[(u64, u64)], all: bool) -> Option<u64> {
        let blamed = match &cause {
            Cause::Own(_) | Cause::Untraced(_) => None,
            Cause::Tag(t) | Cause::Carried(t, _) => self.root_of_tag(*t),
            Cause::AllMemory => self.all,
            Cause::Range(a, b) => self.root_of_range(*a, *b),
        };
        let root = match (cause, blamed) {
            (Cause::Own(reason), _) => {
                let id = self.next_id;
                self.next_id += 1;
                self.roots.insert(id, Root { tag, reason: reason.clone(), seq: self.seq, down: [0; 3] });
                self.cur.push(id);
                self.total.entry(reason).or_default().roots += 1;
                Some(id)
            }
            (_, Some(id)) => {
                let r = self.roots.get_mut(&id).expect("root of a known tag");
                let d = (self.seq - r.seq).min(2) as usize;
                r.down[d] += 1;
                self.total.entry(r.reason.clone()).or_default().down[d] += 1;
                if d > 0 {
                    self.from_earlier += 1;
                }
                Some(id)
            }
            (Cause::Carried(_, kind) | Cause::Untraced(kind), None) => {
                *self.untraced.entry(kind).or_default() += 1;
                None
            }
            (c, None) => {
                self.unattributed[match c {
                    Cause::Range(..) => 1,
                    Cause::AllMemory => 2,
                    _ => 0,
                }] += 1;
                None
            }
        };
        if let Some(r) = root {
            self.of_tag.insert(tag, (r, self.seq));
            self.ranges.extend(writes.iter().map(|&(a, b)| (a, b, r)));
            if all && self.all.is_none() {
                self.all = Some(r);
            }
        }
        root
    }

    /// Ends the frame: its line (`None` when nothing was refused), totals updated.
    pub fn end_frame(&mut self, frame: Option<u32>) -> Option<String> {
        let untraced: u64 = self.untraced.values().sum();
        let unattributed: u64 = self.unattributed.iter().sum();
        let line = if self.cur.is_empty() && unattributed == 0 && self.from_earlier == 0 && untraced == 0 {
            None
        } else {
            self.frames += 1;
            let mut order: Vec<&Root> = self.cur.iter().filter_map(|id| self.roots.get(id)).collect();
            let same: u64 = order.iter().map(|r| r.down[0]).sum();
            order.sort_by(|a, b| b.down[0].cmp(&a.down[0]).then(a.tag.cmp(&b.tag)));
            let top: Vec<String> = order
                .iter()
                .take(4)
                .map(|r| format!("op {} down={} [{}]", r.tag, r.down[0], r.reason))
                .collect();
            // The previous frame's roots, now that their next-frame damage is known.
            let mut prev: Vec<&Root> =
                self.roots.values().filter(|r| r.seq + 1 == self.seq && r.down[1] > 0).collect();
            prev.sort_by(|a, b| b.down[1].cmp(&a.down[1]).then(a.tag.cmp(&b.tag)));
            let prev: Vec<String> = prev
                .iter()
                .take(3)
                .map(|r| format!("op {} next={} [{}]", r.tag, r.down[1], r.reason))
                .collect();
            let all = self.all.and_then(|r| self.roots.get(&r)).map(|r| r.tag);
            let mut u: Vec<(&&str, &u64)> = self.untraced.iter().collect();
            u.sort();
            let u: Vec<String> = u.iter().map(|(k, n)| format!("{k}={n}")).collect();
            Some(format!(
                "DIAG-ROOTS frame {frame:?}: original_roots={} chained_same={same} from_earlier={} untraced={untraced} [{}] unattributed={unattributed} (tag={} range={} all={}) all_memory_root={all:?} | {} | previous frame's roots in this frame: {}",
                self.cur.len(),
                self.from_earlier,
                u.join(" "),
                self.unattributed[0],
                self.unattributed[1],
                self.unattributed[2],
                top.join(" ; "),
                prev.join(" ; ")
            ))
        };
        for (k, n) in self.untraced.drain() {
            *self.total_untraced.entry(k).or_default() += n;
        }
        for (t, n) in self.total_unattributed.iter_mut().zip(self.unattributed) {
            *t += n;
        }
        self.cur.clear();
        self.ranges.clear();
        self.all = None;
        self.unattributed = [0; 3];
        self.from_earlier = 0;
        self.seq += 1;
        let seq = self.seq;
        self.roots.retain(|_, r| r.seq + HISTORY > seq);
        self.of_tag.retain(|_, x| x.1 + HISTORY > seq);
        line
    }

    /// Original root reasons of the run so far ranked by the ops they refused downstream in
    /// their own and the next frame (`top` of them), then the untraced consequences.
    pub fn summary(&self, top: usize) -> String {
        let mut v: Vec<(&String, &Total)> = self.total.iter().collect();
        let w = |t: &Total| t.down[0] + t.down[1];
        v.sort_by(|a, b| w(b.1).cmp(&w(a.1)).then(b.1.roots.cmp(&a.1.roots)).then(a.0.cmp(b.0)));
        let roots: u64 = self.total.values().map(|x| x.roots).sum();
        let down: u64 = self.total.values().map(|x| x.down.iter().sum::<u64>()).sum();
        let parts: Vec<String> = v
            .iter()
            .take(top)
            .map(|(k, t)| {
                format!(
                    "weight={} same={} next={} later={} roots={} [{k}]",
                    w(t),
                    t.down[0],
                    t.down[1],
                    t.down[2],
                    t.roots
                )
            })
            .collect();
        let mut u: Vec<(&&str, &u64)> = self.total_untraced.iter().collect();
        u.sort();
        let u: Vec<String> = u.iter().map(|(k, n)| format!("{k}={n}")).collect();
        format!(
            "DIAG-ROOTS total: frames={} original_roots={roots} chained={down} untraced=[{}] unattributed={} (tag={} range={} all={}) | {}",
            self.frames,
            u.join(" "),
            self.total_unattributed.iter().sum::<u64>(),
            self.total_unattributed[0],
            self.total_unattributed[1],
            self.total_unattributed[2],
            parts.join(" ; ")
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keys_drop_numbers() {
        assert_eq!(
            reason_key("lower: loop budget: 4096 invocations x 12 loop iterations"),
            "lower: loop budget: N invocations x N loop iterations"
        );
        assert_eq!(reason_key("module 00ab12cd34ef5678: ray query"), "module N: ray query");
        assert_eq!(reason_key("piece 0x10a4646000+0x20"), "piece N+N");
    }

    /// A chain: root 1 (own reason) refuses 2 by tag, 2's writes refuse 3 by range; an
    /// unbounded writer (root 4) refuses 5 through all memory; 6 points at nothing known.
    #[test]
    fn chains_count_to_their_root() {
        let mut r = Roots::default();
        assert_eq!(r.refused(1, Cause::Own("loop budget".into()), &[(0x100, 0x200)], false), Some(0));
        assert_eq!(r.refused(2, Cause::Tag(1), &[(0x800, 0x900)], false), Some(0));
        assert_eq!(r.refused(3, Cause::Range(0x880, 0x890), &[], false), Some(0));
        assert_eq!(r.refused(4, Cause::Own("pipeline".into()), &[], true), Some(1));
        assert_eq!(r.refused(5, Cause::AllMemory, &[], false), Some(1));
        assert_eq!(r.refused(6, Cause::Range(0x5000, 0x5001), &[], false), None);
        // A chained page-table writer does not replace the first all-memory root.
        assert_eq!(r.refused(7, Cause::Tag(2), &[], true), Some(0));
        assert_eq!(r.refused(8, Cause::AllMemory, &[], false), Some(1));
        let line = r.end_frame(Some(9)).unwrap();
        assert!(line.contains("original_roots=2 chained_same=5 from_earlier=0 untraced=0"), "{line}");
        assert!(line.contains("unattributed=1 (tag=0 range=1 all=0) all_memory_root=Some(4)"), "{line}");
        assert!(line.contains("op 1 down=3 [loop budget] ; op 4 down=2 [pipeline]"), "{line}");
        // Ranges are per frame; a range of an earlier frame does not reach the next.
        assert_eq!(r.refused(9, Cause::Range(0x880, 0x890), &[], false), None);
        assert_eq!(r.refused(10, Cause::Own("loop budget".into()), &[], false), Some(2));
        r.end_frame(Some(10));
        let s = r.summary(4);
        assert!(s.starts_with("DIAG-ROOTS total: frames=2 original_roots=3 chained=5 untraced=[] unattributed=2 (tag=0 range=2"), "{s}");
        assert!(s.contains("weight=3 same=3 next=0 later=0 roots=2 [loop budget] ; weight=2 same=2"), "{s}");
    }

    /// Carried taint and earlier producers are consequences: they count to the original root
    /// of the earlier frame (next / later), not as roots; untraceable ones are counted apart.
    #[test]
    fn consequences_count_to_the_original_root_of_an_earlier_frame() {
        let mut r = Roots::default();
        // Frame 0: root 1 (loop budget) refuses 2 in its frame.
        r.refused(1, Cause::Own("loop budget".into()), &[(0x100, 0x200)], false);
        r.refused(2, Cause::Tag(1), &[], false);
        r.end_frame(Some(0));
        // Frame 1: carried taint of 2 (chained to 1) refuses 3 and 4; 4's in-frame readers too.
        assert_eq!(r.refused(3, Cause::Carried(2, "carried"), &[], false), Some(0));
        assert_eq!(r.refused(4, Cause::Carried(1, "carried"), &[(0x900, 0xa00)], false), Some(0));
        assert_eq!(r.refused(5, Cause::Range(0x950, 0x960), &[], false), Some(0));
        // Unknown producers: untraced consequences, no roots.
        assert_eq!(r.refused(6, Cause::Carried(99, "carried"), &[], false), None);
        assert_eq!(r.refused(7, Cause::Untraced("earlier producer"), &[], false), None);
        r.refused(8, Cause::Own("dispatch over the cap".into()), &[], false);
        let line = r.end_frame(Some(1)).unwrap();
        assert!(line.contains("original_roots=1 chained_same=0 from_earlier=3 untraced=2 [carried=1 earlier producer=1]"), "{line}");
        assert!(line.contains("previous frame's roots in this frame: op 1 next=3 [loop budget]"), "{line}");
        // Frame 2: a chain from 5 (frame 1, chained to root 1) is two frames late.
        assert_eq!(r.refused(9, Cause::Carried(5, "carried"), &[], false), Some(0));
        r.end_frame(Some(2));
        let s = r.summary(4);
        assert!(s.contains("original_roots=2 chained=5 untraced=[carried=1 earlier producer=1] unattributed=0 "), "{s}");
        assert!(s.contains("weight=4 same=1 next=3 later=1 roots=1 [loop budget] ; weight=0"), "{s}");
        assert!(r.wants_example("k") && r.wants_example("k") && r.wants_example("k"));
        assert!(!r.wants_example("k"));
        // Out of the history: no longer traced.
        for f in 3..3 + HISTORY as u32 {
            r.end_frame(Some(f));
        }
        assert_eq!(r.refused(10, Cause::Carried(1, "carried"), &[], false), None);
    }
}
