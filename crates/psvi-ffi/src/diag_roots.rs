//! Roots of refusal chains (`PSVI_DIAG_ROOTS=1`, off by default; diagnostics of the live
//! entry).
//!
//! An op that did not render taints what it writes; ops that read it are refused in turn
//! (upstream-missing in the lowering; "a producer / page-table writer did not render" in the
//! deferred resolve), and so on. Each refused op of a frame is either a *root* (refused for
//! its own reason: safe lane, loop budget, descriptor guard, pipeline not ready, a deferral
//! that ran out of rounds, ...) or *chained* to the root whose taint refused it. A chained
//! op's writes belong to its root, so the whole chain counts to the root it started from.
//! Per frame the roots are ranked by the ops they refused downstream; across the run the
//! root reasons are.

use std::collections::HashMap;

/// Why an op that did not render was refused.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Cause {
    /// Its own reason (a root).
    Own(String),
    /// The taint of refused op `tag` of this frame.
    Tag(u64),
    /// The writes of the frame's first refused unbounded page-table writer.
    AllMemory,
    /// The writes of a refused op over `[a, b)` (the piece the op loads).
    Range(u64, u64),
}

#[derive(Clone, Debug)]
struct Root {
    tag: u64,
    reason: String,
    down: u64,
}

/// Per frame: roots, which root each refused op belongs to, the write ranges of the frame's
/// refused ops by root; across frames: totals by root reason.
#[derive(Debug, Default)]
pub struct Roots {
    roots: Vec<Root>,
    of_tag: HashMap<u64, u32>,
    ranges: Vec<(u64, u64, u32)>,
    all: Option<u32>,
    /// Refused ops whose cause could not be traced to a root of the frame.
    unattributed: u64,
    /// reason -> (roots, ops refused downstream), whole run.
    total: HashMap<String, (u64, u64)>,
    total_unattributed: u64,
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
    fn root_of_range(&self, a: u64, b: u64) -> Option<u32> {
        self.ranges.iter().rev().find(|&&(x, y, _)| x < b && a < y).map(|r| r.2)
    }

    /// Records refused op `tag` (its `cause`; `writes`: its write ranges; `all`: it taints all
    /// memory). Returns the root it belongs to.
    pub fn refused(&mut self, tag: u64, cause: Cause, writes: &[(u64, u64)], all: bool) -> Option<u32> {
        let blamed = match &cause {
            Cause::Own(_) => None,
            Cause::Tag(t) => self.of_tag.get(t).copied(),
            Cause::AllMemory => self.all,
            Cause::Range(a, b) => self.root_of_range(*a, *b),
        };
        let root = match (cause, blamed) {
            (Cause::Own(reason), _) => {
                self.roots.push(Root { tag, reason, down: 0 });
                Some(self.roots.len() as u32 - 1)
            }
            (_, Some(r)) => {
                self.roots[r as usize].down += 1;
                Some(r)
            }
            (_, None) => {
                self.unattributed += 1;
                None
            }
        };
        if let Some(r) = root {
            self.of_tag.insert(tag, r);
            self.ranges.extend(writes.iter().map(|&(a, b)| (a, b, r)));
            if all && self.all.is_none() {
                self.all = Some(r);
            }
        }
        root
    }

    /// Ends the frame: its line (`None` when nothing was refused), totals updated.
    pub fn end_frame(&mut self, frame: Option<u32>) -> Option<String> {
        if self.roots.is_empty() && self.unattributed == 0 {
            return None;
        }
        self.frames += 1;
        let chained: u64 = self.roots.iter().map(|r| r.down).sum();
        for r in &self.roots {
            let e = self.total.entry(r.reason.clone()).or_default();
            e.0 += 1;
            e.1 += r.down;
        }
        self.total_unattributed += self.unattributed;
        let mut order: Vec<&Root> = self.roots.iter().collect();
        order.sort_by(|a, b| b.down.cmp(&a.down).then(a.tag.cmp(&b.tag)));
        let top: Vec<String> = order
            .iter()
            .take(4)
            .map(|r| format!("op {} down={} [{}]", r.tag, r.down, r.reason))
            .collect();
        let all = self.all.map(|r| self.roots[r as usize].tag);
        let line = format!(
            "DIAG-ROOTS frame {frame:?}: roots={} chained={chained} unattributed={} all_memory_root={all:?} | {}",
            self.roots.len(),
            self.unattributed,
            top.join(" ; ")
        );
        self.roots.clear();
        self.of_tag.clear();
        self.ranges.clear();
        self.all = None;
        self.unattributed = 0;
        Some(line)
    }

    /// Root reasons of the run so far ranked by the ops they refused downstream (`top` of
    /// them).
    pub fn summary(&self, top: usize) -> String {
        let mut v: Vec<(&String, &(u64, u64))> = self.total.iter().collect();
        v.sort_by(|a, b| b.1.1.cmp(&a.1.1).then(b.1.0.cmp(&a.1.0)).then(a.0.cmp(b.0)));
        let roots: u64 = self.total.values().map(|x| x.0).sum();
        let down: u64 = self.total.values().map(|x| x.1).sum();
        let parts: Vec<String> = v
            .iter()
            .take(top)
            .map(|(k, (n, d))| format!("down={d} roots={n} [{k}]"))
            .collect();
        format!(
            "DIAG-ROOTS total: frames={} roots={roots} chained={down} unattributed={} | {}",
            self.frames,
            self.total_unattributed,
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
        assert!(line.contains("roots=2 chained=5 unattributed=1 all_memory_root=Some(4)"), "{line}");
        assert!(line.contains("op 1 down=3 [loop budget] ; op 4 down=2 [pipeline]"), "{line}");
        // The frame's state is gone; the totals stay.
        assert_eq!(r.refused(9, Cause::Tag(1), &[], false), None);
        assert_eq!(r.refused(10, Cause::Own("loop budget".into()), &[], false), Some(0));
        r.end_frame(Some(10));
        assert_eq!(r.end_frame(Some(11)), None);
        let s = r.summary(4);
        assert!(s.starts_with("DIAG-ROOTS total: frames=2 roots=3 chained=5 unattributed=2"), "{s}");
        assert!(s.contains("down=3 roots=2 [loop budget] ; down=2 roots=1 [pipeline]"), "{s}");
    }
}
