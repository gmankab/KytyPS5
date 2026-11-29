//! Side effects of passes that cannot be rendered ("upstream-missing").
//!
//! Golden data restores only render targets. A pass that is skipped also leaves its storage
//! buffer / storage image / page-table writes undone, so every later pass that reads any of
//! them would run on wrong inputs (and a translated shader whose loop bounds or indirect
//! arguments come from such a buffer can run unbounded on the real GPU). This module takes the
//! accesses of every op (from resolve's contract output) and marks such passes as
//! upstream-missing: not rendered, counted separately, with the pass that should have written
//! the input. Propagation is transitive: an upstream-missing pass's own writes are missing too.
//!
//! Conservative wildcards: a write through the address page table writes all guest memory;
//! a read through it reads all guest memory; an image-heap read reads every image.

use psvi_ir::resolved::{AccessUsage, ResolvedSegment};

/// What an access touches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Touch {
    /// A guest range (address, bytes); `image` for storage/sampled image memory.
    Range {
        address: u64,
        bytes: u64,
        image: bool,
    },
    /// Any guest memory (page-table wildcard).
    AllMemory,
    /// Any image (image-heap wildcard).
    AllImages,
}

impl Touch {
    pub fn overlaps(&self, o: &Touch) -> bool {
        match (*self, *o) {
            (Touch::AllMemory, _) | (_, Touch::AllMemory) => true,
            (Touch::AllImages, Touch::AllImages) => true,
            (Touch::AllImages, Touch::Range { image, .. })
            | (Touch::Range { image, .. }, Touch::AllImages) => image,
            (
                Touch::Range {
                    address: a,
                    bytes: n,
                    ..
                },
                Touch::Range {
                    address: b,
                    bytes: m,
                    ..
                },
            ) => a < b.saturating_add(m) && b < a.saturating_add(n),
        }
    }
}

/// The reads and the side-effect writes (everything except render targets) of one op.
#[derive(Clone, Debug, Default)]
pub struct OpTouches {
    pub pass: usize,
    pub op: u64,
    pub reads: Vec<Touch>,
    pub writes: Vec<Touch>,
}

/// Reads and side-effect writes of a resolved op from its contract segment.
pub fn touches(pass: usize, op: u64, seg: &ResolvedSegment) -> OpTouches {
    let mut t = OpTouches {
        pass,
        op,
        ..Default::default()
    };
    for o in &seg.ops {
        let Some(w) = o.kind.shader_work() else {
            continue;
        };
        for a in seg.op_accesses(w) {
            let touch = match a.usage {
                AccessUsage::PageTable => Touch::AllMemory,
                AccessUsage::ImageHeap => Touch::AllImages,
                AccessUsage::Sampled | AccessUsage::StorageImage => Touch::Range {
                    address: a.range.address,
                    bytes: a.range.bytes,
                    image: true,
                },
                _ => Touch::Range {
                    address: a.range.address,
                    bytes: a.range.bytes,
                    image: false,
                },
            };
            if a.read {
                t.reads.push(touch);
            }
            if a.write && touch != Touch::AllImages {
                t.writes.push(touch);
            }
        }
    }
    t
}

/// Why a pass is upstream-missing: the pass whose missing write it reads, and the op.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Missing {
    pub from_pass: usize,
    pub reader_op: u64,
    pub writer_op: u64,
}

/// For each of `passes` passes: `Some` when it reads a side effect a skipped (or itself
/// upstream-missing) earlier pass should have written. `skipped[p]` = cannot be rendered.
pub fn upstream_missing(
    passes: usize,
    ops: &[OpTouches],
    skipped: &[bool],
) -> Vec<Option<Missing>> {
    let mut out: Vec<Option<Missing>> = vec![None; passes];
    // (writer pass, writer op, touch) of every write not performed so far.
    let mut lost: Vec<(usize, u64, Touch)> = Vec::new();
    for (p, slot) in out.iter_mut().enumerate() {
        let mine: Vec<&OpTouches> = ops.iter().filter(|o| o.pass == p).collect();
        let is_skipped = skipped.get(p).copied().unwrap_or(false);
        if !is_skipped {
            'find: for o in &mine {
                for r in &o.reads {
                    if let Some((wp, wo, _)) = lost.iter().find(|(_, _, w)| w.overlaps(r)) {
                        *slot = Some(Missing {
                            from_pass: *wp,
                            reader_op: o.op,
                            writer_op: *wo,
                        });
                        break 'find;
                    }
                }
            }
        }
        if is_skipped || slot.is_some() {
            for o in &mine {
                for w in &o.writes {
                    lost.push((p, o.op, *w));
                }
            }
        }
    }
    out
}

/// The chain of passes from `p` back to the skipped pass at its root.
pub fn chain(p: usize, missing: &[Option<Missing>]) -> Vec<usize> {
    let mut v = vec![p];
    let mut cur = p;
    while let Some(Some(m)) = missing.get(cur) {
        if v.contains(&m.from_pass) {
            break;
        }
        v.push(m.from_pass);
        cur = m.from_pass;
    }
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    fn r(a: u64, n: u64) -> Touch {
        Touch::Range {
            address: a,
            bytes: n,
            image: false,
        }
    }

    fn op(pass: usize, reads: Vec<Touch>, writes: Vec<Touch>) -> OpTouches {
        OpTouches {
            pass,
            op: pass as u64 * 10,
            reads,
            writes,
        }
    }

    #[test]
    fn skipped_writer_blocks_reader_and_propagates() {
        let ops = vec![
            op(0, vec![], vec![r(0x1000, 0x100)]),
            op(1, vec![r(0x1080, 4)], vec![r(0x2000, 0x10)]),
            op(2, vec![r(0x2000, 4)], vec![]),
            op(3, vec![r(0x9000, 4)], vec![]),
        ];
        let m = upstream_missing(4, &ops, &[true, false, false, false]);
        assert_eq!(m[0], None);
        assert_eq!(m[1].as_ref().map(|x| x.from_pass), Some(0));
        assert_eq!(m[2].as_ref().map(|x| x.from_pass), Some(1));
        assert_eq!(m[3], None);
        assert_eq!(chain(2, &m), vec![2, 1, 0]);
    }

    #[test]
    fn rendered_writer_does_not_block() {
        let ops = vec![op(0, vec![], vec![r(0, 16)]), op(1, vec![r(0, 16)], vec![])];
        let m = upstream_missing(2, &ops, &[false, false]);
        assert!(m.iter().all(Option::is_none));
    }

    #[test]
    fn wildcards() {
        let img = Touch::Range {
            address: 0x5000,
            bytes: 64,
            image: true,
        };
        let ops = vec![
            op(0, vec![], vec![img]),
            op(1, vec![Touch::AllImages], vec![]),
            op(2, vec![r(0x5000, 4)], vec![]),
        ];
        let m = upstream_missing(3, &ops, &[true, false, false]);
        assert!(m[1].is_some());
        assert!(m[2].is_some());
        // A page-table write of a skipped pass reaches every later reader.
        let ops = vec![
            op(0, vec![], vec![Touch::AllMemory]),
            op(1, vec![r(0x77, 1)], vec![]),
        ];
        let m = upstream_missing(2, &ops, &[true, false]);
        assert!(m[1].is_some());
        // A buffer write does not reach an image-heap read.
        let ops = vec![
            op(0, vec![], vec![r(0x5000, 64)]),
            op(1, vec![Touch::AllImages], vec![]),
        ];
        assert!(upstream_missing(2, &ops, &[true, false])[1].is_none());
    }
}
