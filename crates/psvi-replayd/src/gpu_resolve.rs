//! GPU-dependent resolve on the run's own GPU output (`psvi-render-replay --gpu-resolve FILE`),
//! iteration-based as `PSVI_FP_GPU_RESOLVE` in psvi-firstpix: an op whose walk loads words an
//! earlier op of the window writes (descriptor tables, SRT words a shader builds in the frame)
//! cannot be resolved from the capture (its CPU memory holds older bytes; the frame end may hold
//! a later reuse). The first such op not covered by FILE is a deferral point: the run stops
//! before it (the open unit is flushed and waited for), reads those words back from the arena
//! (for that op and every later op whose newest earlier writer ran before it) and appends them
//! to FILE; the next run's drive walks those ops on them (instead of late memory).
//!
//! An op resolved on such words is judged by VALIDITY, not by the reference's bits (the replay's
//! `ReplayAssist`): a GPU-side allocator or count puts its descriptors elsewhere than in the
//! reference's run, which selects another pointer or another specialization of the same program
//! while both are valid. Those differences are reported (`<out>/own-words.txt`); a pointer that
//! is no mapped guest pointer on both sides
//! (`psvi_backend::render::assist::srt_pointer_mismatch_own_words`), an unresolved stage or an
//! unanswered heap acquisition still refuses. Ops NOT resolved on run words keep the comparison
//! with the reference (their words come from the capture: a difference means stale memory).
//!
//! FILE lines: `ordinal address value` (decimal, hex, hex), or `ordinal address -` for a word
//! that could not be read back (no arena extent, or its writer was refused: tainted).
//!
//! Upstream missing: an op that loads a word FILE records unreadable, or a word whose newest
//! writer does not run (refused up front, or in a pass a refusal keeps off the GPU, or itself
//! upstream missing), is refused at once instead of becoming a deferral point: no later run
//! could read anything but the same tainted words. So the deferral points are only ops whose
//! words a run can actually produce, and the iterations converge.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;

/// The words earlier runs read back, by oracle ordinal.
#[derive(Default, Debug)]
pub struct RunWords {
    /// (address, value) per op (the drive's `run_words`).
    pub words: HashMap<u64, Vec<(u64, u32)>>,
    /// (ordinal, address) recorded as unreadable.
    pub unreadable: HashSet<(u64, u64)>,
}

impl RunWords {
    /// Parses FILE text; malformed lines are ignored, a later value of a word replaces it.
    #[must_use]
    pub fn parse(text: &str) -> Self {
        let mut rw = Self::default();
        for l in text.lines() {
            let v: Vec<&str> = l.split_whitespace().collect();
            let [o, a, w] = v[..] else { continue };
            let (Ok(o), Ok(a)) = (o.parse::<u64>(), u64::from_str_radix(a, 16)) else {
                continue;
            };
            if w == "-" {
                rw.unreadable.insert((o, a));
                continue;
            }
            let Ok(w) = u32::from_str_radix(w, 16) else { continue };
            let e = rw.words.entry(o).or_default();
            match e.iter_mut().find(|x| x.0 == a) {
                Some(x) => x.1 = w,
                None => e.push((a, w)),
            }
        }
        rw
    }

    /// FILE's words (a missing file: none yet, the first iteration).
    pub fn load(path: &Path) -> std::io::Result<Self> {
        match std::fs::read_to_string(path) {
            Ok(t) => Ok(Self::parse(&t)),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Self::default()),
            Err(e) => Err(e),
        }
    }

    /// Whether word `addr` of op `ord` is in FILE (with a value or as unreadable).
    #[must_use]
    pub fn covers(&self, ord: u64, addr: u64) -> bool {
        self.unreadable.contains(&(ord, addr))
            || self.words.get(&ord).is_some_and(|w| w.iter().any(|x| x.0 == addr))
    }
}

/// One FILE line.
#[must_use]
pub fn line(ord: u64, addr: u64, value: Option<u32>) -> String {
    match value {
        Some(v) => format!("{ord} {addr:x} {v:x}\n"),
        None => format!("{ord} {addr:x} -\n"),
    }
}

/// One op of the window in execution order: what its final walks loaded (dword addresses) and
/// what it writes (guest ranges `[lo, hi)`).
pub struct OpIo<'a> {
    pub ordinal: u64,
    pub loads: &'a [u64],
    pub writes: Vec<(u64, u64)>,
    /// The op's pass (chain index): with atomic passes a refused op keeps its whole pass off
    /// the GPU.
    pub group: usize,
    /// Refused up front: nothing it writes reaches the arena (its outputs are not supplied
    /// from elsewhere).
    pub refused: bool,
    /// The refusal is only the comparison of a GPU-dependent walk over the CAPTURE's memory with
    /// the reference (module or SRT pointer; no run words yet). Such a walk read bytes that are
    /// not this run's: if one of its loads has a writer in the window, the op is a deferral
    /// point (its words are read back and the next run walks on them), not a refusal. Without
    /// that it could never get run words: refused ops ask for none.
    pub stale: bool,
}

/// The newest writer (execution index) of every guest byte so far: disjoint ranges.
#[derive(Default)]
struct Newest(BTreeMap<u64, (u64, usize)>);

impl Newest {
    fn write(&mut self, lo: u64, hi: u64, op: usize) {
        if hi <= lo {
            return;
        }
        let hit: Vec<(u64, (u64, usize))> = self
            .0
            .range(..hi)
            .rev()
            .take_while(|(_, (h, _))| *h > lo)
            .map(|(l, v)| (*l, *v))
            .collect();
        for (l, (h, w)) in hit {
            self.0.remove(&l);
            if l < lo {
                self.0.insert(l, (lo, w));
            }
            if h > hi {
                self.0.insert(hi, (h, w));
            }
        }
        self.0.insert(lo, (hi, op));
    }

    /// The newest writer of any byte of dword `a`.
    fn of(&self, a: u64) -> Option<usize> {
        // Disjoint and sorted: walking down from the dword's end, the first range ending at or
        // below `a` ends the search.
        self.0
            .range(..a + 4)
            .rev()
            .take_while(|(_, (h, _))| *h > a)
            .map(|(_, (_, w))| *w)
            .max()
    }
}

/// Words one op needs from this run's GPU: (execution index, ordinal, [(address, newest
/// earlier writer's execution index)]).
pub type Need = (usize, u64, Vec<(u64, usize)>);

/// The [`Need`]s of the window in execution order; `at` (execution index, ordinal) is the
/// first of them.
#[derive(Default, Debug)]
pub struct Deferral {
    pub at: Option<(usize, u64)>,
    pub needs: Vec<Need>,
    /// Upstream missing: ops whose walks load a word no run can supply (its newest writer does
    /// not run: refused, or in a pass a refusal keeps off the GPU; or FILE records it
    /// unreadable). (ordinal, reason). They are refused, not deferred: running again would
    /// read the same tainted words.
    pub missing: Vec<(u64, String)>,
    /// Ops of passes that do not run (atomic passes with a refused or upstream-missing op).
    pub not_run: usize,
    /// Ordinals of stale refusals ([`OpIo::stale`]) taken as needs instead.
    pub pending: Vec<u64>,
}

/// The newest earlier writer (ordinal) of every load of op `ord` (diagnostics: `--op-info`).
#[must_use]
pub fn load_writers(ops: &[OpIo<'_>], ord: u64) -> Vec<(u64, Option<u64>)> {
    let mut newest = Newest::default();
    for (i, op) in ops.iter().enumerate() {
        if op.ordinal == ord {
            return op.loads.iter().map(|&a| (a & !3, newest.of(a & !3).map(|j| ops[j].ordinal))).collect();
        }
        for &(lo, hi) in &op.writes {
            newest.write(lo, hi, i);
        }
    }
    Vec::new()
}

/// The ops whose walks load words an earlier op of the window writes and FILE does not cover.
/// `atomic`: a refused op keeps its whole pass (`OpIo::group`) off the GPU (the replay's pass
/// semantics), so everything the pass writes is missing for later readers.
#[must_use]
pub fn plan(ops: &[OpIo<'_>], have: &RunWords, atomic: bool) -> Deferral {
    plan_with(ops, have, atomic, false)
}

/// [`plan`]; `isolated`: every pass (`OpIo::group`) starts on the reference's memory (the
/// replay's `--isolate`: the golden bytes of the earlier passes replace the run's), so only
/// writers of the op's OWN pass make its words this run's (an earlier pass's words come from
/// the golden data, not from a read-back).
#[must_use]
pub fn plan_with(ops: &[OpIo<'_>], have: &RunWords, atomic: bool, isolated: bool) -> Deferral {
    let new_group = |i: usize| isolated && i > 0 && ops[i].group != ops[i - 1].group;
    let mut newest = Newest::default();
    let mut d = Deferral::default();
    let mut off = vec![false; ops.len()];
    // Stale refusals the run's own words can lift: a load FILE does not cover has a writer in
    // the window. They are planned as ops that run (a need, or upstream missing).
    let mut pending = vec![false; ops.len()];
    {
        let mut nw = Newest::default();
        for (i, op) in ops.iter().enumerate() {
            if new_group(i) {
                nw = Newest::default();
            }
            pending[i] = op.refused
                && op.stale
                && op.loads.iter().any(|&a| !have.covers(op.ordinal, a & !3) && nw.of(a & !3).is_some());
            for &(lo, hi) in &op.writes {
                nw.write(lo, hi, i);
            }
        }
    }
    let refused = |i: usize| ops[i].refused && !pending[i];
    // Passes refused up front (atomic): none of their ops runs.
    let skipped: HashSet<usize> =
        if atomic { (0..ops.len()).filter(|&i| refused(i)).map(|i| ops[i].group).collect() } else { HashSet::new() };
    let mut i = 0;
    while i < ops.len() {
        if new_group(i) {
            newest = Newest::default();
        }
        let op = &ops[i];
        if refused(i) || skipped.contains(&op.group) {
            off[i] = true;
        } else {
            // A load nothing can supply: an unreadable word of FILE, or a word whose newest
            // writer does not run.
            let why = op.loads.iter().find_map(|&a| {
                let a = a & !3;
                if have.unreadable.contains(&(op.ordinal, a)) {
                    return Some(format!("word {a:#x} unreadable in the run's words"));
                }
                newest
                    .of(a)
                    .filter(|&j| off[j])
                    .map(|j| format!("word {a:#x} written by op {}, which does not run", ops[j].ordinal))
            });
            if let Some(why) = why {
                off[i] = true;
                d.missing.push((op.ordinal, why));
                if atomic {
                    // The whole pass stays off the GPU: its earlier ops' needs go, its other
                    // ops do not run either.
                    let g = op.group;
                    let mut s = i;
                    while s > 0 && ops[s - 1].group == g {
                        s -= 1;
                    }
                    for x in &mut off[s..i] {
                        *x = true;
                    }
                    d.needs.retain(|n| n.0 < s);
                    d.pending.retain(|&o| ops[..s].iter().any(|x| x.ordinal == o));
                    d.at = d.needs.first().map(|n| (n.0, n.1));
                    for &(lo, hi) in &op.writes {
                        newest.write(lo, hi, i);
                    }
                    i += 1;
                    while i < ops.len() && ops[i].group == g {
                        off[i] = true;
                        for &(lo, hi) in &ops[i].writes {
                            newest.write(lo, hi, i);
                        }
                        i += 1;
                    }
                    continue;
                }
            } else {
                let mut nd: Vec<(u64, usize)> = Vec::new();
                for &a in op.loads {
                    let a = a & !3;
                    if have.covers(op.ordinal, a) || nd.iter().any(|x| x.0 == a) {
                        continue;
                    }
                    if let Some(j) = newest.of(a) {
                        nd.push((a, j));
                    }
                }
                if !nd.is_empty() {
                    if pending[i] {
                        d.pending.push(op.ordinal);
                    }
                    d.at.get_or_insert((i, op.ordinal));
                    d.needs.push((i, op.ordinal, nd));
                }
            }
        }
        for &(lo, hi) in &op.writes {
            newest.write(lo, hi, i);
        }
        i += 1;
    }
    d.not_run = off.iter().filter(|x| **x).count();
    d
}

impl Deferral {
    /// The words to read back when the run stops before `at`: (ordinal, address) of every need
    /// whose newest earlier writer ran before `at` (its bytes are final for that op).
    #[must_use]
    pub fn take(&self) -> Vec<(u64, u64)> {
        let Some((di, _)) = self.at else { return Vec::new() };
        self.needs
            .iter()
            .flat_map(|(_, o, nd)| nd.iter().filter(|x| x.1 < di).map(move |x| (*o, x.0)))
            .collect()
    }

    /// The deferral points the iterations stop at if the walks keep loading the same
    /// addresses (each stop covers what [`Self::take`] covers): an estimate of the runs needed.
    #[must_use]
    pub fn rounds(&self) -> Vec<u64> {
        let mut left: Vec<(usize, u64, Vec<usize>)> =
            self.needs.iter().map(|(i, o, nd)| (*i, *o, nd.iter().map(|x| x.1).collect())).collect();
        let mut out = Vec::new();
        while let Some(&(di, o, _)) = left.first() {
            out.push(o);
            for n in &mut left {
                n.2.retain(|&j| j >= di);
            }
            left.retain(|n| !n.2.is_empty());
        }
        out
    }
}

/// The three argument dwords of an indirect thread-dimension dispatch at `args` (thread counts
/// x, y, z; `DISPATCH_INITIATOR.USE_THREAD_DIMENSIONS`).
#[must_use]
pub fn thread_dim_words(args: u64) -> [u64; 3] {
    [args, args.wrapping_add(4), args.wrapping_add(8)]
}

/// The thread counts FILE holds for op `ord`'s arguments at `args` (all three words read back
/// with a value), else None.
#[must_use]
pub fn run_thread_dims(rw: &RunWords, ord: u64, args: u64) -> Option<[u32; 3]> {
    let w = rw.words.get(&ord)?;
    let v = thread_dim_words(args).map(|a| w.iter().find(|x| x.0 == a).map(|x| x.1));
    Some([v[0]?, v[1]?, v[2]?])
}

/// The direct dispatch the reference's command processor makes of an indirect thread-dimension
/// dispatch whose arguments read `dims` (graphicsRun.cpp DispatchIndirect -> DispatchDirect).
/// None for anything else.
#[must_use]
pub fn direct_thread_dispatch(op: &psvi_ir::Op, dims: [u32; 3]) -> Option<psvi_ir::Op> {
    match op {
        psvi_ir::Op::Dispatch(d)
            if d.initiator & (1 << 5) != 0 && !matches!(d.kind, psvi_ir::DispatchKind::Direct { .. }) =>
        {
            let mut d = *d;
            d.kind = psvi_ir::DispatchKind::Direct { x: dims[0], y: dims[1], z: dims[2] };
            Some(psvi_ir::Op::Dispatch(d))
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn op(ordinal: u64, loads: &'static [u64], writes: &[(u64, u64)]) -> OpIo<'static> {
        OpIo { ordinal, loads, writes: writes.to_vec(), group: 0, refused: false, stale: false }
    }

    #[test]
    fn isolated_passes_need_only_their_own_writers() {
        let mut a = op(1, &[], &[(0x100, 0x104)]);
        a.group = 0;
        let mut b = op(2, &[0x100], &[]);
        b.group = 1;
        let ops = [a, b];
        let have = RunWords::default();
        assert_eq!(plan(&ops, &have, true).at, Some((1, 2)));
        assert_eq!(plan_with(&ops, &have, true, true).at, None);
    }

    #[test]
    fn file_lines_round_trip() {
        let t = format!("{}{}{}junk\n", line(1870, 0x10885b128c, Some(0x1b58)), line(1870, 0x10885b1260, None), line(1870, 0x10885b128c, Some(7)));
        let rw = RunWords::parse(&t);
        assert_eq!(rw.words[&1870], vec![(0x10885b128c, 7)]);
        assert!(rw.covers(1870, 0x10885b1260));
        assert!(!rw.covers(1871, 0x10885b1260));
    }

    #[test]
    fn first_reader_of_a_window_write_is_the_deferral_point() {
        // Op 1863 writes the table op 1870 reads; op 1700 reads memory nobody in the window wrote.
        let ops = [
            op(1700, &[0x5000], &[]),
            op(1863, &[], &[(0x1000, 0x1100)]),
            op(1866, &[0x9000], &[]),
            op(1870, &[0x108c, 0x1062], &[(0x1080, 0x1090)]),
            op(1871, &[0x1084], &[]),
        ];
        let d = plan(&ops, &RunWords::default(), true);
        assert_eq!(d.at, Some((3, 1870)));
        // 1870's words (1863 wrote them); 1871's word was last written by 1870 itself: not yet.
        assert_eq!(d.take(), vec![(1870, 0x108c), (1870, 0x1060)]);
        assert_eq!(d.rounds(), vec![1870, 1871]);
        // With 1870 covered the next stop is 1871 (its writer 1870 ran).
        let rw = RunWords::parse(&(line(1870, 0x108c, Some(1)) + &line(1870, 0x1060, Some(2))));
        let d = plan(&ops, &rw, true);
        assert_eq!(d.at, Some((4, 1871)));
        assert_eq!(d.take(), vec![(1871, 0x1084)]);
    }

    #[test]
    fn newest_writer_splits_older_ranges() {
        let mut n = Newest::default();
        n.write(0x1000, 0x2000, 0);
        n.write(0x1400, 0x1800, 5);
        assert_eq!(n.of(0x1000), Some(0));
        assert_eq!(n.of(0x1400), Some(5));
        assert_eq!(n.of(0x17fc), Some(5));
        assert_eq!(n.of(0x1800), Some(0));
        assert_eq!(n.of(0x2000), None);
        // A write straddling both pieces.
        n.write(0x17fe, 0x1802, 7);
        assert_eq!(n.of(0x17fc), Some(7));
        assert_eq!(n.of(0x1800), Some(7));
        assert_eq!(n.of(0x1804), Some(0));
    }

    fn op_in(ordinal: u64, group: usize, refused: bool, loads: &'static [u64], writes: &[(u64, u64)]) -> OpIo<'static> {
        OpIo { ordinal, loads, writes: writes.to_vec(), group, refused, stale: false }
    }

    #[test]
    fn words_of_a_refused_writer_are_upstream_missing_not_deferred() {
        // Pass 0: op 10 refused (writes 0x1000..0x1100). Pass 1: op 20 loads its word, op 21
        // loads a word op 20 writes, op 22 loads a word of op 11 (pass 0, kept off with it).
        let ops = [
            op_in(10, 0, true, &[], &[(0x1000, 0x1100)]),
            op_in(11, 0, false, &[], &[(0x3000, 0x3100)]),
            op_in(20, 1, false, &[0x1010], &[(0x2000, 0x2100)]),
            op_in(21, 2, false, &[0x2010], &[]),
            op_in(22, 3, false, &[0x3010], &[]),
            op_in(23, 3, false, &[0x5000], &[(0x5000, 0x5004)]),
            op_in(24, 4, false, &[0x5000], &[]),
        ];
        let d = plan(&ops, &RunWords::default(), true);
        let m: Vec<u64> = d.missing.iter().map(|x| x.0).collect();
        // Op 24 reads op 23's word; op 23's pass is off (op 22 in it is missing): op 24 is
        // missing too. Nothing to defer: one run reaches the end of the window.
        assert_eq!(m, vec![20, 21, 22, 24]);
        assert!(d.missing[0].1.contains("op 10"), "{:?}", d.missing);
        assert!(d.missing[3].1.contains("op 23"), "{:?}", d.missing);
        assert_eq!(d.at, None);
        assert_eq!(d.not_run, 7);
    }

    #[test]
    fn unreadable_file_word_and_non_atomic_passes() {
        // FILE records op 5's word unreadable: op 5 is missing; without atomic passes op 6 of
        // the same pass still runs and its need on op 4 (running) is deferred.
        let ops = [
            op_in(4, 0, false, &[], &[(0x100, 0x200)]),
            op_in(5, 1, false, &[0x900], &[(0x900, 0x904)]),
            op_in(6, 1, false, &[0x104], &[]),
            op_in(7, 2, false, &[0x900], &[]),
        ];
        let rw = RunWords::parse(&line(5, 0x900, None));
        let d = plan(&ops, &rw, false);
        assert_eq!(d.missing.iter().map(|x| x.0).collect::<Vec<_>>(), vec![5, 7]);
        assert_eq!(d.at, Some((2, 6)));
        assert_eq!(d.take(), vec![(6, 0x104)]);
        // Atomic: op 5 keeps pass 1 off, op 6's need goes with it.
        let d = plan(&ops, &rw, true);
        assert_eq!(d.missing.iter().map(|x| x.0).collect::<Vec<_>>(), vec![5, 7]);
        assert_eq!(d.at, None);
    }

    #[test]
    fn stale_refusal_with_a_window_writer_is_a_deferral_point() {
        // run-06 pass 49: op 1888's walk over the capture's memory gives another module than
        // the reference's (refused), its SRT words are written by op 1700 of the same pass.
        // Op 1890 is stale too but loads nothing the window writes: it stays refused.
        let stale = |ordinal, group, loads: &'static [u64]| OpIo { ordinal, loads, writes: vec![(0x7000, 0x7100)], group, refused: true, stale: true };
        let ops = [
            op_in(1700, 0, false, &[], &[(0x1000, 0x1100)]),
            stale(1888, 0, &[0x1010, 0x9000]),
            op_in(1889, 0, false, &[0x7004], &[]),
            stale(1890, 1, &[0x9000]),
            op_in(1891, 1, false, &[0x1020], &[]),
        ];
        for atomic in [true, false] {
            let d = plan(&ops, &RunWords::default(), atomic);
            assert_eq!(d.at, Some((1, 1888)), "atomic {atomic}");
            assert_eq!(d.pending, vec![1888]);
            assert!(d.missing.is_empty(), "{:?}", d.missing);
            // Only 1888's word of the running writer; 1889 waits for 1888 itself.
            let mut want = vec![(1888, 0x1010)];
            if !atomic {
                want.push((1891, 0x1020));
            }
            assert_eq!(d.take(), want);
            // Pass 1 holds a refusal that stays: off when atomic (op 1891 with it).
            assert_eq!(d.not_run, if atomic { 2 } else { 1 });
        }
        // Not stale (refused for another reason, or on run words): as before, its pass is off.
        let mut plain = ops;
        plain[1].stale = false;
        let d = plan(&plain, &RunWords::default(), true);
        assert_eq!(d.at, None);
        assert!(d.pending.is_empty());
        assert_eq!(d.not_run, 5);
        // Words covered: nothing pending (the caller no longer refuses it either).
        let rw = RunWords::parse(&line(1888, 0x1010, Some(5)));
        let d = plan(&plain, &rw, false);
        assert!(d.pending.is_empty());
    }

    #[test]
    fn load_writers_names_the_newest_earlier_writer() {
        let ops = [op(1, &[], &[(0x100, 0x200)]), op(2, &[], &[(0x180, 0x190)]), op(3, &[0x104, 0x186, 0x300], &[(0x300, 0x304)])];
        assert_eq!(load_writers(&ops, 3), vec![(0x104, Some(1)), (0x184, Some(2)), (0x300, None)]);
    }

    #[test]
    fn nothing_written_in_the_window_defers_nothing() {
        let ops = [op(1, &[0x10, 0x20], &[]), op(2, &[0x30], &[(0x100, 0x200)])];
        let d = plan(&ops, &RunWords::default(), true);
        assert!(d.at.is_none());
        assert!(d.take().is_empty() && d.rounds().is_empty());
    }

    #[test]
    fn thread_dims_from_run_words() {
        let t = format!("{}{}{}", line(2248, 0x10a4641f00, Some(0x302)), line(2248, 0x10a4641f04, Some(1)), line(2248, 0x10a4641f08, Some(1)));
        let rw = RunWords::parse(&t);
        assert_eq!(run_thread_dims(&rw, 2248, 0x10a4641f00), Some([0x302, 1, 1]));
        assert_eq!(run_thread_dims(&rw, 2206, 0x10a4641f00), None);
        let half = RunWords::parse(&line(2248, 0x10a4641f00, Some(0x302)));
        assert_eq!(run_thread_dims(&half, 2248, 0x10a4641f00), None);
        let d = |kind, initiator| {
            psvi_ir::Op::Dispatch(psvi_ir::DispatchRecord {
                packet: 0,
                kind,
                initiator,
                snapshot: psvi_ir::SnapshotId(0),
                user_data: Default::default(),
            })
        };
        let ind = psvi_ir::DispatchKind::Indirect { base: 0x10a4641f00, offset: 0 };
        let got = direct_thread_dispatch(&d(ind, 0x61), [0x302, 1, 1]);
        assert!(matches!(got, Some(psvi_ir::Op::Dispatch(r)) if r.kind == psvi_ir::DispatchKind::Direct { x: 0x302, y: 1, z: 1 } && r.initiator == 0x61));
        // Group counts (bit 5 clear) stay indirect: the guard launches them.
        assert!(direct_thread_dispatch(&d(ind, 0x41), [1, 1, 1]).is_none());
    }
}
