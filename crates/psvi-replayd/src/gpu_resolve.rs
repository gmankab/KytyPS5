//! GPU-dependent resolve on the run's own GPU output (`psvi-render-replay --gpu-resolve FILE`),
//! iteration-based as `PSVI_FP_GPU_RESOLVE` in psvi-firstpix: an op whose walk loads words an
//! earlier op of the window writes (descriptor tables, SRT words a shader builds in the frame)
//! cannot be resolved from the capture (its CPU memory holds older bytes; the frame end may hold
//! a later reuse). The first such op not covered by FILE is a deferral point: the run stops
//! before it (the open unit is flushed and waited for), reads those words back from the arena
//! (for that op and every later op whose newest earlier writer ran before it) and appends them
//! to FILE; the next run's drive walks those ops on them (instead of late memory). The oracle
//! comparison and the descriptor / SRT guards stay on: an op that still mismatches is refused.
//!
//! FILE lines: `ordinal address value` (decimal, hex, hex), or `ordinal address -` for a word
//! that could not be read back (no arena extent, or its writer was refused: tainted). Those
//! count as covered (the op resolves as without the file), so every deferral makes progress.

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
}

/// The ops whose walks load words an earlier op of the window writes and FILE does not cover.
#[must_use]
pub fn plan(ops: &[OpIo<'_>], have: &RunWords) -> Deferral {
    let mut newest = Newest::default();
    let mut d = Deferral::default();
    for (i, op) in ops.iter().enumerate() {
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
            d.at.get_or_insert((i, op.ordinal));
            d.needs.push((i, op.ordinal, nd));
        }
        for &(lo, hi) in &op.writes {
            newest.write(lo, hi, i);
        }
    }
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

#[cfg(test)]
mod tests {
    use super::*;

    fn op(ordinal: u64, loads: &'static [u64], writes: &[(u64, u64)]) -> OpIo<'static> {
        OpIo { ordinal, loads, writes: writes.to_vec() }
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
        let d = plan(&ops, &RunWords::default());
        assert_eq!(d.at, Some((3, 1870)));
        // 1870's words (1863 wrote them); 1871's word was last written by 1870 itself: not yet.
        assert_eq!(d.take(), vec![(1870, 0x108c), (1870, 0x1060)]);
        assert_eq!(d.rounds(), vec![1870, 1871]);
        // With 1870 covered the next stop is 1871 (its writer 1870 ran).
        let rw = RunWords::parse(&(line(1870, 0x108c, Some(1)) + &line(1870, 0x1060, None)));
        let d = plan(&ops, &rw);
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

    #[test]
    fn nothing_written_in_the_window_defers_nothing() {
        let ops = [op(1, &[0x10, 0x20], &[]), op(2, &[0x30], &[(0x100, 0x200)])];
        let d = plan(&ops, &RunWords::default());
        assert!(d.at.is_none());
        assert!(d.take().is_empty() && d.rounds().is_empty());
    }
}
