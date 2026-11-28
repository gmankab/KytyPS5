//! Verification against the KytyPS5 oracle dump (PSVIORACLE format v1; see the README for the
//! fields used): per draw / dispatch, the packet address and the four raw register-file hashes
//! in execution order per queue; per boundary (REWIND passed, submission end), the hashes and
//! optionally the full register arrays.
//!
//! [`Verifier`] compares incrementally (any event source: the backend runs it in the loop over
//! a trace); [`verify_events`] and [`verify_capture`] drive it. With per-op hashes on, it
//! compares op by op and boundary by boundary, and for the first mismatching op a second scan
//! pass ([`rerun_for_diff`]) gives a
//! readable register diff: the registers the scan changed between the last matching op and the
//! mismatching one (where the divergence must be), with the oracle's values when a full
//! boundary dump lies in between.

use crate::capture::intake_events;
use crate::regfile::RegFile;
use crate::scan::{ScanConfig, ScanError, Scanner};
use psvi_capture::Capture;
use psvi_ir::{
    DispatchKind, DrawKind, IntakeEvent, Op, RegHashes, SegmentEnd, SegmentOutput, SegmentStart,
};
use psvi_pm4::regs::RegSpace;
use psvi_pm4::walk::CommandMemory;
use std::collections::{HashMap, VecDeque};
use std::fmt::Write as _;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

pub const OPS_RECORD: usize = 1024;
pub const SEGMENT_RECORD: usize = 80;
/// Full register arrays after a segment record: u32 cx[1024], sh[768], uc[16384], then u8
/// written flags in the same order.
pub const SEGMENT_FULL: usize = (1024 + 768 + 16384) * 5;

/// Segment record kinds.
pub const SEG_REWIND: u32 = 1;
pub const SEG_SUBMISSION_END: u32 = 2;

/// One op record (the fields the scan compares).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OracleOp {
    pub ordinal: u64,
    pub frame: u32,
    /// 0 graphics, n = compute queue index + 1 (KytyPS5's numbering).
    pub queue: u32,
    pub opcode: u8,
    pub kind: u8,
    pub status: u32,
    pub packet: u64,
    pub hashes: RegHashes,
}

/// One boundary record.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OracleSegment {
    pub seq: u64,
    pub next_op: u64,
    pub frame: u32,
    pub queue: u32,
    pub kind: u32,
    pub addr: u64,
    pub hashes: RegHashes,
    /// File offset of the full register arrays, if present.
    pub full_at: Option<u64>,
}

/// A loaded oracle dump directory.
#[derive(Clone, Debug)]
pub struct OracleDump {
    pub dir: PathBuf,
    pub ops: Vec<OracleOp>,
    pub segments: Vec<OracleSegment>,
}

fn u32_at(b: &[u8], o: usize) -> u32 {
    b.get(o..o + 4)
        .map_or(0, |s| u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn u64_at(b: &[u8], o: usize) -> u64 {
    b.get(o..o + 8).map_or(0, |s| {
        let mut a = [0u8; 8];
        a.copy_from_slice(s);
        u64::from_le_bytes(a)
    })
}

fn hashes_at(b: &[u8], o: usize) -> RegHashes {
    RegHashes {
        cx: u64_at(b, o),
        sh: u64_at(b, o + 8),
        uc: u64_at(b, o + 16),
        written: u64_at(b, o + 24),
    }
}

impl OracleDump {
    pub fn open(dir: impl AsRef<Path>) -> Result<Self, ScanError> {
        let dir = dir.as_ref().to_path_buf();
        let mut f = std::fs::File::open(dir.join("ops.bin"))?;
        let mut ops = Vec::new();
        let mut rec = vec![0u8; OPS_RECORD];
        loop {
            match f.read_exact(&mut rec) {
                Ok(()) => {}
                Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
                Err(e) => return Err(e.into()),
            }
            ops.push(OracleOp {
                ordinal: u64_at(&rec, 0x00),
                frame: u32_at(&rec, 0x08),
                queue: u32_at(&rec, 0x10),
                opcode: rec[0x14],
                kind: rec[0x15],
                status: u32_at(&rec, 0x18),
                packet: u64_at(&rec, 0x20),
                hashes: hashes_at(&rec, 0x40),
            });
        }
        let mut segments = Vec::new();
        if let Ok(mut f) = std::fs::File::open(dir.join("segments.bin")) {
            let len = f.metadata()?.len();
            let mut pos = 0u64;
            let mut rec = [0u8; SEGMENT_RECORD];
            while pos + SEGMENT_RECORD as u64 <= len {
                f.seek(SeekFrom::Start(pos))?;
                f.read_exact(&mut rec)?;
                let full = u32_at(&rec, 0x48) == 1;
                pos += SEGMENT_RECORD as u64;
                segments.push(OracleSegment {
                    seq: u64_at(&rec, 0x00),
                    next_op: u64_at(&rec, 0x08),
                    frame: u32_at(&rec, 0x10),
                    queue: u32_at(&rec, 0x18),
                    kind: u32_at(&rec, 0x1C),
                    addr: u64_at(&rec, 0x20),
                    hashes: hashes_at(&rec, 0x28),
                    full_at: full.then_some(pos),
                });
                if full {
                    pos += SEGMENT_FULL as u64;
                }
            }
        }
        Ok(Self { dir, ops, segments })
    }

    /// The full register arrays of a boundary record, as a register file.
    pub fn full_registers(&self, seg: &OracleSegment) -> Result<Option<RegFile>, ScanError> {
        let Some(at) = seg.full_at else {
            return Ok(None);
        };
        let mut f = std::fs::File::open(self.dir.join("segments.bin"))?;
        f.seek(SeekFrom::Start(at))?;
        let mut b = vec![0u8; SEGMENT_FULL];
        f.read_exact(&mut b)?;
        let mut rf = RegFile::new();
        let sizes = [1024usize, 768, 16384];
        let mut vat = 0usize;
        let mut wat = 4 * sizes.iter().sum::<usize>();
        for (s, &n) in sizes.iter().enumerate() {
            let space = RegSpace::ALL[s];
            for o in 0..n {
                let v = u32_at(&b, vat + 4 * o);
                if b[wat + o] != 0 {
                    rf.write_run(space, o as u32, &[v]);
                }
            }
            vat += 4 * n;
            wat += n;
        }
        Ok(Some(rf))
    }
}

/// The PM4 opcode of a draw / dispatch op.
pub fn opcode_of(op: &Op) -> Option<u8> {
    Some(match op {
        Op::Draw(d) => match d.kind {
            DrawKind::IndexAuto { .. } => 0x2D,
            DrawKind::Index { .. } => 0x27,
            DrawKind::IndexOffset { .. } => 0x35,
            DrawKind::Indirect { .. } => 0x24,
            DrawKind::IndexIndirect { .. } => 0x25,
        },
        Op::Dispatch(d) => match d.kind {
            DispatchKind::Direct { .. } => 0x15,
            _ => 0x16,
        },
        _ => return None,
    })
}

/// One register difference.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RegDiff {
    pub space: RegSpace,
    pub offset: u32,
    /// Value before (at the last matching op), the scan's value, and the oracle's value when
    /// known (`None`: not written / unknown).
    pub before: Option<u32>,
    pub scan: Option<u32>,
    pub oracle: Option<u32>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OpMismatch {
    /// Scan queue id and index of the op within that queue.
    pub queue: u32,
    pub nth: u64,
    pub oracle_ordinal: u64,
    pub frame: u32,
    pub scan_packet: Option<u64>,
    pub oracle_packet: Option<u64>,
    pub scan_opcode: Option<u8>,
    pub oracle_opcode: Option<u8>,
    /// Which hashes differ ("cx", "sh", "uc", "written"); empty for a stream divergence.
    pub spaces: Vec<&'static str>,
    pub diff: Vec<RegDiff>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SegmentMismatch {
    pub scan_segment: u32,
    pub queue: u32,
    pub end: SegmentEnd,
    pub oracle_seq: Option<u64>,
    pub spaces: Vec<&'static str>,
    pub diff: Vec<RegDiff>,
}

#[derive(Clone, Debug, Default)]
pub struct VerifyReport {
    pub ops_compared: u64,
    pub op_mismatches: u64,
    pub segments_compared: u64,
    pub segment_mismatches: u64,
    /// Oracle ops (resp. boundaries) the scan never matched.
    pub oracle_ops_unmatched: u64,
    pub segments_without_record: u64,
    /// Oracle queue -> scan queue.
    pub queue_map: Vec<(u32, u32)>,
    pub first_op: Option<OpMismatch>,
    pub first_segment: Option<SegmentMismatch>,
}

impl VerifyReport {
    pub fn ok(&self) -> bool {
        self.op_mismatches == 0 && self.segment_mismatches == 0 && self.oracle_ops_unmatched == 0
    }

    /// A readable summary.
    pub fn render(&self) -> String {
        let mut s = String::new();
        let _ = writeln!(
            s,
            "ops compared {}, mismatches {}, oracle ops unmatched {}; boundaries compared {}, mismatches {}, scan segments without a record {}",
            self.ops_compared,
            self.op_mismatches,
            self.oracle_ops_unmatched,
            self.segments_compared,
            self.segment_mismatches,
            self.segments_without_record
        );
        let _ = writeln!(s, "queue map (oracle -> scan): {:?}", self.queue_map);
        let diff = |s: &mut String, d: &[RegDiff]| {
            for r in d.iter().take(64) {
                let f = |v: Option<u32>| v.map_or("-".to_string(), |v| format!("{v:#010x}"));
                let _ = writeln!(
                    s,
                    "    {} {:#06x}: before {} scan {} oracle {}",
                    r.space.name(),
                    r.offset,
                    f(r.before),
                    f(r.scan),
                    f(r.oracle)
                );
            }
            if d.len() > 64 {
                let _ = writeln!(s, "    ... {} more", d.len() - 64);
            }
        };
        if let Some(m) = &self.first_op {
            let _ = writeln!(
                s,
                "first op mismatch: queue {:#x} op #{} (oracle ordinal {}, frame {}): packet scan {:x?} oracle {:x?}, opcode scan {:x?} oracle {:x?}, differing hashes {:?}",
                m.queue,
                m.nth,
                m.oracle_ordinal,
                m.frame,
                m.scan_packet,
                m.oracle_packet,
                m.scan_opcode,
                m.oracle_opcode,
                m.spaces
            );
            diff(&mut s, &m.diff);
        }
        if let Some(m) = &self.first_segment {
            let _ = writeln!(
                s,
                "first boundary mismatch: scan segment {} queue {:#x} {:?} (oracle seq {:?}), differing hashes {:?}",
                m.scan_segment, m.queue, m.end, m.oracle_seq, m.spaces
            );
            diff(&mut s, &m.diff);
        }
        s
    }
}

fn differing(a: &RegHashes, b: &RegHashes) -> Vec<&'static str> {
    let mut v = Vec::new();
    if a.cx != b.cx {
        v.push("cx");
    }
    if a.sh != b.sh {
        v.push("sh");
    }
    if a.uc != b.uc {
        v.push("uc");
    }
    if a.written != b.written {
        v.push("written");
    }
    v
}

fn space_name(s: RegSpace) -> &'static str {
    match s {
        RegSpace::Context => "cx",
        RegSpace::Sh => "sh",
        RegSpace::Uconfig => "uc",
    }
}

/// Registers that differ between two files (restricted to `spaces` if not empty).
pub fn file_diff(
    before: &RegFile,
    after: &RegFile,
    oracle: Option<&RegFile>,
    spaces: &[&str],
) -> Vec<RegDiff> {
    let mut out = Vec::new();
    for space in RegSpace::ALL {
        if !spaces.is_empty()
            && !spaces.contains(&space_name(space))
            && !spaces.contains(&"written")
        {
            continue;
        }
        for o in 0..space.size() as u32 {
            let get = |f: &RegFile| f.is_written(space, o).then(|| f.get(space, o));
            let (b, a) = (get(before), get(after));
            let orc = oracle.map(get);
            let changed = b != a;
            let vs_oracle = orc.is_some_and(|x| x != a);
            if changed || vs_oracle {
                out.push(RegDiff {
                    space,
                    offset: o,
                    before: b,
                    scan: a,
                    oracle: orc.flatten(),
                });
            }
        }
    }
    out
}

struct QueueCursor {
    oracle_queue: u32,
    next: usize,
}

/// Incremental comparison of scan output with an oracle dump. Feed it every segment the scan
/// emits ([`Self::segment`]) and call [`Self::after_event`] after each intake event; then
/// [`Self::report`]. Independent of where events and memory come from (a capture, a trace, a
/// live host), so the backend runs it in the loop. The scan must run with
/// `ScanConfig::hash_every_op` on.
pub struct Verifier {
    oracle: OracleDump,
    /// Oracle op indexes per oracle queue, in order.
    by_queue: HashMap<u32, Vec<usize>>,
    /// Boundary record indexes keyed by (kind, address), in order.
    boundaries: HashMap<(u32, u64), VecDeque<usize>>,
    cursors: HashMap<u32, QueueCursor>,
    nth: HashMap<u32, u64>,
    /// Start address of each queue's current submission (SUBMISSION_END records carry it).
    submission: HashMap<u32, u64>,
    pending_seg_diff: Option<(u32, Option<RegFile>)>,
    rep: VerifyReport,
    op_diff_done: bool,
}

impl Verifier {
    pub fn new(oracle: OracleDump) -> Self {
        let mut by_queue: HashMap<u32, Vec<usize>> = HashMap::new();
        for (i, op) in oracle.ops.iter().enumerate() {
            by_queue.entry(op.queue).or_default().push(i);
        }
        let mut boundaries: HashMap<(u32, u64), VecDeque<usize>> = HashMap::new();
        for (i, s) in oracle.segments.iter().enumerate() {
            if s.kind == SEG_REWIND || s.kind == SEG_SUBMISSION_END {
                boundaries.entry((s.kind, s.addr)).or_default().push_back(i);
            }
        }
        Self {
            oracle,
            by_queue,
            boundaries,
            cursors: HashMap::new(),
            nth: HashMap::new(),
            submission: HashMap::new(),
            pending_seg_diff: None,
            rep: VerifyReport::default(),
            op_diff_done: false,
        }
    }

    pub fn oracle(&self) -> &OracleDump {
        &self.oracle
    }

    /// Compares one segment's per-op hashes and its boundary hashes.
    pub fn segment(&mut self, out: &SegmentOutput) {
        let q = out.segment.queue;
        if matches!(
            out.segment.start,
            Some(SegmentStart::Submit | SegmentStart::Queued)
        ) && let Some(s) = out.segment.spans.first()
        {
            self.submission.insert(q, s.addr);
        }
        let ops = &self.oracle.ops;
        let rep = &mut self.rep;
        for h in &out.verify.op_hashes {
            let op = &out.ops[h.op as usize];
            let n = self.nth.entry(q).or_default();
            let my_n = *n;
            *n += 1;
            let packet = op.packet();
            if !self.cursors.contains_key(&q) {
                // Map the oracle queue whose first op is this packet.
                let taken: Vec<u32> = self.cursors.values().map(|c| c.oracle_queue).collect();
                let found = self
                    .by_queue
                    .iter()
                    .filter(|(oq, idx)| {
                        !taken.contains(oq) && idx.first().is_some_and(|&i| ops[i].packet == packet)
                    })
                    .map(|(oq, _)| *oq)
                    .min();
                if let Some(oq) = found {
                    self.cursors.insert(
                        q,
                        QueueCursor {
                            oracle_queue: oq,
                            next: 0,
                        },
                    );
                    rep.queue_map.push((oq, q));
                }
            }
            let Some(c) = self.cursors.get_mut(&q) else {
                rep.op_mismatches += 1;
                if rep.first_op.is_none() {
                    rep.first_op = Some(OpMismatch {
                        queue: q,
                        nth: my_n,
                        oracle_ordinal: u64::MAX,
                        frame: 0,
                        scan_packet: Some(packet),
                        oracle_packet: None,
                        scan_opcode: opcode_of(op),
                        oracle_opcode: None,
                        spaces: Vec::new(),
                        diff: Vec::new(),
                    });
                }
                continue;
            };
            let o = self.by_queue[&c.oracle_queue].get(c.next).map(|&i| &ops[i]);
            c.next += 1;
            rep.ops_compared += 1;
            let (same_stream, spaces) = match o {
                Some(o) => (
                    o.packet == packet && Some(o.opcode) == opcode_of(op),
                    differing(&h.hashes, &o.hashes),
                ),
                None => (false, Vec::new()),
            };
            if !same_stream || !spaces.is_empty() {
                rep.op_mismatches += 1;
                if rep.first_op.is_none() {
                    rep.first_op = Some(OpMismatch {
                        queue: q,
                        nth: my_n,
                        oracle_ordinal: o.map_or(u64::MAX, |o| o.ordinal),
                        frame: o.map_or(0, |o| o.frame),
                        scan_packet: Some(packet),
                        oracle_packet: o.map(|o| o.packet),
                        scan_opcode: opcode_of(op),
                        oracle_opcode: o.map(|o| o.opcode),
                        spaces,
                        diff: Vec::new(),
                    });
                }
            }
        }
        // Boundary.
        let key = match out.segment.end {
            Some(SegmentEnd::Suspended { rewind }) => Some((SEG_REWIND, rewind)),
            Some(SegmentEnd::Done) => self.submission.get(&q).map(|a| (SEG_SUBMISSION_END, *a)),
            _ => None,
        };
        let rec = key
            .and_then(|k| self.boundaries.get_mut(&k))
            .and_then(|d| d.pop_front())
            .map(|i| self.oracle.segments[i]);
        match rec {
            Some(r) => {
                rep.segments_compared += 1;
                let spaces = differing(&out.verify.reg_hashes_after, &r.hashes);
                if !spaces.is_empty() {
                    rep.segment_mismatches += 1;
                    if rep.first_segment.is_none() {
                        rep.first_segment = Some(SegmentMismatch {
                            scan_segment: out.segment.seq,
                            queue: q,
                            end: out.segment.end.unwrap_or(SegmentEnd::Done),
                            oracle_seq: Some(r.seq),
                            spaces,
                            diff: Vec::new(),
                        });
                        self.pending_seg_diff =
                            Some((q, self.oracle.full_registers(&r).ok().flatten()));
                    }
                }
            }
            None => rep.segments_without_record += 1,
        }
    }

    /// Call after each intake event: the register file right after the first mismatching
    /// boundary (the event's last segment) gives that boundary's register diff.
    pub fn after_event(&mut self, scanner: &Scanner) {
        if let Some((q, orc)) = self.pending_seg_diff.take()
            && let (Some(m), Some(mine)) =
                (self.rep.first_segment.as_mut(), scanner.register_file(q))
        {
            let empty = RegFile::new();
            m.diff = match &orc {
                Some(o) => file_diff(o, mine, Some(o), &[])
                    .into_iter()
                    .filter(|d| d.scan != d.oracle)
                    .collect(),
                None => file_diff(&empty, mine, None, &m.spaces),
            };
        }
    }

    /// The op (scan queue, n-th draw / dispatch of that queue) whose register files a second
    /// scan pass must capture for the readable diff of the first op mismatch, if one is
    /// still needed. See [`Self::fill_op_diff`] and [`rerun_for_diff`].
    pub fn diff_request(&self) -> Option<(u32, u64)> {
        let m = self.rep.first_op.as_ref()?;
        (!self.op_diff_done && !m.spaces.is_empty()).then_some((m.queue, m.nth))
    }

    /// Fills the first op mismatch's register diff from the scan's register files at the
    /// mismatching op (`at`) and at the op before it on the same queue (`before`; `None`
    /// for the queue's first op), with oracle values where a full boundary dump precedes it.
    pub fn fill_op_diff(&mut self, before: Option<&RegFile>, at: &RegFile) {
        self.op_diff_done = true;
        let Some(m) = self.rep.first_op.as_mut() else {
            return;
        };
        let oq = self
            .rep
            .queue_map
            .iter()
            .find(|(_, sq)| *sq == m.queue)
            .map(|(oq, _)| *oq);
        let boundary =
            self.oracle.segments.iter().rev().find(|b| {
                Some(b.queue) == oq && b.next_op <= m.oracle_ordinal && b.full_at.is_some()
            });
        let orc = boundary.and_then(|b| self.oracle.full_registers(b).ok().flatten());
        let empty = RegFile::new();
        m.diff = file_diff(before.unwrap_or(&empty), at, None, &m.spaces);
        if let Some(o) = &orc {
            for d in &mut m.diff {
                d.oracle = o
                    .is_written(d.space, d.offset)
                    .then(|| o.get(d.space, d.offset));
            }
        }
    }

    /// The report so far (oracle ops not reached yet count as unmatched).
    pub fn report(&self) -> VerifyReport {
        let mut rep = self.rep.clone();
        rep.oracle_ops_unmatched = self
            .by_queue
            .iter()
            .map(|(oq, ops)| {
                let used = self
                    .cursors
                    .values()
                    .find(|c| c.oracle_queue == *oq)
                    .map_or(0, |c| c.next);
                ops.len().saturating_sub(used) as u64
            })
            .sum();
        rep
    }
}

/// Re-runs the scan over `events` (memory per event from `mem_for`) until the `nth` draw /
/// dispatch of `queue`, and returns the register files at the op before it (if `nth > 0`)
/// and at it. Feeds [`Verifier::fill_op_diff`].
pub fn rerun_for_diff<M: CommandMemory>(
    cfg: &ScanConfig,
    events: &[IntakeEvent],
    mut mem_for: impl FnMut(&IntakeEvent) -> M,
    queue: u32,
    nth: u64,
) -> Result<(Option<RegFile>, Option<RegFile>), ScanError> {
    let mut cfg = cfg.clone();
    cfg.raw_shadow = true;
    let mut s = Scanner::new(cfg);
    s.capture_at(queue, nth);
    if nth > 0 {
        s.capture_at(queue, nth - 1);
    }
    for ev in events.iter().filter(|e| e.exposes_commands()) {
        let mem = mem_for(ev);
        s.on_event(ev, &mem, &mut |_: &SegmentOutput| {})?;
        if s.captured(queue, nth).is_some() {
            break;
        }
    }
    let before = if nth > 0 {
        s.captured(queue, nth - 1).cloned()
    } else {
        None
    };
    Ok((before, s.captured(queue, nth).cloned()))
}

/// Runs the scan over `events` (guest memory per event from `mem_for`) and compares it with
/// an oracle dump, including the readable diff of the first mismatch. Every verification output
/// (op hashes, raw shadow, ...) is forced on.
pub fn verify_events<M: CommandMemory>(
    events: &[IntakeEvent],
    mut mem_for: impl FnMut(&IntakeEvent) -> M,
    oracle: OracleDump,
    cfg: &ScanConfig,
) -> Result<VerifyReport, ScanError> {
    let cfg = cfg.clone().with_verify();
    let mut v = Verifier::new(oracle);
    let mut scanner = Scanner::new(cfg.clone());
    for ev in events {
        let mem = mem_for(ev);
        scanner.on_event(ev, &mem, &mut |out: &SegmentOutput| v.segment(out))?;
        v.after_event(&scanner);
    }
    if let Some((q, n)) = v.diff_request() {
        let (before, at) = rerun_for_diff(&cfg, events, &mut mem_for, q, n)?;
        if let Some(at) = at {
            v.fill_op_diff(before.as_ref(), &at);
        }
    }
    Ok(v.report())
}

/// Compares the scan of `cap` with an oracle dump. Verification outputs are forced on.
pub fn verify_capture(
    cap: &Capture,
    oracle: &OracleDump,
    cfg: &ScanConfig,
) -> Result<VerifyReport, ScanError> {
    let events = intake_events(cap)?;
    verify_events(&events, |ev| cap.memory_at(ev.origin), oracle.clone(), cfg)
}
