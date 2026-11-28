//! KytyPS5 capture -> PSVI trace.
//!
//! 1. **Events.** Every non-memory call record becomes one event, in record order (the global
//!    sequence). Memory records become deltas applied from the next event on, which is exactly
//!    the capture's semantics (`memory_at(call)` includes all memory records before `call`).
//! 2. **Walk.** Each submit is walked with the PM4 walker on the capture's memory as of that
//!    call; a walk suspends at an unreleased REWIND. A release of that REWIND gets the exposed
//!    range `[rewind, end of its buffer)` and is walked from there, exactly as the backend will.
//!    Reads go through a recording wrapper: every page the walk reads is referenced. The walk
//!    also reads what the scan stage needs beyond the packets: indirect register tables
//!    (SET_*_REG_INDIRECT) and the indirect argument records of draws and dispatches.
//! 3. **Pages.** `walked`: the recorded pages. `all-nonzero`: every non-zero page of the
//!    snapshot plus every page a memory record writes (and its physical aliases).
//! 4. **Deltas.** For every group of memory records before an event and every referenced page
//!    whose physical page they wrote: the page's full content after the group.
//!
//! Pages can be added to a finished trace later with [`add_pages`] (e.g. the misses a replay
//! logged in "record reads" mode).

use crate::format::{self, FrameEntry, PAGE_BYTES, header_flags, kind};
use crate::reader::EventRecord;
use crate::writer::{SectionInput, TraceWriter, WriteStats};
use crate::{Error, Result, Trace};
use psvi_capture::format::iter_pages;
use psvi_capture::{Call, CallKind, Capture, GuestMemory};
use psvi_pm4::{
    BufferKind, CommandMemory, DecodeOptions, Decoded, DispatchArgs, Flow, MemFault, Packet,
    PacketCtx, Visitor, WalkEnd, Walker,
};
use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::path::Path;
use std::time::{Duration, Instant};

/// Event flag bits (same values as `psvi_host::event_flags`).
pub mod flags {
    pub const RANGE_KNOWN: u32 = 1;
    pub const ORPHAN_RELEASE: u32 = 2;
    pub const WALK_INCOMPLETE: u32 = 4;
    pub const SUSPENDED_IN_CALL: u32 = 8;
}

/// Source kind recorded in the header.
pub const SOURCE_KYTY_CAPTURE: u32 = 1;

const PHYS_TAG: u64 = 1 << 63;

/// Which pages go into the trace.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PageMode {
    /// Pages the command walk read (packets, indirect register tables, indirect args).
    Walked,
    /// Every non-zero page of the capture plus every page the CPU wrote.
    AllNonzero,
}

impl PageMode {
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "walked" => Some(Self::Walked),
            "all-nonzero" => Some(Self::AllNonzero),
            _ => None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct ConvertOptions {
    pub pages: PageMode,
    pub threads: usize,
    /// Copy the capture's reference image into `golden`.
    pub golden: bool,
}

impl Default for ConvertOptions {
    fn default() -> Self {
        Self {
            pages: PageMode::Walked,
            threads: std::thread::available_parallelism()
                .map_or(4, |n| n.get())
                .min(8),
            golden: true,
        }
    }
}

/// What the conversion did.
#[derive(Clone, Debug, Default)]
pub struct ConvertReport {
    pub events: u64,
    pub walked_events: u64,
    pub packets: u64,
    pub orphan_releases: u64,
    pub incomplete_walks: u64,
    pub suspended_in_call: u64,
    /// Reads during the walk that failed (not in the capture).
    pub walk_read_faults: u64,
    pub walked_pages: u64,
    pub delta_groups: u64,
    pub golden: bool,
    pub stats: WriteStats,
    pub t_events: Duration,
    pub t_walk: Duration,
    pub t_pages: Duration,
    pub t_deltas: Duration,
    pub t_finish: Duration,
}

/// Guest memory wrapper that records every page read successfully.
struct RecordingMemory<'a> {
    mem: GuestMemory<'a>,
    pages: RefCell<HashSet<u64>>,
    faults: Cell<u64>,
}

impl CommandMemory for RecordingMemory<'_> {
    fn read_dwords(&self, addr: u64, out: &mut [u32]) -> std::result::Result<(), MemFault> {
        match self.mem.read_dwords(addr, out) {
            Ok(()) => {
                let end = addr.saturating_add(out.len() as u64 * 4);
                let mut p = addr & !(PAGE_BYTES - 1);
                let mut set = self.pages.borrow_mut();
                while p < end {
                    set.insert(p);
                    p += PAGE_BYTES;
                }
                Ok(())
            }
            Err(e) => {
                self.faults.set(self.faults.get() + 1);
                let addr = match e {
                    psvi_capture::MemError::Unmapped { addr } => addr,
                    _ => addr,
                };
                Err(MemFault { addr })
            }
        }
    }
}

/// Walk visitor: tracks buffers (to find the exposed range at a suspension) and reads the
/// side tables the scan stage needs.
struct WalkRec<'m, 'a> {
    mem: &'m RecordingMemory<'a>,
    stack: Vec<(u64, u32)>,
    bases: BTreeMap<u32, u64>,
    first_target: Option<u64>,
    scratch: Vec<u32>,
}

impl WalkRec<'_, '_> {
    fn touch(&mut self, addr: u64, dwords: usize) {
        self.scratch.clear();
        self.scratch.resize(dwords, 0);
        let _ = self.mem.read_dwords(addr, &mut self.scratch);
    }
}

impl Visitor for WalkRec<'_, '_> {
    fn packet(&mut self, ctx: &PacketCtx, d: &Decoded<'_>) -> Flow {
        if self.stack.len() > ctx.depth + 1 {
            self.stack.truncate(ctx.depth + 1);
        }
        match d.packet {
            Packet::SetRegIndirect { table, count, .. } => self.touch(table, count as usize * 2),
            Packet::SetBase { index, address, .. } => {
                self.bases.insert(index, address);
            }
            Packet::DrawIndirect { data_offset, .. }
            | Packet::DrawIndirectMulti { data_offset, .. } => {
                let bases: Vec<u64> = self.bases.values().copied().collect();
                for b in bases {
                    self.touch(b.wrapping_add(u64::from(data_offset)), 5);
                }
            }
            Packet::DispatchIndirect { args, .. } => match args {
                DispatchArgs::Address(a) => self.touch(a, 3),
                DispatchArgs::Offset(o) => {
                    let bases: Vec<u64> = self.bases.values().copied().collect();
                    for b in bases {
                        self.touch(b.wrapping_add(u64::from(o)), 3);
                    }
                }
            },
            Packet::IndirectBuffer {
                address,
                chain: true,
                ..
            } if self.first_target.is_none() => {
                self.first_target = Some(address);
            }
            _ => {}
        }
        Flow::Continue
    }

    fn buffer(&mut self, kind: BufferKind, address: u64, dwords: u32, depth: usize) {
        match kind {
            BufferKind::Start => {
                self.stack.clear();
                self.stack.push((address, dwords));
            }
            BufferKind::Call => {
                self.stack.truncate(depth);
                self.stack.push((address, dwords));
            }
            BufferKind::Chain | BufferKind::Branch => {
                self.stack.truncate(depth + 1);
                if let Some(top) = self.stack.last_mut() {
                    *top = (address, dwords);
                } else {
                    self.stack.push((address, dwords));
                }
            }
        }
    }
}

/// Outcome of one walk.
struct WalkOut {
    end: WalkEnd,
    packets: u64,
    /// For a suspension: (rewind address, end of its buffer, depth > 0).
    suspended: Option<(u64, u64, bool)>,
    first_target: Option<u64>,
}

fn walk_once(
    walker: &mut Walker,
    mem: &RecordingMemory<'_>,
    start: u64,
    dwords: u32,
    compute: bool,
) -> WalkOut {
    walker.opts = DecodeOptions {
        compute_queue: compute,
    };
    let mut v = WalkRec {
        mem,
        stack: Vec::new(),
        bases: BTreeMap::new(),
        first_target: None,
        scratch: Vec::new(),
    };
    let s = walker.walk(mem, start, dwords, &mut v);
    let suspended = match s.end {
        WalkEnd::Suspended { rewind } => {
            let pos = v
                .stack
                .iter()
                .rposition(|&(b, dw)| rewind >= b && rewind < b + u64::from(dw) * 4);
            pos.map(|i| {
                let (b, dw) = v.stack[i];
                (rewind, b + u64::from(dw) * 4, i > 0)
            })
        }
        _ => None,
    };
    WalkOut {
        end: s.end,
        packets: s.packets,
        suspended,
        first_target: v.first_target,
    }
}

/// The capture's page key: physical pages are identified by physical offset (aliases share
/// writes), others by guest address. Mirrors psvi-capture's internal key.
fn page_key(cap: &Capture, page: u64) -> u64 {
    if let Some(r) = cap.range_of(page)
        && r.kind.is_physical()
    {
        let phys = r.offset.wrapping_add(page - r.start);
        if phys % PAGE_BYTES == 0 && phys < PHYS_TAG {
            return PHYS_TAG | phys;
        }
    }
    page
}

/// Physical ranges sorted by offset, with prefix-max of their ends, to find every guest page
/// mapping a physical page.
struct AliasIndex {
    /// (offset, end offset, guest start)
    ranges: Vec<(u64, u64, u64)>,
    max_end: Vec<u64>,
}

impl AliasIndex {
    fn new(cap: &Capture) -> Self {
        let mut ranges: Vec<(u64, u64, u64)> = cap
            .ranges()
            .iter()
            .filter(|r| r.kind.is_physical() && r.size > 0)
            .map(|r| (r.offset, r.offset.saturating_add(r.size), r.start))
            .collect();
        ranges.sort_unstable();
        let mut m = 0;
        let max_end = ranges
            .iter()
            .map(|r| {
                m = m.max(r.1);
                m
            })
            .collect();
        Self { ranges, max_end }
    }

    /// Guest pages that map the page behind `key` (just `key` for non-physical keys).
    fn guests(&self, key: u64, out: &mut Vec<u64>) {
        out.clear();
        if key & PHYS_TAG == 0 {
            out.push(key);
            return;
        }
        let phys = key & !PHYS_TAG;
        let mut i = self.ranges.partition_point(|r| r.0 <= phys);
        while i > 0 {
            i -= 1;
            if self.max_end[i] <= phys {
                break;
            }
            let (o, e, s) = self.ranges[i];
            if phys < e {
                out.push(s + (phys - o));
            }
        }
        out.sort_unstable();
        out.dedup();
    }
}

/// Memory records grouped by the event they precede: (seq, calls).
fn delta_groups(cap: &Capture, call_seq: &dyn Fn(u32) -> u64) -> Vec<(u64, Vec<u32>)> {
    let mut groups: Vec<(u64, Vec<u32>)> = Vec::new();
    for i in 0..cap.num_calls() {
        if cap.call_kind(i) != Some(CallKind::Memory) {
            continue;
        }
        let seq = call_seq(i);
        match groups.last_mut() {
            Some((s, calls)) if *s == seq => calls.push(i),
            _ => groups.push((seq, vec![i])),
        }
    }
    groups
}

/// Keys of the pages a group of memory records wrote.
fn written_keys(cap: &Capture, calls: &[u32]) -> Result<BTreeSet<u64>> {
    let mut keys = BTreeSet::new();
    for &c in calls {
        let rec = cap.call(c).map_err(|e| Error::Capture(e.to_string()))?;
        let blob = rec.blob().map_err(|e| Error::Capture(e.to_string()))?;
        for p in iter_pages(&blob) {
            let p = p.map_err(|e| Error::Capture(e.to_string()))?;
            if p.data.is_empty() {
                continue;
            }
            let end = p.address.saturating_add(p.data.len() as u64);
            let mut pg = p.address & !(PAGE_BYTES - 1);
            while pg < end {
                keys.insert(page_key(cap, pg));
                pg += PAGE_BYTES;
            }
        }
    }
    Ok(keys)
}

fn read_page(mem: &GuestMemory<'_>, page: u64, buf: &mut [u8]) -> bool {
    mem.read(page, buf).is_ok()
}

/// Emits deltas for `targets` (key -> guest pages in the trace).
fn emit_deltas(
    cap: &Capture,
    groups: &[(u64, Vec<u32>)],
    targets: &HashMap<u64, Vec<u64>>,
    w: &mut TraceWriter,
) -> Result<u64> {
    let mut n = 0u64;
    let mut buf = vec![0u8; PAGE_BYTES as usize];
    for (seq, calls) in groups {
        let keys = written_keys(cap, calls)?;
        let last = *calls.last().unwrap_or(&0);
        let mem = cap.memory_at(last);
        for k in keys {
            let Some(pages) = targets.get(&k) else {
                continue;
            };
            for &p in pages {
                if !read_page(&mem, p, &mut buf) {
                    continue;
                }
                w.add_delta(p, *seq, &buf)?;
                n += 1;
            }
        }
    }
    Ok(n)
}

fn key_targets(cap: &Capture, pages: impl Iterator<Item = u64>) -> HashMap<u64, Vec<u64>> {
    let mut m: HashMap<u64, Vec<u64>> = HashMap::new();
    for p in pages {
        m.entry(page_key(cap, p)).or_default().push(p);
    }
    m
}

/// Converts `cap` into a new trace directory `out` (must not exist or be empty).
pub fn convert(cap: &Capture, out: &Path, opts: &ConvertOptions) -> Result<ConvertReport> {
    let mut rep = ConvertReport::default();
    let mut w = TraceWriter::create(out)?;
    w.set_source_kind(SOURCE_KYTY_CAPTURE);
    w.set_flags(match opts.pages {
        PageMode::Walked => header_flags::PAGES_WALKED,
        PageMode::AllNonzero => header_flags::PAGES_ALL_NONZERO,
    });

    // 1. Events.
    let t = Instant::now();
    let frames = cap.frames().to_vec();
    let frame_of = |call: u32| {
        frames
            .iter()
            .find(|f| call >= f.first_call && call < f.end_call)
            .map_or(u32::MAX, |f| f.index)
    };
    let mut call_of_event: Vec<u32> = Vec::new();
    for i in 0..cap.num_calls() {
        let rec = cap.call(i).map_err(|e| Error::Capture(e.to_string()))?;
        let mut e = EventRecord {
            source: i,
            frame: frame_of(i),
            time_ns: rec.header.time_ns,
            ..Default::default()
        };
        match rec.call() {
            Call::Memory { .. } => continue,
            Call::Submit {
                queue,
                address,
                dwords,
            } => {
                e.kind = if queue == 0 {
                    kind::SUBMIT
                } else {
                    kind::COMPUTE_SUBMIT
                };
                e.queue = queue as u16;
                e.addr = address;
                e.dwords = u64::from(dwords);
            }
            Call::ReleaseRewind { rewind } => {
                e.kind = kind::RELEASE;
                e.addr = rewind;
            }
            Call::SuspendPoint => e.kind = kind::SUSPEND_POINT,
            Call::VideoOut { kind: _, args: _ } => {
                e.kind = kind::VIDEO_OUT;
                let a = rec.args();
                e.aux = a.get(0).unwrap_or(0) as u64;
                e.payload = a.iter().flat_map(|v| v.to_le_bytes()).collect();
            }
            Call::FrameEnd { flip } => {
                e.kind = kind::FLIP;
                e.aux = flip;
            }
            Call::Start { flip } => {
                e.kind = kind::START;
                e.aux = flip;
            }
            Call::End => e.kind = kind::END,
            Call::Shader(s) => {
                e.kind = kind::SHADER;
                e.addr = s.address;
                e.queue = s.shader_type as u16;
                e.aux = u64::from(s.code_size_bytes);
                e.payload = rec.args().iter().flat_map(|v| v.to_le_bytes()).collect();
            }
            Call::Other { kind: k, .. } => {
                e.kind = 0x100 | (k.raw() as u16 & 0xff);
                e.payload = rec.args().iter().flat_map(|v| v.to_le_bytes()).collect();
            }
        }
        w.add_event(e);
        call_of_event.push(i);
    }
    rep.events = call_of_event.len() as u64;
    // seq of the first event after call `c` (memory records apply from there on).
    let call_seq = |c: u32| call_of_event.partition_point(|&e| e < c) as u64;
    for f in &frames {
        w.add_frame(FrameEntry {
            first_seq: call_seq(f.first_call),
            end_seq: call_seq(f.end_call),
            source_index: f.index,
            flags: 0,
        });
    }
    rep.t_events = t.elapsed();

    // 2. Walk.
    let t = Instant::now();
    let mut walker = Walker::default();
    let mut suspended: HashMap<u64, (u16, u64)> = HashMap::new(); // rewind -> (queue, buffer end)
    let mut pages: HashSet<u64> = HashSet::new();
    let n_events = w.num_events();
    for seq in 0..n_events {
        let (k, queue, addr, dwords, source) = {
            let e = &w.events_mut()[seq as usize];
            (e.kind, e.queue, e.addr, e.dwords, e.source)
        };
        let (start, dw, q) = match k {
            kind::SUBMIT | kind::COMPUTE_SUBMIT => (addr, dwords, queue),
            kind::RELEASE => match suspended.remove(&addr) {
                Some((q, end)) => (addr, (end - addr) / 4, q),
                None => {
                    rep.orphan_releases += 1;
                    w.events_mut()[seq as usize].flags |= flags::ORPHAN_RELEASE;
                    continue;
                }
            },
            _ => continue,
        };
        let mem = RecordingMemory {
            mem: cap.memory_at(source),
            pages: RefCell::new(HashSet::new()),
            faults: Cell::new(0),
        };
        let o = walk_once(
            &mut walker,
            &mem,
            start,
            dw.min(u64::from(u32::MAX)) as u32,
            q != 0,
        );
        rep.walked_events += 1;
        rep.packets += o.packets;
        rep.walk_read_faults += mem.faults.get();
        pages.extend(mem.pages.into_inner());
        let e = &mut w.events_mut()[seq as usize];
        e.flags |= flags::RANGE_KNOWN;
        e.queue = q;
        e.dwords = dw;
        if k == kind::RELEASE {
            e.aux = o.first_target.unwrap_or(0);
        }
        match (o.end, o.suspended) {
            (WalkEnd::Done, _) => {}
            (WalkEnd::Suspended { .. }, Some((r, end, in_call))) => {
                if in_call {
                    e.flags |= flags::SUSPENDED_IN_CALL;
                    rep.suspended_in_call += 1;
                }
                suspended.insert(r, (q, end));
            }
            _ => {
                e.flags |= flags::WALK_INCOMPLETE;
                rep.incomplete_walks += 1;
            }
        }
    }
    rep.walked_pages = pages.len() as u64;
    rep.t_walk = t.elapsed();

    // 3. Pages.
    let t = Instant::now();
    let groups = delta_groups(cap, &call_seq);
    rep.delta_groups = groups.len() as u64;
    let snap = cap.snapshot_memory();
    let mut buf = vec![0u8; PAGE_BYTES as usize];
    match opts.pages {
        PageMode::Walked => {
            let mut sorted: Vec<u64> = pages.iter().copied().collect();
            sorted.sort_unstable();
            for p in sorted {
                if !read_page(&snap, p, &mut buf) {
                    buf.fill(0);
                }
                w.add_page(p, &buf)?;
            }
        }
        PageMode::AllNonzero => {
            scan_nonzero(cap, opts.threads.max(1), &mut w)?;
            // Pages the CPU writes (and their aliases), and walked pages, even if zero now.
            let alias = AliasIndex::new(cap);
            let mut extra: BTreeSet<u64> = pages.iter().copied().collect();
            let mut g = Vec::new();
            for (_, calls) in &groups {
                for k in written_keys(cap, calls)? {
                    alias.guests(k, &mut g);
                    extra.extend(g.iter().copied());
                }
            }
            for p in extra {
                if w.has_page(p) {
                    continue;
                }
                if !read_page(&snap, p, &mut buf) {
                    buf.fill(0);
                }
                w.add_page(p, &buf)?;
            }
        }
    }
    rep.t_pages = t.elapsed();

    // 4. Deltas.
    let t = Instant::now();
    let all_pages: Vec<u64> = match opts.pages {
        PageMode::Walked => pages.iter().copied().collect(),
        PageMode::AllNonzero => w.page_addrs(),
    };
    let targets = key_targets(cap, all_pages.into_iter());
    emit_deltas(cap, &groups, &targets, &mut w)?;
    rep.t_deltas = t.elapsed();

    // 5. Golden, notes, finish.
    let t = Instant::now();
    if opts.golden
        && let Some(img) = reference_image(cap)
    {
        let last = frames.last().map_or(0, |f| f.index);
        w.add_golden(SectionInput::image(last, img.0, img.1, &img.2));
        rep.golden = true;
    }
    w.set_notes(format!(
        "{{\"source\":\"kytyps5-capture\",\"capture_version\":{},\"start_flip\":{},\"pages\":\"{}\",\"walked_events\":{},\"packets\":{},\"orphan_releases\":{},\"incomplete_walks\":{},\"walk_read_faults\":{}}}",
        cap.header().version,
        cap.header().start_flip,
        if opts.pages == PageMode::Walked { "walked" } else { "all-nonzero" },
        rep.walked_events,
        rep.packets,
        rep.orphan_releases,
        rep.incomplete_walks,
        rep.walk_read_faults,
    ));
    rep.stats = w.finish()?;
    rep.t_finish = t.elapsed();
    Ok(rep)
}

/// The capture's `reference.rgba` if the header names its size.
fn reference_image(cap: &Capture) -> Option<(u32, u32, Vec<u8>)> {
    let (w, h) = (
        cap.header().reference_width?,
        cap.header().reference_height?,
    );
    let data = std::fs::read(cap.dir().join("reference.rgba")).ok()?;
    (data.len() as u64 == w * h * 4).then_some((w as u32, h as u32, data))
}

/// Non-zero pages found in one piece: (address, contents).
type PageList = Vec<(u64, Vec<u8>)>;

/// Adds every non-zero snapshot page, in address order, decompressing in parallel batches.
fn scan_nonzero(cap: &Capture, threads: usize, w: &mut TraceWriter) -> Result<()> {
    const PIECE: u64 = 1 << 20;
    // Pieces aligned to the range start (snapshot chunks are 1 MiB from each range start).
    let mut pieces: Vec<(u64, u64)> = Vec::new();
    for r in cap.ranges() {
        let mut a = r.start & !(PAGE_BYTES - 1);
        let end = r.end();
        while a < end {
            let n = PIECE.min(end - a);
            pieces.push((a, n));
            a += n;
        }
    }
    let snap = cap.snapshot_memory();
    let batch = threads * 8;
    let mut seen: HashSet<u64> = HashSet::new();
    for chunk in pieces.chunks(batch) {
        let next = std::sync::atomic::AtomicUsize::new(0);
        let results: Vec<std::sync::Mutex<PageList>> =
            chunk.iter().map(|_| Default::default()).collect();
        std::thread::scope(|s| {
            for _ in 0..threads.min(chunk.len()) {
                s.spawn(|| {
                    let mut buf = vec![0u8; PIECE as usize];
                    loop {
                        let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        let Some(&(a, n)) = chunk.get(i) else { break };
                        let b = &mut buf[..n as usize];
                        let mut out = Vec::new();
                        if snap.read(a, b).is_ok() {
                            for (k, page) in b.chunks(PAGE_BYTES as usize).enumerate() {
                                if page.len() == PAGE_BYTES as usize && page.iter().any(|&x| x != 0)
                                {
                                    out.push((a + k as u64 * PAGE_BYTES, page.to_vec()));
                                }
                            }
                        }
                        *results[i].lock().unwrap_or_else(|e| e.into_inner()) = out;
                    }
                });
            }
        });
        for r in results {
            for (addr, data) in r.into_inner().unwrap_or_else(|e| e.into_inner()) {
                // Overlapping ranges (should not happen) would repeat pages: keep the first.
                if seen.insert(addr) {
                    w.add_page(addr, &data)?;
                }
            }
        }
    }
    Ok(())
}

/// What [`add_pages`] did.
#[derive(Clone, Debug, Default)]
pub struct AddReport {
    pub requested: u64,
    pub added: u64,
    pub already_present: u64,
    pub deltas: u64,
    pub stats: WriteStats,
}

/// Adds `pages` (any addresses; rounded down to pages) of `cap` to the finished trace in
/// `trace_dir`, with their deltas. The trace must have been converted from this capture.
pub fn add_pages(cap: &Capture, trace_dir: &Path, pages: &[u64]) -> Result<AddReport> {
    let mut rep = AddReport {
        requested: pages.len() as u64,
        ..Default::default()
    };
    let call_of_event: Vec<u32> = {
        let t = Trace::open(trace_dir)?;
        if t.header().source_kind != SOURCE_KYTY_CAPTURE {
            return Err(Error::Usage(
                "trace was not converted from a KytyPS5 capture".into(),
            ));
        }
        t.events().map(|e| e.source).collect()
    };
    if call_of_event.windows(2).any(|w| w[0] >= w[1])
        || call_of_event.last().is_some_and(|&c| c >= cap.num_calls())
    {
        return Err(Error::Usage(
            "trace events do not match this capture".into(),
        ));
    }
    let call_seq = |c: u32| call_of_event.partition_point(|&e| e < c) as u64;
    let mut w = TraceWriter::append(trace_dir)?;
    let mut new: BTreeSet<u64> = BTreeSet::new();
    for &p in pages {
        let p = p & !(PAGE_BYTES - 1);
        if w.has_page(p) {
            rep.already_present += 1;
        } else {
            new.insert(p);
        }
    }
    let snap = cap.snapshot_memory();
    let mut buf = vec![0u8; PAGE_BYTES as usize];
    for &p in &new {
        if !read_page(&snap, p, &mut buf) {
            buf.fill(0);
        }
        w.add_page(p, &buf)?;
    }
    rep.added = new.len() as u64;
    let groups = delta_groups(cap, &call_seq);
    let targets = key_targets(cap, new.iter().copied());
    rep.deltas = emit_deltas(cap, &groups, &targets, &mut w)?;
    rep.stats = w.finish()?;
    Ok(rep)
}

/// Parses a page list: one hex (0x...) or decimal address per line; `#` starts a comment.
pub fn parse_page_list(text: &str) -> Result<Vec<u64>> {
    let mut v = Vec::new();
    for (n, line) in text.lines().enumerate() {
        let s = line.split('#').next().unwrap_or("").trim();
        if s.is_empty() {
            continue;
        }
        let r = match s.strip_prefix("0x") {
            Some(h) => u64::from_str_radix(h, 16),
            None => s.parse(),
        };
        v.push(r.map_err(|_| Error::Usage(format!("line {}: not an address: {s}", n + 1)))?);
    }
    Ok(v)
}

#[doc(hidden)]
pub fn _format_version() -> u32 {
    format::VERSION
}
